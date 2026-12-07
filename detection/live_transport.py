"""WebSocket-based live frame transport for browser webcam inference."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from typing import Any

import cv2
import numpy as np
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from detection.detector import ObjectDetector
from detection.metrics import FPSMeter


def decode_jpeg_frame(payload: bytes) -> np.ndarray:
    """Decode JPEG bytes into a BGR NumPy image array."""
    if not payload:
        raise ValueError("Empty frame payload.")
    buffer = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode JPEG frame.")
    return frame


def encode_jpeg_frame(frame: np.ndarray, quality: int = 80) -> bytes:
    """Encode a BGR NumPy image array into JPEG bytes."""
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("Could not encode annotated frame as JPEG.")
    return encoded.tobytes()


class LiveWebSocketServer:
    """Background WebSocket server that runs YOLO inference on incoming JPEG frames."""

    def __init__(
        self,
        detector: ObjectDetector,
        host: str = "127.0.0.1",
        port: int = 0,
        jpeg_quality: int = 80,
    ) -> None:
        self._detector = detector
        self._detector_lock = threading.Lock()
        self.host = host
        self._requested_port = port
        self.port: int = port
        self.jpeg_quality = jpeg_quality

        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: Server | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None

    def set_detector(self, detector: ObjectDetector) -> None:
        """Swap the active ObjectDetector in a thread-safe manner."""
        with self._detector_lock:
            self._detector = detector

    def _get_detector(self) -> ObjectDetector:
        with self._detector_lock:
            return self._detector

    def start(self, timeout: float = 5.0) -> int:
        """Start the WebSocket server in a background daemon thread and return its port."""
        if self._thread is not None and self._thread.is_alive():
            return self.port

        self._ready.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._run_loop,
            name="smartvision-live-ws",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            raise RuntimeError("Timed out waiting for live WebSocket server to start.")
        if self._startup_error is not None:
            raise RuntimeError(
                f"Live WebSocket server failed to start: {self._startup_error}"
            ) from self._startup_error
        return self.port

    def stop(self, timeout: float = 5.0) -> None:
        """Shut down the WebSocket server and background event loop."""
        loop = self._loop
        server = self._server
        if loop is not None and loop.is_running():
            async def _shutdown() -> None:
                if server is not None:
                    server.close()
                    await server.wait_closed()
                loop.stop()

            asyncio.run_coroutine_threadsafe(_shutdown(), loop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
        self._server = None
        self._loop = None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._start_server())
            self._ready.set()
            loop.run_forever()
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()

    async def _start_server(self) -> None:
        self._server = await serve(
            self._handle_client,
            self.host,
            self._requested_port,
            max_size=8 * 1024 * 1024,
        )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    def _infer_frame(self, payload: bytes, fps_meter: FPSMeter) -> dict[str, Any]:
        frame = decode_jpeg_frame(payload)
        detector = self._get_detector()
        result = detector.detect(frame)
        fps_meter.tick()
        encoded = encode_jpeg_frame(result.annotated_image, quality=self.jpeg_quality)
        b64_image = base64.b64encode(encoded).decode("ascii")
        return {
            "image": f"data:image/jpeg;base64,{b64_image}",
            "fps": round(fps_meter.current_fps, 1),
            "average_fps": round(fps_meter.average_fps, 1),
            "inference_time_ms": round(float(result.inference_time_ms), 1),
            "total_detections": int(result.total_detections),
            "class_counts": dict(result.class_counts),
            "error": None,
        }

    async def _handle_client(self, websocket: ServerConnection) -> None:
        """Receive JPEG frames, drop stale frames if busy, and return JSON results."""
        fps_meter = FPSMeter(window_size=30)
        latest_payload: bytes | None = None
        frame_event = asyncio.Event()
        closed = False

        async def _receiver() -> None:
            nonlocal latest_payload, closed
            try:
                async for message in websocket:
                    if isinstance(message, str):
                        # Ignore text control pings if sent
                        continue
                    # Overwrite any un-processed frame so stale frames are dropped
                    latest_payload = message
                    frame_event.set()
            except ConnectionClosed:
                pass
            finally:
                closed = True
                frame_event.set()

        receiver_task = asyncio.create_task(_receiver())
        try:
            while not closed:
                await frame_event.wait()
                frame_event.clear()
                if closed or latest_payload is None:
                    continue
                payload = latest_payload
                latest_payload = None

                try:
                    response = await asyncio.to_thread(
                        self._infer_frame, payload, fps_meter
                    )
                except Exception as exc:
                    response = {
                        "image": None,
                        "fps": round(fps_meter.current_fps, 1),
                        "average_fps": round(fps_meter.average_fps, 1),
                        "inference_time_ms": 0.0,
                        "total_detections": 0,
                        "class_counts": {},
                        "error": str(exc),
                    }

                try:
                    await websocket.send(json.dumps(response))
                except ConnectionClosed:
                    break
        finally:
            closed = True
            receiver_task.cancel()
            await asyncio.gather(receiver_task, return_exceptions=True)
