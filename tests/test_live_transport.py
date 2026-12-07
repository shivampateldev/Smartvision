"""Unit tests for the WebSocket live webcam inference transport."""

from __future__ import annotations

import asyncio
import json

import cv2
import numpy as np
from websockets.asyncio.client import connect

from detection.detector import Detection, DetectionResult
from detection.live_browser import build_live_webcam_html
from detection.live_transport import LiveWebSocketServer, encode_jpeg_frame


class _StubDetector:
    """Minimal stub matching ObjectDetector.detect() for transport tests."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0

    def detect(self, frame: np.ndarray) -> DetectionResult:
        if self.delay > 0:
            import time

            time.sleep(self.delay)
        self.calls += 1
        annotated = frame.copy()
        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.92,
            bbox=(10.0, 10.0, 50.0, 50.0),
        )
        return DetectionResult(
            detections=[det],
            annotated_image=annotated,
            inference_time_ms=12.5,
        )


def test_live_ws_server_infers_jpeg_frame_and_returns_metrics() -> None:
    detector = _StubDetector()
    server = LiveWebSocketServer(detector)  # type: ignore[arg-type]
    port = server.start()
    try:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        payload = encode_jpeg_frame(frame)

        async def _client() -> dict:
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(payload)
                raw = await ws.recv()
                return json.loads(raw)

        result = asyncio.run(_client())
        assert result["error"] is None
        assert result["image"].startswith("data:image/jpeg;base64,")
        assert result["total_detections"] == 1
        assert result["class_counts"] == {"person": 1}
        assert result["inference_time_ms"] == 12.5
        assert result["fps"] >= 0.0
        assert detector.calls == 1
    finally:
        server.stop()


def test_live_ws_server_returns_error_on_invalid_jpeg() -> None:
    detector = _StubDetector()
    server = LiveWebSocketServer(detector)  # type: ignore[arg-type]
    port = server.start()
    try:
        async def _client() -> dict:
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(b"not-a-valid-jpeg")
                raw = await ws.recv()
                return json.loads(raw)

        result = asyncio.run(_client())
        assert result["image"] is None
        assert result["error"] is not None
        assert "decode" in result["error"].lower()
    finally:
        server.stop()


def test_build_live_webcam_html_contains_getusermedia_and_port() -> None:
    html = build_live_webcam_html(ws_port=9876, target_fps=12)
    assert "navigator.mediaDevices.getUserMedia" in html
    assert "ws://127.0.0.1:9876" in html
    assert "INTERVAL_MS = 83" in html
