"""Browser-native getUserMedia + WebSocket HTML/JS component for Live Webcam."""

from __future__ import annotations


def build_live_webcam_html(ws_port: int, target_fps: int = 10) -> str:
    """Return self-contained HTML/CSS/JS for browser webcam capture and WS inference."""
    interval_ms = max(33, int(1000 / max(1, target_fps)))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; color: #1f2937; }}
  .sv-live-wrap {{ display: flex; flex-direction: column; gap: 12px; }}
  .sv-controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .sv-btn {{
    padding: 8px 18px; border-radius: 8px; border: 1px solid #d1d5db;
    font-size: 14px; font-weight: 600; cursor: pointer; transition: all 0.15s ease;
  }}
  .sv-btn-start {{ background: #ff4b4b; color: #ffffff; border-color: #ff4b4b; }}
  .sv-btn-start:hover:not(:disabled) {{ background: #e03e3e; }}
  .sv-btn-stop {{ background: #ffffff; color: #374151; }}
  .sv-btn-stop:hover:not(:disabled) {{ background: #f3f4f6; }}
  .sv-btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .sv-status {{
    font-size: 13px; padding: 6px 12px; border-radius: 6px;
    background: #f3f4f6; color: #374151;
  }}
  .sv-status.ok {{ background: #ecfdf5; color: #065f46; }}
  .sv-status.err {{ background: #fef2f2; color: #991b1b; }}
  .sv-stage {{
    position: relative; width: 100%; max-height: 440px; min-height: 260px;
    background: #0f172a; border-radius: 10px; overflow: hidden;
    display: flex; align-items: center; justify-content: center;
  }}
  .sv-stage img, .sv-stage video {{
    max-width: 100%; max-height: 440px; object-fit: contain; display: block;
  }}
  .sv-placeholder {{ color: #94a3b8; font-size: 14px; text-align: center; padding: 24px; }}
  .sv-metrics {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
  }}
  .sv-metric-card {{
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px;
  }}
  .sv-metric-label {{ font-size: 12px; color: #64748b; margin-bottom: 4px; }}
  .sv-metric-value {{ font-size: 20px; font-weight: 700; color: #0f172a; }}
  .sv-counts {{
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
    padding: 10px 12px; font-size: 13px; color: #334155;
  }}
  @media (max-width: 640px) {{
    .sv-metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
</style>
</head>
<body>
<div class="sv-live-wrap">
  <div class="sv-controls">
    <button id="startBtn" class="sv-btn sv-btn-start">Start</button>
    <button id="stopBtn" class="sv-btn sv-btn-stop" disabled>Stop</button>
    <span id="statusBadge" class="sv-status">Idle - press Start to enable camera</span>
  </div>

  <div class="sv-stage">
    <div id="placeholder" class="sv-placeholder">Camera preview will appear here after you press Start.</div>
    <video id="rawVideo" autoplay playsinline muted style="display:none;"></video>
    <img id="annotatedImg" alt="Live annotated output" style="display:none;" />
  </div>

  <div class="sv-metrics">
    <div class="sv-metric-card">
      <div class="sv-metric-label">Objects now</div>
      <div id="mObjects" class="sv-metric-value">0</div>
    </div>
    <div class="sv-metric-card">
      <div class="sv-metric-label">Current FPS</div>
      <div id="mFps" class="sv-metric-value">0.0</div>
    </div>
    <div class="sv-metric-card">
      <div class="sv-metric-label">Average FPS</div>
      <div id="mAvgFps" class="sv-metric-value">0.0</div>
    </div>
    <div class="sv-metric-card">
      <div class="sv-metric-label">Inference</div>
      <div id="mLatency" class="sv-metric-value">0.0 ms</div>
    </div>
  </div>

  <div id="countsBox" class="sv-counts">Detected classes: none yet</div>
</div>

<script>
(() => {{
  const WS_URL = "ws://127.0.0.1:{ws_port}";
  const INTERVAL_MS = {interval_ms};

  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const statusBadge = document.getElementById("statusBadge");
  const placeholder = document.getElementById("placeholder");
  const rawVideo = document.getElementById("rawVideo");
  const annotatedImg = document.getElementById("annotatedImg");
  const mObjects = document.getElementById("mObjects");
  const mFps = document.getElementById("mFps");
  const mAvgFps = document.getElementById("mAvgFps");
  const mLatency = document.getElementById("mLatency");
  const countsBox = document.getElementById("countsBox");

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");

  let stream = null;
  let ws = null;
  let timerId = null;
  let inFlight = false;
  let running = false;

  function setStatus(text, kind) {{
    statusBadge.textContent = text;
    statusBadge.className = "sv-status" + (kind ? " " + kind : "");
  }}

  function stopAll(reasonText, kind) {{
    running = false;
    inFlight = false;
    if (timerId !== null) {{
      clearInterval(timerId);
      timerId = null;
    }}
    if (ws !== null) {{
      try {{ ws.close(); }} catch (_e) {{}}
      ws = null;
    }}
    if (stream !== null) {{
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }}
    rawVideo.srcObject = null;
    rawVideo.style.display = "none";
    annotatedImg.style.display = "none";
    placeholder.style.display = "block";
    startBtn.disabled = false;
    stopBtn.disabled = true;
    setStatus(reasonText || "Stopped", kind || "");
  }}

  function captureAndSend() {{
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (inFlight) return; // Drop stale frames while inference is in progress
    if (!rawVideo.videoWidth || !rawVideo.videoHeight) return;

    canvas.width = rawVideo.videoWidth;
    canvas.height = rawVideo.videoHeight;
    ctx.drawImage(rawVideo, 0, 0, canvas.width, canvas.height);

    inFlight = true;
    canvas.toBlob((blob) => {{
      if (!blob || !running || !ws || ws.readyState !== WebSocket.OPEN) {{
        inFlight = false;
        return;
      }}
      ws.send(blob);
    }}, "image/jpeg", 0.8);
  }}

  startBtn.addEventListener("click", async () => {{
    if (running) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
      setStatus("Camera API unavailable. Use localhost or HTTPS.", "err");
      return;
    }}

    startBtn.disabled = true;
    setStatus("Requesting camera permission...", "");

    try {{
      stream = await navigator.mediaDevices.getUserMedia({{ video: true, audio: false }});
    }} catch (err) {{
      startBtn.disabled = false;
      setStatus("Camera permission denied or unavailable: " + err.message, "err");
      return;
    }}

    rawVideo.srcObject = stream;
    placeholder.style.display = "none";
    rawVideo.style.display = "block";
    annotatedImg.style.display = "none";

    setStatus("Connecting to inference service...", "");
    ws = new WebSocket(WS_URL);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {{
      running = true;
      stopBtn.disabled = false;
      setStatus("Live detection running", "ok");
      timerId = setInterval(captureAndSend, INTERVAL_MS);
    }};

    ws.onmessage = (event) => {{
      inFlight = false;
      try {{
        const data = JSON.parse(event.data);
        if (data.error) {{
          setStatus("Inference error: " + data.error, "err");
          return;
        }}
        if (data.image) {{
          annotatedImg.src = data.image;
          annotatedImg.style.display = "block";
          rawVideo.style.display = "none";
        }}
        mObjects.textContent = String(data.total_detections ?? 0);
        mFps.textContent = Number(data.fps ?? 0).toFixed(1);
        mAvgFps.textContent = Number(data.average_fps ?? 0).toFixed(1);
        mLatency.textContent = Number(data.inference_time_ms ?? 0).toFixed(1) + " ms";

        const counts = data.class_counts || {{}};
        const entries = Object.entries(counts);
        countsBox.textContent = entries.length
          ? "Detected classes: " + entries.map(([k, v]) => `${{k}}: ${{v}}`).join(" | ")
          : "Detected classes: none";
      }} catch (e) {{
        setStatus("Invalid response from server", "err");
      }}
    }};

    ws.onerror = () => {{
      if (running) {{
        stopAll("WebSocket connection error", "err");
      }} else {{
        stopAll("Could not connect to inference service", "err");
      }}
    }};

    ws.onclose = () => {{
      if (running) {{
        stopAll("Inference service disconnected", "err");
      }}
    }};
  }});

  stopBtn.addEventListener("click", () => {{
    stopAll("Stopped", "");
  }});

  window.addEventListener("beforeunload", () => {{
    stopAll("Closed", "");
  }});
}})();
</script>
</body>
</html>
"""
