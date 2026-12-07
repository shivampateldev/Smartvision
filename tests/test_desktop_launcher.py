"""Unit tests for the desktop webcam launcher and fullscreen/scaling helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

from detection.desktop_launcher import (
    DesktopWebcamManager,
    build_webcam_command,
    resolve_webcam_script,
)
from webcam_demo import build_parser, scale_frame_to_canvas


@dataclass
class _StubSettings:
    model_path: str = "yolo11n.pt"
    confidence: float = 0.25
    iou: float = 0.45
    image_size: int = 640
    device: str = "cpu"


class _FakeProcess:
    def __init__(self) -> None:
        self.alive = True
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return None if self.alive else 0

    def terminate(self) -> None:
        self.terminated = True
        self.alive = False

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self.killed = True
        self.alive = False


def test_resolve_webcam_script_returns_absolute_path() -> None:
    path = resolve_webcam_script()
    assert path.is_absolute()
    assert path.name == "webcam_demo.py"
    assert path.is_file()


def test_resolve_webcam_script_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_webcam_script(tmp_path)


def test_build_webcam_command_uses_sys_executable_and_fullscreen() -> None:
    settings = _StubSettings()
    script = Path("E:/proj/webcam_demo.py")
    cmd = build_webcam_command(settings, script, fullscreen=True)
    assert cmd[0] == sys.executable
    assert cmd[1] == str(script)
    assert "--fullscreen" in cmd
    assert "--device" in cmd and "cpu" in cmd


def test_manager_prevents_duplicate_processes_and_stops_cleanly() -> None:
    created: list[_FakeProcess] = []

    def _fake_popen(cmd: list[str], cwd: str) -> _FakeProcess:
        proc = _FakeProcess()
        created.append(proc)
        return proc

    manager = DesktopWebcamManager(popen_factory=_fake_popen)
    settings = _StubSettings()

    assert not manager.is_running()
    manager.launch(settings)
    assert manager.is_running()
    assert len(created) == 1

    with pytest.raises(RuntimeError, match="already running"):
        manager.launch(settings)

    assert manager.stop() is True
    assert created[0].terminated is True
    assert not manager.is_running()
    assert manager.stop() is False


def test_webcam_demo_fullscreen_flag_and_aspect_ratio_scaling() -> None:
    args = build_parser().parse_args(["--fullscreen"])
    assert args.fullscreen is True

    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    canvas = scale_frame_to_canvas(cv2, frame, 1920, 1080, scale_factor=1.0)
    assert canvas.shape == (1080, 1920, 3)
    # 640x480 (4:3) scaled to 1080p height -> 1440x1080, so left/right borders are letterboxed
    assert np.all(canvas[:, 0] == (24, 18, 15))
    assert np.all(canvas[540, 960] == 255)
