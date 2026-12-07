"""Desktop webcam process launcher for SmartVision Lite."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_webcam_script(project_root: Path | None = None) -> Path:
    """Return the absolute path to webcam_demo.py and verify it exists."""
    root = (project_root or PROJECT_ROOT).resolve()
    script_path = root / "webcam_demo.py"
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Desktop webcam script not found at '{script_path}'."
        )
    return script_path


def build_webcam_command(
    settings: Any,
    script_path: Path,
    *,
    fullscreen: bool = False,
) -> list[str]:
    """Build the subprocess command using the active Python interpreter."""
    cmd = [
        sys.executable,
        str(script_path),
        "--model",
        str(settings.model_path),
        "--confidence",
        str(settings.confidence),
        "--iou",
        str(settings.iou),
        "--image-size",
        str(settings.image_size),
        "--device",
        str(settings.device),
    ]
    if fullscreen:
        cmd.append("--fullscreen")
    return cmd


class DesktopWebcamManager:
    """Manage a single local webcam_demo.py child process."""

    def __init__(self, popen_factory: Any = subprocess.Popen) -> None:
        self._popen_factory = popen_factory
        self._process: subprocess.Popen[Any] | None = None

    def is_running(self) -> bool:
        """Return True if the child process is currently alive."""
        if self._process is None:
            return False
        if self._process.poll() is not None:
            self._process = None
            return False
        return True

    def exit_code(self) -> int | None:
        """Return the last exit code if the process has exited, else None."""
        if self._process is None:
            return None
        return self._process.poll()

    def launch(
        self,
        settings: Any,
        *,
        fullscreen: bool = False,
        project_root: Path | None = None,
    ) -> subprocess.Popen[Any]:
        """Launch webcam_demo.py in a separate process if not already running."""
        if self.is_running():
            raise RuntimeError("Desktop webcam is already running.")

        script_path = resolve_webcam_script(project_root)
        cmd = build_webcam_command(settings, script_path, fullscreen=fullscreen)
        self._process = self._popen_factory(
            cmd,
            cwd=str(script_path.parent),
        )
        return self._process

    def stop(self, timeout: float = 5.0) -> bool:
        """Terminate the running child process cleanly."""
        if self._process is None:
            return False
        proc = self._process
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=timeout)
        self._process = None
        return True
