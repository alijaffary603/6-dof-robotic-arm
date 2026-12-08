"""Camera input: iPhone via Continuity Camera (webcam index) or a stream URL.

A background thread keeps only the NEWEST frame. Without this, OpenCV queues
frames and the robot reacts to where your hand was a quarter-second ago.
"""

from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np


def parse_source(source: int | str) -> int | str:
    """'0' -> 0 (webcam index); URLs and file paths stay strings."""
    if isinstance(source, str) and source.strip().isdigit():
        return int(source)
    return source


class CameraStream:
    def __init__(self, source: int | str, width: int | None = None, height: int | None = None):
        self.source = parse_source(source)
        if isinstance(self.source, int) and sys.platform == "darwin":
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
        else:
            self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            hint = ""
            if isinstance(self.source, int) and sys.platform == "darwin":
                hint = (
                    "\n  - macOS: allow camera access for your terminal/VS Code in "
                    "System Settings > Privacy & Security > Camera"
                    "\n  - Run `python scripts/list_cameras.py` to see which index is the iPhone"
                )
            raise RuntimeError(f"Could not open camera {self.source!r}.{hint}")
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._seq = 0
        self.fps = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last = None
        while self._running:
            ok, frame = self._cap.read()
            now = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            if last is not None:
                inst = 1.0 / max(now - last, 1e-6)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
            last = now
            with self._lock:
                self._frame, self._timestamp, self._seq = frame, now, self._seq + 1

    def latest(self) -> tuple[np.ndarray | None, float, int]:
        """(newest frame in BGR, capture time from time.monotonic(), sequence number)."""
        with self._lock:
            return self._frame, self._timestamp, self._seq

    def wait_for_frame(self, timeout: float = 5.0) -> np.ndarray:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame, _, _ = self.latest()
            if frame is not None:
                return frame
            time.sleep(0.01)
        raise TimeoutError(f"no frames from camera {self.source!r} after {timeout}s")

    @property
    def resolution(self) -> tuple[int, int]:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
