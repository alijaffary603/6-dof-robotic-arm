"""Live hand position in the robot frame, from a calibrated camera, on a background thread.

    with LiveHand("main", clock=Esp32Arm.now) as hand:
        obs = hand.observation()   # HumanObservation (robot frame) or None if no hand seen yet

`clock` must be the same clock the control loop passes as `now` (the safety shield compares the
observation's timestamp against it to detect stale tracking). Timestamps are the frame's capture
time translated into that clock, so camera latency counts against the perception timeout.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from ..config import load_config
from ..safety import HumanObservation
from .camera import CameraStream
from .filters import OneEuroFilter
from .hand3d import CameraCalibration, palm_in_camera
from .hands import HandTracker

MAX_REPROJECTION_PX = 8.0  # PnP fits worse than this are rejected (hand partly hidden, bad landmarks)


class LiveHand:
    def __init__(self, camera: str = "main", clock: Callable[[], float] = time.monotonic,
                 open_palm_only: bool = False):
        cfg = load_config()
        cam = cfg.cameras.get(camera)
        if cam is None:
            raise ValueError(f"no camera {camera!r} in config/robot.yaml")
        self.cal = CameraCalibration.load(camera)
        if not self.cal.located:
            raise ValueError("camera not located yet: run scripts/calibrate_camera.py locate")
        self.clock, self.open_palm_only = clock, open_palm_only
        self.stream = CameraStream(cam.source, cam.width, cam.height)
        self.tracker = HandTracker(num_hands=1)
        self.filter = OneEuroFilter(min_cutoff=1.5, beta=0.3)
        self._lock = threading.Lock()
        self._obs: HumanObservation | None = None
        self.gesture = "none"
        self.frames = self.detections = 0
        self.latency: list[float] = []  # s from capture to observation, last 100
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.stream.wait_for_frame()
        if self.stream.resolution != (self.cal.width, self.cal.height):
            raise ValueError(f"camera runs at {self.stream.resolution}, calibrated at "
                             f"{(self.cal.width, self.cal.height)}: recalibrate")
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.tracker.close()
        self.stream.close()

    def observation(self) -> HumanObservation | None:
        with self._lock:
            return self._obs

    def _run(self) -> None:
        last_seq = -1
        while not self._stop.is_set():
            frame, captured, seq = self.stream.latest()
            if frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq
            self.frames += 1
            hands = self.tracker.process(frame, captured)
            if not hands:
                continue
            hand = hands[0]
            if self.open_palm_only and hand.gesture != "open":
                continue
            fit = palm_in_camera(hand, self.cal.K, self.cal.dist)
            if fit is None or fit[1] > MAX_REPROJECTION_PX:
                continue
            p = self.filter(self.cal.to_robot(fit[0]), captured)
            age = time.monotonic() - captured
            stamp = self.clock() - age  # capture time, in the control loop's clock
            with self._lock:
                self._obs = HumanObservation(points=[np.asarray(p)], timestamp=stamp)
                self.gesture = hand.gesture
            self.detections += 1
            self.latency = (self.latency + [age])[-100:]
