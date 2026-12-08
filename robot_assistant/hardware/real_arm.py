"""Real arm over USB serial (Arduino/ESP32 running firmware/arm_controller).

LEGACY: written for PWM hobby servos on a PCA9685, before the hardware was chosen. The real
hardware is Feetech ST3215 bus servos on a Waveshare ESP32 board, so this driver and its
protocol get replaced in Stage 5 (docs/architecture.md). Kept for now only so existing
tests and the ArmInterface shape stay intact.

NOT YET TESTED ON HARDWARE. The protocol is unit-tested with a fake serial port
(tests/test_protocol.py); expect to tune servo centers/directions on first run.

Hobby servos don't report their position. The firmware ramps toward each target
and echoes the ramped angle back, so joint_positions() is the firmware's estimate
of where the servos are, not a measurement.
"""

from __future__ import annotations

import time

import numpy as np

from ..config import RobotConfig
from .base import ArmInterface
from .protocol import STOP_COMMAND, decode_feedback, encode_command


class RealArm(ArmInterface):
    def __init__(
        self,
        cfg: RobotConfig,
        *,
        port: str | None = None,
        baud: int | None = None,
        connection=None,
        startup_delay: float = 2.0,
    ):
        """`connection` lets tests inject a fake serial port; normally leave it None."""
        missing = [j.name for j in cfg.joints if j.servo is None]
        if missing:
            raise ValueError(f"RealArm (legacy PWM driver) needs a servo mapping for every joint; missing: {missing}")
        super().__init__(cfg.chain())
        self.cfg = cfg
        if connection is None:
            import serial

            port = port or cfg.serial.port
            if not port:
                raise ValueError(
                    "No serial port configured. Set serial.port in config/robot.yaml or pass port=...\n"
                    "Find it with:  ls /dev/tty.usb*"
                )
            connection = serial.Serial(port, baud or cfg.serial.baud, timeout=0)
            time.sleep(startup_delay)  # most Arduinos reboot when the port opens
        self._conn = connection
        self._rx = bytearray()
        self._q_estimate = cfg.home.copy()
        self.gripper_estimate: float | None = None
        self.last_feedback_time: float | None = None

    def command(self, q: np.ndarray, gripper: float | None = None) -> None:
        q = self.chain.clamp(np.asarray(q, dtype=float))
        self._conn.write(encode_command(self.cfg, q, gripper))

    def joint_positions(self) -> np.ndarray:
        self._poll()
        return self._q_estimate.copy()

    def advance(self, dt: float) -> None:
        time.sleep(dt)

    def stop(self) -> None:
        self._conn.write(STOP_COMMAND)

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._conn.close()

    def _poll(self) -> None:
        waiting = self._conn.in_waiting
        if waiting:
            self._rx += self._conn.read(waiting)
        while b"\n" in self._rx:
            line, _, rest = bytes(self._rx).partition(b"\n")
            self._rx = bytearray(rest)
            parsed = decode_feedback(self.cfg, line)
            if parsed is not None:
                self._q_estimate, gripper = parsed
                if gripper is not None:
                    self.gripper_estimate = gripper
                self.last_feedback_time = time.monotonic()
