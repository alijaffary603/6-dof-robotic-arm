"""The real arm: ST3215 servos behind the ESP32 board running firmware/arm_firmware.

Talks to the board through the C++ BoardLink (protocol/src/rac_protocol.h). Converts raw servo ticks
to joint radians with the calibration in robot.yaml, and maps what the board reports (holding after
a watchdog trip, missing servo, low battery, ...) onto the laptop's fault bits, so ControlCore treats
board-side problems exactly like laptop-side ones.

Without hardware, pass port=FakeBoard(...).port: the same code path runs against the firmware's own
logic and simulated servos (see fake_board_for()).
"""

from __future__ import annotations

import numpy as np

from .. import _core
from ..config import RobotConfig
from .base import ArmInterface
from .board_config import board_settings

CURRENT_A_PER_COUNT = 0.0065  # ST3215 current register: 6.5 mA per count (vendor docs; check on hardware)
RESEND_S = 0.2  # re-send enable/disable this often until the board confirms

_BOARD_TO_LAPTOP_FAULT = {
    _core.board.WATCHDOG: _core.fault.COMMAND_TIMEOUT,
    _core.board.SOFT_STOP: _core.fault.SOFT_STOP,
    _core.board.SERVO_MISSING: _core.fault.MISSING_SERVO,
    _core.board.UNDER_VOLTAGE: _core.fault.UNDER_VOLTAGE,
    _core.board.OVER_TEMPERATURE: _core.fault.OVER_TEMPERATURE,
}


class BoardMismatch(RuntimeError):
    pass


def check_board_info(info: dict, settings, check_config: bool = True) -> None:
    """Refuse a board running other firmware, other servo IDs, or limits/calibration other than robot.yaml's."""
    if info["protocol_version"] != _core.board.PROTOCOL_VERSION:
        raise BoardMismatch(f"board speaks protocol v{info['protocol_version']}, laptop v"
                            f"{_core.board.PROTOCOL_VERSION}: re-flash firmware/arm_firmware")
    if info["ids"] != settings.ids:
        raise BoardMismatch(f"board servo IDs {info['ids']} != robot.yaml {settings.ids}: re-flash")
    if check_config and info["config_hash"] != settings.config_hash:
        raise BoardMismatch("the firmware's limits/calibration don't match robot.yaml: run "
                            "scripts/gen_firmware_config.py and re-flash firmware/arm_firmware")


def cpp_runtime_for(cfg: RobotConfig, port: str, dt: float = 0.01):
    """The whole control loop in a C++ thread (rac::Runtime) with the reactive offer task: no Python in
    the loop. Returns (runtime, hardware). Feed the person with runtime.set_human(points, Esp32Arm.now())."""
    from ..control.core import fault_limits
    from ..safety.shield import shield_config

    settings = board_settings(cfg)
    if not settings.calibrated:
        raise BoardMismatch("servos are not calibrated: run scripts/calibrate_servos.py first")
    servos = [cfg.servos[n] for n in cfg.joint_names]
    hw = _core.Esp32Hardware(port, cfg.serial.baud, [s.zero_raw for s in servos], [s.direction for s in servos],
                             gripper=cfg.gripper_servo is not None)
    check_board_info(hw.info(), settings)
    n = len(servos)
    chain = cfg.chain()
    rt = _core.Runtime(chain._model, dt, np.full(n, cfg.max_joint_speed),
                       np.full(n, np.radians(cfg.motion.max_acceleration_dps2)),
                       np.full(n, np.radians(cfg.motion.max_jerk_dps3)), fault_limits(cfg),
                       shield_config(cfg.safety, cfg.max_joint_speed), cfg.faults.tracking_delay, hw,
                       _core.OfferTask(cfg.safety.perception_timeout, ik_model=chain.pointing.model))
    return rt, hw


class Esp32Arm(ArmInterface):
    def __init__(self, cfg: RobotConfig, port: str | None = None, baud: int | None = None,
                 connect_timeout: float = 4.0, check_config: bool = True):
        super().__init__(cfg.chain())
        self.cfg = cfg
        self.settings = board_settings(cfg)
        port = port or cfg.serial.port
        if not port:
            raise ValueError("no serial port: set serial.port in robot.yaml (ls /dev/cu.usb*) or pass port=")
        if check_config and not self.settings.calibrated:
            raise BoardMismatch("servos are not calibrated: run scripts/calibrate_servos.py first")
        self.joint_servos = [cfg.servos[n] for n in cfg.joint_names]
        self.gripper_servo = cfg.gripper_servo
        self.link = _core.BoardLink(port, baud or cfg.serial.baud)
        self.info = self._connect(connect_timeout)
        self._check_board(check_config)
        self._gripper_raw: int | None = None
        self._torque_wanted: bool | None = None
        self._last_torque_send = -np.inf
        self._next_tick: float | None = None

    @staticmethod
    def now() -> float:
        """The clock telemetry is stamped with (steady clock, seconds). Use it as ControlCore's `now`."""
        return _core.BoardLink.now()

    # ---- connection

    def _connect(self, timeout: float) -> dict:
        # Opening the port may reset the ESP32 (USB auto-reset circuit), so keep saying hello.
        end = self.now() + timeout
        next_hello = 0.0
        while self.now() < end:
            if self.now() >= next_hello:
                self.link.hello()
                next_hello = self.now() + 0.25
            self.link.poll(20)
            info = self.link.info()
            if info is not None and self.link.telemetry() is not None:
                return info
        raise TimeoutError(f"no answer from the board within {timeout:.0f} s: is firmware/arm_firmware flashed, "
                           "and is serial.port right?")

    def _check_board(self, check_config: bool) -> None:
        check_board_info(self.info, self.settings, check_config)

    # ---- ArmInterface

    def measure(self, now: float):
        from ..control import ArmMeasurement

        self.link.poll(0)
        t = self.link.telemetry()
        n = len(self.joint_servos)
        raw = t["position"]
        board_faults = t["board_faults"]
        # The soft stop HOLDS position (torque on). It is a fault, not an e-stop: the laptop's EStop
        # state switches torque off, and with no brake on the ST3215 that would drop the arm.
        extra = _core.fault.SOFT_STOP if t["soft_stop"] else 0
        if t["state"] == _core.board.HOLDING:
            extra |= _core.fault.SERVO_ERROR  # holding for a reason we don't map more precisely
            for board_bit, laptop_bit in _BOARD_TO_LAPTOP_FAULT.items():
                if board_faults & board_bit:
                    extra = (extra & ~_core.fault.SERVO_ERROR) | laptop_bit
        g = self.gripper_servo
        gripper = g.to_opening(raw[n]) if g is not None and g.calibrated and t["valid"][n] else None
        return ArmMeasurement(
            stamp=t["received_at"],
            position=np.array([s.to_rad(r) for s, r in zip(self.joint_servos, raw[:n])]),
            velocity=np.array([s.direction * v * 2 * np.pi / 4096 for s, v in zip(self.joint_servos, t["speed"][:n])]),
            load=np.array(t["load"][:n]) / 1000.0,
            temperature_c=np.array(t["temperature_c"][:n], dtype=float),
            voltage_v=np.array(t["voltage_dv"][:n]) / 10.0,
            current_a=np.array(t["current_raw"][:n]) * CURRENT_A_PER_COUNT,
            status=t["status"][:n],
            valid=t["valid"][:n],
            torque_on=t["state"] != _core.board.DISABLED and all(t["torque"][:n]),
            # The primary e-stop cuts servo power; without a sense wire the laptop sees it as missing
            # servos / under-voltage. estop stays False until such an input exists.
            estop=False,
            gripper=gripper,
            extra_faults=extra,
        )

    def joint_positions(self) -> np.ndarray:
        return self.measure(self.now()).position

    def set_torque(self, on: bool) -> None:
        t = self.link.telemetry()
        is_on = t["state"] != _core.board.DISABLED
        if on == is_on:
            self._torque_wanted = on
            return
        if on != self._torque_wanted or self.now() - self._last_torque_send > RESEND_S:
            (self.link.enable if on else self.link.disable)()
            self._last_torque_send = self.now()
        self._torque_wanted = on

    def command(self, q: np.ndarray, gripper: float | None = None) -> None:
        state = self.link.telemetry()["state"]
        if state == _core.board.DISABLED:
            self._gripper_raw = None  # limp: it may be moved by hand, so don't jump back to an old target later
        if state != _core.board.FOLLOWING:
            return  # disabled or holding: the board would refuse it anyway
        q = self.chain.clamp(np.asarray(q, dtype=float))
        goals = [s.to_raw(qi) for s, qi in zip(self.joint_servos, q)]
        g = self.gripper_servo
        if g is None:  # no gripper servo on the bus
            self.link.send_positions(goals)
            return
        if gripper is not None and g.calibrated:
            self._gripper_raw = g.to_raw(gripper)
        if self._gripper_raw is None:  # until told otherwise, hold the gripper where it is
            self._gripper_raw = self.link.telemetry()["position"][len(goals)]
        self.link.send_positions(goals + [self._gripper_raw])

    def advance(self, dt: float) -> None:
        """Wait out the rest of this control period, processing telemetry meanwhile."""
        now = self.now()
        self._next_tick = now + dt if self._next_tick is None or self._next_tick < now - dt else self._next_tick + dt
        while (remaining := self._next_tick - self.now()) > 0:
            self.link.poll(max(0, int(remaining * 1000)))

    def clear_faults(self, timeout: float = 0.5) -> bool:
        """After the operator acknowledged a fault: let the board leave its own Holding state.

        The board refuses while a cause is still active (button still pressed, servo still missing)
        and only notices a released button on its next bus cycle, so this retries until the board
        confirms or `timeout` passes. Returns True if the board is no longer holding."""
        end = self.now() + timeout
        while True:
            if self.link.telemetry()["state"] != _core.board.HOLDING:
                return True
            if self.now() >= end:
                return False
            self.link.clear_fault()
            self.link.poll(50)

    def close(self) -> None:
        # Deliberately NOT disabling torque: that would drop the arm. The board's watchdog holds
        # position once commands stop; rest the arm, then disable from the runner.
        pass


def fake_board_for(cfg: RobotConfig, start_q: np.ndarray | None = None, **kwargs) -> _core.FakeBoard:
    """A FakeBoard configured exactly like the firmware generated from this robot.yaml."""
    s = board_settings(cfg)
    start = []
    q0 = cfg.home if start_q is None else start_q
    for name, qi in zip(cfg.joint_names, q0):
        sv = cfg.servos[name]
        start.append(float(sv.to_raw(qi)) if sv.calibrated else 2048.0)
    g = cfg.gripper_servo
    if g is not None:
        start.append(float(g.to_raw(1.0)) if g.calibrated else 2048.0)
    return _core.FakeBoard(ids=s.ids, min_raw=s.min_raw, max_raw=s.max_raw, speed_raw=s.speed_raw,
                           calibrated=s.calibrated, watchdog_ms=s.watchdog_ms, config_hash=s.config_hash,
                           start_raw=start, **kwargs)
