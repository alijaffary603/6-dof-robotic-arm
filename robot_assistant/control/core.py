"""One control tick, the same for simulation, hardware and replay.

    measurement + person + operator requests  ->  ControlCore.update()  ->  joint command + torque on/off

Every tick:
  1. FaultMonitor (C++) checks the measurement: stale, NaN, jumps, missing servos, blocked arm,
     temperature, current, voltage, servo error flags.
  2. StateMachine (C++) updates the robot state (Disabled / Enabling / Ready / Active / Holding /
     Fault / EStop). Only Active lets the task move the arm.
  3. The task (e.g. ScriptedHandover) proposes a joint target, if Active.
  4. MotionLimiter (C++) turns the target into a smooth reference (velocity, acceleration, jerk limits).
  5. SafetyShield verifies the FINAL command (joint limits, workspace, stop zone, closing speed).
     If it changes the command, the limiter is re-synced to what was actually sent.

It does no I/O and reads no clock: the caller passes `now`. That's what lets the simulator, the real
arm and a log replay all drive the exact same code. The shield is still Python; once Stage 3 ports it
to C++, this whole update moves to C++ as rac::ControlCore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .. import _core
from ..config import RobotConfig
from ..kinematics import ArmChain
from ..safety import HumanObservation, SafetyShield, ShieldDecision
from ..skills import Proposal

RobotState = _core.RobotState
RobotEvent = _core.RobotEvent


@dataclass
class ArmMeasurement:
    """One reading of the whole arm, in joint units (radians), from the sim or the real servos."""

    stamp: float
    position: np.ndarray
    velocity: np.ndarray | None = None
    load: np.ndarray | None = None
    temperature_c: np.ndarray | None = None
    voltage_v: np.ndarray | None = None
    current_a: np.ndarray | None = None
    status: list[int] | None = None
    valid: list[bool] | None = None
    torque_on: bool = False
    estop: bool = False  # the board's e-stop / soft-stop input
    gripper: float | None = None  # 0 closed .. 1 open
    extra_faults: int = 0  # fault bits found outside the FaultMonitor (e.g. the board is holding)

    def __post_init__(self):
        n = len(self.position)
        self.position = np.asarray(self.position, dtype=float)
        zeros = np.zeros(n)
        self.velocity = zeros if self.velocity is None else np.asarray(self.velocity, dtype=float)
        self.load = zeros if self.load is None else np.asarray(self.load, dtype=float)
        self.temperature_c = np.full(n, 30.0) if self.temperature_c is None else np.asarray(self.temperature_c, float)
        self.voltage_v = np.full(n, 12.0) if self.voltage_v is None else np.asarray(self.voltage_v, dtype=float)
        self.current_a = zeros if self.current_a is None else np.asarray(self.current_a, dtype=float)
        self.status = [0] * n if self.status is None else list(self.status)
        self.valid = [True] * n if self.valid is None else list(self.valid)

    @property
    def complete(self) -> bool:
        return all(self.valid) and bool(np.all(np.isfinite(self.position)))


class Task(Protocol):
    """Something that drives the arm. Optional attribute `held_length` (m): an object it is holding
    that sticks out past the gripper; the shield then checks that object too."""

    def propose(self, q_ref: np.ndarray, human: HumanObservation | None, now: float,
                meas: ArmMeasurement | None = None) -> Proposal | None: ...


@dataclass
class ControlOutput:
    q_command: np.ndarray
    torque: bool  # should the servos have torque on
    state: RobotState
    faults: _core.FaultReport
    shield: ShieldDecision | None = None
    proposal: Proposal | None = None
    events: list[str] = field(default_factory=list)  # state changes this tick, for logs

    @property
    def gripper(self) -> float | None:
        """Gripper command (0 closed .. 1 open), only while a task is driving the arm; else None (stay put).

        The safety shield checks the arm, not the gripper's pinch: the gripper only moves on a task's
        explicit command, in the Active state."""
        return None if self.proposal is None else self.proposal.gripper


def fault_limits(cfg: RobotConfig) -> _core.FaultLimits:
    f = cfg.faults
    limits = _core.FaultLimits()
    limits.stale_after = f.stale_after
    limits.missing_cycles = f.missing_cycles
    limits.max_plausible_speed = float(np.radians(f.max_plausible_speed_dps))
    limits.range_margin = float(np.radians(f.range_margin_deg))
    limits.max_tracking_error = float(np.radians(f.max_tracking_error_deg))
    limits.max_temperature_c = f.max_temperature_c
    limits.max_current_a = f.max_current_a
    limits.min_voltage_v = f.min_voltage
    limits.max_voltage_v = f.max_voltage
    limits.servo_status_mask = f.servo_status_mask
    return limits


class ControlCore:
    def __init__(self, cfg: RobotConfig, chain: ArmChain, task: Task, dt: float):
        self.cfg, self.chain, self.task, self.dt = cfg, chain, task, dt
        n = len(cfg.joints)
        self.shield = SafetyShield(chain, cfg.safety, cfg.max_joint_speed)
        self.amax = np.full(n, np.radians(cfg.motion.max_acceleration_dps2))
        self.jmax = np.full(n, np.radians(cfg.motion.max_jerk_dps3))
        self.limiter = _core.MotionLimiter(np.full(n, cfg.max_joint_speed), self.amax, self.jmax)
        self.monitor = _core.FaultMonitor(fault_limits(cfg), chain.lower, chain.upper)
        self.sm = _core.StateMachine()
        self.q_ref: np.ndarray | None = None
        self._rest: np.ndarray | None = None  # where we're coming to rest (set once per stop)
        self._requests: list[RobotEvent] = []

    @property
    def state(self) -> RobotState:
        return self.sm.state

    def request(self, event: RobotEvent) -> None:
        """Operator command (enable, start, hold, ...). Applied at the start of the next update()."""
        self._requests.append(event)

    def update(self, now: float, meas: ArmMeasurement, human: HumanObservation | None) -> ControlOutput:
        events: list[str] = []
        before = self.sm.state

        # 1-2. Faults, e-stop input and operator requests -> state.
        tracking_ref = self.q_ref if (meas.torque_on and self.sm.torque_wanted and self.q_ref is not None) else None
        report = self.monitor.check(meas.stamp, meas.position, meas.velocity, meas.load, meas.temperature_c,
                                    meas.voltage_v, meas.current_a, meas.status, meas.valid, tracking_ref, now)
        if meas.estop and self.sm.state != RobotState.ESTOP:
            self.sm.handle(RobotEvent.ESTOP_PRESSED)
        elif not meas.estop and self.sm.state == RobotState.ESTOP:
            self.sm.handle(RobotEvent.ESTOP_RELEASED)
        self.sm.set_faults(report.mask | meas.extra_faults)
        self._finish_enabling(meas)
        for event in self._requests:
            if not self.sm.handle(event):
                events.append(f"refused {event} in {self.sm.state}")
            self._finish_enabling(meas)
        self._requests.clear()
        if self.sm.state != before:
            mask = report.mask | meas.extra_faults
            events.append(f"{before} -> {self.sm.state}" + (f" ({_core.fault.describe(mask)})" if mask else ""))

        # Torque off (or about to be): the reference follows the arm, so enabling never jumps.
        if not self.sm.torque_wanted or not meas.torque_on or self.q_ref is None:
            if meas.complete:
                self._sync_to(meas.position)
            q = self.q_ref if self.q_ref is not None else meas.position
            return ControlOutput(q.copy(), self.sm.torque_wanted, self.sm.state, report, events=events)

        # 3. Task proposal (Active only). Otherwise come to rest; on a fault, stop right here.
        proposal = None
        if self.sm.state == RobotState.FAULT:
            self.limiter.sync(self.q_ref, np.zeros_like(self.q_ref))
            self._rest = self.q_ref.copy()
            target = self._rest
        elif self.sm.motion_allowed and (proposal := self.task.propose(self.q_ref, human, now, meas)) is not None:
            self._rest = None
            target = proposal.q_target
        else:
            if self._rest is None:
                self._rest = self._rest_target()
            target = self._rest

        # 4-5. Smooth, then verify the exact command that will be sent (including a held tool).
        self.shield.held_length = float(getattr(self.task, "held_length", 0.0))
        # Targets inside the shield's joint-limit margin, so the limiter plans its stop there
        # (otherwise the shield would clamp the command abruptly at the limit).
        q_smooth = self.limiter.step(self.chain.clamp(target, self.shield.margin), self.dt)
        decision = self.shield.filter(self.q_ref, q_smooth, self.dt, human, now)
        if not np.allclose(decision.q, q_smooth, atol=1e-12):
            self.limiter.sync(decision.q, (decision.q - self.q_ref) / self.dt)
        self.q_ref = decision.q.copy()
        return ControlOutput(self.q_ref.copy(), True, self.sm.state, report, decision, proposal, events)

    def _finish_enabling(self, meas: ArmMeasurement) -> None:
        """Enabling -> Ready once the servos report torque on and every joint answered."""
        if self.sm.state == RobotState.ENABLING and meas.torque_on and meas.complete:
            self._sync_to(meas.position)  # start holding exactly where the arm is: no jump
            self.sm.handle(RobotEvent.ENABLED)

    def _sync_to(self, q: np.ndarray) -> None:
        self.q_ref = np.asarray(q, dtype=float).copy()
        self.limiter.reset(self.q_ref)
        self._rest = None

    def _rest_target(self) -> np.ndarray:
        """Where the joints come to rest if they brake from here: a smooth stop instead of a jolt.

        Computed once when a stop begins; recomputing every tick would make it recede as we approach."""
        v = self.limiter.velocity
        return self.limiter.position + v * np.abs(v) / (2.0 * self.amax) + v * self.amax / (2.0 * self.jmax)
