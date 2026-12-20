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
arm and a log replay all drive the exact same code. Steps 1, 2, 4 and 5 run in C++ (rac::ControlCore,
cpp/src/control_core.cpp: begin() before the task, finish() after it); this class adds the Python task
in between and turns the results into Python objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .. import _core
from ..config import RobotConfig
from ..kinematics import ArmChain
from ..safety import HumanObservation, SafetyShield, ShieldDecision
from ..safety.shield import shield_config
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
    limits.slow_fault_cycles = f.slow_fault_cycles
    limits.servo_status_mask = f.servo_status_mask
    return limits


class ControlCore:
    def __init__(self, cfg: RobotConfig, chain: ArmChain, task: Task, dt: float, log=None):
        """log: a control.log.SessionLog to record every tick (for replay and debugging)."""
        self.cfg, self.chain, self.task, self.dt, self.log = cfg, chain, task, dt, log
        self._requested: list[RobotEvent] = []
        n = len(cfg.joints)
        amax = np.full(n, np.radians(cfg.motion.max_acceleration_dps2))
        jmax = np.full(n, np.radians(cfg.motion.max_jerk_dps3))
        self._core = _core.ControlCore(chain._model, dt, np.full(n, cfg.max_joint_speed), amax, jmax,
                                       fault_limits(cfg), shield_config(cfg.safety, cfg.max_joint_speed),
                                       cfg.faults.tracking_delay)
        # Python views of the C++ core's own shield and state machine (same objects, not copies).
        self.shield = SafetyShield(chain, cfg.safety, cfg.max_joint_speed, _cpp=self._core.shield)
        self.sm = self._core.state_machine

    @property
    def state(self) -> RobotState:
        return self._core.state

    @property
    def q_ref(self) -> np.ndarray | None:
        """The joint reference: the last command sent (None before the first measurement)."""
        return self._core.reference

    def request(self, event: RobotEvent) -> None:
        """Operator command (enable, start, hold, ...). Applied at the start of the next update()."""
        if not self._core.request(event):
            raise RuntimeError("too many queued requests")
        self._requested.append(event)

    def update(self, now: float, meas: ArmMeasurement, human: HumanObservation | None) -> ControlOutput:
        b = self._core.begin(now, meas.stamp, meas.position, meas.velocity, meas.load, meas.temperature_c,
                             meas.voltage_v, meas.current_a, meas.status, meas.valid, meas.extra_faults,
                             meas.torque_on, meas.estop)
        events = [f"refused {e} in {s}" for e, s in b.refused]
        if b.after != b.before:
            events.append(f"{b.before} -> {b.after}"
                          + (f" ({_core.fault.describe(b.fault_mask)})" if b.fault_mask else ""))
        proposal = self.task.propose(self._core.reference, human, now, meas) if b.task_should_propose else None
        held = float(getattr(self.task, "held_length", 0.0))
        out = self._core.finish(None if proposal is None else proposal.q_target,
                                None if human is None else human.points, 0.0 if human is None else human.timestamp,
                                now, held)
        shield = None
        if out.shield is not None:
            d = out.shield
            shield = ShieldDecision(np.asarray(d.q), d.intervened, list(d.reasons), d.min_distance, d.speed_limit)
        result = ControlOutput(np.asarray(out.q_command), out.torque, out.state, b.report, shield, proposal, events)
        if self.log is not None:
            self.log.tick(now, meas, human, self._requested, proposal, held, result)
        self._requested = []
        return result
