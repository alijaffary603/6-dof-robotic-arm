"""ControlCore on the real (CAD) arm in simulation: states, fault injection, smoothing, shield."""

from __future__ import annotations

import numpy as np
import pytest

from robot_assistant import _core
from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.skills import ScriptedHandover

DT = 0.02
HAND = SyntheticHandPath(center=(0.44, 0.0, 0.25), lunge_every=0)


class Rig:
    """SimArm + ControlCore wired the way scripts/run_arm.py wires them."""

    def __init__(self, cfg, path=HAND):
        self.cfg, self.path = cfg, path
        self.arm = SimArm(cfg)
        task = ScriptedHandover(self.arm.chain, perception_timeout=cfg.safety.perception_timeout)
        self.core = ControlCore(cfg, self.arm.chain, task, DT)
        self.hook = None  # f(measurement) -> measurement, to inject faults
        self.log = []  # (time, palm, q_ref_before, output, measured q)

    def run(self, seconds: float, *requests: RobotEvent):
        for r in requests:
            self.core.request(r)
        end = self.arm.time + seconds
        while self.arm.time < end - 1e-9:
            now = self.arm.time
            palm = self.path.position(now)
            meas = self.arm.measure(now)
            if self.hook:
                meas = self.hook(meas)
            q_before = None if self.core.q_ref is None else self.core.q_ref.copy()
            out = self.core.update(now, meas, HumanObservation(points=[palm], timestamp=now))
            self.arm.set_torque(out.torque)
            self.arm.command(out.q_command)
            self.arm.advance(DT)
            self.log.append((now, palm, q_before, out, meas.position))
        return self

    def commands(self, since: float = 0.0) -> np.ndarray:
        return np.array([out.q_command for t, _, _, out, _ in self.log if t >= since])


@pytest.fixture
def rig(real_cfg):
    return Rig(real_cfg)


def test_starts_disabled_with_torque_off(rig):
    rig.run(0.2)
    assert rig.core.state == RobotState.DISABLED
    assert not rig.log[-1][3].torque


def test_ready_holds_still_even_with_a_hand_in_view(rig):
    rig.run(0.1, RobotEvent.ENABLE)
    assert rig.core.state == RobotState.READY
    rig.run(2.0)
    cmds = rig.commands(since=0.1)
    assert np.max(np.abs(cmds - cmds[0])) < 1e-9


def test_handover_through_the_core_is_accurate_and_smooth(real_cfg, rig):
    rig.run(12.0, RobotEvent.ENABLE, RobotEvent.START)
    assert rig.core.state == RobotState.ACTIVE
    errors = [np.linalg.norm(rig.arm.chain.fk(q)[:3, 3] - out.proposal.target_position)
              for t, _, _, out, q in rig.log if t > 4.0 and out.proposal is not None]
    assert np.mean(errors) < 0.02, f"mean tracking error {np.mean(errors) * 100:.1f} cm"
    assert not any(out.faults.any() for *_, out, _ in rig.log)

    # Smoothness: wherever the shield left the limiter's output alone, accelerations stay in limits.
    cmds = rig.commands()
    untouched = np.array([out.shield is not None and not out.shield.intervened for *_, out, _ in rig.log])
    acc = np.diff(cmds, n=2, axis=0) / DT**2
    ok = untouched[2:] & untouched[1:-1] & untouched[:-2]
    assert ok.sum() > 100, "too few ticks to judge smoothness"
    amax = np.radians(real_cfg.motion.max_acceleration_dps2)
    assert np.max(np.abs(acc[ok])) <= amax * (1 + 1e-6)


def test_disable_is_refused_while_moving(rig):
    rig.run(1.0, RobotEvent.ENABLE, RobotEvent.START)
    rig.run(0.1, RobotEvent.DISABLE)
    assert rig.core.state == RobotState.ACTIVE
    assert any("refused" in e for *_, out, _ in rig.log for e in out.events)


def test_hold_comes_to_rest_smoothly(real_cfg, rig):
    rig.run(6.0, RobotEvent.ENABLE, RobotEvent.START)
    rig.run(1.5, RobotEvent.HOLD)
    assert rig.core.state == RobotState.HOLDING
    cmds = rig.commands(since=6.0 - DT)
    acc = np.diff(cmds, n=2, axis=0) / DT**2
    assert np.max(np.abs(acc)) <= np.radians(real_cfg.motion.max_acceleration_dps2) * (1 + 1e-6)
    assert np.max(np.abs(cmds[-1] - cmds[-10])) < 1e-9, "should be at rest after 1.5 s"


def _inject_once(at: float, mutate):
    def hook(meas):
        if abs(meas.stamp - at) < DT / 2:
            mutate(meas)
        return meas
    return hook


def test_nan_reading_faults_and_holds_until_acknowledged(rig):
    rig.run(3.0, RobotEvent.ENABLE, RobotEvent.START)
    rig.hook = _inject_once(3.2, lambda m: m.position.__setitem__(2, np.nan))
    rig.run(1.0)
    assert rig.core.state == RobotState.FAULT
    assert rig.core.sm.faults == 0  # the NaN is gone, but the fault stays latched...
    held = rig.commands(since=3.25)
    assert np.max(np.abs(held - held[0])) < 1e-9  # ...and the arm holds where it was
    assert rig.log[-1][3].torque, "a fault holds position, it doesn't drop the arm"
    rig.run(0.1, RobotEvent.ACKNOWLEDGE)
    assert rig.core.state == RobotState.READY  # not straight back to moving


def test_stale_measurements_fault(real_cfg, rig):
    rig.run(1.0, RobotEvent.ENABLE, RobotEvent.START)

    def frozen(meas):
        meas.stamp = min(meas.stamp, 1.0)  # the reader thread died: same old reading forever
        return meas

    rig.hook = frozen
    rig.run(real_cfg.faults.stale_after + 3 * DT)
    assert rig.core.state == RobotState.FAULT
    faulted = [out for *_, out, _ in rig.log if out.state == RobotState.FAULT][0]
    assert faulted.faults.mask & _core.fault.STALE


def test_blocked_arm_is_a_tracking_fault(real_cfg, rig):
    rig.run(2.0, RobotEvent.ENABLE, RobotEvent.START)
    stuck = rig.arm.joint_positions()
    rig.path = SyntheticHandPath(center=(0.44, 0.25, 0.25), amplitude=(0, 0, 0), lunge_every=0)  # far to the side

    def blocked(meas):
        meas.position = stuck.copy()  # something is in the way: the arm doesn't move
        return meas

    rig.hook = blocked
    rig.run(3.0)
    assert rig.core.state == RobotState.FAULT
    faulted = [out for *_, out, _ in rig.log if out.state == RobotState.FAULT][0]
    assert faulted.faults.mask & _core.fault.TRACKING
    # It faulted as soon as the gap passed the threshold, not long after.
    gap = np.degrees(np.max(np.abs(faulted.q_command - stuck)))
    assert gap < real_cfg.faults.max_tracking_error_deg + 3.0


def test_low_battery_faults_and_blocks_enabling(real_cfg):
    rig = Rig(real_cfg)

    def low(meas):
        meas.voltage_v = np.full(len(meas.position), real_cfg.faults.min_voltage - 0.3)
        return meas

    rig.hook = low
    rig.run(0.2, RobotEvent.ENABLE)
    assert rig.core.state == RobotState.FAULT
    assert rig.core.sm.faults & _core.fault.UNDER_VOLTAGE
    assert not rig.log[-1][3].torque  # it was never enabled, so it stays limp


def test_estop_cuts_torque_and_needs_release_then_acknowledge(rig):
    rig.run(2.0, RobotEvent.ENABLE, RobotEvent.START)
    pressed = {"on": True}

    def estop(meas):
        meas.estop = pressed["on"]
        return meas

    rig.hook = estop
    rig.run(0.1)
    assert rig.core.state == RobotState.ESTOP
    assert not rig.log[-1][3].torque
    rig.run(0.1, RobotEvent.ACKNOWLEDGE)
    assert rig.core.state == RobotState.ESTOP  # still pressed
    pressed["on"] = False
    rig.run(0.1)
    assert rig.core.state == RobotState.ESTOP  # released alone restarts nothing
    rig.run(0.1, RobotEvent.ACKNOWLEDGE)
    assert rig.core.state == RobotState.DISABLED


def test_shield_still_verifies_the_final_command_when_the_hand_lunges(real_cfg):
    path = SyntheticHandPath(center=(0.44, 0.0, 0.25), lunge_every=3.0, lunge_start=3.0, lunge_depth=0.2,
                             lunge_duration=0.5)
    rig = Rig(real_cfg, path).run(12.0, RobotEvent.ENABLE, RobotEvent.START)
    shield = rig.core.shield
    entered = False
    for _, palm, q_before, out, _ in rig.log:
        if q_before is None or out.shield is None:
            continue
        d_before = np.min(np.linalg.norm(shield.arm_points(q_before) - palm, axis=1))
        d_after = np.min(np.linalg.norm(shield.arm_points(out.q_command) - palm, axis=1))
        if d_before < real_cfg.safety.stop_distance:
            entered = True
            assert d_after >= d_before - 1e-9
    assert entered, "the lunges should reach the stop zone"
