"""End-to-end in simulation: scripted handover follows a moving hand, safely."""

import numpy as np

from robot_assistant.hardware import SimArm
from robot_assistant.kinematics import solve_ik
from robot_assistant.safety import HumanObservation, SafetyShield
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.skills import HandoverStep, ReferenceTracker, ScriptedHandover

DT = 0.02  # 50 Hz control loop


class RecklessController:
    """Stand-in for a badly trained RL policy: every tick, 'move the gripper 2 cm toward the palm'.

    That's the same kind of action the RL environment will use (small gripper moves through IK).
    """

    def __init__(self, chain, shield):
        self.chain, self.shield = chain, shield
        self.tracker = ReferenceTracker()

    def step(self, q_measured, hand, now, dt):
        q_ref, fault = self.tracker.reference(q_measured)
        tool = self.chain.fk(q_ref)[:3, 3]
        to_palm = hand.points[0] - tool
        target = tool + 0.02 * to_palm / np.linalg.norm(to_palm)
        ik = solve_ik(self.chain, target, q_ref, max_iterations=30)
        decision = self.shield.filter(q_ref, ik.q, dt, hand, now)
        self.tracker.commit(decision.q)
        return HandoverStep(decision.q, q_ref, target, ik, decision, fault)


def _run(cfg, path, seconds, controller=ScriptedHandover):
    arm = SimArm(cfg)
    shield = SafetyShield(arm.chain, cfg.safety, cfg.max_joint_speed)
    ctrl = controller(arm.chain, shield)
    log = []  # (time, palm, step, measured joints)
    while arm.time < seconds:
        now = arm.time
        palm = path.position(now)
        q_measured = arm.joint_positions()
        step = ctrl.step(q_measured, HumanObservation(points=[palm], timestamp=now), now, DT)
        arm.command(step.q_command)
        arm.advance(DT)
        log.append((now, palm, step, q_measured))
    return arm, shield, log


def _closest_actual(shield, log):
    return min(np.min(np.linalg.norm(shield.arm_points(q) - palm, axis=1)) for _, palm, _, q in log)


def _assert_never_closes_in_inside_stop_zone(cfg, shield, log, require_entry=True):
    entered = False
    for _, palm, step, _ in log:
        d_ref = np.min(np.linalg.norm(shield.arm_points(step.q_reference) - palm, axis=1))
        d_cmd = np.min(np.linalg.norm(shield.arm_points(step.q_command) - palm, axis=1))
        if d_ref < cfg.safety.stop_distance:
            entered = True
            assert d_cmd >= d_ref - 1e-9
    if require_entry:
        assert entered, "test should actually put the hand inside the stop zone"


def test_follows_a_slowly_moving_hand(cfg):
    arm, shield, log = _run(cfg, SyntheticHandPath(lunge_every=0), seconds=12.0)
    settled = [(s, q) for t, _, s, q in log if t > 4.0]
    errors = [np.linalg.norm(arm.chain.fk(q)[:3, 3] - s.target_position) for s, q in settled]
    assert np.mean(errors) < 0.02, f"mean tracking error {np.mean(errors) * 100:.1f} cm"
    assert all(s.ik.success for s, _ in settled)
    assert not any(s.tracking_fault for _, _, s, _ in log)


def test_scripted_handover_backs_off_when_hand_lunges(cfg):
    # Hand lunges at the robot faster than the arm may retreat (peak ~1.2 m/s vs 0.25 m/s).
    path = SyntheticHandPath(lunge_every=3.0, lunge_start=3.0, lunge_depth=0.2, lunge_duration=0.5)
    arm, shield, log = _run(cfg, path, seconds=12.0)
    _assert_never_closes_in_inside_stop_zone(cfg, shield, log)


def test_shield_stops_a_policy_that_drives_into_the_hand(cfg):
    # Still hand, within reach, 14 cm to the side of the gripper's starting point.
    still_hand = SyntheticHandPath(center=(0.24, 0.14, 0.22), amplitude=(0.0, 0.0, 0.0), lunge_every=0)
    arm, shield, log = _run(cfg, still_hand, seconds=6.0, controller=RecklessController)
    assert shield.reason_counts["too_close"] > 0
    # The shield stops the arm at the edge of the zone, so it never gets inside it.
    _assert_never_closes_in_inside_stop_zone(cfg, shield, log, require_entry=False)
    closest = _closest_actual(shield, log)
    assert closest > 0.95 * cfg.safety.stop_distance, f"arm got within {closest * 100:.1f} cm of a still hand"
    assert closest < 1.2 * cfg.safety.stop_distance, "reckless policy should get right up to the stop zone"


def test_reckless_policy_never_closes_in_on_a_moving_hand(cfg):
    """A moving hand can still run into a reckless arm (the shield is a protective stop, it
    doesn't dodge; backing off is the controller's job). What the shield guarantees is that
    the arm itself never moves toward the person inside the stop zone."""
    arm, shield, log = _run(cfg, SyntheticHandPath(lunge_every=0), seconds=8.0, controller=RecklessController)
    _assert_never_closes_in_inside_stop_zone(cfg, shield, log, require_entry=True)


def test_reference_tracker_flags_a_blocked_arm():
    tracker = ReferenceTracker(max_tracking_error=np.radians(10))
    q0 = np.zeros(6)
    tracker.reference(q0)
    tracker.commit(q0 + np.radians(5))
    _, fault = tracker.reference(q0)  # arm 5 deg behind: normal lag
    assert not fault
    tracker.commit(q0 + np.radians(20))
    q_ref, fault = tracker.reference(q0)  # arm 20 deg behind: blocked
    assert fault
    np.testing.assert_allclose(q_ref, q0)  # re-synced to where the arm really is
