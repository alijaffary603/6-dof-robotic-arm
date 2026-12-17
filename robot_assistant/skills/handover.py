"""Scripted handover controller: the BASELINE the RL policy will be compared against.

Strategy: hold the gripper a fixed `standoff` in front of the person's palm,
pointing at it, and let the person take the last step. The robot never pushes
an object into someone's hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..kinematics import ArmChain, IKResult, solve_pointing_ik
from ..safety import HumanObservation, SafetyShield, ShieldDecision


def offer_pose(palm: np.ndarray, standoff: float, base: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Where to put the gripper to offer an object to a palm.

    Returns (position, approach_axis): `standoff` meters back from the palm toward
    the robot base, with the gripper pointing horizontally at the palm.
    """
    base = np.zeros(3) if base is None else np.asarray(base, dtype=float)
    radial = np.asarray(palm, dtype=float)[:2] - base[:2]
    norm = np.linalg.norm(radial)
    radial = np.array([1.0, 0.0]) if norm < 1e-6 else radial / norm
    axis = np.array([radial[0], radial[1], 0.0])
    return np.asarray(palm, dtype=float) - standoff * axis, axis


@dataclass
class Proposal:
    """What a task wants this tick. The control core smooths it and the shield verifies it."""

    q_target: np.ndarray
    target_position: np.ndarray | None = None  # where the task wants the tool (for logs and markers)
    ik: IKResult | None = None
    gripper: float | None = None  # 0 closed .. 1 open; None = leave it where it is


@dataclass
class HandoverStep:
    q_command: np.ndarray  # send this to the arm
    q_reference: np.ndarray  # the reference the step started from
    target_position: np.ndarray | None
    ik: IKResult | None
    shield: ShieldDecision
    tracking_fault: bool = False  # measured arm fell far behind the reference (blocked? stalled?)


class ReferenceTracker:
    """Keeps the joint REFERENCE trajectory: the chain of commands we've sent.

    Why not just start each step from the measured joints? Servos sag a little under
    gravity. If every small, safety-limited step starts from the sagging measurement,
    commands land below where the arm needs to be and it slowly droops away. Stepping
    from the last command instead lets the servo's own controller handle tracking.

    If the measurement falls too far behind (arm blocked by something, servo stalled),
    we re-sync to the measurement and flag a fault instead of pushing harder.
    """

    def __init__(self, max_tracking_error: float = np.radians(10.0)):
        self.max_tracking_error = max_tracking_error
        self.q_ref: np.ndarray | None = None

    def reset(self, q: np.ndarray | None = None) -> None:
        self.q_ref = None if q is None else np.asarray(q, dtype=float).copy()

    def reference(self, q_measured: np.ndarray) -> tuple[np.ndarray, bool]:
        q_measured = np.asarray(q_measured, dtype=float)
        if self.q_ref is None:
            self.q_ref = q_measured.copy()
            return self.q_ref.copy(), False
        if np.max(np.abs(q_measured - self.q_ref)) > self.max_tracking_error:
            self.q_ref = q_measured.copy()
            return self.q_ref.copy(), True
        return self.q_ref.copy(), False

    def commit(self, q_command: np.ndarray) -> None:
        self.q_ref = np.asarray(q_command, dtype=float).copy()


class ScriptedHandover:
    """Two ways to use it:
    - propose(): the task alone, for robot_assistant.control.ControlCore (limiter, faults, states, shield).
    - step(): task + shield in one call, the original standalone loop (sim tests, RL environment).
    """

    def __init__(self, chain: ArmChain, shield: SafetyShield | None = None, standoff: float = 0.12,
                 ik_iterations: int = 30, perception_timeout: float | None = None):
        if shield is None and perception_timeout is None:
            raise ValueError("pass a shield (for step()) or a perception_timeout (for propose())")
        self.chain = chain
        self.shield = shield
        self.standoff = standoff
        self.ik_iterations = ik_iterations
        self.perception_timeout = perception_timeout if perception_timeout is not None else shield.cfg.perception_timeout
        self.tracker = ReferenceTracker()

    def reset(self, q: np.ndarray | None = None) -> None:
        self.tracker.reset(q)

    def propose(self, q_ref: np.ndarray, hand: HumanObservation | None, now: float, meas=None) -> Proposal | None:
        """Joint target that offers the gripper to the palm, or None if nobody is visible (hold)."""
        if hand is None or now - hand.timestamp > self.perception_timeout:
            return None
        target, axis = offer_pose(hand.points[0], self.standoff)
        # Seed IK with the reference so consecutive solutions stay close (smooth tracking).
        ik = solve_pointing_ik(self.chain, target, q_ref, axis, max_iterations=self.ik_iterations)
        # Even an unconverged IK result moves toward the target; later stages bound the step.
        return Proposal(ik.q, target, ik)

    def step(self, q_measured: np.ndarray, hand: HumanObservation | None, now: float, dt: float) -> HandoverStep:
        """One control tick. hand.points[0] must be the palm center."""
        if self.shield is None:
            raise ValueError("step() needs a shield")
        q_ref, fault = self.tracker.reference(q_measured)
        proposal = self.propose(q_ref, hand, now)
        # Nobody to hand to: hold still (the shield still runs, e.g. for joint limits).
        q_target = q_ref if proposal is None else proposal.q_target
        decision = self.shield.filter(q_ref, q_target, dt, hand, now)
        self.tracker.commit(decision.q)
        if proposal is None:
            return HandoverStep(decision.q, q_ref, None, None, decision, fault)
        return HandoverStep(decision.q, q_ref, proposal.target_position, proposal.ik, decision, fault)
