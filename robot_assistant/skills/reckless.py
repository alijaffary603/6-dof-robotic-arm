"""A deliberately unsafe controller, for testing and demonstrating the safety shield."""

from __future__ import annotations

import numpy as np

from ..kinematics import ArmChain, solve_ik
from ..safety import HumanObservation, SafetyShield
from .handover import HandoverStep, ReferenceTracker


class RecklessController:
    """Stand-in for a badly trained RL policy: every tick, 'move the gripper 2 cm toward the palm'.

    That's the same kind of action the RL environment will use (small gripper moves through IK).
    """

    def __init__(self, chain: ArmChain, shield: SafetyShield):
        self.chain, self.shield = chain, shield
        self.tracker = ReferenceTracker()

    def step(self, q_measured: np.ndarray, hand: HumanObservation, now: float, dt: float) -> HandoverStep:
        q_ref, fault = self.tracker.reference(q_measured)
        tool = self.chain.fk(q_ref)[:3, 3]
        to_palm = hand.points[0] - tool
        target = tool + 0.02 * to_palm / np.linalg.norm(to_palm)
        ik = solve_ik(self.chain, target, q_ref, max_iterations=30)
        decision = self.shield.filter(q_ref, ik.q, dt, hand, now)
        self.tracker.commit(decision.q)
        return HandoverStep(decision.q, q_ref, target, ik, decision, fault)
