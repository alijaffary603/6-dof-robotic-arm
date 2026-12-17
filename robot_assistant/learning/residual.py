"""Baseline 3: a learned RESIDUAL on top of the predictive controller.

The predictive controller (baseline 2) picks an offer point from its Kalman-filter prediction of the
palm. A small policy network adds a correction of at most `max_offset` (3 cm) to that point; IK turns
it into joint targets; then, like every task, it goes through ControlCore: motion limiter, robot states,
fault monitor, and the safety shield, which the policy can never bypass. Starting from a working
controller and learning only corrections is far more sample-efficient, and far safer, than learning the
whole behavior from scratch.

The same class serves training (robot_assistant/learning/env.py sets `pending_action` every tick) and
deployment (`policy` set: it computes the action itself from `observation()`).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..kinematics import ArmChain, solve_pointing_ik
from ..safety import HumanObservation
from ..skills.handover import Proposal, offer_pose
from ..skills.predictive import PredictiveHandover

OBS_SIZE = 25


class ResidualHandover(PredictiveHandover):
    def __init__(self, chain: ArmChain, perception_timeout: float, max_offset: float = 0.03,
                 policy: Callable[[np.ndarray], np.ndarray] | None = None, **kwargs):
        super().__init__(chain, perception_timeout, **kwargs)
        self.max_offset = max_offset
        self.policy = policy  # obs -> action in [-1, 1]^3 (deployment); None: use pending_action (training)
        self.pending_action = np.zeros(3)
        self.last_action = np.zeros(3)

    def reset(self) -> None:
        self.kf.reset()
        self.pending_action = np.zeros(3)
        self.last_action = np.zeros(3)

    def observation(self, q_ref: np.ndarray, hand: HumanObservation | None, now: float) -> np.ndarray:
        """What the policy sees: only what the real robot knows (no ground truth)."""
        tool = self.chain.fk(q_ref)[:3, 3]
        visible = hand is not None and now - hand.timestamp <= self.perception_timeout and self.kf.x is not None
        if visible:
            palm = np.asarray(hand.points[0], dtype=float)
            predicted = self.kf.position_at(now + self.arm_delay, self.max_ahead)
            velocity = self.kf.x[:, 1]
            base_target, _ = offer_pose(predicted, self.standoff)
            age = now - hand.timestamp
        else:
            palm = predicted = base_target = tool
            velocity = np.zeros(3)
            age = self.perception_timeout
        obs = np.concatenate([
            palm - tool, velocity, predicted - palm, base_target - tool, tool, q_ref,
            [age / self.perception_timeout, float(visible)], self.last_action,
        ])
        return obs.astype(np.float32)

    def propose(self, q_ref: np.ndarray, hand: HumanObservation | None, now: float, meas=None) -> Proposal | None:
        if hand is None or now - hand.timestamp > self.perception_timeout:
            self.kf.reset()
            return None
        # The policy's inputs are built BEFORE the filter takes in this observation: that is exactly what
        # the training environment shows it (it builds them between ticks), so training and deployment match.
        obs = self.observation(q_ref, hand, now) if self.policy is not None else None
        observed = np.asarray(hand.points[0], dtype=float)
        self.kf.update(hand.timestamp, observed)
        predicted = self.kf.position_at(now + self.arm_delay, self.max_ahead)
        shift = predicted - observed
        if np.linalg.norm(shift) > self.max_shift:
            predicted = observed + shift * (self.max_shift / np.linalg.norm(shift))
        base_target, axis = offer_pose(predicted, self.standoff)
        if self.policy is not None:
            action = np.asarray(self.policy(obs), dtype=float)
        else:
            action = self.pending_action
        action = np.clip(action, -1.0, 1.0)
        self.last_action = action
        target = base_target + self.max_offset * action
        ik = solve_pointing_ik(self.chain, target, q_ref, axis, max_iterations=self.ik_iterations)
        return Proposal(ik.q, target, ik)


def load_policy(path: str):
    """A trained Stable-Baselines3 policy as a plain obs -> action function (deterministic)."""
    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]
