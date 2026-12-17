"""Baseline 2: predictive handover. Same offer as ScriptedHandover, but aimed where the hand WILL be.

The reactive baseline aims at the last observation, which is already camera_latency old, and the arm
needs more time still to get there. This one tracks the palm with a constant-velocity Kalman filter
(per axis), then aims at its prediction for `now + arm_delay`: that covers the observation's age
(camera latency) plus, optionally, the arm's own delay. Extrapolation is capped so a noisy velocity can't throw the target far.

Compared against the reactive baseline on the same seeded eval scenarios (scripts/evaluate.py).
"""

from __future__ import annotations

import numpy as np

from ..kinematics import ArmChain, solve_pointing_ik
from ..safety import HumanObservation
from .handover import Proposal, offer_pose


class ConstantVelocityKalman:
    """Position + velocity per axis; process noise = random acceleration (m/s^2)."""

    def __init__(self, accel_std: float = 0.5, meas_std: float = 0.01):
        self.q, self.r = accel_std**2, meas_std**2
        self.x: np.ndarray | None = None  # (3, 2): [position, velocity] per axis
        self.P: np.ndarray | None = None  # (2, 2), shared by the three axes
        self.t: float | None = None

    def _predict(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        return self.x @ F.T, F @ self.P @ F.T + Q

    def update(self, t: float, z: np.ndarray) -> None:
        z = np.asarray(z, dtype=float)
        if self.x is None:
            self.x = np.column_stack([z, np.zeros(3)])
            self.P = np.diag([self.r, 1.0])
            self.t = t
            return
        if t <= self.t:
            return  # same (or older) observation again
        x, P = self._predict(t - self.t)
        S = P[0, 0] + self.r
        K = P[:, 0] / S
        x = x + np.outer(z - x[:, 0], K)
        P = P - np.outer(K, P[0, :])
        self.x, self.P, self.t = x, P, t

    def position_at(self, t: float, max_ahead: float) -> np.ndarray:
        dt = min(max(t - self.t, 0.0), max_ahead)
        return self.x[:, 0] + self.x[:, 1] * dt

    def reset(self) -> None:
        self.x = self.P = self.t = None


class PredictiveHandover:
    # Defaults tuned on TRAIN scenarios only (accel_std 0.5 m/s^2, arm_delay 0): a twitchier velocity
    # estimate amplified camera noise, and aiming further ahead overshot. See docs/architecture.md, Stage 6.
    def __init__(self, chain: ArmChain, perception_timeout: float, arm_delay: float = 0.0,
                 max_ahead: float = 0.25, max_shift: float = 0.08, standoff: float = 0.12, ik_iterations: int = 30):
        """arm_delay: s from command to the arm getting there (latency + servo lag), on top of the
        observation's age. max_ahead / max_shift cap how far the prediction may reach (s / m)."""
        self.chain, self.perception_timeout, self.arm_delay = chain, perception_timeout, arm_delay
        self.max_ahead, self.max_shift, self.standoff = max_ahead, max_shift, standoff
        self.ik_iterations = ik_iterations
        self.kf = ConstantVelocityKalman()

    def propose(self, q_ref: np.ndarray, hand: HumanObservation | None, now: float, meas=None) -> Proposal | None:
        if hand is None or now - hand.timestamp > self.perception_timeout:
            self.kf.reset()
            return None
        observed = np.asarray(hand.points[0], dtype=float)
        self.kf.update(hand.timestamp, observed)
        predicted = self.kf.position_at(now + self.arm_delay, self.max_ahead)
        shift = predicted - observed
        if np.linalg.norm(shift) > self.max_shift:
            predicted = observed + shift * (self.max_shift / np.linalg.norm(shift))
        target, axis = offer_pose(predicted, self.standoff)
        ik = solve_pointing_ik(self.chain, target, q_ref, axis, max_iterations=self.ik_iterations)
        return Proposal(ik.q, target, ik)
