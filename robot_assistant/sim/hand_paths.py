"""Simulated human hand motion for testing handovers in MuJoCo.

SyntheticHandPath: a hand drifting in a figure-8 that sometimes lunges toward
the robot (to exercise the safety shield). Later, RecordedHandPath will replay
real hand motion captured with scripts/hand_tracking_demo.py --record, so the RL
policy trains on how people actually move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticHandPath:
    center: tuple[float, float, float] = (0.34, 0.0, 0.22)
    amplitude: tuple[float, float, float] = (0.03, 0.10, 0.05)
    period: float = 8.0  # s for one figure-8
    lunge_every: float = 6.0  # s between lunges (0 disables)
    lunge_start: float = 4.0  # s, time of the first lunge
    lunge_depth: float = 0.14  # m toward the robot
    lunge_duration: float = 0.8  # s

    def position(self, t: float) -> np.ndarray:
        w = 2.0 * np.pi / self.period
        ax, ay, az = self.amplitude
        p = np.array(self.center, dtype=float) + np.array(
            [ax * np.sin(2 * w * t), ay * np.sin(w * t), az * np.sin(2 * w * t + 0.5)]
        )
        if self.lunge_every > 0 and t >= self.lunge_start:
            phase = (t - self.lunge_start) % self.lunge_every
            if phase < self.lunge_duration:
                radial = np.array([p[0], p[1], 0.0])
                radial /= np.linalg.norm(radial)
                p -= self.lunge_depth * np.sin(np.pi * phase / self.lunge_duration) * radial
        return p
