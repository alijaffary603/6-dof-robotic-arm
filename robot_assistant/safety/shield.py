"""Safety shield: every motion command passes through here before reaching the arm.

It is deliberately simple, hand-written and unit-tested. Learned policies (RL,
imitation) only *propose* motions; they never bypass this. The rules run in C++
(rac::SafetyShield, cpp/src/safety_shield.cpp); this class is the Python face of it. The original
Python implementation is kept as a test oracle in tests/oracle/numpy_shield.py.

Rules (1, 5 and 4 shrink the step; 2 and 3 then verify the exact command sent):
  1. Joint limits    - clamp targets to the limits minus a margin.
  2. Workspace       - refuse moves that push the arm below the table or out of reach.
  3. Stop zone       - inside stop_distance of a person, refuse any move that gets closer.
  4. Closing speed   - the closer a point on the arm is to the person, the slower it may
                       move TOWARD them (min_speed at stop_distance, max_speed at
                       slow_distance). Moving sideways or away is limited only by max_speed.
                       Collision risk comes from closing speed, which is why collaborative
                       robot standards ("speed and separation monitoring") use the speed in
                       the direction of the person. Without this distinction a handover is
                       impossible: the gripper is always near the person, so a plain
                       "slow down near people" rule means it can never keep up with a hand.
                       Lost sight of the person -> every point crawls at blind_speed.
  5. Joint speed     - per-joint speed cap, protects servos and gears.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .. import _core
from ..config import SafetyConfig
from ..kinematics import ArmChain


@dataclass
class HumanObservation:
    """Tracked points on a person (e.g. palm center, fingertips), world frame, meters."""

    points: np.ndarray  # shape (k, 3)
    timestamp: float  # seconds, same clock as `now` passed to the shield

    def __post_init__(self):
        self.points = np.atleast_2d(np.asarray(self.points, dtype=float))


@dataclass
class ShieldDecision:
    q: np.ndarray  # the joint target that is safe to send
    intervened: bool  # True if q differs from what was proposed
    reasons: list[str] = field(default_factory=list)
    min_distance: float = np.inf  # m, arm to nearest human point (inf if nobody visible)
    speed_limit: float = 0.0  # m/s that applied this step


def shield_config(cfg: SafetyConfig, max_joint_speed: float) -> _core.ShieldConfig:
    c = _core.ShieldConfig()
    c.stop_distance, c.slow_distance = cfg.stop_distance, cfg.slow_distance
    c.max_speed, c.min_speed, c.blind_speed = cfg.max_speed, cfg.min_speed, cfg.blind_speed
    c.perception_timeout, c.joint_limit_margin = cfg.perception_timeout, float(np.radians(cfg.joint_limit_margin_deg))
    c.min_z, c.max_radius, c.max_joint_speed = cfg.min_z, cfg.max_radius, max_joint_speed
    c.sweep_checks, c.person_radius, c.person_speed = cfg.sweep_checks, cfg.person_radius, cfg.person_speed
    return c


class SafetyShield:
    def __init__(self, chain: ArmChain, cfg: SafetyConfig, max_joint_speed: float, _cpp=None):
        """_cpp: wrap an existing C++ shield (e.g. the one inside rac::ControlCore) instead of making one."""
        self.chain = chain
        self.cfg = cfg
        self.max_joint_speed = max_joint_speed  # rad/s
        self.margin = np.radians(cfg.joint_limit_margin_deg)
        self._shield = _cpp if _cpp is not None else _core.SafetyShield(chain._model, shield_config(cfg, max_joint_speed))
        self.steps = 0
        self.interventions = 0
        self.reason_counts: Counter[str] = Counter()

    @property
    def held_length(self) -> float:
        """A held object sticking out past the tool point along the gripper axis (m). Its middle and end
        join the checked points, so a held screwdriver's handle counts, not just the gripper."""
        return self._shield.held_length

    @held_length.setter
    def held_length(self, length: float) -> None:
        self._shield.held_length = float(length)

    def filter(self, q_current: np.ndarray, q_proposed: np.ndarray, dt: float, human: HumanObservation | None,
               now: float) -> ShieldDecision:
        points = None if human is None else human.points
        stamp = 0.0 if human is None else human.timestamp
        d = self._shield.filter(np.asarray(q_current, dtype=float), np.asarray(q_proposed, dtype=float), dt,
                                points, stamp, now)
        decision = ShieldDecision(np.asarray(d.q), d.intervened, list(d.reasons), d.min_distance, d.speed_limit)
        self.steps += 1
        if decision.intervened:
            self.interventions += 1
            self.reason_counts.update(r for r in decision.reasons if r != "human_not_visible")
        return decision

    def speed_limit_at(self, distance: float) -> float:
        """Allowed closing speed (m/s): min_speed at stop_distance, rising linearly to max_speed at slow_distance."""
        return self._shield.speed_limit_at(distance)

    def arm_points(self, q: np.ndarray) -> np.ndarray:
        """Points used for distance checks: every joint, the tool, the midpoint of every link, and the
        middle and end of a held object."""
        return np.asarray(self._shield.arm_points(np.asarray(q, dtype=float)))

    @property
    def intervention_rate(self) -> float:
        return self.interventions / self.steps if self.steps else 0.0
