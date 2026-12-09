"""Safety shield: every motion command passes through here before reaching the arm.

It is deliberately simple, hand-written and unit-tested. Learned policies (RL,
imitation) only *propose* motions; they never bypass this.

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


class SafetyShield:
    def __init__(self, chain: ArmChain, cfg: SafetyConfig, max_joint_speed: float):
        self.chain = chain
        self.cfg = cfg
        self.max_joint_speed = max_joint_speed  # rad/s
        self.margin = np.radians(cfg.joint_limit_margin_deg)
        self.steps = 0
        self.interventions = 0
        self.reason_counts: Counter[str] = Counter()
        # A held object sticking out past the tool point along the gripper axis (m). Its middle and end
        # join the checked points, so a held screwdriver's handle counts, not just the gripper.
        self.held_length = 0.0

    # ----------------------------------------------------------------- public
    def filter(
        self,
        q_current: np.ndarray,
        q_proposed: np.ndarray,
        dt: float,
        human: HumanObservation | None,
        now: float,
    ) -> ShieldDecision:
        q_current = np.asarray(q_current, dtype=float)
        q_proposed = np.asarray(q_proposed, dtype=float)
        reasons: list[str] = []

        # The arm only ever moves along the straight joint-space line from q_current toward
        # the (limit-clamped) target; the rules below only shrink how far along it we go.
        # That keeps every joint arriving together, and means the final command is the
        # only pose we need to verify.

        # 1. Joint limits
        q = self.chain.clamp(q_proposed, self.margin)
        if not np.allclose(q, q_proposed):
            reasons.append("joint_limit")

        # 5 (applied first, it's cheap). Joint speed: scale the whole step, don't clip joints
        # individually (clipping changes the direction of motion).
        max_dq = self.max_joint_speed * dt
        biggest = float(np.max(np.abs(q - q_current)))
        if biggest > max_dq:
            q = q_current + (max_dq / biggest) * (q - q_current)
            reasons.append("joint_speed")

        pts_now = self.arm_points(q_current)
        visible = human is not None and (now - human.timestamp) <= self.cfg.perception_timeout
        unit = allowed_closing = None
        if visible:
            d_now = _min_distance(pts_now, human.points)
            # For each arm point: direction to its nearest human point, and its allowed closing step.
            to_human = human.points[None, :, :] - pts_now[:, None, :]  # (arm, human, 3)
            dist = np.linalg.norm(to_human, axis=-1)
            idx = np.arange(len(pts_now))
            nearest = np.argmin(dist, axis=1)
            d_point = dist[idx, nearest]
            unit = to_human[idx, nearest] / np.maximum(d_point, 1e-9)[:, None]
            allowed_closing = np.array([self.speed_limit_at(d) for d in d_point]) * dt
            speed_limit = self.speed_limit_at(d_now)
            total_limit = self.cfg.max_speed
        else:
            d_now = np.inf
            speed_limit = total_limit = self.cfg.blind_speed
            reasons.append("human_not_visible")

        # 4. Shrink the step until every point respects its speed limits. Joints move points
        # along arcs, so we re-check the actual scaled step with FK instead of assuming linearity.
        scale, q_candidate = 1.0, q
        for _ in range(10):
            disp = self.arm_points(q_candidate) - pts_now
            r_total = float(np.max(np.linalg.norm(disp, axis=1))) / (total_limit * dt)
            r_close = 0.0
            if unit is not None:
                closing = np.maximum(0.0, np.sum(disp * unit, axis=1))
                r_close = float(np.max(closing / allowed_closing))
            ratio = max(r_total, r_close)
            if ratio <= 1.0 + 1e-6:
                break
            tag = "closing_speed" if r_close >= r_total else "speed"
            if tag not in reasons:
                reasons.append(tag)
            scale /= ratio
            q_candidate = q_current + scale * (q - q_current)
        else:  # could not satisfy the limits (should not happen): don't move
            return self._finish(q_current, q_proposed, reasons + ["speed"], d_now, speed_limit)
        q = q_candidate

        # 2 + 3. Verify the exact command we're about to send (not the original proposal:
        # a shortened step along an arc can end up closer to someone than the full step).
        pts_final = self.arm_points(q)
        if self._workspace_violation(pts_final) > self._workspace_violation(pts_now) + 1e-9:
            return self._finish(q_current, q_proposed, reasons + ["workspace"], d_now, 0.0)
        if visible:
            d_final = _min_distance(pts_final, human.points)
            if d_final < self.cfg.stop_distance and d_final < d_now:
                return self._finish(q_current, q_proposed, reasons + ["too_close"], d_now, 0.0)

        return self._finish(q, q_proposed, reasons, d_now, speed_limit)

    def speed_limit_at(self, distance: float) -> float:
        """Allowed closing speed (m/s): min_speed at stop_distance, rising linearly to max_speed at slow_distance."""
        c = self.cfg
        return float(np.interp(distance, [c.stop_distance, c.slow_distance], [c.min_speed, c.max_speed]))

    def arm_points(self, q: np.ndarray) -> np.ndarray:
        """Points used for distance checks: every joint, the tool, the midpoint of every link, and the
        middle and end of a held object."""
        p = self.chain.points(q)
        pts = [p, (p[:-1] + p[1:]) / 2.0]
        if self.held_length > 0.0:
            T = self.chain.fk(q)
            pts.append(T[:3, 3] + np.outer([0.5, 1.0], T[:3, 2]) * self.held_length)
        return np.vstack(pts)

    @property
    def intervention_rate(self) -> float:
        return self.interventions / self.steps if self.steps else 0.0

    # ---------------------------------------------------------------- private
    def _workspace_violation(self, pts: np.ndarray) -> float:
        below = max(0.0, self.cfg.min_z - float(np.min(pts[:, 2])))
        tool_radius = float(np.linalg.norm(pts[self.chain.n, :2]))
        outside = max(0.0, tool_radius - self.cfg.max_radius)
        return below + outside

    def _finish(self, q, q_proposed, reasons, d, speed_limit) -> ShieldDecision:
        intervened = not np.allclose(q, q_proposed, atol=1e-9)
        self.steps += 1
        if intervened:
            self.interventions += 1
            self.reason_counts.update(r for r in reasons if r != "human_not_visible")
        return ShieldDecision(np.asarray(q, dtype=float), intervened, reasons, d, speed_limit)


def _min_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)))
