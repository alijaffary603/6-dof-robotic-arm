"""Goal-conditioned reaching: bring the tool point to a goal anywhere in the work box.

Step 1 of the RL plan, boring on purpose: it proves the whole training-to-hardware pipeline (realistic sim
with randomized physics -> held-out evaluation -> the SAME task class on the real arm through ControlCore)
before anything harder is learned. IK already solves reaching, so the learned policy has to come close to
the IK baseline, not beat it.

Two tasks behind the same interface. Like every task they only PROPOSE: ControlCore still runs the motion
limiter, the states, the fault monitor and the safety shield, which no policy can bypass.
  - IKReach (baseline): solves IK for the goal once, then lets the motion limiter take the arm there.
  - LearnedReach: a policy steps the joints, q_target = q_ref + MAX_LEAD * action, action in [-1, 1]^5.
    Training sets `pending_action` (learning/reach_env.py); deployment passes `policy`.

Cases (start pose + goal) come from seeds: REACH_TRAIN_SEEDS for training, REACH_EVAL_SEEDS held out.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..config import RobotConfig
from ..kinematics import ArmChain, solve_ik
from ..safety import HumanObservation, SafetyShield
from ..skills.handover import Proposal

REACH_TRAIN_SEEDS = range(0, 1_000_000)
REACH_EVAL_SEEDS = range(2_000_000, 2_000_200)

# Where goals may be: in front of the robot, above the table, inside the shield's reach limit (0.45 m).
WORK_BOX = ((0.10, 0.40), (-0.30, 0.30), (0.08, 0.40))  # m: x (toward the person), y (left), z (up)
MAX_RADIUS = 0.40  # m from the base axis
ARM_CLEARANCE = 0.05  # m: every MOVING arm point of a sampled pose at least this high (the base's own points sit lower)
LIMIT_MARGIN_DEG = 10.0  # sampled poses stay this far inside the joint limits
MIN_MOVE = 0.05  # m: a goal at least this far from the start

MAX_LEAD = 0.2  # rad: how far ahead of the reference one action may put a joint target
OBS_SIZE = 17  # goal - tool (3), tool (3), q_ref (5), last action (5), person visible (1)


def _moving_points(chain: ArmChain, shield: SafetyShield) -> np.ndarray:
    """Which of the shield's arm points can change height (the ones in the base and on the shoulder axis can't)."""
    a, b = shield.arm_points(np.zeros(len(chain.lower))), shield.arm_points(np.radians([40.0, 30.0, -60.0, 30.0, 45.0]))
    return np.abs(a[:, 2] - b[:, 2]) > 1e-9


def _valid_pose(cfg: RobotConfig, chain: ArmChain, shield: SafetyShield, moving: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
    lo, hi = np.radians(np.array([j.limits_deg for j in cfg.joints]).T)
    margin = np.radians(LIMIT_MARGIN_DEG)
    (x0, x1), (y0, y1), (z0, z1) = WORK_BOX
    for _ in range(10_000):
        q = rng.uniform(lo + margin, hi - margin)
        p = chain.fk(q)[:3, 3]
        if (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 <= p[2] <= z1 and np.hypot(p[0], p[1]) <= MAX_RADIUS
                and np.min(shield.arm_points(q)[moving, 2]) >= ARM_CLEARANCE):
            return q
    raise RuntimeError("no valid pose found: is the work box reachable?")


class ReachCases:
    """Start pose and goal for a seed, the same every time (independent of anything else)."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.chain = cfg.chain()
        self.shield = SafetyShield(self.chain, cfg.safety, cfg.max_joint_speed)
        self.moving = _moving_points(self.chain, self.shield)

    def case(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        q_start = self.cfg.home.copy() if rng.random() < 0.5 else _valid_pose(self.cfg, self.chain, self.shield, self.moving, rng)
        start = self.chain.fk(q_start)[:3, 3]
        while True:
            goal = self.chain.fk(_valid_pose(self.cfg, self.chain, self.shield, self.moving, rng))[:3, 3]
            if np.linalg.norm(goal - start) >= MIN_MOVE:
                return q_start, goal


def _visible(human: HumanObservation | None, now: float, timeout: float) -> bool:
    return human is not None and now - human.timestamp <= timeout


class IKReach:
    """Baseline: IK once for the goal (position only), then hold that joint target."""

    def __init__(self, chain: ArmChain, goal: np.ndarray | None = None):
        self.chain = chain
        self.goal: np.ndarray | None = None
        self._q_goal: np.ndarray | None = None
        self.failed = False
        if goal is not None:
            self.set_goal(goal)

    def set_goal(self, goal) -> None:
        self.goal = np.asarray(goal, dtype=float)
        self._q_goal, self.failed = None, False

    def propose(self, q_ref: np.ndarray, human: HumanObservation | None, now: float, meas=None) -> Proposal | None:
        if self.goal is None or self.failed:
            return None
        if self._q_goal is None:
            ik = solve_ik(self.chain, self.goal, q_ref, restarts=10, rng=0, max_iterations=200)
            if not ik.success:
                self.failed = True
                return None
            self._q_goal = ik.q
        return Proposal(self._q_goal.copy(), self.goal.copy())


class LearnedReach:
    """A policy steps the joints toward the goal. Same class for training and deployment."""

    def __init__(self, chain: ArmChain, perception_timeout: float, goal: np.ndarray | None = None,
                 policy: Callable[[np.ndarray], np.ndarray] | None = None):
        self.chain = chain
        self.perception_timeout = perception_timeout
        self.policy = policy  # obs -> action in [-1, 1]^5 (deployment); None: use pending_action (training)
        self.pending_action = np.zeros(5)
        self.last_action = np.zeros(5)
        self.goal: np.ndarray | None = None
        if goal is not None:
            self.set_goal(goal)

    def set_goal(self, goal) -> None:
        self.goal = np.asarray(goal, dtype=float)
        self.last_action = np.zeros(5)

    def observation(self, q_ref: np.ndarray, person_visible: bool) -> np.ndarray:
        """What the policy sees: only what the real robot knows (its reference, the goal, whether a person is
        in view, which sets the shield's speed cap). Never the true or measured tool position."""
        tool = self.chain.fk(q_ref)[:3, 3]
        goal = tool if self.goal is None else self.goal
        return np.concatenate([goal - tool, tool, q_ref, self.last_action, [float(person_visible)]]).astype(np.float32)

    def propose(self, q_ref: np.ndarray, human: HumanObservation | None, now: float, meas=None) -> Proposal | None:
        if self.goal is None:
            return None
        if self.policy is not None:
            action = np.asarray(self.policy(self.observation(q_ref, _visible(human, now, self.perception_timeout))),
                                dtype=float)
        else:
            action = self.pending_action
        action = np.clip(action, -1.0, 1.0)
        self.last_action = action
        return Proposal(self.chain.clamp(q_ref + MAX_LEAD * action), self.goal.copy())
