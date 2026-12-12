"""Gymnasium environment for the goal-conditioned reach policy (learning/reach.py), in the realistic sim.

Each episode:
  - a TRAINING case: start pose + goal from a seed in REACH_TRAIN_SEEDS (validation cases only when asked for by
    seed; held-out seeds are refused),
  - domain randomization: every assumed realism parameter scaled by a random factor in [0.5, 1.5],
  - who the shield sees: nobody (it caps the arm at the blind crawl, 5 cm/s, as on the real arm's first
    moves) or a person far away (full speed). The policy is told which (it is known on the real arm too),
  - the full stack: ControlCore (limiter, states, faults, shield) around LearnedReach.

Action: a tool step in [-1, 1]^3 (x MAX_STEP m ahead of the tool), turned into joint targets by a small IK step.
Reward (per tick): minus the TRUE tool's distance to the goal (normalized by 10 cm), +1 while within 1 cm,
minus a small cost on jerky actions, minus 1 for every tick the shield had to refuse a move (the table, the reach
limit, a joint limit, a person: not its ordinary speed cap), minus 2 for every tick in Fault. Episodes never end
early, so a fault can't save the policy the rest of the episode's costs (the residual policy's reward bug).
(Without the refusal cost, run 5 moved the tool in straight lines and leaned on the shield: ~10 refusals per
episode, stuck wherever the table or a joint limit blocked the straight path.)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from ..config import RobotConfig, load_config
from ..control import ControlCore, RobotEvent, RobotState
from ..safety import HumanObservation
from ..sim.realism import RealisticSimArm, Realism
from .env import randomized_realism
from .reach import ACTION_SIZE, OBS_SIZE, REACH_TRAIN_SEEDS, REACH_VAL_SEEDS, LearnedReach, ReachCases

DT = 0.02
EPISODE_TICKS = 600  # 12 s: long enough for the longest goal at the blind crawl
SUCCESS = 0.01  # m
FAR_PERSON = (-0.70, 0.0, 0.30)  # m: in view but far outside slow_distance, so the shield allows full speed
PERSON_MODES = ("none", "far")


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: RobotConfig | None = None, randomize: bool = True, seeds=REACH_TRAIN_SEEDS):
        self.cfg = cfg or load_config()
        self.randomize = randomize
        self.seeds = seeds
        self.cases = ReachCases(self.cfg)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32)
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        case = int(options["case"]) if "case" in options else int(self._rng.integers(self.seeds.start, self.seeds.stop))
        if case not in REACH_TRAIN_SEEDS and case not in REACH_VAL_SEEDS:
            raise ValueError(f"case {case} is not a training case: held-out cases stay unseen")
        self.person = options.get("person") or str(self._rng.choice(PERSON_MODES))
        q_start, self.goal = self.cases.case(case)
        self.realism = randomized_realism(self._rng) if self.randomize else Realism()
        self.arm = RealisticSimArm(self.cfg, self.realism, seed=case)
        self.arm.reset(q_start)
        self.task = LearnedReach(self.arm.chain, self.cfg.safety.perception_timeout)
        self.core = ControlCore(self.cfg, self.arm.chain, self.task, DT)
        self.core.request(RobotEvent.ENABLE)
        self.core.request(RobotEvent.START)
        for _ in range(25):  # come up to Active and settle (0.5 s), holding the start pose
            self._tick()
        assert self.core.state == RobotState.ACTIVE
        self.task.set_goal(self.goal)
        self.ticks = 0
        return self._obs(), {"case": case, "person": self.person}

    def human(self, now: float) -> HumanObservation | None:
        return None if self.person == "none" else HumanObservation(points=[FAR_PERSON], timestamp=now)

    def _obs(self) -> np.ndarray:
        # What the deployed task will compute at the next tick: same reference, same person-in-view flag.
        return self.task.observation(self.core.q_ref, self.person != "none")

    def _tick(self):
        now = self.arm.time
        out = self.core.update(now, self.arm.measure(now), self.human(now))
        self.arm.set_torque(out.torque)
        self.arm.command(out.q_command)
        self.arm.advance(DT)
        return out

    def tool_error(self) -> float:
        """Ground truth (the sim's true joints), used for the reward and the metrics only."""
        return float(np.linalg.norm(self.arm.chain.fk(self.arm.joint_positions())[:3, 3] - self.goal))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        previous = self.task.last_action.copy()
        self.task.pending_action = action
        out = self._tick()
        self.ticks += 1
        error = self.tool_error()
        faulted = self.core.state == RobotState.FAULT
        refused = refusal(out)
        reward = -error / 0.10 + 1.0 * (error < SUCCESS) - 0.05 * float(np.sum((action - previous) ** 2)) \
            - 1.0 * refused - 2.0 * faulted
        info = {"error": error, "success": error < SUCCESS, "faulted": faulted, "refused": refused,
                "shield": bool(out.shield is not None and out.shield.intervened)}
        return self._obs(), float(reward), False, self.ticks >= EPISODE_TICKS, info


def refusal(out) -> bool:
    """The shield refused (part of) a move: the table, the reach limit, a joint limit or a person. Not its
    ordinary speed caps (`speed`; `human_not_visible` is the blind crawl)."""
    return bool(out.shield is not None and set(out.shield.reasons) - {"human_not_visible", "speed"})


def validate(policy, cfg: RobotConfig | None = None, n: int = 60) -> dict:
    """The deterministic policy on the first n VALIDATION cases, nominal physics, both person modes: for picking a
    checkpoint during training. (The held-out cases are only for scripts/evaluate_reach.py, once.)"""
    env = ReachEnv(cfg, randomize=False)
    finals = []
    for case in REACH_VAL_SEEDS[:n]:
        for person in PERSON_MODES:
            obs, _ = env.reset(seed=case, options={"case": case, "person": person})
            for _ in range(EPISODE_TICKS):
                obs, *_ = env.step(policy(obs))
            finals.append(env.tool_error())
    f = np.array(finals)
    return {"success_pct": float(100 * np.mean(f < SUCCESS)), "final_error_median_cm": float(100 * np.median(f))}
