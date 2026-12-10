"""Gymnasium environment for training the residual handover policy in the realistic simulation.

Each episode:
  - a TRAINING scenario (hand path from a train seed; eval seeds are never used here),
  - domain randomization: every realism parameter (latencies, friction, damping, backlash, encoder
    noise, camera latency / drops / noise) scaled by a random factor in [0.5, 1.5], because most are
    still assumed. The policy has to cope with the whole range instead of one guess.
  - the full stack: ControlCore (limiter, states, faults, safety shield) around ResidualHandover.

Action: a correction to the predictive controller's offer point, in [-1, 1]^3 (x max_offset = 3 cm).
Reward (per tick): minus the distance between the gripper and where it SHOULD be for the hand's true
position (the same ground truth scripts/evaluate.py scores), normalized by 5 cm; minus a small cost on
large or jerky corrections; minus a penalty whenever the shield had to refuse a move toward the person;
and a fault (which ends the episode) costs more than all the ticks it would have saved.
The policy only sees what the real robot knows (camera observation, Kalman filter, joint reference);
the ground truth is used only in the reward.
"""

from __future__ import annotations

import dataclasses

import gymnasium as gym
import numpy as np

from ..config import RobotConfig, load_config
from ..control import ControlCore, RobotEvent, RobotState
from ..sim.realism import CameraModel, Param, RealisticSimArm, Realism
from ..sim.scenarios import TRAIN_SEEDS, make_scenario
from ..skills.handover import offer_pose
from .residual import OBS_SIZE, ResidualHandover

DT = 0.02
EPISODE_TICKS = 500  # 10 s


def randomized_realism(rng: np.random.Generator, spread: float = 0.5) -> Realism:
    base = Realism()
    changes = {}
    for name in Realism.__dataclass_fields__:
        p = getattr(base, name)
        if name == "encoder_step":  # a datasheet fact, not a guess
            continue
        changes[name] = Param(p.value * rng.uniform(1 - spread, 1 + spread), p.source, p.note)
    return dataclasses.replace(base, **changes)


class HandoverResidualEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: RobotConfig | None = None, randomize: bool = True, seeds=TRAIN_SEEDS):
        self.cfg = cfg or load_config()
        self.randomize = randomize
        self.seeds = list(seeds)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        scenario_seed = int(options["scenario"]) if "scenario" in options else int(self._rng.choice(self.seeds))
        if scenario_seed not in TRAIN_SEEDS:
            raise ValueError(f"scenario {scenario_seed} is not a training scenario: eval scenarios stay unseen")
        self.scenario = make_scenario(scenario_seed)
        self.realism = randomized_realism(self._rng) if self.randomize else Realism()
        self.arm = RealisticSimArm(self.cfg, self.realism, seed=scenario_seed)
        self.camera = CameraModel(self.realism, seed=scenario_seed)
        self.task = ResidualHandover(self.arm.chain, perception_timeout=self.cfg.safety.perception_timeout)
        self.core = ControlCore(self.cfg, self.arm.chain, self.task, DT)
        self.core.request(RobotEvent.ENABLE)
        self.core.request(RobotEvent.START)
        self.ticks = 0
        self.hand = self.camera.observe(self.arm.time, self.scenario.path.position)
        for _ in range(25):  # come up to Active and settle on the hand (0.5 s) before the policy acts
            self._tick()
        assert self.core.state == RobotState.ACTIVE
        return self.task.observation(self.core.q_ref, self.hand, self.arm.time), {"scenario": scenario_seed}

    def _tick(self):
        now = self.arm.time
        out = self.core.update(now, self.arm.measure(now), self.hand)
        self.arm.set_torque(out.torque)
        self.arm.command(out.q_command)
        self.arm.advance(DT)
        self.hand = self.camera.observe(self.arm.time, self.scenario.path.position)
        return out

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        previous = self.task.last_action.copy()
        self.task.pending_action = action
        out = self._tick()
        self.ticks += 1
        true_palm = self.scenario.path.position(self.arm.time)
        ideal, _ = offer_pose(true_palm, self.task.standoff)
        error = float(np.linalg.norm(self.arm.chain.fk(self.arm.joint_positions())[:3, 3] - ideal))
        refused = out.shield is not None and "too_close" in out.shield.reasons
        reward = -error / 0.05 - 0.2 * float(action @ action) - 0.2 * float(np.sum((action - previous) ** 2)) \
            - 1.0 * refused
        obs = self.task.observation(self.core.q_ref, self.hand, self.arm.time)
        faulted = self.core.state == RobotState.FAULT
        if faulted:
            # Ending the episode early must never pay: every tick's reward is negative, so without this a
            # fault would SAVE the policy the rest of the episode's costs. Charge more than any remaining
            # stretch of ticks could cost (2 per tick is worse than a realistic tick ever is).
            reward -= 2.0 * (EPISODE_TICKS - self.ticks + 1)
        truncated = self.ticks >= EPISODE_TICKS
        info = {"error": error, "refused": refused}
        return obs, float(reward), faulted, truncated, info
