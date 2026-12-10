"""Seeded, repeatable evaluation scenarios: the same seed gives bit-identical results.

A scenario = a hand trajectory (drawn from a seed) + the realistic sim (latency, backlash, friction,
noise, camera latency and drops). TRAIN and EVAL scenarios come from different seed ranges AND different
distributions (eval hands move faster and lunge more), so a learned controller can't be tuned on the
evaluation set by accident. Every controller is compared on the same eval seeds (scripts/evaluate.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import RobotConfig
from ..control import ControlCore, RobotEvent
from ..skills import ScriptedHandover
from ..skills.handover import offer_pose
from ..skills.predictive import PredictiveHandover
from .hand_paths import SyntheticHandPath
from .realism import CameraModel, RealisticSimArm, Realism

DT = 0.02
TRAIN_SEEDS = range(0, 10_000)
EVAL_SEEDS = range(1_000_000, 1_000_100)


@dataclass(frozen=True)
class Scenario:
    seed: int
    split: str
    path: SyntheticHandPath
    seconds: float = 15.0


def make_scenario(seed: int) -> Scenario:
    if seed in TRAIN_SEEDS:
        split = "train"
    elif seed in EVAL_SEEDS:
        split = "eval"
    else:
        raise ValueError(f"seed {seed} is in neither the train nor the eval range")
    rng = np.random.default_rng(seed)
    hard = split == "eval"
    center = (rng.uniform(0.40, 0.48), rng.uniform(-0.08, 0.08), rng.uniform(0.20, 0.30))
    amplitude = tuple(rng.uniform(0.0, a) for a in ((0.04, 0.12, 0.06) if hard else (0.03, 0.10, 0.05)))
    path = SyntheticHandPath(center=center, amplitude=amplitude, period=rng.uniform(5.0, 9.0) / (1.3 if hard else 1.0),
                             lunge_every=rng.choice([0.0, 4.0, 6.0] if hard else [0.0, 0.0, 6.0]),
                             lunge_start=rng.uniform(3.0, 5.0), lunge_depth=rng.uniform(0.10, 0.20),
                             lunge_duration=rng.uniform(0.5, 0.8))
    return Scenario(seed, split, path)


CONTROLLERS = ("follow", "predictive", "residual")
POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "residual_ppo.zip"


@lru_cache(maxsize=4)
def _policy(path: str):
    from ..learning.residual import load_policy

    return load_policy(path)


def available_controllers() -> tuple[str, ...]:
    """The learned one only once it has been trained (scripts/train_rl.py)."""
    return CONTROLLERS if POLICY_PATH.exists() else CONTROLLERS[:2]


def make_controller(name: str, cfg: RobotConfig, chain):
    if name == "follow":
        return ScriptedHandover(chain, perception_timeout=cfg.safety.perception_timeout)
    if name == "predictive":
        return PredictiveHandover(chain, perception_timeout=cfg.safety.perception_timeout)
    if name == "residual":
        from ..learning.residual import ResidualHandover

        if not POLICY_PATH.exists():
            raise FileNotFoundError(f"{POLICY_PATH} not found: run scripts/train_rl.py first")
        return ResidualHandover(chain, perception_timeout=cfg.safety.perception_timeout,
                                policy=_policy(str(POLICY_PATH)))
    raise ValueError(f"unknown controller {name!r}; choose from {CONTROLLERS}")


def run_scenario(cfg: RobotConfig, scenario: Scenario, controller: str = "follow",
                 realism: Realism = Realism()) -> dict[str, float]:
    """Run one scenario closed-loop and return its metrics."""
    arm = RealisticSimArm(cfg, realism, seed=scenario.seed)
    camera = CameraModel(realism, seed=scenario.seed)
    task = make_controller(controller, cfg, arm.chain)
    core = ControlCore(cfg, arm.chain, task, DT)
    core.request(RobotEvent.ENABLE)
    core.request(RobotEvent.START)
    errors, commands, min_sep, interventions, too_close, faults, ticks = [], [], np.inf, 0, 0, 0, 0
    while arm.time < scenario.seconds - 1e-9:
        now = arm.time
        human = camera.observe(now, scenario.path.position)
        out = core.update(now, arm.measure(now), human)
        arm.set_torque(out.torque)
        arm.command(out.q_command, gripper=out.gripper)
        arm.advance(DT)
        ticks += 1
        commands.append(out.q_command)
        true_palm = scenario.path.position(arm.time)
        min_sep = min(min_sep, float(np.min(np.linalg.norm(core.shield.arm_points(arm.joint_positions()) - true_palm,
                                                           axis=1))))
        if out.shield is not None:
            interventions += out.shield.intervened
            too_close += "too_close" in out.shield.reasons
        faults += out.faults.any()
        if now > 3.0:
            # Ground truth, the same for every controller: where the gripper SHOULD be for the hand's
            # TRUE position right now (not the controller's own, possibly stale or predicted, target).
            ideal, _ = offer_pose(true_palm, task.standoff)
            errors.append(float(np.linalg.norm(arm.chain.fk(arm.joint_positions())[:3, 3] - ideal)))
    c = np.array(commands)
    jerk = np.diff(c, n=3, axis=0) / DT**3 if len(c) > 3 else np.zeros((1, 1))
    e = np.array(errors) if errors else np.array([np.nan])
    return {
        "error_vs_true_hand_mean_cm": float(np.mean(e) * 100),
        "error_vs_true_hand_p95_cm": float(np.percentile(e, 95) * 100),
        "within_2cm_pct": float(np.mean(e < 0.02) * 100),
        "min_separation_cm": float(min_sep * 100),
        "shield_intervention_pct": 100.0 * interventions / ticks,
        "too_close_ticks": float(too_close),
        "fault_ticks": float(faults),
        "jerk_p99": float(np.percentile(np.abs(jerk), 99)),
    }
