"""Train a policy with PPO on many parallel simulations.

    .venv/bin/python scripts/train_rl.py                       # residual handover policy, 3M steps, 8 sims
    .venv/bin/python scripts/train_rl.py --task reach --steps 5000000   # goal-conditioned reaching (RL step 1)
    .venv/bin/python scripts/train_rl.py --steps 500000 --envs 4

Needs: pip install -e ".[rl]" (PyTorch + Stable-Baselines3). Trains only on TRAINING scenarios/cases with
randomized physics. residual (baseline 3, robot_assistant/learning/env.py): writes data/models/residual_ppo.zip,
then compare the three controllers with scripts/evaluate.py. reach (robot_assistant/learning/reach_env.py):
writes data/models/reach_ppo.zip, then compare with the IK baseline: scripts/evaluate_reach.py.
Learning curves go to data/videos/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from robot_assistant.config import PROJECT_ROOT

TASKS = {
    # name: (model file, learning curve, curve title, PPO settings)
    "residual": (PROJECT_ROOT / "data" / "models" / "residual_ppo.zip", PROJECT_ROOT / "data" / "videos" / "rl_learning_curve.png",
                 "Residual PPO on the realistic sim (training scenarios, randomized physics)",
                 # Start nearly silent (exploration std ~0.14, i.e. +-4 mm): the policy begins as the predictive
                 # controller and learns small corrections. The default std of 1 (+-3 cm of random offset) cost
                 # more than it could ever win back, and the first run ended worse than doing nothing.
                 {"gamma": 0.98, "policy_kwargs": {"net_arch": [64, 64], "log_std_init": -2.0}}),
    "reach": (PROJECT_ROOT / "data" / "models" / "reach_ppo.zip", PROJECT_ROOT / "data" / "videos" / "reach_learning_curve.png",
              "Goal-conditioned reach PPO on the realistic sim (training cases, randomized physics)",
              # Learned from scratch (no controller underneath), so it explores more: std ~0.37 of a 0.2 rad step.
              {"gamma": 0.99, "policy_kwargs": {"net_arch": [128, 128], "log_std_init": -1.0}}),
}


def make_env(rank: int, seed: int, task: str):
    def thunk():
        if task == "reach":
            from robot_assistant.learning.reach_env import ReachEnv

            env = ReachEnv()
        else:
            from robot_assistant.learning.env import HandoverResidualEnv

            env = HandoverResidualEnv()
        env.reset(seed=seed + rank)
        return env
    return thunk


def plot_curve(rows: list[tuple[int, float, float]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, ret, err = (np.array(c) for c in zip(*rows))
    k = max(1, len(steps) // 60)
    smooth = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")  # noqa: E731
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(steps[k - 1:] / 1e6, smooth(ret))
    ax[0].set_ylabel("episode return")
    ax[0].set_title(title)
    ax[1].plot(steps[k - 1:] / 1e6, smooth(err) * 100)
    ax[1].set_ylabel("mean error vs ground truth (cm)")
    ax[1].set_xlabel("environment steps (millions)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", choices=sorted(TASKS), default="residual")
    args = ap.parse_args()
    MODEL, CURVE, title, settings = TASKS[args.task]

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    class Curve(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rows, self._err = [], []

        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                self._err.append(info["error"])
                if "episode" in info:
                    self.rows.append((self.num_timesteps, info["episode"]["r"], float(np.mean(self._err))))
                    self._err = []
            return True

    env = VecMonitor(SubprocVecEnv([make_env(i, args.seed * 1000, args.task) for i in range(args.envs)]))
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=4096, n_epochs=5, learning_rate=3e-4,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=args.seed, device="cpu", verbose=0, **settings)
    curve = Curve()
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.steps, callback=curve, progress_bar=False)
    took = time.perf_counter() - t0
    env.close()
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL)
    plot_curve(curve.rows, CURVE, title)
    first, last = curve.rows[: max(1, len(curve.rows) // 20)], curve.rows[-max(1, len(curve.rows) // 20):]
    print(f"{args.steps:,} steps on {args.envs} parallel sims in {took / 60:.1f} min "
          f"({args.steps / took:,.0f} steps/s = {args.steps / took * 0.02:.0f}x real time; "
          f"{args.steps * 0.02 / 3600:.1f} h of simulated {'reaching' if args.task == 'reach' else 'handovers'})")
    print(f"training error: first 5% of episodes {np.mean([r[2] for r in first]) * 100:.2f} cm -> "
          f"last 5% {np.mean([r[2] for r in last]) * 100:.2f} cm")
    print(f"saved {MODEL.relative_to(PROJECT_ROOT)} and {CURVE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
