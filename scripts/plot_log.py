"""Plot a recorded session (run_arm.py --log) as one image: what the arm did and why.

    .venv/bin/python scripts/plot_log.py data/logs/run.jsonl              # writes data/logs/run.png
    .venv/bin/python scripts/plot_log.py data/logs/run.jsonl --out x.png

Panels: joint commands (lines) vs measured joints (dots); robot state; distance from the arm (and a
held tool) to the person, with the stop and slow-down distances; when the safety shield stepped in,
and why; the gripper command.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from robot_assistant import _core  # noqa: E402
from robot_assistant.config import load_config  # noqa: E402
from robot_assistant.control.log import read  # noqa: E402
from robot_assistant.safety import SafetyShield  # noqa: E402

REASONS = ["closing_speed", "speed", "joint_speed", "too_close", "workspace", "human_not_visible"]


def plot(log_path: str | Path, out: str | Path) -> Path:
    cfg = load_config()
    header, ticks = read(log_path)
    if not ticks:
        raise ValueError(f"{log_path}: no ticks")
    t = np.array([k["now"] for k in ticks])
    t = t - t[0]
    cmd = np.array([k["out"]["q_command"] for k in ticks])
    meas = np.array([k["meas"]["position"] for k in ticks])
    states = [str(_core.RobotState(k["out"]["state"])) for k in ticks]
    shield = SafetyShield(cfg.chain(), cfg.safety, cfg.max_joint_speed)
    dist = np.full(len(ticks), np.nan)
    for i, k in enumerate(ticks):
        if k["human"] is not None:
            shield.held_length = k["held_length"]
            pts = shield.arm_points(np.array(k["out"]["q_command"]))
            person = np.array(k["human"]["points"])
            dist[i] = np.min(np.linalg.norm(pts[:, None, :] - person[None, :, :], axis=-1))
    gripper = np.array([np.nan if k["proposal"] is None or k["proposal"]["gripper"] is None else k["proposal"]["gripper"]
                        for k in ticks])

    fig, ax = plt.subplots(5, 1, figsize=(12, 12), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1, 2, 1.4, 1]})
    for j, name in enumerate(cfg.joint_names):
        line, = ax[0].plot(t, np.degrees(cmd[:, j]), lw=1.2, label=name)
        ax[0].plot(t, np.degrees(meas[:, j]), ".", ms=1.5, color=line.get_color(), alpha=0.5)
    ax[0].set_ylabel("joint (deg)")
    ax[0].legend(ncol=5, fontsize=8, loc="upper right")
    ax[0].set_title(f"{Path(log_path).name}: {header.get('note') or ''}  (lines: command, dots: measured)")

    names = sorted(set(states), key=["disabled", "enabling", "ready", "active", "holding", "fault", "estop"].index)
    ax[1].step(t, [names.index(s) for s in states], where="post", color="k")
    ax[1].set_yticks(range(len(names)), names)
    ax[1].set_ylabel("state")

    ax[2].plot(t, dist * 100, color="tab:blue", lw=1.2)
    ax[2].axhline(cfg.safety.stop_distance * 100, color="tab:red", ls="--", lw=1, label="stop distance")
    ax[2].axhline(cfg.safety.slow_distance * 100, color="tab:orange", ls=":", lw=1, label="slow-down distance")
    ax[2].set_ylabel("arm to person (cm)")
    ax[2].legend(fontsize=8, loc="upper right")

    for row, reason in enumerate(REASONS):
        hit = [i for i, k in enumerate(ticks) if reason in k["out"]["reasons"]]
        ax[3].plot(t[hit], np.full(len(hit), row), "|", ms=6)
    ax[3].set_yticks(range(len(REASONS)), REASONS, fontsize=8)
    ax[3].set_ylabel("shield")

    ax[4].step(t, gripper, where="post", color="tab:green")
    ax[4].set_ylim(-0.1, 1.1)
    ax[4].set_ylabel("gripper\n(1 = open)")
    ax[4].set_xlabel("time (s)")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--out", help="image path (default: next to the log, .png)")
    args = ap.parse_args()
    print(f"wrote {plot(args.log, args.out or Path(args.log).with_suffix('.png'))}")


if __name__ == "__main__":
    main()
