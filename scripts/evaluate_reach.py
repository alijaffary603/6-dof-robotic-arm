"""Evaluate reaching on the HELD-OUT cases (start pose + goal), realistic sim: the IK baseline vs the learned
policy, through the same ControlCore, both with nobody in view (the shield's 5 cm/s blind crawl) and with a
person far away (full speed).

    .venv/bin/python scripts/evaluate_reach.py                         # IK baseline + learned (if trained)
    .venv/bin/python scripts/evaluate_reach.py --controller ik --n 50
    .venv/bin/python scripts/evaluate_reach.py --randomized            # physics randomized x0.5-1.5 per case
    .venv/bin/python scripts/evaluate_reach.py --json data/videos/reach_eval.json

Success = the TRUE tool point (the sim's own joint angles) within 1 cm of the goal at the end (12 s).
Time to reach = first moment within 1 cm, staying within 1.5 cm until the end.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot_assistant.config import PROJECT_ROOT, load_config

POLICY = PROJECT_ROOT / "data" / "models" / "reach_ppo.zip"
_policy_cache = {}


def run_case(args: tuple) -> dict:
    case, controller, person, randomized = args
    from robot_assistant.control import ControlCore, RobotEvent, RobotState
    from robot_assistant.learning.env import randomized_realism
    from robot_assistant.learning.reach import IKReach, LearnedReach, ReachCases
    from robot_assistant.learning.reach_env import DT, EPISODE_TICKS, FAR_PERSON, SUCCESS
    from robot_assistant.safety import HumanObservation
    from robot_assistant.sim.realism import RealisticSimArm, Realism

    cfg = load_config()
    q_start, goal = ReachCases(cfg).case(case)
    realism = randomized_realism(np.random.default_rng(case)) if randomized else Realism()
    arm = RealisticSimArm(cfg, realism, seed=case)
    arm.reset(q_start)
    if controller == "ik":
        task = IKReach(arm.chain)
    else:
        if "policy" not in _policy_cache:
            from robot_assistant.learning.residual import load_policy

            _policy_cache["policy"] = load_policy(str(POLICY))
        task = LearnedReach(arm.chain, cfg.safety.perception_timeout, policy=_policy_cache["policy"])
    core = ControlCore(cfg, arm.chain, task, DT)
    core.request(RobotEvent.ENABLE)
    core.request(RobotEvent.START)

    def tick():
        now = arm.time
        human = None if person == "none" else HumanObservation(points=[FAR_PERSON], timestamp=now)
        out = core.update(now, arm.measure(now), human)
        arm.set_torque(out.torque)
        arm.command(out.q_command)
        arm.advance(DT)
        return out

    for _ in range(25):
        tick()
    task.set_goal(goal)
    errors, shield, faulted = [], 0, False
    for _ in range(EPISODE_TICKS):
        out = tick()
        errors.append(float(np.linalg.norm(arm.chain.fk(arm.joint_positions())[:3, 3] - goal)))
        faulted |= core.state == RobotState.FAULT
        shield += bool(out.shield is not None and set(out.shield.reasons) - {"human_not_visible", "speed"})
    e = np.array(errors)
    reach_time = float("nan")
    inside = np.nonzero(e < SUCCESS)[0]
    for k in inside:
        if np.all(e[k:] < 1.5 * SUCCESS):
            reach_time = (k + 1) * DT
            break
    return {"case": case, "controller": controller, "person": person, "final_error_cm": e[-1] * 100,
            "success": bool(e[-1] < SUCCESS), "reach_time_s": reach_time, "faulted": faulted,
            "shield_refusal_ticks": shield, "ik_failed": bool(getattr(task, "failed", False)),
            "distance_cm": float(np.linalg.norm(arm.chain.fk(q_start)[:3, 3] - goal) * 100)}


def summarize(rows: list[dict]) -> dict:
    fe = np.array([r["final_error_cm"] for r in rows])
    rt = np.array([r["reach_time_s"] for r in rows])
    return {"n": len(rows), "success_pct": 100 * np.mean([r["success"] for r in rows]),
            "final_error_median_cm": float(np.median(fe)), "final_error_p95_cm": float(np.percentile(fe, 95)),
            "reach_time_median_s": float(np.nanmedian(rt)) if np.any(~np.isnan(rt)) else float("nan"),
            "faults": int(sum(r["faulted"] for r in rows)), "ik_failures": int(sum(r["ik_failed"] for r in rows)),
            "shield_refusal_ticks_mean": float(np.mean([r["shield_refusal_ticks"] for r in rows]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default="all", help="ik, learned, or all")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--randomized", action="store_true", help="physics randomized x0.5-1.5 per case")
    ap.add_argument("--json", help="also write every case's result here")
    args = ap.parse_args()
    from robot_assistant.learning.reach import REACH_EVAL_SEEDS

    controllers = ["ik", "learned"] if args.controller == "all" else [args.controller]
    if "learned" in controllers and not POLICY.exists():
        print(f"no trained policy at {POLICY.relative_to(PROJECT_ROOT)}: evaluating the IK baseline only")
        controllers = ["ik"]
    cases = list(REACH_EVAL_SEEDS)[: args.n]
    jobs = [(c, ctl, person, args.randomized) for ctl in controllers for person in ("none", "far") for c in cases]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows = list(pool.map(run_case, jobs, chunksize=8))
    print(f"{len(jobs)} episodes in {time.perf_counter() - t0:.0f} s "
          f"({'randomized' if args.randomized else 'nominal'} realistic sim, held-out cases)\n")
    summary = {}
    for ctl in controllers:
        for person in ("none", "far"):
            summary[f"{ctl}/{person}"] = summarize([r for r in rows if r["controller"] == ctl and r["person"] == person])
    keys = list(next(iter(summary.values())))
    print(f"  {'metric':28s}" + "".join(f"{k:>16s}" for k in summary))
    for k in keys:
        print(f"  {k:28s}" + "".join(f"{s[k]:16.2f}" for s in summary.values()))
    print("\n  none = nobody in view (shield caps the arm at 5 cm/s); far = a person in view, far away (full speed)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"randomized": args.randomized, "summary": summary, "results": rows}, f, indent=1)


if __name__ == "__main__":
    main()
