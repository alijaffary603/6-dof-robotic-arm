"""Evaluate a controller on the fixed evaluation scenarios (realistic sim, seeded, repeatable).

    .venv/bin/python scripts/evaluate.py                    # all 100 eval scenarios
    .venv/bin/python scripts/evaluate.py --n 20 --perfect   # 20 of them, in a perfect (no-noise) sim
    .venv/bin/python scripts/evaluate.py --json results.json

Every controller gets compared on these same seeds (Stage 6: reactive, predictive, learned). The
realism parameters are printed with their source, since most are assumed until the arm is measured.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from robot_assistant.config import load_config
from robot_assistant.sim.realism import PERFECT, Realism
from robot_assistant.sim.scenarios import EVAL_SEEDS, available_controllers, make_scenario, run_scenario


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default="all",
                    help="follow, predictive, residual (learned), or all (compare every available one)")
    ap.add_argument("--n", type=int, default=len(EVAL_SEEDS))
    ap.add_argument("--perfect", action="store_true", help="no latency, noise, backlash or friction")
    ap.add_argument("--json", help="also write per-scenario results here")
    args = ap.parse_args()

    cfg = load_config()
    realism = PERFECT if args.perfect else Realism()
    if not args.perfect:
        print("Realism parameters:")
        for name, value, source, note in realism.table():
            print(f"  {name:20s} {value:9.4f}  [{source}]  {note}")
    seeds = list(EVAL_SEEDS)[: args.n]
    controllers = available_controllers() if args.controller == "all" else (args.controller,)
    summary, everything = {}, {}
    for name in controllers:
        t0 = time.perf_counter()
        results = {s: run_scenario(cfg, make_scenario(s), name, realism) for s in seeds}
        everything[name] = results
        summary[name] = {k: np.nanmean([r[k] for r in results.values()]) for k in next(iter(results.values()))}
        print(f"{name}: {len(seeds)} scenarios in {time.perf_counter() - t0:.1f} s")
    keys = next(iter(summary.values())).keys()
    print(f"\nMean over {len(seeds)} eval scenarios ({'perfect' if args.perfect else 'realistic'} sim):")
    print(f"  {'metric':28s}" + "".join(f"{n:>14s}" for n in controllers))
    for k in keys:
        print(f"  {k:28s}" + "".join(f"{summary[n][k]:14.2f}" for n in controllers))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"perfect": args.perfect, "summary": summary, "results": everything}, f, indent=1)


if __name__ == "__main__":
    main()
