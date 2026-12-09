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
from robot_assistant.sim.scenarios import EVAL_SEEDS, make_scenario, run_scenario


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default="follow")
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
    t0 = time.perf_counter()
    results = {s: run_scenario(cfg, make_scenario(s), args.controller, realism) for s in seeds}
    took = time.perf_counter() - t0
    keys = next(iter(results.values())).keys()
    print(f"\n{args.controller} on {len(seeds)} eval scenarios ({'perfect' if args.perfect else 'realistic'} sim, "
          f"{took:.1f} s):")
    for k in keys:
        v = np.array([r[k] for r in results.values()])
        higher_is_better = k in ("within_2cm_pct", "min_separation_cm")
        worst = np.nanmin(v) if higher_is_better else np.nanmax(v)
        print(f"  {k:26s} mean {np.nanmean(v):9.2f}   worst {worst:9.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"controller": args.controller, "perfect": args.perfect, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
