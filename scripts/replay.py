"""Replay a recorded session through a fresh ControlCore and check it reproduces every command.

    .venv/bin/python scripts/run_arm.py --arm sim --auto --seconds 10 --log data/logs/run.jsonl
    .venv/bin/python scripts/replay.py data/logs/run.jsonl

Identical means the code still behaves exactly as it did when the session was recorded (sim or real
arm). Otherwise it prints the first ticks where the commands differ: a regression to look into.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from robot_assistant.config import load_config
from robot_assistant.control.log import read, replay


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    args = ap.parse_args()
    header, ticks = read(args.log)
    states = Counter(t["out"]["state"] for t in ticks)
    print(f"{args.log}: {len(ticks)} ticks ({len(ticks) * 0.02:.1f} s), recorded with: {header.get('note') or '-'}")
    print(f"ticks per state: {dict(states)}")
    report = replay(args.log, load_config())
    if report.identical:
        print(f"replay: all {report.ticks} ticks reproduced exactly")
        return
    print(f"replay: DIFFERS ({len(report.mismatches)} ticks shown):")
    for m in report.mismatches:
        print("  " + m)
    sys.exit(1)


if __name__ == "__main__":
    main()
