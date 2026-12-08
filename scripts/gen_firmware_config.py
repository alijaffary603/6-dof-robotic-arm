"""Write firmware/arm_firmware/arm_config.h from config/robot.yaml (servo IDs, limits, calibration).

    .venv/bin/python scripts/gen_firmware_config.py           # write it
    .venv/bin/python scripts/gen_firmware_config.py --check   # exit 1 if it's out of date

Re-flash the firmware after every change: the laptop refuses to drive a board whose config_hash
doesn't match robot.yaml.
"""

from __future__ import annotations

import argparse
import sys

from robot_assistant.config import PROJECT_ROOT, load_config
from robot_assistant.hardware.board_config import board_settings, firmware_header

HEADER = PROJECT_ROOT / "firmware" / "arm_firmware" / "arm_config.h"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check that the header is up to date")
    args = ap.parse_args()
    cfg = load_config()
    text = firmware_header(cfg)
    if args.check:
        current = HEADER.read_text() if HEADER.exists() else ""
        if current != text:
            sys.exit(f"{HEADER.relative_to(PROJECT_ROOT)} is out of date: run scripts/gen_firmware_config.py")
        print("up to date")
        return
    HEADER.parent.mkdir(parents=True, exist_ok=True)
    HEADER.write_text(text)
    s = board_settings(cfg)
    print(f"wrote {HEADER.relative_to(PROJECT_ROOT)}  (config_hash 0x{s.config_hash:04X}, "
          f"{'calibrated' if s.calibrated else 'NOT calibrated: the board will refuse to enable torque'})")


if __name__ == "__main__":
    main()
