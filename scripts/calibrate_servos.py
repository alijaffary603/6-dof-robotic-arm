"""Calibrate the bus servos: find each joint's zero and direction, and the gripper's open/closed.

    .venv/bin/python scripts/calibrate_servos.py            # guided calibration (torque OFF)
    .venv/bin/python scripts/calibrate_servos.py --only gripper   # just these joints, keep the rest
    .venv/bin/python scripts/calibrate_servos.py --check    # live joint angles, to verify afterwards
    .venv/bin/python scripts/calibrate_servos.py --fake     # dry run against a simulated board

Needs firmware/arm_firmware flashed and serial.port set in config/robot.yaml.

How it works: torque stays off, you move the arm by hand. For each joint you hold it at its zero
pose (docs/media/zero_pose.png: everything straight up) and the servo's own offset calibration makes
that position read 2048, the middle of its 0..4095 range, so even the +-180 deg joints never wrap.
Then you move it a little in a stated direction, which tells us which way the servo counts. The
gripper is calibrated by opening and closing it fully. Results go into robot.yaml (the `servos`
section) and firmware/arm_firmware/arm_config.h is regenerated; re-flash the board afterwards.

By-eye accuracy is a few degrees. Then: power-cycle the servos and run --check with the arm back in
the zero pose. Every joint should read close to 0: that confirms the servos kept the offsets.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Callable

from robot_assistant import _core
from robot_assistant.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, RobotConfig, load_config

MIDDLE = 2048
MIN_MOVE = 100  # ticks (~9 deg): smaller moves are too ambiguous to tell the direction

ZERO = {
    "yaw": "the arm faces the robot's front (the side the elbow folds toward)",
    "shoulder": "the upper arm points straight up",
    "elbow": "the forearm continues straight up from the upper arm",
    "wrist_pitch": "the gripper continues straight up from the forearm",
    "wrist_roll": ("the gripper jaws open toward the front and back, and the gripper's servo box is on the robot's "
                   "RIGHT (your left if you stand in front of it). Half a turn off, it would work upside down"),
}
# A direction you can actually move each joint from zero (within its limits), and its sign.
TEST_MOVE = {
    "yaw": ("turn the arm counter-clockwise, seen from above", +1),
    "shoulder": ("tilt the upper arm backward, away from the front", +1),
    "elbow": ("fold the forearm forward, toward the front", -1),
    "wrist_pitch": ("tilt the gripper backward, away from the front", +1),
    "wrist_roll": ("twist the gripper counter-clockwise, seen from above", +1),
}


class CalibrationError(RuntimeError):
    pass


class Calibrator:
    def __init__(self, link, cfg: RobotConfig, ask: Callable[[str], None], say: Callable[[str], None] = print):
        self.link, self.cfg, self.ask, self.say = link, cfg, ask, say
        self.ids = [cfg.servos[n].id for n in cfg.joint_names] + ([cfg.gripper_servo.id] if cfg.gripper_servo else [])

    def _poll(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.link.poll(10)

    def raw(self) -> list[int]:
        self._poll(0.1)
        t = self.link.telemetry()
        missing = [self.ids[i] for i, ok in enumerate(t["valid"]) if not ok]
        if missing:
            raise CalibrationError(f"servo(s) {missing} not answering: check power and cables")
        return t["position"]

    def connect(self) -> None:
        for _ in range(16):
            self.link.hello()
            self._poll(0.25)
            if self.link.info() is not None and self.link.telemetry() is not None:
                break
        else:
            raise CalibrationError("no answer from the board: is firmware/arm_firmware flashed and serial.port right?")
        if self.link.info()["ids"] != self.ids:
            raise CalibrationError(f"board has servo IDs {self.link.info()['ids']}, robot.yaml says {self.ids}")
        if self.link.telemetry()["state"] != _core.board.DISABLED:
            self.ask("Torque is ON. Support the arm with your hand (it will go limp), then press Enter.")
            self.link.disable()
            self._poll(0.3)
        self.raw()  # all servos answering

    def joint(self, i: int, name: str) -> int:
        self.ask(f"[{i + 1}/{len(self.cfg.joint_names)}] {name}: hold it at ZERO: {ZERO[name]}. Press Enter.")
        self.link.set_middle(i)
        for _ in range(20):
            if abs(self.raw()[i] - MIDDLE) <= 4:
                break
        else:
            raise CalibrationError(f"{name}: the servo didn't take the offset (reads {self.raw()[i]}, expected ~2048)")
        how, sign = TEST_MOVE[name]
        while True:
            self.ask(f"      Now {how}, about 20-30 degrees. Press Enter.")
            delta = self.raw()[i] - MIDDLE
            if abs(delta) >= MIN_MOVE:
                direction = sign if delta > 0 else -sign
                self.say(f"      {name}: zero at 2048, direction {direction:+d}")
                return direction
            self.say(f"      Only moved {abs(delta)} ticks; move it further.")

    def gripper(self) -> tuple[int, int]:
        n = len(self.cfg.joint_names)
        self.ask("Gripper: open it fully by hand. Press Enter.")
        opened = self.raw()[n]
        self.ask("Gripper: close it fully by hand (jaws touching). Press Enter.")
        closed = self.raw()[n]
        if abs(opened - closed) < MIN_MOVE:
            raise CalibrationError(f"gripper open ({opened}) and closed ({closed}) are too close: try again")
        if abs(opened - closed) > MIDDLE:  # more than half a turn: the encoder wrapped 4095 -> 0 on the way
            raise CalibrationError(f"gripper open ({opened}) and closed ({closed}): the servo passes its encoder's "
                                   "wrap point in between. Re-center it (general_driver_setup) or refit its horn")
        self.say(f"      gripper: open {opened}, closed {closed}")
        return opened, closed

    def run(self, only: list[str] | None = None) -> tuple[dict[str, int], tuple[int, int] | None]:
        """Calibrate everything, or `only` these (joint names and/or "gripper")."""
        self.connect()
        self.say("Torque is off: the arm is limp, support it while you move it. Zero pose: docs/media/zero_pose.png")
        directions = {name: self.joint(i, name) for i, name in enumerate(self.cfg.joint_names)
                      if only is None or name in only}
        do_gripper = self.cfg.gripper_servo is not None and (only is None or "gripper" in only)
        return directions, (self.gripper() if do_gripper else None)


def write_calibration(path: Path, directions: dict[str, int], gripper: tuple[int, int] | None) -> None:
    """Fill in the servos section of robot.yaml in place, keeping its comments and layout."""
    text = path.read_text()
    for name, direction in directions.items():
        pattern = rf"^(\s+{name}:\s*\{{id: \d+), zero: [^,]+, direction: [^}}]+\}}"
        text, n = re.subn(pattern, rf"\1, zero: {MIDDLE}, direction: {direction}}}", text, flags=re.M)
        if n != 1:
            raise CalibrationError(f"couldn't find servos.{name} in {path}")
    if gripper is None:  # no gripper servo (`gripper: null`): nothing to write for it
        path.write_text(text)
        return
    opened, closed = gripper
    text, n = re.subn(r"^(\s+gripper:\s*\{id: \d+), open: [^,]+, closed: [^,}]+",
                      rf"\1, open: {opened}, closed: {closed}", text, flags=re.M)
    if n != 1:
        raise CalibrationError(f"couldn't find servos.gripper in {path}")
    path.write_text(text)


def check(link, cfg: RobotConfig) -> None:
    """Print live joint angles until Ctrl-C."""
    servos = [cfg.servos[n] for n in cfg.joint_names]
    if not all(s.calibrated for s in servos):
        sys.exit("not calibrated yet")
    print("Live joint angles (deg). In the zero pose all should be near 0. Ctrl-C to stop.")
    try:
        while True:
            link.poll(100)
            t = link.telemetry()
            if t is None:
                continue
            degs = [f"{n} {s.to_rad(r) * 57.2958:7.1f}" for n, s, r in zip(cfg.joint_names, servos, t["position"])]
            print("  " + " | ".join(degs) + f" | {t['voltage_dv'][0] / 10:.1f} V", end="\r", flush=True)
    except KeyboardInterrupt:
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="show live joint angles (after calibrating)")
    ap.add_argument("--fake", action="store_true", help="dry run against a simulated board (nothing is saved)")
    ap.add_argument("--port", help="serial port (default: serial.port in robot.yaml)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="calibrate only these joints (and/or gripper)")
    args = ap.parse_args()
    cfg = load_config()
    known = list(cfg.joint_names) + (["gripper"] if cfg.gripper_servo else [])
    if unknown := set(args.only or []) - set(known):
        sys.exit(f"--only: unknown {sorted(unknown)}; choose from {known}")

    board = None
    if args.fake:
        from robot_assistant.hardware.esp32_arm import fake_board_for

        board = fake_board_for(cfg)
        port = board.port
    else:
        port = args.port or cfg.serial.port
        if not port:
            sys.exit("set serial.port in config/robot.yaml (ls /dev/cu.usb*) or pass --port")
    link = _core.BoardLink(port, cfg.serial.baud)

    if args.check:
        check(link, cfg)
        return
    try:
        directions, gripper = Calibrator(link, cfg, ask=lambda msg: input(msg + " ")).run(args.only)
    except CalibrationError as e:
        sys.exit(f"calibration failed: {e}")
    if args.fake:
        print("Dry run finished; nothing saved.")
        return
    write_calibration(DEFAULT_CONFIG_PATH, directions, gripper)
    import subprocess

    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "gen_firmware_config.py")], check=True)
    print("\nSaved to config/robot.yaml. Next:\n"
          "  1. re-flash (compile too: a bare upload sends the last build, from before calibration):\n"
          "     arduino-cli compile --upload --profile waveshare_servo_driver -p <port> firmware/arm_firmware\n"
          "  2. power-cycle the servos, put the arm in the zero pose, run:\n"
          "     scripts/calibrate_servos.py --check [--port <port>]")


if __name__ == "__main__":
    main()
