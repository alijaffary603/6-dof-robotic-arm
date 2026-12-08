"""Watch the scripted handover follow a simulated hand in MuJoCo, then print metrics.

    .venv/bin/mjpython scripts/sim_demo.py                 # 3D viewer (macOS needs mjpython)
    .venv/bin/python   scripts/sim_demo.py --headless      # no window, just metrics
    .venv/bin/python   scripts/sim_demo.py --record data/videos/handover.mp4   # save a video

The skin-colored sphere is the "hand", the green dot is where the controller
wants the gripper. Every few seconds the hand lunges at the robot to show the
safety shield backing the arm off.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from robot_assistant.config import load_config
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation, SafetyShield
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.sim.recorder import Recorder
from robot_assistant.skills import ScriptedHandover

DT = 0.02  # 50 Hz control loop
SETTLE = 3.0  # s ignored at the start when computing tracking metrics


class Metrics:
    def __init__(self):
        self.errors, self.min_dist, self.tick_ms = [], np.inf, []
        self.reasons, self.faults, self.ticks = Counter(), 0, 0

    def record(self, t, arm, palm, step, tick_ms):
        self.ticks += 1
        self.tick_ms.append(tick_ms)
        self.reasons.update(step.shield.reasons)
        self.faults += step.tracking_fault
        pts = arm.chain.points(arm.joint_positions())
        self.min_dist = min(self.min_dist, float(np.min(np.linalg.norm(pts - palm, axis=1))))
        if t > SETTLE and step.target_position is not None:
            self.errors.append(float(np.linalg.norm(pts[-1] - step.target_position)))

    def report(self, seconds):
        e = np.array(self.errors) * 100
        print(f"\n=== Scripted handover, {seconds:.0f} s simulated ===")
        if len(e):
            print(f"tracking error (gripper vs offer point): mean {e.mean():.1f} cm, "
                  f"95th pct {np.percentile(e, 95):.1f} cm, within 2 cm {np.mean(e < 2) * 100:.0f}% of the time")
        print(f"closest any arm joint got to the hand: {self.min_dist * 100:.1f} cm")
        safety = {k: v for k, v in self.reasons.items() if k in ("too_close", "workspace")}
        limiting = {k: v for k, v in self.reasons.items() if k in ("closing_speed", "speed", "joint_speed", "joint_limit")}
        print(f"safety stops (ticks): {safety or 'none'}")
        print(f"speed limiting (ticks out of {self.ticks}): {limiting}")
        print(f"tracking faults: {self.faults}")
        print(f"controller compute per tick: median {np.median(self.tick_ms):.2f} ms "
              f"(budget {DT * 1000:.0f} ms at {1 / DT:.0f} Hz)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no 3D window, just print metrics")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--no-lunges", action="store_true", help="hand moves smoothly, never lunges")
    ap.add_argument("--hand-x", type=float, default=0.44, help="m in front of the base the hand hovers (default 0.44)")
    ap.add_argument("--hand-z", type=float, default=0.25, help="m above the table the hand hovers (default 0.25)")
    ap.add_argument("--record", type=Path, help="save a video instead of opening a window (.mp4 or .gif)")
    ap.add_argument("--fps", type=int, help="video frame rate (default 30 for .mp4, 12 for .gif)")
    ap.add_argument("--size", default=None, help="video size WxH (default 960x540 for .mp4, 480x300 for .gif)")
    args = ap.parse_args()

    cfg = load_config()
    arm = SimArm(cfg)
    shield = SafetyShield(arm.chain, cfg.safety, cfg.max_joint_speed)
    ctrl = ScriptedHandover(arm.chain, shield)
    path = SyntheticHandPath(center=(args.hand_x, 0.0, args.hand_z), lunge_every=0 if args.no_lunges else 6.0)
    metrics = Metrics()
    recorder = None
    if args.record:
        gif = args.record.suffix.lower() == ".gif"
        w, h = (int(v) for v in (args.size or ("480x300" if gif else "960x540")).split("x"))
        recorder = Recorder(arm.model, arm.data, args.record, args.fps or (12 if gif else 30), w, h)

    def tick():
        now = arm.time
        palm = path.position(now)
        t0 = time.perf_counter()
        step = ctrl.step(arm.joint_positions(), HumanObservation(points=[palm], timestamp=now), now, DT)
        tick_ms = (time.perf_counter() - t0) * 1000
        arm.command(step.q_command)
        arm.set_marker("human_hand", palm)
        if step.target_position is not None:
            arm.set_marker("target", step.target_position)
        arm.advance(DT)
        metrics.record(now, arm, palm, step, tick_ms)
        if recorder and recorder.due(arm.time):
            status = ", ".join(sorted(r for r in step.shield.reasons if r != "joint_limit")) or "following"
            recorder.capture([f"t = {arm.time:4.1f} s", f"shield: {status}"])

    if args.headless or recorder:
        while arm.time < args.seconds:
            tick()
        if recorder:
            recorder.save()
            print(f"saved {recorder.count} frames to {recorder.path}")
    else:
        import mujoco.viewer

        try:
            viewer = mujoco.viewer.launch_passive(arm.model, arm.data)
        except RuntimeError as e:
            if sys.platform == "darwin":
                sys.exit(f"{e}\n\nOn macOS run the viewer with:  .venv/bin/mjpython scripts/sim_demo.py")
            raise
        with viewer:
            viewer.cam.lookat[:] = [0.22, 0.0, 0.2]
            viewer.cam.distance = 1.3
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
            start = time.perf_counter()
            while viewer.is_running() and arm.time < args.seconds:
                tick()
                viewer.sync()
                ahead = arm.time - (time.perf_counter() - start)  # keep the sim at real-time speed
                if ahead > 0:
                    time.sleep(ahead)

    metrics.report(arm.time)


if __name__ == "__main__":
    main()
