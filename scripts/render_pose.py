"""Render the arm in a given pose to a PNG, from the front and the side.

    .venv/bin/python scripts/render_pose.py --q 0,0,0,0,0 --out docs/media/zero_pose.png   # calibration pose
    .venv/bin/python scripts/render_pose.py --home --out /tmp/home.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from robot_assistant.config import load_config
from robot_assistant.hardware import SimArm
from robot_assistant.sim.recorder import Camera, Recorder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", help="joint angles in degrees, comma-separated")
    ap.add_argument("--home", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config()
    q = cfg.home if args.home else np.radians([float(v) for v in args.q.split(",")])
    arm = SimArm(cfg)
    for body in ("human_hand", "target"):
        arm.model.geom_rgba[arm.model.body_geomadr[arm.model.body(body).id], 3] = 0.0
    arm.reset(q)
    views = []
    for title, az in (("front (robot +x points at you)", 180.0), ("side (front is to the right)", 90.0)):
        tmp = args.out.with_suffix(f".{int(az)}.mp4")
        rec = Recorder(arm.model, arm.data, tmp, fps=1, width=640, height=640,
                       camera=Camera(lookat=(0.0, 0.0, 0.3), distance=1.0, azimuth=az, elevation=-5))
        rec.renderer.update_scene(arm.data, rec.cam, rec.opt)
        img = rec.renderer.render().copy()
        rec.renderer.close()
        cv2.putText(img, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        views.append(img)
    deg = ", ".join(f"{n} {d:.0f}" for n, d in zip(cfg.joint_names, np.degrees(q)))
    out = np.hstack(views)
    cv2.putText(out, deg, (12, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), out[:, :, ::-1])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
