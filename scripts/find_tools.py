"""Find tools by name in a photo (or one live camera frame) and show what was found.

    .venv/bin/python scripts/find_tools.py --image ~/Desktop/tools.jpg                 # default names
    .venv/bin/python scripts/find_tools.py --image tools.jpg --tools screwdriver pliers "allen key"
    .venv/bin/python scripts/find_tools.py --camera main --tray-z 0.10                # live frame, 3D

Draws each found tool's box, outline, and an arrow from tip to handle, and writes <image>_found.jpg.
With a calibrated, located camera (scripts/calibrate_camera.py) and --tray-z (the height the tools
lie at, in meters), it also prints where each tool is in the robot's frame and whether the arm can
reach it (the same grasp + approach + lift check used to place the tool rack).

Needs: pip install -e ".[vision]". The models download once (~1 GB).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT_TOOLS = ["screwdriver", "pliers", "wrench", "hammer", "tape measure", "scissors"]


def reachable(cfg, position: np.ndarray, handle_direction: np.ndarray, tilt_deg: float = -20.0) -> bool:
    """Can the arm grasp along this direction here (pre-grasp, grasp, lift out all solvable)?"""
    from robot_assistant.kinematics import solve_ik

    chain = cfg.chain()
    h = np.array([handle_direction[0], handle_direction[1], 0.0])
    h /= np.linalg.norm(h)
    t = np.radians(tilt_deg)
    axis = np.cos(t) * h + np.sin(t) * np.array([0, 0, 1.0])
    seed = cfg.home
    for p in (position - 0.08 * axis, position, position + [0, 0, 0.05] - 0.06 * axis):
        ik = solve_ik(chain, p, seed, target_axis=axis, restarts=10, rng=0, max_iterations=200)
        if not ik.success:
            return False
        seed = ik.q
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path)
    src.add_argument("--camera", help="camera name in robot.yaml: grab one frame")
    ap.add_argument("--tools", nargs="+", default=DEFAULT_TOOLS)
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--tray-z", type=float, help="height the tools lie at (m): enables 3D + reachability")
    args = ap.parse_args()

    from robot_assistant.config import PROJECT_ROOT, load_config
    from robot_assistant.perception.objects import ObjectDetector, locate_tool, tool_axis

    if args.image:
        image = cv2.imread(str(args.image.expanduser()))
        if image is None:
            sys.exit(f"can't read {args.image}")
        out_path = args.image.expanduser().with_name(args.image.stem + "_found.jpg")
        cam_name = "main"
    else:
        from robot_assistant.perception.camera import CameraStream

        cfg_cam = load_config().cameras[args.camera]
        with CameraStream(cfg_cam.source, cfg_cam.width, cfg_cam.height) as cam:
            image = cam.wait_for_frame()
        out_path = PROJECT_ROOT / "data" / "tools_found.jpg"
        cam_name = args.camera

    print("loading the detector (first run downloads the models)...")
    detector = ObjectDetector()
    found = detector.find(image, args.tools, threshold=args.threshold)
    if not found:
        print(f"nothing found above score {args.threshold} for {args.tools}")

    cal = None
    if args.tray_z is not None:
        from robot_assistant.perception.hand3d import CameraCalibration

        cal = CameraCalibration.load(cam_name)
        if not cal.located:
            sys.exit("camera not located: run scripts/calibrate_camera.py locate (or drop --tray-z)")
    cfg = load_config()

    vis = image.copy()
    for d in found:
        line = f"{d.label:14s} score {d.score:.2f}"
        vis[d.mask] = (0.55 * vis[d.mask] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
        x0, y0, x1, y1 = (int(v) for v in d.box)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(vis, f"{d.label} {d.score:.2f}", (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)
        try:
            ax = tool_axis(d.mask)
            cv2.arrowedLine(vis, tuple(ax.tip_end.astype(int)), tuple(ax.handle_end.astype(int)), (0, 255, 255), 3,
                            tipLength=0.12)
        except ValueError:
            pass
        if cal is not None:
            s = locate_tool(d, cal, args.tray_z)
            ok = reachable(cfg, s.center, s.handle_direction)
            line += (f"  at ({s.center[0]:.3f}, {s.center[1]:.3f}) m, {s.length * 100:.0f} cm long, handle toward "
                     f"{np.degrees(np.arctan2(s.handle_direction[1], s.handle_direction[0])):.0f} deg: "
                     f"{'REACHABLE' if ok else 'out of reach'}")
        print(line)
    cv2.imwrite(str(out_path), vis)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
