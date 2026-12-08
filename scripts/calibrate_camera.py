"""Calibrate a camera (iPhone) for hand tracking in the robot's frame. Three steps, once per setup:

    .venv/bin/python scripts/calibrate_camera.py print                  # 1. print the checkerboard + marker
    .venv/bin/python scripts/calibrate_camera.py intrinsics --square 0.025   # 2. lens: wave the checkerboard
    .venv/bin/python scripts/calibrate_camera.py locate --x 0.30 --y 0      # 3. where the camera is

1. `print` writes data/print/checkerboard.png and data/print/marker.png. Print at 100% scale, then
   MEASURE the checkerboard square and the marker's black square with a ruler: use those numbers.
2. `intrinsics`: hold the checkerboard in view at many angles and distances; press SPACE to grab a
   view (aim for 15+), C to compute. Moves the camera = redo step 3, not step 2. Changing the zoom
   or resolution = redo step 2.
3. `locate`: lay the marker flat on the table in front of the robot, printed side up, its center at
   (--x, --y) meters in the robot frame (x forward from the base axis, y to the robot's left), the
   printed marker's "right" pointing along robot +x (or give --yaw). Fix the camera, press SPACE.

Saves config/cameras/<camera>.json, which scripts/run_arm.py --hand camera uses.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from robot_assistant.config import PROJECT_ROOT, load_config
from robot_assistant.perception.camera import CameraStream
from robot_assistant.perception.hand3d import CameraCalibration, camera_pose_from_marker, marker_on_table

PRINT_DIR = PROJECT_ROOT / "data" / "print"
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_ID = 0


def open_camera(name: str) -> CameraStream:
    cfg = load_config()
    cam = cfg.cameras.get(name)
    if cam is None:
        sys.exit(f"no camera {name!r} in config/robot.yaml (cameras:)")
    stream = CameraStream(cam.source, cam.width, cam.height)
    stream.wait_for_frame()
    return stream


def cmd_print(_args) -> None:
    PRINT_DIR.mkdir(parents=True, exist_ok=True)
    cols, rows, px = 10, 7, 120  # squares (9x6 inner corners)
    board = np.kron((np.indices((rows, cols)).sum(axis=0) % 2) * 255, np.ones((px, px))).astype(np.uint8)
    board = cv2.copyMakeBorder(board, px, px, px, px, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(PRINT_DIR / "checkerboard.png"), board)
    marker = cv2.aruco.generateImageMarker(ARUCO, MARKER_ID, 800)
    marker = cv2.copyMakeBorder(marker, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(marker, "right ->  (robot +x)", (100, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    cv2.imwrite(str(PRINT_DIR / "marker.png"), marker)
    print(f"wrote {PRINT_DIR}/checkerboard.png (9x6 inner corners) and marker.png (ArUco 4x4, id 0).\n"
          "Print at 100%, then measure a checkerboard square and the marker's black square in meters.")


def cmd_intrinsics(args) -> None:
    pattern = (args.cols, args.rows)
    obj = np.zeros((args.cols * args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
    views_obj, views_img = [], []
    with open_camera(args.camera) as cam:
        w, h = cam.resolution
        print(f"{w}x{h}. SPACE = grab view, C = calibrate, Q = quit")
        while True:
            frame, _, _ = cam.latest()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_FAST_CHECK)
            shown = frame.copy()
            if found:
                cv2.drawChessboardCorners(shown, pattern, corners, found)
            cv2.putText(shown, f"views: {len(views_obj)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("intrinsics", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
                views_obj.append(obj)
                views_img.append(corners)
            elif key == ord("c") and len(views_obj) >= 10:
                break
            elif key in (ord("q"), 27):
                return
    rms, K, dist, _, _ = cv2.calibrateCamera(views_obj, views_img, (w, h), None, None)
    path = CameraCalibration(K, dist.ravel(), w, h, float(rms)).save(args.camera)
    print(f"RMS reprojection error {rms:.2f} px (good: < 0.5, usable: < 1). Saved {path}. Now run `locate`.")


def cmd_locate(args) -> None:
    cal = CameraCalibration.load(args.camera)
    detector = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())
    T_robot_marker = marker_on_table(args.x, args.y, args.yaw)
    with open_camera(args.camera) as cam:
        if cam.resolution != (cal.width, cal.height):
            sys.exit(f"camera runs at {cam.resolution}, calibrated at {(cal.width, cal.height)}: redo intrinsics")
        print("SPACE = save (averages 30 frames), Q = quit")
        while True:
            frame, _, _ = cam.latest()
            corners, ids, _ = detector.detectMarkers(frame)
            shown = frame.copy()
            ok = ids is not None and MARKER_ID in ids.ravel()
            if ok:
                cv2.aruco.drawDetectedMarkers(shown, corners, ids)
            cv2.imshow("locate", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord(" ") and ok:
                break
        Rs, ts = [], []
        while len(ts) < 30:
            frame, _, _ = cam.latest()
            corners, ids, _ = detector.detectMarkers(frame)
            if ids is None or MARKER_ID not in ids.ravel():
                continue
            c = corners[list(ids.ravel()).index(MARKER_ID)].reshape(4, 2)
            R, t = camera_pose_from_marker(c, args.marker_size, T_robot_marker, cal.K, cal.dist)
            Rs.append(R)
            ts.append(t)
            cv2.waitKey(30)
    t = np.median(ts, axis=0)
    U, _, Vt = np.linalg.svd(np.mean(Rs, axis=0))  # average rotation, projected back onto SO(3)
    cal.R_robot_cam, cal.t_robot_cam = U @ Vt, t
    spread = np.max(np.linalg.norm(np.array(ts) - t, axis=1))
    path = cal.save(args.camera)
    print(f"camera at {np.round(t, 3)} m in the robot frame (spread over 30 frames {spread * 1000:.1f} mm). "
          f"Saved {path}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("print", help="write the checkerboard and marker images to print")
    p = sub.add_parser("intrinsics", help="lens calibration with the checkerboard")
    p.add_argument("--camera", default="main")
    p.add_argument("--square", type=float, required=True, help="measured checkerboard square size, m")
    p.add_argument("--cols", type=int, default=9, help="inner corners across")
    p.add_argument("--rows", type=int, default=6, help="inner corners down")
    p = sub.add_parser("locate", help="camera pose in the robot frame from the marker")
    p.add_argument("--camera", default="main")
    p.add_argument("--marker-size", type=float, default=0.10, help="measured black square of the marker, m")
    p.add_argument("--x", type=float, required=True, help="marker center, m forward of the robot base axis")
    p.add_argument("--y", type=float, default=0.0, help="marker center, m to the robot's left")
    p.add_argument("--yaw", type=float, default=0.0, help="deg the printed 'right' is turned from robot +x")
    args = ap.parse_args()
    {"print": cmd_print, "intrinsics": cmd_intrinsics, "locate": cmd_locate}[args.cmd](args)


if __name__ == "__main__":
    main()
