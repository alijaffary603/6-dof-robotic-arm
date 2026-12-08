"""Where the hand is in the ROBOT's frame, from one calibrated camera.

MediaPipe gives each hand landmark twice: in pixels, and in meters relative to the hand itself (its
shape, not its position). Matching the two with solvePnP recovers how far away the hand is: a hand
of known size that looks small must be far. That needs the camera's intrinsics (K, distortion: from
a printed checkerboard) and, to get into the robot's frame, where the camera sits relative to the
robot base (from a printed ArUco marker at a measured spot). Both come from
scripts/calibrate_camera.py and live in config/cameras/<name>.json.

Accuracy is limited by how well MediaPipe's hand-shape estimate matches the real hand: expect a few
centimeters, worse far from the camera. Two cameras (perception/triangulate.py) do better; this is
the one-iPhone version. Measure it before trusting it (see docs/perception.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import PROJECT_ROOT
from .hands import PALM, Hand

CAMERA_DIR = PROJECT_ROOT / "config" / "cameras"


@dataclass
class CameraCalibration:
    K: np.ndarray  # 3x3 intrinsics
    dist: np.ndarray  # distortion coefficients
    width: int
    height: int
    rms_px: float | None = None  # checkerboard reprojection error
    R_robot_cam: np.ndarray | None = None  # camera orientation in the robot frame (None: not located yet)
    t_robot_cam: np.ndarray | None = None  # camera position in the robot frame, m

    @property
    def located(self) -> bool:
        return self.R_robot_cam is not None

    def to_robot(self, p_cam: np.ndarray) -> np.ndarray:
        if not self.located:
            raise ValueError("camera not located relative to the robot: run scripts/calibrate_camera.py locate")
        return self.R_robot_cam @ np.asarray(p_cam, dtype=float) + self.t_robot_cam

    def save(self, name: str, directory: Path = CAMERA_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.json"
        data = {"K": self.K.tolist(), "dist": np.ravel(self.dist).tolist(), "width": self.width,
                "height": self.height, "rms_px": self.rms_px,
                "R_robot_cam": None if self.R_robot_cam is None else self.R_robot_cam.tolist(),
                "t_robot_cam": None if self.t_robot_cam is None else self.t_robot_cam.tolist()}
        path.write_text(json.dumps(data, indent=1))
        return path

    @classmethod
    def load(cls, name: str, directory: Path = CAMERA_DIR) -> CameraCalibration:
        path = directory / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run scripts/calibrate_camera.py intrinsics --camera {name}")
        d = json.loads(path.read_text())
        opt = lambda v: None if v is None else np.array(v, dtype=float)  # noqa: E731
        return cls(np.array(d["K"], dtype=float), np.array(d["dist"], dtype=float), d["width"], d["height"],
                   d.get("rms_px"), opt(d.get("R_robot_cam")), opt(d.get("t_robot_cam")))


def palm_in_camera(hand: Hand, K: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(palm center in the camera frame in meters, reprojection error in px), or None if PnP fails."""
    obj = np.asarray(hand.landmarks_world, dtype=np.float64)
    img = np.asarray(hand.landmarks_px, dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or tvec[2, 0] <= 0:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvec, tvec, useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)  # refine
    if not ok or tvec[2, 0] <= 0:
        return None
    R, _ = cv2.Rodrigues(rvec)
    palm_hand = obj[list(PALM)].mean(axis=0)
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1))))
    return R @ palm_hand + tvec.ravel(), err


def camera_pose_from_marker(corners_px: np.ndarray, marker_size: float, T_robot_marker: np.ndarray,
                            K: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera pose in the robot frame from one ArUco marker's four corners.

    corners_px: (4, 2) in OpenCV's ArUco order (top-left, top-right, bottom-right, bottom-left, seen
    on the printed marker). The marker frame: origin at its center, x to the right, y up, z out of the
    paper. T_robot_marker: 4x4 pose of that frame in the robot frame. Returns (R_robot_cam, t_robot_cam).
    """
    s = marker_size / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_px, dtype=np.float64), K, dist,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise ValueError("couldn't compute the marker pose")
    R_cam_marker, _ = cv2.Rodrigues(rvec)
    T_cam_marker = np.eye(4)
    T_cam_marker[:3, :3], T_cam_marker[:3, 3] = R_cam_marker, tvec.ravel()
    T_robot_cam = T_robot_marker @ np.linalg.inv(T_cam_marker)
    return T_robot_cam[:3, :3], T_robot_cam[:3, 3]


def marker_on_table(x: float, y: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Pose of a marker lying flat on the table, printed side up, centered at (x, y) in the robot
    frame, with its x axis (the printed marker's 'right') rotated yaw_deg from the robot's +x."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T[:3, 3] = [x, y, 0.0]
    return T
