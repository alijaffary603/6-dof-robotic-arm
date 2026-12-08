"""3D positions from two calibrated cameras (e.g. two iPhones at different angles).

A single camera only tells you the DIRECTION to a point. Two cameras give two
viewing rays; where they (nearly) cross is the point's 3D position.

Convention: a world point X maps into a camera as x_cam = R @ X + t, and the
projection matrix is P = K @ [R | t]. K, R, t come from camera calibration
(checkerboard for K, an ArUco marker at a known spot on the table for R, t).
"""

from __future__ import annotations

import cv2
import numpy as np


def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(K, dtype=float) @ np.hstack([np.asarray(R, dtype=float), np.asarray(t, dtype=float).reshape(3, 1)])


def project(P: np.ndarray, points: np.ndarray) -> np.ndarray:
    """World points (N, 3) -> pixel coordinates (N, 2)."""
    X = np.hstack([np.atleast_2d(points), np.ones((len(np.atleast_2d(points)), 1))])
    x = (P @ X.T).T
    return x[:, :2] / x[:, 2:3]


def triangulate(P1: np.ndarray, P2: np.ndarray, uv1: np.ndarray, uv2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matching pixels in two cameras -> (world points (N, 3), reprojection error in pixels (N,)).

    A large reprojection error (more than a few pixels) means the two detections
    probably aren't the same physical point, or the calibration is off.
    """
    uv1 = np.atleast_2d(np.asarray(uv1, dtype=float))
    uv2 = np.atleast_2d(np.asarray(uv2, dtype=float))
    Xh = cv2.triangulatePoints(np.asarray(P1, float), np.asarray(P2, float), uv1.T, uv2.T)
    X = (Xh[:3] / Xh[3]).T
    err = (np.linalg.norm(project(P1, X) - uv1, axis=1) + np.linalg.norm(project(P2, X) - uv2, axis=1)) / 2.0
    return X, err
