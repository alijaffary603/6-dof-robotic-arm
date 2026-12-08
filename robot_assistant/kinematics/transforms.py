"""Small rotation/transform helpers (numpy only, no robotics library)."""

from __future__ import annotations

import numpy as np


def rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 rotation matrix for `angle` radians about unit vector `axis` (Rodrigues' formula)."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def homogeneous(R: np.ndarray | None = None, p: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle). Inverse of rotation_about_axis.

    Implemented in C++ (cpp/src/rotation.cpp), which also fixes a wrong-sign bug near
    180 degrees that the original numpy version had.
    """
    from .. import _core

    return np.asarray(_core.log_so3(np.asarray(R, dtype=float)))


def rotation_error(R_current: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """World-frame rotation vector that turns R_current into R_target."""
    return log_so3(np.asarray(R_target) @ np.asarray(R_current).T)


def any_perpendicular(v: np.ndarray) -> np.ndarray:
    """Some unit vector perpendicular to v."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    p = np.cross(v, helper)
    return p / np.linalg.norm(p)
