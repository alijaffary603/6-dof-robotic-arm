"""TEST ORACLE: the original numpy implementation, kept only to check the C++ core against.

Forward kinematics and Jacobian for a serial chain of revolute joints.

Each joint frame is built as:  T_i = T_(i-1) @ Trans(origin_i) @ Rot(axis_i, q_i)
which is exactly how MuJoCo nests bodies, so this math and the simulator agree
(tests/test_sim_arm.py checks that they do).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from robot_assistant.kinematics.transforms import homogeneous, rotation_about_axis

if TYPE_CHECKING:
    from robot_assistant.config import RobotConfig


class ArmChain:
    def __init__(self, names, origins, axes, lower, upper, tool_offset):
        self.names = list(names)
        self._origins = np.asarray(origins, dtype=float).reshape(-1, 3)
        axes = np.asarray(axes, dtype=float).reshape(-1, 3)
        self._axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.tool_offset = np.asarray(tool_offset, dtype=float)
        n = len(self.names)
        if not (len(self._origins) == len(self._axes) == len(self.lower) == len(self.upper) == n):
            raise ValueError("names, origins, axes and limits must all have one entry per joint")

    @classmethod
    def from_config(cls, cfg: RobotConfig) -> ArmChain:
        limits = np.radians([j.limits_deg for j in cfg.joints])
        return cls(
            names=[j.name for j in cfg.joints],
            origins=[j.origin for j in cfg.joints],
            axes=[j.axis for j in cfg.joints],
            lower=limits[:, 0],
            upper=limits[:, 1],
            tool_offset=cfg.tool_offset,
        )

    @property
    def n(self) -> int:
        return len(self.names)

    def clamp(self, q: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.lower + margin, self.upper - margin)

    def within_limits(self, q: np.ndarray, tol: float = 1e-9) -> bool:
        q = np.asarray(q, dtype=float)
        return bool(np.all(q >= self.lower - tol) and np.all(q <= self.upper + tol))

    def frames(self, q: np.ndarray) -> np.ndarray:
        """World transforms of every joint frame followed by the tool: shape (n + 1, 4, 4)."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n,):
            raise ValueError(f"expected {self.n} joint angles, got shape {q.shape}")
        out = np.empty((self.n + 1, 4, 4))
        T = np.eye(4)
        for i in range(self.n):
            T = T @ homogeneous(p=self._origins[i]) @ homogeneous(R=rotation_about_axis(self._axes[i], q[i]))
            out[i] = T
        out[self.n] = T @ homogeneous(p=self.tool_offset)
        return out

    def fk(self, q: np.ndarray) -> np.ndarray:
        """4x4 world pose of the tool (point between the fingertips)."""
        return self.frames(q)[-1]

    def points(self, q: np.ndarray) -> np.ndarray:
        """World positions of every joint plus the tool: shape (n + 1, 3)."""
        return self.frames(q)[:, :3, 3]

    def jacobian(self, q: np.ndarray, frames: np.ndarray | None = None) -> np.ndarray:
        """Geometric Jacobian at the tool, shape (6, n): rows 0-2 linear, rows 3-5 angular velocity."""
        F = self.frames(q) if frames is None else frames
        p_tool = F[-1, :3, 3]
        J = np.zeros((6, self.n))
        for i in range(self.n):
            z = F[i, :3, :3] @ self._axes[i]  # joint axis in world coordinates
            J[:3, i] = np.cross(z, p_tool - F[i, :3, 3])
            J[3:, i] = z
        return J
