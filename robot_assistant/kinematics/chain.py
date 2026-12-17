"""Forward kinematics and Jacobian: a thin Python wrapper over the C++ core (cpp/src/kinematics.cpp).

There is exactly one implementation of the math, in C++. This class keeps the numpy-friendly
API the rest of the Python code (simulator, safety shield, tests) already uses.
The original numpy implementation lives on in tests/oracle/ as a reference for parity tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import _core

if TYPE_CHECKING:
    from ..config import RobotConfig


class ArmChain:
    def __init__(self, names, origins, axes, lower, upper, tool_offset):
        names = list(names)
        origins = np.asarray(origins, dtype=float).reshape(-1, 3)
        axes = np.asarray(axes, dtype=float).reshape(-1, 3)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if not (len(origins) == len(axes) == len(lower) == len(upper) == len(names)):
            raise ValueError("names, origins, axes and limits must all have one entry per joint")
        self._model = _core.ArmModel(
            [_core.JointSpec(n, o, a, lo, hi) for n, o, a, lo, hi in zip(names, origins, axes, lower, upper)],
            np.asarray(tool_offset, dtype=float),
        )
        self.names = names
        self._origins, self._axes = origins, axes
        self.lower = np.asarray(self._model.lower)
        self.upper = np.asarray(self._model.upper)
        self.tool_offset = np.asarray(self._model.tool_offset)
        # The same arm with the wrist roll kept to arm.pointing_roll: solve_pointing_ik uses it.
        self.pointing: ArmChain = self

    @classmethod
    def from_config(cls, cfg: RobotConfig) -> ArmChain:
        limits = np.radians([j.limits_deg for j in cfg.joints])
        chain = cls(
            names=[j.name for j in cfg.joints],
            origins=[j.origin for j in cfg.joints],
            axes=[j.axis for j in cfg.joints],
            lower=limits[:, 0],
            upper=limits[:, 1],
            tool_offset=cfg.tool_offset,
        )
        if cfg.pointing_roll_deg is not None:
            chain.pointing = chain.with_roll_range(*np.radians(cfg.pointing_roll_deg))
        return chain

    def with_roll_range(self, lower: float, upper: float) -> ArmChain:
        """The same arm with its last joint (wrist roll) kept in [lower, upper] rad, within its real limits."""
        lo, hi = self.lower.copy(), self.upper.copy()
        lo[-1], hi[-1] = max(lo[-1], lower), min(hi[-1], upper)
        return ArmChain(self.names, self._origins, self._axes, lo, hi, self.tool_offset)

    @property
    def model(self) -> _core.ArmModel:
        """The underlying C++ model (pass this to C++ functions such as solve_ik)."""
        return self._model

    @property
    def n(self) -> int:
        return self._model.dof

    def clamp(self, q: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return self._model.clamp(np.asarray(q, dtype=float), margin)

    def within_limits(self, q: np.ndarray, tol: float = 1e-9) -> bool:
        return self._model.within_limits(np.asarray(q, dtype=float), tol)

    def frames(self, q: np.ndarray) -> np.ndarray:
        """World transforms of every joint frame followed by the tool: shape (n + 1, 4, 4)."""
        return self._model.frames(np.asarray(q, dtype=float))

    def fk(self, q: np.ndarray) -> np.ndarray:
        """4x4 world pose of the tool (point between the fingertips)."""
        return self._model.fk(np.asarray(q, dtype=float))

    def points(self, q: np.ndarray) -> np.ndarray:
        """World positions of every joint plus the tool: shape (n + 1, 3)."""
        return self._model.points(np.asarray(q, dtype=float))

    def jacobian(self, q: np.ndarray, frames: np.ndarray | None = None) -> np.ndarray:
        """Geometric Jacobian at the tool, shape (6, n). `frames` is accepted for API compatibility."""
        return self._model.jacobian(np.asarray(q, dtype=float))
