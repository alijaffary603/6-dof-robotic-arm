"""Inverse kinematics: "put the gripper here" -> joint angles. Implemented in C++ (cpp/src/ik.cpp).

Method: damped least squares,  dq = J^T (J J^T + lambda^2 I)^-1 e.  Orientation modes:
  * position only                      (target_rotation=None, target_axis=None)
  * full orientation                   (target_rotation=3x3 matrix)
  * approach axis only, roll is free   (target_axis=vector)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import _core
from .chain import ArmChain


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_error: float  # m
    orientation_error: float  # rad
    iterations: int
    min_singular_value: float = float("nan")  # of the position Jacobian; ~0 means near a singularity


def solve_ik(
    chain: ArmChain,
    target_position: np.ndarray,
    q_seed: np.ndarray,
    *,
    target_rotation: np.ndarray | None = None,
    target_axis: np.ndarray | None = None,
    position_tolerance: float = 1e-3,
    orientation_tolerance: float = np.radians(1.0),
    max_iterations: int = 100,
    damping: float = 0.01,
    max_step: float = 0.25,
    orientation_weight: float = 0.2,
    restarts: int = 0,
    rng: np.random.Generator | int | None = None,
) -> IKResult:
    """Solve IK starting from `q_seed` (use the current joint reference for smooth tracking).

    `restarts` > 0 retries from random poses if the first attempt fails; use it for one-off
    targets, not inside a tracking loop. Restarts are deterministic: `rng` may be an int seed,
    a numpy Generator (a seed is drawn from it), or None (seed 0).
    """
    if target_rotation is not None and target_axis is not None:
        raise ValueError("pass target_rotation or target_axis, not both")
    if target_axis is not None and np.linalg.norm(target_axis) < 1e-12:
        raise ValueError("target_axis must be non-zero")
    opts = _core.IkOptions()
    opts.position_tolerance = position_tolerance
    opts.orientation_tolerance = orientation_tolerance
    opts.max_iterations = max_iterations
    opts.damping = damping
    opts.max_step = max_step
    opts.orientation_weight = orientation_weight
    opts.restarts = restarts
    opts.seed = _seed_from(rng)
    r = _core.solve_ik(
        chain.model,
        np.asarray(target_position, dtype=float),
        np.asarray(q_seed, dtype=float),
        rotation=None if target_rotation is None else np.asarray(target_rotation, dtype=float),
        axis=None if target_axis is None else np.asarray(target_axis, dtype=float),
        options=opts,
    )
    return IKResult(np.asarray(r.q), r.success, r.position_error, r.orientation_error, r.iterations,
                    r.min_singular_value)


def _seed_from(rng: np.random.Generator | int | None) -> int:
    if rng is None:
        return 0
    if isinstance(rng, np.random.Generator):
        return int(rng.integers(0, 2**63))
    return int(rng)


def solve_pointing_ik(chain: ArmChain, target_position: np.ndarray, q_seed: np.ndarray, axis: np.ndarray,
                      **kwargs) -> IKResult:
    """Point the gripper along `axis` at `target_position`, the right way up: wrist roll stays in
    robot.yaml's arm.pointing_roll (any roll if that is null). Other options as in solve_ik."""
    return solve_ik(chain.pointing, target_position, q_seed, target_axis=axis, **kwargs)
