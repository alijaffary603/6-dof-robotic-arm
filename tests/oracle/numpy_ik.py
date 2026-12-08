"""TEST ORACLE: the original numpy implementation, kept only to check the C++ core against.

Inverse kinematics: "put the gripper here" -> joint angles.

Method: damped least squares (also called Levenberg-Marquardt IK).
Each iteration measures the pose error e and solves

    dq = J^T (J J^T + lambda^2 I)^-1 e

The damping term lambda keeps steps sane near singularities (e.g. arm fully
stretched), where plain pseudo-inverse IK makes the joints spin wildly.

Three orientation modes:
  * position only                      (target_rotation=None, target_axis=None)
  * full orientation                   (target_rotation=3x3 matrix)
  * approach axis only, roll is free   (target_axis=vector)
    -> "point the gripper at the person's palm, I don't care about wrist roll".
       Leaving roll free gives the solver an extra degree of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numpy_chain import ArmChain
from robot_assistant.kinematics.transforms import any_perpendicular, rotation_error


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_error: float  # m
    orientation_error: float  # rad
    iterations: int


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
    """Solve IK starting from `q_seed` (use the current joint angles for smooth tracking).

    `orientation_weight` converts radians into "meters" so the solver can trade off
    position vs. orientation error: 0.2 means 1 rad of error counts like 20 cm.
    `restarts` > 0 retries from random poses if the first attempt fails; use it for
    one-off targets, not inside a tracking loop (random restarts make the arm jump).
    """
    if target_rotation is not None and target_axis is not None:
        raise ValueError("pass target_rotation or target_axis, not both")
    args = dict(
        target_position=np.asarray(target_position, dtype=float),
        target_rotation=None if target_rotation is None else np.asarray(target_rotation, dtype=float),
        target_axis=None if target_axis is None else _unit(np.asarray(target_axis, dtype=float)),
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        max_iterations=max_iterations,
        damping=damping,
        max_step=max_step,
        orientation_weight=orientation_weight,
    )
    best = _solve_once(chain, np.asarray(q_seed, dtype=float), **args)
    if best.success or restarts <= 0:
        return best
    rng = np.random.default_rng(rng)
    for _ in range(restarts):
        result = _solve_once(chain, rng.uniform(chain.lower, chain.upper), **args)
        if result.success:
            return result
        if _cost(result, orientation_weight) < _cost(best, orientation_weight):
            best = result
    return best


def _solve_once(
    chain: ArmChain,
    q_seed: np.ndarray,
    *,
    target_position,
    target_rotation,
    target_axis,
    position_tolerance,
    orientation_tolerance,
    max_iterations,
    damping,
    max_step,
    orientation_weight,
) -> IKResult:
    q = chain.clamp(q_seed)
    w = orientation_weight
    pos_err = rot_err = np.inf
    for it in range(max_iterations + 1):
        F = chain.frames(q)
        T = F[-1]
        e_pos = target_position - T[:3, 3]
        pos_err = float(np.linalg.norm(e_pos))
        J_full = chain.jacobian(q, F)

        if target_rotation is not None:
            e_rot = rotation_error(T[:3, :3], target_rotation)
            rot_err = float(np.linalg.norm(e_rot))
            J = np.vstack([J_full[:3], w * J_full[3:]])
            e = np.concatenate([e_pos, w * e_rot])
        elif target_axis is not None:
            z = T[:3, 2]
            e_rot, rot_err = _axis_error(z, target_axis)
            # Rotation about z doesn't move the approach axis, so remove that direction
            # from the angular rows; the solver is then free to use it for other goals.
            P = np.eye(3) - np.outer(z, z)
            J = np.vstack([J_full[:3], w * (P @ J_full[3:])])
            e = np.concatenate([e_pos, w * e_rot])
        else:
            rot_err = 0.0
            J = J_full[:3]
            e = e_pos

        if pos_err <= position_tolerance and rot_err <= orientation_tolerance:
            return IKResult(q, True, pos_err, rot_err, it)
        if it == max_iterations:
            break

        dq = _dls_step(J, e, damping)
        # Joints already at a limit and being pushed further would just get clamped,
        # which stalls the solver. Freeze them for this step so the others compensate.
        pinned = ((q <= chain.lower + 1e-9) & (dq < 0)) | ((q >= chain.upper - 1e-9) & (dq > 0))
        if np.any(pinned) and not np.all(pinned):
            J = J.copy()
            J[:, pinned] = 0.0
            dq = _dls_step(J, e, damping)
        biggest = np.max(np.abs(dq))
        if biggest > max_step:
            dq *= max_step / biggest
        q = chain.clamp(q + dq)

    return IKResult(q, False, pos_err, rot_err, max_iterations)


def _dls_step(J: np.ndarray, e: np.ndarray, damping: float) -> np.ndarray:
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(len(e)), e)


def _axis_error(z: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotation vector that turns direction z onto direction target, and its angle."""
    cos_a = float(np.clip(np.dot(z, target), -1.0, 1.0))
    angle = float(np.arccos(cos_a))
    axis = np.cross(z, target)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        if cos_a > 0:
            return np.zeros(3), 0.0
        axis, s = any_perpendicular(z), 1.0  # pointing exactly backwards: rotate about anything
    return angle * axis / s, angle


def _cost(r: IKResult, w: float) -> float:
    return r.position_error + w * r.orientation_error


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("target_axis must be non-zero")
    return v / n
