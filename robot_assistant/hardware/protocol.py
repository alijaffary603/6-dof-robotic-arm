"""Serial protocol shared with firmware/arm_controller/arm_controller.ino.

Laptop -> board (one line each, 115200 baud):
    J a1 a2 a3 a4 a5 a6 [G g]   target servo angles in degrees (0..180), optional gripper
    S                            stop: freeze where you are

Board -> laptop:
    P a1 a2 a3 a4 a5 a6 g        current (ramped) servo angles, sent after every J
    READY / anything else        ignored

Joint radians <-> servo degrees:  servo = center + direction * degrees(q)
"""

from __future__ import annotations

import numpy as np

from ..config import GripperConfig, JointConfig, RobotConfig


def joint_to_servo_deg(joint: JointConfig, q: float) -> float:
    return joint.servo.center_deg + joint.servo.direction * float(np.degrees(q))


def servo_to_joint_rad(joint: JointConfig, servo_deg: float) -> float:
    return float(np.radians((servo_deg - joint.servo.center_deg) * joint.servo.direction))


def gripper_to_servo_deg(g: GripperConfig, opening: float) -> float:
    opening = float(np.clip(opening, 0.0, 1.0))
    return g.closed_deg + opening * (g.open_deg - g.closed_deg)


def servo_to_gripper(g: GripperConfig, servo_deg: float) -> float:
    span = g.open_deg - g.closed_deg
    return float(np.clip((servo_deg - g.closed_deg) / span, 0.0, 1.0))


def encode_command(cfg: RobotConfig, q: np.ndarray, gripper: float | None = None) -> bytes:
    angles = [joint_to_servo_deg(j, qi) for j, qi in zip(cfg.joints, q)]
    line = "J " + " ".join(f"{a:.1f}" for a in angles)
    if gripper is not None:
        line += f" G {gripper_to_servo_deg(cfg.gripper, gripper):.1f}"
    return (line + "\n").encode("ascii")


STOP_COMMAND = b"S\n"


def decode_feedback(cfg: RobotConfig, line: bytes) -> tuple[np.ndarray, float | None] | None:
    """Parse a 'P ...' line into (joint radians, gripper opening). Returns None for other lines."""
    parts = line.decode("ascii", errors="replace").strip().split()
    n = len(cfg.joints)
    if not parts or parts[0] != "P" or len(parts) < 1 + n:
        return None
    try:
        values = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    q = np.array([servo_to_joint_rad(j, v) for j, v in zip(cfg.joints, values[:n])])
    gripper = servo_to_gripper(cfg.gripper, values[n]) if len(values) > n else None
    return q, gripper
