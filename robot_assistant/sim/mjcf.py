"""Generate a simple MuJoCo model (capsules) from a robot config.

Used for configs WITHOUT a CAD model, e.g. the placeholder arm in the unit tests. The real arm
uses its CAD export instead (sim/cad_model.py). Generating the model from the config
guarantees the simulator and the kinematics use the same geometry.
"""

from __future__ import annotations

import numpy as np

from ..config import RobotConfig

LINK_RADIUS = 0.018
FINGER_RADIUS = 0.006
LINK_COLORS = ("0.20 0.45 0.85 1", "0.92 0.55 0.15 1")


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _link_geom(name: str, to: np.ndarray, rgba: str) -> str:
    if np.linalg.norm(to) < 1e-6:
        return f'<geom name="{name}" type="sphere" size="{LINK_RADIUS}" rgba="{rgba}"/>'
    return f'<geom name="{name}" type="capsule" fromto="0 0 0 {_fmt(to)}" size="{LINK_RADIUS}" rgba="{rgba}"/>'


def _gripper_xml(cfg: RobotConfig) -> tuple[str, str]:
    """Palm + two sliding fingers + the 'tool' site. Returns (body xml, actuator xml)."""
    tool = np.asarray(cfg.tool_offset, dtype=float)
    length = np.linalg.norm(tool)
    if length < 1e-6:
        raise ValueError("tool_offset must be non-zero")
    d = tool / length
    # Fingers slide along a direction perpendicular to the tool axis (prefer the wrist's y).
    s = np.array([0.0, 1.0, 0.0]) - d[1] * d
    if np.linalg.norm(s) < 1e-6:
        s = np.array([1.0, 0.0, 0.0]) - d[0] * d
    s /= np.linalg.norm(s)

    half = cfg.gripper.max_opening / 2.0
    start, end = 0.45 * tool, tool
    palm_center = 0.35 * tool
    sim = cfg.sim
    body = [
        f'<geom name="palm" type="box" pos="{_fmt(palm_center)}" size="0.012 {half + 0.012:.4f} 0.012" '
        f'rgba="0.3 0.3 0.3 1"/>',
        f'<site name="tool" pos="{_fmt(tool)}" size="0.006" rgba="1 0 0 1"/>',
    ]
    actuators = []
    for name, sign in (("finger_left", 1.0), ("finger_right", -1.0)):
        off = sign * FINGER_RADIUS * s
        body.append(
            f'<body name="{name}">\n'
            f'  <joint name="{name}" type="slide" axis="{_fmt(sign * s)}" range="0 {half:.6g}"/>\n'
            f'  <geom name="{name}" type="capsule" fromto="{_fmt(start + off)} {_fmt(end + off)}" '
            f'size="{FINGER_RADIUS}" rgba="0.25 0.25 0.25 1"/>\n'
            f"</body>"
        )
        actuators.append(
            f'<position name="{name}" joint="{name}" ctrlrange="0 {half:.6g}" kp="{sim.kp:g}" kv="{sim.kv:g}"/>'
        )
    return "\n".join(body), "\n".join(actuators)


def _indent(text: str, spaces: int = 2) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line else line for line in text.splitlines())


def build_mjcf(cfg: RobotConfig, *, human_hand: bool = True, target_marker: bool = True) -> str:
    sim = cfg.sim
    joints = cfg.joints
    gripper_body, gripper_actuators = _gripper_xml(cfg)

    # Build the nested bodies from the gripper outward to the base.
    inner = gripper_body
    for i in reversed(range(len(joints))):
        j = joints[i]
        lo, hi = np.radians(j.limits_deg)
        if i + 1 < len(joints):
            geom = _link_geom(f"{j.name}_geom", np.asarray(joints[i + 1].origin), LINK_COLORS[i % 2])
        else:
            geom = ""  # the last link is the gripper itself
        inner = (
            f'<body name="{j.name}_link" pos="{_fmt(j.origin)}">\n'
            f'  <joint name="{j.name}" axis="{_fmt(j.axis)}" range="{lo:.6f} {hi:.6f}"/>\n'
            + (f"  {geom}\n" if geom else "")
            + _indent(inner)
            + "\n</body>"
        )

    base_height = max(float(joints[0].origin[2]), 0.005)
    arm_actuators = "\n".join(
        f'<position name="{j.name}" joint="{j.name}" '
        f'ctrlrange="{np.radians(j.limits_deg[0]):.6f} {np.radians(j.limits_deg[1]):.6f}" '
        f'forcerange="{-sim.torque_limit:g} {sim.torque_limit:g}"/>'
        for j in joints
    )

    markers = []
    if human_hand:
        markers.append(
            '<body name="human_hand" mocap="true" pos="0.35 0 0.22">\n'
            '  <geom type="sphere" size="0.035" rgba="0.95 0.70 0.55 0.6" contype="0" conaffinity="0"/>\n'
            "</body>"
        )
    if target_marker:
        markers.append(
            '<body name="target" mocap="true" pos="0.25 0 0.2">\n'
            '  <geom type="sphere" size="0.01" rgba="0.1 0.9 0.2 0.8" contype="0" conaffinity="0"/>\n'
            "</body>"
        )

    return f"""<mujoco model="robot_assistant_arm">
  <compiler angle="radian"/>
  <option timestep="{sim.timestep:g}" integrator="implicitfast"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.9 0.9 0.9" rgb2="0.78 0.78 0.78" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="10 10"/>
  </asset>

  <default>
    <joint damping="0.05" armature="{sim.armature:g}"/>
    <!-- Arm geoms collide with the floor but not with each other (self-collision comes later). -->
    <geom contype="2" conaffinity="1" friction="1 0.005 0.0001"/>
    <position kp="{sim.kp:g}" kv="{sim.kv:g}"/>
  </default>

  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="-0.2 0.2 -1" directional="true"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid" contype="1" conaffinity="2"/>
    <body name="base">
      <geom name="base_geom" type="cylinder" pos="0 0 {base_height / 2:.6g}" size="0.05 {base_height / 2:.6g}" rgba="0.15 0.15 0.15 1"/>
{_indent(inner, 6)}
    </body>
{_indent(chr(10).join(markers), 4)}
  </worldbody>

  <actuator>
{_indent(arm_actuators, 4)}
{_indent(gripper_actuators, 4)}
  </actuator>
</mujoco>
"""
