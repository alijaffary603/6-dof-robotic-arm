"""The team's CAD-exported MuJoCo model (assets/arm/arm.xml), used for simulation.

The XML comes out of SolidWorks and is treated as read-only input: re-export it and drop it in.
Everything we add is applied while loading, with MjSpec:
  * which way the arm faces (`cad.mount_yaw`), so the arm's front points along +x,
  * the servo settings from robot.yaml (stiffness, damping, torque limit),
  * the `tool` site (the point between the grip pads that our kinematics call the tool),
  * mocap markers for the person's hand and the IK target.

The joint geometry in robot.yaml is DERIVED from the same file (`derive_kinematics`, run by
scripts/import_arm_model.py), and tests/test_cad_model.py fails if the two ever disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..config import PROJECT_ROOT, RobotConfig

# The two grip pads in the CAD. The tool point is halfway between their centers.
PAD_MESHES = ("Pincher_LH_Grip_Pad", "Pincher_RH_Grip_Pad")
BASE_BODY = "base"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_spec(xml_path: str | Path, mount_yaw_deg: float) -> mujoco.MjSpec:
    """Load the CAD model and turn the whole arm about the world z axis by `mount_yaw_deg`."""
    spec = mujoco.MjSpec.from_file(str(resolve(xml_path)))
    base = spec.body(BASE_BODY)
    if base is None:
        raise ValueError(f"{xml_path}: no body named {BASE_BODY!r}")
    half = np.radians(mount_yaw_deg) / 2.0
    mount = spec.worldbody.add_frame(quat=[np.cos(half), 0.0, 0.0, np.sin(half)])
    base.set_frame(mount)
    return spec


def sync_coupled_joints(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Set every joint driven by a joint-equality constraint (gear trains, linkages) to the
    position its constraint requires, so a reset doesn't start with violated constraints."""
    for _ in range(2):  # two passes handle one joint driving another that drives a third
        for e in range(model.neq):
            if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or not model.eq_active0[e]:
                continue
            a1 = model.jnt_qposadr[model.eq_obj1id[e]]
            a2 = model.jnt_qposadr[model.eq_obj2id[e]]
            x = data.qpos[a2] - model.qpos0[a2]
            c = model.eq_data[e]
            data.qpos[a1] = model.qpos0[a1] + c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4


@dataclass(frozen=True)
class DerivedJoint:
    name: str
    origin: np.ndarray  # from the previous joint's point (or the world origin), meters
    axis: np.ndarray  # unit vector, world frame at q = 0
    limits_deg: tuple[float, float]


@dataclass(frozen=True)
class DerivedArm:
    joints: tuple[DerivedJoint, ...]
    tool_offset: np.ndarray  # last joint's point -> tool point, meters
    gripper_limits_deg: tuple[float, float] | None


def _zero_pose(model: mujoco.MjModel, joint_names, gripper_joint: str | None) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    for name in list(joint_names) + ([gripper_joint] if gripper_joint else []):
        data.qpos[model.joint(name).qposadr[0]] = 0.0
    sync_coupled_joints(model, data)
    mujoco.mj_kinematics(model, data)
    return data


def derive_kinematics(
    xml_path: str | Path,
    mount_yaw_deg: float,
    joint_names: list[str],
    gripper_joint: str | None = "gripper",
    pad_meshes: tuple[str, str] = PAD_MESHES,
) -> DerivedArm:
    """Read the serial chain out of the CAD model, in the format robot.yaml uses.

    At q = 0 our kinematics keep every joint frame parallel to the world, so a chain is fully
    described by where each joint axis is and which way it points at q = 0. A revolute joint
    can be anchored anywhere along its axis without changing the kinematics; we use the point
    on the axis nearest the previous joint's point, which gives the shortest polyline for the
    safety shield's distance checks.
    """
    model = load_spec(xml_path, mount_yaw_deg).compile()
    data = _zero_pose(model, joint_names, gripper_joint)

    joints = []
    prev = np.zeros(3)
    for i, name in enumerate(joint_names):
        j = model.joint(name)
        if j.type[0] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"{name}: only hinge joints are supported")
        anchor, axis = data.xanchor[j.id].copy(), data.xaxis[j.id].copy()
        point = anchor if i == 0 else anchor + np.dot(prev - anchor, axis) * axis
        lo, hi = np.degrees(model.jnt_range[j.id])
        joints.append(DerivedJoint(name, point - prev, axis, (float(lo), float(hi))))
        prev = point

    pads = []
    for mesh in pad_meshes:
        mesh_id = model.mesh(mesh).id
        geoms = [g for g in range(model.ngeom) if model.geom_dataid[g] == mesh_id]
        if len(geoms) != 1:
            raise ValueError(f"expected exactly one geom using mesh {mesh!r}, found {len(geoms)}")
        pads.append(data.geom_xpos[geoms[0]])
    tool = (pads[0] + pads[1]) / 2.0

    gripper_limits = None
    if gripper_joint:
        lo, hi = np.degrees(model.jnt_range[model.joint(gripper_joint).id])
        gripper_limits = (float(lo), float(hi))
    return DerivedArm(tuple(joints), tool - prev, gripper_limits)


def build_cad_model(cfg: RobotConfig, *, human_hand: bool = True, target_marker: bool = True,
                    tools: bool = True) -> mujoco.MjModel:
    """Compile the CAD model with our servo settings, tool site and markers added."""
    if cfg.cad is None:
        raise ValueError("config has no `cad` section")
    spec = load_spec(cfg.cad.file, cfg.cad.mount_yaw_deg)
    sim = cfg.sim
    spec.option.timestep = sim.timestep
    for j in cfg.joints:
        act = spec.actuator(j.name)
        if act is None:
            raise ValueError(f"{cfg.cad.file}: no actuator named {j.name!r}")
        act.gainprm[0] = sim.kp
        act.biasprm[1] = -sim.kp
        act.biasprm[2] = -sim.kv
        act.forcerange = [-sim.torque_limit, sim.torque_limit]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        spec.joint(j.name).armature = sim.armature

    # Put the tool site where our kinematics say the tool is, with the same orientation
    # (at q = 0 our tool frame is parallel to the world frame).
    model = spec.compile()
    data = _zero_pose(model, cfg.joint_names, cfg.gripper.joint)
    last = model.joint(cfg.joint_names[-1])
    body = model.body(model.jnt_bodyid[last.id])
    tool_world = cfg.chain().fk(np.zeros(len(cfg.joints)))[:3, 3]
    R = data.xmat[body.id].reshape(3, 3)
    q_local = np.zeros(4)
    mujoco.mju_negQuat(q_local, data.xquat[body.id])
    spec.body(body.name).add_site(
        name="tool",
        pos=R.T @ (tool_world - data.xpos[body.id]),
        quat=q_local,
        size=[0.006, 0, 0],
        rgba=[1, 0, 0, 1],
        group=2,
    )

    if human_hand:
        hand = spec.worldbody.add_body(name="human_hand", mocap=True, pos=[0.35, 0, 0.22])
        hand.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.035, 0, 0], rgba=[0.95, 0.7, 0.55, 0.6],
                      contype=0, conaffinity=0)
    if target_marker:
        target = spec.worldbody.add_body(name="target", mocap=True, pos=[0.25, 0, 0.2])
        target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], rgba=[0.1, 0.9, 0.2, 0.8],
                        contype=0, conaffinity=0)
    if tools and cfg.tools:
        # Visual-only tools (mocap bodies, no collisions): sim/handover_world.py decides who holds them.
        # Frame: origin at the grasp point, +z toward the handle's end.
        for tool in cfg.tools.values():
            # In the rack: +z (toward the handle) along the tool's axis (tilted down, handle outward).
            z = tool.axis
            x = np.cross([0.0, 1.0, 0.0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
            x /= np.linalg.norm(x)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
            body = spec.worldbody.add_body(name=f"tool_{tool.name}", mocap=True, pos=list(tool.grasp),
                                           quat=quat.tolist())
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.013, 0, 0],
                          fromto=[0, 0, 0.015, 0, 0, tool.handle], rgba=[0.9, 0.35, 0.1, 1], contype=0, conaffinity=0)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.003, 0, 0],
                          fromto=[0, 0, -tool.shaft, 0, 0, 0.015], rgba=[0.75, 0.75, 0.8, 1], contype=0,
                          conaffinity=0)
    return spec.compile()
