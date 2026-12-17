"""The team's real arm: CAD model (assets/arm/arm.xml) vs robot.yaml vs our kinematics."""

import mujoco
import numpy as np
import pytest

from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation, SafetyShield
from robot_assistant.sim.cad_model import PAD_MESHES, derive_kinematics
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.sim.scenarios import make_controller
from robot_assistant.skills import RecklessController, ScriptedHandover

from .test_handover_sim import _assert_never_closes_in_inside_stop_zone, _closest_actual, _run

# A comfortable handover distance for this arm (palm 44 cm out, gripper ~32 cm out).
HAND_CENTER = (0.44, 0.0, 0.25)


@pytest.fixture(scope="module")
def arm(real_cfg):
    return SimArm(real_cfg)


def test_robot_yaml_matches_the_cad_model(real_cfg):
    """If this fails after a CAD re-export, run: python scripts/import_arm_model.py --write"""
    derived = derive_kinematics(real_cfg.cad.file, real_cfg.cad.mount_yaw_deg, real_cfg.joint_names,
                                real_cfg.gripper.joint)
    for yaml_joint, cad_joint in zip(real_cfg.joints, derived.joints, strict=True):
        np.testing.assert_allclose(yaml_joint.origin, cad_joint.origin, atol=1e-5, err_msg=yaml_joint.name)
        np.testing.assert_allclose(yaml_joint.axis, cad_joint.axis, atol=1e-5, err_msg=yaml_joint.name)
        np.testing.assert_allclose(yaml_joint.limits_deg, cad_joint.limits_deg, atol=0.01, err_msg=yaml_joint.name)
    np.testing.assert_allclose(real_cfg.tool_offset, derived.tool_offset, atol=1e-5)
    if real_cfg.gripper.joint is not None:  # a claw with no joint in the CAD has no angle limits to compare
        np.testing.assert_allclose([real_cfg.gripper.open_deg, real_cfg.gripper.closed_deg],
                                   derived.gripper_limits_deg, atol=0.01)


def test_our_kinematics_match_mujoco_on_the_cad_model(arm):
    """C++ FK from robot.yaml and MuJoCo on the CAD meshes must agree on where the tool is."""
    m, d = arm.model, mujoco.MjData(arm.model)
    site = m.site("tool").id
    rng = np.random.default_rng(0)
    for _ in range(500):
        q = rng.uniform(arm.chain.lower, arm.chain.upper)
        d.qpos[arm._qpos] = q
        mujoco.mj_kinematics(m, d)
        T = arm.chain.fk(q)
        np.testing.assert_allclose(T[:3, 3], d.site_xpos[site], atol=1e-5)
        np.testing.assert_allclose(T[:3, :3], d.site_xmat[site].reshape(3, 3), atol=1e-5)


def test_tool_point_is_between_the_grip_pads(arm):
    m, d = arm.model, arm.data
    arm.reset(gripper=0.5)
    pads = [i for i in range(m.ngeom) if m.geom_dataid[i] in [m.mesh(n).id for n in PAD_MESHES]]
    midpoint = d.geom_xpos[pads].mean(axis=0)
    assert np.linalg.norm(d.site("tool").xpos - midpoint) < 0.005


def test_gripper_opens_and_closes(arm):
    if arm.fixed_claw:
        pytest.skip("the CAD claw has no joint (mates fixed): no pads move; tests/test_fixed_claw.py covers it")
    m, d = arm.model, arm.data
    pads = [i for i in range(m.ngeom) if m.geom_dataid[i] in [m.mesh(n).id for n in PAD_MESHES]]
    gaps = {}
    for g in (1.0, 0.0):
        arm.reset(gripper=0.5)
        arm.command(arm.joint_positions(), gripper=g)
        arm.advance(1.0)
        gaps[g] = np.linalg.norm(d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]])
    assert gaps[1.0] > 0.050  # CAD: 55 mm between the pads fully open
    assert gaps[0.0] < 0.005


def test_reset_starts_with_the_gear_train_consistent(arm):
    """Coupled finger joints are set with the gripper at reset, so nothing jumps on the first step."""
    if arm.fixed_claw:
        pytest.skip("the CAD claw has no joint (mates fixed): no gear train to keep consistent")
    arm.reset(gripper=0.3)
    before = arm.data.qpos.copy()
    arm.advance(arm.model.opt.timestep)
    assert np.max(np.abs(arm.data.qpos - before)[: arm.model.nq - 7]) < 1e-3  # ignore the free cube


def test_holds_home_against_gravity(real_cfg, arm):
    arm.reset()
    arm.command(real_cfg.home)
    arm.advance(2.0)
    sag = np.abs(arm.joint_positions() - real_cfg.home)
    assert np.max(sag) < np.radians(1.0)
    assert np.all(np.abs(arm.data.actuator_force[arm._act]) < real_cfg.sim.torque_limit * 0.9)


def test_handover_follows_a_slowly_moving_hand(real_cfg):
    arm = SimArm(real_cfg)
    shield = SafetyShield(arm.chain, real_cfg.safety, real_cfg.max_joint_speed)
    ctrl = ScriptedHandover(arm.chain, shield)
    path = SyntheticHandPath(center=HAND_CENTER, lunge_every=0)
    errors, faults = [], 0
    while arm.time < 12.0:
        now = arm.time
        step = ctrl.step(arm.joint_positions(), HumanObservation(points=[path.position(now)], timestamp=now), now, 0.02)
        arm.command(step.q_command)
        arm.advance(0.02)
        faults += step.tracking_fault
        if now > 4.0:
            errors.append(np.linalg.norm(arm.chain.fk(arm.joint_positions())[:3, 3] - step.target_position))
            assert step.ik.success
    assert np.mean(errors) < 0.02, f"mean tracking error {np.mean(errors) * 100:.1f} cm"
    assert faults == 0


def test_handover_backs_off_when_the_hand_lunges(real_cfg):
    path = SyntheticHandPath(center=HAND_CENTER, lunge_every=3.0, lunge_start=3.0, lunge_depth=0.2,
                             lunge_duration=0.5)
    _, shield, log = _run(real_cfg, path, seconds=12.0)
    _assert_never_closes_in_inside_stop_zone(real_cfg, shield, log)


def test_shield_stops_a_reckless_policy_on_the_real_arm(real_cfg):
    tool = real_cfg.chain().fk(real_cfg.home)[:3, 3]
    still_hand = SyntheticHandPath(center=tuple(tool + [0.0, 0.14, 0.0]), amplitude=(0.0, 0.0, 0.0), lunge_every=0)
    _, shield, log = _run(real_cfg, still_hand, seconds=6.0, controller=RecklessController)
    assert shield.reason_counts["too_close"] > 0
    _assert_never_closes_in_inside_stop_zone(real_cfg, shield, log, require_entry=False)
    closest = _closest_actual(shield, log)
    assert 0.95 * real_cfg.safety.stop_distance < closest < 1.2 * real_cfg.safety.stop_distance


def _degrees_from_upright(arm) -> float:
    """How far the gripper is turned about its own pointing axis from "servo box straight up":
    0 = box on top, 180 = box underneath. Tilting the gripper up or down doesn't change it."""
    m, d = arm.model, arm.data
    box = [i for i in range(m.ngeom) if m.geom_dataid[i] == m.mesh("STS3215_body").id
           and m.body(m.geom_bodyid[i]).name == "gripper"]
    assert len(box) == 1
    tool = d.site("tool")
    forward = tool.xmat.reshape(3, 3)[:, 2]
    side, up = (v - (v @ forward) * forward for v in (d.geom_xpos[box[0]] - tool.xpos, np.array([0.0, 0.0, 1.0])))
    return float(np.degrees(np.arccos(np.clip(side @ up / (np.linalg.norm(side) * np.linalg.norm(up)), -1, 1))))


def test_gripper_servo_box_is_on_top_at_home(arm):
    arm.reset()
    mujoco.mj_forward(arm.model, arm.data)
    assert _degrees_from_upright(arm) < 5


@pytest.mark.parametrize("name", ["follow", "predictive"])
def test_gripper_stays_the_right_way_up_while_following(real_cfg, name):
    """Wrist roll barely changes where the gripper points, so without arm.pointing_roll it drifted all the
    way round and the servo box ended up underneath."""
    rng = np.random.default_rng(0)
    for _ in range(8):
        center = (rng.uniform(0.34, 0.50), rng.uniform(-0.2, 0.2), rng.uniform(0.15, 0.35))
        arm = SimArm(real_cfg)
        core = ControlCore(real_cfg, arm.chain, make_controller(name, real_cfg, arm.chain), 0.02)
        core.request(RobotEvent.ENABLE)
        core.request(RobotEvent.START)
        path = SyntheticHandPath(center=center, lunge_every=6.0)
        while arm.time < 10.0:
            now = arm.time
            out = core.update(now, arm.measure(now), HumanObservation(points=[path.position(now)], timestamp=now))
            arm.set_torque(out.torque)
            arm.command(out.q_command)
            arm.advance(0.02)
            assert _degrees_from_upright(arm) < 20, f"hand around {np.round(center, 2)}, t = {now:.1f} s"
        assert core.state == RobotState.ACTIVE


def test_pointing_roll_is_not_a_joint_limit(real_cfg):
    chain = real_cfg.chain()
    np.testing.assert_allclose(np.degrees([chain.lower[-1], chain.upper[-1]]), real_cfg.joints[-1].limits_deg)
    np.testing.assert_allclose(np.degrees([chain.pointing.lower[-1], chain.pointing.upper[-1]]),
                               real_cfg.pointing_roll_deg)
    np.testing.assert_allclose(chain.pointing.lower[:-1], chain.lower[:-1])
