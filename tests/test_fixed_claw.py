"""A CAD export whose claw can't move (no gripper joint, e.g. the mates were fixed while it was being
redesigned) still works: the claw's parts define the tool point, and the sim tracks the opening as a number.

The fixed-claw model is made from the real one by deleting the claw's joints, their gear couplings and its
servo, so the claw stays welded at its CAD pose."""

import dataclasses
import re

import numpy as np
import pytest

from robot_assistant.config import PROJECT_ROOT
from robot_assistant.hardware import SimArm
from robot_assistant.sim.cad_model import derive_kinematics
from robot_assistant.sim.handover_world import TOOL_WIDTH
from robot_assistant.sim.realism import RealisticSimArm

from .test_handover_task import FULL_SEQUENCE, Scene


@pytest.fixture(scope="module")
def fixed_cfg(real_cfg, tmp_path_factory):
    xml = (PROJECT_ROOT / real_cfg.cad.file).read_text()
    meshes = (PROJECT_ROOT / real_cfg.cad.file).parent / "meshes"
    xml = re.sub(r'\s*<joint name="(gripper|\w+_pin)"[^>]*/>', "", xml)
    xml = re.sub(r"\s*<equality>.*?</equality>", "", xml, flags=re.S)
    xml = re.sub(r'\s*<position name="gripper"[^>]*/>', "", xml)
    xml = xml.replace('meshdir="meshes"', f'meshdir="{meshes}"')
    assert '<joint name="gripper"' not in xml
    path = tmp_path_factory.mktemp("fixed_claw") / "arm.xml"
    path.write_text(xml)
    return dataclasses.replace(real_cfg, cad=dataclasses.replace(real_cfg.cad, file=str(path)),
                               gripper=dataclasses.replace(real_cfg.gripper, joint=None))


def test_tool_point_comes_from_the_fixed_claws_pads(real_cfg, fixed_cfg):
    derived = derive_kinematics(fixed_cfg.cad.file, fixed_cfg.cad.mount_yaw_deg, fixed_cfg.joint_names, None)
    assert derived.gripper_limits_deg is None
    # Welded at its CAD pose, the claw puts its pads where the moving one has them at joint angle 0.
    np.testing.assert_allclose(derived.tool_offset, real_cfg.tool_offset, atol=1e-5)


@pytest.mark.parametrize("arm_class", [SimArm, RealisticSimArm])
def test_claw_opens_and_closes_at_a_servo_pace(fixed_cfg, arm_class):
    arm = arm_class(fixed_cfg)
    assert arm.fixed_claw and arm.gripper_opening() == 1.0
    arm.command(arm.joint_positions(), gripper=0.0)
    arm.advance(0.1)
    assert 0.0 < arm.gripper_opening() < 1.0  # not instant
    arm.advance(1.0)
    assert arm.gripper_opening() == pytest.approx(0.0, abs=1e-9)
    # Closing on a tool: every tick, like the handover world (command, then the jaws stop on the shaft).
    arm.command(arm.joint_positions(), gripper=1.0)
    arm.advance(1.0)
    openings = []
    for _ in range(50):
        arm.command(arm.joint_positions(), gripper=0.0)
        arm.stop_jaws_at(TOOL_WIDTH)
        arm.advance(0.02)
        openings.append(arm.gripper_opening())
    assert min(openings) == pytest.approx(TOOL_WIDTH) and openings[-1] == pytest.approx(TOOL_WIDTH)


def test_moving_claw_still_has_its_joint(real_cfg):
    assert not SimArm(real_cfg).fixed_claw


def test_full_handover_with_a_fixed_claw(fixed_cfg):
    from robot_assistant.sim.handover_world import SimPerson

    scene = Scene(fixed_cfg, SimPerson())
    scene.request()
    assert scene.run(40.0, until=lambda: scene.task.phase == "idle" and scene.world.holder == "hand")
    assert scene.phases == FULL_SEQUENCE
    assert not any(out.faults.any() for _, _, out, _ in scene.log)
    assert np.linalg.norm(scene.world.handle_end() - scene.person.palm) < 0.03
