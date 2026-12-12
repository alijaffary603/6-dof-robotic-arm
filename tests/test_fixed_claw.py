"""The team's CAD claw can't move (its mates are fixed while the gripper is redesigned, so it has no joint):
the claw's parts still give the tool point, mass and shape, and the sim tracks the opening as a number."""

import pytest

from robot_assistant.hardware import SimArm
from robot_assistant.sim.handover_world import TOOL_WIDTH
from robot_assistant.sim.realism import RealisticSimArm


def test_the_real_cad_claw_is_fixed(real_cfg):
    assert real_cfg.gripper.joint is None and SimArm(real_cfg).fixed_claw


@pytest.mark.parametrize("arm_class", [SimArm, RealisticSimArm])
def test_claw_opens_and_closes_at_a_servo_pace(real_cfg, arm_class):
    arm = arm_class(real_cfg)
    assert arm.gripper_opening() == 1.0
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
