import numpy as np
import pytest

from robot_assistant.hardware import SimArm


@pytest.fixture
def arm(cfg):
    return SimArm(cfg)


def test_our_fk_matches_mujoco(arm):
    """The kinematics we wrote and MuJoCo's must agree exactly: same geometry, two implementations."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = rng.uniform(arm.chain.lower, arm.chain.upper)
        arm.reset(q)
        T = arm.chain.fk(q)
        np.testing.assert_allclose(T[:3, 3], arm.tool_position_sim(), atol=1e-9)
        np.testing.assert_allclose(T[:3, :3], arm.data.site("tool").xmat.reshape(3, 3), atol=1e-9)


def test_servos_track_commands_under_gravity(cfg, arm):
    target = cfg.home + np.radians([20, 15, -10, 30, 20, -30])
    arm.command(target)
    arm.advance(1.5)
    assert np.max(np.abs(arm.joint_positions() - target)) < np.radians(1.0)


def test_commands_are_clamped_to_joint_limits(arm):
    arm.command(arm.chain.upper + 1.0)
    arm.advance(2.0)
    assert arm.chain.within_limits(arm.joint_positions(), tol=np.radians(1.0))


def test_gripper_opens_and_closes(arm):
    left = arm.model.joint("finger_left").qposadr[0]
    arm.command(arm.joint_positions(), gripper=0.0)
    arm.advance(0.5)
    closed = arm.data.qpos[left]
    arm.command(arm.joint_positions(), gripper=1.0)
    arm.advance(0.5)
    opened = arm.data.qpos[left]
    assert closed < 0.002
    assert opened > 0.9 * arm.cfg.gripper.max_opening / 2
