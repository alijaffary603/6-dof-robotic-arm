"""Keyboard driving, through ControlCore on the CAD arm in simulation: keys map to the right motions,
holding a key can't queue a jump, and the limiter, states and safety shield still apply."""

from __future__ import annotations

import numpy as np
import pytest

from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation
from robot_assistant.skills.teleop import GRIP_SPEED, GRIP_STEP, JOINT_KEYS, MAX_LEAD, KeyboardTeleop

DT = 0.02


class Rig:
    def __init__(self, cfg, palm=None, mode="cartesian"):
        self.cfg, self.palm = cfg, palm
        self.arm = SimArm(cfg)
        self.teleop = KeyboardTeleop(self.arm.chain, cfg.safety, cfg.joint_names, mode=mode)
        self.core = ControlCore(cfg, self.arm.chain, self.teleop, DT)
        self.log = []  # (output, tool position measured)

    def run(self, seconds, *requests):
        for r in requests:
            self.core.request(r)
        end = self.arm.time + seconds
        while self.arm.time < end - 1e-9:
            now = self.arm.time
            human = None if self.palm is None else HumanObservation(points=[self.palm], timestamp=now)
            out = self.core.update(now, self.arm.measure(now), human)
            self.arm.set_torque(out.torque)
            self.arm.command(out.q_command, gripper=out.gripper)
            self.arm.advance(DT)
            self.log.append((out, self.tool()))
        return self

    def press(self, keys: str, times: int = 1):
        for _ in range(times):
            for k in keys:
                assert self.teleop.handle_key(k)

    def tool(self):
        return self.arm.chain.fk(self.arm.joint_positions())[:3, 3]

    def started(self):
        self.run(0.3, RobotEvent.ENABLE, RobotEvent.START)
        assert self.core.state == RobotState.ACTIVE
        return self


@pytest.mark.parametrize("key, direction", [("w", (1, 0, 0)), ("s", (-1, 0, 0)), ("a", (0, 1, 0)),
                                            ("d", (0, -1, 0)), ("r", (0, 0, 1)), ("f", (0, 0, -1))])
def test_each_key_moves_the_tool_the_right_way(real_cfg, key, direction):
    rig = Rig(real_cfg).started()
    start = rig.tool()
    rig.press(key, times=3)  # 3 cm
    rig.run(2.0)
    moved = rig.tool() - start
    along = moved @ np.array(direction, dtype=float)
    assert 0.025 < along < 0.035, f"moved {moved}"
    assert np.linalg.norm(moved - along * np.array(direction)) < 0.005  # and not sideways


def test_holding_a_key_cannot_queue_up_a_jump(real_cfg):
    rig = Rig(real_cfg).started()
    start = rig.tool()
    rig.press("w", times=50)  # key repeat for a couple of seconds: 50 cm asked for
    rig.run(DT)
    assert np.linalg.norm(rig.teleop._pos - start) <= MAX_LEAD + 1e-9
    rig.run(1.0, RobotEvent.HOLD)  # let go and stop
    assert np.linalg.norm(rig.tool() - start) < MAX_LEAD + 0.01


def test_joint_mode_moves_only_the_picked_joint(real_cfg):
    rig = Rig(real_cfg).started()
    q0 = rig.arm.joint_positions()
    rig.press("3")  # elbow
    rig.press("-", times=3)  # -9 deg
    rig.run(3.0)
    dq = np.degrees(rig.arm.joint_positions() - q0)
    assert dq[2] == pytest.approx(-9.0, abs=1.0)
    assert np.max(np.abs(np.delete(dq, 2))) < 0.5


@pytest.mark.parametrize("key", sorted(JOINT_KEYS))
def test_each_joint_key_turns_only_its_joint_the_stated_way(real_cfg, key):
    """Joint mode, one key pair per joint (q/a yaw, w/s shoulder, e/d elbow, r/f wrist pitch, t/g roll)."""
    joint, sign = JOINT_KEYS[key]
    rig = Rig(real_cfg, mode="joint").started()
    q0 = rig.arm.joint_positions()
    rig.press(key, times=2)  # 6 deg
    rig.run(3.0)
    dq = np.degrees(rig.arm.joint_positions() - q0)
    assert dq[joint] == pytest.approx(6.0 * sign, abs=1.0)
    assert np.max(np.abs(np.delete(dq, joint))) < 0.5


def test_joint_keys_pair_up_opposite_ways_and_leave_capitals_to_the_runner(real_cfg):
    pairs = ["qa", "ws", "ed", "rf", "tg"]
    for i, (up, down) in enumerate(pairs):
        assert JOINT_KEYS[up][0] == JOINT_KEYS[down][0] == i
        assert JOINT_KEYS[up][1] == -JOINT_KEYS[down][1]
    teleop = KeyboardTeleop(real_cfg.chain(), real_cfg.safety, real_cfg.joint_names, mode="joint")
    for capital in "QWERTASDFGHX":  # E S R A D X H are state keys: with Caps Lock they must not move a joint
        assert not teleop.handle_key(capital)


def hold(rig, key, seconds):
    """A held key: the terminal repeats it about 30 times a second."""
    for _ in range(round(seconds / 0.04)):
        rig.press(key)
        rig.run(0.04)


def test_gripper_keys_open_and_close_it_slowly_and_stop_on_release(real_cfg):
    rig = Rig(real_cfg).started()
    hold(rig, "x", 5.0)
    assert rig.log[-1][0].gripper == pytest.approx(0.0, abs=1e-6)
    start = len(rig.log)
    hold(rig, "z", 2.0)
    let_go = rig.log[-1][0].gripper
    assert let_go == pytest.approx(2.0 * GRIP_SPEED, abs=0.03)
    rig.run(1.0)
    stopped = rig.log[-1][0].gripper
    assert let_go < stopped <= let_go + GRIP_STEP + 1e-6
    rig.run(1.0)
    assert rig.log[-1][0].gripper == stopped
    commands = [out.gripper for out, _ in rig.log[start:]]
    assert max(abs(np.diff(commands))) <= GRIP_SPEED * DT + 1e-6
    hold(rig, "z", 0.2)
    rig.press(" ")  # space stops the gripper too
    at = rig.log[-1][0].gripper
    rig.run(0.5)
    assert rig.log[-1][0].gripper == at


def test_the_gripper_stays_put_until_a_gripper_key_is_pressed(real_cfg):
    """Starting must not make the claw jump open; nor may it act on an old key after a pause."""
    rig = Rig(real_cfg).started()
    rig.press("w")
    rig.run(0.5)
    assert all(out.gripper is None for out, _ in rig.log)
    was = rig.arm.gripper_opening()
    rig.press("x")
    rig.run(0.02)
    assert rig.log[-1][0].gripper == pytest.approx(was, abs=0.02)  # starts from where the claw is: no jump
    rig.run(0.5, RobotEvent.HOLD)
    rig.run(0.5, RobotEvent.RESUME)
    assert rig.core.state == RobotState.ACTIVE
    assert rig.log[-1][0].gripper is None


def test_keys_do_nothing_until_the_task_is_started(real_cfg):
    rig = Rig(real_cfg)
    rig.run(0.3, RobotEvent.ENABLE)
    assert rig.core.state == RobotState.READY
    start = rig.tool()
    rig.press("w", times=3)
    rig.run(1.0)
    assert np.linalg.norm(rig.tool() - start) < 0.002


def test_with_nobody_in_view_the_arm_only_crawls(real_cfg):
    rig = Rig(real_cfg).started()
    for _ in range(30):  # keep a key held for 3 s
        rig.press("w")
        rig.run(0.1)
    tools = np.array([t for _, t in rig.log])
    speed = np.linalg.norm(np.diff(tools, axis=0), axis=1) / DT
    assert np.max(speed) <= real_cfg.safety.blind_speed * 1.25  # measured, so allow servo overshoot


def test_the_shield_stops_you_driving_into_a_hand(real_cfg):
    home_tool = real_cfg.chain().fk(real_cfg.home)[:3, 3]
    palm = home_tool + [0.0, 0.14, 0.0]  # a still hand 14 cm to the left of the gripper
    rig = Rig(real_cfg, palm=palm).started()
    for _ in range(60):  # keep driving left, into the hand, for 6 s
        rig.press("a")
        rig.run(0.1)
    shield = rig.core.shield
    closest = min(np.min(np.linalg.norm(shield.arm_points(out.q_command) - palm, axis=1)) for out, _ in rig.log)
    assert closest > 0.95 * real_cfg.safety.stop_distance
    assert any("too_close" in out.shield.reasons for out, _ in rig.log if out.shield)


def test_resuming_after_a_hold_does_not_chase_an_old_target(real_cfg):
    rig = Rig(real_cfg).started()
    rig.press("w", times=4)
    rig.run(DT, RobotEvent.HOLD)  # held almost immediately
    rig.run(1.0)
    held = rig.tool()
    rig.run(1.0, RobotEvent.RESUME)
    assert np.linalg.norm(rig.tool() - held) < 0.005  # starts again from where it is


def test_space_stops_and_unknown_keys_are_ignored(real_cfg):
    teleop = KeyboardTeleop(real_cfg.chain(), real_cfg.safety, real_cfg.joint_names)
    assert not teleop.handle_key("E")  # state keys are left to the runner
    assert not teleop.handle_key("k")
    assert teleop.handle_key(" ")


@pytest.mark.parametrize("roll_deg", [-90, 0])
def test_driving_the_tool_keeps_the_wrist_roll(real_cfg, roll_deg):
    """Roll barely moves the tool, so the IK once let it drift up to 74 deg while driving."""
    for seed in (0, 3, 5):  # the ones that drifted the most
        rng = np.random.default_rng(seed)
        rig = Rig(real_cfg)
        q = real_cfg.home
        q[-1] = np.radians(roll_deg)
        rig.arm.reset(q)
        rig.started()
        for _ in range(30):
            rig.press(str(rng.choice(list("wasdrf"))), times=8)
            rig.run(1.0)
            assert abs(np.degrees(rig.arm.joint_positions()[-1]) - roll_deg) < 10
        assert rig.core.state == RobotState.ACTIVE


def test_tool_mode_starts_with_the_wrist_read_just_past_its_limit(real_cfg):
    """A real servo can read a few degrees past a limit; holding the roll there must not crash the loop."""
    chain = real_cfg.chain()
    for sign, limit in ((1, chain.upper[-1]), (-1, chain.lower[-1])):
        teleop = KeyboardTeleop(chain, real_cfg.safety, real_cfg.joint_names)
        q = real_cfg.home
        q[-1] = limit + sign * np.radians(8)
        assert chain.within_limits(teleop.propose(q, None, 0.0).q_target)
