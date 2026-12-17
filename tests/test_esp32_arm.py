"""The real-hardware path, end to end, without hardware: ControlCore -> Esp32Arm -> BoardLink -> serial
bytes -> FakeBoard (the firmware's own BoardLogic + simulated servos). Runs in real time."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from robot_assistant import _core
from robot_assistant.config import BusServoConfig, GripperServoConfig
from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.hardware.board_config import board_settings
from robot_assistant.hardware.esp32_arm import BoardMismatch, Esp32Arm, fake_board_for
from robot_assistant.safety import HumanObservation
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.skills import ScriptedHandover

pytestmark = pytest.mark.skipif(not hasattr(_core, "FakeBoard"), reason="FakeBoard needs a POSIX pseudo-terminal")


DT = 0.02
TICK = 2 * np.pi / 4096  # one encoder step, rad


@pytest.fixture(scope="module")
def calibrated_cfg(real_cfg):
    """The real arm's config as it will look after scripts/calibrate_servos.py."""
    servos = {name: BusServoConfig(id=s.id, zero_raw=2048, direction=1 if i % 2 == 0 else -1)
              for i, (name, s) in enumerate(real_cfg.servos.items())}
    gripper = GripperServoConfig(id=6, open_raw=1500, closed_raw=2600)
    return dataclasses.replace(real_cfg, servos=servos, gripper_servo=gripper)


class Rig:
    def __init__(self, cfg, board):
        self.board = board
        self.arm = Esp32Arm(cfg, port=board.port)
        task = ScriptedHandover(self.arm.chain, perception_timeout=cfg.safety.perception_timeout)
        self.core = ControlCore(cfg, self.arm.chain, task, DT)
        self.path = SyntheticHandPath(center=(0.44, 0.0, 0.25), lunge_every=0)
        self.t0 = self.arm.now()
        self.outputs = []

    def run(self, seconds, *requests, until=None):
        for r in requests:
            self.core.request(r)
        end = self.arm.now() + seconds
        while self.arm.now() < end:
            now = self.arm.now()
            palm = self.path.position(now - self.t0)
            out = self.core.update(now, self.arm.measure(now), HumanObservation(points=[palm], timestamp=now))
            self.arm.set_torque(out.torque)
            self.arm.command(out.q_command)
            self.arm.advance(DT)
            self.outputs.append(out)
            if until is not None and until():
                return True
        return until is None

    def wait(self, seconds):
        """Laptop stops commanding (e.g. the control loop hung), but keeps reading."""
        end = self.arm.now() + seconds
        while self.arm.now() < end:
            self.arm.link.poll(10)


@pytest.fixture
def rig(calibrated_cfg):
    board = fake_board_for(calibrated_cfg)
    yield Rig(calibrated_cfg, board)


def test_connects_and_reads_the_arm_in_joint_units(calibrated_cfg, rig):
    q = rig.arm.joint_positions()
    np.testing.assert_allclose(q, calibrated_cfg.home, atol=TICK)
    meas = rig.arm.measure(rig.arm.now())
    assert not meas.torque_on
    assert meas.complete
    np.testing.assert_allclose(meas.voltage_v, 12.0)


def test_refuses_firmware_flashed_with_a_different_config(calibrated_cfg):
    s = board_settings(calibrated_cfg)
    board = _core.FakeBoard(ids=s.ids, min_raw=s.min_raw, max_raw=s.max_raw, speed_raw=s.speed_raw,
                            config_hash=s.config_hash ^ 1)
    with pytest.raises(BoardMismatch, match="re-flash"):
        Esp32Arm(calibrated_cfg, port=board.port)


def test_refuses_to_run_uncalibrated(calibrated_cfg):
    servos = dict(calibrated_cfg.servos)
    servos["wrist_roll"] = BusServoConfig(id=servos["wrist_roll"].id)  # one joint not calibrated
    board = fake_board_for(calibrated_cfg)
    with pytest.raises(BoardMismatch, match="calibrate"):
        Esp32Arm(dataclasses.replace(calibrated_cfg, servos=servos), port=board.port)


def test_enable_start_and_follow_a_hand(rig):
    assert rig.run(2.0, RobotEvent.ENABLE, until=lambda: rig.core.state == RobotState.READY)
    assert rig.board.state == _core.board.FOLLOWING
    rig.run(3.0, RobotEvent.START)
    assert rig.core.state == RobotState.ACTIVE
    assert not any(o.faults.any() for o in rig.outputs)
    # Compare at rest: while moving, 20-40 ms of serial latency at up to 1.6 rad/s is a few
    # hundredths of a radian of honest lag, which made a moving comparison flaky.
    rig.run(1.0, RobotEvent.HOLD)
    q = rig.arm.joint_positions()
    assert np.max(np.abs(q - rig.outputs[-1].q_command)) < 3 * TICK, "servos should end where they were sent"
    start = rig.outputs[0].q_command
    assert np.max(np.abs(q - start)) > 0.05, "the arm should have moved toward the hand"


def test_board_watchdog_becomes_a_laptop_fault_and_recovers(rig):
    rig.run(2.0, RobotEvent.ENABLE, until=lambda: rig.core.state == RobotState.READY)
    rig.run(0.5, RobotEvent.START)
    rig.wait(0.4)  # 400 ms without commands: the board's 200 ms watchdog trips
    assert rig.board.state == _core.board.HOLDING
    rig.run(0.1)
    assert rig.core.state == RobotState.FAULT
    assert rig.core.sm.faults & _core.fault.COMMAND_TIMEOUT
    # Operator acknowledges: clear the board's latch, then the laptop's.
    assert rig.arm.clear_faults()
    assert rig.board.state == _core.board.FOLLOWING
    assert rig.run(0.5, RobotEvent.ACKNOWLEDGE, until=lambda: rig.core.state == RobotState.READY)


def test_silent_board_is_a_stale_fault(rig):
    rig.run(2.0, RobotEvent.ENABLE, until=lambda: rig.core.state == RobotState.READY)
    rig.board.set_silent(True)
    assert rig.run(1.0, until=lambda: rig.core.state == RobotState.FAULT)
    assert rig.core.sm.faults & _core.fault.STALE


def test_missing_servo_faults(rig):
    rig.run(2.0, RobotEvent.ENABLE, until=lambda: rig.core.state == RobotState.READY)
    rig.board.set_missing(2, True)
    assert rig.run(1.0, until=lambda: rig.core.state == RobotState.FAULT)
    assert rig.core.sm.faults & _core.fault.MISSING_SERVO


def test_soft_stop_holds_position_instead_of_dropping_the_arm(rig):
    rig.run(2.0, RobotEvent.ENABLE, until=lambda: rig.core.state == RobotState.READY)
    rig.run(0.5, RobotEvent.START)
    rig.board.set_soft_stop(True)
    assert rig.run(1.0, until=lambda: rig.core.state == RobotState.FAULT)
    assert rig.core.sm.faults & _core.fault.SOFT_STOP
    assert rig.outputs[-1].torque, "soft stop must hold, not cut torque (no brake: the arm would fall)"
    assert rig.board.state == _core.board.HOLDING  # the board holds position by itself too
    rig.run(0.2, RobotEvent.ACKNOWLEDGE)
    assert rig.core.state == RobotState.FAULT  # still pressed
    rig.board.set_soft_stop(False)
    assert rig.arm.clear_faults()
    assert rig.run(1.0, RobotEvent.ACKNOWLEDGE, until=lambda: rig.core.state == RobotState.READY)


def test_works_without_a_gripper_servo(calibrated_cfg):
    """While the gripper is being redesigned: the board drives the 5 arm joints only."""
    cfg = dataclasses.replace(calibrated_cfg, gripper_servo=None)
    rig = Rig(cfg, fake_board_for(cfg))
    assert rig.arm.info["ids"] == [1, 2, 3, 4, 5]
    assert rig.run(2.0, RobotEvent.ENABLE, until=lambda: rig.core.state == RobotState.READY)
    rig.run(2.0, RobotEvent.START)
    assert rig.core.state == RobotState.ACTIVE
    assert not any(o.faults.any() for o in rig.outputs)
    assert rig.arm.measure(rig.arm.now()).gripper is None


def test_low_battery_faults(rig):
    rig.board.set_voltage_dv(95)  # 9.5 V reported: above the firmware's 9.3 V floor, below the laptop's 9.7 V
    while rig.arm.measure(rig.arm.now()).voltage_v[0] > 9.6:  # wait for telemetry that shows it
        rig.arm.link.poll(10)
    rig.run(0.5, RobotEvent.ENABLE)
    assert rig.core.state == RobotState.FAULT
    assert rig.core.sm.faults & _core.fault.UNDER_VOLTAGE
    assert rig.board.state == _core.board.DISABLED  # never enabled
