"""The firmware's generated settings must match robot.yaml (one source of truth)."""

import dataclasses

from robot_assistant.config import BusServoConfig, GripperServoConfig, PROJECT_ROOT
from robot_assistant.hardware.board_config import board_settings, firmware_header


def test_generated_firmware_header_is_up_to_date(real_cfg):
    """If this fails: .venv/bin/python scripts/gen_firmware_config.py, then re-flash the board."""
    header = PROJECT_ROOT / "firmware" / "arm_firmware" / "arm_config.h"
    assert header.read_text() == firmware_header(real_cfg)


def test_uncalibrated_servos_get_no_usable_limits_and_the_board_refuses_torque(real_cfg):
    servos = dict(real_cfg.servos)
    servos["wrist_pitch"] = BusServoConfig(id=servos["wrist_pitch"].id)  # one joint not calibrated
    s = board_settings(dataclasses.replace(real_cfg, servos=servos))
    assert not s.calibrated  # the firmware's BoardLogic refuses Enable while this is false


def test_calibration_turns_joint_limits_into_raw_limits(real_cfg):
    servos = dict(real_cfg.servos)
    servos["elbow"] = BusServoConfig(id=3, zero_raw=2048, direction=-1)  # elbow limits: -150..8 deg
    s = board_settings(dataclasses.replace(real_cfg, servos=servos))
    i = real_cfg.joint_names.index("elbow")
    # direction -1 flips the range: raw = 2048 - q * 4096 / 360deg
    assert s.min_raw[i] == round(2048 - 8 * 4096 / 360)
    assert s.max_raw[i] == round(2048 + 150 * 4096 / 360)


def test_config_hash_changes_with_any_limit(real_cfg):
    servos = dict(real_cfg.servos)
    servos["yaw"] = BusServoConfig(id=1, zero_raw=2048, direction=1)
    a = board_settings(dataclasses.replace(real_cfg, servos=servos)).config_hash
    servos["yaw"] = BusServoConfig(id=1, zero_raw=2049, direction=1)
    b = board_settings(dataclasses.replace(real_cfg, servos=servos)).config_hash
    assert a != b


def test_only_the_gripper_gets_a_torque_limit_and_the_board_must_have_the_same_one(real_cfg):
    def settings(max_torque):
        g = GripperServoConfig(id=6, open_raw=1400, closed_raw=2700, max_torque=max_torque)
        return board_settings(dataclasses.replace(real_cfg, gripper_servo=g))

    s = settings(0.4)
    assert s.torque_limit == [0] * len(real_cfg.joint_names) + [400]
    assert s.config_hash != settings(0.8).config_hash
