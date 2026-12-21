"""The calibration procedure, run against the fake board with a scripted 'person' moving the joints."""

from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest

from robot_assistant import _core
from robot_assistant.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from robot_assistant.hardware.esp32_arm import fake_board_for

pytestmark = pytest.mark.skipif(not hasattr(_core, "FakeBoard"), reason="FakeBoard needs a POSIX pseudo-terminal")


spec = importlib.util.spec_from_file_location("calibrate_servos", PROJECT_ROOT / "scripts" / "calibrate_servos.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

# How the (simulated) servos are really mounted: +1 = raw counts up with the joint angle.
TRUE_DIRECTION = {"yaw": 1, "shoulder": -1, "elbow": 1, "wrist_pitch": -1, "wrist_roll": 1}


class Person:
    """Answers the prompts by moving the fake servos the way a person would move the joints."""

    def __init__(self, board, cfg):
        self.board, self.cfg = board, cfg
        self.log = []

    def __call__(self, prompt: str) -> None:
        self.log.append(prompt)
        n = len(self.cfg.joint_names)
        pos = self.board.positions()
        if "open it fully" in prompt:
            self.board.move_by_hand(n, 1400.0)
            return
        if "close it fully" in prompt:
            self.board.move_by_hand(n, 2700.0)
            return
        for i, name in enumerate(self.cfg.joint_names):
            if f"] {name}:" in prompt:  # "hold it at ZERO": the servo is wherever it is; set_middle follows
                self.board.move_by_hand(i, 1234.0)  # arbitrary raw reading before the offset calibration
                return
            if prompt.strip().startswith("Now") and self._current == name:
                how, sign = cal.TEST_MOVE[name]
                joint_move = sign * 0.4  # rad, in the asked direction
                self.board.move_by_hand(i, pos[i] + TRUE_DIRECTION[name] * joint_move * 4096 / (2 * np.pi))
                return

    @property
    def _current(self):
        for prompt in reversed(self.log):
            for name in self.cfg.joint_names:
                if f"] {name}:" in prompt:
                    return name
        return None


def test_calibration_finds_every_direction_and_the_gripper_range(real_cfg):
    import dataclasses

    from robot_assistant.config import GripperServoConfig

    cfg = dataclasses.replace(real_cfg, gripper_servo=GripperServoConfig(id=6))
    board = fake_board_for(cfg)
    link = _core.BoardLink(board.port, 115200)
    person = Person(board, cfg)
    directions, (opened, closed) = cal.Calibrator(link, cfg, ask=person, say=lambda _: None).run()
    assert directions == TRUE_DIRECTION
    assert (opened, closed) == (1400, 2700)


def test_calibration_without_a_gripper_servo(real_cfg):
    import dataclasses

    cfg = dataclasses.replace(real_cfg, gripper_servo=None)
    board = fake_board_for(cfg)
    link = _core.BoardLink(board.port, 115200)
    person = Person(board, cfg)
    directions, gripper = cal.Calibrator(link, cfg, ask=person, say=lambda _: None).run()
    assert directions == TRUE_DIRECTION
    assert gripper is None
    assert not any("Gripper" in p for p in person.log)


def test_calibration_refuses_mismatched_servo_ids(real_cfg):
    import dataclasses

    from robot_assistant.config import BusServoConfig

    board = fake_board_for(real_cfg)
    servos = dict(real_cfg.servos)
    servos["yaw"] = BusServoConfig(id=9)
    other = dataclasses.replace(real_cfg, servos=servos)
    link = _core.BoardLink(board.port, 115200)
    with pytest.raises(cal.CalibrationError, match="IDs"):
        cal.Calibrator(link, other, ask=lambda _: None, say=lambda _: None).connect()


def test_writing_the_calibration_keeps_robot_yaml_valid(tmp_path):
    import re

    path = tmp_path / "robot.yaml"
    shutil.copy(DEFAULT_CONFIG_PATH, path)
    # The CAD file path in robot.yaml is relative to the project root, which load_config resolves.
    gripper_line = "  gripper:     {id: 6, open: null, closed: null, max_torque: 0.3}"
    path.write_text(re.sub(r"^  gripper: +(null|\{).*$", gripper_line, path.read_text(), flags=re.M))
    cal.write_calibration(path, TRUE_DIRECTION, (1400, 2700))
    cfg = load_config(path)
    for name, d in TRUE_DIRECTION.items():
        assert cfg.servos[name].zero_raw == 2048
        assert cfg.servos[name].direction == d
    assert (cfg.gripper_servo.open_raw, cfg.gripper_servo.closed_raw) == (1400, 2700)
    assert cfg.gripper_servo.max_torque == 0.3  # settings next to the calibration survive
    assert "# Bus servos, by joint" in path.read_text()  # comments survive


def test_writing_the_calibration_without_a_gripper(tmp_path):
    import re

    path = tmp_path / "robot.yaml"
    shutil.copy(DEFAULT_CONFIG_PATH, path)
    path.write_text(re.sub(r"^  gripper: +(null|\{).*$", "  gripper: null", path.read_text(), flags=re.M))
    cal.write_calibration(path, TRUE_DIRECTION, None)
    cfg = load_config(path)
    assert cfg.gripper_servo is None
    assert all(cfg.servos[n].calibrated for n in TRUE_DIRECTION)
