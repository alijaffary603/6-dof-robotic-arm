import pytest
import yaml

from robot_assistant.config import load_config

from .conftest import PLACEHOLDER_CONFIG


def test_default_config_loads(cfg):
    assert len(cfg.joints) == 6
    assert cfg.home.shape == (6,)
    assert cfg.safety.stop_distance < cfg.safety.slow_distance


def test_real_arm_config_loads(real_cfg):
    assert real_cfg.joint_names == ["yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll"]
    assert real_cfg.home.shape == (5,)
    assert real_cfg.cad is not None and real_cfg.gripper.joint is None  # the new gripper's claw is fixed in the CAD
    assert all(j.servo is None for j in real_cfg.joints)  # not calibrated yet: no made-up numbers


def _write_modified(tmp_path, change):
    raw = yaml.safe_load(PLACEHOLDER_CONFIG.read_text())
    change(raw)
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_home_outside_limits_is_rejected(tmp_path):
    def change(raw):
        raw["arm"]["home"][0] = 120  # base_yaw limit is 90

    with pytest.raises(ValueError, match="outside its limits"):
        load_config(_write_modified(tmp_path, change))


def test_missing_key_gives_readable_error(tmp_path):
    def change(raw):
        del raw["safety"]["stop_distance"]

    with pytest.raises(ValueError, match="missing or malformed"):
        load_config(_write_modified(tmp_path, change))


def test_bad_safety_ordering_is_rejected(tmp_path):
    def change(raw):
        raw["safety"]["stop_distance"] = 0.5  # larger than slow_distance

    with pytest.raises(ValueError, match="stop_distance < slow_distance"):
        load_config(_write_modified(tmp_path, change))


@pytest.mark.parametrize("bad", [[-82, -98], [-200, -170]])  # backwards; outside the joint's limits
def test_bad_pointing_roll_is_rejected(tmp_path, bad):
    def change(raw):
        raw["arm"]["pointing_roll"] = bad

    with pytest.raises(ValueError, match="pointing_roll"):
        load_config(_write_modified(tmp_path, change))
