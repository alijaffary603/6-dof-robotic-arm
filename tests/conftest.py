from pathlib import Path

import pytest

from robot_assistant.config import load_config

# The original 6-joint placeholder arm. The unit tests use it because their scenarios
# ("shoulder forward moves the tool toward +x") were written for its geometry, and the
# logic they test (shield, IK, protocol) doesn't depend on which arm it runs on.
PLACEHOLDER_CONFIG = Path(__file__).parent / "fixtures" / "placeholder_arm.yaml"


@pytest.fixture(scope="session")
def cfg():
    return load_config(PLACEHOLDER_CONFIG)


@pytest.fixture(scope="session")
def chain(cfg):
    return cfg.chain()


@pytest.fixture(scope="session")
def real_cfg():
    """The team's real arm: config/robot.yaml, geometry from the CAD model."""
    return load_config()
