"""scripts/run_arm.py starts, enables, starts the task and exits cleanly (sim and fake board)."""

import subprocess
import sys

import pytest

from robot_assistant.config import PROJECT_ROOT


@pytest.mark.parametrize("arm", ["sim", "fake"])
def test_run_arm_reaches_active_and_reports_timing(arm):
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_arm.py"), "--arm", arm,
                             "--seconds", "2.5", "--auto"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    out = result.stdout.replace("\r", "\n")
    assert "-> active" in out
    assert "final state: active" in out
    assert "Control compute" in out
