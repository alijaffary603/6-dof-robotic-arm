"""scripts/run_arm.py starts, enables, starts the task and exits cleanly (sim and fake board)."""

import subprocess
import sys

import pytest

from robot_assistant import _core
from robot_assistant.config import PROJECT_ROOT, load_config

needs_fake_board = pytest.mark.skipif(not hasattr(_core, "FakeBoard"), reason="FakeBoard needs a POSIX pseudo-terminal")


@pytest.mark.parametrize("arm", ["sim", pytest.param("fake", marks=needs_fake_board)])
def test_run_arm_reaches_active_and_reports_timing(arm):
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_arm.py"), "--arm", arm,
                             "--seconds", "2.5", "--auto"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    out = result.stdout.replace("\r", "\n")
    assert "-> active" in out
    assert "final state: active" in out
    assert "Control compute" in out


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX pseudo-terminal")
def test_keyboard_mode_sees_every_key_press():
    """Typed keys reach the runner in order and none are left behind (a buffering bug once delayed
    every key by one press). Runs the script on a pseudo-terminal, like a real terminal session."""
    import os
    import pty
    import re
    import time

    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, str(PROJECT_ROOT / "scripts" / "run_arm.py"), "--task", "keyboard",
                             "--hand", "none"], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    os.close(slave)
    try:
        for delay, keys in ((2.0, "S"), (0.6, "wwww"), (1.5, "q")):
            time.sleep(delay)
            os.write(master, keys.encode())
        out, err = proc.communicate(timeout=30)
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, err
    out = out.replace("\r", "\n")
    assert "ready -> active" in out
    targets = re.findall(r"target \(([-\d.]+), ([-\d.]+), ([-\d.]+)\)", out)
    assert targets, out[-500:]
    x_final = float(targets[-1][0])
    cfg = load_config()
    home_x = cfg.chain().fk(cfg.home)[0, 3]
    assert x_final == pytest.approx(home_x + 0.04, abs=0.006)  # the home tool x + four 1 cm presses


@needs_fake_board
def test_cpp_runtime_on_the_fake_board():
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_arm.py"), "--arm", "fake",
                             "--runtime", "cpp", "--seconds", "3", "--auto"], capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, result.stderr
    assert "final state: active" in result.stdout
    assert "ticks in the C++ loop" in result.stdout
