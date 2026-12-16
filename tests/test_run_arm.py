"""scripts/run_arm.py starts, enables, starts the task and exits cleanly (sim and fake board)."""

import re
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


@pytest.mark.parametrize("arm", ["sim", pytest.param("fake", marks=needs_fake_board)])
def test_reach_task_gets_the_tool_to_the_goal(arm):
    """--task reach through the runner (fake: the real-hardware driver against a simulated board), IK baseline,
    nobody in view (the default), so the shield's 5 cm/s blind crawl: home -> a goal ~9 cm away within 6 s."""
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_arm.py"), "--arm", arm, "--task",
                             "reach", "--reach-controller", "ik", "--goal", "0.25,0.05,0.20", "--seconds", "6",
                             "--auto"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    out = result.stdout.replace("\r", "\n")
    m = re.search(r"reach \(ik\): goal .* the tool ended ([\d.]+) cm away", out)
    assert m, out[-600:]
    assert float(m.group(1)) < 1.0


def test_reach_refuses_a_goal_outside_the_trained_work_box():
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_arm.py"), "--task", "reach",
                             "--goal", "0.0,0.0,0.05", "--seconds", "1", "--auto"], capture_output=True, text=True,
                            timeout=60)
    assert result.returncode != 0 and "work box" in result.stderr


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


def test_port_flag_overrides_the_port_in_robot_yaml():
    """robot.yaml holds one laptop's port (a Windows COMx); another laptop passes --port instead of editing it."""
    import argparse
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location("run_arm", PROJECT_ROOT / "scripts" / "run_arm.py")
    run_arm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_arm)
    cfg = load_config()
    mac = argparse.Namespace(port="/dev/cu.usbserial-0001")
    assert run_arm.serial_port(mac, cfg) == "/dev/cu.usbserial-0001"
    assert run_arm.serial_port(argparse.Namespace(port=None), cfg) == cfg.serial.port
    assert run_arm.serial_port(mac, cfg, types.SimpleNamespace(port="/dev/ttys009")) == "/dev/ttys009"  # fake board
