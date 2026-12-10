"""Recording a session and replaying it reproduces every command bit for bit, and catches changes."""

import dataclasses

from robot_assistant.control import ControlCore, RobotEvent
from robot_assistant.control.log import SessionLog, read, replay
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation
from robot_assistant.sim.handover_world import HandoverWorld, SimPerson
from robot_assistant.sim.realism import CameraModel, RealisticSimArm
from robot_assistant.sim.scenarios import make_scenario
from robot_assistant.skills import ScriptedHandover
from robot_assistant.skills.handover_task import HandoverTask

DT = 0.02


def record_handover(cfg, path, seconds=16.0):
    """The full handover with a scripted person: every phase, gripper, held tool, release."""
    arm = SimArm(cfg)
    task = HandoverTask(cfg, arm.chain)
    with SessionLog(path, cfg, note="test handover") as log:
        core = ControlCore(cfg, arm.chain, task, DT, log=log)
        world, person = HandoverWorld(arm, cfg, "screwdriver"), SimPerson()
        core.request(RobotEvent.ENABLE)
        core.request(RobotEvent.START)
        while arm.time < seconds:
            now = arm.time
            palm = person.step(now, DT, world, task.phase)
            out = core.update(now, arm.measure(now), HumanObservation(points=[palm], timestamp=now))
            if task.phase == "idle" and world.holder == "rack" and core.state.name == "ACTIVE":
                task.request("screwdriver")
            arm.set_torque(out.torque)
            arm.command(out.q_command, gripper=out.gripper)
            world.step(person.holding, palm)
            arm.advance(DT)
    return world


def test_replaying_a_handover_reproduces_every_command(real_cfg, tmp_path):
    path = tmp_path / "handover.jsonl"
    world = record_handover(real_cfg, path)
    assert world.holder == "hand"  # the recorded session really did a handover
    report = replay(path, real_cfg)
    assert report.ticks == len(read(path)[1])
    assert report.identical, report.mismatches[:3]


def test_replaying_a_noisy_realistic_session_too(real_cfg, tmp_path):
    path = tmp_path / "noisy.jsonl"
    sc = make_scenario(1_000_011)
    arm, camera = RealisticSimArm(real_cfg, seed=sc.seed), CameraModel(seed=sc.seed)
    with SessionLog(path, real_cfg) as log:
        core = ControlCore(real_cfg, arm.chain,
                           ScriptedHandover(arm.chain, perception_timeout=real_cfg.safety.perception_timeout), DT,
                           log=log)
        core.request(RobotEvent.ENABLE)
        core.request(RobotEvent.START)
        while arm.time < 8.0:
            now = arm.time
            out = core.update(now, arm.measure(now), camera.observe(now, sc.path.position))
            arm.set_torque(out.torque)
            arm.command(out.q_command)
            arm.advance(DT)
    assert replay(path, real_cfg).identical


def test_replay_catches_a_behavior_change(real_cfg, tmp_path):
    path = tmp_path / "handover.jsonl"
    record_handover(real_cfg, path, seconds=8.0)
    stricter = dataclasses.replace(real_cfg, safety=dataclasses.replace(real_cfg.safety, max_speed=0.10))
    report = replay(path, stricter)
    assert not report.identical
    assert "q_command differs" in report.mismatches[0]


def test_a_session_log_plots(real_cfg, tmp_path):
    import importlib.util

    from robot_assistant.config import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location("plot_log", PROJECT_ROOT / "scripts" / "plot_log.py")
    plot_log = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_log)
    log = tmp_path / "handover.jsonl"
    record_handover(real_cfg, log, seconds=6.0)
    out = plot_log.plot(log, tmp_path / "handover.png")
    assert out.stat().st_size > 20_000
