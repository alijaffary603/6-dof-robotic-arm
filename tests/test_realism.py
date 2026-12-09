"""Realistic simulation and the seeded scenario runner."""

import dataclasses

import numpy as np
import pytest

from robot_assistant.sim.realism import ENCODER_STEP, PERFECT, CameraModel, Param, RealisticSimArm, Realism
from robot_assistant.sim.scenarios import EVAL_SEEDS, TRAIN_SEEDS, make_scenario, run_scenario


def test_every_parameter_says_where_it_came_from():
    for name, value, source, note in Realism().table():
        assert source in ("measured", "datasheet", "assumed"), name
        assert note, name


def test_same_seed_same_result_bit_for_bit(real_cfg):
    a = run_scenario(real_cfg, make_scenario(1_000_007))
    b = run_scenario(real_cfg, make_scenario(1_000_007))
    assert a == b


def test_train_and_eval_scenarios_are_separate_and_eval_is_harder():
    with pytest.raises(ValueError):
        make_scenario(500_000)  # in neither range
    assert make_scenario(3).split == "train"
    assert make_scenario(1_000_003).split == "eval"
    assert not set(TRAIN_SEEDS) & set(EVAL_SEEDS)
    lunging = {split: np.mean([make_scenario(s).path.lunge_every > 0 for s in seeds])
               for split, seeds in (("train", range(200)), ("eval", EVAL_SEEDS))}
    assert lunging["eval"] > lunging["train"] + 0.2


def test_measurements_are_quantized_to_encoder_steps(real_cfg):
    arm = RealisticSimArm(real_cfg, dataclasses.replace(PERFECT, encoder_step=Param(ENCODER_STEP, "datasheet")))
    q = arm.measure(0.0).position
    np.testing.assert_allclose(q / ENCODER_STEP, np.round(q / ENCODER_STEP), atol=1e-9)


def test_commands_arrive_late(real_cfg):
    latency = 0.05
    arm = RealisticSimArm(real_cfg, dataclasses.replace(PERFECT, command_latency=Param(latency, "assumed")))
    q0 = arm.joint_positions()
    target = q0.copy()
    target[0] += 0.3
    arm.command(target)
    arm.advance(latency - 0.01)
    assert abs(arm.joint_positions()[0] - q0[0]) < 1e-4  # not yet
    arm.advance(0.1)
    assert arm.joint_positions()[0] - q0[0] > 0.01  # now it moves


def test_measurements_lag_the_true_joint_angles(real_cfg):
    arm = RealisticSimArm(real_cfg, dataclasses.replace(PERFECT, measurement_latency=Param(0.05, "assumed")))
    target = arm.joint_positions().copy()
    target[0] += 0.3
    arm.command(target)
    arm.advance(0.2)
    true, seen = arm.joint_positions()[0], arm.measure(arm.time).position[0]
    assert true - seen > 0.005  # the reading is 50 ms behind a moving joint


def test_camera_latency_and_dropped_frames():
    r = dataclasses.replace(PERFECT, camera_latency=Param(0.1, "assumed"))
    cam = CameraModel(r)
    obs = cam.observe(1.0, lambda t: np.array([t, 0.0, 0.0]))
    assert obs.timestamp == pytest.approx(0.9)
    np.testing.assert_allclose(obs.points[0], [0.9, 0, 0])  # where the hand was when the frame was taken
    always_drop = CameraModel(dataclasses.replace(r, camera_drop=Param(1.0, "assumed")))
    assert always_drop.observe(1.0, lambda t: np.zeros(3)) is None  # nothing seen yet


def test_no_false_faults_under_realistic_noise_and_latency(real_cfg):
    """All 100 eval scenarios. Seed 1000070 once tripped the tracking check: latency at full elbow speed
    looked like a blocked arm, fixed by comparing against the reference from tracking_delay ago."""
    for seed in EVAL_SEEDS:
        m = run_scenario(real_cfg, make_scenario(seed))
        assert m["fault_ticks"] == 0, f"seed {seed}: {m}"
