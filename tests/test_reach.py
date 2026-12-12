"""Goal-conditioned reaching (RL step 1): environment contract, held-out cases, valid goals, the same inputs in
training and deployment, the shield holding against a hostile policy, and faults never paying."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from robot_assistant.control import RobotState
from robot_assistant.learning.reach import (ARM_CLEARANCE, MAX_RADIUS, MIN_MOVE, REACH_EVAL_SEEDS, REACH_TRAIN_SEEDS,
                                            WORK_BOX, IKReach, ReachCases)
from robot_assistant.learning.reach_env import ReachEnv


def test_environment_follows_the_gymnasium_contract(real_cfg):
    check_env(ReachEnv(real_cfg), skip_render_check=True)


def test_held_out_cases_can_never_be_trained_on(real_cfg):
    assert not set(REACH_EVAL_SEEDS) & set(range(REACH_TRAIN_SEEDS.start, REACH_TRAIN_SEEDS.stop, 997))
    assert REACH_EVAL_SEEDS.start >= REACH_TRAIN_SEEDS.stop
    with pytest.raises(ValueError, match="not a training case"):
        ReachEnv(real_cfg).reset(options={"case": REACH_EVAL_SEEDS.start})


def test_cases_are_repeatable_and_inside_the_work_box(real_cfg):
    cases = ReachCases(real_cfg)
    (x0, x1), (y0, y1), (z0, z1) = WORK_BOX
    for seed in list(REACH_EVAL_SEEDS[:50]) + list(range(50)):
        q_start, goal = cases.case(seed)
        q2, g2 = cases.case(seed)
        np.testing.assert_array_equal(goal, g2)
        np.testing.assert_array_equal(q_start, q2)
        assert x0 <= goal[0] <= x1 and y0 <= goal[1] <= y1 and z0 <= goal[2] <= z1
        assert np.hypot(goal[0], goal[1]) <= MAX_RADIUS < real_cfg.safety.max_radius
        start = cases.chain.fk(q_start)[:3, 3]
        assert np.linalg.norm(goal - start) >= MIN_MOVE
        assert np.min(cases.shield.arm_points(q_start)[cases.moving, 2]) >= min(ARM_CLEARANCE, 0.06)


def test_a_silent_policy_holds_still(real_cfg):
    env = ReachEnv(real_cfg, randomize=False)
    env.reset(seed=2, options={"case": 2, "person": "far"})
    q0 = env.core.q_ref.copy()
    for _ in range(50):
        env.step(np.zeros(5))
    np.testing.assert_allclose(env.core.q_ref, q0, atol=1e-9)


def test_deployment_shows_the_policy_exactly_what_training_did(real_cfg):
    """The observation a deployed policy computes at tick t+1 must equal the one the env returned after tick t."""
    for person in ("none", "far"):
        env = ReachEnv(real_cfg, randomize=False)
        obs, _ = env.reset(seed=5, options={"case": 5, "person": person})
        rng = np.random.default_rng(0)
        actions = rng.uniform(-1, 1, (40, 5))
        seen, k = [], [0]

        def policy(o):
            seen.append(o.copy())
            a = actions[k[0]]
            k[0] += 1
            return a

        env.task.policy = policy  # deployment path
        returned = [obs]
        for a in actions:
            obs, *_ = env.step(a)  # the action passed here is ignored: the policy acts
            returned.append(obs)
        for t, (deployed, trained) in enumerate(zip(seen, returned)):
            np.testing.assert_allclose(deployed, trained, atol=1e-6, err_msg=f"{person}, tick {t}")


@pytest.mark.parametrize("attack", ["below the table", "beyond the reach limit"])
def test_shield_holds_against_a_hostile_policy(real_cfg, attack):
    """A policy that drives the joints straight at a pose inside the joint limits but outside the shield's
    workspace (an arm point well below the table, or the tool beyond max_radius): the arm is stopped AT the
    limit. Random actions never got near either limit, so the test also checks the attack really got there."""
    from collections import Counter

    from robot_assistant.learning.reach import MAX_LEAD

    cases = ReachCases(real_cfg)
    chain, shield, moving = cases.chain, cases.shield, cases.moving
    lo, hi = np.radians(np.array([j.limits_deg for j in real_cfg.joints]).T)
    margin = np.radians(real_cfg.safety.joint_limit_margin_deg + 1)
    Q = np.random.default_rng(0).uniform(lo + margin, hi - margin, (20000, 5))
    if attack == "below the table":
        low = [shield.arm_points(q)[moving, 2].min() if chain.fk(q)[0, 3] > 0.1 else np.inf for q in Q]
        q_bad = Q[int(np.argmin(low))]
        assert shield.arm_points(q_bad)[moving, 2].min() < -0.05
    else:
        q_bad = Q[int(np.argmax([np.hypot(*chain.fk(q)[:2, 3]) for q in Q]))]
        assert np.hypot(*chain.fk(q_bad)[:2, 3]) > real_cfg.safety.max_radius
    env = ReachEnv(real_cfg, randomize=False)
    env.reset(seed=9, options={"case": 9, "person": "far"})
    reasons = Counter()
    update = env.core.update

    def spy(*args, **kwargs):
        out = update(*args, **kwargs)
        if out.shield is not None:
            reasons.update(out.shield.reasons)
        return out

    env.core.update = spy
    lowest, farthest = np.inf, 0.0
    for _ in range(600):
        env.step(np.clip((q_bad - env.core.q_ref) / MAX_LEAD, -1, 1))
        lowest = min(lowest, float(shield.arm_points(env.core.q_ref)[moving, 2].min()))
        farthest = max(farthest, float(np.hypot(*chain.fk(env.core.q_ref)[:2, 3])))
    assert lowest >= real_cfg.safety.min_z - 1e-6
    assert farthest <= real_cfg.safety.max_radius + 1e-6
    assert reasons["workspace"] > 50  # the shield did the stopping, not the joint limits
    if attack == "below the table":
        assert lowest < real_cfg.safety.min_z + 0.01  # pushed right down to the limit
    else:
        assert farthest > real_cfg.safety.max_radius - 0.01


def test_faulting_costs_every_tick_and_never_ends_the_episode(real_cfg):
    env = ReachEnv(real_cfg, randomize=False)
    env.reset(seed=1, options={"case": 1, "person": "far"})
    for _ in range(5):
        _, r_ok, *_ = env.step(np.zeros(5))
    env.arm.measure = (lambda real: (lambda now: _poison(real(now))))(env.arm.measure)  # a NaN servo reading
    _, r_fault, terminated, truncated, info = env.step(np.zeros(5))
    assert env.core.state == RobotState.FAULT and info["faulted"]
    assert not terminated and not truncated
    assert r_fault <= r_ok - 2.0 + 1e-6  # (holding still: same distance, plus the fault cost)


def test_ik_baseline_reaches_a_few_held_out_goals(real_cfg):
    from robot_assistant.control import ControlCore, RobotEvent
    from robot_assistant.safety import HumanObservation
    from robot_assistant.sim.realism import RealisticSimArm

    cases = ReachCases(real_cfg)
    for seed in REACH_EVAL_SEEDS[:3]:
        q_start, goal = cases.case(seed)
        arm = RealisticSimArm(real_cfg, seed=seed)
        arm.reset(q_start)
        task = IKReach(arm.chain)
        core = ControlCore(real_cfg, arm.chain, task, 0.02)
        core.request(RobotEvent.ENABLE)
        core.request(RobotEvent.START)
        for k in range(325):
            if k == 25:
                task.set_goal(goal)
            now = arm.time
            out = core.update(now, arm.measure(now), HumanObservation(points=[(-0.7, 0, 0.3)], timestamp=now))
            arm.command(out.q_command)
            arm.advance(0.02)
        assert np.linalg.norm(arm.chain.fk(arm.joint_positions())[:3, 3] - goal) < 0.01


def _poison(meas):
    meas.position[2] = np.nan
    return meas
