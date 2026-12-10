"""The RL setup: environment contract, train/eval separation, domain randomization, the residual
adding nothing when the policy is silent, and the safety shield holding against a hostile policy."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from robot_assistant.learning.env import HandoverResidualEnv, randomized_realism
from robot_assistant.learning.residual import ResidualHandover
from robot_assistant.safety import HumanObservation
from robot_assistant.sim.realism import Realism
from robot_assistant.skills.predictive import PredictiveHandover


def test_environment_follows_the_gymnasium_contract(real_cfg):
    check_env(HandoverResidualEnv(real_cfg), skip_render_check=True)


def test_eval_scenarios_can_never_be_trained_on(real_cfg):
    env = HandoverResidualEnv(real_cfg)
    with pytest.raises(ValueError, match="not a training scenario"):
        env.reset(options={"scenario": 1_000_003})


def test_reset_is_repeatable_with_a_seed(real_cfg):
    a, b = HandoverResidualEnv(real_cfg), HandoverResidualEnv(real_cfg)
    obs_a, _ = a.reset(seed=11)
    obs_b, _ = b.reset(seed=11)
    np.testing.assert_array_equal(obs_a, obs_b)
    for _ in range(20):
        ra = a.step(np.array([0.3, -0.2, 0.1]))
        rb = b.step(np.array([0.3, -0.2, 0.1]))
        assert ra[1] == rb[1]


def test_domain_randomization_varies_the_guesses_but_not_the_datasheet():
    rng = np.random.default_rng(0)
    base = Realism()
    samples = [randomized_realism(rng) for _ in range(50)]
    lat = [s.camera_latency.value for s in samples]
    assert 0.5 * base.camera_latency.value <= min(lat) < max(lat) <= 1.5 * base.camera_latency.value
    assert all(s.encoder_step.value == base.encoder_step.value for s in samples)


def test_a_silent_policy_is_exactly_the_predictive_controller(real_cfg):
    chain = real_cfg.chain()
    residual = ResidualHandover(chain, perception_timeout=0.5)
    predictive = PredictiveHandover(chain, perception_timeout=0.5)
    q = real_cfg.home
    for k in range(30):
        hand = HumanObservation(points=[[0.44, 0.1 * np.sin(0.1 * k), 0.25]], timestamp=0.02 * k)
        a, b = residual.propose(q, hand, 0.02 * k), predictive.propose(q, hand, 0.02 * k)
        np.testing.assert_allclose(a.target_position, b.target_position, atol=1e-12)


def test_shield_holds_against_a_policy_that_pushes_at_the_person(real_cfg):
    """Whatever the network outputs, the arm never moves closer to the person AS THE SHIELD SEES THEM
    (the camera observation) inside the stop zone. The shield can't do better than its perception: against
    the TRUE hand (80 ms older observation, ~1 cm noise) a hostile policy gets slightly closer, which is
    what safety.person_radius / person_speed exist to cover once tracking error is measured."""
    env = HandoverResidualEnv(real_cfg, randomize=False)
    env.reset(seed=3, options={"scenario": next(s for s in range(200) if _lunges(s))})
    shield, stop = env.core.shield, real_cfg.safety.stop_distance
    entered = False
    for _ in range(500):
        seen = env.hand  # the observation this tick's update will use
        q_before = env.core.q_ref.copy()
        if seen is None:
            env.step(np.zeros(3))
            continue
        palm = np.asarray(seen.points[0])
        toward = palm - env.arm.chain.fk(q_before)[:3, 3]
        _, _, terminated, truncated, _ = env.step(toward / np.linalg.norm(toward))  # full 5 cm at the hand
        d_before = np.min(np.linalg.norm(shield.arm_points(q_before) - palm, axis=1))
        d_after = np.min(np.linalg.norm(shield.arm_points(env.core.q_ref) - palm, axis=1))
        if d_before < stop and env.arm.time - seen.timestamp <= real_cfg.safety.perception_timeout:
            entered = True
            assert d_after >= d_before - 1e-9
        if terminated or truncated:
            break
    assert entered, "the scenario should bring the hand into the stop zone"


def _lunges(seed):
    from robot_assistant.sim.scenarios import make_scenario

    return make_scenario(seed).path.lunge_every > 0


def test_deployment_shows_the_policy_exactly_what_training_did(real_cfg):
    """The first trained policy was evaluated on slightly different inputs than it was trained on (the
    Kalman filter had already taken in the newest frame). Now the observation a deployed policy gets at
    tick t+1 must equal the one the training env returned after tick t."""
    env = HandoverResidualEnv(real_cfg, randomize=False)
    obs, _ = env.reset(seed=5, options={"scenario": 7})
    seen = []
    env.task.policy = lambda o: (seen.append(o.copy()), np.zeros(3))[1]  # deployment path, silent
    returned = [obs]
    for _ in range(40):
        obs, *_ = env.step(np.zeros(3))
        returned.append(obs)
    for k, (deployed, trained) in enumerate(zip(seen, returned)):
        np.testing.assert_allclose(deployed, trained, atol=1e-6, err_msg=f"tick {k}")


def test_faulting_never_pays(real_cfg):
    """Rewards are negative every tick, so ending the episode early with a fault must cost more than
    finishing it would (the first reward design accidentally made faults attractive)."""
    from robot_assistant import _core

    env = HandoverResidualEnv(real_cfg, randomize=False)
    env.reset(seed=1, options={"scenario": 4})
    for _ in range(10):
        _, r_ok, *_ = env.step(np.zeros(3))
    env.arm.measure = (lambda real: (lambda now: _poison(real(now))))(env.arm.measure)  # inject a NaN reading
    _, r_fault, terminated, _, _ = env.step(np.zeros(3))
    assert terminated
    worst_case_rest = -2.0 * (500 - env.ticks)  # if every remaining tick were terrible
    assert r_fault < worst_case_rest


def _poison(meas):
    meas.position[2] = np.nan
    return meas
