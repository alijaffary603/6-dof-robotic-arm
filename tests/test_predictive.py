"""Baseline 2, the predictive handover: its Kalman filter, and that it helps where it should."""

import numpy as np

from robot_assistant.safety import HumanObservation
from robot_assistant.sim.scenarios import make_scenario, run_scenario
from robot_assistant.skills.handover import offer_pose
from robot_assistant.skills.predictive import ConstantVelocityKalman, PredictiveHandover


def test_kalman_learns_a_constant_velocity_and_predicts_ahead():
    kf = ConstantVelocityKalman(accel_std=0.5, meas_std=0.001)
    v = np.array([0.2, -0.1, 0.05])
    for k in range(50):
        kf.update(0.03 * k, np.array([0.4, 0.0, 0.25]) + v * 0.03 * k)
    t_last = 0.03 * 49
    np.testing.assert_allclose(kf.x[:, 1], v, atol=0.01)
    np.testing.assert_allclose(kf.position_at(t_last + 0.1, max_ahead=1.0),
                               np.array([0.4, 0.0, 0.25]) + v * (t_last + 0.1), atol=0.003)


def test_kalman_ignores_a_repeated_observation_and_caps_extrapolation():
    kf = ConstantVelocityKalman()
    kf.update(0.0, np.zeros(3))
    kf.update(0.1, np.array([0.01, 0, 0]))
    x = kf.x.copy()
    kf.update(0.1, np.array([5.0, 0, 0]))  # same timestamp again (a dropped frame repeats the last one)
    np.testing.assert_array_equal(kf.x, x)
    far = kf.position_at(100.0, max_ahead=0.2)
    assert np.linalg.norm(far - kf.position_at(0.1 + 0.2, max_ahead=0.2)) < 1e-12


def test_predicts_ahead_of_a_stale_observation(real_cfg):
    """Fed observations 80 ms old of a hand moving sideways, it aims closer to where the hand is NOW
    than to where it was seen. (The tuned filter is deliberately calm, so it gets 2 s to learn the speed.)"""
    chain = real_cfg.chain()
    ctrl = PredictiveHandover(chain, perception_timeout=0.5)
    q = real_cfg.home
    vy = 0.1
    for k in range(100):
        now = 0.02 * k
        captured = now - 0.08
        palm = np.array([0.44, vy * captured, 0.25])
        p = ctrl.propose(q, HumanObservation(points=[palm], timestamp=captured), now)
    ideal_now, _ = offer_pose(np.array([0.44, vy * now, 0.25]), ctrl.standoff)  # for the hand's true position
    ideal_seen, _ = offer_pose(np.array([0.44, vy * (now - 0.08), 0.25]), ctrl.standoff)  # for the stale one
    assert np.linalg.norm(p.target_position - ideal_now) < 0.5 * np.linalg.norm(p.target_position - ideal_seen)


def test_beats_the_reactive_baseline_on_smooth_hands(real_cfg):
    """On smoothly moving hands (train seeds without lunges) prediction should cut the typical error by 10%+.

    Median over 40 scenarios: a few runs end up 4-8 cm off for either controller, and which ones depends on
    the machine's rounding. With the mean of 12, one such run decided the result (it passed on macOS and failed
    on Linux and Windows). Over all 644 smooth train scenarios the mean is 13.5% lower, the median 26%."""
    smooth = [s for s in range(100) if make_scenario(s).path.lunge_every == 0][:40]
    assert len(smooth) == 40

    def typical_error(controller):
        return np.median([run_scenario(real_cfg, make_scenario(s), controller)["error_vs_true_hand_mean_cm"]
                          for s in smooth])

    reactive, predictive = typical_error("follow"), typical_error("predictive")
    assert predictive < 0.9 * reactive, f"predictive {predictive:.2f} cm vs reactive {reactive:.2f} cm"
