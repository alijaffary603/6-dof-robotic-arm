import numpy as np
import pytest

from robot_assistant.safety import HumanObservation, SafetyShield

DT = 0.02


@pytest.fixture
def shield(cfg, chain):
    return SafetyShield(chain, cfg.safety, cfg.max_joint_speed)


def _small_move(cfg):
    return cfg.home + np.radians([0.3, 0.2, -0.2, 0.0, 0.2, 0.0])


def _far_human(now=0.0):
    return HumanObservation(points=[[0.0, 1.0, 0.3]], timestamp=now)


def test_small_move_far_from_people_passes_unchanged(cfg, shield):
    q_new = _small_move(cfg)
    d = shield.filter(cfg.home, q_new, DT, _far_human(), now=0.0)
    assert not d.intervened
    np.testing.assert_allclose(d.q, q_new)


def test_big_jump_is_rate_limited(cfg, chain, shield):
    q_new = cfg.home + np.radians([40, 20, -30, 0, 0, 0])
    d = shield.filter(cfg.home, q_new, DT, _far_human(), now=0.0)
    assert d.intervened
    moved = np.max(np.linalg.norm(shield.arm_points(d.q) - shield.arm_points(cfg.home), axis=1))
    assert moved <= cfg.safety.max_speed * DT + 1e-9
    assert np.max(np.abs(d.q - cfg.home)) <= cfg.max_joint_speed * DT + 1e-9


def test_slows_approach_toward_a_nearby_person(cfg, chain, shield):
    tool = chain.fk(cfg.home)[:3, 3]
    q_forward = cfg.home + np.radians([0, 5, 0, 0, 0, 0])  # shoulder forward: tool moves toward +x
    far = shield.filter(cfg.home, q_forward, DT, _far_human(), now=0.0)
    in_front = HumanObservation(points=[tool + [0.15, 0.0, 0.0]], timestamp=0.0)  # 15 cm in front
    near = shield.filter(cfg.home, q_forward, DT, in_front, now=0.0)
    assert "closing_speed" in near.reasons
    assert np.linalg.norm(near.q - cfg.home) < np.linalg.norm(far.q - cfg.home)
    # Closing speed of the tool respects the distance-based limit.
    closing = np.dot(chain.fk(near.q)[:3, 3] - tool, [1, 0, 0]) / DT
    assert closing <= shield.speed_limit_at(0.15) * 1.05


def test_sideways_motion_near_a_person_is_not_slowed(cfg, chain, shield):
    tool = chain.fk(cfg.home)[:3, 3]
    q_side = cfg.home + np.radians([0.5, 0, 0, 0, 0, 0])  # small base yaw: tool moves sideways (+y)
    in_front = HumanObservation(points=[tool + [0.15, 0.0, 0.0]], timestamp=0.0)
    d = shield.filter(cfg.home, q_side, DT, in_front, now=0.0)
    assert "closing_speed" not in d.reasons
    np.testing.assert_allclose(d.q, q_side)


def test_refuses_to_move_closer_inside_stop_zone(cfg, chain, shield):
    tool = chain.fk(cfg.home)[:3, 3]
    human = HumanObservation(points=[tool + [0.05, 0.0, 0.0]], timestamp=0.0)  # 5 cm in front of the gripper
    # Propose a move that pushes the tool forward, toward the hand.
    q_forward = cfg.home + np.radians([0, 3, 0, 0, 0, 0])
    assert np.linalg.norm(chain.fk(q_forward)[:3, 3] - human.points[0]) < 0.05
    d = shield.filter(cfg.home, q_forward, DT, human, now=0.0)
    assert "too_close" in d.reasons
    np.testing.assert_allclose(d.q, cfg.home)


def test_allows_retreat_inside_stop_zone(cfg, chain, shield):
    tool = chain.fk(cfg.home)[:3, 3]
    human = HumanObservation(points=[tool + [0.05, 0.0, 0.0]], timestamp=0.0)
    q_back = cfg.home + np.radians([0, -3, 0, 0, 0, 0])
    d = shield.filter(cfg.home, q_back, DT, human, now=0.0)
    assert "too_close" not in d.reasons
    assert not np.allclose(d.q, cfg.home)  # it does move (slowly) away


def test_crawls_when_person_not_seen_recently(cfg, shield):
    stale = HumanObservation(points=[[0.0, 1.0, 0.3]], timestamp=0.0)
    q_new = cfg.home + np.radians([20, 0, 0, 0, 0, 0])
    d = shield.filter(cfg.home, q_new, DT, stale, now=cfg.safety.perception_timeout + 0.1)
    assert "human_not_visible" in d.reasons
    assert d.speed_limit == cfg.safety.blind_speed


def test_refuses_to_go_below_table(cfg, chain, shield):
    q_down = np.radians([0, 90, 90, 0, 0, 0])  # folds the gripper down into the table
    assert np.min(shield.arm_points(q_down)[:, 2]) < cfg.safety.min_z
    q, reasons = cfg.home.copy(), set()
    for k in range(250):  # keep asking for 5 s; the arm should stop at the table, not go through it
        d = shield.filter(q, q_down, DT, _far_human(k * DT), now=k * DT)
        reasons.update(d.reasons)
        q = d.q
        assert np.min(shield.arm_points(q)[:, 2]) >= cfg.safety.min_z - 1e-9
    assert "workspace" in reasons


def test_refuses_to_reach_beyond_max_radius(real_cfg):
    """The team's arm can stretch to ~47.6 cm inside its joint limits; the shield keeps the tool within max_radius
    (45 cm). (Nothing else tested this rule directly: the reach policy's tool steps never get past ~44 cm.)"""
    chain = real_cfg.chain()
    shield = SafetyShield(chain, real_cfg.safety, real_cfg.max_joint_speed)
    lo, hi = np.radians(np.array([j.limits_deg for j in real_cfg.joints]).T)
    margin = np.radians(real_cfg.safety.joint_limit_margin_deg + 1)
    Q = np.random.default_rng(0).uniform(lo + margin, hi - margin, (20000, len(lo)))
    radius = lambda q: float(np.hypot(*chain.fk(q)[:2, 3]))  # noqa: E731
    q_far = Q[int(np.argmax([radius(q) if np.min(shield.arm_points(q)[:, 2]) > real_cfg.safety.min_z else 0 for q in Q]))]
    assert radius(q_far) > real_cfg.safety.max_radius + 0.01
    q, reasons, farthest = real_cfg.home.copy(), set(), 0.0
    for k in range(400):  # keep asking for 8 s
        d = shield.filter(q, q_far, DT, _far_human(k * DT), now=k * DT)
        reasons.update(d.reasons)
        q = d.q
        farthest = max(farthest, radius(q))
        assert radius(q) <= real_cfg.safety.max_radius + 1e-9
    assert "workspace" in reasons
    assert farthest > real_cfg.safety.max_radius - 0.01  # it really was pushed to the limit


def test_clamps_to_joint_limits_with_margin(cfg, chain, shield):
    q_crazy = cfg.home.copy()
    q_crazy[0] = chain.upper[0] + 1.0  # base yaw far past its limit
    d = shield.filter(cfg.home, q_crazy, 10.0, _far_human(), now=0.0)  # long dt: speed limits don't bind
    assert "joint_limit" in d.reasons
    assert d.q[0] == pytest.approx(chain.upper[0] - np.radians(cfg.safety.joint_limit_margin_deg))


def test_counts_interventions(cfg, shield):
    shield.filter(cfg.home, _small_move(cfg), DT, _far_human(), now=0.0)
    shield.filter(cfg.home, cfg.home + 0.5, DT, _far_human(), now=0.0)
    assert shield.steps == 2
    assert shield.interventions == 1
    assert shield.intervention_rate == 0.5
