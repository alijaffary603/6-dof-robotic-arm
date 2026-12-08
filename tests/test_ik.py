"""IK tests use targets generated from random reachable poses, so a solution is known to exist."""

import numpy as np
import pytest

from robot_assistant.kinematics import solve_ik


def _random_reachable(chain, rng, n):
    margin = np.radians(5)
    for _ in range(n):
        yield rng.uniform(chain.lower + margin, chain.upper - margin)


@pytest.mark.parametrize("mode", ["position", "axis", "full"])
def test_ik_reaches_reachable_targets(cfg, chain, mode):
    rng = np.random.default_rng(42)
    failures = 0
    trials = 60
    for q_true in _random_reachable(chain, rng, trials):
        T = chain.fk(q_true)
        kwargs = {}
        if mode == "axis":
            kwargs["target_axis"] = T[:3, 2]
        elif mode == "full":
            kwargs["target_rotation"] = T[:3, :3]
        r = solve_ik(chain, T[:3, 3], cfg.home, restarts=20, rng=0, **kwargs)
        if not r.success:
            failures += 1
            continue
        assert chain.within_limits(r.q)
        T_sol = chain.fk(r.q)
        assert np.linalg.norm(T_sol[:3, 3] - T[:3, 3]) <= 1e-3
    assert failures == 0, f"{failures}/{trials} {mode} IK targets failed"


def test_ik_reports_failure_for_unreachable_target(cfg, chain):
    r = solve_ik(chain, [2.0, 0.0, 0.3], cfg.home, restarts=3, rng=0)
    assert not r.success
    assert r.position_error > 1.0
    assert chain.within_limits(r.q)


def test_ik_tracking_from_nearby_seed_is_fast_and_smooth(cfg, chain):
    """Small target moves from the current pose should converge in a few iterations with small joint changes."""
    q = cfg.home.copy()
    p = chain.fk(q)[:3, 3]
    for k in range(50):
        target = p + 0.002 * np.array([0, np.sin(k / 5), np.cos(k / 5)]) * k / 10
        r = solve_ik(chain, target, q, max_iterations=30)
        assert r.success
        assert np.max(np.abs(r.q - q)) < np.radians(10)
        q = r.q
