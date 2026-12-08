"""Migration safety net: the C++ core must agree with the original numpy implementation.

tests/oracle/ holds the numpy code exactly as it was before the C++ migration (apart from
imports). Production code no longer uses it; it exists only so these tests can catch any
behavior change introduced by the port.
"""

import numpy as np
import pytest

from robot_assistant.kinematics import solve_ik
from tests.oracle.numpy_chain import ArmChain as NumpyChain
from tests.oracle.numpy_ik import solve_ik as numpy_solve_ik


@pytest.fixture(scope="module")
def oracle(cfg):
    return NumpyChain.from_config(cfg)


def _random_poses(chain, n, seed, margin_deg=0.0):
    rng = np.random.default_rng(seed)
    m = np.radians(margin_deg)
    return rng.uniform(chain.lower + m, chain.upper - m, size=(n, chain.n))


def test_fk_jacobian_points_match_to_machine_precision(chain, oracle):
    worst = {"frames": 0.0, "jacobian": 0.0, "points": 0.0}
    for q in _random_poses(chain, 10_000, seed=0):
        worst["frames"] = max(worst["frames"], np.abs(chain.frames(q) - oracle.frames(q)).max())
        worst["jacobian"] = max(worst["jacobian"], np.abs(chain.jacobian(q) - oracle.jacobian(q)).max())
        worst["points"] = max(worst["points"], np.abs(chain.points(q) - oracle.points(q)).max())
    assert max(worst.values()) < 1e-12, worst


def test_limits_and_clamp_match(chain, oracle):
    np.testing.assert_array_equal(chain.lower, oracle.lower)
    np.testing.assert_array_equal(chain.upper, oracle.upper)
    rng = np.random.default_rng(1)
    for _ in range(1000):
        q = rng.uniform(-4, 4, size=chain.n)
        np.testing.assert_array_equal(chain.clamp(q, 0.03), oracle.clamp(q, 0.03))
        assert chain.within_limits(q) == oracle.within_limits(q)


@pytest.mark.parametrize("mode", ["position", "axis", "full"])
def test_ik_without_restarts_takes_the_same_path(cfg, chain, oracle, mode):
    """Same algorithm, same seed pose, no randomness: results should be numerically identical."""
    mismatches = 0
    poses = _random_poses(chain, 300, seed=2, margin_deg=5)
    for q_true in poses:
        T = chain.fk(q_true)
        kw = {}
        if mode == "axis":
            kw["target_axis"] = T[:3, 2]
        elif mode == "full":
            kw["target_rotation"] = T[:3, :3]
        a = solve_ik(chain, T[:3, 3], cfg.home, **kw)
        b = numpy_solve_ik(oracle, T[:3, 3], cfg.home, **kw)
        if a.success != b.success or not np.allclose(a.q, b.q, atol=1e-6):
            mismatches += 1
    # A tiny number of divergences is acceptable: LDLT (C++) and LU (numpy) round differently,
    # and an iterative solver can amplify a last-bit difference at a joint-limit boundary.
    assert mismatches <= 3, f"{mismatches}/{len(poses)} {mode} IK results differ from the oracle"


@pytest.mark.parametrize("mode", ["position", "axis", "full"])
def test_ik_with_restarts_is_at_least_as_reliable(cfg, chain, oracle, mode):
    """Restarts use different random generators, so compare success rates, not exact answers."""
    ok_cpp = ok_np = 0
    poses = _random_poses(chain, 150, seed=3, margin_deg=5)
    for q_true in poses:
        T = chain.fk(q_true)
        kw = {}
        if mode == "axis":
            kw["target_axis"] = T[:3, 2]
        elif mode == "full":
            kw["target_rotation"] = T[:3, :3]
        ok_cpp += solve_ik(chain, T[:3, 3], cfg.home, restarts=20, rng=0, **kw).success
        ok_np += numpy_solve_ik(oracle, T[:3, 3], cfg.home, restarts=20, rng=0, **kw).success
    assert ok_cpp >= ok_np, (ok_cpp, ok_np)
    assert ok_cpp == len(poses)


def test_ik_reports_singularity(chain):
    straight_up = np.zeros(chain.n)
    r = solve_ik(chain, chain.fk(straight_up)[:3, 3], straight_up)
    assert r.success
    assert r.min_singular_value < 1e-9


def test_bad_inputs_raise_value_error(cfg, chain):
    with pytest.raises(ValueError):
        chain.fk(np.zeros(5))
    with pytest.raises(ValueError):
        solve_ik(chain, [0.2, 0, 0.2], np.zeros(7))
    with pytest.raises(ValueError):
        solve_ik(chain, [0.2, 0, 0.2], cfg.home, target_axis=[0, 0, 0])
    with pytest.raises(ValueError):
        solve_ik(chain, [np.nan, 0, 0.2], cfg.home)
