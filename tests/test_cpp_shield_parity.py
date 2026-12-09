"""The C++ shield (rac::SafetyShield) against the original Python shield it was ported from."""

import numpy as np
import pytest

from robot_assistant.safety import HumanObservation, SafetyShield

from .oracle.numpy_shield import OracleSafetyShield


@pytest.mark.parametrize("which", ["placeholder", "real"])
def test_cpp_shield_matches_the_python_original(which, cfg, real_cfg):
    c = cfg if which == "placeholder" else real_cfg
    import dataclasses

    safety = dataclasses.replace(c.safety, sweep_checks=0, person_radius=0.0, person_speed=0.0)  # v1 behavior
    chain = c.chain()
    new = SafetyShield(chain, safety, c.max_joint_speed)
    old = OracleSafetyShield(chain, safety, c.max_joint_speed)
    rng = np.random.default_rng(42)
    tool = chain.fk(c.home)[:3, 3]
    seen = set()
    for k in range(3000):
        q0 = np.clip(c.home + rng.normal(0, 0.4, chain.n), chain.lower, chain.upper)
        q1 = q0 + rng.normal(0, rng.choice([0.01, 0.05, 0.3]), chain.n)  # small, medium, big jumps (some past limits)
        kind = k % 4
        if kind == 0:
            human = None
        else:
            pts = tool + rng.normal(0, [0.1, 0.1, 0.1][: 3], (rng.integers(1, 4), 3)) * rng.choice([0.5, 1, 3])
            human = HumanObservation(points=pts, timestamp=0.0 if kind != 3 else -1.0)  # kind 3: stale
        a = new.filter(q0, q1, 0.02, human, 0.0)
        b = old.filter(q0, q1, 0.02, human, 0.0)
        np.testing.assert_allclose(a.q, b.q, atol=1e-12, err_msg=f"case {k}")
        assert set(a.reasons) == set(b.reasons), f"case {k}: {a.reasons} vs {b.reasons}"
        assert a.intervened == b.intervened
        assert a.min_distance == pytest.approx(b.min_distance, abs=1e-12) or (np.isinf(a.min_distance) and np.isinf(b.min_distance))
        seen.update(a.reasons)
    # The random cases exercised every rule.
    assert {"joint_limit", "joint_speed", "human_not_visible", "closing_speed", "speed", "too_close"} <= seen


def test_held_object_matches_too(real_cfg):
    chain = real_cfg.chain()
    new = SafetyShield(chain, real_cfg.safety, real_cfg.max_joint_speed)
    old = OracleSafetyShield(chain, real_cfg.safety, real_cfg.max_joint_speed)
    new.held_length = old.held_length = 0.1
    q = real_cfg.home
    np.testing.assert_allclose(new.arm_points(q), old.arm_points(q), atol=1e-12)
