import numpy as np

from robot_assistant.kinematics.transforms import rotation_about_axis
from robot_assistant.perception.filters import OneEuroFilter
from robot_assistant.perception.hands import FINGERS, classify_gesture
from robot_assistant.perception.triangulate import project, projection_matrix, triangulate


# ----------------------------------------------------------------- gestures
def _synthetic_hand(curled: bool) -> np.ndarray:
    lm = np.zeros((21, 3))
    lm[1:5] = [[-0.03, 0.03, 0], [-0.05, 0.05, 0], [-0.065, 0.07, 0], [-0.075, 0.09, 0]]  # thumb
    for k, name in enumerate(["index", "middle", "ring", "pinky"]):
        mcp, pip, dip, tip = FINGERS[name]
        x = -0.015 + 0.02 * k
        lm[mcp] = [x, 0.09, 0]
        if curled:  # finger folds back toward the palm
            lm[pip] = lm[mcp] + [0, 0.035, 0]
            lm[dip] = lm[pip] + [0, -0.005, -0.025]
            lm[tip] = lm[dip] + [0, -0.02, -0.01]
        else:
            lm[pip] = lm[mcp] + [0, 0.04, 0]
            lm[dip] = lm[pip] + [0, 0.025, 0]
            lm[tip] = lm[dip] + [0, 0.02, 0]
    return lm


def test_open_and_closed_hands_are_classified():
    assert classify_gesture(_synthetic_hand(curled=False)) == "open"
    assert classify_gesture(_synthetic_hand(curled=True)) == "closed"


def test_gesture_does_not_depend_on_hand_rotation():
    R = rotation_about_axis(np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5]), 1.2)
    assert classify_gesture(_synthetic_hand(False) @ R.T) == "open"
    assert classify_gesture(_synthetic_hand(True) @ R.T) == "closed"


# ------------------------------------------------------------------ filters
def test_one_euro_reduces_jitter_on_still_hand():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    raw = 0.3 + 0.005 * rng.normal(size=(300, 3))  # 5 mm noise around a still point
    out = np.array([f(x, t / 30.0) for t, x in enumerate(raw)])
    assert out[100:].std(axis=0).max() < 0.4 * raw[100:].std(axis=0).min()


def test_one_euro_follows_a_step():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    for t in range(30):
        f([0.0, 0.0, 0.0], t / 30.0)
    for t in range(30, 90):
        y = f([0.1, 0.0, 0.0], t / 30.0)
    assert abs(y[0] - 0.1) < 0.005


# ------------------------------------------------------------ triangulation
def test_two_cameras_recover_3d_points():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    # Camera 1 looks along +z from the origin; camera 2 sits to the side, rotated 40 degrees toward the scene.
    P1 = projection_matrix(K, np.eye(3), np.zeros(3))
    R2 = rotation_about_axis(np.array([0.0, 1.0, 0.0]), np.radians(-40))
    c2 = np.array([0.6, 0.0, 0.1])  # camera 2 center in world
    P2 = projection_matrix(K, R2, -R2 @ c2)

    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(-0.2, 0.2, 20), rng.uniform(-0.15, 0.15, 20), rng.uniform(0.6, 1.0, 20)])
    uv1, uv2 = project(P1, pts), project(P2, pts)
    X, err = triangulate(P1, P2, uv1, uv2)
    np.testing.assert_allclose(X, pts, atol=1e-6)
    assert err.max() < 1e-3

    # With 1 px of detection noise, error should still be a few mm at most.
    X_noisy, _ = triangulate(P1, P2, uv1 + rng.normal(0, 1, uv1.shape), uv2 + rng.normal(0, 1, uv2.shape))
    assert np.linalg.norm(X_noisy - pts, axis=1).max() < 0.005
