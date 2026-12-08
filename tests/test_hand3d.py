"""Single-camera hand position and camera-to-robot calibration, checked on synthetic projections."""

import cv2
import numpy as np

from robot_assistant.perception.hand3d import (
    CameraCalibration, camera_pose_from_marker, marker_on_table, palm_in_camera)
from robot_assistant.perception.hands import PALM, Hand

K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
DIST = np.zeros(5)

# A plausible open hand, in meters, centered on the hand (MediaPipe world-landmark style).
HAND_SHAPE = np.array([
    [0.000, 0.040, 0.0],  # wrist
    [-0.025, 0.025, 0.0], [-0.040, 0.005, 0.0], [-0.050, -0.012, 0.0], [-0.058, -0.028, 0.0],  # thumb
    [-0.018, -0.020, 0.0], [-0.020, -0.050, 0.0], [-0.021, -0.068, 0.0], [-0.022, -0.085, 0.0],  # index
    [0.000, -0.022, 0.0], [0.000, -0.055, 0.0], [0.000, -0.075, 0.0], [0.000, -0.092, 0.0],  # middle
    [0.017, -0.020, 0.0], [0.019, -0.050, 0.0], [0.020, -0.068, 0.0], [0.021, -0.083, 0.0],  # ring
    [0.032, -0.012, 0.0], [0.036, -0.035, 0.0], [0.038, -0.050, 0.0], [0.040, -0.062, 0.0],  # pinky
]) + np.array([0, 0, 1]) * np.linspace(0, 0.01, 21)[:, None]  # a little depth so it's not perfectly flat


def _seen_hand(R, t) -> Hand:
    rvec, _ = cv2.Rodrigues(R)
    px, _ = cv2.projectPoints(HAND_SHAPE, rvec, t, K, DIST)
    return Hand(px.reshape(-1, 2), np.zeros((21, 3)), HAND_SHAPE.copy(), "Right", 0.9, "open")


def test_recovers_the_palm_position_from_one_view():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R, _ = cv2.Rodrigues(rng.normal(0, 0.4, 3))
        t = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1), rng.uniform(0.4, 0.9)])
        hand = _seen_hand(R, t)
        p, err = palm_in_camera(hand, K, DIST)
        truth = R @ HAND_SHAPE[list(PALM)].mean(axis=0) + t
        np.testing.assert_allclose(p, truth, atol=1e-4)
        assert err < 0.01


def test_pixel_noise_gives_centimeter_level_error_at_arms_length():
    """With 1 px of landmark noise at 0.6 m, depth error should stay around a centimeter or two."""
    rng = np.random.default_rng(1)
    R = np.eye(3)
    t = np.array([0.05, 0.0, 0.6])
    truth = R @ HAND_SHAPE[list(PALM)].mean(axis=0) + t
    errors = []
    for _ in range(200):
        hand = _seen_hand(R, t)
        hand.landmarks_px = hand.landmarks_px + rng.normal(0, 1.0, hand.landmarks_px.shape)
        p, _ = palm_in_camera(hand, K, DIST)
        errors.append(np.linalg.norm(p - truth))
    assert np.median(errors) < 0.02


def test_camera_pose_from_a_marker_on_the_table():
    # Camera 0.6 m in front of the robot, 0.5 m up, looking back and down at the workspace.
    cam_pos = np.array([0.9, 0.1, 0.5])
    look_at = np.array([0.3, 0.0, 0.0])
    z = look_at - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_robot_cam = np.column_stack([x, y, z])  # camera axes (x right, y down, z forward) in robot frame

    T_robot_marker = marker_on_table(0.30, 0.0, yaw_deg=15)
    s = 0.05
    corners_marker = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0], ])
    corners_robot = (T_robot_marker[:3, :3] @ corners_marker.T).T + T_robot_marker[:3, 3]
    corners_cam = (R_robot_cam.T @ (corners_robot - cam_pos).T).T
    px = (K @ corners_cam.T).T
    px = px[:, :2] / px[:, 2:3]

    R, t = camera_pose_from_marker(px, 0.10, T_robot_marker, K, DIST)
    np.testing.assert_allclose(R, R_robot_cam, atol=1e-6)
    np.testing.assert_allclose(t, cam_pos, atol=1e-6)


def test_calibration_round_trips_through_json(tmp_path):
    cal = CameraCalibration(K, DIST, 1280, 720, 0.4, np.eye(3), np.array([0.9, 0.0, 0.5]))
    cal.save("test", tmp_path)
    back = CameraCalibration.load("test", tmp_path)
    np.testing.assert_allclose(back.K, K)
    np.testing.assert_allclose(back.to_robot([0, 0, 1.0]), [0.9, 0.0, 1.5])
