import numpy as np

from robot_assistant.kinematics.transforms import log_so3, rotation_about_axis


def test_zero_pose_points_straight_up(cfg, chain):
    T = chain.fk(np.zeros(chain.n))
    height = sum(j.origin[2] for j in cfg.joints) + cfg.tool_offset[2]
    np.testing.assert_allclose(T[:3, 3], [0, 0, height], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-12)


def test_base_yaw_rotates_tool_about_vertical(chain):
    q = np.zeros(chain.n)
    q[1] = np.radians(90)  # shoulder forward: arm horizontal along +x
    p0 = chain.fk(q)[:3, 3]
    q[0] = np.radians(90)  # yaw left
    p1 = chain.fk(q)[:3, 3]
    np.testing.assert_allclose(p1, [-p0[1], p0[0], p0[2]], atol=1e-12)


def test_jacobian_matches_finite_differences(chain):
    rng = np.random.default_rng(1)
    eps = 1e-6
    for _ in range(20):
        q = rng.uniform(chain.lower, chain.upper)
        J = chain.jacobian(q)
        T0 = chain.fk(q)
        for i in range(chain.n):
            dq = np.zeros(chain.n)
            dq[i] = eps
            T1 = chain.fk(q + dq)
            np.testing.assert_allclose(J[:3, i], (T1[:3, 3] - T0[:3, 3]) / eps, atol=1e-5)
            np.testing.assert_allclose(J[3:, i], log_so3(T1[:3, :3] @ T0[:3, :3].T) / eps, atol=1e-5)


def test_log_so3_inverts_rotation_about_axis():
    rng = np.random.default_rng(2)
    for angle in [1e-9, 0.3, 2.0, np.pi - 1e-6]:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = rotation_about_axis(axis, angle)
        v = log_so3(R)
        if angle < 1e-6:
            np.testing.assert_allclose(v, axis * angle, atol=1e-12)
        else:
            np.testing.assert_allclose(rotation_about_axis(v / np.linalg.norm(v), np.linalg.norm(v)), R, atol=1e-6)
