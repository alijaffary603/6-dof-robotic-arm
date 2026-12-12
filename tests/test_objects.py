"""Tool geometry from an outline: axis, handle end, and position on the tray from one calibrated camera.
Synthetic images of a known tool pose, so every answer is checked exactly. (The detector models
themselves are checked on real photos with scripts/find_tools.py.)"""

import cv2
import numpy as np
import pytest

from robot_assistant.perception.hand3d import CameraCalibration
from robot_assistant.perception.objects import Detection, locate_tool, pixel_to_plane, tool_axis

K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
DIST = np.zeros(5)


def camera_looking_at(position, target):
    z = np.asarray(target, float) - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return CameraCalibration(K, DIST, 1280, 720, 0.3, np.column_stack([x, y, z]), np.asarray(position, float))


def project(cal, pts):
    cam = (cal.R_robot_cam.T @ (np.atleast_2d(pts) - cal.t_robot_cam).T).T
    px = (K @ cam.T).T
    return px[:, :2] / px[:, 2:3]


def draw_tool(cal, tip, handle, shaft_r=0.004, handle_r=0.014, handle_frac=0.45, n=60):
    """Rasterize a screwdriver lying on the plane: thin shaft, thick handle (as a camera would see it)."""
    img = np.zeros((720, 1280), np.uint8)
    tip, handle = np.asarray(tip, float), np.asarray(handle, float)
    d = handle - tip
    side = np.cross(d / np.linalg.norm(d), [0, 0, 1.0])
    for k in range(n):
        s0, s1 = k / n, (k + 1) / n
        r = handle_r if s0 >= 1 - handle_frac else shaft_r
        quad = np.array([tip + s0 * d - r * side, tip + s1 * d - r * side, tip + s1 * d + r * side,
                         tip + s0 * d + r * side])
        cv2.fillConvexPoly(img, np.round(project(cal, quad)).astype(np.int32), 1)
    return img.astype(bool)


@pytest.mark.parametrize("angle", [0, 35, 90, 150, 220, 300])
def test_axis_and_handle_end_from_an_outline(angle):
    a = np.radians(angle)
    mask = np.zeros((400, 400), bool)
    c, d = np.array([200.0, 200.0]), np.array([np.cos(a), np.sin(a)])
    n = np.array([-d[1], d[0]])
    for s in np.linspace(-120, 120, 600):  # tip at -120, handle (thick) from +20 to +120
        w = 18 if s > 20 else 4
        for t in np.linspace(-w, w, 2 * w + 1):
            u, v = np.round(c + s * d + t * n).astype(int)
            mask[v, u] = True
    ax = tool_axis(mask)
    assert np.degrees(np.arccos(np.clip(ax.direction @ d, -1, 1))) < 2.0  # points toward the handle
    assert ax.length == pytest.approx(240, abs=6)


def test_pixel_ray_meets_the_tray_where_the_point_really_is():
    cal = camera_looking_at([0.75, 0.25, 0.55], [0.3, -0.1, 0.1])
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = np.array([rng.uniform(0.15, 0.45), rng.uniform(-0.35, 0.1), 0.10])
        np.testing.assert_allclose(pixel_to_plane(cal, project(cal, p)[0], 0.10), p, atol=1e-9)


def test_locates_a_tool_lying_on_the_tray():
    cal = camera_looking_at([0.75, 0.25, 0.55], [0.3, -0.1, 0.1])
    tip, handle = np.array([0.20, -0.30, 0.10]), np.array([0.34, -0.18, 0.10])  # 18 cm screwdriver
    mask = draw_tool(cal, tip, handle)
    s = locate_tool(Detection("screwdriver", 0.9, (0, 0, 1280, 720), mask), cal, plane_z=0.10)
    want = (handle - tip) / np.linalg.norm(handle - tip)
    assert np.degrees(np.arccos(np.clip(s.handle_direction @ want, -1, 1))) < 3.0
    assert s.length == pytest.approx(np.linalg.norm(handle - tip), abs=0.01)
    np.testing.assert_allclose(s.handle_end, handle, atol=0.01)
    np.testing.assert_allclose(s.tip_end, tip, atol=0.01)


def test_refuses_without_a_located_camera():
    cal = CameraCalibration(K, DIST, 1280, 720)
    with pytest.raises(ValueError, match="not located"):
        pixel_to_plane(cal, np.array([640.0, 360.0]), 0.1)


def test_detector_finds_the_sim_screwdriver_when_models_are_available(real_cfg):
    """Plumbing check on a simulator render (real accuracy needs real photos). Skipped unless the
    vision extras are installed AND the models are already downloaded (tests never download 1 GB)."""
    pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    from huggingface_hub import try_to_load_from_cache

    from robot_assistant.perception.objects import DETECTOR, SEGMENTER, ObjectDetector

    if not all(isinstance(try_to_load_from_cache(m, "config.json"), str) for m in (DETECTOR, SEGMENTER)):
        pytest.skip("detector models not downloaded (run scripts/find_tools.py once)")
    import mujoco

    from robot_assistant.hardware import SimArm

    arm = SimArm(real_cfg)
    for b in ("human_hand", "target"):
        arm.model.geom_rgba[arm.model.body_geomadr[arm.model.body(b).id], 3] = 0
    r = mujoco.Renderer(arm.model, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.25, -0.2, 0.1], 0.55, 160, -40
    r.update_scene(arm.data, cam)
    img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
    found = ObjectDetector().find(img, ["screwdriver"], threshold=0.3)
    assert found and found[0].label == "screwdriver"
    ax = tool_axis(found[0].mask)
    # The handle (thick orange part) is the lower-left end in this view.
    assert ax.handle_end[1] > ax.tip_end[1] and ax.handle_end[0] < ax.tip_end[0]
