"""'Hand me the airpods': catalog -> camera -> grasp plan -> handover. Every refusal reason is tested,
and the full flow runs in simulation with a stand-in locator (the detector models are checked separately)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from robot_assistant.config import ToolConfig
from robot_assistant.perception.object_locator import LocateResult, VisionLocator, plan_grasp
from robot_assistant.perception.objects import Detection, ToolSighting
from robot_assistant.sim.handover_world import SimPerson

from .test_handover_task import Scene
from .test_objects import camera_looking_at, draw_tool

RADIAL = np.array([np.cos(np.radians(-45)), np.sin(np.radians(-45)), 0.0])  # toward the tool rack area
SPOT = np.array([0.247, -0.247, 0.10])  # a reachable spot (the rack's grasp point)


def sighting(center=SPOT, direction=RADIAL, length=0.18, width=0.025, label="screwdriver"):
    center, direction = np.asarray(center, float), np.asarray(direction, float)
    return ToolSighting(label, 0.9, center, direction, length, center + 0.5 * length * direction,
                        center - 0.5 * length * direction, width)


def entry(real_cfg, name):
    return real_cfg.objects.lookup(name)


def test_handle_tool_lying_handle_outward_gets_a_grasp_on_the_shaft(real_cfg):
    r = plan_grasp(sighting(), entry(real_cfg, "screwdriver"), real_cfg)
    assert r.ok, r.message
    assert r.grasp == "handle"
    assert r.tool.azimuth_deg == pytest.approx(-45, abs=1)
    assert r.tool.handle == pytest.approx(0.45 * 0.18 + 0.01)  # the handle sticks out past the grasp
    handle_end = SPOT + 0.09 * RADIAL
    assert np.linalg.norm(handle_end[:2] - np.array(r.tool.grasp[:2])) == pytest.approx(r.tool.handle, abs=1e-6)


def test_handle_pointing_at_the_arm_is_refused_with_what_to_do(real_cfg):
    r = plan_grasp(sighting(direction=-RADIAL), entry(real_cfg, "screwdriver"), real_cfg)
    assert not r.ok
    assert "handle points away from the arm" in r.message


def test_present_object_is_grasped_from_the_arms_side(real_cfg):
    r = plan_grasp(sighting(length=0.055, width=0.022, direction=np.array([0, 1.0, 0]), label="airpods"),
                   entry(real_cfg, "airpods"), real_cfg)
    assert r.ok, r.message
    assert r.grasp == "present"
    assert r.tool.azimuth_deg == pytest.approx(-45, abs=1)  # straight out from the base, not along the object
    assert r.tool.grasp[2] == pytest.approx(0.10 + 0.011)  # its middle, not the tray


def test_too_wide_for_the_gripper_is_refused(real_cfg):
    r = plan_grasp(sighting(width=0.08, label="cup"), entry(real_cfg, "cup"), real_cfg)
    assert not r.ok and "too wide" in r.message


def test_out_of_reach_is_refused(real_cfg):
    r = plan_grasp(sighting(center=[0.70, 0.0, 0.10], direction=[1.0, 0, 0]), entry(real_cfg, "screwdriver"),
                   real_cfg)
    assert not r.ok and "out of reach" in r.message


class FakeDetector:
    def __init__(self, detections):
        self.detections, self.asked = detections, []

    def find(self, image, names, threshold=0.3):
        self.asked.append(list(names))
        return [d for d in self.detections if d.label in names]


def test_locator_end_to_end_on_a_synthetic_photo(real_cfg):
    cal = camera_looking_at([0.75, 0.25, 0.55], [0.3, -0.1, 0.1])
    tip, handle = SPOT - 0.09 * RADIAL, SPOT + 0.09 * RADIAL
    mask = draw_tool(cal, tip, handle)
    det = FakeDetector([Detection("screwdriver", 0.8, (0, 0, 1280, 720), mask)])
    loc = VisionLocator(real_cfg, frame_source=lambda: np.zeros((720, 1280, 3), np.uint8), detector=det,
                        calibration=cal)
    r = loc.locate("screw driver")  # a spelling from the catalog
    assert r.ok, r.message
    assert det.asked == [["screwdriver"]]
    assert np.linalg.norm(np.array(r.tool.grasp[:2]) - SPOT[:2]) < 0.02


def test_locator_asks_the_detector_for_the_catalog_query(real_cfg):
    det = FakeDetector([])
    loc = VisionLocator(real_cfg, frame_source=lambda: np.zeros((10, 10, 3), np.uint8), detector=det,
                        calibration=camera_looking_at([0.75, 0.25, 0.55], [0.3, -0.1, 0.1]))
    r = loc.locate("air pods")
    assert det.asked == [["earbuds case"]]  # what OWLv2 recognizes better than the brand name
    assert not r.ok and "can't see the airpods" in r.message


def test_unlisted_objects_are_refused_before_looking(real_cfg):
    det = FakeDetector([])
    loc = VisionLocator(real_cfg, frame_source=lambda: None, detector=det,
                        calibration=camera_looking_at([0.75, 0.25, 0.55], [0.3, -0.1, 0.1]))
    r = loc.locate("hammer")
    assert not r.ok and "isn't on the list" in r.message
    assert det.asked == []  # didn't even look


class InstantLocator:
    """Stand-in for the camera: 'finds' the object at a known, reachable pose."""

    def __init__(self, result):
        self.result, self.asked = result, []

    def locate(self, name):
        self.asked.append(name)
        return self.result


def test_hand_me_the_airpods_in_simulation(real_cfg):
    # The sim has one visual tool body (the screwdriver's), so the stand-in object shares its pose and size:
    # the scripted person reaches for that body's end, and the grab detector must look at the same place.
    rack = real_cfg.tools["screwdriver"]
    found = LocateResult(True, "found the airpods", dataclasses.replace(rack, name="airpods"), "present")
    scene = Scene(real_cfg, SimPerson())
    scene.task.locator = InstantLocator(found)
    scene.run(0.1)
    assert scene.task.request("airpods")
    assert scene.task.phase == "locating"
    assert scene.run(40.0, until=lambda: scene.task.phase == "idle" and scene.world.holder == "hand")
    assert scene.phases[:2] == ["locating", "to_rack"] and scene.phases[-1] == "idle"
    assert scene.task.locator.asked == ["airpods"]
    assert not any(out.faults.any() for _, _, out, _ in scene.log)


def test_a_refusal_comes_back_as_a_reason_and_the_arm_does_not_move(real_cfg):
    scene = Scene(real_cfg, SimPerson())
    scene.task.locator = InstantLocator(LocateResult(False, "I can't see the cup"))
    scene.run(0.5)
    q0 = scene.arm.joint_positions()
    assert scene.task.request("cup")
    scene.run(2.0)
    assert scene.task.phase == "idle"
    assert scene.task.last_message == "I can't see the cup"
    assert np.max(np.abs(scene.arm.joint_positions() - q0)) < np.radians(1)


def test_rack_tools_still_come_from_the_rack_without_asking_the_camera(real_cfg):
    scene = Scene(real_cfg, SimPerson())
    scene.task.locator = InstantLocator(LocateResult(False, "should not be asked"))
    scene.run(0.1)
    assert scene.task.request("screwdriver")
    assert scene.task.phase == "to_rack"
    assert scene.task.locator.asked == []


def test_without_a_camera_unknown_objects_are_refused_now(real_cfg):
    scene = Scene(real_cfg, SimPerson())
    scene.run(0.1)
    assert not scene.task.request("airpods")
    assert "no camera" in scene.task.last_message
