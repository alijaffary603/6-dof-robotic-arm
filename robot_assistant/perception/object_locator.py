"""'Hand me the airpods' -> find it with the camera -> decide whether and how the arm can pick it up.

    locator = VisionLocator(cfg, frame_source=camera.latest_frame)
    result = locator.locate("airpods")
    result.ok, result.message, result.tool   # tool: a ToolConfig the HandoverTask can grasp

Checks, in order, each refusing with a reason a person can act on:
  1. On the allowed list (objects.catalog in robot.yaml), and light enough for the servos.
  2. Seen by the camera (OWLv2 + SAM 2, perception/objects.py), placed on the tray in the robot frame.
  3. Narrow enough for the gripper to close on.
  4. A handle tool must lie with its handle pointing away from the arm: the arm grasps it from the
     shaft side and offers the handle (it can't turn a tool around in its gripper).
  5. Reachable: pre-grasp, grasp and lift-out all solvable by IK (this 5-joint arm can't reach straight
     down, so the approach is tilted objects.approach_tilt below horizontal).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..config import CatalogEntry, RobotConfig, ToolConfig
from .objects import ToolSighting, locate_tool

GRIP_MARGIN = 0.005  # m the object must be narrower than the gripper's full opening
OUTWARD_DEG = 60.0  # how far a handle may point off "straight away from the arm"


@dataclass
class LocateResult:
    ok: bool
    message: str
    tool: ToolConfig | None = None
    grasp: str | None = None  # "handle" | "present"


def approach_axis(azimuth_deg: float, tilt_deg: float) -> np.ndarray:
    a, t = np.radians(azimuth_deg), np.radians(tilt_deg)
    return np.array([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t)])


def reachable(cfg: RobotConfig, position: np.ndarray, axis: np.ndarray) -> bool:
    """Pre-grasp (8 cm back), grasp, and lift-out (5 cm up, 6 cm back) all solvable, in that order."""
    from ..kinematics import solve_pointing_ik

    chain = cfg.chain()
    seed = cfg.home
    for p in (position - 0.08 * axis, position, position + [0.0, 0.0, 0.05] - 0.06 * axis):
        ik = solve_pointing_ik(chain, p, seed, axis, restarts=10, rng=0, max_iterations=200)
        if not ik.success:
            return False
        seed = ik.q
    return True


def plan_grasp(sighting: ToolSighting, entry: CatalogEntry, cfg: RobotConfig) -> LocateResult:
    """Where and how to grasp a seen object, or why not. Pure geometry + IK: no camera, no models."""
    name = entry.name
    if sighting.width > cfg.gripper.max_opening - GRIP_MARGIN:
        return LocateResult(False, f"the {name} is {sighting.width * 100:.1f} cm wide: too wide for the gripper "
                                   f"({cfg.gripper.max_opening * 100:.1f} cm)")
    tilt = cfg.objects.approach_tilt_deg
    radial = np.array([sighting.center[0], sighting.center[1], 0.0])
    radial /= np.linalg.norm(radial)
    if entry.grasp == "handle":
        h = sighting.handle_direction
        if float(h @ radial) < np.cos(np.radians(OUTWARD_DEG)):
            return LocateResult(False, f"turn the {name} so its handle points away from the arm, then ask again")
        handle_len = entry.handle_fraction * sighting.length
        grasp = sighting.handle_end - (handle_len + 0.01) * h  # on the shaft, just before the handle
        azimuth = float(np.degrees(np.arctan2(h[1], h[0])))
        protrusion = handle_len + 0.01
    else:  # present: grab it from the arm's side, hold it out as it is
        grasp = sighting.center.copy()
        azimuth = float(np.degrees(np.arctan2(radial[1], radial[0])))
        protrusion = 0.5 * sighting.length
    grasp = np.asarray(grasp, dtype=float) + [0.0, 0.0, 0.5 * sighting.width]  # its middle, not the tray
    if not reachable(cfg, grasp, approach_axis(azimuth, tilt)):
        return LocateResult(False, f"the {name} is out of reach at ({grasp[0]:.2f}, {grasp[1]:.2f}) m: "
                                   "move it into the tray area in front of the arm")
    tool = ToolConfig(name=name, grasp=tuple(float(v) for v in grasp), azimuth_deg=azimuth, tilt_deg=tilt,
                      handle=float(protrusion), shaft=float(max(0.0, sighting.length - protrusion)))
    return LocateResult(True, f"found the {name} at ({grasp[0]:.2f}, {grasp[1]:.2f}) m", tool, entry.grasp)


class VisionLocator:
    def __init__(self, cfg: RobotConfig, frame_source: Callable[[], np.ndarray], camera: str = "main",
                 detector=None, calibration=None, threshold: float = 0.3):
        from .hand3d import CameraCalibration

        self.cfg, self.frame_source, self.threshold = cfg, frame_source, threshold
        self.cal = calibration or CameraCalibration.load(camera)
        if not self.cal.located:
            raise ValueError("camera not located relative to the robot: run scripts/calibrate_camera.py locate")
        self._detector = detector  # loaded lazily (the models take ~30 s to load)

    @property
    def detector(self):
        if self._detector is None:
            from .objects import ObjectDetector

            self._detector = ObjectDetector()
        return self._detector

    def locate(self, said: str) -> LocateResult:
        objects = self.cfg.objects
        entry = objects.lookup(said)
        if entry is None:
            if not objects.allow_unknown:
                return LocateResult(False, f"'{said}' isn't on the list of things I may pick up")
            entry = CatalogEntry(name=said, grasp="present", mass_g=0.0)
        frame = self.frame_source()
        if frame is None:
            return LocateResult(False, "no camera image")
        found = self.detector.find(frame, [entry.query or entry.name], threshold=self.threshold)
        if not found:
            return LocateResult(False, f"I can't see the {entry.name}")
        try:
            sighting = locate_tool(found[0], self.cal, objects.tray_z)
        except ValueError as e:
            return LocateResult(False, f"saw the {entry.name} but couldn't place it: {e}")
        return plan_grasp(sighting, entry, self.cfg)
