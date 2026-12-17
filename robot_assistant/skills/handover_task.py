"""The full handover: "hand me the screwdriver" -> pick it from the rack -> offer it handle-first -> wait
until the person has hold of it -> let go -> back away -> home.

A Task for ControlCore, so every motion still goes through the motion limiter, the fault monitor, the
robot states and the safety shield. While it holds a tool it reports `held_length`, and the shield then
checks the handle's end as well as the gripper.

Phases:
    idle         at home, gripper open, waiting for request(name)
    locating     (objects not in the rack) the camera looks for it on a background thread while the arm
                 holds; then either a grasp plan (-> to_rack) or a refusal with the reason (-> idle)
    to_rack      joint move to the pre-grasp pose in front of the tool
    approach     straight line in to the grasp point (approach_speed), gripper open
    grasp        close the gripper; if it closes all the way, it missed the tool -> failed
    lift         straight line up and back out of the rack
    offer        hold the handle's end `gap` in front of the palm, pointing at it, following the hand.
                 Once the hand comes closer than that, hold still so the person can take it. When the
                 person pulls on it (GrabDetector), -> release
    release      open the gripper, then the tool is the person's
    retreat      straight line back, away from the hand
    home         joint move home -> idle
    failed       something went wrong (missed grasp): stop where it is; request() again to retry

The arm never pushes the tool into the hand: the handle stops `gap` short of the palm (and the shield's
stop zone is smaller than that), and the person reaches the last few centimeters.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from ..config import RobotConfig, ToolConfig
from ..kinematics import ArmChain, solve_pointing_ik
from ..safety import HumanObservation
from .handover import Proposal, offer_pose

PREGRASP_BACK = 0.08  # m in front of the grasp point, along the approach
LIFT_UP, LIFT_BACK = 0.05, 0.06  # m: out of the rack
RETREAT = 0.10  # m back from the person after letting go
CLOSE_TIME = 0.8  # s to close / open the gripper
MISSED = 0.05  # gripper opening below this after closing = nothing in the jaws
HOME_TOLERANCE = np.radians(1.0)
AT_TARGET = 0.004  # m: a straight-line move is done


class GrabDetector:
    """Has the person taken hold of the tool?

    Only when the palm is right at the handle's end AND the arm's joint loads show a pull (relative to a
    baseline taken just before the hand got there) AND the arm is nearly still (so its own motion isn't
    mistaken for a pull) for `hold_time`. Vision alone isn't enough: a hand near the handle that isn't
    holding it would get the tool dropped on it.
    """

    def __init__(self, threshold: float, near: float, hold_time: float, baseline_time: float = 0.4,
                 still: float = 0.15):
        self.threshold, self.near, self.hold_time = threshold, near, hold_time
        self.baseline_time, self.still = baseline_time, still
        self.reset()

    def reset(self) -> None:
        self._history: list[tuple[float, np.ndarray]] = []
        self._baseline: np.ndarray | None = None
        self._since: float | None = None

    def update(self, now: float, handle_end: np.ndarray, palm: np.ndarray | None, load: np.ndarray | None,
               velocity: np.ndarray | None) -> bool:
        if load is None:
            return False
        near = palm is not None and np.linalg.norm(palm - handle_end) < self.near
        if not near:
            self._history = [(t, ld) for t, ld in self._history if now - t <= self.baseline_time] + [(now, load)]
            self._baseline, self._since = None, None
            return False
        if self._baseline is None:
            if not self._history:
                return False
            self._baseline = np.median([ld for _, ld in self._history], axis=0)  # just before the hand arrived
        moving = velocity is not None and float(np.max(np.abs(velocity))) > self.still
        pulled = float(np.max(np.abs(load - self._baseline))) > self.threshold
        if pulled and not moving:
            self._since = now if self._since is None else self._since
            return now - self._since >= self.hold_time
        self._since = None
        return False


@dataclass
class _Line:
    """A straight-line move of the tool point at constant speed, keeping the gripper's direction."""

    start: np.ndarray
    end: np.ndarray
    axis: np.ndarray
    speed: float
    t0: float

    def point(self, now: float) -> tuple[np.ndarray, bool]:
        length = float(np.linalg.norm(self.end - self.start))
        s = 1.0 if length < 1e-9 else min(1.0, self.speed * (now - self.t0) / length)
        return self.start + s * (self.end - self.start), s >= 1.0


class HandoverTask:
    def __init__(self, cfg: RobotConfig, chain: ArmChain, ik_iterations: int = 50, locator=None):
        """locator: finds objects that aren't in the rack (perception/object_locator.VisionLocator, or
        anything with locate(name) -> LocateResult). Without one, only rack tools can be handed over."""
        if not cfg.tools and locator is None:
            raise ValueError("robot.yaml has no `tools` and there's no camera locator: nothing to hand over")
        self.cfg, self.chain, self.ik_iterations = cfg, chain, ik_iterations
        self.locator = locator
        self.last_message = ""  # why the last request was refused, or what was found
        self._located = None  # LocateResult from the background search
        self._lock = threading.Lock()
        h = cfg.handover
        self.detector = GrabDetector(h.grab_load_threshold, h.grab_near, h.grab_hold_time)
        self.phase = "idle"
        self.tool: ToolConfig | None = None
        self.gripper = 1.0
        self.held_length = 0.0  # read by ControlCore for the shield
        self.events: list[str] = []  # phase changes, for logs (the caller may clear it)
        self.handle_end: np.ndarray | None = None  # where the handle's end is, while holding
        self._line: _Line | None = None
        self._q_goal: np.ndarray | None = None
        self._t_phase = 0.0
        self._last_now: float | None = None

    # ---- commands

    def request(self, name: str) -> bool:
        """'Hand me the <name>'. Accepted when idle (or after a failure). A rack tool starts right away;
        anything else is looked for with the camera (if there is a locator). False = refused now, with
        the reason in last_message; a camera search reports its outcome later (events, last_message)."""
        if self.phase not in ("idle", "failed"):
            self.last_message = f"busy ({self.phase})"
            return False
        if self.cfg.tools and name in self.cfg.tools:
            self.tool = self.cfg.tools[name]
            self.last_message = f"handing over the {name} from the rack"
            self._goto("to_rack", self._last_now or 0.0)
            return True
        if self.locator is None:
            self.last_message = f"there's no {name} in the rack, and no camera to look for one"
            return False
        self._located = None
        self.last_message = f"looking for the {name}"
        self._goto("locating", self._last_now or 0.0, name)
        threading.Thread(target=self._search, args=(name,), daemon=True).start()
        return True

    def _search(self, name: str) -> None:
        try:
            result = self.locator.locate(name)
        except Exception as e:  # a camera or model problem must not take the control loop down
            from ..perception.object_locator import LocateResult

            result = LocateResult(False, f"couldn't look for the {name}: {e}")
        with self._lock:
            self._located = result

    def _goto(self, phase: str, now: float, why: str = "") -> None:
        self.events.append(f"{self.phase} -> {phase}" + (f" ({why})" if why else ""))
        self.phase, self._t_phase, self._line, self._q_goal = phase, now, None, None

    # ---- Task

    def propose(self, q_ref: np.ndarray, human: HumanObservation | None, now: float, meas=None) -> Proposal | None:
        self._last_now = now
        q_ref = np.asarray(q_ref, dtype=float)
        T = self.chain.fk(q_ref)
        tool_point, tool_axis = T[:3, 3], T[:3, 2]
        if self.held_length > 0:
            self.handle_end = tool_point + tool_axis * self.held_length
        palm = None
        if human is not None and now - human.timestamp <= self.cfg.safety.perception_timeout:
            palm = np.asarray(human.points[0], dtype=float)
        tool = self.tool

        if self.phase == "idle":
            return self._joint_move(q_ref, self.cfg.home)
        if self.phase == "locating":
            with self._lock:
                result = self._located
            if result is None:
                return None  # still looking: hold where it is
            self.last_message = result.message
            if not result.ok:
                self._goto("idle", now, result.message)
                return None
            self.tool = result.tool
            self._goto("to_rack", now, result.message)
            return None
        if self.phase == "failed":
            return None  # hold where it is

        if self.phase == "to_rack":
            if self._q_goal is None:
                self._q_goal = self._solve(tool.grasp - PREGRASP_BACK * tool.axis, tool.axis, q_ref)
                if self._q_goal is None:
                    self._goto("failed", now, "pre-grasp pose unreachable")
                    return None
            goal = self._q_goal
            if np.max(np.abs(q_ref - goal)) < HOME_TOLERANCE:
                self._goto("approach", now)  # (clears _q_goal, hence the local)
            return self._joint_move(q_ref, goal)

        if self.phase == "approach":
            return self._line_move(q_ref, now, tool_point, np.asarray(tool.grasp), tool.axis, "grasp")

        if self.phase == "grasp":
            self.gripper = 0.0
            if now - self._t_phase >= CLOSE_TIME:
                if meas is not None and meas.gripper is not None and meas.gripper < MISSED:
                    self.gripper = 1.0
                    self._goto("failed", now, "gripper closed on nothing")
                    return None
                self.held_length = tool.handle
                self._goto("lift", now)
            return Proposal(q_ref.copy(), tool_point.copy(), None, self.gripper)

        if self.phase == "lift":
            end = np.asarray(tool.grasp) + [0.0, 0.0, LIFT_UP] - LIFT_BACK * tool.axis
            return self._line_move(q_ref, now, tool_point, end, tool.axis, "offer")

        if self.phase == "offer":
            if palm is None:
                self.detector.update(now, self.handle_end, None, None if meas is None else meas.load, None)
                return None  # nobody to hand it to: hold (ControlCore brings the arm to rest)
            if self.detector.update(now, self.handle_end, palm, None if meas is None else meas.load,
                                    None if meas is None else meas.velocity):
                self._goto("release", now, "person has hold of it")
                return Proposal(q_ref.copy(), tool_point.copy(), None, self.gripper)
            if np.linalg.norm(palm - self.handle_end) < 0.9 * self.cfg.handover.gap:
                # The hand is coming in to take it: hold still. Following the hand here would keep the
                # gap constant and the person could never reach the handle.
                return Proposal(q_ref.copy(), tool_point.copy(), None, self.gripper)
            standoff = self.held_length + self.cfg.handover.gap
            target, axis = offer_pose(palm, standoff)
            ik = solve_pointing_ik(self.chain, target, q_ref, axis, max_iterations=self.ik_iterations)
            return Proposal(ik.q, target, ik, self.gripper)

        if self.phase == "release":
            self.gripper = 1.0
            opened = meas is not None and meas.gripper is not None and meas.gripper > 0.6
            if opened or now - self._t_phase >= CLOSE_TIME:
                self.held_length, self.handle_end = 0.0, None
                self.detector.reset()
                self._goto("retreat", now)
            return Proposal(q_ref.copy(), tool_point.copy(), None, self.gripper)

        if self.phase == "retreat":
            return self._line_move(q_ref, now, tool_point, tool_point - RETREAT * tool_axis, tool_axis, "home",
                                   speed=2 * self.cfg.handover.approach_speed)

        if self.phase == "home":
            if np.max(np.abs(q_ref - self.cfg.home)) < HOME_TOLERANCE:
                self._goto("idle", now, f"handed over the {tool.name}")
            return self._joint_move(q_ref, self.cfg.home)
        raise RuntimeError(f"unknown phase {self.phase}")

    # ---- helpers

    def _solve(self, position, axis, seed) -> np.ndarray | None:
        ik = solve_pointing_ik(self.chain, np.asarray(position, dtype=float), seed, axis, restarts=10, rng=0,
                               max_iterations=200)
        return ik.q if ik.success else None

    def _joint_move(self, q_ref, goal) -> Proposal:
        """Head for a joint goal; the motion limiter makes it smooth."""
        return Proposal(np.asarray(goal, dtype=float).copy(), self.chain.fk(goal)[:3, 3], None, self.gripper)

    def _line_move(self, q_ref, now, tool_point, end, axis, next_phase, speed=None) -> Proposal:
        if self._line is None:
            self._line = _Line(tool_point.copy(), np.asarray(end, dtype=float), np.asarray(axis, dtype=float),
                               speed or self.cfg.handover.approach_speed, now)
        line = self._line  # (_goto clears self._line)
        point, finished = line.point(now)
        if finished and np.linalg.norm(tool_point - line.end) < AT_TARGET:
            self._goto(next_phase, now)
        ik = solve_pointing_ik(self.chain, point, q_ref, line.axis, max_iterations=self.ik_iterations)
        return Proposal(ik.q, point, ik, self.gripper)
