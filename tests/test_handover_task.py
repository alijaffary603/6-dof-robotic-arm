"""The full handover in simulation: rack -> grasp -> offer -> the person takes it -> release -> home.
Plus the ways it must NOT let go, and the shield covering the held tool."""

from __future__ import annotations

import numpy as np
import pytest

from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation
from robot_assistant.sim.handover_world import HandoverWorld, SimPerson
from robot_assistant.skills.handover_task import GrabDetector, HandoverTask

DT = 0.02
FULL_SEQUENCE = ["to_rack", "approach", "grasp", "lift", "offer", "release", "retreat", "home", "idle"]


class Scene:
    def __init__(self, cfg, person: SimPerson | None = None, tool_present: bool = True):
        self.cfg = cfg
        self.arm = SimArm(cfg)
        self.task = HandoverTask(cfg, self.arm.chain)
        self.core = ControlCore(cfg, self.arm.chain, self.task, DT)
        self.world = HandoverWorld(self.arm, cfg, "screwdriver", present=tool_present)
        self.person = person
        self.phases: list[str] = []
        self.log = []  # (palm, q_before, output, held_length)
        self.core.request(RobotEvent.ENABLE)
        self.core.request(RobotEvent.START)

    def run(self, seconds: float, until=None):
        end = self.arm.time + seconds
        while self.arm.time < end:
            now = self.arm.time
            palm = None if self.person is None else self.person.step(now, DT, self.world, self.task.phase)
            human = None if palm is None else HumanObservation(points=[palm], timestamp=now)
            q_before = None if self.core.q_ref is None else self.core.q_ref.copy()
            held = self.task.held_length
            out = self.core.update(now, self.arm.measure(now), human)
            self.arm.set_torque(out.torque)
            self.arm.command(out.q_command, gripper=out.gripper)
            if palm is not None:
                self.arm.set_marker("human_hand", palm)
            self.world.step(self.person is not None and self.person.holding, palm)
            self.arm.advance(DT)
            self.phases += [e.split(" -> ")[1].split(" ")[0] for e in self.task.events]
            self.task.events.clear()
            self.log.append((palm, q_before, out, held))
            if until is not None and until():
                return True
        return until is None

    def request(self):
        self.run(0.1)
        assert self.core.state == RobotState.ACTIVE
        assert self.task.request("screwdriver")


def test_full_handover(real_cfg):
    scene = Scene(real_cfg, SimPerson())
    scene.request()
    assert scene.run(40.0, until=lambda: scene.task.phase == "idle" and scene.world.holder == "hand")
    assert scene.phases == FULL_SEQUENCE
    assert not any(out.faults.any() for _, _, out, _ in scene.log)
    # The wrist stays the right way up the whole time (arm.pointing_roll).
    lo, hi = np.radians(real_cfg.pointing_roll_deg)
    rolls = [out.q_command[-1] for _, _, out, _ in scene.log]
    assert lo - 0.02 <= min(rolls) and max(rolls) <= hi + 0.02
    np.testing.assert_allclose(scene.arm.joint_positions(), real_cfg.home, atol=np.radians(2))
    # The tool really went with the person: its handle is where their hand is.
    assert np.linalg.norm(scene.world.handle_end() - scene.person.palm) < 0.03


def test_does_not_let_go_when_the_hand_only_touches_the_handle(real_cfg):
    scene = Scene(real_cfg, SimPerson(grabs=False))
    scene.request()
    scene.run(25.0)
    assert scene.person.state == "touching"
    assert scene.task.phase == "offer"
    assert scene.world.holder == "gripper"


def test_does_not_let_go_with_nobody_there(real_cfg):
    scene = Scene(real_cfg, person=None)
    scene.request()
    scene.run(20.0)
    assert scene.task.phase == "offer"
    assert scene.world.holder == "gripper"


def test_an_empty_rack_slot_is_a_failed_grasp_not_a_handover(real_cfg):
    scene = Scene(real_cfg, SimPerson(), tool_present=False)
    scene.request()
    assert scene.run(15.0, until=lambda: scene.task.phase == "failed")
    assert scene.task.held_length == 0.0
    assert scene.task.gripper == 1.0  # opened again


def test_shield_covers_the_held_tool_while_offering(real_cfg):
    """While holding the tool, the arm never moves the handle's end (or any arm point) closer to the
    palm once it is inside the stop zone. The person may close in; the robot may not."""
    scene = Scene(real_cfg, SimPerson())
    scene.request()
    scene.run(40.0, until=lambda: scene.task.phase == "idle")
    shield = scene.core.shield
    checked = 0
    for palm, q_before, out, held in scene.log:
        if palm is None or q_before is None or out.shield is None or held == 0.0:
            continue
        shield.held_length = held
        d_before = np.min(np.linalg.norm(shield.arm_points(q_before) - palm, axis=1))
        d_after = np.min(np.linalg.norm(shield.arm_points(out.q_command) - palm, axis=1))
        if d_before < real_cfg.safety.stop_distance:
            checked += 1
            assert d_after >= d_before - 1e-9
    assert checked > 10, "the person's hand should have come inside the stop zone to take the tool"


def test_requests_are_only_taken_when_idle(real_cfg):
    scene = Scene(real_cfg, SimPerson())
    assert not scene.task.request("hammer")  # not in the rack
    scene.request()
    assert not scene.task.request("screwdriver")  # busy


class TestGrabDetector:
    def make(self):
        return GrabDetector(threshold=0.08, near=0.06, hold_time=0.15)

    def feed(self, det, t0, t1, palm_dist, load, velocity=0.0):
        handle = np.zeros(3)
        palm = np.array([palm_dist, 0.0, 0.0])
        out = False
        for t in np.arange(t0, t1, DT):
            out = det.update(t, handle, palm, np.full(5, load), np.full(5, velocity))
        return out

    def test_sustained_pull_with_the_hand_at_the_handle(self):
        det = self.make()
        self.feed(det, 0.0, 1.0, palm_dist=0.20, load=0.10)  # baseline, hand away
        assert not self.feed(det, 1.0, 1.1, palm_dist=0.02, load=0.25)  # pulled, but not long enough yet
        assert self.feed(det, 1.1, 1.3, palm_dist=0.02, load=0.25)

    def test_load_change_without_the_hand_there_is_not_a_grab(self):
        det = self.make()
        self.feed(det, 0.0, 1.0, palm_dist=0.20, load=0.10)
        assert not self.feed(det, 1.0, 2.0, palm_dist=0.20, load=0.40)  # bumped, or its own motion

    def test_hand_there_without_a_pull_is_not_a_grab(self):
        det = self.make()
        self.feed(det, 0.0, 1.0, palm_dist=0.20, load=0.10)
        assert not self.feed(det, 1.0, 3.0, palm_dist=0.02, load=0.12)

    def test_load_change_while_the_arm_moves_is_not_a_grab(self):
        det = self.make()
        self.feed(det, 0.0, 1.0, palm_dist=0.20, load=0.10)
        assert not self.feed(det, 1.0, 2.0, palm_dist=0.02, load=0.30, velocity=0.5)
