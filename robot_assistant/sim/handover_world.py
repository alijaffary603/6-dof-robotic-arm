"""What happens to the tool, and what the person does, in a simulated handover.

The tools are visual-only bodies (no collisions), so this decides who holds a tool:
    rack     -> gripper   when the gripper closes with its tool point at the grasp point
    gripper  -> hand      when the gripper opens while the person has hold of the tool
    gripper  -> dropped   when the gripper opens and nobody has hold of it (a bug, or a false grab)
While the tool is in the gripper, the gripper can't close past the tool's width, and a person pulling on
it pushes on the gripper (so the arm's joint loads change, like on the real arm).

SimPerson scripts the human: wait at a spot, reach for the handle once it's offered, grab and pull, then
walk away with the tool.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..config import RobotConfig
from ..hardware.sim_arm import SimArm

TOOL_WIDTH = 0.18  # gripper opening (0..1) where the jaws meet the tool's shaft
GRASP_TOLERANCE = 0.015  # m between the tool point and the grasp point for the grasp to take


def _quat_from_z(z: np.ndarray) -> np.ndarray:
    """A rotation taking +z to `z` (any roll), as a MuJoCo quaternion (w, x, y, z)."""
    z = np.asarray(z, dtype=float) / np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


class HandoverWorld:
    def __init__(self, arm: SimArm, cfg: RobotConfig, tool: str, present: bool = True):
        self.arm, self.cfg, self.tool = arm, cfg, cfg.tools[tool]
        self.holder = "rack" if present else "missing"  # missing: the rack slot is empty
        self.mocap = int(arm.model.body(f"tool_{tool}").mocapid[0])
        self.grip_body = int(arm.model.site("tool").bodyid[0])
        self._rel: np.ndarray | None = None  # tool offset from its holder
        self.pull_force = 0.0
        self._place(np.asarray(self.tool.grasp) if present else np.array([0.0, 0.0, -1.0]), self.tool.axis)

    def _place(self, position: np.ndarray, axis: np.ndarray) -> None:
        self.arm.data.mocap_pos[self.mocap] = position
        self.arm.data.mocap_quat[self.mocap] = _quat_from_z(axis)

    def tool_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(grasp point, axis toward the handle) of the tool, wherever it is."""
        d = self.arm.data
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.mocap_quat[self.mocap])
        return d.mocap_pos[self.mocap].copy(), R.reshape(3, 3)[:, 2].copy()

    def handle_end(self) -> np.ndarray:
        p, z = self.tool_pose()
        return p + z * self.tool.handle

    def step(self, person_holding: bool, palm: np.ndarray | None) -> None:
        """Call every tick after commanding the arm and before advancing the physics."""
        d, arm = self.arm.data, self.arm
        site = d.site("tool")
        tip, axis = site.xpos.copy(), site.xmat.reshape(3, 3)[:, 2].copy()
        opening = arm.gripper_opening()
        d.xfrc_applied[self.grip_body] = 0.0

        if self.holder == "rack":
            if opening < 0.5 and np.linalg.norm(tip - np.asarray(self.tool.grasp)) < GRASP_TOLERANCE:
                self.holder = "gripper"
        elif self.holder == "gripper":
            # The jaws stop on the shaft. (Compare openings, not angles: on the CAD gripper a larger angle
            # is MORE closed.)
            closed, fully_open = arm._grip_value(0.0), arm._grip_value(1.0)
            commanded = (arm.data.ctrl[arm._grip_act] - closed) / (fully_open - closed)
            if np.min(commanded) < TOOL_WIDTH:
                arm.data.ctrl[arm._grip_act] = arm._grip_value(TOOL_WIDTH)
            if opening > 0.5:
                self.holder = "hand" if person_holding and palm is not None else "dropped"
                if self.holder == "hand":
                    self._rel = self.handle_end() - palm
            else:
                self._place(tip, axis)
                if person_holding:
                    d.xfrc_applied[self.grip_body, :3] = self.pull_force * axis  # pulled toward the person
        if self.holder == "hand" and palm is not None:
            _, z = self.tool_pose()
            self._place(palm + self._rel - z * self.tool.handle, z)
        if self.holder == "dropped":
            p, z = self.tool_pose()
            self._place(np.array([p[0], p[1], 0.015]), np.array([z[0], z[1], 0.0]) / max(np.linalg.norm(z[:2]), 1e-9))


class SimPerson:
    """A scripted person: waits with their hand at `rest`; once the tool has been offered and held still
    for `patience` s, reaches for the handle's end at `reach_speed`, grabs it and pulls with `pull` N,
    and after the robot lets go, walks off toward `leave`."""

    def __init__(self, rest=(0.44, 0.0, 0.25), patience=1.5, reach_speed=0.15, pull=6.0,
                 leave=(0.60, 0.15, 0.30), grabs=True):
        self.palm = np.array(rest, dtype=float)
        self.patience, self.reach_speed, self.pull, self.grabs = patience, reach_speed, pull, grabs
        self.leave = np.array(leave, dtype=float)
        self.state = "waiting"
        self._still_since: float | None = None
        self._last_handle: np.ndarray | None = None

    @property
    def holding(self) -> bool:
        return self.state in ("holding", "leaving")

    def step(self, now: float, dt: float, world: HandoverWorld, task_phase: str) -> np.ndarray:
        handle = world.handle_end()
        if self.state == "waiting" and world.holder == "gripper" and task_phase == "offer":
            moved = self._last_handle is None or np.linalg.norm(handle - self._last_handle) > 0.002
            if moved or self._still_since is None:
                self._still_since = now  # wait until the offer has been still for `patience`
            if now - self._still_since >= self.patience:
                self.state = "reaching"
        elif self.state == "reaching":
            to = handle - self.palm
            if np.linalg.norm(to) < 0.01:
                self.state = "holding" if self.grabs else "touching"
            else:
                self.palm = self.palm + to / np.linalg.norm(to) * min(np.linalg.norm(to), self.reach_speed * dt)
        elif self.state == "holding" and world.holder == "hand":
            self.state = "leaving"
        elif self.state == "leaving":
            to = self.leave - self.palm
            if np.linalg.norm(to) > 1e-3:
                self.palm = self.palm + to / np.linalg.norm(to) * min(np.linalg.norm(to), 0.2 * dt)
        world.pull_force = self.pull if self.state == "holding" else 0.0
        self._last_handle = handle
        return self.palm.copy()
