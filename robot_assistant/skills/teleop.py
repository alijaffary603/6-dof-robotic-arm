"""Drive the arm from the keyboard, for testing (sim, fake board, or the real arm).

It is a Task like ScriptedHandover: it only PROPOSES where to go. ControlCore still smooths every move
(motion limiter), checks faults and states, and the safety shield still verifies every command. So it
is the safe way to do first motion on the real arm: with no person in view the shield limits the arm
to the blind crawl speed (5 cm/s).

Keys (one press = one step; hold a key to repeat).

Joint mode: one key pair per joint, top row and the key below it turn it opposite ways:
    q / a    yaw (base)     counter-clockwise / clockwise, seen from above
    w / s    shoulder       lean forward / back
    e / d    elbow          fold forward / back
    r / f    wrist pitch    tilt forward / back
    t / g    wrist roll     counter-clockwise / clockwise, seen from above
    1 .. 5 then + / -  also move one joint (also = and _)

Tool (cartesian) mode: the tool moves in straight lines, in the robot's own frame:
    w / s    tool forward / back   (robot +x / -x)
    a / d    tool left / right     (robot +y / -y)
    r / f    tool up / down        (robot +z / -z)

Both modes:
    m        switch between joint mode and tool mode
    z / x    open / close the gripper: hold to keep moving, let go to stop (lowercase: X is the runner's stop key)
    space    stop: forget the target, hold where the arm is

Tool mode keeps the wrist roll it starts with (roll barely moves the tool, so the IK would otherwise let it
drift, and the gripper could turn over). To turn the gripper, use joint mode, joint 5.

The target never runs more than MAX_LEAD ahead of the arm, so holding a key can't queue up a big
jump, and it is kept inside the shield's workspace so it stays reachable.
"""

from __future__ import annotations

import numpy as np

from ..config import SafetyConfig
from ..kinematics import ArmChain, solve_ik
from ..safety import HumanObservation
from .handover import Proposal

CART_STEP = 0.01  # m per key press
JOINT_STEP = np.radians(3.0)  # rad per key press
MAX_LEAD = 0.04  # m the cartesian target may run ahead of the tool
MAX_JOINT_LEAD = np.radians(10.0)  # rad a joint target may run ahead of the joint
ROLL_HOLD = np.radians(5.0)  # rad: tool mode keeps the wrist roll this close to where it started
RESYNC_AFTER = 0.2  # s without being asked: the task was paused, so start again from where the arm is

MOVES = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "r": (0, 0, 1), "f": (0, 0, -1)}
JOG = {"+": 1, "=": 1, "-": -1, "_": -1}
# Joint mode: key -> (joint index, sign). Joint angles grow with the base turning counter-clockwise and the
# shoulder, elbow and wrist tilting back (see ZERO/TEST_MOVE in scripts/calibrate_servos.py), so the top row
# turns the base and roll counter-clockwise and leans the pitch joints forward.
JOINT_KEYS = {"q": (0, 1), "a": (0, -1), "w": (1, -1), "s": (1, 1), "e": (2, -1), "d": (2, 1),
              "r": (3, -1), "f": (3, 1), "t": (4, 1), "g": (4, -1)}
GRIP_STEP = 0.10  # of full travel: how far one press moves the gripper (and how far it coasts after a held key)
GRIP_SPEED = 0.33  # of full travel per second (about 16 deg/s at the servo)
GRIP_KEYS = {"z": 1, "x": -1}  # open, close
DRIVE_KEYS = set(MOVES) | set(JOINT_KEYS)  # lowercase letters that move the arm in some mode
KEYS = DRIVE_KEYS | set(JOG) | set("12345mMzx ")


class KeyboardTeleop:
    def __init__(self, chain: ArmChain, safety: SafetyConfig, joint_names: list[str], ik_iterations: int = 30,
                 mode: str = "cartesian"):
        if mode not in ("cartesian", "joint"):
            raise ValueError(f"mode must be 'cartesian' or 'joint', not {mode!r}")
        self.chain, self.safety, self.joint_names = chain, safety, list(joint_names)
        self.ik_iterations = ik_iterations
        self.mode = mode
        self.joint = 0
        self.gripper: float | None = None  # stays where it is until z or x is pressed
        self._grip_goal: float | None = None  # where the gripper is ramping to
        self._grip_press = 0  # +1 / -1: a gripper key arrived since the last tick
        self._pos: np.ndarray | None = None  # cartesian target
        self._start: tuple[float, float, float] | None = None  # (position azimuth, axis azimuth, axis tilt)
        self._held: ArmChain = chain  # the arm with its wrist roll held, for tool mode's IK
        self._q: np.ndarray | None = None  # joint target
        self._q_ref: np.ndarray | None = None  # where the arm was at the last tick
        self._last_now: float | None = None

    # ---- input

    def handle_key(self, key: str) -> bool:
        """Apply one key press. Returns False for keys it doesn't use."""
        if key not in KEYS:
            return False
        key = key if key in JOG else key.lower()
        if key == " ":
            self._forget()
            self._grip_press, self._grip_goal = 0, self.gripper
        elif key == "m":
            self.mode = "joint" if self.mode == "cartesian" else "cartesian"
            self._forget()
        elif key in GRIP_KEYS:
            self._grip_press = GRIP_KEYS[key]
        elif key in "12345":
            if int(key) <= len(self.joint_names):
                self.joint = int(key) - 1
                self.mode = "joint"
        elif key in MOVES and self.mode == "cartesian":
            if self._ensure_targets():
                self._pos = self._pos + CART_STEP * np.array(MOVES[key], dtype=float)
        elif key in JOINT_KEYS and self.mode == "joint":
            joint, sign = JOINT_KEYS[key]
            if joint < len(self.joint_names) and self._ensure_targets():
                self.joint = joint
                self._q[joint] += sign * JOINT_STEP
        elif key in JOG and self.mode == "joint":
            if self._ensure_targets():
                self._q[self.joint] += JOG[key] * JOINT_STEP
        return True

    def _forget(self) -> None:
        self._pos = self._start = self._q = None

    def _ensure_targets(self) -> bool:
        """Targets start from where the arm is. False before the first tick (nothing known yet)."""
        if self._q_ref is None:
            return False
        if self.mode == "joint" and self._q is None:
            self._q = self._q_ref.copy()
        if self.mode == "cartesian" and self._pos is None:
            tool = self.chain.fk(self._q_ref)
            self._pos = tool[:3, 3].copy()
            axis = tool[:3, 2]
            self._start = (np.arctan2(self._pos[1], self._pos[0]), np.arctan2(axis[1], axis[0]),
                           np.arcsin(np.clip(axis[2], -1.0, 1.0)))
            roll = float(self.chain.clamp(self._q_ref)[-1])  # a servo can read a little past its limit
            self._held = self.chain.with_roll_range(roll - ROLL_HOLD, roll + ROLL_HOLD)
        return True

    def _axis_for(self, p: np.ndarray) -> np.ndarray:
        """Keep the gripper's tilt, and turn its heading with the base. A 5-joint arm can't keep a fixed
        pointing direction while it moves sideways: moving sideways means turning the base."""
        pos_az0, axis_az0, tilt = self._start
        az = axis_az0 + (np.arctan2(p[1], p[0]) - pos_az0)
        return np.array([np.cos(tilt) * np.cos(az), np.cos(tilt) * np.sin(az), np.sin(tilt)])

    def describe(self) -> str:
        grip = "-" if self.gripper is None else f"{100 * self.gripper:.0f}% open"
        if self.mode == "joint":
            return f"joint mode: {self.joint + 1} {self.joint_names[self.joint]}, gripper {grip}"
        where = "-" if self._pos is None else "(" + ", ".join(f"{v:.2f}" for v in self._pos) + ")"
        return f"tool mode: target {where} m, gripper {grip}"

    # ---- Task

    def propose(self, q_ref: np.ndarray, human: HumanObservation | None, now: float, meas=None) -> Proposal:
        if self._last_now is None or now - self._last_now > RESYNC_AFTER:
            self._forget()  # first call, or we were paused/held: don't resume toward an old target
            self.gripper = self._grip_goal = None  # and leave the gripper as it is (a held object stays held)
            self._grip_press = 0
            self._last_now = now
        self._drive_gripper(now - self._last_now, None if meas is None else meas.gripper)
        self._last_now = now
        self._q_ref = np.asarray(q_ref, dtype=float).copy()
        self._ensure_targets()

        if self.mode == "joint":
            self._q = self.chain.clamp(np.clip(self._q, self._q_ref - MAX_JOINT_LEAD, self._q_ref + MAX_JOINT_LEAD))
            return Proposal(self._q.copy(), self.chain.fk(self._q)[:3, 3], None, self.gripper)

        tool = self.chain.fk(self._q_ref)[:3, 3]
        self._pos = self._inside_workspace(self._pos)
        lead = self._pos - tool
        if np.linalg.norm(lead) > MAX_LEAD:
            self._pos = tool + lead * (MAX_LEAD / np.linalg.norm(lead))
        ik = solve_ik(self._held, self._pos, self._q_ref, target_axis=self._axis_for(self._pos),
                      max_iterations=self.ik_iterations)
        return Proposal(ik.q, self._pos.copy(), ik, self.gripper)

    def _drive_gripper(self, dt: float, measured: float | None) -> None:
        """Ramp the gripper slowly, starting from where it is, and never far ahead of the last key press."""
        if self._grip_press:
            if self.gripper is None:
                self.gripper = 1.0 if measured is None else float(np.clip(measured, 0.0, 1.0))
            self._grip_goal = float(np.clip(self.gripper + self._grip_press * GRIP_STEP, 0.0, 1.0))
            self._grip_press = 0
        if self.gripper is not None:
            step = GRIP_SPEED * dt
            self.gripper += float(np.clip(self._grip_goal - self.gripper, -step, step))

    def _inside_workspace(self, p: np.ndarray) -> np.ndarray:
        p = p.copy()
        p[2] = max(p[2], self.safety.min_z + 0.03)
        r = np.linalg.norm(p[:2])
        limit = self.safety.max_radius - 0.01
        if r > limit:
            p[:2] *= limit / r
        return p
