"""Simulated arm in MuJoCo, behind the same interface as the real arm.

Uses the team's CAD model when robot.yaml has a `cad` section (sim/cad_model.py), otherwise
a simple model generated from robot.yaml (sim/mjcf.py).
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..config import RobotConfig
from ..sim.cad_model import build_cad_model, sync_coupled_joints
from ..sim.mjcf import build_mjcf
from .base import ArmInterface

FINGERS = ("finger_left", "finger_right")
# A CAD claw without a joint (`gripper.joint: null`) can't move in the model, so its opening is tracked
# as a number that moves at this pace, like a servo would. ASSUMED: replace with the new gripper's measured speed.
FIXED_CLAW_STROKE_S = 0.5  # s from fully open to closed


class SimArm(ArmInterface):
    def __init__(self, cfg: RobotConfig, *, xml: str | None = None):
        super().__init__(cfg.chain())
        self.cfg = cfg
        if xml is not None:
            self.model = mujoco.MjModel.from_xml_string(xml)
        elif cfg.cad is not None:
            self.model = build_cad_model(cfg)
        else:
            self.model = mujoco.MjModel.from_xml_string(build_mjcf(cfg))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._qpos = np.array([m.joint(n).qposadr[0] for n in cfg.joint_names])
        self._dof = np.array([m.joint(n).dofadr[0] for n in cfg.joint_names])
        self._act = np.array([m.actuator(n).id for n in cfg.joint_names])
        g = cfg.gripper
        # CAD model whose claw has no joint (e.g. exported while the gripper's mates were fixed): the claw's
        # parts are there (mass, shape, the pads that define the tool point) but nothing in it moves.
        self.fixed_claw = xml is None and cfg.cad is not None and g.joint is None
        if self.fixed_claw:
            self._grip_qpos = self._grip_act = np.array([], dtype=int)
            self._grip_value = lambda frac: frac
        elif g.joint is not None:
            # One servo drives both fingers through gears (CAD model): opening -> joint angle.
            self._grip_qpos = np.array([m.joint(g.joint).qposadr[0]])
            self._grip_act = np.array([m.actuator(g.joint).id])
            closed, opened = np.radians([g.closed_deg, g.open_deg])
            self._grip_value = lambda frac: closed + frac * (opened - closed)
        else:
            # Two independent sliding fingers (generated model): opening -> slide distance.
            self._grip_qpos = np.array([m.joint(n).qposadr[0] for n in FINGERS])
            self._grip_act = np.array([m.actuator(n).id for n in FINGERS])
            half = g.max_opening / 2.0
            self._grip_value = lambda frac: frac * half
        self._gains = (m.actuator_gainprm[self._act].copy(), m.actuator_biasprm[self._act].copy())
        self.torque_on = True
        self.reset()

    def reset(self, q: np.ndarray | None = None, gripper: float = 1.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q = self.cfg.home if q is None else self.chain.clamp(q)
        self.data.qpos[self._qpos] = q
        self.data.ctrl[self._act] = q
        g = self._grip_value(float(np.clip(gripper, 0.0, 1.0)))
        self.data.qpos[self._grip_qpos] = g
        self.data.ctrl[self._grip_act] = g
        # Fixed claw only: opening (0 closed .. 1 fully open), where it's heading, and how far a held
        # object keeps the jaws apart.
        self._claw = self._claw_target = float(np.clip(gripper, 0.0, 1.0))
        self._jaw_stop = 0.0
        sync_coupled_joints(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self._qpos].copy()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self._dof].copy()

    def command(self, q: np.ndarray, gripper: float | None = None) -> None:
        self.data.ctrl[self._act] = self.chain.clamp(np.asarray(q, dtype=float))
        if gripper is not None:
            self._claw_target = float(np.clip(gripper, 0.0, 1.0))
            if self._claw_target > self._jaw_stop:
                self._jaw_stop = 0.0  # opening past the held object lets go of it
            self.data.ctrl[self._grip_act] = self._grip_value(self._claw_target)

    def stop_jaws_at(self, opening: float) -> None:
        """Something is between the jaws: they can't close past `opening` (0 closed .. 1 fully open).
        Compares openings, not angles: on the CAD gripper a larger angle is MORE closed. On the fixed
        claw the stop holds until the claw is commanded open past it (even a command still in flight)."""
        if self.fixed_claw:
            self._jaw_stop = opening
            self._claw = max(self._claw, opening)
            return
        closed, fully_open = self._grip_value(0.0), self._grip_value(1.0)
        commanded = (self.data.ctrl[self._grip_act] - closed) / (fully_open - closed)
        if np.min(commanded) < opening:
            self.data.ctrl[self._grip_act] = self._grip_value(opening)

    def advance(self, dt: float) -> None:
        steps = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
        self._move_claw(steps * self.model.opt.timestep)

    def _move_claw(self, seconds: float) -> None:
        """Fixed claw only: move its tracked opening toward the command at the servo-like pace."""
        if self.fixed_claw:
            step = seconds / FIXED_CLAW_STROKE_S
            target = max(self._claw_target, self._jaw_stop)
            self._claw += float(np.clip(target - self._claw, -step, step))

    @property
    def time(self) -> float:
        return float(self.data.time)

    def set_torque(self, on: bool) -> None:
        """Torque off makes the arm joints limp (they sag under gravity, like the real servos)."""
        if on == self.torque_on:
            return
        m = self.model
        gain, bias = self._gains
        m.actuator_gainprm[self._act] = gain if on else 0.0
        m.actuator_biasprm[self._act] = bias if on else 0.0
        if on:
            self.data.ctrl[self._act] = self.joint_positions()  # hold where it is now
        self.torque_on = on

    def gripper_opening(self) -> float:
        """0 closed .. 1 fully open, measured."""
        g = self.cfg.gripper
        if self.fixed_claw:
            return self._claw
        if g.joint is None:
            return float(np.mean(self.data.qpos[self._grip_qpos]) / (g.max_opening / 2.0))
        closed, opened = np.radians([g.closed_deg, g.open_deg])
        return float((self.data.qpos[self._grip_qpos[0]] - closed) / (opened - closed))

    def measure(self, now: float):
        from ..control import ArmMeasurement

        force = self.data.actuator_force[self._act]
        limit = self.cfg.sim.torque_limit
        return ArmMeasurement(stamp=now, position=self.joint_positions(), velocity=self.joint_velocities(),
                              load=force / limit, current_a=2.7 * np.abs(force) / 2.94,  # ST3215: 2.7 A at stall
                              torque_on=self.torque_on, gripper=self.gripper_opening())

    def tool_position_sim(self) -> np.ndarray:
        """Tool position as MuJoCo computes it (used to cross-check our FK)."""
        return self.data.site("tool").xpos.copy()

    def set_marker(self, body_name: str, position: np.ndarray) -> None:
        """Move a mocap marker body (e.g. 'human_hand' or 'target')."""
        mocap_id = int(self.model.body(body_name).mocapid[0])
        if mocap_id < 0:
            raise ValueError(f"body {body_name!r} is not a mocap body")
        self.data.mocap_pos[mocap_id] = position
