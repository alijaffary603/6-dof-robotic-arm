"""Make the simulation less perfect, the way real servos and cameras are.

RealisticSimArm adds to SimArm: command latency, measurement latency, gear backlash, joint friction,
encoder quantization and measurement noise. CameraModel adds to the hand observation: latency, dropped
frames and noise. Every number is labeled with where it came from. Most are ASSUMED until the real arm
is measured (docs/hardware.md lists how): that's the point of labeling them.

All randomness comes from a seeded generator, so a scenario replays bit-identically.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..config import RobotConfig
from ..hardware.sim_arm import SimArm
from ..safety import HumanObservation

ENCODER_STEP = 2 * np.pi / 4096  # rad: ST3215 12-bit magnetic encoder (datasheet)


@dataclass(frozen=True)
class Param:
    value: float
    source: str  # "measured" | "datasheet" | "assumed"
    note: str = ""


def _p(value, source, note=""):
    return field(default_factory=lambda: Param(value, source, note))


@dataclass(frozen=True)
class Realism:
    command_latency: Param = _p(0.010, "assumed", "USB + firmware cycle + bus write, s")
    measurement_latency: Param = _p(0.015, "assumed", "bus read + telemetry period/2 + USB, s")
    encoder_step: Param = _p(ENCODER_STEP, "datasheet", "12-bit encoder, rad")
    position_noise: Param = _p(0.0005, "assumed", "rad, 1 sigma, on top of quantization")
    backlash: Param = _p(np.radians(0.5), "assumed", "rad of gear lash, dead band in the command")
    friction: Param = _p(0.05, "assumed", "N*m Coulomb friction per joint")
    damping: Param = _p(0.02, "assumed", "N*m*s/rad extra viscous damping per joint")
    camera_latency: Param = _p(0.080, "assumed", "capture to observation, s (measure it: docs/perception.md)")
    camera_drop: Param = _p(0.05, "assumed", "fraction of frames with no detection")
    camera_noise: Param = _p(0.01, "assumed", "m, 1 sigma per axis on the palm position")

    def table(self) -> list[tuple[str, float, str, str]]:
        return [(name, p.value, p.source, p.note) for name, p in self.__dict__.items()]


PERFECT = Realism(**{name: Param(0.0, "ideal") for name in Realism.__dataclass_fields__})


class RealisticSimArm(SimArm):
    def __init__(self, cfg: RobotConfig, realism: Realism = Realism(), seed: int = 0, **kwargs):
        super().__init__(cfg, **kwargs)
        self.realism = realism
        self.rng = np.random.default_rng(seed)
        m = self.model
        m.dof_frictionloss[self._dof] = realism.friction.value
        m.dof_damping[self._dof] += realism.damping.value
        self._pending: deque[tuple[float, np.ndarray, float | None]] = deque()
        self._history: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=4096)
        self._lash_target: np.ndarray | None = None
        self._record()

    def reset(self, q=None, gripper: float = 1.0) -> None:
        super().reset(q, gripper)
        self._pending, self._lash_target = deque(), None
        if hasattr(self, "_history"):
            self._history.clear()
            self._record()

    def _record(self) -> None:
        d = self.data
        self._history.append((float(d.time), d.qpos[self._qpos].copy(), d.qvel[self._dof].copy(),
                              d.actuator_force[self._act].copy()))

    def command(self, q: np.ndarray, gripper: float | None = None) -> None:
        """Arrives at the servos command_latency later."""
        self._pending.append((self.time + self.realism.command_latency.value, np.asarray(q, dtype=float).copy(),
                              gripper))

    def _apply(self, q: np.ndarray, gripper: float | None) -> None:
        # Backlash: the output only follows once the command has moved past the dead band.
        b = self.realism.backlash.value / 2.0
        if self._lash_target is None:
            self._lash_target = q.copy()
        self._lash_target = np.clip(self._lash_target, q - b, q + b)
        super().command(self._lash_target, gripper)

    def advance(self, dt: float) -> None:
        import mujoco

        steps = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(steps):
            while self._pending and self._pending[0][0] <= self.data.time + 1e-12:
                _, q, g = self._pending.popleft()
                self._apply(q, g)
            mujoco.mj_step(self.model, self.data)
            self._move_claw(self.model.opt.timestep)
            self._record()

    def measure(self, now: float):
        from ..control import ArmMeasurement

        t_seen = self.time - self.realism.measurement_latency.value
        sample = self._history[0]
        for s in reversed(self._history):
            if s[0] <= t_seen + 1e-12:
                sample = s
                break
        _, q, v, force = sample
        step = self.realism.encoder_step.value
        noisy = q + self.rng.normal(0.0, self.realism.position_noise.value, q.shape) if \
            self.realism.position_noise.value > 0 else q.copy()
        if step > 0:
            noisy = np.round(noisy / step) * step
        limit = self.cfg.sim.torque_limit
        return ArmMeasurement(stamp=now, position=noisy, velocity=v.copy(), load=force / limit,
                              current_a=2.7 * np.abs(force) / 2.94, torque_on=self.torque_on,
                              gripper=self.gripper_opening())

    def joint_positions(self) -> np.ndarray:
        """The TRUE joint angles (for metrics). Controllers should use measure()."""
        return super().joint_positions()


class CameraModel:
    """Turns the true palm position into what the camera pipeline would report."""

    def __init__(self, realism: Realism = Realism(), seed: int = 0):
        self.realism = realism
        self.rng = np.random.default_rng(seed + 7919)
        self._last: HumanObservation | None = None

    def observe(self, now: float, palm_at) -> HumanObservation | None:
        """palm_at(t) -> true palm position at time t (or None if nobody is there)."""
        r = self.realism
        if r.camera_drop.value > 0 and self.rng.random() < r.camera_drop.value:
            return self._last  # no detection this frame: the last one gets older
        captured = now - r.camera_latency.value
        palm = palm_at(captured)
        if palm is None:
            return self._last
        if r.camera_noise.value > 0:
            palm = palm + self.rng.normal(0.0, r.camera_noise.value, 3)
        self._last = HumanObservation(points=[palm], timestamp=captured)
        return self._last
