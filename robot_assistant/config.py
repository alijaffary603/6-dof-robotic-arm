"""Load config/robot.yaml into typed, validated objects.

Inside the code everything is meters and radians. The YAML uses degrees
because they're easier to read and to measure with a protractor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

if TYPE_CHECKING:
    from .kinematics.chain import ArmChain

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "robot.yaml"


@dataclass(frozen=True)
class ServoConfig:
    channel: int
    center_deg: float  # servo angle when the joint is at 0
    direction: int  # +1 or -1: flip if the servo turns the wrong way


@dataclass(frozen=True)
class JointConfig:
    name: str
    origin: tuple[float, float, float]
    axis: tuple[float, float, float]
    limits_deg: tuple[float, float]
    servo: ServoConfig | None  # legacy PWM mapping; None until the bus servos are calibrated


@dataclass(frozen=True)
class GripperConfig:
    channel: int
    open_deg: float
    closed_deg: float
    max_opening: float  # m between fingertips when fully open
    joint: str | None = None  # CAD model joint the gripper servo drives (open/closed are its angles)


@dataclass(frozen=True)
class CadConfig:
    file: str  # MuJoCo model exported from CAD, relative to the project root
    mount_yaw_deg: float  # turn the CAD model about z so the arm's front faces +x


@dataclass(frozen=True)
class SimConfig:
    timestep: float
    kp: float
    kv: float
    armature: float
    torque_limit: float


@dataclass(frozen=True)
class SafetyConfig:
    stop_distance: float
    slow_distance: float
    max_speed: float
    min_speed: float
    blind_speed: float
    perception_timeout: float
    joint_limit_margin_deg: float
    min_z: float
    max_radius: float


@dataclass(frozen=True)
class SerialConfig:
    port: str | None
    baud: int


@dataclass(frozen=True)
class CameraConfig:
    source: int | str  # webcam index (Continuity Camera) or stream URL
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class RobotConfig:
    joints: tuple[JointConfig, ...]
    tool_offset: tuple[float, float, float]
    home_deg: tuple[float, ...]
    max_joint_speed_dps: float
    gripper: GripperConfig
    sim: SimConfig
    safety: SafetyConfig
    serial: SerialConfig
    cameras: dict[str, CameraConfig]
    cad: CadConfig | None = None  # None: simulate the simple model generated from this file

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def home(self) -> np.ndarray:
        """Home pose in radians."""
        return np.radians(np.array(self.home_deg, dtype=float))

    @property
    def max_joint_speed(self) -> float:
        """Per-joint speed cap in rad/s."""
        return float(np.radians(self.max_joint_speed_dps))

    def chain(self) -> ArmChain:
        from .kinematics.chain import ArmChain

        return ArmChain.from_config(self)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> RobotConfig:
    path = Path(path)
    with path.open() as f:
        raw = yaml.safe_load(f)
    try:
        cfg = _parse(raw)
    except (KeyError, TypeError, IndexError) as e:
        raise ValueError(f"{path}: missing or malformed setting ({type(e).__name__}: {e})") from e
    _validate(cfg, path)
    return cfg


def _vec3(v) -> tuple[float, float, float]:
    if len(v) != 3:
        raise TypeError(f"expected 3 numbers, got {v!r}")
    return (float(v[0]), float(v[1]), float(v[2]))


def _parse(raw: dict) -> RobotConfig:
    arm = raw["arm"]
    joints = tuple(
        JointConfig(
            name=str(j["name"]),
            origin=_vec3(j["origin"]),
            axis=_vec3(j["axis"]),
            limits_deg=(float(j["limits"][0]), float(j["limits"][1])),
            servo=_servo(j.get("servo")),
        )
        for j in arm["joints"]
    )
    g = raw["gripper"]
    s = raw["sim"]
    sf = raw["safety"]
    ser = raw.get("serial") or {}
    cams = raw.get("cameras") or {}
    return RobotConfig(
        joints=joints,
        tool_offset=_vec3(arm["tool_offset"]),
        home_deg=tuple(float(x) for x in arm["home"]),
        max_joint_speed_dps=float(arm["max_joint_speed"]),
        gripper=GripperConfig(
            channel=int(g["servo"]["channel"]),
            open_deg=float(g["servo"]["open"]),
            closed_deg=float(g["servo"]["closed"]),
            max_opening=float(g["max_opening"]),
            joint=g.get("joint"),
        ),
        sim=SimConfig(
            timestep=float(s["timestep"]),
            kp=float(s["kp"]),
            kv=float(s["kv"]),
            armature=float(s["armature"]),
            torque_limit=float(s["torque_limit"]),
        ),
        safety=SafetyConfig(
            stop_distance=float(sf["stop_distance"]),
            slow_distance=float(sf["slow_distance"]),
            max_speed=float(sf["max_speed"]),
            min_speed=float(sf["min_speed"]),
            blind_speed=float(sf["blind_speed"]),
            perception_timeout=float(sf["perception_timeout"]),
            joint_limit_margin_deg=float(sf["joint_limit_margin"]),
            min_z=float(sf["workspace"]["min_z"]),
            max_radius=float(sf["workspace"]["max_radius"]),
        ),
        serial=SerialConfig(port=ser.get("port"), baud=int(ser.get("baud", 115200))),
        cameras={
            name: CameraConfig(source=c["source"], width=c.get("width"), height=c.get("height"))
            for name, c in cams.items()
        },
        cad=CadConfig(file=str(raw["cad"]["file"]), mount_yaw_deg=float(raw["cad"]["mount_yaw"]))
        if raw.get("cad")
        else None,
    )


def _servo(s) -> ServoConfig | None:
    if s is None:
        return None
    return ServoConfig(channel=int(s["channel"]), center_deg=float(s["center"]), direction=int(s["direction"]))


def _validate(cfg: RobotConfig, path: Path) -> None:
    problems: list[str] = []
    names = cfg.joint_names
    if not names:
        problems.append("arm.joints is empty")
    if len(set(names)) != len(names):
        problems.append(f"joint names must be unique: {names}")
    for j in cfg.joints:
        lo, hi = j.limits_deg
        if not lo < hi:
            problems.append(f"{j.name}: limits must be [lower, upper] with lower < upper, got {list(j.limits_deg)}")
        if np.linalg.norm(j.axis) < 1e-9:
            problems.append(f"{j.name}: axis is zero")
        if j.servo is not None and j.servo.direction not in (-1, 1):
            problems.append(f"{j.name}: servo direction must be 1 or -1")
    if len(cfg.home_deg) != len(cfg.joints):
        problems.append(f"arm.home has {len(cfg.home_deg)} values but there are {len(cfg.joints)} joints")
    else:
        for j, h in zip(cfg.joints, cfg.home_deg):
            if not j.limits_deg[0] <= h <= j.limits_deg[1]:
                problems.append(f"arm.home: {j.name}={h} is outside its limits {list(j.limits_deg)}")
    sf = cfg.safety
    if not 0 < sf.stop_distance < sf.slow_distance:
        problems.append("safety: need 0 < stop_distance < slow_distance")
    if not 0 < sf.min_speed <= sf.max_speed:
        problems.append("safety: need 0 < min_speed <= max_speed")
    if not 0 < sf.blind_speed <= sf.max_speed:
        problems.append("safety: need 0 < blind_speed <= max_speed")
    if cfg.max_joint_speed_dps <= 0:
        problems.append("arm.max_joint_speed must be positive")
    if cfg.cad is not None and not (PROJECT_ROOT / cfg.cad.file).is_file():
        problems.append(f"cad.file not found: {cfg.cad.file}")
    if cfg.cad is not None and cfg.gripper.joint is None:
        problems.append("gripper.joint is required with a CAD model")
    if problems:
        raise ValueError(f"{path}: invalid config:\n  - " + "\n  - ".join(problems))
