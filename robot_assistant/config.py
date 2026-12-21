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
class BusServoConfig:
    """One ST3215 on the serial bus. Raw positions are encoder ticks, 0..4095 per turn."""

    id: int
    zero_raw: int | None = None  # raw reading with the joint at 0 (the CAD pose); None until calibrated
    direction: int | None = None  # +1 if raw increases as the joint angle increases, else -1

    TICKS_PER_REV = 4096

    @property
    def calibrated(self) -> bool:
        return self.zero_raw is not None and self.direction is not None

    def to_rad(self, raw: float) -> float:
        return float(self.direction * (raw - self.zero_raw) * 2.0 * np.pi / self.TICKS_PER_REV)

    def to_raw(self, q: float) -> int:
        return int(round(self.zero_raw + self.direction * q * self.TICKS_PER_REV / (2.0 * np.pi)))


@dataclass(frozen=True)
class GripperServoConfig:
    id: int
    open_raw: int | None = None
    closed_raw: int | None = None
    max_torque: float = 0.4  # fraction of stall torque the servo may use: it stalls whenever it grips something

    @property
    def calibrated(self) -> bool:
        return self.open_raw is not None and self.closed_raw is not None

    def to_raw(self, opening: float) -> int:
        return int(round(self.closed_raw + float(np.clip(opening, 0.0, 1.0)) * (self.open_raw - self.closed_raw)))

    def to_opening(self, raw: float) -> float:
        return float((raw - self.closed_raw) / (self.open_raw - self.closed_raw))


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
    # CAD model joint the gripper servo drives (open/closed are its angles). None with a CAD model: the
    # claw has no joint in the CAD (it can't move there) and the sim tracks its opening as a number.
    joint: str | None = None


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
    # v2 additions (0 = off: the original shield exactly)
    sweep_checks: int = 0  # extra poses verified between this tick's start and end
    person_radius: float = 0.0  # m around each tracked point
    person_speed: float = 0.0  # m/s: the radius grows by this times the observation's age


@dataclass(frozen=True)
class MotionConfig:
    """Limits for the motion limiter (smooth references), per joint."""

    max_acceleration_dps2: float = 360.0
    max_jerk_dps3: float = 3600.0


@dataclass(frozen=True)
class FaultConfig:
    """Thresholds for the fault monitor. Defaults are starting points to check on the real arm."""

    stale_after: float = 0.1  # s without a new measurement
    missing_cycles: int = 3  # consecutive unanswered reads before a servo counts as missing
    max_plausible_speed_dps: float = 600.0  # faster than this between readings is a glitch
    range_margin_deg: float = 10.0  # beyond a joint limit before a reading is implausible
    max_tracking_error_deg: float = 10.0
    tracking_delay: float = 0.0  # s from command to seeing it measured; tracking compares like with like
    max_temperature_c: float = 65.0
    max_current_a: float = 2.0
    min_voltage: float = 10.5  # 3.5 V per cell on the 3S LiPo
    max_voltage: float = 12.9
    slow_fault_cycles: int = 5  # temperature/voltage readings out of range in a row before they count
    servo_status_mask: int = 0xFF  # which ST3215 status bits count as errors (verify on hardware)


@dataclass(frozen=True)
class ToolConfig:
    """A tool waiting in the rack. Its frame: origin at the grasp point, z along the tool toward the handle."""

    name: str
    grasp: tuple[float, float, float]  # m, robot frame: where the gripper's tool point closes on it
    azimuth_deg: float  # direction the gripper points to grasp it (and the handle points), about z
    tilt_deg: float  # ... and its tilt above (+) or below (-) horizontal
    handle: float  # m the handle sticks out past the grasp point (this end is offered to the person)
    shaft: float  # m of tool on the other side of the gripper (the working end)

    @property
    def axis(self) -> np.ndarray:
        a, t = np.radians(self.azimuth_deg), np.radians(self.tilt_deg)
        return np.array([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t)])


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    grasp: str  # "handle": offered handle-first (tools) | "present": held out as is (AirPods case, cup)
    mass_g: float
    handle_fraction: float = 0.45  # handle tools: share of the length that is handle
    spellings: tuple[str, ...] = ()  # other names people (or speech recognition) use for it
    query: str | None = None  # what to ask the detector for, if not the name


@dataclass(frozen=True)
class ObjectsConfig:
    """What the robot may pick up when it finds it with the camera. Anything else is refused."""

    tray_z: float = 0.10  # m: height of the surface / holders objects rest on
    approach_tilt_deg: float = -25.0  # gripper approach below horizontal (this arm can't reach straight down)
    max_mass_g: float = 200.0  # servo torque budget (docs/hardware.md)
    allow_unknown: bool = False
    catalog: tuple[CatalogEntry, ...] = ()

    def lookup(self, said: str) -> CatalogEntry | None:
        said = said.lower().strip()
        for e in self.catalog:
            if said == e.name or said in e.spellings:
                return e
        return None


@dataclass(frozen=True)
class HandoverConfig:
    gap: float = 0.10  # m between the handle's end and the palm when offering (keep > safety.stop_distance)
    approach_speed: float = 0.05  # m/s for the straight-line moves into and out of the rack
    grab_load_threshold: float = 0.08  # change in joint load (fraction of max) that counts as a pull
    grab_near: float = 0.06  # m: the palm must be this close to the handle's end for a pull to count
    grab_hold_time: float = 0.15  # s the pull must last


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
    motion: MotionConfig = MotionConfig()
    faults: FaultConfig = FaultConfig()
    servos: dict[str, BusServoConfig] | None = None  # bus servos by joint name (None: not set up)
    gripper_servo: GripperServoConfig | None = None
    tools: dict[str, ToolConfig] | None = None  # the tool rack (None: no tools configured)
    handover: HandoverConfig = HandoverConfig()
    objects: ObjectsConfig = ObjectsConfig()
    pointing_roll_deg: tuple[float, float] | None = None  # last joint's range while pointing (None: any roll)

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
        pointing_roll_deg=None if arm.get("pointing_roll") is None else
        (float(arm["pointing_roll"][0]), float(arm["pointing_roll"][1])),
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
            sweep_checks=int(sf.get("sweep_checks", 0)),
            person_radius=float(sf.get("person_radius", 0.0)),
            person_speed=float(sf.get("person_speed", 0.0)),
        ),
        serial=SerialConfig(port=ser.get("port"), baud=int(ser.get("baud", 115200))),
        cameras={
            name: CameraConfig(source=c["source"], width=c.get("width"), height=c.get("height"))
            for name, c in cams.items()
        },
        cad=CadConfig(file=str(raw["cad"]["file"]), mount_yaw_deg=float(raw["cad"]["mount_yaw"]))
        if raw.get("cad")
        else None,
        motion=MotionConfig(**{k: float(v) for k, v in _renamed(raw.get("motion"), MOTION_KEYS).items()}),
        faults=_faults(raw.get("faults")),
        servos=_bus_servos(raw.get("servos"), [j.name for j in joints]),
        gripper_servo=_gripper_servo(raw.get("servos")),
        tools={name: ToolConfig(name=name, grasp=_vec3(t["grasp"]), azimuth_deg=float(t["pointing"]["azimuth"]),
                                tilt_deg=float(t["pointing"]["tilt"]), handle=float(t["handle"]),
                                shaft=float(t["shaft"]))
               for name, t in raw["tools"].items()} if raw.get("tools") else None,
        handover=HandoverConfig(**{k: float(v) for k, v in (raw.get("handover") or {}).items()}),
        objects=_objects(raw.get("objects")),
    )


def _objects(section: dict | None) -> ObjectsConfig:
    if not section:
        return ObjectsConfig()
    catalog = tuple(
        CatalogEntry(name=str(name).lower(), grasp=str(e["grasp"]), mass_g=float(e["mass_g"]),
                     handle_fraction=float(e.get("handle_fraction", 0.45)),
                     spellings=tuple(str(s).lower() for s in e.get("spellings", ())), query=e.get("query"))
        for name, e in (section.get("catalog") or {}).items())
    return ObjectsConfig(tray_z=float(section.get("tray_z", 0.10)),
                         approach_tilt_deg=float(section.get("approach_tilt", -25.0)),
                         max_mass_g=float(section.get("max_mass_g", 200.0)),
                         allow_unknown=bool(section.get("allow_unknown", False)), catalog=catalog)


MOTION_KEYS = {"max_acceleration": "max_acceleration_dps2", "max_jerk": "max_jerk_dps3"}
FAULT_KEYS = {"max_plausible_speed": "max_plausible_speed_dps", "range_margin": "range_margin_deg",
              "max_tracking_error": "max_tracking_error_deg"}


def _renamed(section: dict | None, names: dict[str, str]) -> dict:
    """YAML keys -> dataclass field names (the YAML leaves units out; the code spells them out)."""
    if not section:
        return {}
    return {names.get(k, k): v for k, v in section.items()}


def _faults(section: dict | None) -> FaultConfig:
    integers = {"missing_cycles", "slow_fault_cycles", "servo_status_mask"}
    return FaultConfig(**{k: int(v) if k in integers else float(v)
                          for k, v in _renamed(section, FAULT_KEYS).items()})


def _optional_int(v) -> int | None:
    return None if v is None else int(v)


def _bus_servos(section: dict | None, joint_names: list[str]) -> dict[str, BusServoConfig] | None:
    if not section:
        return None
    return {
        name: BusServoConfig(id=int(section[name]["id"]), zero_raw=_optional_int(section[name].get("zero")),
                             direction=_optional_int(section[name].get("direction")))
        for name in joint_names
    }


def _gripper_servo(section: dict | None) -> GripperServoConfig | None:
    """None when there is no gripper servo (`gripper: null`, e.g. while the gripper is being redesigned)."""
    if not section or section.get("gripper") is None:
        return None
    g = section["gripper"]
    max_torque = float(g.get("max_torque", GripperServoConfig.max_torque))
    if not 0.0 < max_torque <= 1.0:
        raise ValueError(f"servos.gripper.max_torque must be in (0, 1], not {max_torque}")
    return GripperServoConfig(id=int(g["id"]), open_raw=_optional_int(g.get("open")),
                              closed_raw=_optional_int(g.get("closed")), max_torque=max_torque)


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
    if cfg.pointing_roll_deg is not None and cfg.joints:
        (lo, hi), (jlo, jhi) = cfg.pointing_roll_deg, cfg.joints[-1].limits_deg
        if not jlo <= lo < hi <= jhi:
            problems.append(f"arm.pointing_roll: need lower < upper, inside {cfg.joints[-1].name}'s limits "
                            f"[{jlo}, {jhi}], got [{lo}, {hi}]")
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
    for e in cfg.objects.catalog:
        if e.grasp not in ("handle", "present"):
            problems.append(f"objects.catalog.{e.name}: grasp must be 'handle' or 'present'")
        if e.mass_g > cfg.objects.max_mass_g:
            problems.append(f"objects.catalog.{e.name}: {e.mass_g} g is over max_mass_g {cfg.objects.max_mass_g}")
    if cfg.handover.gap <= cfg.safety.stop_distance:
        problems.append("handover.gap must be larger than safety.stop_distance (the shield stops the handle there)")
    m = cfg.motion
    if m.max_acceleration_dps2 <= 0 or m.max_jerk_dps3 <= 0:
        problems.append("motion: max_acceleration and max_jerk must be positive")
    if cfg.servos is not None:
        ids = [s.id for s in cfg.servos.values()] + ([cfg.gripper_servo.id] if cfg.gripper_servo else [])
        if len(set(ids)) != len(ids):
            problems.append(f"servos: IDs must be unique, got {ids}")
        if any(not 0 <= i <= 253 for i in ids):
            problems.append("servos: IDs must be 0..253")
        for name, sv in cfg.servos.items():
            if sv.direction not in (None, -1, 1):
                problems.append(f"servos.{name}: direction must be 1, -1 or null")
            if sv.zero_raw is not None and not 0 <= sv.zero_raw < BusServoConfig.TICKS_PER_REV:
                problems.append(f"servos.{name}: zero must be 0..4095")
    if problems:
        raise ValueError(f"{path}: invalid config:\n  - " + "\n  - ".join(problems))
