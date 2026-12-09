"""Record a session's control ticks, and replay them through a fresh ControlCore.

Every tick logs what went INTO ControlCore.update() (the measurement, the person, operator requests,
the task's proposal) and what came OUT (the command, torque, state, shield reasons), as JSON lines.
Python's json writes floats with repr(), which round-trips exactly, so replaying a log must reproduce
every command bit for bit. A recorded session (sim or real arm) is then a regression test: if a code
change alters behavior, replay shows the first tick where it differs.

    log = SessionLog("data/logs/run.jsonl", cfg)        # then ControlCore(..., log=log)
    report = replay("data/logs/run.jsonl", cfg)         # -> ReplayReport(ticks, mismatches)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import RobotConfig
from ..safety import HumanObservation
from ..skills import Proposal

FORMAT = 1


def _list(a) -> list | None:
    return None if a is None else np.asarray(a, dtype=float).tolist()


class SessionLog:
    def __init__(self, path: str | Path, cfg: RobotConfig, note: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w")
        self._write({"type": "header", "format": FORMAT, "created": time.time(), "note": note,
                     "joints": cfg.joint_names})

    def _write(self, record: dict) -> None:
        self._f.write(json.dumps(record) + "\n")

    def tick(self, now, meas, human, requests, proposal, held_length, out) -> None:
        self._write({
            "type": "tick", "now": now,
            "meas": {"stamp": meas.stamp, "position": _list(meas.position), "velocity": _list(meas.velocity),
                     "load": _list(meas.load), "temperature_c": _list(meas.temperature_c),
                     "voltage_v": _list(meas.voltage_v), "current_a": _list(meas.current_a),
                     "status": list(meas.status), "valid": list(meas.valid), "torque_on": meas.torque_on,
                     "estop": meas.estop, "extra_faults": meas.extra_faults, "gripper": meas.gripper},
            "human": None if human is None else {"points": _list(human.points), "timestamp": human.timestamp},
            "requests": [int(r) for r in requests],
            "proposal": None if proposal is None else {
                "q_target": _list(proposal.q_target), "gripper": proposal.gripper,
                "target_position": _list(proposal.target_position)},
            "held_length": held_length,
            "out": {"q_command": _list(out.q_command), "torque": out.torque, "state": int(out.state),
                    "reasons": [] if out.shield is None else list(out.shield.reasons)},
        })

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read(path: str | Path) -> tuple[dict, list[dict]]:
    header, ticks = None, []
    with Path(path).open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["type"] == "header":
                header = rec
            elif rec["type"] == "tick":
                ticks.append(rec)
    if header is None or header.get("format") != FORMAT:
        raise ValueError(f"{path}: not a session log (format {FORMAT})")
    return header, ticks


class ReplayTask:
    """Gives back the recorded proposals, and checks it is asked on exactly the recorded ticks."""

    def __init__(self):
        self.held_length = 0.0
        self.recorded: dict | None = None
        self.asked = False

    def propose(self, q_ref, human, now, meas=None) -> Proposal | None:
        self.asked = True
        p = self.recorded
        if p is None:
            return None
        return Proposal(np.array(p["q_target"]), None if p["target_position"] is None else
                        np.array(p["target_position"]), None, p["gripper"])


@dataclass
class ReplayReport:
    ticks: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def identical(self) -> bool:
        return not self.mismatches


def replay(path: str | Path, cfg: RobotConfig, dt: float = 0.02, max_mismatches: int = 20) -> ReplayReport:
    from . import ArmMeasurement, ControlCore, RobotEvent

    _, ticks = read(path)
    task = ReplayTask()
    core = ControlCore(cfg, cfg.chain(), task, dt)
    report = ReplayReport()
    for i, t in enumerate(ticks):
        m = t["meas"]
        meas = ArmMeasurement(stamp=m["stamp"], position=np.array(m["position"]), velocity=np.array(m["velocity"]),
                              load=np.array(m["load"]), temperature_c=np.array(m["temperature_c"]),
                              voltage_v=np.array(m["voltage_v"]), current_a=np.array(m["current_a"]),
                              status=m["status"], valid=m["valid"], torque_on=m["torque_on"], estop=m["estop"],
                              gripper=m["gripper"], extra_faults=m["extra_faults"])
        h = t["human"]
        human = None if h is None else HumanObservation(points=np.array(h["points"]), timestamp=h["timestamp"])
        for r in t["requests"]:
            core.request(RobotEvent(r))
        task.recorded, task.asked, task.held_length = t["proposal"], False, t["held_length"]
        out = core.update(t["now"], meas, human)
        report.ticks += 1
        expected = t["out"]
        problems = []
        if task.asked != (t["proposal"] is not None) and t["proposal"] is not None:
            problems.append("the task was not asked for a proposal")
        if out.q_command.tolist() != expected["q_command"]:
            diff = np.max(np.abs(out.q_command - np.array(expected["q_command"])))
            problems.append(f"q_command differs by {diff:.3g} rad")
        if out.torque != expected["torque"] or int(out.state) != expected["state"]:
            problems.append(f"torque/state {out.torque}/{out.state} vs {expected['torque']}/{expected['state']}")
        reasons = [] if out.shield is None else list(out.shield.reasons)
        if reasons != expected["reasons"]:
            problems.append(f"shield reasons {reasons} vs {expected['reasons']}")
        if problems:
            report.mismatches.append(f"tick {i} (t={t['now']:.3f}): " + "; ".join(problems))
            if len(report.mismatches) >= max_mismatches:
                break
    return report
