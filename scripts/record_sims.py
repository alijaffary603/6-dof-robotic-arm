"""Record every important simulation of our arm to data/videos/, one labeled video per scenario.

    .venv/bin/python scripts/record_sims.py                  # all of them (a couple of minutes)
    .venv/bin/python scripts/record_sims.py --list           # what's available
    .venv/bin/python scripts/record_sims.py lunges gripper   # just some
    .venv/bin/python scripts/record_sims.py --gif            # small GIFs instead of .mp4

Also writes data/videos/INDEX.md: what each video shows and the numbers measured while recording.
Everything here is simulation (MuJoCo, our CAD model). Servo strength is assumed, not measured yet.
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from robot_assistant.config import PROJECT_ROOT, RobotConfig, load_config
from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.hardware import SimArm
from robot_assistant.safety import HumanObservation, SafetyShield
from robot_assistant.sim.cad_model import PAD_MESHES
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.sim.realism import Realism
from robot_assistant.sim.recorder import Camera, Recorder
from robot_assistant.skills.handover import offer_pose
from robot_assistant.skills import RecklessController, ScriptedHandover

DT = 0.02  # 50 Hz control loop, same as the demo and the tests
SETTLE = 3.0  # s before tracking error counts
HAND_CENTER = (0.44, 0.0, 0.25)  # comfortable handover distance for this arm (see tests/test_cad_model.py)
STOP_ZONE_RGBA = (1.0, 0.15, 0.15, 0.18)
LOST_HAND_RGBA = (0.6, 0.6, 0.6, 0.2)
# Half the 90 deg/s speed cap. At the full cap the sim shoulder can't lift the arm fast enough: it sits at the
# assumed 2 N*m torque limit and lags its command by ~30 deg (measured 2026-12-08). Commands jump straight to
# full speed today; the Stage 2 acceleration/jerk limiter and measured servo torque will revisit this.
TOUR_SPEED_DPS = 45.0
SHORT = {"yaw": "yaw", "shoulder": "sh", "elbow": "el", "wrist_pitch": "wp", "wrist_roll": "wr"}
SHIELD_WORDS = {
    "joint_speed": "capping joint speed",
    "speed": "capping arm speed",
    "closing_speed": "slowing near the hand",
    "too_close": "STOP: too close to the hand",
    "workspace": "STOP: edge of workspace",
    "human_not_visible": "can't see the person",
}


@dataclass
class Output:
    path: Path
    fps: int
    width: int
    height: int

    def recorder(self, arm: SimArm, camera: Camera | None = None) -> Recorder:
        return Recorder(arm.model, arm.data, self.path, self.fps, self.width, self.height, camera)


@dataclass
class Scenario:
    key: str
    filename: str
    title: str  # shown on the video
    shows: str  # for INDEX.md
    run: Callable[[RobotConfig, Output, "Scenario"], list[str]]  # returns measured results


def shield_status(reasons: list[str]) -> str:
    words = [SHIELD_WORDS.get(r, r) for r in sorted(reasons) if r != "joint_limit"]
    return ", ".join(words) or "following"


# ---------------------------------------------------------------- handover scenarios


def run_handover(cfg: RobotConfig, out: Output, sc: Scenario, *, path: SyntheticHandPath, seconds: float,
                 controller=ScriptedHandover, lost: tuple[float, float] | None = None) -> dict:
    """Closed loop: hand moves -> controller -> shield -> simulated servos. Returns metrics."""
    arm = SimArm(cfg)
    shield = SafetyShield(arm.chain, cfg.safety, cfg.max_joint_speed)
    ctrl = controller(arm.chain, shield)
    rec = out.recorder(arm)
    m = arm.model
    hand_geom = m.body_geomadr[m.body("human_hand").id]
    hand_rgba = m.geom_rgba[hand_geom].copy()

    errors, closest, stop_ticks, faults, ik_fails = [], np.inf, 0, 0, 0
    last_obs, frozen, cmd_drift, arm_drift = None, None, 0.0, 0.0
    while arm.time < seconds:
        now = arm.time
        palm = path.position(now)
        seen = lost is None or not lost[0] <= now < lost[1]
        if seen:
            last_obs = HumanObservation(points=[palm], timestamp=now)
        # When the camera loses the hand, the controller keeps getting the last (aging) report.
        q_meas = arm.joint_positions()
        step = ctrl.step(q_meas, last_obs, now, DT)
        arm.command(step.q_command)
        arm.set_marker("human_hand", palm)
        if step.target_position is not None:
            arm.set_marker("target", step.target_position)
        m.geom_rgba[hand_geom] = hand_rgba if seen else LOST_HAND_RGBA
        arm.advance(DT)

        closest = min(closest, float(np.min(np.linalg.norm(shield.arm_points(q_meas) - palm, axis=1))))
        stop_ticks += "too_close" in step.shield.reasons
        faults += step.tracking_fault
        if step.ik is not None and not step.ik.success:
            ik_fails += 1
        if now > SETTLE and seen and step.target_position is not None and controller is ScriptedHandover:
            errors.append(float(np.linalg.norm(arm.chain.fk(q_meas)[:3, 3] - step.target_position)))
        stale = lost is not None and now - lost[0] > cfg.safety.perception_timeout and not seen
        if stale:
            frozen = (step.q_command, q_meas) if frozen is None else frozen
            cmd_drift = max(cmd_drift, float(np.max(np.abs(step.q_command - frozen[0]))))
            arm_drift = max(arm_drift, float(np.max(np.abs(q_meas - frozen[1]))))

        if rec.due(arm.time):
            lines = [sc.title, f"t = {arm.time:4.1f} s    shield: {shield_status(step.shield.reasons)}"]
            if lost is not None:
                lines.append("camera: tracking the hand" if seen else "camera: LOST the hand (grey ball)")
            spheres = [(palm, cfg.safety.stop_distance, STOP_ZONE_RGBA)] if seen else []
            rec.capture(lines, spheres)
    rec.save()
    return {"errors": np.array(errors), "closest": closest, "stop_ticks": stop_ticks, "faults": faults,
            "ik_fails": ik_fails, "cmd_drift": cmd_drift, "arm_drift": arm_drift, "frames": rec.count}


def tracking_lines(r: dict) -> list[str]:
    e = r["errors"] * 100
    return [f"tracking error: mean {e.mean():.1f} cm, within 2 cm {np.mean(e < 2) * 100:.0f}% of the time",
            f"closest any arm point got to the palm: {r['closest'] * 100:.1f} cm",
            f"safety stops: {r['stop_ticks']} ticks; tracking faults: {r['faults']}; IK misses: {r['ik_fails']}"]


def follows_hand(cfg, out, sc):
    r = run_handover(cfg, out, sc, path=SyntheticHandPath(center=HAND_CENTER, lunge_every=0), seconds=20.0)
    return tracking_lines(r)


def lunges(cfg, out, sc):
    # Lunges like the test: 20 cm toward the robot in 0.5 s (peak ~1.2 m/s, faster than the arm may retreat).
    path = SyntheticHandPath(center=HAND_CENTER, lunge_every=5.0, lunge_start=5.0, lunge_depth=0.2,
                             lunge_duration=0.5)
    r = run_handover(cfg, out, sc, path=path, seconds=20.0)
    return tracking_lines(r)


def unsafe_controller(cfg, out, sc):
    tool = cfg.chain().fk(cfg.home)[:3, 3]
    still = SyntheticHandPath(center=tuple(tool + [0.0, 0.14, 0.0]), amplitude=(0.0, 0.0, 0.0), lunge_every=0)
    r = run_handover(cfg, out, sc, path=still, seconds=8.0, controller=RecklessController)
    return [f"closest any arm point got to the palm: {r['closest'] * 100:.1f} cm "
            f"(stop distance {cfg.safety.stop_distance * 100:.0f} cm)",
            f"ticks the shield refused a move: {r['stop_ticks']}"]


def tracking_lost(cfg, out, sc):
    lost = (7.0, 12.0)
    r = run_handover(cfg, out, sc, path=SyntheticHandPath(center=HAND_CENTER, lunge_every=0), seconds=18.0,
                     lost=lost)
    return [f"camera loses the hand from {lost[0]:.0f} s to {lost[1]:.0f} s",
            f"after the {cfg.safety.perception_timeout:.1f} s timeout the joint commands change by at most "
            f"{np.degrees(r['cmd_drift']):.2f} deg; the arm itself moves at most "
            f"{np.degrees(r['arm_drift']):.2f} deg",
            *tracking_lines(r)[:1]]


# ---------------------------------------------------------------- hardware-check scenarios


def hide_markers(arm: SimArm) -> None:
    """No person in these scenarios: make the hand ball and the target dot invisible."""
    for body in ("human_hand", "target"):
        arm.model.geom_rgba[arm.model.body_geomadr[arm.model.body(body).id], 3] = 0.0


def gripper(cfg, out, sc):
    arm = SimArm(cfg)
    if arm.fixed_claw:
        out.path.unlink(missing_ok=True)  # a recording of an earlier, moving claw would be stale
        return ["not recorded: the CAD claw has no joint (its mates are fixed), so nothing in it moves"]
    m, d = arm.model, arm.data
    mesh_ids = [m.mesh(n).id for n in PAD_MESHES]
    pads = [i for i in range(m.ngeom) if m.geom_dataid[i] in mesh_ids]
    hide_markers(arm)
    tool = arm.chain.fk(cfg.home)[:3, 3]
    # From above: at home the jaws are flat and open left and right, so this view shows the gap.
    rec = out.recorder(arm, Camera(lookat=tuple(tool - [0.05, 0.0, 0.0]), distance=0.3, azimuth=80, elevation=-75))
    gaps = []
    while arm.time < 10.0:
        frac = 0.5 + 0.5 * np.cos(2 * np.pi * arm.time / 5.0)  # open -> closed -> open every 5 s
        arm.command(cfg.home, gripper=frac)
        arm.advance(DT)
        gap = float(np.linalg.norm(d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]]))
        gaps.append(gap)
        if rec.due(arm.time):
            rec.capture([sc.title, f"command: {frac * 100:3.0f}% open    pad spacing: {gap * 1000:4.1f} mm"])
    rec.save()
    return [f"pad spacing ranged {min(gaps) * 1000:.1f} to {max(gaps) * 1000:.1f} mm"]


def _clears_table(chain, q: np.ndarray, clearance: float = 0.04) -> bool:
    return bool(chain.points(q)[:, 2].min() >= clearance)


def _segment(a: np.ndarray, b: np.ndarray, speed: float) -> np.ndarray:
    n = max(2, int(np.ceil(np.max(np.abs(b - a)) / speed / DT)) + 1)
    return np.linspace(a, b, n)


def _tour_pose(cfg: RobotConfig, i: int) -> np.ndarray:
    """A start pose from which joint i can sweep its whole range without the arm touching the table.

    Home if that works, otherwise the closest pose on a small grid (shoulder/elbow/wrist pitch)."""
    chain = cfg.chain()
    home = cfg.home

    def ok(pose):
        sweep = [pose.copy() for _ in range(200)]
        for q, v in zip(sweep, np.linspace(chain.lower[i], chain.upper[i], 200)):
            q[i] = v
        path = list(_segment(home, pose, np.radians(1.0)))
        return all(_clears_table(chain, q) for q in sweep + path)

    grid = [home] + sorted(
        (np.array([0.0, *np.radians(c), 0.0]) for c in itertools.product(range(-30, 91, 10), range(-150, 9, 10),
                                                                      range(-80, 81, 20))),
        key=lambda q: float(np.sum(np.abs(q - home))))
    for pose in grid:
        pose = pose.copy()
        pose[i] = home[i]
        if ok(pose):
            return pose
    raise RuntimeError(f"no table-clear pose found for {cfg.joint_names[i]}")


def joint_tour(cfg, out, sc):
    arm = SimArm(cfg)
    hide_markers(arm)
    chain = arm.chain
    speed = np.radians(TOUR_SPEED_DPS)
    rec = out.recorder(arm, Camera(lookat=(0.05, 0.0, 0.25), distance=1.0, azimuth=135, elevation=-12))
    plan = []  # (q_ref, label)
    q = cfg.home.copy()
    notes = []
    for i, name in enumerate(cfg.joint_names):
        pose = _tour_pose(cfg, i)
        if not np.allclose(pose, cfg.home):
            notes.append(f"{name}: swept from a raised pose so the arm clears the table")
        lo_deg, hi_deg = np.degrees([chain.lower[i], chain.upper[i]])
        label = f"{name}: range {lo_deg:.0f} to {hi_deg:.0f} deg"
        for a, b, lab in ((q, cfg.home, "back to home"), (cfg.home, pose, "moving to start pose")):
            if not np.allclose(a, b):
                plan += [(p, lab) for p in _segment(a, b, speed)]
        lo, hi = pose.copy(), pose.copy()
        lo[i], hi[i] = chain.lower[i], chain.upper[i]
        for a, b in ((pose, lo), (lo, hi), (hi, pose)):
            plan += [(p, label) for p in _segment(a, b, speed)]
        q = pose
    plan += [(p, "back to home") for p in _segment(q, cfg.home, speed)]

    worst = np.zeros(len(cfg.joint_names))
    for q_ref, label in plan:
        arm.command(q_ref)
        arm.advance(DT)
        lag = np.abs(arm.joint_positions() - q_ref)
        worst = np.maximum(worst, lag)
        if rec.due(arm.time):
            angles = "  ".join(f"{SHORT.get(n, n)} {np.degrees(v):4.0f}"
                               for n, v in zip(cfg.joint_names, arm.joint_positions()))
            rec.capture([sc.title, label, f"deg: {angles}"])
    rec.save()
    lag = ", ".join(f"{n} {np.degrees(w):.1f}" for n, w in zip(cfg.joint_names, worst))
    return [f"moving at {TOUR_SPEED_DPS:.0f} deg/s (half the speed cap); largest lag behind the command: {lag} deg",
            *notes]


def full_handover(cfg, out, sc):
    from robot_assistant.sim.handover_world import HandoverWorld, SimPerson
    from robot_assistant.skills.handover_task import HandoverTask

    arm = SimArm(cfg)
    m = arm.model
    m.geom_rgba[m.body_geomadr[m.body("target").id], 3] = 0.0
    task = HandoverTask(cfg, arm.chain)
    core = ControlCore(cfg, arm.chain, task, DT)
    world = HandoverWorld(arm, cfg, "screwdriver")
    person = SimPerson()
    rec = out.recorder(arm, Camera(lookat=(0.25, -0.1, 0.15), distance=1.0, azimuth=150, elevation=-18))
    core.request(RobotEvent.ENABLE)
    core.request(RobotEvent.START)
    phases, done_at = [], None
    while arm.time < 25.0 and (done_at is None or arm.time < done_at + 2.0):
        now = arm.time
        palm = person.step(now, DT, world, task.phase)
        o = core.update(now, arm.measure(now), HumanObservation(points=[palm], timestamp=now))
        if core.state == RobotState.ACTIVE and task.phase == "idle" and world.holder == "rack":
            task.request("screwdriver")
        arm.set_torque(o.torque)
        arm.command(o.q_command, gripper=o.gripper)
        arm.set_marker("human_hand", palm)
        world.step(person.holding, palm)
        arm.advance(DT)
        phases += [f"{now:.1f} s {e}" for e in task.events]
        task.events.clear()
        if done_at is None and task.phase == "idle" and world.holder == "hand":
            done_at = arm.time
        if rec.due(arm.time):
            words = {"to_rack": "going to the tool rack", "approach": "moving in", "grasp": "grasping",
                     "lift": "lifting it out", "offer": "offering it handle-first", "release": "letting go",
                     "retreat": "backing away", "home": "going home", "idle": "done" if done_at else "waiting"}
            rec.capture([sc.title, f"t = {arm.time:4.1f} s    {words.get(task.phase, task.phase)}",
                         f"tool: {world.holder}    person: {person.state}"],
                        [(palm, cfg.safety.stop_distance, STOP_ZONE_RGBA)])
    rec.save()
    return [f"handed over in {done_at:.1f} s" if done_at else "did NOT finish", *phases]


def three_controllers(cfg, out, sc):
    """The same eval scenario (the FIRST eval seed with lunges, not a hand-picked one) run by each controller
    side by side, in the realistic sim, with each one's running error against the hand's true position."""
    import cv2
    import mujoco

    from robot_assistant.sim.realism import CameraModel, RealisticSimArm
    from robot_assistant.sim.scenarios import EVAL_SEEDS, available_controllers, make_controller, make_scenario

    seed = next(s for s in EVAL_SEEDS if make_scenario(s).path.lunge_every > 0)
    scenario = make_scenario(seed)
    labels = {"follow": "1. reactive", "predictive": "2. predictive (Kalman)", "residual": "3. learned (PPO residual)"}
    names = available_controllers()
    panel_w, panel_h = (out.width // len(names) * 3 // 2, out.height) if not out.path.suffix == ".gif" else (320, 260)
    runs = []
    for name in names:
        arm = RealisticSimArm(cfg, Realism(), seed=seed)
        task = make_controller(name, cfg, arm.chain)
        core = ControlCore(cfg, arm.chain, task, DT)
        core.request(RobotEvent.ENABLE)
        core.request(RobotEvent.START)
        renderer = mujoco.Renderer(arm.model, panel_h, panel_w)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.25, 0.0, 0.2], 1.0, 135, -18
        opt = mujoco.MjvOption()
        opt.sitegroup[2] = 1
        runs.append({"name": name, "arm": arm, "core": core, "task": task, "camera": CameraModel(Realism(), seed=seed),
                     "renderer": renderer, "cam": cam, "opt": opt, "errors": [], "status": ""})
    frames, next_t = [], 0.0
    writer = None
    while runs[0]["arm"].time < scenario.seconds - 1e-9:
        for r in runs:
            arm, core = r["arm"], r["core"]
            now = arm.time
            o = core.update(now, arm.measure(now), r["camera"].observe(now, scenario.path.position))
            arm.set_torque(o.torque)
            arm.command(o.q_command)
            palm = scenario.path.position(now)
            arm.set_marker("human_hand", palm)
            if o.proposal is not None:
                arm.set_marker("target", o.proposal.target_position)
            arm.advance(DT)
            if now > 3.0:
                ideal, _ = offer_pose(scenario.path.position(arm.time), r["task"].standoff)
                r["errors"].append(float(np.linalg.norm(arm.chain.fk(arm.joint_positions())[:3, 3] - ideal)))
            r["status"] = shield_status(o.shield.reasons) if o.shield is not None else ""
        t = runs[0]["arm"].time
        if t + 1e-9 >= next_t:
            next_t += 1.0 / out.fps
            panels = []
            for r in runs:
                mujoco.mj_forward(r["arm"].model, r["arm"].data)
                r["renderer"].update_scene(r["arm"].data, r["cam"], r["opt"])
                scene = r["renderer"].scene
                palm = scenario.path.position(r["arm"].time)
                if scene.ngeom < scene.maxgeom:
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([cfg.safety.stop_distance, 0, 0]), palm, np.eye(3).flatten(),
                                        np.asarray(STOP_ZONE_RGBA, dtype=np.float32))
                    scene.ngeom += 1
                img = r["renderer"].render().copy()
                err = np.mean(r["errors"]) * 100 if r["errors"] else float("nan")
                k = panel_w / 480
                for i, text in enumerate((labels[r["name"]], f"mean error so far: {err:4.1f} cm", r["status"])):
                    org = (int(8 * k), int(22 * k * (i + 1)))
                    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(img)
            frame = np.hstack(panels)
            cv2.putText(frame, f"{sc.title}   t = {t:4.1f} s   (eval scenario {seed}, realistic sim)",
                        (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            if out.path.suffix == ".gif":
                frames.append(frame)
            else:
                if writer is None:
                    out.path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out.path), cv2.VideoWriter_fourcc(*"avc1"), out.fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame[:, :, ::-1])
    if writer is not None:
        writer.release()
    else:
        from PIL import Image

        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(out.path, save_all=True, append_images=imgs[1:], duration=round(1000 / out.fps), loop=0)
    for r in runs:
        r["renderer"].close()
    return [f"eval scenario {seed} (first eval seed with lunges)"] + \
        [f"{labels[r['name']]}: mean error {np.mean(r['errors']) * 100:.2f} cm vs the true hand" for r in runs]


SCENARIOS = [
    Scenario("follows", "01_follows_hand.mp4", "1. Arm follows a moving hand",
             "The baseline handover controller holds the gripper 12 cm in front of a slowly moving palm, "
             "pointing at it, so a person could take the tool.", follows_hand),
    Scenario("lunges", "02_backs_off_lunging_hand.mp4", "2. Hand lunges at the arm: shield backs off",
             "Every 5 s the hand lunges 20 cm toward the robot in half a second. Inside the red 8 cm stop zone "
             "the shield refuses any move that would bring the arm closer to the hand. The hand moves faster "
             "(about 1.2 m/s) than the arm is allowed to retreat (0.25 m/s), so the hand can still reach the "
             "gripper: the shield guarantees the ARM never moves toward the person inside the zone, it doesn't "
             "dodge. Getting out of the way faster is the controller's job.", lunges),
    Scenario("unsafe", "03_shield_stops_unsafe_controller.mp4", "3. Unsafe controller vs. the safety shield",
             "A deliberately bad controller (a stand-in for a badly trained AI policy) drives the gripper straight "
             "at a still hand. The shield stops it at the edge of the stop zone.", unsafe_controller),
    Scenario("lost", "04_holds_still_when_tracking_lost.mp4", "4. Camera loses the hand: arm holds still",
             "The camera loses the hand for 5 s (the ball turns grey). After a 0.5 s timeout the arm holds "
             "still instead of guessing, then resumes when the hand is seen again.", tracking_lost),
    Scenario("gripper", "05_gripper.mp4", "5. Gripper: one servo drives both fingers through gears",
             "Close-up of the CAD gripper opening and closing, with the measured pad spacing.", gripper),
    Scenario("handover", "07_full_handover.mp4", "7. Full handover: rack -> person -> home",
             "The whole task: pick the screwdriver from the rack, offer it handle-first, hold still while the "
             "person reaches in, let go only once they pull on it (joint loads change while their hand is at the "
             "handle), back away, go home. The person is scripted; the tool is visual-only.", full_handover),
    Scenario("controllers", "08_three_controllers.mp4", "8. Same scenario, three controllers",
             "One held-out eval scenario with a lunging hand (the first such eval seed, not hand-picked), run by "
             "the reactive controller, the predictive one (Kalman filter) and the learned residual policy (PPO), "
             "side by side in the realistic sim, each with its running error against the hand's true position. "
             "Full comparison over all 100 eval scenarios: scripts/evaluate.py.", three_controllers),
    Scenario("tour", "06_joint_tour.mp4", "6. Joint tour: every servo through its full range",
             "Each joint moves through its full range one at a time, at half the speed cap. Compare this against the "
             "built arm to catch differences from the CAD (ranges, directions, cable limits).", joint_tour),
]


def write_index(out_dir: Path, done: dict[str, list[str]], ext: str) -> Path:
    """INDEX.md for every video recorded so far (results.json keeps earlier runs' numbers)."""
    store = out_dir / "results.json"
    try:
        results = json.loads(store.read_text())
    except (OSError, ValueError):
        results = {}
    now = f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
    for key, lines in done.items():
        results[f"{key}{ext}"] = {"recorded": now, "lines": lines}
    store.write_text(json.dumps(results, indent=1))
    path = out_dir / "INDEX.md"
    rows = []
    for sc in SCENARIOS:
        for e in (".mp4", ".gif"):
            r = results.get(f"{sc.key}{e}")
            if r:
                measured = "".join(f"\n  - {line}" for line in r["lines"])
                rows.append(f"### {Path(sc.filename).with_suffix(e).name}\n{sc.shows}\n\n"
                            f"Measured (recorded {r['recorded']}):{measured}\n")
    path.write_text(
        "# Simulation videos\n\n"
        "Recorded by `scripts/record_sims.py`. Everything is MuJoCo "
        "simulation of our CAD arm. Servo strength is assumed until we measure the real servos.\n\n"
        "**What you're looking at:** tan ball = the person's hand (grey when the camera has lost it), "
        "green dot = where the controller wants the gripper, red dot = the gripper's tool point, red bubble = the 8 cm stop zone around the hand, "
        "blue cube = a loose test object.\n\n" + "\n".join(rows))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="scenarios to record (default: all); see --list")
    ap.add_argument("--list", action="store_true", help="list the scenarios and exit")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "videos")
    ap.add_argument("--gif", action="store_true", help="small GIFs (480x270, 12 fps) instead of .mp4")
    args = ap.parse_args()

    if args.list:
        for sc in SCENARIOS:
            print(f"{sc.key:8s} {sc.filename:42s} {sc.shows}")
        return
    unknown = set(args.names) - {sc.key for sc in SCENARIOS}
    if unknown:
        ap.error(f"unknown scenario(s) {sorted(unknown)}; choose from {[sc.key for sc in SCENARIOS]}")
    chosen = [sc for sc in SCENARIOS if not args.names or sc.key in args.names]

    cfg = load_config()
    ext = ".gif" if args.gif else ".mp4"
    fps, w, h = (12, 480, 270) if args.gif else (30, 960, 540)
    done = {}
    for sc in chosen:
        path = args.out / Path(sc.filename).with_suffix(ext).name
        print(f"recording {path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path} ...")
        done[sc.key] = sc.run(cfg, Output(path, fps, w, h), sc)
        for line in done[sc.key]:
            print(f"    {line}")
    print(f"\nwrote {write_index(args.out, done, ext)}")


if __name__ == "__main__":
    main()
