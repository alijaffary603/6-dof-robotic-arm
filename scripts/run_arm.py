"""Run the arm: ControlCore + an arm (sim / fake board / real) + a hand (synthetic / camera).

    .venv/bin/python scripts/run_arm.py                          # simulated arm, simulated hand
    .venv/bin/python scripts/run_arm.py --arm fake               # real-hardware code path vs a simulated board
    .venv/bin/python scripts/run_arm.py --arm real --hand camera # the real arm following your hand
    .venv/bin/mjpython scripts/run_arm.py --viewer               # simulated arm in the 3D viewer
    .venv/bin/python scripts/run_arm.py --task keyboard --hand none   # drive the arm yourself (see below)
    .venv/bin/mjpython scripts/run_arm.py --task handover --viewer   # full handover with a simulated person
    .venv/bin/python scripts/run_arm.py --task reach --goal 0.25,0.05,0.20  # RL step 1: the learned reach policy

Keys (when run in a terminal): e enable · s start · h hold · r resume · x stop · d then y disable
(torque off: the arm drops) · a acknowledge a fault · q quit. Without a terminal (or with --auto) it enables
and starts by itself.

--task follow (default) offers the empty gripper to the hand. --task handover runs the whole thing
(robot_assistant/skills/handover_task.py): t requests the tool; the arm picks it from the rack, offers
it handle-first, lets go when the person pulls on it, and goes home. In the sim a scripted person
reaches for it and takes it.

--task keyboard drives the arm from the keyboard (robot_assistant/skills/teleop.py). It starts in joint
mode, one key pair per joint: q/a yaw, w/s shoulder, e/d elbow, r/f wrist pitch, t/g wrist roll. m switches
to tool mode (w/s a/d r/f move the tool in straight lines), z/x open/close the gripper, space stops, Esc
quits (q turns the base). The state keys become CAPITALS there (E S H R X D A), since the letters move the arm. With
--hand none the shield sees no person and limits the arm to its blind crawl (5 cm/s): the safe way to
make the real arm's first moves.

--task reach (RL step 1, robot_assistant/learning/reach.py) brings the tool point to --goal (x,y,z in m; it must be
inside the work box the policy was trained on) with the learned policy (data/models/reach_ppo.zip; train it with
scripts/train_rl.py --task reach) or the IK baseline (--reach-controller ik). It defaults to --hand none: nobody in
view, so the shield keeps the arm at its blind crawl (5 cm/s). At the end it prints how far the tool ended from the
goal by the arm's OWN joint readings. On the real arm, also measure the true position from outside: joint readings
can't show calibration error.

Every tick (50 Hz): read the arm -> ControlCore (faults, state, task, motion limiter, safety shield)
-> command the arm. On exit it prints loop timing: this runs on macOS, which is soft real-time, so
it reports how late ticks were instead of pretending they never are.

Real arm checklist: firmware flashed, servos calibrated (scripts/calibrate_servos.py), serial.port
set or --port given, battery through the fuse, e-stop within reach, arm resting in a safe pose, nothing in its way.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from collections import deque
from contextlib import ExitStack

import numpy as np

from robot_assistant import _core
from robot_assistant.config import BusServoConfig, GripperServoConfig, load_config
from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.safety import HumanObservation
from robot_assistant.sim.hand_paths import SyntheticHandPath
from robot_assistant.skills import ScriptedHandover
from robot_assistant.skills.teleop import DRIVE_KEYS

DT = 0.02
STATE_KEYS = {"e": RobotEvent.ENABLE, "s": RobotEvent.START, "h": RobotEvent.HOLD, "r": RobotEvent.RESUME,
        "x": RobotEvent.STOP, "d": RobotEvent.DISABLE, "a": RobotEvent.ACKNOWLEDGE}
DISABLE_CONFIRM_S = 3.0
ESC = "\x1b"  # quits keyboard mode, where q turns the base


class DisableConfirm:
    """Disable cuts servo torque and, with no brakes, the arm DROPS. The controller refuses it mid-motion (active) but
    accepts it while the arm holds still under torque (ready, e.g. after X; holding). So it takes two keys: d (D in
    keyboard mode), then y within 3 s. One key was too easy to hit by accident: with Caps Lock on, keyboard teleop's
    d (move right) arrives as D. Pressing D again only asks again, so Caps Lock plus a run of d presses never disables.
    (To stop moving, X stops and holds. In an emergency, the hardware e-stop.)"""

    def __init__(self, timeout: float = DISABLE_CONFIRM_S):
        self.timeout = timeout
        self._asked: float | None = None

    def check(self, key: str | None, event, now: float):
        """The event to send for this key press (or None), and a message to show (or None)."""
        if key is None:
            return event, None
        asked, self._asked = self._asked, None
        if event == RobotEvent.DISABLE:
            self._asked = now
            return None, f"disable cuts torque and the arm DROPS: press y within {self.timeout:.0f} s to confirm"
        if asked is not None:
            if key in ("y", "Y") and now - asked <= self.timeout:
                return RobotEvent.DISABLE, "disable confirmed: torque off"
            return event, "disable cancelled"
        return event, None


class Keyboard:
    """Single key presses from the terminal without Enter, or nothing when not interactive.
    POSIX: cbreak mode + the raw file descriptor. Windows: msvcrt."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stdin.isatty()
        self._saved = None
        self._queue: deque[str] = deque()

    def __enter__(self):
        if self.enabled and sys.platform != "win32":
            import termios
            import tty

            self._saved = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        if self._saved is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._saved)

    def key(self) -> str | None:
        """Next key press, or None. On POSIX this reads the raw file descriptor into our own queue:
        sys.stdin.read(1) would pull every waiting key into Python's buffer, where select() can't see
        them, so keys lagged one press behind. Case matters: capitals are state keys in keyboard mode."""
        if not self.enabled:
            return None
        if sys.platform == "win32":
            import msvcrt

            return msvcrt.getwch() if msvcrt.kbhit() else None
        import select

        if not self._queue and select.select([sys.stdin], [], [], 0)[0]:
            self._queue.extend(os.read(sys.stdin.fileno(), 64).decode(errors="ignore"))
        return self._queue.popleft() if self._queue else None


def pretend_calibrated(cfg):
    """For --arm fake with an uncalibrated robot.yaml: a made-up calibration, so the path can run."""
    g = cfg.gripper_servo
    if cfg.servos and all(s.calibrated for s in cfg.servos.values()) and (g is None or g.calibrated):
        return cfg
    servos = {n: BusServoConfig(id=s.id, zero_raw=2048, direction=1) for n, s in cfg.servos.items()}
    print("note: robot.yaml isn't calibrated yet; the fake board uses a made-up calibration")
    gripper = None if g is None else GripperServoConfig(g.id, open_raw=1500, closed_raw=2600)
    return dataclasses.replace(cfg, servos=servos, gripper_servo=gripper)


def serial_port(args, cfg, board=None) -> str | None:
    """The fake board's own port; else --port; else serial.port in robot.yaml. robot.yaml may hold another
    machine's port (a Windows COMx), so on a different laptop pass --port rather than editing it."""
    if board is not None:
        return board.port
    return args.port or cfg.serial.port


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["sim", "fake", "real"], default="sim")
    ap.add_argument("--port", help="the real board's serial port (default: serial.port in robot.yaml); "
                                   "macOS: ls /dev/cu.* with the board plugged in")
    ap.add_argument("--task", choices=["follow", "handover", "keyboard", "reach"], default="follow",
                    help="follow: offer the empty gripper to the hand. handover: pick the tool and hand it "
                         "over. keyboard: drive the arm yourself. reach: bring the tool to --goal (RL step 1)")
    ap.add_argument("--hand", choices=["synthetic", "camera", "none"], default=None,
                    help="none: no person in view (the shield then limits the arm to its blind crawl). "
                         "Default: none for --task reach, synthetic otherwise")
    ap.add_argument("--goal", default="0.25,0.05,0.20", help="reach: x,y,z of the goal in m (robot frame)")
    ap.add_argument("--reach-controller", choices=["learned", "ik"], default="learned",
                    help="reach: the learned policy (data/models/reach_ppo.zip) or the IK baseline")
    ap.add_argument("--camera", default="main", help="camera name in robot.yaml (calibrated)")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until q)")
    ap.add_argument("--auto", action="store_true", help="enable and start automatically")
    ap.add_argument("--viewer", action="store_true", help="3D viewer (sim only; macOS: run with mjpython)")
    ap.add_argument("--lunges", action="store_true", help="synthetic hand lunges at the arm now and then")
    ap.add_argument("--log", help="record every control tick to this .jsonl (replay: scripts/replay.py)")
    ap.add_argument("--vision", action="store_true",
                    help="handover: objects not in the rack are found with the camera (objects.catalog in "
                         "robot.yaml; needs a located camera and pip install -e '.[vision]')")
    ap.add_argument("--voice", action="store_true",
                    help="push-to-talk: press v, then say e.g. 'hand me the screwdriver', 'stop', 'resume', "
                         "'cancel' (needs pip install -e '.[voice]')")
    ap.add_argument("--runtime", choices=["python", "cpp"], default="python",
                    help="cpp: the whole 100 Hz loop runs in a C++ thread (fake/real arm, follow task); Python "
                         "only feeds it the hand and keys")
    args = ap.parse_args()
    args.hand = args.hand or ("none" if args.task == "reach" else "synthetic")

    cfg = load_config()
    if args.runtime == "cpp":
        return run_cpp(args, cfg)
    with ExitStack() as stack:
        # ---- arm and clock
        board = None
        if args.arm == "sim":
            from robot_assistant.hardware import SimArm

            arm = SimArm(cfg)
            clock = _core.BoardLink.now
        else:
            from robot_assistant.hardware.esp32_arm import Esp32Arm, fake_board_for

            if args.arm == "fake":
                cfg = pretend_calibrated(cfg)
                board = fake_board_for(cfg)
            arm = stack.enter_context(Esp32Arm(cfg, port=serial_port(args, cfg, board)))
            clock = Esp32Arm.now
            print(f"board: firmware {arm.info['firmware']}, servo IDs {arm.info['ids']}")

        # ---- task (decided first: the full handover in sim brings its own simulated person)
        teleop = handover = world = person = reach = None
        if args.task == "reach":
            reach = make_reach(args, cfg, arm.chain)
            task = reach
        elif args.task == "keyboard":
            from robot_assistant.skills.teleop import KeyboardTeleop

            task = teleop = KeyboardTeleop(arm.chain, cfg.safety, cfg.joint_names, mode="joint")
        elif args.task == "handover":
            from robot_assistant.skills.handover_task import HandoverTask

            locator = None
            if args.vision:
                from robot_assistant.perception.camera import CameraStream
                from robot_assistant.perception.object_locator import VisionLocator

                cam_cfg = cfg.cameras[args.camera]
                vision_cam = stack.enter_context(CameraStream(cam_cfg.source, cam_cfg.width, cam_cfg.height))
                locator = VisionLocator(cfg, frame_source=lambda: vision_cam.latest()[0], camera=args.camera)
                print("vision: objects not in the rack will be looked for with the camera "
                      f"({', '.join(e.name for e in cfg.objects.catalog)})")
            task = handover = HandoverTask(cfg, arm.chain, locator=locator)
            tool_name = next(iter(cfg.tools))
            if args.arm == "sim" and args.hand == "synthetic":
                from robot_assistant.sim.handover_world import HandoverWorld, SimPerson

                world, person = HandoverWorld(arm, cfg, tool_name), SimPerson()
        else:
            task = ScriptedHandover(arm.chain, perception_timeout=cfg.safety.perception_timeout)

        # ---- hand
        t0 = clock()
        if args.hand == "camera":
            from robot_assistant.perception.live import LiveHand

            live = stack.enter_context(LiveHand(args.camera, clock=clock))
            hand_at = lambda now: live.observation()  # noqa: E731
        elif args.hand == "none":
            hand_at = lambda now: None  # noqa: E731
        elif person is not None:
            def hand_at(now):
                palm = person.step(now - t0, DT, world, handover.phase)
                return HumanObservation(points=[palm], timestamp=now)
        else:
            path = SyntheticHandPath(center=(0.44, 0.0, 0.25), lunge_every=6.0 if args.lunges else 0)
            hand_at = lambda now: HumanObservation(points=[path.position(now - t0)], timestamp=now)  # noqa: E731

        log = None
        if args.log:
            from robot_assistant.control.log import SessionLog

            log = stack.enter_context(SessionLog(args.log, cfg, note=" ".join(sys.argv[1:])))
        core = ControlCore(cfg, arm.chain, task, DT, log=log)
        keyboard = stack.enter_context(Keyboard(teleop is not None or not args.auto))
        if teleop is not None and not keyboard.enabled:
            sys.exit("--task keyboard needs an interactive terminal")
        auto = args.auto or not keyboard.enabled
        if auto or args.arm == "sim":
            # In sim, enable right away: torque off makes the simulated arm fall, just like the real one,
            # which only confuses a quick test. The real arm stays limp until you press enable.
            core.request(RobotEvent.ENABLE)
        if teleop is not None:
            print("keys: E enable · S start · H hold · R resume · X stop · D then y disable · A acknowledge · "
                  "Esc quit\n      joints: q/a yaw · w/s shoulder · e/d elbow · r/f wrist pitch · t/g wrist roll"
                  "\n      m tool mode (w/s a/d r/f move the tool) · hold z open / x close gripper · space stop")
        else:
            print("keys: e enable · s start · h hold · r resume · x stop · d then y disable · a acknowledge · "
                  "q quit" + (f" · t hand me the {tool_name}" if handover is not None else "")
                  if keyboard.enabled else "auto: enable, then start")

        voice = None
        if args.voice:
            from robot_assistant.voice.control import VoiceControl

            print("loading the speech model...")
            names = list(cfg.tools or {}) + [e.name for e in cfg.objects.catalog]
            voice = VoiceControl(names, spellings={e.name: list(e.spellings) for e in cfg.objects.catalog})
            print("voice: press v, then speak")

        viewer = None
        if args.viewer:
            if args.arm != "sim":
                sys.exit("--viewer is for --arm sim")
            import mujoco.viewer

            viewer = stack.enter_context(mujoco.viewer.launch_passive(arm.model, arm.data))
            viewer.cam.lookat[:], viewer.cam.distance, viewer.cam.azimuth = [0.22, 0, 0.2], 1.3, 135

        # ---- loop
        confirm = DisableConfirm()
        compute_ms, late_ms, started = [], [], False
        meas = None
        next_tick, last_status = clock(), 0.0
        while True:
            now = clock()
            late_ms.append(max(0.0, (now - next_tick) * 1000))
            if args.seconds is not None and now - t0 >= args.seconds:
                break
            key = keyboard.key()
            if key == ESC or (teleop is None and key in ("q", "Q")):  # q turns the base in keyboard mode
                break
            event = None
            if key is not None and teleop is not None:
                if not teleop.handle_key(key) and key.isupper():
                    event = STATE_KEYS.get(key.lower())  # capitals: the letters drive the arm
                    if key.lower() in DRIVE_KEYS and event in (None, RobotEvent.DISABLE):
                        print(f"\n[{now - t0:6.2f} s] {key} is a capital: is Caps Lock on? (the moves are lowercase)")
            elif key is not None:
                if voice is not None and key == "v":
                    print(f"\n[{now - t0:6.2f} s] listening..." if voice.listen() else "\nalready listening")
                if handover is not None and key == "t":
                    handover.request(tool_name)
                    print(f"\n[{now - t0:6.2f} s] hand me the {tool_name}: {handover.last_message}")
                event = STATE_KEYS.get(key.lower())
            event, note = confirm.check(key, event, now)
            if note:
                print(f"\n[{now - t0:6.2f} s] {note}")
            if event is not None:
                if event == RobotEvent.ACKNOWLEDGE:
                    arm.clear_faults()
                core.request(event)
            if voice is not None:
                from robot_assistant.voice.control import apply

                for text, command, took in voice.poll():
                    result = "not understood: ignored" if command is None else apply(command, core.request, handover)
                    print(f"\n[{now - t0:6.2f} s] heard {text!r} ({took * 1000:.0f} ms) -> {result}")
            if auto and not started and core.state == RobotState.READY:
                core.request(RobotEvent.START)
                started = True
            if auto and handover is not None and core.state == RobotState.ACTIVE and handover.phase == "idle" \
                    and (world is None or world.holder == "rack"):
                handover.request(tool_name)

            meas = arm.measure(now)
            human = hand_at(now)
            tic = time.perf_counter()
            out = core.update(now, meas, human)
            compute_ms.append((time.perf_counter() - tic) * 1000)
            arm.set_torque(out.torque)
            arm.command(out.q_command, gripper=out.gripper)
            for e in out.events:
                print(f"\n[{now - t0:6.2f} s] {e}")
            if handover is not None:
                for e in handover.events:
                    print(f"\n[{now - t0:6.2f} s] handover: {e}")
                handover.events.clear()
            if world is not None:
                world.step(person.holding, human.points[0] if human is not None else None)

            if args.arm == "sim":
                if human is not None:
                    arm.set_marker("human_hand", human.points[0])
                if out.proposal is not None:
                    arm.set_marker("target", out.proposal.target_position)
                arm.advance(DT)
                if viewer is not None:
                    if not viewer.is_running():
                        break
                    viewer.sync()
                next_tick += DT
                time.sleep(max(0.0, next_tick - clock()))
            else:
                arm.advance(DT)  # waits for the next tick itself, reading telemetry meanwhile
                next_tick += DT

            if now - last_status > 0.25:
                last_status = now
                reasons = ",".join(r for r in (out.shield.reasons if out.shield else []) if r != "joint_limit")
                faults = _core.fault.describe(core.sm.faults) or "-"
                extra = (f"reach: {np.linalg.norm(arm.chain.fk(meas.position)[:3, 3] - reach.goal) * 100:5.1f} cm "
                         f"to the goal ({args.reach_controller})" if reach is not None else
                         teleop.describe() if teleop is not None else
                         f"handover: {handover.phase}" if handover is not None else
                         f"hand: {'seen' if human is not None else 'none'}")
                print(f"\r{str(core.state):9s} faults: {faults:16s} shield: {reasons or '-':24s} {extra:48s}",
                      end="", flush=True)

    c, late = np.array(compute_ms), np.array(late_ms)
    if len(c):
        print(f"\n\n{len(c)} ticks. Control compute: mean {c.mean():.2f} ms, p99 {np.percentile(c, 99):.2f} ms, "
              f"max {c.max():.2f} ms (budget {DT * 1000:.0f} ms).")
        print(f"Tick start lateness: p99 {np.percentile(late, 99):.2f} ms, max {late.max():.2f} ms, "
              f"{int(np.sum(late > DT * 1000 / 2))} ticks more than half a period late (soft real-time).")
    print(f"final state: {core.state}")
    if reach is not None and meas is not None:
        tool = arm.chain.fk(meas.position)[:3, 3]
        print(f"reach ({args.reach_controller}): goal {np.round(reach.goal, 3).tolist()} m; the tool ended "
              f"{np.linalg.norm(tool - reach.goal) * 100:.2f} cm away by the arm's own joint readings"
              + ("" if args.arm == "sim" else " (on the real arm, measure the true position from outside too)"))


def make_reach(args, cfg, chain):
    """The reach task: learned policy or IK baseline, for a goal inside the work box the policy was trained on."""
    from robot_assistant.config import PROJECT_ROOT
    from robot_assistant.learning.reach import MAX_RADIUS, WORK_BOX, IKReach, LearnedReach

    goal = np.array([float(v) for v in args.goal.split(",")])
    if goal.shape != (3,) or not all(lo <= g <= hi for g, (lo, hi) in zip(goal, WORK_BOX)) \
            or np.hypot(goal[0], goal[1]) > MAX_RADIUS:
        sys.exit(f"--goal {args.goal}: must be x,y,z inside the work box {WORK_BOX} m, within {MAX_RADIUS} m "
                 "of the base axis (where the policy was trained)")
    if args.reach_controller == "ik":
        return IKReach(chain, goal)
    path = PROJECT_ROOT / "data" / "models" / "reach_ppo.zip"
    if not path.exists():
        sys.exit(f"no trained reach policy at {path}: run scripts/train_rl.py --task reach (or --reach-controller ik)")
    from robot_assistant.learning.residual import load_policy

    return LearnedReach(chain, cfg.safety.perception_timeout, goal=goal, policy=load_policy(str(path)))


def run_cpp(args, cfg) -> None:
    """The control loop in C++ (rac::Runtime, 100 Hz). Python feeds the hand at ~30 Hz and reads status."""
    from robot_assistant.hardware.esp32_arm import Esp32Arm, cpp_runtime_for, fake_board_for

    if args.arm == "sim" or args.task != "follow" or args.log:
        sys.exit("--runtime cpp runs --arm fake/real with --task follow (no --log yet)")
    board = None
    if args.arm == "fake":
        cfg = pretend_calibrated(cfg)
        board = fake_board_for(cfg)
    port = serial_port(args, cfg, board)
    if not port:
        sys.exit("set serial.port in config/robot.yaml or pass --port")
    rt, hw = cpp_runtime_for(cfg, port)
    print(f"board: firmware {hw.info()['firmware']}, servo IDs {hw.info()['ids']}; loop: C++ thread at 100 Hz")
    with ExitStack() as stack:
        if args.hand == "camera":
            from robot_assistant.perception.live import LiveHand

            live = stack.enter_context(LiveHand(args.camera, clock=Esp32Arm.now))
        path = SyntheticHandPath(center=(0.44, 0.0, 0.25), lunge_every=6.0 if args.lunges else 0)
        keyboard = stack.enter_context(Keyboard(not args.auto))
        auto = args.auto or not keyboard.enabled
        rt.start()
        stack.callback(rt.stop)
        if auto:
            rt.request(RobotEvent.ENABLE)
        t0, started, last = Esp32Arm.now(), False, None
        confirm = DisableConfirm()
        while True:
            now = Esp32Arm.now()
            if args.seconds is not None and now - t0 >= args.seconds:
                break
            key = keyboard.key()
            if key in ("q", "Q"):
                break
            event, note = confirm.check(key, STATE_KEYS.get(key.lower()) if key is not None else None, now)
            if note:
                print(f"\n[{now - t0:6.2f} s] {note}")
            if event is not None:
                rt.request(event)
            if args.hand == "camera":
                obs = live.observation()
            elif args.hand == "synthetic":
                obs = HumanObservation(points=[path.position(now - t0)], timestamp=now)
            else:
                obs = None
            if obs is None:
                rt.clear_human()
            else:
                rt.set_human(np.asarray(obs.points, dtype=float), obs.timestamp)
            snap = rt.snapshot()
            if auto and not started and snap.state == RobotState.READY:
                rt.request(RobotEvent.START)
                started = True
            if snap.state != last:
                print(f"\n[{now - t0:6.2f} s] {snap.state}" + (f" ({_core.fault.describe(snap.faults)})" if snap.faults else ""))
                last = snap.state
            time.sleep(1 / 30)
    s = rt.stats()
    print(f"\n{s.ticks} ticks in the C++ loop. Compute: p50 {s.compute_p50:.3f} ms, p99 {s.compute_p99:.3f} ms, "
          f"max {s.compute_max:.3f} ms (budget 10 ms).")
    print(f"Tick start lateness: p50 {s.lateness_p50:.2f} ms, p99 {s.lateness_p99:.2f} ms, max {s.lateness_max:.2f} ms; "
          f"{s.late_ticks} ticks more than half a period late, {s.overruns} overruns (soft real-time).")
    print(f"final state: {rt.snapshot().state}")


if __name__ == "__main__":
    main()
