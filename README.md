# Robot Assistant

A vision-guided robot arm (5 joints plus a gripper) that hands tools to people: *"hand me the screwdriver."*
The goal: it finds the tool with an iPhone camera, offers it handle-first, lets go when you pull on it, and
keeps a hand-written safety shield between every motion command and the motors.

**Status (December 2026):** the whole handover runs in simulation. On the real arm, the board, firmware and USB protocol
work and 3 of 5 joints are calibrated, but it has not moved under this software yet. The gripper has no servo yet.

![Our CAD arm in MuJoCo following a hand and backing off when it lunges](docs/media/handover.gif)

*Simulation of our arm (from the team's SolidWorks model): the gripper offers itself level toward the
hand (skin-colored sphere); when the hand lunges, the safety shield slows and backs the arm off.*

```
"Hand me the screwdriver"
        │
  Speech (local Whisper) → fixed command parser → allowed-object list   ✅ tested on synthesized speech
        │
  Perception                                      Motion
  · hand tracking (MediaPipe) ✅                  · inverse kinematics (our own DLS solver) ✅
  · palm in the robot frame from one camera ✅    · full handover task: rack → offer → release → home ✅ sim
  · find objects by name (OWLv2 + SAM 2)          · learned policies (PPO): hand following, reaching ✅ sim
    ✅ built, not yet tried on real photos        · SAFETY SHIELD (never learned) ✅
        │                                         · motion limiter, robot states, fault monitor (C++) ✅
        │
  ControlCore: faults → state → task → smooth (v/a/j limits) → shield verifies → command      ✅
        │
  SimArm (MuJoCo) ✅  |  Esp32Arm → USB → ESP32 firmware → ST3215 bus  ✅ calibration, ⏳ motion
```

## Quick start (macOS)

```bash
cd ~/robot_assistant
source .venv/bin/activate          # Python 3.11 environment, already set up

pip install -e ".[dev]" --no-build-isolation   # (re)builds the C++ core into robot_assistant._core
python -m pytest                   # 257 tests (unit, CAD-arm sim, real-hardware path vs a fake board, RL)

cmake --preset debug && cmake --build --preset debug && ctest --preset debug   # 104 C++ tests
cmake --preset asan  && cmake --build --preset asan  && ctest --preset asan    # same, under ASan + UBSan
cmake --preset release && cmake --build --preset release && ./build/release/cpp/rac_bench

python scripts/sim_demo.py --headless      # handover on our CAD arm in simulation, prints metrics
mjpython scripts/sim_demo.py               # same, in the 3D viewer (macOS needs mjpython)
python scripts/sim_demo.py --record data/videos/handover.mp4   # save a video (or .gif)
python scripts/record_sims.py              # record every important scenario to data/videos/ (see INDEX.md there)
python -m mujoco.viewer --mjcf=assets/arm/arm.xml   # the raw CAD model with a slider per servo

python scripts/import_arm_model.py --write # after re-exporting the CAD: update robot.yaml from it

python scripts/run_arm.py                  # control core + sim arm + simulated hand (keys: e s h r x a q, d then y)
python scripts/run_arm.py --task handover --auto        # the whole handover: rack -> person -> home (sim)
python scripts/run_arm.py --task keyboard --hand none   # drive the arm yourself (q/a w/s e/d r/f t/g joints, z/x claw, m tool mode)
python scripts/run_arm.py --arm fake       # the real-hardware code path against a simulated board
python scripts/train_rl.py                 # train the hand-following policy: PPO on 8 parallel sims (pip install -e ".[rl]")
python scripts/evaluate.py                 # reactive vs predictive vs learned on 100 held-out eval scenarios
python scripts/train_rl.py --task reach    # train the reaching policy (RL step 1)
python scripts/run_arm.py --task reach --goal 0.25,0.05,0.20   # run it (--reach-controller ik for the IK baseline)
python scripts/find_tools.py --image tools.jpg   # find tools by name in a photo (pip install -e ".[vision]")
python scripts/run_arm.py --task handover --voice   # press v and say "hand me the screwdriver" (pip install -e ".[voice]")
python scripts/run_arm.py --auto --seconds 10 --log data/logs/run.jsonl && python scripts/replay.py data/logs/run.jsonl
python scripts/plot_log.py data/logs/run.jsonl   # one image of a session: joints, state, distance, shield, gripper
python scripts/run_arm.py --arm fake --runtime cpp   # the whole 100 Hz loop in a C++ thread
python scripts/run_arm.py --arm real --port /dev/cu.usbserial-XXXX --task keyboard --hand none   # the real arm's first moves

python scripts/list_cameras.py             # find your iPhone's camera index
python scripts/hand_tracking_demo.py       # live hand tracking (q to quit)
python scripts/hand_tracking_demo.py --record data/hand_paths/session1.jsonl
```

Fresh setup on another machine: `python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"`
(exact tested versions are in `requirements-lock.txt`). The MediaPipe hand model downloads
itself to `models/` on first use.

**iPhone cameras:** one iPhone works as a normal webcam through Continuity Camera
(same Apple ID, Wi-Fi and Bluetooth on, phone nearby). For a second iPhone, use a
streaming app and pass its URL: `--camera http://<phone-ip>:<port>/video`.
**Camera permission:** allow your terminal / VS Code under System Settings › Privacy & Security › Camera.

## Project layout

| Path | What it does |
|---|---|
| `config/robot.yaml` | **Single source of truth** for arm geometry, limits, safety settings. Joint geometry is generated from the CAD model; tests fail if they drift apart. |
| `assets/arm/` | The arm's MuJoCo model exported from our SolidWorks assembly (meshes + inertias). Read-only input. |
| `cpp/` | **C++20 robotics core** (`rac`): FK, Jacobian, DLS IK, safety shield, robot state machine, fault monitor, jerk-limited motion limiter, and the whole control tick, all allocation-free (proven by a test). Plus the only I/O code: serial port, board link, fake board. GoogleTest, ASan/UBSan/TSan, benchmark. Exposed to Python as `robot_assistant._core` via pybind11. |
| `protocol/` | **Laptop ↔ board protocol and the firmware's rules**, compiled into both the ESP32 firmware and the laptop. See [docs/protocol.md](docs/protocol.md). |
| `robot_assistant/control/` | `ControlCore` (the C++ control tick plus the Python task between its two halves), session logs and bit-exact replay. |
| `robot_assistant/kinematics/` | Thin Python wrappers over the C++ core (unchanged API). |
| `docs/` | [Audit](docs/audit.md), [architecture and staged plan](docs/architecture.md), [hardware](docs/hardware.md), [protocol](docs/protocol.md), [perception](docs/perception.md). |
| `robot_assistant/sim/` | The CAD arm in MuJoCo (`cad_model.py`), realistic servos and camera (`realism.py`), seeded train/eval scenarios (`scenarios.py`), and the simulated tool and person for handovers (`handover_world.py`). |
| `robot_assistant/hardware/` | `ArmInterface` with `SimArm` (MuJoCo) and `Esp32Arm` (the real arm via the ESP32), plus the firmware settings generated from robot.yaml. Controllers can't tell them apart. (`RealArm` is the legacy PWM driver.) |
| `robot_assistant/safety/shield.py` | Safety shield: joint limits, workspace, stop zone, distance-based closing-speed limit, blind-mode crawl. |
| `robot_assistant/skills/` | `handover_task.py`: the full handover (rack → offer → grab detection → release → home). `handover.py`: follow-the-hand baseline. `predictive.py`: the same with a Kalman filter on the hand. `teleop.py`: keyboard driving. |
| `robot_assistant/learning/` | The two PPO policies and their Gymnasium environments: `residual.py` + `env.py` (small corrections to hand following), `reach.py` + `reach_env.py` (reaching a goal point). |
| `robot_assistant/voice/` | Push-to-talk, local Whisper, and the fixed command parser. |
| `robot_assistant/perception/` | Threaded camera, hand tracking + open/closed palm, palm position in the robot frame from one calibrated camera, One Euro smoothing, stereo triangulation. `objects.py` + `object_locator.py`: find an object by name, place it on the tray, and plan the grasp. |
| `firmware/` | `arm_firmware` (the arm), the [bench-tested General Driver setup sketch](firmware/general_driver_setup/README.md), `st3215_set_id`, `st3215_bringup`; legacy PCA9685 firmware (do not flash). See [firmware/README.md](firmware/README.md). |
| `scripts/` | Demos and tools. |
| `tests/` | Unit + end-to-end simulation tests. |

## Current results (simulation, our CAD arm)

| What | Result |
|---|---|
| Follow a smoothly moving hand (perfect sim) | 0.5 cm mean error, within 2 cm 100% of the time |
| 100 seeded eval scenarios, realistic sim (latency, backlash, friction, noise, camera lag and drops) | 6.0 cm mean error, 0 faults with the reactive controller (4.9 cm with the old, 4.3 cm longer gripper) |
| Full handover: rack → person → home | 12.0 s, no faults; lets go only when the person pulls on the handle |
| Three controllers on 100 held-out scenarios (reactive / predictive / learned PPO residual) | mean error **6.03** / 6.51 / 6.36 cm; time within 2 cm 19 / **26** / 24%; scenarios ending in a safe hold 0 / 1 / 1 (new gripper, servo box kept on top: the learned residual's earlier small gain is gone, see [Stage 8](docs/architecture.md)) |
| RL training (8 parallel sims, randomized physics) | 5M steps in ~7.5 min (220× real time) |
| Control tick, all in C++ (`--runtime cpp`, 100 Hz) | compute p50 0.07 ms, p99 0.2 ms; ticks start ~1.8 ms late (macOS) |
| Reaching a goal point, 200 fresh held-out cases (our IK / learned PPO policy) | success, nobody in view: **93.5** / 86%; person far away: **99** / 90%. Both are ~0.4 cm off when they arrive |
| Voice ("hand me the screwdriver", synthesized speech) | recognized and acted on; anything off-list rejected |

Masses, servo stiffness and every realism parameter are still estimates (labeled in `sim/realism.py`). None of
these results are from the real arm. The simulated grasp is simplified: the tool attaches to the gripper when the
gripper closes in the right place, with no contact physics, and the claw can't move in the current CAD model.

Neither learned policy beats the hand-written controller for its task yet. [Stage 8](docs/architecture.md) has the
failure analysis.

## Design decisions worth knowing

1. **The safety shield limits closing speed, not all speed.** The first version slowed
   *all* motion near a person, which made handover impossible: the gripper is always near
   the person, so it could never keep up with a moving hand. Collaborative-robot standards
   use speed *toward* the person (speed and separation monitoring), so the shield limits
   each arm point's closing speed by its distance, and lets sideways and retreating motion
   run at normal speed.
2. **The shield verifies the exact command it sends.** Joints move points along arcs, so a
   shortened step can end closer to someone than the full step would. Every rule shrinks
   the step along one joint-space line, then the final command is re-checked.
3. **Commands follow a reference trajectory, not the measured joints.** Servos sag a little
   under gravity. Small safety-limited steps taken from the sagging measurement made the arm
   droop away even while it was told to approach (a test caught this). The reference tracker
   also flags a fault if the arm falls more than 10° behind, for example when it's blocked.
4. **RL will never bypass the shield.** `tests/test_handover_sim.py` includes a deliberately
   reckless controller (a stand-in for a badly trained policy) and checks that the shield stops it.
5. **The firmware's rules are plain C++ tested on the laptop.** The ESP32 sketch only moves bytes; the watchdog,
   limit clamping, duplicate-command rejection and "enable never jumps" rule live in `protocol/src/rac_board.cpp`.
   The same code powers the fake board, so a dry run without hardware exercises the real rules.
6. **The soft stop holds; it does not cut torque.** A test caught the first version mapping the soft-stop button to
   the e-stop state, which switches torque off. The ST3215 has no brake, so that would have dropped the arm. Only the
   hardware e-stop cuts power, and the soft stop is now a fault that holds position.
7. **It lets go only when the person is actually holding the tool.** The palm must be at the handle *and* the
   arm's joint loads must show a pull while the arm is still. A hand near the handle alone isn't enough, since that
   would drop the tool on someone who wasn't holding it. While the person reaches in, the arm holds still instead
   of keeping its distance (otherwise they could never reach it), and the shield checks the held tool's handle,
   not just the gripper.
8. **Soft real-time, measured.** The laptop isn't a real-time OS. The runner reports compute p99 and how late each tick
   started. If the laptop stalls anyway, the board's watchdog holds the arm within 200 ms.

## Bring-up on the real arm
For the actual Waveshare General Driver for Robots, see the [bench setup guide](firmware/general_driver_setup/README.md)
and [measured bring-up record](docs/hardware-bringup-log.md). For the full arm, the staged plan in
[firmware/README.md](firmware/README.md#first-hardware-contact) continues: power through a fuse → servo IDs →
flash `arm_firmware` → `scripts/calibrate_servos.py` → re-flash → `--check` after a power cycle → `run_arm.py --arm real`
(enable and hold first, motion later). Camera setup: [docs/perception.md](docs/perception.md).

- [x] Servo IDs 1-5 set, board and firmware talking to the laptop (Windows), yaw/shoulder/elbow calibrated.
- [ ] Calibrate the two wrist joints, then re-flash (`run_arm.py --arm real` refuses until all five are done).
- [ ] Get USB working on the Mac (the board powers up but doesn't show up as a serial port yet).
- [ ] Check the built arm matches the CAD; weigh the parts.
- [ ] 3S LiPo through a fuse; e-stop in the servo supply; arm resting in a safe pose.
- [ ] Rehearse first with `run_arm.py --arm fake`, which runs the same software against a simulated board.

## Next steps
1. **First motion on the real arm:** finish the calibration, then hold still, keyboard, and hand following.
2. **Gripper:** a servo, a claw that moves in the CAD, and its measured opening.
3. **Camera on real objects:** check and tune `find_tools.py` on photos of our own tools.
4. **The full handover on the real arm.**
5. **More learning, after that:** grasping, pushing, then acting from camera images.

The software stages, with acceptance criteria and measured results, are in [docs/architecture.md](docs/architecture.md).
