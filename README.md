# Robot Assistant

A vision-guided 6-DOF robot arm that hands tools to people: *"hand me the screwdriver."*
It tracks your hand with an iPhone camera, offers the tool handle-first, and keeps a
hand-written safety shield between every motion command and the motors.

![Our CAD arm in MuJoCo following a hand and backing off when it lunges](docs/media/handover.gif)

*Simulation of our arm (from the team's SolidWorks model): the gripper offers itself level toward the
hand (skin-colored sphere); when the hand lunges, the safety shield slows and backs the arm off.*

```
"Hand me the screwdriver"
        │
  Speech → LLM planner → behavior tree            (coming next)
        │
  Perception                         Motion
  · hand tracking (MediaPipe)  ✅     · inverse kinematics (our own DLS solver) ✅
  · 2-camera 3D triangulation  ✅     · scripted handover baseline ✅
  · tool detection             ⏳     · RL policy (MuJoCo + Gymnasium) ⏳
        │                            · SAFETY SHIELD (never learned) ✅
        └────────── SimArm (MuJoCo) ✅  |  RealArm (serial) ✅ untested on hardware
```

## Quick start (macOS)

```bash
cd ~/robot_assistant
source .venv/bin/activate          # Python 3.11 environment, already set up

pip install -e ".[dev]" --no-build-isolation   # (re)builds the C++ core into robot_assistant._core
python -m pytest                   # 62 tests (unit tests on a placeholder arm + real-arm CAD tests)

cmake --preset debug && cmake --build --preset debug && ctest --preset debug   # 21 C++ tests
cmake --preset asan  && cmake --build --preset asan  && ctest --preset asan    # same, under ASan + UBSan
cmake --preset release && cmake --build --preset release && ./build/release/cpp/rac_bench

python scripts/sim_demo.py --headless      # handover on our CAD arm in simulation, prints metrics
mjpython scripts/sim_demo.py               # same, in the 3D viewer (macOS needs mjpython)
python scripts/sim_demo.py --record data/videos/handover.mp4   # save a video (or .gif)
python scripts/record_sims.py              # record every important scenario to data/videos/ (see INDEX.md there)
python -m mujoco.viewer --mjcf=assets/arm/arm.xml   # the raw CAD model with a slider per servo

python scripts/import_arm_model.py --write # after re-exporting the CAD: update robot.yaml from it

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
| `cpp/` | **C++20 robotics core** (`rac`): FK, Jacobian, damped-least-squares IK with singularity reporting. Eigen, allocation-free, GoogleTest, sanitizers, benchmark. Exposed to Python as `robot_assistant._core` via pybind11. |
| `robot_assistant/kinematics/` | Thin Python wrappers over the C++ core (unchanged API). |
| `docs/` | [Audit](docs/audit.md), [architecture and staged migration plan](docs/architecture.md), [hardware notes](docs/hardware.md). |
| `robot_assistant/sim/` | `cad_model.py` loads the CAD arm, adds our tool point, markers and servo settings, and derives the kinematics from it. `mjcf.py` generates a simple model for configs without CAD (the unit-test arm). |
| `robot_assistant/hardware/` | `ArmInterface` with `SimArm` (MuJoCo) and `RealArm` (serial). Controllers can't tell them apart. |
| `robot_assistant/safety/shield.py` | Safety shield: joint limits, workspace, stop zone, distance-based closing-speed limit, blind-mode crawl. |
| `robot_assistant/skills/handover.py` | Scripted handover baseline + joint reference tracker with fault detection. |
| `robot_assistant/perception/` | Threaded camera (newest frame only), hand tracking + open/closed palm, One Euro smoothing, stereo triangulation. |
| `firmware/` | `st3215_bringup` (read-only ESP32 + ST3215 bus scan, compiles) and the legacy PCA9685 firmware (do not flash). See [firmware/README.md](firmware/README.md). |
| `scripts/` | Demos and tools. |
| `tests/` | Unit + end-to-end simulation tests. |

## Current results (simulation, our CAD arm)

From `python scripts/sim_demo.py --headless`:

| Scenario | Tracking error (mean) | Within 2 cm | Safety stops |
|---|---|---|---|
| Hand moving smoothly, 44 cm out | 0.5 cm | 100% | 0 |
| Hand lunging at the robot every 6 s | 1.9 cm | 73% | arm backs off during each lunge |

The controller takes about 0.08 ms per tick (budget 20 ms at 50 Hz), and hand tracking about 6 ms per
720p frame on an M4. Masses and servo stiffness in the sim are still estimates (see `docs/hardware.md`).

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

## Before running on the real arm

- [ ] Check the built arm matches the CAD (same parts, no modifications); weigh the parts.
- [ ] Give every servo its own bus ID (they all ship as ID 1).
- [ ] Calibrate each servo's zero and direction against the CAD's straight-up pose (Stage 5 tooling).
- [ ] Use a separate servo power supply, and keep a hand on the power switch for the first runs.
- [ ] Set `serial.port` (`ls /dev/tty.usb*`).

## Next steps

See the staged plan in [docs/architecture.md](docs/architecture.md). Stage 1 (C++ foundation and
kinematics) is done. Stage 2 is joint state, the robot state machine, fault monitors, and a
jerk-limited trajectory limiter in C++. Reinforcement learning comes after Stages 2–6.
