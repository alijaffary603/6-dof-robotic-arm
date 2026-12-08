# Architecture and migration plan

## Target architecture

```
 Python  ── perception · RL training · evaluation · data collection · task planning · Rerun
   │        (robot_assistant/*)
   │ pybind11: robot_assistant._core
   ▼
 C++ core library  (cpp/, namespace rac)  — no I/O, no threads, allocation-free hot path
   kinematics + IK ✅ · trajectory limiter · safety shield · joint state & fault monitors
   · robot state machine · classical controllers
   ControlCore::update(time, measurements, human observation, goal) -> command
   │
 C++ runtime  — the only part with threads and I/O
   fixed-rate loop thread · deadline/jitter stats · HardwareInterface { read(), write() }
     ├─ SimHardware   (MuJoCo, stepped in lockstep from Python)
     └─ Esp32Hardware (binary serial protocol client)
   │ USB serial (CP210x on the Waveshare board)
   ▼
 ESP32 firmware  — ST3215 bus driver · limits · watchdog · e-stop input · telemetry
   │ half-duplex TTL bus, 1 Mbps
   ▼
 ST3215 servos  — each runs its own position loop
```

### The key design rule: the control step is a pure function
`ControlCore::update()` takes timestamped inputs and returns a command. It owns its internal
state but does no I/O and reads no clock. Therefore:
- **Simulation and RL** call it in lockstep with MuJoCo from Python: deterministic, reproducible,
  and faster than real time.
- **Hardware**: the runtime thread calls the *same* function at a fixed rate.
- **Replay**: feeding recorded inputs through it reproduces recorded outputs, which makes a regression test.

That's how "no duplicate control logic" and "reproducible scenarios across controllers" both
hold. The interface is shaped like ros2_control's read → update → write cycle, so a ROS 2
bridge can be a thin adapter later (see below).

### Real-time classification (be precise about this)
| Layer | Classification | Why |
|---|---|---|
| Laptop runtime (macOS) | **Soft real-time.** We measure and report deadline misses; we don't guarantee none. | macOS has no hard real-time scheduling guarantees. Python GC pauses are avoided by running the loop in C++, but the OS can still preempt it. |
| ESP32 firmware | **Firm real-time** (bounded loop under FreeRTOS, to be measured) | dedicated microcontroller, no OS jitter from other apps |
| Servo position loop | **Hard real-time** (inside the servo's own controller) | not our code |

The architecture makes laptop deadline misses *safe*, not impossible. If commands stop arriving,
the firmware watchdog holds position.

## Measured so far (Stage 1, Apple M4, macOS, release build)
| Call | mean | p95 | p99 | max |
|---|---|---|---|---|
| FK (C++) | 0.07 µs | 0.08 µs | 0.08 µs | 0.83 µs |
| Jacobian (C++) | 0.06 µs | 0.08 µs | 0.08 µs | 0.21 µs |
| IK tracking step, axis mode (C++) | 12.1 µs | 18.8 µs | 19.4 µs | 100.8 µs |
| IK cold solve, full pose, 20 restarts (C++) | 63.0 µs | 266.5 µs | 433.5 µs | 891.5 µs |
| FK called from Python (pybind11) | 0.6 µs | n/a | 0.7 µs | 0.9 µs |
| IK tracking called from Python | 4.3 µs | n/a | 5.7 µs | 36.6 µs |
| *old numpy* IK tracking | *223.8 µs* | n/a | *277.4 µs* | *357.2 µs* |

The max values reflect OS scheduling noise, which is exactly why the runtime will report
percentiles and worst case rather than averages. Reproduce with `./build/release/cpp/rac_bench`.

**Honest note on "move to C++ for performance":** the old Python controller already used only
0.39 ms of its 20 ms budget. Speed was never the bottleneck. C++ earns its place through
deterministic timing in the loop thread (no GIL, no GC), one implementation shared by sim, RL
and hardware, allocation-free code paths, and sanitizer-checked memory safety.

## Staged migration plan

Each stage keeps every earlier test passing and ends with measurable acceptance criteria.

### Stage 1: C++ foundation + kinematics ✅ done
- CMake + Ninja + GoogleTest + Eigen 3.4.0 (pinned by SHA-256) + pybind11 + scikit-build-core.
- Ported FK, Jacobian and damped-least-squares IK. Fixed-capacity Eigen types mean no heap
  allocation. IK now reports its distance to a singularity.
- Python `ArmChain` / `solve_ik` delegate to C++ with an unchanged API. The numpy version is kept
  only as a test oracle (`tests/oracle/`).

| Acceptance criterion | Result |
|---|---|
| C++ unit tests pass in Debug and under ASan + UBSan | ✅ 21/21, both builds |
| All 42 original Python tests pass on the C++ backend, unmodified | ✅ |
| FK, Jacobian and points match numpy within 1e-12 over 10,000 random poses | ✅ |
| IK (no restarts) matches numpy: same success and same q within 1e-6 | ✅ 900/900 |
| IK with restarts at least as reliable as numpy | ✅ 100% on the test sets |
| Simulation metrics unchanged | ✅ identical, down to the tick counts |
| Benchmarks recorded | ✅ table above |

### Stage 1b: the real arm from CAD ✅ done
The team's SolidWorks model (`assets/arm/arm.xml`, 5 joints + geared gripper) replaces the
placeholder geometry. The CAD file stays unedited; `sim/cad_model.py` adds our tool point, markers
and servo settings at load time and derives the kinematics, which `scripts/import_arm_model.py`
writes into a generated block of `robot.yaml`. The 6-joint placeholder lives on as a unit-test
fixture (`tests/fixtures/placeholder_arm.yaml`), because those tests check logic, not this arm.

| Acceptance criterion | Result |
|---|---|
| robot.yaml geometry equals what the CAD model says (test fails on drift) | ✅ a 1 mm edit fails 2 tests |
| C++ FK matches MuJoCo on the CAD meshes | ✅ within 2.4 µm over 2,000 random poses |
| Gripper gear train works in sim (open 55 mm, closed) | ✅ |
| Holds home against gravity with the assumed servo torque | ✅ 0.4° sag |
| Handover, shield and reckless-policy tests pass on the real arm | ✅ |
| All earlier tests still pass | ✅ 62 Python, 21 C++ |

### Stage 2: joint state, state machine, fault monitors, trajectory limiter (C++)
- `JointMeasurement {q, qd, effort, temperature, stamp, valid}` kept separate from
  `JointCommand {q_ref, qd_ref}`. `ReferenceTracker` moves here.
- Explicit `RobotState`: Disabled → Enabling → Ready ⇄ Active → Holding → Fault / EStop, with
  allowed transitions only and a recovery procedure (operator acknowledge + re-enable).
- `FaultMonitor` checks: tracking error; stale measurement; command timeout; non-finite or
  implausible readings (jump detection); servo-reported over-temperature, over-current and under-voltage.
- Online, time-synchronized per-joint velocity / acceleration / jerk limiter. Ruckig (MIT) is the
  industry reference; ours stays simple and fully tested, with Ruckig as an optional benchmark.
- IK singularity handling: adaptive damping driven by `min_singular_value`.

**Acceptance:** a unit test for every state transition and every fault; fault-injection tests
(NaN, jump, stale, missing servo, delayed command); randomized property tests showing the limiter
never exceeds its velocity/acceleration/jerk limits; a test proving `update()` never allocates
(malloc-counting hook); all handover simulation tests still pass.

### Stage 3: safety shield v2 (C++)
- Geometry: capsules for links, gripper and **held object** (from config). The person is a set of
  spheres (palm, fingertips, wrist) whose radius grows with tracking uncertainty.
- **Swept-motion check:** bound the motion between ticks (capsule sweep, conservative).
- **Latency-aware separation:** protective distance =
  v_human · (T_perception + T_reaction + T_stop) + v_robot · T_reaction + S_stop + C_uncertainty.
  Every term comes from config, and each value is marked measured or assumed.
- Stale or low-confidence tracking during interaction → controlled stop (Holding), not crawl.
- Python `SafetyShield` becomes a wrapper. Every existing shield test must pass against C++.

**Acceptance:** old and new shield tests pass on C++; a swept-collision test with a deliberately
late tick; a held-object test; a latency test (person approaching at the maximum assumed speed is
never closer than the stop distance once latency is accounted for); a "stale during handover →
Holding" test. No compliance claims.

### Stage 4: realistic simulation + scenario harness
- Servo model: command latency, velocity and torque limits, deadband/backlash, Coulomb + viscous
  friction, 0.088° encoder quantization, measurement noise.
- Bus/USB latency and jitter, dropped packets. Camera latency, dropped frames and noise. Payload variation.
- Every parameter in config carries `source: measured | datasheet | assumed`.
- A seeded scenario runner, with separate **training** and **evaluation** hand trajectories.

**Acceptance:** same seed → bit-identical metrics on repeat runs; every physical parameter
labeled; a documented calibration procedure (servo step-response test once hardware arrives).

### Stage 5: hardware path (ESP32 firmware + protocol + C++ client)
- Binary protocol: COBS framing, CRC-16, sequence numbers, timestamps and a version field,
  documented in `docs/protocol.md`.
- Firmware: ST3215 sync-write/sync-read; limits generated from `robot.yaml` (one source of truth);
  watchdog → hold; e-stop input; telemetry (temperature, current, voltage, bus errors).
- C++ `Esp32Hardware` client. Hardware-in-the-loop test suite.

**Acceptance:** protocol parser fuzz-tested on the host (corrupted, truncated and duplicated
frames); firmware compiles in CI; HIL tests for ping, read, closed-loop move, watchdog trip and
e-stop; bus cycle time and USB latency measured and recorded.

### Stage 6: fixed-rate runtime + three baselines + evaluation
- Runtime thread at 100 Hz, with deadline/jitter statistics (mean, p95, p99, max) and ThreadSanitizer.
- Controllers behind one interface: (1) reactive IK tracking, (2) predictive tracking with hand
  prediction and trajectory smoothing, (3) RL, preferably **residual** (learned corrections on
  top of controller 2).
- Metrics: handover success, position and orientation error, time to offer pose, smoothness
  (jerk), shield interventions, minimum separation, robustness to noise and delay, recovery from
  sudden human motion.

**Acceptance:** TSan clean; jitter statistics reported (soft real-time); all baselines evaluated on
identical seeded evaluation scenarios that are disjoint from training.

### Stage 7: infrastructure (parts can start as soon as the repo is on GitHub)
GitHub Actions (C++ build + tests + sanitizers, Python tests, firmware compile), structured
logging, session recording and replay, Rerun visualization.

### Stage 8: reinforcement learning, only after Stages 2–6.

## ROS 2: where it would and wouldn't help
- **Not now.** On macOS, ROS 2 support is Tier 3, which would push daily development into Docker or
  a Linux VM. At this scale its main benefits (rosbag, RViz, ros2_control) are covered by Rerun plus
  our own recording and the read/update/write interface.
- **Where it would help:** moving compute to a Linux single-board computer or several machines;
  reusing MoveIt or ros2_control drivers; integrating with other robots or teams.
- **Prepared for it:** message types and the `HardwareInterface` mirror ros2_control, so a ROS 2
  bridge would be an adapter, not a rewrite.
