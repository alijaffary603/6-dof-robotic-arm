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

### Stage 2: robot states, fault monitors, motion limiter (C++) ✅ done
- `rac::StateMachine`: Disabled → Enabling → Ready ⇄ Active ⇄ Holding, plus Fault and EStop, with only the allowed
  transitions. Only Active moves the arm. Disable is refused while Active (no brake: the arm would drop). Faults
  latch until an operator acknowledges with the cause gone. The e-stop needs release + acknowledge + re-enable.
- `rac::FaultMonitor`: stale, NaN/inf, missing servo (single dropped replies tolerated), impossible jumps,
  out-of-range, tracking (blocked arm), temperature, current, under/over-voltage, servo status flags. Board-side
  holds (watchdog, soft stop) arrive as extra bits from the driver.
- `rac::MotionLimiter`: per-joint velocity/acceleration/jerk limits. Each tick takes the largest acceleration from
  which a simulated hardest-allowed stop still ends at or before the target, so it never overshoots. Simulating the
  stop with the same discrete steps makes the check exact for this loop. Two simpler designs failed their tests
  first: continuous-time braking formulas overshot by 0.11 rad and broke the jerk limit by 12–25%.
- `robot_assistant.control.ControlCore` (Python for now): faults → state → task proposal → limiter → shield verifies
  the final command. No I/O, no clock. It becomes `rac::ControlCore` once Stage 3 ports the shield.

| Acceptance criterion | Result |
|---|---|
| A test for every (state, event) pair and every fault kind | ✅ full transition table; each fault injected |
| Fault injection end to end (NaN, stale, blocked, low battery, e-stop, missing servo, silent board, watchdog) | ✅ sim (`test_control_core.py`) and the real-hardware path against the fake board (`test_esp32_arm.py`) |
| Randomized property test: limiter never exceeds v/a/j limits | ✅ 200 runs of random targets, checked on the commanded positions' finite differences |
| No overshoot; comes to rest without chatter | ✅ overshoot < 1e-3 rad; lands within 2·J·dt³ (0.001 rad, below one encoder step) |
| Control-loop code never allocates | ✅ `test_no_alloc.cpp` counts `operator new` over 100 ticks of faults, states, FK, Jacobian, IK and limiter: 0 |
| Earlier tests still pass | ✅ |
| *Not done:* adaptive IK damping from `min_singular_value` | moved to Stage 3 |

### Stage 3: safety shield in C++, and the whole control tick in C++ ✅ done (v2 values to tune on hardware)
- `rac::SafetyShield`: ported rule for rule from the Python shield (kept as the oracle). 3,000 random cases on each
  arm give identical commands within 1e-12 and the same reasons.
- v2 additions: a **held object** (the handle's middle and end are checked like arm points), **sweep checks**
  (poses between ticks are verified, on for the real arm), and **person spheres that grow with the observation's
  age** (`person_radius`, `person_speed`, off until tracking latency is measured).
- `rac::ControlCore`: faults → states → requests → limiter → shield in C++, split into begin()/finish() so the task
  can stay in Python. The tracking check compares each measurement with the reference from `tracking_delay` ago.
  The Python ControlCore is a wrapper with the same API.

| Acceptance criterion | Result |
|---|---|
| Old shield tests pass on C++ | ✅ all of them, unchanged, plus a 3,000-case parity test per arm |
| Swept-motion test with a deliberately big step | ✅ a swing that's clear at both ends but passes 6 cm from a person in the middle is refused |
| Held-object test | ✅ C++ and the full handover (the arm never moves the handle closer inside the stop zone) |
| No allocation in a whole control tick | ✅ begin() + finish() with sweep checks, held object and a person: 0 allocations |
| *Not done:* capsule (swept-volume) geometry instead of points | open; points plus link midpoints plus sweep checks for now |
| *Not done:* stale tracking during a handover → Holding instead of crawl | open (the handover task holds while nobody is seen, but not through the state machine) |
| *Not done:* adaptive IK damping from `min_singular_value` | open |

### Stage 4: realistic simulation + scenario harness ✅ done (parameters assumed until measured)
- `RealisticSimArm`: command and measurement latency, backlash, friction, damping, encoder quantization, noise.
  `CameraModel`: camera latency, dropped frames, noise. Every parameter labeled datasheet / assumed.
- Seeded scenarios with separate train and eval seed ranges and distributions (eval is harder).
  `scripts/evaluate.py` runs a controller on all 100 eval scenarios in about 12 s.
- Baseline (reactive follow, realistic sim): mean tracking error 4.9 cm, 0 faults over 100 scenarios.

| Acceptance criterion | Result |
|---|---|
| Same seed → bit-identical metrics | ✅ |
| Every physical parameter labeled | ✅ (test) |
| No false faults under noise and latency | ✅ all 100 eval scenarios. The first run found one, fixed by `tracking_delay`. |
| Calibration procedure for the servo model | ⏳ step-response tests once the arm runs |

### Stage 5: hardware path (ESP32 firmware + protocol + client) ✅ software done, ⏳ not yet run on hardware
- Protocol ([docs/protocol.md](protocol.md)): COBS, CRC-16, sequence numbers, version field. One implementation shared
  by the firmware and the laptop.
- The firmware's rules as portable C++ (`racp::BoardLogic`), unit-tested on the laptop. `firmware/arm_firmware` is a
  thin shell around it: sync-read 15 registers per servo every 10 ms, sync-write goals, telemetry at 50 Hz.
- Limits and calibration generated from robot.yaml (`scripts/gen_firmware_config.py`). The laptop refuses a board
  whose config hash differs.
- C++ `SerialPort` + `BoardLink`; Python `Esp32Arm`; `FakeBoard` (the same BoardLogic plus simulated servos behind a
  pseudo-terminal) so the whole real-hardware path runs on a laptop.
- Calibration: `scripts/calibrate_servos.py` (the servo's own offset calibration at the zero pose, plus direction
  tests, plus gripper open/closed).

| Acceptance criterion | Result |
|---|---|
| Parser fuzzed with corrupted, truncated, duplicated and overlong frames | ✅ plus 3,000 bursts of random noise: every real frame recovered, no false frames |
| Firmware compiles (pinned core and libraries) | ✅ 294,673 bytes, 0 warnings in our code (GCC `-Wall`). CI pending the `workflow` token scope. |
| Firmware rules tested | ✅ watchdog, clamping, duplicates, enable-without-jump, uncalibrated refusal, soft stop, missing servo, voltage, heat |
| Laptop ↔ board end to end | ✅ against the fake board, including under TSan |
| HIL: ping, read, closed-loop move, watchdog trip, e-stop on the real arm | ⏳ needs the hardware |
| Bus cycle time and USB latency measured | ⏳ needs the hardware (telemetry reports `loop_us_max`) |

### Stage 6: fixed-rate runtime + three baselines + evaluation (baselines 1 and 2 done)
**Baseline 2, predictive** (`skills/predictive.py`): a constant-velocity Kalman filter on the palm, aiming where the
hand is *now* rather than where the 80 ms-old camera frame saw it. Tuned on TRAIN seeds only, then run once on the
100 EVAL seeds (realistic sim), measured against the hand's true position:

| Eval metric (mean of 100) | Reactive (1) | Predictive (2) |
|---|---|---|
| Error vs the true hand | 4.99 cm | 5.08 cm |
| Time within 2 cm | 23% | **31%** |
| p95 error | 12.4 cm | 12.9 cm |
| Shield interventions | 30% | 32% |
| Faults | 0 | 0 |

On smooth hands (train seeds) it cuts the error by about 25% (2.18 → 1.61 cm). On the eval set's sudden lunges a
constant-velocity guess overshoots when the hand reverses, so the means come out even. That is a fair target for
baseline 3. The first defaults (a twitchier filter that aimed further ahead) were worse than reactive.


**Runtime** (`rac::Runtime`, `run_arm.py --runtime cpp`): the whole 100 Hz loop on a C++ thread (read → ControlCore →
write, absolute deadlines, no allocation), with `rac::Esp32Hardware` for the board and `rac::OfferTask` (baseline 1 in
C++), so no Python runs inside it. Python feeds the hand and keys. Measured on the fake board (M4, macOS):

| | p50 | p99 | max |
|---|---|---|---|
| Compute per tick (read + control + write) | 0.07 ms | 0.19–0.22 ms | 0.5–2.7 ms |
| Tick start lateness | 1.7–1.9 ms | 2.5 ms | 7–12 ms |

The lateness is macOS waking the thread late after a sleep. It's constant, so the period itself stays steady, and
about 1 tick in 1,000 is more than half a period late. A higher macOS QoS class made no measurable difference. If the
loop stops altogether, the board's watchdog holds the arm within 200 ms (tested). TSan runs on every push.

*Still open:* baseline 3 (learned/residual), which waits for Stage 8.

- Runtime thread at 100 Hz, with deadline/jitter statistics (mean, p95, p99, max) and ThreadSanitizer.
- Controllers behind one interface: (1) reactive IK tracking, (2) predictive tracking with hand
  prediction and trajectory smoothing, (3) RL, preferably **residual** (learned corrections on
  top of controller 2).
- Metrics: handover success, position and orientation error, time to offer pose, smoothness
  (jerk), shield interventions, minimum separation, robustness to noise and delay, recovery from
  sudden human motion.

**Acceptance:** TSan clean; jitter statistics reported (soft real-time); all baselines evaluated on
identical seeded evaluation scenarios that are disjoint from training.

### Stage 7: infrastructure ✅ done (Rerun skipped: matplotlib plots instead)
- ✅ **GitHub Actions** on every push: C++ Debug, ASan+UBSan and TSan (clang on Linux), Python tests with the exact
  locked versions (an unpinned MuJoCo 4.1 once flipped a controller comparison), a Windows build plus Python tests, and
  all firmware sketches compiled with the pinned ESP32 core.
- ✅ Session recording and bit-exact replay (`control/log.py`, `run_arm.py --log`, `scripts/replay.py`).
- ✅ `scripts/plot_log.py`: one image per session (joints commanded vs measured, state, distance to the person including
  a held tool, shield interventions, gripper).
- ✅ Simulation videos (`scripts/record_sims.py`).
- ✅ Windows: Win32 serial port so the real-arm tools run on the bench PC. The fake board is POSIX-only.

### Voice (task layer) ✅ done
`run_arm.py --voice`: push-to-talk, local Whisper (no audio leaves the laptop), and a fixed command list that rejects
anything else: "hand me the [tool]", stop/hold, resume, cancel. There is no "let go", because a misheard phrase must
never drop a tool. Voice issues the same commands as the keyboard, so states and the shield still apply. A spoken stop
is a convenience, not a safety function. On synthesized speech: about 0.27 s to transcribe, acted on about 0.4 s after
the speaker stops.

### Stage 8: reinforcement learning (started in simulation, at the team's request; the real arm is not involved)
**Baseline 3, residual PPO** (`learning/residual.py`, `learning/env.py`, `scripts/train_rl.py`): a small network
(2×64) adds at most 3 cm of correction to the predictive controller's offer point. Like any task it goes through
ControlCore, so a hostile network is still stopped by the shield (tested). Training uses TRAINING scenarios only, with
every assumed realism parameter randomized ×0.5–1.5 per episode, and PPO (Stable-Baselines3) on 8 parallel sims at
about 11,000 steps/s (220× real time). 5M steps (27.8 h of simulated handovers) take about 7.5 minutes.

**Current arm, gripper kept servo-box-up (`arm.pointing_roll`, 2026-12-17; same policy as the next table, not retrained):**

| 100 held-out eval scenarios, realistic sim | Reactive (1) | Predictive (2) | Learned residual (3) |
|---|---|---|---|
| Error vs the true hand | **6.03 cm** | 6.51 cm | 6.36 cm |
| Time within 2 cm | 19.0% | **25.8%** | 24.0% |
| p95 error | **14.2 cm** | 16.3 cm | 15.7 cm |
| Shield refusals near the hand (ticks) | 20.6 | **19.4** | 20.3 |
| Scenarios ending in a fault (safe hold) | 0 | 1 (elbow tracking, at speed) | 1 (same) |

Wrist roll barely changes where the gripper points, so the IK used to let it drift anywhere, and the gripper's servo
box could end up underneath. `arm.pointing_roll` now keeps it on top. The cost is small: on 300 other scenarios the mean
error rose by 0.17 / 0.14 / 0.10 cm (standard error 0.07), with no faults. On 644 smooth-hand scenarios it rose from
2.91 to 3.12 cm (reactive) and 2.52 to 2.70 cm (predictive), so prediction is still worth the same 13%. Both faults above are the elbow lagging its
command just past the 10° limit (11.1° and 10.0°) during a fast move, not the wrist.

**Same arm with the roll left free (new gripper and wrist, 2026-12-12 CAD; policy retrained on it, 5M steps):**

| 100 held-out eval scenarios, realistic sim | Reactive (1) | Predictive (2) | Learned residual (3) |
|---|---|---|---|
| Error vs the true hand | **6.04 cm** | 6.12 cm | 6.12 cm |
| Time within 2 cm | 19.8% | **27.3%** | 24.4% |
| p95 error | **14.7 cm** | 15.7 cm | 15.4 cm |
| Shield refusals near the hand (ticks) | 19.3 | 19.7 | **15.7** |
| Scenarios ending in a fault (safe hold) | 0 | 0 | 0 |

**Honest summary: on the new arm the learned residual gives no gain.** It ties the predictive controller on mean error,
is behind it on time within 2 cm, and only keeps its edge on refusals near the hand. On the old arm it was a small gain
(table below). Every controller lost about 1 cm with the new gripper, and that is the arm, not the code: the same code
on the old arm still gives the old numbers (reactive 4.99 cm), and the perfect sim shows the same +1 cm (4.08 -> 5.09
cm). With a hand that stands still both arms settle on the offer point equally well (0.4-0.6 cm), so reach isn't the
problem; following a moving hand is. The shield slows the new arm more often (e.g. 17% vs 10.5% of the time with the
hand still at 44 cm), likely because the shorter gripper puts the wrist and its servo closer to the hand. Which arm
point triggers it hasn't been pinned down. This eval set has now been used for three policies.

*Old arm (gripper 4.3 cm longer, until 2026-12-11):*

| 100 held-out eval scenarios, realistic sim | Reactive (1) | Predictive (2) | Learned residual (3) |
|---|---|---|---|
| Error vs the true hand | 4.99 cm | 5.08 cm | **4.92 cm** (first eval: 4.81) |
| Time within 2 cm | 23% | 31% | **33%** |
| p95 error | **12.4 cm** | 12.9 cm | 12.8 cm |
| Shield refusals near the hand (ticks) | 18.0 | 18.4 | **16.6** |
| Scenarios ending in a fault (safe hold) | 0 | 0 | 1 (elbow tracking, at speed) |

On the old arm: a small gain, not a breakthrough. Lunging hands dominate the error, and no controller can follow a
hand faster than the shield lets the arm move. The first run was *worse than doing nothing* (9.2 cm), for three classic
reasons, all fixed and tested:
1. Exploration noise of ±5 cm, larger than the errors being corrected. Fixed with `log_std_init` −2.
2. Outputs saturated at ±1, a constant 4 cm sideways push. Fixed with a 3 cm cap and an effort penalty.
3. The network saw slightly different inputs when deployed than in training. Fixed, with a tick-for-tick equality test.

A reward bug (a fault ended the episode early and so *saved* the remaining negative reward) was found while chasing
the one eval fault. It is fixed and tested, the policy was retrained, and the eval set was used a second time; both
results are reported above. Next: learning from demonstrations once the real arm runs, and the real arm only after
hardware validation.

#### RL step 1: goal-conditioned reaching (the training-to-hardware pipeline)
The team's RL plan, in order: (1) goal-conditioned reaching, (2) grasping, the first place RL beats scripted motion,
(3) pushing, (4) camera image to action. Step 1 is boring on purpose: it proves the pipeline end to end before
anything harder. IK already solves reaching, so the learned policy only has to come close to the IK baseline.

- **Task** (`learning/reach.py`): a policy moves the tool, `target = tool + 2 cm x action` (x, y, z), and one small IK
  step turns that into joint targets. It sees the goal error in the arm's own plane (coarse, and fine up to 2 cm),
  the tool, the joint reference and velocities, its last action, and whether a person is in view (that sets the
  shield's speed cap). Like every task it only proposes, and ControlCore (limiter, states, faults, shield) runs around
  it. The same class trains and deploys, with a tick-for-tick equality test.
- **Cases**: a start pose (home or random) and a goal in the work box (x 10-40 cm, |y| <= 30 cm, z 8-40 cm, radius
  <= 40 cm, every moving arm point >= 5 cm up). Training seeds 0-899,999; validation (picking a checkpoint while
  training) 900,000-900,199; the held-out seeds start at 2,000,000 and are refused by the training env.
- **Environment** (`learning/reach_env.py`): realistic sim, every assumed realism parameter randomized x0.5-1.5 per
  episode, and either nobody in view (the shield's 5 cm/s blind crawl, as on the real arm's first moves) or a person
  far away (full speed). 12 s episodes. Reward: minus the TRUE tool distance, +1 within 1 cm, a small jerk cost, -2
  per tick in Fault; episodes never end early, so faulting can't pay.
- **Shield vs a hostile policy** (tested): stepping the tool at full scale toward a point under the table stops the
  lowest arm point at 2.00 cm (`min_z`). The shield's `max_radius` rule had no direct test; it has one now (pushed at
  a 47.6 cm pose, the tool stops at 45.0 cm). The policy's own tool steps stall at ~44 cm, short of that limit.

**IK baseline, 200 held-out cases, realistic sim (nominal):**

| | Nobody in view (5 cm/s) | Person far away (full speed) |
|---|---|---|
| Success (true tool within 1 cm at the end) | 95.5% | 98.5% |
| Final error, median / p95 | 0.46 / 0.92 cm | 0.37 / 0.66 cm |
| Time to reach, median | 5.58 s | 1.36 s |
| Faults | 0 | 0 |

**Acceptance criteria for the learned policy, set before training:**
1. The 200 held-out cases are never trained on (test).
2. Nominal realistic sim, each person mode: success >= 90%, median final error <= 1.0 cm, 0 faults.
3. Median time to reach <= 1.5x the IK baseline's (none: <= 8.4 s; far: <= 2.0 s).
4. Physics randomized x0.5-1.5 per case: success >= 85%.
5. The same policy file drives the real-hardware code path (`run_arm.py --task reach`, fake board) to within 1 cm.

Not claimed until it is measured: transfer to the real arm. That needs the calibration finished and the tool's true
position measured from outside the robot (its own joint readings can't show calibration error).

**What happened (five training runs; every change decided on training or validation cases):**

| Run | Design | Finding | Change |
|---|---|---|---|
| 1 | Joint steps, world-frame error | Learned the yaw (end point vs goal correlation +0.99), not reach-out (0.00): 0% of training goals | Error in the arm's own plane; joint velocities |
| 2 | + arm-plane error, velocities | ~3.5 cm mean error by 1.3M steps, then training collapsed to ~10 cm | Learning rate decays to 0; KL early stop; keep the best validation checkpoint |
| 3 | + stabilized PPO | Best 12% validation success, 2.1 cm; collapsed again after 3M | Joint steps abandoned: **held-out (first use): 3.5% / 1.5% success, fails** |
| 4 | Tool steps + IK | Stable but stops pushing within ~2 cm (asks for 2% of the remaining error per tick) | Fine error input (1 cm = 0.5); exploration noise +-7 -> +-4 mm |
| 5 | + fine error, less noise | 90% on the 25 selection cases, 0.42 cm median | **held-out (second use), below** |

**Run 5 on the held-out cases (second use of that set):**

| 200 held-out cases | IK, nobody in view | Learned, nobody in view | IK, person far | Learned, person far |
|---|---|---|---|---|
| Success | 95.5% | **85.5%** | 98.5% | 96.0% |
| Final error, median / p95 | 0.46 / 0.92 cm | 0.50 / 21.5 cm | 0.37 / 0.66 cm | 0.43 / 0.75 cm |
| Time to reach, median | 5.58 s | 5.42 s | 1.36 s | **2.30 s** |
| Faults | 0 | 0 | 0 | 0 |
| Ticks the shield refused a move | 0.08 | 10.5 | 0.14 | 10.2 |
| Randomized physics: success | 95.5% | 85.5% | 99.5% | 96.5% |

Criteria: 1 pass; 2 **fails** with nobody in view (85.5% < 90%), passes with a person far away; 3 passes with nobody
in view, **fails** at full speed (2.30 s > 2.04 s); 4 passes (85.5% >= 85%, just); 5 **passes**: through
`run_arm.py --task reach` the policy file ends 0.38 cm from the goal on the sim and 0.23 cm on the fake board (the
real ESP32 driver and protocol against a simulated board). So the pipeline works, and the policy is as accurate as
IK when it arrives, but it doesn't meet every criterion.

Why it fails (100 validation cases): it moves the tool in nearly straight lines and leans on the shield (about 2,500
workspace refusals): where the straight path is blocked by the table or a joint limit it gets stuck (11% with nobody
in view, 6% at full speed), where IK, moving in joint space, goes around. On long moves at 5 cm/s it is also slower
than IK and runs out of time (12%). The 25 cases used to pick the checkpoint said 90%; 100 validation cases say 75%
with nobody in view: too few to choose by.

**Run 6: a cost for every tick the shield refuses a move (table, reach limit, joint limit, person; not its speed
caps), validation on 60 cases, and a FRESH held-out set** (seeds from 3,000,000; the first set, used twice, is retired
and refused by the training env too). Validation at 6M steps: 92.5% success, 0.38 cm median. Held-out, once:

| 200 fresh held-out cases | IK, nobody in view | Learned, nobody in view | IK, person far | Learned, person far |
|---|---|---|---|---|
| Success | 93.5% | **86.5%** | 99.0% | 90.0% |
| Final error, median / p95 | 0.46 / 1.42 cm | 0.40 / 51.7 cm | 0.37 / 0.70 cm | 0.39 / 54.2 cm |
| Time to reach, median | 6.26 s | 5.44 s | 1.44 s | **2.43 s** |
| Faults | 0 | 0 | 0 | 0 |
| Ticks the shield refused a move | 0.09 | 13.1 | 0.17 | 15.7 |
| Randomized physics: success | 93.5% | 86.5% | 99.0% | 90.0% |

Re-run on 2026-12-17 with the new home pose (wrist at -90, servo box on top; half the cases start from home), same
policy and cases: 93.5 / 86.0 / 99.0 / 90.0%, nominal and randomized, with one fault in the 200 randomized IK cases at
full speed. So one learned case changed, nothing else of note.

The same two criteria fail (success with nobody in view; time to reach at full speed); the others pass, and the
policy file still drives the fake board to 0.49 cm. The refusal cost did not reduce refusals. The failure tail: 43 of
47 failures end more than 10 cm away, most further than they started, and IK succeeds on 32 of those. 18 of the 43
start with the arm reaching back over itself (the tool's azimuth more than 90 deg from the yaw); none of the 353
successes do. Those starts are 4.2% of training cases, and the arm-plane frame, turned by the yaw, flips the error's
sign for them, so the policy drives away. The other 25 are the blocked-path and time-out cases above.

**Where step 1 stands:** the pipeline is proven in simulation (randomized physics, held-out cases, the same file
through the real-hardware code path), and the learned policy is as accurate as IK when it arrives (0.4 cm median),
but it fails about 1 case in 8 that IK gets right. Not yet run on the real arm.



## ROS 2: where it would and wouldn't help
- **Not now.** On macOS, ROS 2 support is Tier 3, which would push daily development into Docker or
  a Linux VM. At this scale its main benefits (rosbag, RViz, ros2_control) are covered by Rerun plus
  our own recording and the read/update/write interface.
- **Where it would help:** moving compute to a Linux single-board computer or several machines;
  reusing MoveIt or ros2_control drivers; integrating with other robots or teams.
- **Prepared for it:** message types and the `HardwareInterface` mirror ros2_control, so a ROS 2
  bridge would be an adapter, not a rewrite.
