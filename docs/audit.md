# Codebase audit (2026-11-26)

State of the repository **before** the C++ migration: a Python prototype with 42 passing
tests that works in simulation. This audit looks for what would fail on real hardware or
next to a real person. It does not ask whether the demo runs.

## 1. Findings by area

### A. Hardware path: built for the wrong hardware (replace)
- `RealArm`, `hardware/protocol.py` and `firmware/arm_controller/` assume **PWM hobby servos on
  a PCA9685** with no position feedback. The planned hardware is **Feetech ST3215 serial bus
  servos** on a **Waveshare Servo Driver with ESP32**. Those servos report real position, speed,
  load, voltage, current and temperature. The whole path must be replaced, not ported. See
  [hardware.md](hardware.md).
- The ASCII protocol has no framing, checksum, sequence numbers or timestamps, so a corrupted
  digit is still a valid command.
- The firmware watchdog freezes the servos but never *reports* that it did. It has no e-stop
  input, and its limits are a hand-copied second source of truth.

### B. Control architecture: no control runtime exists
- **There is no control loop component.** Every script and test writes its own `while` loop.
  Timing is whatever the caller does. `RealArm.advance()` is `time.sleep(dt)`, which drifts by
  the compute time. Nothing measures deadlines or jitter.
- **No robot state machine** (disabled / ready / holding / fault / e-stopped) and no fault-recovery path.
- **Commanded vs. measured state** is handled by `ReferenceTracker`, but it lives inside one
  skill. Every controller has to re-implement it, and the test's `RecklessController` already did.
- **No velocity, acceleration or jerk limits.** The shield caps per-tick displacement only, so
  velocity can change in a step every tick. On real servos that means jerky motion and current spikes.
- **Joint measurements carry no timestamps.** Only `HumanObservation` has one. Stale joint data
  can't be detected, and nothing times out a missing command on the laptop side.
- **IK:** singularities were neither detected nor handled. It now reports `min_singular_value`
  but doesn't act on it yet. For unreachable targets, the best-effort IK answer is commanded anyway.

### C. Safety shield: correct for what it checks, but not sufficient for hardware
1. **Only the discrete endpoint is checked**, not the swept motion between ticks. At 0.25 m/s and
   50 Hz a step is ≤ 5 mm, so the gap is small in practice. But it isn't checked, and nothing bounds
   it if a tick runs late (larger dt).
2. **The arm is 13 zero-radius points** (joints + link midpoints). Link thickness, the gripper
   fingers and the **held object** are missing. A 20 cm screwdriver is the closest thing to the person.
3. **The person is one point** (palm center), with no hand extent, no forearm and no uncertainty.
4. **No latency or stopping distance.** Camera-to-detection latency (≈50–150 ms, to be measured)
   means the person is already closer than observed. Actuator lag and braking distance aren't
   modeled. The 8 cm stop distance is a guess, not a derived number.
5. **Stale tracking makes the arm crawl** at 5 cm/s. For a human-interaction task the right
   default is to **stop and hold**.
6. **It acts as a passive protective stop:** it never retreats on its own. This is by design and
   documented: retreating is the controller's job.
7. **It runs in the same Python process as everything else.** An exception or a GC pause stops the
   safety checks. The only independent layer is the firmware's clamps.
8. **There is no physical emergency stop.**

No compliance with collaborative-robot standards (ISO 10218, ISO/TS 15066) is claimed, and none
should be without proper validation.

### D. Simulation fidelity
- The servos are ideal MuJoCo position actuators. The sim has no servo latency, deadband, backlash,
  friction model, velocity limit, 0.088° encoder quantization, measurement noise or bus timing.
- Hand positions are perfect: no camera latency, dropped frames or noise. The payload is constant
  and the hand paths are synthetic.
- Physical parameters are assumptions but aren't labeled as such.
- The sim is deterministic, but there's no seeded scenario runner and no train/eval split.

### E. Engineering infrastructure
No git repository, CI, formatting/lint config, structured logging, session recording/replay,
hardware-in-the-loop path or protocol document. The firmware had never been compiled.

### F. Worth keeping
The single YAML config; the MJCF model generated from it (FK matched MuJoCo to 1e-15); the
`ArmInterface` sim/real abstraction; the three IK orientation modes; the shield's closing-speed
rule and its re-check of the final command; the reference trajectory; and the test suite,
including the reckless-controller test.

## 2. Bugs found during this audit
| Bug | Impact | Status |
|---|---|---|
| `log_so3` picked the wrong axis sign near 180° (both Python and the first C++ port) | rotation error of 2(π − θ) near 180°, wrong orientation-error direction in IK | **Fixed** in C++ ([rotation.cpp](../cpp/src/rotation.cpp)); Python delegates to it. Caught by the stronger C++ test (20 random axes per angle instead of 1). |

## 3. Test gaps: failure scenarios the 42 tests don't cover
| Area | Missing scenarios |
|---|---|
| Timing | late or skipped control ticks; jitter; a long dt opening a gap in swept motion |
| Joint sensors | NaN/inf readings; implausible jumps (corrupted read); frozen values; timestamps going backwards; one servo not responding; all servos silent |
| Camera | dropped frames; frozen (repeated) frames; latency spikes; tracking confidence collapsing |
| Communication | delayed, out-of-order, duplicated or corrupted packets; serial disconnect mid-motion; firmware reboot mid-session |
| Faults → recovery | blocked arm under load end to end (fault → state machine → hold → recovery); servo over-temperature, over-current, under-voltage |
| Safety | swept collision between ticks; links or held object vs. person; person approaching faster than the arm can stop; perception latency; tracking going stale *during* a handover |
| Kinematics | IK in a tracking loop near a singularity (joint-velocity blow-up); targets crossing the workspace boundary |
| Config | firmware limits drifting from `robot.yaml` |
| Determinism | same seed → identical trajectories across runs and machines |
| Concurrency | none exists yet; the C++ loop thread will need ThreadSanitizer tests |

## 4. Retain / refactor / replace
| Component | Decision | When |
|---|---|---|
| `config/robot.yaml`, `config.py` | **Retain, extend**: servo IDs, ST3215 parameters, a `measured` / `datasheet` / `assumed` label on every physical parameter | Stage 2–4 |
| FK / Jacobian / IK | **Replaced by C++**; Python `ArmChain`/`solve_ik` are thin wrappers with an unchanged API | **Done (Stage 1)** |
| `sim/mjcf.py` | **Retain**; add link capsules and a held object | Stage 3–4 |
| `SimArm` | **Refactor** into a hardware-interface implementation with a servo model | Stage 4 |
| `RealArm`, `protocol.py`, PCA9685 firmware | **Replace** (wrong hardware) | Stage 5 |
| `safety/shield.py` | **Port to C++ and redesign** per section C | Stage 3 |
| `ReferenceTracker` | **Move** into the C++ joint-state manager | Stage 2 |
| `ScriptedHandover` | **Retain** as the "reactive IK" baseline, behind the shared controller interface | Stage 6 |
| `perception/*`, `scripts/*` | **Retain** in Python | n/a |
| Tests | **Retain all.** The 42 original tests now run against the C++ core as regression tests | ongoing |
