# Hardware notes

Facts verified against vendor sources on 2026-11-26. Anything marked **unconfirmed** needs
checking on the physical parts.

## Feetech ST3215 serial bus servo
| Property | Value | Source |
|---|---|---|
| Variants | ST3215 12 V: 30 kg·cm stall; ST3215 7.4 V: 19.5 kg·cm; ST3215-HS 12 V: 20 kg·cm | Waveshare product/wiki pages |
| No-load speed (12 V ST3215) | 0.222 s/60° (45 RPM ≈ 270°/s) | Waveshare wiki |
| Stall current / idle current (12 V ST3215) | 2.7 A / 200 mA | Waveshare wiki |
| Encoder | 12-bit magnetic, 4096 steps/rev (0.088°), center 2048 | Waveshare wiki, Feetech datasheet |
| Bus | half-duplex TTL UART, 1 Mbps default (38.4k–1M), IDs 0–253, factory ID 1 | Waveshare wiki |
| Feedback | position, speed, load, voltage, temperature, current, moving flag | wiki + vendor library |
| Modes | position (servo), continuous (motor), step | wiki |
| Register map (from vendor `SMS_STS.h`) | torque enable 40, acceleration 41, goal position 42–43, goal speed 46–47, torque limit 48–49, EEPROM lock 55, present position 56–57, speed 58–59, load 60–61, voltage 62, temperature 63, moving 66, current 69–70 | Waveshare demo library |
| Backlash / deadband | not specified (deadband registers exist at 26/27) → **must measure** | n/a |

**Ours: ST3215 12 V, 30 kg·cm** (confirmed by the team, 2026-12-07). Stall torque 30 kg·cm ≈ 2.94 N·m.
That is the stall figure, not a working torque. A common rule of thumb is to keep continuous load
to a third to a half of stall; the real margin gets checked against measured holding current.
The board passes its input straight to the servos, so the supply voltage is the servo voltage: use 12 V.

## The arm (CAD model, `assets/arm/`)
5 joints (yaw, shoulder, elbow, wrist pitch, wrist roll) plus a geared parallel gripper, exported
from the team's SolidWorks assembly. `config/robot.yaml` gets its joint geometry from this file
(`scripts/import_arm_model.py`), and `tests/test_cad_model.py` checks that the two agree and that our
C++ kinematics match MuJoCo on the meshes (they agree within 2.4 µm over 2,000 random poses).

| Fact | Value | Source |
|---|---|---|
| Shoulder height / upper arm / forearm / wrist pitch → pads | 8.0 cm / 14.3 cm (+3 cm forward offset) / 16.5 cm / 21.5 cm | CAD |
| Length shoulder → pads, straight | 57.2 cm | CAD |
| Total mass | ~1.17 kg | CAD **estimate** (PLA at 650 kg/m³, 55 g servos): weigh the parts |
| Which way it faces | CAD +y is the front (`cad.mount_yaw: -90`): 80% of handover poses reachable vs 17% facing CAD −y | IK sweep |
| Gripper offset | Grasp point is **26 mm to the side of the wrist-roll axis**; rolling 180° moves it ~5 cm | CAD |
| Gripper opening | 55 mm open (−23.1°) to closed (33.5°) | CAD |
| Table picks at 5 cm height | Straight down: **not reachable** (wrist stops at ±88° and the gripper is long). Tilted 45°: 30/30 positions reachable | IK sweep |

**Gravity torque vs the ST3215 12 V (2.94 N·m stall)**, worst case over all poses, using the CAD
mass estimates:

| Held object | Shoulder | Elbow | Wrist pitch |
|---|---|---|---|
| none | 1.39 N·m (47% of stall) | 0.72 | 0.20 |
| 200 g | 2.42 N·m (82%) | 1.47 | 0.63 |
| 500 g | 3.96 N·m (**over stall**) | 2.59 | 1.26 |

At the home and handover poses the load is much lower (200 g tool: shoulder 0.47, elbow 1.31 N·m).
Keep handed objects at ≤ 200 g, or limit the poses, until the masses are weighed and holding current is measured.

## Waveshare Servo Driver with ESP32
| Property | Value | Source |
|---|---|---|
| Controller | ESP32 (exact module not stated: **unconfirmed**, check the board) | Waveshare docs |
| USB | Type-C with auto-download circuit; CP210x driver listed | Waveshare docs |
| Servo bus pins | `Serial1`, 1,000,000 baud 8N1, **RX = GPIO 18, TX = GPIO 19** | Waveshare `ServoDriverST.ino` |
| Other pins | OLED SSD1306 128×32 at 0x3C on I2C SDA 21 / SCL 22; RGB LED (WS2812) on GPIO 23 | same |
| Power | DC 5.5×2.1 mm, 6–12.6 V (12 V recommended), **passed directly to the servos, 5 A max** | Waveshare docs |
| Factory firmware | for SC-series servos. ST-series firmware must be flashed. We will flash our own. | Waveshare docs |
| Vendor library | Waveshare `SCServo` 1.0.1 (bundled with demo); Feetech `FTServo` 2.0.0 (MIT, `architectures=*`) | demo zip; Feetech repo |
| PC → servo passthrough | exists in the stock firmware at 115200 baud | Waveshare docs, `BOARD_DEV.h` |

### Why custom firmware instead of the passthrough mode
At 115200 baud, a full cycle for six servos (sync-write plus reading back position, speed, load and
current) is roughly 190 bytes, which caps out near 60 Hz in theory. Passthrough would also remove
the independent safety layer (limits, watchdog, e-stop) that the firmware provides. Custom
firmware runs the bus at 1 Mbps and talks to the laptop through a compact checked protocol.

## Power budget: a real problem
Six ST3215 servos can draw up to **6 × 2.7 A = 16.2 A** at stall, against the board's **5 A**
rating. Normal motion draws far less, but the shoulder and elbow holding a tool at full extension
can draw several amps each. Recommendation, to be confirmed by measuring current (the servos report it):
- A separate 12 V supply rated ≥ 10 A, fused, feeding the servos through a bus power distribution
  board, so the driver board carries data and its own logic power, not the servo current.
- Firmware monitors per-servo current and voltage, and faults on sustained over-current or sag.

## Emergency stop (design, not yet built)
The ST3215 has **no brake**. Cutting power drops the arm under gravity. The gear train resists back-driving somewhat, but how much is **unknown, so measure it**.
- **Primary e-stop (independent of all software):** a latching mushroom switch in series with
  the 12 V servo supply, rated for DC current at ≥ 10 A. This is an IEC 60204-1 "category 0" style
  stop: it always works, even if the firmware or laptop has crashed.
- **Plan for collapse:** a padded rest or stand under the arm's folded pose; keep handover poses
  low; consider a spring counterbalance on the shoulder; keep held objects light.
- **Secondary "soft stop" button** wired to an ESP32 GPIO: the firmware holds position (a
  "category 2" style stop) and reports it. The soft stop **does not replace** the power-cut stop.
- No standards compliance is claimed.

## Firmware toolchain
- `arduino-cli` with the `esp32:esp32` core, board `esp32:esp32:esp32` (ESP32 Dev Module).
  Waveshare's demo targets core 1.0.6 (2021); we compile against the current core. See
  `firmware/README.md` for exact pinned versions and the compile command.
