# Laptop ↔ board protocol (v1)

One implementation, [`protocol/src/rac_protocol.{h,cpp}`](../protocol/src/rac_protocol.h), is compiled into both the
ESP32 firmware (as the Arduino library `RacProtocol`) and the laptop's C++ core (CMake target
`rac_protocol`). The two ends can't drift apart. The firmware's rules live in
[`rac_board.{h,cpp}`](../protocol/src/rac_board.h) (`racp::BoardLogic`), which is tested on the laptop and also
powers the `FakeBoard` used for dry runs.

## Framing
```
wire:     COBS( payload ) 0x00
payload:  version u8 | type u8 | seq u16 | stamp_us u32 | body … | crc16 u16
```
- Little-endian. `crc16` is CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over everything before it.
- COBS removes every `0x00` from the frame, so `0x00` always marks the end of a frame. After noise, a dropped byte
  or a reset, the reader resynchronizes at the next `0x00`.
- Bodies are length-checked as well as CRC-checked: random noise passes CRC-16 about once in 65,536 frames, and the
  length check rejects those.
- `seq` counts up per sender. The board ignores position commands whose `seq` isn't newer than the last one it
  applied (16-bit wraparound-aware), which drops duplicates and stragglers. It echoes the last applied `seq` in
  telemetry, so the laptop can see whether the board keeps up.
- `stamp_us`: the sender's clock in µs (wraps every ~71 min). Telemetry is also stamped with the laptop's
  receive time, which is the timestamp the fault monitor uses.
- `version` mismatch → the board answers `nack(bad_version)` and the laptop refuses to connect.

## Messages
| Type | Dir | Body | Notes |
|---|---|---|---|
| `0x01 hello` | → | none | answered with `info` |
| `0x02 enable` | → | none | torque on, **goal = present position first**, so it never jumps. Refused while uncalibrated, before every servo has answered, or while a hold cause is active. |
| `0x03 disable` | → | none | torque off. Always accepted. |
| `0x04 positions` | → | `count u8`, `goal u16 × count` | raw ticks 0..4095, arm joints in order then the gripper. Clamped to the generated limits (sets the `clamped` warning bit). Feeds the watchdog. Refused unless following. |
| `0x05 clear_fault` | → | none | leave Holding, only once every cause is gone |
| `0x06 set_middle` | → | `servo u8` (index) | calibration: the servo's current position becomes 2048 (FTServo `CalibrationOfs`). Torque off only. |
| `0x81 info` | ← | `protocol_version, fw_major, fw_minor, calibrated u8, config_hash u16, count u8, ids u8 × count` | the laptop checks the IDs and that `config_hash` matches robot.yaml |
| `0x82 telemetry` | ← | `state u8, board_faults u16, soft_stop u8, last_seq u16, loop_us_max u16, rx_errors u16, count u8`, then per servo `position u16, speed i16, load i16, voltage_dv u8, temperature_c u8, status u8, current_raw u16, flags u8` | 50 Hz. `flags`: bit 0 answered this cycle, bit 1 torque on. |
| `0x83 nack` | ← | `rejected_type u8, reason u8, seq u16` | reasons: 1 bad version, 2 bad length, 3 unknown type, 4 not allowed, 5 wrong servo count |

Telemetry for six servos is a 93-byte payload, about 96 bytes on the wire. At 115200 baud that's 8.3 ms per frame, so
50 Hz uses ~42% of the link. Faster rates need a higher baud rate (the CP210x on the board supports it; not tried yet).

## Board states (independent of the laptop's RobotState)
| State | Torque | Meaning |
|---|---|---|
| `disabled` (0) | off | boot state |
| `following` (1) | on | applying `positions` |
| `holding` (2) | on | keeping the last goals. Entered on: **watchdog** (no valid command for 200 ms), **soft stop** input, a **missing** servo (5 cycles without a reply), **under-voltage** (< 10.0 V; the laptop's own limit is 10.5 V), **over-temperature** (> 70 °C). |

The laptop maps a holding board onto its own fault bits (`command_timeout`, `soft_stop`, `missing_servo`,
`under_voltage`, `over_temperature`) so ControlCore handles board-side and laptop-side problems the same way.
Recovering takes an operator acknowledge, which sends `clear_fault` to the board and then acknowledges the laptop's
state machine.

## Firmware settings
`firmware/arm_firmware/arm_config.h` is generated from `config/robot.yaml` by `scripts/gen_firmware_config.py`. It holds
the servo IDs, the raw goal limits (from the joint limits and the calibration), the servos' own speed caps (1.25× the
laptop's limit), the watchdog and the thresholds. `config_hash` is a CRC over all of it. A test fails if the
header is stale, and the laptop refuses a board whose hash doesn't match.

## Tests
`cpp/tests/test_protocol.cpp` covers round trips of every message, COBS on random data, and the CRC check value.
It fuzzes the decoder with 3,000 bursts of random noise between real frames (every real frame is recovered, no false
frames), and feeds it corrupted, truncated, duplicated and overlong frames. `test_board_logic.cpp` covers every
firmware rule. `test_board_link.cpp` runs the laptop's `BoardLink` against a `FakeBoard` through a pseudo-terminal.
