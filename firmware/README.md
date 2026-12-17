# Firmware

| Directory | Target | Status |
|---|---|---|
| `general_driver_setup/` | Actual Waveshare General Driver for Robots + ST3215 | **Bench-tested on hardware.** One-servo setup sketch: full bus scan, guarded ID assignment, and slow encoder centering. See its [README](general_driver_setup/README.md) and [bring-up record](../docs/hardware-bringup-log.md). |
| `st3215_bringup/` | Waveshare Servo Driver with ESP32 + Feetech ST3215 | **Read-only first-contact tool.** Compiles (0 warnings); not yet run on hardware. Never moves a servo. |
| `st3215_set_id/` | same | **Gives each servo its own bus ID**, one servo at a time. Refuses unless exactly one servo answers; verifies the new ID afterwards. Writes only the ID register; never moves a servo. Compiles (0 warnings); not yet run on hardware. |
| `arm_firmware/` | same | **The arm's firmware.** Talks to the laptop ([docs/protocol.md](../docs/protocol.md)); limits, watchdog, soft stop and servo health checks run on the board itself. Its rules are `protocol/src/rac_board.cpp`, unit-tested on the laptop. Settings in `arm_config.h`, generated from robot.yaml. Compiles (0 warnings); not yet run on hardware. |
| `arm_controller/` | Arduino + PCA9685 + PWM servos | **LEGACY: do not flash.** Written before the hardware was chosen; replaced by `arm_firmware/`. |

## Toolchain (pinned)
- `arduino-cli` (`brew install arduino-cli`)
- Core `esp32:esp32@4.0.0`, board `esp32:esp32:esp32` (ESP32 Dev Module)
- Library `FTServo@2.0.0` (Feetech, MIT)

The versions are pinned in each sketch's `sketch.yaml` profile:

```bash
arduino-cli config set board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index
arduino-cli compile --profile waveshare_servo_driver --warnings all firmware/st3215_bringup
arduino-cli compile --profile waveshare_servo_driver --warnings all firmware/arm_firmware   # from the repo root
```
`arm_firmware`'s profile also pulls in this repo's `protocol/` folder as the library `RacProtocol`: the same code the
laptop compiles, so both ends always agree.

Waveshare's own demo targets the 2021-era core 1.0.6. We compile against the current core instead;
the pins (servo bus on `Serial1`, RX = GPIO 18, TX = GPIO 19, 1 Mbps) come from Waveshare's demo
source for this board. See [docs/hardware.md](../docs/hardware.md).

## First hardware contact

**For the actual General Driver for Robots board on the bench**, use
[`general_driver_setup/`](general_driver_setup/README.md). The sequence below was
written for the earlier Servo Driver with ESP32 assumption. Both use the ST3215
bus pins, but their power connectors differ.

1. **Power:** wire the 3S LiPo through a fuse (and the e-stop switch, once you have it) to the board.
   See "Power" in `docs/hardware.md` before connecting anything.
2. **Servo IDs** (they all ship as ID 1). Flash `st3215_set_id`, open the monitor, then for each servo:
   plug in **only that servo**, type `scan` (should find one servo at ID 1), type `set <id>`,
   power-cycle it, `scan` again to confirm, and stick a label on it.

   | Joint | yaw | shoulder | elbow | wrist_pitch | wrist_roll | gripper |
   |---|---|---|---|---|---|---|
   | ID | 1 | 2 | 3 | 4 | 5 | 6 |

   The yaw servo can keep the factory ID 1, but still `scan` it alone to check it answers.
3. Flash `st3215_bringup`, open the serial monitor at 115200, and turn each horn by hand:
   the position should change and the voltage should read the battery voltage (11–12.6 V).
4. Note the `[read N us]` timings. They set the real limit on control rate.
5. **Flash the arm firmware** (torque stays off until the laptop enables it):
   `arduino-cli compile --upload --profile waveshare_servo_driver -p /dev/cu.usbserial-XXXX firmware/arm_firmware`,
   and set `serial.port` in `config/robot.yaml`. Check it answers: start `python scripts/calibrate_servos.py`. The
   `[1/5] yaw` prompt appears only once the board and every servo have replied; Ctrl-C there changes nothing.
   (`--check` on an uncalibrated arm stops before it talks to the board.)
6. **Calibrate**: `python scripts/calibrate_servos.py`. Torque is off; support the arm and follow the prompts (zero pose:
   [docs/media/zero_pose.png](../docs/media/zero_pose.png)). It writes robot.yaml and regenerates `arm_config.h`.
7. **Re-flash** `arm_firmware` (the laptop refuses a board whose limits don't match robot.yaml), power-cycle the servos,
   put the arm in the zero pose and run `python scripts/calibrate_servos.py --check`: every joint should read near 0.
   If not, the servos didn't keep their offsets. Stop and look into it before going further.
8. **First motion, by keyboard:** `python scripts/run_arm.py --arm real --task keyboard --hand none`. Hand on the
   e-stop. `E` enables (holds where it is: nothing should move) and the state should read `ready`; `D` with the arm
   supported disables again. Then `E`, `S` (start), and one key press at a time: `m` + `1`..`5` + `+`/`-` jogs single
   joints by 3°, so check each one turns the way the sim does. With no person in view the shield caps every point on the
   arm at 5 cm/s. Only after that, `--task follow` with the synthetic hand, then the full `--task handover`.

## Not yet verified on hardware (check during bring-up)
- That `CalibrationOfs` survives a power cycle (step 7 checks it).
- The ST3215 current unit (6.5 mA per count) and the meaning of each status-register bit. The laptop treats any set
  bit as an error (`faults.servo_status_mask`); clear bits that turn out to be normal.
- Whether opening the USB port resets the ESP32 (the laptop retries `hello` for 4 s to cover it).
- Bus timing: telemetry reports the firmware's longest loop (`loop_us_max`).
- The soft-stop button isn't wired: set `kSoftStopPin` in `arm_firmware.ino` once it is.
