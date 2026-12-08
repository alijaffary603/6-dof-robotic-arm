# Firmware

| Directory | Target | Status |
|---|---|---|
| `st3215_bringup/` | Waveshare Servo Driver with ESP32 + Feetech ST3215 | **Read-only first-contact tool.** Compiles (0 warnings); not yet run on hardware. Never moves a servo. |
| `st3215_set_id/` | same | **Gives each servo its own bus ID**, one servo at a time. Refuses unless exactly one servo answers; verifies the new ID afterwards. Writes only the ID register; never moves a servo. Compiles (0 warnings); not yet run on hardware. |
| `arm_controller/` | Arduino + PCA9685 + PWM servos | **LEGACY: do not flash.** Written before the hardware was chosen. Replaced in Stage 5 by ESP32 firmware for the ST3215 bus ([docs/architecture.md](../docs/architecture.md)). |

## Toolchain (pinned)
- `arduino-cli` (`brew install arduino-cli`)
- Core `esp32:esp32@4.0.0`, board `esp32:esp32:esp32` (ESP32 Dev Module)
- Library `FTServo@2.0.0` (Feetech, MIT)

The versions are pinned in each sketch's `sketch.yaml` profile:

```bash
arduino-cli config set board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index
arduino-cli compile --profile waveshare_servo_driver --warnings all firmware/st3215_bringup
```

Waveshare's own demo targets the 2021-era core 1.0.6. We compile against the current core instead;
the pins (servo bus on `Serial1`, RX = GPIO 18, TX = GPIO 19, 1 Mbps) come from Waveshare's demo
source for this board. See [docs/hardware.md](../docs/hardware.md).

## First hardware contact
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
