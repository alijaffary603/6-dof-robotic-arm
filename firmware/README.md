# Firmware

| Directory | Target | Status |
|---|---|---|
| `st3215_bringup/` | Waveshare Servo Driver with ESP32 + Feetech ST3215 | **Read-only first-contact tool.** Compiles (0 warnings); not yet run on hardware. Never moves a servo. |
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

## First hardware contact (when the parts arrive)
1. Give each servo a unique ID (1–6) **one at a time**, since they all ship as ID 1.
2. Power the servos from the 12 V supply (see the power budget in `docs/hardware.md`).
3. Flash `st3215_bringup`, open the serial monitor at 115200, and turn each horn by hand:
   the position should change and the voltage should read about 12 V.
4. Note the `[read N us]` timings. They set the real limit on control rate.
