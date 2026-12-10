# General Driver for Robots servo setup

This is the **bench setup sketch** used on the Waveshare General Driver for Robots with
12 V ST3215 servos. It is separate from `arm_firmware`: it does not control an assembled
arm. The ESP32 uses `Serial1` at 1 Mbps on RX GPIO 18 and TX GPIO 19. USB serial is
115200 baud. The sketch reports feedback but **never moves a servo on startup**.

The PlatformIO project is pinned to `espressif32@6.5.0` and a tested FTServo 2.0.0
commit. On this Windows computer, the board appeared as `COM6`; change the port in
`platformio.ini` or pass `--port` to the Python tools if that changes.

## One loose servo at a time

1. Switch external battery power **off** before changing the D/V/G servo cable.
   Connect only the loose servo being prepared, with its output shaft and cable clear
   for up to half a turn. The board's USB port powers the ESP32; the XH2.54 battery
   input and external power switch feed the servo bus.
2. Switch external power on. Check feedback:
   `python firmware/general_driver_setup/read_serial.py`.
3. For a factory ID 1 servo, send `SET 2`, `SET 3`, `SET 4`, `SET 5`, or `SET 6` with
   `python firmware/general_driver_setup/send_command.py "SET 3"`. The sketch scans
   IDs 0–253 and refuses an ID write unless exactly one servo answers cleanly.
4. Center that ID with `python firmware/general_driver_setup/send_command.py
   "CENTER 3" --seconds 30`. This commands raw position 2048 at 128 ticks/s,
   checks feedback, and holds the target. It stops at the current position if the
   servo reports below 10.5 V or a status fault. `SCAN` performs a full bus scan.
5. Mark the shaft and case at center. Switch external power off and back on, then
   reread the ID and position to verify the ID was saved. Switch power off before
   mounting or changing cables.

To build and upload from the repository root:

```powershell
$pio = "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe"
& $pio run -d firmware\general_driver_setup
& $pio run -d firmware\general_driver_setup -t upload
```

On this board, upload sometimes needs a manual download sequence: hold **BOOT**, tap
and release **EN**, then keep BOOT held during upload. After upload succeeds, release
BOOT and tap EN once to run the sketch.

**Centering is only an assembly aid.** Raw 2048 is the encoder midpoint; it is not
the final joint zero. Mount each horn in the arm's CAD zero pose, then run the guided
joint direction and offset calibration after assembly. Do not enter `zero: 2048` into
`config/robot.yaml` merely because this bench setup reached raw 2048.

The General Driver's servo output has a 5 A continuous limit, and Waveshare's example
supports up to five ST3215 servos without simultaneous stalls. Review the power
distribution before operating all six servos on the assembled arm.

See [the bring-up record](../../docs/hardware-bringup-log.md) for measured results.
