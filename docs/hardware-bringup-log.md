# Hardware bring-up record

Recorded 2026-12-10 on the Waveshare **General Driver for Robots** (ESP32-WROOM-32),
with 12 V ST3215 servos connected one at a time to D/V/G. The board's USB serial port
was `COM6` on this Windows computer. The bench diagnostic source is
[`firmware/general_driver_setup/`](../firmware/general_driver_setup/).

| Joint | Assigned ID | Raw position after centering | ID verified after servo power cycle | Status |
|---|---:|---:|---|---|
| base yaw | 1 (factory) | 2049 | Factory ID; no separate power-cycle check recorded | No fault during move |
| shoulder | 2 | 2047 | Yes | No fault |
| elbow | 3 | 2045 | Yes | No fault |
| wrist pitch | 4 | 2044 | Yes | No fault |
| wrist roll | 5 | 2050 | Yes | No fault |
| gripper | 6 planned | — | Not yet connected | Pending |

The first five servos were **moved to the encoder midpoint for mounting**. No final
joint zero, direction, or gripper endpoint has been calibrated. The `servos` entries
in `config/robot.yaml` remain `null` for those values, and the assembled arm must not
be enabled with them unset.

The 3S LiPo tester reported cell voltages 3.72, 3.72, and 3.87 V (11.31 V total) while
the board was on. Servo telemetry consistently reported approximately 10.4–10.6 V.
This difference has **not** been resolved with an independent voltage measurement.
The small unloaded moves completed without servo status faults; this does not verify
operation under arm load. Balance charge the pack before loaded testing, and measure
the board input and D/V/G voltage with a multimeter when one is available.

The earlier project notes assumed a different Waveshare board, **Servo Driver with
ESP32**. The actual General Driver has an XH2.54 battery input, a D/V/G servo bus
interface, an external power switch, and separate USB and LIDAR Type-C connectors.
Waveshare states a 5 A continuous limit on its servo output and gives five ST3215
servos as an example when they do not stall simultaneously. Powering six servos
through this board remains a design check before full-arm operation.

Sources: [General Driver for Robots](https://www.waveshare.com/wiki/General_Driver_for_Robots),
[ST3215 specifications](https://docs.waveshare.com/ST3215_Servo),
[Waveshare's General Driver ST3215 example](https://www.waveshare.com/wiki/Tutorial_III%3A_ST3215_Serial_Bus_Servo_Control_Demo).
