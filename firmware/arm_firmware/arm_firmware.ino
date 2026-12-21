/*
  arm_firmware: the board side of the laptop <-> arm link.

  This file only moves bytes. Every decision (what to accept, limits, watchdog, holding) is made by
  racp::BoardLogic in protocol/src/rac_board.cpp, which is unit-tested on the laptop and also runs
  inside the laptop's FakeBoard. Settings (servo IDs, limits, calibration) come from arm_config.h,
  generated from config/robot.yaml by scripts/gen_firmware_config.py.

  Every 10 ms:  read all servos (one sync-read)  ->  BoardLogic  ->  torque / goals (one sync-write)
  Every 20 ms:  telemetry to the laptop
  Any time:     commands from the laptop (COBS frames, CRC-checked)

  Boot state: torque OFF on every servo. Nothing moves until the laptop sends Enable, and Enable
  first sets each goal to the servo's present position, so torque comes on without a jump.

  Build:  arduino-cli compile --profile waveshare_servo_driver firmware/arm_firmware
  Flash:  arduino-cli upload  --profile waveshare_servo_driver -p /dev/cu.usbserial-XXXX firmware/arm_firmware
  (run both from the repository root). Not yet run on hardware.
*/

#include <SCServo.h>
#include <rac_board.h>

#include "arm_config.h"

constexpr int kBusRxPin = 18;  // Waveshare ServoDriverST.ino
constexpr int kBusTxPin = 19;
constexpr uint32_t kBusBaud = 1000000;
constexpr uint32_t kCycleUs = 10000;     // 100 Hz bus cycle
constexpr uint8_t kTelemetryEvery = 2;   // cycles: 50 Hz telemetry (fits 115200 baud with room to spare)
constexpr uint8_t kReadFirst = SMS_STS_PRESENT_POSITION_L;  // 56
constexpr uint8_t kReadLen = 15;         // registers 56..70: position .. current
constexpr uint32_t kSyncReadTimeoutMs = 5;
// Soft-stop button (holds position, see docs/hardware.md). Not wired yet: set the GPIO here once it
// is, wired to ground with the internal pull-up (pressed = LOW). -1 = no button.
constexpr int kSoftStopPin = -1;

SMS_STS bus;
racp::BoardLogic logic(make_board_config());
racp::FrameDecoder decoder;
racp::ServoTelemetry readings[racp::kMaxServos];
bool torque_applied = false;
uint32_t last_cycle_us = 0;
uint8_t cycle_count = 0;
uint16_t loop_us_max = 0;

const racp::BoardConfig& cfg() { return logic.config(); }

// Write the servo's own torque cap and read it back. It lives in the servo's RAM, so it is gone after a servo power
// cycle: this runs every time torque comes on.
bool apply_torque_limit(uint8_t i) {
  const uint16_t limit = cfg().torque_limit[i];
  if (limit == 0) return true;
  for (int attempt = 0; attempt < 3; ++attempt) {
    bus.writeWord(cfg().ids[i], SMS_STS_TORQUE_LIMIT_L, limit);
    if (bus.readWord(cfg().ids[i], SMS_STS_TORQUE_LIMIT_L) == limit) return true;
  }
  return false;
}

void set_torque_all(bool on) {
  for (uint8_t i = 0; i < cfg().count; ++i) {
    const bool enable = on && apply_torque_limit(i);  // no confirmed cap: leave that servo limp
    bus.EnableTorque(cfg().ids[i], enable ? 1 : 0);
  }
  torque_applied = on;
}

void write_goals() {
  uint8_t ids[racp::kMaxServos];
  s16 pos[racp::kMaxServos];
  u16 speed[racp::kMaxServos];
  u8 acc[racp::kMaxServos];
  for (uint8_t i = 0; i < cfg().count; ++i) {
    ids[i] = cfg().ids[i];
    pos[i] = static_cast<s16>(logic.goals()[i]);
    speed[i] = cfg().speed_raw[i];  // the servo's own speed cap, independent of the laptop
    acc[i] = 0;                     // smoothing is done by the laptop's motion limiter
  }
  bus.SyncWritePosEx(ids, cfg().count, pos, speed, acc);
}

void read_servos() {
  uint8_t ids[racp::kMaxServos];
  for (uint8_t i = 0; i < cfg().count; ++i) ids[i] = cfg().ids[i];
  bus.syncReadPacketTx(ids, cfg().count, kReadFirst, kReadLen);
  uint8_t rx[kReadLen];
  for (uint8_t i = 0; i < cfg().count; ++i) {
    racp::ServoTelemetry& r = readings[i];
    if (!bus.syncReadPacketRx(ids[i], rx)) {
      r.flags = 0;  // no reply this cycle
      continue;
    }
    r.position = static_cast<uint16_t>(bus.syncReadRxPacketToWrod(15));  // 56-57
    r.speed = static_cast<int16_t>(bus.syncReadRxPacketToWrod(15));      // 58-59, bit 15 = sign
    r.load = static_cast<int16_t>(bus.syncReadRxPacketToWrod(10));       // 60-61, bit 10 = sign
    r.voltage_dv = static_cast<uint8_t>(bus.syncReadRxPacketToByte());   // 62, 0.1 V
    r.temperature_c = static_cast<uint8_t>(bus.syncReadRxPacketToByte()); // 63
    bus.syncReadRxPacketToByte();                                         // 64 (async write flag)
    r.status = static_cast<uint8_t>(bus.syncReadRxPacketToByte());       // 65
    bus.syncReadRxPacketToByte();                                         // 66 moving
    bus.syncReadRxPacketToByte();                                         // 67
    bus.syncReadRxPacketToByte();                                         // 68
    r.current_raw = static_cast<uint16_t>(bus.syncReadRxPacketToWrod(15)); // 69-70
    r.flags = racp::kServoValid;
  }
}

bool soft_stop_pressed() { return kSoftStopPin >= 0 && digitalRead(kSoftStopPin) == LOW; }

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(kHostBaud);
  Serial1.begin(kBusBaud, SERIAL_8N1, kBusRxPin, kBusTxPin);
  bus.pSerial = &Serial1;
  bus.syncReadBegin(cfg().count, kReadLen, kSyncReadTimeoutMs);
  if (kSoftStopPin >= 0) pinMode(kSoftStopPin, INPUT_PULLUP);
  delay(200);
  set_torque_all(false);  // known state after any reset
  last_cycle_us = micros();
}

void loop() {
  const uint32_t loop_start = micros();

  // Commands from the laptop.
  uint8_t reply[racp::kMaxFrame];
  while (Serial.available() > 0) {
    if (!decoder.push(static_cast<uint8_t>(Serial.read()))) continue;
    const size_t n = logic.on_frame(decoder.payload(), decoder.size(), millis(), reply, sizeof(reply));
    if (n > 0) Serial.write(reply, n);
  }

  // Bus cycle.
  if (micros() - last_cycle_us >= kCycleUs) {
    last_cycle_us += kCycleUs;
    if (micros() - last_cycle_us > kCycleUs) last_cycle_us = micros();  // fell behind: don't burst

    read_servos();
    logic.on_cycle(readings, cfg().count, soft_stop_pressed(), millis());

    uint8_t middle = 0;
    if (logic.take_set_middle(middle)) bus.CalibrationOfs(cfg().ids[middle]);  // BoardLogic allows this only with torque off

    const bool want = logic.torque_wanted();
    const bool goals_changed = logic.take_goals_dirty();
    if (want && !torque_applied) {
      write_goals();  // goals == present positions (set by Enable), so torque comes on without a jump
      set_torque_all(true);
    } else if (!want && torque_applied) {
      set_torque_all(false);
    } else if (want && goals_changed) {
      write_goals();
    }

    if (++cycle_count >= kTelemetryEvery) {
      cycle_count = 0;
      const uint16_t errors = static_cast<uint16_t>(decoder.cobs_errors + decoder.crc_errors + decoder.overflows);
      const size_t n = logic.telemetry(reply, sizeof(reply), micros(), loop_us_max, errors);
      Serial.write(reply, n);
      loop_us_max = 0;
    }
  }

  const uint32_t took = micros() - loop_start;
  if (took > loop_us_max) loop_us_max = took > 0xFFFF ? 0xFFFF : static_cast<uint16_t>(took);
}
