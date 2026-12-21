// The firmware's decision-making, as plain portable C++: no Arduino calls, no heap.
//
// firmware/arm_firmware/arm_firmware.ino is only a thin shell around this class: it moves bytes
// between USB serial and BoardLogic, and between BoardLogic and the servo bus. Keeping the logic
// here means it is unit-tested on the laptop (cpp/tests/test_board_logic.cpp), and the laptop's
// FakeBoard runs the very same code, so a dry run without hardware exercises the real rules.
//
// What it enforces, independently of the laptop:
//   - goals are clamped to the joint limits generated from robot.yaml + calibration
//   - duplicate and out-of-order position commands are dropped (sequence numbers)
//   - watchdog: no valid command for watchdog_ms while following -> hold position
//   - soft-stop input, missing servo, under-voltage, over-temperature -> hold position
//   - torque can't be enabled while uncalibrated, and enabling never jumps (goal = present position)

#pragma once

#include "rac_protocol.h"

namespace racp {

struct BoardConfig {
  uint8_t count = 0;                    ///< servos: arm joints in order, then the gripper
  uint8_t ids[kMaxServos] = {};
  uint16_t min_raw[kMaxServos] = {};    ///< goal limits, raw ticks
  uint16_t max_raw[kMaxServos] = {};
  uint16_t speed_raw[kMaxServos] = {};  ///< per-servo speed cap the servo enforces itself (ticks/s)
  /// Torque cap the servo enforces itself, 0.1 % of stall; 0 = leave the servo's setting. For the gripper, which
  /// stalls whenever it holds something.
  uint16_t torque_limit[kMaxServos] = {};
  bool calibrated = false;
  uint16_t config_hash = 0;
  uint32_t watchdog_ms = 200;
  uint8_t missing_cycles = 5;           ///< bus cycles without a reply before a servo counts as missing
  uint8_t min_voltage_dv = 100;         ///< hold below this (the laptop's own limit is stricter)
  uint8_t max_temperature_c = 70;
  /// Temperature and voltage change slowly: once a servo has given a good reading, they must be out of range
  /// this many bus cycles in a row before the board holds. On the real arm a single garbled reply read over
  /// 70 C from servos at 30 C and stopped the arm. Out of range before any good reading still counts at once.
  uint8_t slow_fault_cycles = 5;
  uint8_t firmware_major = 1;
  uint8_t firmware_minor = 0;
};

class BoardLogic {
 public:
  explicit BoardLogic(const BoardConfig& config);

  /// One checked payload from the laptop. If the board must answer (kInfo or kNack), the reply
  /// frame is written to `reply` and its length returned; otherwise 0.
  size_t on_frame(const uint8_t* payload, size_t n, uint32_t now_ms, uint8_t* reply, size_t cap);

  /// Once per bus cycle, after reading the servos (readings[i].flags has kServoValid if it answered).
  void on_cycle(const ServoTelemetry* readings, uint8_t count, bool soft_stop, uint32_t now_ms);

  /// Telemetry frame for the laptop. Returns its length.
  size_t telemetry(uint8_t* out, size_t cap, uint32_t stamp_us, uint16_t loop_us_max, uint16_t rx_errors);

  // What the shell should do on the bus:
  bool torque_wanted() const { return state_ != BoardState::kDisabled; }
  /// True once after the goals changed; the shell writes goals() to the servos then.
  bool take_goals_dirty() {
    const bool d = goals_dirty_;
    goals_dirty_ = false;
    return d;
  }
  const uint16_t* goals() const { return goals_; }
  /// True once after a kSetMiddle was accepted; `servo` says which (index in configured order).
  /// The shell then runs the servo's offset calibration (FTServo CalibrationOfs).
  bool take_set_middle(uint8_t& servo) {
    if (pending_middle_ < 0) return false;
    servo = static_cast<uint8_t>(pending_middle_);
    pending_middle_ = -1;
    return true;
  }

  BoardState state() const { return state_; }
  uint16_t faults() const { return faults_; }
  const BoardConfig& config() const { return cfg_; }

 private:
  size_t nack(const Header& h, NackReason why, uint8_t* reply, size_t cap);
  void hold(uint16_t why);
  uint16_t active_causes() const;

  BoardConfig cfg_;
  BoardState state_ = BoardState::kDisabled;
  uint16_t faults_ = 0;
  uint16_t goals_[kMaxServos] = {};
  bool goals_dirty_ = false;
  ServoTelemetry last_[kMaxServos] = {};
  uint8_t misses_[kMaxServos] = {};
  // Per servo: consecutive valid readings too hot / too low, and whether one was in range yet.
  uint8_t hot_[kMaxServos] = {}, low_[kMaxServos] = {};
  bool hot_ok_[kMaxServos] = {}, low_ok_[kMaxServos] = {};
  bool slow_tripped(uint8_t in_a_row, bool seen_ok) const;
  bool have_readings_ = false;
  bool soft_stop_ = false;
  uint16_t last_seq_ = 0;
  bool have_seq_ = false;
  uint32_t last_command_ms_ = 0;
  uint16_t tx_seq_ = 0;
  int pending_middle_ = -1;
};

}  // namespace racp
