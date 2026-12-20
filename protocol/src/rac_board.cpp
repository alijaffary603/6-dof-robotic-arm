#include "rac_board.h"

namespace racp {

BoardLogic::BoardLogic(const BoardConfig& config) : cfg_(config) {
  if (cfg_.count > kMaxServos) cfg_.count = kMaxServos;
  if (!cfg_.calibrated) faults_ |= board_fault::kUncalibrated;
}

size_t BoardLogic::nack(const Header& h, NackReason why, uint8_t* reply, size_t cap) {
  Header out;
  out.type = MsgType::kNack;
  out.seq = tx_seq_++;
  NackMsg m;
  m.rejected = h.type;
  m.reason = why;
  m.seq = h.seq;
  return encode_nack(out, m, reply, cap);
}

void BoardLogic::hold(uint16_t why) {
  faults_ |= why;
  if (state_ == BoardState::kFollowing) state_ = BoardState::kHolding;  // keep the last goals: no jump
}

// Conditions that keep the board from following, re-checked every cycle.
uint16_t BoardLogic::active_causes() const {
  uint16_t causes = 0;
  if (soft_stop_) causes |= board_fault::kSoftStop;
  for (uint8_t i = 0; i < cfg_.count; ++i) {
    if (misses_[i] >= cfg_.missing_cycles) causes |= board_fault::kServoMissing;
    if (!(last_[i].flags & kServoValid)) continue;
    if (slow_tripped(low_[i], low_ok_[i])) causes |= board_fault::kUnderVoltage;
    if (slow_tripped(hot_[i], hot_ok_[i])) causes |= board_fault::kOverTemperature;
  }
  return causes;
}

size_t BoardLogic::on_frame(const uint8_t* payload, size_t n, uint32_t now_ms, uint8_t* reply, size_t cap) {
  Header h;
  if (!parse_header(payload, n, h)) return 0;
  if (h.version != kVersion) return nack(h, NackReason::kBadVersion, reply, cap);

  switch (h.type) {
    case MsgType::kHello: {
      if (n != kHeaderSize + kCrcSize) return nack(h, NackReason::kBadLength, reply, cap);
      Header out;
      out.type = MsgType::kInfo;
      out.seq = tx_seq_++;
      InfoMsg info;
      info.firmware_major = cfg_.firmware_major;
      info.firmware_minor = cfg_.firmware_minor;
      info.calibrated = cfg_.calibrated ? 1 : 0;
      info.config_hash = cfg_.config_hash;
      info.count = cfg_.count;
      for (uint8_t i = 0; i < cfg_.count; ++i) info.ids[i] = cfg_.ids[i];
      return encode_info(out, info, reply, cap);
    }

    case MsgType::kEnable: {
      if (n != kHeaderSize + kCrcSize) return nack(h, NackReason::kBadLength, reply, cap);
      if (state_ != BoardState::kDisabled) return 0;  // already on
      bool all_answered = have_readings_;
      for (uint8_t i = 0; i < cfg_.count; ++i) all_answered = all_answered && (last_[i].flags & kServoValid);
      if (!cfg_.calibrated || !all_answered || active_causes() != 0) {
        return nack(h, NackReason::kNotAllowed, reply, cap);
      }
      for (uint8_t i = 0; i < cfg_.count; ++i) goals_[i] = last_[i].position;  // hold right here
      goals_dirty_ = true;
      faults_ &= static_cast<uint16_t>(~(board_fault::kWatchdog | board_fault::kClamped));
      state_ = BoardState::kFollowing;
      last_command_ms_ = now_ms;
      last_seq_ = h.seq;
      have_seq_ = true;
      return 0;
    }

    case MsgType::kDisable:
      if (n != kHeaderSize + kCrcSize) return nack(h, NackReason::kBadLength, reply, cap);
      state_ = BoardState::kDisabled;
      return 0;

    case MsgType::kClearFault: {
      if (n != kHeaderSize + kCrcSize) return nack(h, NackReason::kBadLength, reply, cap);
      if (state_ != BoardState::kHolding) return 0;
      if (active_causes() != 0) return nack(h, NackReason::kNotAllowed, reply, cap);
      faults_ &= static_cast<uint16_t>(~(board_fault::kWatchdog | board_fault::kSoftStop | board_fault::kClamped |
                                         board_fault::kServoMissing | board_fault::kUnderVoltage |
                                         board_fault::kOverTemperature));
      state_ = BoardState::kFollowing;
      last_command_ms_ = now_ms;
      return 0;
    }

    case MsgType::kSetMiddle: {
      SetMiddleMsg m;
      if (!parse_set_middle(payload, n, m) || m.servo >= cfg_.count) return nack(h, NackReason::kBadLength, reply, cap);
      if (state_ != BoardState::kDisabled) return nack(h, NackReason::kNotAllowed, reply, cap);  // torque off only
      pending_middle_ = m.servo;
      return 0;
    }

    case MsgType::kPositions: {
      PositionsMsg m;
      if (!parse_positions(payload, n, m)) return nack(h, NackReason::kBadLength, reply, cap);
      if (m.count != cfg_.count) return nack(h, NackReason::kWrongCount, reply, cap);
      if (state_ != BoardState::kFollowing) return nack(h, NackReason::kNotAllowed, reply, cap);
      if (have_seq_ && !seq_newer(h.seq, last_seq_)) return 0;  // duplicate or late: ignore
      last_seq_ = h.seq;
      have_seq_ = true;
      for (uint8_t i = 0; i < cfg_.count; ++i) {
        uint16_t g = m.goal[i];
        if (g < cfg_.min_raw[i]) {
          g = cfg_.min_raw[i];
          faults_ |= board_fault::kClamped;
        } else if (g > cfg_.max_raw[i]) {
          g = cfg_.max_raw[i];
          faults_ |= board_fault::kClamped;
        }
        goals_[i] = g;
      }
      goals_dirty_ = true;
      last_command_ms_ = now_ms;
      return 0;
    }

    default:
      return nack(h, NackReason::kUnknownType, reply, cap);
  }
}

bool BoardLogic::slow_tripped(uint8_t in_a_row, bool seen_ok) const {
  const uint8_t persist = cfg_.slow_fault_cycles > 1 ? cfg_.slow_fault_cycles : 1;
  return in_a_row >= persist || (in_a_row > 0 && !seen_ok);
}

void BoardLogic::on_cycle(const ServoTelemetry* readings, uint8_t count, bool soft_stop, uint32_t now_ms) {
  soft_stop_ = soft_stop;
  for (uint8_t i = 0; i < cfg_.count && i < count; ++i) {
    if (readings[i].flags & kServoValid) {
      last_[i] = readings[i];
      misses_[i] = 0;
      const bool hot = readings[i].temperature_c > cfg_.max_temperature_c;
      const bool low = readings[i].voltage_dv < cfg_.min_voltage_dv;
      hot_[i] = hot ? static_cast<uint8_t>(hot_[i] < 255 ? hot_[i] + 1 : 255) : 0;
      low_[i] = low ? static_cast<uint8_t>(low_[i] < 255 ? low_[i] + 1 : 255) : 0;
      hot_ok_[i] = hot_ok_[i] || !hot;
      low_ok_[i] = low_ok_[i] || !low;
    } else {
      last_[i].flags = static_cast<uint8_t>(last_[i].flags & ~kServoValid);
      if (misses_[i] < 255) ++misses_[i];
    }
  }
  have_readings_ = true;

  if (state_ == BoardState::kFollowing) {
    if (now_ms - last_command_ms_ > cfg_.watchdog_ms) hold(board_fault::kWatchdog);
    const uint16_t causes = active_causes();
    if (causes != 0) hold(causes);
  }
}

size_t BoardLogic::telemetry(uint8_t* out, size_t cap, uint32_t stamp_us, uint16_t loop_us_max, uint16_t rx_errors) {
  Header h;
  h.type = MsgType::kTelemetry;
  h.seq = tx_seq_++;
  h.stamp_us = stamp_us;
  TelemetryMsg t;
  t.state = state_;
  t.board_faults = static_cast<uint16_t>(faults_ | active_causes());
  t.soft_stop = soft_stop_ ? 1 : 0;
  t.last_seq = last_seq_;
  t.loop_us_max = loop_us_max;
  t.rx_errors = rx_errors;
  t.count = cfg_.count;
  for (uint8_t i = 0; i < cfg_.count; ++i) {
    t.servo[i] = last_[i];
    if (misses_[i] > 0) t.servo[i].flags = static_cast<uint8_t>(t.servo[i].flags & ~kServoValid);
    if (torque_wanted()) {
      t.servo[i].flags |= kServoTorque;
    } else {
      t.servo[i].flags = static_cast<uint8_t>(t.servo[i].flags & ~kServoTorque);
    }
  }
  return encode_telemetry(h, t, out, cap);
}

}  // namespace racp
