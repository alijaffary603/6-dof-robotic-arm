#include "rac/esp32_hardware.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace rac {

namespace {
constexpr double kTicksPerRad = 4096.0 / (2.0 * std::numbers::pi);
constexpr double kCurrentAPerCount = 0.0065;  // ST3215 current register (vendor docs; check on hardware)
constexpr double kResendS = 0.2;
}  // namespace

Esp32Hardware::Esp32Hardware(const std::string& port, int baud, std::vector<ServoCalibration> joints,
                             double connect_timeout, bool gripper)
    : link_(port, baud), cal_(std::move(joints)), gripper_(gripper) {
  if (cal_.empty() || cal_.size() + 1 > racp::kMaxServos) throw std::invalid_argument("bad number of joints");
  goals_.reserve(racp::kMaxServos);
  // Opening the port may reset the ESP32 (USB auto-reset), so keep saying hello.
  const double end = BoardLink::now() + connect_timeout;
  double next_hello = 0.0;
  while (BoardLink::now() < end) {
    if (BoardLink::now() >= next_hello) {
      link_.hello();
      next_hello = BoardLink::now() + 0.25;
    }
    link_.poll(20);
    if (link_.info() && link_.telemetry()) {
      info_ = *link_.info();
      const std::size_t expected = cal_.size() + (gripper_ ? 1 : 0);
      if (info_.count != expected) {
        throw std::runtime_error("the board drives " + std::to_string(info_.count) + " servos, expected " +
                                 std::to_string(expected) + (gripper_ ? " (joints + gripper)" : " (joints)"));
      }
      return;
    }
  }
  throw std::runtime_error("no answer from the board on " + port);
}

bool Esp32Hardware::read(double /*now*/, Reading& out) {
  link_.poll(0);
  if (!link_.telemetry()) return false;
  const BoardTelemetry& t = *link_.telemetry();
  const racp::TelemetryMsg& m = t.msg;
  const auto n = static_cast<int>(cal_.size());
  Measurement& meas = out.measurement;
  meas.stamp = t.received_at;
  meas.dof = n;
  bool torque = m.state != racp::BoardState::kDisabled;
  for (int i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>(i);
    const racp::ServoTelemetry& s = m.servo[k];
    ServoReading& r = meas.joints[k];
    r.position = cal_[k].direction * (static_cast<double>(s.position) - cal_[k].zero_raw) / kTicksPerRad;
    r.velocity = cal_[k].direction * static_cast<double>(s.speed) / kTicksPerRad;
    r.load = static_cast<double>(s.load) / 1000.0;
    r.temperature_c = s.temperature_c;
    r.voltage_v = s.voltage_dv / 10.0;
    r.current_a = s.current_raw * kCurrentAPerCount;
    r.status = s.status;
    r.valid = (s.flags & racp::kServoValid) != 0;
    torque = torque && (s.flags & racp::kServoTorque);
  }
  if (gripper_ && !have_gripper_ && (m.servo[cal_.size()].flags & racp::kServoValid)) {
    gripper_raw_ = m.servo[cal_.size()].position;  // hold the gripper where it is
    have_gripper_ = true;
  }
  out.torque_on = torque;
  out.estop = false;  // the power-cut e-stop shows up as missing servos / under-voltage
  std::uint32_t extra = (m.soft_stop != 0) ? fault::kSoftStop : 0u;
  if (m.state == racp::BoardState::kHolding) {
    std::uint32_t mapped = 0;
    if (m.board_faults & racp::board_fault::kWatchdog) mapped |= fault::kCommandTimeout;
    if (m.board_faults & racp::board_fault::kSoftStop) mapped |= fault::kSoftStop;
    if (m.board_faults & racp::board_fault::kServoMissing) mapped |= fault::kMissingServo;
    if (m.board_faults & racp::board_fault::kUnderVoltage) mapped |= fault::kUnderVoltage;
    if (m.board_faults & racp::board_fault::kOverTemperature) mapped |= fault::kOverTemperature;
    extra |= mapped != 0 ? mapped : fault::kServoError;
  }
  out.extra_faults = extra;
  return true;
}

void Esp32Hardware::write(const JointVector& q, bool torque) {
  if (!link_.telemetry()) return;
  const racp::BoardState state = link_.telemetry()->msg.state;
  const bool is_on = state != racp::BoardState::kDisabled;
  const double now = BoardLink::now();
  if (torque != is_on && (torque != want_torque_ || now - last_torque_send_ > kResendS)) {
    if (torque) {
      link_.enable();
    } else {
      link_.disable();
    }
    last_torque_send_ = now;
  }
  want_torque_ = torque;
  if (state != racp::BoardState::kFollowing || (gripper_ && !have_gripper_)) return;  // the board would refuse it
  goals_.clear();
  for (std::size_t i = 0; i < cal_.size(); ++i) {
    const double raw = cal_[i].zero_raw + cal_[i].direction * q[static_cast<Eigen::Index>(i)] * kTicksPerRad;
    goals_.push_back(static_cast<std::uint16_t>(std::clamp(std::lround(raw), 0L, 4095L)));
  }
  if (gripper_) goals_.push_back(gripper_raw_);
  link_.send_positions(goals_);
}

}  // namespace rac
