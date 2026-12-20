#include "rac/fault_monitor.hpp"

#include <cmath>
#include <stdexcept>

namespace rac {

namespace fault {

const char* name(std::uint32_t bit) {
  switch (bit) {
    case kNonFinite: return "non_finite";
    case kStale: return "stale";
    case kMissingServo: return "missing_servo";
    case kJump: return "jump";
    case kOutOfRange: return "out_of_range";
    case kTracking: return "tracking";
    case kOverTemperature: return "over_temperature";
    case kOverCurrent: return "over_current";
    case kUnderVoltage: return "under_voltage";
    case kOverVoltage: return "over_voltage";
    case kServoError: return "servo_error";
    case kCommandTimeout: return "command_timeout";
    case kSoftStop: return "soft_stop";
    default: return "unknown";
  }
}

std::string describe(std::uint32_t mask) {
  std::string out;
  for (int i = 0; i < 32; ++i) {
    const std::uint32_t bit = 1u << i;
    if ((mask & bit) == 0) continue;
    if (!out.empty()) out += ", ";
    out += name(bit);
  }
  return out;
}

}  // namespace fault

namespace {
bool finite(const ServoReading& r) {
  return std::isfinite(r.position) && std::isfinite(r.velocity) && std::isfinite(r.load) &&
         std::isfinite(r.temperature_c) && std::isfinite(r.voltage_v) && std::isfinite(r.current_a);
}
}  // namespace

FaultMonitor::FaultMonitor(const FaultLimits& limits, const JointVector& lower, const JointVector& upper)
    : limits_(limits), lower_(lower), upper_(upper) {
  if (lower.size() != upper.size() || lower.size() == 0 || lower.size() > kMaxDof) {
    throw std::invalid_argument("FaultMonitor: lower and upper limits must have the same size (1..kMaxDof)");
  }
}

void FaultMonitor::reset() {
  have_previous_ = false;
  misses_.fill(0);
  hot_.fill(Slow{});
  low_.fill(Slow{});
  high_.fill(Slow{});
}

bool FaultMonitor::Slow::update(bool out_of_range) {
  in_a_row = out_of_range ? in_a_row + 1 : 0;
  if (!out_of_range) seen_ok = true;
  return out_of_range;
}

FaultReport FaultMonitor::check(const Measurement& m, const JointVector* q_reference, double now) {
  FaultReport r;
  const int n = static_cast<int>(lower_.size());
  auto flag = [&r](int joint, std::uint32_t bit) {
    r.mask |= bit;
    if (joint >= 0) r.per_joint[static_cast<std::size_t>(joint)] |= bit;
  };

  if (m.dof != n) {
    flag(-1, fault::kMissingServo);
    return r;
  }
  if (!std::isfinite(m.stamp) || now - m.stamp > limits_.stale_after) flag(-1, fault::kStale);

  const bool fresh = !have_previous_ || m.stamp > previous_.stamp;
  const double dt = have_previous_ ? m.stamp - previous_.stamp : 0.0;

  for (int i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>(i);
    const ServoReading& s = m.joints[k];

    if (fresh) misses_[k] = s.valid ? 0 : misses_[k] + 1;
    if (misses_[k] >= limits_.missing_cycles) flag(i, fault::kMissingServo);
    if (!s.valid) continue;  // nothing else to check without a reading

    if (!finite(s)) {
      flag(i, fault::kNonFinite);
      continue;
    }
    if (s.position < lower_[i] - limits_.range_margin || s.position > upper_[i] + limits_.range_margin) {
      flag(i, fault::kOutOfRange);
    }
    const ServoReading& p = previous_.joints[k];
    if (have_previous_ && fresh && p.valid && dt > 0.0 &&
        std::abs(s.position - p.position) > limits_.max_plausible_speed * dt + limits_.jump_tolerance) {
      flag(i, fault::kJump);
    }
    if (q_reference != nullptr && std::abs(s.position - (*q_reference)[i]) > limits_.max_tracking_error) {
      flag(i, fault::kTracking);
    }
    if (fresh) {  // slow quantities: count readings in a row, so a single garbled reply doesn't trip a fault
      hot_[k].update(s.temperature_c > limits_.max_temperature_c);
      low_[k].update(s.voltage_v < limits_.min_voltage_v);
      high_[k].update(s.voltage_v > limits_.max_voltage_v);
    }
    const int persist = limits_.slow_fault_cycles > 1 ? limits_.slow_fault_cycles : 1;
    if (hot_[k].tripped(persist)) flag(i, fault::kOverTemperature);
    if (std::abs(s.current_a) > limits_.max_current_a) flag(i, fault::kOverCurrent);
    if (low_[k].tripped(persist)) flag(i, fault::kUnderVoltage);
    if (high_[k].tripped(persist)) flag(i, fault::kOverVoltage);
    if ((s.status & limits_.servo_status_mask) != 0) flag(i, fault::kServoError);
  }

  if (fresh) {
    previous_ = m;
    have_previous_ = true;
  }
  return r;
}

}  // namespace rac
