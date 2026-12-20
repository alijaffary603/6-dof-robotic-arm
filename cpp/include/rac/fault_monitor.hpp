#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>

#include "rac/types.hpp"

namespace rac {

/// One servo's reading, already converted to the joint frame (radians) by calibration.
struct ServoReading {
  double position = 0.0;       ///< rad
  double velocity = 0.0;       ///< rad/s
  double load = 0.0;           ///< fraction of maximum drive, -1..1
  double temperature_c = 0.0;  ///< deg C
  double voltage_v = 0.0;      ///< supply voltage at the servo
  double current_a = 0.0;      ///< A
  std::uint8_t status = 0;     ///< the servo's own error flags (ST3215 register 65)
  bool valid = false;          ///< the servo answered this cycle
};

/// Everything read from the arm in one cycle. Fixed capacity: no allocation in the loop.
struct Measurement {
  double stamp = -std::numeric_limits<double>::infinity();  ///< s, when it was read
  int dof = 0;
  std::array<ServoReading, kMaxDof> joints{};
};

/// One bit per fault kind. A FaultReport says which kinds are active, overall and per joint.
namespace fault {
inline constexpr std::uint32_t kNonFinite = 1u << 0;        ///< NaN or infinity in a reading
inline constexpr std::uint32_t kStale = 1u << 1;            ///< no fresh measurement for too long
inline constexpr std::uint32_t kMissingServo = 1u << 2;     ///< a servo stopped answering
inline constexpr std::uint32_t kJump = 1u << 3;             ///< position changed faster than physically possible
inline constexpr std::uint32_t kOutOfRange = 1u << 4;       ///< position well outside the joint limits
inline constexpr std::uint32_t kTracking = 1u << 5;         ///< arm far from where it was commanded (blocked?)
inline constexpr std::uint32_t kOverTemperature = 1u << 6;  ///< servo too hot
inline constexpr std::uint32_t kOverCurrent = 1u << 7;      ///< servo drawing too much current
inline constexpr std::uint32_t kUnderVoltage = 1u << 8;     ///< battery low (or e-stop cut the power)
inline constexpr std::uint32_t kOverVoltage = 1u << 9;      ///< supply above the servos' rating
inline constexpr std::uint32_t kServoError = 1u << 10;      ///< the servo flagged an error itself
inline constexpr std::uint32_t kCommandTimeout = 1u << 11;  ///< commands stopped arriving (set by the caller)
inline constexpr std::uint32_t kSoftStop = 1u << 12;        ///< soft-stop button: hold position (set by the caller)
inline constexpr int kCount = 13;
const char* name(std::uint32_t bit);
/// "stale, over_temperature" etc. Allocates: for logs and UIs, not the control loop.
std::string describe(std::uint32_t mask);
}  // namespace fault

struct FaultLimits {
  double stale_after = 0.1;             ///< s without a new measurement
  int missing_cycles = 3;               ///< consecutive unanswered reads before a servo counts as missing
  double max_plausible_speed = 10.0;    ///< rad/s; faster than this between two readings is a sensor glitch
  double jump_tolerance = 0.01;         ///< rad added to the jump threshold (encoder noise, quantization)
  double range_margin = 0.17;           ///< rad beyond a joint limit before a reading counts as implausible
  double max_tracking_error = 0.1745;   ///< rad between reference and measurement
  double max_temperature_c = 65.0;
  double max_current_a = 2.0;
  double min_voltage_v = 10.5;
  double max_voltage_v = 12.9;
  /// Temperature and voltage change slowly, so once a servo has given a good reading they must be out of range
  /// this many fresh readings in a row before they count: one garbled reply (seen on the real arm) is not a
  /// fault. 5 readings at 50 Hz is 0.1 s. Out of range before any good reading (a flat battery at startup) still
  /// counts at once, so enabling is refused. Current, status bits and positions always count at once.
  int slow_fault_cycles = 5;
  std::uint8_t servo_status_mask = 0xFF;  ///< which status bits count as errors (verify on hardware)
};

struct FaultReport {
  std::uint32_t mask = 0;
  std::array<std::uint32_t, kMaxDof> per_joint{};
  bool any() const { return mask != 0; }
};

/// Checks every measurement for the ways a real arm goes wrong. Pure logic: no I/O, no clock
/// (the caller passes `now`), no allocation in check().
class FaultMonitor {
 public:
  FaultMonitor(const FaultLimits& limits, const JointVector& lower, const JointVector& upper);

  /// q_reference: the joint reference the arm is supposed to be at, or nullptr to skip tracking.
  FaultReport check(const Measurement& m, const JointVector* q_reference, double now);
  void reset();

  const FaultLimits& limits() const { return limits_; }

 private:
  FaultLimits limits_;
  JointVector lower_, upper_;
  Measurement previous_{};
  bool have_previous_ = false;
  std::array<int, kMaxDof> misses_{};
  // Per joint, for temperature / low voltage / high voltage (see FaultLimits::slow_fault_cycles).
  struct Slow {
    int in_a_row = 0;      ///< consecutive fresh readings out of range
    bool seen_ok = false;  ///< has a fresh reading been in range yet
    bool update(bool out_of_range);  ///< count one fresh reading
    bool tripped(int persist) const { return in_a_row >= persist || (in_a_row > 0 && !seen_ok); }
  };
  std::array<Slow, kMaxDof> hot_{}, low_{}, high_{};
};

}  // namespace rac
