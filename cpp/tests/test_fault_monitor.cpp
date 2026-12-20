#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "rac/fault_monitor.hpp"

namespace rac {
namespace {

constexpr int kDof = 5;

class FaultMonitorTest : public ::testing::Test {
 protected:
  FaultMonitorTest() : monitor(limits, JointVector::Constant(kDof, -1.5), JointVector::Constant(kDof, 1.5)) {}

  // A healthy reading at time t.
  Measurement healthy(double t, double q = 0.2) const {
    Measurement m;
    m.stamp = t;
    m.dof = kDof;
    for (int i = 0; i < kDof; ++i) {
      ServoReading& s = m.joints[static_cast<std::size_t>(i)];
      s.position = q;
      s.temperature_c = 35.0;
      s.voltage_v = 12.0;
      s.current_a = 0.3;
      s.valid = true;
    }
    return m;
  }

  ServoReading& joint(Measurement& m, int i) { return m.joints[static_cast<std::size_t>(i)]; }

  FaultLimits limits{};
  FaultMonitor monitor;
};

TEST_F(FaultMonitorTest, HealthyReadingsRaiseNothing) {
  for (int k = 0; k < 10; ++k) {
    const double t = 0.01 * k;
    EXPECT_FALSE(monitor.check(healthy(t), nullptr, t + 0.002).any()) << k;
  }
}

TEST_F(FaultMonitorTest, NaNIsCaughtAndBlamesTheRightJoint) {
  Measurement m = healthy(0.0);
  joint(m, 3).position = std::numeric_limits<double>::quiet_NaN();
  const FaultReport r = monitor.check(m, nullptr, 0.0);
  EXPECT_EQ(r.mask, fault::kNonFinite);
  EXPECT_EQ(r.per_joint[3], fault::kNonFinite);
  EXPECT_EQ(r.per_joint[2], 0u);
}

TEST_F(FaultMonitorTest, InfinityInTemperatureIsCaught) {
  Measurement m = healthy(0.0);
  joint(m, 0).temperature_c = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(monitor.check(m, nullptr, 0.0).mask & fault::kNonFinite);
}

TEST_F(FaultMonitorTest, StaleMeasurementIsCaught) {
  EXPECT_FALSE(monitor.check(healthy(1.0), nullptr, 1.0 + 0.9 * limits.stale_after).any());
  EXPECT_EQ(monitor.check(healthy(1.0), nullptr, 1.0 + 1.1 * limits.stale_after).mask, fault::kStale);
}

TEST_F(FaultMonitorTest, NeverReadIsStale) {
  Measurement m = healthy(0.0);
  m.stamp = -std::numeric_limits<double>::infinity();
  EXPECT_TRUE(monitor.check(m, nullptr, 0.0).mask & fault::kStale);
}

TEST_F(FaultMonitorTest, OneDroppedReplyIsToleratedButAMissingServoIsNot) {
  double t = 0.0;
  for (int k = 0; k < limits.missing_cycles - 1; ++k, t += 0.01) {
    Measurement m = healthy(t);
    joint(m, 1).valid = false;
    EXPECT_FALSE(monitor.check(m, nullptr, t).any()) << "miss " << k + 1;
  }
  Measurement m = healthy(t);
  joint(m, 1).valid = false;
  const FaultReport r = monitor.check(m, nullptr, t);
  EXPECT_EQ(r.mask, fault::kMissingServo);
  EXPECT_EQ(r.per_joint[1], fault::kMissingServo);
}

TEST_F(FaultMonitorTest, AnAnswerResetsTheMissCount) {
  double t = 0.0;
  for (int k = 0; k < 10; ++k, t += 0.01) {
    Measurement m = healthy(t);
    joint(m, 1).valid = (k % 2 == 0);  // every other reply lost: flaky, but never 3 in a row
    EXPECT_FALSE(monitor.check(m, nullptr, t).any()) << k;
  }
}

TEST_F(FaultMonitorTest, RereadingTheSameMeasurementDoesNotCountExtraMisses) {
  Measurement m = healthy(0.0);
  joint(m, 2).valid = false;
  for (int k = 0; k < 10; ++k) EXPECT_FALSE(monitor.check(m, nullptr, 0.0).mask & fault::kMissingServo);
}

TEST_F(FaultMonitorTest, WrongNumberOfServosIsMissingServo) {
  Measurement m = healthy(0.0);
  m.dof = kDof - 1;
  EXPECT_EQ(monitor.check(m, nullptr, 0.0).mask, fault::kMissingServo);
}

TEST_F(FaultMonitorTest, ImpossibleJumpIsCaughtButFastRealMotionIsNot) {
  monitor.check(healthy(0.00, 0.0), nullptr, 0.00);
  // 5 rad/s for 10 ms: fast but real (limit 10 rad/s).
  EXPECT_FALSE(monitor.check(healthy(0.01, 0.05), nullptr, 0.01).any());
  // 1 rad in 10 ms = 100 rad/s: a glitch.
  const FaultReport r = monitor.check(healthy(0.02, 1.05), nullptr, 0.02);
  EXPECT_TRUE(r.mask & fault::kJump);
}

TEST_F(FaultMonitorTest, ReadingFarOutsideTheJointLimitsIsImplausible) {
  Measurement m = healthy(0.0);
  joint(m, 4).position = 1.5 + limits.range_margin * 0.5;  // a little past the limit: possible
  EXPECT_FALSE(monitor.check(m, nullptr, 0.0).any());
  FaultMonitor fresh(limits, JointVector::Constant(kDof, -1.5), JointVector::Constant(kDof, 1.5));
  joint(m, 4).position = 1.5 + limits.range_margin * 2.0;
  EXPECT_EQ(fresh.check(m, nullptr, 0.0).per_joint[4], fault::kOutOfRange);
}

TEST_F(FaultMonitorTest, BlockedArmIsATrackingFault) {
  JointVector ref = JointVector::Constant(kDof, 0.2);
  EXPECT_FALSE(monitor.check(healthy(0.0), &ref, 0.0).any());
  ref[2] += 1.2 * limits.max_tracking_error;
  const FaultReport r = monitor.check(healthy(0.01), &ref, 0.01);
  EXPECT_EQ(r.mask, fault::kTracking);
  EXPECT_EQ(r.per_joint[2], fault::kTracking);
}

TEST_F(FaultMonitorTest, ServoHealthLimits) {
  struct Case {
    void (*mutate)(ServoReading&);
    std::uint32_t expected;
  };
  const Case cases[] = {
      {[](ServoReading& s) { s.temperature_c = 70.0; }, fault::kOverTemperature},
      {[](ServoReading& s) { s.current_a = 2.5; }, fault::kOverCurrent},
      {[](ServoReading& s) { s.current_a = -2.5; }, fault::kOverCurrent},
      {[](ServoReading& s) { s.voltage_v = 10.0; }, fault::kUnderVoltage},
      {[](ServoReading& s) { s.voltage_v = 13.5; }, fault::kOverVoltage},
      {[](ServoReading& s) { s.status = 0x04; }, fault::kServoError},
  };
  for (const Case& c : cases) {  // out of range from the very first reading: counts at once
    FaultMonitor fresh(limits, JointVector::Constant(kDof, -1.5), JointVector::Constant(kDof, 1.5));
    Measurement m = healthy(0.0);
    c.mutate(joint(m, 0));
    EXPECT_EQ(fresh.check(m, nullptr, 0.0).mask, c.expected) << fault::name(c.expected);
  }
}

TEST_F(FaultMonitorTest, OneGarbledTemperatureOrVoltageReadingIsNotAFault) {
  // On the real arm a single bad reply read over 65 C from servos sitting at 30 C, and stopped the arm.
  double t = 0.0;
  EXPECT_FALSE(monitor.check(healthy(t), nullptr, t).any());  // good readings first
  t += 0.01;
  for (int glitch = 0; glitch < 3; ++glitch) {
    Measurement m = healthy(t);
    joint(m, 1).temperature_c = 120.0;
    joint(m, 2).voltage_v = 3.0;
    joint(m, 3).voltage_v = 20.0;
    EXPECT_FALSE(monitor.check(m, nullptr, t).any()) << "glitch " << glitch;
    t += 0.01;
    EXPECT_FALSE(monitor.check(healthy(t), nullptr, t).any());  // a good reading in between resets the count
    t += 0.01;
  }
}

TEST_F(FaultMonitorTest, TemperatureOrVoltageOutOfRangeForSeveralReadingsIsAFault) {
  EXPECT_FALSE(monitor.check(healthy(0.0), nullptr, 0.0).any());
  double t = 0.01;
  for (int k = 1; k <= limits.slow_fault_cycles; ++k, t += 0.01) {
    Measurement m = healthy(t);
    joint(m, 4).temperature_c = 70.0;
    const FaultReport r = monitor.check(m, nullptr, t);
    EXPECT_EQ(r.mask, k < limits.slow_fault_cycles ? 0u : fault::kOverTemperature) << "reading " << k;
  }
  // The same measurement checked again (no new reading) doesn't count twice.
  FaultMonitor other(limits, JointVector::Constant(kDof, -1.5), JointVector::Constant(kDof, 1.5));
  EXPECT_FALSE(other.check(healthy(0.5), nullptr, 0.5).any());
  Measurement same = healthy(1.0);
  joint(same, 0).voltage_v = 9.0;
  for (int k = 0; k < 2 * limits.slow_fault_cycles; ++k) EXPECT_FALSE(other.check(same, nullptr, 1.0).any());
}

TEST_F(FaultMonitorTest, FlatBatteryFromTheStartCountsAtOnceSoEnablingIsRefused) {
  Measurement m = healthy(0.0);
  for (int i = 0; i < kDof; ++i) joint(m, i).voltage_v = 9.0;
  EXPECT_TRUE(monitor.check(m, nullptr, 0.0).mask & fault::kUnderVoltage);
  monitor.reset();  // after a reset it has no good reading again
  EXPECT_TRUE(monitor.check(healthy(0.01), nullptr, 0.01).mask == 0u);
}

TEST_F(FaultMonitorTest, SlowFaultCyclesOfOneCountsTheFirstReading) {
  limits.slow_fault_cycles = 1;
  FaultMonitor immediate(limits, JointVector::Constant(kDof, -1.5), JointVector::Constant(kDof, 1.5));
  Measurement m = healthy(0.0);
  joint(m, 0).temperature_c = 70.0;
  EXPECT_EQ(immediate.check(m, nullptr, 0.0).mask, fault::kOverTemperature);
}

TEST_F(FaultMonitorTest, ServoStatusBitsCanBeMasked) {
  limits.servo_status_mask = 0x01;
  FaultMonitor masked(limits, JointVector::Constant(kDof, -1.5), JointVector::Constant(kDof, 1.5));
  Measurement m = healthy(0.0);
  joint(m, 0).status = 0x04;
  EXPECT_FALSE(masked.check(m, nullptr, 0.0).any());
}

TEST(FaultNames, DescribeListsEveryBit) {
  EXPECT_EQ(fault::describe(fault::kStale | fault::kOverTemperature), "stale, over_temperature");
  EXPECT_EQ(fault::describe(0), "");
  for (int i = 0; i < fault::kCount; ++i) EXPECT_STRNE(fault::name(1u << i), "unknown") << i;
}

}  // namespace
}  // namespace rac
