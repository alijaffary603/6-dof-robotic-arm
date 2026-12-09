// rac::ControlCore on its own (the Python tests drive it end to end on the simulated CAD arm).

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "rac/control_core.hpp"
#include "test_arm.hpp"

namespace rac {
namespace {

using test::deg;

struct CoreTest : ::testing::Test {
  ArmModel arm = test::placeholder_arm();
  CoreConfig cfg = [] {
    CoreConfig c;
    c.max_velocity = JointVector::Constant(6, 1.57);
    c.max_acceleration = JointVector::Constant(6, 6.28);
    c.max_jerk = JointVector::Constant(6, 62.8);
    return c;
  }();
  ControlCore core{arm, cfg};
  double now = 0.0;

  Measurement healthy(const JointVector& q) const {
    Measurement m;
    m.stamp = now;
    m.dof = 6;
    for (int i = 0; i < 6; ++i) {
      ServoReading& s = m.joints[static_cast<std::size_t>(i)];
      s.position = q[i];
      s.temperature_c = 30;
      s.voltage_v = 12;
      s.valid = true;
    }
    return m;
  }

  // One tick with the arm exactly where it was commanded (an ideal servo); returns the output.
  CoreOutput tick(const JointVector& arm_q, const JointVector* target, bool torque_on = true) {
    const BeginResult b = core.begin(now, healthy(arm_q), 0, torque_on, false);
    const CoreOutput out = core.finish(b.task_should_propose ? target : nullptr, nullptr, now, 0.0);
    now += cfg.dt;
    return out;
  }
};

TEST_F(CoreTest, DisabledFollowsTheArmWithTorqueOff) {
  JointVector q = test::home();
  q[1] += deg(5);  // someone moved it by hand
  const CoreOutput out = tick(q, nullptr, /*torque_on=*/false);
  EXPECT_FALSE(out.torque);
  EXPECT_EQ(out.state, RobotState::kDisabled);
  EXPECT_TRUE(core.reference().isApprox(q));
}

TEST_F(CoreTest, EnableHoldsWhereTheArmIsThenStartMovesSmoothlyTowardTheTarget) {
  const JointVector q0 = test::home();
  core.request(RobotEvent::kEnable);
  CoreOutput out = tick(q0, nullptr);
  EXPECT_EQ(out.state, RobotState::kReady);
  EXPECT_TRUE(out.q_command.isApprox(q0));

  core.request(RobotEvent::kStart);
  JointVector target = q0;
  target[0] += deg(30);
  JointVector q = q0, prev_v = JointVector::Zero(6);
  for (int k = 0; k < 150; ++k) {
    out = tick(q, &target);
    const JointVector v = (out.q_command - q) / cfg.dt;
    EXPECT_LE(v.cwiseAbs().maxCoeff(), 1.57 + 1e-9);
    EXPECT_LE(((v - prev_v) / cfg.dt).cwiseAbs().maxCoeff(), 6.28 * (1 + 1e-6) + 1e-9);
    prev_v = v;
    q = out.q_command;  // ideal servo
  }
  EXPECT_EQ(out.state, RobotState::kActive);
  EXPECT_NEAR(q[0], target[0], 0.01);  // shield slows it near nobody (blind crawl), so within 2 s: close
}

TEST_F(CoreTest, AFaultStopsRightThereAndTheTaskIsNotAsked) {
  core.request(RobotEvent::kEnable);
  core.request(RobotEvent::kStart);
  JointVector q = test::home();
  JointVector target = q;
  target[0] += deg(30);
  for (int k = 0; k < 20; ++k) q = tick(q, &target).q_command;
  Measurement bad = healthy(q);
  bad.joints[2].position = std::numeric_limits<double>::quiet_NaN();
  const BeginResult b = core.begin(now, bad, 0, true, false);
  EXPECT_EQ(b.after, RobotState::kFault);
  EXPECT_FALSE(b.task_should_propose);
  const CoreOutput out = core.finish(nullptr, nullptr, now, 0.0);
  EXPECT_TRUE(out.torque);  // holds, doesn't drop
  EXPECT_TRUE(out.q_command.isApprox(q));
}

TEST_F(CoreTest, RefusedRequestsAreReported) {
  core.request(RobotEvent::kStart);  // not enabled yet
  const BeginResult b = core.begin(now, healthy(test::home()), 0, false, false);
  ASSERT_EQ(b.refused_count, 1);
  EXPECT_EQ(b.refused[0].event, RobotEvent::kStart);
  EXPECT_EQ(b.refused[0].state, RobotState::kDisabled);
}

TEST_F(CoreTest, RequestQueueIsBounded) {
  for (int i = 0; i < ControlCore::kMaxRequests; ++i) EXPECT_TRUE(core.request(RobotEvent::kHold));
  EXPECT_FALSE(core.request(RobotEvent::kHold));
}

}  // namespace
}  // namespace rac
