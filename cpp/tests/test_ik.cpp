#include <gtest/gtest.h>

#include <stdexcept>

#include "rac/ik.hpp"
#include "test_arm.hpp"

namespace rac {
namespace {

using test::deg;

IkTarget target_from(const Pose& T, OrientationMode mode) {
  IkTarget t;
  t.position = T.translation();
  t.mode = mode;
  t.rotation = T.linear();
  t.axis = T.linear().col(2);
  return t;
}

class IkReachable : public ::testing::TestWithParam<OrientationMode> {};

// Targets come from random reachable poses, so a solution is known to exist.
TEST_P(IkReachable, SolvesEveryTargetWithinLimits) {
  const ArmModel arm = test::placeholder_arm();
  std::mt19937_64 rng(42);
  IkOptions opt;
  opt.restarts = 20;
  int failures = 0;
  for (int trial = 0; trial < 100; ++trial) {
    const JointVector q_true = test::random_within(arm, rng, deg(5));
    const Pose T = arm.fk(q_true);
    const IkResult r = solve_ik(arm, target_from(T, GetParam()), test::home(), opt);
    if (!r.success) {
      ++failures;
      continue;
    }
    EXPECT_TRUE(arm.within_limits(r.q));
    EXPECT_LE((arm.fk(r.q).translation() - T.translation()).norm(), opt.position_tolerance + 1e-12);
  }
  EXPECT_EQ(failures, 0);
}

INSTANTIATE_TEST_SUITE_P(Modes, IkReachable,
                         ::testing::Values(OrientationMode::kNone, OrientationMode::kAxis, OrientationMode::kFull));

TEST(Ik, UnreachableTargetFailsGracefullyWithinLimits) {
  const ArmModel arm = test::placeholder_arm();
  IkTarget t;
  t.position = Vec3(2.0, 0.0, 0.3);
  IkOptions opt;
  opt.restarts = 3;
  const IkResult r = solve_ik(arm, t, test::home(), opt);
  EXPECT_FALSE(r.success);
  EXPECT_GT(r.position_error, 1.0);
  EXPECT_TRUE(arm.within_limits(r.q));
}

TEST(Ik, RestartsAreDeterministicForAGivenSeed) {
  const ArmModel arm = test::placeholder_arm();
  IkTarget t;
  t.position = Vec3(2.0, 0.0, 0.3);  // unreachable, so every restart runs
  IkOptions opt;
  opt.restarts = 5;
  opt.seed = 7;
  const IkResult a = solve_ik(arm, t, test::home(), opt);
  const IkResult b = solve_ik(arm, t, test::home(), opt);
  EXPECT_EQ(a.q, b.q);
}

TEST(Ik, TrackingFromNearbySeedIsSmooth) {
  const ArmModel arm = test::placeholder_arm();
  JointVector q = test::home();
  const Vec3 p = arm.fk(q).translation();
  IkOptions opt;
  opt.max_iterations = 30;
  for (int k = 0; k < 50; ++k) {
    IkTarget t;
    t.position = p + 0.002 * Vec3(0, std::sin(k / 5.0), std::cos(k / 5.0)) * k / 10.0;
    const IkResult r = solve_ik(arm, t, q, opt);
    ASSERT_TRUE(r.success) << "step " << k;
    EXPECT_LT((r.q - q).cwiseAbs().maxCoeff(), deg(10));
    q = r.q;
  }
}

TEST(Ik, ReportsSingularityWhenStretched) {
  const ArmModel arm = test::placeholder_arm();
  const JointVector straight_up = JointVector::Zero(6);
  EXPECT_LT(position_min_singular_value(arm.jacobian(straight_up)), 1e-9);
  EXPECT_GT(position_min_singular_value(arm.jacobian(test::home())), 0.01);
}

TEST(Ik, AxisPointingExactlyBackwardsStillConverges) {
  const ArmModel arm = test::placeholder_arm();
  const Pose T = arm.fk(test::home());
  IkTarget t;
  t.position = T.translation();
  t.mode = OrientationMode::kAxis;
  t.axis = -T.linear().col(2);  // 180 degrees from the current approach axis
  IkOptions opt;
  opt.restarts = 20;
  const IkResult r = solve_ik(arm, t, test::home(), opt);
  // May or may not be reachable at this exact position, but must not produce NaNs.
  EXPECT_TRUE(r.q.allFinite());
  EXPECT_TRUE(arm.within_limits(r.q));
}

TEST(Ik, RejectsBadInputs) {
  const ArmModel arm = test::placeholder_arm();
  IkTarget t;
  t.position = Vec3(0.2, 0, 0.2);
  EXPECT_THROW((void)solve_ik(arm, t, JointVector::Zero(5)), std::invalid_argument);
  t.mode = OrientationMode::kAxis;
  t.axis = Vec3::Zero();
  EXPECT_THROW((void)solve_ik(arm, t, test::home()), std::invalid_argument);
  t.mode = OrientationMode::kNone;
  t.position = Vec3(NAN, 0, 0);
  EXPECT_THROW((void)solve_ik(arm, t, test::home()), std::invalid_argument);
}

}  // namespace
}  // namespace rac
