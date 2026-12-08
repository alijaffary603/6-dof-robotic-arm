#include <gtest/gtest.h>

#include <stdexcept>

#include "rac/kinematics.hpp"
#include "rac/rotation.hpp"
#include "test_arm.hpp"

namespace rac {
namespace {

using test::deg;

TEST(ArmModel, ZeroPosePointsStraightUp) {
  const ArmModel arm = test::placeholder_arm();
  const Pose T = arm.fk(JointVector::Zero(6));
  EXPECT_TRUE(T.translation().isApprox(Vec3(0, 0, 0.44), 1e-12));
  EXPECT_TRUE(T.linear().isApprox(Mat3::Identity(), 1e-12));
}

TEST(ArmModel, HomePoseMatchesHandComputedValue) {
  // Checked by hand and against MuJoCo: upper arm 10 deg forward, forearm horizontal.
  const Vec3 p = test::placeholder_arm().fk(test::home()).translation();
  EXPECT_NEAR(p.x(), 0.2408, 1e-4);
  EXPECT_NEAR(p.y(), 0.0, 1e-12);
  EXPECT_NEAR(p.z(), 0.2182, 1e-4);
}

TEST(ArmModel, BaseYawRotatesToolAboutVertical) {
  const ArmModel arm = test::placeholder_arm();
  JointVector q = JointVector::Zero(6);
  q[1] = deg(90);
  const Vec3 p0 = arm.fk(q).translation();
  q[0] = deg(90);
  const Vec3 p1 = arm.fk(q).translation();
  EXPECT_TRUE(p1.isApprox(Vec3(-p0.y(), p0.x(), p0.z()), 1e-12));
}

TEST(ArmModel, JacobianMatchesFiniteDifferences) {
  const ArmModel arm = test::placeholder_arm();
  std::mt19937_64 rng(1);
  const double eps = 1e-6;
  for (int trial = 0; trial < 50; ++trial) {
    const JointVector q = test::random_within(arm, rng);
    const Jacobian J = arm.jacobian(q);
    const Pose T0 = arm.fk(q);
    for (int i = 0; i < arm.dof(); ++i) {
      JointVector dq = q;
      dq[i] += eps;
      const Pose T1 = arm.fk(dq);
      const Vec3 v = (T1.translation() - T0.translation()) / eps;
      const Vec3 w = log_so3(T1.linear() * T0.linear().transpose()) / eps;
      EXPECT_LT((J.block<3, 1>(0, i) - v).norm(), 1e-5) << "trial " << trial << " joint " << i;
      EXPECT_LT((J.block<3, 1>(3, i) - w).norm(), 1e-5) << "trial " << trial << " joint " << i;
    }
  }
}

TEST(ArmModel, PointsAreJointOriginsThenTool) {
  const ArmModel arm = test::placeholder_arm();
  const JointVector q = test::home();
  const PointList p = arm.points(q);
  const Frames f = arm.frames(q);
  ASSERT_EQ(p.rows(), 7);
  for (int i = 0; i < 7; ++i) {
    EXPECT_TRUE(p.row(i).transpose().isApprox(f.pose[static_cast<std::size_t>(i)].translation()));
  }
  EXPECT_TRUE(p.row(6).transpose().isApprox(arm.fk(q).translation()));
}

TEST(ArmModel, ClampAndLimits) {
  const ArmModel arm = test::placeholder_arm();
  const JointVector way_out = arm.upper().array() + 1.0;
  EXPECT_FALSE(arm.within_limits(way_out));
  const JointVector clamped = arm.clamp(way_out, 0.1);
  EXPECT_TRUE(clamped.isApprox(JointVector(arm.upper().array() - 0.1)));
  EXPECT_TRUE(arm.within_limits(clamped));
}

TEST(ArmModel, RejectsInvalidChains) {
  EXPECT_THROW(ArmModel({}, Vec3::Zero()), std::invalid_argument);
  EXPECT_THROW(ArmModel({{"j", {0, 0, 0.1}, {0, 0, 0}, -1, 1}}, Vec3::UnitZ()), std::invalid_argument);   // zero axis
  EXPECT_THROW(ArmModel({{"j", {0, 0, 0.1}, {0, 0, 1}, 1, -1}}, Vec3::UnitZ()), std::invalid_argument);   // lower > upper
  EXPECT_THROW(ArmModel({{"j", {0, 0, NAN}, {0, 0, 1}, -1, 1}}, Vec3::UnitZ()), std::invalid_argument);   // NaN
  std::vector<JointSpec> too_many(kMaxDof + 1, JointSpec{"j", {0, 0, 0.1}, {0, 0, 1}, -1, 1});
  EXPECT_THROW(ArmModel(too_many, Vec3::UnitZ()), std::invalid_argument);
}

TEST(ArmModel, NormalizesAxes) {
  const ArmModel arm({{"j", {0, 0, 0.1}, {0, 0, 5}, -1, 1}}, Vec3(0.1, 0, 0));
  EXPECT_DOUBLE_EQ(arm.joints()[0].axis.norm(), 1.0);
}

TEST(ArmModel, WrongSizedJointVectorThrows) {
  const ArmModel arm = test::placeholder_arm();
  EXPECT_THROW((void)arm.fk(JointVector::Zero(5)), std::invalid_argument);
  EXPECT_THROW((void)arm.jacobian(JointVector::Zero(7)), std::invalid_argument);
}

}  // namespace
}  // namespace rac
