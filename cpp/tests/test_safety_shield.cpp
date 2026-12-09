// The C++ shield. Its rules are checked against the original Python shield in
// tests/test_cpp_shield_parity.py; here: the main rules on their own, and the v2 additions.

#include <gtest/gtest.h>

#include "rac/safety_shield.hpp"
#include "test_arm.hpp"

namespace rac {
namespace {

using test::deg;

struct ShieldTest : ::testing::Test {
  ArmModel arm = test::placeholder_arm();
  ShieldConfig cfg{};
  JointVector home = test::home();

  HumanObservation person_at(const Vec3& p, double t = 0.0) const {
    HumanObservation h;
    h.points.resize(1, 3);
    h.points.row(0) = p.transpose();
    h.timestamp = t;
    return h;
  }
  Vec3 tool(const JointVector& q) const { return arm.fk(q).translation(); }
};

TEST_F(ShieldTest, SmallMoveFarFromPeoplePassesUnchanged) {
  const SafetyShield shield(arm, cfg);
  JointVector q = home;
  q[0] += deg(0.5);
  const HumanObservation far = person_at(Vec3(2, 2, 1));
  const ShieldDecision d = shield.filter(home, q, 0.02, &far, 0.0);
  EXPECT_FALSE(d.intervened);
  EXPECT_TRUE(d.q.isApprox(q));
}

TEST_F(ShieldTest, RefusesToMoveCloserInsideTheStopZoneButAllowsRetreat) {
  const SafetyShield shield(arm, cfg);
  const Vec3 t = tool(home);
  const HumanObservation near = person_at(t + Vec3(0.05, 0, 0));  // inside 8 cm, in front of the tool
  JointVector closer = home, away = home;
  closer[1] += deg(1);  // shoulder forward: tool toward the person
  away[1] -= deg(1);
  const ShieldDecision a = shield.filter(home, closer, 0.02, &near, 0.0);
  EXPECT_TRUE(a.reasons & reason::kTooClose);
  EXPECT_TRUE(a.q.isApprox(home));
  const ShieldDecision b = shield.filter(home, away, 0.02, &near, 0.0);
  EXPECT_FALSE(b.reasons & reason::kTooClose);
  EXPECT_FALSE(b.q.isApprox(home));
}

TEST_F(ShieldTest, NobodySeenMeansBlindCrawl) {
  const SafetyShield shield(arm, cfg);
  JointVector q = home;
  q[1] += deg(20);
  const ShieldDecision d = shield.filter(home, q, 0.02, nullptr, 0.0);
  EXPECT_TRUE(d.reasons & reason::kHumanNotVisible);
  const ArmPoints moved = shield.arm_points(d.q) - shield.arm_points(home);
  double fastest = 0.0;
  for (Eigen::Index i = 0; i < moved.rows(); ++i) fastest = std::max(fastest, moved.row(i).norm() / 0.02);
  EXPECT_LE(fastest, cfg.blind_speed * (1 + 1e-6));
}

TEST_F(ShieldTest, StaleObservationIsTreatedAsNobodySeen) {
  const SafetyShield shield(arm, cfg);
  const HumanObservation old = person_at(Vec3(1, 0, 0), /*t=*/0.0);
  const ShieldDecision d = shield.filter(home, home, 0.02, &old, cfg.perception_timeout + 0.1);
  EXPECT_TRUE(d.reasons & reason::kHumanNotVisible);
}

TEST_F(ShieldTest, HeldObjectAddsItsMiddleAndEndToTheCheckedPoints) {
  SafetyShield shield(arm, cfg);
  const auto n = shield.arm_points(home).rows();
  shield.set_held_length(0.10);
  const ArmPoints pts = shield.arm_points(home);
  ASSERT_EQ(pts.rows(), n + 2);
  const Pose T = arm.fk(home);
  EXPECT_TRUE(pts.row(n + 1).transpose().isApprox(T.translation() + 0.10 * T.linear().col(2)));
}

TEST_F(ShieldTest, HeldObjectCountsForTheStopZone) {
  // A handle 10 cm past the gripper reaches a hand the gripper itself is far from.
  SafetyShield shield(arm, cfg);
  const Pose T = arm.fk(home);
  const Vec3 hand = T.translation() + 0.10 * T.linear().col(2) + Vec3(0.0, 0.0, 0.0);
  const HumanObservation person = person_at(hand + 0.05 * T.linear().col(2));  // 5 cm past the handle end
  JointVector q = home;
  q[4] += deg(1);  // wrist: moves the handle end
  // Without the object: gripper is 15 cm away, no stop.
  EXPECT_FALSE(shield.filter(home, q, 0.02, &person, 0.0).reasons & reason::kTooClose);
  shield.set_held_length(0.10);
  const ShieldDecision d = shield.filter(home, q, 0.02, &person, 0.0);
  EXPECT_LT(d.min_distance, cfg.stop_distance);  // now the handle end is what counts
}

TEST_F(ShieldTest, SweepChecksCatchAPassThatOnlyTheMiddleOfTheStepGetsTooCloseOn) {
  // One big step (fast limits, long dt) that swings the tool past a person: both ends are far,
  // the middle isn't. The original shield checks only the end; sweep_checks look along the way.
  cfg.max_joint_speed = 100.0;
  cfg.max_speed = cfg.min_speed = cfg.blind_speed = 100.0;
  JointVector from = home, to = home;
  from[0] = deg(-30);
  to[0] = deg(30);
  const Vec3 mid = tool(home);
  const HumanObservation person = person_at(mid + Vec3(0.06, 0, 0));
  ASSERT_GT((tool(from) - person.points.row(0).transpose()).norm(), cfg.stop_distance);
  ASSERT_GT((tool(to) - person.points.row(0).transpose()).norm(), cfg.stop_distance);

  const SafetyShield endpoint_only(arm, cfg);
  EXPECT_FALSE(endpoint_only.filter(from, to, 1.0, &person, 0.0).reasons & reason::kTooClose);
  cfg.sweep_checks = 3;
  const SafetyShield swept(arm, cfg);
  const ShieldDecision d = swept.filter(from, to, 1.0, &person, 0.0);
  EXPECT_TRUE(d.reasons & reason::kTooClose);
  EXPECT_TRUE(d.q.isApprox(from));
}

TEST_F(ShieldTest, PersonRadiusGrowsWithTheObservationsAge) {
  cfg.person_radius = 0.02;
  cfg.person_speed = 0.5;  // m/s
  const SafetyShield shield(arm, cfg);
  const Vec3 p = tool(home) + Vec3(0.20, 0, 0);
  const HumanObservation fresh = person_at(p, 1.0);
  const double d_fresh = shield.filter(home, home, 0.02, &fresh, 1.0).min_distance;
  const double d_old = shield.filter(home, home, 0.02, &fresh, 1.2).min_distance;  // same data, 0.2 s older
  EXPECT_NEAR(d_fresh - d_old, 0.5 * 0.2, 1e-9);  // the person could have moved 10 cm closer meanwhile
  EXPECT_NEAR((p - tool(home)).norm() - d_fresh, 0.02, 1e-9);
}

TEST_F(ShieldTest, ReasonNamesCoverEveryBit) {
  for (int i = 0; i < reason::kCount; ++i) EXPECT_STRNE(reason::name(1u << i), "unknown");
}

}  // namespace
}  // namespace rac
