#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "rac/motion_limiter.hpp"

namespace rac {
namespace {

constexpr double kDt = 0.02;  // 50 Hz, the control rate
constexpr int kDof = 5;

struct Limits {
  JointVector v = JointVector::Constant(kDof, 1.57);   // 90 deg/s
  JointVector a = JointVector::Constant(kDof, 6.28);   // 360 deg/s^2
  JointVector j = JointVector::Constant(kDof, 62.8);   // 3600 deg/s^3
};

// Runs the limiter and checks the FINITE DIFFERENCES of its output positions, which is what the
// servos actually receive, against the limits.
struct Checker {
  explicit Checker(const Limits& l) : lim(l), limiter(l.v, l.a, l.j) {}

  void reset(const JointVector& q) {
    limiter.reset(q);
    p1 = p2 = p3 = q;
  }

  const JointVector& step(const JointVector& target) {
    const JointVector& p = limiter.step(target, kDt);
    const JointVector v = (p - p1) / kDt;
    const JointVector v1 = (p1 - p2) / kDt;
    const JointVector v2 = (p2 - p3) / kDt;
    const JointVector a = (v - v1) / kDt;
    const JointVector a1 = (v1 - v2) / kDt;
    const JointVector j = (a - a1) / kDt;
    for (int i = 0; i < kDof; ++i) {
      worst_v = std::max(worst_v, std::abs(v[i]) / lim.v[i]);
      worst_a = std::max(worst_a, std::abs(a[i]) / lim.a[i]);
      worst_j = std::max(worst_j, std::abs(j[i]) / lim.j[i]);
    }
    p3 = p2;
    p2 = p1;
    p1 = p;
    return p;
  }

  Limits lim;
  MotionLimiter limiter;
  JointVector p1, p2, p3;
  double worst_v = 0, worst_a = 0, worst_j = 0;  // worst |value| / limit seen
};

TEST(MotionLimiter, StepTargetRespectsAllLimitsAndArrivesWithoutOvershoot) {
  Limits lim;
  Checker c(lim);
  c.reset(JointVector::Zero(kDof));
  JointVector target(kDof);
  target << 1.5, -1.0, 0.3, 0.01, -2.5;
  double overshoot = 0;
  int ticks = 0;
  for (; ticks < 500; ++ticks) {
    const JointVector& p = c.step(target);
    for (int i = 0; i < kDof; ++i) {
      const double past = (p[i] - target[i]) * (target[i] > 0 ? 1.0 : -1.0);
      overshoot = std::max(overshoot, past);
    }
    const double tol = MotionLimiter::landing_tolerance(lim.j[0], kDt);
    if ((p - target).cwiseAbs().maxCoeff() <= tol && c.limiter.velocity().isZero(0) &&
        c.limiter.acceleration().isZero(0)) {
      break;
    }
  }
  EXPECT_LT(ticks, 500) << "never settled";
  EXPECT_LE(c.worst_v, 1.0 + 1e-9);
  EXPECT_LE(c.worst_a, 1.0 + 1e-9);
  EXPECT_LE(c.worst_j, 1.0 + 1e-9);
  EXPECT_LT(overshoot, 1e-3) << "rad past the target";
  // 2.5 rad at 1.57 rad/s takes at least 1.6 s; with accel/jerk ramps it should still be under 2.5 s.
  EXPECT_LT(ticks * kDt, 2.5);
}

TEST(MotionLimiter, RandomlyChangingTargetsNeverBreakTheLimits) {
  // Property test: 200 runs, each a few seconds of targets jumping around at random (worse than
  // anything a real controller does).
  Limits lim;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> pos(-3.0, 3.0);
  std::uniform_int_distribution<int> hold(1, 60);
  double worst_v = 0, worst_a = 0, worst_j = 0;
  for (int run = 0; run < 200; ++run) {
    Checker c(lim);
    c.reset(JointVector::Zero(kDof));
    JointVector target = JointVector::Zero(kDof);
    int until_change = 0;
    for (int t = 0; t < 300; ++t) {
      if (--until_change <= 0) {
        for (int i = 0; i < kDof; ++i) target[i] = pos(rng);
        until_change = hold(rng);
      }
      c.step(target);
    }
    worst_v = std::max(worst_v, c.worst_v);
    worst_a = std::max(worst_a, c.worst_a);
    worst_j = std::max(worst_j, c.worst_j);
  }
  EXPECT_LE(worst_v, 1.0 + 1e-9);
  EXPECT_LE(worst_a, 1.0 + 1e-9);
  EXPECT_LE(worst_j, 1.0 + 1e-9);
}

TEST(MotionLimiter, TracksASmoothlyMovingTargetClosely) {
  // A hand drifting at 0.5 rad/s amplitude, well inside the limits: the limiter should barely lag.
  Limits lim;
  Checker c(lim);
  c.reset(JointVector::Zero(kDof));
  double worst_lag_after_start = 0;
  for (int t = 0; t < 500; ++t) {
    const double s = 0.3 * std::sin(2.0 * M_PI * 0.25 * t * kDt);
    const JointVector target = JointVector::Constant(kDof, s);
    const JointVector& p = c.step(target);
    if (t > 100) worst_lag_after_start = std::max(worst_lag_after_start, (p - target).cwiseAbs().maxCoeff());
  }
  EXPECT_LT(worst_lag_after_start, 0.03);  // rad (1.7 deg)
  EXPECT_LE(c.worst_j, 1.0 + 1e-9);
}

TEST(MotionLimiter, StaysPutWhenTargetIsCurrentPosition) {
  Limits lim;
  MotionLimiter m(lim.v, lim.a, lim.j);
  JointVector q = JointVector::Constant(kDof, 0.7);
  m.reset(q);
  for (int t = 0; t < 50; ++t) EXPECT_TRUE(m.step(q, kDt).isApprox(q, 0));
}

TEST(MotionLimiter, ComesToRestAndStaysAtRest) {
  // After arriving, the commands must stop changing: no chatter for the servos to shake on.
  Limits lim;
  MotionLimiter m(lim.v, lim.a, lim.j);
  m.reset(JointVector::Zero(kDof));
  const JointVector target = JointVector::LinSpaced(kDof, -2.0, 1.0);
  for (int t = 0; t < 300; ++t) m.step(target, kDt);
  const JointVector rest = m.position();
  for (int t = 0; t < 100; ++t) EXPECT_TRUE(m.step(target, kDt).isApprox(rest, 0)) << t;
  EXPECT_LE((rest - target).cwiseAbs().maxCoeff(), MotionLimiter::landing_tolerance(lim.j[0], kDt));
}

TEST(MotionLimiter, SyncAfterTheShieldStopsTheArmRestartsSmoothly) {
  Limits lim;
  Checker c(lim);
  c.reset(JointVector::Zero(kDof));
  const JointVector far = JointVector::Constant(kDof, 2.0);
  for (int t = 0; t < 30; ++t) c.step(far);
  // The safety shield refused the last moves: the arm was actually held at q_held, at rest.
  const JointVector q_held = c.limiter.position() * 0.5;
  c.limiter.sync(q_held, JointVector::Zero(kDof));
  c.p1 = c.p2 = c.p3 = q_held;
  c.worst_v = c.worst_a = c.worst_j = 0;
  for (int t = 0; t < 200; ++t) c.step(far);
  EXPECT_LE(c.worst_v, 1.0 + 1e-9);
  EXPECT_LE(c.worst_a, 1.0 + 1e-9);
  EXPECT_LE(c.worst_j, 1.0 + 1e-9);
}

TEST(MotionLimiter, RejectsBadInput) {
  Limits lim;
  EXPECT_THROW(MotionLimiter(lim.v, lim.a, JointVector::Constant(kDof - 1, 1.0)), std::invalid_argument);
  EXPECT_THROW(MotionLimiter(lim.v, lim.a, JointVector::Constant(kDof, 0.0)), std::invalid_argument);
  MotionLimiter m(lim.v, lim.a, lim.j);
  EXPECT_THROW(m.step(JointVector::Zero(kDof + 1), kDt), std::invalid_argument);
  EXPECT_THROW(m.step(JointVector::Zero(kDof), 0.0), std::invalid_argument);
}

}  // namespace
}  // namespace rac
