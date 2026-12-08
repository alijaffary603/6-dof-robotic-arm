#pragma once

#include "rac/types.hpp"

namespace rac {

/// Online jerk-limited smoothing of joint targets, one joint at a time.
///
/// Every tick the controller proposes a target; step() moves a little toward it so that each
/// joint's velocity, acceleration and jerk stay within limits, and it brakes in time to stop at
/// the target instead of overshooting. Targets may change every tick (tracking a moving hand).
///
/// Why: servos given a step command accelerate as hard as they can. That whips the arm, shakes a
/// held tool and saturates the motors (in simulation the shoulder fell ~30 deg behind a 90 deg/s
/// command that started instantly). Smooth references fix all three.
///
/// How: each tick, per joint, take the largest acceleration (within the jerk and acceleration
/// limits) from which the hardest allowed stop still ends at or before the target and the speed
/// limit can still be kept. The stop is simulated with the same discrete steps, so the check is
/// exact for this loop rather than a continuous-time approximation.
///
/// Guarantees, on the commanded positions' finite differences (what the servos receive): velocity,
/// acceleration and jerk never exceed their limits. The arm comes to rest within
/// landing_tolerance() of a fixed target (2*J*dt^3: 0.001 rad at J = 62.8 rad/s^3 and 50 Hz, below
/// the ST3215's 0.0015 rad encoder step). See tests/test_motion_limiter.cpp.
///
/// Not time-synchronized: joints are limited independently. A synchronized planner such as Ruckig
/// makes all joints arrive together, which matters for long point-to-point moves more than for
/// tracking a hand at 50 Hz.
///
/// Allocation-free; no I/O; no clock (the caller passes dt).
class MotionLimiter {
 public:
  MotionLimiter(const JointVector& max_velocity, const JointVector& max_acceleration, const JointVector& max_jerk);

  /// Start at rest at q.
  void reset(const JointVector& q);
  /// Overwrite the state, e.g. after the safety shield changed the command that was actually sent.
  void sync(const JointVector& q, const JointVector& velocity);

  /// Advance one tick toward `target`. Returns the new smoothed position.
  const JointVector& step(const JointVector& target, double dt);

  const JointVector& position() const { return p_; }
  const JointVector& velocity() const { return v_; }
  const JointVector& acceleration() const { return a_; }
  int dof() const { return static_cast<int>(vmax_.size()); }

  /// Within this distance of a fixed target the joint stops instead of chasing the exact value.
  static double landing_tolerance(double max_jerk, double dt) { return 2.0 * max_jerk * dt * dt * dt; }

 private:
  JointVector vmax_, amax_, jmax_;
  JointVector p_, v_, a_;
};

}  // namespace rac
