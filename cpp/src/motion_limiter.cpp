#include "rac/motion_limiter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rac {

namespace {

double sign(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }

// All of this works in "toward the target" coordinates: positive = toward it.

// Distance covered by the hardest allowed stop from speed v and acceleration a: ramp the
// acceleration down at max jerk to -A, then back up to zero just as the speed reaches zero.
// Simulated with the same discrete steps as MotionLimiter::step, so it is exact for them
// (up to the last partial step). Speeds at or below zero need no stopping.
double stopping_distance(double v, double a, double A, double J, double dt) {
  double x = 0.0;
  for (int k = 0; k < 100000 && v > 0.0; ++k) {
    // Start ramping back up once ramping to zero from here would use up the remaining speed.
    const bool ramp_out = a < 0.0 && v <= a * a / (2.0 * J);
    a = ramp_out ? std::min(a + J * dt, 0.0) : std::max(a - J * dt, -A);
    v += a * dt;
    x += v * dt;
  }
  return x;
}

// Speed gained after this tick if acceleration a > 0 is then ramped down to zero at max jerk:
// the following ticks accelerate by a - J*dt, a - 2*J*dt, ... while that is still positive.
double ramp_down_gain(double a, double J, double dt) {
  const double n = std::floor(a / (J * dt));
  return dt * (n * a - J * dt * n * (n + 1.0) / 2.0);
}

// Acceleration for this tick that brings speed v to rest when then ramped to zero at max jerk.
double stop_acceleration(double v, double a, double A, double J, double dt) {
  const double speed = std::abs(v);
  const double a_ramp = J * (-0.5 * dt + std::sqrt(0.25 * dt * dt + 2.0 * speed / J));
  const double want = -sign(v) * std::min({A, a_ramp, speed / dt});
  return std::clamp(want, std::max(a - J * dt, -A), std::min(a + J * dt, A));
}

}  // namespace

MotionLimiter::MotionLimiter(const JointVector& max_velocity, const JointVector& max_acceleration,
                             const JointVector& max_jerk)
    : vmax_(max_velocity), amax_(max_acceleration), jmax_(max_jerk) {
  const auto n = max_velocity.size();
  if (n == 0 || n > kMaxDof || max_acceleration.size() != n || max_jerk.size() != n) {
    throw std::invalid_argument("MotionLimiter: limit vectors must have the same size (1..kMaxDof)");
  }
  if ((vmax_.array() <= 0.0).any() || (amax_.array() <= 0.0).any() || (jmax_.array() <= 0.0).any()) {
    throw std::invalid_argument("MotionLimiter: limits must be positive");
  }
  reset(JointVector::Zero(n));
}

void MotionLimiter::reset(const JointVector& q) { sync(q, JointVector::Zero(q.size())); }

void MotionLimiter::sync(const JointVector& q, const JointVector& velocity) {
  if (q.size() != vmax_.size() || velocity.size() != vmax_.size()) {
    throw std::invalid_argument("MotionLimiter: wrong number of joints");
  }
  p_ = q;
  v_ = velocity.cwiseMax(-vmax_).cwiseMin(vmax_);
  a_ = JointVector::Zero(q.size());
}

const JointVector& MotionLimiter::step(const JointVector& target, double dt) {
  if (target.size() != vmax_.size()) throw std::invalid_argument("MotionLimiter: wrong number of joints");
  if (!(dt > 0.0)) throw std::invalid_argument("MotionLimiter: dt must be positive");

  for (Eigen::Index i = 0; i < vmax_.size(); ++i) {
    const double V = vmax_[i], A = amax_[i], J = jmax_[i];
    const double p = p_[i], v = v_[i], a = a_[i];
    const double e = target[i] - p;

    // Within the landing tolerance: stop as gently as the limits allow, wherever that is. Aiming
    // for the exact value would make the discrete braking chatter around it (amplitude ~J*dt^3).
    if (std::abs(e) <= landing_tolerance(J, dt)) {
      const double a_new = stop_acceleration(v, a, A, J, dt);
      const double v_new = std::abs(v + a_new * dt) < 1e-12 ? 0.0 : v + a_new * dt;
      p_[i] = p + v_new * dt;
      v_[i] = v_new;
      a_[i] = v_new == 0.0 && std::abs(a_new) < 1e-12 ? 0.0 : a_new;
      continue;
    }

    // Toward-the-target frame. Exactly on target but moving: "toward" is back where we came from.
    const double s = e != 0.0 ? sign(e) : -sign(v);
    const double dist = s * e, vn = s * v, an = s * a;

    // A candidate acceleration is OK if, after taking it for one tick, (1) the hardest allowed stop
    // still ends at or before the target and (2) ramping it back to zero won't exceed V.
    auto ok = [&](double a1) {
      const double v1 = vn + a1 * dt;
      if (v1 + (a1 > 0.0 ? ramp_down_gain(a1, J, dt) : 0.0) > V) return false;
      return v1 * dt + stopping_distance(v1, a1, A, J, dt) <= dist;
    };

    // Allowed this tick by jerk and acceleration limits:
    const double lo = std::max(an - J * dt, -A);
    const double hi = std::min(an + J * dt, A);
    double a_new;
    if (ok(hi)) {
      a_new = hi;
    } else if (!ok(lo)) {
      a_new = lo;  // can't avoid passing the target (it moved under us): brake as hard as allowed
    } else {
      double good = lo, bad = hi;  // largest acceptable acceleration, by bisection
      for (int k = 0; k < 40 && bad - good > 1e-12; ++k) {
        const double mid = 0.5 * (good + bad);
        (ok(mid) ? good : bad) = mid;
      }
      a_new = good;
    }
    // Safety net for the velocity limit (only reachable right after sync() with an odd state).
    // 0 is always inside this range (|v| <= V), so the result stays within +-A.
    a_new = std::clamp(a_new, (-V - vn) / dt, (V - vn) / dt);

    // Semi-implicit Euler, so the commanded positions' finite differences ARE v and a: what the
    // servos actually receive is exactly what the limits constrain.
    const double v_new = vn + a_new * dt;
    p_[i] = p + s * v_new * dt;
    v_[i] = s * v_new;
    a_[i] = s * a_new;
  }
  return p_;
}

}  // namespace rac
