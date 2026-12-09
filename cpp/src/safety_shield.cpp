#include "rac/safety_shield.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace rac {

namespace reason {
const char* name(std::uint32_t bit) {
  switch (bit) {
    case kJointLimit: return "joint_limit";
    case kJointSpeed: return "joint_speed";
    case kHumanNotVisible: return "human_not_visible";
    case kClosingSpeed: return "closing_speed";
    case kSpeed: return "speed";
    case kWorkspace: return "workspace";
    case kTooClose: return "too_close";
    default: return "unknown";
  }
}
}  // namespace reason

namespace {

// numpy.allclose(a, b, rtol, atol): |a - b| <= atol + rtol * |b|, element-wise.
bool allclose(const JointVector& a, const JointVector& b, double rtol, double atol) {
  for (Eigen::Index i = 0; i < a.size(); ++i) {
    if (std::abs(a[i] - b[i]) > atol + rtol * std::abs(b[i])) return false;
  }
  return true;
}

}  // namespace

SafetyShield::SafetyShield(ArmModel model, const ShieldConfig& config) : model_(std::move(model)), cfg_(config) {}

double SafetyShield::speed_limit_at(double d) const {
  // np.interp: clamps outside [stop_distance, slow_distance]
  if (d <= cfg_.stop_distance) return cfg_.min_speed;
  if (d >= cfg_.slow_distance) return cfg_.max_speed;
  const double s = (d - cfg_.stop_distance) / (cfg_.slow_distance - cfg_.stop_distance);
  return cfg_.min_speed + s * (cfg_.max_speed - cfg_.min_speed);
}

ArmPoints SafetyShield::arm_points(const JointVector& q) const {
  const PointList p = model_.points(q);
  const auto n = p.rows();  // dof + 1
  ArmPoints out(2 * n - 1 + (held_length_ > 0.0 ? 2 : 0), 3);
  out.topRows(n) = p;
  for (Eigen::Index i = 0; i + 1 < n; ++i) out.row(n + i) = 0.5 * (p.row(i) + p.row(i + 1));
  if (held_length_ > 0.0) {
    const Pose T = model_.fk(q);
    const Vec3 tip = T.translation(), axis = T.linear().col(2);
    out.row(2 * n - 1) = (tip + 0.5 * held_length_ * axis).transpose();
    out.row(2 * n) = (tip + held_length_ * axis).transpose();
  }
  return out;
}

double SafetyShield::workspace_violation(const ArmPoints& pts) const {
  const double below = std::max(0.0, cfg_.min_z - pts.col(2).minCoeff());
  const double tool_radius = pts.row(model_.dof()).head<2>().norm();  // row dof = the tool point
  return below + std::max(0.0, tool_radius - cfg_.max_radius);
}

double SafetyShield::clearance(const ArmPoints& pts, const HumanPoints& person, double radius) const {
  double best = std::numeric_limits<double>::infinity();
  for (Eigen::Index i = 0; i < pts.rows(); ++i) {
    for (Eigen::Index j = 0; j < person.rows(); ++j) best = std::min(best, (pts.row(i) - person.row(j)).norm());
  }
  return best - radius;
}

ShieldDecision SafetyShield::finish(const JointVector& q, const JointVector& q_proposed, std::uint32_t reasons,
                                    double d, double speed_limit) const {
  ShieldDecision out;
  out.q = q;
  out.intervened = !allclose(q, q_proposed, 1e-5, 1e-9);
  out.reasons = reasons;
  out.min_distance = d;
  out.speed_limit = speed_limit;
  return out;
}

ShieldDecision SafetyShield::filter(const JointVector& q_current, const JointVector& q_proposed, double dt,
                                    const HumanObservation* human, double now) const {
  model_.check_size(q_current);
  model_.check_size(q_proposed);
  std::uint32_t reasons = 0;

  // 1. Joint limits.
  JointVector q = model_.clamp(q_proposed, cfg_.joint_limit_margin);
  if (!allclose(q, q_proposed, 1e-5, 1e-8)) reasons |= reason::kJointLimit;

  // 5. Joint speed: scale the whole step (clipping joints separately would change its direction).
  const double max_dq = cfg_.max_joint_speed * dt;
  const double biggest = (q - q_current).cwiseAbs().maxCoeff();
  if (biggest > max_dq) {
    q = q_current + (max_dq / biggest) * (q - q_current);
    reasons |= reason::kJointSpeed;
  }

  const ArmPoints pts_now = arm_points(q_current);
  const auto n_pts = pts_now.rows();
  const bool visible = human != nullptr && human->points.rows() > 0 && now - human->timestamp <= cfg_.perception_timeout;
  // v2: the person is a set of spheres that grow with the observation's age (0 = the original shield).
  const double radius = visible ? cfg_.person_radius + cfg_.person_speed * std::max(0.0, now - human->timestamp) : 0.0;
  ArmPoints unit(n_pts, 3);
  Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, kMaxArmPoints, 1> allowed_closing(n_pts);
  double d_now = std::numeric_limits<double>::infinity(), speed_limit, total_limit;
  if (visible) {
    d_now = clearance(pts_now, human->points, radius);
    for (Eigen::Index i = 0; i < n_pts; ++i) {  // direction to each arm point's nearest person point
      Eigen::Index nearest = 0;
      double best = std::numeric_limits<double>::infinity();
      for (Eigen::Index j = 0; j < human->points.rows(); ++j) {
        const double d = (human->points.row(j) - pts_now.row(i)).norm();
        if (d < best) {
          best = d;
          nearest = j;
        }
      }
      unit.row(i) = (human->points.row(nearest) - pts_now.row(i)) / std::max(best, 1e-9);
      allowed_closing[i] = speed_limit_at(best - radius) * dt;
    }
    speed_limit = speed_limit_at(d_now);
    total_limit = cfg_.max_speed;
  } else {
    speed_limit = total_limit = cfg_.blind_speed;
    reasons |= reason::kHumanNotVisible;
  }

  // 4. Shrink the step until every point respects its limits. Joints move points along arcs, so the
  // actual scaled step is re-checked with FK rather than assumed linear.
  double scale = 1.0;
  JointVector q_candidate = q;
  bool satisfied = false;
  for (int iter = 0; iter < 10; ++iter) {
    const ArmPoints disp = arm_points(q_candidate) - pts_now;
    double r_total = 0.0, r_close = 0.0;
    for (Eigen::Index i = 0; i < n_pts; ++i) {
      r_total = std::max(r_total, disp.row(i).norm() / (total_limit * dt));
      if (visible) r_close = std::max(r_close, std::max(0.0, disp.row(i).dot(unit.row(i))) / allowed_closing[i]);
    }
    const double ratio = std::max(r_total, r_close);
    if (ratio <= 1.0 + 1e-6) {
      satisfied = true;
      break;
    }
    reasons |= (r_close >= r_total) ? reason::kClosingSpeed : reason::kSpeed;
    scale /= ratio;
    q_candidate = q_current + scale * (q - q_current);
  }
  if (!satisfied) return finish(q_current, q_proposed, reasons | reason::kSpeed, d_now, speed_limit);
  q = q_candidate;

  // 2 + 3. Verify the exact command (a shortened step along an arc can end closer than the full one),
  // and with sweep_checks, poses on the way there too.
  const double ws_now = workspace_violation(pts_now);
  for (int k = 1; k <= cfg_.sweep_checks + 1; ++k) {
    const double s = static_cast<double>(k) / (cfg_.sweep_checks + 1);
    const ArmPoints pts = arm_points(q_current + s * (q - q_current));
    if (workspace_violation(pts) > ws_now + 1e-9) {
      return finish(q_current, q_proposed, reasons | reason::kWorkspace, d_now, 0.0);
    }
    if (visible) {
      const double d = clearance(pts, human->points, radius);
      if (d < cfg_.stop_distance && d < d_now) {
        return finish(q_current, q_proposed, reasons | reason::kTooClose, d_now, 0.0);
      }
    }
  }
  return finish(q, q_proposed, reasons, d_now, speed_limit);
}

}  // namespace rac
