#include "rac/ik.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include "rac/rotation.hpp"

namespace rac {
namespace {

// Task-space sizes are 3 (position) or 6 (position + orientation): fixed capacity, no heap.
using TaskVector = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 6, 1>;
using TaskJacobian = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 6, kMaxDof>;
using TaskSquare = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 6, 6>;

struct AxisError {
  Vec3 vector;
  double angle;
};

AxisError axis_error(const Vec3& z, const Vec3& target) {
  const double cos_a = std::clamp(z.dot(target), -1.0, 1.0);
  const double angle = std::acos(cos_a);
  Vec3 axis = z.cross(target);
  double s = axis.norm();
  if (s < 1e-9) {
    if (cos_a > 0) {
      return {Vec3::Zero(), 0.0};
    }
    axis = any_perpendicular(z);  // pointing exactly backwards: rotate about anything
    s = 1.0;
  }
  return {angle * axis / s, angle};
}

JointVector dls_step(const TaskJacobian& J, const TaskVector& e, double damping) {
  TaskSquare A = J * J.transpose();
  A.diagonal().array() += damping * damping;
  const TaskVector x = A.ldlt().solve(e);
  return J.transpose() * x;
}

double cost(const IkResult& r, double w) { return r.position_error + w * r.orientation_error; }

IkResult solve_once(const ArmModel& model, const IkTarget& target, const Vec3& unit_axis, const JointVector& seed,
                    const IkOptions& opt) {
  const int n = model.dof();
  const double w = opt.orientation_weight;
  const int m = target.mode == OrientationMode::kNone ? 3 : 6;
  JointVector q = model.clamp(seed);
  Frames F;
  Jacobian Jfull;
  TaskJacobian J(m, n);
  TaskVector e(m);
  double pos_err = 0.0;
  double rot_err = 0.0;

  for (int it = 0; it <= opt.max_iterations; ++it) {
    model.frames(q, F);
    const Pose& T = F.tool();
    model.jacobian(F, Jfull);
    const Vec3 e_pos = target.position - T.translation();
    pos_err = e_pos.norm();
    e.head<3>() = e_pos;
    J.topRows<3>() = Jfull.topRows<3>();

    switch (target.mode) {
      case OrientationMode::kFull: {
        const Vec3 e_rot = rotation_error(T.linear(), target.rotation);
        rot_err = e_rot.norm();
        e.tail<3>() = w * e_rot;
        J.bottomRows<3>() = w * Jfull.bottomRows<3>();
        break;
      }
      case OrientationMode::kAxis: {
        const Vec3 z = T.linear().col(2);
        const AxisError ae = axis_error(z, unit_axis);
        rot_err = ae.angle;
        // Rotation about z doesn't move the approach axis: project it out of the angular rows
        // so the solver is free to use that direction for other goals.
        const Mat3 P = Mat3::Identity() - z * z.transpose();
        e.tail<3>() = w * ae.vector;
        J.bottomRows<3>() = w * (P * Jfull.bottomRows<3>());
        break;
      }
      case OrientationMode::kNone:
        rot_err = 0.0;
        break;
    }

    if (pos_err <= opt.position_tolerance && rot_err <= opt.orientation_tolerance) {
      return {q, true, pos_err, rot_err, it, position_min_singular_value(Jfull)};
    }
    if (it == opt.max_iterations) {
      break;
    }

    JointVector dq = dls_step(J, e, opt.damping);
    // Joints already at a limit and being pushed further would just get clamped, which stalls
    // the solver. Freeze them for this step so the other joints compensate.
    bool any_pinned = false;
    bool all_pinned = true;
    for (int i = 0; i < n; ++i) {
      const bool pinned = (q[i] <= model.lower()[i] + 1e-9 && dq[i] < 0) || (q[i] >= model.upper()[i] - 1e-9 && dq[i] > 0);
      any_pinned = any_pinned || pinned;
      all_pinned = all_pinned && pinned;
      if (pinned) {
        J.col(i).setZero();
      }
    }
    if (any_pinned && !all_pinned) {
      dq = dls_step(J, e, opt.damping);
    }
    const double biggest = dq.cwiseAbs().maxCoeff();
    if (biggest > opt.max_step) {
      dq *= opt.max_step / biggest;
    }
    q = model.clamp(q + dq);
  }
  model.frames(q, F);
  model.jacobian(F, Jfull);
  return {q, false, pos_err, rot_err, opt.max_iterations, position_min_singular_value(Jfull)};
}

}  // namespace

double position_min_singular_value(const Jacobian& J) {
  const Mat3 A = J.topRows<3>() * J.topRows<3>().transpose();
  const Eigen::SelfAdjointEigenSolver<Mat3> eig(A, Eigen::EigenvaluesOnly);
  return std::sqrt(std::max(0.0, eig.eigenvalues()[0]));  // eigenvalues are sorted ascending
}

IkResult solve_ik(const ArmModel& model, const IkTarget& target, const JointVector& seed, const IkOptions& opt) {
  model.check_size(seed);
  if (!target.position.allFinite() || !seed.allFinite()) {
    throw std::invalid_argument("solve_ik: target position and seed must be finite");
  }
  Vec3 unit_axis = Vec3::UnitZ();
  if (target.mode == OrientationMode::kAxis) {
    const double norm = target.axis.norm();
    if (!(norm > 1e-12) || !target.axis.allFinite()) {
      throw std::invalid_argument("solve_ik: target axis must be non-zero and finite");
    }
    unit_axis = target.axis / norm;
  }
  if (target.mode == OrientationMode::kFull && !target.rotation.allFinite()) {
    throw std::invalid_argument("solve_ik: target rotation must be finite");
  }

  IkResult best = solve_once(model, target, unit_axis, seed, opt);
  if (best.success || opt.restarts <= 0) {
    return best;
  }
  std::mt19937_64 rng(opt.seed);
  JointVector q0(model.dof());
  for (int r = 0; r < opt.restarts; ++r) {
    for (int i = 0; i < model.dof(); ++i) {
      std::uniform_real_distribution<double> u(model.lower()[i], model.upper()[i]);
      q0[i] = u(rng);
    }
    IkResult result = solve_once(model, target, unit_axis, q0, opt);
    if (result.success) {
      return result;
    }
    if (cost(result, opt.orientation_weight) < cost(best, opt.orientation_weight)) {
      best = result;
    }
  }
  return best;
}

}  // namespace rac
