#include "rac/kinematics.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace rac {
namespace {

bool finite(const Vec3& v) { return v.allFinite(); }

}  // namespace

ArmModel::ArmModel(std::vector<JointSpec> joints, const Vec3& tool_offset)
    : joints_(std::move(joints)), tool_offset_(tool_offset) {
  if (joints_.empty()) {
    throw std::invalid_argument("ArmModel: the chain has no joints");
  }
  if (joints_.size() > static_cast<std::size_t>(kMaxDof)) {
    throw std::invalid_argument("ArmModel: " + std::to_string(joints_.size()) + " joints exceeds kMaxDof (" +
                                std::to_string(kMaxDof) + ")");
  }
  if (!finite(tool_offset_)) {
    throw std::invalid_argument("ArmModel: tool_offset is not finite");
  }
  dof_ = static_cast<int>(joints_.size());
  lower_.resize(dof_);
  upper_.resize(dof_);
  for (int i = 0; i < dof_; ++i) {
    JointSpec& j = joints_[static_cast<std::size_t>(i)];
    const double norm = j.axis.norm();
    if (!finite(j.origin) || !finite(j.axis) || !std::isfinite(j.lower) || !std::isfinite(j.upper)) {
      throw std::invalid_argument("ArmModel: joint '" + j.name + "' has non-finite values");
    }
    if (norm < 1e-12) {
      throw std::invalid_argument("ArmModel: joint '" + j.name + "' has a zero axis");
    }
    if (!(j.lower < j.upper)) {
      throw std::invalid_argument("ArmModel: joint '" + j.name + "' needs lower < upper");
    }
    j.axis /= norm;
    lower_[i] = j.lower;
    upper_[i] = j.upper;
  }
}

void ArmModel::check_size(const JointVector& q) const {
  if (q.size() != dof_) {
    throw std::invalid_argument("expected " + std::to_string(dof_) + " joint angles, got " +
                                std::to_string(q.size()));
  }
}

JointVector ArmModel::clamp(const JointVector& q, double margin) const {
  check_size(q);
  return q.array().max(lower_.array() + margin).min(upper_.array() - margin).matrix();
}

bool ArmModel::within_limits(const JointVector& q, double tol) const {
  check_size(q);
  return ((q.array() >= lower_.array() - tol) && (q.array() <= upper_.array() + tol)).all();
}

void ArmModel::frames(const JointVector& q, Frames& out) const {
  check_size(q);
  Pose T = Pose::Identity();
  for (int i = 0; i < dof_; ++i) {
    const JointSpec& j = joints_[static_cast<std::size_t>(i)];
    T = T * Eigen::Translation3d(j.origin) * Eigen::AngleAxisd(q[i], j.axis);
    out.pose[static_cast<std::size_t>(i)] = T;
  }
  out.pose[static_cast<std::size_t>(dof_)] = T * Eigen::Translation3d(tool_offset_);
  out.count = dof_ + 1;
}

Frames ArmModel::frames(const JointVector& q) const {
  Frames f;
  frames(q, f);
  return f;
}

Pose ArmModel::fk(const JointVector& q) const { return frames(q).tool(); }

PointList ArmModel::points(const JointVector& q) const {
  const Frames f = frames(q);
  PointList p(f.count, 3);
  for (int i = 0; i < f.count; ++i) {
    p.row(i) = f.pose[static_cast<std::size_t>(i)].translation().transpose();
  }
  return p;
}

void ArmModel::jacobian(const Frames& f, Jacobian& J) const {
  const Vec3 p_tool = f.tool().translation();
  J.resize(6, dof_);
  for (int i = 0; i < dof_; ++i) {
    const Pose& T = f.pose[static_cast<std::size_t>(i)];
    const Vec3 z = T.linear() * joints_[static_cast<std::size_t>(i)].axis;  // joint axis in world
    J.block<3, 1>(0, i) = z.cross(p_tool - T.translation());
    J.block<3, 1>(3, i) = z;
  }
}

Jacobian ArmModel::jacobian(const JointVector& q) const {
  Jacobian J;
  jacobian(frames(q), J);
  return J;
}

}  // namespace rac
