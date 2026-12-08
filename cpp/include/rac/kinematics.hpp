#pragma once

#include <array>
#include <string>
#include <vector>

#include "rac/types.hpp"

namespace rac {

struct JointSpec {
  std::string name;
  Vec3 origin = Vec3::Zero();  ///< offset from the previous joint frame, in that frame (m)
  Vec3 axis = Vec3::UnitZ();   ///< rotation axis in this joint's frame (normalized by ArmModel)
  double lower = 0.0;          ///< joint limit (rad)
  double upper = 0.0;          ///< joint limit (rad)
};

/// World poses of every joint frame followed by the tool. Fixed capacity, no heap.
struct Frames {
  std::array<Pose, kMaxDof + 1> pose{};
  int count = 0;  ///< dof + 1
  [[nodiscard]] const Pose& tool() const { return pose[static_cast<std::size_t>(count - 1)]; }
};

/// Serial chain of revolute joints.
///
/// Each joint frame is  T_i = T_(i-1) * Trans(origin_i) * Rot(axis_i, q_i),
/// which is exactly how MuJoCo nests bodies, so this model and the simulator agree.
/// The tool frame is the last joint frame translated by `tool_offset`.
class ArmModel {
 public:
  /// Throws std::invalid_argument for an empty chain, more than kMaxDof joints,
  /// a zero axis, non-finite values, or lower >= upper.
  ArmModel(std::vector<JointSpec> joints, const Vec3& tool_offset);

  [[nodiscard]] int dof() const { return dof_; }
  [[nodiscard]] const std::vector<JointSpec>& joints() const { return joints_; }
  [[nodiscard]] const Vec3& tool_offset() const { return tool_offset_; }
  [[nodiscard]] const JointVector& lower() const { return lower_; }
  [[nodiscard]] const JointVector& upper() const { return upper_; }

  [[nodiscard]] JointVector clamp(const JointVector& q, double margin = 0.0) const;
  [[nodiscard]] bool within_limits(const JointVector& q, double tol = 1e-9) const;

  void frames(const JointVector& q, Frames& out) const;
  [[nodiscard]] Frames frames(const JointVector& q) const;
  [[nodiscard]] Pose fk(const JointVector& q) const;
  [[nodiscard]] PointList points(const JointVector& q) const;

  /// Geometric Jacobian at the tool point: rows 0-2 linear velocity, rows 3-5 angular velocity.
  void jacobian(const Frames& frames, Jacobian& out) const;
  [[nodiscard]] Jacobian jacobian(const JointVector& q) const;

  /// Throws std::invalid_argument unless q has exactly dof() entries.
  void check_size(const JointVector& q) const;

 private:
  std::vector<JointSpec> joints_;
  Vec3 tool_offset_;
  JointVector lower_;
  JointVector upper_;
  int dof_ = 0;
};

}  // namespace rac
