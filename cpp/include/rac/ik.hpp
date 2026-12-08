#pragma once

#include <cstdint>

#include "rac/kinematics.hpp"

namespace rac {

/// Inverse kinematics by damped least squares:  dq = J^T (J J^T + lambda^2 I)^-1 e
///
/// Orientation modes:
///   kNone - position only
///   kFull - full 3-D orientation
///   kAxis - only the tool's +z (approach) axis is constrained; wrist roll is free.
///           "Point the gripper at the palm, any roll is fine" frees a degree of freedom.
enum class OrientationMode { kNone, kFull, kAxis };

struct IkTarget {
  Vec3 position = Vec3::Zero();
  OrientationMode mode = OrientationMode::kNone;
  Mat3 rotation = Mat3::Identity();  ///< used when mode == kFull
  Vec3 axis = Vec3::UnitZ();         ///< used when mode == kAxis (normalized internally)
};

struct IkOptions {
  double position_tolerance = 1e-3;                     ///< m
  double orientation_tolerance = 0.017453292519943295;  ///< rad (1 degree)
  int max_iterations = 100;
  double damping = 0.01;  ///< lambda
  double max_step = 0.25;  ///< rad, largest joint change per iteration
  /// Converts radians into "meters" so position and orientation errors can be traded off:
  /// 0.2 means 1 rad of orientation error counts like 20 cm of position error.
  double orientation_weight = 0.2;
  /// Retries from random poses if the first attempt fails. For one-off targets only:
  /// inside a tracking loop random restarts make the arm jump.
  int restarts = 0;
  std::uint64_t seed = 0;  ///< restarts are deterministic for a given seed
};

struct IkResult {
  JointVector q;
  bool success = false;
  double position_error = 0.0;     ///< m
  double orientation_error = 0.0;  ///< rad
  int iterations = 0;
  /// Smallest singular value of the position Jacobian at q (m/rad). Near zero means the
  /// arm is near a singularity, e.g. fully stretched, where some directions are unreachable.
  double min_singular_value = 0.0;
};

/// Throws std::invalid_argument for a wrong-sized seed, a zero axis in kAxis mode, or
/// non-finite target values.
IkResult solve_ik(const ArmModel& model, const IkTarget& target, const JointVector& seed,
                  const IkOptions& options = {});

/// Smallest singular value of the 3xN position Jacobian (allocation-free, via the 3x3 J J^T).
double position_min_singular_value(const Jacobian& J);

}  // namespace rac
