#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace rac {

// Maximum supported degrees of freedom. Joint-space types are fixed-CAPACITY Eigen
// matrices: their size is chosen at runtime but storage lives inline (on the stack),
// so kinematics and IK never allocate. That matters once they run inside the control loop.
inline constexpr int kMaxDof = 8;

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Pose = Eigen::Isometry3d;

using JointVector = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, kMaxDof, 1>;
using Jacobian = Eigen::Matrix<double, 6, Eigen::Dynamic, Eigen::ColMajor, 6, kMaxDof>;
// One row per point: every joint origin, then the tool.
using PointList = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor, kMaxDof + 1, 3>;

}  // namespace rac
