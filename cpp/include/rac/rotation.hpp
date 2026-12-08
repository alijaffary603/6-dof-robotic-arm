#pragma once

#include "rac/types.hpp"

namespace rac {

/// Rotation matrix -> rotation vector (axis * angle). Robust near 0 and near 180 degrees.
Vec3 log_so3(const Mat3& R);

/// World-frame rotation vector that turns `current` into `target`.
Vec3 rotation_error(const Mat3& current, const Mat3& target);

/// Some unit vector perpendicular to v (v must be non-zero).
Vec3 any_perpendicular(const Vec3& v);

}  // namespace rac
