#include "rac/rotation.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace rac {

Vec3 log_so3(const Mat3& R) {
  const double cos_angle = std::clamp((R.trace() - 1.0) / 2.0, -1.0, 1.0);
  const double angle = std::acos(cos_angle);
  const Vec3 skew(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  if (angle < 1e-7) {
    return 0.5 * skew;
  }
  if (std::numbers::pi - angle < 1e-4) {
    // Near 180 degrees the skew part (2 sin(angle) n) is too small to give the axis accurately.
    // The symmetric part does, for any angle:  (R + R^T)/2 = cos(angle) I + (1 - cos(angle)) n n^T.
    const Mat3 nnT = (0.5 * (R + R.transpose()) - cos_angle * Mat3::Identity()) / (1.0 - cos_angle);
    Eigen::Index i = 0;
    nnT.diagonal().maxCoeff(&i);
    Vec3 n = nnT.col(i) / std::sqrt(nnT(i, i));
    // n n^T can't tell n from -n, but the skew part can. Picking the wrong sign means a rotation
    // of (2 pi - angle) instead of angle: an error of 2 (pi - angle). The original Python version
    // had exactly this bug.
    if (n.dot(skew) < 0.0) {
      n = -n;
    }
    return angle * n;
  }
  return angle / (2.0 * std::sin(angle)) * skew;
}

Vec3 rotation_error(const Mat3& current, const Mat3& target) { return log_so3(target * current.transpose()); }

Vec3 any_perpendicular(const Vec3& v) {
  const Vec3 helper = std::abs(v.x()) < 0.9 ? Vec3::UnitX() : Vec3::UnitY();
  return v.cross(helper).normalized();
}

}  // namespace rac
