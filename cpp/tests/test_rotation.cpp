#include <gtest/gtest.h>

#include <array>
#include <numbers>
#include <random>

#include "rac/rotation.hpp"

namespace rac {
namespace {

TEST(Rotation, LogSo3InvertsAngleAxisIncludingEdgeCases) {
  std::mt19937_64 rng(2);
  std::normal_distribution<double> n(0.0, 1.0);
  for (const double angle : {1e-9, 1e-5, 0.3, 2.0, std::numbers::pi - 1e-3, std::numbers::pi - 1e-6}) {
    for (int k = 0; k < 20; ++k) {
      const Vec3 axis = Vec3(n(rng), n(rng), n(rng)).normalized();
      const Mat3 R = Eigen::AngleAxisd(angle, axis).toRotationMatrix();
      const Vec3 v = log_so3(R);
      if (angle < 1e-6) {
        EXPECT_LT((v - angle * axis).norm(), 1e-12);
      } else {
        const Mat3 back = Eigen::AngleAxisd(v.norm(), v.normalized()).toRotationMatrix();
        EXPECT_LT((back - R).cwiseAbs().maxCoeff(), 1e-6) << "angle " << angle;
      }
    }
  }
}

TEST(Rotation, RotationErrorTurnsCurrentIntoTarget) {
  const Mat3 A = Eigen::AngleAxisd(0.4, Vec3(1, 2, 3).normalized()).toRotationMatrix();
  const Mat3 B = Eigen::AngleAxisd(-1.1, Vec3(-2, 0.5, 1).normalized()).toRotationMatrix();
  const Vec3 e = rotation_error(A, B);
  const Mat3 applied = Eigen::AngleAxisd(e.norm(), e.normalized()).toRotationMatrix() * A;
  EXPECT_LT((applied - B).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(Rotation, AnyPerpendicularIsUnitAndPerpendicular) {
  // Explicit Vec3s: Eigen's UnitX() etc. are expression templates, not Vec3 values.
  const std::array<Vec3, 4> vectors{Vec3::UnitX(), Vec3::UnitY(), Vec3::UnitZ(), Vec3(1, 1, 1).normalized()};
  for (const Vec3& v : vectors) {
    const Vec3 p = any_perpendicular(v);
    EXPECT_NEAR(p.norm(), 1.0, 1e-12);
    EXPECT_NEAR(p.dot(v), 0.0, 1e-12);
  }
}

}  // namespace
}  // namespace rac
