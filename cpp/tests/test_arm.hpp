#pragma once

#include <numbers>
#include <random>

#include "rac/kinematics.hpp"

namespace rac::test {

inline double deg(double d) { return d * std::numbers::pi / 180.0; }

/// Same placeholder geometry as config/robot.yaml (the Python parity tests use the real file).
inline ArmModel placeholder_arm() {
  return ArmModel(
      {
          {"base_yaw", {0, 0, 0.06}, {0, 0, 1}, deg(-90), deg(90)},
          {"shoulder_pitch", {0, 0, 0.04}, {0, 1, 0}, deg(-90), deg(90)},
          {"elbow_pitch", {0, 0, 0.12}, {0, 1, 0}, deg(-45), deg(135)},
          {"forearm_roll", {0, 0, 0.06}, {0, 0, 1}, deg(-90), deg(90)},
          {"wrist_pitch", {0, 0, 0.06}, {0, 1, 0}, deg(-90), deg(90)},
          {"wrist_roll", {0, 0, 0.04}, {0, 0, 1}, deg(-90), deg(90)},
      },
      Vec3(0, 0, 0.06));
}

inline JointVector home() {
  JointVector q(6);
  q << 0, deg(10), deg(80), 0, 0, 0;
  return q;
}

inline JointVector random_within(const ArmModel& m, std::mt19937_64& rng, double margin = 0.0) {
  JointVector q(m.dof());
  for (int i = 0; i < m.dof(); ++i) {
    std::uniform_real_distribution<double> u(m.lower()[i] + margin, m.upper()[i] - margin);
    q[i] = u(rng);
  }
  return q;
}

}  // namespace rac::test
