#pragma once

#include <cstdint>
#include <limits>

#include "rac/kinematics.hpp"

namespace rac {

/// Every motion command passes through here before it reaches the arm. Learned or scripted
/// controllers only PROPOSE; the shield decides what is sent. Ported rule for rule from the original
/// Python shield (kept as the test oracle, tests/oracle/numpy_shield.py), plus v2 additions that are
/// off unless configured (sweep checks, held object, person uncertainty).
///
/// Rules (1, 5 and 4 shrink the step; 2 and 3 then verify the exact command sent):
///   1. Joint limits   - clamp the target to the limits minus a margin.
///   5. Joint speed    - scale the whole step so no joint exceeds max_joint_speed.
///   4. Closing speed  - each arm point may move TOWARD the person no faster than a limit that falls
///                       with distance (min_speed at stop_distance .. max_speed at slow_distance);
///                       any point, any direction, no faster than max_speed. Unseen person: blind_speed.
///   2. Workspace      - refuse a step that takes the arm further below min_z / beyond max_radius.
///   3. Stop zone      - inside stop_distance, refuse any step that ends closer to the person.
/// The arm only ever moves along the straight joint-space line toward the clamped target; rules only
/// shrink how far along it. No allocation in filter().
struct ShieldConfig {
  double stop_distance = 0.08;
  double slow_distance = 0.35;
  double max_speed = 0.25;
  double min_speed = 0.03;
  double blind_speed = 0.05;
  double perception_timeout = 0.5;
  double joint_limit_margin = 0.0349;  ///< rad
  double min_z = 0.02;
  double max_radius = 0.45;
  double max_joint_speed = 1.5708;  ///< rad/s
  // ---- v2 additions (0 = off, which reproduces the original shield exactly)
  int sweep_checks = 0;          ///< extra poses checked between this tick's start and end (rules 2 and 3)
  double person_radius = 0.0;    ///< m around each tracked point (hand size, tracking error)
  double person_speed = 0.0;     ///< m/s: the radius grows by this times the observation's age
};

inline constexpr int kMaxHumanPoints = 32;
inline constexpr int kMaxArmPoints = 2 * kMaxDof + 3;  ///< joints + tool, link midpoints, held object
using HumanPoints = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor, kMaxHumanPoints, 3>;
using ArmPoints = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor, kMaxArmPoints, 3>;

struct HumanObservation {
  HumanPoints points;  ///< world frame, m
  double timestamp = -std::numeric_limits<double>::infinity();  ///< same clock as `now`
};

namespace reason {
inline constexpr std::uint32_t kJointLimit = 1u << 0;
inline constexpr std::uint32_t kJointSpeed = 1u << 1;
inline constexpr std::uint32_t kHumanNotVisible = 1u << 2;
inline constexpr std::uint32_t kClosingSpeed = 1u << 3;
inline constexpr std::uint32_t kSpeed = 1u << 4;
inline constexpr std::uint32_t kWorkspace = 1u << 5;
inline constexpr std::uint32_t kTooClose = 1u << 6;
inline constexpr int kCount = 7;
const char* name(std::uint32_t bit);
}  // namespace reason

struct ShieldDecision {
  JointVector q;                ///< the joint target that is safe to send
  bool intervened = false;      ///< q differs from what was proposed
  std::uint32_t reasons = 0;    ///< reason:: bits
  double min_distance = std::numeric_limits<double>::infinity();  ///< arm to person now (inf: not visible)
  double speed_limit = 0.0;     ///< m/s that applied
};

class SafetyShield {
 public:
  SafetyShield(ArmModel model, const ShieldConfig& config);

  /// human == nullptr (or no points): nobody seen.
  ShieldDecision filter(const JointVector& q_current, const JointVector& q_proposed, double dt,
                        const HumanObservation* human, double now) const;

  /// Points checked against the person: every joint, the tool, each link's midpoint, and the middle
  /// and end of a held object.
  ArmPoints arm_points(const JointVector& q) const;
  double speed_limit_at(double distance) const;

  /// A held object sticking out past the tool point along the gripper axis (m); 0 = nothing held.
  void set_held_length(double length) { held_length_ = length; }
  double held_length() const { return held_length_; }
  const ShieldConfig& config() const { return cfg_; }
  const ArmModel& model() const { return model_; }

 private:
  double workspace_violation(const ArmPoints& pts) const;
  double clearance(const ArmPoints& pts, const HumanPoints& person, double radius) const;
  ShieldDecision finish(const JointVector& q, const JointVector& q_proposed, std::uint32_t reasons, double d,
                        double speed_limit) const;

  ArmModel model_;
  ShieldConfig cfg_;
  double held_length_ = 0.0;
};

}  // namespace rac
