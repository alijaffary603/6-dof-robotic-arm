#pragma once

#include <array>
#include <cstdint>

#include "rac/fault_monitor.hpp"
#include "rac/motion_limiter.hpp"
#include "rac/robot_state.hpp"
#include "rac/safety_shield.hpp"

namespace rac {

/// One control tick, the same for simulation, hardware and replay. No I/O, no clock (the caller passes
/// `now`), no allocation. Split in two so the task that proposes motion can live elsewhere (Python today):
///
///   begin(now, measurement, ...)   faults -> robot state -> operator requests. Says whether to ask the task.
///   (task proposes a joint target from reference(), only if asked)
///   finish(target, person, now)    motion limiter -> safety shield verifies the exact command.
///
/// Rules: only Active moves toward a task's target; other torque-on states come to rest smoothly (a stop
/// target computed once per stop); a Fault holds right where the reference is; with torque off the
/// reference follows the measured arm, so enabling never jumps.
struct CoreConfig {
  double dt = 0.02;
  JointVector max_velocity, max_acceleration, max_jerk;
  FaultLimits faults;
  ShieldConfig shield;
  /// s between sending a command and seeing its effect in a measurement (command + measurement latency).
  /// The tracking check compares each measurement with the reference from that long ago, not with the
  /// newest one: otherwise ordinary latency at speed looks like a blocked arm.
  double tracking_delay = 0.0;
};

struct Refusal {
  RobotEvent event;
  RobotState state;  ///< the state it was refused in
};

struct BeginResult {
  bool task_should_propose = false;  ///< Active with torque on: ask the task, then call finish()
  RobotState before = RobotState::kDisabled, after = RobotState::kDisabled;
  FaultReport report;           ///< from the FaultMonitor
  std::uint32_t fault_mask = 0; ///< report.mask | extra faults
  static constexpr int kMaxRefusals = 16;
  std::array<Refusal, kMaxRefusals> refused{};
  int refused_count = 0;
};

struct CoreOutput {
  JointVector q_command;
  bool torque = false;  ///< should the servos have torque on
  RobotState state = RobotState::kDisabled;
  bool shield_ran = false;
  ShieldDecision shield;
};

class ControlCore {
 public:
  static constexpr int kMaxRequests = 16;

  ControlCore(const ArmModel& model, const CoreConfig& config);

  /// Operator command, applied at the next begin(). False if the queue is full.
  bool request(RobotEvent event);

  /// extra_faults: fault bits found elsewhere (e.g. the board is holding). torque_on: the servos report
  /// torque on. estop: the e-stop input.
  BeginResult begin(double now, const Measurement& m, std::uint32_t extra_faults, bool torque_on, bool estop);

  /// q_target: the task's proposal, or nullptr (nothing proposed / not asked). held_length: an object in
  /// the gripper sticking out past the tool point (m), for the shield.
  CoreOutput finish(const JointVector* q_target, const HumanObservation* human, double now, double held_length);

  RobotState state() const { return sm_.state(); }
  StateMachine& state_machine() { return sm_; }
  bool has_reference() const { return has_ref_; }
  const JointVector& reference() const { return q_ref_; }  ///< valid if has_reference()
  SafetyShield& shield() { return shield_; }
  const MotionLimiter& limiter() const { return limiter_; }
  const CoreConfig& config() const { return cfg_; }

 private:
  void finish_enabling(const Measurement& m, bool torque_on);
  void sync_to(const JointVector& q);
  bool complete(const Measurement& m) const;
  JointVector positions(const Measurement& m) const;
  JointVector rest_target() const;

  ArmModel model_;
  CoreConfig cfg_;
  SafetyShield shield_;
  MotionLimiter limiter_;
  FaultMonitor monitor_;
  StateMachine sm_;
  JointVector q_ref_, rest_, last_measured_;
  bool has_ref_ = false, has_rest_ = false, have_measured_ = false;
  bool torque_path_ = false;  ///< decided in begin(), used by finish()
  static constexpr int kRefHistory = 32;  ///< ticks of past references kept for the tracking check
  std::array<JointVector, kRefHistory> ref_history_{};
  int history_count_ = 0, history_head_ = 0;
  void remember_reference();
  const JointVector* delayed_reference() const;
  std::array<RobotEvent, kMaxRequests> requests_{};
  int request_count_ = 0;
};

}  // namespace rac
