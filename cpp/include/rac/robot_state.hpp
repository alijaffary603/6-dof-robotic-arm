#pragma once

#include <cstdint>

namespace rac {

/// What the robot is doing, from the operator's point of view.
///
///   Disabled  torque off. The arm can be moved by hand (and will sag under gravity).
///   Enabling  torque being switched on; waiting for the servos to confirm and hold.
///   Ready     torque on, holding position, no task running.
///   Active    a task (e.g. a handover) is moving the arm. The ONLY state that allows motion.
///   Holding   task paused (person lost, operator pause): holds position, can resume.
///   Fault     something is wrong (see FaultMonitor). Holds position if it can. Needs an operator
///             acknowledge once the cause is gone.
///   EStop     the emergency stop was pressed. Needs release + acknowledge, then re-enable.
enum class RobotState : std::uint8_t { kDisabled, kEnabling, kReady, kActive, kHolding, kFault, kEStop };

enum class RobotEvent : std::uint8_t {
  kEnable,         ///< operator: switch torque on
  kEnabled,        ///< servos confirmed torque on and holding
  kDisable,        ///< operator: torque off (never while Active)
  kStart,          ///< begin a task
  kHold,           ///< pause the task
  kResume,         ///< continue a paused task
  kStop,           ///< end the task, keep holding
  kAcknowledge,    ///< operator: the fault / e-stop has been dealt with
  kEStopPressed,   ///< from the e-stop input
  kEStopReleased,  ///< from the e-stop input
};

const char* to_string(RobotState s);
const char* to_string(RobotEvent e);

/// The allowed transitions between RobotStates, and nothing else.
///
/// Faults are not events: call set_faults() every tick with the FaultMonitor's mask. Any active
/// fault forces Fault (from every state except EStop, which dominates). An acknowledge is only
/// accepted once the mask is clear, and returns to Ready if torque was on when the fault hit,
/// otherwise to Disabled.
class StateMachine {
 public:
  RobotState state() const { return state_; }
  std::uint32_t faults() const { return faults_; }

  /// Returns true if the event was accepted (the state may be unchanged, e.g. kHold while Holding).
  /// Returns false, and changes nothing, if the event isn't allowed in the current state.
  bool handle(RobotEvent e);

  /// Feed the current fault mask (0 = no faults). Returns true if this caused a transition to Fault.
  bool set_faults(std::uint32_t mask);

  bool motion_allowed() const { return state_ == RobotState::kActive; }
  /// Should the servos have torque on? (Fault holds position if the hardware still can.)
  bool torque_wanted() const;

 private:
  bool to(RobotState s) {
    state_ = s;
    return true;
  }

  RobotState state_ = RobotState::kDisabled;
  std::uint32_t faults_ = 0;
  bool torque_before_fault_ = false;
  bool estop_released_ = false;
};

}  // namespace rac
