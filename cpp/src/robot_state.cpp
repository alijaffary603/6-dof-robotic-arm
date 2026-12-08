#include "rac/robot_state.hpp"

namespace rac {

const char* to_string(RobotState s) {
  switch (s) {
    case RobotState::kDisabled: return "disabled";
    case RobotState::kEnabling: return "enabling";
    case RobotState::kReady: return "ready";
    case RobotState::kActive: return "active";
    case RobotState::kHolding: return "holding";
    case RobotState::kFault: return "fault";
    case RobotState::kEStop: return "estop";
  }
  return "?";
}

const char* to_string(RobotEvent e) {
  switch (e) {
    case RobotEvent::kEnable: return "enable";
    case RobotEvent::kEnabled: return "enabled";
    case RobotEvent::kDisable: return "disable";
    case RobotEvent::kStart: return "start";
    case RobotEvent::kHold: return "hold";
    case RobotEvent::kResume: return "resume";
    case RobotEvent::kStop: return "stop";
    case RobotEvent::kAcknowledge: return "acknowledge";
    case RobotEvent::kEStopPressed: return "estop_pressed";
    case RobotEvent::kEStopReleased: return "estop_released";
  }
  return "?";
}

bool StateMachine::torque_wanted() const {
  switch (state_) {
    case RobotState::kEnabling:
    case RobotState::kReady:
    case RobotState::kActive:
    case RobotState::kHolding: return true;
    case RobotState::kFault: return torque_before_fault_;
    case RobotState::kDisabled:
    case RobotState::kEStop: return false;
  }
  return false;
}

bool StateMachine::set_faults(std::uint32_t mask) {
  faults_ = mask;
  if (mask == 0 || state_ == RobotState::kFault || state_ == RobotState::kEStop) return false;
  torque_before_fault_ = torque_wanted();
  return to(RobotState::kFault);
}

bool StateMachine::handle(RobotEvent e) {
  using S = RobotState;
  using E = RobotEvent;

  // The e-stop wins from anywhere.
  if (e == E::kEStopPressed) {
    estop_released_ = false;
    return to(S::kEStop);
  }
  if (e == E::kEStopReleased) {
    estop_released_ = true;
    return true;  // released is not enough: an operator still has to acknowledge
  }

  switch (state_) {
    case S::kDisabled:
      if (e == E::kEnable && faults_ == 0) return to(S::kEnabling);
      if (e == E::kDisable) return true;
      return false;

    case S::kEnabling:
      if (e == E::kEnabled) return to(S::kReady);
      if (e == E::kDisable) return to(S::kDisabled);
      return false;

    case S::kReady:
      if (e == E::kStart) return to(S::kActive);
      if (e == E::kDisable) return to(S::kDisabled);
      if (e == E::kStop || e == E::kHold) return true;
      return false;

    case S::kActive:
      // No kDisable here: cutting torque mid-motion drops the arm. Hold or stop first.
      if (e == E::kHold) return to(S::kHolding);
      if (e == E::kStop) return to(S::kReady);
      if (e == E::kStart || e == E::kResume) return true;
      return false;

    case S::kHolding:
      if (e == E::kResume) return to(S::kActive);
      if (e == E::kStop) return to(S::kReady);
      if (e == E::kDisable) return to(S::kDisabled);
      if (e == E::kHold) return true;
      return false;

    case S::kFault:
      if (e == E::kAcknowledge && faults_ == 0) return to(torque_before_fault_ ? S::kReady : S::kDisabled);
      if (e == E::kDisable) {  // stay in Fault, but with torque off
        torque_before_fault_ = false;
        return true;
      }
      return false;

    case S::kEStop:
      if (e == E::kAcknowledge && estop_released_) return to(S::kDisabled);
      return false;
  }
  return false;
}

}  // namespace rac
