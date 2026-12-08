#include <gtest/gtest.h>

#include <array>

#include "rac/fault_monitor.hpp"
#include "rac/robot_state.hpp"

namespace rac {
namespace {

using E = RobotEvent;
using S = RobotState;

constexpr std::array<E, 10> kAllEvents = {E::kEnable, E::kEnabled,     E::kDisable,      E::kStart,
                                          E::kHold,   E::kResume,      E::kStop,         E::kAcknowledge,
                                          E::kEStopPressed, E::kEStopReleased};

StateMachine in_state(S target) {
  StateMachine sm;
  auto must = [&sm](E e) { ASSERT_TRUE(sm.handle(e)) << to_string(e); };
  switch (target) {
    case S::kDisabled: break;
    case S::kEnabling: must(E::kEnable); break;
    case S::kReady: must(E::kEnable); must(E::kEnabled); break;
    case S::kActive: must(E::kEnable); must(E::kEnabled); must(E::kStart); break;
    case S::kHolding: must(E::kEnable); must(E::kEnabled); must(E::kStart); must(E::kHold); break;
    case S::kFault: must(E::kEnable); must(E::kEnabled); sm.set_faults(fault::kStale); break;
    case S::kEStop: must(E::kEStopPressed); break;
  }
  EXPECT_EQ(sm.state(), target);
  return sm;
}

// The full transition table: (from, event) -> expected state, or "rejected" (state unchanged).
struct Row {
  S from;
  E event;
  bool accepted;
  S to;
};

TEST(StateMachine, StartsDisabledWithNoMotionAndNoTorque) {
  StateMachine sm;
  EXPECT_EQ(sm.state(), S::kDisabled);
  EXPECT_FALSE(sm.motion_allowed());
  EXPECT_FALSE(sm.torque_wanted());
}

TEST(StateMachine, EveryEventInEveryStateDoesExactlyWhatTheTableSays) {
  const Row table[] = {
      {S::kDisabled, E::kEnable, true, S::kEnabling},  {S::kDisabled, E::kDisable, true, S::kDisabled},
      {S::kEnabling, E::kEnabled, true, S::kReady},    {S::kEnabling, E::kDisable, true, S::kDisabled},
      {S::kReady, E::kStart, true, S::kActive},        {S::kReady, E::kDisable, true, S::kDisabled},
      {S::kReady, E::kStop, true, S::kReady},          {S::kReady, E::kHold, true, S::kReady},
      {S::kActive, E::kHold, true, S::kHolding},       {S::kActive, E::kStop, true, S::kReady},
      {S::kActive, E::kStart, true, S::kActive},       {S::kActive, E::kResume, true, S::kActive},
      {S::kHolding, E::kResume, true, S::kActive},     {S::kHolding, E::kStop, true, S::kReady},
      {S::kHolding, E::kDisable, true, S::kDisabled},  {S::kHolding, E::kHold, true, S::kHolding},
      {S::kFault, E::kDisable, true, S::kFault},  // torque off, still faulted
  };
  const S states[] = {S::kDisabled, S::kEnabling, S::kReady, S::kActive, S::kHolding, S::kFault, S::kEStop};
  for (S from : states) {
    for (E e : kAllEvents) {
      StateMachine sm = in_state(from);
      bool expect_accept = false;
      S expect_state = from;
      if (e == E::kEStopPressed) {
        expect_accept = true;
        expect_state = S::kEStop;
      } else if (e == E::kEStopReleased) {
        expect_accept = true;
      } else {
        for (const Row& r : table) {
          if (r.from == from && r.event == e) {
            expect_accept = r.accepted;
            expect_state = r.to;
          }
        }
      }
      EXPECT_EQ(sm.handle(e), expect_accept) << to_string(from) << " + " << to_string(e);
      EXPECT_EQ(sm.state(), expect_state) << to_string(from) << " + " << to_string(e);
    }
  }
}

TEST(StateMachine, OnlyActiveAllowsMotion) {
  const S states[] = {S::kDisabled, S::kEnabling, S::kReady, S::kActive, S::kHolding, S::kFault, S::kEStop};
  for (S s : states) EXPECT_EQ(in_state(s).motion_allowed(), s == S::kActive) << to_string(s);
}

TEST(StateMachine, CannotDisableWhileMovingBecauseTheArmWouldDrop) {
  StateMachine sm = in_state(S::kActive);
  EXPECT_FALSE(sm.handle(E::kDisable));
  EXPECT_EQ(sm.state(), S::kActive);
  EXPECT_TRUE(sm.torque_wanted());
}

TEST(StateMachine, AnyFaultForcesFaultFromEveryStateButEStop) {
  const S states[] = {S::kDisabled, S::kEnabling, S::kReady, S::kActive, S::kHolding};
  for (S s : states) {
    StateMachine sm = in_state(s);
    EXPECT_TRUE(sm.set_faults(fault::kOverTemperature)) << to_string(s);
    EXPECT_EQ(sm.state(), S::kFault);
    EXPECT_FALSE(sm.motion_allowed());
  }
  StateMachine sm = in_state(S::kEStop);
  EXPECT_FALSE(sm.set_faults(fault::kUnderVoltage));  // cutting power looks like under-voltage
  EXPECT_EQ(sm.state(), S::kEStop);
}

TEST(StateMachine, FaultKeepsHoldingIfTorqueWasOnAndAcknowledgeNeedsTheCauseGone) {
  StateMachine sm = in_state(S::kActive);
  sm.set_faults(fault::kTracking);
  EXPECT_TRUE(sm.torque_wanted());           // hold position, don't drop the arm
  EXPECT_FALSE(sm.handle(E::kAcknowledge));  // still faulted
  EXPECT_EQ(sm.state(), S::kFault);
  sm.set_faults(0);
  EXPECT_TRUE(sm.handle(E::kAcknowledge));
  EXPECT_EQ(sm.state(), S::kReady);  // not straight back to Active: the task must be restarted
}

TEST(StateMachine, FaultWhileDisabledReturnsToDisabled) {
  StateMachine sm;
  sm.set_faults(fault::kUnderVoltage);
  EXPECT_FALSE(sm.torque_wanted());
  sm.set_faults(0);
  EXPECT_TRUE(sm.handle(E::kAcknowledge));
  EXPECT_EQ(sm.state(), S::kDisabled);
}

TEST(StateMachine, DisableDuringFaultTurnsTorqueOffAndAcknowledgeThenGoesToDisabled) {
  StateMachine sm = in_state(S::kFault);
  ASSERT_TRUE(sm.torque_wanted());
  EXPECT_TRUE(sm.handle(E::kDisable));
  EXPECT_FALSE(sm.torque_wanted());
  sm.set_faults(0);
  EXPECT_TRUE(sm.handle(E::kAcknowledge));
  EXPECT_EQ(sm.state(), S::kDisabled);
}

TEST(StateMachine, CannotEnableWhileAFaultIsActive) {
  StateMachine sm;
  sm.set_faults(fault::kMissingServo);
  sm.set_faults(0);
  sm.handle(E::kAcknowledge);
  sm.set_faults(0);
  EXPECT_TRUE(sm.handle(E::kEnable));  // cleared: fine
  StateMachine sm2;
  sm2.set_faults(fault::kMissingServo);
  EXPECT_FALSE(sm2.handle(E::kEnable));
}

TEST(StateMachine, EStopNeedsReleaseThenAcknowledgeThenReEnable) {
  StateMachine sm = in_state(S::kActive);
  sm.handle(E::kEStopPressed);
  EXPECT_EQ(sm.state(), S::kEStop);
  EXPECT_FALSE(sm.torque_wanted());
  EXPECT_FALSE(sm.handle(E::kAcknowledge));  // still pressed
  sm.handle(E::kEStopReleased);
  EXPECT_EQ(sm.state(), S::kEStop);  // released alone doesn't restart anything
  EXPECT_TRUE(sm.handle(E::kAcknowledge));
  EXPECT_EQ(sm.state(), S::kDisabled);
  EXPECT_FALSE(sm.handle(E::kStart));  // must enable again first
}

TEST(StateMachine, PressingEStopAgainResetsTheRelease) {
  StateMachine sm;
  sm.handle(E::kEStopPressed);
  sm.handle(E::kEStopReleased);
  sm.handle(E::kEStopPressed);
  EXPECT_FALSE(sm.handle(E::kAcknowledge));
}

}  // namespace
}  // namespace rac
