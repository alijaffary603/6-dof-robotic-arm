// The fixed-rate C++ loop: with an ideal in-memory arm, and end to end with a FakeBoard.
// Runs under TSan in CI (the loop thread vs callers on the test thread).

#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "rac/esp32_hardware.hpp"
#include "rac/fake_board.hpp"
#include "rac/runtime.hpp"
#include "test_arm.hpp"

namespace rac {
namespace {

using namespace std::chrono_literals;

CoreConfig core_config(int n) {
  CoreConfig c;
  c.dt = 0.01;
  c.max_velocity = JointVector::Constant(n, 1.5);
  c.max_acceleration = JointVector::Constant(n, 6.0);
  c.max_jerk = JointVector::Constant(n, 60.0);
  return c;
}

/// Servos that are exactly where they were last told to be.
class IdealArm : public HardwareInterface {
 public:
  explicit IdealArm(const JointVector& q0) : q_(q0) {}
  bool read(double now, Reading& out) override {
    out.measurement.stamp = now;
    out.measurement.dof = static_cast<int>(q_.size());
    for (Eigen::Index i = 0; i < q_.size(); ++i) {
      ServoReading& s = out.measurement.joints[static_cast<std::size_t>(i)];
      s.position = q_[i];
      s.voltage_v = 12.0;
      s.temperature_c = 30.0;
      s.valid = true;
    }
    out.torque_on = torque_;
    return true;
  }
  void write(const JointVector& q, bool torque) override {
    if (torque_) q_ = q;
    torque_ = torque;
  }

 private:
  JointVector q_;
  bool torque_ = false;
};

HumanPoints palm_at(const Vec3& p) {
  HumanPoints h(1, 3);
  h.row(0) = p.transpose();
  return h;
}

TEST(Runtime, RunsAtItsRateAndFollowsAHandSetFromAnotherThread) {
  const ArmModel arm = test::placeholder_arm();
  IdealArm hw(test::home());
  OfferTask task(0.5);
  Runtime rt(arm, core_config(6), hw, task, 0.01);
  rt.start();
  rt.request(RobotEvent::kEnable);  // Start is only accepted once the servos confirm torque (Ready)
  const Vec3 palm = arm.fk(test::home()).translation() + Vec3(0.10, 0.05, 0.0);
  const auto t0 = std::chrono::steady_clock::now();
  bool started = false;
  while (std::chrono::steady_clock::now() - t0 < 1500ms) {  // the person, updated at ~30 Hz from this thread
    rt.set_human(palm_at(palm), Runtime::now());
    if (!started && rt.snapshot().state == RobotState::kReady) {
      rt.request(RobotEvent::kStart);
      started = true;
    }
    std::this_thread::sleep_for(33ms);
  }
  rt.stop();
  const RuntimeSnapshot s = rt.snapshot();
  EXPECT_EQ(s.state, RobotState::kActive);
  const TimingStats st = rt.stats();
  EXPECT_GT(st.ticks, 120u);  // 100 Hz for 1.5 s, allowing for a slow CI machine
  EXPECT_LT(st.ticks, 170u);
  EXPECT_LT(st.compute_p99, 10.0) << "ms; the budget is the 10 ms period";
  // It moved toward offering the gripper to the palm.
  EXPECT_GT((s.q_command - test::home()).norm(), 0.05);
}

TEST(OfferTask, KeepsTheWristRollInTheIkModelsRange) {
  // The wrist turns freely, so only the IK model's range decides which way up the gripper is.
  const ArmModel arm = test::placeholder_arm();
  std::vector<JointSpec> joints = arm.joints();
  joints.back().lower = test::deg(-50);
  joints.back().upper = test::deg(-40);
  OfferTask task(0.5, 0.12, 30, ArmModel(joints, arm.tool_offset()));
  HumanObservation human;
  human.points = palm_at(arm.fk(test::home()).translation() + Vec3(0.10, 0.05, 0.0));
  human.timestamp = 0.0;
  JointVector target;
  ASSERT_TRUE(task.propose(arm, test::home(), &human, 0.0, target));  // home has roll 0
  EXPECT_GE(target[5], test::deg(-50) - 1e-9);
  EXPECT_LE(target[5], test::deg(-40) + 1e-9);
}

TEST(Runtime, StopAndStartAreSafeToRepeat) {
  const ArmModel arm = test::placeholder_arm();
  IdealArm hw(test::home());
  OfferTask task(0.5);
  Runtime rt(arm, core_config(6), hw, task, 0.01);
  rt.stop();
  rt.start();
  rt.start();
  std::this_thread::sleep_for(50ms);
  rt.stop();
  rt.stop();
  EXPECT_GT(rt.stats().ticks, 2u);
}

TEST(Runtime, EndToEndWithTheFakeBoardAndTheBoardHoldsWhenTheLoopStops) {
  const ArmModel arm = test::placeholder_arm();
  racp::BoardConfig bc;
  bc.count = 7;  // 6 joints + gripper
  for (std::uint8_t i = 0; i < 7; ++i) {
    bc.ids[i] = static_cast<std::uint8_t>(i + 1);
    bc.min_raw[i] = 0;
    bc.max_raw[i] = 4095;
    bc.speed_raw[i] = 3000;
  }
  bc.calibrated = true;
  // Start the fake servos at home (zero 2048, direction +1).
  std::vector<double> start(7, 2048.0);
  for (int i = 0; i < 6; ++i) start[static_cast<std::size_t>(i)] = 2048.0 + test::home()[i] * 4096.0 / (2 * M_PI);
  FakeBoard board(bc, start);
  Esp32Hardware hw(board.port(), 115200, std::vector<ServoCalibration>(6));
  OfferTask task(0.5);
  Runtime rt(arm, core_config(6), hw, task, 0.01);
  rt.start();
  rt.request(RobotEvent::kEnable);
  const Vec3 palm = arm.fk(test::home()).translation() + Vec3(0.10, 0.05, 0.0);
  const auto t0 = std::chrono::steady_clock::now();
  bool started = false;
  while (std::chrono::steady_clock::now() - t0 < 2500ms) {
    rt.set_human(palm_at(palm), Runtime::now());
    if (!started && rt.snapshot().state == RobotState::kReady) {
      rt.request(RobotEvent::kStart);
      started = true;
    }
    std::this_thread::sleep_for(20ms);
  }
  EXPECT_EQ(rt.snapshot().state, RobotState::kActive);
  EXPECT_EQ(board.state(), racp::BoardState::kFollowing);
  const std::vector<double> moved = board.positions();
  EXPECT_GT(std::abs(moved[0] - start[0]) + std::abs(moved[1] - start[1]) + std::abs(moved[2] - start[2]), 20.0)
      << "the fake servos should have moved toward the offer pose";

  rt.stop();  // the laptop's loop dies: within the 200 ms watchdog the board holds on its own
  std::this_thread::sleep_for(400ms);
  EXPECT_EQ(board.state(), racp::BoardState::kHolding);
  EXPECT_TRUE(board.faults() & racp::board_fault::kWatchdog);
}

}  // namespace
}  // namespace rac
