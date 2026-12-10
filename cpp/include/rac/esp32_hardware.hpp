#pragma once

#include <string>
#include <vector>

#include "rac/board_link.hpp"
#include "rac/runtime.hpp"

namespace rac {

/// The servo calibration that turns raw ticks into joint radians (robot.yaml `servos`).
struct ServoCalibration {
  int zero_raw = 2048;  ///< raw reading with the joint at 0
  int direction = 1;    ///< +1 if raw increases with the joint angle
};

/// The real arm (or a FakeBoard) for the C++ Runtime: the same job as robot_assistant.hardware.Esp32Arm,
/// without Python in the loop. Servos 0..n-1 are the arm joints; with `gripper`, servo n is the gripper
/// (held where it is). Without it (e.g. while the gripper is being redesigned) the board drives the joints only.
class Esp32Hardware : public HardwareInterface {
 public:
  Esp32Hardware(const std::string& port, int baud, std::vector<ServoCalibration> joints,
                double connect_timeout = 4.0, bool gripper = true);

  bool read(double now, Reading& out) override;
  void write(const JointVector& q, bool torque) override;

  BoardLink& link() { return link_; }
  const racp::InfoMsg& info() const { return info_; }

 private:
  BoardLink link_;
  std::vector<ServoCalibration> cal_;
  racp::InfoMsg info_{};
  std::vector<std::uint16_t> goals_;  // reused every tick: capacity reserved once, no allocation
  double last_torque_send_ = -1e9;
  bool want_torque_ = false;
  bool gripper_ = true;
  bool have_gripper_ = false;
  std::uint16_t gripper_raw_ = 2048;
};

}  // namespace rac
