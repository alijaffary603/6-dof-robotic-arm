#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "rac/control_core.hpp"

namespace rac {

/// What the runtime needs from an arm (real board, fake board, or a test double).
class HardwareInterface {
 public:
  virtual ~HardwareInterface() = default;
  struct Reading {
    Measurement measurement;
    std::uint32_t extra_faults = 0;  ///< e.g. the board is holding (watchdog, soft stop)
    bool torque_on = false;
    bool estop = false;
  };
  /// Latest reading. False if nothing has arrived yet.
  virtual bool read(double now, Reading& out) = 0;
  /// Send the command (joint radians) and the wanted torque state.
  virtual void write(const JointVector& q, bool torque) = 0;
};

/// A task that runs inside the C++ loop (no Python): proposes a joint target, or returns false.
class RuntimeTask {
 public:
  virtual ~RuntimeTask() = default;
  virtual bool propose(const ArmModel& model, const JointVector& q_ref, const HumanObservation* human, double now,
                       JointVector& target) = 0;
};

/// Late/compute statistics of the loop, in milliseconds.
struct TimingStats {
  std::uint64_t ticks = 0;
  std::uint64_t late_ticks = 0;    ///< started more than half a period late
  std::uint64_t overruns = 0;      ///< compute took longer than the period
  double lateness_p50 = 0, lateness_p99 = 0, lateness_max = 0;  ///< start vs scheduled start
  double compute_p50 = 0, compute_p99 = 0, compute_max = 0;     ///< read + control + write
};

struct RuntimeSnapshot {
  JointVector q_command;
  RobotState state = RobotState::kDisabled;
  std::uint32_t faults = 0;
  bool torque = false;
  double now = 0;
};

/// The fixed-rate control loop on its own thread: read -> ControlCore (task, limiter, shield) -> write,
/// every `period` seconds against absolute deadlines (a late tick doesn't push the schedule back).
/// macOS and Linux are soft real-time: this measures lateness instead of pretending it never happens,
/// and the board's watchdog holds the arm if the loop stops altogether.
///
/// Thread-safe from outside: request(), set_human(), snapshot(), stats(). Nothing in the loop allocates.
class Runtime {
 public:
  Runtime(const ArmModel& model, const CoreConfig& config, HardwareInterface& hardware, RuntimeTask& task,
          double period);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  void start();
  void stop();
  bool running() const { return running_; }

  void request(RobotEvent event);
  /// Latest person observation (world frame), timestamped in the steady clock (seconds).
  void set_human(const HumanPoints& points, double timestamp);
  void clear_human();

  RuntimeSnapshot snapshot() const;
  TimingStats stats() const;  ///< computes percentiles: call from outside the loop, not every tick

  static double now();  ///< steady clock, seconds (same clock as BoardLink::now)

 private:
  void loop();

  ArmModel model_;
  ControlCore core_;
  HardwareInterface& hw_;
  RuntimeTask& task_;
  double period_;

  std::atomic<bool> running_{false};
  std::thread thread_;

  mutable std::mutex in_mutex_;  // requests and the person, written from outside
  std::array<RobotEvent, ControlCore::kMaxRequests> pending_{};
  int pending_count_ = 0;
  HumanObservation human_;
  bool have_human_ = false;

  mutable std::mutex out_mutex_;  // snapshot and timing samples, read from outside
  RuntimeSnapshot snapshot_;
  std::vector<double> lateness_ms_, compute_ms_;  // ring buffers, preallocated
  std::size_t sample_head_ = 0, samples_ = 0;
  std::uint64_t ticks_ = 0, late_ticks_ = 0, overruns_ = 0;
};

/// Baseline 1 in C++: hold the gripper `standoff` in front of the palm, pointing at it (the same offer as
/// robot_assistant.skills.ScriptedHandover), so the whole loop can run without Python.
class OfferTask : public RuntimeTask {
 public:
  /// ik_model: the arm the IK solves with, if not the runtime's own. robot.yaml's arm.pointing_roll uses it
  /// to keep the gripper the right way up (the same arm with a narrower wrist-roll range).
  explicit OfferTask(double perception_timeout, double standoff = 0.12, int ik_iterations = 30,
                     std::optional<ArmModel> ik_model = std::nullopt)
      : perception_timeout_(perception_timeout),
        standoff_(standoff),
        ik_iterations_(ik_iterations),
        ik_model_(std::move(ik_model)) {}
  bool propose(const ArmModel& model, const JointVector& q_ref, const HumanObservation* human, double now,
               JointVector& target) override;

 private:
  double perception_timeout_, standoff_;
  int ik_iterations_;
  std::optional<ArmModel> ik_model_;
};

}  // namespace rac
