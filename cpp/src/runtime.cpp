#include "rac/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "rac/ik.hpp"

namespace rac {

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kSamples = 1 << 14;  // ~164 s of history at 100 Hz

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  const auto k = static_cast<std::size_t>(std::clamp(p, 0.0, 1.0) * static_cast<double>(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
  return v[k];
}
}  // namespace

double Runtime::now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

Runtime::Runtime(const ArmModel& model, const CoreConfig& config, HardwareInterface& hardware, RuntimeTask& task,
                 double period)
    : model_(model), core_(model, config), hw_(hardware), task_(task), period_(period),
      lateness_ms_(kSamples, 0.0), compute_ms_(kSamples, 0.0) {
  snapshot_.q_command = JointVector::Zero(model.dof());
}

Runtime::~Runtime() { stop(); }

void Runtime::start() {
  if (running_.exchange(true)) return;
  thread_ = std::thread([this] { loop(); });
}

void Runtime::stop() {
  running_ = false;
  if (thread_.joinable()) thread_.join();
}

void Runtime::request(RobotEvent event) {
  std::lock_guard<std::mutex> lock(in_mutex_);
  if (pending_count_ < ControlCore::kMaxRequests) pending_[static_cast<std::size_t>(pending_count_++)] = event;
}

void Runtime::set_human(const HumanPoints& points, double timestamp) {
  std::lock_guard<std::mutex> lock(in_mutex_);
  human_.points = points;
  human_.timestamp = timestamp;
  have_human_ = points.rows() > 0;
}

void Runtime::clear_human() {
  std::lock_guard<std::mutex> lock(in_mutex_);
  have_human_ = false;
}

RuntimeSnapshot Runtime::snapshot() const {
  std::lock_guard<std::mutex> lock(out_mutex_);
  return snapshot_;
}

TimingStats Runtime::stats() const {
  std::vector<double> late, compute;
  TimingStats s;
  {
    std::lock_guard<std::mutex> lock(out_mutex_);
    late.assign(lateness_ms_.begin(), lateness_ms_.begin() + static_cast<std::ptrdiff_t>(samples_));
    compute.assign(compute_ms_.begin(), compute_ms_.begin() + static_cast<std::ptrdiff_t>(samples_));
    s.ticks = ticks_;
    s.late_ticks = late_ticks_;
    s.overruns = overruns_;
  }
  s.lateness_p50 = percentile(late, 0.50);
  s.lateness_p99 = percentile(late, 0.99);
  s.lateness_max = late.empty() ? 0.0 : *std::max_element(late.begin(), late.end());
  s.compute_p50 = percentile(compute, 0.50);
  s.compute_p99 = percentile(compute, 0.99);
  s.compute_max = compute.empty() ? 0.0 : *std::max_element(compute.begin(), compute.end());
  return s;
}

void Runtime::loop() {
  const auto step = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(period_));
  auto scheduled = Clock::now();
  HardwareInterface::Reading reading;
  HumanObservation human;
  std::array<RobotEvent, ControlCore::kMaxRequests> requests{};
  JointVector target;
  while (running_) {
    const auto start = Clock::now();
    const double t = std::chrono::duration<double>(start.time_since_epoch()).count();

    // Inputs from outside, copied under the lock (fixed-capacity copies: no allocation).
    int n_requests = 0;
    bool have_human = false;
    {
      std::lock_guard<std::mutex> lock(in_mutex_);
      n_requests = pending_count_;
      std::copy_n(pending_.begin(), n_requests, requests.begin());
      pending_count_ = 0;
      have_human = have_human_;
      if (have_human) human = human_;
    }
    for (int i = 0; i < n_requests; ++i) core_.request(requests[static_cast<std::size_t>(i)]);

    CoreOutput out;
    bool ran = false;
    if (hw_.read(t, reading)) {
      const BeginResult b = core_.begin(t, reading.measurement, reading.extra_faults, reading.torque_on, reading.estop);
      const HumanObservation* h = have_human ? &human : nullptr;
      const bool proposed = b.task_should_propose && task_.propose(model_, core_.reference(), h, t, target);
      out = core_.finish(proposed ? &target : nullptr, h, t, 0.0);
      hw_.write(out.q_command, out.torque);
      ran = true;
    }
    const auto end = Clock::now();

    {
      std::lock_guard<std::mutex> lock(out_mutex_);
      const double late = std::chrono::duration<double, std::milli>(start - scheduled).count();
      const double compute = std::chrono::duration<double, std::milli>(end - start).count();
      lateness_ms_[sample_head_] = std::max(0.0, late);
      compute_ms_[sample_head_] = compute;
      sample_head_ = (sample_head_ + 1) % kSamples;
      samples_ = std::min(samples_ + 1, kSamples);
      ++ticks_;
      if (late > 500.0 * period_) ++late_ticks_;  // more than half a period (period_ is in s, late in ms)
      if (compute > 1000.0 * period_) ++overruns_;
      if (ran) {
        snapshot_.q_command = out.q_command;
        snapshot_.state = out.state;
        snapshot_.faults = core_.state_machine().faults();
        snapshot_.torque = out.torque;
        snapshot_.now = t;
      }
    }

    // Absolute deadlines: a late tick doesn't shift the schedule; if we're a whole period behind,
    // skip ahead instead of bursting to catch up.
    scheduled += step;
    const auto after = Clock::now();
    if (after > scheduled + step) scheduled = after;
    std::this_thread::sleep_until(scheduled);
  }
}

bool OfferTask::propose(const ArmModel& model, const JointVector& q_ref, const HumanObservation* human, double now,
                        JointVector& target) {
  if (human == nullptr || human->points.rows() == 0 || now - human->timestamp > perception_timeout_) return false;
  const Vec3 palm = human->points.row(0).transpose();
  // offer_pose: standoff back from the palm toward the base axis, pointing horizontally at the palm.
  Vec3 radial(palm.x(), palm.y(), 0.0);
  radial = radial.norm() < 1e-6 ? Vec3::UnitX() : radial.normalized();
  IkTarget t;
  t.position = palm - standoff_ * radial;
  t.mode = OrientationMode::kAxis;
  t.axis = radial;
  IkOptions opt;
  opt.max_iterations = ik_iterations_;
  target = solve_ik(ik_model_ ? *ik_model_ : model, t, q_ref, opt).q;
  return true;
}

}  // namespace rac
