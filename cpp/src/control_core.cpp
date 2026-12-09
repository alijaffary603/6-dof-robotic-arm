#include "rac/control_core.hpp"

#include <algorithm>
#include <cmath>

namespace rac {

namespace {
bool allclose(const JointVector& a, const JointVector& b, double rtol, double atol) {
  for (Eigen::Index i = 0; i < a.size(); ++i) {
    if (std::abs(a[i] - b[i]) > atol + rtol * std::abs(b[i])) return false;
  }
  return true;
}
}  // namespace

ControlCore::ControlCore(const ArmModel& model, const CoreConfig& config)
    : model_(model),
      cfg_(config),
      shield_(model, config.shield),
      limiter_(config.max_velocity, config.max_acceleration, config.max_jerk),
      monitor_(config.faults, model.lower(), model.upper()) {}

bool ControlCore::request(RobotEvent event) {
  if (request_count_ >= kMaxRequests) return false;
  requests_[static_cast<std::size_t>(request_count_++)] = event;
  return true;
}

bool ControlCore::complete(const Measurement& m) const {
  if (m.dof != model_.dof()) return false;
  for (int i = 0; i < m.dof; ++i) {
    const ServoReading& s = m.joints[static_cast<std::size_t>(i)];
    if (!s.valid || !std::isfinite(s.position)) return false;
  }
  return true;
}

JointVector ControlCore::positions(const Measurement& m) const {
  JointVector q(model_.dof());
  for (int i = 0; i < model_.dof(); ++i) q[i] = m.joints[static_cast<std::size_t>(i)].position;
  return q;
}

void ControlCore::sync_to(const JointVector& q) {
  q_ref_ = q;
  has_ref_ = true;
  limiter_.reset(q);
  has_rest_ = false;
  history_count_ = 0;  // a new starting point: older references no longer apply
  remember_reference();
}

void ControlCore::remember_reference() {
  history_head_ = (history_head_ + 1) % kRefHistory;
  ref_history_[static_cast<std::size_t>(history_head_)] = q_ref_;
  history_count_ = std::min(history_count_ + 1, kRefHistory);
}

const JointVector* ControlCore::delayed_reference() const {
  if (history_count_ == 0) return nullptr;
  const int want = static_cast<int>(std::lround(cfg_.tracking_delay / cfg_.dt));
  const int back = std::min(want, history_count_ - 1);
  return &ref_history_[static_cast<std::size_t>((history_head_ - back + kRefHistory) % kRefHistory)];
}

void ControlCore::finish_enabling(const Measurement& m, bool torque_on) {
  if (sm_.state() == RobotState::kEnabling && torque_on && complete(m)) {
    sync_to(positions(m));  // start holding exactly where the arm is: no jump
    sm_.handle(RobotEvent::kEnabled);
  }
}

JointVector ControlCore::rest_target() const {
  // Where the joints come to rest if they brake from here. Computed once per stop: recomputing it every
  // tick would make it recede as the arm approaches.
  const JointVector& v = limiter_.velocity();
  const JointVector& a = cfg_.max_acceleration;
  const JointVector& j = cfg_.max_jerk;
  return limiter_.position() + (v.array() * v.array().abs() / (2.0 * a.array())).matrix() +
         (v.array() * a.array() / (2.0 * j.array())).matrix();
}

BeginResult ControlCore::begin(double now, const Measurement& m, std::uint32_t extra_faults, bool torque_on,
                               bool estop) {
  BeginResult r;
  r.before = sm_.state();
  const JointVector* tracking = (torque_on && sm_.torque_wanted() && has_ref_) ? delayed_reference() : nullptr;
  r.report = monitor_.check(m, tracking, now);
  if (estop && sm_.state() != RobotState::kEStop) {
    sm_.handle(RobotEvent::kEStopPressed);
  } else if (!estop && sm_.state() == RobotState::kEStop) {
    sm_.handle(RobotEvent::kEStopReleased);
  }
  r.fault_mask = r.report.mask | extra_faults;
  sm_.set_faults(r.fault_mask);
  finish_enabling(m, torque_on);
  for (int i = 0; i < request_count_; ++i) {
    const RobotEvent e = requests_[static_cast<std::size_t>(i)];
    if (!sm_.handle(e) && r.refused_count < BeginResult::kMaxRefusals) {
      r.refused[static_cast<std::size_t>(r.refused_count++)] = {e, sm_.state()};
    }
    finish_enabling(m, torque_on);
  }
  request_count_ = 0;
  r.after = sm_.state();

  if (complete(m)) {
    last_measured_ = positions(m);
    have_measured_ = true;
  }
  torque_path_ = sm_.torque_wanted() && torque_on && has_ref_;
  if (!torque_path_ && complete(m)) sync_to(positions(m));  // torque off: follow the arm
  r.task_should_propose = torque_path_ && sm_.motion_allowed();
  return r;
}

CoreOutput ControlCore::finish(const JointVector* q_target, const HumanObservation* human, double now,
                               double held_length) {
  CoreOutput out;
  out.state = sm_.state();
  if (!torque_path_) {
    out.q_command = has_ref_ ? q_ref_ : (have_measured_ ? last_measured_ : JointVector::Zero(model_.dof()));
    out.torque = sm_.torque_wanted();
    return out;
  }
  JointVector target;
  if (sm_.state() == RobotState::kFault) {  // stop right here
    limiter_.sync(q_ref_, JointVector::Zero(q_ref_.size()));
    rest_ = q_ref_;
    has_rest_ = true;
    target = rest_;
  } else if (sm_.motion_allowed() && q_target != nullptr) {
    model_.check_size(*q_target);
    has_rest_ = false;
    target = *q_target;
  } else {  // come to rest smoothly
    if (!has_rest_) {
      rest_ = rest_target();
      has_rest_ = true;
    }
    target = rest_;
  }
  shield_.set_held_length(held_length);
  // Targets inside the shield's joint-limit margin, so the limiter plans its stop there (otherwise the
  // shield would clamp the command abruptly at the limit).
  const JointVector q_smooth = limiter_.step(model_.clamp(target, cfg_.shield.joint_limit_margin), cfg_.dt);
  out.shield = shield_.filter(q_ref_, q_smooth, cfg_.dt, human, now);
  out.shield_ran = true;
  if (!allclose(out.shield.q, q_smooth, 1e-5, 1e-12)) {
    limiter_.sync(out.shield.q, (out.shield.q - q_ref_) / cfg_.dt);  // continue from what was really sent
  }
  q_ref_ = out.shield.q;
  remember_reference();
  out.q_command = q_ref_;
  out.torque = true;
  return out;
}

}  // namespace rac
