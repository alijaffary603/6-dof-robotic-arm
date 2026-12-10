// Proves the control-loop code never touches the heap: allocation can take unbounded time (the
// allocator may lock or ask the OS for memory), which is what a fixed-rate loop can't afford.
//
// This file replaces EVERY global operator new/delete (plain, array, nothrow, aligned, sized) for
// its own test binary and counts calls while a guard is active. Built without sanitizers only: they
// replace these operators themselves (see cpp/CMakeLists.txt).

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>

#include "rac/control_core.hpp"
#include "rac/fault_monitor.hpp"
#include "rac/ik.hpp"
#include "rac/motion_limiter.hpp"
#include "rac/robot_state.hpp"
#include "rac/safety_shield.hpp"
#include "test_arm.hpp"

namespace {
std::atomic<bool> g_counting{false};
std::atomic<long> g_allocations{0};

void* counted_alloc(std::size_t size) {
  if (g_counting.load(std::memory_order_relaxed)) g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}

struct CountAllocations {
  CountAllocations() {
    g_allocations = 0;
    g_counting = true;
  }
  ~CountAllocations() { g_counting = false; }
  long count() const { return g_allocations.load(); }
};
}  // namespace

namespace {
void* counted_aligned_alloc(std::size_t size, std::align_val_t align) {
  if (g_counting.load(std::memory_order_relaxed)) g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* p = nullptr;
  const auto a = std::max(static_cast<std::size_t>(align), sizeof(void*));
  if (posix_memalign(&p, a, size == 0 ? 1 : size) != 0) throw std::bad_alloc();
  return p;
}
}  // namespace

void* operator new(std::size_t size) { return counted_alloc(size); }
void* operator new[](std::size_t size) { return counted_alloc(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return counted_alloc(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, const std::nothrow_t& t) noexcept { return operator new(size, t); }
void* operator new(std::size_t size, std::align_val_t a) { return counted_aligned_alloc(size, a); }
void* operator new[](std::size_t size, std::align_val_t a) { return counted_aligned_alloc(size, a); }
void* operator new(std::size_t size, std::align_val_t a, const std::nothrow_t&) noexcept {
  try {
    return counted_aligned_alloc(size, a);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::align_val_t a, const std::nothrow_t& t) noexcept {
  return operator new(size, a, t);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }

namespace rac {
namespace {

TEST(NoAllocation, TheCounterWorks) {
  CountAllocations guard;
  auto* p = new int(3);
  delete p;
  EXPECT_EQ(guard.count(), 1);
}

TEST(NoAllocation, ControlLoopBuildingBlocks) {
  const ArmModel arm = test::placeholder_arm();
  const int n = arm.dof();
  MotionLimiter limiter(JointVector::Constant(n, 1.5), JointVector::Constant(n, 6.0), JointVector::Constant(n, 60.0));
  limiter.reset(test::home());
  FaultMonitor monitor(FaultLimits{}, arm.lower(), arm.upper());
  StateMachine sm;
  Measurement m;
  m.dof = n;
  for (auto& s : m.joints) {
    s.valid = true;
    s.voltage_v = 12.0;
  }
  IkTarget target;
  target.position = arm.fk(test::home()).translation() + Vec3(0.02, 0.01, -0.01);
  target.mode = OrientationMode::kAxis;
  target.axis = Vec3::UnitX();
  IkOptions opt;
  opt.max_iterations = 30;
  JointVector q = test::home();
  ShieldConfig shield_cfg;
  shield_cfg.sweep_checks = 3;
  shield_cfg.person_radius = 0.02;
  SafetyShield shield(arm, shield_cfg);
  shield.set_held_length(0.1);
  HumanObservation person;
  person.points.resize(2, 3);
  person.points << 0.3, 0.1, 0.25, 0.35, 0.1, 0.3;

  CountAllocations guard;
  for (int tick = 0; tick < 100; ++tick) {
    const double now = 0.02 * tick;
    m.stamp = now;
    for (int i = 0; i < n; ++i) m.joints[static_cast<std::size_t>(i)].position = q[i];
    const FaultReport faults = monitor.check(m, &q, now);
    sm.set_faults(faults.mask);
    const Pose T = arm.fk(q);
    const Jacobian J = arm.jacobian(q);
    const IkResult ik = solve_ik(arm, target, q, opt);
    person.timestamp = now;
    const ShieldDecision decision = shield.filter(q, limiter.step(ik.q, 0.02), 0.02, &person, now);
    q = decision.q;
    (void)T;
    (void)J;
  }
  EXPECT_EQ(guard.count(), 0) << "heap allocations inside the control loop";
}

TEST(NoAllocation, WholeControlTick) {
  const ArmModel arm = test::placeholder_arm();
  CoreConfig cfg;
  cfg.max_velocity = JointVector::Constant(6, 1.5);
  cfg.max_acceleration = JointVector::Constant(6, 6.0);
  cfg.max_jerk = JointVector::Constant(6, 60.0);
  cfg.shield.sweep_checks = 3;
  ControlCore core(arm, cfg);
  Measurement m;
  m.dof = 6;
  for (auto& s : m.joints) {
    s.valid = true;
    s.voltage_v = 12.0;
  }
  JointVector q = test::home(), target = q;
  target[0] += 0.5;
  HumanObservation person;
  person.points.resize(1, 3);
  person.points << 0.4, 0.2, 0.3;
  core.request(RobotEvent::kEnable);
  core.request(RobotEvent::kStart);

  CountAllocations guard;
  for (int tick = 0; tick < 100; ++tick) {
    const double now = 0.02 * tick;
    m.stamp = now;
    person.timestamp = now;
    for (int i = 0; i < 6; ++i) m.joints[static_cast<std::size_t>(i)].position = q[i];
    const BeginResult b = core.begin(now, m, 0, true, false);
    q = core.finish(b.task_should_propose ? &target : nullptr, &person, now, 0.1).q_command;
  }
  EXPECT_EQ(guard.count(), 0) << "heap allocations inside ControlCore::begin/finish";
}

}  // namespace
}  // namespace rac
