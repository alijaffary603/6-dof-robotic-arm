// Timing benchmark for the kinematics core.
//
//   ./build/release/cpp/rac_bench
//
// Reports mean / p50 / p95 / p99 / max per call. These are measurements on a desktop OS
// (macOS) under normal load: useful for budgeting, NOT a real-time guarantee.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "../tests/test_arm.hpp"
#include "rac/ik.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Stats {
  double mean, p50, p95, p99, max;
};

Stats summarize(std::vector<double> us) {
  std::sort(us.begin(), us.end());
  auto pct = [&](double p) { return us[static_cast<std::size_t>(p * static_cast<double>(us.size() - 1))]; };
  const double mean = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
  return {mean, pct(0.50), pct(0.95), pct(0.99), us.back()};
}

template <typename F>
Stats time_calls(int n, F&& f) {
  std::vector<double> us;
  us.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < 200; ++i) f(i);  // warm-up
  for (int i = 0; i < n; ++i) {
    const auto t0 = Clock::now();
    f(i);
    us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
  }
  return summarize(std::move(us));
}

void print(const char* name, const Stats& s) {
  std::printf("%-34s %9.2f %9.2f %9.2f %9.2f %10.2f\n", name, s.mean, s.p50, s.p95, s.p99, s.max);
}

volatile double sink = 0.0;  // keeps the optimizer from deleting the work

}  // namespace

int main() {
  using namespace rac;
  const ArmModel arm = test::placeholder_arm();
  std::mt19937_64 rng(0);
  const int n = 20000;
  std::vector<JointVector> qs;
  for (int i = 0; i < n; ++i) qs.push_back(test::random_within(arm, rng, test::deg(5)));

  std::printf("%-34s %9s %9s %9s %9s %10s   (microseconds)\n", "call", "mean", "p50", "p95", "p99", "max");

  print("fk", time_calls(n, [&](int i) { sink = sink + arm.fk(qs[static_cast<std::size_t>(i)]).translation().x(); }));
  print("jacobian", time_calls(n, [&](int i) { sink = sink + arm.jacobian(qs[static_cast<std::size_t>(i)])(0, 0); }));

  // Tracking: target moves ~2 mm from the current solution each tick (what the control loop does).
  {
    IkOptions opt;
    opt.max_iterations = 30;
    JointVector q = test::home();
    Vec3 p = arm.fk(q).translation();
    print("ik tracking (axis mode, 2 mm step)", time_calls(n, [&](int i) {
            IkTarget t;
            t.position = p + 0.002 * Vec3(0.0, std::sin(i / 50.0), std::cos(i / 50.0));
            t.mode = OrientationMode::kAxis;
            t.axis = Vec3::UnitX();
            const IkResult r = solve_ik(arm, t, q, opt);
            q = r.q;
            p = t.position;
            sink = sink + r.position_error;
          }));
  }
  // Cold solve from home with restarts (a one-off "go there" request).
  {
    IkOptions opt;
    opt.restarts = 20;
    const int m = 2000;
    print("ik cold (full pose, 20 restarts)", time_calls(m, [&](int i) {
            const Pose T = arm.fk(qs[static_cast<std::size_t>(i)]);
            IkTarget t;
            t.position = T.translation();
            t.mode = OrientationMode::kFull;
            t.rotation = T.linear();
            sink = sink + solve_ik(arm, t, test::home(), opt).position_error;
          }));
  }
  return 0;
}
