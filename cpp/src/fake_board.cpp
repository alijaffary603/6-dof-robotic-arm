#include "rac/fake_board.hpp"

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <system_error>

namespace rac {

namespace {
constexpr int kCycleMs = 10;      // bus cycle, as in the firmware
constexpr int kTelemetryMs = 20;  // telemetry period, as in the firmware

std::uint32_t ms_since(std::chrono::steady_clock::time_point t0) {
  return static_cast<std::uint32_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
}
}  // namespace

FakeBoard::FakeBoard(const racp::BoardConfig& config, const std::vector<double>& start_raw) : logic_(config) {
  const std::size_t n = config.count;
  pos_ = start_raw.size() == n ? start_raw : std::vector<double>(n, 2048.0);
  goal_ = pos_;
  temp_.assign(n, 30);
  missing_.assign(n, false);
  blocked_.assign(n, false);

  master_ = ::posix_openpt(O_RDWR | O_NOCTTY);
  if (master_ < 0 || ::grantpt(master_) != 0 || ::unlockpt(master_) != 0) {
    throw std::system_error(errno, std::generic_category(), "posix_openpt");
  }
  const char* name = ::ptsname(master_);
  if (name == nullptr) throw std::system_error(errno, std::generic_category(), "ptsname");
  port_ = name;
  // Keep our own handle on the slave side in raw mode: no echo before the client configures it,
  // and the master doesn't see a hang-up while no client is connected.
  slave_ = ::open(port_.c_str(), O_RDWR | O_NOCTTY);
  if (slave_ < 0) throw std::system_error(errno, std::generic_category(), "open " + port_);
  termios tio{};
  ::tcgetattr(slave_, &tio);
  ::cfmakeraw(&tio);
  ::tcsetattr(slave_, TCSANOW, &tio);
  ::fcntl(master_, F_SETFL, ::fcntl(master_, F_GETFL) | O_NONBLOCK);

  thread_ = std::thread([this] { run(); });
}

FakeBoard::~FakeBoard() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  if (slave_ >= 0) ::close(slave_);
  if (master_ >= 0) ::close(master_);
}

void FakeBoard::set_soft_stop(bool on) {
  std::lock_guard<std::mutex> lock(mutex_);
  soft_stop_ = on;
}
void FakeBoard::set_voltage_dv(std::uint8_t dv) {
  std::lock_guard<std::mutex> lock(mutex_);
  voltage_dv_ = dv;
}
void FakeBoard::set_temperature(int servo, std::uint8_t celsius) {
  std::lock_guard<std::mutex> lock(mutex_);
  temp_.at(static_cast<std::size_t>(servo)) = celsius;
}
void FakeBoard::set_missing(int servo, bool missing) {
  std::lock_guard<std::mutex> lock(mutex_);
  missing_.at(static_cast<std::size_t>(servo)) = missing;
}
void FakeBoard::set_blocked(int servo, bool blocked) {
  std::lock_guard<std::mutex> lock(mutex_);
  blocked_.at(static_cast<std::size_t>(servo)) = blocked;
}
void FakeBoard::set_silent(bool silent) {
  std::lock_guard<std::mutex> lock(mutex_);
  silent_ = silent;
}
void FakeBoard::move_by_hand(int servo, double raw) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!logic_.torque_wanted()) pos_.at(static_cast<std::size_t>(servo)) = raw;
}
std::vector<double> FakeBoard::positions() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return pos_;
}
racp::BoardState FakeBoard::state() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return logic_.state();
}
std::uint16_t FakeBoard::faults() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return logic_.faults();
}

// Called with the mutex held.
void FakeBoard::simulate(double dt, std::uint32_t now_ms) {
  const racp::BoardConfig& cfg = logic_.config();
  std::uint8_t middle = 0;
  if (logic_.take_set_middle(middle)) pos_[middle] = 2048.0;  // like CalibrationOfs: "here" now reads 2048
  if (logic_.take_goals_dirty()) {
    for (std::size_t i = 0; i < goal_.size(); ++i) goal_[i] = logic_.goals()[i];
  }
  racp::ServoTelemetry readings[racp::kMaxServos];
  for (std::size_t i = 0; i < pos_.size(); ++i) {
    double v = 0.0;
    if (logic_.torque_wanted() && !blocked_[i]) {
      const double max_step = cfg.speed_raw[i] * dt;
      const double step = std::clamp(goal_[i] - pos_[i], -max_step, max_step);
      pos_[i] += step;
      v = step / dt;
    }
    racp::ServoTelemetry& r = readings[i];
    r.position = static_cast<std::uint16_t>(std::clamp(std::lround(pos_[i]), 0L, 4095L));
    r.speed = static_cast<std::int16_t>(std::lround(v));
    r.voltage_dv = voltage_dv_;
    r.temperature_c = temp_[i];
    r.current_raw = 40;  // ~0.26 A
    r.flags = missing_[i] ? 0 : racp::kServoValid;
  }
  logic_.on_cycle(readings, static_cast<std::uint8_t>(pos_.size()), soft_stop_, now_ms);
}

void FakeBoard::run() {
  const auto t0 = std::chrono::steady_clock::now();
  racp::FrameDecoder decoder;
  std::uint32_t next_cycle = 0, next_telemetry = 0;
  std::uint8_t buf[256], reply[racp::kMaxFrame];
  while (!stop_) {
    pollfd p{master_, POLLIN, 0};
    ::poll(&p, 1, 1);
    const std::uint32_t now = ms_since(t0);
    for (;;) {
      const ssize_t n = ::read(master_, buf, sizeof(buf));
      if (n <= 0) break;
      for (ssize_t i = 0; i < n; ++i) {
        if (!decoder.push(buf[i])) continue;
        std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t len = logic_.on_frame(decoder.payload(), decoder.size(), now, reply, sizeof(reply));
        if (len > 0 && !silent_) (void)::write(master_, reply, len);
      }
    }
    if (now >= next_cycle) {
      std::lock_guard<std::mutex> lock(mutex_);
      simulate(kCycleMs / 1000.0, now);
      next_cycle = now + kCycleMs;
    }
    if (now >= next_telemetry) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!silent_) {
        const auto errors = static_cast<std::uint16_t>(decoder.cobs_errors + decoder.crc_errors);
        const std::size_t len = logic_.telemetry(reply, sizeof(reply), now * 1000u, 0, errors);
        (void)::write(master_, reply, len);
      }
      next_telemetry = now + kTelemetryMs;
    }
  }
}

}  // namespace rac
