#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "rac_board.h"

namespace rac {

/// A stand-in for the ESP32 board, for running the real-hardware software path on a laptop.
///
/// It opens a pseudo-terminal (a virtual serial port), so the laptop side connects to port() exactly
/// as it would to /dev/cu.usbserial-*. Behind it runs the firmware's own BoardLogic (the same code
/// as firmware/arm_firmware) with simulated servos that move toward their goals at their speed cap.
/// Faults can be injected from tests. Runs its own thread; every method is thread-safe.
class FakeBoard {
 public:
  explicit FakeBoard(const racp::BoardConfig& config, const std::vector<double>& start_raw = {});
  ~FakeBoard();
  FakeBoard(const FakeBoard&) = delete;
  FakeBoard& operator=(const FakeBoard&) = delete;

  const std::string& port() const { return port_; }

  // Fault injection
  void set_soft_stop(bool on);
  void set_voltage_dv(std::uint8_t dv);
  void set_temperature(int servo, std::uint8_t celsius);
  void set_missing(int servo, bool missing);  ///< the servo stops answering
  void set_blocked(int servo, bool blocked);  ///< the servo can't move (something in the way)
  void set_silent(bool silent);               ///< the board stops sending telemetry (crash/hang)
  /// Move a servo by hand (only takes effect while torque is off, like the real thing).
  void move_by_hand(int servo, double raw);

  std::vector<double> positions() const;  ///< the simulated servos' true positions (raw ticks)
  racp::BoardState state() const;
  std::uint16_t faults() const;

 private:
  void run();
  void simulate(double dt, std::uint32_t now_ms);

  racp::BoardLogic logic_;
  std::string port_;
  int master_ = -1, slave_ = -1;
  mutable std::mutex mutex_;
  std::vector<double> pos_, goal_;
  std::vector<std::uint8_t> temp_;
  std::vector<bool> missing_, blocked_;
  bool soft_stop_ = false, silent_ = false;
  std::uint8_t voltage_dv_ = 120;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace rac
