#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "rac/serial_port.hpp"
#include "rac_protocol.h"

namespace rac {

/// Telemetry plus when it arrived on the laptop (steady clock, seconds).
struct BoardTelemetry {
  racp::TelemetryMsg msg;
  std::uint16_t seq = 0;
  std::uint32_t board_stamp_us = 0;
  double received_at = 0.0;
};

/// The laptop's end of the board protocol: sends commands, decodes whatever comes back.
/// Single-threaded: call poll() regularly (every control tick) to process incoming bytes.
class BoardLink {
 public:
  BoardLink(const std::string& path, int baud);

  // Commands. Each returns the sequence number it was sent with.
  std::uint16_t hello();
  std::uint16_t enable();
  std::uint16_t disable();
  std::uint16_t clear_fault();
  std::uint16_t send_positions(const std::vector<std::uint16_t>& goals);
  std::uint16_t set_middle(std::uint8_t servo);  ///< calibration: servo's current position becomes 2048

  /// Process incoming bytes, waiting up to timeout_ms for the first. Returns frames handled.
  int poll(int timeout_ms);

  const std::optional<BoardTelemetry>& telemetry() const { return telemetry_; }
  const std::optional<racp::InfoMsg>& info() const { return info_; }
  const std::optional<racp::NackMsg>& last_nack() const { return nack_; }

  struct Stats {
    std::uint32_t frames_ok = 0, crc_errors = 0, cobs_errors = 0, overflows = 0;
    std::uint32_t telemetry = 0, nacks = 0, unknown = 0, version_mismatch = 0;
    std::uint32_t send_failures = 0;
  };
  Stats stats() const;

  static double now();  ///< steady clock, seconds

 private:
  std::uint16_t send_simple(racp::MsgType type);
  racp::Header next_header(racp::MsgType type);
  void send_frame(const std::uint8_t* frame, std::size_t n);
  void handle(const std::uint8_t* payload, std::size_t n);

  SerialPort port_;
  racp::FrameDecoder decoder_;
  std::uint16_t seq_ = 0;
  std::optional<BoardTelemetry> telemetry_;
  std::optional<racp::InfoMsg> info_;
  std::optional<racp::NackMsg> nack_;
  Stats stats_;
};

}  // namespace rac
