#include "rac/board_link.hpp"

#include <chrono>
#include <stdexcept>

namespace rac {

BoardLink::BoardLink(const std::string& path, int baud) : port_(path, baud) {}

double BoardLink::now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

racp::Header BoardLink::next_header(racp::MsgType type) {
  racp::Header h;
  h.type = type;
  h.seq = ++seq_;
  h.stamp_us = static_cast<std::uint32_t>(static_cast<std::uint64_t>(now() * 1e6));
  return h;
}

void BoardLink::send_frame(const std::uint8_t* frame, std::size_t n) {
  if (n == 0 || port_.write(frame, n) != n) ++stats_.send_failures;
}

std::uint16_t BoardLink::send_simple(racp::MsgType type) {
  const racp::Header h = next_header(type);
  std::uint8_t frame[racp::kMaxFrame];
  send_frame(frame, racp::encode_command(h, frame, sizeof(frame)));
  return h.seq;
}

std::uint16_t BoardLink::hello() { return send_simple(racp::MsgType::kHello); }
std::uint16_t BoardLink::enable() { return send_simple(racp::MsgType::kEnable); }
std::uint16_t BoardLink::disable() { return send_simple(racp::MsgType::kDisable); }
std::uint16_t BoardLink::clear_fault() { return send_simple(racp::MsgType::kClearFault); }

std::uint16_t BoardLink::send_positions(const std::vector<std::uint16_t>& goals) {
  if (goals.size() > racp::kMaxServos) throw std::invalid_argument("too many servos");
  racp::PositionsMsg m;
  m.count = static_cast<std::uint8_t>(goals.size());
  for (std::size_t i = 0; i < goals.size(); ++i) m.goal[i] = goals[i];
  const racp::Header h = next_header(racp::MsgType::kPositions);
  std::uint8_t frame[racp::kMaxFrame];
  send_frame(frame, racp::encode_positions(h, m, frame, sizeof(frame)));
  return h.seq;
}

std::uint16_t BoardLink::set_middle(std::uint8_t servo) {
  racp::SetMiddleMsg m;
  m.servo = servo;
  const racp::Header h = next_header(racp::MsgType::kSetMiddle);
  std::uint8_t frame[racp::kMaxFrame];
  send_frame(frame, racp::encode_set_middle(h, m, frame, sizeof(frame)));
  return h.seq;
}

int BoardLink::poll(int timeout_ms) {
  std::uint8_t buf[512];
  int handled = 0;
  int wait = timeout_ms;
  for (;;) {
    const std::size_t n = port_.read(buf, sizeof(buf), wait);
    if (n == 0) break;
    for (std::size_t i = 0; i < n; ++i) {
      if (decoder_.push(buf[i])) {
        handle(decoder_.payload(), decoder_.size());
        ++handled;
      }
    }
    wait = 0;  // drain what's already there, but don't wait again
  }
  return handled;
}

void BoardLink::handle(const std::uint8_t* payload, std::size_t n) {
  racp::Header h;
  if (!racp::parse_header(payload, n, h)) return;
  if (h.version != racp::kVersion) {
    ++stats_.version_mismatch;
    return;
  }
  switch (h.type) {
    case racp::MsgType::kTelemetry: {
      BoardTelemetry t;
      if (!racp::parse_telemetry(payload, n, t.msg)) return;
      t.seq = h.seq;
      t.board_stamp_us = h.stamp_us;
      t.received_at = now();
      telemetry_ = t;
      ++stats_.telemetry;
      return;
    }
    case racp::MsgType::kInfo: {
      racp::InfoMsg m;
      if (racp::parse_info(payload, n, m)) info_ = m;
      return;
    }
    case racp::MsgType::kNack: {
      racp::NackMsg m;
      if (racp::parse_nack(payload, n, m)) {
        nack_ = m;
        ++stats_.nacks;
      }
      return;
    }
    default:
      ++stats_.unknown;
  }
}

BoardLink::Stats BoardLink::stats() const {
  Stats s = stats_;
  s.frames_ok = decoder_.frames_ok;
  s.crc_errors = decoder_.crc_errors;
  s.cobs_errors = decoder_.cobs_errors;
  s.overflows = decoder_.overflows;
  return s;
}

}  // namespace rac
