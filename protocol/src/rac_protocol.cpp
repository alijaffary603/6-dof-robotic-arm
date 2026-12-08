#include "rac_protocol.h"

#include <string.h>

namespace racp {

uint16_t crc16(const uint8_t* data, size_t n) {
  unsigned crc = 0xFFFFu;  // CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection
  for (size_t i = 0; i < n; ++i) {
    crc ^= static_cast<unsigned>(data[i]) << 8u;
    for (int b = 0; b < 8; ++b) crc = (crc & 0x8000u) ? ((crc << 1u) ^ 0x1021u) : (crc << 1u);
    crc &= 0xFFFFu;
  }
  return static_cast<uint16_t>(crc);
}

size_t cobs_encode(const uint8_t* in, size_t n, uint8_t* out) {
  size_t write = 1, code_at = 0;
  uint8_t code = 1;
  for (size_t i = 0; i < n; ++i) {
    if (in[i] == 0) {
      out[code_at] = code;
      code_at = write++;
      code = 1;
    } else {
      out[write++] = in[i];
      if (++code == 0xFF) {
        out[code_at] = code;
        code_at = write++;
        code = 1;
      }
    }
  }
  out[code_at] = code;
  return write;
}

size_t cobs_decode(const uint8_t* in, size_t n, uint8_t* out) {
  size_t read = 0, write = 0;
  while (read < n) {
    const uint8_t code = in[read++];
    if (code == 0) return 0;  // a zero can't appear inside a COBS frame
    for (uint8_t k = 1; k < code; ++k) {
      if (read >= n || in[read] == 0) return 0;  // truncated or corrupted
      out[write++] = in[read++];
    }
    if (code != 0xFF && read < n) out[write++] = 0;
  }
  return write;
}

namespace {

class Writer {
 public:
  Writer(uint8_t* buf, size_t cap) : buf_(buf), cap_(cap) {}
  void u8(uint8_t v) {
    if (n_ < cap_) buf_[n_] = v;
    ++n_;
  }
  void u16(uint16_t v) {
    u8(static_cast<uint8_t>(v & 0xFF));
    u8(static_cast<uint8_t>(v >> 8));
  }
  void i16(int16_t v) { u16(static_cast<uint16_t>(v)); }
  void u32(uint32_t v) {
    u16(static_cast<uint16_t>(v & 0xFFFF));
    u16(static_cast<uint16_t>(v >> 16));
  }
  size_t size() const { return n_; }
  bool ok() const { return n_ <= cap_; }

 private:
  uint8_t* buf_;
  size_t cap_, n_ = 0;
};

class Reader {
 public:
  Reader(const uint8_t* buf, size_t n) : buf_(buf), n_(n) {}
  uint8_t u8() {  // past the end reads 0 and still advances, so exactly_consumed() catches short bodies
    const uint8_t v = pos_ < n_ ? buf_[pos_] : uint8_t{0};
    ++pos_;
    return v;
  }
  uint16_t u16() {
    const uint16_t lo = u8();
    return static_cast<uint16_t>(lo | static_cast<uint16_t>(u8() << 8));
  }
  int16_t i16() { return static_cast<int16_t>(u16()); }
  uint32_t u32() {
    const uint32_t lo = u16();
    return lo | (static_cast<uint32_t>(u16()) << 16);
  }
  bool exactly_consumed() const { return pos_ == n_; }

 private:
  const uint8_t* buf_;
  size_t n_, pos_ = 0;
};

void write_header(Writer& w, const Header& h) {
  w.u8(h.version);
  w.u8(static_cast<uint8_t>(h.type));
  w.u16(h.seq);
  w.u32(h.stamp_us);
}

// Appends the CRC, COBS-encodes into out, appends the delimiter.
size_t finish(uint8_t* payload, Writer& w, uint8_t* out, size_t cap) {
  if (!w.ok() || w.size() + kCrcSize > kMaxPayload) return 0;
  const uint16_t crc = crc16(payload, w.size());
  w.u16(crc);
  const size_t n = w.size();
  if (n + n / 254 + 2 > cap) return 0;
  const size_t len = cobs_encode(payload, n, out);
  out[len] = 0;
  return len + 1;
}

// A checked payload is header | body | crc. This reads just the body.
Reader body_reader(const uint8_t* payload, size_t n) {
  return Reader(payload + kHeaderSize, n >= kHeaderSize + kCrcSize ? n - kHeaderSize - kCrcSize : 0);
}

}  // namespace

size_t encode_command(const Header& h, uint8_t* out, size_t cap) {
  uint8_t p[kMaxPayload];
  Writer w(p, sizeof(p));
  write_header(w, h);
  return finish(p, w, out, cap);
}

size_t encode_positions(const Header& h, const PositionsMsg& m, uint8_t* out, size_t cap) {
  if (m.count > kMaxServos) return 0;
  uint8_t p[kMaxPayload];
  Writer w(p, sizeof(p));
  write_header(w, h);
  w.u8(m.count);
  for (uint8_t i = 0; i < m.count; ++i) w.u16(m.goal[i]);
  return finish(p, w, out, cap);
}

size_t encode_telemetry(const Header& h, const TelemetryMsg& m, uint8_t* out, size_t cap) {
  if (m.count > kMaxServos) return 0;
  uint8_t p[kMaxPayload];
  Writer w(p, sizeof(p));
  write_header(w, h);
  w.u8(static_cast<uint8_t>(m.state));
  w.u16(m.board_faults);
  w.u8(m.soft_stop);
  w.u16(m.last_seq);
  w.u16(m.loop_us_max);
  w.u16(m.rx_errors);
  w.u8(m.count);
  for (uint8_t i = 0; i < m.count; ++i) {
    const ServoTelemetry& s = m.servo[i];
    w.u16(s.position);
    w.i16(s.speed);
    w.i16(s.load);
    w.u8(s.voltage_dv);
    w.u8(s.temperature_c);
    w.u8(s.status);
    w.u16(s.current_raw);
    w.u8(s.flags);
  }
  return finish(p, w, out, cap);
}

size_t encode_info(const Header& h, const InfoMsg& m, uint8_t* out, size_t cap) {
  if (m.count > kMaxServos) return 0;
  uint8_t p[kMaxPayload];
  Writer w(p, sizeof(p));
  write_header(w, h);
  w.u8(m.protocol_version);
  w.u8(m.firmware_major);
  w.u8(m.firmware_minor);
  w.u8(m.calibrated);
  w.u16(m.config_hash);
  w.u8(m.count);
  for (uint8_t i = 0; i < m.count; ++i) w.u8(m.ids[i]);
  return finish(p, w, out, cap);
}

size_t encode_nack(const Header& h, const NackMsg& m, uint8_t* out, size_t cap) {
  uint8_t p[kMaxPayload];
  Writer w(p, sizeof(p));
  write_header(w, h);
  w.u8(static_cast<uint8_t>(m.rejected));
  w.u8(static_cast<uint8_t>(m.reason));
  w.u16(m.seq);
  return finish(p, w, out, cap);
}

size_t encode_set_middle(const Header& h, const SetMiddleMsg& m, uint8_t* out, size_t cap) {
  uint8_t p[kMaxPayload];
  Writer w(p, sizeof(p));
  write_header(w, h);
  w.u8(m.servo);
  return finish(p, w, out, cap);
}

bool parse_header(const uint8_t* payload, size_t n, Header& h) {
  if (n < kHeaderSize + kCrcSize) return false;
  Reader r(payload, n);
  h.version = r.u8();
  h.type = static_cast<MsgType>(r.u8());
  h.seq = r.u16();
  h.stamp_us = r.u32();
  return true;
}

bool parse_positions(const uint8_t* payload, size_t n, PositionsMsg& m) {
  Reader r = body_reader(payload, n);
  m.count = r.u8();
  if (m.count > kMaxServos) return false;
  for (uint8_t i = 0; i < m.count; ++i) m.goal[i] = r.u16();
  return r.exactly_consumed();
}

bool parse_telemetry(const uint8_t* payload, size_t n, TelemetryMsg& m) {
  Reader r = body_reader(payload, n);
  m.state = static_cast<BoardState>(r.u8());
  m.board_faults = r.u16();
  m.soft_stop = r.u8();
  m.last_seq = r.u16();
  m.loop_us_max = r.u16();
  m.rx_errors = r.u16();
  m.count = r.u8();
  if (m.count > kMaxServos) return false;
  for (uint8_t i = 0; i < m.count; ++i) {
    ServoTelemetry& s = m.servo[i];
    s.position = r.u16();
    s.speed = r.i16();
    s.load = r.i16();
    s.voltage_dv = r.u8();
    s.temperature_c = r.u8();
    s.status = r.u8();
    s.current_raw = r.u16();
    s.flags = r.u8();
  }
  return r.exactly_consumed();
}

bool parse_info(const uint8_t* payload, size_t n, InfoMsg& m) {
  Reader r = body_reader(payload, n);
  m.protocol_version = r.u8();
  m.firmware_major = r.u8();
  m.firmware_minor = r.u8();
  m.calibrated = r.u8();
  m.config_hash = r.u16();
  m.count = r.u8();
  if (m.count > kMaxServos) return false;
  for (uint8_t i = 0; i < m.count; ++i) m.ids[i] = r.u8();
  return r.exactly_consumed();
}

bool parse_nack(const uint8_t* payload, size_t n, NackMsg& m) {
  Reader r = body_reader(payload, n);
  m.rejected = static_cast<MsgType>(r.u8());
  m.reason = static_cast<NackReason>(r.u8());
  m.seq = r.u16();
  return r.exactly_consumed();
}

bool parse_set_middle(const uint8_t* payload, size_t n, SetMiddleMsg& m) {
  Reader r = body_reader(payload, n);
  m.servo = r.u8();
  return r.exactly_consumed();
}

bool FrameDecoder::push(uint8_t byte) {
  if (byte != 0) {
    if (used_ < sizeof(buffer_)) {
      buffer_[used_++] = byte;
    } else if (!overflowed_) {
      overflowed_ = true;
      ++overflows;
    }
    return false;
  }
  // Delimiter: try to decode what we collected.
  const size_t n = used_;
  const bool overflowed = overflowed_;
  used_ = 0;
  overflowed_ = false;
  if (n == 0 || overflowed) return false;  // empty (back-to-back delimiters) or garbage
  const size_t len = cobs_decode(buffer_, n, decoded_);
  if (len < kHeaderSize + kCrcSize) {
    ++cobs_errors;
    return false;
  }
  const uint16_t got = static_cast<uint16_t>(decoded_[len - 2] | (decoded_[len - 1] << 8));
  if (crc16(decoded_, len - kCrcSize) != got) {
    ++crc_errors;
    return false;
  }
  decoded_size_ = len;
  ++frames_ok;
  return true;
}

}  // namespace racp
