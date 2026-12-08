// Laptop <-> ESP32 board protocol. This one file pair is compiled into BOTH the firmware
// (as an Arduino library) and the laptop's C++ core (CMake target rac_protocol), so the two
// ends can't drift apart. Spec: docs/protocol.md.
//
// Frame on the wire:  COBS( payload ) 0x00
// Payload:            version u8 | type u8 | seq u16 | stamp_us u32 | body ... | crc16 u16
//   - little-endian; crc16 = CRC-16/CCITT-FALSE over everything before it
//   - COBS removes every 0x00 from the frame, so 0x00 always means "frame ends here": after
//     noise or a dropped byte the reader resynchronizes at the next 0x00.
//
// No heap, no exceptions, no STL containers: it has to run on the ESP32 too.

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace racp {

constexpr uint8_t kVersion = 1;
constexpr size_t kMaxServos = 8;
constexpr size_t kMaxPayload = 160;
constexpr size_t kHeaderSize = 8;
constexpr size_t kCrcSize = 2;
// COBS adds at most one byte per 254, plus one; then the 0x00 delimiter.
constexpr size_t kMaxFrame = kMaxPayload + kMaxPayload / 254 + 2;

enum class MsgType : uint8_t {
  // laptop -> board
  kHello = 0x01,      ///< "who are you?" -> kInfo
  kEnable = 0x02,     ///< torque on, holding the current position (never jumps)
  kDisable = 0x03,    ///< torque off
  kPositions = 0x04,  ///< goal positions; also feeds the watchdog
  kClearFault = 0x05, ///< leave Holding after a watchdog trip / soft stop, once the cause is gone
  kSetMiddle = 0x06,  ///< calibration, torque off only: this servo's current position becomes 2048
  // board -> laptop
  kInfo = 0x81,
  kTelemetry = 0x82,
  kNack = 0x83,  ///< a command was refused; says why
};

/// What the firmware itself is doing (independent of the laptop's RobotState).
enum class BoardState : uint8_t {
  kDisabled = 0,  ///< torque off
  kFollowing = 1, ///< torque on, following kPositions
  kHolding = 2,   ///< torque on, holding position: watchdog, soft stop or servo fault
};

/// Why the board is Holding (or what it noticed). Bits in TelemetryMsg::board_faults.
namespace board_fault {
constexpr uint16_t kWatchdog = 1u << 0;       ///< no valid command for watchdog_ms while following
constexpr uint16_t kSoftStop = 1u << 1;       ///< soft-stop input active
constexpr uint16_t kServoMissing = 1u << 2;   ///< a servo stopped answering
constexpr uint16_t kUnderVoltage = 1u << 3;   ///< supply below the firmware's own limit
constexpr uint16_t kOverTemperature = 1u << 4;
constexpr uint16_t kClamped = 1u << 5;        ///< a goal outside the joint limits was clamped (info)
constexpr uint16_t kUncalibrated = 1u << 6;   ///< limits not generated from calibration: enable refused
}  // namespace board_fault

enum class NackReason : uint8_t {
  kBadVersion = 1,
  kBadLength = 2,
  kUnknownType = 3,
  kNotAllowed = 4,    ///< e.g. kPositions while disabled, kEnable while uncalibrated
  kWrongCount = 5,    ///< kPositions with the wrong number of servos
};

struct Header {
  uint8_t version = kVersion;
  MsgType type = MsgType::kHello;
  uint16_t seq = 0;
  uint32_t stamp_us = 0;  ///< sender's clock, microseconds (wraps every ~71 min)
};

struct PositionsMsg {
  uint8_t count = 0;               ///< servos, in configured order (arm joints, then gripper)
  uint16_t goal[kMaxServos] = {};  ///< raw encoder ticks, 0..4095
};

struct SetMiddleMsg {
  uint8_t servo = 0;  ///< index in configured order (not the bus ID)
};

struct ServoTelemetry {
  uint16_t position = 0;     ///< raw ticks, 0..4095
  int16_t speed = 0;         ///< raw ticks/s (signed)
  int16_t load = 0;          ///< per mille of max drive (signed)
  uint8_t voltage_dv = 0;    ///< decivolts
  uint8_t temperature_c = 0;
  uint8_t status = 0;        ///< ST3215 status register (65)
  uint16_t current_raw = 0;  ///< ST3215 current register (69-70), 6.5 mA per count
  uint8_t flags = 0;         ///< kServoValid | kServoTorque
};
constexpr uint8_t kServoValid = 1u << 0;   ///< answered this cycle
constexpr uint8_t kServoTorque = 1u << 1;  ///< torque enabled

struct TelemetryMsg {
  BoardState state = BoardState::kDisabled;
  uint16_t board_faults = 0;
  uint8_t soft_stop = 0;      ///< soft-stop input level
  uint16_t last_seq = 0;      ///< seq of the last command the board applied
  uint16_t loop_us_max = 0;   ///< longest firmware loop since the last telemetry
  uint16_t rx_errors = 0;     ///< bad frames received so far (wraps)
  uint8_t count = 0;
  ServoTelemetry servo[kMaxServos] = {};
};

struct InfoMsg {
  uint8_t protocol_version = kVersion;
  uint8_t firmware_major = 0;
  uint8_t firmware_minor = 0;
  uint8_t calibrated = 0;
  uint16_t config_hash = 0;  ///< hash of the generated limits, so the laptop can spot a stale flash
  uint8_t count = 0;
  uint8_t ids[kMaxServos] = {};
};

struct NackMsg {
  MsgType rejected = MsgType::kHello;
  NackReason reason = NackReason::kNotAllowed;
  uint16_t seq = 0;
};

// ---- building blocks (exposed for tests)
uint16_t crc16(const uint8_t* data, size_t n);
/// Returns the encoded length (no delimiter). `out` needs n + n/254 + 1 bytes.
size_t cobs_encode(const uint8_t* in, size_t n, uint8_t* out);
/// Returns the decoded length, or 0 if the input isn't valid COBS. `out` needs n bytes.
size_t cobs_decode(const uint8_t* in, size_t n, uint8_t* out);

// ---- encoding: each returns the frame length written to `out` (including the 0x00), 0 on error
size_t encode_command(const Header& h, uint8_t* out, size_t cap);  ///< kHello/kEnable/kDisable/kClearFault
size_t encode_positions(const Header& h, const PositionsMsg& m, uint8_t* out, size_t cap);
size_t encode_telemetry(const Header& h, const TelemetryMsg& m, uint8_t* out, size_t cap);
size_t encode_info(const Header& h, const InfoMsg& m, uint8_t* out, size_t cap);
size_t encode_nack(const Header& h, const NackMsg& m, uint8_t* out, size_t cap);
size_t encode_set_middle(const Header& h, const SetMiddleMsg& m, uint8_t* out, size_t cap);

// ---- decoding a checked payload (from FrameDecoder): false if the body has the wrong length
bool parse_header(const uint8_t* payload, size_t n, Header& h);
bool parse_positions(const uint8_t* payload, size_t n, PositionsMsg& m);
bool parse_telemetry(const uint8_t* payload, size_t n, TelemetryMsg& m);
bool parse_info(const uint8_t* payload, size_t n, InfoMsg& m);
bool parse_nack(const uint8_t* payload, size_t n, NackMsg& m);
bool parse_set_middle(const uint8_t* payload, size_t n, SetMiddleMsg& m);

/// Is seq newer than last, allowing for 16-bit wraparound? (Duplicate or old commands are dropped.)
inline bool seq_newer(uint16_t seq, uint16_t last) {
  return static_cast<int16_t>(static_cast<uint16_t>(seq - last)) > 0;
}

/// Feed received bytes one at a time. push() returns true when a complete frame has arrived and
/// passed COBS and CRC checks; payload()/size() then hold it (valid until the next push()).
class FrameDecoder {
 public:
  bool push(uint8_t byte);
  const uint8_t* payload() const { return decoded_; }
  size_t size() const { return decoded_size_; }

  uint32_t frames_ok = 0;
  uint32_t cobs_errors = 0;  ///< not valid COBS (corrupted, truncated)
  uint32_t crc_errors = 0;   ///< valid COBS, wrong checksum
  uint32_t overflows = 0;    ///< longer than kMaxFrame without a delimiter

 private:
  uint8_t buffer_[kMaxFrame] = {};
  size_t used_ = 0;
  bool overflowed_ = false;
  uint8_t decoded_[kMaxFrame] = {};
  size_t decoded_size_ = 0;
};

}  // namespace racp
