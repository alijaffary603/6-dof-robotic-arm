#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "rac_protocol.h"

namespace racp {
namespace {

std::vector<uint8_t> frame_of(size_t (*encode)(const Header&, uint8_t*, size_t), const Header& h) {
  std::vector<uint8_t> f(kMaxFrame);
  f.resize(encode(h, f.data(), f.size()));
  return f;
}

TelemetryMsg sample_telemetry() {
  TelemetryMsg t;
  t.state = BoardState::kFollowing;
  t.board_faults = board_fault::kClamped;
  t.soft_stop = 0;
  t.last_seq = 65535;
  t.loop_us_max = 812;
  t.rx_errors = 3;
  t.count = 6;
  for (uint8_t i = 0; i < t.count; ++i) {
    ServoTelemetry& s = t.servo[i];
    s.position = static_cast<uint16_t>(100 * i + 7);
    s.speed = static_cast<int16_t>(-50 * i);
    s.load = static_cast<int16_t>(i % 2 ? -300 : 250);
    s.voltage_dv = 121;
    s.temperature_c = static_cast<uint8_t>(30 + i);
    s.status = 0;
    s.current_raw = static_cast<uint16_t>(40 + i);
    s.flags = kServoValid | kServoTorque;
  }
  return t;
}

// Feed a whole byte stream; collect checked payloads.
std::vector<std::vector<uint8_t>> decode_all(FrameDecoder& d, const std::vector<uint8_t>& bytes) {
  std::vector<std::vector<uint8_t>> out;
  for (uint8_t b : bytes) {
    if (d.push(b)) out.emplace_back(d.payload(), d.payload() + d.size());
  }
  return out;
}

TEST(Crc16, MatchesTheStandardCheckValue) {
  const uint8_t check[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  EXPECT_EQ(crc16(check, sizeof(check)), 0x29B1);  // CRC-16/CCITT-FALSE check value
}

TEST(Cobs, RoundTripsRandomDataAndNeverEmitsZero) {
  std::mt19937 rng(1);
  for (int trial = 0; trial < 2000; ++trial) {
    const size_t n = rng() % 600;
    std::vector<uint8_t> in(n), enc(n + n / 254 + 2), dec(n + 2);
    for (auto& b : in) b = static_cast<uint8_t>(rng() % 4 == 0 ? 0 : rng());  // plenty of zeros
    const size_t m = cobs_encode(in.data(), n, enc.data());
    ASSERT_LE(m, n + n / 254 + 1);
    for (size_t i = 0; i < m; ++i) ASSERT_NE(enc[i], 0) << "trial " << trial;
    ASSERT_EQ(cobs_decode(enc.data(), m, dec.data()), n);
    ASSERT_TRUE(std::equal(in.begin(), in.end(), dec.begin()));
  }
}

TEST(Protocol, TelemetryRoundTrips) {
  Header h;
  h.type = MsgType::kTelemetry;
  h.seq = 40000;
  h.stamp_us = 123456789;
  const TelemetryMsg t = sample_telemetry();
  uint8_t frame[kMaxFrame];
  const size_t n = encode_telemetry(h, t, frame, sizeof(frame));
  ASSERT_GT(n, 0u);
  EXPECT_EQ(frame[n - 1], 0);  // delimiter

  FrameDecoder d;
  const auto got = decode_all(d, std::vector<uint8_t>(frame, frame + n));
  ASSERT_EQ(got.size(), 1u);
  Header h2;
  TelemetryMsg t2;
  ASSERT_TRUE(parse_header(got[0].data(), got[0].size(), h2));
  ASSERT_TRUE(parse_telemetry(got[0].data(), got[0].size(), t2));
  EXPECT_EQ(h2.type, MsgType::kTelemetry);
  EXPECT_EQ(h2.seq, 40000);
  EXPECT_EQ(h2.stamp_us, 123456789u);
  EXPECT_EQ(t2.state, t.state);
  EXPECT_EQ(t2.last_seq, 65535);
  EXPECT_EQ(t2.count, 6);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(t2.servo[i].position, t.servo[i].position);
    EXPECT_EQ(t2.servo[i].speed, t.servo[i].speed);
    EXPECT_EQ(t2.servo[i].load, t.servo[i].load);
    EXPECT_EQ(t2.servo[i].current_raw, t.servo[i].current_raw);
    EXPECT_EQ(t2.servo[i].flags, t.servo[i].flags);
  }
}

TEST(Protocol, PositionsInfoAndNackRoundTrip) {
  uint8_t frame[kMaxFrame];
  FrameDecoder d;
  Header h;
  h.type = MsgType::kPositions;
  PositionsMsg p;
  p.count = 6;
  for (uint8_t i = 0; i < 6; ++i) p.goal[i] = static_cast<uint16_t>(4095 - i);
  auto payloads = decode_all(d, std::vector<uint8_t>(frame, frame + encode_positions(h, p, frame, sizeof(frame))));
  PositionsMsg p2;
  ASSERT_EQ(payloads.size(), 1u);
  ASSERT_TRUE(parse_positions(payloads[0].data(), payloads[0].size(), p2));
  EXPECT_EQ(p2.count, 6);
  EXPECT_EQ(p2.goal[5], 4090);

  h.type = MsgType::kInfo;
  InfoMsg info;
  info.firmware_major = 1;
  info.calibrated = 1;
  info.config_hash = 0xBEEF;
  info.count = 3;
  info.ids[2] = 9;
  payloads = decode_all(d, std::vector<uint8_t>(frame, frame + encode_info(h, info, frame, sizeof(frame))));
  InfoMsg info2;
  ASSERT_TRUE(parse_info(payloads[0].data(), payloads[0].size(), info2));
  EXPECT_EQ(info2.config_hash, 0xBEEF);
  EXPECT_EQ(info2.ids[2], 9);

  h.type = MsgType::kNack;
  NackMsg nk;
  nk.rejected = MsgType::kEnable;
  nk.reason = NackReason::kNotAllowed;
  nk.seq = 77;
  payloads = decode_all(d, std::vector<uint8_t>(frame, frame + encode_nack(h, nk, frame, sizeof(frame))));
  NackMsg nk2;
  ASSERT_TRUE(parse_nack(payloads[0].data(), payloads[0].size(), nk2));
  EXPECT_EQ(nk2.rejected, MsgType::kEnable);
  EXPECT_EQ(nk2.seq, 77);
}

TEST(Protocol, ParsersRejectBodiesOfTheWrongLength) {
  uint8_t frame[kMaxFrame];
  FrameDecoder d;
  Header h;
  h.type = MsgType::kPositions;
  PositionsMsg p;
  p.count = 3;
  auto payloads = decode_all(d, std::vector<uint8_t>(frame, frame + encode_positions(h, p, frame, sizeof(frame))));
  TelemetryMsg t;
  EXPECT_FALSE(parse_telemetry(payloads[0].data(), payloads[0].size(), t));  // a positions body isn't telemetry
  // Header-only payload: no body at all.
  payloads = decode_all(d, frame_of(encode_command, h));
  EXPECT_FALSE(parse_positions(payloads[0].data(), payloads[0].size(), p));
}

TEST(Protocol, CorruptedTruncatedAndDuplicatedFramesAreHandled) {
  Header h;
  h.type = MsgType::kTelemetry;
  uint8_t frame[kMaxFrame];
  const size_t n = encode_telemetry(h, sample_telemetry(), frame, sizeof(frame));
  const std::vector<uint8_t> good(frame, frame + n);

  FrameDecoder d;
  std::vector<uint8_t> stream;
  // 1. a flipped bit: CRC catches it
  std::vector<uint8_t> flipped = good;
  flipped[10] ^= 0x04;
  if (flipped[10] == 0) flipped[10] = 0x55;  // keep it from becoming a delimiter
  stream.insert(stream.end(), flipped.begin(), flipped.end());
  // 2. truncated: the first half, then a delimiter
  stream.insert(stream.end(), good.begin(), good.begin() + static_cast<long>(n / 2));
  stream.push_back(0);
  // 3. the good frame twice (a duplicate)
  stream.insert(stream.end(), good.begin(), good.end());
  stream.insert(stream.end(), good.begin(), good.end());

  const auto got = decode_all(d, stream);
  EXPECT_EQ(got.size(), 2u);  // both copies decode; dropping duplicates is the seq number's job
  EXPECT_EQ(d.crc_errors + d.cobs_errors, 2u);
}

TEST(Protocol, ResynchronizesAfterGarbageAndSurvivesRandomBytes) {
  Header h;
  h.type = MsgType::kTelemetry;
  uint8_t frame[kMaxFrame];
  const size_t n = encode_telemetry(h, sample_telemetry(), frame, sizeof(frame));
  std::mt19937 rng(3);
  FrameDecoder d;
  int good_frames = 0, false_frames = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    // random noise of random length, then a real frame
    const size_t noise = rng() % 400;
    for (size_t i = 0; i < noise; ++i) {
      if (d.push(static_cast<uint8_t>(rng()))) {
        TelemetryMsg t;
        // Random bytes can pass CRC-16 by chance (1 in 65536); that's why bodies are length-checked too.
        if (parse_telemetry(d.payload(), d.size(), t)) ++false_frames;
      }
    }
    d.push(0);  // a delimiter ends whatever partial garbage came before
    for (size_t i = 0; i < n; ++i) good_frames += d.push(frame[i]);
  }
  EXPECT_EQ(good_frames, 3000);
  EXPECT_EQ(false_frames, 0);
}

TEST(Protocol, OverlongInputIsDroppedNotOverflowed) {
  FrameDecoder d;
  for (size_t i = 0; i < 10 * kMaxFrame; ++i) EXPECT_FALSE(d.push(0x42));
  EXPECT_FALSE(d.push(0));
  EXPECT_EQ(d.overflows, 1u);
}

TEST(Protocol, SequenceNumbersCompareAcrossWraparound) {
  EXPECT_TRUE(seq_newer(1, 0));
  EXPECT_FALSE(seq_newer(0, 0));
  EXPECT_FALSE(seq_newer(5, 6));
  EXPECT_TRUE(seq_newer(2, 65534));  // wrapped
  EXPECT_FALSE(seq_newer(65534, 2));
}

TEST(Protocol, EncodersRefuseBuffersThatAreTooSmall) {
  Header h;
  uint8_t tiny[8];
  EXPECT_EQ(encode_telemetry(h, sample_telemetry(), tiny, sizeof(tiny)), 0u);
  PositionsMsg p;
  p.count = kMaxServos + 1;
  uint8_t frame[kMaxFrame];
  EXPECT_EQ(encode_positions(h, p, frame, sizeof(frame)), 0u);
}

}  // namespace
}  // namespace racp
