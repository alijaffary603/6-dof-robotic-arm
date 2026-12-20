// The firmware's rules, tested on the laptop (the ESP32 runs this exact code).

#include <gtest/gtest.h>

#include <vector>

#include "rac_board.h"

namespace racp {
namespace {

constexpr uint8_t kN = 3;

BoardConfig config(bool calibrated = true) {
  BoardConfig c;
  c.count = kN;
  for (uint8_t i = 0; i < kN; ++i) {
    c.ids[i] = static_cast<uint8_t>(i + 1);
    c.min_raw[i] = 1000;
    c.max_raw[i] = 3000;
    c.speed_raw[i] = 1024;
  }
  c.calibrated = calibrated;
  c.watchdog_ms = 200;
  return c;
}

// Builds checked payloads the way they'd arrive from the laptop.
struct Laptop {
  uint16_t seq = 0;
  std::vector<uint8_t> payload(MsgType type, const PositionsMsg* p = nullptr, uint8_t version = kVersion) {
    Header h;
    h.version = version;
    h.type = type;
    h.seq = ++seq;
    uint8_t frame[kMaxFrame];
    const size_t n = p ? encode_positions(h, *p, frame, sizeof(frame)) : encode_command(h, frame, sizeof(frame));
    FrameDecoder d;
    for (size_t i = 0; i < n; ++i) {
      if (d.push(frame[i])) return {d.payload(), d.payload() + d.size()};
    }
    return {};
  }
};

struct Bench {
  BoardLogic board{config()};
  Laptop laptop;
  ServoTelemetry servos[kN];
  uint8_t reply[kMaxFrame];
  uint32_t now = 0;

  Bench() {
    for (auto& s : servos) {
      s.position = 2000;
      s.voltage_dv = 120;
      s.temperature_c = 30;
      s.flags = kServoValid;
    }
  }
  size_t send(MsgType t, const PositionsMsg* p = nullptr) {
    const auto pl = laptop.payload(t, p);
    return board.on_frame(pl.data(), pl.size(), now, reply, sizeof(reply));
  }
  void cycle(uint32_t ms = 10, bool soft_stop = false) {
    now += ms;
    board.on_cycle(servos, kN, soft_stop, now);
  }
  PositionsMsg goals(uint16_t g) {
    PositionsMsg m;
    m.count = kN;
    for (uint8_t i = 0; i < kN; ++i) m.goal[i] = g;
    return m;
  }
  NackMsg nack() {
    FrameDecoder d;
    NackMsg m;
    for (size_t i = 0; i < kMaxFrame; ++i) {
      if (d.push(reply[i])) {
        EXPECT_TRUE(parse_nack(d.payload(), d.size(), m));
        break;
      }
    }
    return m;
  }
};

TEST(BoardLogic, StartsDisabledWithTorqueOff) {
  Bench b;
  EXPECT_EQ(b.board.state(), BoardState::kDisabled);
  EXPECT_FALSE(b.board.torque_wanted());
}

TEST(BoardLogic, EnableHoldsTheCurrentPositionSoNothingJumps) {
  Bench b;
  b.cycle();
  EXPECT_EQ(b.send(MsgType::kEnable), 0u);
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);
  EXPECT_TRUE(b.board.torque_wanted());
  ASSERT_TRUE(b.board.take_goals_dirty());
  for (uint8_t i = 0; i < kN; ++i) EXPECT_EQ(b.board.goals()[i], 2000);
}

TEST(BoardLogic, EnableIsRefusedWhenUncalibrated) {
  BoardLogic board(config(false));
  Laptop laptop;
  ServoTelemetry s[kN];
  for (auto& r : s) r = {2000, 0, 0, 120, 30, 0, 0, kServoValid};
  board.on_cycle(s, kN, false, 10);
  const auto pl = laptop.payload(MsgType::kEnable);
  uint8_t reply[kMaxFrame];
  EXPECT_GT(board.on_frame(pl.data(), pl.size(), 10, reply, sizeof(reply)), 0u);  // a Nack
  EXPECT_EQ(board.state(), BoardState::kDisabled);
  EXPECT_TRUE(board.faults() & board_fault::kUncalibrated);
}

TEST(BoardLogic, EnableIsRefusedBeforeEveryServoHasAnswered) {
  Bench b;
  b.servos[1].flags = 0;
  b.cycle();
  EXPECT_GT(b.send(MsgType::kEnable), 0u);
  EXPECT_EQ(b.nack().reason, NackReason::kNotAllowed);
  EXPECT_EQ(b.board.state(), BoardState::kDisabled);
}

TEST(BoardLogic, GoalsOutsideTheLimitsAreClampedAndFlagged) {
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  PositionsMsg m = b.goals(2500);
  m.goal[0] = 10;    // below min 1000
  m.goal[2] = 4000;  // above max 3000
  b.send(MsgType::kPositions, &m);
  EXPECT_EQ(b.board.goals()[0], 1000);
  EXPECT_EQ(b.board.goals()[1], 2500);
  EXPECT_EQ(b.board.goals()[2], 3000);
  EXPECT_TRUE(b.board.faults() & board_fault::kClamped);
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);  // clamping is a warning, not a stop
}

TEST(BoardLogic, DuplicateAndOldCommandsAreIgnored) {
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  PositionsMsg first = b.goals(2100);
  const auto newer = b.laptop.payload(MsgType::kPositions, &first);  // seq k
  PositionsMsg second = b.goals(2200);
  const auto newest = b.laptop.payload(MsgType::kPositions, &second);  // seq k+1
  b.board.on_frame(newest.data(), newest.size(), b.now, b.reply, sizeof(b.reply));
  b.board.on_frame(newer.data(), newer.size(), b.now, b.reply, sizeof(b.reply));    // arrives late
  b.board.on_frame(newest.data(), newest.size(), b.now, b.reply, sizeof(b.reply));  // duplicate
  EXPECT_EQ(b.board.goals()[0], 2200);
}

TEST(BoardLogic, WatchdogHoldsPositionWhenTheLaptopGoesQuiet) {
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  PositionsMsg m = b.goals(2300);
  for (int k = 0; k < 10; ++k) {  // commands every 20 ms: fine
    b.send(MsgType::kPositions, &m);
    b.cycle(20);
  }
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);
  for (int k = 0; k < 25; ++k) b.cycle(10);  // 250 ms of silence
  EXPECT_EQ(b.board.state(), BoardState::kHolding);
  EXPECT_TRUE(b.board.faults() & board_fault::kWatchdog);
  EXPECT_TRUE(b.board.torque_wanted());  // holds, doesn't drop the arm
  EXPECT_EQ(b.board.goals()[0], 2300);   // where it was going: no jump

  // Commands are refused until the laptop clears the fault on purpose.
  EXPECT_GT(b.send(MsgType::kPositions, &m), 0u);
  EXPECT_EQ(b.nack().reason, NackReason::kNotAllowed);
  b.send(MsgType::kClearFault);
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);
}

TEST(BoardLogic, SoftStopHoldsAndCanOnlyBeClearedAfterRelease) {
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  b.cycle(10, /*soft_stop=*/true);
  EXPECT_EQ(b.board.state(), BoardState::kHolding);
  EXPECT_GT(b.send(MsgType::kClearFault), 0u);  // still pressed: refused
  EXPECT_EQ(b.board.state(), BoardState::kHolding);
  b.cycle(10, false);
  EXPECT_EQ(b.send(MsgType::kClearFault), 0u);
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);
}

TEST(BoardLogic, MissingServoLowVoltageAndHeatHold) {
  struct Case {
    void (*mutate)(ServoTelemetry&);
    uint16_t bit;
    int cycles;
  };
  const Case cases[] = {
      {[](ServoTelemetry& s) { s.flags = 0; }, board_fault::kServoMissing, 6},
      {[](ServoTelemetry& s) { s.voltage_dv = 90; }, board_fault::kUnderVoltage, 5},  // slow_fault_cycles
      {[](ServoTelemetry& s) { s.temperature_c = 80; }, board_fault::kOverTemperature, 5},
  };
  for (const Case& c : cases) {
    Bench b;
    b.cycle();
    b.send(MsgType::kEnable);
    PositionsMsg m = b.goals(2000);
    c.mutate(b.servos[1]);
    for (int k = 0; k < c.cycles; ++k) {
      b.send(MsgType::kPositions, &m);
      b.cycle();
    }
    EXPECT_EQ(b.board.state(), BoardState::kHolding) << c.bit;
    EXPECT_TRUE(b.board.faults() & c.bit) << c.bit;
  }
}

TEST(BoardLogic, OneGarbledTemperatureOrVoltageReadingDoesNotHold) {
  // On the real arm a single bad reply read over 70 C from servos at 30 C, and the board stopped the arm.
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  PositionsMsg m = b.goals(2000);
  for (int glitch = 0; glitch < 3; ++glitch) {
    const ServoTelemetry hot = b.servos[2], low = b.servos[1];
    b.servos[2].temperature_c = 200;
    b.servos[1].voltage_dv = 20;
    b.send(MsgType::kPositions, &m);
    b.cycle();
    b.servos[2] = hot;
    b.servos[1] = low;
    m = b.goals(2000);
    b.send(MsgType::kPositions, &m);
    b.cycle();
    m = b.goals(2000);
  }
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);
  EXPECT_EQ(b.board.faults(), 0u);
}

TEST(BoardLogic, FlatBatteryFromTheFirstReadingRefusesEnable) {
  Bench b;
  for (auto& s : b.servos) s.voltage_dv = 80;
  b.cycle();
  b.send(MsgType::kEnable);
  EXPECT_EQ(b.board.state(), BoardState::kDisabled);
}

TEST(BoardLogic, OneMissedReplyIsNotAMissingServo) {
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  PositionsMsg m = b.goals(2000);
  b.servos[0].flags = 0;
  b.send(MsgType::kPositions, &m);
  b.cycle();
  b.servos[0].flags = kServoValid;
  b.send(MsgType::kPositions, &m);
  b.cycle();
  EXPECT_EQ(b.board.state(), BoardState::kFollowing);
}

TEST(BoardLogic, DisableAlwaysWorks) {
  Bench b;
  b.cycle();
  b.send(MsgType::kEnable);
  b.cycle(10, true);  // holding
  b.send(MsgType::kDisable);
  EXPECT_EQ(b.board.state(), BoardState::kDisabled);
  EXPECT_FALSE(b.board.torque_wanted());
}

TEST(BoardLogic, RejectsWrongVersionWrongCountAndUnknownTypes) {
  Bench b;
  b.cycle();
  auto pl = b.laptop.payload(MsgType::kHello, nullptr, kVersion + 1);
  EXPECT_GT(b.board.on_frame(pl.data(), pl.size(), b.now, b.reply, sizeof(b.reply)), 0u);
  EXPECT_EQ(b.nack().reason, NackReason::kBadVersion);

  b.send(MsgType::kEnable);
  PositionsMsg two = b.goals(2000);
  two.count = 2;
  b.send(MsgType::kPositions, &two);
  EXPECT_EQ(b.nack().reason, NackReason::kWrongCount);

  pl = b.laptop.payload(static_cast<MsgType>(0x7E));
  b.board.on_frame(pl.data(), pl.size(), b.now, b.reply, sizeof(b.reply));
  EXPECT_EQ(b.nack().reason, NackReason::kUnknownType);
}

TEST(BoardLogic, SetMiddleOnlyWithTorqueOff) {
  Bench b;
  b.cycle();
  auto set_middle = [&b](uint8_t servo) {
    Header h;
    h.type = MsgType::kSetMiddle;
    h.seq = ++b.laptop.seq;
    SetMiddleMsg m;
    m.servo = servo;
    uint8_t frame[kMaxFrame];
    const size_t n = encode_set_middle(h, m, frame, sizeof(frame));
    FrameDecoder d;
    for (size_t i = 0; i < n; ++i) {
      if (d.push(frame[i])) return b.board.on_frame(d.payload(), d.size(), b.now, b.reply, sizeof(b.reply));
    }
    return size_t{0};
  };
  uint8_t which = 99;
  EXPECT_EQ(set_middle(1), 0u);
  ASSERT_TRUE(b.board.take_set_middle(which));
  EXPECT_EQ(which, 1);
  EXPECT_FALSE(b.board.take_set_middle(which));  // only once
  EXPECT_GT(set_middle(kN), 0u);                 // no such servo
  b.send(MsgType::kEnable);
  EXPECT_GT(set_middle(0), 0u);  // torque on: refused
  EXPECT_EQ(b.nack().reason, NackReason::kNotAllowed);
  EXPECT_FALSE(b.board.take_set_middle(which));
}

TEST(BoardLogic, HelloAnswersWithInfo) {
  Bench b;
  const size_t n = b.send(MsgType::kHello);
  ASSERT_GT(n, 0u);
  FrameDecoder d;
  InfoMsg info;
  for (size_t i = 0; i < n; ++i) {
    if (d.push(b.reply[i])) ASSERT_TRUE(parse_info(d.payload(), d.size(), info));
  }
  EXPECT_EQ(info.count, kN);
  EXPECT_EQ(info.ids[2], 3);
  EXPECT_EQ(info.calibrated, 1);
}

}  // namespace
}  // namespace racp
