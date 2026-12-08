// End to end without hardware: the laptop's BoardLink talks to a FakeBoard (the firmware's own
// BoardLogic + simulated servos) through a virtual serial port.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <thread>

#include "rac/board_link.hpp"
#include "rac/fake_board.hpp"

namespace rac {
namespace {

racp::BoardConfig config() {
  racp::BoardConfig c;
  c.count = 6;
  for (uint8_t i = 0; i < 6; ++i) {
    c.ids[i] = static_cast<uint8_t>(i + 1);
    c.min_raw[i] = 500;
    c.max_raw[i] = 3500;
    c.speed_raw[i] = 2000;
  }
  c.calibrated = true;
  c.config_hash = 0x1234;
  c.watchdog_ms = 200;
  return c;
}

// Polls until `done` or the timeout. Returns whether it finished.
bool poll_until(BoardLink& link, const std::function<bool()>& done, double seconds = 2.0) {
  const double end = BoardLink::now() + seconds;
  while (BoardLink::now() < end) {
    link.poll(5);
    if (done()) return true;
  }
  return false;
}

TEST(BoardLink, HelloGetsInfoAndTelemetryStreams) {
  FakeBoard board(config());
  BoardLink link(board.port(), 115200);
  link.hello();
  ASSERT_TRUE(poll_until(link, [&] { return link.info().has_value() && link.stats().telemetry > 5; }));
  EXPECT_EQ(link.info()->count, 6);
  EXPECT_EQ(link.info()->config_hash, 0x1234);
  EXPECT_EQ(link.telemetry()->msg.state, racp::BoardState::kDisabled);
  EXPECT_EQ(link.stats().crc_errors + link.stats().cobs_errors, 0u);
}

TEST(BoardLink, EnableMoveAndTheServosGetThere) {
  FakeBoard board(config());
  BoardLink link(board.port(), 115200);
  ASSERT_TRUE(poll_until(link, [&] { return link.telemetry().has_value(); }));
  link.enable();
  ASSERT_TRUE(poll_until(link, [&] { return link.telemetry()->msg.state == racp::BoardState::kFollowing; }));
  const std::vector<uint16_t> goal = {2100, 2000, 1900, 2048, 2500, 1500};
  std::uint16_t seq = 0;
  ASSERT_TRUE(poll_until(link, [&] {
    seq = link.send_positions(goal);  // 50 Hz-ish stream, like the control loop
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const auto& t = link.telemetry()->msg;
    for (int i = 0; i < 6; ++i) {
      if (std::abs(int(t.servo[i].position) - int(goal[static_cast<std::size_t>(i)])) > 2) return false;
    }
    return true;
  }));
  EXPECT_EQ(board.state(), racp::BoardState::kFollowing);
  EXPECT_LE(static_cast<std::uint16_t>(seq - link.telemetry()->msg.last_seq), 3);  // board is keeping up
}

TEST(BoardLink, WatchdogTripsWhenTheLaptopStopsSending) {
  FakeBoard board(config());
  BoardLink link(board.port(), 115200);
  ASSERT_TRUE(poll_until(link, [&] { return link.telemetry().has_value(); }));
  link.enable();
  ASSERT_TRUE(poll_until(link, [&] { return link.telemetry()->msg.state == racp::BoardState::kHolding; }, 1.0));
  EXPECT_TRUE(link.telemetry()->msg.board_faults & racp::board_fault::kWatchdog);
}

TEST(BoardLink, NackComesBackForCommandsTheBoardRefuses) {
  FakeBoard board(config());
  BoardLink link(board.port(), 115200);
  ASSERT_TRUE(poll_until(link, [&] { return link.telemetry().has_value(); }));
  const std::uint16_t seq = link.send_positions({2048, 2048, 2048, 2048, 2048, 2048});  // still disabled
  ASSERT_TRUE(poll_until(link, [&] { return link.last_nack().has_value(); }));
  EXPECT_EQ(link.last_nack()->seq, seq);
  EXPECT_EQ(link.last_nack()->reason, racp::NackReason::kNotAllowed);
}

TEST(BoardLink, ASilentBoardStopsUpdatingTelemetry) {
  FakeBoard board(config());
  BoardLink link(board.port(), 115200);
  ASSERT_TRUE(poll_until(link, [&] { return link.telemetry().has_value(); }));
  board.set_silent(true);
  link.poll(50);
  const double last = link.telemetry()->received_at;
  link.poll(100);
  EXPECT_EQ(link.telemetry()->received_at, last);  // the laptop's FaultMonitor turns this into "stale"
}

}  // namespace
}  // namespace rac
