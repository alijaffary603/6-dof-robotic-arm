#include "rac/serial_port.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <system_error>
#include <utility>

#if defined(__APPLE__)
#include <IOKit/serial/ioss.h>  // IOSSIOSPEED: baud rates termios doesn't name (e.g. 460800, 921600)
#endif

namespace rac {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::system_error(errno, std::generic_category(), what); }

speed_t standard_speed(int baud) {
  switch (baud) {
    case 9600: return B9600;
    case 19200: return B19200;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    default: return 0;
  }
}

}  // namespace

SerialPort::SerialPort(const std::string& path, int baud) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd_ < 0) fail("open " + path);
  termios tio{};
  if (::tcgetattr(fd_, &tio) != 0) {
    const int e = errno;
    ::close(fd_);
    errno = e;
    fail("tcgetattr " + path);
  }
  ::cfmakeraw(&tio);
  tio.c_cflag |= CLOCAL | CREAD;
  tio.c_cflag &= ~static_cast<tcflag_t>(CRTSCTS | CSTOPB | PARENB);
  tio.c_cc[VMIN] = 0;
  tio.c_cc[VTIME] = 0;
  const speed_t speed = standard_speed(baud);
  if (speed != 0) {
    ::cfsetispeed(&tio, speed);
    ::cfsetospeed(&tio, speed);
  }
  if (::tcsetattr(fd_, TCSANOW, &tio) != 0) {
    const int e = errno;
    ::close(fd_);
    errno = e;
    fail("tcsetattr " + path);
  }
#if defined(__APPLE__)
  if (speed == 0) {
    speed_t custom = static_cast<speed_t>(baud);
    if (::ioctl(fd_, IOSSIOSPEED, &custom) != 0) {
      const int e = errno;
      ::close(fd_);
      errno = e;
      fail("set baud " + std::to_string(baud) + " on " + path);
    }
  }
#else
  if (speed == 0) {
    ::close(fd_);
    errno = EINVAL;
    fail("unsupported baud " + std::to_string(baud));
  }
#endif
  ::tcflush(fd_, TCIOFLUSH);
}

SerialPort::~SerialPort() {
  if (fd_ >= 0) ::close(fd_);
}

SerialPort::SerialPort(SerialPort&& other) noexcept : fd_(std::exchange(other.fd_, -1)), path_(std::move(other.path_)) {}

SerialPort& SerialPort::operator=(SerialPort&& other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) ::close(fd_);
    fd_ = std::exchange(other.fd_, -1);
    path_ = std::move(other.path_);
  }
  return *this;
}

std::size_t SerialPort::write(const std::uint8_t* data, std::size_t n, int timeout_ms) {
  std::size_t done = 0;
  while (done < n) {
    const ssize_t k = ::write(fd_, data + done, n - done);
    if (k > 0) {
      done += static_cast<std::size_t>(k);
      continue;
    }
    if (k < 0 && errno != EAGAIN && errno != EINTR) fail("write " + path_);
    pollfd p{fd_, POLLOUT, 0};
    if (::poll(&p, 1, timeout_ms) <= 0) break;  // output buffer stuck full: give up on this frame
  }
  return done;
}

std::size_t SerialPort::read(std::uint8_t* buf, std::size_t cap, int timeout_ms) {
  pollfd p{fd_, POLLIN, 0};
  const int ready = ::poll(&p, 1, timeout_ms);
  if (ready < 0 && errno != EINTR) fail("poll " + path_);
  if (ready <= 0) return 0;
  if (p.revents & (POLLERR | POLLNVAL)) fail("serial port error on " + path_);
  const ssize_t k = ::read(fd_, buf, cap);
  if (k < 0) {
    if (errno == EAGAIN || errno == EINTR) return 0;
    fail("read " + path_);
  }
  if (k == 0 && (p.revents & POLLHUP)) fail("serial port closed: " + path_);  // board unplugged
  return static_cast<std::size_t>(k);
}

}  // namespace rac
