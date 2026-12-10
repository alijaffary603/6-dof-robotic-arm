#include "rac/serial_port.hpp"

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <system_error>
#include <utility>

namespace rac {

namespace {
[[noreturn]] void fail_win(const std::string& what) {
  throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), what);
}
HANDLE h(std::intptr_t fd) { return reinterpret_cast<HANDLE>(fd); }
}  // namespace

SerialPort::SerialPort(const std::string& path, int baud) : path_(path) {
  // COM1..COM9 open as-is; COM10 and up need the \\.\ prefix, which also works for the low ones.
  const std::string device = path.rfind("\\\\.\\", 0) == 0 ? path : "\\\\.\\" + path;
  HANDLE port = ::CreateFileA(device.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
  if (port == INVALID_HANDLE_VALUE) fail_win("open " + path);
  fd_ = reinterpret_cast<std::intptr_t>(port);
  DCB dcb{};
  dcb.DCBlength = sizeof(dcb);
  if (!::GetCommState(port, &dcb)) fail_win("GetCommState " + path);
  dcb.BaudRate = static_cast<DWORD>(baud);
  dcb.ByteSize = 8;
  dcb.Parity = NOPARITY;
  dcb.StopBits = ONESTOPBIT;
  dcb.fBinary = TRUE;
  dcb.fOutxCtsFlow = dcb.fOutxDsrFlow = FALSE;
  dcb.fOutX = dcb.fInX = FALSE;
  dcb.fDtrControl = DTR_CONTROL_ENABLE;
  dcb.fRtsControl = RTS_CONTROL_ENABLE;
  if (!::SetCommState(port, &dcb)) fail_win("SetCommState " + path);
  ::PurgeComm(port, PURGE_RXCLEAR | PURGE_TXCLEAR);
}

SerialPort::~SerialPort() {
  if (fd_ != -1) ::CloseHandle(h(fd_));
}

SerialPort::SerialPort(SerialPort&& other) noexcept : fd_(std::exchange(other.fd_, -1)), path_(std::move(other.path_)) {}

SerialPort& SerialPort::operator=(SerialPort&& other) noexcept {
  if (this != &other) {
    if (fd_ != -1) ::CloseHandle(h(fd_));
    fd_ = std::exchange(other.fd_, -1);
    path_ = std::move(other.path_);
  }
  return *this;
}

std::size_t SerialPort::write(const std::uint8_t* data, std::size_t n, int timeout_ms) {
  COMMTIMEOUTS t{};
  t.WriteTotalTimeoutConstant = static_cast<DWORD>(timeout_ms);
  ::SetCommTimeouts(h(fd_), &t);
  DWORD written = 0;
  if (!::WriteFile(h(fd_), data, static_cast<DWORD>(n), &written, nullptr)) fail_win("write " + path_);
  return written;
}

std::size_t SerialPort::read(std::uint8_t* buf, std::size_t cap, int timeout_ms) {
  // Return what is waiting; if nothing is, wait up to timeout_ms for the first byte.
  COMMTIMEOUTS t{};
  if (timeout_ms <= 0) {
    t.ReadIntervalTimeout = MAXDWORD;  // return immediately with whatever is there
  } else {
    t.ReadIntervalTimeout = MAXDWORD;
    t.ReadTotalTimeoutMultiplier = MAXDWORD;
    t.ReadTotalTimeoutConstant = static_cast<DWORD>(timeout_ms);
  }
  ::SetCommTimeouts(h(fd_), &t);
  DWORD got = 0;
  if (!::ReadFile(h(fd_), buf, static_cast<DWORD>(cap), &got, nullptr)) fail_win("read " + path_);
  return got;
}

}  // namespace rac

#else  // POSIX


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
  const int fd = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) fail("open " + path);
  fd_ = fd;
  termios tio{};
  if (::tcgetattr(fd, &tio) != 0) {
    const int e = errno;
    ::close(fd);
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
  if (::tcsetattr(fd, TCSANOW, &tio) != 0) {
    const int e = errno;
    ::close(fd);
    errno = e;
    fail("tcsetattr " + path);
  }
#if defined(__APPLE__)
  if (speed == 0) {
    speed_t custom = static_cast<speed_t>(baud);
    if (::ioctl(fd, IOSSIOSPEED, &custom) != 0) {
      const int e = errno;
      ::close(fd);
      errno = e;
      fail("set baud " + std::to_string(baud) + " on " + path);
    }
  }
#else
  if (speed == 0) {
    ::close(fd);
    errno = EINVAL;
    fail("unsupported baud " + std::to_string(baud));
  }
#endif
  ::tcflush(fd, TCIOFLUSH);
}

SerialPort::~SerialPort() {
  if (fd_ >= 0) ::close(static_cast<int>(fd_));
}

SerialPort::SerialPort(SerialPort&& other) noexcept : fd_(std::exchange(other.fd_, -1)), path_(std::move(other.path_)) {}

SerialPort& SerialPort::operator=(SerialPort&& other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) ::close(static_cast<int>(fd_));
    fd_ = std::exchange(other.fd_, -1);
    path_ = std::move(other.path_);
  }
  return *this;
}

std::size_t SerialPort::write(const std::uint8_t* data, std::size_t n, int timeout_ms) {
  std::size_t done = 0;
  while (done < n) {
    const ssize_t k = ::write(static_cast<int>(fd_), data + done, n - done);
    if (k > 0) {
      done += static_cast<std::size_t>(k);
      continue;
    }
    if (k < 0 && errno != EAGAIN && errno != EINTR) fail("write " + path_);
    pollfd p{static_cast<int>(fd_), POLLOUT, 0};
    if (::poll(&p, 1, timeout_ms) <= 0) break;  // output buffer stuck full: give up on this frame
  }
  return done;
}

std::size_t SerialPort::read(std::uint8_t* buf, std::size_t cap, int timeout_ms) {
  pollfd p{static_cast<int>(fd_), POLLIN, 0};
  const int ready = ::poll(&p, 1, timeout_ms);
  if (ready < 0 && errno != EINTR) fail("poll " + path_);
  if (ready <= 0) return 0;
  if (p.revents & (POLLERR | POLLNVAL)) fail("serial port error on " + path_);
  const ssize_t k = ::read(static_cast<int>(fd_), buf, cap);
  if (k < 0) {
    if (errno == EAGAIN || errno == EINTR) return 0;
    fail("read " + path_);
  }
  if (k == 0 && (p.revents & POLLHUP)) fail("serial port closed: " + path_);  // board unplugged
  return static_cast<std::size_t>(k);
}

}  // namespace rac

#endif  // _WIN32
