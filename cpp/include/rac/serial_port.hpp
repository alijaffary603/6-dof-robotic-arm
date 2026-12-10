#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rac {

/// A raw serial port: 8N1, no flow control, no line processing. POSIX termios on macOS/Linux
/// (/dev/cu.usbserial-*), Win32 on Windows (COM6, or \\.\COM10 and up). Throws std::system_error if
/// the port can't be opened or configured.
class SerialPort {
 public:
  SerialPort(const std::string& path, int baud);
  ~SerialPort();
  SerialPort(const SerialPort&) = delete;
  SerialPort& operator=(const SerialPort&) = delete;
  SerialPort(SerialPort&& other) noexcept;
  SerialPort& operator=(SerialPort&& other) noexcept;

  /// Writes everything (waits up to timeout_ms for the OS buffer). Returns bytes written.
  std::size_t write(const std::uint8_t* data, std::size_t n, int timeout_ms = 100);
  /// Reads what's available, waiting up to timeout_ms for the first byte. Returns 0 on timeout.
  std::size_t read(std::uint8_t* buf, std::size_t cap, int timeout_ms);

  const std::string& path() const { return path_; }

 private:
  std::intptr_t fd_ = -1;  ///< POSIX file descriptor, or a Win32 HANDLE
  std::string path_;
};

}  // namespace rac
