/*
  st3215_bringup: first-contact tool for the Waveshare "Servo Driver with ESP32" + Feetech ST3215.

  READ-ONLY. It never writes to a servo, never enables torque, never moves anything.
  It scans the servo bus and, once per second, prints each servo's position, speed, load,
  voltage, temperature and current, plus how long each bus read took. Use it to check
  wiring, servo IDs and supply voltage, and that positions change when you turn a horn by hand.

  Pins and baud are taken from Waveshare's own firmware for this board (ServoDriverST.ino):
    servo bus on Serial1, 1,000,000 baud 8N1, RX = GPIO 18, TX = GPIO 19.

  Build:    arduino-cli compile --profile waveshare_servo_driver firmware/st3215_bringup
  Flash:    arduino-cli upload  --profile waveshare_servo_driver -p /dev/cu.usbserial-XXXX firmware/st3215_bringup
  Monitor:  arduino-cli monitor -p /dev/cu.usbserial-XXXX -c baudrate=115200

  Not yet run on hardware.
*/

#include <SCServo.h>

constexpr int kBusRxPin = 18;
constexpr int kBusTxPin = 19;
constexpr uint32_t kBusBaud = 1000000;
constexpr uint8_t kMaxScanId = 20;               // factory ID is 1: give each joint a unique ID (1..6)
constexpr float kDegPerStep = 360.0f / 4096.0f;  // 12-bit magnetic encoder
constexpr float kVoltsPerUnit = 0.1f;            // present-voltage register unit
constexpr float kMilliampsPerUnit = 6.5f;        // present-current unit, per Feetech memory table (verify)
constexpr unsigned long kRescanMs = 5000;
constexpr unsigned long kPrintMs = 1000;

SMS_STS bus;
uint8_t foundIds[kMaxScanId + 1];
uint8_t foundCount = 0;
unsigned long lastScan = 0;
unsigned long lastPrint = 0;

void scanBus() {
  foundCount = 0;
  for (uint8_t id = 0; id <= kMaxScanId; ++id) {
    if (bus.Ping(id) == id) {  // returns the responding ID, or -1 on timeout/error
      foundIds[foundCount++] = id;
    }
  }
  Serial.printf("scan: %u servo(s) on IDs 0..%u:", foundCount, kMaxScanId);
  for (uint8_t i = 0; i < foundCount; ++i) Serial.printf(" %u", foundIds[i]);
  Serial.println(foundCount ? "" : "  (none: check 6-12.6 V supply, cable, and that servos are ST series)");
}

void printServo(uint8_t id) {
  const unsigned long t0 = micros();
  const int ok = bus.FeedBack(id);  // one bus transaction reads the whole status block
  const unsigned long readUs = micros() - t0;
  if (ok < 0) {
    Serial.printf("  id %2u: no reply (error %u, %lu us)\n", id, bus.getLastError(), readUs);
    return;
  }
  const int pos = bus.ReadPos(-1);  // -1 = use the block FeedBack just read
  const int speed = bus.ReadSpeed(-1);
  const int load = bus.ReadLoad(-1);
  const int volt = bus.ReadVoltage(-1);
  const int temp = bus.ReadTemper(-1);
  const int current = bus.ReadCurrent(-1);
  const int moving = bus.ReadMove(-1);
  Serial.printf("  id %2u: pos %4d (%6.1f deg)  speed %5d  load %5d  %4.1f V  %2d C  %6.1f mA  moving %d  [read %lu us]\n",
                id, pos, pos * kDegPerStep, speed, load, volt * kVoltsPerUnit, temp, current * kMilliampsPerUnit,
                moving, readUs);
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(kBusBaud, SERIAL_8N1, kBusRxPin, kBusTxPin);
  bus.pSerial = &Serial1;
  delay(500);
  Serial.println("\nst3215_bringup (read-only: no servo will move)");
  scanBus();
  lastScan = lastPrint = millis();
}

void loop() {
  const unsigned long now = millis();
  if (now - lastScan >= kRescanMs) {
    scanBus();
    lastScan = now;
  }
  if (now - lastPrint >= kPrintMs) {
    for (uint8_t i = 0; i < foundCount; ++i) printServo(foundIds[i]);
    lastPrint = now;
  }
}
