#include <Arduino.h>
#include <SCServo.h>

constexpr uint8_t kFactoryId = 1;
constexpr int kCenter = 2048;
constexpr uint16_t kSpeed = 128;  // 11.25 degrees/second
constexpr int kMinVoltageDecivolts = 105;

SMS_STS servo;
String command;
unsigned long lastReport = 0;

struct ScanResult {
  int count = 0;
  int id = -1;
  int garbled = 0;
};

ScanResult scanBus() {
  ScanResult result;
  for (int id = 0; id <= 253; ++id) {
    if (servo.Ping(id) == id) {
      ++result.count;
      result.id = id;
    } else if (servo.getLastError() != ERR_NO_REPLY) {
      ++result.garbled;
    }
  }
  Serial.printf("SCAN: count=%d id=%d garbled=%d\n",
                result.count, result.id, result.garbled);
  return result;
}

void report(uint8_t id) {
  if (servo.FeedBack(id) < 0) {
    Serial.printf("ID %u: no reply\n", id);
    return;
  }
  Serial.printf("ID %u: pos=%d voltage=%.1fV temp=%dC current=%d status=%d\n",
                id, servo.ReadPos(-1), servo.ReadVoltage(-1) / 10.0,
                servo.ReadTemper(-1), servo.ReadCurrent(-1), servo.getState());
}

void setId(uint8_t target) {
  Serial.println("Scanning the full bus before ID change...");
  const ScanResult found = scanBus();
  if (found.count != 1 || found.garbled != 0) {
    Serial.println("ABORT: connect exactly one cleanly answering servo");
    return;
  }
  if (found.id == target) {
    Serial.printf("ID %u is already set; no EEPROM write\n", target);
    report(target);
    return;
  }
  if (found.id != kFactoryId) {
    Serial.printf("ABORT: expected factory ID 1, found ID %d\n", found.id);
    return;
  }

  servo.unLockEprom(kFactoryId);
  servo.writeByte(kFactoryId, SMS_STS_ID, target);
  servo.LockEprom(target);
  delay(50);
  const bool newAnswers = servo.Ping(target) == target;
  const bool oldSilent = servo.Ping(kFactoryId) != kFactoryId;
  const int stored = servo.readByte(target, SMS_STS_ID);
  if (newAnswers && oldSilent && stored == target) {
    Serial.printf("ID CHANGE COMPLETE: 1 -> %u; label this servo ID %u\n", target, target);
    report(target);
  } else {
    Serial.printf("ID CHANGE FAILED: new=%d oldSilent=%d stored=%d\n",
                  newAnswers, oldSilent, stored);
  }
}

void centerServo(uint8_t id) {
  Serial.println("Scanning the full bus before centering...");
  const ScanResult found = scanBus();
  if (found.count != 1 || found.id != id || found.garbled != 0) {
    Serial.printf("ABORT: expected only ID %u\n", id);
    return;
  }
  if (servo.FeedBack(id) < 0) {
    Serial.printf("ABORT: ID %u feedback failed\n", id);
    return;
  }
  const int start = servo.ReadPos(-1);
  const int voltage = servo.ReadVoltage(-1);
  const int temperature = servo.ReadTemper(-1);
  const int status = servo.getState();
  const int mode = servo.readByte(id, SMS_STS_MODE);
  const int torque = servo.readByte(id, SMS_STS_TORQUE_ENABLE);
  if (start < 0 || start > 4095 || voltage < kMinVoltageDecivolts ||
      temperature >= 65 || status != 0 || mode != 0 || torque < 0 || torque > 1) {
    Serial.printf("ABORT: pos=%d voltage=%d/10V temp=%dC status=%d mode=%d torque=%d\n",
                  start, voltage, temperature, status, mode, torque);
    return;
  }

  // Engage torque at the measured position so enabling cannot cause a jump.
  servo.WritePosEx(id, start, kSpeed, 10);
  if (torque == 0) servo.EnableTorque(id, 1);
  delay(250);
  Serial.printf("CENTER: ID %u, %d -> 2048 ticks at %u ticks/s\n", id, start, kSpeed);
  servo.WritePosEx(id, kCenter, kSpeed, 10);

  const unsigned long deadline = millis() + 25000;
  while (millis() < deadline) {
    delay(200);
    if (servo.FeedBack(id) < 0) {
      servo.EnableTorque(id, 0);
      Serial.printf("ABORT: lost feedback from ID %u; torque-off requested\n", id);
      return;
    }
    const int pos = servo.ReadPos(-1);
    const int volts = servo.ReadVoltage(-1);
    const int state = servo.getState();
    if (volts < kMinVoltageDecivolts || state != 0) {
      servo.WritePosEx(id, pos, kSpeed, 10);
      Serial.printf("ABORT: pos=%d voltage=%.1fV status=%d\n", pos, volts / 10.0, state);
      return;
    }
    if (abs(pos - kCenter) <= 4) {
      Serial.printf("CENTER COMPLETE: ID %u pos=%d voltage=%.1fV\n",
                    id, pos, volts / 10.0);
      return;
    }
  }
  Serial.printf("TIMEOUT: ID %u did not reach 2048\n", id);
  if (servo.FeedBack(id) >= 0) {
    servo.WritePosEx(id, servo.ReadPos(-1), kSpeed, 10);
  } else {
    servo.EnableTorque(id, 0);
  }
  report(id);
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(1000000, SERIAL_8N1, 18, 19);
  servo.pSerial = &Serial1;
  delay(500);
  Serial.println("Servo setup: no automatic movement; commands SCAN, SET 2..6, CENTER 1..6");
}

void loop() {
  while (Serial.available()) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      command.trim();
      if (command == "SCAN") scanBus();
      else if (command.length() == 5 && command.startsWith("SET ") &&
               command[4] >= '2' && command[4] <= '6') setId(command[4] - '0');
      else if (command.length() == 8 && command.startsWith("CENTER ") &&
               command[7] >= '1' && command[7] <= '6') centerServo(command[7] - '0');
      else if (command.length()) Serial.println("Unknown command");
      command = "";
    } else if (command.length() < 32) {
      command += c;
    }
  }
  if (millis() - lastReport >= 1000) {
    int id = -1;
    for (int candidate = 1; candidate <= 6; ++candidate) {
      if (servo.Ping(candidate) == candidate) {
        id = candidate;
        break;
      }
    }
    if (id >= 0) report(static_cast<uint8_t>(id));
    else Serial.println("No servo on IDs 1..6");
    lastReport = millis();
  }
}
