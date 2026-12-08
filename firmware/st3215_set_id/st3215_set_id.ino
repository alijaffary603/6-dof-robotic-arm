/*
  st3215_set_id: give each ST3215 servo its own bus ID.

  Every ST3215 ships as ID 1, so on a shared bus they would all answer at once.
  CONNECT EXACTLY ONE SERVO to the board while using this tool. It refuses to write if it finds
  no servo, more than one, or garbled replies (two servos with the same ID answer on top of each
  other, which garbles both replies).

  It only writes the ID register (EEPROM). It never enables torque and never moves a servo.
  The write sequence (unlock EEPROM at the old ID, write the ID, lock at the new ID) is the one in
  Feetech's own FTServo example SMS_STS/ProgramEprom. This tool adds checks before and after.

  ID plan, base to gripper:  yaw 1, shoulder 2, elbow 3, wrist_pitch 4, wrist_roll 5, gripper 6.
  Put a label with the ID on each servo as soon as it's set.

  Build:    arduino-cli compile --profile waveshare_servo_driver firmware/st3215_set_id
  Flash:    arduino-cli upload  --profile waveshare_servo_driver -p /dev/cu.usbserial-XXXX firmware/st3215_set_id
  Monitor:  arduino-cli monitor -p /dev/cu.usbserial-XXXX -c baudrate=115200
  Then type:
    scan     list every servo on the bus (checks IDs 0..253, takes about 3 s)
    set 3    change the one connected servo's ID to 3

  Pins and baud as in st3215_bringup (from Waveshare's ServoDriverST.ino).
  Not yet run on hardware.
*/

#include <SCServo.h>

#include <cstdlib>
#include <cstring>

constexpr int kBusRxPin = 18;
constexpr int kBusTxPin = 19;
constexpr uint32_t kBusBaud = 1000000;
constexpr int kMaxId = 253;  // 254 (0xFE) is the broadcast address

SMS_STS bus;
char line[32];
size_t lineLen = 0;

struct ScanResult {
  int count = 0;    // servos that answered cleanly
  int id = -1;      // the last one found
  int garbled = 0;  // IDs that answered with a corrupt reply
};

ScanResult scanBus(bool verbose) {
  ScanResult r;
  for (int id = 0; id <= kMaxId; ++id) {
    if (bus.Ping(id) == id) {
      ++r.count;
      r.id = id;
      if (verbose) Serial.printf("  servo at ID %d\n", id);
    } else if (bus.getLastError() != ERR_NO_REPLY) {
      ++r.garbled;
      if (verbose) Serial.printf("  garbled reply at ID %d (error %u): more than one servo with this ID?\n", id,
                                 bus.getLastError());
    }
  }
  return r;
}

void setId(long newId) {
  if (newId < 0 || newId > kMaxId) {
    Serial.printf("ID must be 0..%d\n", kMaxId);
    return;
  }
  Serial.println("checking that exactly one servo is connected...");
  const ScanResult r = scanBus(false);
  if (r.garbled > 0) {
    Serial.println("REFUSED: garbled replies. Two servos probably share an ID. Connect only one servo.");
    return;
  }
  if (r.count == 0) {
    Serial.println("REFUSED: no servo found. Check the supply (6-12.6 V) and the servo cable.");
    return;
  }
  if (r.count > 1) {
    Serial.printf("REFUSED: %d servos found. Unplug all but the one you want to change.\n", r.count);
    return;
  }
  const int oldId = r.id;
  if (oldId == newId) {
    Serial.printf("This servo already has ID %d. Nothing to do.\n", oldId);
    return;
  }

  bus.unLockEprom(oldId);
  bus.writeByte(oldId, SMS_STS_ID, static_cast<uint8_t>(newId));
  bus.LockEprom(static_cast<uint8_t>(newId));
  delay(50);

  const bool newAnswers = bus.Ping(newId) == newId;
  const bool oldSilent = bus.Ping(oldId) != oldId;
  const int stored = bus.readByte(newId, SMS_STS_ID);
  if (newAnswers && oldSilent && stored == newId) {
    Serial.printf("OK: ID %d -> %ld. Label this servo \"%ld\".\n", oldId, newId, newId);
    Serial.println("To confirm it was saved: power-cycle the servo, then run 'scan'.");
  } else {
    Serial.printf("FAILED: new ID answers: %s, old ID silent: %s, ID register reads %d.\n", newAnswers ? "yes" : "no",
                  oldSilent ? "yes" : "no", stored);
    Serial.println("Run 'scan' to see where the servo is now.");
  }
}

void printHelp() {
  Serial.println("commands:  scan  |  set <id>");
  Serial.println("ID plan:   yaw 1, shoulder 2, elbow 3, wrist_pitch 4, wrist_roll 5, gripper 6");
}

void handle(char* cmd) {
  while (*cmd == ' ') ++cmd;
  if (std::strcmp(cmd, "scan") == 0) {
    const ScanResult r = scanBus(true);
    Serial.printf("%d servo(s) found%s\n", r.count, r.garbled ? ", plus garbled replies (duplicate IDs?)" : "");
  } else if (std::strncmp(cmd, "set ", 4) == 0) {
    char* end = nullptr;
    const long id = std::strtol(cmd + 4, &end, 10);
    while (end && *end == ' ') ++end;
    if (end == cmd + 4 || (end && *end != '\0')) {
      Serial.println("usage: set <id>   e.g. set 3");
    } else {
      setId(id);
    }
  } else if (*cmd != '\0') {
    printHelp();
  }
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(kBusBaud, SERIAL_8N1, kBusRxPin, kBusTxPin);
  bus.pSerial = &Serial1;
  delay(500);
  Serial.println("\nst3215_set_id (connect ONE servo; nothing will move)");
  printHelp();
  Serial.print("> ");
}

void loop() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\r' || c == '\n') {
      if (lineLen == 0) continue;
      line[lineLen] = '\0';
      lineLen = 0;
      Serial.println();
      handle(line);
      Serial.print("> ");
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
      Serial.print(c);  // echo, since serial monitors don't
    }
  }
}
