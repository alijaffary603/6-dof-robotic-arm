/*
  arm_controller.ino: servo controller for the robot_assistant arm.

  Hardware: Arduino Uno/Nano (or ESP32) + PCA9685 16-channel servo board over I2C.
  Library:  "Adafruit PWM Servo Driver Library" (install from the Arduino Library Manager).

  NOT YET TESTED ON HARDWARE. Before powering the arm:
    1. Check SERVO_MIN_US / SERVO_MAX_US against your servos' datasheet.
    2. Make MIN_DEG / MAX_DEG / HOME_DEG match config/robot.yaml (servo degrees:
       servo = center + direction * joint_degrees).
    3. Power the servos from a separate 5-6 V supply rated for several amps,
       NOT from the Arduino's 5V pin. Connect the grounds together.
    4. Hold the arm near its home pose at power-up: hobby servos jump straight to
       their first commanded angle.

  Protocol (115200 baud, one command per line). Must match robot_assistant/hardware/protocol.py:
    J a1 a2 a3 a4 a5 a6 [G g]   target servo angles in degrees
    S                            stop: freeze where you are
  After every J the board replies:  P a1 a2 a3 a4 a5 a6 g   (current ramped angles)

  Safety that lives here, independent of the laptop:
    - every target is clamped to MIN_DEG..MAX_DEG
    - servos ramp toward targets at no more than MAX_SPEED_DPS
    - malformed lines are ignored entirely (never "half-applied")
    - watchdog: no command for WATCHDOG_MS -> freeze in place. It holds instead of
      going limp, because a limp arm would drop whatever it's holding.
*/

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

const uint8_t NUM_JOINTS = 6;
const uint8_t NUM_SERVOS = NUM_JOINTS + 1;  // + gripper
const uint8_t CHANNEL[NUM_SERVOS] = {0, 1, 2, 3, 4, 5, 6};

// Servo-degree limits (from config/robot.yaml). Gripper: open=40, closed=110.
const float MIN_DEG[NUM_SERVOS] = {0, 0, 0, 0, 0, 0, 40};
const float MAX_DEG[NUM_SERVOS] = {180, 180, 180, 180, 180, 180, 110};
// Home pose in servo degrees: arm.home [0, 10, 80, 0, 0, 0] with the centers in the config, gripper open.
const float HOME_DEG[NUM_SERVOS] = {90, 100, 125, 90, 90, 90, 40};

const float MAX_SPEED_DPS = 90.0;       // keep in sync with arm.max_joint_speed
const unsigned long WATCHDOG_MS = 500;  // freeze if the laptop goes quiet this long
const unsigned long UPDATE_MS = 10;     // 100 Hz servo updates
const int SERVO_MIN_US = 500;           // pulse width at 0 degrees   (check datasheet!)
const int SERVO_MAX_US = 2500;          // pulse width at 180 degrees (check datasheet!)

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();
float current[NUM_SERVOS];
float target[NUM_SERVOS];
unsigned long lastCommandMs = 0;
unsigned long lastUpdateMs = 0;
bool watchdogTripped = false;

char line[96];
uint8_t lineLen = 0;
bool lineOverflow = false;

float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

void writeServo(uint8_t i, float deg) {
  float us = SERVO_MIN_US + (SERVO_MAX_US - SERVO_MIN_US) * (deg / 180.0);
  pwm.writeMicroseconds(CHANNEL[i], (uint16_t)us);
}

void freeze() {
  for (uint8_t i = 0; i < NUM_SERVOS; i++) target[i] = current[i];
}

void sendFeedback() {
  Serial.print('P');
  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    Serial.print(' ');
    Serial.print(current[i], 1);
  }
  Serial.println();
}

// Parses the next space-separated number. Returns false if missing or not a number.
bool nextNumber(float *out) {
  char *tok = strtok(NULL, " ");
  if (!tok) return false;
  char *end;
  double v = strtod(tok, &end);
  if (end == tok) return false;
  *out = (float)v;
  return true;
}

void handleLine(char *s) {
  char *cmd = strtok(s, " ");
  if (!cmd) return;
  if (strcmp(cmd, "S") == 0) {
    freeze();
    return;
  }
  if (strcmp(cmd, "J") != 0) return;

  float vals[NUM_JOINTS];
  for (uint8_t i = 0; i < NUM_JOINTS; i++) {
    if (!nextNumber(&vals[i])) return;  // malformed: ignore the whole line
  }
  float gripper = target[NUM_JOINTS];
  char *tok = strtok(NULL, " ");
  if (tok) {
    if (strcmp(tok, "G") != 0 || !nextNumber(&gripper)) return;
  }

  for (uint8_t i = 0; i < NUM_JOINTS; i++) target[i] = clampf(vals[i], MIN_DEG[i], MAX_DEG[i]);
  target[NUM_JOINTS] = clampf(gripper, MIN_DEG[NUM_JOINTS], MAX_DEG[NUM_JOINTS]);
  lastCommandMs = millis();
  watchdogTripped = false;
  sendFeedback();
}

void setup() {
  Serial.begin(115200);
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);  // standard analog servos
  delay(10);
  for (uint8_t i = 0; i < NUM_SERVOS; i++) {
    current[i] = target[i] = HOME_DEG[i];
    writeServo(i, current[i]);
  }
  lastUpdateMs = millis();
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0 && !lineOverflow) {
        line[lineLen] = '\0';
        handleLine(line);
      }
      lineLen = 0;
      lineOverflow = false;
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
    } else {
      lineOverflow = true;  // too long: drop this whole line
    }
  }

  unsigned long now = millis();
  if (!watchdogTripped && now - lastCommandMs > WATCHDOG_MS) {
    freeze();
    watchdogTripped = true;
  }

  if (now - lastUpdateMs >= UPDATE_MS) {
    float dt = (now - lastUpdateMs) / 1000.0;
    lastUpdateMs = now;
    float maxStep = MAX_SPEED_DPS * dt;
    for (uint8_t i = 0; i < NUM_SERVOS; i++) {
      current[i] += clampf(target[i] - current[i], -maxStep, maxStep);
      writeServo(i, current[i]);
    }
  }
}
