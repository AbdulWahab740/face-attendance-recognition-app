/*
 * SmartAttend AI - ESP32 Hardware Feedback Firmware
 *
 * Wiring (use 220-330 ohm current-limiting resistors for both LEDs):
 *   GPIO 25 -> 220 ohm resistor -> Green LED (+) -> GND
 *   GPIO 26 -> 220 ohm resistor -> Red LED (+)   -> GND
 *   GPIO 27 -> Active Buzzer (+)                 -> GND
 *
 * Serial protocol (115200 baud, newline-terminated):
 *   "OK\n"   -> Green LED ON + short double-chirp success buzzer pattern
 *   "FAIL\n" -> Red LED ON   + longer failure buzzer pattern
 */

const int GREEN_LED_PIN = 25;
const int RED_LED_PIN = 26;
const int BUZZER_PIN = 27;

String inputBuffer = "";

void setup() {
  pinMode(GREEN_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  // Safe startup state: all outputs OFF
  digitalWrite(GREEN_LED_PIN, LOW);
  digitalWrite(RED_LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  Serial.begin(115200);
}

void signalSuccess() {
  digitalWrite(RED_LED_PIN, LOW);
  digitalWrite(GREEN_LED_PIN, HIGH);

  // Short double-chirp success pattern
  for (int i = 0; i < 2; i++) {
    digitalWrite(BUZZER_PIN, HIGH);
    delay(100);
    digitalWrite(BUZZER_PIN, LOW);
    delay(80);
  }

  delay(1500);
  digitalWrite(GREEN_LED_PIN, LOW);
}

void signalFailure() {
  digitalWrite(GREEN_LED_PIN, LOW);
  digitalWrite(RED_LED_PIN, HIGH);

  // Distinct single long failure tone
  digitalWrite(BUZZER_PIN, HIGH);
  delay(450);
  digitalWrite(BUZZER_PIN, LOW);

  delay(1500);
  digitalWrite(RED_LED_PIN, LOW);
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      inputBuffer.trim();
      if (inputBuffer == "OK") {
        signalSuccess();
      } else if (inputBuffer == "FAIL") {
        signalFailure();
      }
      inputBuffer = "";
    } else if (inputBuffer.length() < 32) {
      inputBuffer += c;
    }
  }
}
