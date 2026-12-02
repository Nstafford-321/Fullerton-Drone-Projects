// trainer_ppm - laptop -> Arduino UNO -> PPM into the radio's trainer jack.
// Author: Nicholas Stafford, built with Claude Code
//
// The laptop sends one line per update over USB serial (115200 baud):
//     <roll>,<pitch>,<throttle>,<yaw>\n      microseconds, 1000-2000 (AETR order)
// e.g. "1500,1500,1000,1500". The Arduino turns that into an 8-channel PPM
// signal on pin 9 (22.5 ms frames), which the TX12 reads on its trainer jack
// (EdgeTX trainer mode "Master/Jack") and sends to the drone over ELRS.
//
// Safety: if no line arrives for 250 ms (laptop crashed, cable pulled, script
// stopped) it outputs sticks centered and throttle LOW. Your arm switch and
// trainer switch stay on the radio - flip the trainer switch off to take over.
//
// Wiring (see "HOW TO CONNECT EVERYTHING.md"): pin 9 -> 1 kOhm -> jack TIP, with 2 kOhm from
// TIP to GND (drops 5 V to ~3.3 V); Arduino GND -> jack SLEEVE. MONO 3.5 mm plug.

const uint8_t  PPM_PIN    = 9;
const uint8_t  CHANNELS   = 8;
const uint16_t FRAME_US   = 22500;
const uint16_t PULSE_US   = 300;
const bool     PPM_HIGH   = true;    // if the radio's trainer screen shows nothing, try false
const uint32_t TIMEOUT_MS = 250;

volatile uint16_t ppm[CHANNELS];
uint32_t lastLine = 0;
char buf[48];
uint8_t len = 0;

void setSafe() {
  uint16_t safe[CHANNELS] = {1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000};
  noInterrupts();
  for (uint8_t i = 0; i < CHANNELS; i++) ppm[i] = safe[i];
  interrupts();
}

void setup() {
  setSafe();
  pinMode(PPM_PIN, OUTPUT);
  digitalWrite(PPM_PIN, !PPM_HIGH);
  Serial.begin(115200);
  noInterrupts();
  TCCR1A = 0;
  TCCR1B = 0;
  OCR1A = 100;
  TCCR1B |= (1 << WGM12);   // CTC mode
  TCCR1B |= (1 << CS11);    // prescaler 8: 0.5 us per tick at 16 MHz
  TIMSK1 |= (1 << OCIE1A);
  interrupts();
  Serial.println("trainer_ppm ready");
}

// PPM: a 300 us pulse before each channel; channel value = pulse-to-pulse time.
ISR(TIMER1_COMPA_vect) {
  static bool pulse = true;
  static uint8_t ch = 0;
  static uint16_t used = 0;
  TCNT1 = 0;
  if (pulse) {
    digitalWrite(PPM_PIN, PPM_HIGH);
    OCR1A = PULSE_US * 2;
    pulse = false;
  } else {
    digitalWrite(PPM_PIN, !PPM_HIGH);
    pulse = true;
    if (ch >= CHANNELS) {
      ch = 0;
      used += PULSE_US;
      OCR1A = (FRAME_US - used) * 2;
      used = 0;
    } else {
      OCR1A = (ppm[ch] - PULSE_US) * 2;
      used += ppm[ch];
      ch++;
    }
  }
}

void handleLine() {
  long v[4];
  uint8_t n = 0;
  char *p = buf;
  while (n < 4) {
    char *end;
    v[n] = strtol(p, &end, 10);
    if (end == p) return;               // malformed line: ignore it
    n++;
    if (*end != ',') break;
    p = end + 1;
  }
  if (n != 4) return;
  noInterrupts();
  for (uint8_t i = 0; i < 4; i++) ppm[i] = (uint16_t)constrain(v[i], 1000, 2000);
  interrupts();
  lastLine = millis();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len) {
        buf[len] = 0;
        handleLine();
        len = 0;
      }
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }
  if (millis() - lastLine > TIMEOUT_MS) setSafe();
}
