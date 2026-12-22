
#include <Wire.h>

const int HALL_A = 10;
const int HALL_B = 11;
const int I2C_SDA = 6;
const int I2C_SCL = 7;
const uint32_t VANE_PERIOD_US = 50000;     
const uint32_t STATUS_PERIOD_US = 5000000; 
const uint8_t AS5600 = 0x36;

const uint16_t N = 2048;                  
volatile uint32_t edgeTime[N];
volatile uint8_t edgeInfo[N];              
volatile uint16_t head = 0, tail = 0;
volatile uint32_t lost = 0, edges = 0;

void IRAM_ATTR pushEdge(uint8_t sensor, uint8_t level) {
  uint16_t next = (head + 1) & (N - 1);
  if (next == tail) { lost++; return; }  
  edgeTime[head] = micros();
  edgeInfo[head] = (sensor << 1) | level;
  head = next;
  edges++;
}
void IRAM_ATTR isrA() { pushEdge(0, digitalRead(HALL_A)); }
void IRAM_ATTR isrB() { pushEdge(1, digitalRead(HALL_B)); }

int readReg(uint8_t reg, uint8_t len) {    
  Wire.beginTransmission(AS5600);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom(AS5600, len) != len) return -1;
  int v = Wire.read();
  if (len == 2) v = (v << 8) | Wire.read();
  return v;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Wire.begin(I2C_SDA, I2C_SCL);
  pinMode(HALL_A, INPUT_PULLUP);
  pinMode(HALL_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(HALL_A), isrA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(HALL_B), isrB, CHANGE);
  Serial.println("# propeller sensor started");
}

void loop() {
  while (tail != head) {
    uint32_t t = edgeTime[tail];
    uint8_t info = edgeInfo[tail];
    tail = (tail + 1) & (N - 1);
    Serial.printf("E,%lu,%c,%d\n", t, (info & 2) ? 'B' : 'A', info & 1);
  }

  static uint32_t lastVane = 0, lastStatus = 0;
  uint32_t now = micros();
  if (now - lastVane >= VANE_PERIOD_US) {
    lastVane = now;
    int raw = readReg(0x0C, 2);           
    int status = readReg(0x0B, 1);       
    int agc = readReg(0x1A, 1);            
    Serial.printf("V,%lu,%d,%d,%d\n", now, raw, status, agc);
  }
  if (now - lastStatus >= STATUS_PERIOD_US) {
    lastStatus = now;
    Serial.printf("S,%lu,lost=%lu,edges=%lu\n", now, lost, edges);
  }
}
