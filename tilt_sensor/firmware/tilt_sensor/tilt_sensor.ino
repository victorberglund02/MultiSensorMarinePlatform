
#include <Adafruit_BNO08x.h>
#include <Wire.h>
#include <math.h>

const int I2C_SDA = 19;             
const int I2C_SCL = 20;
const uint32_t REPORT_US = 50000;    
Adafruit_BNO08x bno;
sh2_SensorValue_t value;

float qr = 1, qi = 0, qj = 0, qk = 0;
float ax = 0, ay = 0, az = 0;
uint32_t lastPrint = 0;

bool startSensor() {
  if (!bno.begin_I2C(0x4A, &Wire) && !bno.begin_I2C(0x4B, &Wire)) return false;
  bno.enableReport(SH2_ROTATION_VECTOR, REPORT_US);
  bno.enableReport(SH2_LINEAR_ACCELERATION, REPORT_US);
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Wire.begin(I2C_SDA, I2C_SCL);
  while (!startSensor()) {          
    Serial.println("# BNO085 not found, retrying");
    delay(2000);
  }
  Serial.println("# BNO085 OK");
}

void loop() {
  if (bno.wasReset()) startSensor(); 

  while (bno.getSensorEvent(&value)) {
    if (value.sensorId == SH2_ROTATION_VECTOR) {
      qr = value.un.rotationVector.real;
      qi = value.un.rotationVector.i;
      qj = value.un.rotationVector.j;
      qk = value.un.rotationVector.k;
    } else if (value.sensorId == SH2_LINEAR_ACCELERATION) {
      ax = value.un.linearAcceleration.x;
      ay = value.un.linearAcceleration.y;
      az = value.un.linearAcceleration.z;
    }
  }

  uint32_t now = micros();
  if (now - lastPrint >= REPORT_US) {
    lastPrint = now;
    uint32_t ms = millis();
    float yaw = atan2f(2 * (qr * qk + qi * qj), 1 - 2 * (qj * qj + qk * qk)) * 180.0f / PI;
    float heading = fmodf(360.0f - yaw, 360.0f);
    Serial.printf("Q,%lu,%.4f,%.4f,%.4f,%.4f,%.1f\n", ms, qr, qi, qj, qk, heading);
    Serial.printf("A,%lu,%.3f,%.3f,%.3f\n", ms, ax, ay, az);
  }
}
