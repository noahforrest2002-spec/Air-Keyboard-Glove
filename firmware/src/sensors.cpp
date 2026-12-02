#include "sensors.h"

#include <Arduino.h>
#include <Wire.h>

#if HAS_HAND_IMU
#include <Adafruit_BNO08x.h>
static Adafruit_BNO08x bno(-1);
static sh2_SensorValue_t bno_value;
#endif

static SlowSample latest = {};
static portMUX_TYPE latest_mux = portMUX_INITIALIZER_UNLOCKED;

// ----- small register helpers ----------------------------------------------
static bool write_reg8(uint8_t addr, uint8_t reg, uint8_t value) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

static bool read_regs(uint8_t addr, uint8_t reg, uint8_t *buf, size_t n) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(addr, (uint8_t)n) != n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

// ----- ADS1115: single-shot reads of the string-reel pots ------------------
#if HAS_BEND
static bool ads_ok[2] = {false, false};

static bool ads_read(uint8_t addr, uint8_t channel, uint16_t *out) {
  // OS=1 start, MUX=1xx single-ended AINx, PGA=001 (+-4.096 V), MODE=1 single-shot,
  // DR=111 (860 SPS), comparator off (11)
  uint16_t cfg = 0x8000 | ((0x4 | channel) << 12) | (0x1 << 9) | 0x0100 | (0x7 << 5) | 0x3;
  Wire.beginTransmission(addr);
  Wire.write(0x01);
  Wire.write(cfg >> 8);
  Wire.write(cfg & 0xFF);
  if (Wire.endTransmission() != 0) return false;
  delayMicroseconds(1300);  // one conversion at 860 SPS is ~1.16 ms
  uint8_t b[2];
  if (!read_regs(addr, 0x00, b, 2)) return false;
  int16_t v = (int16_t)((b[0] << 8) | b[1]);
  *out = v < 0 ? 0 : (uint16_t)v;
  return true;
}

static bool bend_begin() {
  uint16_t dummy;
  ads_ok[0] = ads_read(ADS1115_ADDR_A, 0, &dummy);
  ads_ok[1] = ads_read(ADS1115_ADDR_B, 0, &dummy);
  return ads_ok[0] || ads_ok[1];
}

static bool bend_read(uint16_t out[5]) {
  bool ok = true;
  for (uint8_t i = 0; i < 4; i++) ok &= ads_ok[0] && ads_read(ADS1115_ADDR_A, i, &out[i]);
  ok &= ads_ok[1] && ads_read(ADS1115_ADDR_B, 0, &out[4]);
  return ok;
}
#endif

// ----- TCA9548A + LSM6DS3 finger IMUs ---------------------------------------
#if HAS_FINGER_IMU
static bool finger_ok[N_FINGER_IMUS] = {};

static bool mux_select(uint8_t channel) {
  Wire.beginTransmission(TCA9548A_ADDR);
  Wire.write((uint8_t)(1 << channel));
  return Wire.endTransmission() == 0;
}

static bool lsm_begin() {
  uint8_t who = 0;
  if (!read_regs(LSM6DS3_ADDR, 0x0F, &who, 1)) return false;
  if (who != 0x69 && who != 0x6A) return false;  // LSM6DS3 / LSM6DS3TR-C
  return write_reg8(LSM6DS3_ADDR, 0x12, 0x44)      // CTRL3_C: block data update, auto-increment
         && write_reg8(LSM6DS3_ADDR, 0x10, 0x48)   // CTRL1_XL: 104 Hz, +-4 g
         && write_reg8(LSM6DS3_ADDR, 0x11, 0x4C);  // CTRL2_G: 104 Hz, 2000 dps
}

static bool fingers_begin() {
  bool any = false;
  for (uint8_t i = 0; i < N_FINGER_IMUS; i++) {
    finger_ok[i] = mux_select(i) && lsm_begin();
    any |= finger_ok[i];
  }
  return any;
}

static bool fingers_read(int16_t out[N_FINGER_IMUS * 6]) {
  bool ok = true;
  for (uint8_t i = 0; i < N_FINGER_IMUS; i++) {
    uint8_t b[12];
    if (!finger_ok[i] || !mux_select(i) || !read_regs(LSM6DS3_ADDR, 0x22, b, 12)) {  // OUTX_L_G..OUTZ_H_XL
      ok = false;
      continue;
    }
    int16_t g[3], a[3];
    for (int k = 0; k < 3; k++) {
      g[k] = (int16_t)(b[2 * k] | (b[2 * k + 1] << 8));
      a[k] = (int16_t)(b[6 + 2 * k] | (b[6 + 2 * k + 1] << 8));
    }
    int16_t *o = &out[i * 6];
    o[0] = a[0]; o[1] = a[1]; o[2] = a[2];  // the frame order is accel then gyro
    o[3] = g[0]; o[4] = g[1]; o[5] = g[2];
  }
  return ok;
}
#endif

// ----- BNO085 hand orientation ----------------------------------------------
#if HAS_HAND_IMU
static bool hand_begin() {
  if (!bno.begin_I2C(BNO085_ADDR, &Wire)) return false;
  return bno.enableReport(SH2_GAME_ROTATION_VECTOR, 1000000 / SLOW_SENSOR_HZ);
}

static bool hand_read(float q[4]) {
  if (bno.wasReset()) bno.enableReport(SH2_GAME_ROTATION_VECTOR, 1000000 / SLOW_SENSOR_HZ);
  bool got = false;
  while (bno.getSensorEvent(&bno_value)) {  // drain to the newest report
    if (bno_value.sensorId == SH2_GAME_ROTATION_VECTOR) {
      q[0] = bno_value.un.gameRotationVector.real;
      q[1] = bno_value.un.gameRotationVector.i;
      q[2] = bno_value.un.gameRotationVector.j;
      q[3] = bno_value.un.gameRotationVector.k;
      got = true;
    }
  }
  return got;
}
#endif

// ----- task -----------------------------------------------------------------
static void sensor_task(void *) {
  TickType_t last = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / SLOW_SENSOR_HZ);
  SlowSample s = {};
  for (;;) {
#if HAS_HAND_IMU
    s.has_quat = hand_read(s.quat) || s.has_quat;
#endif
#if HAS_BEND
    s.has_bend = bend_read(s.bend);
#endif
#if HAS_FINGER_IMU
    s.n_fingers = N_FINGER_IMUS;
    s.has_finger = fingers_read(s.finger);
#endif
    portENTER_CRITICAL(&latest_mux);
    s.version = latest.version + 1;
    latest = s;
    portEXIT_CRITICAL(&latest_mux);
    vTaskDelayUntil(&last, period);
  }
}

bool sensors_begin() {
#if HAS_HAND_IMU || HAS_BEND || HAS_FINGER_IMU
  Wire.begin(I2C_SDA, I2C_SCL, I2C_HZ);
  bool any = false;
#if HAS_HAND_IMU
  any |= hand_begin();
#endif
#if HAS_BEND
  any |= bend_begin();
#endif
#if HAS_FINGER_IMU
  any |= fingers_begin();
#endif
  // Core 0; EMG sampling and the radio stack keep their own priorities.
  xTaskCreatePinnedToCore(sensor_task, "slow_sensors", 4096, nullptr, 2, nullptr, 0);
  return any;
#else
  return false;
#endif
}

void sensors_latest(SlowSample *out) {
  portENTER_CRITICAL(&latest_mux);
  *out = latest;
  portEXIT_CRITICAL(&latest_mux);
}
