// Slow sensors (100 Hz), read on their own FreeRTOS task so I2C never stalls EMG sampling.
#pragma once

#include <stdint.h>

#include "config.h"

struct SlowSample {
  uint32_t version;  // increments on every update
  bool has_quat;
  float quat[4];  // w, x, y, z
  bool has_bend;
  uint16_t bend[5];  // thumb..pinky, raw ADS1115 counts
  bool has_finger;
  uint8_t n_fingers;
  int16_t finger[N_FINGER_IMUS * 6];  // ax, ay, az, gx, gy, gz per finger
};

// Starts the I2C bus and the sensor task. Returns false if no enabled sensor answered.
bool sensors_begin();

// Copies the latest values (thread-safe).
void sensors_latest(SlowSample *out);
