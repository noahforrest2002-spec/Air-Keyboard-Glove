// Pins, I2C addresses and BLE identifiers. Check the I2C pins against your board
// before wiring: GPIO17/18 are free on the Waveshare ESP32-S3 DevKitC layout.
#pragma once

#include <stdint.h>

#ifndef N_CH
#define N_CH 4  // EMG channels: 4 in phase 1, 8 from phase 1b
#endif
#ifndef HAND_ID
#define HAND_ID 1  // 0 = left, 1 = right
#endif
#ifndef SAMPLE_RATE_HZ
#define SAMPLE_RATE_HZ 2000
#endif
#define SAMPLES_PER_FRAME 10

// Optional sensors, switched on per build in platformio.ini
#ifndef HAS_HAND_IMU
#define HAS_HAND_IMU 0  // phase 2: BNO085
#endif
#ifndef HAS_BEND
#define HAS_BEND 0  // phase 3: 5 string-reel pots on two ADS1115s
#endif
#ifndef HAS_FINGER_IMU
#define HAS_FINGER_IMU 0  // phase 4: 4 x LSM6DS3 behind a TCA9548A
#endif
#ifndef TRANSPORT_BLE
#define TRANSPORT_BLE 0  // 0 = USB (through the isolator), 1 = Bluetooth LE
#endif
#ifndef HID_OUTPUT
#define HID_OUTPUT 0  // 1 = also act as a Bluetooth keyboard + mouse, driven by host commands
#endif
#define HID_WATCHDOG_MS 1000  // release everything if no command arrives for this long while held

// EMG on ADC1 only (GPIO1-10); ADC2 conflicts with the radio.
static const uint8_t EMG_FIRST_PIN = 1;  // GPIO1..GPIO(N_CH)

// I2C for the slow sensors
static const int I2C_SDA = 17;
static const int I2C_SCL = 18;
static const uint32_t I2C_HZ = 400000;

static const uint8_t BNO085_ADDR = 0x4A;
static const uint8_t ADS1115_ADDR_A = 0x48;  // AIN0-3 = thumb, index, middle, ring
static const uint8_t ADS1115_ADDR_B = 0x49;  // AIN0 = pinky (ADDR pin to VDD)
static const uint8_t TCA9548A_ADDR = 0x70;
static const uint8_t LSM6DS3_ADDR = 0x6A;  // same address on every mux channel
static const uint8_t N_FINGER_IMUS = 4;    // index..pinky on mux channels 0-3

static const uint32_t SLOW_SENSOR_HZ = 100;

// Must match glove/transport/ble.py
#define BLE_SERVICE_UUID "6e400001-a1e5-4c2e-9d3f-0a1c0de9f00d"
#define BLE_FRAME_CHAR_UUID "6e400002-a1e5-4c2e-9d3f-0a1c0de9f00d"
#define BLE_HID_CMD_CHAR_UUID "6e400003-a1e5-4c2e-9d3f-0a1c0de9f00d"
#if HAND_ID == 0
#define BLE_NAME "AirGlove-L"
#else
#define BLE_NAME "AirGlove-R"
#endif
