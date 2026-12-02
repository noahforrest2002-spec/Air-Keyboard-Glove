// Glove firmware: sample N_CH BisCute EMG channels on ADC1 at 2 kHz and stream
// protocol v2 frames. Optional slow sensors (BNO085, string-reel pots, finger IMUs)
// are read at 100 Hz on another core and attached to frames: orientation + pots on
// even frames, finger IMUs on odd frames, so every frame fits one BLE notification.
//
// SAFETY: only connect USB through the ADuM3160 isolator while electrodes are on skin.

#include <Arduino.h>

#include "config.h"
#include "ble_core.h"
#include "frame.h"
#include "hid.h"
#include "sensors.h"
#include "transport.h"

static_assert(N_CH >= 1 && N_CH <= 8, "EMG uses ADC1 pins GPIO1-8 only");

static uint8_t emg_pins[N_CH];

static volatile bool adc_ready = false;
static void ARDUINO_ISR_ATTR on_adc_done() { adc_ready = true; }

static uint16_t emg[SAMPLES_PER_FRAME * N_CH];
static uint8_t n_buffered = 0;
static uint32_t batch_start_us = 0;
static uint16_t seq = 0;
static uint8_t out[256];
static SlowSample slow;
static uint32_t sent_version[2] = {0, 0};  // [0] orientation + pots, [1] fingers

void setup() {
  transport_begin();
  hid_begin();
#if TRANSPORT_BLE || HID_OUTPUT
  ble_start();  // after every BLE service exists
#endif
  sensors_begin();
  for (int i = 0; i < N_CH; i++) emg_pins[i] = (uint8_t)(EMG_FIRST_PIN + i);
  analogContinuousSetWidth(12);
  analogContinuousSetAtten(ADC_11db);  // ~0-3.1 V input range
  // One conversion per pin per callback; the ADC's total rate covers every pin.
  analogContinuous(emg_pins, N_CH, 1, SAMPLE_RATE_HZ * N_CH, &on_adc_done);
  analogContinuousStart();
}

void loop() {
  transport_poll();
  hid_poll();
  if (!adc_ready) return;
  adc_ready = false;

  adc_continuous_result_t *result = nullptr;
  if (!analogContinuousRead(&result, 0)) return;

  if (n_buffered == 0) batch_start_us = micros();
  for (int ch = 0; ch < N_CH; ch++) {
    emg[n_buffered * N_CH + ch] = (uint16_t)result[ch].avg_read_raw;
  }
  if (++n_buffered < SAMPLES_PER_FRAME) return;
  n_buffered = 0;

  frame_t f = {};
  f.hand_id = HAND_ID;
  f.seq = seq;
  f.mcu_ts_us = batch_start_us;
  f.n_samples = SAMPLES_PER_FRAME;
  f.n_channels = N_CH;
  f.emg = emg;

  sensors_latest(&slow);
  int slot = seq & 1;
  if (slow.version != sent_version[slot]) {
    if (slot == 0) {
      if (slow.has_quat) f.quat = slow.quat;
      if (slow.has_bend) f.bend = slow.bend;
    } else if (slow.has_finger) {
      f.finger_imu = slow.finger;
      f.n_fingers = slow.n_fingers;
    }
    sent_version[slot] = slow.version;
  }
  seq++;

  size_t n = frame_encode(&f, out, sizeof out);
  if (n && transport_ready()) transport_send(out, n);
}
