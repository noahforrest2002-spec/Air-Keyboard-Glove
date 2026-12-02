// Stage-1 glove firmware: sample N_CH BisCute EMG channels on ADC1 and stream
// protocol v2 frames over native USB CDC. No IMU, bend sensors or BLE yet.
//
// SAFETY: only connect USB through the ADuM3160 isolator while electrodes are on skin.

#include <Arduino.h>

#include "frame.h"

#ifndef N_CH
#define N_CH 4
#endif
#ifndef HAND_ID
#define HAND_ID 1
#endif
#ifndef SAMPLE_RATE_HZ
#define SAMPLE_RATE_HZ 2000
#endif
#define SAMPLES_PER_FRAME 10

static_assert(N_CH >= 1 && N_CH <= 8, "EMG uses ADC1 pins GPIO1-8 only");

// ADC1 on the ESP32-S3 is GPIO1-10. ADC2 is avoided because it conflicts with the radio.
static uint8_t emg_pins[N_CH];

static volatile bool adc_ready = false;
static void ARDUINO_ISR_ATTR on_adc_done() { adc_ready = true; }

static uint16_t emg[SAMPLES_PER_FRAME * N_CH];
static uint8_t n_buffered = 0;
static uint32_t batch_start_us = 0;
static uint16_t seq = 0;
static uint8_t out[FRAME_HEADER_SIZE + SAMPLES_PER_FRAME * 8 * 2 + 2];

void setup() {
    Serial.begin(921600);
    for (int i = 0; i < N_CH; i++) emg_pins[i] = (uint8_t)(1 + i);  // GPIO1..N_CH
    analogContinuousSetWidth(12);
    analogContinuousSetAtten(ADC_11db);  // ~0-3.1 V input range
    // One conversion per pin per callback; the ADC's total rate covers every pin.
    analogContinuous(emg_pins, N_CH, 1, SAMPLE_RATE_HZ * N_CH, &on_adc_done);
    analogContinuousStart();
}

void loop() {
    if (!adc_ready) return;
    adc_ready = false;

    adc_continuous_result_t *result = nullptr;
    if (!analogContinuousRead(&result, 0)) return;

    if (n_buffered == 0) batch_start_us = micros();
    for (int ch = 0; ch < N_CH; ch++) {
        emg[n_buffered * N_CH + ch] = (uint16_t)result[ch].avg_read_raw;
    }
    if (++n_buffered < SAMPLES_PER_FRAME) return;

    frame_t f = {};
    f.hand_id = HAND_ID;
    f.seq = seq++;
    f.mcu_ts_us = batch_start_us;
    f.n_samples = SAMPLES_PER_FRAME;
    f.n_channels = N_CH;
    f.emg = emg;
    size_t n = frame_encode(&f, out, sizeof out);
    if (n) Serial.write(out, n);
    n_buffered = 0;
}
