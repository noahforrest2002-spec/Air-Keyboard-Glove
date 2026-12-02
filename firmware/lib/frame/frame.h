// Protocol v2 frame encoder shared by the glove firmware.
// Plain C11 with no Arduino dependencies so the host test suite can compile it.
// Byte layout: see docs/protocol.md.
#ifndef GLOVE_FRAME_H
#define GLOVE_FRAME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FRAME_MAGIC 0x4D47u
#define FRAME_VERSION 2u
#define FRAME_FLAG_QUAT 0x02u
#define FRAME_FLAG_BEND 0x04u
#define FRAME_FLAG_FINGER_IMU 0x08u
#define FRAME_HEADER_SIZE 13u
#define FRAME_N_BEND 5u

typedef struct {
    uint8_t hand_id;
    uint16_t seq;
    uint32_t mcu_ts_us;
    uint8_t n_samples;
    uint8_t n_channels;
    const uint16_t *emg;          // n_samples * n_channels, row-major, 12-bit counts
    const float *quat;            // 4 values (w, x, y, z) or NULL
    const uint16_t *bend;         // 5 values or NULL
    uint8_t n_fingers;
    const int16_t *finger_imu;    // n_fingers * 6 values or NULL
} frame_t;

uint16_t frame_crc16(const uint8_t *data, size_t len);

// Size in bytes that frame_encode will write for this frame.
size_t frame_size(const frame_t *f);

// Encode into out (capacity cap). Returns bytes written, or 0 if it does not fit.
size_t frame_encode(const frame_t *f, uint8_t *out, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
