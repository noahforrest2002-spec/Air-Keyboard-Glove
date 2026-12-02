#include "frame.h"

#include <string.h>

uint16_t frame_crc16(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;  // CRC-16/CCITT-FALSE
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

size_t frame_size(const frame_t *f) {
    size_t n = FRAME_HEADER_SIZE + (size_t)f->n_samples * f->n_channels * 2;
    if (f->quat) n += 16;
    if (f->bend) n += FRAME_N_BEND * 2;
    if (f->finger_imu) n += 1 + (size_t)f->n_fingers * 12;
    return n + 2;
}

static uint8_t *put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    return p + 2;
}

static uint8_t *put_u32(uint8_t *p, uint32_t v) {
    p = put_u16(p, (uint16_t)v);
    return put_u16(p, (uint16_t)(v >> 16));
}

size_t frame_encode(const frame_t *f, uint8_t *out, size_t cap) {
    size_t total = frame_size(f);
    if (total > cap) return 0;

    uint8_t flags = 0;
    if (f->quat) flags |= FRAME_FLAG_QUAT;
    if (f->bend) flags |= FRAME_FLAG_BEND;
    if (f->finger_imu) flags |= FRAME_FLAG_FINGER_IMU;

    uint8_t *p = put_u16(out, FRAME_MAGIC);
    *p++ = FRAME_VERSION;
    *p++ = flags;
    *p++ = f->hand_id;
    p = put_u16(p, f->seq);
    p = put_u32(p, f->mcu_ts_us);
    *p++ = f->n_samples;
    *p++ = f->n_channels;

    size_t n = (size_t)f->n_samples * f->n_channels;
    for (size_t i = 0; i < n; i++) p = put_u16(p, f->emg[i]);
    if (f->quat) {
        for (int i = 0; i < 4; i++) {
            uint32_t bits;
            memcpy(&bits, &f->quat[i], 4);
            p = put_u32(p, bits);
        }
    }
    if (f->bend) {
        for (unsigned i = 0; i < FRAME_N_BEND; i++) p = put_u16(p, f->bend[i]);
    }
    if (f->finger_imu) {
        *p++ = f->n_fingers;
        for (size_t i = 0; i < (size_t)f->n_fingers * 6; i++) p = put_u16(p, (uint16_t)f->finger_imu[i]);
    }
    p = put_u16(p, frame_crc16(out, (size_t)(p - out)));
    return (size_t)(p - out);
}
