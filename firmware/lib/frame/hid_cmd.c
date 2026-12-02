#include "hid_cmd.h"

#include <string.h>

#include "frame.h"  // frame_crc16

int hid_cmd_payload_len(uint8_t type) {
    switch (type) {
        case HID_CMD_KEY: return 8;
        case HID_CMD_MOUSE: return 4;
        case HID_CMD_RELEASE: return 0;
        default: return -1;
    }
}

size_t hid_cmd_encode(const hid_cmd_t *cmd, uint8_t *out, size_t cap) {
    int plen = hid_cmd_payload_len(cmd->type);
    if (plen < 0) return 0;
    size_t total = 3 + (size_t)plen + 2;
    if (total > cap) return 0;
    out[0] = (uint8_t)(HID_CMD_MAGIC & 0xFF);
    out[1] = (uint8_t)(HID_CMD_MAGIC >> 8);
    out[2] = cmd->type;
    uint8_t *p = out + 3;
    if (cmd->type == HID_CMD_KEY) {
        *p++ = cmd->modifiers;
        *p++ = 0;
        memcpy(p, cmd->keys, 6);
        p += 6;
    } else if (cmd->type == HID_CMD_MOUSE) {
        *p++ = cmd->buttons;
        *p++ = (uint8_t)cmd->dx;
        *p++ = (uint8_t)cmd->dy;
        *p++ = (uint8_t)cmd->wheel;
    }
    uint16_t crc = frame_crc16(out, (size_t)(p - out));
    *p++ = (uint8_t)crc;
    *p++ = (uint8_t)(crc >> 8);
    return (size_t)(p - out);
}

int hid_cmd_decode(const uint8_t *d, size_t len, hid_cmd_t *out) {
    if (len < 5 || d[0] != (HID_CMD_MAGIC & 0xFF) || d[1] != (HID_CMD_MAGIC >> 8)) return 0;
    int plen = hid_cmd_payload_len(d[2]);
    if (plen < 0 || len != 3 + (size_t)plen + 2) return 0;
    uint16_t crc = (uint16_t)(d[len - 2] | (d[len - 1] << 8));
    if (frame_crc16(d, len - 2) != crc) return 0;
    memset(out, 0, sizeof *out);
    out->type = d[2];
    if (out->type == HID_CMD_KEY) {
        out->modifiers = d[3];
        memcpy(out->keys, d + 5, 6);
    } else if (out->type == HID_CMD_MOUSE) {
        out->buttons = d[3];
        out->dx = (int8_t)d[4];
        out->dy = (int8_t)d[5];
        out->wheel = (int8_t)d[6];
    }
    return 1;
}

void hid_cmd_parser_init(hid_cmd_parser_t *p) { p->n = 0; }

int hid_cmd_parser_feed(hid_cmd_parser_t *p, uint8_t byte, hid_cmd_t *out) {
    if (p->n == 0 && byte != (HID_CMD_MAGIC & 0xFF)) return 0;
    if (p->n == 1 && byte != (HID_CMD_MAGIC >> 8)) {
        p->n = (byte == (HID_CMD_MAGIC & 0xFF)) ? 1 : 0;
        return 0;
    }
    p->buf[p->n++] = byte;
    if (p->n == 3 && hid_cmd_payload_len(byte) < 0) {  // unknown type: start over
        p->n = 0;
        return 0;
    }
    if (p->n >= 3) {
        size_t want = 3 + (size_t)hid_cmd_payload_len(p->buf[2]) + 2;
        if (p->n == want) {
            int ok = hid_cmd_decode(p->buf, want, out);
            p->n = 0;
            return ok;
        }
    }
    return 0;
}
