// Host -> glove keyboard/mouse commands (see docs/protocol.md, "Commands to the glove").
// Plain C11 with no Arduino dependencies so the host test suite can compile it.
//
//   magic u16 0x4847 ('G','H' on the wire as 47 48), type u8, payload, crc16 (CCITT-FALSE)
//   type 1 KEY:     modifiers u8, reserved u8 (0), keys u8[6]   (HID keyboard report)
//   type 2 MOUSE:   buttons u8, dx i8, dy i8, wheel i8           (HID mouse report)
//   type 3 RELEASE: no payload                                   (release every key and button)
#ifndef GLOVE_HID_CMD_H
#define GLOVE_HID_CMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HID_CMD_MAGIC 0x4847u
#define HID_CMD_KEY 1u
#define HID_CMD_MOUSE 2u
#define HID_CMD_RELEASE 3u
#define HID_CMD_MAX_SIZE 13u

typedef struct {
    uint8_t type;
    uint8_t modifiers;  // KEY
    uint8_t keys[6];    // KEY
    uint8_t buttons;    // MOUSE: bit 0 left, 1 right, 2 middle
    int8_t dx, dy, wheel;  // MOUSE
} hid_cmd_t;

// Payload length for a type, or -1 if the type is unknown.
int hid_cmd_payload_len(uint8_t type);

// Encode into out (capacity cap). Returns bytes written, or 0 on error.
size_t hid_cmd_encode(const hid_cmd_t *cmd, uint8_t *out, size_t cap);

// Decode one whole command (e.g. one BLE write). Returns 1 if valid, 0 otherwise.
int hid_cmd_decode(const uint8_t *data, size_t len, hid_cmd_t *out);

// Byte-at-a-time parser for a serial stream; resynchronises on the magic after garbage.
typedef struct {
    uint8_t buf[HID_CMD_MAX_SIZE];
    size_t n;
} hid_cmd_parser_t;

void hid_cmd_parser_init(hid_cmd_parser_t *p);
// Returns 1 when ``byte`` completes a valid command (written to out), else 0.
int hid_cmd_parser_feed(hid_cmd_parser_t *p, uint8_t byte, hid_cmd_t *out);

#ifdef __cplusplus
}
#endif
#endif
