#include "hid.h"

#if HID_OUTPUT
#include <Arduino.h>
#include <BLE.h>
#include <hid/HIDTypes.h>
#include <string.h>

#include "ble_core.h"
#include "hid_cmd.h"

static const uint8_t REPORT_ID_KB = 1;
static const uint8_t REPORT_ID_MOUSE = 2;

// Keyboard (8 modifier bits, reserved byte, 6 keys) + mouse (3 buttons, x, y, wheel),
// as in Arduino-ESP32's BLE HID_Composite example.
static const uint8_t kReportMap[] = {
  USAGE_PAGE(1), 0x01, USAGE(1), 0x06, COLLECTION(1), 0x01, REPORT_ID(1), REPORT_ID_KB,
  USAGE_PAGE(1), 0x07, USAGE_MINIMUM(1), 0xE0, USAGE_MAXIMUM(1), 0xE7,
  LOGICAL_MINIMUM(1), 0x00, LOGICAL_MAXIMUM(1), 0x01, REPORT_SIZE(1), 0x01, REPORT_COUNT(1), 0x08,
  HIDINPUT(1), 0x02,
  REPORT_COUNT(1), 0x01, REPORT_SIZE(1), 0x08, HIDINPUT(1), 0x01,
  REPORT_COUNT(1), 0x06, REPORT_SIZE(1), 0x08, LOGICAL_MINIMUM(1), 0x00, LOGICAL_MAXIMUM(1), 0x65,
  USAGE_PAGE(1), 0x07, USAGE_MINIMUM(1), 0x00, USAGE_MAXIMUM(1), 0x65, HIDINPUT(1), 0x00,
  END_COLLECTION(0),
  USAGE_PAGE(1), 0x01, USAGE(1), 0x02, COLLECTION(1), 0x01, REPORT_ID(1), REPORT_ID_MOUSE,
  USAGE(1), 0x01, COLLECTION(1), 0x00,
  USAGE_PAGE(1), 0x09, USAGE_MINIMUM(1), 0x01, USAGE_MAXIMUM(1), 0x03,
  LOGICAL_MINIMUM(1), 0x00, LOGICAL_MAXIMUM(1), 0x01, REPORT_SIZE(1), 0x01, REPORT_COUNT(1), 0x03,
  HIDINPUT(1), 0x02,
  REPORT_SIZE(1), 0x05, REPORT_COUNT(1), 0x01, HIDINPUT(1), 0x01,
  USAGE_PAGE(1), 0x01, USAGE(1), 0x30, USAGE(1), 0x31, USAGE(1), 0x38,
  LOGICAL_MINIMUM(1), 0x81, LOGICAL_MAXIMUM(1), 0x7F, REPORT_SIZE(1), 0x08, REPORT_COUNT(1), 0x03,
  HIDINPUT(1), 0x06,
  END_COLLECTION(0), END_COLLECTION(0),
};

static BLECharacteristic input_kb;
static BLECharacteristic input_mouse;
static hid_cmd_parser_t parser;
static volatile uint32_t last_cmd_ms = 0;
static volatile bool held = false;

static void send_kb(uint8_t modifiers, const uint8_t keys[6]) {
  uint8_t r[8] = {modifiers, 0, 0, 0, 0, 0, 0, 0};
  memcpy(r + 2, keys, 6);
  input_kb.setValue(r, sizeof r);
  input_kb.notify();
}

static void send_mouse(uint8_t buttons, int8_t x, int8_t y, int8_t wheel) {
  uint8_t r[4] = {buttons, (uint8_t)x, (uint8_t)y, (uint8_t)wheel};
  input_mouse.setValue(r, sizeof r);
  input_mouse.notify();
}

static void release_all() {
  static const uint8_t none[6] = {0, 0, 0, 0, 0, 0};
  send_kb(0, none);
  send_mouse(0, 0, 0, 0);
  held = false;
}

static void apply(const hid_cmd_t &c) {
  last_cmd_ms = millis();
  if (c.type == HID_CMD_KEY) {
    send_kb(c.modifiers, c.keys);
    bool any = c.modifiers != 0;
    for (int i = 0; i < 6; i++) any |= c.keys[i] != 0;
    held = any;
  } else if (c.type == HID_CMD_MOUSE) {
    send_mouse(c.buttons, c.dx, c.dy, c.wheel);
    held = held || c.buttons != 0;
  } else {
    release_all();
  }
}

void hid_begin() {
  hid_cmd_parser_init(&parser);
  BLEServer server = ble_server();
  if (!server) return;
  BLEHIDDevice hid(server);
  hid.manufacturer("Air-Keyboard-Glove");
  hid.pnp(0x02, 0xE502, 0xA111, 0x0100);
  hid.hidInfo(0x00, 0x01);
  hid.reportMap(kReportMap, sizeof(kReportMap));
  hid.setBatteryLevel(100);
  input_kb = hid.inputReport(REPORT_ID_KB);
  input_mouse = hid.inputReport(REPORT_ID_MOUSE);
  ble_set_disconnect_hook(release_all);  // never leave a key stuck down
}

void hid_handle_bytes(const uint8_t *data, size_t len, bool whole) {
  hid_cmd_t c;
  if (whole) {
    if (hid_cmd_decode(data, len, &c)) apply(c);
    return;
  }
  for (size_t i = 0; i < len; i++) {
    if (hid_cmd_parser_feed(&parser, data[i], &c)) apply(c);
  }
}

void hid_poll() {
  if (held && millis() - last_cmd_ms > HID_WATCHDOG_MS) release_all();
}
#endif
