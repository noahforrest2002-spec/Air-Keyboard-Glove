#include "transport.h"

#include <Arduino.h>

#include "config.h"
#include "hid.h"

#if TRANSPORT_BLE
#include "ble_core.h"

static BLECharacteristic frame_chr;

void transport_begin() {
  Serial.begin(115200);  // debug messages only; frames go over BLE
  BLEServer server = ble_server();
  if (!server) return;
  BLEService svc = server.createService(BLEUUID(BLE_SERVICE_UUID));
  frame_chr = svc.createCharacteristic(BLEUUID(BLE_FRAME_CHAR_UUID), BLEProperty::Notify, BLEPermission::ReadOpen);
#if HID_OUTPUT
  // keyboard/mouse commands from the host (see docs/protocol.md)
  BLECharacteristic cmd = svc.createCharacteristic(
      BLEUUID(BLE_HID_CMD_CHAR_UUID), BLEProperty::Write | BLEProperty::WriteNR, BLEPermission::WriteOpen);
  cmd.onWrite([](BLECharacteristic &chr, const BLEConnInfo &) {
    size_t len = 0;
    const uint8_t *data = chr.getValue(&len);
    hid_handle_bytes(data, len, true);
  });
#endif
}

bool transport_ready() { return frame_chr && frame_chr.getSubscribedCount() > 0; }

void transport_send(const uint8_t *data, size_t len) { frame_chr.notify(data, len); }

void transport_poll() {}

#else

void transport_begin() { Serial.begin(921600); }

bool transport_ready() { return true; }

void transport_send(const uint8_t *data, size_t len) { Serial.write(data, len); }

void transport_poll() {
#if HID_OUTPUT
  // keyboard/mouse commands arrive on the same USB serial port
  uint8_t buf[64];
  while (Serial.available() > 0) {
    size_t n = Serial.read(buf, sizeof buf);
    hid_handle_bytes(buf, n, false);
  }
#endif
}

#endif
