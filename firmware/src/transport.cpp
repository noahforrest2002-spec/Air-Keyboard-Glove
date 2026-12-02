#include "transport.h"

#include <Arduino.h>

#include "config.h"

#if TRANSPORT_BLE
#include <BLE.h>

static BLECharacteristic frame_chr;

void transport_begin() {
  Serial.begin(115200);  // debug messages only; frames go over BLE
  if (!BLE.begin(BLE_NAME)) {
    Serial.println("BLE init failed");
    return;
  }
  BLE.setMTU(247);  // one frame per notification (see docs/protocol.md)
  BLEServer server = BLE.createServer();
  server.onDisconnect([](BLEServer, const BLEConnInfo &, uint8_t) { BLE.startAdvertising(); });
  BLEService svc = server.createService(BLEUUID(BLE_SERVICE_UUID));
  frame_chr = svc.createCharacteristic(BLEUUID(BLE_FRAME_CHAR_UUID), BLEProperty::Notify, BLEPermission::ReadOpen);
  server.start();
  BLEAdvertising adv = BLE.getAdvertising();
  adv.addServiceUUID(BLEUUID(BLE_SERVICE_UUID));
  adv.start();
  Serial.printf("advertising as %s\n", BLE_NAME);
}

bool transport_ready() { return frame_chr && frame_chr.getSubscribedCount() > 0; }

void transport_send(const uint8_t *data, size_t len) { frame_chr.notify(data, len); }

#else

void transport_begin() { Serial.begin(921600); }

bool transport_ready() { return true; }

void transport_send(const uint8_t *data, size_t len) { Serial.write(data, len); }

#endif
