#include "ble_core.h"

#if TRANSPORT_BLE || HID_OUTPUT
#include <Arduino.h>

static BLEServer server;
static bool started = false;
static void (*disconnect_hook)() = nullptr;

void ble_set_disconnect_hook(void (*hook)()) { disconnect_hook = hook; }

BLEServer ble_server() {
  if (server) return server;
  if (!BLE.begin(BLE_NAME)) {
    Serial.println("BLE init failed");
    return server;
  }
  BLE.setMTU(247);  // one sensor frame per notification (see docs/protocol.md)
#if HID_OUTPUT
  BLESecurity sec = BLE.getSecurity();  // keyboards must bond ("Just Works")
  sec.setIOCapability(BLEIOCapability::NoInputNoOutput);
  sec.setAuthenticationMode(true, false, true);
#endif
  server = BLE.createServer();
  server.onDisconnect([](BLEServer, const BLEConnInfo &, uint8_t) {
    if (disconnect_hook) disconnect_hook();
    BLE.startAdvertising();
  });
  return server;
}

void ble_start() {
  if (started || !server) return;
  started = true;
  server.start();
  BLEAdvertising adv = BLE.getAdvertising();
#if HID_OUTPUT
  // Name + HID service + appearance; the 128-bit frame service is left out to stay within
  // the 31-byte advertisement (the host finds gloves by name).
  adv.addServiceUUID(BLEUUID((uint16_t)0x1812));
  adv.setAppearance(BLE_APPEARANCE_HID_KEYBOARD);
#else
  adv.addServiceUUID(BLEUUID(BLE_SERVICE_UUID));
#endif
  adv.setScanResponse(true);
  adv.start();
  Serial.printf("advertising as %s\n", BLE_NAME);
}
#endif
