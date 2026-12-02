// One BLE server shared by the frame stream and the keyboard/mouse (HID) service.
#pragma once

#include "config.h"

#if TRANSPORT_BLE || HID_OUTPUT
#include <BLE.h>

// Starts BLE on first use and returns the shared server.
BLEServer ble_server();
// Call once after every service has been created: starts the server and advertising.
void ble_start();
// Called (from the BLE task) when any central disconnects.
void ble_set_disconnect_hook(void (*hook)());
#endif
