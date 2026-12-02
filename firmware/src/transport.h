// Sends encoded frames over USB CDC (phase 1, through the isolator) or BLE notifications.
#pragma once

#include <stddef.h>
#include <stdint.h>

void transport_begin();
// True if someone is listening (always true for USB).
bool transport_ready();
void transport_send(const uint8_t *data, size_t len);
// Reads anything the host sent (keyboard/mouse commands on USB builds).
void transport_poll();
