// The glove as a Bluetooth keyboard + mouse, driven by commands from the host.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "config.h"

#if HID_OUTPUT
void hid_begin();
// Bytes from the host: ``whole`` = one complete command (a BLE write), else a serial stream.
void hid_handle_bytes(const uint8_t *data, size_t len, bool whole);
// Call from loop(): releases everything if commands stop while anything is held.
void hid_poll();
#else
inline void hid_begin() {}
inline void hid_handle_bytes(const uint8_t *, size_t, bool) {}
inline void hid_poll() {}
#endif
