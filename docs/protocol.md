# Glove wire protocol (v2)

The ESP32-S3 sends one frame per batch of EMG samples. The format is the same over USB serial (phase 1) and BLE notifications (phase 2+). Implementations:
- Python: `glove/protocol/packet.py` (`encode`, `decode`, `FrameReader`)
- C, used by the firmware: `firmware/lib/frame/frame.c`

`tests/test_firmware_frame.py` checks that the two produce identical bytes.

All multi-byte fields are little-endian.

| Offset | Field | Type | Notes |
|---|---|---|---|
| 0 | magic | u16 | `0x4D47` (bytes `47 4D`) |
| 2 | version | u8 | `2` |
| 3 | flags | u8 | which optional blocks follow, see below |
| 4 | hand_id | u8 | 0 = left, 1 = right |
| 5 | seq | u16 | +1 per frame, wraps at 65536; gaps = dropped frames |
| 7 | mcu_ts_us | u32 | MCU `micros()` at the first EMG sample |
| 11 | n_samples | u8 | EMG samples in this frame (firmware sends 10) |
| 12 | n_channels | u8 | 4 in phase 1, 8 from phase 1b |
| 13 | emg | u16 × n_samples × n_channels | raw 12-bit ADC counts (0–4095), sample-major |

Then the optional blocks, each present only if its flag is set, always in this order:

| Flag | Block | Layout |
|---|---|---|
| `0x02` QUAT | BNO085 hand orientation | 4 × f32: w, x, y, z |
| `0x04` BEND | string-reel pots | 5 × u16, thumb → pinky |
| `0x08` FINGER_IMU | LSM6DS3 finger IMUs | u8 count, then count × 6 × i16 (ax, ay, az, gx, gy, gz) |
| `0x01` | reserved for compression | decoders reject it for now |

Last: **crc16** (u16), CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over every preceding byte.

## Sizes and rates

- 10 samples × 8 channels gives 175 bytes per frame with no optional blocks, which fits a single BLE notification at MTU 247. At 2 kHz that is 200 frames/s ≈ 280 kbps on the wire.
- The slow sensors run at 100 Hz. The firmware puts hand orientation + pots in even-numbered frames and the finger IMUs in odd-numbered frames. With 8 EMG channels the largest frame is then 224 bytes (finger block); all three blocks in one frame would be 250 bytes, over the 244-byte limit of one BLE notification.

## Parsing a byte stream

Over serial there are no packet boundaries. `FrameReader` does the following:
1. It scans for the magic and checks the header (version, known flags).
2. It works out the frame length from the header, plus the finger count if that block is present, and waits until the whole frame has arrived.
3. It checks the CRC. On failure it skips one byte and scans again.

It counts CRC errors and skipped bytes, and `glove stream` reports them.

## Commands to the glove (keyboard/mouse output)

With a `HID_OUTPUT` build, the host sends small commands that the glove turns into Bluetooth HID keyboard and mouse reports. They're sent over USB serial (the same port as the frames) or written to BLE characteristic `6e400003-a1e5-4c2e-9d3f-0a1c0de9f00d`, one command per write. Implementations:
- Python: `glove/protocol/hid_cmd.py`
- C: `firmware/lib/frame/hid_cmd.c`, including a byte-at-a-time parser for serial

`tests/test_hid_cmd.py` checks that the two match.

| Offset | Field | Type | Notes |
|---|---|---|---|
| 0 | magic | u16 | `0x4847` (bytes `47 48`) |
| 2 | type | u8 | 1 KEY, 2 MOUSE, 3 RELEASE |
| 3 | payload | | see below |
| end | crc16 | u16 | CRC-16/CCITT-FALSE over everything before it |

| Type | Payload |
|---|---|
| KEY (1) | modifiers u8 (bit 0 left ctrl, 1 left shift, 2 left alt, 3 left GUI), reserved u8 = 0, keys u8[6] (HID usage IDs, 0 = none) |
| MOUSE (2) | buttons u8 (bit 0 left, 1 right, 2 middle), dx i8, dy i8, wheel i8 |
| RELEASE (3) | none: release every key and button |

The glove releases everything if the host disconnects, or if no command arrives for 1 s while anything is held. The host re-sends the current state every 0.4 s while holding.
