"""Host -> glove keyboard/mouse commands (the glove re-sends them as Bluetooth HID reports).

    magic u16 0x4847, type u8, payload, crc16 (CRC-16/CCITT-FALSE over everything before it)
    KEY (1):     modifiers u8, reserved u8 = 0, keys u8[6]
    MOUSE (2):   buttons u8, dx i8, dy i8, wheel i8
    RELEASE (3): no payload

Matches firmware/lib/frame/hid_cmd.c byte for byte (tests/test_hid_cmd.py checks it).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from glove.protocol.packet import crc16_ccitt

MAGIC = 0x4847
KEY, MOUSE, RELEASE = 1, 2, 3
PAYLOAD = {KEY: 8, MOUSE: 4, RELEASE: 0}


@dataclass
class HidCommand:
    type: int
    modifiers: int = 0
    keys: tuple[int, ...] = field(default_factory=tuple)
    buttons: int = 0
    dx: int = 0
    dy: int = 0
    wheel: int = 0


def encode(cmd: HidCommand) -> bytes:
    if cmd.type == KEY:
        keys = list(cmd.keys)[:6] + [0] * (6 - min(6, len(cmd.keys)))
        payload = bytes([cmd.modifiers & 0xFF, 0, *keys])
    elif cmd.type == MOUSE:
        for v in (cmd.dx, cmd.dy, cmd.wheel):
            if not -127 <= v <= 127:
                raise ValueError("mouse values must be -127..127")
        payload = struct.pack("<Bbbb", cmd.buttons & 0xFF, cmd.dx, cmd.dy, cmd.wheel)
    elif cmd.type == RELEASE:
        payload = b""
    else:
        raise ValueError(f"unknown command type {cmd.type}")
    body = struct.pack("<HB", MAGIC, cmd.type) + payload
    return body + struct.pack("<H", crc16_ccitt(body))


def decode(data: bytes) -> HidCommand:
    if len(data) < 5:
        raise ValueError("too short")
    magic, typ = struct.unpack_from("<HB", data)
    if magic != MAGIC or typ not in PAYLOAD or len(data) != 3 + PAYLOAD[typ] + 2:
        raise ValueError("not a glove HID command")
    if crc16_ccitt(data[:-2]) != struct.unpack("<H", data[-2:])[0]:
        raise ValueError("CRC mismatch")
    if typ == KEY:
        return HidCommand(KEY, modifiers=data[3], keys=tuple(data[5:11]))
    if typ == MOUSE:
        b, dx, dy, w = struct.unpack_from("<Bbbb", data, 3)
        return HidCommand(MOUSE, buttons=b, dx=dx, dy=dy, wheel=w)
    return HidCommand(RELEASE)
