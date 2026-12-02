"""Send keyboard and mouse output to the glove, which types it as a Bluetooth keyboard/mouse.

Pair the glove (a ``stage1_usb_hid`` or ``stage5_ble_hid`` build) with the device you want
to type on, from that device's Bluetooth settings. The decoding still runs on this
computer; each key or mouse change goes to the glove as a small command over the link it
is already connected by (USB serial or BLE), and the glove sends the HID report.

The glove releases everything if it hears nothing for 1 s while a key or button is held,
so this sink re-sends the current state every 0.4 s while anything is held (``tick``).
"""

from __future__ import annotations

import time
from collections.abc import Callable

from glove.hid.base import HidSink
from glove.protocol import hid_cmd

MODIFIERS = {"shift": 0x02, "ctrl": 0x01, "alt": 0x04, "gui": 0x08}
NAMED = {"enter": 0x28, "escape": 0x29, "backspace": 0x2A, "tab": 0x2B, "space": 0x2C,
         "-": 0x2D, "=": 0x2E, ";": 0x33, "'": 0x34, ",": 0x36, ".": 0x37, "/": 0x38}
BUTTONS = {"left": 0x01, "right": 0x02, "middle": 0x04}
KEEPALIVE_S = 0.4


def usage_id(name: str) -> int:
    """HID keyboard usage ID for a key name (USB HID Usage Tables, page 0x07)."""
    if name in NAMED:
        return NAMED[name]
    if len(name) == 1 and "a" <= name <= "z":
        return 0x04 + ord(name) - ord("a")
    if len(name) == 1 and "1" <= name <= "9":
        return 0x1E + ord(name) - ord("1")
    if name == "0":
        return 0x27
    raise KeyError(f"no HID key for {name!r}")


class GloveHidSink(HidSink):
    def __init__(self, send: Callable[[bytes], None], clock=time.monotonic) -> None:
        self.send = send
        self.clock = clock
        self.keys: list[int] = []  # up to 6 held keys, in press order
        self.modifiers = 0
        self.buttons = 0
        self._last_sent = clock()

    def _emit(self, cmd: hid_cmd.HidCommand) -> None:
        self.send(hid_cmd.encode(cmd))
        self._last_sent = self.clock()

    def _key_report(self) -> None:
        self._emit(hid_cmd.HidCommand(hid_cmd.KEY, modifiers=self.modifiers, keys=tuple(self.keys)))

    def key(self, name: str, down: bool) -> None:
        self._track("key", name, down)
        if name in MODIFIERS:
            self.modifiers = (self.modifiers | MODIFIERS[name]) if down else (self.modifiers & ~MODIFIERS[name])
        else:
            code = usage_id(name)
            if down and code not in self.keys:
                self.keys = (self.keys + [code])[-6:]
            elif not down and code in self.keys:
                self.keys.remove(code)
        self._key_report()

    def button(self, name: str, down: bool) -> None:
        self._track("button", name, down)
        self.buttons = (self.buttons | BUTTONS[name]) if down else (self.buttons & ~BUTTONS[name])
        self._emit(hid_cmd.HidCommand(hid_cmd.MOUSE, buttons=self.buttons))

    def move(self, dx: int, dy: int) -> None:
        while dx or dy:  # reports carry at most +-127 per axis
            sx = max(-127, min(127, dx))
            sy = max(-127, min(127, dy))
            self._emit(hid_cmd.HidCommand(hid_cmd.MOUSE, buttons=self.buttons, dx=sx, dy=sy))
            dx -= sx
            dy -= sy

    def release_all(self) -> None:
        self.keys, self.modifiers, self.buttons = [], 0, 0
        self.held_keys.clear()
        self.held_buttons.clear()
        self._emit(hid_cmd.HidCommand(hid_cmd.RELEASE))

    def tick(self) -> None:
        """Keep held keys/buttons alive on the glove (call regularly)."""
        if (self.keys or self.modifiers or self.buttons) and self.clock() - self._last_sent >= KEEPALIVE_S:
            if self.keys or self.modifiers:
                self._key_report()
            if self.buttons:
                self._emit(hid_cmd.HidCommand(hid_cmd.MOUSE, buttons=self.buttons))
