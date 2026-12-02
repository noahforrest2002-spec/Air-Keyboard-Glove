"""Linux virtual keyboard + mouse via /dev/uinput (python-evdev).

Needs write access to /dev/uinput (e.g. add yourself to the ``input`` group or a udev rule).
"""

from __future__ import annotations

from glove.hid.base import HidSink

NAMED = {"space": "KEY_SPACE", "backspace": "KEY_BACKSPACE", "enter": "KEY_ENTER", "tab": "KEY_TAB",
         "escape": "KEY_ESC", "shift": "KEY_LEFTSHIFT"}
PUNCT = {",": "KEY_COMMA", ".": "KEY_DOT", "'": "KEY_APOSTROPHE", "-": "KEY_MINUS", ";": "KEY_SEMICOLON",
         "/": "KEY_SLASH", "=": "KEY_EQUAL"}
BUTTONS = {"left": "BTN_LEFT", "right": "BTN_RIGHT", "middle": "BTN_MIDDLE"}


def key_code_name(name: str) -> str:
    if name in NAMED:
        return NAMED[name]
    if name in PUNCT:
        return PUNCT[name]
    if len(name) == 1 and name.isalnum():
        return f"KEY_{name.upper()}"
    raise KeyError(f"no uinput key for {name!r}")


class UinputSink(HidSink):
    def __init__(self, name: str = "air-keyboard-glove") -> None:
        from evdev import UInput, ecodes

        self.e = ecodes
        names = list(NAMED.values()) + list(PUNCT.values()) + [f"KEY_{c}" for c in
                                                                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]
        keys = [getattr(ecodes, n) for n in names] + [getattr(ecodes, b) for b in BUTTONS.values()]
        self.ui = UInput({ecodes.EV_KEY: keys, ecodes.EV_REL: [ecodes.REL_X, ecodes.REL_Y]}, name=name)

    def key(self, name: str, down: bool) -> None:
        self._track("key", name, down)
        self.ui.write(self.e.EV_KEY, getattr(self.e, key_code_name(name)), int(down))
        self.ui.syn()

    def button(self, name: str, down: bool) -> None:
        self._track("button", name, down)
        self.ui.write(self.e.EV_KEY, getattr(self.e, BUTTONS[name]), int(down))
        self.ui.syn()

    def move(self, dx: int, dy: int) -> None:
        if dx:
            self.ui.write(self.e.EV_REL, self.e.REL_X, dx)
        if dy:
            self.ui.write(self.e.EV_REL, self.e.REL_Y, dy)
        self.ui.syn()

    def close(self) -> None:
        self.release_all()
        self.ui.close()
