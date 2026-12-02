"""Keyboard + mouse output on Windows and macOS (and X11) via pynput."""

from __future__ import annotations

from glove.hid.base import HidSink


class PynputSink(HidSink):
    def __init__(self) -> None:
        from pynput import keyboard, mouse

        self.kb, self.mouse = keyboard.Controller(), mouse.Controller()
        self.Key, self.Button = keyboard.Key, mouse.Button
        self.named = {"space": self.Key.space, "backspace": self.Key.backspace, "enter": self.Key.enter,
                      "tab": self.Key.tab, "escape": self.Key.esc, "shift": self.Key.shift}

    def _k(self, name: str):
        return self.named.get(name, name)

    def key(self, name: str, down: bool) -> None:
        self._track("key", name, down)
        (self.kb.press if down else self.kb.release)(self._k(name))

    def button(self, name: str, down: bool) -> None:
        self._track("button", name, down)
        (self.mouse.press if down else self.mouse.release)(getattr(self.Button, name))

    def move(self, dx: int, dy: int) -> None:
        self.mouse.move(dx, dy)
