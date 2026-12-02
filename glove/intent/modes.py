"""Modes and the safety stop.

paused (start) --pause chord--> cursor --mode chord--> typing --mode chord--> cursor ...
Any mode --pause chord / hotkey--> paused, which releases every key and button first.
In cursor mode: index = left button, middle = right button, thumb held = clutch.
In typing mode: each chord goes to ``on_type`` (set by the pipeline), which turns it
into a keystroke (chord keymap or air keyboard) and types it, with word correction.
"""

from __future__ import annotations

from collections.abc import Callable

from glove.hid.base import HidSink
from glove.intent.chord import Chord
from glove.intent.gestures import FingerEvent

BUTTONS = {1: "left", 2: "right"}
CLUTCH_FINGER = 0


class ModeMachine:
    def __init__(self, sink: HidSink, start: str = "paused",
                 on_type: Callable[[Chord], None] | None = None) -> None:
        self.sink = sink
        self.on_type = on_type
        self.mode = start
        self.resume_to = "cursor"
        self.clutch = False
        self.log: list[tuple[float, str]] = []

    def pause(self, t: float, reason: str = "chord") -> None:
        if self.mode != "paused":
            self.resume_to = self.mode
        self.mode = "paused"
        self.clutch = False
        self.sink.release_all()
        self.log.append((t, f"paused ({reason})"))

    def on_chord(self, c: Chord) -> None:
        if c.key == "pause":
            if self.mode == "paused":
                self.mode = self.resume_to
                self.log.append((c.t, f"resumed {self.mode}"))
            else:
                self.pause(c.t)
            return
        if self.mode == "paused":
            return
        if c.key == "mode":
            self.sink.release_all()
            self.mode = "typing" if self.mode == "cursor" else "cursor"
            self.log.append((c.t, f"mode {self.mode}"))
            return
        if self.mode == "typing" and c.key != "rest":
            if self.on_type is not None:
                self.on_type(c)
            elif c.key:
                self.sink.tap(c.key)

    def on_finger(self, ev: FingerEvent) -> None:
        if self.mode != "cursor":
            return
        if ev.finger == CLUTCH_FINGER and ev.kind in ("down", "up"):
            self.clutch = ev.kind == "down"
        elif ev.finger in BUTTONS and ev.kind in ("down", "up"):
            self.sink.button(BUTTONS[ev.finger], ev.kind == "down")

    def on_motion(self, dx: int, dy: int) -> None:
        if self.mode == "cursor" and not self.clutch and (dx or dy):
            self.sink.move(dx, dy)
