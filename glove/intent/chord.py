"""Finger press/release events -> chords -> keys."""

from __future__ import annotations

from dataclasses import dataclass

from glove.intent.gestures import FingerEvent
from glove.intent.keymap import chord_code


@dataclass
class Chord:
    t: float
    fingers: tuple[int, ...]
    code: str
    key: str | None


class ChordDecoder:
    """A chord starts at the first finger down; fingers joining within ``window_s``
    belong to it; it is emitted when every finger is up again (or ``max_s`` passes)."""

    def __init__(self, keymap: dict[str, str], window_s: float = 0.06, max_s: float = 1.5) -> None:
        self.keymap, self.window, self.max_s = keymap, window_s, max_s
        self.t0: float | None = None
        self.fingers: set[int] = set()
        self.down: set[int] = set()

    def update(self, ev: FingerEvent) -> Chord | None:
        if ev.kind == "down":
            if self.t0 is None:
                self.t0, self.fingers = ev.t, set()
            if ev.t - self.t0 <= self.window:
                self.fingers.add(ev.finger)
            self.down.add(ev.finger)
        elif ev.kind == "up":
            self.down.discard(ev.finger)
            if self.t0 is not None and not self.down:
                return self._emit()
        return None

    def tick(self, t: float) -> Chord | None:
        if self.t0 is not None and t - self.t0 > self.max_s:
            self.down.clear()
            return self._emit()
        return None

    def _emit(self) -> Chord | None:
        fingers = tuple(sorted(self.fingers))
        t0 = self.t0
        self.t0, self.fingers = None, set()
        if not fingers:
            return None
        code = chord_code(fingers)
        return Chord(t0, fingers, code, self.keymap.get(code))

    def reset(self) -> None:
        self.t0, self.fingers, self.down = None, set(), set()
