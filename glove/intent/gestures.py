"""Per-frame finger probabilities -> clean press/release events.

For each finger: a press needs ``vote_n`` of the last ``vote_m`` frames above
``on``; a release needs the probability below ``off`` (hysteresis) for
``vote_n`` frames; after a release the finger is ignored for ``refractory_s``.
A press lasting ``hold_s`` also emits a ``hold`` event (used for drag).

Optional fusion: ``gate(finger, t)`` can veto a press, e.g. when the string-reel
pot shows that finger did not actually curl.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class FingerEvent:
    t: float
    finger: int
    kind: str  # "down" | "up" | "hold"


@dataclass
class _FingerState:
    votes: deque = field(default_factory=deque)
    down: bool = False
    down_t: float = 0.0
    held: bool = False
    low_run: int = 0
    blocked_until: float = -1.0


class GestureDetector:
    def __init__(self, on: float = 0.7, off: float = 0.4, vote_n: int = 2, vote_m: int = 3,
                 refractory_s: float = 0.08, hold_s: float = 0.4,
                 gate: Callable[[int, float], bool] | None = None) -> None:
        self.on, self.off, self.n, self.m = on, off, vote_n, vote_m
        self.refractory, self.hold_s, self.gate = refractory_s, hold_s, gate
        self.state = [_FingerState(deque(maxlen=vote_m)) for _ in range(5)]
        self.vetoed = 0

    def update(self, t: float, probs) -> list[FingerEvent]:
        events = []
        for f in range(5):
            s = self.state[f]
            p = float(probs[f])
            s.votes.append(p >= self.on)
            if not s.down:
                if t >= s.blocked_until and sum(s.votes) >= self.n:
                    if self.gate is not None and not self.gate(f, t):
                        self.vetoed += 1
                        s.votes.clear()
                        continue
                    s.down, s.down_t, s.held, s.low_run = True, t, False, 0
                    events.append(FingerEvent(t, f, "down"))
            else:
                s.low_run = s.low_run + 1 if p < self.off else 0
                if s.low_run >= self.n:
                    s.down = False
                    s.blocked_until = t + self.refractory
                    s.votes.clear()
                    events.append(FingerEvent(t, f, "up"))
                elif not s.held and t - s.down_t >= self.hold_s:
                    s.held = True
                    events.append(FingerEvent(t, f, "hold"))
        return events

    def release_all(self, t: float) -> list[FingerEvent]:
        out = []
        for f, s in enumerate(self.state):
            if s.down:
                s.down = False
                out.append(FingerEvent(t, f, "up"))
            s.votes.clear()
        return out


class BendGate:
    """Veto EMG presses that the string-reel pots don't confirm (needs calibrated ranges)."""

    def __init__(self, curl_fn, window_s: float = 0.1, min_rise: float = 0.1) -> None:
        self.curl_fn = curl_fn  # bend counts -> per-finger curl 0..1
        self.window_s, self.min_rise = window_s, min_rise
        self.history: deque = deque(maxlen=200)  # (t, curl array)

    def add(self, t: float, bend) -> None:
        c = self.curl_fn(bend)
        if c is not None:
            self.history.append((t, c))

    def __call__(self, finger: int, t: float) -> bool:
        if len(self.history) < 2:
            return True  # no pot data: don't block
        before = [c[finger] for tt, c in self.history if t - 3 * self.window_s <= tt <= t - self.window_s]
        around = [c[finger] for tt, c in self.history if abs(tt - t) <= self.window_s]
        if not before or not around:
            return True
        return max(around) - min(before) >= self.min_rise
