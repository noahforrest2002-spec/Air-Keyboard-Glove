"""The live pipeline: frames -> decoder -> gestures -> chords/cursor -> keyboard and mouse.

Times inside the pipeline are each glove's own (unwrapped) MCU clock, so a live
run, a replay and a simulated run all behave identically.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from glove.bus.stream import Hub
from glove.calib.protocol import Profile
from glove.hid.base import HidSink
from glove.intent.airkeys import AirKeyTracker, Keystroke, load_layout
from glove.intent.chord import Chord, ChordDecoder
from glove.intent.correct import Corrector, TextComposer, chord_keystroke
from glove.intent.cursor import CursorController
from glove.intent.gestures import BendGate, FingerEvent, GestureDetector
from glove.intent.keymap import inverse, load_keymap
from glove.intent.modes import ModeMachine
from glove.protocol.packet import Frame
from glove.transport.sim import Action, chord


@dataclass
class HandPipeline:
    profile: Profile
    gestures: GestureDetector
    chords: ChordDecoder
    cursor: CursorController
    gate: BendGate | None
    live: object = None
    air: AirKeyTracker | None = None

    def __post_init__(self) -> None:
        self.live = self.profile.decoder.stream()


@dataclass
class Timings:
    stages: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, name: str, seconds: float) -> None:
        self.stages[name].append(seconds)

    def summary(self) -> dict[str, tuple[float, float]]:
        return {k: (float(np.percentile(v, 50) * 1e3), float(np.percentile(v, 95) * 1e3))
                for k, v in self.stages.items() if v}


class Pipeline:
    """``typing``: "chord" (one chord per key) or "air" (fingers over QWERTY keys, needs a
    profile calibrated with --air). ``correct``: fix near-miss words when a word ends."""

    def __init__(self, profiles: dict[int, Profile] | Profile | list[Profile], sink: HidSink,
                 keymap: dict | None = None, start_mode: str = "paused", gesture_kw: dict | None = None,
                 cursor_kw: dict | None = None, use_bend_gate: bool = True, typing: str = "chord",
                 correct: bool | Corrector = False) -> None:
        if isinstance(profiles, list):
            profiles = {p.hand if getattr(p, "hand", -1) >= 0 else None: p for p in profiles}
        self.profiles = profiles if isinstance(profiles, dict) else {None: profiles}
        self.sink = sink
        self.keymap = keymap or load_keymap()
        if typing not in ("chord", "air"):
            raise ValueError("typing must be 'chord' or 'air'")
        if typing == "air" and not any(getattr(p, "air", None) for p in self.profiles.values()):
            raise ValueError("air typing needs a profile calibrated with --air")
        self.typing = typing
        self.layout = load_layout() if typing == "air" else None
        corrector = correct if isinstance(correct, Corrector) else (Corrector() if correct else None)
        self.composer = TextComposer(sink, corrector)
        self.keystrokes: list[Keystroke] = []
        self._current_hand = None
        self.modes = ModeMachine(sink, start_mode, on_type=self._type)
        self.hub = Hub()
        self.gesture_kw = gesture_kw or {}
        self.cursor_kw = cursor_kw or {}
        self.use_bend_gate = use_bend_gate
        self.hands: dict[int, HandPipeline] = {}
        self.finger_events: list[tuple[int, FingerEvent]] = []
        self.chords: list[tuple[int, Chord]] = []
        self.timings = Timings()

    def _hand(self, hand_id: int) -> HandPipeline:
        if hand_id not in self.hands:
            prof = self.profiles.get(hand_id) or self.profiles.get(None) or next(iter(self.profiles.values()))
            gate = BendGate(prof.curl) if self.use_bend_gate and prof.bend_open is not None else None
            air = None
            if self.typing == "air" and getattr(prof, "air", None) is not None:
                air = AirKeyTracker(prof.air, self.layout, prof.curl, prof.finger_imu_offset)
            self.hands[hand_id] = HandPipeline(
                prof, GestureDetector(gate=gate, **self.gesture_kw), ChordDecoder(self.keymap),
                CursorController(**self.cursor_kw), gate, air=air)
        return self.hands[hand_id]

    def feed(self, frame: Frame, host_s: float | None = None) -> None:
        t_in = time.perf_counter()
        up = self.hub.feed(frame, time.monotonic() if host_s is None else host_s)
        h = self._hand(frame.hand_id)
        t1 = time.perf_counter()
        self.timings.add("parse+clock", t1 - t_in)

        if up.bend is not None and h.gate is not None:
            h.gate.add(up.t0, up.bend)
        if h.air is not None and (up.bend is not None or up.finger_imu is not None):
            h.air.add(up.t0, up.bend, up.finger_imu)
        probs = h.live.push(up.emg, up.t0)
        t2 = time.perf_counter()
        self.timings.add("filter+features+model", t2 - t1)

        for t, p in probs:
            for ev in h.gestures.update(t, p):
                self.finger_events.append((frame.hand_id, ev))
                self.modes.on_finger(ev)
                c = h.chords.update(ev)
                if c is not None:
                    self._chord(frame.hand_id, c)
            c = h.chords.tick(t)
            if c is not None:
                self._chord(frame.hand_id, c)
        if up.quat is not None:
            h.cursor.clutch = self.modes.clutch
            dx, dy = h.cursor.update(up.t0, up.quat)
            self.modes.on_motion(dx, dy)
        if hasattr(self.sink, "tick"):
            self.sink.tick()
        self.timings.add("intent+output", time.perf_counter() - t2)
        self.timings.add("total", time.perf_counter() - t_in)

    def _type(self, c: Chord) -> None:
        """Typing mode: turn a chord into a keystroke and type it (with correction)."""
        if self.typing == "chord":
            if c.key is None:
                return
            ks = chord_keystroke(c.code, self.keymap, t=c.t)
        else:
            if len(c.fingers) != 1:
                return  # in air typing, only mode/pause use several fingers at once
            hand = self._current_hand
            ks = self.hands[hand].air.press(c.t, c.fingers[0]) if self.hands[hand].air else None
            if ks is None:
                return
        self.keystrokes.append(ks)
        self.composer.key(ks)

    def _chord(self, hand: int, c: Chord) -> None:
        self._current_hand = hand
        self.chords.append((hand, c))
        if c.key == "pause" and self.modes.mode != "paused":
            for hp in self.hands.values():
                hp.gestures.release_all(c.t)
                hp.chords.reset()
        self.modes.on_chord(c)

    def pause(self, reason: str = "hotkey") -> None:
        self.modes.pause(time.monotonic(), reason)


def script_for_text(text: str, keymap: dict | None = None, start: float = 1.0, gap: float = 0.45,
                    hold: float = 0.15, unpause: bool = True) -> list[Action]:
    """Simulator actions that type ``text``: resume, switch to typing, then one chord per character."""
    inv = inverse(keymap or load_keymap())
    names = {" ": "space", "\n": "enter"}
    keys = (["pause", "mode"] if unpause else []) + [names.get(ch, ch) for ch in text.lower()]
    actions, t = [], start
    for k in keys:
        if k not in inv:
            raise ValueError(f"no chord for {k!r}")
        actions.append(chord(t, inv[k], dur=hold))
        t += gap
    return actions


def score_taps(finger_events, truth, tolerance_s: float = 0.25) -> dict:
    """Match detected finger 'down' events to true presses (same fingers, within tolerance)."""
    downs = [(ev.t, ev.finger) for _, ev in finger_events if ev.kind == "down"]
    used = set()
    hits, lat = 0, []
    expected = 0
    for tr in truth:
        if tr["kind"] != "press":
            continue
        for f in tr["fingers"]:
            expected += 1
            for i, (t, finger) in enumerate(downs):
                if i not in used and finger == f and tr["t"] <= t <= tr["t"] + tolerance_s:
                    used.add(i)
                    hits += 1
                    lat.append(t - tr["t"])
                    break
    return {
        "expected": expected, "detected": len(downs), "hits": hits,
        "recall": hits / expected if expected else float("nan"),
        "precision": hits / len(downs) if downs else float("nan"),
        "latency_ms_p50": float(np.median(lat) * 1e3) if lat else float("nan"),
        "latency_ms_p95": float(np.percentile(lat, 95) * 1e3) if lat else float("nan"),
    }
