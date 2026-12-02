"""Everything the live viewer shows, computed without any GUI so it can be tested.

Feed it frames; ask it for a ``HandView`` snapshot at whatever rate the screen
redraws. Per hand it keeps the last few seconds of filtered EMG, each channel's
current level and health flags (saturated / flat / hum), frame rate and drops,
and, when present, finger activations (with a profile), pot readings and curl,
hand orientation and finger-IMU readings.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from glove.dsp.filters import StreamFilter, remove_bias
from glove.dsp.quality import channel_quality
from glove.intent.cursor import yaw_pitch
from glove.protocol.packet import Frame, SeqTracker

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class HandView:
    hand: int
    t: np.ndarray  # (n,) seconds, newest = 0, older negative
    traces: np.ndarray  # (n, C) filtered EMG, counts
    level: np.ndarray  # (C,) RMS of the last 100 ms, counts
    raw_mean: np.ndarray  # (C,) mean raw ADC count over the last second (bias check)
    flags: list[list[str]]  # per channel: [] = ok, else saturated / flat / hum
    frames_per_s: float
    dropped: int
    activations: np.ndarray | None = None  # (5,) P(finger active), with a profile
    bend: np.ndarray | None = None  # (5,) raw pot counts
    curl: np.ndarray | None = None  # (5,) 0 open .. 1 fist, with a calibrated profile
    yaw_pitch: tuple[float, float] | None = None  # degrees
    finger_imu: np.ndarray | None = None  # (n, 6)

    @property
    def n_channels(self) -> int:
        return self.traces.shape[1]

    def status(self) -> str:
        bad = [f"ch{i + 1} {'/'.join(f)}" for i, f in enumerate(self.flags) if f]
        return (f"{'left' if self.hand == 0 else 'right'} hand · {self.frames_per_s:.0f} frames/s · "
                f"dropped {self.dropped} · " + ("all channels ok" if not bad else "check " + ", ".join(bad)))


@dataclass
class _Hand:
    fs: float
    n_channels: int
    seconds: float
    mains_hz: float
    filt: StreamFilter = None
    traces: deque = None
    raw: deque = None
    seq: SeqTracker = field(default_factory=SeqTracker)
    arrivals: deque = field(default_factory=lambda: deque(maxlen=400))
    flags: list = field(default_factory=list)
    since_quality: int = 0
    live: object = None
    activations: np.ndarray | None = None
    bend: np.ndarray | None = None
    quat: tuple | None = None
    finger_imu: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.filt = StreamFilter(self.n_channels, self.fs, notch_hz=self.mains_hz)
        self.traces = deque(maxlen=int(self.seconds * self.fs))
        self.raw = deque(maxlen=int(self.fs))
        self.flags = [[] for _ in range(self.n_channels)]


class ViewerModel:
    def __init__(self, fs: float = 2000.0, seconds: float = 5.0, mains_hz: float = 50.0,
                 profile=None, clock=time.monotonic) -> None:
        self.fs, self.seconds, self.mains_hz = fs, seconds, mains_hz
        self.profile = profile
        self.clock = clock
        self.hands: dict[int, _Hand] = {}
        self.crc_errors = 0

    def feed(self, frame: Frame) -> None:
        emg = np.asarray(frame.emg)
        h = self.hands.get(frame.hand_id)
        if h is None or h.n_channels != emg.shape[1]:
            h = self.hands[frame.hand_id] = _Hand(self.fs, emg.shape[1], self.seconds, self.mains_hz)
            if self.profile is not None and self.profile.decoder.n_channels == emg.shape[1]:
                h.live = self.profile.decoder.stream()
        h.seq.update(frame.seq)
        h.arrivals.append(self.clock())
        h.raw.extend(emg)
        h.traces.extend(h.filt(remove_bias(emg)))
        h.since_quality += len(emg)
        if h.since_quality >= self.fs / 2 and len(h.raw) >= self.fs / 2:  # refresh twice a second
            h.since_quality = 0
            h.flags = [q.flags for q in channel_quality(np.array(h.raw), self.fs, self.mains_hz)]
        if h.live is not None:
            out = h.live.push(emg, h.seq.last * len(emg) / self.fs)
            if out:
                h.activations = out[-1][1]
        if frame.hand_quat is not None:
            h.quat = frame.hand_quat
        if frame.bend is not None:
            h.bend = np.asarray(frame.bend)
        if frame.finger_imu is not None:
            h.finger_imu = np.asarray(frame.finger_imu)

    def view(self, hand: int | None = None) -> HandView | None:
        if not self.hands:
            return None
        hand = next(iter(sorted(self.hands))) if hand is None else hand
        h = self.hands.get(hand)
        if h is None or not h.traces:
            return None
        traces = np.array(h.traces)
        n = len(traces)
        t = (np.arange(n) - (n - 1)) / self.fs
        recent = traces[-int(0.1 * self.fs):]
        level = np.sqrt(np.mean(recent**2, axis=0))
        arr = list(h.arrivals)
        fps = (len(arr) - 1) / (arr[-1] - arr[0]) if len(arr) > 1 and arr[-1] > arr[0] else 0.0
        curl = None
        if h.bend is not None and self.profile is not None:
            curl = self.profile.curl(h.bend)
        yp = None
        if h.quat is not None:
            y, p = yaw_pitch(h.quat)
            yp = (float(np.degrees(y)), float(np.degrees(p)))
        return HandView(hand, t, traces, level, np.array(h.raw).mean(axis=0), h.flags, fps, h.seq.dropped,
                        h.activations, h.bend, curl, yp, h.finger_imu)
