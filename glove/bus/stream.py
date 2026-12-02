"""Collects frames from any transport into per-hand state with consistent times."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from glove.bus.clock import ClockSync
from glove.protocol.packet import Frame, SeqTracker


@dataclass
class HandUpdate:
    """What one frame added for one hand. Times are MCU seconds (unwrapped)."""

    hand: int
    t0: float  # time of the first EMG sample
    emg: np.ndarray  # (n, channels) raw counts
    fs: float
    quat: tuple[float, float, float, float] | None = None
    bend: np.ndarray | None = None
    finger_imu: np.ndarray | None = None
    dropped: int = 0

    @property
    def t_end(self) -> float:
        return self.t0 + len(self.emg) / self.fs


@dataclass
class HandState:
    clock: ClockSync = field(default_factory=ClockSync)
    seq: SeqTracker = field(default_factory=SeqTracker)
    emg: deque = field(default_factory=lambda: deque(maxlen=4000))  # last 2 s of samples
    quat: tuple | None = None
    bend: np.ndarray | None = None
    finger_imu: np.ndarray | None = None
    frames: int = 0


class Hub:
    def __init__(self, fs: float = 2000.0) -> None:
        self.fs = fs
        self.hands: dict[int, HandState] = {}

    def feed(self, frame: Frame, host_s: float) -> HandUpdate:
        h = self.hands.setdefault(frame.hand_id, HandState())
        t0 = h.clock.update(frame.mcu_ts_us, host_s)
        dropped = h.seq.update(frame.seq)
        h.frames += 1
        h.emg.extend(frame.emg)
        if frame.hand_quat is not None:
            h.quat = frame.hand_quat
        if frame.bend is not None:
            h.bend = frame.bend
        if frame.finger_imu is not None:
            h.finger_imu = frame.finger_imu
        return HandUpdate(frame.hand_id, t0, frame.emg, self.fs, frame.hand_quat, frame.bend,
                          frame.finger_imu, dropped)
