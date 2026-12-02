"""Synthetic glove: 12-bit EMG frames that look like BisCute output on the ESP32 ADC.

Each channel is mid-rail bias + noise + 50 Hz hum, and a random "finger" tap
every so often adds a band-limited burst on the channels nearest that finger.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
from scipy import signal

from glove.protocol.packet import ADC_MAX, Frame

SAMPLES_PER_FRAME = 10


class SimGlove:
    def __init__(
        self,
        n_channels: int = 4,
        sample_rate_hz: int = 2000,
        hand_id: int = 1,
        bias: int = 2048,
        noise_counts: float = 8.0,
        hum_counts: float = 4.0,
        tap_rate_hz: float = 1.0,
        burst_counts: float = 400.0,
        seed: int | None = 0,
    ) -> None:
        self.n_channels = n_channels
        self.fs = sample_rate_hz
        self.hand_id = hand_id
        self.bias = bias
        self.noise = noise_counts
        self.hum = hum_counts
        self.tap_rate = tap_rate_hz
        self.burst = burst_counts
        self.rng = np.random.default_rng(seed)
        self._t = 0  # samples generated so far
        self._seq = 0
        self._sos = signal.butter(4, [30, 300], btype="bandpass", fs=sample_rate_hz, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2, n_channels))
        self._burst_left = 0
        self._burst_gain = np.zeros(n_channels)
        self.taps: list[tuple[int, int]] = []  # (sample index, finger) for tests

    def _next_samples(self, n: int) -> np.ndarray:
        t = (self._t + np.arange(n)) / self.fs
        x = self.rng.normal(0, self.noise, (n, self.n_channels))
        x += self.hum * np.sin(2 * np.pi * 50 * t)[:, None]

        drive = self.rng.normal(0, 1, (n, self.n_channels))
        env = np.zeros(n)
        for i in range(n):
            if self._burst_left == 0 and self.rng.random() < self.tap_rate / self.fs:
                finger = int(self.rng.integers(0, 5))
                centre = finger * self.n_channels / 5
                idx = np.arange(self.n_channels)
                dist = np.minimum(abs(idx - centre), self.n_channels - abs(idx - centre))
                self._burst_gain = np.exp(-(dist**2) / 1.5)
                self._burst_left = int(0.12 * self.fs)
                self.taps.append((self._t + i, finger))
            if self._burst_left:
                env[i] = 1.0
                self._burst_left -= 1
        burst, self._zi = signal.sosfilt(self._sos, drive, axis=0, zi=self._zi)
        x += self.burst * env[:, None] * self._burst_gain[None, :] * burst

        self._t += n
        return np.clip(np.rint(x + self.bias), 0, ADC_MAX).astype(np.uint16)

    def frame(self) -> Frame:
        ts_us = int(self._t * 1_000_000 / self.fs)
        f = Frame(self.hand_id, self._seq & 0xFFFF, ts_us & 0xFFFFFFFF,
                  self._next_samples(SAMPLES_PER_FRAME))
        self._seq += 1
        return f

    def frames(self, realtime: bool = True, duration_s: float | None = None) -> Iterator[Frame]:
        period = SAMPLES_PER_FRAME / self.fs
        start = time.monotonic()
        n = 0
        while duration_s is None or n * period < duration_s:
            if realtime:
                delay = start + n * period - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield self.frame()
            n += 1
