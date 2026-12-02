"""Map the glove's microsecond clock onto host time.

The MCU timestamp is a u32 of microseconds, so it wraps every ~71.6 minutes, and
the MCU crystal drifts relative to the host. ``ClockSync`` unwraps it and keeps a
linear fit host = offset + rate * mcu over recent frames. USB/BLE delivery only
ever adds delay, so the offset tracks the *earliest* arrivals, not the average.
"""

from __future__ import annotations

from collections import deque

import numpy as np

WRAP = 1 << 32


class ClockSync:
    def __init__(self, window: int = 2000) -> None:
        self._last_raw: int | None = None
        self._wraps = 0
        self._pairs: deque[tuple[float, float]] = deque(maxlen=window)
        self.rate = 1.0
        self.offset: float | None = None

    def unwrap(self, raw_us: int) -> float:
        """Raw u32 microseconds -> monotonically increasing MCU seconds."""
        if self._last_raw is not None and raw_us < self._last_raw and self._last_raw - raw_us > WRAP // 2:
            self._wraps += 1
        self._last_raw = raw_us
        return (raw_us + self._wraps * WRAP) / 1e6

    def update(self, raw_us: int, host_s: float, refit_every: int = 50) -> float:
        """Record a frame's MCU stamp and host arrival time; returns its MCU seconds.

        The full fit runs every ``refit_every`` frames; in between, the offset only
        tightens towards earlier arrivals.
        """
        mcu = self.unwrap(raw_us)
        self._pairs.append((mcu, host_s))
        self._n = getattr(self, "_n", 0) + 1
        if self.offset is None or self._n % refit_every == 0:
            if len(self._pairs) >= 20:
                m, h = np.array(self._pairs).T
                self.rate = float(np.polyfit(m - m[0], h - h[0], 1)[0])
            m, h = np.array(self._pairs).T
            self.offset = float(np.min(h - self.rate * m))
        else:
            self.offset = min(self.offset, host_s - self.rate * mcu)
        return mcu

    def to_host(self, mcu_s: float) -> float:
        if self.offset is None:
            raise RuntimeError("no frames seen yet")
        return self.offset + self.rate * mcu_s
