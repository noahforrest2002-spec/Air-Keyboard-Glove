"""Per-channel signal-quality checks for 12-bit EMG from BisCute boards.

Cheap analog boards on a 12-bit ADC fail in recognisable ways, and catching
them before training saves a lot of confusing results:

- saturation: the signal sits at a rail (gain too high, or the board's output
  is outside the ESP32's 0-3.1 V input range)
- flat: almost no variation (lead or electrode off the skin, board unpowered)
- hum: mains interference dominates (poor electrode contact, missing reference)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from glove.protocol.packet import ADC_MAX


@dataclass
class ChannelQuality:
    saturation: float  # fraction of samples within the margin of 0 or ADC_MAX
    std_counts: float
    hum_ratio: float  # mains-band power / total power in 20-450 Hz
    flags: list[str]

    @property
    def ok(self) -> bool:
        return not self.flags


def channel_quality(
    x: np.ndarray,
    fs: float,
    mains_hz: float = 50.0,
    saturation_margin: int = 16,
    max_saturation: float = 0.01,
    min_std_counts: float = 2.0,
    max_hum_ratio: float = 0.5,
) -> list[ChannelQuality]:
    """Assess each column of ``x`` (samples, channels) of raw ADC counts."""
    x = np.asarray(x, dtype=float)
    out = []
    nperseg = min(len(x), int(fs))
    f, pxx = signal.welch(x - x.mean(axis=0), fs=fs, nperseg=nperseg, axis=0)
    band = (f >= 20) & (f <= 450)
    hum_band = band & (np.abs(f - mains_hz) <= 2)
    for ch in range(x.shape[1]):
        col = x[:, ch]
        sat = float(np.mean((col <= saturation_margin) | (col >= ADC_MAX - saturation_margin)))
        std = float(col.std())
        total = float(pxx[band, ch].sum())
        hum = float(pxx[hum_band, ch].sum() / total) if total > 0 else 0.0
        flags = []
        if sat > max_saturation:
            flags.append("saturated")
        if std < min_std_counts:
            flags.append("flat")
        elif hum > max_hum_ratio:
            flags.append("hum")
        out.append(ChannelQuality(sat, std, hum, flags))
    return out
