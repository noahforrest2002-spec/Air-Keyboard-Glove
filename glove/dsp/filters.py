"""Causal EMG filters shared by the live path, training and fine-tuning.

Everything that feeds a model goes through ``StreamFilter``, so a model never
sees differently filtered data in training than it does live.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def design(
    fs: float,
    band_hz: tuple[float, float] = (20.0, 450.0),
    notch_hz: float | None = 50.0,
    order: int = 4,
    notch_q: float = 30.0,
) -> np.ndarray:
    """Second-order sections for bandpass (+ optional notch), causal."""
    hi = min(band_hz[1], 0.45 * fs)
    sos = signal.butter(order, [band_hz[0], hi], btype="bandpass", fs=fs, output="sos")
    if notch_hz is not None and notch_hz < fs / 2:
        b, a = signal.iirnotch(notch_hz, notch_q, fs=fs)
        sos = np.vstack([sos, signal.tf2sos(b, a)])
    return sos


class StreamFilter:
    """Bandpass + notch with persistent state, for chunks of (samples, channels)."""

    def __init__(self, n_channels: int, fs: float = 2000.0, **kwargs) -> None:
        self.sos = design(fs, **kwargs)
        self.n_channels = n_channels
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros((self.sos.shape[0], 2, self.n_channels))

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        y, self._zi = signal.sosfilt(self.sos, np.asarray(chunk, float), axis=0, zi=self._zi)
        return y

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Filter a whole recording from rest (offline). Same result as streaming it."""
        self.reset()
        return self(x)


def remove_bias(x: np.ndarray, bias: float = 2048.0) -> np.ndarray:
    """Centre raw ADC counts so the filter does not start with a large step."""
    return np.asarray(x, float) - bias
