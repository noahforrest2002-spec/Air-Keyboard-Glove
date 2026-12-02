"""Noise model for a Muscle BioAmp BisCute on the ESP32-S3's 12-bit ADC.

Used by the simulator and by pretraining, to make clean sEMG look like what the
glove produces: mid-rail bias, an unknown per-channel gain, broadband noise,
50 Hz mains hum, 12-bit quantisation and clipping at the rails.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from glove.protocol.packet import ADC_MAX


@dataclass
class BiscuteParams:
    gain: np.ndarray  # (channels,) counts per unit of input
    noise_counts: float
    hum_counts: float
    hum_hz: float = 50.0
    hum_phase: float = 0.0
    bias: float = 2048.0


def random_biscute_params(
    rng: np.random.Generator,
    n_channels: int,
    gain_range: tuple[float, float] = (20.0, 250.0),
    noise_range: tuple[float, float] = (2.0, 15.0),
    hum_range: tuple[float, float] = (0.0, 20.0),
    hum_hz: float = 50.0,
    bias_jitter: float = 60.0,
) -> BiscuteParams:
    """Draw plausible board settings. Gains are per channel and log-uniform."""
    lo, hi = np.log(gain_range)
    return BiscuteParams(
        gain=np.exp(rng.uniform(lo, hi, n_channels)),
        noise_counts=float(rng.uniform(*noise_range)),
        hum_counts=float(rng.uniform(*hum_range)),
        hum_hz=hum_hz,
        hum_phase=float(rng.uniform(0, 2 * np.pi)),
        bias=2048.0 + float(rng.uniform(-bias_jitter, bias_jitter)),
    )


def to_biscute_counts(
    x: np.ndarray,
    params: BiscuteParams,
    rng: np.random.Generator,
    fs: float = 2000.0,
    t0: float = 0.0,
) -> np.ndarray:
    """Map unit-scale sEMG ``x`` (samples, channels) to raw 12-bit ADC counts."""
    x = np.asarray(x, float)
    n = x.shape[0]
    t = t0 + np.arange(n) / fs
    y = x * params.gain[None, :]
    y += rng.normal(0.0, params.noise_counts, x.shape)
    y += params.hum_counts * np.sin(2 * np.pi * params.hum_hz * t + params.hum_phase)[:, None]
    return np.clip(np.rint(y + params.bias), 0, ADC_MAX).astype(np.uint16)
