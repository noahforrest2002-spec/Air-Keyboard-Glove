"""Make clean public sEMG look like the glove's 8 BisCute channels.

Steps, in order:
1. map the source's electrode ring to 8 virtual channels around the limb
2. resample to 2 kHz
3. scale to unit RMS, then apply a random BisCute board (gain per channel, noise,
   50 Hz hum, mid-rail bias, 12-bit quantisation and clipping)
4. augment: rotate the ring (electrode shift), maybe mirror it (other arm),
   drop a channel (lead off)
5. run the exact filter the live glove uses, from a warm-up prefix that is then cut off
6. normalise by the window's overall RMS, as the live path does with a running RMS
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from glove.dsp.biscute import random_biscute_params, to_biscute_counts
from glove.dsp.filters import StreamFilter, remove_bias

TARGET_FS = 2000.0
N_CH = 8


@dataclass
class GlovifyConfig:
    rotate: bool = True
    mirror_p: float = 0.5
    dropout_p: float = 0.1
    gain_range: tuple[float, float] = (20.0, 250.0)
    noise_range: tuple[float, float] = (2.0, 15.0)
    hum_range: tuple[float, float] = (0.0, 20.0)
    mains_hz: float = 50.0


def ring_to_8(x: np.ndarray) -> np.ndarray:
    """(n, C) ring of electrodes -> (n, 8). 16 channels average in adjacent pairs."""
    c = x.shape[1]
    if c == N_CH:
        return x
    if c % N_CH == 0:
        return x.reshape(len(x), N_CH, c // N_CH).mean(axis=2)
    # uneven: linearly interpolate around the ring
    pos = np.arange(N_CH) * c / N_CH
    lo = np.floor(pos).astype(int) % c
    hi = (lo + 1) % c
    w = pos - np.floor(pos)
    return x[:, lo] * (1 - w) + x[:, hi] * w


def resample(x: np.ndarray, fs: float, target: float = TARGET_FS) -> np.ndarray:
    if abs(fs - target) < 1.0:
        return x
    up, down = round(target), round(fs)
    g = np.gcd(up, down)
    return resample_poly(x, up // g, down // g, axis=0)


def unit_rms(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.sqrt(np.mean(x**2)) + eps)


def glovify(
    x: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    cfg: GlovifyConfig | None = None,
    warmup: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw 12-bit counts, model input) for one hand, both (n - warmup, 8).

    ``x`` holds ``warmup`` extra samples at the start, used only to settle the filter.
    """
    cfg = cfg or GlovifyConfig()
    x = resample(ring_to_8(np.asarray(x, np.float64)), fs)
    x = x - x.mean(axis=0)
    x = unit_rms(x)
    if cfg.mirror_p and rng.random() < cfg.mirror_p:
        x = x[:, ::-1]
    if cfg.rotate:
        x = np.roll(x, int(rng.integers(0, N_CH)), axis=1)
    if cfg.dropout_p and rng.random() < cfg.dropout_p:
        x[:, int(rng.integers(0, N_CH))] = 0.0

    params = random_biscute_params(rng, N_CH, cfg.gain_range, cfg.noise_range, cfg.hum_range, cfg.mains_hz)
    counts = to_biscute_counts(x, params, rng, fs=TARGET_FS)
    model_in = model_input(counts, warmup=warmup, mains_hz=cfg.mains_hz)
    return counts[warmup:], model_in


def model_input(counts: np.ndarray, warmup: int = 0, mains_hz: float = 50.0) -> np.ndarray:
    """Raw counts -> what the encoder sees. Shared with the live path and fine-tuning."""
    filt = StreamFilter(counts.shape[1], TARGET_FS, notch_hz=mains_hz)
    y = filt.apply(remove_bias(counts, float(np.median(counts[: max(warmup, 200)]))))[warmup:]
    return (y / (np.sqrt(np.mean(y**2)) + 1e-6)).astype(np.float32)
