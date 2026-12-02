"""Snap calibration cues to the moment the muscles actually fired."""

from __future__ import annotations

import numpy as np

from glove.dsp.filters import StreamFilter, remove_bias


def envelope(counts: np.ndarray, fs: float, frame: int = 20, mains_hz: float = 50.0) -> np.ndarray:
    y = StreamFilter(counts.shape[1], fs, notch_hz=mains_hz).apply(remove_bias(counts))
    n = len(y) // frame
    return np.sqrt(np.mean(y[: n * frame].reshape(n, frame, -1) ** 2, axis=(1, 2)))


def find_onset(env: np.ndarray, env_t: np.ndarray, cue_t: float, search_s: float = 1.0,
               frac: float = 0.3) -> float | None:
    """First time after ``cue_t`` the envelope rises ``frac`` of the way from baseline to peak."""
    sel = (env_t >= cue_t) & (env_t < cue_t + search_s)
    if sel.sum() < 3:
        return None
    seg, ts = env[sel], env_t[sel]
    base = np.median(env[(env_t >= cue_t - 0.5) & (env_t < cue_t)]) if np.any(env_t < cue_t) else seg.min()
    peak = seg.max()
    if peak < 2.0 * base:  # nothing happened
        return None
    above = np.nonzero(seg >= base + frac * (peak - base))[0]
    return float(ts[above[0]])
