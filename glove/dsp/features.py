"""Classic windowed EMG features: RMS, MAV, waveform length, zero crossings, slope-sign changes."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FEATURES = ("rms", "mav", "wl", "zc", "ssc")


def window_features(x: np.ndarray, win: int = 400, hop: int = 20, thresh: float = 0.0) -> np.ndarray:
    """(N, C) filtered EMG -> (F, 5*C) features for windows ending at win-1, win-1+hop, ...

    Amplitude features are log-compressed; ``thresh`` ignores sign changes smaller than
    the noise floor for ZC and SSC. Column order is feature-major: all channels' RMS,
    then all channels' MAV, and so on.
    """
    x = np.asarray(x, np.float64)
    if len(x) < win:
        return np.zeros((0, 5 * x.shape[1]))
    w = sliding_window_view(x, win, axis=0)[::hop]  # (F, C, win)
    rms = np.sqrt(np.mean(w**2, axis=-1))
    mav = np.mean(np.abs(w), axis=-1)
    d = np.diff(w, axis=-1)
    wl = np.sum(np.abs(d), axis=-1)
    zc = np.sum((w[..., :-1] * w[..., 1:] < 0) & (np.abs(d) >= thresh), axis=-1)
    ssc = np.sum((d[..., :-1] * d[..., 1:] < 0) & ((np.abs(d[..., :-1]) >= thresh)
                                                    | (np.abs(d[..., 1:]) >= thresh)), axis=-1)
    eps = 1e-6
    return np.concatenate([np.log(rms + eps), np.log(mav + eps), np.log(wl + eps),
                           zc / win, ssc / win], axis=1)


class FeatureExtractor:
    """Streaming version: push chunks, get one feature row per ``hop`` samples."""

    def __init__(self, n_channels: int, win: int = 400, hop: int = 20, thresh: float = 0.0) -> None:
        self.win, self.hop, self.thresh = win, hop, thresh
        self.buf = np.zeros((0, n_channels))
        self.since = 0  # samples since last emitted row
        self.total = 0

    def push(self, chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (rows, end_index) where end_index is the absolute sample index of each window's end."""
        chunk = np.asarray(chunk, np.float64)
        self.buf = np.concatenate([self.buf, chunk])
        first_new = self.total
        self.total += len(chunk)
        rows, ends = [], []
        # window ends at absolute indices e with (e+1) % hop == 0 and e >= win-1
        start_end = first_new + (-(first_new + 1)) % self.hop
        buf_start = self.total - len(self.buf)
        for e in range(start_end, self.total, self.hop):
            if e < self.win - 1:
                continue
            lo = e - self.win + 1 - buf_start
            rows.append(window_features(self.buf[lo : lo + self.win], self.win, self.hop, self.thresh)[0])
            ends.append(e)
        self.buf = self.buf[-self.win:]
        if not rows:
            return np.zeros((0, 5 * self.buf.shape[1])), np.zeros(0, int)
        return np.stack(rows), np.array(ends)
