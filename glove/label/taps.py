"""Find finger taps in fingertip tracks.

Per finger: the fingertip's depth below its knuckle (``landmarks.finger_heights``) is
gap-filled, smoothed and differentiated. A tap is a downward-velocity peak above
``v_down`` that travels at least ``min_travel`` before stopping. Its onset is where the
descent began (velocity first above ``onset_frac`` of the peak) and its contact where
it stopped (velocity back below ``stop_frac`` of the peak).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from glove.label.landmarks import FINGERS, HAND_SLOTS, finger_heights


@dataclass
class TapParams:
    smooth_s: float = 0.05  # moving-average window
    v_down: float = 2.0  # hand sizes per second
    min_travel: float = 0.08  # hand sizes
    refractory_s: float = 0.15
    onset_frac: float = 0.2
    stop_frac: float = 0.2
    max_gap_s: float = 0.15  # longer tracking gaps are not bridged

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Tap:
    t: float  # onset (start of the descent), seconds on the camera's clock
    contact: float  # when the fingertip stopped
    hand: int  # 0 left, 1 right
    finger: int
    travel: float

    @property
    def label(self) -> str:
        return FINGERS[self.finger]


def _fill_gaps(t: np.ndarray, x: np.ndarray, max_gap_s: float) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    y = np.interp(t, t[ok], x[ok])
    # leave long gaps as NaN
    idx = np.nonzero(ok)[0]
    for a, b in pairwise(idx):
        if t[b] - t[a] > max_gap_s:
            y[a + 1 : b] = np.nan
    y[: idx[0]] = np.nan
    y[idx[-1] + 1 :] = np.nan
    return y


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    filled = np.where(np.isfinite(x), x, 0.0)
    w = np.convolve(np.isfinite(x).astype(float), k, mode="same")
    out = np.convolve(filled, k, mode="same") / np.where(w > 0, w, np.nan)
    return np.where(np.isfinite(x), out, np.nan)


def detect_hand(t: np.ndarray, lm: np.ndarray, hand: int, p: TapParams | None = None) -> list[Tap]:
    """Taps for one hand: ``t`` (N,) seconds, ``lm`` (N, 21, 3) landmarks (NaN where not seen)."""
    p = p or TapParams()
    t = np.asarray(t, float)
    if len(t) < 5:
        return []
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    heights = finger_heights(lm)
    out = []
    for f in range(5):
        h = _smooth(_fill_gaps(t, heights[:, f], p.max_gap_s), max(1, round(p.smooth_s * fps)))
        v = np.gradient(np.where(np.isfinite(h), h, 0.0), t)
        v[~np.isfinite(h)] = 0.0
        peaks, _ = find_peaks(v, height=p.v_down, distance=max(1, round(p.refractory_s * fps)))
        for pk in peaks:
            a = pk
            while a > 0 and v[a - 1] > p.onset_frac * v[pk]:
                a -= 1
            b = pk
            while b < len(v) - 1 and v[b + 1] > p.stop_frac * v[pk]:
                b += 1
            travel = h[b] - h[a]
            if np.isfinite(travel) and travel >= p.min_travel:
                out.append(Tap(float(t[a]), float(t[b]), hand, f, float(travel)))
    return sorted(out, key=lambda tap: tap.t)


def detect(t: np.ndarray, landmarks: np.ndarray, p: TapParams | None = None) -> list[Tap]:
    """``landmarks`` (N, 2, 21, 3), slot 0 = left hand, slot 1 = right hand."""
    taps = []
    for hand in range(len(HAND_SLOTS)):
        if np.isfinite(landmarks[:, hand, 0, 0]).sum() >= 5:
            taps += detect_hand(t, landmarks[:, hand], hand, p)
    return sorted(taps, key=lambda tap: tap.t)
