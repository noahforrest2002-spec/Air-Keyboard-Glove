"""A simulated webcam: renders a simulated glove's finger curl as MediaPipe-style landmarks.

Turn on ``glove.curl_log = []`` before running the glove (it needs a slow sensor such as
"bend" so curl is updated), then ``render`` the log. Frame times are on the glove's clock
plus ``latency_s`` (a real webcam delivers each frame a little after it was exposed).
"""

from __future__ import annotations

import numpy as np

from glove.label.landmarks import KNUCKLES, MIDDLE_KNUCKLE, TIPS, WRIST

SCALE = 0.2  # wrist to middle knuckle, in normalised image units


def _hand_pose(curl: np.ndarray, cx: float) -> np.ndarray:
    lm = np.full((21, 3), np.nan)
    lm[:, 2] = 0.0
    lm[WRIST, :2] = (cx, 0.75)
    for f, (k, tip) in enumerate(zip(KNUCKLES, TIPS)):
        x = cx + (f - 2) * 0.05
        lm[k, :2] = (x, 0.55)
        lm[tip, :2] = (x, 0.55 + SCALE * (0.1 + 0.6 * curl[f]))  # curling pushes the tip down
        for j in range(k + 1, tip):  # joints in between, for completeness
            frac = (j - k) / (tip - k)
            lm[j, :2] = lm[k, :2] * (1 - frac) + lm[tip, :2] * frac
    lm[1, :2] = (cx - 0.08, 0.68)
    lm[MIDDLE_KNUCKLE, :2] = (cx, 0.55)
    return lm


def render(curl_log: list, hand: int, fps: float = 30.0, latency_s: float = 0.06, noise: float = 0.003,
           drop_p: float = 0.03, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """-> (t (N,), landmarks (N, 2, 21, 3)) with only ``hand``'s slot filled."""
    rng = np.random.default_rng(seed)
    ts = np.array([t for t, _ in curl_log])
    curls = np.array([c for _, c in curl_log])
    frames_t = np.arange(ts[0], ts[-1], 1.0 / fps)
    lms = np.full((len(frames_t), 2, 21, 3), np.nan)
    cx = 0.3 if hand == 0 else 0.7
    for i, tf in enumerate(frames_t):
        if rng.random() < drop_p:
            continue  # hand not found in this frame
        c = np.array([np.interp(tf, ts, curls[:, f]) for f in range(5)])
        lm = _hand_pose(c, cx)
        lm[:, :2] += rng.normal(0, noise, (21, 2))
        lms[i, hand] = lm
    return frames_t + latency_s, lms
