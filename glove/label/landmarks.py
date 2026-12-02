"""MediaPipe hand landmark indices and the per-finger height signal the tap detector uses."""

from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WRIST = 0
TIPS = (4, 8, 12, 16, 20)
KNUCKLES = (2, 5, 9, 13, 17)  # thumb MCP is landmark 2; the others are the finger MCPs
MIDDLE_KNUCKLE = 9
HAND_SLOTS = ("left", "right")  # /camera/landmarks[:, 0] = left hand, [:, 1] = right hand


def finger_heights(lm: np.ndarray) -> np.ndarray:
    """(N, 21, 3) normalised image landmarks for one hand -> (N, 5) fingertip depth.

    Image y grows downwards, so a fingertip moving down (a tap) makes the value grow.
    Measured from each finger's own knuckle and divided by the hand's size (wrist to
    middle knuckle), so moving the hand or the camera distance doesn't change it.
    """
    lm = np.asarray(lm, float)
    scale = np.linalg.norm(lm[:, MIDDLE_KNUCKLE, :2] - lm[:, WRIST, :2], axis=1)
    scale = np.where(scale > 1e-6, scale, np.nan)
    tips = lm[:, list(TIPS), 1]
    knuckles = lm[:, list(KNUCKLES), 1]
    return (tips - knuckles) / scale[:, None]
