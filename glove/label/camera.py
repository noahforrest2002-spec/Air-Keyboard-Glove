"""Webcam (or video file) -> MediaPipe hand landmarks, stored in a session's /camera group.

Uses MediaPipe's HandLandmarker (Tasks API) in video mode, up to two hands. The model
file is downloaded once to ~/.cache/air-keyboard-glove/. Landmarks are kept in two
slots, left and right hand, by MediaPipe's handedness label. MediaPipe assumes a
mirrored (selfie) image; for a camera looking down at a desk from in front of you,
pass ``mirror=True`` if left and right come out swapped.
"""

from __future__ import annotations

import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/latest/hand_landmarker.task")
CACHE = Path.home() / ".cache" / "air-keyboard-glove"


def model_path(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    p = CACHE / "hand_landmarker.task"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading the MediaPipe hand model to {p}")
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(p)
    return p


class HandTracker:
    def __init__(self, model: str | Path | None = None, num_hands: int = 2, mirror: bool = False,
                 min_confidence: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.mirror = mp, mirror
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path(model))),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=min_confidence, min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._last_ms = -1

    def process(self, rgb: np.ndarray, t_s: float) -> np.ndarray:
        """RGB uint8 image + timestamp -> (2, 21, 3) landmarks, NaN for a hand not seen."""
        ms = max(int(t_s * 1000), self._last_ms + 1)  # video mode needs increasing timestamps
        self._last_ms = ms
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.landmarker.detect_for_video(image, ms)
        out = np.full((2, 21, 3), np.nan)
        for lms, handed in zip(res.hand_landmarks, res.handedness):
            slot = 0 if handed[0].category_name.lower() == "left" else 1
            if self.mirror:
                slot = 1 - slot
            out[slot] = [(p.x, p.y, p.z) for p in lms]
        return out

    def close(self) -> None:
        self.landmarker.close()


@dataclass
class CameraTrack:
    t: list = field(default_factory=list)  # host seconds (time.monotonic, like the glove recorder)
    landmarks: list = field(default_factory=list)  # (2, 21, 3) per frame

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.t:
            return np.zeros(0), np.zeros((0, 2, 21, 3))
        return np.array(self.t, float), np.stack(self.landmarks)


def frames_from(source: str | int, width: int = 640) -> Iterator[tuple[float, np.ndarray]]:
    """(host time, RGB frame) from a webcam index or a video file."""
    import cv2

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise RuntimeError(f"can't open camera/video {source!r}")
    is_file = not str(source).isdigit()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    t0 = time.monotonic()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            if bgr.shape[1] > width:
                bgr = cv2.resize(bgr, (width, int(bgr.shape[0] * width / bgr.shape[1])))
            t = t0 + n / fps if is_file else time.monotonic()
            n += 1
            yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def track(source: str | int, tracker: HandTracker, stop: Callable[[float], bool] | None = None,
          on_frame: Callable[[float, np.ndarray], None] | None = None) -> CameraTrack:
    out = CameraTrack()
    for t, rgb in frames_from(source):
        lm = tracker.process(rgb, t)
        out.t.append(t)
        out.landmarks.append(lm)
        if on_frame is not None:
            on_frame(t, lm)
        if stop is not None and stop(t):
            break
    return out


# ----- storage in the session file ------------------------------------------------
def save_camera(path: str | Path, t: np.ndarray, landmarks: np.ndarray, **attrs) -> None:
    """Add (or replace) the /camera group of a session HDF5 file."""
    import h5py

    with h5py.File(path, "a") as f:
        if "camera" in f:
            del f["camera"]
        g = f.create_group("camera")
        g["t"] = np.asarray(t, float)
        g.create_dataset("landmarks", data=np.asarray(landmarks, np.float32), compression="gzip")
        g.attrs["slots"] = "left,right"
        for k, v in attrs.items():
            g.attrs[k] = v


def load_camera(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    import h5py

    with h5py.File(path, "r") as f:
        if "camera" not in f:
            raise ValueError(f"{path} has no /camera group; record one with `glove label record`")
        return f["camera/t"][()], f["camera/landmarks"][()]
