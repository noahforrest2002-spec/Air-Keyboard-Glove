"""Air keyboard: which key a finger pressed, from its curl and angle at the moment of the press.

The EMG says *that* a finger pressed (``GestureDetector``). Where it was pointing says
*which* key: reaching forward to the top row uncurls the finger and lowers its pitch,
curling in reaches the bottom row, and tilting sideways picks the inner or outer
column. Per press we measure:

- curl: the string-reel pot for that finger, 0 open .. 1 fist (via the profile)
- pitch: finger IMU angle in the bend direction, atan2(ax, az), minus the flat-hand value
- tilt: sideways finger angle, atan2(ay, az), minus the flat-hand value

``AirKeyModel`` holds a Gaussian per key over those features (fitted in calibration)
and turns each press into a probability for every key, which word correction uses.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HANDS = {"L": 0, "R": 1}
DEFAULT_LAYOUT = Path(__file__).with_name("air_layout.yaml")

# Simulated reach for each row and column (used by the simulator scripts below).
ROW_CURL = {"top": 0.5, "home": 0.7, "bottom": 0.9}
COL_SPREAD = {"home": 0.0, "inner": 0.35, "outer": -0.35}  # radians, + = towards the other hand
SEPARATORS = {"space", "enter"}


@dataclass(frozen=True)
class KeyPos:
    key: str
    hand: int  # 0 left, 1 right
    finger: int
    row: str
    col: str

    @property
    def char(self) -> str:
        """What the key types (space_l and space both type a space)."""
        return "space" if self.key.startswith("space") else self.key


def load_layout(path: str | Path | None = None) -> dict[str, KeyPos]:
    raw = yaml.safe_load(Path(path or DEFAULT_LAYOUT).read_text())
    layout = {}
    seen = set()
    for key, (hand, finger, row, col) in raw.items():
        key = str(key)
        if hand not in HANDS or finger not in FINGERS or row not in ROW_CURL or col not in COL_SPREAD:
            raise ValueError(f"air layout: bad entry for {key!r}: {[hand, finger, row, col]}")
        pos = (hand, finger, row, col)
        if pos in seen:
            raise ValueError(f"air layout: two keys at {pos}")
        seen.add(pos)
        layout[key] = KeyPos(key, HANDS[hand], FINGERS.index(finger), row, col)
    letters = {k for k in layout if len(k) == 1 and k.isalpha()}
    if letters != set("abcdefghijklmnopqrstuvwxyz"):
        raise ValueError(f"air layout must cover a-z; missing {sorted(set('abcdefghijklmnopqrstuvwxyz') - letters)}")
    return layout


def keys_for(layout: dict[str, KeyPos], hand: int, finger: int) -> list[KeyPos]:
    return [p for p in layout.values() if p.hand == hand and p.finger == finger]


# ----- features --------------------------------------------------------------
def imu_angles(finger_imu: np.ndarray, offset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(n, 6) raw accel+gyro per finger IMU (index..pinky) -> (pitch, tilt) radians, minus flat values."""
    a = np.asarray(finger_imu, float)
    pitch = np.arctan2(a[:, 0], a[:, 2])
    tilt = np.arctan2(a[:, 1], a[:, 2])
    if offset is not None:
        o = np.asarray(offset, float)
        pitch = pitch - np.arctan2(o[:, 0], o[:, 2])
        tilt = tilt - np.arctan2(o[:, 1], o[:, 2])
    return pitch, tilt


@dataclass
class PoseHistory:
    """The last couple of seconds of finger curl and IMU angles for one hand."""

    seconds: float = 2.0
    curl: deque = field(default_factory=deque)  # (t, (5,) curl)
    angles: deque = field(default_factory=deque)  # (t, (4,) pitch, (4,) tilt)

    def add_bend(self, t: float, curl: np.ndarray | None) -> None:
        if curl is not None:
            self.curl.append((t, np.asarray(curl, float)))
            while self.curl and self.curl[0][0] < t - self.seconds:
                self.curl.popleft()

    def add_imu(self, t: float, pitch: np.ndarray, tilt: np.ndarray) -> None:
        self.angles.append((t, pitch, tilt))
        while self.angles and self.angles[0][0] < t - self.seconds:
            self.angles.popleft()

    def features(self, t0: float, finger: int, before: float = 0.05, after: float = 0.2) -> np.ndarray | None:
        """[curl, pitch, tilt] at the deepest point of the press that started at ``t0``."""
        win = [(t, c[finger]) for t, c in self.curl if t0 - before <= t <= t0 + after]
        if not win:
            return None
        t_peak, curl = max(win, key=lambda tc: tc[1])
        if finger == 0:  # the thumb has no IMU
            return np.array([curl, 0.0, 0.0])
        if not self.angles:
            return np.array([curl, 0.0, 0.0])
        _, pitch, tilt = min(self.angles, key=lambda a: abs(a[0] - t_peak))
        return np.array([curl, pitch[finger - 1], tilt[finger - 1]])


# ----- model -----------------------------------------------------------------
@dataclass
class Keystroke:
    """One press, with the log-likelihood of every key in the layout."""

    t: float
    hand: int
    finger: int
    loglik: dict[str, float]

    @property
    def best(self) -> str:
        return max(self.loglik, key=self.loglik.get)


@dataclass
class AirKeyModel:
    hand: int
    means: dict[str, np.ndarray] = field(default_factory=dict)
    covs: dict[str, np.ndarray] = field(default_factory=dict)
    other_finger_loglik: float = -8.0  # a press read on the wrong finger is possible but rare
    same_finger_floor: float = -6.0  # never rule out a neighbouring key on the same finger

    def fit(self, samples: dict[str, list[np.ndarray]], layout: dict[str, KeyPos], shrink: float = 0.3,
            floor: tuple[float, float, float] = (0.03, 0.03, 0.03)) -> AirKeyModel:
        """``samples``: key -> feature vectors from calibration. Covariances are shrunk
        towards the pooled covariance of that finger's keys, with a floor."""
        for finger in range(5):
            keys = [p.key for p in keys_for(layout, self.hand, finger) if p.key in samples]
            if not keys:
                continue
            pooled = np.cov(np.concatenate([np.array(samples[k]) - np.mean(samples[k], 0) for k in keys]).T) \
                if sum(len(samples[k]) for k in keys) > 3 else np.eye(3) * 0.01
            for k in keys:
                x = np.array(samples[k])
                self.means[k] = x.mean(0)
                own = np.cov(x.T) if len(x) > 2 else pooled
                c = (1 - shrink) * own + shrink * pooled
                self.covs[k] = c + np.diag(np.square(floor))
        return self

    def loglik(self, finger: int, x: np.ndarray, layout: dict[str, KeyPos]) -> dict[str, float]:
        out = {}
        for p in layout.values():
            if p.hand != self.hand or p.finger != finger or p.key not in self.means:
                continue
            d = x - self.means[p.key]
            c = self.covs[p.key]
            out[p.key] = float(-0.5 * (d @ np.linalg.solve(c, d) + np.log(np.linalg.det(c))))
        return out

    def keystroke(self, t: float, finger: int, x: np.ndarray, layout: dict[str, KeyPos]) -> Keystroke:
        ll = self.loglik(finger, x, layout)
        if ll:
            top = max(ll.values())
            # best key = 0; Gaussians are overconfident far from the mean, so floor them
            ll = {k: max(v - top, self.same_finger_floor) for k, v in ll.items()}
        full = {p.key: ll.get(p.key, self.other_finger_loglik) for p in layout.values()}
        return Keystroke(t, self.hand, finger, full)


# ----- live tracker ------------------------------------------------------------
class AirKeyTracker:
    """Per hand: keeps the pose history and turns finger presses into keystrokes."""

    def __init__(self, model: AirKeyModel, layout: dict[str, KeyPos], curl_fn, imu_offset=None) -> None:
        self.model, self.layout, self.curl_fn, self.imu_offset = model, layout, curl_fn, imu_offset
        self.history = PoseHistory()

    def add(self, t: float, bend=None, finger_imu=None) -> None:
        if bend is not None:
            self.history.add_bend(t, self.curl_fn(bend))
        if finger_imu is not None:
            self.history.add_imu(t, *imu_angles(finger_imu, self.imu_offset))

    def press(self, t0: float, finger: int) -> Keystroke | None:
        x = self.history.features(t0, finger)
        if x is None:
            return None
        if finger == 0:  # thumb = space on either hand
            return Keystroke(t0, self.model.hand, 0, {p.key: (0.0 if p.char == "space" else -8.0)
                                                      for p in self.layout.values()})
        return self.model.keystroke(t0, finger, x, self.layout)


# ----- simulator scripting -----------------------------------------------------
def air_action(t: float, pos: KeyPos, rng: np.random.Generator, pose_noise: float = 0.05,
               dur: float = 0.15):
    """A simulator press reaching for ``pos``, with natural scatter in curl and angle."""
    from glove.transport.sim import Action

    curl = ROW_CURL[pos.row] + rng.normal(0, pose_noise)
    sign = 1.0 if pos.hand == 0 else -1.0  # "inner" points towards the other hand
    spread = sign * COL_SPREAD[pos.col] + rng.normal(0, 1.5 * pose_noise)
    return Action(t, "press", (pos.finger,), dur, curl=float(np.clip(curl, 0.25, 1.0)),
                  spread=float(spread), label=pos.key)


def script_for_air_text(text: str, layout: dict[str, KeyPos] | None = None, start: float = 1.0,
                        gap: float = 0.4, pose_noise: float = 0.05, seed: int = 0,
                        hold: float = 0.15) -> dict[int, list]:
    """Simulator actions (per hand) that air-type ``text``. Spaces use the right thumb."""
    layout = layout or load_layout()
    rng = np.random.default_rng(seed)
    names = {" ": "space", "\n": "enter"}
    out: dict[int, list] = {0: [], 1: []}
    t = start
    for ch in text.lower():
        key = names.get(ch, ch)
        if key not in layout:
            raise ValueError(f"no air key for {ch!r}")
        pos = layout[key]
        out[pos.hand].append(air_action(t, pos, rng, pose_noise, hold))
        t += gap
    return out
