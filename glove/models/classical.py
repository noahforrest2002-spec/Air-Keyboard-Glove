"""Per-finger tap decoder from classic EMG features (no pretraining needed).

Gives P(finger active) for each of the 5 fingers every 10 ms, so chords
(several fingers at once) come out naturally. Training windows are labelled
from press onsets: ``truth`` events (simulator) or ``onset`` events
(calibration cues snapped to the actual EMG onset).

Models:
- ``nnls`` (default): EMG power from different muscles roughly adds up, so each
  finger's power pattern across the channels is learned, and live power is split
  into non-negative finger activations. Works for chords never seen in calibration.
- ``lda`` / ``rf``: one classifier per finger on all features. Better when the
  additivity assumption fails, but only for chords that were in the training data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from glove.dsp.features import FeatureExtractor, window_features
from glove.dsp.filters import StreamFilter, remove_bias

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
LABEL_KINDS = ("truth", "onset", "camera")


@dataclass
class DecoderConfig:
    fs: float = 2000.0
    win: int = 200  # 100 ms
    hop: int = 20  # 10 ms
    mains_hz: float = 50.0
    active_after_s: tuple[float, float] = (0.02, 0.12)  # window ends in this span after onset = active
    rest_gap_s: float = 0.4  # windows this far from any press = rest
    bias: float = 2048.0


def parse_fingers(label: str) -> tuple[int, ...]:
    return tuple(FINGERS.index(p) for p in label.split("+") if p in FINGERS)


def label_windows(ends_s: np.ndarray, presses: list[tuple[float, tuple[int, ...]]], cfg: DecoderConfig
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Multi-hot (F, 5) labels and a keep mask for windows ending at ``ends_s``."""
    y = np.zeros((len(ends_s), 5), np.int64)
    near = np.zeros(len(ends_s), bool)
    lo, hi = cfg.active_after_s
    for t, fingers in presses:
        d = ends_s - t
        active = (d >= lo) & (d <= hi)
        for f in fingers:
            y[active, f] = 1
        near |= (d > -cfg.rest_gap_s) & (d < hi + cfg.rest_gap_s)
    keep = (y.sum(1) > 0) | ~near
    return y, keep


@dataclass
class TapDecoder:
    cfg: DecoderConfig = field(default_factory=DecoderConfig)
    model_kind: str = "nnls"
    n_channels: int = 0
    models: list = field(default_factory=list)  # one per finger; None if never seen active
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    patterns: np.ndarray | None = None  # nnls: (5, C) power per unit activation
    rest_power: np.ndarray | None = None  # nnls: (C,)
    scale: np.ndarray | None = None  # nnls: typical activation of each finger when pressed

    def _make(self):
        if self.model_kind == "rf":
            from sklearn.ensemble import RandomForestClassifier

            return RandomForestClassifier(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=0)
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    # ----- training ----------------------------------------------------------
    def features(self, counts: np.ndarray) -> np.ndarray:
        filt = StreamFilter(counts.shape[1], self.cfg.fs, notch_hz=self.cfg.mains_hz)
        return window_features(filt.apply(remove_bias(counts, self.cfg.bias)), self.cfg.win, self.cfg.hop)

    def dataset(self, counts: np.ndarray, t: np.ndarray, presses) -> tuple[np.ndarray, np.ndarray]:
        x = self.features(counts)
        ends = t[self.cfg.win - 1 :: self.cfg.hop][: len(x)]
        y, keep = label_windows(ends, presses, self.cfg)
        return x[keep], y[keep]

    def fit(self, x: np.ndarray, y: np.ndarray) -> TapDecoder:
        self.n_channels = x.shape[1] // 5
        if self.model_kind == "nnls":
            return self._fit_nnls(x, y)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        xs = (x - self.mean) / self.std
        self.models = []
        for f in range(5):
            if y[:, f].sum() < 3:
                self.models.append(None)
                continue
            self.models.append(self._make().fit(xs, y[:, f]))
        return self

    def fit_sessions(self, sessions) -> TapDecoder:
        xs, ys = zip(*(self.session_dataset(s, h) for s in sessions for h in s.hands))
        return self.fit(np.concatenate(xs), np.concatenate(ys))

    def session_dataset(self, session, hand: int) -> tuple[np.ndarray, np.ndarray]:
        hd = session.hands[hand]
        presses = presses_from_events(session, hand)
        return self.dataset(hd.emg, hd.sample_times(session.fs), presses)

    def _power(self, x: np.ndarray) -> np.ndarray:
        return np.exp(2 * x[:, : self.n_channels])  # features start with log RMS per channel

    def _fit_nnls(self, x: np.ndarray, y: np.ndarray) -> TapDecoder:
        power = self._power(x)
        rest = y.sum(1) == 0
        self.rest_power = np.median(power[rest], 0) if rest.any() else np.zeros(self.n_channels)
        active = ~rest
        a, *_ = np.linalg.lstsq(y[active].astype(float), power[active] - self.rest_power, rcond=None)
        self.patterns = np.clip(a, 0, None)
        missing = y.sum(0) < 3
        self.patterns[missing] = 0.0
        acts = self._activations(x)
        self.scale = np.array([np.median(acts[y[:, f] == 1, f]) if not missing[f] else 1.0
                               for f in range(5)])
        self.scale = np.where(self.scale > 0, self.scale, 1.0)
        self.models = [None if m else "nnls" for m in missing]
        return self

    def _activations(self, x: np.ndarray) -> np.ndarray:
        from scipy.optimize import nnls

        excess = np.clip(self._power(x) - self.rest_power, 0, None)
        used = np.nonzero(self.patterns.sum(1) > 0)[0]
        out = np.zeros((len(x), 5))
        a = self.patterns[used].T
        for i, b in enumerate(excess):
            out[i, used] = nnls(a, b)[0]
        return out

    # ----- inference ---------------------------------------------------------
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(F, 5*C) features -> (F, 5) P(finger active)."""
        if self.model_kind == "nnls":
            ratio = self._activations(x) / self.scale
            return 1 / (1 + np.exp(-(ratio - 0.35) / 0.08))
        xs = (x - self.mean) / self.std
        out = np.zeros((len(x), 5))
        for f, m in enumerate(self.models):
            if m is not None:
                out[:, f] = m.predict_proba(xs)[:, 1]
        return out

    def stream(self) -> LiveDecoder:
        return LiveDecoder(self)

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> TapDecoder:
        import joblib

        return joblib.load(path)


def presses_from_events(session, hand: int) -> list[tuple[float, tuple[int, ...]]]:
    out = []
    for kind in LABEL_KINDS:
        for e in session.events_of(kind, hand):
            fingers = parse_fingers(e["label"])
            if fingers:
                out.append((e["t"], fingers))
    return sorted(out)


class LiveDecoder:
    """Streaming: push raw counts with the time of their first sample, get probabilities."""

    def __init__(self, dec: TapDecoder) -> None:
        self.dec = dec
        c = dec.cfg
        self.filter = StreamFilter(dec.n_channels, c.fs, notch_hz=c.mains_hz)
        self.feat = FeatureExtractor(dec.n_channels, c.win, c.hop)
        self.t_start: float | None = None

    def push(self, counts: np.ndarray, t0: float) -> list[tuple[float, np.ndarray]]:
        if self.t_start is None:
            self.t_start = t0
        y = self.filter(remove_bias(counts, self.dec.cfg.bias))
        rows, ends = self.feat.push(y)
        if not len(rows):
            return []
        probs = self.dec.predict_proba(rows)
        return [(self.t_start + e / self.dec.cfg.fs, p) for e, p in zip(ends, probs)]
