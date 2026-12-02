"""Per-user fine-tuning on top of a (pre)trained encoder.

With the encoder frozen, each labelled window of glove EMG is embedded and a small
classifier (LDA) is fitted on the embeddings. This is the 2-minute calibration path:
it needs only a few dozen labelled taps and trains in well under a second.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from glove.models.encoder import Encoder
from glove.pretrain.glovify import model_input


@torch.no_grad()
def embed_windows(encoder: Encoder, windows: list[np.ndarray], warmup: int = 500,
                  mains_hz: float = 50.0, last_frames: int = 10) -> np.ndarray:
    """Raw 12-bit count windows (samples, 8) -> one embedding each (mean of the last frames)."""
    encoder.eval()
    out = []
    for w in windows:
        x = model_input(np.asarray(w), warmup=warmup, mains_hz=mains_hz)
        h = encoder(torch.from_numpy(x.T[None]))[0]
        out.append(h[-last_frames:].mean(0).numpy())
    return np.stack(out)


class TapClassifier:
    """Frozen encoder + LDA over embeddings."""

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def fit(self, windows: list[np.ndarray], labels: list[int]) -> TapClassifier:
        self.lda.fit(embed_windows(self.encoder, windows), labels)
        return self

    def predict(self, windows: list[np.ndarray]) -> np.ndarray:
        return self.lda.predict(embed_windows(self.encoder, windows))

    def score(self, windows: list[np.ndarray], labels: list[int]) -> float:
        return float(np.mean(self.predict(windows) == np.asarray(labels)))


def finetune(encoder: Encoder, windows: list[np.ndarray], labels: list[int]) -> TapClassifier:
    return TapClassifier(encoder).fit(windows, labels)
