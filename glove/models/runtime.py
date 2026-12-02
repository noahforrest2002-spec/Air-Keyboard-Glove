"""Run the encoder live on a stream of raw 12-bit EMG counts.

Keeps the same filter as training (``StreamFilter``), a slow running RMS in place
of the per-window RMS used in training, and a sample buffer as long as the
encoder's receptive field. Each ``push`` returns the newest frame embeddings.
"""

from __future__ import annotations

import numpy as np
import torch

from glove.dsp.filters import StreamFilter
from glove.models.encoder import FRAME_HOP, Encoder


class StreamingEncoder:
    def __init__(self, encoder: Encoder, fs: float = 2000.0, mains_hz: float = 50.0,
                 bias: float = 2048.0, rms_tau_s: float = 10.0) -> None:
        self.encoder = encoder.eval()
        c = encoder.cfg.in_channels
        self.filter = StreamFilter(c, fs, notch_hz=mains_hz)
        self.bias = bias
        self.alpha = 1.0 / (rms_tau_s * fs)
        self.ms = None  # running mean square
        self.history = (encoder.receptive_field_frames + 1) * FRAME_HOP
        self.buf = np.zeros((0, c), np.float32)
        self._pending = 0

    @torch.no_grad()
    def push(self, counts: np.ndarray) -> np.ndarray:
        """Feed (samples, channels) raw counts; returns (new_frames, dim) embeddings."""
        y = self.filter(np.asarray(counts, float) - self.bias)
        sq = float(np.mean(y**2))
        self.ms = sq if self.ms is None else self.ms + (1 - (1 - self.alpha) ** len(y)) * (sq - self.ms)
        y = (y / (np.sqrt(self.ms) + 1e-6)).astype(np.float32)
        self.buf = np.concatenate([self.buf, y])[-self.history:]
        self._pending += len(y)
        new = self._pending // FRAME_HOP
        if new == 0:
            return np.zeros((0, self.encoder.cfg.dim), np.float32)
        self._pending -= new * FRAME_HOP
        usable = (len(self.buf) // FRAME_HOP) * FRAME_HOP
        x = torch.from_numpy(self.buf[len(self.buf) - usable:].T[None].copy())
        return self.encoder(x)[0, -new:].numpy()
