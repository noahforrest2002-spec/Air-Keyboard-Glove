"""Task heads on top of the shared encoder."""

from __future__ import annotations

import torch
from torch import nn

from glove.models.encoder import FRAME_HOP


class ReconHead(nn.Module):
    """Self-supervised: predict each channel's log-RMS envelope in masked frames."""

    def __init__(self, dim: int, channels: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, channels)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)


class PoseHead(nn.Module):
    def __init__(self, dim: int, n_joints: int = 20) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, n_joints))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)


class KeysHead(nn.Module):
    """CTC over characters, from both hands' embeddings concatenated."""

    def __init__(self, dim: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, vocab_size + 1))

    def forward(self, h_left: torch.Tensor, h_right: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([h_left, h_right], dim=-1)).log_softmax(-1)


class GestureHead(nn.Module):
    def __init__(self, dim: int, n_classes: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, n_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)


def frame_envelope(x: torch.Tensor) -> torch.Tensor:
    """(B, C, T) -> (B, T // 20, C) log RMS per 10 ms frame."""
    b, c, t = x.shape
    f = t // FRAME_HOP
    frames = x[:, :, : f * FRAME_HOP].reshape(b, c, f, FRAME_HOP)
    return torch.log(frames.pow(2).mean(-1) + 1e-4).transpose(1, 2)


def mask_frames(x: torch.Tensor, rng: torch.Generator, ratio: float = 0.15, span: int = 5
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero random spans of frames in the input. Returns (masked x, frame mask (B, F))."""
    b, _, t = x.shape
    f = t // FRAME_HOP
    mask = torch.zeros(b, f, dtype=torch.bool)
    n_spans = max(1, int(ratio * f / span))
    starts = torch.randint(0, max(1, f - span), (b, n_spans), generator=rng)
    for i in range(span):
        mask.scatter_(1, (starts + i).clamp(max=f - 1), True)
    sample_mask = mask.repeat_interleave(FRAME_HOP, dim=1)
    sample_mask = nn.functional.pad(sample_mask, (0, t - sample_mask.shape[1]))
    return x.masked_fill(sample_mask[:, None, :], 0.0), mask
