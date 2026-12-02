"""Causal temporal-convolution encoder for 8-channel glove EMG.

Input: (batch, 8, samples) at 2 kHz, already filtered and normalised by
``glove.pretrain.glovify.model_input``. Output: (batch, frames, dim) at 100 Hz.
Every layer is causal, so the same weights run live on a stream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

FRAME_HOP = 20  # samples per output frame: 2 kHz -> 100 Hz


@dataclass
class EncoderConfig:
    in_channels: int = 8
    dim: int = 128
    frontend_kernel: int = 40
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    kernel: int = 3
    dropout: float = 0.1


class CausalConv1d(nn.Conv1d):
    def __init__(self, cin: int, cout: int, kernel: int, dilation: int = 1, stride: int = 1) -> None:
        super().__init__(cin, cout, kernel, stride=stride, dilation=dilation)
        self.left_pad = (kernel - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(nn.functional.pad(x, (self.left_pad, 0)))


class ChannelNorm(nn.Module):
    """LayerNorm over channels at each time step. Unlike GroupNorm/BatchNorm over
    time, it never looks at other frames, so the encoder stays causal."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, dim: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(dim, dim, kernel, dilation)
        self.conv2 = CausalConv1d(dim, dim, kernel, dilation)
        self.norm1 = ChannelNorm(dim)
        self.norm2 = ChannelNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(nn.functional.gelu(self.norm1(self.conv1(x))))
        y = self.drop(nn.functional.gelu(self.norm2(self.conv2(y))))
        return x + y


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EncoderConfig()
        c = self.cfg
        # Strided causal front end: each output frame sees the last 20 ms of samples.
        self.frontend = CausalConv1d(c.in_channels, c.dim, c.frontend_kernel, stride=FRAME_HOP)
        self.blocks = nn.Sequential(*[Block(c.dim, c.kernel, d, c.dropout) for d in c.dilations])
        self.out_norm = nn.LayerNorm(c.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, T // 20, dim)."""
        h = self.blocks(nn.functional.gelu(self.frontend(x)))
        return self.out_norm(h.transpose(1, 2))

    @property
    def receptive_field_frames(self) -> int:
        return 1 + sum(2 * (self.cfg.kernel - 1) * d for d in self.cfg.dilations)

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def frames_for(n_samples: int) -> int:
    return n_samples // FRAME_HOP
