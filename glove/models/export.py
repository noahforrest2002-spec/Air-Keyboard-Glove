"""Export the encoder to ONNX for fast CPU inference."""

from __future__ import annotations

from pathlib import Path

import torch

from glove.models.encoder import Encoder


def export_onnx(encoder: Encoder, path: str | Path, window_samples: int = 6000) -> Path:
    encoder.eval()
    path = Path(path)
    dummy = torch.zeros(1, encoder.cfg.in_channels, window_samples)
    torch.onnx.export(encoder, (dummy,), str(path), input_names=["emg"], output_names=["embedding"],
                      dynamic_axes={"emg": {0: "batch", 2: "samples"},
                                    "embedding": {0: "batch", 1: "frames"}},
                      opset_version=17, dynamo=False)
    return path
