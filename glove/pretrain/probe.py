"""Linear probe: how well do frozen encoder features predict hand pose for unseen users?

Fits ridge regression from per-frame embeddings to emg2pose joint angles on
training users, then reports R^2 on held-out users. Comparing a pretrained
encoder with a randomly initialised one shows whether pretraining helped.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import Ridge

from glove.models.encoder import Encoder
from glove.pretrain.batches import make_batch
from glove.pretrain.datasets import Emg2Pose
from glove.pretrain.glovify import GlovifyConfig

EVAL_GLOVIFY = GlovifyConfig(rotate=False, mirror_p=0.0, dropout_p=0.0)


@torch.no_grad()
def embed(encoder: Encoder, src: Emg2Pose, split: str, n_windows: int, seed: int,
          window_s: float = 4.0, skip_frames: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings and joint angles for random windows, skipping each window's first
    ``skip_frames`` frames (the encoder has no history there yet)."""
    encoder.eval()
    rng = np.random.default_rng(seed)
    feats, targets = [], []
    for _ in range(n_windows // 8):
        b = make_batch(src, rng, 8, window_s=window_s, split=split, glovify_cfg=EVAL_GLOVIFY)
        h = encoder(b.x[0])[:, skip_frames:]
        feats.append(h.reshape(-1, h.shape[-1]).numpy())
        targets.append(b.pose[:, skip_frames:].reshape(-1, b.pose.shape[-1]).numpy())
    return np.concatenate(feats), np.concatenate(targets)


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = ((y - pred) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0) + 1e-9
    return float(np.mean(1 - ss_res / ss_tot))


def pose_probe(encoder: Encoder, src: Emg2Pose, n_windows: int = 64, alpha: float = 10.0,
               seed: int = 0) -> dict[str, float]:
    xtr, ytr = embed(encoder, src, "train", n_windows, seed)
    xva, yva = embed(encoder, src, "val", n_windows, seed + 1)
    model = Ridge(alpha=alpha).fit(xtr, ytr)
    return {"train_r2": r2(ytr, model.predict(xtr)), "heldout_user_r2": r2(yva, model.predict(xva)),
            "train_frames": len(xtr), "heldout_frames": len(xva)}


def load_encoder(path: str | None) -> Encoder:
    """Encoder from ``encoder.pt`` / ``last.pt``, or a random one if ``path`` is None."""
    from glove.models.encoder import EncoderConfig

    if path is None:
        torch.manual_seed(0)
        return Encoder(EncoderConfig())
    state = torch.load(path, map_location="cpu", weights_only=False)
    enc = Encoder(EncoderConfig(**_tuple_dilations(state["encoder_config"])))
    if "encoder" in state:
        enc.load_state_dict(state["encoder"])
    else:
        enc.load_state_dict({k.removeprefix("encoder."): v for k, v in state["model"].items()
                             if k.startswith("encoder.")})
    return enc


def _tuple_dilations(cfg: dict) -> dict:
    return {**cfg, "dilations": tuple(cfg["dilations"])}
