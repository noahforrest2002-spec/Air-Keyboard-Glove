"""Turn dataset windows into glove-like training batches."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from glove.models.encoder import FRAME_HOP
from glove.pretrain.datasets import Source
from glove.pretrain.datasets.emg2qwerty import VOCAB
from glove.pretrain.glovify import TARGET_FS, GlovifyConfig, glovify

CHAR_TO_ID = {c: i + 1 for i, c in enumerate(VOCAB)}  # 0 is the CTC blank


@dataclass
class Batch:
    source: str
    task: str
    x: list[torch.Tensor]  # one (B, 8, T) tensor per hand
    pose: torch.Tensor | None = None  # (B, F, 20)
    gesture: torch.Tensor | None = None  # (B, F) long
    targets: torch.Tensor | None = None  # concatenated CTC targets
    target_lengths: torch.Tensor | None = None
    text: list[str] = field(default_factory=list)

    def to(self, device: torch.device) -> Batch:
        mv = lambda t: None if t is None else t.to(device, non_blocking=True)
        return Batch(self.source, self.task, [t.to(device, non_blocking=True) for t in self.x],
                     mv(self.pose), mv(self.gesture), mv(self.targets), mv(self.target_lengths),
                     self.text)


def frame_ends(n_frames: int) -> np.ndarray:
    return np.arange(1, n_frames + 1) * FRAME_HOP - 1


def make_batch(
    source: Source,
    rng: np.random.Generator,
    batch_size: int,
    window_s: float = 4.0,
    warmup_s: float = 0.25,
    split: str = "train",
    glovify_cfg: GlovifyConfig | None = None,
) -> Batch:
    n = int(window_s * TARGET_FS)
    warm = int(warmup_s * TARGET_FS)
    n_frames = n // FRAME_HOP
    ends = frame_ends(n_frames)
    xs: list[list[np.ndarray]] = []
    poses, gestures, texts = [], [], []
    for _ in range(batch_size):
        src_n = n + warm
        s = source.random_window(rng, src_n, split)
        if abs(s.fs - TARGET_FS) >= 1.0:
            raise ValueError(f"{source.name}: expected 2 kHz data, got {s.fs}")
        hands = []
        for emg in s.emg:
            _, model_in = glovify(emg, s.fs, rng, glovify_cfg, warmup=warm)
            hands.append(model_in.T)  # (8, n)
        xs.append(hands)
        if s.pose is not None:
            poses.append(s.pose[warm:][ends])
        if s.gesture is not None:
            gestures.append(s.gesture[warm:][ends])
        if s.text is not None:
            texts.append(s.text)

    n_hands = len(xs[0])
    x = [torch.from_numpy(np.stack([h[i] for h in xs])) for i in range(n_hands)]
    b = Batch(source.name, source.task, x, text=texts)
    if poses:
        b.pose = torch.from_numpy(np.stack(poses).astype(np.float32))
    if gestures:
        b.gesture = torch.from_numpy(np.stack(gestures).astype(np.int64))
    if source.task == "keys":
        ids = [[CHAR_TO_ID[c] for c in t if c in CHAR_TO_ID][:n_frames] for t in texts]
        b.targets = torch.tensor([i for seq in ids for i in seq], dtype=torch.long)
        b.target_lengths = torch.tensor([len(seq) for seq in ids], dtype=torch.long)
    return b


class BatchStream(torch.utils.data.IterableDataset):
    """Endless batches from one source; each DataLoader worker gets its own RNG."""

    def __init__(self, source: Source, batch_size: int, seed: int, split: str = "train", **kw) -> None:
        self.source, self.batch_size, self.seed, self.split, self.kw = source, batch_size, seed, split, kw

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            yield make_batch(self.source, rng, self.batch_size, split=self.split, **self.kw)
