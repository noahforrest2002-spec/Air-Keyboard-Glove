from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np


def split_for_user(user: str, val_fraction: float = 0.1) -> str:
    """Deterministic held-out-user split for datasets without official splits."""
    return "val" if (zlib.crc32(str(user).encode()) % 1000) < val_fraction * 1000 else "train"


@dataclass
class Recording:
    path: Path
    user: str
    split: str  # "train" | "val" | "test"
    fs: float
    n_samples: int
    intervals: list[tuple[int, int]] = field(default_factory=list)  # usable [start, end) samples
    meta: dict = field(default_factory=dict)

    def usable(self) -> list[tuple[int, int]]:
        return self.intervals or [(0, self.n_samples)]


@dataclass
class Sample:
    emg: list[np.ndarray]  # one (n, channels) float array per hand
    fs: float
    task: str  # "pose" | "keys" | "gesture" | "unlabelled"
    pose: np.ndarray | None = None  # (n, 20) joint angles, radians
    gesture: np.ndarray | None = None  # (n,) int class per sample, 0 = none/rest
    text: str | None = None  # characters typed inside the window
    source: str = ""
    user: str = ""


class Source:
    """A dataset on disk. Subclasses implement ``discover`` and ``read``."""

    name: ClassVar[str] = ""
    task: ClassVar[str] = "unlabelled"
    n_classes: ClassVar[int] = 0  # for gesture sources, including class 0
    ring_channels: ClassVar[int] = 16  # channels arranged around the limb, in order

    def __init__(
        self,
        root: str | Path,
        val_fraction: float = 0.1,
        val_users: list[str] | None = None,
    ) -> None:
        """``val_users`` overrides the dataset's own split: those users are held out
        for validation and every other user is used for training."""
        self.root = Path(root)
        self.val_fraction = val_fraction
        self.recordings = self.discover()
        if val_users is not None:
            held_out = {str(u) for u in val_users}
            for r in self.recordings:
                r.split = "val" if r.user in held_out else "train"

    @property
    def users(self) -> list[str]:
        return sorted({r.user for r in self.recordings})

    def discover(self) -> list[Recording]:
        raise NotImplementedError

    def read(self, rec: Recording, start: int, n: int) -> Sample:
        raise NotImplementedError

    def split(self, name: str) -> list[Recording]:
        return [r for r in self.recordings if r.split == name]

    def random_window(self, rng: np.random.Generator, n: int, split: str = "train") -> Sample:
        recs = [r for r in self.split(split) if any(e - s >= n for s, e in r.usable())]
        if not recs:
            raise ValueError(f"{self.name}: no {split} recordings long enough for {n} samples")
        weights = np.array([sum(max(0, e - s - n) for s, e in r.usable()) + 1 for r in recs], float)
        rec = recs[rng.choice(len(recs), p=weights / weights.sum())]
        spans = [(s, e) for s, e in rec.usable() if e - s >= n]
        lens = np.array([e - s - n + 1 for s, e in spans], float)
        s, e = spans[rng.choice(len(spans), p=lens / lens.sum())]
        start = int(rng.integers(s, e - n + 1))
        return self.read(rec, start, n)
