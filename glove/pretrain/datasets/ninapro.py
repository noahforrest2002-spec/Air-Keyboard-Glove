"""Ninapro DB2: 12 Delsys electrodes at 2 kHz, 40 subjects, 49 movements + rest.

Files ``S<subject>_E<exercise>_A1.mat`` with ``emg`` (N x 12), ``restimulus``
(relabelled movement per sample) and ``glove`` (22 CyberGlove angles).
Electrodes 1-8 are equally spaced around the forearm at the radio-humeral joint,
the closest public match to the glove's 8-channel forearm ring, so only those are used.
Download from ninapro.hevs.ch and cite the Ninapro paper.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from scipy.io import loadmat

from glove.pretrain.datasets.base import Recording, Sample, Source, split_for_user

# Movements per exercise (B, C, D). If a file numbers its labels from 1 within the
# exercise, they are offset so labels are unique across exercises (1-49).
EXERCISE_SIZES = {1: 17, 2: 23, 3: 9}
EXERCISE_OFFSETS = {1: 0, 2: 17, 3: 40}
FILE_RE = re.compile(r"S(\d+)_E(\d)_A1\.mat$", re.IGNORECASE)


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    m = loadmat(path, variable_names=["emg", "restimulus", "stimulus"])
    labels = m.get("restimulus", m.get("stimulus"))
    return {"emg": np.asarray(m["emg"], np.float32), "labels": np.asarray(labels).ravel().astype(np.int64)}


class NinaproDB2(Source):
    name = "ninapro_db2"
    task = "gesture"
    n_classes = 50  # rest + 49 movements
    ring_channels = 8

    def discover(self) -> list[Recording]:
        recs = []
        for path in sorted(self.root.rglob("*.mat")):
            m = FILE_RE.search(path.name)
            if not m:
                continue
            subject, exercise = m.group(1), int(m.group(2))
            d = _load(str(path))
            labels = d["labels"]
            offset = EXERCISE_OFFSETS.get(exercise, 0)
            if labels.max() > EXERCISE_SIZES.get(exercise, 99):
                offset = 0  # already numbered globally
            recs.append(Recording(
                path=path, user=f"s{subject}", split=split_for_user(f"s{subject}", self.val_fraction),
                fs=2000.0, n_samples=len(labels), meta={"offset": offset, "exercise": exercise},
            ))
        return recs

    def read(self, rec: Recording, start: int, n: int) -> Sample:
        d = _load(str(rec.path))
        emg = d["emg"][start : start + n, :8]
        labels = d["labels"][start : start + n].copy()
        labels[labels > 0] += rec.meta["offset"]
        return Sample(emg=[emg], fs=rec.fs, task=self.task, gesture=labels,
                      source=self.name, user=rec.user)
