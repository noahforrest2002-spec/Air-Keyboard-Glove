"""Meta generic neuromotor interface (Nature 2025), discrete-gestures task.

One HDF5 file per user recording: dataset ``data`` with ``emg`` (16) and ``time``
(2 kHz, high-passed at 40 Hz) and pandas tables ``prompts`` (event ``name`` and
``time``) and ``stages``. ``discrete_gestures_corpus.csv`` lists the usable
stage intervals and the official train/val/test split.
Licence: CC BY-NC 4.0.
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd

from glove.pretrain.datasets.base import Recording, Sample, Source

GESTURES = [
    "none", "index_press", "index_release", "middle_press", "middle_release",
    "thumb_click", "thumb_down", "thumb_in", "thumb_out", "thumb_up",
]
EVENT_SPAN_S = 0.1  # label the 100 ms after each event, so a causal model can detect it


class NeuromotorGestures(Source):
    name = "neuromotor_gestures"
    task = "gesture"
    n_classes = len(GESTURES)

    def discover(self) -> list[Recording]:
        corpus_path = next(self.root.rglob("discrete_gestures_corpus.csv"), None)
        corpus = pd.read_csv(corpus_path) if corpus_path else None
        recs = []
        for path in sorted(self.root.rglob("discrete_gestures_*.hdf5")):
            with h5py.File(path, "r") as f:
                d = f["data"]
                n = len(d)
                t0, t1 = float(d[0]["time"]), float(d[n - 1]["time"])
            fs = (n - 1) / (t1 - t0)
            if abs(fs - 2000.0) < 20.0:  # timestamps are float seconds; snap to the nominal rate
                fs = 2000.0
            user = path.stem.split("_user_")[1].split("_")[0]
            split, intervals = "train", []
            if corpus is not None:
                rows = corpus[corpus["dataset"] == path.name]
                if len(rows):
                    split = str(rows["split"].iloc[0])
                    intervals = [
                        (max(0, int((s - t0) * fs)), min(n, int((e - t0) * fs)))
                        for s, e in zip(rows["start"], rows["end"])
                    ]
            prompts = pd.read_hdf(path, "prompts")
            events = [
                (round((t - t0) * fs), GESTURES.index(name))
                for name, t in zip(prompts["name"], prompts["time"]) if name in GESTURES
            ]
            recs.append(Recording(
                path=path, user=user, split="val" if split == "test" else split, fs=fs,
                n_samples=n, intervals=intervals, meta={"events": events},
            ))
        return recs

    def read(self, rec: Recording, start: int, n: int) -> Sample:
        with h5py.File(rec.path, "r") as f:
            emg = f["data"][start : start + n]["emg"].astype(np.float32)
        labels = np.zeros(n, np.int64)
        span = int(EVENT_SPAN_S * rec.fs)
        for idx, cls in rec.meta["events"]:
            lo, hi = idx - start, idx - start + span
            if hi > 0 and lo < n:
                labels[max(lo, 0) : min(hi, n)] = cls
        return Sample(emg=[emg], fs=rec.fs, task=self.task, gesture=labels,
                      source=self.name, user=rec.user)
