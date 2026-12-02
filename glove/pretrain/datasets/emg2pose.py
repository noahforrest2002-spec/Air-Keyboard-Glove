"""emg2pose (Meta, NeurIPS 2024): 16-ch wrist sEMG at 2 kHz + 20 hand joint angles.

One HDF5 file per hand per ~1 min stage, group ``emg2pose``, compound dataset
``timeseries`` with fields ``time``, ``emg`` (16) and ``joint_angles`` (20).
Licence: CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import h5py
import numpy as np

from glove.pretrain.datasets.base import Recording, Sample, Source


class Emg2Pose(Source):
    name = "emg2pose"
    task = "pose"
    n_joints = 20

    def discover(self) -> list[Recording]:
        recs = []
        for path in sorted(self.root.rglob("*.hdf5")):
            with h5py.File(path, "r") as f:
                g = f["emg2pose"]
                a = g.attrs
                split = str(a.get("split", "train"))
                recs.append(Recording(
                    path=path, user=str(a["user"]), split="val" if split == "test" else split,
                    fs=float(a.get("sample_rate", 2000.0)), n_samples=len(g["timeseries"]),
                    meta={"side": str(a.get("side", "")), "stage": str(a.get("stage", ""))},
                ))
        return recs

    def read(self, rec: Recording, start: int, n: int) -> Sample:
        with h5py.File(rec.path, "r") as f:
            ts = f["emg2pose/timeseries"][start : start + n]
        angles = np.nan_to_num(ts["joint_angles"].astype(np.float32))
        return Sample(emg=[ts["emg"].astype(np.float32)], fs=rec.fs, task=self.task,
                      pose=angles, source=self.name, user=rec.user)
