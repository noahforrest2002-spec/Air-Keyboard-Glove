"""emg2qwerty (Meta, NeurIPS 2024): two 16-ch wrist bands at 2 kHz while touch typing.

One HDF5 file per session, group ``emg2qwerty``, compound dataset ``timeseries``
with ``time``, ``emg_left`` (16) and ``emg_right`` (16). Keystrokes are a JSON
list in the group's ``keystrokes`` attribute: {"key", "start", "end", ...}.
Licence: CC BY-NC 4.0.
"""

from __future__ import annotations

import json

import h5py
import numpy as np

from glove.pretrain.datasets.base import Recording, Sample, Source, split_for_user

SPECIAL = {"Key.space": " ", "Key.backspace": "⌫", "Key.enter": "⏎"}
VOCAB = "abcdefghijklmnopqrstuvwxyz0123456789 ,.'?!-;:⌫⏎"


def normalise_key(key: str) -> str | None:
    if key in SPECIAL:
        return SPECIAL[key]
    if len(key) == 1 and key.lower() in VOCAB:
        return key.lower()
    return None


class Emg2Qwerty(Source):
    name = "emg2qwerty"
    task = "keys"

    def discover(self) -> list[Recording]:
        recs = []
        for path in sorted(self.root.rglob("*.hdf5")):
            with h5py.File(path, "r") as f:
                g = f["emg2qwerty"]
                a = g.attrs
                if str(a.get("condition", "on_keyboard")) != "on_keyboard":
                    continue  # keystroke ground truth only exists for on-keyboard typing
                ts = g["timeseries"]
                n = len(ts)
                t0, t1 = float(ts[0]["time"]), float(ts[n - 1]["time"])
                keys = [
                    (k["start"], c) for k in json.loads(a["keystrokes"])
                    if (c := normalise_key(k["key"])) is not None
                ]
                user = str(a["user"])
                recs.append(Recording(
                    path=path, user=user, split=split_for_user(user, self.val_fraction),
                    fs=float(a.get("daq_sample_rate", 2000.0)), n_samples=n,
                    meta={"t0": t0, "t1": t1, "keys": keys},
                ))
        return recs

    def read(self, rec: Recording, start: int, n: int) -> Sample:
        with h5py.File(rec.path, "r") as f:
            ts = f["emg2qwerty/timeseries"][start : start + n]
        t_lo, t_hi = float(ts[0]["time"]), float(ts[-1]["time"])
        text = "".join(c for t, c in rec.meta["keys"] if t_lo <= t <= t_hi)
        return Sample(
            emg=[ts["emg_left"].astype(np.float32), ts["emg_right"].astype(np.float32)],
            fs=rec.fs, task=self.task, text=text, source=self.name, user=rec.user,
        )
