"""Record glove sessions to HDF5 and read them back.

Layout (one file per session):

    /attrs                      user, sim, channels, fs, protocol_version, created, notes
    /hand<k>/emg                (N, C) u16 raw counts
    /hand<k>/frame_seq          (F,) u16       one row per received frame
    /hand<k>/frame_mcu_us       (F,) u32
    /hand<k>/frame_host_t       (F,) f8        host arrival time (s)
    /hand<k>/frame_n            (F,) u8        EMG samples in that frame
    /hand<k>/quat, quat_frame   (Q, 4) f4, (Q,) i8   with the frame index each came in
    /hand<k>/bend, bend_frame   (B, 5) u16
    /hand<k>/finger, finger_frame (M, n, 6) i16
    /events                     compound (t f8, hand i1, kind S16, label S48)

``t`` in events is MCU seconds of that hand (unwrapped), the same clock the
pipeline uses, so replays line up exactly.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from glove.protocol.packet import VERSION, Frame

EVENT_DTYPE = np.dtype([("t", "<f8"), ("hand", "i1"), ("kind", "S16"), ("label", "S48")])


@dataclass
class _HandBuf:
    emg: list = field(default_factory=list)
    seq: list = field(default_factory=list)
    mcu: list = field(default_factory=list)
    host: list = field(default_factory=list)
    n: list = field(default_factory=list)
    quat: list = field(default_factory=list)
    quat_frame: list = field(default_factory=list)
    bend: list = field(default_factory=list)
    bend_frame: list = field(default_factory=list)
    finger: list = field(default_factory=list)
    finger_frame: list = field(default_factory=list)


class SessionWriter:
    """Buffers frames in memory and writes the file on ``close()`` (sessions are minutes long)."""

    def __init__(self, path: str | Path, **meta) -> None:
        self.path = Path(path)
        self.meta = {"created": time.time(), "protocol_version": VERSION, **meta}
        self.hands: dict[int, _HandBuf] = {}
        self.events: list[tuple] = []

    def add_frame(self, frame: Frame, host_s: float) -> None:
        b = self.hands.setdefault(frame.hand_id, _HandBuf())
        i = len(b.seq)
        b.emg.append(np.asarray(frame.emg, np.uint16))
        b.seq.append(frame.seq)
        b.mcu.append(frame.mcu_ts_us)
        b.host.append(host_s)
        b.n.append(len(frame.emg))
        if frame.hand_quat is not None:
            b.quat.append(frame.hand_quat)
            b.quat_frame.append(i)
        if frame.bend is not None:
            b.bend.append(frame.bend)
            b.bend_frame.append(i)
        if frame.finger_imu is not None:
            b.finger.append(frame.finger_imu)
            b.finger_frame.append(i)

    def add_event(self, t: float, kind: str, label: str = "", hand: int = -1) -> None:
        self.events.append((t, hand, kind.encode(), label.encode()))

    def close(self) -> Path:
        import h5py

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.path, "w") as f:
            for k, v in self.meta.items():
                f.attrs[k] = v
            for hand, b in self.hands.items():
                g = f.create_group(f"hand{hand}")
                g.create_dataset("emg", data=np.concatenate(b.emg), compression="gzip")
                g["frame_seq"] = np.array(b.seq, np.uint16)
                g["frame_mcu_us"] = np.array(b.mcu, np.uint32)
                g["frame_host_t"] = np.array(b.host, np.float64)
                g["frame_n"] = np.array(b.n, np.uint8)
                for name, rows, idx, dt in (("quat", b.quat, b.quat_frame, np.float32),
                                            ("bend", b.bend, b.bend_frame, np.uint16),
                                            ("finger", b.finger, b.finger_frame, np.int16)):
                    if rows:
                        g[name] = np.array(rows, dt)
                        g[f"{name}_frame"] = np.array(idx, np.int64)
            f["events"] = np.array(self.events, EVENT_DTYPE)
        return self.path


@dataclass
class HandData:
    hand: int
    emg: np.ndarray
    frame_seq: np.ndarray
    frame_mcu_us: np.ndarray
    frame_host_t: np.ndarray
    frame_n: np.ndarray
    quat: np.ndarray | None = None
    quat_frame: np.ndarray | None = None
    bend: np.ndarray | None = None
    bend_frame: np.ndarray | None = None
    finger: np.ndarray | None = None
    finger_frame: np.ndarray | None = None

    def frames(self) -> Iterator[tuple[Frame, float]]:
        """Re-create the received frames, with their host arrival times."""
        q = dict(zip(self.quat_frame.tolist(), self.quat)) if self.quat is not None else {}
        bd = dict(zip(self.bend_frame.tolist(), self.bend)) if self.bend is not None else {}
        fi = dict(zip(self.finger_frame.tolist(), self.finger)) if self.finger is not None else {}
        start = 0
        for i, n in enumerate(self.frame_n.tolist()):
            yield (Frame(self.hand, int(self.frame_seq[i]), int(self.frame_mcu_us[i]),
                         self.emg[start : start + n],
                         tuple(float(v) for v in q[i]) if i in q else None, bd.get(i), fi.get(i)),
                   float(self.frame_host_t[i]))
            start += n

    def sample_times(self, fs: float) -> np.ndarray:
        """MCU seconds (unwrapped) of every EMG sample."""
        from glove.bus.clock import ClockSync

        c = ClockSync()
        starts = np.array([c.unwrap(int(u)) for u in self.frame_mcu_us])
        return np.concatenate([s + np.arange(n) / fs for s, n in zip(starts, self.frame_n)])


@dataclass
class Session:
    path: Path
    meta: dict
    hands: dict[int, HandData]
    events: list[dict]

    @property
    def fs(self) -> float:
        return float(self.meta.get("fs", 2000.0))

    def frames(self) -> Iterator[tuple[Frame, float]]:
        """All hands' frames in arrival order."""
        streams = [list(h.frames()) for h in self.hands.values()]
        merged = [x for s in streams for x in s]
        merged.sort(key=lambda fh: fh[1])
        yield from merged

    def events_of(self, kind: str, hand: int | None = None) -> list[dict]:
        return [e for e in self.events if e["kind"] == kind and (hand is None or e["hand"] in (hand, -1))]


def load_session(path: str | Path) -> Session:
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        hands = {}
        for name in f:
            if not name.startswith("hand"):
                continue
            g = f[name]

            def get(k, g=g):
                return g[k][()] if k in g else None

            hands[int(name[4:])] = HandData(
                int(name[4:]), g["emg"][()], g["frame_seq"][()], g["frame_mcu_us"][()],
                g["frame_host_t"][()], g["frame_n"][()], get("quat"), get("quat_frame"),
                get("bend"), get("bend_frame"), get("finger"), get("finger_frame"),
            )
        events = [{"t": float(e["t"]), "hand": int(e["hand"]), "kind": e["kind"].decode(),
                   "label": e["label"].decode()} for e in f["events"][()]]
    return Session(path, meta, hands, events)
