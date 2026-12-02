"""The guided ~2-minute calibration.

Steps: rest, each finger tapped on cues, a couple of chords, open hand, fist,
flat hand. Cues are shown by a ``Prompter``; a simulated glove can follow them.
Results: a recorded session (cues, aligned onsets, segments), a ``TapDecoder``
and a ``Profile`` with pot ranges and finger-IMU offsets.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from glove.calib.align import envelope, find_onset
from glove.models.classical import FINGERS, TapDecoder
from glove.record.session import SessionWriter, load_session

TAP_PERIOD_S = 1.2


@dataclass
class Step:
    name: str  # segment name
    text: str  # what the user is told
    dur: float
    cues: list[tuple[float, tuple[int, ...]]] = field(default_factory=list)  # (offset s, fingers)
    hold: tuple[int, ...] = ()  # fingers held for the whole step (fist)
    keys: list[tuple[float, str]] = field(default_factory=list)  # air-keyboard cues: (offset s, key)


AIR_PERIOD_S = 1.0


def air_steps(hand: int, reps: int = 5) -> list[Step]:
    """One step per pass over this hand's air keys (thumb/space excluded: it needs no model)."""
    from glove.intent.airkeys import load_layout

    keys = [p.key for p in load_layout().values() if p.hand == hand and p.finger > 0]
    out = []
    for r in range(reps):
        cues = [(1.0 + i * AIR_PERIOD_S, k) for i, k in enumerate(keys)]
        out.append(Step("air", "Air keyboard: reach and tap each key as it is shown"
                        + (f" (pass {r + 1} of {reps})" if reps > 1 else ""),
                        1.0 + len(keys) * AIR_PERIOD_S, keys=cues))
    return out


def default_steps(reps: int = 10, chords: bool = True, air_hand: int | None = None,
                  air_reps: int = 5) -> list[Step]:
    steps = [Step("rest", "Relax your hand on the desk", 8.0)]
    for f, name in enumerate(FINGERS):
        cues = [(1.0 + i * TAP_PERIOD_S, (f,)) for i in range(reps)]
        steps.append(Step("taps", f"Tap your {name} when you see the cue", 1.0 + reps * TAP_PERIOD_S, cues))
    if chords:
        for fingers in ((1, 2), (0, 1)):
            label = " + ".join(FINGERS[f] for f in fingers)
            cues = [(1.0 + i * TAP_PERIOD_S, fingers) for i in range(max(3, reps // 2))]
            steps.append(Step("taps", f"Tap {label} together on the cue", 1.0 + len(cues) * TAP_PERIOD_S, cues))
    steps += [
        Step("open", "Open your hand fully, fingers straight", 3.0),
        Step("fist", "Make a loose fist and hold it", 3.0, hold=(0, 1, 2, 3, 4)),
        Step("flat", "Lay your hand flat on the desk", 3.0),
    ]
    if air_hand is not None:
        steps += air_steps(air_hand, air_reps)
    return steps


class Prompter:
    def show(self, text: str) -> None:
        print(f"\n>>> {text}", flush=True)

    def cue(self, fingers: tuple[int, ...]) -> None:
        print(f"  TAP {'+'.join(FINGERS[f] for f in fingers).upper()}", flush=True)

    def cue_key(self, key: str) -> None:
        print(f"  KEY  {key.upper() if len(key) == 1 else key}", flush=True)


class QuietPrompter(Prompter):
    def show(self, text: str) -> None:
        pass

    def cue(self, fingers: tuple[int, ...]) -> None:
        pass

    def cue_key(self, key: str) -> None:
        pass


@dataclass
class Profile:
    user: str
    decoder: TapDecoder
    bend_open: np.ndarray | None = None
    bend_fist: np.ndarray | None = None
    finger_imu_offset: np.ndarray | None = None
    heldout_accuracy: float | None = None
    channel_quality: list = field(default_factory=list)
    hand: int = -1  # 0 left, 1 right (-1 = unknown, older profiles)
    air: object = None  # AirKeyModel, when calibrated with --air
    air_accuracy: float | None = None

    def curl(self, bend: np.ndarray) -> np.ndarray | None:
        """Pot counts -> 0 (open) .. 1 (fist) per finger, if calibrated."""
        if self.bend_open is None or self.bend_fist is None:
            return None
        span = np.where(np.abs(self.bend_fist - self.bend_open) < 50, np.nan, self.bend_fist - self.bend_open)
        return (np.asarray(bend, float) - self.bend_open) / span

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> Profile:
        import joblib

        return joblib.load(path)


def run_protocol(frames: Iterable, writer: SessionWriter, steps: list[Step], prompter: Prompter,
                 glove=None, fs: float = 2000.0, realtime_clock=time.monotonic) -> None:
    """Drive the steps from the frame stream (so timing follows the glove's own clock).

    ``glove`` is an optional simulated glove with ``follow``/``script``; real users follow the prompts.
    """
    from glove.bus.clock import ClockSync

    clocks: dict[int, ClockSync] = {}
    it = iter(frames)
    t = None

    def advance_to(target: float) -> None:
        nonlocal t
        for frame in it:
            host = realtime_clock()
            writer.add_frame(frame, host)
            c = clocks.setdefault(frame.hand_id, ClockSync())
            t = c.update(frame.mcu_ts_us, host) + len(frame.emg) / fs
            if t >= target:
                return
        raise RuntimeError("glove stream ended during calibration")

    advance_to(0.0)
    for step in steps:
        start = t
        prompter.show(step.text)
        writer.add_event(start, "segment_start", step.name)
        if step.hold and glove is not None:
            glove.follow(step.hold, dur=step.dur - 0.5, reaction=(0.2, 0.3))
        for offset, fingers in step.cues:
            advance_to(start + offset)
            prompter.cue(fingers)
            writer.add_event(t, "cue", "+".join(FINGERS[f] for f in fingers))
            if glove is not None:
                glove.follow(fingers)
        for offset, key in step.keys:
            advance_to(start + offset)
            prompter.cue_key(key)
            writer.add_event(t, "cue_key", key)
            if glove is not None and hasattr(glove, "follow_action"):
                from glove.intent.airkeys import air_action, load_layout

                glove.follow_action(air_action(0.0, load_layout()[key], glove.rng,
                                               getattr(glove, "pose_noise", 0.05)))
        advance_to(start + step.dur)
        writer.add_event(t, "segment_end", step.name)


def build_profile(session_path: str | Path, user: str, model_kind: str = "nnls",
                  test_fraction: float = 0.3) -> Profile:
    """Align cues, train the decoder (reporting held-out accuracy on the last cues), fit pot ranges."""
    s = load_session(session_path)
    hand = next(iter(s.hands))
    hd = s.hands[hand]
    t = hd.sample_times(s.fs)
    env = envelope(hd.emg, s.fs)
    env_t = t[19::20][: len(env)]
    cues = s.events_of("cue")
    onsets = []
    for c in cues:
        o = find_onset(env, env_t, c["t"])
        if o is not None:
            onsets.append((o, c["label"]))
    # write aligned onsets back into the session file
    import h5py

    from glove.record.session import EVENT_DTYPE

    with h5py.File(session_path, "a") as f:
        rows = list(f["events"][()]) + [(o, hand, b"onset", lab.encode()) for o, lab in onsets]
        del f["events"]
        f["events"] = np.array(rows, EVENT_DTYPE)
    s = load_session(session_path)

    dec = TapDecoder(model_kind=model_kind)
    x, y = dec.session_dataset(s, hand)
    # held-out check: train on windows before the split time, test after (per finger, later cues)
    acc = _heldout_accuracy(dec, s, hand, onsets, test_fraction)
    dec.fit(x, y)
    prof = Profile(user=user, decoder=dec, heldout_accuracy=acc, hand=hand)
    _fit_bend(prof, s, hand)
    _fit_imu(prof, s, hand)
    if s.events_of("cue_key"):
        _fit_air(prof, s, hand, env, env_t, test_fraction)
    from glove.dsp.quality import channel_quality

    prof.channel_quality = [c.flags for c in channel_quality(hd.emg[-int(10 * s.fs):], s.fs)]
    return prof


def _heldout_accuracy(dec: TapDecoder, s, hand, onsets, test_fraction) -> float | None:
    """Train on the first cues of each label, test tap identity on the rest."""
    from collections import defaultdict

    by_label = defaultdict(list)
    for o, lab in onsets:
        by_label[lab].append(o)
    train_on, test_on = [], []
    for lab, ts in by_label.items():
        k = max(1, round(len(ts) * (1 - test_fraction)))
        train_on += [(o, lab) for o in ts[:k]]
        test_on += [(o, lab) for o in ts[k:]]
    if not test_on:
        return None
    from glove.models.classical import label_windows, parse_fingers

    hd = s.hands[hand]
    t = hd.sample_times(s.fs)
    x = dec.features(hd.emg)
    ends = t[dec.cfg.win - 1 :: dec.cfg.hop][: len(x)]
    presses_train = [(o, parse_fingers(lab)) for o, lab in train_on]
    test_times = np.array([o for o, _ in test_on])
    y, keep = label_windows(ends, presses_train, dec.cfg)
    # exclude windows near test presses from training
    near_test = np.any(np.abs(ends[:, None] - test_times[None, :]) < 0.6, axis=1)
    m = TapDecoder(dec.cfg, dec.model_kind).fit(x[keep & ~near_test], y[keep & ~near_test])
    correct = 0
    for o, lab in test_on:
        sel = (ends >= o + dec.cfg.active_after_s[0]) & (ends <= o + dec.cfg.active_after_s[1])
        p = m.predict_proba(x[sel]).mean(0)
        want = set(parse_fingers(lab))
        got = {f for f in range(5) if p[f] > 0.5}
        correct += got == want
    return correct / len(test_on)


def _pose_history(prof: Profile, s, hand):
    """Rebuild the live pose history (curl + IMU angles) from a recorded session."""
    from glove.bus.clock import ClockSync
    from glove.intent.airkeys import PoseHistory, imu_angles

    hd = s.hands[hand]
    c = ClockSync()
    frame_t = np.array([c.unwrap(int(u)) for u in hd.frame_mcu_us])
    hist = PoseHistory(seconds=1e12)
    if hd.bend is not None:
        for row, fi in zip(hd.bend, hd.bend_frame):
            hist.add_bend(float(frame_t[fi]), prof.curl(row))
    if hd.finger is not None:
        for row, fi in zip(hd.finger, hd.finger_frame):
            hist.add_imu(float(frame_t[fi]), *imu_angles(row, prof.finger_imu_offset))
    return hist


def _fit_air(prof: Profile, s, hand, env, env_t, test_fraction) -> None:
    """Fit the air-keyboard model from the key cues; report held-out key accuracy."""
    from glove.intent.airkeys import AirKeyModel, load_layout

    if prof.bend_open is None:
        return  # needs the string-reel ranges
    layout = load_layout()
    hist = _pose_history(prof, s, hand)
    samples: dict[str, list] = {}
    for c in s.events_of("cue_key"):
        key = c["label"]
        if key not in layout:
            continue
        o = find_onset(env, env_t, c["t"])
        if o is None:
            continue
        x = hist.features(o, layout[key].finger)
        if x is not None and np.all(np.isfinite(x)):
            samples.setdefault(key, []).append(x)
    if not samples:
        return
    train = {k: v[: max(2, round(len(v) * (1 - test_fraction)))] for k, v in samples.items()}
    test = {k: v[len(train[k]):] for k, v in samples.items()}
    m = AirKeyModel(hand).fit(train, layout)
    n = sum(len(v) for v in test.values())
    if n:
        ok = sum(m.keystroke(0, layout[k].finger, x, layout).best == k for k, v in test.items() for x in v)
        prof.air_accuracy = ok / n
    prof.air = AirKeyModel(hand).fit(samples, layout)


def _segment(s, name):
    starts = [e["t"] for e in s.events_of("segment_start") if e["label"] == name]
    ends = [e["t"] for e in s.events_of("segment_end") if e["label"] == name]
    return (starts[0], ends[0]) if starts and ends else None


def _rows_in(hd, rows_name, frame_idx_name, s, seg):
    rows = getattr(hd, rows_name)
    if rows is None or seg is None:
        return None
    from glove.bus.clock import ClockSync

    c = ClockSync()
    frame_t = np.array([c.unwrap(int(u)) for u in hd.frame_mcu_us])
    ft = frame_t[getattr(hd, frame_idx_name)]
    lo, hi = seg
    sel = (ft >= lo + 1.0) & (ft <= hi)  # skip the first second (reaction)
    return rows[sel] if sel.any() else None


def _fit_bend(prof: Profile, s, hand) -> None:
    hd = s.hands[hand]
    o = _rows_in(hd, "bend", "bend_frame", s, _segment(s, "open"))
    f = _rows_in(hd, "bend", "bend_frame", s, _segment(s, "fist"))
    if o is not None and f is not None:
        prof.bend_open, prof.bend_fist = np.median(o, 0), np.median(f, 0)


def _fit_imu(prof: Profile, s, hand) -> None:
    hd = s.hands[hand]
    flat = _rows_in(hd, "finger", "finger_frame", s, _segment(s, "flat"))
    if flat is not None:
        prof.finger_imu_offset = np.median(flat, 0)
