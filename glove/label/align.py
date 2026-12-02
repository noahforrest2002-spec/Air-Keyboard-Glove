"""Turn camera taps into training labels for a glove session.

The camera and the glove are recorded on the same host clock, but the camera sees a
tap later than the muscles fire (exposure, processing and the electromechanical delay
between EMG and movement). For each hand, the offset that best lines the camera taps
up with bursts in the EMG envelope is found by searching ``lag`` over a range; each
tap is then snapped to the EMG onset near ``tap - lag`` and written into the session as
a ``camera`` event, which ``glove train`` uses like any other label.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from glove.bus.clock import ClockSync
from glove.calib.align import envelope, find_onset
from glove.label.camera import load_camera
from glove.label.taps import TapParams, detect
from glove.record.session import EVENT_DTYPE, load_session


def _host_mapping(hd) -> tuple[ClockSync, np.ndarray]:
    """Fit MCU -> host time from the recorded frames; returns (clock, frame start times in MCU s)."""
    c = ClockSync()
    mcu = np.array([c.update(int(u), float(h), refit_every=10**9) for u, h in zip(hd.frame_mcu_us, hd.frame_host_t)])
    m = mcu - mcu[0]
    h = hd.frame_host_t - hd.frame_host_t[0]
    c.rate = float(np.polyfit(m, h, 1)[0]) if len(m) > 2 and m[-1] > 0 else 1.0
    c.offset = float(np.min(hd.frame_host_t - c.rate * mcu))
    return c, mcu


def estimate_lag(tap_times: np.ndarray, env_host_t: np.ndarray, env: np.ndarray,
                 lags: np.ndarray | None = None, window: float = 0.1) -> float:
    """The lag (s) for which the EMG envelope is highest just after ``tap - lag``."""
    lags = np.arange(-0.1, 0.5, 0.005) if lags is None else lags
    z = (env - np.median(env)) / (np.std(env) + 1e-9)
    offsets = np.linspace(0, window, 6)
    scores = [np.mean([np.interp(tap_times - lag + o, env_host_t, z) for o in offsets]) for lag in lags]
    return float(lags[int(np.argmax(scores))])


def align_session(path: str | Path, params: TapParams | None = None, write: bool = True) -> dict[int, dict]:
    s = load_session(path)
    cam_t, cam_lm = load_camera(path)
    taps = detect(cam_t, cam_lm, params)
    out: dict[int, dict] = {}
    new_events = []
    for hand, hd in s.hands.items():
        hand_taps = [tp for tp in taps if tp.hand == hand]
        if not hand_taps:
            out[hand] = {"taps": 0}
            continue
        clock, _ = _host_mapping(hd)
        t_mcu = hd.sample_times(s.fs)
        env = envelope(hd.emg, s.fs)
        env_mcu = t_mcu[19::20][: len(env)]
        env_host = clock.to_host(env_mcu)
        lag = estimate_lag(np.array([tp.t for tp in hand_taps]), env_host, env)
        labelled = 0
        for tp in hand_taps:
            guess_mcu = (tp.t - lag - clock.offset) / clock.rate
            onset = find_onset(env, env_mcu, guess_mcu - 0.1, search_s=0.25)
            if onset is not None:
                new_events.append((onset, hand, b"camera", tp.label.encode()))
                labelled += 1
        out[hand] = {"taps": len(hand_taps), "lag_s": lag, "labelled": labelled}
    if write and new_events:
        import h5py

        with h5py.File(path, "a") as f:
            rows = [r for r in f["events"][()] if r["kind"] != b"camera"] + new_events
            del f["events"]
            f["events"] = np.array(rows, EVENT_DTYPE)
    return out
