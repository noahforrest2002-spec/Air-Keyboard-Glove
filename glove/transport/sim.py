"""Synthetic glove for testing everything without hardware.

EMG: 12-bit BisCute-like channels (mid-rail bias, noise, 50 Hz hum via the shared
``glove.dsp.biscute`` model). An active finger adds a band-limited burst on the
channels nearest it around the forearm ring.

Other sensors (optional, each at 100 Hz like the firmware: orientation + pots on
even frames, finger IMUs on odd frames):
- ``quat``: BNO085-style hand orientation from a yaw/pitch that drifts or is scripted
- ``bend``: 5 string-reel pots, thumb..pinky, following each finger's curl
- ``finger``: 4 LSM6DS3-style accel+gyro (index..pinky) responding to curl

Fingers are numbered 0..4 = thumb, index, middle, ring, pinky. Activity is either
random taps (``tap_rate_hz``) or a script of timed actions (``script``), and every
action is logged in ``truth`` for scoring.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from glove.dsp.biscute import BiscuteParams, to_biscute_counts
from glove.protocol.packet import Frame

SAMPLES_PER_FRAME = 10
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TAP_S = 0.12
SENSOR_RATE_HZ = 100

# LSM6DS3 at +-4 g and +-2000 dps
ACC_LSB_PER_G = 8192.0
GYRO_LSB_PER_DPS = 14.3


@dataclass
class Action:
    """Something the simulated hand does at time ``t`` (seconds since start)."""

    t: float
    kind: str  # "press" (fingers active for dur) | "move" (rotate hand over dur)
    fingers: tuple[int, ...] = ()
    dur: float = TAP_S
    dyaw: float = 0.0  # radians
    dpitch: float = 0.0
    curl: float | None = None  # press: how far the finger curls (0 open .. 1 fist); None = 0.9
    spread: float = 0.0  # press: sideways finger angle in radians (air-keyboard column)
    lead: float = 0.1  # press: the finger moves into position this long before the press
    label: str | None = None  # what the press means (e.g. the key), for scoring

    def __post_init__(self) -> None:
        if self.label is None and self.kind == "press":
            self.label = "+".join(FINGERS[f] for f in self.fingers)



def tap(t: float, finger: int) -> Action:
    return Action(t, "press", (finger,))


def chord(t: float, fingers: Iterable[int], dur: float = TAP_S) -> Action:
    return Action(t, "press", tuple(sorted(fingers)), dur)


def hold(t: float, fingers: Iterable[int] | int, dur: float) -> Action:
    fingers = (fingers,) if isinstance(fingers, int) else tuple(sorted(fingers))
    return Action(t, "press", fingers, dur)


def move(t: float, dyaw: float, dpitch: float, dur: float) -> Action:
    return Action(t, "move", dur=dur, dyaw=dyaw, dpitch=dpitch)


def quat_from_yaw_pitch(yaw: float, pitch: float) -> tuple[float, float, float, float]:
    """(w, x, y, z) for yaw about z, then pitch about y."""
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    return (float(cy * cp), float(-sy * sp), float(cy * sp), float(sy * cp))


@dataclass
class _Active:
    fingers: tuple[int, ...]
    end: int  # sample index
    curl: float = 0.9


@dataclass
class _Move:
    start: int
    end: int
    dyaw: float
    dpitch: float


class SimGlove:
    def __init__(
        self,
        n_channels: int = 4,
        sample_rate_hz: int = 2000,
        hand_id: int = 1,
        bias: int = 2048,
        noise_counts: float = 8.0,
        hum_counts: float = 4.0,
        tap_rate_hz: float = 1.0,
        burst_counts: float = 400.0,
        seed: int | None = 0,
        sensors: Iterable[str] = ("emg",),
        clock_drift_ppm: float = 0.0,
        clock_offset_us: int = 0,
        drift_rad_per_s: float = 0.02,
        slip_p: float = 0.0,
    ) -> None:
        """``slip_p``: chance that a multi-finger press drops a finger or a single press
        drags a neighbour along, to make chord typing imperfect for tests."""
        self.n_channels = n_channels
        self.fs = sample_rate_hz
        self.hand_id = hand_id
        self.tap_rate = tap_rate_hz
        self.sensors = set(sensors) | {"emg"}
        self.rng = np.random.default_rng(seed)
        self.clock_drift = clock_drift_ppm * 1e-6
        self.clock_offset_us = clock_offset_us
        self.drift = drift_rad_per_s
        self.slip_p = slip_p
        self.slip_rng = np.random.default_rng(None if seed is None else seed + 991)  # slips vary independently
        self._t = 0  # samples generated so far
        self._seq = 0
        self._sos = signal.butter(4, [30, 300], btype="bandpass", fs=sample_rate_hz, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2, n_channels))
        idx = np.arange(n_channels)
        self._finger_gain = np.zeros((5, n_channels))
        for f in range(5):
            centre = f * n_channels / 5
            dist = np.minimum(abs(idx - centre), n_channels - abs(idx - centre))
            self._finger_gain[f] = np.exp(-(dist**2) / 1.5)
        self.params = BiscuteParams(
            gain=np.full(n_channels, burst_counts), noise_counts=noise_counts,
            hum_counts=hum_counts, bias=bias,
        )
        # Script and state
        self._pending: list[Action] = []
        self._active: list[_Active] = []
        self._moves: list[_Move] = []
        self.taps: list[tuple[int, int]] = []  # (sample index, finger) for single-finger presses
        self.truth: list[dict] = []  # every action performed, with its time in seconds
        self.scripted = False
        # Slow sensors
        self.yaw = 0.0
        self.pitch = 0.0
        self.curl = np.full(5, 0.15)
        self.spread = np.zeros(5)
        self.curl_log: list | None = None  # set to [] to record (t, curl) for the simulated camera
        self._prev_curl = self.curl.copy()
        self._sensor_dt = 1 / SENSOR_RATE_HZ
        self.bend_open = self.rng.uniform(700, 1200, 5)
        self.bend_fist = self.rng.uniform(2800, 3400, 5)
        self._last_sensor_t = 0

    # ----- scripting ---------------------------------------------------------
    @property
    def now(self) -> float:
        return self._t / self.fs

    def mcu_time(self, t: float) -> float:
        """Simulated seconds -> the glove's own clock (seconds), as the pipeline sees it."""
        return t * (1 + self.clock_drift) + self.clock_offset_us / 1e6

    def truth_events(self) -> list[tuple[float, str, str]]:
        """(mcu time, kind, label) for every performed action, for recording as ``truth``."""
        return [(self.mcu_time(e["t"]), "truth" if e["kind"] == "press" else "truth_move",
                 e["label"] if e["kind"] == "press" else f"{e['dyaw']:.3f},{e['dpitch']:.3f}")
                for e in self.truth]

    def script(self, actions: Iterable[Action]) -> SimGlove:
        """Replace random taps with these timed actions (times in seconds from start)."""
        self.scripted = True
        self._pending.extend(actions)
        self._pending.sort(key=lambda a: a.t)
        return self

    def follow(self, fingers: Iterable[int] | int, dur: float = TAP_S,
               reaction: tuple[float, float] = (0.2, 0.4)) -> Action:
        """React to a prompt: press ``fingers`` after a human-like reaction time."""
        self.scripted = True
        fingers = (fingers,) if isinstance(fingers, int) else tuple(fingers)
        a = Action(self.now + float(self.rng.uniform(*reaction)), "press", tuple(sorted(fingers)), dur)
        self._pending.append(a)
        self._pending.sort(key=lambda x: x.t)
        return a

    def follow_action(self, action: Action, reaction: tuple[float, float] = (0.2, 0.4)) -> Action:
        """React to a prompt by performing ``action`` (its time is replaced) after a reaction time."""
        import dataclasses

        self.scripted = True
        a = dataclasses.replace(action, t=self.now + float(self.rng.uniform(*reaction)))
        self._pending.append(a)
        self._pending.sort(key=lambda x: x.t)
        return a

    def _start_due_actions(self, i: int) -> None:
        sample = self._t + i
        while self._pending and self._pending[0].t * self.fs <= sample:
            a = self._pending.pop(0)
            actual = a.fingers
            if a.kind == "press":
                actual = self._slip(a.fingers)
                self._active.append(_Active(actual, sample + int(a.dur * self.fs),
                                            0.9 if a.curl is None else a.curl))
                if len(a.fingers) == 1:
                    self.taps.append((sample, a.fingers[0]))
            elif a.kind == "move":
                self._moves.append(_Move(sample, sample + max(1, int(a.dur * self.fs)), a.dyaw, a.dpitch))
            self.truth.append({"t": sample / self.fs, "kind": a.kind, "fingers": a.fingers,
                               "actual": actual, "label": a.label or "", "dur": a.dur,
                               "dyaw": a.dyaw, "dpitch": a.dpitch, "curl": a.curl, "spread": a.spread})

    def _slip(self, fingers: tuple[int, ...]) -> tuple[int, ...]:
        r = self.slip_rng
        if not self.slip_p or r.random() >= self.slip_p:
            return fingers
        if len(fingers) > 1:  # one finger doesn't make it
            drop = fingers[int(r.integers(0, len(fingers)))]
            return tuple(f for f in fingers if f != drop)
        f = fingers[0]  # a neighbour comes along
        n = f + (1 if f < 4 and (f == 0 or r.random() < 0.5) else -1)
        return tuple(sorted({f, n}))

    # ----- signal generation -------------------------------------------------
    def _next_samples(self, n: int) -> np.ndarray:
        drive = self.rng.normal(0, 1, (n, self.n_channels))
        gain = np.zeros((n, self.n_channels))
        for i in range(n):
            if self.scripted:
                self._start_due_actions(i)
            elif not self._active and self.rng.random() < self.tap_rate / self.fs:
                f = int(self.rng.integers(0, 5))
                self._pending.append(tap((self._t + i) / self.fs, f))
                self._start_due_actions(i)
            sample = self._t + i
            self._active = [a for a in self._active if a.end > sample]
            for a in self._active:
                for f in a.fingers:
                    gain[i] += self._finger_gain[f]
        burst, self._zi = signal.sosfilt(self._sos, drive, axis=0, zi=self._zi)
        unit = gain * burst
        counts = to_biscute_counts(unit, self.params, self.rng, fs=self.fs, t0=self._t / self.fs)
        self._t += n
        return counts

    def _update_slow_sensors(self) -> None:
        """Advance hand orientation and finger curl to the current time."""
        dt = (self._t - self._last_sensor_t) / self.fs
        if dt <= 0:
            return
        now = self._t
        if not self.scripted and self.drift:
            self.yaw += self.rng.normal(0, self.drift * np.sqrt(dt))
            self.pitch += self.rng.normal(0, self.drift * np.sqrt(dt))
        for m in self._moves:
            lo, hi = max(m.start, self._last_sensor_t), min(m.end, now)
            if hi > lo:
                frac = (hi - lo) / (m.end - m.start)
                self.yaw += m.dyaw * frac
                self.pitch += m.dpitch * frac
        self._moves = [m for m in self._moves if m.end > now]
        target = np.full(5, 0.15)
        spread_target = np.zeros(5)
        for a in self._pending:  # fingers move into position just before pressing
            if a.kind == "press" and (a.t - a.lead) * self.fs <= now:
                spread_target[list(a.fingers)] = a.spread
        for a in self._active:
            target[list(a.fingers)] = a.curl
        for tr in self.truth[-6:]:  # hold the sideways position while the press lasts
            if tr["kind"] == "press" and tr["t"] + tr["dur"] >= now / self.fs:
                spread_target[list(tr["actual"])] = tr["spread"]
        alpha = 1 - np.exp(-dt / 0.04)  # 40 ms muscle-to-movement lag
        self._prev_curl = self.curl.copy()
        self.curl = self.curl + alpha * (target - self.curl)
        self.spread = self.spread + (1 - np.exp(-dt / 0.05)) * (spread_target - self.spread)
        if self.curl_log is not None:
            self.curl_log.append((now / self.fs, self.curl.copy()))
        self._last_sensor_t = now
        self._sensor_dt = dt

    def _bend(self) -> np.ndarray:
        counts = self.bend_open + self.curl * (self.bend_fist - self.bend_open)
        return np.clip(np.rint(counts + self.rng.normal(0, 6, 5)), 0, 4095).astype(np.uint16)

    def _finger_imu(self) -> np.ndarray:
        out = np.zeros((4, 6), np.int16)
        for k, f in enumerate(range(1, 5)):  # index..pinky
            angle = self.curl[f] * np.pi / 2
            rate = (self.curl[f] - self._prev_curl[f]) * (np.pi / 2) / max(self._sensor_dt, 1e-6)
            acc = np.array([np.sin(angle), np.sin(self.spread[f]) + 0.02 * (k - 1.5),
                            np.cos(angle)]) * ACC_LSB_PER_G
            gyro = np.array([0.0, np.degrees(rate), 0.0]) * GYRO_LSB_PER_DPS
            v = np.concatenate([acc, gyro]) + self.rng.normal(0, [40, 40, 40, 20, 20, 20])
            out[k] = np.clip(np.rint(v), -32768, 32767)
        return out

    def frame(self) -> Frame:
        mcu_us = int(self._t * 1_000_000 / self.fs * (1 + self.clock_drift)) + self.clock_offset_us
        emg = self._next_samples(SAMPLES_PER_FRAME)
        f = Frame(self.hand_id, self._seq & 0xFFFF, mcu_us & 0xFFFFFFFF, emg)
        # Like the firmware: hand orientation + pots on even frames, finger IMUs on odd
        # frames, so each updates at 100 Hz and no frame exceeds one BLE notification.
        if self.sensors - {"emg"}:
            if self._seq % 2 == 0:
                self._update_slow_sensors()
                if "quat" in self.sensors:
                    q = np.array(quat_from_yaw_pitch(self.yaw, self.pitch)) + self.rng.normal(0, 2e-4, 4)
                    f.hand_quat = tuple(float(v) for v in q / np.linalg.norm(q))
                if "bend" in self.sensors:
                    f.bend = self._bend()
            elif "finger" in self.sensors:
                f.finger_imu = self._finger_imu()
        self._seq += 1
        return f

    def frames(self, realtime: bool = True, duration_s: float | None = None) -> Iterator[Frame]:
        period = SAMPLES_PER_FRAME / self.fs
        start = time.monotonic()
        n = 0
        while duration_s is None or n * period < duration_s:
            if realtime:
                delay = start + n * period - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield self.frame()
            n += 1


@dataclass
class SimPair:
    """Left and right gloves; frames alternate left, right, left, ..."""

    left: SimGlove = field(default_factory=lambda: SimGlove(hand_id=0, seed=10))
    right: SimGlove = field(default_factory=lambda: SimGlove(hand_id=1, seed=11))

    @classmethod
    def make(cls, **kw) -> SimPair:
        return cls(SimGlove(hand_id=0, seed=10, **kw), SimGlove(hand_id=1, seed=11, **kw))

    def frames(self, realtime: bool = True, duration_s: float | None = None) -> Iterator[Frame]:
        for fl, fr in zip(self.left.frames(realtime, duration_s), self.right.frames(False, duration_s)):
            yield fl
            yield fr
