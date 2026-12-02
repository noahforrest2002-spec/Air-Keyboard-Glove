"""Phase-1 tools and keyboard/mouse output, tested against the simulator."""

import math
import sys
import types

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("sklearn")

from glove.bus.clock import ClockSync
from glove.calib.protocol import QuietPrompter, build_profile, default_steps, run_protocol
from glove.dsp.features import FeatureExtractor, window_features
from glove.hid import NullSink
from glove.intent.chord import ChordDecoder
from glove.intent.cursor import CursorController, OneEuroFilter, yaw_pitch
from glove.intent.gestures import FingerEvent, GestureDetector
from glove.intent.keymap import load_keymap
from glove.intent.modes import ModeMachine
from glove.protocol.packet import FrameReader, encode
from glove.record.session import SessionWriter, load_session
from glove.run import Pipeline, score_taps, script_for_text
from glove.transport.sim import SimGlove, SimPair, chord, hold, move, quat_from_yaw_pitch

SENSORS = ("quat", "bend", "finger")


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    d = tmp_path_factory.mktemp("calib")
    g = SimGlove(n_channels=8, sensors=SENSORS, seed=5, tap_rate_hz=0)
    w = SessionWriter(d / "calib.h5", fs=2000.0, sim=True)
    run_protocol(g.frames(realtime=False), w, default_steps(reps=6), QuietPrompter(), glove=g)
    w.close()
    return build_profile(d / "calib.h5", "sim")


# ----- signal processing -------------------------------------------------------
def test_window_features_match_hand_computed():
    x = np.array([[1.0, -1, 2, -2, 0, 3]]).T  # one channel, 6 samples
    f = window_features(x, win=6, hop=6)[0]
    rms, mav, wl, zc, ssc = f
    assert math.isclose(math.exp(rms), math.sqrt(np.mean(x**2)), rel_tol=1e-6)
    assert math.isclose(math.exp(mav), np.mean(np.abs(x)), rel_tol=1e-6)
    assert math.isclose(math.exp(wl), 2 + 3 + 4 + 2 + 3, rel_tol=1e-6)
    assert zc == 3 / 6  # 1->-1, -1->2, 2->-2 (0 is not a crossing)
    assert ssc == 3 / 6  # diffs -2, 3, -4, 2, 3: the slope changes sign 3 times


def test_streaming_features_equal_batch():
    x = np.random.default_rng(0).normal(size=(3000, 4))
    batch = window_features(x, 200, 20)
    fe = FeatureExtractor(4, 200, 20)
    parts = [fe.push(x[i : i + 37])[0] for i in range(0, 3000, 37)]
    np.testing.assert_allclose(np.concatenate(parts), batch, atol=1e-10)


def test_clock_sync_handles_drift_and_wrap():
    c = ClockSync()
    rng = np.random.default_rng(0)
    start_us = (1 << 32) - 2_000_000  # wraps after 2 s
    for i in range(2000):  # 10 s of frames at 200 Hz
        mcu_s = i * 0.005
        raw = (start_us + int(mcu_s * 1e6 * (1 + 50e-6))) % (1 << 32)  # MCU runs 50 ppm fast
        host = 100.0 + mcu_s + 0.002 + rng.exponential(0.003)  # delivery adds delay, never less
        got = c.update(raw, host)
    assert got > 4294.0  # unwrapped past 2^32 us
    assert abs(c.rate - 1 / (1 + 50e-6)) < 1e-4  # 10 s of jittery arrivals
    assert abs(c.to_host(got) - (100.0 + 9.995 + 0.002)) < 0.002


# ----- recording ---------------------------------------------------------------
def test_session_round_trip(tmp_path):
    g = SimGlove(n_channels=4, sensors=SENSORS, seed=1).script([chord(0.2, [1, 2])])
    w = SessionWriter(tmp_path / "s.h5", user="u", fs=2000.0)
    sent = list(g.frames(realtime=False, duration_s=0.5))
    for i, f in enumerate(sent):
        w.add_frame(f, i * 0.005)
    for t, kind, label in g.truth_events():
        w.add_event(t, kind, label, hand=g.hand_id)
    w.close()
    s = load_session(tmp_path / "s.h5")
    got = [f for f, _ in s.frames()]
    assert len(got) == len(sent)
    for a, b in zip(got, sent):
        assert encode(a) == encode(b)
    assert s.events_of("truth")[0]["label"] == "index+middle"


def test_sim_sensor_blocks_survive_the_wire():
    g = SimGlove(n_channels=8, sensors=SENSORS, seed=2)
    frames = list(g.frames(realtime=False, duration_s=0.1))
    with_blocks = [f for f in frames if f.bend is not None]
    assert len(with_blocks) == len(frames) // 2  # 100 Hz
    back = FrameReader().feed(b"".join(encode(f) for f in frames))
    with_fingers = [f for f in back if f.finger_imu is not None]
    assert len(with_fingers) == len(with_blocks) and with_fingers[0].finger_imu.shape == (4, 6)
    assert not any(f.bend is not None and f.finger_imu is not None for f in back)
    # every frame fits one BLE notification (MTU 247 -> 244 bytes of payload)
    assert max(len(encode(f)) for f in frames) <= 244


# ----- intent ------------------------------------------------------------------
def test_gesture_detector_votes_and_refractory():
    gd = GestureDetector(on=0.7, off=0.4, vote_n=2, vote_m=3, refractory_s=0.05)
    seq = [0.1, 0.9, 0.2, 0.9, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9]
    events = []
    for i, p in enumerate(seq):
        events += gd.update(i * 0.01, [0, p, 0, 0, 0])
    kinds = [(round(e.t, 2), e.kind) for e in events]
    # down after 2 of 3 high; up after 2 low; re-press at 0.08 blocked by refractory (until 0.12)
    assert kinds == [(0.03, "down"), (0.07, "up"), (0.14, "down")]


def test_gesture_hold_and_gate():
    gd = GestureDetector(hold_s=0.3, gate=lambda f, t: f != 3)
    ev = []
    for i in range(50):
        ev += gd.update(i * 0.01, [0, 1, 0, 1, 0])
    assert [(e.finger, e.kind) for e in ev] == [(1, "down"), (1, "hold")]
    assert gd.vetoed > 0


def test_chord_decoder_window():
    km = load_keymap()
    cd = ChordDecoder(km, window_s=0.06)
    out = [cd.update(FingerEvent(0.00, 1, "down")), cd.update(FingerEvent(0.03, 2, "down")),
           cd.update(FingerEvent(0.10, 3, "down")),  # too late to join
           cd.update(FingerEvent(0.15, 1, "up")), cd.update(FingerEvent(0.16, 2, "up")),
           cd.update(FingerEvent(0.17, 3, "up"))]
    c = out[-1]
    assert c.fingers == (1, 2) and c.key == km["01100"] == "i"


def test_keymap_is_complete_and_validated(tmp_path):
    km = load_keymap()
    assert len(km) == 32 and sum(len(v) == 1 for v in km.values()) == 26
    bad = tmp_path / "bad.yaml"
    bad.write_text('"01000": a\n"00100": a\n"11111": pause\n"10001": mode\n')
    with pytest.raises(ValueError, match="mapped twice"):
        load_keymap(bad)


def test_one_euro_smooths_noise_but_follows_steps():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    rng = np.random.default_rng(0)
    still = [f(i / 100, 0.01 * rng.normal()) for i in range(100)]
    assert np.std(still[20:]) < 0.004
    step = [f(1 + i / 100, 1.0) for i in range(50)]
    assert step[-1] > 0.95


def test_yaw_pitch_inverts_sim_quaternion():
    for yaw, pitch in [(0.3, -0.2), (-1.0, 0.5)]:
        y, p = yaw_pitch(quat_from_yaw_pitch(yaw, pitch))
        assert abs(y - yaw) < 1e-9 and abs(p - pitch) < 1e-9


def test_cursor_follows_hand_and_clutch_freezes_it():
    c = CursorController(gain=800, accel=0.0)
    dx = sum(c.update(i / 100, quat_from_yaw_pitch(0.002 * i, 0.0))[0] for i in range(100))
    assert 120 < dx < 170  # 0.2 rad * 800 px/rad, minus filter lag
    c.clutch = True
    assert sum(c.update(1 + i / 100, quat_from_yaw_pitch(0.2 + 0.002 * i, 0))[0] for i in range(50)) == 0


def test_pause_releases_held_buttons():
    sink = NullSink()
    m = ModeMachine(sink, start="cursor")
    m.on_finger(FingerEvent(0.0, 1, "down"))
    assert sink.held_buttons == {"left"}
    m.pause(0.1)
    assert sink.held_buttons == set() and m.mode == "paused"
    m.on_finger(FingerEvent(0.2, 1, "down"))
    assert sink.held_buttons == set()  # nothing while paused


# ----- output sinks against mocked backends -----------------------------------
def test_uinput_sink_with_fake_evdev(monkeypatch):
    written = []

    class FakeUInput:
        def __init__(self, caps, name):
            self.caps = caps

        def write(self, *a):
            written.append(a)

        def syn(self):
            written.append("syn")

        def close(self):
            pass

    ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1)
    for i, n in enumerate(["KEY_SPACE", "KEY_BACKSPACE", "KEY_ENTER", "KEY_TAB", "KEY_ESC", "KEY_LEFTSHIFT",
                           "KEY_COMMA", "KEY_DOT", "KEY_APOSTROPHE", "KEY_MINUS", "KEY_SEMICOLON", "KEY_SLASH",
                           "KEY_EQUAL", "BTN_LEFT", "BTN_RIGHT", "BTN_MIDDLE"]
                          + [f"KEY_{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]):
        setattr(ecodes, n, 100 + i)
    monkeypatch.setitem(sys.modules, "evdev", types.SimpleNamespace(UInput=FakeUInput, ecodes=ecodes))
    from glove.hid.uinput_linux import UinputSink

    s = UinputSink()
    s.tap("a")
    s.button("left", True)
    s.move(5, -3)
    s.close()  # releases the held button
    keys = [w for w in written if w != "syn" and w[0] == 1]
    assert keys[0] == (1, ecodes.KEY_A, 1) and keys[1] == (1, ecodes.KEY_A, 0)
    assert (1, ecodes.BTN_LEFT, 0) in keys
    assert (2, 0, 5) in written and (2, 1, -3) in written


def test_pynput_sink_with_fake_module(monkeypatch):
    calls = []

    class Ctl:
        def __init__(self, tag):
            self.tag = tag

        def press(self, k):
            calls.append((self.tag, "press", k))

        def release(self, k):
            calls.append((self.tag, "release", k))

        def move(self, dx, dy):
            calls.append((self.tag, "move", dx, dy))

    key = types.SimpleNamespace(space="SPACE", backspace="BS", enter="ENTER", tab="TAB", esc="ESC", shift="SHIFT")
    kb = types.SimpleNamespace(Controller=lambda: Ctl("kb"), Key=key)
    ms = types.SimpleNamespace(Controller=lambda: Ctl("mouse"), Button=types.SimpleNamespace(left="L", right="R"))
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=kb, mouse=ms))
    from glove.hid.pynput_desktop import PynputSink

    s = PynputSink()
    s.tap("space")
    s.button("right", True)
    s.release_all()
    assert calls[:2] == [("kb", "press", "SPACE"), ("kb", "release", "SPACE")]
    assert ("mouse", "release", "R") in calls


def test_ble_transport_with_fake_bleak():
    from glove.transport.ble import FRAME_CHAR_UUID, BleGlove

    frames = list(SimGlove(n_channels=8, seed=3).frames(realtime=False, duration_s=0.05))

    class Dev:
        name = "AirGlove-R"

    class Scanner:
        @staticmethod
        async def discover(timeout):
            return [types.SimpleNamespace(name="Other"), Dev()]

    class Client:
        def __init__(self, dev):
            pass

        async def connect(self):
            pass

        async def start_notify(self, uuid, cb):
            assert uuid == FRAME_CHAR_UUID
            for f in frames:
                cb(None, bytearray(encode(f)))
            cb(None, bytearray(b"garbage"))

        async def stop_notify(self, uuid):
            pass

        async def disconnect(self):
            pass

    b = BleGlove(client_factory=Client, scanner=Scanner).start()
    it = b.frames()
    got = [next(it) for _ in frames]
    b.close()
    assert [f.seq for f in got] == [f.seq for f in frames]
    assert b.bad_frames == 1 and b.connected == ["AirGlove-R"]


# ----- end to end on the simulator ----------------------------------------------
def test_calibration_profile(profile):
    assert profile.heldout_accuracy is not None and profile.heldout_accuracy >= 0.9
    assert profile.bend_open is not None and np.all(profile.bend_fist > profile.bend_open + 500)
    assert profile.finger_imu_offset.shape == (4, 6)


def _run_sim(profile, actions, seed=5, extra_s=1.5, start_mode="paused", **pipe_kw):
    g = SimGlove(n_channels=8, sensors=SENSORS, seed=seed, tap_rate_hz=0).script(actions)
    sink = NullSink()
    pipe = Pipeline(profile, sink, start_mode=start_mode, **pipe_kw)
    for f in g.frames(realtime=False, duration_s=max(a.t + a.dur for a in actions) + extra_s):
        pipe.feed(f, g.now)
    return g, sink, pipe


def test_types_text_from_paused(profile):
    text = "hello world"
    g, sink, pipe = _run_sim(profile, script_for_text(text))
    assert sink.text == text
    sc = score_taps(pipe.finger_events, g.truth)
    assert sc["recall"] == 1.0 and sc["precision"] == 1.0


def test_nothing_is_typed_while_paused(profile):
    _, sink, pipe = _run_sim(profile, script_for_text("abc", unpause=False))
    assert sink.text == "" and pipe.modes.mode == "paused"


def test_cursor_moves_clicks_and_clutches(profile):
    acts = [move(0.5, 0.25, 0.0, 0.5),  # turn right
            hold(1.5, 0, 0.8), move(1.6, 0.25, 0.0, 0.5),  # same turn with the thumb (clutch) held
            chord(3.0, [1]), move(3.5, 0.0, 0.1, 0.4)]  # left click, then tilt down
    _, sink, _ = _run_sim(profile, acts, start_mode="cursor")
    moves = [e for e in sink.events if e[0] == "move"]
    dx = sum(e[1] for e in moves)
    assert 150 < dx < 300  # only the first turn (~200 px) counts
    assert sum(e[2] for e in moves) > 50
    assert ("button", "left", True) in sink.events and ("button", "left", False) in sink.events


def test_pause_chord_stops_output(profile):
    acts = script_for_text("ab") + [chord(3.0, [0, 1, 2, 3, 4])] + script_for_text("cd", start=3.6, unpause=False)
    _, sink, pipe = _run_sim(profile, acts)
    assert sink.text == "ab" and pipe.modes.mode == "paused"


def test_replay_reproduces_live_detections(profile, tmp_path):
    acts = script_for_text("glove")
    g = SimGlove(n_channels=8, sensors=SENSORS, seed=5, tap_rate_hz=0).script(acts)
    live = Pipeline(profile, NullSink())
    w = SessionWriter(tmp_path / "r.h5", fs=2000.0)
    for i, f in enumerate(g.frames(realtime=False, duration_s=acts[-1].t + 1.5)):
        w.add_frame(f, i * 0.005)
        live.feed(f, i * 0.005)
    w.close()
    again = Pipeline(profile, NullSink())
    for f, host in load_session(tmp_path / "r.h5").frames():
        again.feed(f, host)
    assert [(e.t, e.finger, e.kind) for _, e in again.finger_events] == \
           [(e.t, e.finger, e.kind) for _, e in live.finger_events]
    assert again.sink.text == live.sink.text == "glove"


def test_two_gloves_type_together(profile):
    pair = SimPair.make(n_channels=8, sensors=SENSORS, tap_rate_hz=0)
    pair.left.script(script_for_text("hi"))
    pair.right.script(script_for_text("yo", start=3.0, unpause=False))
    sink = NullSink()
    pipe = Pipeline(profile, sink)  # same decoder for both hands: the simulated arms match
    for f in pair.frames(realtime=False, duration_s=5.0):
        pipe.feed(f, pair.left.now)
    assert sink.text == "hiyo"
    assert set(pipe.hands) == {0, 1}


def test_cli_end_to_end(tmp_path, capsys):
    from glove.cli import main

    assert main(["calibrate", "--sim", "--fast", "--quiet", "--reps", "5", "--user", "t",
                 "--profiles-dir", str(tmp_path / "p"), "--sessions-dir", str(tmp_path / "s")]) == 0
    prof = str(tmp_path / "p" / "t" / "profile.joblib")
    assert main(["run", "--sim", "--fast", "--profile", prof, "--type-text", "ok"]) == 0
    assert "typed: 'ok'" in capsys.readouterr().out
    assert main(["record", "--sim", "--fast", "--duration", "8", "--out", str(tmp_path / "r.h5")]) == 0
    assert main(["replay", str(tmp_path / "r.h5"), "--profile", prof]) == 0
    assert "recall 1.000" in capsys.readouterr().out
    assert main(["bench", "--profile", prof, "--text", "abc"]) == 0
    assert "estimated p95 end to end" in capsys.readouterr().out
