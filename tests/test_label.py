"""Camera labelling: tap detection, tuning, alignment and training from camera labels."""

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("sklearn")

from glove.label.align import align_session
from glove.label.camera import load_camera, save_camera
from glove.label.landmarks import finger_heights
from glove.label.sim import render
from glove.label.taps import TapParams, detect
from glove.label.tune import KeyPress, grid_search, key_to_finger, match
from glove.record.session import SessionWriter, load_session
from glove.transport.sim import SimGlove


def sim_session(path, seed=4, latency=0.08, duration=40.0, rate=1.2):
    g = SimGlove(n_channels=8, sensors=("bend",), seed=seed, tap_rate_hz=rate)
    g.curl_log = []
    w = SessionWriter(path, fs=2000.0)
    for f in g.frames(realtime=False, duration_s=duration):
        w.add_frame(f, g.now)
    w.close()
    t, lm = render(g.curl_log, hand=1, latency_s=latency, seed=seed)
    save_camera(path, t, lm, source="sim")
    return g


def test_finger_height_ignores_hand_size_and_position():
    g = SimGlove(n_channels=4, sensors=("bend",), seed=1, tap_rate_hz=2.0)
    g.curl_log = []
    list(g.frames(realtime=False, duration_s=3))
    _, lm = render(g.curl_log, hand=1, noise=0.0, drop_p=0.0)
    h = finger_heights(lm[:, 1])
    big = lm[:, 1].copy()
    big[..., :2] = big[..., :2] * 1.7 + 0.1  # closer to the camera and shifted
    np.testing.assert_allclose(finger_heights(big), h, atol=1e-9)


def test_detects_simulated_taps():
    g = SimGlove(n_channels=8, sensors=("bend",), seed=3, tap_rate_hz=1.5)
    g.curl_log = []
    list(g.frames(realtime=False, duration_s=30))
    t, lm = render(g.curl_log, hand=1, latency_s=0.0)
    taps = detect(t, lm)
    truth = [(tr["t"], tr["fingers"][0]) for tr in g.truth]
    keys = [KeyPress(tt + 0.08, "", 1, f) for tt, f in truth]  # a key bottoms out ~80 ms after onset
    m = match(taps, keys)
    assert m["precision"] >= 0.95 and m["recall"] >= 0.95, m
    onset_err = [min(abs(tp.t - tt) for tp in taps if tp.finger == f) for tt, f in truth]
    assert np.median(onset_err) < 0.03


def test_tuning_recovers_from_bad_settings():
    g = SimGlove(n_channels=8, sensors=("bend",), seed=5, tap_rate_hz=1.5)
    g.curl_log = []
    list(g.frames(realtime=False, duration_s=25))
    t, lm = render(g.curl_log, hand=1)
    keys = [KeyPress(tr["t"] + 0.08, "", 1, tr["fingers"][0]) for tr in g.truth]
    bad = TapParams(v_down=40.0)  # far too strict: finds nothing
    assert match(detect(t, lm, bad), keys)["f1"] == 0.0
    best, m = grid_search(t, lm, keys, bad)
    assert m["f1"] >= 0.95 and best.v_down < 40.0


def test_keys_map_to_touch_typing_fingers():
    assert key_to_finger("f") == (0, 1)  # left index
    assert key_to_finger("k") == (1, 2)  # right middle
    assert key_to_finger("q") == (0, 4)
    assert key_to_finger(" ") is None


def test_camera_track_round_trip(tmp_path):
    t = np.arange(5) / 30.0
    lm = np.random.default_rng(0).random((5, 2, 21, 3))
    lm[2, 0] = np.nan
    p = tmp_path / "s.h5"
    SessionWriter(p, fs=2000.0).close()
    save_camera(p, t, lm, source="test")
    t2, lm2 = load_camera(p)
    np.testing.assert_allclose(t2, t)
    np.testing.assert_allclose(lm2, lm.astype(np.float32), equal_nan=True)


def test_alignment_recovers_the_camera_delay(tmp_path):
    lags = {}
    for lat in (0.05, 0.20):
        p = tmp_path / f"s{lat}.h5"
        g = sim_session(p, latency=lat)
        lags[lat] = align_session(p)[1]["lag_s"]
        ev = load_session(p).events_of("camera")
        truth = [(tr["t"], tr["label"]) for tr in g.truth]
        err = [min(abs(e["t"] - tt) for tt, lab in truth if lab == e["label"]) for e in ev]
        assert len(ev) >= 0.9 * len(truth) and np.median(err) < 0.02
    assert abs((lags[0.20] - lags[0.05]) - 0.15) < 0.01


def test_camera_labels_train_as_well_as_true_labels(tmp_path):
    from glove.models.classical import TapDecoder

    p = tmp_path / "cam.h5"
    sim_session(p, seed=6, duration=60.0)
    align_session(p)
    cam_dec = TapDecoder().fit_sessions([load_session(p)])

    # same kind of session, labelled with the simulator's ground truth
    q = tmp_path / "truth.h5"
    g = sim_session(q, seed=6, duration=60.0)
    import h5py

    from glove.record.session import EVENT_DTYPE

    with h5py.File(q, "a") as f:
        rows = [(t, 1, k.encode(), lab.encode()) for t, k, lab in g.truth_events()]
        del f["events"]
        f["events"] = np.array(rows, EVENT_DTYPE)
    truth_dec = TapDecoder().fit_sessions([load_session(q)])

    # score both on a fresh session with ground truth
    r = tmp_path / "test.h5"
    g2 = sim_session(r, seed=7, duration=40.0)
    test = load_session(r)
    acc = {}
    for name, dec in (("camera", cam_dec), ("truth", truth_dec)):
        hd = test.hands[1]
        from glove.models.classical import label_windows

        x = dec.features(hd.emg)
        ends = hd.sample_times(test.fs)[dec.cfg.win - 1 :: dec.cfg.hop][: len(x)]
        y, keep = label_windows(ends, [(tr["t"], tr["fingers"]) for tr in g2.truth], dec.cfg)
        pred = dec.predict_proba(x[keep]) > 0.5
        acc[name] = float((pred == y[keep].astype(bool)).mean())
    assert acc["camera"] >= acc["truth"] - 0.03, acc


def test_label_cli_on_the_simulator(tmp_path, capsys):
    from glove.cli import main

    p = str(tmp_path / "lab.h5")
    assert main(["label", "record", "--camera", "sim", "--duration", "20", "--out", p]) == 0
    assert main(["label", "detect", p]) == 0
    assert main(["label", "align", p]) == 0
    out = capsys.readouterr().out
    assert "taps in 20 s" in out and "written as labels" in out


def test_mediapipe_runs_if_installed():
    pytest.importorskip("mediapipe")
    from glove.label.camera import CACHE, HandTracker

    if not (CACHE / "hand_landmarker.task").exists():
        pytest.skip("hand model not downloaded")
    try:
        tr = HandTracker()
    except OSError as e:  # missing system graphics libraries (e.g. libGLESv2) on this machine
        pytest.skip(f"MediaPipe can't load here: {e}")
    try:
        lm = tr.process(np.zeros((240, 320, 3), np.uint8), 0.0)
        assert lm.shape == (2, 21, 3) and not np.isfinite(lm).any()  # no hands in a blank frame
    finally:
        tr.close()
