"""Live viewer: the display-free model, the terminal view, and (where Qt runs) the window."""

import io
import os

import numpy as np
import pytest

from glove.transport.sim import SimGlove, chord
from glove.ui.model import ViewerModel
from glove.ui.text_view import render_text, run_text

SENSORS = ("quat", "bend", "finger")


def _broken(frames, flat_ch=2, stuck_ch=5):
    """A lead off (flat at mid-rail) and a board stuck at the top rail."""
    for f in frames:
        emg = f.emg.copy()
        emg[:, flat_ch] = 2048
        emg[:, stuck_ch] = 4095
        f.emg = emg
        yield f


def test_model_flags_bad_channels_and_tracks_sensors():
    g = SimGlove(n_channels=8, sensors=SENSORS, seed=1).script([chord(0.5, [1, 2])])
    m = ViewerModel(seconds=2.0, clock=lambda: 0.0)
    for f in _broken(g.frames(realtime=False, duration_s=1.5)):
        m.feed(f)
    v = m.view()
    assert v.traces.shape == (3000, 8) and v.t[-1] == 0 and v.t[0] < -1.4
    assert v.flags[2] == ["flat"] and "saturated" in v.flags[5]
    assert all(not v.flags[i] for i in (0, 1, 3, 4, 6, 7))
    assert v.raw_mean[5] == 4095
    assert v.bend.shape == (5,) and v.finger_imu.shape == (4, 6) and v.yaw_pitch is not None
    assert "check ch3 flat, ch6 saturated" in v.status()
    assert v.activations is None  # no profile given


def test_text_view_shows_health_and_levels():
    g = SimGlove(n_channels=4, sensors=SENSORS, seed=2)
    out = io.StringIO()
    screen = run_text(_broken(g.frames(realtime=False), flat_ch=1, stuck_ch=3), ViewerModel(), duration=1.2,
                      out=out, sim=g)
    assert "ch2" in screen and "FLAT" in screen and "SATURATED" in screen
    assert "hand     yaw" in screen and "pots" in screen
    assert out.getvalue().count("\x1b[2J") >= 3  # redrawn several times
    assert render_text(None) == "waiting for the glove…"


def test_cli_text_view(capsys):
    from glove.cli import main

    assert main(["view", "--sim", "--fast", "--text", "--duration", "1", "--channels", "4"]) == 0
    assert "all channels ok" in capsys.readouterr().out


def test_model_shows_finger_activations_with_a_profile(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("sklearn")
    from glove.calib.protocol import QuietPrompter, build_profile, default_steps, run_protocol
    from glove.record.session import SessionWriter

    g = SimGlove(n_channels=8, sensors=SENSORS, seed=5, tap_rate_hz=0)
    w = SessionWriter(tmp_path / "c.h5", fs=2000.0)
    run_protocol(g.frames(realtime=False), w, default_steps(reps=4, chords=False), QuietPrompter(), glove=g)
    w.close()
    prof = build_profile(tmp_path / "c.h5", "t")

    g2 = SimGlove(n_channels=8, sensors=SENSORS, seed=5, tap_rate_hz=0).script([chord(0.5, [2], dur=0.4)])
    m = ViewerModel(profile=prof)
    peak = np.zeros(5)
    for f in g2.frames(realtime=False, duration_s=1.2):
        m.feed(f)
        v = m.view()
        if v.activations is not None:
            peak = np.maximum(peak, v.activations)
    assert peak[2] > 0.9 and peak[[0, 1, 3, 4]].max() < 0.5  # middle finger only
    assert m.view().curl is not None


def test_window_renders_offscreen(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        import pyqtgraph  # noqa: F401
        from PyQt6.QtWidgets import QApplication  # noqa: F401
    except Exception as e:  # noqa: BLE001 - no Qt / no display libraries on this machine
        pytest.skip(f"Qt not available: {e}")
    from glove.ui.live_view import run_window

    g = SimGlove(n_channels=8, sensors=SENSORS, seed=3, tap_rate_hz=2.0)
    shot = tmp_path / "view.png"
    run_window(g.frames(realtime=False), ViewerModel(), screenshot=str(shot), feed_seconds=2.0)
    assert shot.exists() and shot.stat().st_size > 10_000
