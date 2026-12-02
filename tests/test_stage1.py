import numpy as np

from glove.cli import main
from glove.dsp.quality import channel_quality
from glove.protocol.packet import ADC_MAX, FrameReader, encode
from glove.transport.sim import SimGlove

FS = 2000


def test_sim_frames_are_valid_12bit_and_survive_the_wire():
    sim = SimGlove(n_channels=4, sample_rate_hz=FS, tap_rate_hz=3.0)
    frames = list(sim.frames(realtime=False, duration_s=2.0))
    assert len(frames) == 400
    reader = FrameReader()
    out = reader.feed(b"".join(encode(f) for f in frames))
    assert [f.seq for f in out] == [f.seq for f in frames]
    emg = np.concatenate([f.emg for f in out])
    assert emg.shape == (4000, 4) and emg.max() <= ADC_MAX
    assert sim.taps, "expected some simulated taps in 2 s"


def test_quality_flags_saturated_flat_and_hum():
    t = np.arange(FS) / FS
    rng = np.random.default_rng(1)
    good = 2048 + rng.normal(0, 30, FS)
    saturated = np.clip(2048 + rng.normal(0, 3000, FS), 0, ADC_MAX)
    flat = np.full(FS, 2048.0)
    hum = 2048 + 300 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 5, FS)
    q = channel_quality(np.column_stack([good, saturated, flat, hum]), fs=FS)
    assert [c.flags for c in q] == [[], ["saturated"], ["flat"], ["hum"]]


def test_sim_signal_passes_quality_checks():
    sim = SimGlove(n_channels=8, sample_rate_hz=FS)
    emg = np.concatenate([f.emg for f in sim.frames(realtime=False, duration_s=1.0)])
    assert all(c.ok for c in channel_quality(emg, fs=FS))


def test_stream_cli_with_simulator(capsys):
    assert main(["stream", "--sim", "--fast", "--duration", "2", "--channels", "4"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "frames/s" in ln]
    assert len(lines) == 2
    assert "dropped 0" in lines[0] and "ch4:ok" in lines[0]


def test_serial_transport_over_loopback():
    from glove.transport.serial import SerialGlove

    sim = SimGlove(n_channels=4, sample_rate_hz=FS)
    # loop:// buffers at most 4 KB, so keep the burst small
    sent = list(sim.frames(realtime=False, duration_s=0.1))
    with SerialGlove("loop://", timeout_s=0.05) as glove:
        glove._ser.write(b"\xffnoise" + b"".join(encode(f) for f in sent))
        got = []
        for f in glove.frames():
            got.append(f)
            if len(got) == len(sent):
                break
    assert [f.seq for f in got] == [f.seq for f in sent]
    np.testing.assert_array_equal(got[-1].emg, sent[-1].emg)
