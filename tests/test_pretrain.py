"""Pretraining pipeline tests on tiny synthetic files that mirror each dataset's real layout."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")
pd = pytest.importorskip("pandas")
pytest.importorskip("tables")

from scipy.io import savemat

from glove.dsp.filters import StreamFilter
from glove.dsp.quality import channel_quality
from glove.models.encoder import Encoder, EncoderConfig
from glove.pretrain.batches import make_batch
from glove.pretrain.datasets import Emg2Pose, Emg2Qwerty, NeuromotorGestures, NinaproDB2
from glove.pretrain.glovify import glovify

FS = 2000
N = 12 * FS  # 12 s per fake recording
RNG = np.random.default_rng(0)


def _emg(n, c=16):
    return (RNG.normal(0, 1, (n, c)) * RNG.uniform(1, 10, c)).astype(np.float32)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    t = 1.6e9 + np.arange(N) / FS

    d = root / "emg2pose"
    d.mkdir()
    for i, (user, split) in enumerate([("u1", "train"), ("u2", "train"), ("u3", "val")]):
        dt = np.dtype([("time", "<f8"), ("joint_angles", "<f4", (20,)), ("emg", "<f4", (16,))])
        ts = np.zeros(N, dt)
        ts["time"], ts["emg"] = t, _emg(N)
        ts["joint_angles"] = np.sin(np.arange(N)[:, None] / 500 + np.arange(20))
        with h5py.File(d / f"rec{i}_left.hdf5", "w") as f:
            g = f.create_group("emg2pose")
            g.create_dataset("timeseries", data=ts)
            g.attrs.update(user=user, split=split, sample_rate=2000.0, side="left", stage="s")

    d = root / "emg2qwerty"
    d.mkdir()
    dt = np.dtype([("emg_right", "<f4", (16,)), ("time", "<f8"), ("emg_left", "<f4", (16,))])
    ts = np.zeros(N, dt)
    ts["time"], ts["emg_left"], ts["emg_right"] = t, _emg(N), _emg(N)
    keys = [{"key": k, "start": 1.6e9 + 0.5 + 0.2 * i, "end": 1.6e9 + 0.6 + 0.2 * i}
            for i, k in enumerate(list("hello") + ["Key.space", "Key.shift", "W", "Key.backspace"])]
    with h5py.File(d / "s1.hdf5", "w") as f:
        g = f.create_group("emg2qwerty")
        g.create_dataset("timeseries", data=ts)
        g.attrs.update(user="q1", condition="on_keyboard", daq_sample_rate=2000.0,
                       keystrokes=json.dumps(keys))

    d = root / "neuromotor" / "discrete_gestures"
    d.mkdir(parents=True)
    name = "discrete_gestures_user_007_dataset_000.hdf5"
    dt = np.dtype([("emg", "<f4", (16,)), ("time", "<f8")])
    ts = np.zeros(N, dt)
    ts["time"], ts["emg"] = t, _emg(N)
    with h5py.File(d / name, "w") as f:
        f.create_dataset("data", data=ts).attrs["task"] = "discrete_gestures"
    ev_t = 1.6e9 + np.arange(1, 11)
    pd.DataFrame({"name": ["index_press", "index_release"] * 5, "time": ev_t}).to_hdf(d / name, key="prompts")
    pd.DataFrame({"start": [t[0]], "end": [t[-1]], "split": ["train"], "dataset_number": [0],
                  "user_number": [7], "dataset": [name]}).to_csv(d / "discrete_gestures_corpus.csv", index=False)

    d = root / "ninapro_db2"
    d.mkdir()
    labels = np.repeat(np.arange(N // FS) % 3, FS)[:, None]  # 0,1,2 within exercise 2
    savemat(d / "S1_E2_A1.mat", {"emg": _emg(N, 12), "restimulus": labels, "glove": np.zeros((N, 22))})
    return root


def test_loaders_read_real_layouts(data_root):
    rng = np.random.default_rng(0)
    pose = Emg2Pose(data_root / "emg2pose")
    assert {r.split for r in pose.recordings} == {"train", "val"}
    s = pose.random_window(rng, 4000)
    assert s.emg[0].shape == (4000, 16) and s.pose.shape == (4000, 20)

    q = Emg2Qwerty(data_root / "emg2qwerty", val_users=[])
    assert [c for _, c in q.recordings[0].meta["keys"]] == list("hello ") + ["w", "⌫"]
    s = q.read(q.recordings[0], 0, 4 * FS)
    assert len(s.emg) == 2 and s.text == "hello w⌫"[: len(s.text)] and s.text.startswith("hello")

    g = NeuromotorGestures(data_root / "neuromotor")
    s = g.read(g.recordings[0], 0, 4 * FS)
    assert set(np.unique(s.gesture)) == {0, 1, 2}  # none, index_press, index_release
    assert (s.gesture == 1).sum() == 2 * int(0.1 * FS)  # two presses in the first 4 s

    n = NinaproDB2(data_root / "ninapro_db2")
    s = n.read(n.recordings[0], 0, 3 * FS)
    assert s.emg[0].shape == (3 * FS, 8)
    assert set(np.unique(s.gesture)) == {0, 18, 19}  # exercise C labels offset by 17


def test_glovify_looks_like_glove_data():
    rng = np.random.default_rng(1)
    x = _emg(4 * FS + 500)
    counts, model_in = glovify(x, FS, rng, warmup=500)
    assert counts.shape == model_in.shape == (4 * FS, 8)
    assert counts.dtype == np.uint16 and counts.max() <= 4095
    assert 1700 < np.median(counts) < 2400  # mid-rail bias
    assert all(c.ok for c in channel_quality(counts, fs=FS) if "flat" not in c.flags)
    assert abs(np.sqrt(np.mean(model_in**2)) - 1) < 0.05


def test_stream_filter_matches_batch():
    x = RNG.normal(0, 1, (5000, 8))
    f = StreamFilter(8)
    whole = f.apply(x)
    f.reset()
    parts = np.concatenate([f(x[i : i + 37]) for i in range(0, 5000, 37)])
    np.testing.assert_allclose(parts, whole, atol=1e-10)


def test_encoder_is_causal():
    enc = Encoder(EncoderConfig(dim=32, dilations=(1, 2, 4))).eval()
    x = torch.randn(1, 8, 4000)
    with torch.no_grad():
        full = enc(x)
        prefix = enc(x[:, :, :2000])
    torch.testing.assert_close(full[:, :100], prefix, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", ["emg2pose", "emg2qwerty", "neuromotor_gestures", "ninapro_db2"])
def test_each_task_trains(data_root, name):
    from glove.pretrain.datasets import SOURCES
    from glove.pretrain.train import GloveModel, batch_losses

    roots = {"emg2pose": "emg2pose", "emg2qwerty": "emg2qwerty",
             "neuromotor_gestures": "neuromotor", "ninapro_db2": "ninapro_db2"}
    src = SOURCES[name](data_root / roots[name], val_users=[])
    torch.manual_seed(0)
    model = GloveModel(EncoderConfig(dim=32, dilations=(1, 2), dropout=0.0), {name: src})
    b = make_batch(src, np.random.default_rng(0), 4, window_s=2.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        loss, _ = batch_losses(model, b, torch.Generator().manual_seed(0), 0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and losses[-1] < losses[0]


def test_train_cli_end_to_end(data_root, tmp_path, capsys):
    from glove.cli import main
    from glove.pretrain.probe import load_encoder

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"""
sources:
  emg2pose: {{root: {data_root / 'emg2pose'}}}
  neuromotor_gestures: {{root: {data_root / 'neuromotor'}, val_users: []}}
  ninapro_db2: {{root: {tmp_path / 'nope'}}}
steps: 4
batch_size: 2
window_s: 1.0
warmup_steps: 2
eval_every: 2
eval_batches: 1
ckpt_every: 2
num_workers: 0
device: cpu
encoder: {{dim: 16, dilations: [1, 2]}}
""")
    out = tmp_path / "run"
    assert main(["pretrain", "--config", str(cfg), "--out", str(out)]) == 0
    assert (out / "encoder.pt").exists() and (out / "metrics.csv").exists()
    assert "skip ninapro_db2" in capsys.readouterr().out
    enc = load_encoder(str(out / "encoder.pt"))
    assert enc.cfg.dim == 16
    # resuming at the final step is a no-op that still writes the encoder
    assert main(["pretrain", "--config", str(cfg), "--out", str(out)]) == 0


def test_streaming_encoder_and_onnx(tmp_path):
    from glove.models.export import export_onnx
    from glove.models.runtime import StreamingEncoder
    from glove.transport.sim import SimGlove

    enc = Encoder(EncoderConfig(dim=16, dilations=(1, 2)))
    live = StreamingEncoder(enc)
    sim = SimGlove(n_channels=8)
    frames = [live.push(f.emg) for f in sim.frames(realtime=False, duration_s=1.0)]
    assert sum(len(f) for f in frames) == 100  # 100 Hz
    assert all(f.shape[1] == 16 for f in frames)

    ort = pytest.importorskip("onnxruntime")
    path = export_onnx(enc, tmp_path / "enc.onnx", window_samples=2000)
    x = torch.randn(1, 8, 3000)
    got = ort.InferenceSession(str(path)).run(None, {"emg": x.numpy()})[0]
    with torch.no_grad():
        want = enc.eval()(x).numpy()
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_finetune_taps_on_simulator():
    from glove.models.finetune import finetune
    from glove.transport.sim import SimGlove

    sim = SimGlove(n_channels=8, tap_rate_hz=1.5, seed=3)
    emg = np.concatenate([f.emg for f in sim.frames(realtime=False, duration_s=90)])
    windows, labels = [], []
    for idx, finger in sim.taps:
        lo, hi = idx - 900, idx + 300  # 0.45 s before to 0.15 s into the burst
        if lo >= 0 and hi <= len(emg):
            windows.append(emg[lo:hi])
            labels.append(finger)
    torch.manual_seed(0)
    enc = Encoder(EncoderConfig(dim=64, dilations=(1, 2, 4)))
    half = len(windows) // 2
    clf = finetune(enc, windows[:half], labels[:half])
    acc = clf.score(windows[half:], labels[half:])
    assert acc > 0.5, acc  # 5 fingers, chance = 0.2
