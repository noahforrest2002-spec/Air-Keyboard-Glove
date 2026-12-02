"""Command-line entry point: ``glove <command>``."""

from __future__ import annotations

import argparse
import time
from collections import deque

import numpy as np

from glove.dsp.quality import channel_quality
from glove.protocol.packet import SeqTracker

STUBS = {
    "record": "Record a labelled session to HDF5 (phase 1)",
    "label": "Run MediaPipe camera labelling on a session (phase 4)",
    "train": "Train a decoder from recorded sessions (phase 1)",
    "calibrate": "Run the 2-minute per-wearing calibration (phase 1)",
    "run": "Live decoding to virtual keyboard/mouse (phase 1-2)",
    "replay": "Feed a recorded session through the live path",
    "bench": "Measure per-stage latency",
}


def stream(args: argparse.Namespace) -> int:
    """Print frame rate, dropouts, CRC errors and per-channel quality once a second."""
    if args.sim:
        from glove.transport.sim import SimGlove

        src = SimGlove(n_channels=args.channels, sample_rate_hz=args.rate)
        frames = src.frames(realtime=not args.fast, duration_s=args.duration)
        reader = None
    else:
        from glove.transport.serial import SerialGlove

        src = SerialGlove(args.port, args.baud)
        print(f"Reading {src.port}")
        frames = src.frames()
        reader = src.reader

    seq = SeqTracker()
    window = deque(maxlen=args.rate)  # last ~1 s of samples
    n_frames = 0
    last_report = time.monotonic()
    started = last_report
    simulated_s = 0.0
    for f in frames:
        seq.update(f.seq)
        window.extend(f.emg)
        n_frames += 1
        simulated_s += len(f.emg) / args.rate
        now = time.monotonic()
        elapsed = simulated_s if args.fast else now - last_report
        if elapsed >= 1.0:
            q = channel_quality(np.array(window), fs=args.rate, mains_hz=args.mains)
            chans = "  ".join(
                f"ch{i + 1}:{'ok' if c.ok else ','.join(c.flags)}(sd {c.std_counts:.0f})"
                for i, c in enumerate(q)
            )
            crc = reader.crc_errors if reader else 0
            print(f"{n_frames / elapsed:6.1f} frames/s  dropped {seq.dropped}  crc {crc}  {chans}",
                  flush=True)
            n_frames, last_report, simulated_s = 0, now, 0.0
        if args.duration and now - started >= args.duration and not args.sim:
            break
    return 0


def pretrain(args: argparse.Namespace) -> int:
    from glove.pretrain.train import TrainConfig, train

    cfg = TrainConfig.load(args.config, steps=args.steps, out_dir=args.out, device=args.device,
                           batch_size=args.batch_size, num_workers=args.workers)
    if args.data_root:
        from pathlib import Path

        for sc in cfg.sources.values():
            sc.root = str(Path(args.data_root) / Path(sc.root).relative_to("data")) \
                if sc.root.startswith("data/") else str(Path(args.data_root) / sc.root)
    train(cfg)
    return 0


def data_download(args: argparse.Namespace) -> int:
    from glove.pretrain.download import download

    download(args.dataset, args.root, mini=args.mini, sessions=args.sessions, users=args.users,
             files_per_user=args.files_per_user, subjects=args.subjects,
             url_template=args.url_template, unpack_only=args.unpack_only)
    return 0


def probe(args: argparse.Namespace) -> int:
    from glove.pretrain.datasets import Emg2Pose
    from glove.pretrain.probe import load_encoder, pose_probe

    src = Emg2Pose(args.root, val_users=args.val_users)
    for label, path in [("random init", None)] + [(p, p) for p in args.checkpoints]:
        r = pose_probe(load_encoder(path), src, n_windows=args.windows)
        print(f"{label}: train R2 {r['train_r2']:.3f}  held-out-user R2 {r['heldout_user_r2']:.3f}"
              f"  ({r['train_frames']} / {r['heldout_frames']} frames)")
    return 0


def export(args: argparse.Namespace) -> int:
    from glove.models.export import export_onnx
    from glove.pretrain.probe import load_encoder

    print(f"wrote {export_onnx(load_encoder(args.checkpoint), args.out)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="glove", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("stream", help="Stream from a glove (or the simulator) and report signal health")
    src = s.add_mutually_exclusive_group()
    src.add_argument("--port", default="auto", help="serial port, e.g. /dev/ttyACM0 (default: auto)")
    src.add_argument("--sim", action="store_true", help="use the synthetic glove instead of hardware")
    s.add_argument("--baud", type=int, default=921600)
    s.add_argument("--rate", type=int, default=2000, help="EMG sample rate in Hz")
    s.add_argument("--channels", type=int, default=4, help="channels for --sim")
    s.add_argument("--mains", type=float, default=50.0, help="mains frequency for the hum check")
    s.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    s.add_argument("--fast", action="store_true", help="with --sim, run faster than real time")
    s.set_defaults(func=stream)

    p = sub.add_parser("pretrain", help="Pretrain the encoder on public sEMG datasets (GPU recommended)")
    p.add_argument("--config", default="config/pretrain.yaml")
    p.add_argument("--data-root", help="folder holding the downloaded datasets (default: paths in config)")
    p.add_argument("--out", help="output folder (default: out_dir in config)")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--device", help="cuda, mps, cpu or auto")
    p.set_defaults(func=pretrain)

    d = sub.add_parser("data", help="Manage public datasets")
    dsub = d.add_subparsers(dest="data_command", required=True)
    dl = dsub.add_parser("download", help="Download a dataset, or part of it")
    dl.add_argument("dataset", choices=["emg2pose", "emg2qwerty", "neuromotor", "ninapro_db2"])
    dl.add_argument("--root", default="data")
    dl.add_argument("--mini", action="store_true", help="small official subset (emg2pose, neuromotor)")
    dl.add_argument("--sessions", type=int, help="emg2qwerty: stream only the first N sessions")
    dl.add_argument("--users", type=int, help="emg2pose: stream only the first N users")
    dl.add_argument("--files-per-user", type=int, default=10)
    dl.add_argument("--subjects", type=int, nargs="+", help="ninapro_db2 subjects (default 1-40)")
    dl.add_argument("--url-template", help="ninapro_db2 zip URL with {n} for the subject number")
    dl.add_argument("--unpack-only", action="store_true", help="ninapro_db2: unpack zips already in place")
    dl.set_defaults(func=data_download)

    pr = sub.add_parser("probe", help="Linear-probe encoders on emg2pose joint angles for held-out users")
    pr.add_argument("checkpoints", nargs="*", help="encoder.pt or last.pt files (random init is always included)")
    pr.add_argument("--root", default="data/emg2pose")
    pr.add_argument("--val-users", nargs="*", help="users to hold out (default: official split)")
    pr.add_argument("--windows", type=int, default=64)
    pr.set_defaults(func=probe)

    ex = sub.add_parser("export", help="Export a trained encoder to ONNX")
    ex.add_argument("checkpoint")
    ex.add_argument("--out", default="models/encoder.onnx")
    ex.set_defaults(func=export)

    for name, help_text in STUBS.items():
        sub.add_parser(name, help=help_text).set_defaults(func=None)

    args = parser.parse_args(argv)
    if args.func is None:
        print(f"'glove {args.command}' is not implemented yet. See docs/backend-plan.md.")
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
