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

    for name, help_text in STUBS.items():
        sub.add_parser(name, help=help_text).set_defaults(func=None)

    args = parser.parse_args(argv)
    if args.func is None:
        print(f"'glove {args.command}' is not implemented yet. See docs/backend-plan.md.")
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
