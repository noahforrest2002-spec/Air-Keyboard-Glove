"""Command-line entry point: ``glove <command>``."""

from __future__ import annotations

import argparse

COMMANDS = {
    "stream": "Connect to a glove and stream data to the bus (stage 1)",
    "record": "Record a labelled session to HDF5 (stage 1)",
    "label": "Run MediaPipe camera labelling on a session (stage 3)",
    "train": "Train a decoder from recorded sessions (stage 1)",
    "calibrate": "Run the 2-minute per-wearing calibration (stage 1)",
    "run": "Live decoding to virtual keyboard/mouse (stage 1-2)",
    "replay": "Feed a recorded session through the live path",
    "bench": "Measure per-stage latency",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="glove", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        sub.add_parser(name, help=help_text)
    args = parser.parse_args(argv)
    print(f"'glove {args.command}' is not implemented yet. See docs/backend-plan.md.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
