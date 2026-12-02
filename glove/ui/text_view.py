"""Terminal version of the live viewer, for when there is no screen (e.g. over SSH)."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable

import numpy as np

from glove.ui.model import FINGERS, HandView, ViewerModel

BLOCKS = " ▏▎▍▌▋▊▉█"


def bar(value: float, full: float, width: int = 24) -> str:
    frac = 0.0 if full <= 0 else max(0.0, min(1.0, value / full))
    cells = frac * width
    whole = int(cells)
    part = BLOCKS[int((cells - whole) * 8)] if whole < width else ""
    return ("█" * whole + part).ljust(width)


def render_text(v: HandView | None) -> str:
    if v is None:
        return "waiting for the glove…"
    lines = [v.status(), ""]
    full = max(50.0, float(v.level.max()) * 1.2)
    for i in range(v.n_channels):
        health = "ok" if not v.flags[i] else ", ".join(v.flags[i]).upper()
        lines.append(f"ch{i + 1}  {bar(v.level[i], full)} {v.level[i]:7.1f}  mean {v.raw_mean[i]:6.0f}  {health}")
    if v.activations is not None:
        lines += ["", "fingers  " + "  ".join(f"{f[:3]} {bar(a, 1.0, 6)}" for f, a in zip(FINGERS, v.activations))]
    if v.bend is not None:
        vals = v.curl if v.curl is not None else v.bend / 4095
        lines += ["pots     " + "  ".join(f"{f[:3]} {bar(np.nan_to_num(c), 1.0, 6)}" for f, c in zip(FINGERS, vals))]
    if v.yaw_pitch is not None:
        lines += [f"hand     yaw {v.yaw_pitch[0]:+6.1f}°  pitch {v.yaw_pitch[1]:+6.1f}°"]
    return "\n".join(lines)


def run_text(frames: Iterable, model: ViewerModel, duration: float | None = None, refresh_s: float = 0.25,
             out=None, clock=time.monotonic, sim=None, reader=None) -> str:
    """Feed frames and redraw the terminal; returns the last screen (for tests)."""
    out = out or sys.stdout
    def now_s() -> float:
        return sim.now if sim is not None else clock()

    start = last = now_s()
    screen = ""
    for f in frames:
        model.feed(f)
        if reader is not None:
            model.crc_errors = reader.crc_errors
        now = now_s()
        if now - last >= refresh_s:
            last = now
            screen = render_text(model.view())
            out.write("\x1b[H\x1b[2J" + screen + "\n")
            out.flush()
        if duration is not None and now - start >= duration:
            break
    return screen
