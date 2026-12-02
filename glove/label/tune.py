"""Tune the tap detector against real key presses.

Type prompted text on your laptop's keyboard while the webcam watches your hands. Each
key press is timestamped and assigned to its finger by standard touch typing (the air
keyboard's layout), which gives exact ground truth. A grid search then picks the
``TapParams`` with the best F1 score.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from glove.label.taps import Tap, TapParams, detect


@dataclass
class KeyPress:
    t: float  # host seconds (time.monotonic)
    char: str
    hand: int
    finger: int


def key_to_finger(char: str) -> tuple[int, int] | None:
    """(hand, finger) a touch typist uses for ``char``; None for keys with no single finger (space)."""
    from glove.intent.airkeys import load_layout

    layout = load_layout()
    k = {" ": None, "\n": "enter", "\x7f": "backspace"}.get(char, char.lower())
    if k is None or k not in layout:
        return None
    p = layout[k]
    return p.hand, p.finger


def read_keys(stop: threading.Event, out: list[KeyPress]) -> None:
    """Read single key presses from the terminal with timestamps until ``stop`` is set."""
    if sys.platform == "win32":
        import msvcrt

        while not stop.is_set():
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                _record(ch, out)
            else:
                time.sleep(0.002)
        return
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                _record(sys.stdin.read(1), out)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _record(ch: str, out: list[KeyPress]) -> None:
    t = time.monotonic()
    hf = key_to_finger(ch)
    if hf is not None:
        out.append(KeyPress(t, ch, *hf))


# ----- scoring ---------------------------------------------------------------------
def match(taps: list[Tap], keys: list[KeyPress], tol: float = 0.1) -> dict:
    """Match detected taps to key presses (same hand and finger). The camera's delay is
    estimated first (median contact - key time), then matches must fall within ``tol``."""
    def pairs(window, lag):
        used, out = set(), []
        for k in keys:
            best = None
            for i, tp in enumerate(taps):
                if i in used or tp.hand != k.hand or tp.finger != k.finger:
                    continue
                d = abs(tp.contact - lag - k.t)
                if d <= window and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                used.add(best[1])
                out.append((k, taps[best[1]]))
        return out

    rough = pairs(0.4, 0.0)
    lag = float(np.median([tp.contact - k.t for k, tp in rough])) if rough else 0.0
    good = pairs(tol, lag)
    tp_n = len(good)
    precision = tp_n / len(taps) if taps else 0.0
    recall = tp_n / len(keys) if keys else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    errs = [tp.contact - lag - k.t for k, tp in good]
    return {"precision": precision, "recall": recall, "f1": f1, "camera_lag_s": lag,
            "timing_sd_ms": float(np.std(errs) * 1e3) if errs else float("nan"),
            "matched": tp_n, "taps": len(taps), "keys": len(keys)}


GRID = {
    "v_down": [1.0, 1.5, 2.0, 3.0, 4.0],
    "min_travel": [0.03, 0.05, 0.08, 0.12],
    "smooth_s": [0.03, 0.05, 0.08],
}


def grid_search(t: np.ndarray, landmarks: np.ndarray, keys: list[KeyPress], base: TapParams | None = None,
                grid: dict | None = None) -> tuple[TapParams, dict]:
    base = base or TapParams()
    grid = grid or GRID
    best = (TapParams(**base.as_dict()), {"f1": -1.0})
    names = list(grid)
    for values in product(*(grid[n] for n in names)):
        p = TapParams(**{**base.as_dict(), **dict(zip(names, values))})
        m = match(detect(t, landmarks, p), keys)
        if m["f1"] > best[1]["f1"]:
            best = (p, m)
    return best


def save_params(p: TapParams, path: str | Path, metrics: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"tap_params": p.as_dict()}
    if metrics:
        doc["tuned_on"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def load_params(path: str | Path | None) -> TapParams:
    if not path:
        return TapParams()
    doc = yaml.safe_load(Path(path).read_text()) or {}
    return TapParams(**doc.get("tap_params", {}))
