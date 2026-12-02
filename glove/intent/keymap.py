"""Chord keymap loading and validation."""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT = Path(__file__).with_name("keymap.yaml")
SPECIAL = {"mode", "pause", "rest"}
NAMED_KEYS = {"space", "backspace", "enter", "tab", "escape", "shift"}


def chord_code(fingers) -> str:
    return "".join("1" if f in set(fingers) else "0" for f in range(5))


def load_keymap(path: str | Path | None = None) -> dict[str, str]:
    raw = yaml.safe_load(Path(path or DEFAULT).read_text())
    keymap = {str(k): str(v) for k, v in raw.items()}
    seen: dict[str, str] = {}
    for code, key in keymap.items():
        if len(code) != 5 or set(code) - {"0", "1"}:
            raise ValueError(f"bad chord {code!r}: use 5 characters of 0/1, thumb..pinky")
        if not (key in SPECIAL or key in NAMED_KEYS or (len(key) == 1 and key.isprintable())):
            raise ValueError(f"chord {code}: unknown key {key!r}")
        if key not in SPECIAL and key in seen:
            raise ValueError(f"key {key!r} is mapped twice ({seen[key]} and {code})")
        seen[key] = code
    for needed in ("mode", "pause"):
        if needed not in keymap.values():
            raise ValueError(f"keymap needs a chord for {needed!r}")
    return keymap


def inverse(keymap: dict[str, str]) -> dict[str, tuple[int, ...]]:
    """key -> fingers, for scripting the simulator."""
    return {k: tuple(i for i, c in enumerate(code) if c == "1") for code, k in keymap.items()}
