"""Typing test: words per minute and error rates, the way text-entry research measures them.

Metrics follow Soukoreff & MacKenzie (2003), "Metrics for text entry research":

- WPM = (|T| - 1) / seconds x 60 / 5, timed from the first to the last keystroke
- MSD error rate = minimum string distance(P, T) / max(|P|, |T|)
- From the keystroke stream: C (correct), INF (incorrect, not fixed = MSD), IF (incorrect
  but fixed: characters typed and then deleted), F (fix keystrokes: backspaces)
  total error rate = (INF + IF) / (C + INF + IF), corrected = IF / ..., uncorrected = INF / ...
- KSPC = keystrokes the user made / |T|

P is the presented phrase and T the transcribed text. Automatic word corrections are
not the user's keystrokes: they are counted separately and don't add to KSPC or IF.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

PHRASES = Path(__file__).with_name("data") / "phrases.txt"


def load_phrases(path: str | Path = PHRASES) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def msd(a: str, b: str) -> int:
    """Minimum string distance (Levenshtein)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wpm(transcribed: str, seconds: float) -> float:
    if seconds <= 0 or len(transcribed) < 2:
        return 0.0
    return (len(transcribed) - 1) / seconds * 60 / 5


@dataclass
class PhraseResult:
    presented: str
    transcribed: str
    seconds: float
    wpm: float
    msd: int
    msd_error_rate: float
    total_error_rate: float
    corrected_error_rate: float
    uncorrected_error_rate: float
    kspc: float
    user_keystrokes: int
    fixes: int  # user backspaces
    auto_corrections: int
    raw_typed: str = ""  # what was typed before word correction (if known)


def score_phrase(presented: str, transcribed: str, seconds: float, user_keystrokes: int,
                 deleted_by_user: int, fixes: int, auto_corrections: int = 0, raw_typed: str = "") -> PhraseResult:
    d = msd(presented, transcribed)
    c = max(len(presented), len(transcribed)) - d
    inf, if_ = d, deleted_by_user
    denom = max(1, c + inf + if_)
    return PhraseResult(
        presented, transcribed, seconds, wpm(transcribed, seconds), d,
        d / max(1, len(presented), len(transcribed)), (inf + if_) / denom, if_ / denom, inf / denom,
        user_keystrokes / max(1, len(transcribed)), user_keystrokes, fixes, auto_corrections, raw_typed,
    )


@dataclass
class TestResult:
    mode: str  # e.g. "sim chord", "sim air", "live air"
    correction: bool
    phrases: list[PhraseResult] = field(default_factory=list)

    def summary(self) -> dict:
        if not self.phrases:
            return {}
        p = self.phrases
        total_chars = sum(len(r.transcribed) for r in p)
        total_s = sum(r.seconds for r in p)
        return {
            "phrases": len(p),
            "wpm": float(np.mean([r.wpm for r in p])),
            "msd_error_rate": float(np.mean([r.msd_error_rate for r in p])),
            "total_error_rate": float(np.mean([r.total_error_rate for r in p])),
            "uncorrected_error_rate": float(np.mean([r.uncorrected_error_rate for r in p])),
            "kspc": float(np.mean([r.kspc for r in p])),
            "phrases_exact": sum(r.transcribed == r.presented for r in p) / len(p),
            "chars": total_chars,
            "seconds": total_s,
            "auto_corrections": sum(r.auto_corrections for r in p),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mode": self.mode, "correction": self.correction,
                                    "summary": self.summary(), "phrases": [asdict(r) for r in self.phrases]},
                                   indent=2))
        return path

    def table(self) -> str:
        lines = [f"{'wpm':>5} {'err%':>5}  presented -> transcribed"]
        for r in self.phrases:
            mark = "" if r.transcribed == r.presented else f"  -> {r.transcribed!r}"
            lines.append(f"{r.wpm:5.1f} {100 * r.msd_error_rate:5.1f}  {r.presented!r}{mark}")
        s = self.summary()
        lines.append(f"\n{self.mode}, correction {'on' if self.correction else 'off'}: "
                     f"{s['wpm']:.1f} WPM, MSD error {100 * s['msd_error_rate']:.1f}%, "
                     f"total error {100 * s['total_error_rate']:.1f}%, KSPC {s['kspc']:.2f}, "
                     f"{100 * s['phrases_exact']:.0f}% of phrases exact, "
                     f"{s['auto_corrections']} automatic corrections")
        return "\n".join(lines)


# ----- measuring a phrase from the pipeline -------------------------------------
class PhraseMeter:
    """Watches a pipeline while one phrase is typed and scores it."""

    def __init__(self, pipe, presented: str) -> None:
        self.pipe, self.presented = pipe, presented
        self.sink = pipe.sink
        self.text0 = len(pipe.sink.text)
        self.events0 = len(pipe.sink.events)
        self.ks0 = len(pipe.keystrokes)
        self.comp0 = (pipe.composer.keystrokes, pipe.composer.corrections)

    def done(self) -> bool:
        return "\n" in self.sink.text[self.text0:]

    def finish(self) -> PhraseResult:
        comp = self.pipe.composer
        comp.flush()  # correct the last word even without a trailing space
        text = self.sink.text[self.text0:]
        transcribed = text.split("\n")[0].rstrip()
        ks = self.pipe.keystrokes[self.ks0:]
        closing = 0
        while ks and ks[-1].best == "enter":  # the closing enter isn't part of the phrase
            ks = ks[:-1]
            closing += 1
        seconds = (ks[-1].t - ks[0].t) if len(ks) > 1 else 0.0
        user_ks = comp.keystrokes - self.comp0[0] - closing
        autos = comp.corrections - self.comp0[1]
        # characters the *user* deleted: user backspace keystrokes that removed a letter
        fixes = sum(1 for k in ks if k.best == "backspace")
        raw = "".join(k.best if len(k.best) == 1 else (" " if k.best.startswith("space") else "")
                      for k in ks)
        return score_phrase(self.presented, transcribed, seconds, user_ks, fixes, fixes, autos, raw.strip())


# ----- simulated typists ----------------------------------------------------------
def sim_profiles(typing: str, channels: int = 8, seed: int = 5, log=print) -> list:
    """Calibrate simulated gloves (one for chords, two for the air keyboard)."""
    import tempfile

    from glove.calib.protocol import QuietPrompter, build_profile, default_steps, run_protocol
    from glove.record.session import SessionWriter
    from glove.transport.sim import SimGlove

    hands = (1,) if typing == "chord" else (0, 1)
    out = []
    with tempfile.TemporaryDirectory() as d:
        for h in hands:
            log(f"calibrating simulated {'left' if h == 0 else 'right'} glove…")
            g = SimGlove(n_channels=channels, sensors=("quat", "bend", "finger"), hand_id=h,
                         seed=seed + 100 * h, tap_rate_hz=0)
            w = SessionWriter(Path(d) / f"{h}.h5", fs=2000.0)
            steps = default_steps(reps=6, air_hand=h if typing == "air" else None, air_reps=5)
            run_protocol(g.frames(realtime=False), w, steps, QuietPrompter(), glove=g)
            w.close()
            out.append(build_profile(Path(d) / f"{h}.h5", "sim"))
    return out


def run_sim(phrases: list[str], profiles: list, typing: str = "chord", correct: bool = True,
            wpm_target: float = 20.0, pose_noise: float = 0.05, slip_p: float = 0.0,
            channels: int = 8, seed: int = 5, corrector=None) -> TestResult:
    """Simulated typist types each phrase (then enter) at ``wpm_target``; returns the scores."""
    from glove.hid import NullSink
    from glove.intent.airkeys import script_for_air_text
    from glove.intent.correct import Corrector
    from glove.run import Pipeline, script_for_text
    from glove.transport.sim import SimGlove, SimPair

    corr = (corrector or Corrector()) if correct else False
    gap = 60.0 / (wpm_target * 5)
    res = TestResult(f"sim {typing}", bool(correct))
    for i, phrase in enumerate(phrases):
        sink = NullSink()
        pipe = Pipeline(profiles, sink, start_mode="typing", typing=typing, correct=corr)
        meter = PhraseMeter(pipe, phrase)
        mk = lambda h: SimGlove(n_channels=channels, sensors=("quat", "bend", "finger"), hand_id=h,
                                seed=seed + 100 * h, tap_rate_hz=0, slip_p=slip_p)
        if typing == "chord":
            g = mk(1)
            g.slip_rng = np.random.default_rng([seed, i])  # different slips in every phrase
            acts = script_for_text(phrase + "\n", start=0.8, gap=gap, unpause=False)
            g.script(acts)
            frames, clock = g.frames(realtime=False, duration_s=acts[-1].t + 1.0), g
        else:
            pair = SimPair(mk(0), mk(1))
            pair.left.slip_rng = np.random.default_rng([seed, i, 0])
            pair.right.slip_rng = np.random.default_rng([seed, i, 1])
            acts = script_for_air_text(phrase + "\n", start=0.8, gap=gap, pose_noise=pose_noise, seed=seed + i)
            pair.left.script(acts[0])
            pair.right.script(acts[1])
            frames = pair.frames(realtime=False, duration_s=max(a.t for a in acts[0] + acts[1]) + 1.0)
            clock = pair.left
        for f in frames:
            pipe.feed(f, clock.now)
        res.phrases.append(meter.finish())
    return res


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def run_live(phrases: list[str], pipe, frames, timeout_s: float = 90.0, out=print) -> TestResult:
    """A person types each shown phrase on the glove and ends it with enter."""
    res = TestResult(f"live {pipe.typing}", pipe.composer.corrector is not None)
    it = iter(frames)
    for i, phrase in enumerate(phrases, 1):
        out(f"\n[{i}/{len(phrases)}] type:  {phrase}")
        meter = PhraseMeter(pipe, phrase)
        start = time.monotonic()
        for f in it:
            pipe.feed(f)
            if meter.done() or time.monotonic() - start > timeout_s:
                break
        r = meter.finish()
        res.phrases.append(r)
        out(f"         got:   {r.transcribed}   ({r.wpm:.1f} WPM, {100 * r.msd_error_rate:.0f}% errors)")
    return res
