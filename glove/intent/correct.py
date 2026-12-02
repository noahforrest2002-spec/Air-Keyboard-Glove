"""Word correction: pick the most likely word given uncertain keystrokes.

Noisy-channel scoring: for a candidate word w and the keystrokes of the word just typed,

    score(w) = log P(w) + sum_i log P(keystroke i | intended letter w_i)

P(w) comes from a 30,000-word English frequency list (glove/intent/data/words.tsv.gz,
from wordfreq, CC BY-SA 4.0). The per-keystroke likelihoods come from the decoder:
the air keyboard's per-key probabilities, or, for chords, how many fingers differ
between the observed chord and each letter's chord. One extra or one missing
keystroke is also allowed, at a penalty.

``TextComposer`` types letters as they come, corrects the word when a separator is
typed (backspaces + the corrected word), and undoes a correction if the very next
key is backspace.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from glove.intent.airkeys import Keystroke

LETTERS = "abcdefghijklmnopqrstuvwxyz"
L_INDEX = {c: i for i, c in enumerate(LETTERS)}
WORDS_FILE = Path(__file__).with_name("data") / "words.tsv.gz"
SEPARATORS = {"space": " ", "enter": "\n", ",": ",", ".": ".", ";": ";", "/": "/"}
FLOOR = -12.0  # most unlikely a keystroke can be


def load_words(path: str | Path = WORDS_FILE) -> dict[str, float]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {w: float(p) for w, p in (line.rstrip("\n").split("\t") for line in f)}


@dataclass
class Corrector:
    words: dict[str, float] = field(default_factory=load_words)
    margin: float = 2.0  # how much better (in log units) a word must be to replace what was typed
    edit_penalty: float = 6.0  # cost of assuming one extra or one missing keystroke
    oov_logp: float = math.log(1e-9)

    def __post_init__(self) -> None:
        total = sum(self.words.values())
        self.logp = {w: math.log(p / total) for w, p in self.words.items()}
        self._by_len: dict[int, tuple[list[str], np.ndarray, np.ndarray]] = {}
        groups: dict[int, list[str]] = {}
        for w in self.logp:
            groups.setdefault(len(w), []).append(w)
        for n, ws in groups.items():
            self._by_len[n] = (ws, np.array([[L_INDEX[c] for c in w] for w in ws]),
                               np.array([self.logp[w] for w in ws]))
        self.user_words: set[str] = set()

    def add_user_word(self, word: str) -> None:
        """Words the user insists on (undid a correction) count as common words."""
        if word and set(word) <= set(LETTERS):
            self.user_words.add(word)
            self.logp[word] = max(self.logp.get(word, self.oov_logp), math.log(1e-4))
            n = len(word)
            ws, idx, lp = self._by_len.get(n, ([], np.zeros((0, n), int), np.zeros(0)))
            if word in ws:
                lp[ws.index(word)] = self.logp[word]
            else:
                self._by_len[n] = (ws + [word], np.vstack([idx, [[L_INDEX[c] for c in word]]]),
                                   np.append(lp, self.logp[word]))

    @staticmethod
    def letter_matrix(keystrokes: list[Keystroke]) -> np.ndarray:
        """(n, 26) log P(keystroke | intended letter)."""
        m = np.full((len(keystrokes), 26), FLOOR)
        for i, ks in enumerate(keystrokes):
            for c, j in L_INDEX.items():
                if c in ks.loglik:
                    m[i, j] = max(FLOOR, ks.loglik[c])
        return m

    def candidates(self, keystrokes: list[Keystroke], top: int = 5) -> list[tuple[str, float]]:
        lm = self.letter_matrix(keystrokes)
        n = len(keystrokes)
        scored: list[tuple[float, str]] = []

        def add(ws, scores):
            if len(ws):
                k = min(top, len(ws))
                best = np.argpartition(-scores, k - 1)[:k]
                scored.extend((float(scores[b]), ws[b]) for b in best)

        if n in self._by_len:  # same length
            ws, idx, lp = self._by_len[n]
            add(ws, lp + lm[np.arange(n), idx].sum(1))
        if n - 1 in self._by_len and n > 1:  # one extra keystroke
            ws, idx, lp = self._by_len[n - 1]
            best = np.full(len(ws), -np.inf)
            for j in range(n):
                keep = [i for i in range(n) if i != j]
                best = np.maximum(best, lm[keep, :][np.arange(n - 1), idx].sum(1))
            add(ws, lp + best - self.edit_penalty)
        if n + 1 in self._by_len:  # one keystroke missing
            ws, idx, lp = self._by_len[n + 1]
            best = np.full(len(ws), -np.inf)
            for j in range(n + 1):
                cols = [c for c in range(n + 1) if c != j]
                best = np.maximum(best, lm[np.arange(n)[None, :], idx[:, cols]].sum(1))
            add(ws, lp + best - self.edit_penalty)
        scored.sort(reverse=True)
        out, seen = [], set()
        for s, w in scored:
            if w not in seen:
                seen.add(w)
                out.append((w, s))
        return out[:top]

    def typed(self, keystrokes: list[Keystroke]) -> str:
        return "".join(max((c for c in LETTERS), key=lambda c: ks.loglik.get(c, FLOOR)) for ks in keystrokes)

    def correct(self, keystrokes: list[Keystroke]) -> str:
        typed = self.typed(keystrokes)
        if not keystrokes:
            return typed
        lm = self.letter_matrix(keystrokes)
        typed_score = self.logp.get(typed, self.oov_logp) + lm[np.arange(len(typed)), [L_INDEX[c] for c in typed]].sum()
        cands = self.candidates(keystrokes, top=1)
        if cands and cands[0][0] != typed and cands[0][1] - typed_score > self.margin:
            return cands[0][0]
        return typed


def chord_keystroke(code: str, keymap: dict[str, str], eps: float = 0.05, t: float = 0.0) -> Keystroke:
    """Chord typing: P(observed chord | intended key) from how many fingers differ."""
    ll = {}
    for kcode, key in keymap.items():
        if key in ("mode", "pause", "rest"):
            continue
        d = sum(a != b for a, b in zip(code, kcode))
        ll[key] = d * math.log(eps) + (5 - d) * math.log(1 - eps)
    top = max(ll.values())
    return Keystroke(t, -1, -1, {k: v - top for k, v in ll.items()})


# Keys that word correction can't repair: they delete, end the line, or split a word.
DESTRUCTIVE = {"backspace", "enter", ",", ".", ";", "/"}


def safe_best(ks: Keystroke, margin: float = 4.0) -> str:
    """The keystroke's best key, except that on the air keyboard, backspace, enter and
    punctuation (which word correction can't repair) must beat the best letter by ``margin``
    log units; otherwise the letter wins. Chord keystrokes are taken as they are."""
    best = ks.best
    if best not in DESTRUCTIVE or ks.finger < 0:  # chords are deliberate and discrete: trust them
        return best
    letters = {k: v for k, v in ks.loglik.items() if k not in DESTRUCTIVE and not k.startswith("space")}
    if letters:
        alt = max(letters, key=letters.get)
        if ks.loglik[best] - letters[alt] < margin:
            return alt
    return best


class TextComposer:
    """Types keystrokes into a sink, correcting each word when it is finished."""

    def __init__(self, sink, corrector: Corrector | None = None, destructive_margin: float = 4.0) -> None:
        self.sink, self.corrector = sink, corrector
        self.destructive_margin = destructive_margin
        self.word: list[Keystroke] = []
        self.last_correction: tuple[str, str, str] | None = None  # (typed, corrected, separator)
        self.keystrokes = 0  # every key the user produced, for KSPC
        self.corrections = 0
        self.undos = 0

    def _type(self, text: str) -> None:
        for ch in text:
            self.sink.tap({" ": "space", "\n": "enter"}.get(ch, ch))

    def key(self, ks: Keystroke) -> None:
        self.keystrokes += 1
        k = safe_best(ks, self.destructive_margin)
        k = "space" if k.startswith("space") else k
        if k == "backspace":
            if self.word:
                self.word.pop()
                self.sink.tap("backspace")
            elif self.last_correction is not None:  # undo the correction just made
                typed, corrected, sep = self.last_correction
                for _ in range(len(corrected) + len(sep)):
                    self.sink.tap("backspace")
                self._type(typed + sep)
                if self.corrector is not None:
                    self.corrector.add_user_word(typed)
                self.undos += 1
            else:
                self.sink.tap("backspace")
            self.last_correction = None
            return
        self.last_correction = None
        if k in SEPARATORS:
            self._finish(SEPARATORS[k])
            return
        if len(k) == 1 and k in L_INDEX:
            self.word.append(ks)
            self.sink.tap(k)
        else:  # anything else types as itself
            self._finish("")
            self.sink.tap(k)

    def flush(self) -> None:
        """Finish (and correct) the word in progress without typing a separator."""
        self._finish("")

    def _finish(self, sep: str) -> None:
        if self.word and self.corrector is not None:
            typed = self.corrector.typed(self.word)
            best = self.corrector.correct(self.word)
            if best != typed:
                for _ in range(len(typed)):
                    self.sink.tap("backspace")
                self._type(best)
                self.last_correction = (typed, best, sep)
                self.corrections += 1
        self.word = []
        if sep:
            self._type(sep)
