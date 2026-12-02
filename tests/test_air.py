"""Air keyboard and word correction."""

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("sklearn")

from glove.calib.protocol import QuietPrompter, build_profile, default_steps, run_protocol
from glove.hid import NullSink
from glove.intent.airkeys import AirKeyModel, Keystroke, load_layout, script_for_air_text
from glove.intent.correct import Corrector, TextComposer, chord_keystroke, safe_best
from glove.intent.keymap import inverse, load_keymap
from glove.record.session import SessionWriter
from glove.run import Pipeline, script_for_text
from glove.transport.sim import SimGlove, SimPair

SENSORS = ("quat", "bend", "finger")
KEYMAP = load_keymap()
INV = inverse(KEYMAP)


def code(key):
    return "".join("1" if f in INV[key] else "0" for f in range(5))


def chord_word(word):
    return [chord_keystroke(code(c), KEYMAP) for c in word]


@pytest.fixture(scope="module")
def corrector():
    return Corrector()


@pytest.fixture(scope="module")
def air_profiles(tmp_path_factory):
    d = tmp_path_factory.mktemp("air")
    profs = []
    for hand in (0, 1):
        g = SimGlove(n_channels=8, sensors=SENSORS, hand_id=hand, seed=10 + hand, tap_rate_hz=0)
        w = SessionWriter(d / f"h{hand}.h5", fs=2000.0)
        run_protocol(g.frames(realtime=False), w, default_steps(reps=4, air_hand=hand, air_reps=4),
                     QuietPrompter(), glove=g)
        w.close()
        profs.append(build_profile(d / f"h{hand}.h5", "sim"))
    return profs


# ----- layout and model -----------------------------------------------------------
def test_layout_covers_the_alphabet_once(tmp_path):
    lay = load_layout()
    assert {k for k in lay if len(k) == 1 and k.isalpha()} == set("abcdefghijklmnopqrstuvwxyz")
    assert lay["f"].hand == 0 and lay["f"].finger == 1 and lay["f"].row == "home"
    assert lay["y"].col == "inner" and lay["p"].row == "top"
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [L, index, home, home]\nb: [L, index, home, home]\n")
    with pytest.raises(ValueError, match="two keys"):
        load_layout(bad)


def test_air_model_separates_keys_and_floors_neighbours():
    lay = load_layout()
    rng = np.random.default_rng(0)
    centres = {"u": [0.5, 0.8, 0.0], "j": [0.7, 1.1, 0.0], "m": [0.9, 1.4, 0.0],
               "y": [0.5, 0.8, -0.4], "h": [0.7, 1.1, -0.4], "n": [0.9, 1.4, -0.4]}
    samples = {k: [np.array(c) + rng.normal(0, 0.03, 3) for _ in range(8)] for k, c in centres.items()}
    m = AirKeyModel(hand=1).fit(samples, lay)
    ks = m.keystroke(0.0, 1, np.array([0.71, 1.08, 0.01]), lay)
    assert ks.best == "j"
    assert ks.loglik["m"] >= -6.0  # same finger: never ruled out
    assert ks.loglik["a"] == -8.0  # another finger: possible but unlikely


def test_destructive_keys_need_a_clear_margin():
    ks = Keystroke(0, 1, 4, {"backspace": 0.0, "p": -2.0, "a": -8.0})
    assert safe_best(ks) == "p"
    ks = Keystroke(0, 1, 4, {"backspace": 0.0, "p": -6.0, "a": -8.0})
    assert safe_best(ks) == "backspace"


# ----- correction -------------------------------------------------------------------
def test_corrects_a_one_finger_chord_slip(corrector):
    assert corrector.correct(chord_word("teh")) == "the"
    assert corrector.correct(chord_word("tje")) == "the"  # j and e chords differ by one finger


def test_leaves_confident_correct_words_alone(corrector):
    for w in ("the", "glove", "keyboard", "because"):
        assert corrector.correct(chord_word(w)) == w


def test_handles_one_extra_or_missing_keystroke(corrector):
    assert corrector.correct(chord_word("becuase")) == "because"
    assert "hello" in [w for w, _ in corrector.candidates(chord_word("helo"), 5)]
    assert corrector.correct(chord_word("thhe")) == "the"


def test_composer_corrects_on_space_and_undo_restores(corrector):
    sink = NullSink()
    comp = TextComposer(sink, corrector)
    for ks in chord_word("teh") + [chord_keystroke(code("space"), KEYMAP)]:
        comp.key(ks)
    assert sink.text == "the " and comp.corrections == 1
    comp.key(chord_keystroke(code("backspace"), KEYMAP))  # undo the correction
    assert sink.text == "teh " and comp.undos == 1
    assert "teh" in corrector.user_words


def test_composer_without_corrector_types_what_it_gets():
    sink = NullSink()
    comp = TextComposer(sink, None)
    for ks in chord_word("teh") + [chord_keystroke(code("space"), KEYMAP)]:
        comp.key(ks)
    assert sink.text == "teh "


# ----- end to end on the simulator ------------------------------------------------------
def test_air_calibration_learns_keys(air_profiles):
    for p in air_profiles:
        assert p.air is not None and p.air_accuracy is not None and p.air_accuracy >= 0.8
    assert {p.hand for p in air_profiles} == {0, 1}


def _air_type(profiles, text, noise, correct, seed=0):
    pair = SimPair.make(n_channels=8, sensors=SENSORS, tap_rate_hz=0)
    acts = script_for_air_text(text, pose_noise=noise, seed=seed, start=3.0)
    pair.right.script(script_for_text("", start=1.0) + acts[1])
    pair.left.script(acts[0])
    sink = NullSink()
    p = Pipeline(profiles, sink, typing="air", correct=correct)
    for f in pair.frames(realtime=False, duration_s=max(a.t for a in acts[0] + acts[1]) + 1.5):
        p.feed(f, pair.left.now)
    words = text.split()
    got = sink.text.split()
    return sum(a == b for a, b in zip(got, words)) / len(words), sink.text


def test_air_typing_with_correction(air_profiles, corrector):
    text = "the quick brown fox jumps over the lazy dog "
    clean, out = _air_type(air_profiles, text, noise=0.03, correct=corrector)
    assert clean == 1.0, out
    raw, _ = _air_type(air_profiles, text, noise=0.07, correct=False)
    fixed, out = _air_type(air_profiles, text, noise=0.07, correct=corrector)
    assert fixed >= raw and fixed >= 0.7, (raw, fixed, out)


def test_air_typing_needs_an_air_profile():
    from glove.calib.protocol import Profile
    from glove.models.classical import TapDecoder

    with pytest.raises(ValueError, match="--air"):
        Pipeline(Profile("x", TapDecoder()), NullSink(), typing="air")
