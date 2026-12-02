"""Typing-test metrics and the simulated typing test."""

import json

import pytest

from glove.typetest import load_phrases, msd, score_phrase, wpm


def test_minimum_string_distance():
    assert msd("the quick brown", "the quick brown") == 0
    assert msd("the quick brown", "th quick brpown") == 2  # one deletion, one insertion
    assert msd("quickly", "qucehkly") == 3  # Soukoreff & MacKenzie's worked example
    assert msd("", "abc") == 3


def test_wpm_counts_five_characters_per_word():
    # 26 characters in 5 s: (26 - 1) / 5 s * 60 / 5 = 60 WPM
    assert wpm("x" * 26, 5.0) == pytest.approx(60.0)
    assert wpm("a", 1.0) == 0.0


def test_error_rates_from_the_keystroke_stream():
    # Presented "the cat", transcribed "the cxt", with 2 letters typed then deleted
    r = score_phrase("the cat", "the cxt", seconds=3.0, user_keystrokes=11, deleted_by_user=2, fixes=2)
    # C = 7 - 1 = 6, INF = 1, IF = 2
    assert r.msd == 1
    assert r.total_error_rate == pytest.approx(3 / 9)
    assert r.uncorrected_error_rate == pytest.approx(1 / 9)
    assert r.corrected_error_rate == pytest.approx(2 / 9)
    assert r.kspc == pytest.approx(11 / 7)


def test_phrase_set():
    phrases = load_phrases()
    assert len(phrases) == 100 and len(set(phrases)) == 100
    assert all(p == p.lower() and set(p) <= set("abcdefghijklmnopqrstuvwxyz ") for p in phrases)


def test_simulated_typing_test(tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("sklearn")
    from glove.cli import main

    assert main(["typetest", "--sim", "-n", "2", "--wpm", "25", "--sessions-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "100% of phrases exact" in out
    saved = json.loads(next(tmp_path.glob("typetest-*.json")).read_text())
    assert saved["summary"]["phrases"] == 2
    assert saved["summary"]["wpm"] == pytest.approx(25, abs=1.0)
    assert saved["summary"]["kspc"] == pytest.approx(1.0)
