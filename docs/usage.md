# Using the glove software

The everyday loop is **calibrate → run**, with `glove view` to check the signals first. Recording, replaying, training and benchmarking help with development. Every command also works with `--sim`, a simulated glove, so you can try it all before the hardware arrives.

```bash
uv sync --extra stage1
```

Add `--extra ble` for Bluetooth, `--extra hid-linux` for real keyboard output on Linux, or `--extra hid-desktop` on Windows/macOS.

## Choose the glove

Every command takes one of these sources:

| Flag | Source |
|---|---|
| `--port /dev/ttyACM0` (or nothing, to auto-detect) | Glove over USB, **through the ADuM3160 isolator** |
| `--ble` (optionally `--ble AirGlove-R`) | Glove over Bluetooth |
| `--sim` | Simulated glove. Add `--fast` to run faster than real time. `--sim-seed` picks a different simulated person. |

## 0. Watch the signals (while placing electrodes and wiring sensors)

```bash
uv sync --extra viewer
```

```bash
uv run glove view --port /dev/ttyACM0
```

The window shows:
- **EMG traces:** the last 5 s of filtered EMG, one trace per channel. Taps should show as clear bursts on a flat line.
- **Channel level:** each channel's level, coloured by health:
  - green: ok
  - amber: mains hum, usually poor electrode contact
  - red: saturated (gain too high, or the board's output is outside 0–3.1 V) or flat (lead off, or the board isn't powered)
- **Status line:** frames/s, dropped and corrupted frames, and which channels to fix.
- **Finger activations:** add `--profile profiles/me/profile.joblib` after calibrating.
- **Pots and orientation:** string-reel pot readings and hand orientation, once those sensors are wired.

Move an electrode, watch its trace and colour change, and repeat until every channel is green and taps stand out. No screen (e.g. over SSH)? `--text` draws the same information in the terminal. `--sim` shows a simulated glove.

## 1. Calibrate (about 2 minutes, each time you put the glove on)

```bash
uv run glove calibrate --user me
```

Follow the prompts:
1. Rest.
2. Tap each finger 10 times on cue.
3. Tap two finger pairs together.
4. Open your hand, then make a fist.
5. Lay your hand flat.

The command:
- snaps each cue to the moment your muscles actually fired
- trains the tap decoder
- measures the string-reel ranges and the finger-IMU offsets
- saves the session to `sessions/` and your profile to `profiles/me/profile.joblib`

It then prints the held-out tap accuracy and any channels that look saturated, flat or noisy.

The decoder learns each finger's "power pattern" across the EMG channels and splits live power into finger activations, so chords you never practised still work. `--model lda` or `--model rf` use classic classifiers instead.

## 2. Run

```bash
uv run glove run --profile profiles/me/profile.joblib --hid uinput
```

`--hid` chooses where the output goes:

| Value | Output |
|---|---|
| `null` | Prints what would have been typed. This is the default. |
| `uinput` | Real virtual keyboard and mouse on Linux. Needs write access to `/dev/uinput`, e.g. membership of the `input` group. |
| `pynput` | Windows and macOS |

**It starts paused.** Nothing is sent until you resume.

| Gesture | Does |
|---|---|
| All five fingers | Pause / resume. Pausing releases every key and button. |
| Thumb + pinky | Switch between cursor and typing mode |
| *Cursor mode:* tilt / turn the hand | Move the pointer (smoothed; faster turns move further) |
| *Cursor mode:* index / middle | Left / right button, held for as long as the finger is |
| *Cursor mode:* hold the thumb | Clutch: freeze the pointer while you reposition your hand |
| *Typing mode:* chords | Letters, space, backspace, enter; see `glove/intent/keymap.yaml` |

`--pause-key "<ctrl>+<alt>+p"` adds a keyboard hotkey that pauses output too (needs `pynput`).

Try it without hardware:

```bash
uv run glove calibrate --sim --fast --quiet --user sim
```

```bash
uv run glove run --sim --fast --profile profiles/sim/profile.joblib --type-text "hello world"
```

### The chord layout

All 31 combinations of five fingers are used. Single fingers give the most common keys:

| Fingers | Key |
|---|---|
| thumb | space |
| index | e |
| middle | t |
| ring | a |
| pinky | o |

Pairs and larger chords cover the other letters, backspace (thumb + middle + pinky) and enter (all but the thumb). Edit `keymap.yaml` to change them; it's checked for duplicates when loaded.

## Record, replay, train

```bash
uv run glove record --out sessions/taps.h5 --duration 120
```

```bash
uv run glove record --out sessions/taps-cued.h5 --prompted
```

`--prompted` records while following the calibration prompts, which gives labelled taps.

```bash
uv run glove train sessions/a.h5 sessions/b.h5 --out profiles/me/profile.joblib
```

`train` reports leave-one-session-out accuracy when given several sessions.

```bash
uv run glove replay sessions/taps.h5 --profile profiles/me/profile.joblib
```

`replay` runs a recording through exactly the live pipeline and scores the detected taps against the recorded labels: recall, precision and latency. That's how you test decoder or threshold changes without putting the glove on again.

## Benchmark

```bash
uv run glove bench --profile profiles/me/profile.joblib --link ble
```

It reports processing time per stage and how long after a simulated muscle onset each tap is detected, plus an estimate of end-to-end latency over USB or BLE.

## What the simulator shows, and what it doesn't

Measured with the default settings: 8 channels, a profile from `glove calibrate --sim`, and typing scripted pangrams.

| | Result |
|---|---|
| Finger presses detected | 100% recall, 100% precision (5 simulated users, 560 finger presses) |
| Text typed | Exact |
| Processing time | ~0.13 ms per 5 ms of data (p50), ~0.2 ms p95 |
| Detection after muscle onset | ~49 ms p50, ~59 ms p95 |
| Estimated end to end over BLE | ~79 ms p95. **Over the 50 ms target.** |

The simulator is far cleaner than a real arm. Its taps are additive bursts on fixed channels, with no false-alarm twitches, no electrode shift, no sweat and no fatigue. So treat these numbers as a check that the software works, not as a prediction for the real glove.

The latency figure is the one to watch. Muscle activity starts before the finger visibly moves, so the user may experience less delay than this. Still, the first real-glove tests should measure it. Two settings trade latency against false taps:
- `intent.vote_n` / `vote_m` (default 2-of-3)
- the 100 ms window in `config/default.yaml`
