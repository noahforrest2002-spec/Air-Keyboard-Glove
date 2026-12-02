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

## Air typing (fingers over QWERTY keys)

The air keyboard is the design's main typing method. You type as if over a normal keyboard, and each glove works out which key each finger reached for:
- The **EMG** says *that* a finger pressed.
- The **string-reel pot** for that finger says how far it curled: top row = stretched, bottom row = curled in.
- The **finger IMU** says its angle and sideways tilt: which column, e.g. index finger on "f" or "g".

It needs phases 3 and 4 (pots and finger IMUs) on **both** gloves, and an extra calibration step per glove (about 2 more minutes): you reach for each key of that hand 5 times as it's shown.

```bash
uv run glove calibrate --user me --hand L --air --port /dev/ttyACM0
```

```bash
uv run glove calibrate --user me --hand R --air --port /dev/ttyACM1
```

```bash
uv run glove run --typing air --ble --profile profiles/me/left.joblib profiles/me/right.joblib --hid uinput
```

Calibrate one glove at a time (USB is fine). Typing needs both gloves streaming together, which works over Bluetooth: `--ble` connects to every `AirGlove-*` it finds.

`calibrate` reports the held-out key accuracy for that hand. The layout is standard touch typing (`glove/intent/air_layout.yaml`):
- Either thumb is space.
- The right pinky's outer reach gives backspace (top row) and enter (home row).
- The pause and mode chords work as before.

Try it without hardware:

```bash
uv run glove calibrate --sim --fast --quiet --air --hand L --user sim
```

```bash
uv run glove calibrate --sim --fast --quiet --air --hand R --user sim
```

```bash
uv run glove run --sim --fast --typing air --profile profiles/sim/left.joblib profiles/sim/right.joblib --type-text "hello world "
```

`--pose-noise` makes the simulated reaches sloppier.

### Word correction

Air typing will sometimes hit the key next to the one you meant. Word correction fixes those near misses when you finish a word with a space or punctuation:
- It compares the keys you probably meant against a 30,000-word English list, using how likely each word is and how likely each press was to be each letter. One extra or missing keystroke is allowed.
- If a word is clearly better than what was typed, the typed word is replaced (backspaces + the word).
- **Pressing backspace straight after a correction undoes it**, and that word is remembered so it won't be "corrected" again.
- On the air keyboard, backspace, enter and punctuation must be clearly intended before they're typed. A stray full stop would split a word, and a stray backspace would delete one, and correction can't repair either.

Correction is on by default for air typing and off for chords. Use `--correct` or `--no-correct` to change it.

## Typing test

```bash
uv run glove typetest --typing air --profile profiles/me/left.joblib profiles/me/right.joblib -n 10 --ble
```

You're shown a phrase, you type it on the glove and finish with enter, and so on for each phrase. It reports the standard text-entry measures (Soukoreff & MacKenzie 2003):
- words per minute
- character error rate (minimum string distance)
- total, corrected and uncorrected error rates
- keystrokes per character

Results are saved to `sessions/typetest-*.json`, so you can track progress across sessions.

`--sim` runs a simulated typist instead:
- `--typing chord|air`
- `--wpm` for speed
- `--slip` for chords where a finger slips
- `--pose-noise` for sloppier air reaches

Simulated results (20 phrases at 20 WPM):

| Typing | Errors injected | Character errors, no correction | With correction | Phrases exact, without → with |
|---|---|---|---|---|
| Chords | 5% of presses slip a finger | 3.9% | 1.0% | 40% → 80% |
| Air keyboard | reach scatter 0.06 | 6.0% | 0.3% | 10% → 90% |

These show the software working and how much correction can recover. Real accuracy depends on the real glove.

## Camera labelling (a webcam, no glove needed to start)

`glove label` finds finger taps in webcam video with MediaPipe hand tracking. Each tap becomes a training label, so you can record lots of labelled data without on-screen cues.

```bash
uv sync --extra label
```

On Linux, MediaPipe may also need the system package `libgles2`.

### 1. Tune the tap detector on your laptop keyboard

```bash
uv run glove label tune --camera 0 --out profiles/me/camera_taps.yaml
```

Type the lines it shows, normally, with the webcam watching your hands. Every key you press is timestamped and assigned to its finger by standard touch typing, which gives exact ground truth. It then tries a grid of detector settings and saves the best. It reports precision, recall, the camera's delay and the timing spread.

### 2. Record the glove and the camera together

```bash
uv run glove label record --camera 0 --port /dev/ttyACM0 --out sessions/cam1.h5 --duration 120
```

Tap fingers on the desk freely, in any order. `--no-glove` records the camera alone. `--mirror` swaps the hands if left and right come out reversed.

### 3. Turn camera taps into labels

```bash
uv run glove label detect sessions/cam1.h5 --params profiles/me/camera_taps.yaml
```

```bash
uv run glove label align sessions/cam1.h5 --params profiles/me/camera_taps.yaml
```

```bash
uv run glove train sessions/cam1.h5 --out profiles/me/profile.joblib
```

`align` finds how far the camera lags the EMG, then snaps each tap to the EMG onset nearby and writes it into the session as a label, which `glove train` uses.

Without hardware, `--camera sim` records a simulated glove and webcam:

```bash
uv run glove label record --camera sim --out sessions/sim-cam.h5
```

**What's been checked here:**
- On a simulated webcam the detector found every tap (onset within ~10 ms), and alignment recovered an injected camera delay exactly.
- A decoder trained only on camera labels scored within 3 points of one trained on the simulator's ground truth.
- MediaPipe ran on two public photos of real hands and measured the raised fingers correctly.
- It hasn't yet been run on a live webcam of someone tapping.

## Typing on another device (the glove as a Bluetooth keyboard)

Flash `stage1_usb_hid` (phase 1 parts) or `stage5_ble_hid` (everything over Bluetooth) and pair the glove from the target device's Bluetooth settings, like any keyboard. Then:

```bash
uv run glove run --profile profiles/me/profile.joblib --hid glove --port /dev/ttyACM0
```

Decoding still runs on this computer. Each key and mouse change goes to the glove, which sends it as a Bluetooth keyboard/mouse report to the paired device: a phone, tablet or another computer.

The glove releases every key and button if the computer disconnects or goes quiet for 1 second. This firmware compiles but hasn't run on a board yet.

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
