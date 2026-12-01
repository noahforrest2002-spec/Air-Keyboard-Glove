# Backend plan: EMG + hand-tracking gloves

## Context
The design plan (Google Doc "EMG + hand-tracking gloves design plan", Dec 1 2026) settles the hardware: per hand, an ADS1299 8-ch forearm EMG band, a BNO085 hand IMU, 6-axis finger IMUs, and an nRF52840/ESP32-S3. It also says models run **on the PC first, in Python, with a virtual HID output**, and that a webcam + MediaPipe labels the training data. It doesn't yet say how that PC-side software is built. This plan covers that "backend": everything from the moment samples leave the MCU to the moment the OS gets a key or mouse event. It also covers the data and training pipeline that feeds it.

"Backend" here means the host software, plus the wire protocol the firmware has to speak. Firmware internals and the PCB are out of scope.

Hard constraints from the design doc:
- End-to-end latency under ~50 ms
- EMG at 1–2 kHz, 20–450 Hz band, 8 ch × 24-bit (~384 kbps raw)
- Per-user calibration of about 2 minutes at each wearing
- Pretrain on Meta's public sEMG sets, then fine-tune
- The build order puts EMG-only first, so the backend has to be useful at stage 1

## Architecture

```
 MCU (per hand)            Host (Python)
 ─────────────   BLE/USB   ──────────────────────────────────────────────────────────────
 ADS1299 + IMUs ─────────▶ [1 Transport] ─▶ [2 Stream bus / LSL] ─┬─▶ [4 Recorder] ─▶ sessions/*.h5
                                                                  │
 Webcam ─▶ [3 MediaPipe labeller] ────────────────────────────────┤
                                                                  ▼
                                [5 DSP] ─▶ [6 Decoder (model)] ─▶ [7 Intent/fusion] ─▶ [8 HID out]
                                                                                       (uinput / OS)
 Offline: sessions ─▶ [9 Label align] ─▶ [10 Train / calibrate] ─▶ models/*.onnx ─▶ [6]
```

Each numbered block is a module with a narrow interface. Live, replayed and simulated data all enter at block 2, so everything downstream can be tested without hardware.

## Package layout (new repo, Python 3.12, `uv`)

```
glove/
  protocol/      packet.py (wire format, CRC, seq), schema.md
  transport/     ble.py (bleak), serial.py (USB, stage 1), brainflow.py (OpenBCI Cyton for stage 1), sim.py
  bus/           stream.py (ring buffers + LSL outlets/inlets), clock.py (timestamp alignment)
  record/        recorder.py (HDF5 writer), session.py (metadata)
  label/         mediapipe_cam.py, events.py (tap/press detection from landmarks), align.py
  dsp/           filters.py (bandpass, notch), windows.py, features.py (RMS, WL, ZC, SSC, MAV)
  models/        classical.py (LDA/RF), tcn.py (PyTorch), export.py (ONNX), runtime.py (onnxruntime streaming)
  intent/        gestures.py (debounce/hysteresis), cursor.py (IMU→cursor, One Euro filter, clutch),
                 chord.py (chord timing window → char), keymap.yaml
  hid/           base.py, uinput_linux.py (python-evdev), pynput_desktop.py (Win/macOS)
  calib/         protocol.py (guided 2-min routine), adapt.py (refit / fine-tune head)
  ui/            live_view.py (pyqtgraph signal + prediction viewer), prompts.py (calibration cues)
  cli.py         glove {stream,record,label,train,calibrate,run,replay,bench}
config/default.yaml   sample rate, channels, window/hop, thresholds, keymap path
tests/
```

## Components

**1. Wire protocol and transport**
- Fixed binary frame: `magic | ver | hand_id | seq u16 | mcu_ts_us u32 | n_samples | EMG int24[n][8] | IMU block (hand quat + finger gyro/accel, at its own lower rate) | crc16`.
- Batch about 10 EMG samples per frame (5 ms at 2 kHz). Gaps show up as `seq` jumps, and the backend reports them as dropouts rather than interpolating silently.
- A `compressed` flag is reserved in the header for later, when bandwidth forces it (delta + Rice, or on-MCU features).
- Stage 1 uses BrainFlow on an off-the-shelf OpenBCI/ADS1299 board, so there is no custom firmware yet. `transport/brainflow.py` puts that data into the same internal `Frame` type.

**2. Stream bus and clock**
- One ring buffer per stream (EMG, IMU, camera landmarks), timestamped on the host clock. MCU timestamps are mapped to host time with a running linear fit (offset + drift).
- Each stream is also published as a Lab Streaming Layer outlet, so the recorder and the camera labeller get synchronised timestamps for free, and external tools (LabRecorder, viewers) work.

**3 + 9. Camera labelling and alignment** (training only)
- MediaPipe Hands at 30–60 fps produces 21 landmarks per hand. Tap and press events come from fingertip velocity and fingertip-to-desk-plane distance. Chords are taps that fall within a short co-occurrence window.
- Alignment step: the camera lags EMG, so cross-correlate the camera tap onsets against the EMG envelope onsets for each session and correct the offset. Each label stores a confidence score, and low-confidence events are dropped.

**4. Recorder**
- One HDF5 file per session holds raw EMG, IMU, landmarks, events, and metadata (user, hand, electrode placement notes, gel or dry, firmware version). It stores raw data, never filtered data, so any feature set can be recomputed later.
- A loader for Meta's public sEMG datasets maps them into the same session schema for pretraining. Their channel count and placement differ, so the mapping is documented.

**5. DSP**
- Causal filters only, because the live path cannot see the future: a 4th-order Butterworth bandpass (20–450 Hz) and a 50/60 Hz notch, both as `sosfilt` with persistent state.
- Window 150–200 ms, hop 10–20 ms. Features: RMS, waveform length, zero crossings, slope-sign changes and MAV per channel.
- The same code runs offline and live, which avoids skew between training and inference.

**6. Decoder**
- Stage A (classical): scikit-learn LDA, then a random forest, on the window features, for 5–10 discrete classes (rest + 5 finger taps + pinch).
- Stage B (neural): a small causal TCN / 1D-CNN on filtered raw EMG (optionally with IMU channels), pretrained on public data and fine-tuned per user. It is exported to ONNX and run with onnxruntime.
- Runtime contract: `predict(window) -> {class_probs, force_estimate}`, run every hop. Inference must take under 5 ms on a laptop CPU.

**7. Intent and fusion** (turns noisy per-window predictions into clean OS events)
- Gestures: probability threshold + N-of-M voting + hysteresis + refractory period, giving press/release events. A held pinch becomes drag-hold.
- Cursor: hand IMU quaternion → yaw/pitch deltas → One Euro filter → relative mouse motion, with gain/acceleration. A "clutch" gesture freezes the cursor so the user can reposition their hand.
- Chording: collect finger-down events within a ~60 ms window, emit the chord on release, and look it up in `keymap.yaml`. This uses the doc's recommended chording-first approach.
- A mode state machine (cursor / typing / paused) controls which outputs are active. A global "pause" gesture plus a keyboard hotkey act as a safety stop.

**8. HID output**
- An abstract `HidSink` with `key(code, down)`, `move(dx, dy)` and `button(b, down)`.
- On Linux the sink is `uinput` via python-evdev, which creates a real virtual keyboard and mouse. On Windows/macOS it falls back to pynput.
- In stage 5 the same intent events can be sent back to the MCU and emitted as BLE HID, which needs no host software at runtime.

**10. Training and calibration**
- `glove train`: session list → features/windows → model. Splits are leave-one-session-out, never random windows, because random-window splits leak data and overstate accuracy.
- `glove calibrate`: about 2 minutes of on-screen prompts ("tap index × 10", "pinch-hold", rest). It then refits the LDA, or fine-tunes only the TCN head, and saves a per-user, per-wearing model. Electrode shift is handled by this recalibration, plus a later option of channel-rotation augmentation in training.

## Latency budget (target ≤ 50 ms)
| Stage | Budget |
|---|---|
| MCU batching + BLE (7.5 ms conn interval) | ~10–15 ms |
| Host parse + filter | ~1 ms |
| Window hop wait | ≤ 10–20 ms |
| Inference | ≤ 5 ms |
| Intent voting/debounce | ~5–10 ms |
| OS input | ~1 ms |

`glove bench` measures every stage from timestamps and writes a histogram. CI fails if p95 goes over budget on a replayed session.

## Milestones (follow the doc's build order)
1. **EMG only:** protocol types, BrainFlow transport, LSL bus, recorder, DSP, LDA on 5 desk taps, live viewer. Success: ≥ 90% tap accuracy within a session, with latency measured.
2. **Air mouse:** IMU parsing, cursor + One Euro filter, pinch-click, uinput sink.
3. **Fused model:** MediaPipe labeller + alignment, finger IMUs, TCN with public-data pretraining.
4. **Typing:** chord decoder + keymap and a typing-test harness that reports WPM and error rate.
5. **Both hands + BLE HID:** two-hand stream merge, custom-firmware protocol over BLE, optional on-MCU inference/HID.

## Verification
- **Unit:** packet encode/decode and CRC round-trip; seq-gap detection; filter frequency response (checked against a scipy reference); features against hand-computed values; chord/debounce state machines driven by scripted event sequences.
- **Simulator:** `transport/sim.py` generates synthetic sEMG (band-limited noise bursts per "finger" channel) plus IMU motion, so the whole pipeline runs end-to-end in CI with a null HID sink. Tests assert the expected key events.
- **Replay:** `glove replay session.h5` feeds recorded data through the live path at real-time speed. This is the main regression test once real data exists.
- **Live:** on stage 1 hardware, run `glove run` with the live viewer, type into a text editor, and record latency with `glove bench`.

## Open questions (they affect defaults, not structure)
- Who is the target user? The doc leaves this open. If the user has limited hand movement, put the intent layer's weight on EMG-only gestures and make cursor/IMU optional.
- Which host OS comes first? The plan assumes Linux, because uinput is the cleanest virtual HID.
