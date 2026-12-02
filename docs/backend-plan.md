# Backend plan: Air-Keyboard-Glove (£289 build)

## Context
The gloves pair a forearm sEMG band, which reads intent (clicks, key presses), with sensors in a glove that track hand and finger position (cursor, which key). This repo is the host software that fuses them and drives the computer as a keyboard and mouse. It also holds the small firmware that streams the data and the wire protocol between them.

The hardware is the **£289 upgraded budget build**. Per glove:

| Part | Role in the software |
|---|---|
| ESP32-S3 dev board (Waveshare, DevKitC pinout) | Runs the firmware: samples everything, streams frames, and later acts as the BLE keyboard/mouse |
| 8 × Muscle BioAmp BisCute on the ESP32's 12-bit ADC1 | EMG: 4 channels in phase 1, 8 from phase 1b, at 2 kHz |
| BNO085 | Fused hand orientation for the cursor |
| 5 string-reel pots (LucidGloves style) | Finger bend, on the ESP32 ADC or an optional ADS1115 |
| 4 × LSM6DS3 via a TCA9548A | Finger accel + gyro: sideways spread and row reach |
| 1200 mAh LiPo, ADuM3160 USB isolator | Battery + BLE normally; USB only through the isolator |

Hard constraints:
- End-to-end latency under ~50 ms
- EMG band 20–450 Hz with 50 Hz mains (UK)
- 12-bit samples
- About 2 minutes of per-user calibration at each wearing

## Architecture

```
 ESP32-S3 (per glove)               Host (Python)
 ───────────────────  USB / BLE    ─────────────────────────────────────────────────────────
 BisCute ×8, BNO085,  ───────────▶ [1 Transport] ─▶ [2 Stream bus] ─┬─▶ [4 Recorder] ─▶ sessions/*.h5
 pots ×5, LSM6DS3 ×4                                                 │
 Webcam ─▶ [3 MediaPipe labeller] ───────────────────────────────────┤
                                                                     ▼
                       [5 DSP + quality] ─▶ [6 Decoder] ─▶ [7 Intent/fusion] ─▶ [8 HID out]
 Offline: sessions ─▶ [9 Label align] ─▶ [10 Train / calibrate] ─▶ models/ ─▶ [6]
```

Live, replayed and simulated data all enter at block 2, so everything downstream can be tested without hardware.

## Components

**Firmware (`firmware/`).**
- Arduino-ESP32 on PlatformIO.
- Phase 1 uses ADC1 continuous mode (DMA) at 2 kHz per channel on GPIO1–8, batches 10 samples, and writes protocol v2 frames to native USB.
- Later phases add the BNO085, pots, finger IMUs and BLE, each as an optional block in the same frame.
- EMG stays on ADC1, because ADC2 conflicts with the radio. Pots move to an ADS1115 if pins or timing get tight.

**1. Protocol and transport.**
- [docs/protocol.md](protocol.md): u16 12-bit EMG, optional quat/bend/finger blocks, CRC-16. One frame fits a BLE notification.
- `transport/serial.py` reads isolated USB; `FrameReader` resyncs after garbage and counts CRC errors.
- `transport/sim.py` makes realistic 12-bit BisCute-like data for tests.
- `transport/ble.py` (bleak) comes with phase 2.

**2. Stream bus and clock.**
- One ring buffer per stream (EMG, hand quat, bend, finger IMU, camera), timestamped on the host clock.
- MCU `micros()` is mapped to host time with a running linear fit (offset + drift).
- Lab Streaming Layer output is optional, for syncing with the camera and external tools.

**3 + 9. Camera labelling** (training only).
- MediaPipe Hands provides finger positions and tap timings.
- Each session's camera-to-EMG offset is corrected by cross-correlating tap onsets with the EMG envelope.
- Labels carry a confidence score, and low-confidence events are dropped.

**4. Recorder.** One HDF5 file per session holds raw counts for every stream, the events and the metadata (user, hand, channel count, electrode placement, firmware version). Only raw data is stored, so features can always be recomputed.

**5. DSP and signal quality.**
- Causal 4th-order Butterworth bandpass (20–450 Hz) and a 50 Hz notch, applied with persistent filter state. The bandpass also removes the mid-rail bias.
- Window 200 ms, hop 10 ms. Features: RMS, waveform length, zero crossings, slope-sign changes and MAV.
- `dsp/quality.py` flags saturated, flat (lead off) and hum-dominated (poor contact) channels. With cheap analog boards on a 12-bit ADC this is the first thing to check, and `glove stream` shows it live.

**6. Decoder.**
- First, scikit-learn LDA or a random forest on window features for rest + 5 finger taps + pinch, trained per user.
- Later, a small causal TCN on filtered EMG plus bend/IMU channels, exported to ONNX.
- Pretraining on emg2pose, emg2qwerty, Meta's neuromotor gestures and Ninapro DB2, with every dataset first transformed to look like 8 BisCute forearm channels: see [pretraining.md](pretraining.md). The pipeline is built and a CPU trial run works; the full run needs a GPU, and the trial showed no transfer to new users yet.

**7. Intent and fusion.**
- Gestures: threshold + N-of-M voting + hysteresis + refractory period → press/release. A held pinch becomes drag.
- Cursor: BNO085 quaternion → yaw/pitch deltas → One Euro filter → relative mouse motion, with a clutch gesture.
- Which key: string-reel bend (drift-free, so it gives absolute finger curl) for row reach, plus finger-IMU spread for column. EMG says *when* a key is pressed.
- Chording: finger-down events within a ~60 ms window → `keymap.yaml`.
- Mode state machine (cursor / typing / paused), with a pause gesture and hotkey as a safety stop.

**8. HID output.**
- Phases 1–4: the host emits events via `uinput` (Linux) or pynput.
- Phase 5: intent events go back to the ESP32, which presents itself as a BLE keyboard and mouse, so no host software is needed at runtime.

**10. Training and calibration.**
- `glove train` uses leave-one-session-out splits.
- `glove calibrate` takes about 2 minutes:
  - prompted taps, pinch-hold and rest for the EMG
  - an open hand and a fist to set each pot's range
  - a flat hand on the desk to zero the finger IMUs

## Latency budget (≤ 50 ms)

| Stage | Budget |
|---|---|
| 10-sample batch (5 ms) + USB or BLE (7.5 ms interval) | ~5–15 ms |
| Parse + filter | ~1 ms |
| Window hop | ≤ 10 ms |
| Inference | ≤ 5 ms |
| Voting/debounce | ~5–10 ms |
| OS input | ~1 ms |

## Milestones (the build's purchase phases)

| Phase | Hardware added | Software | Go on if |
|---|---|---|---|
| 1. EMG test, one arm | ESP32-S3, 4 BisCutes, electrodes, LiPo, isolator | Firmware, protocol, `glove stream`, recorder, features, tap decoder, calibration *(done in software)* | Taps from at least some fingers show clearly |
| 1b. More EMG | 4 more BisCutes | 8-ch firmware build, retrain *(done in software)* | All five fingers separate with 8 channels |
| 2. Air mouse | BNO085 | Quat block, BLE transport, cursor + clicks + clutch, uinput/pynput *(done in software; firmware untested)* | Cursor control feels steady |
| 3. String reels | 5 pots, reels, printed parts | Bend block, pot calibration, pot-confirmed taps *(done in software; firmware untested)* | Pots track finger bend reliably |
| 4. Finger IMUs | 4 LSM6DS3 + TCA9548A | Finger-IMU block, chording, camera labelling, the air-keyboard model (EMG press + pot curl + IMU angle), word correction and the typing test *(done in software; firmware untested)* | First glove works end to end |
| 5. Second glove | Everything again | Two-hand merge and BLE HID from the ESP32 *(done in software; HID firmware untested)*; decoding on the ESP32 itself still to do | |

If phase 1b fails (8 BisCutes can't separate fingers), upgrade only the EMG: BioListener, Meower or PiEEG-16. That needs a new transport and a change to `emg.adc_bits` (or a 24-bit sample block); the rest of the pipeline carries over.

## Verification
- Unit tests:
  - protocol round-trips for every block combination
  - C and Python encoders produce identical bytes
  - stream resync
  - quality flags
  - simulator → serial loopback → `glove stream`
- CI also compiles the firmware for 4 and 8 channels.
- On hardware: flash through the isolator, run `glove stream`, and expect about 200 frames/s, 0 CRC errors and clear bursts on finger taps.
