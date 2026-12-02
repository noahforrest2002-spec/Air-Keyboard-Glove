# Air-Keyboard-Glove

Input gloves that replace the keyboard and mouse. A forearm sEMG band reads intent (clicks, key presses). Sensors in the glove track hand and finger position (cursor, which key). An ESP32-S3 streams everything to this software, which fuses it and drives the computer as a standard keyboard and mouse.

- Architecture, latency budget and milestones: [docs/backend-plan.md](docs/backend-plan.md)
- Using it (calibrate, run, gestures, chords): [docs/usage.md](docs/usage.md)
- Wire protocol: [docs/protocol.md](docs/protocol.md)
- Firmware and wiring: [firmware/README.md](firmware/README.md)
- Pretraining on public sEMG datasets: [docs/pretraining.md](docs/pretraining.md)
- Third-party data: [NOTICE](NOTICE)

## Hardware: the £289 build

Both gloves cost about £289, from off-the-shelf parts with no custom PCB. Per glove:

| Part | Qty | Used for |
|---|---|---|
| ESP32-S3 dev board (Waveshare, DevKitC pinout) | 1 | Sampling, streaming, later BLE keyboard/mouse |
| Muscle BioAmp BisCute EMG kit | 8 | EMG on the forearm, on the ESP32's 12-bit ADC |
| BNO085 IMU | 1 | Hand orientation → cursor |
| LSM6DS3 IMU + TCA9548A I²C mux | 4 + 1 | Finger spread and row reach |
| String reels (b10k pots, badge reels, printed parts) | 5 | Finger bend |
| 1200 mAh LiPo | 1 | Power |

Shared between the gloves: Ag/AgCl gel electrodes and an ADuM3160 USB isolator.

## Status

Software is written and tested against the simulator for every phase below. **Nothing has run on real hardware yet.**

| Phase | Hardware | Software |
|---|---|---|
| **1. EMG test, one arm (4 ch)** | ESP32-S3, 4 BisCutes | Firmware; `glove stream`, `view`, `record`, `calibrate`, `train`, `replay`, `bench`; tap decoder; camera labelling (`glove label`, webcam) |
| 1b. 8 channels | 4 more BisCutes | 8-channel firmware build |
| 2. Air mouse | BNO085 | Firmware driver (untested); cursor with smoothing, clutch and clicks; keyboard/mouse output |
| 3. String reels | Pots + reels | Firmware driver (untested); pot calibration; pots confirm EMG taps |
| 4. Finger IMUs | LSM6DS3 ×4 + mux | Firmware driver and BLE (untested); **air keyboard** (pot curl + IMU angle pick the key) with word correction; `glove typetest` |
| 5. Second glove | Everything again | Two gloves typing together works in the simulator; the glove as a Bluetooth keyboard/mouse (`stage5_ble_hid`, untested) |

## Quick start

```bash
uv sync --extra stage1
uv run pytest
uv run glove stream --sim                  # synthetic glove, no hardware needed
uv run glove stream --port /dev/ttyACM0    # real glove, flashed with firmware/ (through the isolator)
uv run glove view --sim                    # live signal viewer (uv sync --extra viewer)
uv run glove calibrate --sim --fast --quiet --user sim
uv run glove run --sim --fast --profile profiles/sim/profile.joblib --type-text "hello world"
```

The full workflow (calibrate, run, record, replay, train, bench) and the gestures are in [docs/usage.md](docs/usage.md).

Pretraining the decoder on emg2pose, emg2qwerty, Meta's neuromotor data and Ninapro (GPU recommended):

```bash
uv sync --extra neural --extra stage1
uv run glove data download neuromotor --mini --root data
uv run glove pretrain --config config/pretrain.yaml --data-root data
```

`glove stream` prints the frame rate, dropped frames, CRC errors and a health flag for each channel once a second. The flags are `saturated`, `flat` (lead off) and `hum` (poor contact).

## Code layout

| Package | Role |
|---|---|
| `firmware/` | ESP32-S3 firmware (PlatformIO); `lib/frame` is the shared C frame encoder |
| `glove/protocol` | Protocol v2 encode/decode and stream parser |
| `glove/transport` | USB serial, Bluetooth LE, simulator (all sensors, scripted users, two gloves) |
| `glove/dsp` | Live filter, EMG features, BisCute noise model, signal-quality checks |
| `glove/models` | Tap decoder (NNLS/LDA/RF); causal TCN encoder, task heads, streaming runtime, ONNX export, fine-tuning |
| `glove/pretrain` | Dataset loaders, glove-style transform, multi-task pretraining, linear probe, downloads |
| `glove/bus`, `glove/record` | Clock sync, frame hub, HDF5 sessions |
| `glove/calib` | Guided calibration and per-user profiles |
| `glove/intent` | Gesture voting, chord typing + keymap, air keyboard, word correction, cursor, modes and the pause safety stop |
| `glove/hid` | Keyboard/mouse output: uinput (Linux), pynput, the glove itself as a Bluetooth keyboard, or a recording sink |
| `glove/run.py` | The live pipeline |
| `glove/ui` | Live signal viewer: window (pyqtgraph) and terminal versions |
| `glove/label` | Camera labelling: MediaPipe hand tracking, tap detection, tuning against keyboard presses, alignment with EMG |
| `glove/typetest.py` | Typing test: WPM and error rates (simulated or live) |

## Safety

The BisCute boards are wired straight to the ESP32, so while electrodes are on skin the glove must never connect to anything mains-powered:
- Run on the LiPo and stream over Bluetooth.
- When you need USB (flashing or phase-1 streaming), go **through the ADuM3160 isolator**.
- Never charge while wearing the glove.
- Keep early sessions short and check your skin for irritation from the gel electrodes.
