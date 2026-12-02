# Air-Keyboard-Glove

Input gloves that replace the keyboard and mouse. A forearm sEMG band reads intent (clicks, key presses). Sensors in the glove track hand and finger position (cursor, which key). An ESP32-S3 streams everything to this software, which fuses it and drives the computer as a standard keyboard and mouse.

- Architecture, latency budget and milestones: [docs/backend-plan.md](docs/backend-plan.md)
- Wire protocol: [docs/protocol.md](docs/protocol.md)
- Firmware and wiring: [firmware/README.md](firmware/README.md)
- Pretraining on public sEMG datasets: [docs/pretraining.md](docs/pretraining.md)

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

| Phase | Hardware | Software |
|---|---|---|
| **1. EMG test, one arm (4 ch)** | ESP32-S3, 4 BisCutes | Firmware, protocol, `glove stream` working; recorder, DSP and LDA next |
| 1b. 8 channels | 4 more BisCutes | 8-channel firmware build ready |
| 2. Air mouse | BNO085 | Not started |
| 3. String reels | Pots + reels | Not started |
| 4. Finger IMUs | LSM6DS3 ×4 + mux | Not started |
| 5. Second glove | Everything again | Not started |

## Quick start

```bash
uv sync --extra stage1
uv run pytest
uv run glove stream --sim                  # synthetic glove, no hardware needed
uv run glove stream --port /dev/ttyACM0    # real glove, flashed with firmware/ (through the isolator)
```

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
| `glove/transport` | USB serial, simulator; BLE later |
| `glove/dsp` | Live filter, BisCute noise model, signal-quality checks |
| `glove/models` | Causal TCN encoder, task heads, streaming runtime, ONNX export, per-user fine-tuning |
| `glove/pretrain` | Dataset loaders, glove-style transform, multi-task pretraining, linear probe, downloads |
| `glove/bus`, `record`, `label`, `intent`, `hid`, `calib`, `ui` | Planned; see the backend plan |

## Safety

The BisCute boards are wired straight to the ESP32, so while electrodes are on skin the glove must never connect to anything mains-powered:
- Run on the LiPo and stream over Bluetooth.
- When you need USB (flashing or phase-1 streaming), go **through the ADuM3160 isolator**.
- Never charge while wearing the glove.
- Keep early sessions short and check your skin for irritation from the gel electrodes.
