# Air-Keyboard-Glove

Host-side backend for a pair of input gloves. A forearm sEMG band reads intent (clicks, key presses), IMUs in a glove track hand and finger position (cursor, which key), and this software fuses both and drives the computer as a standard keyboard and mouse.

The full architecture, latency budget and milestones are in [docs/backend-plan.md](docs/backend-plan.md).

## Pipeline

```
transport → bus (LSL) → dsp → decoder → intent → hid
                 └→ recorder → label/align → train/calibrate → decoder
```

| Package | Role |
|---|---|
| `glove/protocol` | Binary frame format shared with the firmware (implemented) |
| `glove/transport` | BLE, USB serial, BrainFlow (stage 1), simulator |
| `glove/bus` | Ring buffers, Lab Streaming Layer, clock alignment |
| `glove/record` | HDF5 session recorder |
| `glove/label` | MediaPipe camera labelling and alignment |
| `glove/dsp` | Causal filters, windowing, EMG features |
| `glove/models` | LDA/RF and TCN decoders, ONNX runtime |
| `glove/intent` | Debounce, cursor, chord typing, mode state machine |
| `glove/hid` | Virtual keyboard/mouse (uinput on Linux, pynput elsewhere) |
| `glove/calib` | 2-minute per-wearing calibration |
| `glove/ui` | Live signal viewer, calibration prompts |

## Milestones

1. EMG only: decode 5 finger taps on a desk
2. Air mouse: hand IMU cursor + EMG pinch-click
3. Fused model: finger IMUs + camera-labelled training
4. Typing: chording first
5. Both hands, BLE HID, custom PCB

## Development

```bash
uv sync
uv run pytest
uv run glove --help
```

Optional extras: `uv sync --extra stage1` (hardware, recording, classical models), plus `ble`, `hid-linux`, `hid-desktop`, `label` and `neural`.

## Safety

While electrodes are on skin, never connect the device by USB to a computer that is charging from the mains unless the USB link is isolated. Run on battery and BLE.
