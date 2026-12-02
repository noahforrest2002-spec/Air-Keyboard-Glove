# Glove firmware (ESP32-S3)

Reads the Muscle BioAmp BisCute EMG boards on the ESP32-S3's ADC1 at 2 kHz and streams protocol v2 frames (see `../docs/protocol.md`). From phase 2 it also reads the slow sensors at 100 Hz on the other core:
- BNO085 hand orientation
- string-reel pots on two ADS1115s
- 4 × LSM6DS3 finger IMUs behind a TCA9548A

It streams over USB or Bluetooth LE.

> **Status:** phase 1 (`stage1`, `stage1_8ch`) is the path to try first. The phase 2–4 sensor drivers and the BLE transport compile in CI but have **not run on real parts yet**:
> - pin choices, I²C timing and BLE throughput (200 notifications/s) all need checking on hardware
> - expect to adjust `src/config.h`

## Safety

**Only connect USB through the ADuM3160 isolator while electrodes are on skin.** Without it, the electrodes are wired to whatever the laptop's charger is wired to. Never charge the LiPo while wearing the glove.

## Build environments

| Env | Phase | Adds |
|---|---|---|
| `stage1` | 1 | 4 BisCute EMG channels over USB |
| `stage1_8ch` | 1b | 8 EMG channels |
| `stage2_air_mouse` | 2 | BNO085 hand orientation |
| `stage3_reels` | 3 | 5 string-reel pots (two ADS1115s) |
| `stage4_full` | 4 | 4 finger IMUs, over USB |
| `stage4_full_ble` | 4 | Same, over Bluetooth on battery, advertising as `AirGlove-R` (or `-L` with `HAND_ID=0`) |

```bash
pio run -e stage1 -t upload
```

Set `HAND_ID` in `platformio.ini` (`0` left, `1` right) before flashing the second glove.

## Wiring

All pin and address choices live in `src/config.h`.

| Part | Connects to | Notes |
|---|---|---|
| BisCute 1–8 OUT | GPIO1–GPIO8 (ADC1) | 1–4 in phase 1, 5–8 in phase 1b. Check each board's supply and output range against 3.3 V. |
| BisCute VCC / GND | 3V3 / GND | One shared reference electrode on a bony spot near the elbow |
| I²C SDA / SCL | GPIO17 / GPIO18 | 400 kHz; one bus for all slow sensors. Check these pins are free on your board. |
| BNO085 | I²C, address 0x4A | Back of the hand. Its own fusion runs on the chip (game rotation vector). |
| ADS1115 A | I²C 0x48 (ADDR → GND) | AIN0–3 = thumb, index, middle, ring pots |
| ADS1115 B | I²C 0x49 (ADDR → VDD) | AIN0 = pinky pot |
| Pots (b10k) | 3V3 – wiper – GND | Wiper to the ADS1115 input |
| TCA9548A | I²C 0x70 | Channels 0–3 → index, middle, ring, pinky IMUs |
| LSM6DS3 × 4 | TCA9548A channel 0–3, address 0x6A | ±4 g, ±2000 dps, 104 Hz |

Electrodes: space the pairs evenly around the thickest part of the forearm, about a third of the way from elbow to wrist.

## What gets sent

- Every frame carries 10 EMG samples.
- **Even-numbered frames** also carry the newest hand orientation and pot readings; **odd-numbered frames** carry the finger IMUs. Each updates at 100 Hz, and the largest frame (8 channels + finger IMUs) is 224 bytes, inside one 244-byte BLE notification.
- Over BLE the glove advertises `AirGlove-L`/`-R`. Every frame is a notification on characteristic `6e400002-a1e5-4c2e-9d3f-0a1c0de9f00d`.

## On the host

```bash
uv run glove view --port /dev/ttyACM0     # live traces and channel health while you place electrodes
```

```bash
uv run glove stream --port /dev/ttyACM0   # USB, text summary once a second
```

```bash
uv run glove stream --ble                 # Bluetooth (uv sync --extra ble)
```

Then `glove calibrate` and `glove run` (see `../docs/usage.md`).
