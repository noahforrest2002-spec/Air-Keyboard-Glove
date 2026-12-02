# Glove firmware (ESP32-S3)

Stage-1 firmware for the £289 build: reads Muscle BioAmp BisCute EMG boards on the ESP32-S3's ADC1 and streams protocol v2 frames (see `../docs/protocol.md`) over native USB. Later stages add the BNO085, string-reel pots, finger IMUs and BLE.

## Safety

**Only connect USB through the ADuM3160 isolator while electrodes are on skin.** Without it, the electrodes are wired to whatever the laptop's charger is wired to. Never charge the LiPo while wearing the glove.

## Wiring (phase 1 / 1b)

| BisCute | ESP32-S3 pin |
|---|---|
| Channel 1–4 OUT (phase 1) | GPIO1–GPIO4 |
| Channel 5–8 OUT (phase 1b) | GPIO5–GPIO8 |
| VCC / GND | 3V3 / GND (check each board's supply and output range against 3.3 V first) |

- All EMG inputs are on ADC1 (GPIO1–10). ADC2 conflicts with the radio, so don't use it.
- Electrodes: space the pairs evenly around the thickest part of the forearm, about a third of the way from elbow to wrist. Put one shared reference electrode on a bony spot near the elbow.

## Build and flash

```bash
pio run -e stage1 -t upload
```

Use `-e stage1_8ch` for phase 1b. `HAND_ID` and `SAMPLE_RATE_HZ` are build flags in `platformio.ini`.

Then on the host:

```bash
uv run glove stream --port /dev/ttyACM0
```
