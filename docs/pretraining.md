# Pretraining on public sEMG data

The glove's EMG decoder can be pretrained on public datasets before the hardware exists. Then the 2-minute calibration on the real glove only has to fine-tune it. This page covers what each dataset adds, how the data is made to look like the glove's, and how to run the full job on a GPU.

## Datasets

| Dataset | Signal | Used for | Size | Licence |
|---|---|---|---|---|
| [emg2pose](https://github.com/facebookresearch/emg2pose) | 16-ch wrist band, 2 kHz | Joint angles (20) → finger curl, the same quantity the string reels measure | 431 GiB (mini: 0.6 GiB, one user) | CC BY-NC-SA 4.0 |
| [emg2qwerty](https://github.com/facebookresearch/emg2qwerty) | Two 16-ch wrist bands, 2 kHz | Typed characters (CTC), from both hands together | 287 GiB compressed | CC BY-NC 4.0 |
| [Neuromotor discrete gestures](https://github.com/facebookresearch/generic-neuromotor-interface) | 16-ch wrist band, 2 kHz | Index/middle press + release, thumb gestures: closest to the glove's taps | 33 GB (small subset: 1.1 GB, 3 users) | CC BY-NC 4.0 |
| [Ninapro DB2](https://ninapro.hevs.ch) | 12 electrodes, 8 in a ring around the forearm, 2 kHz | 49 hand movements + rest | 40 subjects | Cite the Ninapro paper |

The three Meta datasets are licensed non-commercially. Weights trained on emg2pose are also share-alike. Keep any pretrained model non-commercial unless you retrain without them.

## Making it look like glove data

The public data comes from high-quality bands at the wrist. The glove has 8 cheap BisCute channels on the forearm, read by a 12-bit ADC. `glove/pretrain/glovify.py` closes as much of that gap as it can before the model sees anything:

1. **8 channels:** the 16-electrode rings are averaged in adjacent pairs. Ninapro uses its 8 forearm-ring electrodes.
2. **BisCute + ESP32 model** (`glove/dsp/biscute.py`, shared with the simulator):
   - random gain per channel
   - noise
   - 50 Hz hum
   - mid-rail bias
   - 12-bit quantisation and clipping
3. **Augmentation:**
   - ring rotation (the band sits differently each time it goes on)
   - mirroring (other arm)
   - a dropped channel (lead off)
4. **The live filter** (`glove/dsp/filters.py`) is applied exactly as on the glove, and the window is normalised by its overall RMS.

Wrist and forearm placement still differ, and nothing can fully remove that. Ninapro DB2 is the closest match, which is why it gets a higher weight in `config/pretrain.yaml`.

## The model

- **Encoder** (`glove/models/encoder.py`):
  - a causal temporal-conv net on 8 × 2 kHz input that outputs a 128-dim embedding every 10 ms
  - 0.64 M parameters, 2.5 s receptive field
  - fully causal, which a test checks, so the same weights run live via `glove/models/runtime.py`
- **Heads** (`glove/models/heads.py`), trained together:
  - pose regression (emg2pose)
  - CTC typing over both hands (emg2qwerty)
  - gesture classification (neuromotor and Ninapro)
  - a self-supervised head that predicts each channel's envelope in masked frames, on every batch
- **Validation** always uses users the model never trained on.

## Run it on a GPU

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and a CUDA GPU (or Apple silicon with `--device mps`).

1. Get the code and install it:

```bash
git clone https://github.com/noahforrest2002-spec/Air-Keyboard-Glove.git
```

```bash
cd Air-Keyboard-Glove && uv sync --extra neural --extra stage1
```

2. Download the data. Everything needs at least 800 GB of free disk; emg2qwerty's extracted size isn't published, so allow more. Each command streams its archive, so no extra space is needed for the archive itself.

```bash
uv run glove data download neuromotor --root data
```

```bash
uv run glove data download emg2qwerty --root data
```

```bash
uv run glove data download emg2pose --root data
```

Ninapro DB2 can't be fetched automatically yet, because its link pattern couldn't be checked when this was written. On https://ninapro.hevs.ch, open the DB2 page, copy subject 1's zip link, replace the `1` with `{n}` and run:

```bash
uv run glove data download ninapro_db2 --root data --url-template "PASTE_LINK_WITH_{n}"
```

Or put the zips in `data/ninapro_db2/` by hand and run:

```bash
uv run glove data download ninapro_db2 --root data --unpack-only
```

Any dataset that's missing is skipped with a message, so you can start with whatever you have.

3. Train. Checkpoints resume automatically if the run stops.

```bash
uv run glove pretrain --config config/pretrain.yaml --data-root data
```

Outputs go to `runs/pretrain/`:
- `metrics.csv`: train and held-out-user metrics every 2,000 steps
- `last.pt`: the full checkpoint
- `encoder.pt`: the encoder for fine-tuning

4. Check that it helped. This compares the result with a random encoder on users the model didn't see:

```bash
uv run glove probe runs/pretrain/encoder.pt --root data/emg2pose
```

### Smaller first steps

- **Partial downloads**, enough to try the pipeline:
  - `--mini` gives the emg2pose and neuromotor sample sets
  - `emg2qwerty --sessions 20` keeps the first 20 sessions
  - `emg2pose --users 20 --files-per-user 30` keeps part of 20 users
- **Colab:** mount Google Drive, then pass `--data-root /content/drive/MyDrive/emg-data`. Download to Drive once, not every session. On Colab's disk, use partial downloads.

### How long it takes

Measured in the development sandbox (4 CPU cores, no GPU), building 4 s glove-style windows takes:

| Dataset | Windows/s per CPU core |
|---|---|
| emg2pose | 167 |
| emg2qwerty | 99 (two hands) |
| neuromotor | 179 |

The default run is 100,000 steps × 64 windows = 6.4 M windows. With `num_workers: 8`, data preparation alone takes roughly 1.5–2.5 hours. GPU time for the model wasn't measured here, so the real run will take at least that long. If the GPU sits idle waiting for data, raise `num_workers` to match your CPU cores.

## What the CPU trial run showed

These are results from `config/pretrain-smoke.yaml`: 600 steps of 16 windows, on 4 emg2pose users, 3 emg2qwerty sessions and 3 neuromotor users, plus 2 held-out emg2pose users.

| | Start (step 100) | End (step 600) |
|---|---|---|
| Masked-envelope loss (train) | 3.8–4.7 | 1.7–1.9 |
| Typing CTC loss (train) | 45.7 | 4.0 |
| Gesture loss (train) | 2.33 | 2.00 |
| Pose R², held-out users | −0.37 | −0.11 |
| Gesture accuracy, held-out user | 16% | 13% |

Linear probe (ridge from frozen features to joint angles, held-out users):

| Encoder | Train users R² | Held-out users R² |
|---|---|---|
| Random | 0.02 | −0.10 |
| Trial run | 0.15 | −0.18 |

**Conclusion:** the pipeline trains, and losses fall on every task. With this little data and so few steps, the features fit the training users but don't yet transfer to new people. The trial shows no benefit from pretraining. The full run, with hundreds of users, is what tests whether it helps. Judge it by the held-out-user numbers in `metrics.csv` and by `glove probe`, not by the training losses.

## After pretraining

`glove/models/finetune.py` turns a frozen encoder + LDA into a tap classifier using a few dozen labelled taps. That's the calibration path for phase 1, once the glove records its own data. On the simulator, even a random encoder separates the 5 simulated fingers well above chance, which is a test in `tests/test_pretrain.py`. Real-glove accuracy is unknown until there are phase-1 recordings.

To run the encoder on a CPU without PyTorch:

```bash
uv run glove export runs/pretrain/encoder.pt --out models/encoder.onnx
```
