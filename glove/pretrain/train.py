"""Multi-task pretraining of the glove encoder on public sEMG datasets.

Each step draws one batch from each enabled source (in proportion to its weight),
glovifies it, runs the shared encoder, and adds that source's task loss plus the
self-supervised masked-envelope loss. Validation uses held-out users only.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from glove.models.encoder import Encoder, EncoderConfig
from glove.models.heads import (
    GestureHead,
    KeysHead,
    PoseHead,
    ReconHead,
    frame_envelope,
    mask_frames,
)
from glove.pretrain.batches import Batch, BatchStream, make_batch
from glove.pretrain.datasets import SOURCES, Source
from glove.pretrain.datasets.emg2qwerty import VOCAB


@dataclass
class SourceConfig:
    root: str
    weight: float = 1.0
    val_users: list[str] | None = None


@dataclass
class TrainConfig:
    sources: dict[str, SourceConfig] = field(default_factory=dict)
    out_dir: str = "runs/pretrain"
    steps: int = 100_000
    batch_size: int = 32
    window_s: float = 4.0
    warmup_s: float = 0.25
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    recon_weight: float = 0.5
    eval_every: int = 1000
    eval_batches: int = 20
    ckpt_every: int = 1000
    num_workers: int = 4
    seed: int = 0
    device: str = "auto"
    amp: bool = True
    encoder: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, **overrides) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        raw["sources"] = {k: SourceConfig(**v) for k, v in (raw.get("sources") or {}).items()}
        return cls(**raw)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GloveModel(nn.Module):
    def __init__(self, enc_cfg: EncoderConfig, sources: dict[str, Source]) -> None:
        super().__init__()
        self.encoder = Encoder(enc_cfg)
        d = enc_cfg.dim
        self.recon = ReconHead(d, enc_cfg.in_channels)
        self.heads = nn.ModuleDict()
        for name, src in sources.items():
            if src.task == "pose":
                self.heads[name] = PoseHead(d)
            elif src.task == "keys":
                self.heads[name] = KeysHead(d, len(VOCAB))
            elif src.task == "gesture":
                self.heads[name] = GestureHead(d, src.n_classes)


def batch_losses(model: GloveModel, b: Batch, gen: torch.Generator, recon_weight: float
                 ) -> tuple[torch.Tensor, dict[str, float]]:
    """Task loss + masked-envelope loss for one batch."""
    metrics: dict[str, float] = {}
    hs, recon_losses = [], []
    for x in b.x:
        target_env = frame_envelope(x)
        xm, mask = mask_frames(x, gen)
        h = model.encoder(xm)
        hs.append(h)
        pred = model.recon(h)
        recon_losses.append(((pred - target_env) ** 2).mean(-1)[mask.to(x.device)].mean())
    recon = torch.stack(recon_losses).mean()
    metrics["recon"] = recon.item()

    head = model.heads[b.source]
    if b.task == "pose":
        pred = head(hs[0])
        task = nn.functional.mse_loss(pred, b.pose)
        ss_res = ((pred - b.pose) ** 2).sum((0, 1))
        ss_tot = ((b.pose - b.pose.mean((0, 1))) ** 2).sum((0, 1)) + 1e-6
        metrics["pose_r2"] = (1 - ss_res / ss_tot).mean().item()
    elif b.task == "gesture":
        logits = head(hs[0])
        n_cls = logits.shape[-1]
        counts = torch.bincount(b.gesture.flatten(), minlength=n_cls).float()
        weight = torch.where(counts > 0, counts.sum() / (counts * n_cls + 1e-6), torch.zeros_like(counts))
        task = nn.functional.cross_entropy(logits.reshape(-1, n_cls), b.gesture.flatten(),
                                           weight=weight.clamp(max=50.0))
        pred = logits.argmax(-1)
        active = b.gesture > 0
        metrics["gesture_acc_active"] = (pred[active] == b.gesture[active]).float().mean().item() \
            if active.any() else float("nan")
    elif b.task == "keys":
        logp = head(hs[0], hs[1])  # (B, F, V+1)
        f = logp.shape[1]
        task = nn.functional.ctc_loss(
            logp.transpose(0, 1), b.targets, torch.full((logp.shape[0],), f, dtype=torch.long),
            b.target_lengths, blank=0, zero_infinity=True,
        )
    else:
        task = torch.zeros((), device=recon.device)
    metrics[f"{b.task}_loss"] = task.item()
    return task + recon_weight * recon, metrics


def build_sources(cfg: TrainConfig, log=print) -> dict[str, Source]:
    sources = {}
    for name, sc in cfg.sources.items():
        if name not in SOURCES:
            raise ValueError(f"unknown source {name!r}; choose from {sorted(SOURCES)}")
        if not Path(sc.root).exists():
            log(f"skip {name}: {sc.root} not found")
            continue
        src = SOURCES[name](sc.root, val_users=sc.val_users)
        n_train, n_val = len(src.split("train")), len(src.split("val"))
        if n_train == 0:
            log(f"skip {name}: no training recordings in {sc.root}")
            continue
        log(f"{name}: {n_train} train / {n_val} val recordings, {len(src.users)} users")
        sources[name] = src
    if not sources:
        raise SystemExit("no usable datasets; run `glove data download` first (see docs/pretraining.md)")
    return sources


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def evaluate(model: GloveModel, sources: dict[str, Source], cfg: TrainConfig, device) -> dict:
    model.eval()
    out: dict[str, float] = {}
    gen = torch.Generator().manual_seed(1234)
    for name, src in sources.items():
        if not src.split("val"):
            continue
        rng = np.random.default_rng(1234)
        agg: dict[str, list[float]] = {}
        for _ in range(cfg.eval_batches):
            b = make_batch(src, rng, cfg.batch_size, cfg.window_s, cfg.warmup_s, split="val").to(device)
            _, m = batch_losses(model, b, gen, cfg.recon_weight)
            for k, v in m.items():
                agg.setdefault(k, []).append(v)
        out.update({f"val/{name}/{k}": float(np.nanmean(v)) for k, v in agg.items()})
    model.train()
    return out


def save(path: Path, model: GloveModel, opt, step: int, cfg: TrainConfig) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "encoder_config": model.encoder.config_dict(), "train_config": cfg.__dict__ | {
                    "sources": {k: v.__dict__ for k, v in cfg.sources.items()}}}, tmp)
    tmp.replace(path)


def train(cfg: TrainConfig, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sources = build_sources(cfg, log)
    model = GloveModel(EncoderConfig(**cfg.encoder), sources).to(device)
    n_params = sum(p.numel() for p in model.encoder.parameters())
    log(f"device {device}, encoder {n_params / 1e6:.2f} M params, "
        f"receptive field {model.encoder.receptive_field_frames * 10} ms")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start = 0
    ckpt = out / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
        log(f"resumed from {ckpt} at step {start}")

    workers = max(0, cfg.num_workers // len(sources))
    loaders = {
        name: iter(torch.utils.data.DataLoader(
            BatchStream(src, cfg.batch_size, seed=cfg.seed + 7919 * i + start, window_s=cfg.window_s,
                        warmup_s=cfg.warmup_s),
            batch_size=None, num_workers=workers, persistent_workers=workers > 0,
            prefetch_factor=2 if workers else None))
        for i, (name, src) in enumerate(sources.items())
    }
    names = list(sources)
    weights = np.array([cfg.sources[n].weight for n in names], float)
    weights /= weights.sum()
    rng = np.random.default_rng(cfg.seed + start)
    gen = torch.Generator().manual_seed(cfg.seed + start)

    log_path = out / "metrics.csv"
    fieldnames = None
    window: dict[str, list[float]] = {}
    t0, samples = time.monotonic(), 0
    last_eval: dict = {}
    for step in range(start, cfg.steps):
        name = names[rng.choice(len(names), p=weights)]
        b = next(loaders[name]).to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss, m = batch_losses(model, b, gen, cfg.recon_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        samples += b.x[0].shape[0] * len(b.x)
        for k, v in m.items():
            window.setdefault(f"train/{name}/{k}", []).append(v)

        done = step + 1
        if done % cfg.eval_every == 0 or done == cfg.steps:
            elapsed = time.monotonic() - t0
            row = {"step": done, "lr": lr_at(step, cfg), "windows_per_s": samples / elapsed}
            row |= {k: float(np.nanmean(v)) for k, v in window.items()}
            last_eval = evaluate(model, sources, cfg, device)
            row |= last_eval
            new = fieldnames is None and not log_path.exists()
            fieldnames = fieldnames or list(row)
            with log_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)
            log("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
            window, t0, samples = {}, time.monotonic(), 0
        if done % cfg.ckpt_every == 0 or done == cfg.steps:
            save(ckpt, model, opt, done, cfg)

    torch.save({"encoder": model.encoder.state_dict(), "encoder_config": model.encoder.config_dict()},
               out / "encoder.pt")
    log(f"saved {out / 'encoder.pt'}")
    return last_eval
