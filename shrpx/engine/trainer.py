"""Training loop: AdamW + cosine LR + grad accum + checkpointing."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel
from shrpx.data.loader import TokenDataset, epoch_batches
from shrpx.utils.device import resolve_device, resolve_dtype, setup_threads, set_seed, autocast_ctx


def build_optimizer(model, tc):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": tc.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=tc.lr, betas=(tc.beta1, tc.beta2))


def lr_at(step, tc):
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / max(1, tc.warmup_steps)
    t = min(1.0, (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps))
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(model, val_ds, tc, device, n_batches=8):
    model.eval()
    total, seen = 0.0, 0
    for i, (xb, yb) in enumerate(epoch_batches(val_ds, tc.batch_size, seed=99)):
        if i >= n_batches:
            break
        xb, yb = xb.to(device), yb.to(device)
        total += model.loss(model(xb), yb).item()
        seen += 1
    model.train()
    return total / max(1, seen)


def save_checkpoint(model, opt, step, path, val_loss=None):
    torch.save({"model": model.state_dict(), "step": step, "val_loss": val_loss}, path)


def train(cfg):
    tc = cfg.train
    device = resolve_device(tc.device)
    dtype = resolve_dtype(tc.dtype, device)
    setup_threads(tc.threads)
    set_seed(tc.seed)

    model = NovaModel(cfg.model).to(device)
    opt = build_optimizer(model, tc)
    train_ds = TokenDataset(cfg.data.train_bin, cfg.model.max_seq_len)
    val_ds = TokenDataset(cfg.data.val_bin, cfg.model.max_seq_len)

    print(f"train seqs {len(train_ds)} | val seqs {len(val_ds)}")
    print(f"device {device} {dtype} | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step, micro, epoch = 0, 0, 0
    running, tok_count = 0.0, 0
    opt.zero_grad(set_to_none=True)
    t0 = time.time()

    while step < tc.max_steps:
        for xb, yb in epoch_batches(train_ds, tc.batch_size, seed=tc.seed + epoch):
            if step >= tc.max_steps:
                break
            xb, yb = xb.to(device), yb.to(device)
            with autocast_ctx(device, dtype):
                loss = model.loss(model(xb), yb) / tc.grad_accum
            loss.backward()
            running += loss.item()
            tok_count += xb.numel()
            micro += 1
            if micro % tc.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                for pg in opt.param_groups:
                    pg["lr"] = lr_at(step, tc)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % tc.log_every == 0:
                    dt = time.time() - t0
                    print(f"step {step:4}/{tc.max_steps}  loss {running / tc.log_every:.4f}  "
                          f"tok/s {tok_count / dt:.0f}  lr {lr_at(step, tc):.2e}  {dt:.0f}s")
                    running = 0.0
                if step % tc.eval_every == 0:
                    print(f"  val loss {evaluate(model, val_ds, tc, device):.4f}")
                if step % tc.ckpt_every == 0 or step == tc.max_steps:
                    save_checkpoint(model, opt, step, out_dir / f"step{step}.pt")
        epoch += 1
    save_checkpoint(model, opt, step, out_dir / "final.pt")
    print(f"DONE in {(time.time() - t0) / 60:.1f} min | final tok/s {tok_count / (time.time() - t0):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nano.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    cfg = NovaConfig.load(a.config)
    if a.max_steps is not None:
        cfg.train.max_steps = a.max_steps
    if a.batch_size is not None:
        cfg.train.batch_size = a.batch_size
    if a.out_dir is not None:
        cfg.train.out_dir = a.out_dir
    train(cfg)


if __name__ == "__main__":
    main()
