"""Resolve config + estimate training cost.
Run: python scripts/check_config.py configs/nano.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from novacore.config import NovaConfig
from novacore.utils.device import resolve_device, resolve_dtype, set_seed, setup_threads


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/nano.yaml")
    ap.add_argument("--tflops", type=float, default=0.174)
    a = ap.parse_args()

    cfg = NovaConfig.load(a.config)
    n = cfg.model.n_params()
    dev = resolve_device(cfg.train.device)
    dt = resolve_dtype(cfg.train.dtype, dev)
    threads = setup_threads(cfg.train.threads)
    set_seed(cfg.train.seed)

    print(f"config      : {cfg.name}  ({a.config})")
    print(f"params      : {n / 1e6:.2f} M")
    print(f"shape       : L={cfg.model.n_layers} d={cfg.model.d_model} "
          f"heads={cfg.model.n_heads}/{cfg.model.n_kv_heads}kv hd={cfg.model.head_dim}")
    print(f"ctx / vocab : {cfg.model.max_seq_len} / {cfg.model.vocab_size}")
    print(f"device      : {dev} {dt} threads={threads}")
    print(f"tokens/step : {cfg.tokens_per_step:,}")
    print(f"total tokens: {cfg.tokens_per_step * cfg.train.max_steps:,}")
    print(f"opt mem MB  : {n * 16 / 1e6:.0f}  (fp32 weights+grads+adam)")

    print("\nESTIMATE (6*N*D approx, attention cost ignored)")
    for eff in (0.15, 0.35):
        tps = a.tflops * eff * 1e12 / (6 * n)
        step = cfg.tokens_per_step / tps
        total = step * cfg.train.max_steps
        print(f"  eff {int(eff * 100):>2}% : {tps:7.0f} tok/s | {step:5.1f} s/step | {total / 3600:5.2f} h")
    print("\nOK")


if __name__ == "__main__":
    main()