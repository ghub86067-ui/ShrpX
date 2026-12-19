"""Encode corpus.txt -> train.bin / val.bin (uint16 memmap)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from shrpx.tokenizers.bpe import BPETokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="data/raw/corpus.txt")
    ap.add_argument("--tokenizer", default="data/tokenizers/bpe8k.json")
    ap.add_argument("--out-dir", default="data/tokenized")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    a = ap.parse_args()

    tok = BPETokenizer.load(a.tokenizer)
    text = Path(a.src).read_text(encoding="utf-8")
    ids = np.array(tok.encode(text), dtype=np.uint16)
    n = len(ids)
    nv = int(n * a.val_ratio)
    nt = n - nv

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.bin").write_bytes(ids[:nt].tobytes())
    (out / "val.bin").write_bytes(ids[nt:].tobytes())
    print(f"total tokens : {n:,}")
    print(f"train tokens : {nt:,}")
    print(f"val tokens   : {nv:,}")
    print(f"chars/token  : {len(text) / n:.3f}")
    print(f"epochs@1000st: ~{1000 * (a.batch if False else 8192) // n if n else 0}")
    print("OK")


if __name__ == "__main__":
    main()
