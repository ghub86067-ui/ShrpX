"""Build a raw text corpus from local sources (no download needed)."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path


def stdlib_sample(limit_bytes, seed=1337):
    root = Path(sys.base_prefix) / "Lib"
    if not root.is_dir():
        cands = sorted(Path(sys.base_prefix).glob("lib/python3*"))
        root = cands[0] if cands else root
    files = [p for p in root.rglob("*.py")
             if "site-packages" not in str(p) and "test" not in p.parts]
    random.Random(seed).shuffle(files)
    out, total = [], 0
    for p in files:
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        out.append(t)
        total += len(t.encode("utf-8", errors="ignore"))
        if total >= limit_bytes:
            break
    return "\n\n".join(out), total, len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-bytes", type=int, default=1000000)
    ap.add_argument("--out", default="data/raw/corpus.txt")
    a = ap.parse_args()

    parts = []
    code, nbytes, nfiles = stdlib_sample(a.code_bytes)
    parts.append(code)
    print(f"code files : {nfiles}")
    print(f"code bytes : {nbytes:,}")

    local = sorted(Path("data/raw").rglob("*.txt")) + sorted(Path("data/raw").rglob("*.md"))
    local = [p for p in local if p.name != Path(a.out).name]
    lbytes = 0
    for p in local:
        t = p.read_text(encoding="utf-8", errors="ignore")
        parts.append(t)
        lbytes += len(t.encode("utf-8", errors="ignore"))
    print(f"local txt  : {len(local)} files, {lbytes:,} bytes")

    text = "\n\n".join(parts)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"corpus     : {out}  {len(text.encode('utf-8')) / 1e6:.2f} MB")
    print("OK")


if __name__ == "__main__":
    main()
