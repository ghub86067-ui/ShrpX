"""Mmap token dataset + batch builder (device-agnostic)."""
from __future__ import annotations

import numpy as np
import torch


class TokenDataset:
    def __init__(self, path, seq_len):
        self.buf = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len

    def __len__(self):
        return max(0, (len(self.buf) - 1) // self.seq_len)

    def __getitem__(self, i):
        s = i * self.seq_len
        x = self.buf[s:s + self.seq_len].astype(np.int64)
        y = self.buf[s + 1:s + 1 + self.seq_len].astype(np.int64)
        return x, y


def epoch_batches(ds, batch_size, seed=0):
    g = np.random.RandomState(seed)
    idx = g.permutation(len(ds))
    for s in range(0, len(idx) - batch_size + 1, batch_size):
        sel = idx[s:s + batch_size]
        xb = np.stack([ds[int(i)][0] for i in sel])
        yb = np.stack([ds[int(i)][1] for i in sel])
        yield torch.from_numpy(xb), torch.from_numpy(yb)
