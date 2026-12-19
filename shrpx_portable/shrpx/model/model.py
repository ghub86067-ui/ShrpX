"""NovaModel: NovaCore + heads. Text path now; vision/audio adapters later."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from shrpx.model.core import NovaCore


class NovaModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.core = NovaCore(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.core.embed.weight

    def forward(self, x, cache=None, start=0):
        h = self.core(x, cache=cache, start=start)
        return self.lm_head(h)

    def loss(self, logits, targets):
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)
        return F.cross_entropy(logits, targets, ignore_index=-1)
