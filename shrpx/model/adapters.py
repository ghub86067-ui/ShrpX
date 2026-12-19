"""Adapters that convert raw modalities into core embeddings."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class VisionAdapter(nn.Module):
    """Linear patch projection + 2D sine position embedding."""

    def __init__(self, patch_dim, d_model, n_patches, grid):
        super().__init__()
        self.proj = nn.Linear(patch_dim, d_model, bias=True)
        self.grid = grid
        if n_patches != grid * grid:
            raise ValueError("n_patches must equal grid*grid")
        pos = self._sincos(grid, d_model)
        self.register_buffer("pos", pos, persistent=False)

    @staticmethod
    def _sincos(grid, d_model):
        pos = torch.arange(grid).float()
        i, j = torch.meshgrid(pos, pos, indexing="ij")
        i = i.reshape(-1, 1)
        j = j.reshape(-1, 1)
        d = d_model // 2
        freqs = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
        pos_i = torch.cat([torch.sin(i * freqs), torch.cos(i * freqs)], dim=-1)
        pos_j = torch.cat([torch.sin(j * freqs), torch.cos(j * freqs)], dim=-1)
        return torch.cat([pos_i, pos_j], dim=-1)

    def forward(self, patches):
        x = self.proj(patches)
        return x + self.pos.to(x.dtype)
