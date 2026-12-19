"""NovaCore transformer backbone - Qwen-compatible (with biases)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        ms = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(ms + self.eps)).to(x.dtype) * self.weight


def precompute_rope(head_dim, max_len, theta=10000.0):
    """Compute RoPE frequencies - Qwen style: cat(freqs, freqs)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1)
    return cos, sin


def apply_rotary_pos_emb(q, k, cos, sin, start=0):
    """Qwen-compatible rotary embedding."""
    L = q.size(2)
    cos = cos[start:start + L].to(q.device, q.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin[start:start + L].to(q.device, q.dtype).unsqueeze(0).unsqueeze(0)
    
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, head_dim):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        # Qwen uses bias=True for Q, K, V projections
        self.wq = nn.Linear(dim, n_heads * head_dim, bias=True)
        self.wk = nn.Linear(dim, n_kv_heads * head_dim, bias=True)
        self.wv = nn.Linear(dim, n_kv_heads * head_dim, bias=True)
        self.wo = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(self, x, cos, sin, cache=None, start=0):
        B, L, _ = x.shape
        q = self.wq(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        q, k = apply_rotary_pos_emb(q, k, cos, sin, start)
        
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
            cache[0], cache[1] = k, v
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=(L > 1))
        attn = attn.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.head_dim)
        return self.wo(attn)


class Block(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, head_dim, ffn_hidden, eps):
        super().__init__()
        self.attn_norm = RMSNorm(dim, eps)
        self.attn = Attention(dim, n_heads, n_kv_heads, head_dim)
        self.ffn_norm = RMSNorm(dim, eps)
        self.ffn = MLP(dim, ffn_hidden)

    def forward(self, x, cos, sin, cache=None, start=0):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, start)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class NovaCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            Block(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                  cfg.ffn_hidden, cfg.norm_eps)
            for _ in range(cfg.n_layers)
        ])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = precompute_rope(cfg.head_dim, max(cfg.max_seq_len * 2, 512), cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x, cache=None, start=0):
        h = self.embed(x)
        for i, blk in enumerate(self.blocks):
            c = cache[i] if cache is not None else None
            h = blk(h, self.cos, self.sin, c, start)
        return self.norm(h)
