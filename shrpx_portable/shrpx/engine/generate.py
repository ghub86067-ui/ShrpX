"""Text generation with KV cache + top-k/top-p sampling."""
from __future__ import annotations

import argparse

import torch

from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel
from shrpx.tokenizers.bpe import BPETokenizer


def sample(logits, temperature=1.0, top_k=0, top_p=1.0):
    logits = logits / max(1e-8, temperature)
    if top_k > 0:
        v, _ = torch.topk(logits, top_k)
        logits = torch.where(logits < v[..., -1, None], torch.full_like(logits, -1e9), logits)
    if top_p < 1.0:
        sl, si = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sl, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > top_p
        mask[..., 0] = False
        sl = sl.masked_fill(mask, -1e9)
        logits = logits.scatter(-1, si, sl)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def generate(model, tok, prompt, max_new=64, temperature=0.8, top_k=40, top_p=1.0, seed=42):
    model.eval()
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    B, kv_h, hd = 1, model.cfg.n_kv_heads, model.cfg.head_dim
    empty = lambda: torch.zeros(B, kv_h, 0, hd, device=device)
    cache = [[empty(), empty()] for _ in range(model.cfg.n_layers)]

    logits = model(x, cache=cache, start=0)
    pos = x.size(1)
    next_logits = logits[:, -1, :]

    out = []
    for _ in range(max_new):
        nxt = sample(next_logits, temperature, top_k, top_p)
        ni = nxt.item()
        if ni == tok.eos_id:
            break
        out.append(ni)
        xt = nxt.view(1, 1)
        logits = model(xt, cache=cache, start=pos)
        pos += 1
        next_logits = logits[:, -1, :]
    return tok.decode(ids + out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nano.yaml")
    ap.add_argument("--ckpt", default="checkpoints/nano/step500.pt")
    ap.add_argument("--tokenizer", default="data/tokenizers/bpe8k.json")
    ap.add_argument("--prompt", default="الذكاء الاصطناعي هو")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = NovaConfig.load(a.config)
    tok = BPETokenizer.load(a.tokenizer)
    model = NovaModel(cfg.model)
    state = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(state["model"])
    print(f"--- prompt: {a.prompt!r}  (ckpt step {state.get('step')}, val {state.get('val_loss')})")
    print(generate(model, tok, a.prompt, a.max_new, a.temperature, a.top_k, 1.0, a.seed))


if __name__ == "__main__":
    main()
