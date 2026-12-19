"""Load Qwen Coder 1.5B weights - with biases support."""
from __future__ import annotations

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel


def main():
    print("Loading Qwen Coder 1.5B config...")
    cfg = NovaConfig.load("configs/qwen_coder.yaml")
    
    print("Downloading Qwen weights...")
    weights_path = hf_hub_download(
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "model.safetensors",
        cache_dir="checkpoints/qwen_cache"
    )
    
    print("Creating NovaModel (float16)...")
    model = NovaModel(cfg.model).to(torch.float16)
    
    print("Loading weights directly from file (zero-copy)...")
    
    with safe_open(weights_path, framework="pt", device="cpu") as f:
        # Embedding
        model.core.embed.weight.data.copy_(f.get_tensor("model.embed_tokens.weight").to(torch.float16))
        
        # Layers
        for i in range(28):
            prefix_q = f"model.layers.{i}"
            
            # Attention (with biases for Q, K, V)
            model.core.blocks[i].attn.wq.weight.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.q_proj.weight").to(torch.float16))
            model.core.blocks[i].attn.wq.bias.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.q_proj.bias").to(torch.float16))
            
            model.core.blocks[i].attn.wk.weight.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.k_proj.weight").to(torch.float16))
            model.core.blocks[i].attn.wk.bias.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.k_proj.bias").to(torch.float16))
            
            model.core.blocks[i].attn.wv.weight.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.v_proj.weight").to(torch.float16))
            model.core.blocks[i].attn.wv.bias.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.v_proj.bias").to(torch.float16))
            
            model.core.blocks[i].attn.wo.weight.data.copy_(f.get_tensor(f"{prefix_q}.self_attn.o_proj.weight").to(torch.float16))
            
            # MLP
            model.core.blocks[i].ffn.w1.weight.data.copy_(f.get_tensor(f"{prefix_q}.mlp.gate_proj.weight").to(torch.float16))
            model.core.blocks[i].ffn.w2.weight.data.copy_(f.get_tensor(f"{prefix_q}.mlp.down_proj.weight").to(torch.float16))
            model.core.blocks[i].ffn.w3.weight.data.copy_(f.get_tensor(f"{prefix_q}.mlp.up_proj.weight").to(torch.float16))
            
            # Norms
            model.core.blocks[i].attn_norm.weight.data.copy_(f.get_tensor(f"{prefix_q}.input_layernorm.weight").to(torch.float16))
            model.core.blocks[i].ffn_norm.weight.data.copy_(f.get_tensor(f"{prefix_q}.post_attention_layernorm.weight").to(torch.float16))
            
            if (i + 1) % 7 == 0:
                print(f"  loaded {i + 1}/28 layers")
        
        # Final norm
        model.core.norm.weight.data.copy_(f.get_tensor("model.norm.weight").to(torch.float16))
        
        # LM head (tied with embedding)
        if "lm_head.weight" in f.keys():
            model.lm_head.weight.data.copy_(f.get_tensor("lm_head.weight").to(torch.float16))
    
    print("Saving Nova checkpoint...")
    checkpoint = {
        "model": model.state_dict(),
        "config": cfg.model.__dict__,
        "step": 0,
        "source": "Qwen2.5-Coder-1.5B-Instruct"
    }
    
    Path("checkpoints/nova_qwen").mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, "checkpoints/nova_qwen/step0.pt")
    
    print(f"Saved to checkpoints/nova_qwen/step0.pt")
    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")
    print("DONE")


if __name__ == "__main__":
    main()
