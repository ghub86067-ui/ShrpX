"""Generate code with Nova Qwen Coder."""
from __future__ import annotations

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer
from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel


def generate(model, tokenizer, prompt, max_new_tokens=128, temperature=0.7):
    """Simple autoregressive generation."""
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    print(f"Prompt: {prompt!r}")
    print(f"Input tokens: {input_ids.shape[1]}")
    print("\nGenerating...\n")
    
    with torch.no_grad():
        for i in range(max_new_tokens):
            # Forward pass
            logits = model(input_ids)
            next_token_logits = logits[0, -1, :] / temperature
            
            # Sample
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Check EOS
            if next_token.item() == tokenizer.eos_token_id:
                break
            
            # Append
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
            
            # Print every token
            if i % 10 == 0:
                text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
                print(text, end="\r")
    
    # Final output
    output = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    print("\n" + "=" * 60)
    print("FINAL OUTPUT:")
    print("=" * 60)
    print(output)
    print("=" * 60)
    
    return output


def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", trust_remote_code=True)
    
    print("Loading Nova Qwen Coder model...")
    cfg = NovaConfig.load("configs/qwen_coder.yaml")
    model = NovaModel(cfg.model).to(torch.float16)
    
    checkpoint = torch.load("checkpoints/nova_qwen/step0.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params")
    
    # Test prompts
    prompts = [
        "def fibonacci(n):\n",
        "class BinarySearchTree:\n    def insert(self, value):\n",
        "# Write a Python function to find the longest common subsequence\n",
    ]
    
    for prompt in prompts:
        print("\n" + "=" * 60)
        generate(model, tokenizer, prompt, max_new_tokens=64, temperature=0.7)


if __name__ == "__main__":
    main()
