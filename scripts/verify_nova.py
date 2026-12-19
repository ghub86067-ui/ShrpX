"""Verify Nova output matches Hugging Face Qwen output (Memory Optimized)."""
import sys
import gc
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoModelForCausalLM, AutoTokenizer
from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel

print("1. Loading Nova Qwen FIRST (to save RAM)...")
cfg = NovaConfig.load("configs/qwen_coder.yaml")
nova_model = NovaModel(cfg.model).to(torch.float16)
checkpoint = torch.load("checkpoints/nova_qwen/step0.pt", map_location="cpu")
nova_model.load_state_dict(checkpoint["model"])
nova_model.eval()
print("   Nova Model loaded successfully.")

print("2. Loading Hugging Face Qwen...")
hf_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-Coder-1.5B-Instruct", 
    dtype=torch.float16, 
    trust_remote_code=True
).to("cpu")
hf_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", trust_remote_code=True)
print("   HF Model loaded successfully.")

print("3. Preparing input...")
prompt = "def hello():\n"
messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": prompt}
]
text = hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = hf_tokenizer.encode(text, return_tensors="pt").to("cpu")

print(f"Input text:\n{text}")
print(f"Input IDs shape: {input_ids.shape}")

print("4. Running forward pass...")
with torch.no_grad():
    # Run HF first, then Nova, to keep memory stable
    hf_logits = hf_model(input_ids).logits
    nova_logits = nova_model(input_ids)

print("5. Comparing logits...")
hf_last = hf_logits[0, -1, :]
nova_last = nova_logits[0, -1, :]

max_diff = torch.max(torch.abs(hf_last - nova_last)).item()
print(f"Max absolute difference in logits: {max_diff:.6e}")

if max_diff < 1e-3:
    print("✅ SUCCESS: Nova logits match Hugging Face Qwen perfectly!")
    
    print("\n6. Testing Nova generation (greedy decoding)...")
    gen_ids = input_ids.clone()
    for _ in range(50):
        with torch.no_grad():
            logits = nova_model(gen_ids)[0, -1, :]
            next_token = torch.argmax(logits).unsqueeze(0).unsqueeze(0)
            gen_ids = torch.cat([gen_ids, next_token], dim=1)
            if next_token.item() == hf_tokenizer.eos_token_id:
                break
    
    print("-" * 60)
    print("Nova Generated Output:")
    print(hf_tokenizer.decode(gen_ids[0], skip_special_tokens=True))
    print("-" * 60)
else:
    print("❌ FAIL: Logits do not match. Architecture mapping error.")
    print(f"HF top 5 tokens: {hf_tokenizer.decode(torch.topk(hf_last, 5).indices.tolist())}")
    print(f"Nova top 5 tokens: {hf_tokenizer.decode(torch.topk(nova_last, 5).indices.tolist())}")

# Clean up
del hf_model
gc.collect()
