"""Interactive chat with Nova Qwen Coder."""
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer
from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel


def load_model():
    print("Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", trust_remote_code=True)
    
    print("Loading model (this may take a minute)...")
    cfg = NovaConfig.load("configs/qwen_coder.yaml")
    model = NovaModel(cfg.model).to(torch.float16)
    
    ckpt_path = Path("checkpoints/nova_qwen/step0.pt")
    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint not found at {ckpt_path}")
        sys.exit(1)
    
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model"])
    model.eval()
    return tok, model


def generate(model, tok, prompt, max_tokens=256):
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": prompt}
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, return_tensors="pt")
    
    with torch.no_grad():
        for _ in range(max_tokens):
            logits = model(ids)[0, -1, :]
            nxt = torch.argmax(logits).unsqueeze(0).unsqueeze(0)
            ids = torch.cat([ids, nxt], dim=1)
            if nxt.item() == tok.eos_token_id:
                break
    
    output = tok.decode(ids[0], skip_special_tokens=True)
    # Extract only the assistant's response
    if "assistant" in output:
        output = output.split("assistant")[-1].strip()
    return output


def main():
    print("=" * 60)
    print("  Nova - Qwen Coder 1.5B")
    print("  Type 'quit' to exit, 'clear' to reset")
    print("=" * 60)
    print()
    
    tok, model = load_model()
    print("\nModel loaded! Ready to chat.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                print("Goodbye!")
                break
            if user_input.lower() == "clear":
                print("\n" * 50)
                continue
            
            print("\nNova: ", end="", flush=True)
            response = generate(model, tok, user_input)
            print(response)
            print()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
