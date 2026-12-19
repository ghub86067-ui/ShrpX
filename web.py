import gradio as gr
import torch
import os
from transformers import AutoTokenizer
from shrpx.config import NovaConfig
from shrpx.model.model import NovaModel

torch.set_num_threads(os.cpu_count())
torch.backends.mkldnn.enabled = True

model = None
tokenizer = None

def load_model():
    global model, tokenizer
    if model is not None:
        return
    print('[ShrpX] Loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-Coder-1.5B-Instruct', trust_remote_code=True)
    print('[ShrpX] Loading model (please wait)...')
    cfg = NovaConfig.load('configs/qwen_coder.yaml')
    model = NovaModel(cfg.model).to(torch.float16)
    state = torch.load('checkpoints/nova_qwen/step0.pt', map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval()
    print('[ShrpX] Model ready!')

def chat(message, history):
    load_model()
    messages = [{'role': 'system', 'content': 'You are ShrpX, a helpful AI assistant built from scratch.'}]
    if history:
        for h in history:
            if isinstance(h, dict):
                messages.append({'role': h.get('role', 'user'), 'content': str(h.get('content', ''))})
            elif isinstance(h, (list, tuple)):
                if len(h) >= 2:
                    messages.append({'role': 'user', 'content': str(h[0])})
                    messages.append({'role': 'assistant', 'content': str(h[1])})
                elif len(h) == 1:
                    messages.append({'role': 'user', 'content': str(h[0])})
    messages.append({'role': 'user', 'content': str(message)})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(text, return_tensors='pt')
    
    partial = ''
    generated_ids = []
    rep_penalty = 1.2
    temperature = 0.8
    top_k = 40
    
    with torch.no_grad():
        for _ in range(80):
            logits = model(ids)[0, -1, :] / temperature
            
            # Repetition penalty
            for tid in generated_ids:
                if logits[tid] > 0:
                    logits[tid] /= rep_penalty
                else:
                    logits[tid] *= rep_penalty
            
            # Top-k sampling
            top_k_logits, top_k_indices = torch.topk(logits, top_k)
            probs = torch.softmax(top_k_logits, dim=-1)
            idx = torch.multinomial(probs, 1)
            nxt = top_k_indices[idx].item()
            
            # Early stop on repetition
            if len(generated_ids) >= 3 and generated_ids[-3:] == [nxt, nxt, nxt]:
                break
            
            generated_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
            token_text = tokenizer.decode([nxt], skip_special_tokens=True)
            partial += token_text
            
            if nxt == tokenizer.eos_token_id:
                break
    
    return partial.strip()

demo = gr.ChatInterface(
    fn=chat,
    title='ShrpX',
    description='Nova Architecture • 1.54B Parameters • Built from Scratch',
    examples=['Hello!', 'اكتبلي قصة قصيرة', 'What is machine learning?']
)

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', server_port=7860, theme=gr.themes.Soft())
