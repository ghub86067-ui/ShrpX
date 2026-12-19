import os, json, time, threading
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
import torch, uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

torch.set_num_threads(os.cpu_count() or 4)
app = FastAPI()
MODEL = None; TOK = None; CFG = None
LOCK = threading.Lock(); STOP = threading.Event()
STATUS = {"state": "idle"}

def load():
    global MODEL, TOK, CFG
    with LOCK:
        if MODEL is not None: return
        STATUS["state"] = "loading"
        try:
            from transformers import AutoTokenizer
            from shrpx.config import NovaConfig
            from shrpx.model.model import NovaModel
            print("[ShrpX] Loading tokenizer...")
            TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", trust_remote_code=True)
            print("[ShrpX] Loading model...")
            cfg = NovaConfig.load("configs/qwen_coder.yaml")
            m = NovaModel(cfg.model).to(torch.float16)
            sd = torch.load("checkpoints/nova_qwen/step0.pt", map_location="cpu")
            m.load_state_dict(sd["model"]); m.eval()
            MODEL = m; CFG = cfg.model
            STATUS["state"] = "ready"
            print("[ShrpX] Model ready! (KV-cache ON)")
        except Exception as e:
            STATUS["state"] = "error"; STATUS["err"] = str(e); raise

class Msg(BaseModel):
    role: str
    content: str

class ChatReq(BaseModel):
    message: str
    history: List[Msg] = []
    temperature: float = 0.85
    top_k: int = 40
    max_tokens: int = 256
    rep_penalty: float = 1.15
    system: Optional[str] = None

@app.get("/")
def root(): return FileResponse("index.html")

@app.get("/api/status")
def status(): return STATUS

@app.post("/api/stop")
def stop(): STOP.set(); return {"ok": True}

@app.post("/api/chat")
def chat(req: ChatReq):
    def gen():
        try:
            if MODEL is None:
                yield json.dumps({"t":"status","v":"loading"})+"\n"
                load()
                yield json.dumps({"t":"status","v":"ready"})+"\n"
            STOP.clear()
            sysp = (req.system or "You are ShrpX, a helpful AI assistant built from scratch.").strip()
            msgs = [{"role":"system","content":sysp}]
            for h in req.history[-20:]:
                r = h.role if h.role in ("user","assistant") else "user"
                msgs.append({"role":r,"content":str(h.content)})
            msgs.append({"role":"user","content":str(req.message)})
            text = TOK.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = TOK.encode(text, return_tensors="pt")
            temp = max(0.05, min(2.0, float(req.temperature)))
            k = max(1, min(100, int(req.top_k)))
            mt = max(16, min(1024, int(req.max_tokens)))
            rp = max(1.0, min(2.0, float(req.rep_penalty)))

            mc = CFG; dt = torch.float16
            cache = [[torch.empty(1, mc.n_kv_heads, 0, mc.head_dim, dtype=dt),
                      torch.empty(1, mc.n_kv_heads, 0, mc.head_dim, dtype=dt)]
                     for _ in range(mc.n_layers)]

            seen = []; n = 0; t0 = time.time()
            with torch.no_grad():
                logits = MODEL(ids, cache=cache, start=0)[0, -1, :].float()
                pos = ids.shape[1]
                for _ in range(mt):
                    if STOP.is_set(): break
                    lg = logits / temp
                    for tid in set(seen):
                        lg[tid] = lg[tid]/rp if lg[tid] > 0 else lg[tid]*rp
                    tv, ti = torch.topk(lg, k)
                    p = torch.softmax(tv, dim=-1)
                    nxt = ti[torch.multinomial(p, 1)].item()
                    if len(seen) >= 3 and seen[-3:] == [nxt]*3: break
                    seen.append(nxt)
                    piece = TOK.decode([nxt], skip_special_tokens=True)
                    n += 1
                    if piece: yield json.dumps({"t":"tok","v":piece})+"\n"
                    if nxt == TOK.eos_token_id: break
                    logits = MODEL(torch.tensor([[nxt]]), cache=cache, start=pos)[0, -1, :].float()
                    pos += 1
            yield json.dumps({"t":"done","tokens":n,"elapsed":round(time.time()-t0,1)})+"\n"
        except Exception as e:
            yield json.dumps({"t":"err","v":str(e)})+"\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")

if __name__ == "__main__":
    print("[ShrpX] Server -> http://127.0.0.1:7860 (KV-cache ON)")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
