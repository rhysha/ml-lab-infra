import os, time, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B"
BATCH = int(os.environ.get("BATCH", 4))
ACCUM = int(os.environ.get("ACCUM", 2))
SEQ = int(os.environ.get("SEQ", 256))
STEPS = int(os.environ.get("STEPS", 300))
LR = float(os.environ.get("LR", 1e-5))
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", 50))
CRASH_AT = int(os.environ.get("CRASH_AT", 0))
CKPT_DIR = "checkpoints"
WARMUP = 10

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda()

ds = load_dataset("yahma/alpaca-cleaned", split="train[:2000]")

def fmt(e):
    return f"### Instruction:\n{e['instruction']}\n{e['input']}\n### Response:\n{e['output']}"

def build(rows):
    enc = tok([fmt(e) for e in rows], truncation=True, max_length=SEQ,
              padding="max_length", return_tensors="pt")
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    return enc["input_ids"], enc["attention_mask"], labels

tr_ids, tr_mask, tr_lab = build(ds.select(range(1900)))
ev_ids, ev_mask, ev_lab = build(ds.select(range(1900, 2000)))

def eval_loss():
    model.eval(); total = 0.0; n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(ev_ids), 10):
            out = model(input_ids=ev_ids[i:i+10].cuda(),
                        attention_mask=ev_mask[i:i+10].cuda(),
                        labels=ev_lab[i:i+10].cuda())
            total += out.loss.item(); n += 1
    model.train()
    return total / n

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)

def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    return LR * max(0.1, 1 - (s - WARMUP) / max(1, STEPS - WARMUP))

def latest_ckpt():
    if not os.path.isdir(CKPT_DIR):
        return None
    files = [f for f in os.listdir(CKPT_DIR) if f.startswith("step_")]
    if not files:
        return None
    files.sort(key=lambda f: int(f[5:-3]))
    return f"{CKPT_DIR}/{files[-1]}"

def save_ckpt(done):
    os.makedirs(CKPT_DIR, exist_ok=True)
    state = {
        "step": done,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "order": order,
        "pos": pos,
        "rng": torch.get_rng_state(),
        "eval": eval_loss(),
    }
    tmp = f"{CKPT_DIR}/tmp.pt"
    torch.save(state, tmp)
    os.replace(tmp, f"{CKPT_DIR}/step_{done}.pt")
    files = sorted([f for f in os.listdir(CKPT_DIR) if f.startswith("step_")],
                   key=lambda f: int(f[5:-3]))
    for f in files[:-2]:
        os.remove(f"{CKPT_DIR}/{f}")
    print(f"saved checkpoint at step {done} (eval loss {state['eval']:.4f})", flush=True)

n = len(tr_ids)
order = torch.randperm(n); pos = 0
start = 0

ck = latest_ckpt()
if ck:
    s = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(s["model"])
    opt.load_state_dict(s["opt"])
    order, pos, start = s["order"], s["pos"], s["step"]
    torch.set_rng_state(s["rng"])
    print(f"RESUMED from {ck} at step {start}", flush=True)
    print(f"eval loss when saved: {s['eval']:.4f}  eval loss now: {eval_loss():.4f}", flush=True)
    del s
else:
    print("no checkpoint found, starting from step 0", flush=True)

recent = []; t0 = time.time(); model.train()
for step in range(start, STEPS):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    step_loss = 0.0
    for _ in range(ACCUM):
        if pos + BATCH > n:
            order = torch.randperm(n); pos = 0
        idx = order[pos:pos+BATCH]; pos += BATCH
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=tr_ids[idx].cuda(),
                         attention_mask=tr_mask[idx].cuda(),
                         labels=tr_lab[idx].cuda()).loss
        (loss / ACCUM).backward()
        step_loss += loss.item() / ACCUM
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    recent.append(step_loss)
    done = step + 1
    if done % 20 == 0:
        print(f"step {done}/{STEPS} avg loss (last 20): {sum(recent)/len(recent):.3f}", flush=True)
        recent = []
    if done % CKPT_EVERY == 0 and done < STEPS:
        save_ckpt(done)
    if CRASH_AT and start == 0 and done == CRASH_AT:
        print(f"SIMULATED CRASH at step {done}", flush=True)
        os._exit(1)

torch.cuda.synchronize()
print(f"run time: {time.time()-t0:.0f} s, peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("FINAL EVAL LOSS:", round(eval_loss(), 3))