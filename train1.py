import os, time, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B"
BATCH = int(os.environ.get("BATCH", 4))
ACCUM = int(os.environ.get("ACCUM", 2))
SEQ = int(os.environ.get("SEQ", 256))
STEPS = int(os.environ.get("STEPS", 300))
LR = float(os.environ.get("LR", 1e-5))
WARMUP = 10
OUT = "out_1gpu"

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

PROMPT = "### Instruction:\nGive three tips for staying healthy.\n\n### Response:\n"

def sample():
    model.eval()
    x = tok(PROMPT, return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = model.generate(**x, max_new_tokens=60, do_sample=False,
                           pad_token_id=tok.pad_token_id)
    model.train()
    return tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True)

print("EVAL LOSS BEFORE:", round(eval_loss(), 3))
print("SAMPLE BEFORE:", sample())

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)

def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    return LR * max(0.1, 1 - (s - WARMUP) / max(1, STEPS - WARMUP))

n = len(tr_ids)
order = torch.randperm(n); pos = 0
recent = []; t0 = time.time(); model.train()
for step in range(STEPS):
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
    if (step + 1) % 20 == 0:
        print(f"step {step+1}/{STEPS} avg loss (last 20): {sum(recent)/len(recent):.3f}", flush=True)
        recent = []

torch.cuda.synchronize(); dt = time.time() - t0
print(f"train time: {dt:.0f} s, peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("EVAL LOSS AFTER:", round(eval_loss(), 3))
print("SAMPLE AFTER:", sample())
model.save_pretrained(OUT); tok.save_pretrained(OUT)
print("saved to", OUT)