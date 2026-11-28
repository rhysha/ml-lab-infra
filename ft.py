import os, time, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B"
BATCH = int(os.environ.get("BATCH", 8))
SEQ = int(os.environ.get("SEQ", 512))
STEPS = int(os.environ.get("STEPS", 60))

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
model.train()

ds = load_dataset("yahma/alpaca-cleaned", split="train[:2000]")
texts = [f"### Instruction:\n{e['instruction']}\n{e['input']}\n### Response:\n{e['output']}" for e in ds]
enc = tok(texts, truncation=True, max_length=SEQ, padding="max_length", return_tensors="pt")
ids, mask = enc["input_ids"], enc["attention_mask"]
labels = ids.clone()
labels[mask == 0] = -100

opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
times = []
for step in range(STEPS):
    i = (step * BATCH) % (len(ids) - BATCH)
    x = ids[i:i+BATCH].cuda(); m = mask[i:i+BATCH].cuda(); y = labels[i:i+BATCH].cuda()
    torch.cuda.synchronize(); t = time.time()
    loss = model(input_ids=x, attention_mask=m, labels=y).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = time.time() - t
    if step >= 5: times.append(dt)
    if step % 10 == 0: print(f"step {step} loss {loss.item():.3f} time {dt:.3f}s", flush=True)

avg = sum(times) / len(times)
print(f"BATCH={BATCH} SEQ={SEQ}")
print(f"avg step time: {avg:.3f} s")
print(f"tokens/sec: {BATCH*SEQ/avg:.0f}")
print(f"peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
