# ml-lab-infra

My lab notebook for learning AI and GPU infrastructure from zero, on a rented AWS GPU.

Goal: get job-ready for AI infrastructure work (training, distributed training, serving, RL infrastructure). Every step is recorded, including mistakes.

Status: Phase 1 done. Phases 2 to 5 not started.

## Summary

- I fine-tuned a small model (Qwen2.5-0.5B) on one GPU and measured speed, memory, and quality.
- Biggest finding: most of my compute was padding (empty filler tokens), not real text.
- Second finding: a second pass over a small dataset made the model memorize, not learn.
- All numbers below come from my own runs. Anything I did not run is marked "not tested".

## Setup

| Item | Value |
|---|---|
| Cloud | AWS EC2, region us-east-1 |
| Machine | g6.xlarge (1 x NVIDIA L4, 24 GB, 4 vCPU, 16 GiB RAM) |
| Price | $0.8048 per hour (on-demand) |
| Image | Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu) |
| Software | PyTorch 2.14.1+cu130, Python 3.13, driver 595.112.07, CUDA 13.2 |
| Model | Qwen/Qwen2.5-0.5B |
| Data | yahma/alpaca-cleaned, first 2000 examples |

## Files

| File | What it does |
|---|---|
| `ft.py` | Speed and memory test. Pure bf16 weights, 60 steps, does not save the model. |
| `train1.py` | Real training run. fp32 weights with bf16 autocast, warm-up and decay, gradient clipping, gradient accumulation, hold-out test set, saves the model. |

## How to run

```bash
source /opt/pytorch/bin/activate

# speed and memory test
BATCH=8 SEQ=512 python -W ignore ft.py

# real run (defaults: BATCH=4 ACCUM=2 SEQ=256 STEPS=300 LR=1e-5)
python -W ignore train1.py
STEPS=237 python -W ignore train1.py
```

`train1.py` saves the model to `out_1gpu` (about 2 GB). Do not commit it.

## Results

### GPU speed test

| Test | Result |
|---|---|
| bf16 matrix multiply, 8192 x 8192, with warm-up | 58.4 TFLOPS |
| Same test without warm-up (my mistake) | 14.5 TFLOPS, wrong |

### ft.py: batch size vs speed and memory (SEQ 512, 60 steps)

| Batch | Step time | Tokens/sec (includes padding) | Peak memory |
|---|---|---|---|
| 4 | add from my output | add from my output | add from my output |
| 8 | 0.540 s | 7,589 | 16.55 GB |
| 10 | 0.679 s | 7,539 | 20.00 GB |
| 16 | out of memory | | |

Why batch 16 failed: the output layer makes one score for every word in a 152k vocabulary, for every token. That table alone wanted 4.64 GiB at once (16 x 512 x 152k x 4 bytes).

### Padding

- Average example length: 152.8 tokens. Longest: 1007.
- At SEQ 512, about 70% of each batch was padding.
- At SEQ 256, about 40% is still padding.
- So the tokens/sec numbers above look bigger than the useful speed.

### train1.py: real training (BATCH 4, ACCUM 2, SEQ 256, LR 1e-5)

| Steps | Test loss before | Test loss after | Time | Peak memory |
|---|---|---|---|---|
| 300 | 1.582 | 1.402 | 145 s | 12.55 GB |
| 237 (one pass) | 1.582 | 1.374 | 114 s | 12.55 GB |

- Test loss is measured on 100 examples the model never trained on. Lower is better.
- In the 300-step run, training loss fell to about 1.05 near the end, but test loss stayed higher. This is a sign of memorizing in the second pass.
- Sample answers before and after were almost the same. The gap is small.
- Caveats: two things changed between runs (step count and learning-rate schedule), only one random seed, small gap. Treat this as a hint, not proof.

## What I learned

1. A small test beats a guess. My first speed test was wrong until I added warm-up.
2. Memory is a fixed part plus a part per example. Big vocabularies make the per-example part large.
3. Padding wastes compute. Smaller SEQ, grouping by length, or packing reduces it.
4. Always keep a test set the model never sees. Training loss alone hides memorizing.
5. More passes over a small dataset can hurt.

## Mistakes and fixes

| Mistake | Fix |
|---|---|
| TFLOPS test had no warm-up and gave 14.5 | Added 10 warm-up runs and `torch.cuda.synchronize()`. Got 58.4. |
| Batch 16 ran out of memory | Used smaller batches. Gradient accumulation gives a bigger effective batch. |
| EC2 "insufficient capacity" when restarting a stopped machine | Waited and retried. Backup options: other instance type, other zone, other region. |
| First cost estimate was too low | Corrected after checking real AWS prices. |

## Roadmap

| Phase | Topic | Status |
|---|---|---|
| 1 | Basics: PyTorch on 1 GPU | Done |
| 2 | Multi-GPU training, checkpointing, crash recovery | Not done |
| 3 | Serving with vLLM on Kubernetes | Not done |
| 4 | RL infrastructure with Ray | Not done |
| 5 | Systems language and polish | Not done |

Next: request GPU quota, then start Phase 2.

## Cost

Total cost so far: not confirmed. I will check AWS Cost Explorer and update this.

## Not tested

- Multi-GPU and multi-node training
- Learning-rate and gradient-accumulation experiments
- LoRA
- Any serving, Kubernetes, or Ray work
- Several seeds for the results above

## Safety rules for this repo

Never commit: key files (`.pem`), access keys, tokens, account IDs, public IP addresses, model files (`*.pt`, `*.safetensors`), or the `out_1gpu` folder.

Suggested `.gitignore`:

```
*.pem
*.pt
*.safetensors
out_1gpu/
checkpoints/
__pycache__/
```