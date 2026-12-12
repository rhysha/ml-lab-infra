# ml-lab-infra

My lab notebook for learning AI and GPU infrastructure from zero, on a rented AWS GPU.

Goal: get job-ready for AI infrastructure work (training, distributed training, serving, RL infrastructure). Every step is recorded, including mistakes.

Status: Phase 1 done, plus a save-crash-resume test. GPU quota approved for 4 small GPU machines. Phases 2 to 5 not started.

## Summary

- I fine-tuned a small model (Qwen2.5-0.5B) on one GPU and measured speed, memory, and quality.
- Biggest finding: most of my compute was padding (empty filler tokens), not real text.
- Second finding: a second pass over a small dataset made the model memorize, not learn.
- Third finding: I can crash a training run on purpose and resume it from a checkpoint with the same final result. But saving a checkpoint every 50 steps made the run about twice as slow.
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
| Quota | 16 vCPUs for On-Demand G instances (enough for four g6.xlarge at once) |

## Files

| File | What it does |
|---|---|
| `ft.py` | Speed and memory test. Pure bf16 weights, 60 steps, does not save the model. |
| `train1.py` | Real training run. fp32 weights with bf16 autocast, warm-up and decay, gradient clipping, gradient accumulation, hold-out test set, saves the model. |
| `train_ckpt.py` | Same as `train1.py`, plus checkpoints every 50 steps, a fake crash (`CRASH_AT`), and automatic resume. |

## How to run

```bash
source /opt/pytorch/bin/activate

# speed and memory test
BATCH=8 SEQ=512 python -W ignore ft.py

# real run (defaults: BATCH=4 ACCUM=2 SEQ=256 STEPS=300 LR=1e-5)
python -W ignore train1.py
STEPS=237 python -W ignore train1.py

# save, crash, resume test
df -h .                                   # a checkpoint is about 6 GB
rm -rf checkpoints
CRASH_AT=120 python -W ignore train_ckpt.py   # crashes on purpose at step 120
python -W ignore train_ckpt.py                # resumes from the newest checkpoint
```

`train1.py` saves the model to `out_1gpu` (about 2 GB). `train_ckpt.py` saves checkpoints to `checkpoints/` (about 6 GB each, it keeps the 2 newest). Do not commit either folder.

## Results

### GPU speed test

| Test | Result |
|---|---|
| bf16 matrix multiply, 8192 x 8192, with warm-up | 58.4 TFLOPS |
| Same test without warm-up (my mistake) | 14.5 TFLOPS, wrong |

### ft.py: batch size vs speed and memory (SEQ 512, 60 steps)

| Batch | Step time | Tokens/sec (includes padding) | Peak memory |
|---|---|---|---|
| 4 | TODO (add from my output) | TODO | TODO |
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

### train_ckpt.py: save, crash, and resume (same settings as train1.py)

| Run | Steps trained | Final test loss | Run time | Peak memory |
|---|---|---|---|---|
| Crash at step 120, resume from step 100 | 100 to 300 | 1.402 | 199 s (200 steps) | 12.56 GB |
| No crash, checkpoints every 50 steps | 300 | 1.402 | 292 s | 12.57 GB |
| `train1.py`, no checkpoints (earlier run) | 300 | 1.402 | 145 s | 12.55 GB |

- Test loss when the checkpoint was saved at step 100: 1.3939. Right after resume: 1.3939. The weights came back exactly.
- The average training loss for steps 101 to 120 was 1.418 in the crashed run and 1.418 in the resumed run. The optimizer memory and the data order were restored too.
- The loss lines of the resumed run match the no-crash run, and both end at 1.402.
- Test loss at saves: step 50 = 1.4056, step 100 = 1.3939, step 150 = 1.3860, step 200 = 1.3821 (lowest), step 250 = 1.3858. It rises after the second pass over the data starts (about step 238).
- Cost of saving: the no-crash run took 292 s versus 145 s without checkpoints. That is about 30 s lost per save (rough, the runs were not made at the same time). Likely cause is the slow disk write of a 6 GB file, not confirmed.

## What I learned

1. A small test beats a guess. My first speed test was wrong until I added warm-up.
2. Memory is a fixed part plus a part per example. Big vocabularies make the per-example part large.
3. Padding wastes compute. Smaller SEQ, grouping by length, or packing reduces it.
4. Always keep a test set the model never sees. Training loss alone hides memorizing.
5. More passes over a small dataset can hurt.
6. A good checkpoint saves the weights, the optimizer memory, the step number, and the data order. Saving only the weights is not enough to get the same result.
7. Checkpoints cost time and disk. Save often enough to limit lost work, but not so often that saving dominates the run.

## Mistakes and fixes

| Mistake | Fix |
|---|---|
| TFLOPS test had no warm-up and gave 14.5 | Added 10 warm-up runs and `torch.cuda.synchronize()`. Got 58.4. |
| Batch 16 ran out of memory | Used smaller batches. Gradient accumulation gives a bigger effective batch. |
| EC2 "insufficient capacity" when restarting a stopped machine | Waited and retried. Backup options: other instance type, other zone, other region. |
| First cost estimate was too low | Corrected after checking real AWS prices. |
| Checkpoints every 50 steps doubled the run time | Not fixed yet. Ideas (not tested): save every 200 to 500 steps, raise disk speed, save in a background thread. |

## Roadmap

| Phase | Topic | Status |
|---|---|---|
| 1 | Basics: PyTorch on 1 GPU | Done |
| 1 extra | Save, crash, resume on 1 GPU | Done |
| 2 | Multi-GPU training, checkpointing, crash recovery | Not done |
| 3 | Serving with vLLM on Kubernetes | Not done |
| 4 | RL infrastructure with Ray | Not done |
| 5 | Systems language and polish | Not done |

Next: set a budget alert, make an AMI (a saved copy of my set-up machine), then start Phase 2 with 2 small GPU machines in the same zone.

## Cost

Total cost so far: not confirmed. I will check AWS Cost Explorer and update this.

## Not tested

- Multi-GPU and multi-node training
- A crash while a checkpoint is being written
- Resuming after a real machine stop, or on another machine
- Faster or less frequent checkpoint saving
- Learning-rate and gradient-accumulation experiments
- LoRA
- Any serving, Kubernetes, or Ray work
- Several seeds for the results above

## Safety rules for this repo

Never commit: key files (`.pem`), access keys, tokens, account IDs, public IP addresses, model files (`*.pt`, `*.safetensors`), the `out_1gpu` folder, or the `checkpoints` folder.

Suggested `.gitignore`:

```
*.pem
*.pt
*.safetensors
out_1gpu/
checkpoints/
__pycache__/
```