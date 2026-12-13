import os, time, torch, torch.distributed as dist

dist.init_process_group("nccl")
rank = dist.get_rank()
world = dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

# each GPU starts with its own number, then all numbers are added
x = torch.tensor([float(rank + 1)], device="cuda")
dist.all_reduce(x, op=dist.ReduceOp.SUM)
print(f"rank {rank} of {world} on {os.uname().nodename}: sum = {x.item()}", flush=True)

# speed test: share a 256 MB tensor
n = 64 * 1024 * 1024
t = torch.ones(n, device="cuda")
for _ in range(3):
    dist.all_reduce(t)
torch.cuda.synchronize()
t0 = time.time()
iters = 10
for _ in range(iters):
    dist.all_reduce(t)
torch.cuda.synchronize()
dt = (time.time() - t0) / iters
if rank == 0:
    gb = n * 4 / 1e9
    print(f"all_reduce of {gb:.2f} GB: {dt*1000:.0f} ms per call, about {gb/dt:.2f} GB/s", flush=True)
dist.destroy_process_group()