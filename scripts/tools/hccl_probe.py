"""Bounded, pre-admission 16-die A3 collective checks, invoked via torchrun."""
from datetime import timedelta
import os
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist


def check(group, ranks, rank, count, device):
    x = torch.full((count,), float(rank + 1), device=device)
    out = torch.empty(len(ranks) * count, device=device)
    dist.all_gather_into_tensor(out, x, group=group)
    for r, chunk in zip(ranks, out.chunk(len(ranks))):
        if not torch.all(chunk == r + 1).item():
            raise RuntimeError("all-gather mismatch rank {}".format(r))
    dist.all_reduce(x, group=group)
    if not torch.all(x == sum(r + 1 for r in ranks)).item():
        raise RuntimeError("all-reduce mismatch")


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = "npu:{}".format(rank)
    x = torch.ones((128, 128), device=device, dtype=torch.bfloat16)
    if not torch.all((x @ x) == 128).item():
        raise RuntimeError("matrix product mismatch")
    timeout = timedelta(seconds=120)
    dist.init_process_group("hccl", timeout=timeout)
    try:
        if dist.get_world_size() != 16:
            raise RuntimeError("Need 16 ranks")
        groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
        tp = [dist.new_group(g, timeout=timeout) for g in groups]
        for size in (128, 12 * 1024 * 1024):
            check(tp[rank // 4], groups[rank // 4], rank, size, device)
            check(dist.group.WORLD, list(range(16)), rank, size, device)
        print("rank {} passed".format(rank))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
