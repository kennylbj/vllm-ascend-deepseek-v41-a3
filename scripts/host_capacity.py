"""Conservative allocation gate before starting LocalService and model workers."""
import argparse
from pathlib import Path


def available():
    mem = Path("/proc/meminfo").read_text().splitlines()
    free = next(int(line.split()[1]) * 1024 for line in mem if line.startswith("MemAvailable:"))
    for base, limit, used in (("/sys/fs/cgroup", "memory.max", "memory.current"),
                              ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
        path = Path(base) / limit
        if path.exists() and path.read_text().strip() != "max":
            free = min(free, int(path.read_text()) - int((Path(base) / used).read_text()))
    return free


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pool_gib", type=int)
    parser.add_argument("reserve_gib", type=int)
    args = parser.parse_args()
    # Two INT8 tables, eight FP32 scales per row, shared across DP ranks.
    tables = (384006168 + 384016682) * (256 + 8 * 4)
    needed = tables + ((args.pool_gib + args.reserve_gib) << 30)
    free = available()
    print("Available {:.1f} GiB, required {:.1f} GiB".format(free / 2**30, needed / 2**30))
    if args.reserve_gib <= 0 or free < needed:
        raise SystemExit("Insufficient host/cgroup memory or invalid reserve")
