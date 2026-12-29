"""Read a single DP4 startup/run log and optional five-minute gateway CSV."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import re
from statistics import mean
import zipfile

from analyze_serve_log import parse_log, _secs, _TS

EVENT = re.compile(r"EngineCore_DP(\d+).*?" + _TS +
                   r".*?Total tokens (\d+), kvpool hit tokens: (\d+), need to load: (\d+)")
WORKER = re.compile(r"Worker_DP(\d+)_TP(\d+).*?pid=(\d+)")
STAGES = {
    "engram_registration_s": re.compile(r"Shared Engram registration end .*?elapsed=([.\d]+)s"),
    "weights_s": re.compile(r"Loading weights took ([.\d]+) seconds"),
    "model_s": re.compile(r"Model loading took .*? and ([.\d]+) seconds"),
    "engine_init_s": re.compile(r"init engine .*? took ([.\d]+) s"),
    "compile_s": re.compile(r"init engine .*?compilation: ([.\d]+) s"),
    "draft_s": re.compile(r"DSV41_DRAFT_LOAD .*?seconds=([.\d]+)"),
}


def lines(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if re.search(r"(?:^|/)serve_[^/]+\.log$", n)]
            if len(names) != 1:
                raise ValueError("supply exactly one serve log")
            with archive.open(names[0]) as raw:
                yield from io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    else:
        with path.open(errors="replace") as src:
            yield from src


def seconds(stamp):
    return _secs(stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second)


def report(path, start, end):
    stages = defaultdict(lambda: defaultdict(list))
    processes, events, cache = {}, Counter(), Counter()
    lo, hi = seconds(start), seconds(end)

    def scan():
        for line in lines(path):
            if "kvpool hit tokens" in line:
                match = EVENT.search(line)
                if match and lo <= _secs(*match.groups()[1:6]) < hi and int(match[7]) - int(match[8]) >= 50000:
                    events[match[1]] += 1
            if "saved AOT compiled function to" in line:
                cache["saved"] += 1
            elif "Directly load AOT compilation from path" in line:
                cache["loaded"] += 1
            worker = WORKER.search(line)
            if worker:
                processes[worker[3]] = "dp{}tp{}".format(worker[1], worker[2])
            for key, pattern in STAGES.items():
                value = pattern.search(line)
                if not value:
                    continue
                engine = re.search(r"EngineCore_DP(\d+)", line)
                pid = re.search(r"pid=(\d+)", line)
                name = "dp" + engine[1] if engine else processes.get(pid[1], pid[1]) if pid else "unknown"
                stages[name][key].append(float(value[1]))
            yield line

    samples, _ = parse_log(scan())
    shared = set.intersection(*(set(samples[i]) for i in range(4)))
    totals = [sum(samples[i][k].gen for i in range(4)) for k in shared if lo <= k * 10 < hi]
    if not totals:
        raise ValueError("no complete DP4 windows")
    return dict(engine=dict(windows=len(totals), generation_tps=round(mean(totals), 2),
                            below_400=sum(x < 400 for x in totals), long_residual_by_dp=events,
                            long_residual=sum(events.values())), startup=stages, aot=cache)


def gateway(path, start, end):
    with path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if start <= datetime.fromisoformat(r["时间"]) < end]
    if not rows:
        raise ValueError("empty gateway interval")
    def avg(key):
        return round(mean(float(r[key]) for r in rows), 5)
    return dict(windows=len(rows), generation_tps=avg("总吞吐 (tok/s)"), request_tps=avg("单请求平均 (tok/s)"),
                cache_hit=avg("缓存命中占比"), mean_input=avg("平均输入 (tokens)"),
                calls=sum(int(r["完成调用"]) for r in rows), rounds=sum(int(r["完成轮次"]) for r in rows),
                running=avg("上游运行"), waiting=avg("上游排队"), mean_ttft_p90_ms=avg("TTFT p90 (ms)"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--since", required=True, type=datetime.fromisoformat)
    ap.add_argument("--until", required=True, type=datetime.fromisoformat)
    args = ap.parse_args()
    if args.since >= args.until or args.since.year != args.until.year:
        ap.error("use increasing bounds in the same calendar year")
    out = report(args.log, args.since, args.until)
    if args.csv:
        out["gateway"] = gateway(args.csv, args.since, args.until)
    print(json.dumps(out, indent=2, sort_keys=True))
