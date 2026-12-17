#!/usr/bin/env python3
"""Fixed-output streaming benchmark for the A3 router or internal DP endpoint."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time

import aiohttp

COUNTERS = {
    "generation_tokens_total": "tokens",
    "spec_decode_num_accepted_tokens_total": "accepted",
    "spec_decode_num_draft_tokens_total": "drafted",
    "prefix_cache_queries_total": "queries",
    "prefix_cache_hits_total": "hits",
    "inter_token_latency_seconds_sum": "itl_sum",
    "inter_token_latency_seconds_count": "itl_count",
}
GAUGE = "kv_cache_usage_perc"


def metrics(text):
    ranks = {}
    for line in text.splitlines():
        match = re.match(r'^vllm:(\w+)\{(.*)\}\s+(\S+)', line)
        if not match:
            continue
        name, labels, value = match.groups()
        if name not in COUNTERS and name != GAUGE:
            continue
        rank = re.search(r'(?:^|,)\s*(?:engine|dsv41_rank)="(\d+)"', labels)
        if not rank or not math.isfinite(float(value)):
            continue
        row = ranks.setdefault(int(rank[1]), {})
        key = COUNTERS.get(name, "kv")
        if key in row:
            raise ValueError("duplicate rank metric")
        row[key] = float(value)
    return ranks


def differences(before, after, dp):
    rows = {}
    for rank in range(dp):
        a, b = before.get(rank, {}), after.get(rank, {})
        row = {"kv_before": a.get("kv"), "kv_after": b.get("kv")}
        for k in COUNTERS.values():
            row[k] = b[k] - a[k] if k in a and k in b and b[k] >= a[k] else None
        rows[rank] = row
    return rows


def ratio(a, b):
    return a / b if a is not None and b else None


def distribution(values):
    if not values:
        return [None, None]
    return [statistics.median(values), sorted(values)[math.ceil(len(values) * .95) - 1]]


async def snapshot(client, url):
    try:
        async with client.get(url + "/metrics", timeout=10) as resp:
            resp.raise_for_status()
            return metrics(await resp.text())
    except (aiohttp.ClientError, ValueError, asyncio.TimeoutError):
        return {}


def targets(sizes, capacity, output, reserve):
    limit = capacity - output - reserve
    if limit < 128:
        raise ValueError("context too small for output and reserve")
    return sorted(set(min(size, limit) for size in sizes))


TEXT = ("The observatory recorded cloud cover, wind speed and humidity every hour. "
        "Compare the measurements across stations and describe the changes in detail.\n")


def prompt(group, tail, layout):
    # Fixed-width, separated digits keep the tokenizer length stable. Change
    # the first block for cold traffic and only the last block for hot traffic.
    def digits(tag):
        digest = hashlib.sha256(tag.encode()).digest()
        return " ".join(str(x % 10) for x in digest[:12])
    paragraphs, padding = layout
    return digits(group) + "\n" + TEXT * paragraphs + " A" * padding + "\n" + digits(tail) + "\nContinue:"


async def calibrate(client, args, size):
    async def length(layout):
        body = dict(model=args.model, prompt=prompt("sample", "tail", layout),
                    add_special_tokens=False)
        async with client.post(args.url + "/tokenize", json=body) as resp:
            resp.raise_for_status()
            return (await resp.json())["count"]

    base = await length((0, 1))
    stride = await length((1, 1)) - base
    if stride <= 0:
        raise ValueError("invalid /tokenize length")
    paragraphs = max(0, (size - base - 16) // stride)
    padding = 1
    for _ in range(4):
        count = await length((paragraphs, padding))
        if count == size:
            return paragraphs, padding
        padding += size - count
    raise ValueError("cannot calibrate prompt with /tokenize")


async def request(client, args, text, size, output):
    body = dict(model=args.model, prompt=text, add_special_tokens=False,
                temperature=0, max_tokens=output, ignore_eos=True, stream=True,
                stream_options={"include_usage": True})
    start = time.perf_counter()
    first = last = finish = None
    usage = {}
    done = False
    try:
        async with client.post(args.url + "/v1/completions", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    return {"error": "server_error"}
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    if choice.get("token_ids") or choice.get("text"):
                        last = time.perf_counter()
                        first = first or last
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError) as exc:
        return {"error": type(exc).__name__}
    if not done or not finish or not usage or (not first and output > 1):
        return {"error": "incomplete_stream"}
    if usage.get("prompt_tokens") != size or usage.get("completion_tokens") != output:
        return {"error": "length_mismatch", "input": usage.get("prompt_tokens"),
                "output": usage.get("completion_tokens")}
    if output == 1:
        return {"warmup": True}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(ttft_ms=1000 * (first - start), cached=cached, finish=finish,
                tpot_ms=1000 * (last - first) / (output - 1) if last > first else None)


def summarize(samples, wall, ranks, output):
    good = [s for s in samples if "error" not in s]
    errors = Counter(s["error"] for s in samples if "error" in s)
    expected = len(good) * output
    complete = all(None not in row.values() for row in ranks.values())
    exact = complete and sum(row["tokens"] for row in ranks.values()) == expected

    def total(key):
        return sum(row[key] for row in ranks.values()) if exact else None

    itl = ratio(total("itl_sum"), total("itl_count"))
    cached = [s["cached"] for s in good if s["cached"] is not None]
    return dict(seconds=wall, ok=len(good), failed=len(samples) - len(good),
                truncated=errors["length_mismatch"], errors=dict(errors),
                metrics_complete=exact, ranks=ranks, tok_s=expected / wall,
                ttft_ms=distribution([s["ttft_ms"] for s in good]),
                tpot_ms=distribution([s["tpot_ms"] for s in good if s["tpot_ms"] is not None]),
                cached_mean=statistics.mean(cached) if cached and len(cached) == len(good) else None,
                itl_ms=1000 * itl if itl is not None else None,
                acceptance=ratio(total("accepted"), total("drafted")), requests=samples)


async def run_case(client, args, size, layout, mode, concurrency, trial):
    base = "{}-{}-{}-{}-{}".format(args.seed, size, mode, concurrency, trial)
    groups = {"cold": concurrency, "hot": 1, "four": 4}[mode]

    def text(i, warm=False):
        return prompt(base + "-" + str((i + (trial - 1) * concurrency) % groups), "warm" if warm else str(i), layout)
    if mode != "cold":
        warm = await asyncio.gather(*(request(client, args, text(i, True), size, 1)
                                      for i in range(groups)))
        if any("error" in s for s in warm):
            return {"warmup_failed": True, "failed": concurrency, "warmup": warm}
    inputs = [text(i) for i in range(concurrency)]
    before = await snapshot(client, args.url)
    start = time.perf_counter()
    samples = await asyncio.gather(*(request(client, args, p, size, args.output) for p in inputs))
    wall = time.perf_counter() - start
    expected = sum("error" not in s for s in samples) * args.output
    for attempt in range(5):
        if attempt:
            await asyncio.sleep(.5)
        after = await snapshot(client, args.url)
        ranks = differences(before, after, args.dp)
        if sum(row["tokens"] or 0 for row in ranks.values()) >= expected:
            break
    return summarize(samples, wall, ranks, args.output)


def fmt(x):
    return "—" if x is None else "{:.3f}".format(x)


def report(data):
    lines = ["# A3 压测", "", "`" + json.dumps(data["config"], ensure_ascii=False) + "`", "",
             "|输入|模式|并发|轮次|失败/长度异常|TTFT ms P50/P95|TPOT ms P50/P95|ITL ms|tok/s|接受率|命中 token 均值|指标完整|",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    details = ["", "## 各 rank 的计数器增量和 KV 占用", "",
               "|输入/模式/并发/轮次|rank|输出|前缀命中/查询|KV 起/止|接受/草稿|",
               "|---|---:|---:|---:|---:|---:|"]
    rates = {}
    for case in data["cases"]:
        key = [str(case[k]) for k in ("size", "mode", "concurrency", "trial")]
        if case.get("warmup_failed"):
            lines.append("|" + "|".join(key) + "|预热失败|—|—|—|—|—|—|否|")
            continue
        cols = key + ["{failed}/{truncated}".format(**case)]
        cols += ["/".join(map(fmt, case[k])) for k in ("ttft_ms", "tpot_ms")]
        cols += [fmt(case[k]) for k in ("itl_ms", "tok_s", "acceptance", "cached_mean")]
        lines.append("|" + "|".join(cols) + ("|是|" if case["metrics_complete"] else "|否|"))
        if not case["failed"] and case["metrics_complete"]:
            rates.setdefault("/".join(key[:-1]), []).append(case["tok_s"])
        for rank, row in case["ranks"].items():
            vals = ["/".join(key), str(rank), fmt(row["tokens"])]
            for a, b in (("hits", "queries"), ("kv_before", "kv_after"), ("accepted", "drafted")):
                vals.append(fmt(row[a]) + "/" + fmt(row[b]))
            details.append("|" + "|".join(vals) + "|")
    lines.extend(["", "## 有效轮次吞吐量", "", "|输入/模式/并发|轮数|均值 tok/s|标准差|",
                  "|---|---:|---:|---:|"])
    for key, values in rates.items():
        lines.append("|{}|{}|{}|{}|".format(key, len(values), fmt(statistics.mean(values)),
                                            fmt(statistics.stdev(values) if len(values) > 1 else None)))
    return "\n".join(lines + details) + "\n"


async def main(args):
    key = os.getenv("DSV41_API_KEY") or os.getenv("DSV41_W8A8_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=args.timeout),
                                     connector=aiohttp.TCPConnector(limit=0)) as client:
        async with client.get(args.url + "/v1/models") as resp:
            resp.raise_for_status()
            models = (await resp.json())["data"]
        capacity = next((m.get("max_model_len") for m in models if m["id"] == args.model), None)
        if not capacity:
            raise ValueError("missing model or max_model_len in /v1/models")
        sizes = targets(args.sizes, capacity, args.output, args.reserve)
        config = {k: v for k, v in vars(args).items() if k not in ("url", "out")}
        config.update(capacity=capacity, actual_sizes=sizes)
        data = {"config": config, "cases": []}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for size in sizes:
            layout = await calibrate(client, args, size)
            for mode in args.modes:
                for concurrency in args.concurrency:
                    for trial in range(1, args.trials + 1):
                        print(size, mode, concurrency, trial, flush=True)
                        case = await run_case(client, args, size, layout, mode, concurrency, trial)
                        case.update(size=size, mode=mode, concurrency=concurrency, trial=trial)
                        data["cases"].append(case)
                        args.out.with_suffix(".json").write_text(json.dumps(data, indent=2), encoding="utf8")
                        args.out.with_suffix(".md").write_text(report(data), encoding="utf8")
    return int(any(c["failed"] or not c.get("metrics_complete") for c in data["cases"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("DSV41_BASE_URL", "http://127.0.0.1:" + os.getenv("DSV41_PORT", "8021")))
    parser.add_argument("--model", default=os.getenv("DSV41_SERVED_NAME", "dsv41"))
    parser.add_argument("--dp", type=int, default=int(os.getenv("DSV41_DP", "4")))
    parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 8192, 32768, 131072])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--modes", nargs="+", choices=["cold", "hot", "four"], default=["cold", "hot", "four"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=int, default=256)
    parser.add_argument("--reserve", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--seed", default="a3-v41")
    parser.add_argument("--out", type=Path, required=True, help="output stem, e.g. logs/optimized")
    options = parser.parse_args()
    options.url = options.url.rstrip("/")
    if (min(options.sizes) < 128 or options.output < 2 or options.reserve < 0 or
            min(options.concurrency + [options.dp, options.trials, options.timeout]) < 1):
        parser.error("invalid lengths, concurrency, ranks or trials")
    raise SystemExit(asyncio.run(main(options)))
