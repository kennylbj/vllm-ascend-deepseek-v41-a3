#!/usr/bin/env python3
"""Compare DP4 independent prefix families with a shared hot prefix.

Run on an idle deployment. Select --prefixes 2 --dp 2 for the historical profile.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import statistics
import time

import aiohttp
from stream_metrics import one_request, report, stable_snapshot

PARAGRAPH = (
    "Transformer架构的核心是自注意力机制。对于输入序列X，通过可学习的权重矩阵W_Q、W_K、W_V"
    "将其投影到Query、Key、Value三个表示空间。注意力权重通过Q和K的点积计算，除以√d_k缩放后"
    "经softmax归一化，再与V相乘。多头注意力将QKV投影到多个子空间独立计算后拼接。"
    "位置编码注入位置信息，RoPE对Q和K应用旋转矩阵编码相对位置，外推性好。"
    "每层包含注意力子层、残差连接、LayerNorm、前馈网络FFN。现代变体用RMSNorm替代LayerNorm，"
    "用SwiGLU替代ReLU。GPT系列只用Decoder，BERT只用Encoder。大语言模型都基于Transformer。"
)


async def run_level(base_url, model, prompts, max_tokens, concurrency, headers, repeats, dp):
    url = base_url.rstrip("/") + "/v1/completions"
    connector = aiohttp.TCPConnector(limit=concurrency + 4)
    aggregates, streams, ttfts = [], [], []
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        for _ in range(repeats):
            payloads = []
            for i in range(concurrency):
                payloads.append({
                    "model": model,
                    "prompt": prompts[i % len(prompts)],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                })
            before = await stable_snapshot(session, base_url, dp)
            started = time.perf_counter()
            results = await asyncio.gather(*[one_request(session, url, p) for p in payloads])
            wall = time.perf_counter() - started
            after = await stable_snapshot(session, base_url, dp, before, len(results))
            report(before, after)
            print("cached prompt tokens", sum(r["cached"] for r in results))
            ok = results
            total = sum(r["tokens"] for r in ok)
            aggregates.append(total / wall)
            streams.append(statistics.median(r["decode_tps"] for r in ok))
            ttfts.append(statistics.median(r["ttft"] for r in ok))
    return {"concurrency": concurrency, "aggregate": statistics.median(aggregates),
            "stream": statistics.median(streams), "ttft": statistics.median(ttfts)}


async def mixed(session, url, model, prompts, count=44):
    """On an isolated node, inject one cold prompt after all streams start."""
    decoding = asyncio.Event()
    active = 0

    def first():
        nonlocal active
        active += 1
        if active == count:
            decoding.set()

    def payload(prompt, length):
        return dict(model=model, prompt=prompt, max_tokens=length, ignore_eos=True, temperature=0,
                    stream=True, stream_options={"include_usage": True})

    async def inject():
        await asyncio.wait_for(decoding.wait(), 180)
        if any(task.done() for task in streams):
            raise RuntimeError("streams already finished before injection")
        cold = secrets.token_hex(32) + " " + PARAGRAPH * 360
        return await one_request(session, url, payload(cold, 32))

    streams = [asyncio.create_task(one_request(session, url, payload(prompts[i % len(prompts)], 1024), first))
               for i in range(count)]
    tasks = streams + [asyncio.create_task(inject())]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("DSV41_BASE_URL", "http://127.0.0.1:8021"))
    ap.add_argument("--model", default=os.environ.get("DSV41_SERVED_NAME", "dsv41"))
    ap.add_argument("--api-key", default=os.environ.get("DSV41_API_KEY", ""))
    ap.add_argument("--concurrency", default="2,4,8,16,32")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt-repeat", type=int, default=3,
                    help="≈2K tokens at 3; ≈8K at 11")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dp", type=int, default=int(os.environ.get("DSV41_DP", "4")))
    ap.add_argument("--prefixes", type=int, choices=(1, 2, 4), default=4)
    ap.add_argument("--lab-mixed", action="store_true", help="isolated lab only: 44 decodes + 1 long prefill")
    args = ap.parse_args()
    if args.lab_mixed and (not args.api_key or args.dp != 4 or args.prefixes != 4):
        ap.error("--lab-mixed requires auth, DP4 and 4 warm prefixes")
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    # Routing remains cost-based. Measure placement instead of assuming affinity.
    prompts = [("Archive {} independent workload. ".format(label) * 20) + PARAGRAPH * args.prompt_repeat
               for label in "ABCD"[:args.prefixes]]
    url = args.base_url.rstrip("/") + "/v1/completions"

    print(f"workload : prompt≈{args.prompt_repeat}×paragraph, max_tokens={args.max_tokens}, "
          f"{args.prefixes} prefix families, temperature=0, streaming")
    print("warm-up ...")
    async with aiohttp.ClientSession(headers=headers) as session:
        warm = [{"model": args.model, "prompt": p, "max_tokens": 8,
                 "temperature": 0, "stream": True,
                 "stream_options": {"include_usage": True}} for p in prompts]
        await asyncio.gather(*[one_request(session, url, p) for p in warm])
        if args.lab_mixed:
            before = await stable_snapshot(session, args.base_url, 4)
            results = await mixed(session, url, args.model, prompts)
            after = await stable_snapshot(session, args.base_url, 4, before, len(results))
            report(before, after)
            print("mixed median stream tok/s", statistics.median(r["decode_tps"] for r in results[:-1]),
                  "cold TTFT s", results[-1]["ttft"], "cold cached tokens", results[-1]["cached"])
            return
    await asyncio.sleep(2)

    rows = []
    for level in [int(x) for x in args.concurrency.split(",") if x.strip()]:
        row = await run_level(args.base_url, args.model, prompts, args.max_tokens,
                              level, headers, args.repeats, args.dp)
        rows.append(row)
        print(f"concurrency {level:>3}: aggregate {row['aggregate']:8.1f} tok/s | "
              f"stream {row['stream']:6.1f} tok/s | TTFT {row['ttft'] * 1000:7.1f} ms")
    print()
    print("| concurrency | aggregate tok/s | stream tok/s | TTFT (ms) |")
    print("|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['concurrency']} | {r['aggregate']:.1f} | {r['stream']:.1f} | {r['ttft']*1000:.0f} |")


if __name__ == "__main__":
    asyncio.run(main())
