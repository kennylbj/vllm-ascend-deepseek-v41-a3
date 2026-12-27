#!/usr/bin/env python3
"""8K-prompt speculative-decoding benchmark with acceptance-rate accounting.

Reports per-step latency, single-stream throughput, aggregate throughput and
TTFT for 8K-prompt → 512/1024-token generations at several concurrency levels.

Single-stream throughput formula used by the reference run:
    tokens_per_step = 1 + acceptance_rate * num_speculative_tokens
    step_ms         = decode_time_ms / num_forward_passes
    stream_tok/s    = (1000 / step_ms) * tokens_per_step
    aggregate       = completed tokens / wall time

Acceptance uses per-series deltas over each measured concurrency level.

Usage:
    python3 scripts/bench_8k.py
    python3 scripts/bench_8k.py --base-url http://127.0.0.1:8021 --max-tokens 512
Requires: pip install aiohttp
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import time
import urllib.request

import aiohttp
from stream_metrics import counters, interval, one_request

PARAGRAPH = (
    "Transformer架构的核心是自注意力机制。对于输入序列X，通过可学习的权重矩阵W_Q、W_K、W_V"
    "将其投影到Query、Key、Value三个表示空间。注意力权重通过Q和K的点积计算，除以√d_k缩放后"
    "经softmax归一化，再与V相乘：Attention(Q,K,V)=softmax(Q·K^T/√d_k)·V。多头注意力将QKV"
    "投影到h个子空间独立计算注意力后拼接，每个头可关注语法依赖、语义关系、长距离依赖。"
    "位置编码注入位置信息，原始论文用正弦余弦函数，后续有可学习位置编码、相对位置编码T5、"
    "旋转位置编码RoPE。RoPE对Q和K应用旋转矩阵编码相对位置，外推性好。"
    "每层包含多头注意力子层、残差连接、LayerNorm、前馈网络FFN。FFN通常是两层线性变换夹ReLU"
    "或GELU。现代变体用RMSNorm替代LayerNorm，用SwiGLU替代ReLU。残差连接解决梯度消失。"
    "GPT系列只用Decoder，BERT只用Encoder。深度学习革命始于AlexNet，随后VGG ResNet Inception"
    "改进。注意力机制最早在Bahdanau 2014用于机器翻译，Transformer 2017完全基于注意力。"
    "大语言模型GPT BERT T5 LLaMA都基于Transformer。训练用大规模文本语料自监督学习。"
    "Scaling law表明性能随参数量数据量计算量幂律提升。涌现能力在足够规模后出现。"
    "指令微调RLHF对齐人类偏好。"
)


def snapshot(base_url, headers):
    request = urllib.request.Request(base_url.rstrip("/") + "/metrics", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        return counters(response.read().decode())


async def run_level(base_url: str, model: str, prompt: str, max_tokens: int, concurrency: int,
                    headers: dict[str, str], spec_tokens: int) -> None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    url = base_url.rstrip("/") + "/v1/completions"
    connector = aiohttp.TCPConnector(limit=concurrency + 4)
    before = snapshot(base_url, headers)
    started = time.perf_counter()
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        ok = await asyncio.gather(*[one_request(session, url, payload) for _ in range(concurrency)])
    elapsed = time.perf_counter() - started
    # Engines publish speculative counters periodically.
    for attempt in range(15):
        try:
            rate, tokens_per_step = interval(before, snapshot(base_url, headers), spec_tokens)
            break
        except ValueError as exc:
            if attempt == 14 or "empty" not in str(exc):
                raise
            await asyncio.sleep(1)
    print(f"  acceptance={rate:.1%} tokens/step={tokens_per_step:.2f} cached={sum(r['cached'] for r in ok)}")
    decode = statistics.median(r["decode"] for r in ok)
    tokens = statistics.median(r["tokens"] for r in ok)
    ttft = statistics.median(r["ttft"] for r in ok)
    forward_passes = (tokens - 1) / tokens_per_step if tokens > 1 and tokens_per_step > 0 else 1
    step_ms = decode * 1000 / forward_passes if forward_passes > 0 else 0
    single = (1000 / step_ms) * tokens_per_step if step_ms > 0 else 0
    aggregate = sum(r["tokens"] for r in ok) / elapsed
    print(f"  concurrency {concurrency:>3}: step {step_ms:7.1f} ms | "
          f"stream {single:7.1f} tok/s | aggregate {aggregate:8.1f} tok/s | "
          f"TTFT {ttft * 1000:6.0f} ms")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("DSV41_BASE_URL", "http://127.0.0.1:8021"))
    parser.add_argument("--model", default=os.environ.get("DSV41_SERVED_NAME", "dsv41"))
    parser.add_argument("--api-key", default=(os.environ.get("DSV41_API_KEY") or os.environ.get("DSV41_W8A8_API_KEY")
                        or os.environ.get("API_KEY", "")))
    parser.add_argument("--concurrency", default="1,4,8,16")
    parser.add_argument("--prompt-repeat", type=int, default=11, help="≈8K tokens at repeat=11")
    parser.add_argument("--spec-tokens", type=int, default=5, help="DSpark K")
    args = parser.parse_args()

    prompt = PARAGRAPH * args.prompt_repeat
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]

    print(f"endpoint : {args.base_url}")
    print(f"model    : {args.model}")
    print("workload : prompt≈8K tokens, streaming, temperature=0, DSpark K=%d" % args.spec_tokens)

    print("\n=== warm-up (populate speculative-decoding metrics) ===")
    async with aiohttp.ClientSession(headers=headers) as session:
        await one_request(session, args.base_url.rstrip("/") + "/v1/completions", {
            "model": args.model, "prompt": prompt, "max_tokens": 64,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
        })
    for max_tokens in (512, 1024):
        print(f"\n=== 8K prompt → {max_tokens} output ===")
        for level in levels:
            await run_level(args.base_url, args.model, prompt, max_tokens, level, headers, args.spec_tokens)
            await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(main())
