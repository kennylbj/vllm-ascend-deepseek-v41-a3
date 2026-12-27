"""Measure completed streams and speculative counter deltas for one workload."""
import json
import time


def counters(text):
    out = {}
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode_num_"):
            continue
        sample, value = line.rsplit(None, 1)
        name = sample.split("{")[0]
        if name in ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total",
                    "vllm:spec_decode_num_drafts_total"):
            out[sample] = float(value)
    return out


def interval(before, after, k):
    if not before or before.keys() != after.keys():
        raise ValueError("missing or changed DSpark time series")
    totals = {}
    for sample, value in after.items():
        delta = value - before[sample]
        if delta < 0:
            raise ValueError("DSpark counters reset")
        name = sample.split("{")[0]
        totals[name] = totals.get(name, 0) + delta
    accepted = totals["vllm:spec_decode_num_accepted_tokens_total"]
    drafted = totals["vllm:spec_decode_num_draft_tokens_total"]
    steps = totals.get("vllm:spec_decode_num_drafts_total", drafted / k)
    if not (0 <= accepted <= drafted and drafted > 0 and steps > 0):
        raise ValueError("invalid or empty DSpark counter interval")
    return accepted / drafted, 1 + accepted / steps


async def one_request(session, url, payload):
    import aiohttp
    start = time.perf_counter()
    first = last = None
    usage = {}
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=900)) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            chunk = json.loads(line[5:])
            if "error" in chunk:
                raise RuntimeError("generation failed during stream")
            usage = chunk.get("usage") or usage
            if any(choice.get("text") for choice in chunk.get("choices", [])):
                last = time.perf_counter()
                first = first or last
        else:
            raise RuntimeError("missing SSE terminator")
    tokens = usage.get("completion_tokens", 0)
    if not first or not tokens:
        raise RuntimeError("stream has no generated text or usage")
    return dict(ttft=first - start, tokens=tokens, decode=last - first,
                decode_tps=(tokens - 1) / (last - first) if last > first else 0.0,
                total=last - start, cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
