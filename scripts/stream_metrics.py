"""Measure completed streams and speculative counter deltas for one workload."""
import asyncio
import json
import math
import re
import time

ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
DRAFTED = "vllm:spec_decode_num_draft_tokens_total"
STEPS = "vllm:spec_decode_num_drafts_total"
FINISHED = "vllm:request_success_total"
REQUIRED = {ACCEPTED, DRAFTED, STEPS}


def counters(text):
    out = {}
    for line in text.splitlines():
        if not line.startswith(("vllm:spec_decode_num_", FINISHED)):
            continue
        sample, value = line.rsplit(None, 1)
        name = sample.split("{")[0]
        if name not in REQUIRED and name != FINISHED:
            continue
        if sample in out or not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError("duplicate or invalid metric " + sample)
        out[sample] = float(value)
    return out


def deltas(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("missing or changed DSpark time series")
    ranks = {}
    for sample, value in after.items():
        delta = value - before[sample]
        if delta < 0:
            raise ValueError("DSpark counters reset")
        label = re.search(r'(?:[{,])engine="(\d+)"', sample)
        if not label:
            raise ValueError("missing engine label")
        row = ranks.setdefault(int(label[1]), {})
        name = sample.split("{")[0]
        row[name] = row.get(name, 0) + delta
    for rank, row in ranks.items():
        if REQUIRED - row.keys():
            raise ValueError("missing speculative counter for rank {}".format(rank))
    return ranks


def ratios(row):
    accepted, drafted, steps = row[ACCEPTED], row[DRAFTED], row[STEPS]
    if not (0 <= accepted <= drafted and drafted > 0 and steps > 0):
        raise ValueError("invalid or empty DSpark counter interval")
    return accepted / drafted, 1 + accepted / steps


def interval(before, after):
    rows = deltas(before, after).values()
    return ratios({key: sum(r[key] for r in rows) for key in REQUIRED})


async def stable_snapshot(session, base, dp, before=None, completed=0):
    """Require all ranks, the expected request count and three equal scrapes."""
    import aiohttp
    previous = None
    stable = 0
    for attempt in range(20):
        if attempt:
            await asyncio.sleep(1)
        async with session.get(base.rstrip("/") + "/metrics",
                               timeout=aiohttp.ClientTimeout(total=15)) as response:
            response.raise_for_status()
            sample = counters(await response.text())
        rows = deltas(before if before is not None else sample, sample)
        if set(rows) != set(range(dp)) or any(FINISHED not in r for r in rows.values()):
            raise ValueError("missing rank or request counter, verify --dp and router health")
        count = sum(r[FINISHED] for r in rows.values())
        if count > completed:
            raise ValueError("unrelated requests in benchmark interval")
        stable = stable + 1 if sample == previous else 1
        previous = sample
        if count == completed and stable >= 3:
            return sample
    raise RuntimeError("incomplete or unstable per-rank metrics")


def report(before, after):
    for rank, row in sorted(deltas(before, after).items()):
        summary = "no drafts"
        if any(row[name] for name in REQUIRED):
            rate, tokens = ratios(row)
            summary = "acceptance={:.1%} tokens/step={:.2f}".format(rate, tokens)
        print("  rank {} requests={:.0f} {}".format(rank, row[FINISHED], summary))
    if any(r[DRAFTED] for r in deltas(before, after).values()):
        return interval(before, after)
    return None


async def one_request(session, url, payload, on_first=None):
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
                if first is None and on_first:
                    on_first()
                first = first or last
        else:
            raise RuntimeError("missing SSE terminator")
    tokens = usage.get("completion_tokens", 0)
    if not first or not tokens:
        raise RuntimeError("stream has no generated text or usage")
    return dict(ttft=first - start, tokens=tokens, decode=last - first,
                decode_tps=(tokens - 1) / (last - first) if last > first else 0.0,
                total=last - start, cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
