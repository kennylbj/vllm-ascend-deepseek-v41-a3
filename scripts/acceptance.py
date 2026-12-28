"""Authenticated fixed requests during a drained production cutover."""
import json
import os
from pathlib import Path
import re
import sys
import secrets
import time
import urllib.error
import urllib.request
import uuid

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def post(url, data, headers):
    req = urllib.request.Request(url, json.dumps(data).encode(), headers)
    return OPENER.open(req, timeout=600)


def stream(lines):
    answer = []
    first = None
    usage = {}
    for line in lines:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            require(first is not None and usage.get("completion_tokens"), "empty stream or missing usage")
            return "".join(answer), usage, first
        event = json.loads(data)
        require("error" not in event, "error event")
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                first = first or time.monotonic()
                answer.append(content)
    raise RuntimeError("truncated stream")


def request(base, headers, body, expected):
    start = time.monotonic()
    with post(base + "/v1/chat/completions", body, headers) as resp:
        answer, usage, first = stream(resp)
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    print("{} prompt={} cached={} TTFT={:.3f}s".format(
        base, usage["prompt_tokens"], cached, first - start))
    require(answer.strip() == expected, "retrieval or exact output mismatch")
    return cached, usage["prompt_tokens"]


def read_url(url, headers):
    with OPENER.open(urllib.request.Request(url, headers=headers), timeout=10) as resp:
        return resp.read()


def metrics(base, headers):
    text = read_url(base + "/metrics", headers).decode()
    counts = {}
    for name in ("prefix_cache_hits", "external_prefix_cache_hits", "ascend_store_load_get_keys"):
        metric = "vllm:" + name + "_total"
        counts[name] = sum(float(line.rsplit(None, 1)[1]) for line in text.splitlines()
                           if line.startswith((metric + "{", metric + " ")))
    return counts


def assert_increase(base, headers, before, names):
    for _ in range(15):
        after = metrics(base, headers)
        if all(after[key] > before[key] for key in names):
            print(base, {key: after[key] - before[key] for key in names})
            return
        time.sleep(1)
    raise RuntimeError("missing counter deltas " + str(names))


FULL = re.compile(r"DSV41_DRAFT_FULL dp=(\d+) tp=(\d+) async=(\w+) hma=(\w+) swa=(\w+) k=(\d+)")


def validate_runtime(lines, dp, tp, k, replay):
    workers = set()
    decoder = False
    for line in lines:
        if "Ascend decoder bounded replay is disabled:" in line and replay:
            raise RuntimeError("bounded replay downgraded")
        if "Ascend MRV2 decoder bounded replay: layers" in line:
            decoder = True
        for match in FULL.finditer(line):
            rank, shard, scheduling, hma, swa, draft = match.groups()
            require((scheduling, hma, swa, draft) == ("True", "True", str(replay), str(k)),
                    "unexpected resolved scheduler, cache or DSpark config " + match.group())
            workers.add((int(rank), int(shard)))
    require(workers == {(i, j) for i in range(dp) for j in range(tp)},
            "missing or unexpected DSpark FULL worker evidence " + str(sorted(workers)))
    require(decoder == replay, "decoder replay mode mismatch or missing startup evidence")


def runtime_check(env, headers, ranks):
    pointer = Path(env["DSV41_PID_DIR"]) / (env["DSV41_INSTANCE_ID"] + ".run")
    record = pointer.read_text()
    run_id, fingerprint = record.split()
    require(re.fullmatch(r"dsv41rc1-\d{8}_\d{6}-\d+", run_id), "invalid run identifier")
    require(fingerprint == env["DSV41_EXPECTED_CACHE_ID"], "effective launch settings changed")
    log = Path(env["DSV41_RESULTS"]) / ("serve_" + run_id + ".log")
    # A successful prefill alone doesn't prove that draft decode used a graph.
    for rank in ranks:
        body = dict(model=env["DSV41_SERVED_NAME"], max_tokens=32, temperature=0,
                    reasoning_effort="none", messages=[{"role": "user",
                    "content": "List the integers 1 through 20 separated by spaces."}])
        with post(rank + "/v1/chat/completions", body, headers) as resp:
            require(json.load(resp)["choices"][0]["message"].get("content"), "empty decode probe")
    with log.open(errors="replace") as src:
        validate_runtime(src, int(env["DSV41_DP"]), int(env["DSV41_TP"]),
                         int(env.get("DSV41_SPEC_TOKENS", "5")), env["DSV41_SWA_BOUNDED_REPLAY"] == "1")
    require(pointer.read_text() == record, "engine restarted during checks")
    print("DSpark FULL dispatch, async scheduling, hybrid cache and SWA mode verified")


def retrieval_cases(filler, repeats):
    # Change only a record deep in the prefix. Never repeat its value in the question.
    prefix = "Archive " + uuid.uuid4().hex + "\n"
    values = [str(100000 + secrets.randbelow(900000)) for _ in range(3)]
    for index in (None, 2, 1):
        records = values.copy()
        if index is not None:
            records[index] = str(100000 + (int(records[index]) - 99999) % 900000)
        text = prefix
        for label, value, fraction in zip("ABC", records, (10, 40, 40)):
            text += filler * (repeats * fraction // 100) + "\nRecord " + label + " = " + value + "\n"
        text += filler * (repeats // 10)
        text += "\nReturn records A, B and C in order. Use one space between numbers. Only digits and spaces."
        yield text, " ".join(records)


def main():
    env = os.environ
    key = env["DSV41_API_KEY"]
    require(key and key != "change-me-to-a-long-random-string", "set production API key")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    base = env["DSV41_BASE_URL"].rstrip("/")
    external = env.get("DSV41_LB_MODE") == "external"
    ranks = ["http://127.0.0.1:{}".format(int(env["DSV41_DP_BASE_PORT"]) + i)
             for i in range(int(env["DSV41_DP"]))] if external else [base]
    if env["DSV41_RUNTIME"] == "docker":
        runtime_check(env, headers, ranks)
    if "--runtime-only" in sys.argv:
        require(env["DSV41_RUNTIME"] == "docker", "runtime-check requires Docker")
        return
    body = dict(model=env["DSV41_SERVED_NAME"], max_tokens=48, temperature=0,
                stream=True, stream_options={"include_usage": True}, reasoning_effort="none",
                messages=[{"role": "user", "content": "只回复数字 7319"}])
    try:
        with post(base + "/v1/chat/completions", body, {"Content-Type": "application/json"}):
            raise RuntimeError("unauthenticated request accepted")
    except urllib.error.HTTPError as exc:
        require(exc.code in (401, 403), "unexpected unauthenticated status")
    request(base, headers, body, "7319")
    if not external or env.get("DSV41_KV_OFFLOAD") != "1":
        return
    require(len(ranks) >= 2, "cross-rank verification requires two ranks")
    rank = ranks[0]
    unit = "The current reference is a set of test records for the cache. "
    with post(rank + "/tokenize", {"model": body["model"], "prompt": unit * 100,
                                   "add_special_tokens": False}, headers) as resp:
        count = len(json.load(resp)["tokens"])
    require(count >= 100, "invalid tokenizer length")
    cases = retrieval_cases(unit, 7000000 // count)
    text, expected = next(cases)
    body["messages"][0]["content"] = text
    render = {"messages": body["messages"], "model": body["model"], "reasoning_effort": "none"}
    with post(rank + "/tokenize", render, headers) as direct, post(base + "/tokenize", render, headers) as routed:
        require(json.load(direct)["tokens"] == json.load(routed)["tokens"], "prompt token mismatch")
    cold, length = request(ranks[0], headers, body, expected)
    require(64000 <= length <= 90000 and cold == 0, "unexpected cold prefix")
    time.sleep(5)
    before = metrics(rank, headers)
    warm, _ = request(ranks[0], headers, body, expected)
    require(warm > 0, "missing local hit")
    assert_increase(rank, headers, before, ("prefix_cache_hits",))
    before = metrics(ranks[1], headers)
    remote, _ = request(ranks[1], headers, body, expected)
    require(remote > 0, "missing cross-rank hit")
    assert_increase(ranks[1], headers, before, ("external_prefix_cache_hits", "ascend_store_load_get_keys"))
    stats_headers = dict(headers)
    if env.get("DSV41_ROUTER_STATS_TOKEN"):
        stats_headers["Authorization"] = "Bearer " + env["DSV41_ROUTER_STATS_TOKEN"]
    stats = json.loads(read_url(base + "/router/stats", stats_headers))
    replay = env["DSV41_SWA_BOUNDED_REPLAY"] == "1"
    require(stats["replay_tokens"] == (128 if replay else 0), "router replay mode mismatch")
    # External loads may not emit all locally computed block events.
    r = stats["ranks"][0]
    require(r["full_groups"] > 0 and r["cached_prefix_digests"] > 0, "missing prefix events")
    if not replay:
        require(r["window_groups"] > 0, "missing window group events")

    def cold_control(payload, answer):
        salted = dict(payload, cache_salt=uuid.uuid4().hex)
        hits, _ = request(ranks[1], headers, salted, answer)
        require(hits == 0, "salted control hit")

    cold_control(body, expected)
    for variant, answer in cases:
        edited = dict(body, messages=[{"role": "user", "content": variant}])
        cached, _ = request(rank, headers, edited, answer)
        require(cached > 0, "missing partial-prefix reuse")
        cold_control(edited, answer)
    followup = dict(body, messages=body["messages"] + [
        {"role": "assistant", "content": expected},
        {"role": "user", "content": "Return those three numbers again, in reverse order."}])
    reverse = " ".join(reversed(expected.split()))
    cached, _ = request(rank, headers, followup, reverse)
    require(cached > 0, "missing multi-turn reuse")
    cold_control(followup, reverse)


if __name__ == "__main__":
    main()
