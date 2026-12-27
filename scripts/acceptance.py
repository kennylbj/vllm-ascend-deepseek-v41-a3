"""Authenticated fixed requests during a drained production cutover."""
import json
import os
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


def request(base, headers, body):
    start = time.monotonic()
    with post(base + "/v1/chat/completions", body, headers) as resp:
        answer, usage, first = stream(resp)
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    print("{} prompt={} cached={} TTFT={:.3f}s".format(
        base, usage["prompt_tokens"], cached, first - start))
    require(answer.strip() == "7319", "incorrect fixed answer")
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


def main():
    env = os.environ
    key = env["DSV41_API_KEY"]
    require(key and not key.startswith("change-me"), "set production API key")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    base = env["DSV41_BASE_URL"].rstrip("/")
    body = dict(model=env["DSV41_SERVED_NAME"], max_tokens=32, temperature=0,
                stream=True, stream_options={"include_usage": True}, reasoning_effort="none",
                messages=[{"role": "user", "content": "只回复数字 7319"}])
    try:
        with post(base + "/v1/chat/completions", body, {"Content-Type": "application/json"}):
            raise RuntimeError("unauthenticated request accepted")
    except urllib.error.HTTPError as exc:
        require(exc.code in (401, 403), "unexpected unauthenticated status")
    request(base, headers, body)
    if env.get("DSV41_LB_MODE") != "external" or env.get("DSV41_KV_OFFLOAD") != "1":
        return
    ranks = ["http://127.0.0.1:{}".format(int(env["DSV41_DP_BASE_PORT"]) + i) for i in (0, 1)]
    rank = ranks[0]
    unit = "The current reference is a set of test records for the cache. "
    with post(rank + "/tokenize", {"model": body["model"], "prompt": unit * 100,
                                   "add_special_tokens": False}, headers) as resp:
        count = len(json.load(resp)["tokens"])
    require(count >= 100, "invalid tokenizer length")
    prefix = uuid.uuid4().hex + "\n" + unit * (7000000 // count)
    body["messages"][0]["content"] = prefix + "\nIgnore the filler. Reply only with 7319."
    render = {"messages": body["messages"], "model": body["model"], "reasoning_effort": "none"}
    with post(rank + "/tokenize", render, headers) as direct, post(base + "/tokenize", render, headers) as routed:
        require(json.load(direct)["tokens"] == json.load(routed)["tokens"], "prompt token mismatch")
    cold, length = request(ranks[0], headers, body)
    require(64000 <= length <= 90000 and cold == 0, "unexpected cold prefix")
    time.sleep(5)
    before = metrics(rank, headers)
    warm, _ = request(ranks[0], headers, body)
    require(warm > 0, "missing local hit")
    assert_increase(rank, headers, before, ("prefix_cache_hits",))
    before = metrics(ranks[1], headers)
    remote, _ = request(ranks[1], headers, body)
    require(remote > 0, "missing cross-rank hit")
    assert_increase(ranks[1], headers, before, ("external_prefix_cache_hits", "ascend_store_load_get_keys"))
    stats_headers = dict(headers)
    if env.get("DSV41_ROUTER_STATS_TOKEN"):
        stats_headers["Authorization"] = "Bearer " + env["DSV41_ROUTER_STATS_TOKEN"]
    stats = json.loads(read_url(base + "/router/stats", stats_headers))
    require(stats["ranks"][0]["window_groups"] > 0, "missing window group events")
    salted, _ = request(ranks[1], headers, dict(body, cache_salt=uuid.uuid4().hex))
    require(salted == 0, "salted control hit")
    for variant in (prefix + " changed tail", prefix[:len(prefix) // 2] + " branch"):
        edited = dict(body, messages=[{"role": "user", "content": variant + "\nReply only with 7319."}])
        cached, _ = request(rank, headers, edited)
        require(cached > 0, "missing partial-prefix reuse")
    followup = dict(body, messages=body["messages"] + [
        {"role": "assistant", "content": "7319"}, {"role": "user", "content": "Repeat just that number."}])
    cached, _ = request(rank, headers, followup)
    require(cached > 0, "missing multi-turn reuse")


if __name__ == "__main__":
    main()
