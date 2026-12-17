"""Production acceptance probes. Never print credentials, prompts or completions."""

import json
import time
import urllib.request


class Inference:
    def __init__(self, config):
        self.model = config["DSV41_SERVED_NAME"]
        self.port = int(config["DSV41_PORT"])
        base = int(config["DSV41_DP_BASE_PORT"])
        self.ranks = list(range(base, base + int(config["DSV41_DP"])))
        self.headers = {"Content-Type": "application/json"}
        if config.get("DSV41_API_KEY"):
            self.headers["Authorization"] = "Bearer " + config["DSV41_API_KEY"]
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open(self, port, path, data=None, timeout=5):
        url = "http://127.0.0.1:{}{}".format(port, path)
        req = urllib.request.Request(url, data, self.headers)
        return self.http.open(req, timeout=timeout)

    def healthy(self):
        for port in self.ranks + [self.port]:
            try:
                with self.open(port, "/health") as res:
                    if res.status != 200:
                        return False
            except OSError:
                return False
        return True

    def chat(self, port, prompt, **params):
        payload = dict(model=self.model, messages=[dict(role="user", content=prompt)],
                       temperature=0, max_tokens=1024, **params)
        start = time.monotonic()
        with self.open(port, "/v1/chat/completions", json.dumps(payload).encode(), 600) as res:
            if not params.get("stream"):
                return json.load(res)
            text, first = "", None
            for line in res:
                if time.monotonic() - start > 600:
                    raise TimeoutError("stream")
                if line.strip() == b"data: [DONE]" and text.strip():
                    return first
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    for choice in event.get("choices", []):
                        part = choice.get("delta", {}).get("content")
                        if part:
                            if first is None:
                                first = time.monotonic() - start
                            text += part
            raise ValueError("stream missing content or [DONE]")

    @staticmethod
    def answer(response):
        choice = response["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        if not text or choice["finish_reason"] != "stop":
            raise ValueError("missing or truncated final answer")
        return text

    def check(self):
        if not self.healthy():
            raise RuntimeError("rank or router unhealthy")
        start = time.monotonic()
        for i, port in enumerate(self.ranks):
            answer = self.answer(self.chat(port, "Reply only with the number 12345."))
            if "12345" not in answer:
                raise ValueError("unexpected rank answer")
            if i == 0:
                print("first_response_s=%.2f" % (time.monotonic() - start), flush=True)
        first = self.chat(self.port, "Reply with the word ready.", stream=True)
        print("router_stream_first_content_s=%.2f" % first, flush=True)
        tool = dict(name="lookup", description="Look up the specified id.",
                    parameters=dict(type="object", required=["id"],
                                    properties={"id": {"type": "integer"}}))
        res = self.chat(self.port, "Call lookup for id 12345.", tools=[dict(type="function", function=tool)],
                        tool_choice={"type": "function", "function": {"name": "lookup"}})
        call = res["choices"][0]["message"]["tool_calls"][0]["function"]
        if call["name"] != "lookup" or json.loads(call["arguments"])["id"] != 12345:
            raise ValueError("unexpected tool call")
        # Reuse one direct endpoint so a routing decision cannot mask cache failures.
        prompt = "The verification code is 785103.\n" + "This is unrelated background text.\n" * 2048
        prompt += "Return only the verification code from the beginning."
        for _ in range(2):
            result = self.chat(self.ranks[0], prompt)
            if "785103" not in self.answer(result):
                raise ValueError("long context retrieval failed")
        cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
        if not cached:
            raise ValueError("prefix was not reused")
        print("business=pass cached_tokens=%d" % cached, flush=True)
