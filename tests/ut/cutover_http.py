"""Exercise cutover commands on isolated loopback ports inside make image-test."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj, code=200):
        body = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.reply({}, 401)
        if self.path == "/health":
            if self.server.server_port == 18020 and not supervisor_up:
                return self.reply("loading", 503)
            return self.reply("ok")
        if self.path in ("/router/ready", "/router/drained"):
            return self.reply("ok" if drain.exists() else "open")
        if self.path == "/router/stats":
            return self.reply(dict(replay_tokens=128 if replay else 0, ranks=[
                dict(full_groups=1, cached_prefix_digests=500, window_groups=int(not replay))]))
        assert self.path == "/metrics"
        rank = self.server.server_port - 18022
        names = ("prefix_cache_hits", "external_prefix_cache_hits", "ascend_store_load_get_keys")
        self.reply("".join('vllm:%s_total{engine="%d"} %d\n' % (m, rank, counts[rank]) for m in names))

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer offline-test":
            return self.reply({}, 401)
        if "prompt" in data:
            return self.reply({"tokens": list(range(1200))})
        values = re.findall(r"Record [ABC] = (\d+)", data["messages"][0]["content"])
        if self.path == "/tokenize":
            if not original:
                original.extend(values)
            tokens = [0] * 70000
            for i, value in zip((7000, 35000, 63000), values):
                tokens[i] = int(value)
            return self.reply({"tokens": tokens})
        if not data.get("stream"):
            return self.reply({"choices": [{"message": {"content": "1 2 3"}}]})
        cached = 0
        if values:
            if sum(counts) and "cache_salt" not in data:
                cached = 65536
                if values[2] != original[2]:
                    cached = 61440
                if values[1] != original[1]:
                    cached = 32768
                if tiny_hit:
                    cached = 128
            counts[self.server.server_port - 18022] += 1
        if len(data["messages"]) > 1:
            values.reverse()
        answer = " ".join(values) if values else "7319"
        usage = dict(prompt_tokens=70000 if values else 20, completion_tokens=8,
                     prompt_tokens_details=dict(cached_tokens=cached))
        self.reply('data: ' + json.dumps(dict(choices=[dict(delta=dict(content=answer))])) +
                   '\n\ndata: ' + json.dumps(dict(usage=usage)) + '\n\ndata: [DONE]\n\n')


def invoke(cmd, expected_error=None):
    proc = subprocess.run(cmd, env=env, timeout=120, capture_output=True, text=True)
    if expected_error is None:
        assert proc.returncode == 0, proc.stderr
    else:
        assert proc.returncode != 0 and expected_error in proc.stderr, proc.stderr


if __name__ == "__main__":
    assert Path.cwd() == Path("/check") and Path("/.dockerenv").exists()
    servers = [HTTPServer(("127.0.0.1", port), Endpoint) for port in range(18020, 18026)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        drain = base / "fixture.drain"
        run = "dsv41rc1-20261228_090000-111"
        for replay in (False, True):
            original, counts = [], [0, 0]
            tiny_hit = False
            env = dict(os.environ, DSV41_API_KEY="offline-test", DSV41_RUNTIME="docker",
                       DSV41_LB_MODE="external", DSV41_PORT="18021", DSV41_DP_BASE_PORT="18022",
                       DSV41_DP_SUPERVISOR_PORT="18020", DSV41_INSTANCE_ID="fixture",
                       DSV41_SERVED_NAME="fixture", DSV41_DP="4", DSV41_TP="4",
                       DSV41_RESULTS=tmp, DSV41_PID_DIR=tmp, DSV41_LOG_DIR=tmp,
                       DSV41_SWA_BOUNDED_REPLAY=str(int(replay)), DSV41_BASE_URL="http://127.0.0.1:18021")
            log = "Ascend MRV2 decoder bounded replay: layers 20-39\n" if replay else ""
            log += "".join(f"DSV41_DRAFT_LOAD pid={4*i+j} tp={j} params=125\nDSV41_DRAFT_FULL dp={i} tp={j} async=True hma=True swa={replay} k=5\n"
                           for i in range(4) for j in range(4))
            (base / ("serve_" + run + ".log")).write_text(log)
            for pool in ("0", "1"):
                env.update(DSV41_BOUNDED_MC2="0", DSV41_KV_OFFLOAD=pool, DSV41_ALLOW_REDUCED_PROFILE=str(1 - int(pool)))
                if pool == "1" and not replay:
                    env.update(DSV41_BOUNDED_MC2="1", DSV41_MAX_MODEL_LEN="425984")
                    log += "".join(f"DSV41_MC2 dp={i} tp={j} limit=192 fused=24,8 alltoall=24 kv_bytes=30 graph_bytes=1\n"
                                   for i in range(4) for j in range(4))
                    log += "".join(f"(EngineCore_DP{i} pid=1) NPU KV cache size: 5,944,000 tokens\n"
                                   for i in range(4))
                    (base / ("serve_" + run + ".log")).write_text(log)
                fingerprint = subprocess.check_output(["bash", "scripts/serve.sh", "fingerprint"],
                                                      text=True, env=env).strip()
                (base / "fixture.run").write_text(run + " " + fingerprint + "\n")
                env["DSV41_EXPECTED_CACHE_ID"] = fingerprint
                if pool == "0":
                    drain.touch()
                    supervisor_up = False
                    invoke(["make", "resume"], "Error")
                    assert drain.exists()
                    supervisor_up = True
                    invoke(["make", "resume"])
                    assert not drain.exists()
                else:
                    # Exercise HTTP acceptance without requiring the Docker socket.
                    invoke(["python3", "scripts/tools/acceptance.py"])
                    assert counts == [5, 5], counts
                    if not replay:
                        original.clear()
                        counts = [0, 0]
                        tiny_hit = True
                        invoke(["python3", "scripts/tools/acceptance.py"], "local reused 128 tokens")
            print("Loopback resume and cache acceptance passed, replay =", replay)
