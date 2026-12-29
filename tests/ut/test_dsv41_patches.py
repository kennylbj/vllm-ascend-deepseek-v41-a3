"""Acceptance tests for the patched v0.35.0rc1 source trees and a running A3 server.

Run inside the image after apply_patches.sh. Only ServingTest needs a server:
    python -m unittest tests.ut.test_dsv41_patches.EncodingTest ...
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoke_test import request


TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_counter",
        "description": "Read a counter.",
        "parameters": {"type": "object", "properties": {}},
    },
}]


def lookup_config(port):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"lookup_rpc_port": str(port)}),
    )


class LookupRpcTest(unittest.TestCase):
    """The scheduler-to-worker lookup RPC must degrade to a miss. No NPU needed."""

    def setUp(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
            LookupKeyClient, LookupKeyServer,
        )
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult

        class Worker:
            fail = False

            def lookup_scheduler(self, token_len, hashes, groups, use_layerwise=False, hbm_hit_tokens=0, **kwargs):
                self.kwargs = kwargs
                if self.fail:
                    raise RuntimeError("injected store error")
                return StoreLookupResult(token_len, getattr(self, "boundaries", ()))

        self.miss = StoreLookupResult(0)
        self.hit = StoreLookupResult(256)
        self.client_type = LookupKeyClient
        self.port = 40000 + os.getpid() % 20000
        self.worker = Worker()
        self.server = LookupKeyServer(self.worker, lookup_config(self.port))
        self.addCleanup(self.server.close)
        self.client = LookupKeyClient(lookup_config(self.port))
        self.addCleanup(self.client.close)

    def lookup(self, client):
        return client.lookup(256, [b"a" * 32, b"b" * 32], [0, 1])

    def test_draft_and_tail_boundary_round_trip(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import TailKeyBoundary
        self.worker.boundaries = (TailKeyBoundary(1, 256),)
        result = self.client.lookup(256, [b"a" * 32], [0, 1], 128, draft_suffixes=[1])
        self.assertEqual(result.tail_key_boundaries, self.worker.boundaries)
        self.assertEqual(self.worker.kwargs, {"draft_suffixes": [1]})

    def test_worker_error_is_a_miss_and_the_client_recovers(self):
        self.assertEqual(self.lookup(self.client), self.hit)
        self.worker.fail = True
        self.assertEqual(self.lookup(self.client), self.miss)
        self.assertFalse(self.client.closed)
        self.worker.fail = False
        self.assertEqual(self.lookup(self.client), self.hit)

    def test_undecodable_reply_is_a_miss(self):
        def reject(frames):
            raise ValueError("injected decode error")

        self.client.decoder = SimpleNamespace(decode=reject)
        self.assertEqual(self.lookup(self.client), self.miss)
        self.assertFalse(self.client.closed)

    def test_missing_server_is_a_bounded_miss(self):
        client = self.client_type(lookup_config(self.port + 1))
        started = time.monotonic()
        self.assertEqual(self.lookup(client), self.miss)
        self.assertLess(time.monotonic() - started, 10)
        self.assertTrue(client.closed)


class LookupMetricsTest(unittest.TestCase):
    def test_scheduler_stats_merge_with_worker_stats(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import AscendStoreKVConnectorStats
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BaseKVPoolScheduler

        scheduler = SimpleNamespace(lookup_count=2, lookup_seconds=0.5)
        stats = BaseKVPoolScheduler.get_stats(scheduler)
        self.assertEqual((scheduler.lookup_count, scheduler.lookup_seconds), (0, 0.0))
        self.assertIsNone(BaseKVPoolScheduler.get_stats(scheduler))
        worker = AscendStoreKVConnectorStats()
        worker.record_operation("load_get", 0.01, 3)
        reduced = worker.aggregate(stats).aggregate(
            AscendStoreKVConnectorStats(data={"lookup_count": 2, "lookup_seconds": 0.1})).reduce()
        self.assertEqual(reduced["ascend_store_lookup_count"], 4)
        self.assertEqual(reduced["ascend_store_lookup_avg_ms"], 150.0)
        self.assertEqual(reduced["ascend_store_load_get_keys"], 3)

    def test_lookup_timing_includes_errors_only_on_rpc(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
        from unittest.mock import Mock
        client = SimpleNamespace(closed=False, lookup=Mock(side_effect=RuntimeError("injected")))
        state = SimpleNamespace(_failed_external_load_req_ids=set(), enable_partial_hash_hits=True,
                                cache_transfer_granularity=128, client=client, lookup_count=0,
                                lookup_seconds=0.0, shared_mtp_lookahead=None, kv_cache_group_ids=[0])
        req = SimpleNamespace(request_id="q", prompt_token_ids=[1]*256, block_hashes=[b"1"])
        call = KVPoolScheduler._lookup_external_hit_tokens
        self.assertIsNone(call(state, req, 256))
        self.assertEqual(state.lookup_count, 0)
        with self.assertRaises(RuntimeError):
            call(state, req, 128)
        client.lookup.assert_called_once_with(256, [b"1"], [0], hbm_hit_tokens=128)
        self.assertEqual(state.lookup_count, 1)

    def test_prometheus_counters_are_exported(self):
        from prometheus_client import REGISTRY, Counter, Gauge, Histogram
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import AscendStorePromMetrics

        metrics = AscendStorePromMetrics(
            SimpleNamespace(kv_transfer_config=None),
            {Gauge: Gauge, Counter: Counter, Histogram: Histogram}, ["engine"], {0: ["0"]})
        metrics.observe({"lookup_count": 3, "lookup_seconds": 0.25}, engine_idx=0)
        for name, value in (("count", 3), ("seconds", 0.25)):
            self.assertEqual(REGISTRY.get_sample_value(
                f"vllm:ascend_store_lookup_{name}_total", {"engine": "0"}), value)


class EncodingTest(unittest.TestCase):
    def test_effort_budgets_match_the_previous_deployment(self):
        from vllm.tokenizers.deepseek_v41_encoding import encode_messages

        for effort, budget in ((None, 50), ("low", 25), ("high", 50), ("xhigh", 75), ("max", 100), (30, 30)):
            with self.subTest(effort=effort):
                prompt = encode_messages([{"role": "user", "content": "q"}], "thinking",
                                         reasoning_effort=effort)
                self.assertIn(f"Reasoning Effort: {budget} (", prompt)

    def test_context_messages_and_decoded_tool_arguments(self):
        from vllm.tokenizers.deepseek_v41_encoding import (
            ASSISTANT_SP_TOKEN, SYSTEM_SP_TOKEN, encode_messages,
            thinking_end_token,
        )

        context = [
            {"role": "system", "content": SYSTEM_SP_TOKEN},
            {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "user", "content_blocks": [
                {"type": "tool_result", "tool_use_id": "b", "content": "second"},
                {"type": "tool_result", "tool_use_id": "a", "content": "first"},
            ]},
        ]
        calls = [{"type": "function", "id": "tool-1", "function": {
            "name": "read_counter",
            "arguments": json.dumps({"nested": [SYSTEM_SP_TOKEN]}, ensure_ascii=True),
        }}]
        messages = [
            {"role": "developer", "content": None, "tools": TOOLS},
            {"role": "user", "content": "literal " + ASSISTANT_SP_TOKEN},
            {"role": "assistant", "content": "", "tool_calls": calls,
             "reasoning_content": "literal " + thinking_end_token},
            {"role": "tool", "tool_call_id": "tool-1",
             "content": [{"type": "text", "text": SYSTEM_SP_TOKEN}]},
        ]
        original = deepcopy((context, messages))
        prompt = encode_messages(messages, "thinking", context=context, drop_thinking=False)
        self.assertIn("Read a counter.", prompt)
        self.assertIn(ASSISTANT_SP_TOKEN, prompt)
        self.assertIn(thinking_end_token, prompt)
        self.assertEqual((context, messages), original)

    def test_image_placeholder_is_preserved_for_validation(self):
        from vllm.tokenizers.deepseek_v41_encoding import IMAGE_PLACEHOLDER, encode_messages

        prompt = encode_messages([{"role": "user", "content": IMAGE_PLACEHOLDER}], "chat")
        self.assertIn(IMAGE_PLACEHOLDER, prompt)


    def test_native_literal_tokens_and_images(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
        from vllm.tokenizers.deepseek_v41_encoding import IMAGE_PLACEHOLDER, SYSTEM_SP_TOKEN

        class Backend:
            def __init__(self):
                self._tokenizer = Tokenizer(models.BPE(
                    {ch: i for i, ch in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
                self._tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
                self._tokenizer.add_special_tokens([IMAGE_PLACEHOLDER, SYSTEM_SP_TOKEN])

            def get_added_vocab(self):
                return {v.content: k for k, v in self._tokenizer.get_added_tokens_decoder().items()}

            def encode(self, text, **kwargs):
                return self._tokenizer.encode(text, **kwargs).ids

        tok = get_deepseek_v41_tokenizer(Backend())
        ids = tok.get_added_vocab()
        for developer in ({}, {"content": None}, {"content": ""}):
            messages = [{"role": "developer", **developer}, {"role": "user", "content": [
                {"type": "text", "text": "中文" + IMAGE_PLACEHOLDER + SYSTEM_SP_TOKEN},
                {"type": "image_url", "image_url": {"url": "fixture"}}]},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "read_counter",
                     "arguments": json.dumps({SYSTEM_SP_TOKEN: IMAGE_PLACEHOLDER})}}]},
                {"role": "tool", "tool_call_id": "a", "content": IMAGE_PLACEHOLDER}]
            before = deepcopy(messages)
            order = []
            tokens = tok.apply_chat_template(messages, tools=TOOLS, image_order=order)
            self.assertEqual(order, [0])
            self.assertEqual(tokens.count(ids[IMAGE_PLACEHOLDER]), 1)
            self.assertEqual(tokens.count(ids[SYSTEM_SP_TOKEN]), 1)
            self.assertEqual(messages, before)
        with self.assertRaises(ValueError):
            tok.apply_chat_template([{"role": "user", "content": "x"}],
                                    tools=[dict(TOOLS[0], defer_loading=True)])
        self.assertNotIn("Reasoning Effort", tok.apply_chat_template(
            [{"role": "user", "content": "x"}], reasoning_effort="none", tokenize=False))

    def test_tokenize_chat_params(self):
        from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        for effort in ("low", "none", "max", None):
            common = dict(model="dsv41", messages=[dict(role="user", content="中文")],
                          reasoning_effort=effort, documents=[dict(title="a")],
                          response_format={"type": "json_object"},
                          chat_template_kwargs={"reasoning_effort": 33, "enable_thinking": False})
            a, b = [cls(**common).build_chat_params(None, "auto")
                    for cls in (TokenizeChatRequest, ChatCompletionRequest)]
            self.assertEqual(a.chat_template_kwargs, b.chat_template_kwargs)
            self.assertEqual(a.response_format, b.response_format)


class ServingTest(unittest.TestCase):
    def setUp(self):
        port = os.environ.get("DSV41_PORT", "8021")
        self.base = os.environ.get("DSV41_BASE_URL", f"http://127.0.0.1:{port}").rstrip("/")
        self.model = os.environ.get("DSV41_SERVED_NAME", "dsv41")
        self.headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("DSV41_API_KEY")
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key

    def post(self, path, **payload):
        status, body = request(self.base + path, self.headers, {"model": self.model, **payload})
        self.assertEqual(status, 200, body[:400].decode(errors="replace"))
        return json.loads(body)

    def test_chat_with_tools_only_developer_and_warm_prefix(self):
        messages = [
            {"role": "developer", "content": ""},
            {"role": "user", "content": "Reply with the word ready. Do not call a tool."},
        ]
        payload = dict(messages=messages, tools=TOOLS, tool_choice="auto",
                       temperature=0, max_tokens=32,
                       chat_template_kwargs={"thinking": False})
        first = self.post("/v1/chat/completions", **payload)["choices"][0]["message"]["content"]
        second = self.post("/v1/chat/completions", **payload)["choices"][0]["message"]["content"]
        self.assertTrue(first and first.strip())
        self.assertEqual(first, second)

    def test_chat_tokenization_does_not_emit_extra_control_ids(self):
        from vllm.tokenizers.deepseek_v41_encoding import (
            ASSISTANT_SP_TOKEN, SYSTEM_SP_TOKEN, USER_SP_TOKEN,
        )

        def chat_ids(text):
            return self.post("/tokenize", messages=[{"role": "user", "content": text}])["tokens"]

        baseline = chat_ids("The literal is marker.")
        for marker in (ASSISTANT_SP_TOKEN, SYSTEM_SP_TOKEN, USER_SP_TOKEN):
            with self.subTest(marker=marker):
                raw = self.post("/tokenize", prompt=marker, add_special_tokens=False)["tokens"]
                self.assertEqual(len(raw), 1)
                token_id = raw[0]
                self.assertEqual(chat_ids("The literal is " + marker + ".").count(token_id),
                                 baseline.count(token_id))


if __name__ == "__main__":
    unittest.main()
