"""Run installed V4.1 builder classes, including cross-class draft calls, without an NPU."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch


class BuilderBase:
    def __init__(self, spec, layers, config, device):
        self.kv_cache_spec = spec
        self.vllm_config = config


def load_builders(root):
    # Keep whole classes, the real constructors, MRO and deferred op closures.
    # Only the external vLLM base and accelerator dependencies need stand-ins.
    env = dict(contextmanager=contextmanager, AttentionMetadataBuilder={None: BuilderBase},
               AscendDSAV41Metadata=None, AscendMLAAttentionSpec=type("MLA", (), {}),
               AscendSlidingWindowMLASpec=type("SWA", (), {}), CircularBufferSpec=type("Ring", (), {}),
               DeviceOperator=NS(get_dsv41_packed_cache_ops=lambda: None),
               DecodeReplayPrefixViews=Mock, V41_METADATA_BUFFER_SIZE=32,
               DeviceMetadataStage=NS(ATTENTION=1, INDEXER=2, COMPRESSOR=3),
               DeviceMetadataTask=lambda stage, run, key: run, torch=MagicMock(),
               _request_counts=lambda *a: (0, 0, 1, 1))
    for name, names in (
        ("utils.py", {"get_config_value"}),
        ("attention/dsa_v41.py", {"AscendDSAV41" + role + "MetadataBuilder" for role in
                                  ("", "Attention", "Indexer", "SWA", "State", "FoldedIndex")}),
        ("attention/dsa_v41_flashmla_metadata.py", {"_FlashMLASWAMetadata", "FlashMLADraftMetadataBuilder"}),
    ):
        src = root / name
        tree = ast.parse(src.read_text())
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        assert {node.name for node in tree.body} == names
        exec(compile(tree, str(src), "exec"), env)
    return env


class MetadataTests(unittest.TestCase):
    root = Path("/vllm-workspace/vllm-ascend/vllm_ascend")

    @classmethod
    def setUpClass(cls):
        cls.env = load_builders(cls.root)

    def exercise(self, name, kind, expected):
        env = self.env
        ops = env["torch"].ops._C_ascend
        for topk in (2048, 512):
            text = dict(index_topk=topk, head_dim=512, num_attention_heads=64,
                        index_n_heads=32, index_head_dim=128, sliding_window=128)
            config = NS(model_config=NS(hf_text_config=text), scheduler_config=NS(),
                        parallel_config=NS(tensor_parallel_size=4))
            if kind == "swa":
                spec = env["AscendSlidingWindowMLASpec"]()
                spec.sliding_window = 128
            else:
                spec = env["AscendMLAAttentionSpec"]()
                spec.tokens_per_state = 1
                spec.scale_dim = int(kind == "index_k")
            builder = env[name](spec, [], config, NS(type="npu"))
            self.assertEqual(builder._cache_kind, kind)
            self.assertEqual(builder._v41_dims, {})
            req = NS(cache_kind=kind, num_reqs=1, num_input_tokens=1, num_actual_tokens=1,
                     compress_ratio=2, cache_seq_lens=None, cmp_residual=None, replay_seq_lens=None,
                     seq_lens=None, max_cache_seq_len=4, ori_sparse_indices=None, ori_topk_length=None,
                     ori_mask_mode=0, ori_win_left=127, ori_win_right=0)
            builder._new_req_metadata = Mock(return_value=req)
            builder._build_batch_metadata = Mock()
            builder._prepare_cache_lengths = Mock()
            builder._build_cache_slots = Mock()
            builder._prepare_rope = Mock()
            builder._prepare_query_inputs = Mock(return_value=4)
            common = NS(seq_lens=NS(shape=(1,)), slot_mapping=NS(shape=(1,)), query_start_loc=MagicMock())
            read = Mock(wraps=env["get_config_value"])
            with patch.dict(env, get_config_value=read):
                self.run_steps(builder, common, req, ops, kind, expected, topk)
            fields = [call.args[1] for call in read.call_args_list]
            self.assertCountEqual(fields, builder._v41_dims.keys())

    def run_steps(self, builder, common, req, ops, kind, expected, topk):
        for deferred in (False, True):
            ops.reset_mock()
            if deferred:
                builder.enable_device_metadata()
            result = builder.build(0, common, num_query_heads=8) if deferred else builder.build_for_drafting(common, 0)
            self.assertIs(result, req)
            tasks = builder.take_device_metadata_tasks()
            self.assertEqual(len(tasks), int(deferred))
            for task in tasks:
                task()
            smla = ops.npu_sparse_flash_mla_metadata
            qli = ops.npu_quant_lightning_indexer_v2_metadata
            self.assertEqual((smla.call_count, qli.call_count), (int(expected == "smla"), int(expected == "qli")))
            if expected == "smla":
                self.assertEqual(smla.call_args.args, (8 if deferred else 16, 1, 512))
                self.assertEqual(smla.call_args.kwargs["cmp_topk"], 0 if kind == "swa" else topk)
            else:
                self.assertEqual(qli.call_args.args, (32, 1, 128, topk, 2))
            self.assertEqual(builder._v41_dims["index_topk"], topk)

    def test_generic_warmup(self):
        for kind in ("swa", "long_kv", "index_k"):
            with self.subTest(kind=kind):
                self.exercise("AscendDSAV41MetadataBuilder", kind, "qli" if kind == "index_k" else "smla")

    def test_flashmla_draft(self):
        self.exercise("FlashMLADraftMetadataBuilder", "index_k", "qli")

    def test_specialized(self):
        for role, kind in (("Attention", "long_kv"), ("SWA", "swa"), ("Indexer", "index_k")):
            with self.subTest(role=role):
                self.exercise(f"AscendDSAV41{role}MetadataBuilder", kind, "qli" if kind == "index_k" else "smla")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        MetadataTests.root = Path(sys.argv.pop())
    unittest.main(verbosity=2)
