from datetime import datetime
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import perf_report


class ReportTest(unittest.TestCase):
    def test_zip_reads_only_one_log_and_complete_rank_windows(self):
        sample = ("INFO 12-29 15:05:{:02} [loggers.py:101] Engine {}: Avg prompt throughput: 0 tokens/s, "
                  "Avg generation throughput: {} tokens/s, Running: 5 reqs, Waiting: 0 reqs, GPU KV cache usage: 20%\n")
        text = "".join(sample.format(t, i, 98 + t) for t in (0, 10, 20, 30)
                       for i in range(4) if not (t == 20 and i == 2))
        text += ("(EngineCore_DP2 pid=1) INFO 12-29 15:05:04 [connector.py:1] Total tokens 50128, "
                 "kvpool hit tokens: 128, need to load: 0\nDirectly load AOT compilation from path xyz\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("cache/blob", b"unrelated")
                archive.writestr("logs/serve_a.log", text)
            result = perf_report.report(path, datetime(2026, 12, 29, 15, 5), datetime(2026, 12, 29, 15, 5, 30))
        self.assertEqual(result["engine"], dict(windows=2, generation_tps=412, below_400=1,
                                               long_residual=1, long_residual_by_dp={"2": 1}))
        self.assertEqual(result["aot"], {"loaded": 1})
