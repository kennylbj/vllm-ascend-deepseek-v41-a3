#!/usr/bin/env python3
"""Unit tests for scripts/tools/oci_extract.py.

Run:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import os
import pathlib
import sys
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import oci_extract  # noqa: E402


class OciExtractTest(unittest.TestCase):
    def _layer(self, path: pathlib.Path, entries: list[tuple[str, str | None, str]]) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, data, kind in entries:
                info = tarfile.TarInfo(name)
                if kind == "sym":
                    info.type = tarfile.SYMTYPE
                    info.linkname = data or ""
                    tf.addfile(info)
                elif kind == "whiteout":
                    tf.addfile(info)
                else:
                    payload = (data or "").encode()
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
        path.write_bytes(buf.getvalue())

    def test_whiteout_symlink_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp, "root")
            root.mkdir()
            (root / "old").write_text("old", encoding="utf-8")
            (root / "keep").write_text("keep", encoding="utf-8")
            layer = pathlib.Path(tmp, "layer.tar.gz")
            self._layer(layer, [
                (".wh.old", None, "whiteout"),
                ("new", "new", "file"),
                ("link-rel", "new", "sym"),
                ("link-abs", "/usr/local/target", "sym"),
                ("../escape", "bad", "file"),
            ])
            files, whiteouts = oci_extract.extract_layer(str(layer), str(root))
            self.assertFalse((root / "old").exists())
            self.assertEqual((root / "new").read_text(encoding="utf-8"), "new")
            self.assertEqual((root / "keep").read_text(encoding="utf-8"), "keep")
            self.assertEqual(os.readlink(root / "link-rel"), "new")
            self.assertEqual(os.readlink(root / "link-abs"), "/usr/local/target")
            self.assertFalse((pathlib.Path(tmp) / "escape").exists())
            self.assertGreaterEqual(files, 3)
            self.assertEqual(whiteouts, 1)


if __name__ == "__main__":
    unittest.main()
