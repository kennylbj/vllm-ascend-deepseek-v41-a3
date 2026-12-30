"""Exercise patch installation on disposable source trees."""

import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_container import ROOT, clean_env, run


@unittest.skipUnless(shutil.which("git") and shutil.which("bash"), "needs Git and Bash")
class PatchInstallTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.project = self.base / "project"
        scripts = self.project / "scripts"
        scripts.mkdir(parents=True)
        for name in ("apply_patches.sh", "patch_install.py", "common.sh"):
            shutil.copy2(ROOT / "scripts" / name, scripts)
        shutil.copy2(ROOT / "Makefile", self.project)
        self.ascend = self.base / "vllm-workspace" / "vllm-ascend"
        self.vllm = self.base / "vllm-workspace" / "vllm"
        self.ascend_patches = scripts / "patches" / "vllm-ascend-v0.35.0rc1"
        self.vllm_patches = scripts / "patches" / "vllm-4cc0dd4"
        self.lookup = self.ascend / "vllm_ascend/lookup.py"
        self.lookup.parent.mkdir(parents=True)
        self.lookup.write_text("lookup = 0\n")
        self.slot = self.ascend / "slot.py"
        self.slot.write_text("slot = 0\n")
        self.vllm.mkdir()
        self.encoder = self.vllm / "encode.py"
        self.encoder.write_text("text = 'original'\n")
        self.make_patch(self.ascend_patches, "0001-lookup.patch", "vllm_ascend/lookup.py",
                        "lookup = 0\n", "lookup = 1\n")
        self.make_patch(self.ascend_patches, "0002-slot.patch", "slot.py",
                        "slot = 0\n", "slot = 1\n")
        self.make_patch(self.vllm_patches, "0001-encoder.patch", "encode.py",
                        "text = 'original'\n", "text = 'escaped'\n")
        for tree in (self.ascend, self.vllm):
            self.git(tree, "init", "-q")
            self.git(tree, "add", ".")
            self.git(tree, "commit", "-qm", "baseline")
        self.env = clean_env(DSV41_RUNTIME="native", DSV41_ROOTFS=str(self.base),
                             SRC="", PATCH_DIR="")

    def git(self, tree, *args):
        return subprocess.check_output(
            ["git", "-C", str(tree), "-c", "user.name=Fixture",
             "-c", "user.email=fixture@example.invalid", *args], text=True,
        ).strip()

    def make_patch(self, directory, name, path, old, new):
        directory.mkdir(parents=True, exist_ok=True)
        lines = difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                     fromfile="a/" + path, tofile="b/" + path)
        (directory / name).write_text("".join(lines))
        with (directory / "series.conf").open("a") as series:
            series.write(name + "\n")

    def patches(self, *args, **env):
        return run(["bash", str(self.project / "scripts/apply_patches.sh"), *args],
                   dict(self.env, **env))

    def record(self, tree):
        return tree / ".patches-applied.d/manifest.json"

    def assert_ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_failed(self, result, diagnostic):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(diagnostic, result.stderr)

    def test_clean_install_and_repeat(self):
        self.assert_ok(self.patches("check"))
        self.assertFalse(self.record(self.ascend).exists())
        self.assert_failed(self.patches("verify"), "缺少补丁校验记录")
        self.assert_ok(self.patches("apply"))
        self.assert_ok(run(["make", "verify"], self.env, cwd=self.project))
        marker = self.record(self.ascend)
        before = marker.stat().st_mtime_ns
        self.assert_ok(self.patches("apply"))
        self.assertEqual(marker.stat().st_mtime_ns, before)
        record = json.loads(marker.read_text())
        self.assertEqual(record["baseline"]["head"], self.git(self.ascend, "rev-parse", "HEAD"))
        self.assertEqual(sorted(record["files"]), ["slot.py", "vllm_ascend/lookup.py"])
        self.assertEqual(record["files"]["vllm_ascend/lookup.py"][0],
                         hashlib.sha256(self.lookup.read_bytes()).hexdigest())
        self.assertEqual(self.lookup.read_text(), "lookup = 1\n")
        self.assertEqual(self.encoder.read_text(), "text = 'escaped'\n")

    def test_resumes_matching_legacy_prefix(self):
        self.git(self.ascend, "apply", str(self.ascend_patches / "0001-lookup.patch"))
        old = self.record(self.ascend).with_name("0001-lookup.patch.done")
        old.parent.mkdir()
        old.write_text("old timestamp\n")
        result = self.patches("apply")
        self.assert_ok(result)
        self.assertIn("1/2", result.stdout)
        self.assert_ok(self.patches("verify"))

    def test_stale_legacy_marker_does_not_hide_old_patch(self):
        self.slot.write_text("slot = 99\n")
        old = self.record(self.ascend).with_name("0002-slot.patch.done")
        old.parent.mkdir()
        old.write_text("old timestamp\n")
        self.assert_failed(self.patches("apply"), "补丁前缀不匹配")
        self.assertEqual(self.slot.read_text(), "slot = 99\n")
        self.assertFalse(self.record(self.vllm).exists())

    def test_second_component_conflict_leaves_first_pristine(self):
        self.encoder.write_text("unrecognized local edit\n")
        self.assert_failed(self.patches("apply"), "vllm")
        self.assertEqual(self.slot.read_text(), "slot = 0\n")
        self.assertFalse(self.record(self.ascend).exists())

    def test_second_write_failure_rolls_back_both_trees(self):
        installer = self.project / "scripts/patch_install.py"
        installer.write_text(installer.read_text().replace(
            "        self.record = self.expected",
            '        if self.name == "vllm":\n            raise OSError("injected write failure")\n'
            "        self.record = self.expected"))
        self.assert_failed(self.patches("apply"), "injected write failure")
        for tree in (self.ascend, self.vllm):
            self.assertEqual(self.git(tree, "diff", "HEAD"), "")
            self.assertFalse(self.record(tree).exists())

    def test_restored_source_with_manifest_fails_strict_verify(self):
        self.assert_ok(self.patches("apply"))
        self.git(self.ascend, "checkout", "HEAD", "--", "slot.py")
        self.assert_failed(run(["make", "verify"], self.env, cwd=self.project), "源码与补丁记录不一致")
        self.assert_failed(self.patches("apply"), "源码与补丁记录不一致")
        self.assertEqual(self.slot.read_text(), "slot = 0\n")

    def test_same_filename_hotfix_cannot_reuse_installed_patch(self):
        self.assert_ok(self.patches("apply"))
        patch = self.ascend_patches / "0002-slot.patch"
        patch.write_text(patch.read_text().replace("+slot = 1", "+slot = 2"))
        for action in ("verify", "apply"):
            self.assert_failed(self.patches(action), "补丁序列已变更")
            self.assertEqual(self.slot.read_text(), "slot = 1\n")
        self.assert_ok(self.patches("revert", "--force"))
        self.assert_ok(self.patches("apply"))
        self.assert_ok(self.patches("verify"))
        self.assertEqual(self.slot.read_text(), "slot = 2\n")

    def test_series_reorder_and_removal_require_explicit_revert(self):
        self.assert_ok(self.patches("apply"))
        series = self.ascend_patches / "series.conf"
        series.write_text("0002-slot.patch\n0001-lookup.patch\n")
        self.assert_failed(self.patches("verify"), "补丁序列已变更")
        series.write_text("0001-lookup.patch\n")
        (self.ascend_patches / "0002-slot.patch").unlink()
        outside = self.ascend / "unrelated.txt"
        outside.write_text("keep\n")
        self.assert_failed(self.patches("apply"), "补丁序列已变更")
        self.assert_failed(self.patches("revert"), "--force")
        self.assert_ok(self.patches("revert", "--force"))
        self.assertEqual(self.slot.read_text(), "slot = 0\n")
        self.assertEqual(self.encoder.read_text(), "text = 'original'\n")
        self.assertEqual(outside.read_text(), "keep\n")
        self.assertFalse(self.record(self.ascend).exists())

    def test_new_head_rejects_verify_and_revert_before_changes(self):
        self.assert_ok(self.patches("apply"))
        self.git(self.vllm, "commit", "--allow-empty", "-qm", "different baseline")
        self.assert_failed(self.patches("verify"), "源码基线已变更")
        self.assert_failed(self.patches("revert", "--force"), "Git 基线")
        self.assertEqual(self.slot.read_text(), "slot = 1\n")

    @unittest.skipUnless(shutil.which("patch"), "needs patch for extracted trees")
    def test_extracted_tree_single_component_override(self):
        shutil.rmtree(self.vllm / ".git")
        overrides = {"SRC": str(self.vllm), "PATCH_DIR": str(self.vllm_patches)}
        self.assert_ok(self.patches("apply", **overrides))
        self.assert_ok(self.patches("verify", **overrides))
        self.assertEqual(self.slot.read_text(), "slot = 0\n")
        self.assert_failed(self.patches("revert", "--force", **overrides), "Git 基线")
        self.encoder.write_text("text = 'original'\n")
        self.assert_failed(self.patches("verify", **overrides), "源码与补丁记录不一致")


class ShippedSeriesTest(unittest.TestCase):
    def test_series_list_exactly_the_shipped_patches(self):
        directories = sorted(p for p in (ROOT / "scripts/patches").iterdir() if p.is_dir())
        self.assertEqual([p.name for p in directories], ["vllm-4cc0dd4", "vllm-ascend-v0.35.0rc1"])
        for directory in directories:
            names = [line.strip() for line in
                     (directory / "series.conf").read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.startswith("#")]
            self.assertEqual(names, sorted(p.name for p in directory.glob("*.patch")))


if __name__ == "__main__":
    unittest.main()
