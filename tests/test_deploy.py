"""Failure injection without Docker, systemd, an accelerator or real credentials."""
from pathlib import Path
import fcntl
import hashlib
import os
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
import compile_cache
import deploy


class DeployTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.old = Mock(root=self.base / "old", env={"MODEL": "/weights"})
        self.new = Mock(root=self.base / "new", env={"MODEL": "/weights"})
        self.plan = dict(owner="manual", previous_digest="old", candidate_digest="new", old_id="123",
                         pin_digest=hashlib.sha256(b"pin").hexdigest())
        self.old.identity.return_value = "123"
        self.old.pin = self.new.pin = self.base / "pin"
        self.old.pin.write_text("pin")
        self.stages = []
        self.events = []
        for name, svc in (("old", self.old), ("new", self.new)):
            svc.stop.side_effect = lambda owner, n=name: self.events.append("stop " + n)
            svc.launch.side_effect = lambda owner, n=name: self.events.append("launch " + n)

    def transition(self, rollback=False):
        with patch.object(deploy, "preflight", return_value=self.plan.copy()), patch.object(deploy, "run"), \
             patch.object(deploy, "snapshot", side_effect=lambda root: root.name):
            deploy.transition(self.old, self.new, self.plan, self.stages.append, rollback)

    def test_once_and_explicit_rollback(self):
        self.transition()
        self.assertEqual(self.stages[-1], "active")
        self.transition(True)
        self.assertEqual(self.events, ["stop old", "launch new", "stop new", "launch old"])
        self.assertEqual(self.stages[-1], "restored")

    def test_launch_failure_rolls_back_after_stop_only(self):
        self.new.launch.side_effect = RuntimeError("decode")
        with self.assertRaisesRegex(RuntimeError, "decode"):
            self.transition()
        self.new.launch.assert_called_once()
        self.assertEqual(self.events, ["stop old", "stop new", "launch old"])
        self.assertEqual(self.stages[-1], "restored")

    def test_candidate_rollback_uses_scoped_controller_after_unit_failure(self):
        candidate = object.__new__(deploy.Service)
        candidate.root = deploy.ROOT
        candidate.watchdog = Mock(return_value=None)
        candidate.check_processes = Mock()
        candidate.script = Mock()
        with patch.object(deploy, "systemd_active", return_value=False):
            candidate.stop("systemd")
        candidate.script.assert_called_once_with("watchdog", "stop", "--all")

    def test_legacy_stop_waits_for_inherited_watchdog_lock(self):
        old = object.__new__(deploy.Service)
        old.root = self.old.root
        old.env = {"WATCHDOG_PID_FILE": str(self.base / "watchdog.pid")}
        old.check_processes = Mock()
        old.watchdog = Mock(return_value=None)
        lock = self.base / "watchdog.pid.lock"
        # Legacy drain-stop uses a nonblocking lock even if a child of the
        # previous monitor is still finishing its sleep.
        def command(name, *args):
            if name == "watchdog":
                with lock.open("r") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.events.append((name,) + args)
        old.script = command
        with lock.open("w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            release = threading.Timer(0.2, fcntl.flock, (held, fcntl.LOCK_UN))
            release.start()
            try:
                old.stop("manual")
            finally:
                release.join()
        self.assertEqual(self.events, [("watchdog", "drain-stop"), ("container", "down")])

    def test_unknown_owner_or_shutdown_aborts(self):
        self.old.stop.side_effect = RuntimeError("drain")
        with self.assertRaisesRegex(RuntimeError, "drain"):
            self.transition()
        self.new.launch.assert_not_called()
        self.old.identity.return_value = "changed"
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.transition(True)
        self.new.stop.assert_not_called()
        self.old.identity.return_value = "123"
        self.new.stop.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.transition(True)
        self.old.launch.assert_not_called()

    def test_unit_override_does_not_clobber_foreign_config(self):
        path = self.base / "dropin" / "90.conf"
        with patch.object(deploy, "DROPIN", path), patch.object(deploy, "run"):
            deploy.switch_unit(True)
            self.assertIn("ExecStart=\n", path.read_text())
            deploy.switch_unit(False)
            self.assertFalse(path.exists())
            path.write_text("not ours")
            for target in (True, False):
                with self.assertRaises(RuntimeError):
                    deploy.switch_unit(target)
            self.assertEqual(path.read_text(), "not ours")

    def test_config_clone_and_preflight(self):
        for service in (self.old, self.new):
            shutil.copytree(ROOT / "scripts", service.root / "scripts")
            (service.root / "config").mkdir()
        conf = self.old.root / "config/dsv41.env"
        deploy.atomic(conf, """DSV41_RUNTIME=docker
DSV41_LB_MODE=external
DSV41_MODEL=/data/weights
DSV41_API_KEY='fake private key'
DSV41_PID_DIR=/run/dsv41
DSV41_MAX_MODEL_LEN=360448
DSV41_KV_POOL_GIB=192
DSV41_ROUTER_MAX_SKEW=6
DSV41_HOST_RESERVE_GIB=128
DSV41_BOUNDED_MC2=0
DSV41_GPU_MEM_UTIL=0.92
DSV41_STATE_DIR=/data/a3-v035rc1
""")
        env = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_")}
        with patch.dict(os.environ, env, clear=True), patch.object(deploy, "ROOT", self.new.root):
            override = conf.with_name("dsv41.local.env")
            deploy.atomic(override, "DSV41_CLEAN_ALL_VLLM=1\n")
            with self.assertRaisesRegex(RuntimeError, "CLEAN_ALL_VLLM"):
                deploy.Service(self.old.root)
            override.unlink()
            old = deploy.Service(self.old.root)
            deploy.initialize(old)
            new = deploy.Service(self.new.root)
            self.assertEqual(old.env["API_KEY"], new.env["API_KEY"])
            self.assertEqual(new.env["GPU_MEM_UTIL"], "0.88")
            self.assertEqual(new.env["HOST_RESERVE_GIB"], "64")
            self.assertEqual(deploy.config(old.root)["HOST_RESERVE_GIB"], "128")
            self.assertNotEqual(old.pointer, new.pointer)
            before = old.script("serve", "print-args", capture=True)
            after = new.script("serve", "print-args", capture=True)
            deploy.verify_upgrade_args(before, after)
            deploy.verify_upgrade_args(before.replace("360448", "425984"), after)
            self.assertIn("425984", after)
            self.assertEqual(new.env["KV_POOL_GIB"], "192")
            self.assertNotEqual(old.script("serve", "fingerprint", capture=True),
                                new.script("serve", "fingerprint", capture=True))
            deploy.verify_upgrade_args(before, after.replace("0.88", "0.89"))
            for drift in (before, after + "\n--gpu-memory-utilization\n0.89", after.replace("425984", "150000"),
                          after.replace('"enable_fused_mc2":1', '"enable_fused_mc2":true'),
                          after.replace('"enable_cpu_binding":true', '"enable_cpu_binding":1'),
                          after.replace('"enable_cpu_binding":true', '"enable_cpu_binding":true,"enable_cpu_binding":true'),
                          after.replace('"enable_shared_expert_dp":false', '"enable_shared_expert_dp":true'),
                          after + "\n--additional-config\n{}", after + "\n--extra"):
                with self.assertRaises(RuntimeError):
                    deploy.verify_upgrade_args(before, drift)
            system_run = deploy.run
            def run(*args, **kwargs):
                if args[0] == "docker":
                    return "linux/arm64 " + old.env["RELEASE_ID"] if args[1] == "image" else ""
                return system_run(*args, **kwargs)
            with patch.object(old, "check_processes"), patch.object(deploy, "run", side_effect=run), \
                 patch.object(old, "check_live", return_value="123"), \
                 patch.object(deploy, "systemd_active", return_value=False), patch.object(old, "watchdog", return_value=3):
                plan = deploy.preflight(old, new)
                self.assertNotIn("fake private key", str(plan))
                self.assertEqual(plan["owner"], "manual")
                new.env["STATE_DIR"] = old.env["STATE_DIR"]
                with self.assertRaisesRegex(RuntimeError, "shared"):
                    deploy.preflight(old, new)

    def test_corrupt_cache_namespace_never_reused(self):
        def select(ident="chip1"):
            return compile_cache.select(self.base, "release", ident)
        path, state = select()
        self.assertEqual(state, "cold")
        self.assertEqual(select(), (path, "existing"))
        self.assertNotEqual(select("chip2")[0], path)
        self.assertNotEqual(select(None)[0], select(None)[0])
        (path / ".namespace").write_text("incomplete")
        self.assertNotEqual(select()[0], path)
        (path / ".namespace").write_text(path.name)
        (path / "vllm").symlink_to(self.base)
        self.assertNotEqual(select()[0], path)

    def test_changed_pin_or_old_container_still_running(self):
        self.new.pin.write_text("not the prepared pin")
        with self.assertRaisesRegex(RuntimeError, "changed deployment"):
            self.transition()
        self.old.stop.assert_not_called()
        self.new.pin.write_text("pin")
        self.old.confirm_stopped.side_effect = RuntimeError("still running")
        for rollback in (False, True):
            with self.assertRaisesRegex(RuntimeError, "still running"):
                self.transition(rollback)
        self.new.launch.assert_not_called()
        self.new.stop.assert_not_called()
        self.old.launch.assert_not_called()

    def test_real_launch_sequence_with_failed_resume(self):
        env = dict(CONTAINER="fixture", PORT="8021", DP_SUPERVISOR_PORT="8020", DP_BASE_PORT="8022",
                   RESULTS=str(self.base), PID_DIR=str(self.base), INSTANCE_ID="fixture",
                   DRAIN_FILE=str(self.base / "drain"), SERVE_PID_FILE=str(self.base / "serve.pid"))
        with patch.object(deploy, "config", return_value=env):
            service = deploy.Service(ROOT)
        def command(name, *args, **kwargs):
            self.assertTrue(service.drain.exists())
            self.events.append((name,) + args)
            if name == "serve":
                Path(env["SERVE_PID_FILE"]).write_text("23456")
            if args == ("start",):
                raise RuntimeError("failed admission")
        with patch.object(service, "script", side_effect=command), patch.object(deploy, "healthy", return_value=True), \
             patch.object(deploy.Path, "exists", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "failed admission"):
                service.launch("manual")
        self.assertTrue(service.drain.exists())
        self.assertFalse(service.pointer.with_suffix(".resume").exists())
        self.assertEqual(self.events, [("watchdog", "start")])
