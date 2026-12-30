"""Exercise Docker KV offload startup without an Ascend host."""

import json
import os
import pathlib
import shlex
import sys
import tempfile
import time
import unittest

from test_container import CONTAINER_SH, HAVE_BASH, ROOT, clean_env, run


@unittest.skipUnless(HAVE_BASH, "bash required")
class KVOffloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = pathlib.Path(tmp.name).resolve()
        self.bin = self.base / "bin"
        self.bin.mkdir()
        model = self.base / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        self.conf = self.base / "logs/kv/dsv41-test/v035-device_sdma-5100-6100-8100-256"
        self.calls = self.base / "docker.log"
        self.sidecar = self.base / "dsv41-test-mmc-meta"
        self.provider = self.base / "dsv41-test-mmc-provider"
        self.env = clean_env(
            DSV41_RUNTIME="docker", DSV41_CONTAINER="dsv41-test",
            DSV41_DOCKER_BIN=str(self.bin / "docker"), DSV41_MODEL=str(model),
            DSV41_RESULTS=str(self.base / "logs"), DSV41_PID_DIR=str(self.base / "run"),
            DSV41_STATE_DIR=str(self.base / "v035rc1"), DSV41_HOST_ROOT=str(self.base),
            DSV41_API_KEY="", MOCK_DIR=str(self.base),
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
        )
        for name in ("usr/local/Ascend/driver/version.info", "usr/local/Ascend/driver/lib64",
                     "etc/hccn.conf", "usr/local/bin/npu-smi"):
            (self.base / name).mkdir(parents=True)
        self.stub("docker", (ROOT / "tests/fake_docker.sh").read_text())
        self.stub("curl", '''#!/bin/bash
if [ "${MOCK_NOT_READY:-0}" = 1 ]; then exit 1; fi
n=0
if [ -f "$MOCK_DIR/dsv41-test-mmc-provider" ]; then n=${MOCK_CAPACITY:-274877906944}; fi
echo 'memcache_total_capacity_bytes{medium="dram"}' "$n"
''')
        self.stub("flock", "#!/bin/bash\nexit 0\n")
        self.stub("sleep", "#!/bin/bash\nexit 1\n")
        self.stub("ss", '#!/bin/bash\nif [[ "${MOCK_BUSY:-0}" == 1 ]]; then echo "LISTEN 0 32 127.0.0.1:5100 0.0.0.0:*"; fi\n')

    def stub(self, name, contents):
        path = self.bin / name
        path.write_text(contents)
        path.chmod(0o755)

    def container(self, command="up", **overrides):
        return run(["bash", CONTAINER_SH, command], dict(self.env, **overrides))

    def assert_ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_disabled_does_not_create_pool(self):
        for overrides in ({"DSV41_KV_OFFLOAD": "0"}, {"DSV41_RUNTIME": "native"},
                          {"DSV41_USE_V2": "0"}, {"DSV41_ENABLE_PREFIX_CACHING": "0"}):
            with self.subTest(**overrides):
                self.assert_ok(self.container(**overrides))
                self.assertNotIn("--name dsv41-test-mmc-meta", self.calls.read_text())
                self.assertFalse(self.conf.exists())

    def test_up_reuses_matching_pool_and_down_cleans_it_after_vllm(self):
        self.assert_ok(self.container())
        self.assert_ok(self.container())
        config = (self.conf / "mmc-local.conf").read_text()
        for value in ("127.0.0.1:5100", "127.0.0.1:6100", "protocol = device_sdma",
                      "local_service.dram.size = 0GB", "local_service.max.dram.size = 256GB",
                      "hbm.size = 0GB", "storage.enabled = false"):
            self.assertIn(value, config)
        self.assert_ok(self.container("pool-health"))
        provider = (self.conf / "mmc-local-standalone.conf").read_text()
        self.assertIn("local_service.dram.size = 256GB", provider)
        self.assertIn("local_service.max.dram.size = 256GB", provider)
        self.assertIn("host_capacity.py 256 64", self.calls.read_text())
        self.assertIn("mmc-local-standalone.conf", self.provider.read_text())
        self.assertEqual(self.calls.read_text().count("run -d --pull=never"), 3)
        self.assert_ok(self.container("down", DSV41_KV_OFFLOAD="0"))
        self.assertLess(self.calls.read_text().index("stop -t 30 dsv41-test"),
                        self.calls.read_text().index("rm dsv41-test-mmc-meta"))
        self.assertFalse(self.sidecar.exists())
        self.assertFalse((self.conf.parent / "ready").exists())

    def test_stopped_deployment_recreates_main_before_reusing_pool(self):
        self.assert_ok(self.container())
        self.assert_ok(self.container("down"))
        self.calls.write_text("")
        self.assert_ok(self.container("recreate"))
        self.assert_ok(self.container())
        self.assert_ok(self.container("pool-health"))
        calls = self.calls.read_text().splitlines()
        replaced = calls.index("rm dsv41-test")
        created = next(i for i, c in enumerate(calls) if "--name dsv41-test --init" in c)
        installs = [i for i, c in enumerate(calls) if "patch_install.py --rootfs / apply" in c]
        self.assertEqual(len(installs), 2)
        self.assertLess(replaced, created)
        self.assertLess(created, installs[0])
        self.assertEqual(sum(c.startswith("run -d --pull=never") for c in calls), 3)

    def test_uncertain_inspection_never_tears_down_pool(self):
        self.assert_ok(self.container())
        for action in ("down", "recreate"):
            result = self.container(action, MOCK_INSPECT_FAIL="dsv41-test")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Cannot inspect existing", result.stderr)
            self.assertTrue(self.provider.exists() and self.sidecar.exists())
        self.assertNotIn("stop -t", self.calls.read_text())
        self.assertNotEqual(self.container("down", MOCK_STOP_STUCK="1").returncode, 0)
        self.assertNotEqual(self.container("down", MOCK_RECHECK_FAIL="1").returncode, 0)
        for member in (self.provider, self.sidecar):
            self.assertNotEqual(self.container("down", MOCK_INSPECT_FAIL=member.name).returncode, 0)
            self.assertNotEqual(self.container("down", MOCK_OWNER_FAIL=member.name).returncode, 0)
        self.assertNotIn("stop -t 30 dsv41-test-mmc", self.calls.read_text())
        self.assertTrue(self.provider.exists() and self.sidecar.exists())
        self.assert_ok(self.container("recreate"))
        self.assert_ok(self.container("pool-health"))

    def test_missing_container_requires_confirmed_inventory(self):
        self.assertNotEqual(self.container("down", MOCK_LIST_FAIL="1").returncode, 0)
        self.assert_ok(self.container("down"))

    def test_profile_validation(self):
        command = ["bash", str(ROOT / "scripts/serve.sh")]
        for mode in ("", "bad", "External"):
            result = run(command + ["print-args"], dict(self.env, DSV41_LB_MODE=mode))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Invalid DSV41_LB_MODE", result.stderr)
        for mode, pool in (("internal", "1"), ("external", "0")):
            env = dict(self.env, DSV41_LB_MODE=mode, DSV41_KV_OFFLOAD=pool)
            for cmd in (command, ["bash", str(ROOT / "scripts/run_check.sh"), "acceptance"]):
                result = run(cmd, env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("DSV41_ALLOW_REDUCED_PROFILE", result.stderr)

    def test_occupied_port_fails_before_start(self):
        result = self.container(MOCK_BUSY="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("5100 已被占用", result.stderr)
        self.assertFalse(self.sidecar.exists())

    def test_configuration_change_requires_down(self):
        self.assert_ok(self.container())
        result = self.container(DSV41_KV_POOL_GIB="128")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("配置不匹配", result.stderr)
        self.assertEqual(self.calls.read_text().count("run -d --pull=never"), 3)

    def test_foreign_sidecar_is_neither_reused_nor_removed(self):
        self.sidecar.write_text(json.dumps({"owner": "foreign", "config": "", "image": "sha256:test-image"}))
        result = self.container()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("归属、镜像或配置不匹配", result.stderr)
        self.assertNotEqual(self.container("down").returncode, 0)
        self.assertTrue(self.sidecar.exists())

    def test_failed_start_only_removes_new_main(self):
        main = self.base / "dsv41-test"
        self.assertNotEqual(self.container(MOCK_NOT_READY="1").returncode, 0)
        self.assertFalse(main.exists())
        self.assert_ok(self.container(DSV41_KV_OFFLOAD="0"))
        self.assertNotEqual(self.container(MOCK_NOT_READY="1").returncode, 0)
        self.assertTrue(main.exists())

    def test_meta_timeout_does_not_publish_readiness(self):
        result = self.container(MOCK_NOT_READY="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.sidecar.exists())
        self.assertFalse((self.conf.parent / "ready").exists())

    def test_loss_stale_stopped_zero_and_wrong_capacity(self):
        self.assert_ok(self.container())
        for bad in (dict(MOCK_START="2"), dict(MOCK_CAPACITY="0"), dict(MOCK_CAPACITY="1"),
                    dict(MOCK_STATE="exited"), dict(MOCK_NOT_READY="1")):
            self.assertNotEqual(self.container("pool-health", **bad).returncode, 0)
        self.provider.unlink()
        self.assertNotEqual(self.container().returncode, 0)
        self.assertTrue(self.sidecar.exists())

    def test_partial_startup_and_bad_config(self):
        legacy = self.container(DSV41_KV_DRAM_GIB_PER_WORKER="16")
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("DSV41_KV_POOL_GIB=256", legacy.stderr)
        for env in (dict(DSV41_KV_DRAM_GIB_PER_WORKER="8"), dict(DSV41_KV_PROTOCOL="host_shm"),
                    dict(DSV41_SKIP_PATCHES="1"), dict(MOCK_IMAGE="bad", DSV41_KV_OFFLOAD="0"),
                    dict(MOCK_CAPACITY="0")):
            result = self.container(**env)
            self.assertNotEqual(result.returncode, 0, env)
            self.assertFalse(self.sidecar.exists())
            self.assertFalse(self.provider.exists())

    def test_disabled_after_up_needs_drain(self):
        self.assert_ok(self.container())
        self.assertNotEqual(self.container(DSV41_KV_OFFLOAD="0").returncode, 0)
        self.assertTrue(self.provider.exists())

    def test_worker_drift(self):
        self.assert_ok(self.container())
        (self.conf / "mmc-local.conf").write_text("dram.size = 8GB")
        self.assertNotEqual(self.container("pool-health").returncode, 0)
        self.assert_ok(self.container("down"))
        self.assert_ok(self.container("down"))

    def test_launcher_in_disposable_project(self):
        import shutil
        self.assert_ok(self.container())
        # Isolate Python and CANN on the mock host. Production has no bypass.
        project = self.base / "scripts"
        shutil.copytree(ROOT / "scripts", project)
        script = project / "serve.sh"
        cann = self.base / "cann"
        cann.mkdir()
        script.write_text(script.read_text().replace("/usr/local/Ascend/cann-9.3.0.P253", str(cann))
                          .replace("/usr/local/python3.12.13", str(self.base)))
        self.stub("python3.12", """#!/bin/bash
if [[ "$1" == */host_capacity.py ]]; then
  echo "$2 $3" > "$MOCK_DIR/budget"
  if [[ "${MOCK_LOW_MEMORY:-0}" == 1 ]]; then exit 1; fi
fi
if [[ "$1" == */patch_install.py && ! -e "$MOCK_DIR/patched" ]]; then exit 1; fi
if [[ "$1" == "-c" ]]; then echo "/memcache/lib"; fi
if [[ "$1" == "-" ]]; then cat >/dev/null; fi
if [[ "$1" == "-m" ]]; then
  [[ "$VLLM_API_KEY" == secret-no-print && "$*" != *secret-no-print* ]] || exit 1
  echo "$MMC_LOCAL_CONFIG_PATH" > "$MOCK_DIR/worker"
fi
exit 0
""")
        command = ["bash", str(script), "print-args"]
        env = dict(self.env, DSV41_ROOTFS="/", DSV41_IN_CONTAINER="1", DSV41_ALLOW_MULTI="1",
                   DSV41_CANN_HOME=str(cann), DSV41_ALLOW_REDUCED_PROFILE="1", DSV41_PYTHONHOME=str(self.base), DSV41_API_KEY="secret-no-print", VLLM_API_KEY="stale")
        for key in ("", "change-me-to-a-long-random-string"):
            denied = run(command[:2], dict(env, DSV41_API_KEY=key))
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn("Docker serving", denied.stderr)
        for state in ("0", "1"):
            self.assertIn("补丁校验失败", run(command[:2], dict(env, DSV41_KV_OFFLOAD=state)).stderr)
        (self.base / "patched").touch()
        for state in ("0", "1"):
            rejected = run(command[:2], dict(env, MOCK_LOW_MEMORY="1", DSV41_KV_OFFLOAD=state))
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual((self.base / "budget").read_text().strip(), "0 64")
            self.assertFalse((self.base / "worker").exists())
        self.assert_ok(run(command[:2], env))
        deadline = time.monotonic() + 5
        while not (self.base / "worker").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual((self.base / "worker").read_text().strip(), str(self.conf / "mmc-local.conf"))
        result = run(command, env)
        self.assert_ok(result)
        self.assertNotIn("secret-no-print", result.stdout)
        args = result.stdout.splitlines()
        self.assertEqual(args[args.index("--max-model-len") + 1], "425984")
        self.assertIn("--no-swa-bounded-replay", args)
        self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "4096")
        config = json.loads(args[args.index("--kv-transfer-config") + 1])
        self.assertEqual(config["kv_load_failure_policy"], "fail")
        self.assertEqual(config["kv_connector_extra_config"], {
            "backend": "memcache", "load_async": False, "use_layerwise": False, "lookup_rpc_port": "8021"})
        off = run(command, dict(env, DSV41_KV_OFFLOAD="0"))
        self.assert_ok(off)
        self.assertNotIn("--kv-transfer-config", off.stdout)
        for extra in ("--swa-bounded-replay", "--additional-config={}", "--kv-transfer-config={}",
                      "--swa_bounded_replay", "-cc {}", "--api_key=hidden-value",
                      "--api-key hidden-value", "--prefix-cache-retention-interval 0",
                      "--additional_config.foo=1", "--config example.yaml", "--host 0.0.0.0"):
            invalid = run(command, dict(env, DSV41_EXTRA_SERVE_ARGS=extra))
            self.assertNotIn("hidden-value", invalid.stdout + invalid.stderr)
            self.assertNotEqual(invalid.returncode, 0)
        replay = run(command, dict(env, DSV41_SWA_BOUNDED_REPLAY="1"))
        self.assert_ok(replay)
        self.assertIn("--swa-bounded-replay", replay.stdout.splitlines())
        self.assertNotIn("--no-swa-bounded-replay", replay.stdout)
        self.assertNotEqual(run(command, dict(env, DSV41_SWA_BOUNDED_REPLAY="yes")).returncode, 0)

    def test_fingerprint_is_secret_independent_and_tracks_compilation(self):
        cmd = ["bash", str(ROOT / "scripts/serve.sh"), "fingerprint"]
        def fingerprint(**settings):
            result = run(cmd, dict(self.env, **settings))
            self.assert_ok(result)
            self.assertRegex(result.stdout.strip(), r"^[0-9a-f]{64}$")
            return result.stdout
        baseline = fingerprint()
        self.assertEqual(baseline, fingerprint(DSV41_API_KEY="rotated"))
        for key, value in (("SWA_BOUNDED_REPLAY", "1"), ("SPEC_TOKENS", "7"), ("TP", "8"),
                           ("MAX_NUM_SEQS", "16"), ("CUDAGRAPH_SIZES", "1,2,3")):
            self.assertNotEqual(baseline, fingerprint(**{"DSV41_" + key: value}))

        cmd[-1] = "compile-fingerprint"
        self.assertEqual(fingerprint(), fingerprint(DSV41_EXTRA_SERVE_ARGS="--disable-uvicorn-access-log"))

    def test_replay_change_requires_a_fresh_pool(self):
        self.assert_ok(self.container())
        self.assertNotEqual(self.container("pool-health", DSV41_SWA_BOUNDED_REPLAY="1").returncode, 0)
        self.assertNotEqual(self.container(DSV41_SWA_BOUNDED_REPLAY="1").returncode, 0)
        self.assertTrue(self.provider.exists())
