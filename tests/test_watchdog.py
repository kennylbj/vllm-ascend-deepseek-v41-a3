"""Run the real watchdog state machine with isolated process and network doubles."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest

from test_container import ROOT, clean_env, run


class WatchdogTests(unittest.TestCase):
    def simulate(self, body):
        with tempfile.TemporaryDirectory() as tmp:
            env = clean_env(DSV41_RUNTIME="docker", DSV41_LB_MODE="external",
                            DSV41_PID_DIR=tmp, DSV41_LOG_DIR=tmp, DSV41_RESULTS=tmp)
            # Set $0 to a distinct path so sourcing does not dispatch a command.
            result = run(["bash", "-c", '. "$1"\ntimeout() { shift 3; "$@"; }\n' + body, "fixture",
                          str(ROOT / "scripts/watchdog.sh")], env)
            return result

    def test_cold_start_once_and_no_admission_after_failure(self):
        body = """
DSV41_BOUNDED_MC2=1
dsv41_find_serve_pid() { return 1; }
dsv41_find_router_pid() { return 1; }
dsv41_cleanup_residual() { :; }
pool_healthy() { return 0; }
is_healthy() { [ ! -e "$DSV41_DRAIN_FILE" ]; }
ranks_ready() { return 0; }
probe_ok() { return 0; }
sleep() { exit 0; }
bash() {
  test -f "$DSV41_DRAIN_FILE" || exit 15
  local action=${2:-launch}
  echo "$action" >> "$DSV41_RESULTS/events"
  [ "$action" != "$fail" ]
}
run_loop
rc=$?
test -f "$DSV41_DRAIN_FILE" || exit 16
cat "$DSV41_RESULTS/events"
exit "$rc"
"""
        for fail, calls in (("up", ["up"]), ("launch", ["up", "launch"]),
                            ("runtime-check", ["up", "launch", "runtime-check"])):
            result = self.simulate("fail=" + fail + "\n" + body)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stdout.splitlines(), calls)

    def test_wait_reports_child_failure(self):
        result = self.simulate("""
watchdog_matches() { return 1; }
wait_ready 99999999
""")
        self.assertEqual(result.returncode, 1)
        self.assertIn("watchdog.log", result.stderr)

    def test_silent_start_ignores_previous_oom_and_stays_drained(self):
        result = self.simulate("""
check_endpoint_owners() { :; }
dsv41_find_serve_pid() { echo 123; }
dsv41_cleanup_residual() { :; }
is_healthy() { return 0; }
ranks_ready() { return 1; }
bash() { :; }
sleep() { SECONDS=$((SECONDS + $1)); }
DSV41_STARTUP_TIMEOUT=5
DSV41_STARTUP_FAIL_FAST=1
DSV41_STARTUP_POLL=2
run=dsv41rc1-20261230_141014-123
echo "$run old" > "$RUN_FILE"
echo 'NPU out of memory' > "$DSV41_RESULTS/serve_$run.log"
if start_service; then exit 12; fi
test -f "$DSV41_DRAIN_FILE"
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No startup progress", result.stderr)
        self.assertIn("timeout in imports", result.stderr)
        self.assertNotIn("out of memory", result.stderr)

    def test_worker_oom_ends_startup_with_live_supervisor(self):
        result = self.simulate("""
check_endpoint_owners() { :; }
dsv41_find_serve_pid() { echo 123; }
dsv41_cleanup_residual() { :; }
is_healthy() { return 1; }
ranks_ready() { return 1; }
sleep() { exit 12; }
bash() {
  if [ "$1" = "$SERVE_SCRIPT" ]; then
    run=dsv41rc1-20261230_141014-123
    echo "$run key" > "$DSV41_PID_DIR/$DSV41_INSTANCE_ID.run"
    echo 'torch.OutOfMemoryError: NPU out of memory' > "$DSV41_RESULTS/serve_$run.log"
  fi
}
start_service
""")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("NPU out of memory", result.stderr)

    def test_stop_all_honours_ownership_and_lock(self):
        body = """
systemctl() { [ "$fail" = systemd ]; }
check_endpoint_owners() { [ "$fail" != foreign ]; }
cmd_stop() { echo watchdog; }
flock() { [ "$fail" != lock ]; }
stop_service() { echo drain-stop; [ "$fail" != drain ]; }
bash() { echo "$2"; [ "$2" = down ]; }
cmd_stop_all
"""
        for fail, calls in (("systemd", []), ("foreign", []), ("lock", ["watchdog"]),
                            ("drain", ["watchdog", "drain-stop"]),
                            ("none", ["watchdog", "drain-stop", "down"])):
            result = self.simulate("fail=" + fail + "\n" + body)
            self.assertEqual(result.returncode, int(fail != "none"), result.stderr)
            self.assertEqual(result.stdout.splitlines(), calls)

    def test_foreign_process_on_shared_port_blocks_cleanup(self):
        result = self.simulate("""
dsv41_find_serve_pid() { echo 999999999; }
dsv41_find_router_pid() { return 1; }
drain_router() { exit 13; }
stop_service
""")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("ownership", result.stderr)

    def test_drain_precedes_stop(self):
        result = self.simulate("""
check_endpoint_owners() { return 0; }
dsv41_find_router_pid() { echo 123; }
probe_ok() { test -f "$DSV41_DRAIN_FILE" || exit 12; echo drained; }
dsv41_stop_router() { echo router; }
dsv41_find_serve_pid() { echo 987; }
dsv41_owned_pid() { :; }
kill() { echo "signal $1"; return 1; }
dsv41_cleanup_residual() { echo cleanup; }
stop_service
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[:3], ["drained", "router", "signal 987"])

    def test_restart_requires_runtime_check_before_resume(self):
        result = self.simulate("""
check_endpoint_owners() { return 0; }
dsv41_cleanup_residual() { :; }
dsv41_find_serve_pid() { echo 987; }
nohup() { :; }
pool_healthy() { return 0; }
ranks_ready() { return 0; }
probe_ok() { return 0; }
is_healthy() { [ ! -e "$DSV41_DRAIN_FILE" ]; }
bash() {
  if [ "${2:-up}" = up ]; then return 0; fi
  [ "$2" = runtime-check ] && [ -e "$DSV41_DRAIN_FILE" ] || exit 11
  return "$probe_status"
}
touch "$DSV41_DRAIN_FILE"
probe_status=1
if start_service; then exit 12; fi
test -e "$DSV41_DRAIN_FILE" || exit 13
probe_status=0
start_service && test ! -e "$DSV41_DRAIN_FILE"
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_invalidation_stops_router(self):
        for failure in ("touch", "rm", "both"):
            result = self.simulate("failure=" + failure + """
pool_healthy() { return 1; }
sleep() { :; }
touch() { echo barrier; test "$failure" = rm; }
rm() { echo invalidate; test "$failure" = touch; }
dsv41_stop_router() { echo closed; }
stop_service() { exit 12; }
monitor
""")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stdout.splitlines(), ["barrier", "invalidate", "closed"])

    def test_resume_requires_all_services_before_and_after_decode(self):
        result = self.simulate("""
touch "$DSV41_DRAIN_FILE"
pool_healthy() { [ "$fail" != pool ] || [ "$phase" = before ]; }
bash() { phase=after; }
probe_ok() {
  [ "$phase" = before ] || [[ "$1" != *"$fail"* ]]
}
for fail in :8020/health :8024/health /router/ready /router/drained pool :8021/health; do
  phase=before
  if resume_service; then exit 12; fi
  [ -e "$DSV41_DRAIN_FILE" ] || exit 13
done
fail=no-failure
phase=before
resume_service && test ! -e "$DSV41_DRAIN_FILE"
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_docker_restart_cannot_replace_owner(self):
        result = self.simulate("""
preflight() { :; }
systemctl() { return 0; }
cmd_stop() { exit 12; }
cmd_start() { exit 13; }
cmd_restart
""")
        self.assertEqual(result.returncode, 1)
        self.assertIn("dsv41-container.service", result.stderr)

    def test_attach_rejects_stale_engine(self):
        result = self.simulate("""
check_endpoint_owners() { :; }
dsv41_find_serve_pid() { echo 987; }
pool_healthy() { return 0; }
is_healthy() { return 0; }
bash() { [ "$2" = runtime-check ] || exit 11; return 1; }
drain_router() { echo drained; }
sleep() { exit 12; }
run_loop
""")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.strip(), "drained")

    def test_bounded_drain(self):
        result = self.simulate("""
dsv41_find_router_pid() { echo 123; }
curl() { return 1; }
sleep() { SECONDS=$((SECONDS + 10)); }
DSV41_DRAIN_TIMEOUT=2
drain_router
test -e "$DSV41_DRAIN_FILE"
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("deadline", result.stderr)

    def test_recovery_budget(self):
        common = """
bash() { echo down; }
stop_service() { echo stop; }
pool_healthy() { return 1; }
sleep() { :; }
start_service() { echo start; return 1; }
"""
        failed = self.simulate(common + "monitor")
        self.assertEqual(failed.returncode, 1)
        self.assertEqual(failed.stdout.count("start"), 2)
        self.assertIn("exhausted", failed.stderr)
        recovered = self.simulate(common + """
healthy=0
runs=0
pool_healthy() { test "$healthy" = 1; }
is_healthy() { pool_healthy; }
start_service() { runs=$((runs+1)); healthy=1; echo start; }
sleep() {
  if [ "$1" = "$DSV41_CHECK_INTERVAL" ]; then
    if [ "$runs" = 3 ]; then exit 0; fi
    if [ "$pool_attempts" = 0 ]; then healthy=0; fi
    SECONDS=$((SECONDS+601))
  fi
}
monitor
""")
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        self.assertEqual(recovered.stdout.count("start"), 3)

    def test_attach_requires_successful_runtime_check(self):
        result = self.simulate("""
check_endpoint_owners() { :; }
dsv41_find_serve_pid() { echo 987; }
is_healthy() { return 0; }
bash() { test "$2" = runtime-check && echo validated; }
monitor() { echo monitoring; }
run_loop
""")
        self.assertEqual(result.stdout.splitlines(), ["validated", "monitoring"])


class DockerPresetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.scripts = self.root / "scripts"
        shutil.copytree(ROOT / "scripts", self.scripts)
        self.config = self.root / "config/dsv41.local.env"
        self.config.parent.mkdir()
        self.config.write_text((ROOT / "config/dsv41.docker.env.example").read_text())
        self.config.chmod(0o600)
        self.env = clean_env(DSV41_RESULTS=str(self.root), DSV41_LOG_DIR=str(self.root),
                             DSV41_PID_DIR=str(self.root), DSV41_PORT="38291",
                             DSV41_DP_SUPERVISOR_PORT="38290", DSV41_DP_BASE_PORT="38292")

    def watchdog(self, *args):
        return run(["bash", str(self.scripts / "watchdog.sh"), *args], self.env)

    def test_exported_memory_and_private_config_precedence(self):
        base = self.config.with_name("dsv41.env")
        base.write_text("DSV41_GPU_MEM_UTIL=0.92\nDSV41_BOUNDED_MC2=0\n")
        base.chmod(0o600)
        self.env.update(DSV41_GPU_MEM_UTIL="0.89", DSV41_API_KEY="unusual '$ key")
        result = run(["bash", "-eu", "-c", """
. scripts/common.sh
echo "$DSV41_GPU_MEM_UTIL $DSV41_GPU_MEM_UTIL_SOURCE $DSV41_BOUNDED_MC2 $DSV41_BOUNDED_MC2_SOURCE"
echo "$DSV41_API_KEY"
"""], self.env, cwd=self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["0.89 environment 1 dsv41.local.env", self.env["DSV41_API_KEY"]])

    def test_mc2_accepts_independent_cache_and_router_tuning(self):
        self.env.update(DSV41_GPU_MEM_UTIL="0.89", DSV41_KV_POOL_GIB="192",
                        DSV41_ROUTER_MAX_SKEW="6", DSV41_PREFIX_CACHE_RETENTION_INTERVAL="2048")
        result = run(["bash", str(self.scripts / "serve.sh"), "print-args"], self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = result.stdout.splitlines()
        self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], "0.89")
        self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "2048")

    def test_mc2_memory_budget_from_local_config(self):
        preset = self.config.read_text()
        for value in ("0.88", "0.89", "0.92"):
            with self.subTest(utilization=value):
                self.config.write_text(preset + "\nDSV41_GPU_MEM_UTIL=" + value + "\n")
                result = run(["bash", str(self.scripts / "serve.sh"), "print-args"], self.env)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.splitlines()
                self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], value)
                extra = json.loads(args[args.index("--additional-config") + 1])
                self.assertEqual(extra["enable_fused_mc2"], 1)
                self.assertFalse(extra["multistream_overlap_shared_expert"])

    def test_template_and_preflight_without_deploy(self):
        result = run(["bash", "-ec", """
. scripts/common.sh
. scripts/kv_offload.sh
echo "$DSV41_CONTAINER $DSV41_INSTANCE_ID $DSV41_PID_DIR $DSV41_STATE_DIR $DSV41_LOG_DIR $DSV41_RESULTS"
echo "$DSV41_HOST_RESERVE_GIB $DSV41_KV_POOL_GIB $DSV41_KV_PROTOCOL $DSV41_ROUTER_POLICY $DSV41_KV_EVENTS"
bash scripts/serve.sh print-args
"""], clean_env(), cwd=self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        identity, profile, *args = result.stdout.splitlines()
        self.assertEqual(identity, "dsv41-v035rc1-perf dsv41-perf /run/dsv41-perf /data/dsv41-v035rc1-perf "
                         "/data/dsv41-v035rc1-perf/logs /data/dsv41-v035rc1-perf/logs")
        self.assertEqual(profile, "64 256 device_sdma cost 1")
        self.assertEqual(args[args.index("--max-model-len") + 1], "425984")
        self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], "0.88")
        extra = json.loads(args[args.index("--additional-config") + 1])
        self.assertEqual(extra["enable_fused_mc2"], 1)
        self.assertFalse(extra["multistream_overlap_shared_expert"])
        self.assertFalse(extra["enable_shared_expert_dp"])
        self.assertFalse(extra["ascend_compilation_config"]["enable_npugraph_ex"])
        self.assertIn("DSV41_API_KEY", self.watchdog("start").stderr)
        self.env["DSV41_API_KEY"] = "offline-test"
        self.assertIn("make checkpoint", self.watchdog("start").stderr)
        self.env["DSV41_MAX_NUM_SEQS"] = "64"
        self.assertIn("Bounded MC2", self.watchdog("start").stderr)
        self.assertFalse((self.root / "dsv41_watchdog.pid").exists())

    @unittest.skipUnless(Path("/.dockerenv").exists() and Path.cwd() == Path("/check"),
                         "background process test requires the isolated image")
    def test_manual_start_admit_and_stop_all(self):
        # Keep the real watchdog, locks and PID handling. Replace hardware
        # and HTTP endpoints with local commands in this temporary checkout.
        self.env.update(DSV41_API_KEY="offline-test", DSV41_CHECK_INTERVAL="1", DSV41_STARTUP_POLL="1",
                        PATH=str(self.root) + os.pathsep + self.env["PATH"])
        for name, body in (("systemctl", "exit 3"), ("curl", "echo 200")):
            binary = self.root / name
            binary.write_text("#!/bin/bash\n" + body + "\n")
            binary.chmod(0o755)
        (self.root / "x0ken0-1214.pin").write_text("fixture")
        (self.scripts / "container.sh").write_text("""
case "$1" in
  up) echo up >> "$DSV41_RESULTS/events"; touch "$DSV41_RESULTS/pool" ;;
  pool-health) test -f "$DSV41_RESULTS/pool" ;;
  down) test -f "$DSV41_DRAIN_FILE" && echo down >> "$DSV41_RESULTS/events" ;;
esac
""")
        (self.scripts / "serve.sh").write_text("""
if [ "$1" = print-args ]; then exit 0; fi
test "$DSV41_BOUNDED_MC2" = 1 && test -f "$DSV41_DRAIN_FILE" && echo serve >> "$DSV41_RESULTS/events"
""")
        (self.scripts / "run_check.sh").write_text("""
if [ /proc/$$/fd/8 -ef "$DSV41_WATCHDOG_PID_FILE.lock" ]; then exit 11; fi
owner=$(cat "$DSV41_WATCHDOG_PID_FILE")
[ /proc/"$owner"/fd/8 -ef "$DSV41_WATCHDOG_PID_FILE.lock" ] || exit 12
test "$1" = runtime-check && test -f "$DSV41_DRAIN_FILE" && echo checked >> "$DSV41_RESULTS/events"
""")
        events = self.root / "events"
        drain = self.root / "dsv41-perf.drain"
        result = self.watchdog("start")
        self.assertEqual(result.returncode, 0, result.stderr)
        try:
            for _ in range(200):
                if events.exists() and "checked" in events.read_text() and not drain.exists():
                    break
                time.sleep(0.2)
            else:
                self.fail((self.root / "watchdog.log").read_text())
            # A stale PID and the /proc fallback must both reject a different
            # instance running from the same checkout.
            other = self.root / "other"
            other.mkdir()
            pidfile = self.root / "dsv41_watchdog.pid"
            pid = pidfile.read_text()
            (other / pidfile.name).write_text(pid)
            foreign = dict(self.env, DSV41_PID_DIR=str(other), DSV41_INSTANCE_ID="other", DSV41_PORT="38391")
            stopped = run(["bash", str(self.scripts / "watchdog.sh"), "stop"], foreign)
            self.assertEqual(stopped.returncode, 0, stopped.stderr)
            self.assertEqual(pidfile.read_text(), pid)
            pidfile.unlink()
            self.assertIn("已在运行", self.watchdog("start").stdout)
            self.assertEqual(pidfile.read_text(), pid)
            self.assertIn("HTTP 200", self.watchdog("status").stdout)
            shutil.copy2(ROOT / "Makefile", self.root)
            restart = run(["make", "restart"], self.env, cwd=self.root)
            self.assertEqual(restart.returncode, 0, restart.stderr)
            self.assertIn("ready", restart.stdout)
        finally:
            result = self.watchdog("stop", "--all")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(drain.exists())
        self.assertEqual(events.read_text().splitlines(), ["up", "serve", "checked", "down"] * 2)
        self.assertEqual(self.watchdog("stop", "--all").returncode, 0)
        for command in ("exit 45", "sleep 30"):
            self.env["DSV41_STARTUP_TIMEOUT"] = "5"
            (self.scripts / "serve.sh").write_text('if [ "$1" = print-args ]; then exit 0; fi\n' + command)
            result = self.watchdog("start")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("failed-launcher", (self.root / "dsv41-perf.status").read_text())
            self.assertTrue(drain.exists())
