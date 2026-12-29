"""Run the real watchdog state machine with isolated process and network doubles."""
import tempfile
import unittest

from test_container import ROOT, clean_env, run


class WatchdogTests(unittest.TestCase):
    def simulate(self, body):
        with tempfile.TemporaryDirectory() as tmp:
            env = clean_env(DSV41_RUNTIME="docker", DSV41_LB_MODE="external",
                            DSV41_PID_DIR=tmp, DSV41_LOG_DIR=tmp, DSV41_RESULTS=tmp)
            # Set $0 to a distinct path so sourcing does not dispatch a command.
            result = run(["bash", "-c", '. "$1"\n' + body, "fixture",
                          str(ROOT / "scripts/watchdog.sh")], env)
            return result

    def test_drain_precedes_stop(self):
        result = self.simulate("""
dsv41_find_router_pid() { echo 123; }
probe_ok() { test -f "$DSV41_DRAIN_FILE" || exit 12; echo drained; }
stop_router() { echo router; }
dsv41_find_serve_pid() { echo 987; }
kill() { echo "signal $1"; return 1; }
dsv41_cleanup_residual() { echo cleanup; }
stop_service
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[:3], ["drained", "router", "signal 987"])

    def test_restart_requires_runtime_check_before_resume(self):
        result = self.simulate("""
dsv41_cleanup_residual() { :; }
dsv41_find_serve_pid() { echo 987; }
nohup() { :; }
pool_healthy() { return 0; }
ranks_ready() { return 0; }
probe_ok() { return 0; }
is_healthy() { [ ! -e "$DSV41_DRAIN_FILE" ]; }
bash() {
  if [ "$2" = up ]; then return 0; fi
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
stop_router() { echo closed; }
stop_service() { exit 12; }
run_loop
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
cmd_stop() { exit 12; }
cmd_start() { exit 13; }
cmd_restart
""")
        self.assertEqual(result.returncode, 1)
        self.assertIn("drain-stop", result.stderr)

    def test_attach_rejects_stale_engine(self):
        result = self.simulate("""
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
        failed = self.simulate(common + "run_loop")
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
run_loop
""")
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        self.assertEqual(recovered.stdout.count("start"), 3)

    def test_receipt_only_for_verified_launch(self):
        body = """
pool_healthy() { return 0; }
ranks_ready() { return 0; }
is_healthy() { return 0; }
bash() { [ "$2" = fingerprint ] || exit 11; echo current; }
sleep() { test ! -e "$DSV41_PID_DIR/$DSV41_INSTANCE_ID.resume" || exit 12; exit 0; }
echo 'run current' > "$DSV41_PID_DIR/$DSV41_INSTANCE_ID.run"
echo "run $key" > "$DSV41_PID_DIR/$DSV41_INSTANCE_ID.resume"
run_loop
"""
        for key, code in (("current", 0), ("previous", 1)):
            result = self.simulate("key=" + key + "\n" + body)
            self.assertEqual(result.returncode, code, result.stderr)
