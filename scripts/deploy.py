"""One-shot upgrade of a running Docker DP4 deployment. Never owns external ingress."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".cutover"
UNIT = "dsv41-container.service"
DROPIN = Path("/etc/systemd/system") / (UNIT + ".d") / "90-dsv41-cutover.conf"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run(*args, cwd=ROOT, capture=False):
    result = subprocess.run(args, cwd=str(cwd), check=True,
                            stdout=subprocess.PIPE if capture else None)
    if capture:
        return result.stdout.decode().rstrip("\n")


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=str(path.parent), mode="w", delete=False) as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def snapshot(root):
    paths = [p for p in (root / "scripts").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    paths.extend((root / "config").glob("dsv41*.env"))
    digest = hashlib.sha256()
    for p in sorted(paths):
        require(not p.is_symlink(), "symlink in deployment files")
        digest.update(str(p.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def config(root):
    data = run("bash", "-ec", """
. scripts/common.sh
. scripts/kv_offload.sh
dsv41_require_profile
dsv41_kv_validate
export DSV41_KV_POOL_GIB DSV41_KV_OFFLOAD DSV41_RELEASE_ID
env -0""", cwd=root, capture=True)
    env = dict(item[6:].split("=", 1) for item in data.split("\0") if item.startswith("DSV41_"))
    require(str(root) == env["PROJECT_ROOT"], "unexpected deployment root")
    # Legacy drain-stop and rollback still run the previous release's scripts.
    if root != ROOT:
        require(env.get("CLEAN_ALL_VLLM", "0") == "0", "disable legacy DSV41_CLEAN_ALL_VLLM before migration")
    for k, v in dict(RUNTIME="docker", LB_MODE="external", KV_OFFLOAD="1",
                     ALLOW_MULTI="0", SKIP_PATCHES="0", DOCKER_BIN="docker",
                     PROBE="0", OFFLINE="1").items():
        require(env.get(k, v) == v, "unexpected setting DSV41_" + k)
    for k in ("HOST_ROOT", "SERVE_SCRIPT", "ROUTER_SCRIPT", "DOCKER_EXTRA_ARGS", "DOCKER_EXTRA_MOUNTS"):
        require(not env.get(k), "custom setting requires review DSV41_" + k)
    require(env["API_KEY"] and env["API_KEY"] != "change-me-to-a-long-random-string", "missing key")
    require(env["PID_DIR"] not in ("/tmp", "/") and re.fullmatch(r"[a-zA-Z0-9_.-]+", env["CONTAINER"]),
            "invalid Docker configuration")
    return env


def initialize(old):
    # Reuse only the trusted file-based settings. Never package a live secret.
    dest = ROOT / "config/dsv41.local.env"
    if dest.exists() or (ROOT / "config/dsv41.env").exists():
        return
    base = old.env["STATE_DIR"] + "-perf"
    updates = dict(BOUNDED_MC2="1", GPU_MEM_UTIL="0.88", HOST_RESERVE_GIB="64", CONTAINER=old.env["CONTAINER"] + "-perf",
                   STATE_DIR=base, MODEL=old.env["MODEL"],
                   RESULTS=base + "/logs", LOG_DIR=base + "/logs", PID_DIR=old.env["PID_DIR"] + "-perf",
                   INSTANCE_ID=old.env["INSTANCE_ID"] + "-perf")
    # The master template used a shorter context than the pinned MC2 kernel.
    if old.env.get("MAX_MODEL_LEN", "360448") == "360448":
        updates["MAX_MODEL_LEN"] = "425984"
    files = [old.root / "config" / name for name in ("dsv41.env", "dsv41.local.env")]
    content = "\n".join(p.read_text() for p in files if p.exists()) + "\n"
    content += "".join("DSV41_{}={}\n".format(k, shlex.quote(v)) for k, v in updates.items())
    atomic(dest, content)


def healthy(port, path="/health"):
    try:
        with HTTP.open("http://127.0.0.1:{}{}".format(port, path), timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def wait(predicate, timeout, reason):
    deadline = time.monotonic() + timeout
    while not predicate():
        require(time.monotonic() < deadline, reason)
        time.sleep(2)


def wait_for_legacy_lock(pidfile):
    # Legacy watchdog sleeps can inherit FD 8 past the monitor's exit.
    # Release our probe before the old drain-stop takes its own exclusive lock.
    with open(pidfile + ".lock", "a") as lock:
        def acquired():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False
        wait(acquired, 60, "previous watchdog lock still held")


def systemd_active():
    return (Path("/run/systemd/system").is_dir()
            and subprocess.call(["systemctl", "is-active", "--quiet", UNIT]) == 0)


def switch_unit(new):
    content = ("[Service]\nWorkingDirectory={0}\nExecStartPre=\n"
               "ExecStart=\nExecStart=/bin/bash {0}/scripts/watchdog.sh run\n").format(ROOT)
    if new:
        DROPIN.parent.mkdir(exist_ok=True)
        require(not DROPIN.exists(), "systemd override already present")
        atomic(DROPIN, content)
    elif DROPIN.exists():
        require(DROPIN.read_text() == content, "foreign systemd override")
        DROPIN.unlink()
    run("systemctl", "daemon-reload")


class Service:
    def __init__(self, root):
        self.root = root
        self.env = config(root)
        self.name = self.env["CONTAINER"]
        self.port = self.env["PORT"]
        self.pin = Path(self.env["RESULTS"]) / "x0ken0-1214.pin"
        self.pointer = Path(self.env["PID_DIR"]) / (self.env["INSTANCE_ID"] + ".run")
        self.drain = Path(self.env["DRAIN_FILE"])

    def script(self, name, *args, **kwargs):
        return run("bash", str(self.root / "scripts" / (name + ".sh")), *args, cwd=self.root, **kwargs)

    def identity(self):
        row = run("docker", "inspect", "-f",
                  '{{.Id}} {{.Image}} {{index .Config.Labels "io.dsv41.owner"}}', self.name, capture=True)
        ident, image, tag = row.split()
        require(image == self.env["RELEASE_ID"] and tag == str(self.root) + ":" + self.env["INSTANCE_ID"],
                "wrong main container or owner")
        return ident

    def confirm_stopped(self):
        status = run("docker", "inspect", "-f", "{{.State.Status}}", self.name, capture=True)
        require(status == "exited", "cannot confirm previous container stopped")

    def check_processes(self):
        # Legacy drain-stop can discover processes by port. Refuse to stop
        # a foreign instance that has since taken over the shared endpoint.
        pids = run("bash", "-ec", """
. scripts/common.sh
dsv41_find_serve_pid || :
dsv41_find_router_pid || :
""", cwd=self.root, capture=True)
        for pid in pids.split():
            require(pid.isdigit() and int(pid) > 1, "invalid service PID")
            data = (Path("/proc") / pid / "environ").read_bytes().split(b"\0")
            require(("DSV41_PROC_TAG=" + self.env["INSTANCE_ID"]).encode() in data,
                    "unowned process on shared port")

    def watchdog(self):
        path = Path(self.env["WATCHDOG_PID_FILE"])
        try:
            raw = path.read_text().strip()
            if not raw:
                return None
            pid = int(raw)
            require(pid > 1, "invalid watchdog pid")
            argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().strip("\0").split("\0")
        except FileNotFoundError:
            return None
        if argv == [""]:
            return None
        require(argv[-2:] == [str(self.root / "scripts/watchdog.sh"), "run"], "unowned watchdog")
        try:
            require(Path("/proc", str(pid), "fd", "8").samefile(str(path) + ".lock"),
                    "watchdog belongs to another instance")
        except FileNotFoundError:
            if not Path("/proc", str(pid)).exists():
                return None
            raise RuntimeError("cannot verify watchdog lock")
        return pid

    def check_live(self):
        require(self.pointer.read_text().split()[1] == self.script("serve", "fingerprint", capture=True),
                "launch differs from file configuration")
        require(healthy(self.port) and not self.drain.exists(), "old deployment unhealthy or drained")
        self.script("container", "pool-health")
        self.script("container", "exec", "--", "true")  # also verifies mounts
        return self.identity()

    def stop(self, owner):
        self.check_processes()
        pid = self.watchdog()
        if owner == "systemd" and systemd_active():
            require(pid and str(pid) == run("systemctl", "show", UNIT, "-p", "MainPID", "--value", capture=True),
                    "wrong systemd owner")
            run("systemctl", "stop", UNIT)
        elif pid:
            require(owner == "manual" and not systemd_active(), "unexpected watchdog")
            if self.root != ROOT:
                os.kill(pid, 15)
        if self.root == ROOT:
            self.script("watchdog", "stop", "--all")
            return
        wait(lambda: not self.watchdog(), 30, "watchdog still running")
        wait_for_legacy_lock(self.env["WATCHDOG_PID_FILE"])
        self.script("watchdog", "drain-stop")
        self.script("container", "down")

    def launch(self, owner):
        self.drain.parent.mkdir(parents=True, exist_ok=True)
        self.drain.touch()
        if self.root == ROOT:
            if owner == "systemd":
                switch_unit(True)
                run("systemctl", "start", UNIT)
                def unit_ready():
                    require(systemd_active(), "systemd watchdog exited during startup")
                    return not self.drain.exists() and healthy(self.port)
                wait(unit_ready,
                     int(self.env.get("STARTUP_TIMEOUT", 3600)), "systemd readiness timeout")
            else:
                self.script("watchdog", "start" if owner == "manual" else "launch")
            self.check_live()
            return
        # A rollback must use the old release's original command contract.
        self.script("container", "up")
        self.script("serve")
        def ready():
            pid = int(Path(self.env["SERVE_PID_FILE"]).read_text())
            require(pid > 1 and (Path("/proc") / str(pid)).exists(), "supervisor exited")
            return (healthy(self.port, "/router/ready") and healthy(self.env["DP_SUPERVISOR_PORT"])
                    and all(healthy(int(self.env["DP_BASE_PORT"]) + i) for i in range(4)))
        wait(ready, 1200, "engine readiness timeout")
        self.script("watchdog", "resume")
        if owner == "systemd":
            run("systemctl", "start", UNIT)
        elif owner == "manual":
            self.script("watchdog", "start")
        if owner != "none":
            wait(self.watchdog, 30, "watchdog failed to attach")
        self.check_live()


def verify_upgrade_args(previous, candidate):
    """Allow the master context upgrade, memory tuning and paired MC2/overlap transition."""
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate additional config key")
        return dict(pairs)

    def decode(args):
        require(args.count("--additional-config") == 1, "missing or duplicate additional config")
        i = args.index("--additional-config")
        return i, json.loads(args[i + 1], object_pairs_hook=unique)

    before = previous.splitlines()
    after = candidate.splitlines()
    for args in (before, after):
        flag = "--gpu-memory-utilization"
        require(args.count(flag) == 1, "missing or duplicate memory budget")
        index = args.index(flag) + 1
        require(index < len(args) and 0 < float(args[index]) <= 1, "invalid memory budget")
        args[index] = "<budget>"
    for args in (before, after):
        require(args.count("--max-model-len") == 1, "missing or duplicate context")
    context = before.index("--max-model-len") + 1
    if before[context] == "360448":
        before[context] = "425984"
    i, actual = decode(before)
    j, updated = decode(after)
    require(i == j and before[:i] == after[:i] and before[i+2:] == after[i+2:], "changed engine argv")
    expected = dict(enable_cpu_binding=True, multistream_overlap_shared_expert=True,
                    multistream_engram_overlap=False, enable_fused_mc2=0, enable_shared_expert_dp=False,
                    enable_flashcomm1=False, weight_nz_mode=1,
                    ascend_compilation_config=dict(enable_npugraph_ex=False, enable_static_kernel=False,
                                                   enable_super_kernel=False))
    # Python dict equality would also accept a boolean in place of integer mode 1.
    require(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True), "unexpected old MC2 profile")
    expected.update(enable_fused_mc2=1, multistream_overlap_shared_expert=False)
    require(json.dumps(updated, sort_keys=True) == json.dumps(expected, sort_keys=True), "unexpected new MC2 profile")


def preflight(old, new):
    require(old.root != new.root and re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(new.root)), "use independent paths")
    for key in ("CONTAINER", "INSTANCE_ID", "STATE_DIR", "RESULTS", "PID_DIR", "LOG_DIR",
                "WATCHDOG_PID_FILE", "SERVE_PID_FILE", "ROUTER_PID_FILE"):
        require(old.env[key] != new.env[key], "shared " + key)
    for key in ("API_KEY", "PORT", "MODEL", "IMAGE", "RELEASE_ID"):
        require(old.env[key] == new.env[key], "changed " + key)
    argv = new.script("serve", "print-args", capture=True)
    require(old.env.get("BOUNDED_MC2", "0") == "0" and new.env.get("BOUNDED_MC2") == "1",
            "expected standard to bounded MC2 transition")
    verify_upgrade_args(old.script("serve", "print-args", capture=True), argv)
    names = run("docker", "container", "ls", "--all", "--format", "{{.Names}}", capture=True).splitlines()
    require(not any(new.name + suf in names for suf in ("", "-mmc-meta", "-mmc-provider")), "new name in use")
    image = run("docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}} {{.Id}}",
                new.env["IMAGE"], capture=True)
    require(image == "linux/arm64 " + new.env["RELEASE_ID"], "wrong pinned image")
    for key in ("STATE_DIR", "RESULTS", "PID_DIR", "LOG_DIR"):
        path = Path(new.env[key])
        require(path.is_absolute() and path.resolve() == path
                and path not in [Path(old.env[k]).resolve() for k in ("STATE_DIR", "RESULTS", "LOG_DIR", "PID_DIR")],
                "unsafe or shared path " + key)
    old.check_processes()
    ident = old.check_live()
    owner = "systemd" if systemd_active() else "manual" if old.watchdog() else "none"
    if owner == "systemd":
        require(str(old.watchdog()) == run("systemctl", "show", UNIT, "-p", "MainPID", "--value", capture=True)
                and not DROPIN.exists(), "wrong systemd owner or existing override")
        require(not Path("/etc/dsv41.env").exists() or not Path("/etc/dsv41.env").read_text().strip(),
                "move systemd overrides into private project config before preparing")
    return dict(previous=str(old.root), old_id=ident, owner=owner, previous_digest=snapshot(old.root),
                candidate_digest=snapshot(new.root), name=new.name, image=image,
                fingerprint=new.script("serve", "fingerprint", capture=True))


def prepare(old, new):
    driver = Path("/usr/local/Ascend/driver/version.info")
    require(driver.stat().st_size and Path("/etc/hccn.conf").stat().st_size, "missing HDK/hccn")
    run("npu-smi", "info", "-l")
    print("HDK", driver.read_text().splitlines()[0], flush=True)
    for directory in (new.pin.parent, Path(new.env["STATE_DIR"]), Path(new.env["PID_DIR"])):
        directory.mkdir(parents=True, exist_ok=True)
    for directory in (new.pin.parent, Path(new.env["STATE_DIR"]),
                      Path(run("docker", "info", "--format", "{{.DockerRootDir}}", capture=True))):
        require(shutil.disk_usage(directory).free >= 10 << 30, "less than 10 GiB free at " + str(directory))
    # The current pool and tables are still resident. Recheck the full
    # allocation budget after drain using the existing provider/worker gates.
    from lib.host_capacity import available
    print("Host/cgroup available with live service {:.1f} GiB".format(available() / 2**30), flush=True)
    model = new.env["MODEL"]
    atomic(new.pin, old.pin.read_text())
    run("docker", "run", "--rm", "--pull=never", "--network=none",
        "-v", str(ROOT / "scripts") + ":/release:ro", "-v", model + ":" + model + ":ro",
        "-v", str(new.pin) + ":/checkpoint.pin:ro", "--entrypoint", "bash", new.env["RELEASE_ID"], "-ec",
        """python3 /release/patch_install.py --rootfs / apply
python3 /release/patch_install.py --rootfs / verify
python3 /release/lib/compatibility.py --mc2
python3 /release/lib/checkpoint.py "$1" /checkpoint.pin --draft""", "prepare", model)
    try:
        run("timeout", "30", "docker", "exec", old.name, "bash", str(old.root / "scripts/image_env.sh"),
            "python3", "-c", (ROOT / "scripts/lib/compatibility.py").read_text())
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 124:
            raise
        print("WARN optional library and DNS checks timed out")


def transition(old, new, plan, save, rollback=False):
    owner = plan["owner"]
    if not rollback:
        current = preflight(old, new)
        current["pin_digest"] = hashlib.sha256(new.pin.read_bytes()).hexdigest()
        require(plan == current, "changed deployment, rerun prepare")
        require(old.pin.read_bytes() == new.pin.read_bytes(), "checkpoint pin changed")
        run("python3", "scripts/lib/checkpoint.py", new.env["MODEL"], str(new.pin))
        save("stopping-old")
        old.stop(owner)
        old.confirm_stopped()
        save("starting-new")
        try:
            new.launch(owner)
        except Exception:
            print("New launch failed. Keeping external ingress closed, restoring previous release.", file=sys.stderr)
            transition(old, new, plan, save, rollback=True)
            raise
        save("active")
    else:
        require(old.identity() == plan["old_id"] and snapshot(old.root) == plan["previous_digest"]
                and snapshot(new.root) == plan["candidate_digest"], "recovery identity changed")
        old.confirm_stopped()
        save("stopping-new")
        new.stop(owner)
        if owner == "systemd":
            switch_unit(False)
        save("restoring-old")
        old.launch(owner)
        save("restored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "upgrade", "rollback"))
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--ingress-closed", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require(not any(k.startswith(("DSV41_", "VLLM_", "HCCL_")) or k in
                    ("STOP", "STATUS", "ROUTER_RESTART") for k in os.environ), "use file config and a clean shell")
    STATE.mkdir(exist_ok=True)
    require(not STATE.is_symlink() and STATE.stat().st_uid == os.geteuid() and not STATE.stat().st_mode & 0o077,
            "require private .cutover directory")
    path = STATE / "state.json"
    state = json.loads(path.read_text()) if path.exists() else {"stage": "unprepared"}
    if args.action == "status":
        print(json.dumps(state, indent=2))
        if "plan" in state:
            for root in (Path(state["plan"]["previous"]), ROOT):
                svc = Service(root)
                print(svc.name, "watchdog", svc.watchdog(), "drain", svc.drain.exists())
                svc.script("container", "status")
            print("shared endpoint healthy", healthy(svc.port))
        return
    lock = (STATE / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(path.read_text()) if path.exists() else state
    # Serialize independently unpacked candidates on this single-node profile.
    node_lock = open("/run/dsv41-cutover.lock", "a")
    fcntl.flock(node_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def save(stage):
        print(time.strftime("%F %T"), stage, flush=True)
        state["stage"] = stage
        atomic(path, json.dumps(state, indent=2))

    if args.action == "prepare":
        require(state["stage"] in ("unprepared", "prepared") and args.previous, "provide --previous for fresh release")
        old = Service(args.previous.resolve())
        require(old.root != ROOT, "do not upgrade in place")
        initialize(old)
        new = Service(ROOT)
        save("unprepared")
        state["plan"] = preflight(old, new)
        prepare(old, new)
        state["plan"]["pin_digest"] = hashlib.sha256(new.pin.read_bytes()).hexdigest()
        save("prepared")
    else:
        require(args.ingress_closed, "close external ingress first, then supply --ingress-closed")
        rollback = args.action == "rollback"
        require(state["stage"] in (("active", "starting-new", "stopping-new") if rollback else ("prepared",)),
                "incompatible state, inspect status")
        plan = state["plan"]
        transition(Service(Path(plan["previous"])), Service(ROOT), plan, save, rollback)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit("Deployment stopped. Check status before opening ingress. " + str(exc))
