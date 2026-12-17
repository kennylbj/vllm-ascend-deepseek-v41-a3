#!/usr/bin/env python3
"""Offline A3 upgrade. Invoke from the NEW checkout. See docs/startup-a3.md."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from analyze_serve_log import startup_report
from check_inference import Inference

ROOT = Path(__file__).resolve().parents[1]


def run(root, *command, **extra):
    # Keep the two deployments' shell configuration and credentials separate.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DSV41_", "VLLM_", "HCCL_"))
           and k not in ("STOP", "STATUS", "ROUTER_RESTART")}
    result = subprocess.run(command, cwd=str(root), env=dict(env, **extra),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            universal_newlines=True, timeout=600)
    if result.returncode:
        raise RuntimeError("command failed in %s: %s" % (root, command[:2]))
    return result.stdout.strip()


class Release:
    def __init__(self, root):
        self.root = root.resolve()
        if not (self.root / "config/dsv41.local.env").is_file():
            raise ValueError("missing config/dsv41.local.env in " + str(root))
        env = run(self.root, "bash", "-ec", ". scripts/common.sh >&2; env -0")
        self.cfg = dict(x.split("=", 1) for x in env.split("\0") if x.startswith("DSV41_"))
        self.name = self.cfg["DSV41_CONTAINER"]
        self.logs = Path(self.cfg["DSV41_RESULTS"])
        self.probe = Inference(self.cfg)
        self.timeout = max(int(self.cfg.get("DSV41_STARTUP_TIMEOUT", 3600)),
                           int(self.cfg.get("DSV41_STATIC_STARTUP_TIMEOUT", 7200)))
        self.buckets = int(self.cfg.get("DSV41_DECODE_BUCKETS", 32))
        self.log = None

    def script(self, name, *args, **env):
        return run(self.root, "bash", "scripts/" + name + ".sh", *args, **env)

    def inspect(self, running=True):
        info = json.loads(run(self.root, "docker", "container", "inspect", self.name))[0]
        image = run(self.root, "docker", "image", "inspect", "-f", "{{.Id}}", self.cfg["DSV41_IMAGE"])
        mounts = {m["Destination"]: m["Source"] for m in info["Mounts"] if m["RW"]}
        if (info["Image"] != image or mounts.get(str(self.root)) != str(self.root)
                or info["State"]["Status"] != ("running" if running else "exited")):
            raise RuntimeError("wrong image, checkout mount or container state: " + self.name)
        static = Path(self.cfg["DSV41_STATE_DIR"]) / "static-kernel"
        if not any(mounts.get(str(p)) == str(p) for p in (static, *static.parents)):
            raise RuntimeError("static cache missing persistent mount")
        if running:
            self.script("apply_patches", "--deployment", "verify")
        print("verified %s %s" % (self.name, image), flush=True)

    def check_owner(self):
        pid = int(Path(self.cfg["DSV41_SERVE_PID_FILE"]).read_text())
        tag = ("DSV41_PROC_TAG=" + self.cfg["DSV41_INSTANCE_ID"]).encode()
        if pid <= 1 or tag not in Path("/proc", str(pid), "environ").read_bytes().split(b"\0"):
            raise RuntimeError("cannot confirm running service ownership")
        return pid

    def check_device(self):
        probe = self.script("serve", DSV41_PROBE="1")
        if "npu_count 16" not in probe or "Ascend profile A3" not in probe:
            raise RuntimeError("expected A3 with 16 logical devices")
        if "static kernel reselect True" not in probe:
            # Even native static capture requires process isolation in rc1.
            raise RuntimeError("torch_npu cannot support isolated static capture")

    def stop_engine(self):
        self.script("serve", STOP="1")
        if run(self.root, "bash", "-ec", ". scripts/common.sh; dsv41_instance_pids"):
            raise RuntimeError("workers still running: " + self.name)

    def stop(self):
        try:
            self.stop_engine()
        except Exception:
            print("graceful shutdown failed, stopping container", self.name, file=sys.stderr)
        self.script("container", "down")
        self.inspect(running=False)
        if run(self.root, "bash", "-ec", ". scripts/common.sh; dsv41_instance_pids"):
            raise RuntimeError("workers remain after container shutdown: " + self.name)

    def disable_reload(self):
        marker = Path(self.cfg["DSV41_STATE_DIR"]) / "static-kernel/disable-fast-reload"
        marker.touch()
        print("disabled fast reload:", marker, flush=True)

    def start(self, label, **env):
        self.log = None
        started = time.monotonic()
        print("starting", label, self.name, flush=True)
        self.script("container", "up")
        self.inspect()
        output = self.script("serve", **env)
        run_id = output.split("run_id=")[1].split()[0]
        self.log = self.logs / ("serve_" + run_id + ".log")
        print(label, self.log, flush=True)
        pid = self.check_owner()
        while time.monotonic() - started < self.timeout:
            os.kill(pid, 0)
            if self.probe.healthy():
                print("%s ready_s=%.1f" % (label, time.monotonic() - started), flush=True)
                self.probe.check()
                with self.log.open(errors="replace") as fh:
                    report = startup_report(fh, self.buckets)
                print(label, json.dumps(report, sort_keys=True), flush=True)
                return report
            time.sleep(10)
        raise TimeoutError(label)

    def reload_failed(self):
        if self.log and self.log.is_file():
            with self.log.open(errors="replace") as fh:
                return any("[v41-sk] reload-failed" in line for line in fh)
        return False


def validate_pair(old, new):
    if old.root == new.root:
        raise ValueError("need distinct checkout paths")
    if old.name + "-mmc-meta" == new.name or new.name + "-mmc-meta" == old.name:
        raise ValueError("conflicting MetaService name")
    for key in ("DSV41_CONTAINER", "DSV41_INSTANCE_ID"):
        if old.cfg[key] == new.cfg[key]:
            raise ValueError("isolate " + key)
    paths = ("DSV41_STATE_DIR", "DSV41_PID_DIR", "DSV41_RESULTS", "DSV41_LOG_DIR",
             "DSV41_SERVE_PID_FILE", "DSV41_ROUTER_PID_FILE", "DSV41_WATCHDOG_PID_FILE")

    def resources(release):
        yield release.root
        for key in paths:
            path = Path(release.cfg[key])
            if not path.is_absolute():
                raise ValueError("require absolute path for " + key)
            yield path.resolve()

    for a in resources(old):
        for b in resources(new):
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("overlapping deployments: %s, %s" % (a, b))
    for key in ("DSV41_MODEL", "DSV41_IMAGE", "DSV41_PORT", "DSV41_DP_BASE_PORT",
                "DSV41_SERVED_NAME", "DSV41_API_KEY"):
        if old.cfg[key] != new.cfg[key]:
            raise ValueError("unexpected change to " + key)
    for release in (old, new):
        cfg = release.cfg
        if (cfg["DSV41_RUNTIME"], cfg.get("DSV41_LB_MODE"), cfg["DSV41_DP"], cfg["DSV41_TP"]) != (
                "docker", "external", "4", "4"):
            raise ValueError("requires external DP4 TP4 Docker")
        if cfg.get("DSV41_CLEAN_ALL_VLLM") == "1" or cfg.get("DSV41_ALLOW_MULTI") == "1":
            raise ValueError("unsafe cleanup/launch settings")
        if any(cfg.get(key) == "1" for key in ("DSV41_SKIP_PATCHES", "DSV41_IN_CONTAINER")):
            raise ValueError("must verify patches from the Docker host")
        wd = Path(cfg["DSV41_WATCHDOG_PID_FILE"])
        if wd.exists() and Path("/proc", wd.read_text().strip(), "cmdline").is_file():
            raise RuntimeError("pause watchdog first")


def preflight(old, new):
    validate_pair(old, new)
    old.inspect()
    old.check_owner()
    if not old.probe.healthy():
        raise RuntimeError("previous service not healthy")
    run(new.root, "bash", "-ec", ". scripts/common.sh; . scripts/performance.sh; "
        "dsv41_configure_performance; test \"$DSV41_STATIC_KERNEL\" = 1")
    state = Path(new.cfg["DSV41_STATE_DIR"])
    state.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(state)).free
    print("state free GiB=%.1f" % (free / 2**30), flush=True)
    if free < 1024**3:
        print("warning: less than 1 GiB free for caches", file=sys.stderr)
    names = run(new.root, "docker", "ps", "-a", "--format", "{{.Names}}").splitlines()
    if new.name + "-mmc-meta" in names:
        raise RuntimeError("new MetaService name already in use")
    if new.name in names:
        status = run(new.root, "docker", "inspect", "-f", "{{.State.Status}}", new.name)
        new.inspect(running=status != "exited")
        if status == "exited":
            new.script("container", "prepare")
            new.inspect()
    else:
        new.script("container", "prepare")
        new.inspect()
    new.script("container", "exec", "--", "test", "-w", str(state / "static-kernel"))
    new.script("container", "exec", "--", "test", "-f", new.cfg["DSV41_MODEL"] + "/config.json")
    new.check_device()
    old.probe.check()


def upgrade(old, new):
    preflight(old, new)
    switching = False
    try:
        old.stop()
        switching = True
        new.start("cold")
        new.stop_engine()
        try:
            report = new.start("restart")
        except Exception:
            if not new.reload_failed():
                raise
            print("snapshot failed, one recovery without fast reload", flush=True)
            new.stop_engine()
            new.disable_reload()
            report = new.start("recovery", DSV41_STATIC_KERNEL_FAST_RELOAD="0")
        print("KEEP", new.name, "acceleration=" + (
            "verified" if report["snapshot_verified"] else "unverified"), flush=True)
    except (Exception, KeyboardInterrupt):
        print("ROLLBACK", old.name, file=sys.stderr, flush=True)
        if switching:
            new.stop()
        if not old.probe.healthy():
            old.start("restore")
        else:
            old.check_owner()
            old.probe.check()
        print("RESTORED", old.name, file=sys.stderr, flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "deploy", "check", "rollback"])
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--drained", action="store_true", help="traffic drained and supervisor paused")
    args = parser.parse_args()
    if args.action in ("deploy", "rollback") and not args.drained:
        parser.error("drain traffic and pause supervision before using --drained")
    old, new = Release(args.previous.resolve()), Release(ROOT)
    with (ROOT / "config/dsv41.local.env").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "check":
            new.probe.check()
        elif args.action == "preflight":
            preflight(old, new)
        elif args.action == "deploy":
            upgrade(old, new)
        else:
            validate_pair(old, new)
            old.inspect(running=False)
            new.inspect()
            new.check_owner()
            new.stop()
            old.start("restore")


if __name__ == "__main__":
    main()
