"""Select a private compilation namespace. Never deserialize external caches."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys


def hardware():
    from importlib.metadata import version
    driver = Path("/usr/local/Ascend/driver/version.info").read_bytes()
    board = subprocess.check_output(["npu-smi", "info", "-t", "board", "-i", "0"],
                                    timeout=8, stderr=subprocess.DEVNULL).decode()
    chip = [line.strip() for line in board.splitlines()
            if re.match(r"\s*(Chip Name|Chip Type|Chip Version|NPU Name)\s*:", line, re.I)]
    if not chip or not driver.strip():
        raise ValueError("unknown chip or driver")
    return [chip, hashlib.sha256(driver).hexdigest(), sys.version,
            [version(k) for k in ("torch", "torch-npu", "numpy", "numba", "memcache-hybrid")]]


def private(path):
    info = path.lstat()
    return (stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and not info.st_mode & 0o022)


def select(base, fingerprint, identity):
    key = hashlib.sha256(json.dumps([fingerprint, identity]).encode()).hexdigest()
    if not identity:
        key = secrets.token_hex(32)
    path = base / key
    if not private(base):
        raise RuntimeError("untrusted cache mount")
    marker = path / ".namespace"
    if path.exists() or path.is_symlink():
        try:
            if (private(path) and not marker.is_symlink() and marker.read_text() == key
                    and all(private(child) for child in path.iterdir() if child.is_dir())
                    and not any(child.is_symlink() for child in path.iterdir())):
                return path, "existing"
        except (OSError, UnicodeError):
            pass
        # Do not repair, execute or remove a suspect cache.
        path = base / secrets.token_hex(32)
    path.mkdir(mode=0o700)
    (path / ".namespace").write_text(path.name)
    return path, "cold"


if __name__ == "__main__":
    try:
        identity = hardware()
    except Exception as exc:
        print("Unknown runtime ({}), isolating cold cache".format(type(exc).__name__), file=sys.stderr)
        identity = None
    path, state = select(Path("/root/.cache"), sys.argv[1], identity)
    print("Compilation namespace {} {}".format(state, path.name), file=sys.stderr)
    print(path)
