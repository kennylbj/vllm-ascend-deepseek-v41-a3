"""Verify required A3 files offline or report optional live driver features."""
import ctypes
from pathlib import Path
import socket
import subprocess
import sys


def check_mc2(root=Path("/vllm-workspace/vllm-ascend/vllm_ascend")):
    # Inspect the installed vendor payload without loading driver-dependent ELFs.
    vendor = root / "_cann_ops_custom/vendors/custom_transformer"
    library = vendor / "op_api/lib/libcust_opapi.so"
    kernel = vendor / "op_impl/ai_core/tbe/kernel"
    name = "dispatch_ffn_combine_w4_a8"
    binaries = kernel / "ascend910_93" / name
    if not (kernel / "config/ascend910_93" / (name + ".json")).is_file() or not any(
            p.stat().st_size and p.with_suffix(".json").is_file()
            for p in binaries.glob("DispatchFFNCombineW4A8_*.o")):
        raise RuntimeError("Missing A3 W4A8 fusion kernel or descriptor")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], timeout=30).split()
    for symbol in (b"aclnnDispatchFFNCombineW4A8", b"aclnnDispatchFFNCombineW4A8GetWorkspaceSize"):
        if symbol not in symbols:
            raise RuntimeError("Missing custom operator " + symbol.decode())
    extension, = root.glob("vllm_ascend_C.*.so")
    if b"dispatch_ffn_combine(Tensor" not in extension.read_bytes():
        raise RuntimeError("Missing torch dispatch_ffn_combine registration")
    print("A3 W4A8 kernel, vendor symbols and torch registration verified")


def report():
    try:
        addresses = {row[4][0] for row in socket.getaddrinfo(socket.gethostname(), None)}
        for address in addresses:
            try:
                socket.gethostbyaddr(address)
            except OSError:
                print("WARN c10d: local address has no reverse DNS")
        print("Hostname local address count", len(addresses))
    except OSError as exc:
        print("WARN c10d: hostname lookup failed", exc.errno)
    for library, symbols in (
        ("libdcmi.so", ("dcmiv2_init", "dcmiv2_get_affinity_cpu_info_by_dev_id",
                        "dcmiv2_get_urma_device_cnt", "dcmiv2_get_eid_list_by_urma_dev_index",
                        "dcmiv2_get_device_pcie_info")),
        ("libhcom.so", ()),
    ):
        try:
            handle = ctypes.CDLL(library)
            missing = [symbol for symbol in symbols if not hasattr(handle, symbol)]
            print("WARN missing " + ",".join(missing) if missing else library + " available")
        except OSError as exc:
            print("WARN optional library", exc)


if __name__ == "__main__":
    if sys.argv[1:] == ["--mc2"]:
        check_mc2()
    else:
        report()
