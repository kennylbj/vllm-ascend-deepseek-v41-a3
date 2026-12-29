"""Report non-fatal optional driver features from the actual service environment."""
import ctypes
import socket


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
    report()
