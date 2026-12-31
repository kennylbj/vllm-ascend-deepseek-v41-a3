"""One supervised capacity provider or a short zero-capacity smoke client."""
import signal
import sys
from threading import Event
import uuid


def run(store, probe):
    done = Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    if store.init(0) != 0:
        raise RuntimeError("Memcache init(0) failed")
    try:
        if probe:
            key = "dsv41-probe-" + uuid.uuid4().hex
            payload = key.encode()
            if store.put(key, payload) != 0:
                raise RuntimeError("Memcache probe put failed")
            try:
                if store.get(key) != payload:
                    raise RuntimeError("Memcache probe value mismatch")
            finally:
                store.remove(key)
            print("Memcache put/get passed")
        else:
            print("DSV41 provider initialized", flush=True)
            done.wait()
    finally:
        store.close()


if __name__ == "__main__":
    from memcache_hybrid import DistributedObjectStore
    run(DistributedObjectStore(), sys.argv[1:] == ["probe"])
