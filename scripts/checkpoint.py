"""Offline checks for the assembled x0ken0 1214 release. Never load tensors."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys


MANIFEST = Path(__file__).with_name("x0ken0-1214.sha256")
INDEX = "quant_model_weights.safetensors.index.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_expert_layout(cfg, q, index):
    require((cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_hidden_layers"],
             cfg["n_routed_experts"], cfg["dspark_n_routed_experts"], cfg["n_shared_experts"],
             cfg["num_experts_per_tok"], cfg["dspark_num_experts_per_tok"]) ==
            (5120, 2304, 40, 384, 128, 1, 6, 3)
            and not any(cfg.get("expert_swiglu_limit_list") or ()), "unexpected 1214 MoE geometry")
    for tree, layers, experts in (("layers", 40, 384), ("mtp", 3, 128)):
        for layer in range(layers):
            prefix = "{}.{}.ffn.".format(tree, layer)
            for proj in ("w1", "w2", "w3"):
                key = prefix + "shared_experts." + proj
                require(q.get(key + ".weight") == "W8A8_DYNAMIC" and key + ".weight" in index
                        and key + ".weight_scale" in index, "invalid shared projection " + key)
                for expert in range(experts):
                    key = prefix + "experts.{}.{}".format(expert, proj)
                    require(q.get(key + ".weight") == q.get(key + ".scale_bias") == "W4A8_DYNAMIC"
                            and key + ".weight" in index and key + ".scale_bias" in index
                            and key + ".weight_scale" in index, "invalid routed projection " + key)


def layout(root):
    config = json.loads((root / "config.json").read_text())
    cfg = config["text_config"]
    require(config["quantization_config"]["quant_method"] == "ascend"
            and cfg["dspark_block_size"] == 5 and cfg["engram_layer_ids"] == [1, 14]
            and cfg["num_nextn_predict_layers"] == 3, "unexpected x0ken0 configuration")
    q = json.loads((root / "quant_model_description.json").read_text())
    index = json.loads((root / INDEX).read_text())["weight_map"]
    verify_expert_layout(cfg, q, index)
    shards = defaultdict(set)
    for key, name in index.items():
        shards[name].add(key)
    require({name for name in shards if name.startswith("mtpq-")} ==
            {"mtpq-{:05}-of-00004.safetensors".format(i) for i in range(1, 5)},
            "expected all four quantized DSpark shards")
    for tree, layers in (("layers", 40), ("mtp", 3)):
        for layer in range(layers):
            prefix = "{}.{}.".format(tree, layer)
            for proj in ("wkv", "wq_a", "wq_b"):
                key = prefix + "attn." + proj
                require(q[key + ".weight"] == "W8A8_DYNAMIC" and key + ".weight_scale" in index,
                        "invalid attention " + key)
    return shards


def header(path, keys):
    with path.open("rb") as src:
        size = int.from_bytes(src.read(8), "little")
        require(0 < size <= 100000000, "invalid header " + str(path))
        data = json.loads(src.read(size))
    data.pop("__metadata__", None)
    require(data and (keys is None or keys <= data.keys()), "incomplete shard " + path.name)
    require(max(t["data_offsets"][1] for t in data.values()) + size + 8 == path.stat().st_size,
            "truncated or oversized shard " + path.name)
    for name, t in data.items():
        if ".engram.embed." in name:
            field = name.rsplit(".", 1)[1]
            width, dtype = {"scale": (8, "F32"), "weight": (256, "I8")}[field]
            rows = {"1": 384006168, "14": 384016682}[name.split(".")[1]]
            # The 1214 release includes four unindexed 1x1 stubs in engram_extra.
            # Only the separate, indexed engram_int8 shards hold the embeddings.
            stub = (path.name == "engram_extra.safetensors"
                    and keys is not None and name not in keys
                    and name in {"layers.1.engram.embed.scale", "layers.1.engram.embed.weight",
                                 "layers.14.engram.embed.scale", "layers.14.engram.embed.weight"})
            shape = [1, 1] if stub else [rows, width]
            require(t["shape"] == shape and t["dtype"] == dtype,
                    "{}: {} expected {} {}, got {} {}".format(
                        path.name, name, shape, dtype, t["shape"], t["dtype"]))
        if name.startswith(("layers.", "mtp.")) and name.endswith(
                (".attn.wkv.weight", ".attn.wq_a.weight", ".attn.wq_b.weight")):
            require(t["dtype"] == "I8", name)
        if name.startswith("mtp.") and ".experts." in name and name.endswith(".weight"):
            require(t["dtype"] == "I8", name)
    return set(data)


def check(root, stamp, full, draft=False):
    pins = {n: h for h, n in (line.split() for line in MANIFEST.read_text().splitlines())}
    for name in pins:
        if not name.endswith(".safetensors"):
            require(digest(root / name) == pins[name], "metadata drift " + name)
    shards = layout(root)
    tensors = {name for name in pins if name.endswith(".safetensors")}
    require(set(shards) | {"optional/quarot.safetensors"} == tensors, "unexpected shard list")
    require(all(p.name in tensors for p in root.glob("*.safetensors")), "mixed checkpoints")
    record = {"root": str(root.resolve()), "release": digest(MANIFEST), "files": {}}
    names = {}
    for name in sorted(tensors):
        path = root / name
        stat = path.stat()
        names[name] = header(path, shards.get(name))
        if full:
            require(digest(path) == pins[name], "weight drift " + name)
        record["files"][name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]
    if full:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=str(stamp.parent), delete=False) as tmp:
            json.dump(record, tmp, sort_keys=True)
        os.replace(tmp.name, stamp)
    else:
        require(stamp.exists() and json.loads(stamp.read_text()) == record,
                "absent or stale checkpoint pin, run make checkpoint before rollout")
    print("x0ken0 1214 verified, {} indexed shards, mode {}".format(
        len(shards), "full SHA256" if full else "metadata and file identity"), file=sys.stderr)
    if draft:
        try:
            from draft_audit import audit
            skipped, count = audit({key: names[key] for key in shards})
            print("DSpark verified {} inputs, {} pure main shards".format(count, skipped), file=sys.stderr)
            return bool(skipped)
        except Exception as exc:
            print("DSpark audit unavailable ({}), use full loader".format(type(exc).__name__), file=sys.stderr)
            return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stamp", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    enabled = check(args.root, args.stamp, args.full, args.draft)
    if args.draft:
        print(int(enabled))
