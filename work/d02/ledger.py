"""Read-only ledger + inventory access for D02.

Nothing here executes bf16_codec_compare.py and nothing touches the network.
The pinned SAMPLES table is lifted out of the source file with `ast` and
literal_eval, so no module-level or main() code from that file ever runs.
The 13 safetensors headers are the only data files read.
"""
import ast
import json
from math import prod
from pathlib import Path

CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
HEADERS = CYCLE / "public" / "flash"
SOURCE = CYCLE / "bf16_codec_compare.py"

FIELDS = ("rows", "zero", "hm", "csr", "strips", "peak_tile",
          "df_rows_bytes", "raw_rows", "l2", "lut_used")


def ledger():
    """Return {tensor_name: dict(field -> int)} from the pinned table."""
    tree = ast.parse(SOURCE.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "SAMPLES":
            table = node.value
            break
    else:
        raise SystemExit("SAMPLES table not found")
    if not isinstance(table, ast.Dict):
        raise SystemExit("SAMPLES is not a dict literal")
    out = {}
    for key, value in zip(table.keys, table.values):
        name = ast.literal_eval(key)
        if not (isinstance(value, ast.Call) and value.func.id == "Stats"
                and not value.keywords):
            raise SystemExit(f"unexpected ledger value for {name}")
        stats = [ast.literal_eval(a) for a in value.args]
        if len(stats) != len(FIELDS) or not all(isinstance(v, int) for v in stats):
            raise SystemExit(f"unexpected ledger arity for {name}")
        out[name] = dict(zip(FIELDS, stats))
    return out


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise SystemExit("duplicate header key")
    return obj


def inventory():
    """Replicate the cycle script's scope filter over the public headers."""
    widths = {"U8": 1, "BF16": 2, "F32": 4}
    out, names = [], set()
    for shard in range(1, 14):
        path = HEADERS / f"consolidated-{shard:05}-header.bin"
        data = path.read_bytes()
        if len(data) != 8 + int.from_bytes(data[:8], "little"):
            raise SystemExit(f"bad header envelope {path}")
        info = json.loads(data[8:], object_pairs_hook=_unique)
        info.pop("__metadata__", None)
        end = 0
        for name, item in sorted(info.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            begin, last = item["data_offsets"]
            shape, dtype = tuple(item["shape"]), item["dtype"]
            if (name in names or begin != end
                    or last - begin != prod(shape) * widths[dtype]):
                raise SystemExit(f"inconsistent header entry {name}")
            names.add(name)
            end = last
        for name, item in info.items():
            if item["dtype"] == "U8" or name.startswith(
                    ("vision_", "patch_merger.", "pre_mm_", "tok_embeddings.")):
                continue
            out.append({
                "name": name,
                "shape": tuple(item["shape"]),
                "dtype": item["dtype"],
                "shard": shard,
                "bytes": prod(item["shape"]) * widths[item["dtype"]],
            })
    if len(names) != 77432:
        raise SystemExit(f"unexpected checkpoint: {len(names)} entries")
    return out


def groups(items):
    """Group by (scope, role, shape) exactly like the cycle script."""
    import re
    out = {}
    for t in items:
        scope = "mtp" if t["name"].startswith("mtp_layers.") else "main"
        role = re.sub(r"^(?:mtp_)?layers\.\d+\.", "", t["name"])
        out.setdefault((scope, role, t["shape"]), []).append(t)
    return out
