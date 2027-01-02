#!/usr/bin/env python3
"""Bind D289 read-only inputs and verify source anchors; write out only."""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review")
Q = ROOT / "cycle" / "compare-v1"
V = ROOT / "reference-v8" / "kernels"
OUT = pathlib.Path(__file__).resolve().parent.parent / "out"

FOLDERS = ["d241", "d263", "d266", "d272", "md6"]
MANIFESTS = [
    (Q / "d241" / "manifest.sha256", Q / "d241"),
    (Q / "d263" / "manifest.sha256", Q / "d263"),
    (Q / "d263" / "supplement.sha256", Q / "d263"),
    (Q / "d266" / "manifest.sha256", Q / "d266"),
    (Q / "d272" / "manifest.sha256", Q / "d272"),
    (Q / "md6" / "manifest.sha256", Q / "md6"),
]
V_NAMED = ["forward.cpp", "spec.cpp", "collectives.cpp"]
V_SUPPORT = ["runtime_internal.hpp", "math.cpp", "loader.cpp"]
V_PINS = {
    "forward.cpp": "49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718",
    "spec.cpp": "3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c",
    "collectives.cpp": "db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356",
    "runtime_internal.hpp": "aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c",
    "math.cpp": "ce7a3619a374b1409b6b5b7fb9348360ed0d0d0e574ec2ef470564c4e2544711",
    "loader.cpp": "96d8b334a48d35bd4ad128fc90aa2be30e9298c29605bc93d191a448b802572e",
}

# (file key, 1-based line, required substring, label)
ANCHORS = [
    ("runtime_internal.hpp", 37, "kVocab = 129280", "vocab"),
    ("runtime_internal.hpp", 133, "kSpecQMaxHeadRows = 43104", "row_stride"),
    ("runtime_internal.hpp", 889, "row_greedy = !(plan.slots[i].sp.temperature > 0.f)",
     "greedy_class"),
    ("runtime_internal.hpp", 1471, "spec_q_logits = nullptr", "slab_rows"),
    ("math.cpp", 19, "void split32_extents", "split_def"),
    ("math.cpp", 63, "float bf16_to_f32", "bf16_widen"),
    ("loader.cpp", 491, "row32(kVocab, kHidden)", "head_split"),
    ("loader.cpp", 1741, "w.head_rows = w.head.rows", "head_rows"),
    ("forward.cpp", 556, "if (!(sp.temperature > 0.f))", "sample_greedy"),
    ("forward.cpp", 557, "logits_local_argmax", "pre_argmax_sample"),
    ("forward.cpp", 565, "logits_local_gumbel", "pre_draw_gumbel"),
    ("forward.cpp", 571, "gather_full_logits", "pre_draw_gather"),
    ("forward.cpp", 574, "sample_logits", "pre_draw_sample"),
    ("forward.cpp", 2309, "head_gemv_local_argmax", "fused_argmax"),
    ("forward.cpp", 2318, "logits_local_argmax", "pre_argmax_prepare"),
    ("forward.cpp", 2910, "valid[r] = plan.rows[r].kind == 0 ? 1 : 0", "active_mask"),
    ("forward.cpp", 2917, "row_mask_dev, valid", "mask_upload"),
    ("collectives.cpp", 806, "split32_extents(kVocab,sizes)", "gather_split"),
    ("collectives.cpp", 866, "split32_extents(kVocab,sizes)", "pick_split"),
    ("collectives.cpp", 867, "unsigned offsets[] = {0u,unsigned(sizes[0])",
     "pick_offsets"),
    ("collectives.cpp", 918, "split32_extents(kVocab, ext)", "valid_links_split"),
]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: pathlib.Path) -> str:
    return sha_bytes(p.read_bytes())


def verify_manifest(path: pathlib.Path, base: pathlib.Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing manifest: {path}")
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"bad manifest line in {path}: {line}")
        want, rel = parts[0], parts[1].strip().lstrip("*")
        target = base / rel
        if not target.is_file():
            raise SystemExit(f"missing manifest file: {target}")
        got = sha_file(target)
        if got != want:
            raise SystemExit(f"manifest mismatch: {target}: {got} != {want}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in FOLDERS:
        if not (Q / folder).is_dir():
            raise SystemExit(f"missing input folder: {Q / folder}")
    for name in V_NAMED + V_SUPPORT:
        if not (V / "runtime" / "src" / name).is_file():
            raise SystemExit(f"missing V source: {name}")
    for manifest, base in MANIFESTS:
        verify_manifest(manifest, base)

    v = V / "runtime" / "src"
    for name, pin in V_PINS.items():
        got = sha_file(v / name)
        if got != pin:
            raise SystemExit(f"V pin mismatch: {name}: {got} != {pin}")

    anchors = []
    for name, line_no, needle, label in ANCHORS:
        lines = (v / name).read_text().splitlines()
        if not (1 <= line_no <= len(lines)) or needle not in lines[line_no - 1]:
            raise SystemExit(f"anchor missing: {name}:{line_no} {label}")
        anchors.append({"file": f"V/runtime/src/{name}", "line": line_no,
                        "label": label, "matched": True})

    files = []
    for folder in FOLDERS:
        for p in sorted((Q / folder).rglob("*")):
            if p.is_file():
                files.append(p)
    for name in V_NAMED + V_SUPPORT:
        files.append(v / name)

    lines = []
    digests = {}
    for p in files:
        digest = sha_file(p)
        digests[str(p)] = digest
        lines.append(f"{digest}  {p}")
    (OUT / "inputs.sha256").write_text("\n".join(lines) + "\n")

    binding = {
        "q": str(Q),
        "v": str(V),
        "named_v_sources": [f"V/runtime/src/{n}" for n in V_NAMED],
        "supporting_v_sources": [f"V/runtime/src/{n}" for n in V_SUPPORT],
        "manifests_verified": [str(m) for m, _ in MANIFESTS],
        "v_pins_match": True,
        "anchors": anchors,
        "input_count": len(files),
        "inputs_sha256_sha": sha_bytes("\n".join(lines).encode() + b"\n"),
    }
    (OUT / "binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    print(f"bound inputs={len(files)} anchors={len(anchors)} manifests={len(MANIFESTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
