#!/usr/bin/env python3
"""Extract verbatim source slices for D272 and bind every input by sha256.

Reads only the assigned inputs (pinned f20 candidate and V transport/runtime).
Writes only under work/d272/out. Never edits an input.
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review")
Q = ROOT / "cycle" / "compare-v1"
V = ROOT / "reference-v8" / "kernels"
F20 = ROOT / "cycle" / "pinned" / "f20" / "candidate"
OUT = pathlib.Path(__file__).resolve().parent / "out"

INPUTS = {
    "Q/d241/REPORT.md": Q / "d241" / "REPORT.md",
    "Q/d242/REPORT.md": Q / "d242" / "REPORT.md",
    "Q/md6/REPORT.md": Q / "md6" / "REPORT.md",
    "Q/d222/REPORT.md": Q / "d222" / "REPORT.md",
    "f20/runtime/src/collectives.cpp": F20 / "runtime" / "src" / "collectives.cpp",
    "f20/runtime/src/math.cpp": F20 / "runtime" / "src" / "math.cpp",
    "f20/runtime/src/decision_capture.hpp": F20 / "runtime" / "src" / "decision_capture.hpp",
    "f20/include/halomesh_engine.h": F20 / "include" / "halomesh_engine.h",
    "f20/transport/include/halomesh_transport.h": F20 / "transport" / "include" / "halomesh_transport.h",
    "V/transport/src/rdma_fabric.cpp": V / "transport" / "src" / "rdma_fabric.cpp",
    "V/runtime/src/collectives.cpp": V / "runtime" / "src" / "collectives.cpp",
    "cycle/pinned/f20/manifest.sha256": ROOT / "cycle" / "pinned" / "f20" / "manifest.sha256",
}

# (key, input path key, start line, end line, required anchor substring, first line)
SLICES = [
    ("pick", "f20/runtime/src/collectives.cpp", 870, 943,
     "hm_engine_status_t inline_pick_batch", 873),
    ("math", "f20/runtime/src/math.cpp", 19, 22,
     "void split32_extents", 19),
    ("transport_masks", "V/transport/src/rdma_fabric.cpp", 48, 50,
     "constexpr uint32_t kSlotFieldMask", 48),
    ("transport_tag", "V/transport/src/rdma_fabric.cpp", 1694, 1715,
     "uint32_t hm_rdma_tag_encode", 1694),
    ("transport_inline", "V/transport/src/rdma_fabric.cpp", 1974, 2055,
     "void hm_rdma_inline_init", 1974),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {}
    lines_out = []
    for name, path in INPUTS.items():
        if not path.is_file():
            print(f"MISSING INPUT {name}: {path}", file=sys.stderr)
            return 2
        digest = sha256_file(path)
        inputs[name] = {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}
        lines_out.append(f"{digest}  {path}")

    # Given pin check for f20 manifest content itself.
    pin = "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a"
    got_pin = inputs["cycle/pinned/f20/manifest.sha256"]["sha256"]
    if got_pin != pin:
        print(f"f20 manifest pin mismatch: {got_pin} != {pin}", file=sys.stderr)
        return 2

    binding = {"inputs": inputs, "slices": []}
    for key, src_key, start, end, anchor, first in SLICES:
        src = INPUTS[src_key]
        text = src.read_text().splitlines(keepends=True)
        if not (1 <= start <= end <= len(text)):
            print(f"slice bounds out of range: {key} {start}-{end}", file=sys.stderr)
            return 2
        chunk = "".join(text[start - 1:end])
        if anchor not in text[first - 1]:
            print(f"anchor missing at {src_key}:{first}: {anchor}", file=sys.stderr)
            return 2
        out_path = OUT / f"extracted_{key}.inc"
        out_path.write_text(chunk)
        binding["slices"].append({
            "key": key,
            "source": src_key,
            "source_sha256": inputs[src_key]["sha256"],
            "start_line": start,
            "end_line": end,
            "anchor_line": first,
            "slice_sha256": sha256_bytes(chunk.encode()),
            "slice_bytes": len(chunk.encode()),
            "out": f"out/extracted_{key}.inc",
        })

    (OUT / "inputs.sha256").write_text("\n".join(lines_out) + "\n")
    (OUT / "extracted_binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    print(f"bound {len(inputs)} inputs, {len(binding['slices'])} slices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
