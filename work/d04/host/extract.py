#!/usr/bin/env python3
"""Extract verbatim line ranges from the read-only reference-v8 sources.

Every range is copied byte for byte. The manifest records the source SHA-256,
the range and the SHA-256 of the extracted text, so a reviewer can re-derive
it without trusting this script.
"""
import hashlib, os

ROOT = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")

# (output file, source, range, what)
RANGES = [
    ("v8_extract_common.inc", "hip/common.hpp", (41, 43), "hm::reject"),
    ("v8_extract_common.inc", "hip/common.hpp", (66, 74), "BfFragment other_half"),
    ("v8_extract_pipeline.inc", "runtime/src/pipeline.hpp", (107, 109), "valid_signal"),
    ("v8_extract_ops.inc", "runtime/src/runtime_ops.hip", (12, 38),
     "bits real expand bf16 e8m0 ceil_scale fp8"),
    ("v8_extract_ops.inc", "runtime/src/runtime_ops.hip", (731, 749), "k_dequant_engram"),
    ("v8_extract_linear.inc", "hip/linear.hip", (32, 36), "Eight Fragment Acc Words4 Pair"),
    ("v8_extract_linear.inc", "hip/linear.hip", (70, 77), "peak"),
    ("v8_extract_linear.inc", "hip/linear.hip", (79, 85), "gemv_capacity Group"),
    ("v8_extract_linear.inc", "hip/linear.hip", (179, 196), "quant_strip"),
    ("v8_extract_smallgemm.inc", "hip/linear.hip", (375, 379), "small_gemm conversion"),
    ("v8_extract_gemm.inc", "hip/linear.hip", (547, 558), "gemm conversion"),
    ("v8_extract_fetch_off.inc", "hip/linear.hip", (285, 285), "fetch_activation offset"),
    ("v8_extract_gemm_off.inc", "hip/linear.hip", (528, 528), "gemm fetch_panel offset"),
]
WHOLE = ["hip/formats.hpp", "include/halomesh_kernels.h"]

def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def main():
    os.makedirs(OUT, exist_ok=True)
    files, man, src = {}, [], {}
    for out, rel, (lo, hi), what in RANGES:
        path = os.path.join(ROOT, rel)
        src.setdefault(rel, sha(path))
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        text = "".join(lines[lo - 1:hi])
        if not text.endswith("\n"):
            text += "\n"
        files.setdefault(out, []).append("// ---- %s:%d-%d  %s\n%s" % (rel, lo, hi, what, text))
        man.append("%-28s %-36s %4d-%-4d %-42s sha256=%s"
                   % (out, rel, lo, hi, what, hashlib.sha256(text.encode()).hexdigest()))
    for out, body in files.items():
        with open(os.path.join(OUT, out), "w", encoding="utf-8") as f:
            f.write("".join(body))
    for rel in WHOLE:
        man.append("%-28s %-36s WHOLE      %-42s sha256=%s"
                   % ("(included directly)", rel, "", sha(os.path.join(ROOT, rel))))
    with open(os.path.join(OUT, "manifest.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(man) + "\n")
    print("\n".join(man))

if __name__ == "__main__":
    main()
