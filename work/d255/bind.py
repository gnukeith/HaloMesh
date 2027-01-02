#!/usr/bin/env python3
"""Bind numeric constants and RoPE table from read-only V source; never execute V."""
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
internal = root / "runtime/src/runtime_internal.hpp"
header = root / "include/halomesh_kernels.h"
formats = root / "hip/formats.hpp"

def one(path, pattern, name):
    text = path.read_text()
    m = re.search(pattern, text)
    if not m:
        raise ValueError((name, path))
    return m.group(1)

print("// generated from pinned V source by bind.py; read-only")
for name, pat in [
    ("kLayers", r"constexpr int kLayers = (\d+);"),
    ("kHeads", r"constexpr int kHeads = (\d+);"),
    ("kHeadDim", r"constexpr int kHeadDim = (\d+);"),
    ("kRopeDim", r"constexpr int kRopeDim = (\d+);"),
    ("kHeadsPerGroup", r"constexpr int kHeadsPerGroup = (\d+);"),
    ("kWindow", r"constexpr int kWindow = (\d+);"),
    ("kIndexTopK", r"constexpr int kIndexTopK = (\d+);"),
    ("kSpecBatchRows", r"constexpr uint32_t kSpecBatchRows = (\d+);"),
    ("kSpecMaxDrafts", r"constexpr uint32_t kSpecMaxDrafts = (\d+);"),
]:
    print(f"inline constexpr unsigned {name} = {one(internal, pat, name)}u;")
print(f"inline constexpr unsigned kSpecMaxRows = {one(internal, r'constexpr uint32_t kSpecMaxDrafts = (\d+);', 'kSpecMaxDrafts')}u + 1u;")
for name, pat in [
    ("HM_KV_PAGE_BYTES", r"#define HM_KV_PAGE_BYTES (\d+)u"),
    ("HM_CONTEXT_MAX", r"HM_CONTEXT_MAX = (\d+)"),
    ("HM_PAGE_TOKENS", r"HM_PAGE_TOKENS = (\d+)"),
    ("HM_PAGE_ROWS", r"HM_PAGE_ROWS = (\d+)"),
    ("HM_LATENT_BYTES", r"HM_LATENT_BYTES = (\d+)"),
    ("HM_KEY_BYTES", r"HM_KEY_BYTES = (\d+)"),
    ("HM_PAGE_KEY_OFFSET", r"HM_PAGE_KEY_OFFSET = (\d+)"),
    ("HM_WINDOW_BYTES", r"HM_WINDOW_BYTES = (\d+)"),
]:
    print(f"inline constexpr unsigned {name} = {one(header, pat, name)}u;")

text = formats.read_text()
m = re.search(r"float rope_freq\[2\]\[32\] = \{(.*?)\}\};", text, re.S)
if not m:
    raise ValueError("rope_freq table")
nums = re.findall(r"[-+]?\d+\.\d+(?:e[-+]?\d+)?f", m.group(1))
if len(nums) != 64:
    raise ValueError(("rope_freq count", len(nums)))
print("inline constexpr float kRopeFreq[2][32] = {")
for row in range(2):
    vals = nums[row * 32:(row + 1) * 32]
    print("    {" + ", ".join(v[:-1] + "f" for v in vals) + "},")
print("};")
