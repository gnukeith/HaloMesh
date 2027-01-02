#!/usr/bin/env python3
"""Read only the JSON metadata headers of the 13 pinned P/flash shards."""
import glob
import json
import os
import re
import struct
import sys

P = sys.argv[1] if len(sys.argv) > 1 else (
    "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public/flash")
files = sorted(glob.glob(os.path.join(P, "*-header.bin")))
names = {}
for path in files:
    with open(path, "rb") as f:
        head = f.read(8)
        n = struct.unpack("<Q", head)[0]
        blob = f.read(n)
    h = json.loads(blob.decode("utf-8"))
    for k, v in h.items():
        if k != "__metadata__":
            names[k] = v

print("headers", len(files), "tensors", len(names))
pat = re.compile(r"(reader\.read_logit|writer\.write_logit|discount\.retention_logit|"
                 r"wide_residual_readout\.read_logit|"
                 r"(attention_norm|ffn_norm|shortcut_moe_pre_norm)\.weight$|"
                 r"routed_expert_norm\.weight$)")
sites = {}
for k, v in names.items():
    m = pat.search(k)
    if m:
        site = re.sub(r"^layers\.\d+\.", "layers.N.", k)
        sites.setdefault(site, set()).add((v.get("dtype"), tuple(v.get("shape"))))
for k in sorted(sites):
    for d, s in sorted(sites[k]):
        print(k, d, list(s))
