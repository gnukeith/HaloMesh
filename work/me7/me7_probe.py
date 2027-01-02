#!/usr/bin/env python3
"""me7 header evidence: what the published container says about the tensors this
lane's transition touches.  Header bytes only; never a payload byte.

  me7_probe.py layers  <header-dir> <lo> <hi>
  me7_probe.py pattern <header-dir> <params.json>
  me7_probe.py stage   <header-dir> <layer>
"""
import glob
import json
import os
import struct
import sys

KEYS = ("attention.wo.weight", "attention.wq.weight", "attention.o_norm.weight",
        "attention_norm.weight", "ffn_norm.weight", "gate.weight",
        "shared_experts.w1.weight", "routed_expert_up_proj.weight",
        "attention_connection.reader.read_logit", "attention_connection.writer.write_logit",
        "attention_connection.writer.discount.retention_logit",
        "ffn_connection.reader.read_logit", "ffn.ffn.w1.weight", "experts.0.w1.weight")


def load_headers(d):
    heads = {}
    for path in sorted(glob.glob(os.path.join(d, "*-header.bin"))):
        with open(path, "rb") as fh:
            blob = fh.read()
        hlen = struct.unpack_from("<Q", blob, 0)[0]
        head = json.loads(blob[8:8 + hlen].decode("utf-8"))
        for name, info in head.items():
            if name != "__metadata__":
                heads[name] = (info["dtype"], tuple(info["shape"]))
    return heads


def cmd_layers(d, lo, hi):
    heads = load_headers(d)
    print("%-6s %s" % ("layer", "  ".join("%-24s" % k for k in KEYS)))
    for L in range(lo, hi + 1):
        cells = []
        for k in KEYS:
            name = "layers.%d.%s" % (L, k)
            if name in heads:
                dt, sh = heads[name]
                cells.append("%s %s" % (dt, "x".join(str(s) for s in sh)))
            else:
                cells.append("-")
        print("%-6d %s" % (L, "  ".join("%-24s" % c for c in cells)))
    idx = sorted({int(n.split(".")[1]) for n in heads
                  if n.startswith("layers.") and n.split(".")[1].isdigit()})
    print("")
    print("published tensors %d, layer prefixes %d (min %d max %d)"
          % (len(heads), len(idx), idx[0], idx[-1]))
    return 0


def e09_groups(pattern):
    out, i, n = [], 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c in "M*":
            m = 2 if (i + 1 < n and pattern[i + 1] == "E") else 1
            out.append((i, c, m == 2))
            i += m
        elif c == "-":
            out.append((i, c, False))
            i += 1
        else:
            raise SystemExit("pattern position %d is %r with no preceding mixer" % (i, c))
    return out


def published_layers(heads):
    idx = sorted({int(n.split(".")[1]) for n in heads
                  if n.startswith("layers.") and n.split(".")[1].isdigit()})
    out = {}
    for L in idx:
        p = "layers.%d." % L
        wo = heads.get(p + "attention.wo.weight")
        if wo and wo[1][1] == 2560:
            kind = "M"
        elif wo and wo[1][1] == 8192:
            kind = "*"
        elif p + "ffn.ffn.w1.weight" in heads:
            kind = "-"
        else:
            kind = "?"
        out[L] = (kind, (p + "gate.weight") in heads)
    return out


def cmd_pattern(d, params_path):
    heads = load_headers(d)
    pattern = json.load(open(params_path))["hybrid_layer_pattern"]
    groups = e09_groups(pattern)
    pub = published_layers(heads)
    gmap = {g[0]: (g[1], g[2]) for g in groups}
    bad = 0
    for i in sorted(set(gmap) | set(pub)):
        a, b = gmap.get(i), pub.get(i)
        ok = a is not None and b is not None and a[0] == b[0] and a[1] == b[1]
        if not ok:
            bad += 1
            print("position %d: E09 %s published %s" % (i, a, b))
    print("params.json pattern length %d, E09 groups %d, published layer prefixes %d"
          % (len(pattern), len(groups), len(pub)))
    print("disagreeing positions: %d of %d" % (bad, len(set(gmap) | set(pub))))
    return 0


def cmd_stage(d, layer):
    heads = load_headers(d)
    p = "layers.%d." % layer
    names = sorted(n for n in heads if n.startswith(p))
    want = [n for n in names if any(k in n for k in
                                    ("attention.wo.weight", "attention.o_norm.weight",
                                     "attention_connection.", "ffn_connection.",
                                     "ffn_norm.weight", "gate.weight"))]
    print("published descriptors for the transition at layer %d" % layer)
    for n in want:
        dt, sh = heads[n]
        print("  %-62s %-6s %s" % (n, dt, "x".join(str(s) for s in sh)))
    print("")
    first_gdp_moe = None
    for L in sorted({int(n.split(".")[1]) for n in heads
                     if n.startswith("layers.") and n.split(".")[1].isdigit()}):
        q = "layers.%d." % L
        wo = heads.get(q + "attention.wo.weight")
        if wo and wo[1][1] == 2560 and (q + "gate.weight") in heads:
            first_gdp_moe = L
            break
    print("first published layer with a GDP mixer and a routed sublayer: %s" % first_gdp_moe)
    return 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    mode = sys.argv[1]
    if mode == "layers":
        return cmd_layers(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if mode == "pattern":
        return cmd_pattern(sys.argv[2], sys.argv[3])
    if mode == "stage":
        return cmd_stage(sys.argv[2], int(sys.argv[3]))
    print("unknown mode %s" % mode)
    return 2


if __name__ == "__main__":
    sys.exit(main())
