#!/usr/bin/env python3
"""E07 probe: reconcile public index names, sanitized bundles and index sizing."""
import json, os, re, sys

BASE = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
sys.path.insert(0, BASE + "/e05")
import gate

def load(p):
    with open(BASE + "/" + p) as fh:
        return json.load(fh)

pub = load("public/ds-stock-model.safetensors.index.json")
pub_names = set(pub["weight_map"])
cons = load("public/consolidated.safetensors.index.json")
cons_names = set(cons["weight_map"])

bundles = {}
for fn in sorted(os.listdir(BASE + "/e05/bundles")):
    if fn.endswith(".json"):
        bundles[fn] = load("e05/bundles/" + fn)

print("public ds-stock names:", len(pub_names), "total_size:", pub["metadata"]["total_size"])
print("public consolidated names:", len(cons_names), "total_size:", cons["metadata"]["total_size"])
print()

for fn, b in bundles.items():
    names = b.get("names") or []
    tree = {e["path"]: e for e in (b.get("tree") or [])}
    shards = {p: e["size"] for p, e in tree.items()
              if re.match(r"^model-\d+-of-\d+\.safetensors$", p)}
    meta = (b.get("index_metadata") or {}).get("total_size")
    print("%-32s role=%-8s kind=%-8s names=%6d shards=%2d shard_sum=%s total_size=%s delta=%s"
          % (fn, b.get("role"), b.get("drafter_kind"), len(names), len(shards),
             sum(shards.values()) if shards else None, meta,
             (sum(shards.values()) - meta) if (shards and meta) else None))

print()
print("== stock vs Spellbreak(target) name delta ==")
stock = set(bundles["stock.json"]["names"])
tgt = set(bundles["target.json"]["names"])
print("stock==public ds-stock index names:", stock == pub_names, len(stock))
print("target names:", len(tgt))
only_stock = sorted(stock - tgt)
only_tgt = sorted(tgt - stock)
print("only in stock:", len(only_stock), "only in target:", len(only_tgt))
print("sample only-stock:", only_stock[:6])
print("sample only-target:", only_tgt[:6])
pat = re.compile(r"^layers\.(\d+)\.attn\.(\w+)\.scale$")
from collections import Counter, defaultdict
c = Counter()
layers = defaultdict(set)
for n in only_stock:
    m = pat.match(n)
    if m:
        c[m.group(2)] += 1
        layers[m.group(2)].add(int(m.group(1)))
print("only-stock attention scale counts by projection:", dict(c))
print("layer sets per projection:", {k: sorted(v) for k, v in layers.items()})
print("non-attention only-stock:", [n for n in only_stock if not pat.match(n)][:10])
print("gate classify of only-stock sample:", [gate.classify(n) for n in only_stock[:3]])
print()

print("== scale counts ==")
for label, s in (("public ds-stock", pub_names), ("stock bundle", stock), ("Spellbreak bundle", tgt)):
    sc = [n for n in s if n.endswith(".scale")]
    print("%-20s names=%6d scales=%6d  attn_scales=%5d  expert_scales=%6d"
          % (label, len(s), len(sc),
             len([n for n in sc if ".attn." in n]),
             len([n for n in sc if ".ffn.experts." in n])))
print()

print("== attention scale presence per projection (text layers) ==")
projs = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
for label, s in (("stock", stock), ("Spellbreak", tgt)):
    row = []
    for p in projs:
        have = sum(1 for l in range(40) if "layers.%d.attn.%s.scale" % (l, p) in s)
        row.append("%s=%d/40" % (p, have))
    print("%-12s %s" % (label, " ".join(row)))
print()

print("== engram table tensors present in index ==")
for label, s in (("stock", stock), ("Spellbreak", tgt)):
    tabs = sorted(n for n in s if gate.ENGRAM_TABLE.match(n))
    print(label, len(tabs), tabs[:4])
print()

print("== sections via gate.classify ==")
for label, s in (("stock", stock), ("Spellbreak", tgt)):
    sec = {}
    bad = []
    for n in s:
        k, why = gate.classify(n)
        if k is None:
            bad.append((n, why))
        else:
            sec[k] = sec.get(k, 0) + 1
    print(label, dict(sorted(sec.items())), "rejected:", len(bad), bad[:3])
print()
print("== consolidated (wrong family) classify sample ==")
print([gate.classify(n) for n in sorted(cons_names)[:3]])
