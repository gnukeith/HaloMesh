#!/usr/bin/env python3
"""E07 byte accounting: Spellbreak (target) vs stock, weights-free."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom_model as gm

BASE = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
cfg = json.load(open(BASE + "/public/ds-stock-config.json"))
pub = json.load(open(BASE + "/public/ds-stock-model.safetensors.index.json"))
stock_names = sorted(pub["weight_map"])
tgt = json.load(open(BASE + "/e05/bundles/target.json"))
tgt_names = sorted(tgt["names"])
stock_bundle = json.load(open(BASE + "/e05/bundles/stock.json"))

def shard_sum(bundle):
    tree = {e["path"]: e for e in (bundle.get("tree") or [])}
    return sum(e["size"] for p, e in tree.items()
               if re.match(r"^model-\d+-of-\d+\.safetensors$", p))

ts = gm.tensor_table(stock_names, cfg)
tt = gm.tensor_table(tgt_names, cfg)
bs, bt = gm.payload_bytes(ts), gm.payload_bytes(tt)
ss, st = shard_sum(stock_bundle), shard_sum(tgt)

print("names: stock=%d Spellbreak=%d" % (len(stock_names), len(tgt_names)))
print("model payload bytes  stock      : %d" % bs)
print("published total_size stock      : %d" % pub["metadata"]["total_size"])
print("model - published               : %d" % (bs - pub["metadata"]["total_size"]))
print()
print("model payload bytes  Spellbreak : %d" % bt)
print("stock  tree shard sum           : %d" % ss)
print("target tree shard sum           : %d" % st)
print("stock  shard_sum - model        : %d" % (ss - bs))
print("target shard_sum - model        : %d" % (st - bt))
print("model delta Spellbreak-stock    : %d" % (bt - bs))
print("declared total_size (both)      : %d" % tgt["index_metadata"]["total_size"])
print("target declared - model         : %d" % (tgt["index_metadata"]["total_size"] - bt))
print()
print("per family bytes:")
fs, ft = gm.per_family_bytes(ts), gm.per_family_bytes(tt)
for k in sorted(set(fs) | set(ft)):
    print("   %-18s stock=%16d  spellbreak=%16d  delta=%14d"
          % (k, fs.get(k, 0), ft.get(k, 0), ft.get(k, 0) - fs.get(k, 0)))
print()
dropped = sorted(set(ts) - set(tt))
print("names dropped by Spellbreak     : %d" % len(dropped))
dbytes = sum(gm._prod(ts[n][1]) * gm.DTYPE_BYTES[ts[n][0]] for n in dropped)
stock_set, tgt_set = set(stock_names), set(tgt_names)
promoted = [n for n in sorted(tt)
            if n.endswith(".weight")
            and n[:-len(".weight")] + ".scale" in stock_set
            and n[:-len(".weight")] + ".scale" not in tgt_set]
pb = sum(gm._prod(tt[n][1]) * gm.DTYPE_BYTES[tt[n][0]] for n in promoted)
sb = sum(gm._prod(ts[n][1]) * gm.DTYPE_BYTES[ts[n][0]] for n in promoted)
print("promoted weights (BF16, no scale): %d" % len(promoted))
print("promoted bytes Spellbreak/stock  : %d / %d  delta %d" % (pb, sb, pb - sb))
print("dropped scale bytes              : %d" % dbytes)
print("promotion delta - dropped scales : %d" % ((pb - sb) - dbytes))
print("model delta                      : %d" % (bt - bs))
print()
print("dtype census (Spellbreak):")
cen = {}
for n, (d, s) in tt.items():
    cen[d] = cen.get(d, 0) + 1
for d, c in sorted(cen.items()):
    print("   %-10s %6d tensors" % (d, c))
