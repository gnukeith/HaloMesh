#!/usr/bin/env python3
"""E07: compare the v8 loader's expected layout with the sharder's plan."""
import json
import sys

sys.path.insert(0, "/workspace/HaloMesh/work/e07")
sys.path.insert(0, "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/e05")
import geom_model as gm
import shard_model as sm

LOADER = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src/loader.cpp"
BASE = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"

src = open(LOADER).read().splitlines()
wanted = ["wq_a.weight", "wq_b.weight", "wkv.weight", "wo_a.weight", "wo_b.weight",
          "attn_sink", "compressor.wkv.weight", "compressor.wgate.weight",
          "indexer.wq_b.weight", "indexer.wk.weight", "hc_attn_fn", "hc_attn_base",
          "ffn.experts.", "ffn.shared_experts.w2.weight", "attn.wq_a.scale"]
print("=== loader.cpp resolve_layout region (520-700) ===")
for i in range(520, 700):
    line = src[i - 1]
    if any(('is("' + n + '"') in line or ('"' + n + '"') in line for n in wanted):
        for j in range(i, min(i + 5, 700)):
            print("%4d %s" % (j, src[j - 1].strip()[:150]))
        print()

cfg = json.load(open(BASE + "/public/ds-stock-config.json"))
tgt = json.load(open(BASE + "/e05/bundles/target.json"))
table = gm.tensor_table(sorted(tgt["names"]), cfg)


class MetaCkpt:
    def __init__(self, t):
        self.tensors = {
            n: sm.TensorMeta(name=n, dtype=d, stored_shape=tuple(s), source_file="x",
                             source_file_size=0, data_offset=0, header_bytes=0,
                             abs_offset=0, length=gm._prod(s) * gm.DTYPE_BYTES[d])
            for n, (d, s) in t.items()}


plan = sm.build_plan(sm.real_target_spec(), MetaCkpt(table))
print("=== sharder plan, rank 0 ===")
for n in ["embed.weight", "head.weight", "layers.0.attn.wq_a.weight",
          "layers.0.attn.wq_b.weight", "layers.0.attn.wkv.weight",
          "layers.0.attn.wo_a.weight", "layers.0.attn.wo_b.weight",
          "layers.0.attn.attn_sink", "layers.2.attn.compressor.wkv.weight",
          "layers.2.attn.compressor.wgate.weight", "layers.2.attn.indexer.wq_b.weight",
          "layers.2.attn.indexer.wk.weight", "layers.0.hc_attn_fn",
          "layers.0.hc_attn_base", "layers.0.ffn.experts.0.w1.weight",
          "layers.0.ffn.experts.0.w2.weight", "layers.0.ffn.shared_experts.w2.weight",
          "mtp.0.attn.wq_a.scale", "mtp.2.markov_head.embed.weight",
          "mtp.2.markov_head.head.weight", "layers.1.engram.wkv.weight"]:
    if n not in plan.tensors:
        print("%-40s (engram table)" % n)
        continue
    tp = plan.tensors[n]
    print("%-40s %-8s stored=%-16s axis=%-5s rep=%-5s local0=%-14s slices0=%s"
          % (n, tp.dtype, list(tp.stored_shape), tp.axis, tp.replicated,
             list(tp.local_shapes[0]),
             [(s.origin, s.extent) for s in tp.per_rank_slices[0]]))
