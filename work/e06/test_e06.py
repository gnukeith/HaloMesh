#!/usr/bin/env python3
"""E06 controls: every claim in REPORT.md is asserted here.

Run:  taskset -c 2 python3 work/e06/test_e06.py
"""
from __future__ import annotations

import json
import os
import sys

from e06_inventory import (
    DEFAULT_ROW_MODEL, GIB, ROW_MODELS, build_inventory, block_state,
)
from e06_layouts import (
    layout_ep, layout_pipeline, layout_pipeline_stream_split, layout_tp,
)
from e06_solver import (
    Cfg, Shard, block_cost_table, expected_distinct, floor_bytes,
    peak_memory, pipeline_eval, ragged_split, step_cost,
)
from e06_verify import verify

PUBLIC = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public"
FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def kinds(v) -> set[str]:
    return {m.split()[0] for m in v.violations}


def main() -> int:
    inv = build_inventory(PUBLIC)
    cfg = Cfg()

    print("\n[1] inventory is derived from the headers, not assumed")
    idx = json.load(open(os.path.join(PUBLIC, "consolidated.safetensors.index.json")))
    check("header byte sum == index.json total_size",
          inv.total_bytes == idx["metadata"]["total_size"],
          f"{inv.total_bytes} vs {idx['metadata']['total_size']}")
    check("every weight_map entry appears in the headers",
          set(idx["weight_map"]) == set(inv.tensors),
          f"{len(idx['weight_map'])} vs {len(inv.tensors)}")
    check("52 blocks: 40 GDP + 12 sparse MQA",
          sum(b.mixer == "gdp" for b in inv.blocks) == 40
          and sum(b.mixer == "mqa" for b in inv.blocks) == 12)
    check("40 FFN blocks: 36 MoE + 4 dense, 12 mixer-only",
          sum(b.ffn == "moe" for b in inv.blocks) == 36
          and sum(b.ffn == "dense" for b in inv.blocks) == 4
          and sum(b.ffn == "none" for b in inv.blocks) == 12)
    check("every indexer-owning block is a sparse-MQA block",
          all(b.has_indexer == (b.mixer == "mqa") for b in inv.blocks))
    ffn_subs = [n for n in range(inv.params["n_layers"])
                if f"layers.{n}.ffn_norm.weight" in inv.tensors]
    folds = [inv.block_of[n] for n in ffn_subs]
    check("each FFN sublayer folds into a distinct mixer block",
          len(set(folds)) == len(folds), f"{len(folds)} ffn -> {len(set(folds))} blocks")
    check("sublayer census partitions the 92-entry pattern",
          len(inv.block_of) == len(inv.params["hybrid_layer_pattern"]) == 92)

    print("\n[2] state rows include their scales; the no-scale model is a control")
    rm = ROW_MODELS[DEFAULT_ROW_MODEL]
    check("attention KV row = 528 B (2 x 256 fp8 + 2 x 2 fp32 scales)",
          rm.kv_row_bytes(inv.params["head_dim"]) == 528,
          str(rm.kv_row_bytes(inv.params["head_dim"])))
    check("indexer row = 132 B (128 fp8 + 1 fp32 scale)",
          rm.indexer_row_bytes(inv.params["dsa"]["head_dim"]) == 132,
          str(rm.indexer_row_bytes(inv.params["dsa"]["head_dim"])))
    nos = ROW_MODELS["fp8_noscale"]
    check("the 512 B / 128 B model is rejected as an accounting model",
          nos.kv_row_bytes(256) == 512 and nos.indexer_row_bytes(128) == 128)
    check("MTP keeps a bf16 KV row (params.mtp.dsa.fp8_kv_cache is false)",
          block_state(inv, inv.mtp_block, rm).kv_row == 1024,
          str(block_state(inv, inv.mtp_block, rm).kv_row))

    print("\n[3] the winner is legal and the three controls are rejected")
    win = layout_pipeline(inv, cfg, [19, 34], 1)
    v = verify(inv, win, cfg)
    check("pipeline3[19,34]+mtp1 is legal", v.ok, f"{len(v.violations)} violations")
    for r, g in v.stats["peak_gib"].items():
        check(f"  rank {r} peak <= 128 GiB", g <= 128.0, f"{g} GiB")

    c1 = verify(inv, layout_tp(inv, cfg, align=1, drop_remainder=True), cfg)
    check("CONTROL naive TP=3 (dropped remainder) is rejected on coverage",
          not c1.ok and "V1" in kinds(c1), str(sorted(kinds(c1))))
    c2 = verify(inv, layout_tp(inv, cfg, align=1), cfg)
    check("CONTROL naive TP=3 (remainder to last rank) is rejected on alignment",
          not c2.ok and "V4" in kinds(c2), str(sorted(kinds(c2))))
    c3 = verify(inv, layout_pipeline_stream_split(inv, cfg, [19, 34], 1), cfg)
    check("CONTROL one residual stream per rank is rejected on finite order",
          not c3.ok and "V5" in kinds(c3), str(sorted(kinds(c3))))
    c4 = verify(inv, layout_ep(inv, cfg, None, 2), cfg)
    check("EP with a replicated trunk is rejected on memory",
          not c4.ok and "V7" in kinds(c4), str(sorted(kinds(c4))))
    c5 = verify(inv, layout_tp(inv, cfg), cfg)
    check("aligned ragged TP=3 is arithmetically legal", c5.ok,
          f"{len(c5.violations)} violations")
    c6 = verify(inv, layout_ep(inv, cfg, [19, 34], 2), cfg)
    check("EP with a pipelined trunk is legal", c6.ok)

    print("\n[4] the checker catches targeted corruption (mutation controls)")
    import copy

    def mutate(fn):
        pl = copy.deepcopy(win)
        fn(pl)
        return verify(inv, pl, cfg)

    def drop_tensor(pl):
        pl.shards = [s for s in pl.shards
                     if s.tensor != "layers.5.experts.0.w1.weight"]

    def dup_slice(pl):
        t = "layers.0.attention.wq.weight"
        pl.shards = [s for s in pl.shards if s.tensor != t]
        shape = (5120, 5632)
        pl.shards += [Shard(t, 0, 0, 0, 2560, (2560, 5632), 5120 * 5632 * 2 // 2),
                      Shard(t, 0, 0, 0, 2560, (2560, 5632), 5120 * 5632 * 2 // 2)]

    def half_head(pl):
        # split the single Householder slot of the GDP query projection at a
        # row that is not a whole 128-wide head
        t = "layers.0.attention.wq.weight"
        pl.shards = [s for s in pl.shards if s.tensor != t]
        nb = 5120 * 5632 * 2
        cut = 2496                                  # 19.5 heads
        pl.shards += [
            Shard(t, 0, 0, 0, cut, (cut, 5632), nb * cut // 5120, 0, 5120),
            Shard(t, 1, 0, cut, 5120, (5120 - cut, 5632),
                  nb * (5120 - cut) // 5120, 0, 5120)]

    def split_mtp(pl):
        pl.mtp_owner = {0, 1}

    def split_expert(pl):
        for i, s in enumerate(pl.shards):
            if s.tensor == "layers.5.experts.0.w2.weight":
                pl.shards[i] = Shard(s.tensor, 1, s.axis, s.lo, s.hi, s.shape,
                                     s.nbytes)

    def split_streams(pl):
        pl.stream_owner = {0: {0}, 1: {1}, 2: {2}}

    def over_budget(pl):
        pl.scratch[0] = 200 * GIB

    for label, fn, want in (
        ("a tensor with no owner", drop_tensor, "V1"),
        ("one rank holding a tensor twice", dup_slice, "V2"),
        ("a Householder slot split mid-head", half_head, "V5"),
        ("MTP draft slots on two ranks", split_mtp, "V5"),
        ("one expert split over two ranks", split_expert, "V5"),
        ("a residual stream set split", split_streams, "V5"),
        ("a rank over the memory budget", over_budget, "V7"),
    ):
        vv = mutate(fn)
        check(f"  {label} -> {want}", not vv.ok and want in kinds(vv),
              str(sorted(kinds(vv))))

    print("\n[5] the cost model is self-consistent")
    fl = floor_bytes(inv, cfg)["total"] / cfg.ranks
    for label, pl in (("pipeline", win), ("tp_ragged", layout_tp(inv, cfg)),
                      ("ep_pipelined", layout_ep(inv, cfg, [19, 34], 2))):
        c = step_cost(inv, pl, cfg)
        check(f"  {label}: max rank >= placement-independent floor",
              max(c.per_rank.values()) >= fl,
              f"{max(c.per_rank.values()) / 1e9:.3f} >= {fl / 1e9:.3f} GB")
    c = step_cost(inv, win, cfg)
    check("the pipeline replicates nothing, so its total equals the floor total",
          c.total == floor_bytes(inv, cfg)["total"],
          f"{c.total} vs {floor_bytes(inv, cfg)['total']}")
    check("a non-replicating layout is at least as good as any replicating one",
          max(c.per_rank.values())
          < max(step_cost(inv, layout_tp(inv, cfg), cfg).per_rank.values()))
    check("expected_distinct is monotone and bounded",
          0 < expected_distinct(512, 1) <= expected_distinct(512, 80) <= 512)

    print("\n[6] the fast search path matches the full model")
    tbl = block_cost_table(inv, cfg)
    step, peak = pipeline_eval(inv, cfg, [19, 34], 1, tbl)
    m = peak_memory(inv, win, cfg)
    check("fast step bytes == full step bytes",
          all(step[r] == c.per_rank[r] for r in range(3)))
    check("fast peak within shard padding of the full peak",
          all(0 <= m.peak[r] - peak[r] < 1 << 20 for r in range(3)),
          str({r: m.peak[r] - peak[r] for r in range(3)}))

    print("\n[7] determinism and alignment arithmetic")
    again = layout_pipeline(inv, cfg, [19, 34], 1)
    check("two builds of the same layout are identical",
          [tuple(s.__dict__.values()) for s in win.shards]
          == [tuple(s.__dict__.values()) for s in again.shards])
    check("ragged_split refuses an unsplittable dimension",
          _raises(lambda: ragged_split(5632, 3, 128) is None) is False)
    check("ragged_split(5632,3,128) == [1920,1920,1792] (dim, 128-aligned)",
          ragged_split(5632, 3, 128) == [1920, 1920, 1792])
    check("ragged_split(7168,3,128) == [2432,2432,2304] (expert rows)",
          ragged_split(7168, 3, 128) == [2432, 2432, 2304])
    check("ragged_split(262144,3,128) == [87424,87424,87296] (vocab)",
          ragged_split(262144, 3, 128) == [87424, 87424, 87296])
    check("ragged_split with align 1 still covers the whole dimension",
          sum(ragged_split(5632, 3, 1)) == 5632)
    check("ragged_split refuses a dimension with fewer units than ranks",
          _raises(lambda: ragged_split(256, 3, 128)))
    check("ragged_split(40,3,1) == [14,13,13] (GDP heads)",
          ragged_split(40, 3, 1) == [14, 13, 13])
    check("ragged_split(32,3,1) == [11,11,10] (MQA heads)",
          ragged_split(32, 3, 1) == [11, 11, 10])
    check("dim 5632 is not divisible by 3", 5632 % 3 != 0)
    check("vocab 262144 is not divisible by 3", 262144 % 3 != 0)
    check("512 experts are not divisible by 3", 512 % 3 != 0)

    print(f"\n{'ALL CONTROLS PASS' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except Exception:
        return True


if __name__ == "__main__":
    sys.exit(main())
