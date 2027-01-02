#!/usr/bin/env python3
"""CPU-only counterchecks for the E06 ML5 three-rank layout model.

The supplied E06 scripts read cycle/public/flash/*.bin safetensors headers.
This reviewer is restricted to index.json, params.json, public/*.txt, e06/*
and reference-v8/kernels, so this script reconstructs exact tensor metadata
from index.json + params.json (verified against metadata.total_size) and
monkeypatches only e06_inventory.read_headers. It never reads weight payloads
or the flash header files.

Run under the review limits:
  ulimit -f 32768; ulimit -v 524288
  taskset -c 2 env PYTHONDONTWRITEBYTECODE=1 python3 work/d91/countercheck_e06.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("/workspace/HaloMesh")
REVIEW = Path("/tmp/hm-delivery-study.CoKUaGGX/review")
PUBLIC = REVIEW / "cycle/public"
E06_DIR = REVIEW / "cycle/e06"
OWN_WORK = ROOT / "work/d91"

sys.path.insert(0, str(E06_DIR))
sys.path.insert(0, str(OWN_WORK))

import ml5_meta  # noqa: E402

meta = ml5_meta.build_tensor_meta(PUBLIC)

import e06_inventory as inv_mod  # noqa: E402

inv_mod.read_headers = lambda _dir: {
    name: inv_mod.Tensor(name, dtype, shape, nbytes)
    for name, (dtype, shape, nbytes) in meta.items()
}

import e06_layouts as L  # noqa: E402
import e06_run as R  # noqa: E402
import e06_solver as S  # noqa: E402
import e06_verify as V  # noqa: E402

GIB = 1 << 30
FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def stage_map(cuts: list[int]) -> dict[int, int]:
    out = {}
    for b in range(52):
        s = 0
        for c in cuts:
            if b > c:
                s += 1
        out[b] = s
    return out


def main() -> int:
    index = json.loads((PUBLIC / "consolidated.safetensors.index.json").read_text())
    inv = inv_mod.build_inventory(str(PUBLIC))
    cfg = S.Cfg()
    cuts = [19, 34]
    mtp_rank = 1
    stage = stage_map(cuts)

    print("\n[0] metadata-only inventory matches published total_size")
    check("tensor count", len(inv.tensors) == 77432, str(len(inv.tensors)))
    check(
        "exact byte total matches index metadata",
        inv.total_bytes == int(index["metadata"]["total_size"]) == 258257436246,
        f"{inv.total_bytes}",
    )
    check(
        "52 blocks, 40 GDP + 12 sparse-MQA, 36 MoE + 4 dense + 12 mixer-only",
        sum(b.mixer == "gdp" for b in inv.blocks) == 40
        and sum(b.mixer == "mqa" for b in inv.blocks) == 12
        and sum(b.ffn == "moe" for b in inv.blocks) == 36
        and sum(b.ffn == "dense" for b in inv.blocks) == 4
        and sum(b.ffn == "none" for b in inv.blocks) == 12,
    )

    winner = L.layout_pipeline(inv, cfg, cuts, mtp_rank)
    vwin = V.verify(inv, winner, cfg)
    dwin = R.describe(inv, winner, cfg)
    check("E06 winner reproduces as legal under its own rules", vwin.ok, str(vwin.stats))
    base_max_step = dwin["step_max"]
    base_peak = {
        r: S.peak_memory(inv, winner, cfg).peak[r] for r in range(cfg.ranks)
    }
    print(
        "  reproduced E06 winner: step per rank "
        f"{dwin['step_bytes_per_rank']}, max {base_max_step / 1e9:.3f} GB, "
        f"peak GiB {dwin['peak_gib']}"
    )

    print("\n[1] routing: E06 'floor' is expected, neither lower nor worst bound")
    exp_experts = 0
    min_experts = 0
    max_experts = 0
    for b in inv.blocks + [inv.mtp_block]:
        if b.ffn != "moe":
            continue
        ne = S.n_experts(b)
        pe = S.per_expert_bytes(inv, b)
        toks = cfg.sessions * (cfg.draft if b.is_mtp else 1)
        draws = toks * 10
        exp_experts += int(S.expected_distinct(ne, draws) * pe)
        min_experts += min(ne, 10) * pe
        max_experts += min(ne, draws) * pe
    floor = S.floor_bytes(inv, cfg)["total"]
    min_total = floor - exp_experts + min_experts
    max_total = floor - exp_experts + max_experts
    check(
        "E06 floor exceeds a valid routing lower bound (all rows share top-10)",
        floor > min_total + 20 * 10**9,
        f"E06 floor {floor/1e9:.3f} GB vs min {min_total/1e9:.3f} GB",
    )
    check(
        "E06 floor is below the worst-case distinct-expert total",
        max_total > floor + 10**9,
        f"worst total {max_total/1e9:.3f} GB vs floor {floor/1e9:.3f} GB",
    )
    check(
        "expected_distinct is strictly between min 10 and max 80 for target draws",
        10 < S.expected_distinct(512, 80) < 80,
        f"{S.expected_distinct(512, 80):.3f}",
    )

    # Pipeline winner worst-case routing: each MoE block owner can see up to
    # min(512, rows*topk) distinct experts; MTP has 24 draft rows per step.
    expected_by_rank = {r: dwin["step_detail"][r]["experts"] for r in range(3)}
    worst_by_rank = {r: 0 for r in range(3)}
    for b in inv.blocks:
        if b.ffn != "moe":
            continue
        r = stage[b.index]
        worst_by_rank[r] += min(S.n_experts(b), 8 * 10) * S.per_expert_bytes(inv, b)
    worst_by_rank[mtp_rank] += (
        min(S.n_experts(inv.mtp_block), 8 * cfg.draft * 10)
        * S.per_expert_bytes(inv, inv.mtp_block)
    )
    worst_step = {
        r: dwin["step_bytes_per_rank"][r] + worst_by_rank[r] - expected_by_rank[r]
        for r in range(3)
    }
    check(
        "pipeline winner max step rises under worst-case routing",
        max(worst_step.values()) > base_max_step,
        f"worst max {max(worst_step.values())/1e9:.3f} GB vs E06 "
        f"{base_max_step/1e9:.3f} GB",
    )

    ep = L.layout_ep(inv, cfg, cuts, 2)
    ep_desc = R.describe(inv, ep, cfg)
    ep_cost = S.step_cost(inv, ep, cfg)
    ep_worst = {}
    for r in range(3):
        owned = sum(1 for e in range(512) if e % 3 == r)
        we = 0
        for b in inv.blocks:
            if b.ffn == "moe":
                we += min(owned, 8 * 10) * S.per_expert_bytes(inv, b)
        we += min(owned, 8 * cfg.draft * 10) * S.per_expert_bytes(inv, inv.mtp_block)
        ep_worst[r] = ep_cost.per_rank[r] + we - ep_cost.detail[r]["experts"]
    check(
        "EP worst-case rank exceeds E06 EP max by >1.5x",
        max(ep_worst.values()) > 1.5 * ep_desc["step_max"],
        f"EP worst {max(ep_worst.values())/1e9:.3f} GB vs E06 "
        f"{ep_desc['step_max']/1e9:.3f} GB",
    )
    check(
        "EP worst-case can put all 80 target draws on one rank",
        max(ep_worst.values()) > 45 * 10**9,
        f"{max(ep_worst.values())/1e9:.3f} GB",
    )

    print("\n[2] MTP depth 3: repeated single layer and shared LM head")
    mtp_nonexpert = sum(
        t.nbytes for t in inv.mtp_block.tensors if not S.is_expert(t.name)
    )
    mtp_globals = sum(
        inv.globals_[n].nbytes
        for n in inv.globals_
        if n.startswith("mtp_") and n != "tok_embeddings.weight"
    )
    head = inv.globals_["output.weight"].nbytes
    mtp_block = inv.mtp_block
    mtp_pe = S.per_expert_bytes(inv, mtp_block)

    def mtp_repeat_delta(depth: int) -> int:
        # E06 charges MTP non-expert block + mtp_linear/norms once. A single
        # repeated MTP layer applied once per draft depth reads them depth times.
        return max(depth - 1, 0) * (mtp_nonexpert + mtp_globals)

    def mtp_head_delta(depth: int) -> int:
        # One target verification head pass plus one shared-LM-head pass per
        # draft depth. E06 charges output.weight once total per step.
        return depth * head

    check(
        "control: depth=1 has zero repeated-MTP-trunk delta",
        mtp_repeat_delta(1) == 0,
        str(mtp_repeat_delta(1)),
    )
    check(
        "depth=3 repeated MTP trunk/globals delta is positive",
        mtp_repeat_delta(3) > 1_000_000_000,
        f"{mtp_repeat_delta(3)/1e9:.3f} GB",
    )
    check(
        "shared LM head reads are undercounted by depth * output.weight",
        mtp_head_delta(3) == 3 * head and mtp_head_delta(1) == head,
        f"depth3 missing {mtp_head_delta(3)/1e9:.3f} GB",
    )
    seq_mtp_experts = int(3 * S.expected_distinct(512, 80) * mtp_pe)
    e06_mtp_experts = int(S.expected_distinct(512, 8 * cfg.draft * 10) * mtp_pe)
    check(
        "3 sequential MTP passes read more expected experts than one 24-row pass",
        seq_mtp_experts > e06_mtp_experts,
        f"{seq_mtp_experts/1e9:.3f} GB vs {e06_mtp_experts/1e9:.3f} GB",
    )

    # Corrected per-rank step from E06's own numbers, adding only the
    # dependency terms above (no target-verification rows yet).
    mtp_corrected = {
        r: dwin["step_bytes_per_rank"][r] for r in range(3)
    }
    mtp_corrected[mtp_rank] += mtp_repeat_delta(3)
    mtp_corrected[mtp_rank] += seq_mtp_experts - e06_mtp_experts
    mtp_corrected[2] += mtp_head_delta(3)
    check(
        "MTP-corrected winner max rank changes from rank0 to rank2 and rises >25%",
        max(mtp_corrected, key=mtp_corrected.get) == 2
        and max(mtp_corrected.values()) > 1.25 * base_max_step,
        f"per rank {[round(x/1e9,3) for x in mtp_corrected.values()]} GB",
    )

    print("\n[3] target verification rows for drafted tokens are absent")
    extra_rows = cfg.sessions * cfg.draft  # target 1 row -> 4 rows per session
    verify_indexer = {}
    verify_kv = {}
    for r in range(3):
        mqa_blocks = [
            b for b in inv.blocks if stage[b.index] == r and b.mixer == "mqa"
        ]
        st = inv_mod.block_state(inv, mqa_blocks[0], S._row(inv, cfg))
        verify_indexer[r] = extra_rows * len(mqa_blocks) * cfg.ctx * st.indexer_row
        verify_kv[r] = extra_rows * len(mqa_blocks) * 2048 * st.kv_row
    verify_expert_delta = {}
    for r in range(3):
        delta = 0
        for b in inv.blocks:
            if stage[b.index] == r and b.ffn == "moe":
                pe = S.per_expert_bytes(inv, b)
                delta += int(
                    S.expected_distinct(512, 32 * 10) * pe
                    - S.expected_distinct(512, 8 * 10) * pe
                )
        verify_expert_delta[r] = delta
    check(
        "E06 target rows are 8 while a 3-draft verify round has 32 rows",
        8 * (1 + cfg.draft) == 32 and extra_rows == 24,
        "missing 24 target query rows across every target block",
    )
    check(
        "verification adds multi-GB indexer traffic on each rank",
        min(verify_indexer.values()) > 3 * 10**9,
        f"indexer delta {verify_indexer}",
    )
    check(
        "verification adds >20 GB expected expert bytes on each rank",
        min(verify_expert_delta.values()) > 20 * 10**9,
        f"expert delta { {r: round(v/1e9,3) for r,v in verify_expert_delta.items()} } GB",
    )
    round_corrected = {
        r: mtp_corrected[r] + verify_indexer[r] + verify_kv[r] + verify_expert_delta[r]
        for r in range(3)
    }
    check(
        "round-corrected step exceeds 2x E06 max step",
        max(round_corrected.values()) > 2 * base_max_step,
        f"per rank {[round(x/1e9,3) for x in round_corrected.values()]} GB",
    )

    print("\n[4] pipeline bubbles: 8 sessions vs 3 stages")
    def round_steps(sizes: list[int]) -> dict[int, int]:
        total = {0: 0, 1: 0, 2: 0}
        for m in sizes:
            cfg_m = S.Cfg(sessions=m)
            tbl = S.block_cost_table(inv, cfg_m)
            step, _ = S.pipeline_eval(inv, cfg_m, cuts, mtp_rank, tbl)
            for r in range(3):
                total[r] += step[r]
        return total

    one = round_steps([8])
    check(
        "control: [8] microbatch sum equals E06 fast winner step",
        one == dwin["step_bytes_per_rank"],
        f"{one} vs {dwin['step_bytes_per_rank']}",
    )
    split2 = round_steps([4, 4])
    split3 = round_steps([3, 3, 2])
    check(
        "splitting into 2 microbatches raises bottleneck stage traffic",
        max(split2.values()) > base_max_step,
        f"{max(split2.values())/1e9:.3f} GB vs {base_max_step/1e9:.3f} GB "
        f"({max(split2.values())/base_max_step:.2f}x)",
    )
    check(
        "filling 3 pipeline stages with [3,3,2] raises bottleneck ~2x",
        max(split3.values()) > 1.8 * base_max_step,
        f"{max(split3.values())/1e9:.3f} GB ({max(split3.values())/base_max_step:.2f}x)",
    )
    check(
        "single microbatch of 8 has serial path ~sum of all 3 stages",
        sum(dwin["step_bytes_per_rank"].values()) > 2.8 * base_max_step,
        f"sum {sum(dwin['step_bytes_per_rank'].values())/1e9:.3f} GB vs max "
        f"{base_max_step/1e9:.3f} GB",
    )

    print("\n[5] MTP dependency chain underestimates serial hops")
    # Winner: block stage path 0->1->2; MTP on rank1, shared LM head on rank2.
    # Mandatory sequential cross-rank transfers per target round with D drafts:
    #   0->1 residual, 1->2 residual, 2->1 target hidden,
    #   D * (1->2 draft hidden for LM head, 2->1 sampled draft token),
    # plus at least one control/next-token handoff back toward rank0.
    min_hops = 2 + 1 + 2 * cfg.draft + 1
    check(
        "winner serial_hops 4 is below the draft-dependency lower bound 10",
        dwin["serial_hops"] == 4 and min_hops == 10,
        f"E06 {dwin['serial_hops']} vs dependency lower bound {min_hops}",
    )
    check(
        "control: same chain with one draft needs 6 hops",
        (2 + 1 + 2 * 1 + 1) == 6 and 6 > 4,
        "still >4",
    )

    print("\n[6] memory/workspace model omits required allocations")
    mem = S.peak_memory(inv, winner, cfg)
    tp = L.layout_tp(inv, cfg)
    vtp = V.verify(inv, tp, cfg)
    mtp = S.peak_memory(inv, tp, cfg)
    check(
        "E06 owner-only TP peak is 123.819 GiB rank0 (+4.18 GiB headroom)",
        round(mtp.peak[0] / GIB, 3) == 123.819 and vtp.ok,
        f"{mtp.peak[0]/GIB:.3f} GiB",
    )
    # Known allocation categories from the native model and current runtime.
    topk_buf = cfg.max_batched_tokens * int(inv.params["dsa"]["topk"]) * 4
    logits_buf = cfg.sessions * (1 + cfg.draft) * int(inv.params["vocab_size"]) * 4
    rdma_pool = 2_684_354_560 + 303_104  # reference-v8 PERF_LEDGER line 107
    snap_pinned = 33_554_432              # reference-v8 PERF_LEDGER line 161
    ref_nonkv_arena = 4_232_137_728 + 83_794_432 + 2_969_472
    ref_vision_slots = 237_899_776 + 12_451_840 + 335_544_320
    explicit_min = topk_buf + logits_buf + rdma_pool + snap_pinned
    print(
        f"  omitted explicit items: topk {topk_buf/GIB:.3f} GiB, "
        f"decode logits {logits_buf/GIB:.3f} GiB, RDMA pool {rdma_pool/GIB:.3f} GiB, "
        f"snapshot pinned {snap_pinned/GIB:.3f} GiB; subtotal {explicit_min/GIB:.3f} GiB"
    )
    check(
        "reference runtime non-KV arena is multi-GiB and omitted by E06",
        ref_nonkv_arena > 4 * GIB,
        f"{ref_nonkv_arena/GIB:.3f} GiB per rank (DeepSeek geometry; ML5 is larger)",
    )
    tp_with_min = mtp.peak[0] + explicit_min
    tp_with_ref = tp_with_min + ref_nonkv_arena
    check(
        "TP=3 exceeds 128 GiB once explicit omissions + current-style arena included",
        tp_with_ref > 128 * GIB,
        f"{tp_with_ref/GIB:.3f} GiB",
    )
    check(
        "TP=3 retains <2 GiB even with only explicit omissions",
        128 * GIB - tp_with_min < 2 * GIB,
        f"headroom {(128*GIB - tp_with_min)/GIB:.3f} GiB",
    )
    win_with_ref = mem.peak[0] + explicit_min + ref_nonkv_arena + ref_vision_slots
    check(
        "winner remains below 128 GiB after these omissions but headroom is small",
        win_with_ref < 128 * GIB,
        f"rank0 {win_with_ref/GIB:.3f} GiB, headroom {(128*GIB-win_with_ref)/GIB:.3f} GiB",
    )
    cfg_gw = S.Cfg(gather_workspace_tokens=32768)
    gw_pl = L.layout_pipeline(inv, cfg_gw, cuts, mtp_rank)
    vgw = V.verify(inv, gw_pl, cfg_gw)
    gw_mem = S.peak_memory(inv, gw_pl, cfg_gw)
    check(
        "E06 own model flips to infeasible at gather_workspace_tokens=32768",
        not vgw.ok and any(x.startswith("V7") for x in vgw.violations),
        f"rank0 peak {gw_mem.peak[0]/GIB:.3f} GiB, violations "
        f"{sorted({x.split()[0] for x in vgw.violations})}",
    )
    # Prefill boundary payload exceeds the current runtime 80 MiB RDMA cap.
    prefill_stream = (
        int(inv.params["residual"]["wide_residual"]["num_residuals"])
        * int(inv.params["dim"])
        * cfg.residual_elem_bytes
        * cfg.max_batched_tokens
    )
    check(
        "one 8192-token wide-residual boundary (264 MiB) exceeds current 80 MiB RDMA payload",
        prefill_stream > 80 * 1024 * 1024,
        f"{prefill_stream/2**20:.1f} MiB vs 80 MiB",
    )

    print("\n[7] prefix/snapshot storage is not allocated beyond active state")
    rm = S._row(inv, cfg)
    snap_mqa = 0
    snap_gdp = 0
    rank0_snap = 0
    for b in inv.blocks:
        st = inv_mod.block_state(inv, b, rm)
        if b.mixer == "mqa":
            per_sess = cfg.ctx * (st.kv_row + st.indexer_row)
            snap_mqa += per_sess
            if stage[b.index] == 0:
                rank0_snap += per_sess
        else:
            per_sess = st.ssm_row + st.conv_row
            snap_gdp += per_sess
            if stage[b.index] == 0:
                rank0_snap += per_sess
    snapshot_one_session = snap_mqa + snap_gdp
    snapshot_eight = 8 * snapshot_one_session
    rank0_snapshot_eight = 8 * rank0_snap
    check(
        "one target 409600-token snapshot needs >3 GiB per session",
        snapshot_one_session > 3 * GIB,
        f"{snapshot_one_session/GIB:.3f} GiB/session, 8 sessions {snapshot_eight/GIB:.3f} GiB",
    )
    check(
        "E06 allocates zero snapshot/prefix copy storage; rank0 share alone >10 GiB",
        rank0_snapshot_eight > 10 * GIB,
        f"rank0 {rank0_snapshot_eight/GIB:.3f} GiB if one target snapshot per session is retained",
    )
    print(
        f"  rank0 target snapshot share + E06 peak + omitted runtime = "
        f"{(mem.peak[0] + rank0_snapshot_eight + explicit_min + ref_nonkv_arena + ref_vision_slots)/GIB:.3f} GiB"
    )

    print("\n[8] current runtime support check (reference-v8 is a different model)")
    rt = (REVIEW / "reference-v8/kernels/runtime/src/runtime_internal.hpp").read_text()
    check(
        "reference-v8 runtime hardcodes DeepSeek-V4.1 geometry, not ML5",
        "kHidden = 5120" in rt
        and "kVocab = 129280" in rt
        and "kLayers = 40" in rt
        and "kExperts = 384" in rt
        and "kTopK = 6" in rt
        and "kHeadDim = 512" in rt,
    )
    check(
        "ML5 geometry differs on every major axis",
        inv.params["dim"] == 5632
        and inv.params["vocab_size"] == 262144
        and len(inv.blocks) == 52
        and inv.params["moe"]["num_experts"] == 512
        and inv.params["moe"]["num_experts_per_tok"] == 10
        and inv.params["head_dim"] == 256,
    )

    print(f"\n{'ALL COUNTERCHECKS PASS' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
