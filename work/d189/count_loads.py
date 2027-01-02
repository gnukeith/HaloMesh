#!/usr/bin/env python3
"""D189 load/granularity/mask/LDS/peak-state accounting (L1 math on generated
masks, no hardware timing, no real weights).

Counts actual source load expressions in w2_panel_224.hip vs S independent
A139 masked single-token paths over one whole-expert 224-group HMNL v1 record
(N=1536, K=7168). Two granularities:
  * raw expression footprint: each executed warp-level load expression times
    the 32B sectors / 128B lines that single expression touches;
  * unique footprint: unique bytes/sectors/lines in the address range (perfect
    L1/L2 reuse across expressions/blocks), with alignment assumptions stated;
    per-block cold footprint = raw line touches without cross-block reuse.
All model parameters are explicit. Unknowns are printed, not assumed.
"""
from __future__ import annotations

import math

N = 1536
G = 224
K = 7168
TILES = (N + 63) // 64
BLOCK = 256
WAVES = 8
LANES = 32
G_PER_WAVE = G // WAVES
SS = ((N + 127) // 128) * 128
COL_BYTES = (N + 1) // 2
CS = ((COL_BYTES + 127) // 128) * 128
BS = SS + 32 * CS
BODY = G * BS
REC = 128 + BODY
NX = N // 2
SCALE_BYTES = N * G
NIB_BYTES = NX * K
GROUP_BYTES = SS + 32 * CS


def gen_masks(pattern: str, si: int, S: int, g: int, k_live: int):
    masks = [0] * g
    acts = [["dz"] * 32 for _ in range(g)]
    for gi in range(g):
        used = k_live - 32 * gi if gi == g - 1 else 32
        for j in range(min(32, used)):
            live = False
            if pattern == "overlap_identical":
                live = (j + gi) % 2 == 0
            elif pattern == "rolling_overlap":
                live = ((j + 4 * si) & 31) < 20
            elif pattern == "disjoint_full":
                live = (j % S) == si
            elif pattern == "disjoint_sparse":
                live = ((j - 6 * si) & 31) < 4
            elif pattern == "conservative_bits":
                live = (j % 2 == 0) or (j % 8 == 1)
            elif pattern == "preserve_zero_fixture":
                live = (j == 4) if si == 0 else (j > 4 and j % 3 == 0)
            elif pattern == "one_sparse_one_dense":
                live = (j == 1) if si == 0 else (j % 2 == 0)
            else:
                raise ValueError(pattern)
            if live:
                masks[gi] |= 1 << j
                if pattern == "conservative_bits" and j % 8 == 1:
                    acts[gi][j] = "lz"
                elif pattern == "preserve_zero_fixture" and si == 0 and j == 4:
                    acts[gi][j] = "tiny"
                else:
                    acts[gi][j] = "nz"
    return masks, acts


def analyze(pattern: str, S: int, g: int = G, k_live: int | None = None):
    if k_live is None:
        k_live = 32 * g
    all_masks, all_acts = [], []
    for si in range(S):
        m, a = gen_masks(pattern, si, S, g, k_live)
        all_masks.append(m)
        all_acts.append(a)
    union = [0] * g
    for m in all_masks:
        for gi in range(g):
            union[gi] |= m[gi]
    a_s = [sum(bin(w).count("1") for w in m) for m in all_masks]
    a_u = sum(bin(w).count("1") for w in union)
    only1 = shared2 = 0
    forced_cons = preserve_only = preserve_padding = 0
    read_cols = control_read_cols = 0
    ctrl_read_s = [0] * S
    preserve_extra_ctrl = 0
    for gi in range(g):
        used = k_live - 32 * gi if gi == g - 1 else 32
        preserve = [False] * S
        for j in range(32):
            needs, lives = [], []
            for si in range(S):
                act = all_acts[si][gi][j]
                live = bool((all_masks[si][gi] >> j) & 1)
                lives.append(live)
                if act == "tiny":
                    preserve[si] = True
                if preserve[si] and not live:
                    preserve_extra_ctrl += 1
                need = live or preserve[si]
                needs.append(need)
                if need:
                    control_read_cols += 1
                    ctrl_read_s[si] += 1
            cnt = sum(needs)
            live_cnt = sum(lives)
            if cnt:
                read_cols += 1
                if live_cnt == 1:
                    only1 += 1
                elif live_cnt >= 2:
                    shared2 += 1
                all_zero_live = all(
                    (all_acts[si][gi][j] in ("lz", "dz")) and needs[si]
                    for si in range(S)
                ) and any(
                    all_acts[si][gi][j] == "lz" and bool((all_masks[si][gi] >> j) & 1)
                    for si in range(S)
                )
                if all_zero_live:
                    forced_cons += 1
                only_preserve = (
                    any(needs)
                    and not any(lives)
                    and any(preserve)
                )
                if only_preserve:
                    preserve_only += 1
                    if j >= used:
                        preserve_padding += 1
    assert sum(ctrl_read_s) == control_read_cols
    assert read_cols == a_u + preserve_only
    assert only1 + shared2 == a_u
    return dict(
        pattern=pattern, S=S, G=g, K=32 * g, k_live=k_live, A_s=a_s,
        sumA=sum(a_s), A_U=a_u, only1=only1, shared2=shared2,
        read_cols=read_cols, control_read_cols=control_read_cols,
        ctrl_read_s=ctrl_read_s, preserve_extra_ctrl=preserve_extra_ctrl,
        forced_cons=forced_cons, preserve_only=preserve_only,
        preserve_padding=preserve_padding,
    )


def account(r: dict):
    """Per one-expert panel launch load/expression accounting."""
    S = r["S"]
    read_cols = r["read_cols"]
    ctrl_cols = r["control_read_cols"]
    g = r["G"]
    tiles = TILES
    # warp-level load expressions per panel
    p_scale = tiles * g
    p_nib = tiles * read_cols
    p_mask = tiles * S * g          # uniform 4B load per (s,g), one warp each
    p_asc = tiles * S * g
    p_act = tiles * S * g * 32
    p_lds_w = tiles * BLOCK * 2 * S
    p_lds_r = tiles * 64 * 8 * S
    p_y = tiles * 64 * S
    a_scale = tiles * S * g
    a_nib = tiles * ctrl_cols
    a_mask = p_mask
    a_asc = p_asc
    a_act = p_act
    a_lds_w = p_lds_w
    a_lds_r = p_lds_r
    a_y = p_y

    def raw(expr, sec, line):
        return expr * sec * 32, expr * line * 128

    # unique footprint bytes assuming 128B-aligned buffers/bases (contract only
    # requires 4B for masks/asc/act; alignment sensitivity is an exact unknown)
    panel = dict(
        scale_expr=p_scale, scale_lane=p_scale * LANES,
        nib_expr=p_nib, nib_lane=p_nib * LANES,
        mask_expr=p_mask, mask_lane=p_mask * LANES,
        asc_expr=p_asc, asc_lane=p_asc * LANES,
        act_expr=p_act, act_lane=p_act * LANES,
        lds_w=p_lds_w, lds_r=p_lds_r, y_store=p_y,
    )
    panel["scale_raw_sec_B"], panel["scale_raw_line_B"] = raw(p_scale, 2, 1)
    panel["nib_raw_sec_B"], panel["nib_raw_line_B"] = raw(p_nib, 1, 1)
    panel["mask_raw_sec_B"], panel["mask_raw_line_B"] = raw(p_mask, 1, 1)
    panel["asc_raw_sec_B"], panel["asc_raw_line_B"] = raw(p_asc, 1, 1)
    panel["act_raw_sec_B"], panel["act_raw_line_B"] = raw(p_act, 1, 1)
    panel["scale_uniq_B"] = SCALE_BYTES
    panel["scale_uniq_sec_B"] = SCALE_BYTES
    panel["scale_uniq_line_B"] = SCALE_BYTES
    panel["nib_uniq_B"] = NX * read_cols
    panel["nib_uniq_sec_B"] = NX * read_cols
    panel["nib_uniq_line_B"] = 6 * 128 * read_cols  # 6 lines/column
    panel["mask_uniq_B"] = 4 * S * g
    panel["mask_uniq_sec_B"] = 32 * (4 * S * g // 32)
    panel["mask_uniq_line_B"] = 128 * (4 * S * g // 128)
    panel["asc_uniq_B"] = 4 * S * g
    panel["asc_uniq_sec_B"] = 32 * (4 * S * g // 32)
    panel["asc_uniq_line_B"] = 128 * (4 * S * g // 128)
    panel["act_uniq_B"] = 4 * 32 * S * g
    panel["act_uniq_sec_B"] = 32 * (4 * 32 * S * g // 32)
    panel["act_uniq_line_B"] = 128 * (32 * S * g // 32)
    panel["y_uniq_B"] = 4 * S * N
    panel["y_uniq_sec_B"] = 32 * ((4 * S * N + 31) // 32)
    panel["y_uniq_line_B"] = 128 * ((4 * S * N + 127) // 128)

    a139 = dict(
        scale_expr=a_scale, scale_lane=a_scale * LANES,
        nib_expr=a_nib, nib_lane=a_nib * LANES,
        mask_expr=a_mask, mask_lane=a_mask * LANES,
        asc_expr=a_asc, asc_lane=a_asc * LANES,
        act_expr=a_act, act_lane=a_act * LANES,
        lds_w=a_lds_w, lds_r=a_lds_r, y_store=a_y,
    )
    a139["scale_raw_sec_B"], a139["scale_raw_line_B"] = raw(a_scale, 2, 1)
    a139["nib_raw_sec_B"], a139["nib_raw_line_B"] = raw(a_nib, 1, 1)
    a139["mask_raw_sec_B"], a139["mask_raw_line_B"] = raw(a_mask, 1, 1)
    a139["asc_raw_sec_B"], a139["asc_raw_line_B"] = raw(a_asc, 1, 1)
    a139["act_raw_sec_B"], a139["act_raw_line_B"] = raw(a_act, 1, 1)
    # independent A139 token blocks re-read the same scale range per token
    a139["scale_uniq_B"] = SCALE_BYTES
    a139["scale_uniq_sec_B"] = SCALE_BYTES
    a139["scale_uniq_line_B"] = SCALE_BYTES
    a139["nib_uniq_B"] = NX * read_cols  # union of token-needed columns
    a139["nib_uniq_sec_B"] = NX * read_cols
    a139["nib_uniq_line_B"] = 6 * 128 * read_cols
    for k in ("mask", "asc", "act", "y"):
        a139[k + "_uniq_B"] = panel[k + "_uniq_B"]
        a139[k + "_uniq_sec_B"] = panel[k + "_uniq_sec_B"]
        a139[k + "_uniq_line_B"] = panel[k + "_uniq_line_B"]
    return panel, a139


def main() -> None:
    print("D189 L1/L2 load, granularity, mask, LDS and peak-state accounting")
    print("generated synthetic masks only; no device timing; no real weights")
    assert G == 224 and G % WAVES == 0 and G_PER_WAVE == 28
    assert SS == 1536 and COL_BYTES == 768 and CS == 768 and BS == 26112
    assert BODY == 5849088 and REC == 5849216 and GROUP_BYTES == BS
    assert SCALE_BYTES == 344064 and NIB_BYTES == 5505024
    assert SCALE_BYTES + NIB_BYTES == BODY
    print(
        f"geometry N={N} K={K} G={G} tiles={TILES} block={BLOCK} "
        f"ss={SS} col_bytes={COL_BYTES} cs={CS} block_stride={BS} "
        f"body={BODY} record={REC} scale={SCALE_BYTES} nibble={NIB_BYTES} "
        f"groups_per_wave={G_PER_WAVE} idle_wave_slots=0"
    )

    # ------------------------------------------------------------------
    # Mask / need analysis
    # ------------------------------------------------------------------
    print("\n=== mask union / read columns (whole expert G=224 K=7168) ===")
    print(
        "pattern S A_s sumA A_U only1 shared2 ctrl_cols read_cols "
        "ctrl_nib_B panel_nib_B saved_nib_B scale_saved_B dense_waste_B "
        "forced_cons preserve_only preserve_pad"
    )
    results = {}
    patterns = [
        "overlap_identical", "rolling_overlap", "disjoint_full",
        "disjoint_sparse", "conservative_bits", "preserve_zero_fixture",
        "one_sparse_one_dense",
    ]
    for pattern in patterns:
        for S in (2, 4):
            if pattern == "one_sparse_one_dense" and S != 2:
                continue
            if pattern == "disjoint_sparse" and S != 4:
                continue
            r = analyze(pattern, S)
            results[(pattern, S)] = r
            ctrl_nib = NX * r["control_read_cols"]
            panel_nib = NX * r["read_cols"]
            saved_nib = ctrl_nib - panel_nib
            scale_saved = (S - 1) * SCALE_BYTES
            dense_waste = NX * (r["K"] - r["read_cols"])
            assert panel_nib + r["G"] * N == SCALE_BYTES + panel_nib
            assert ctrl_nib - panel_nib == NX * (
                r["control_read_cols"] - r["read_cols"])
            print(
                f"{pattern:22s} {S} {','.join(map(str, r['A_s']))} {r['sumA']} "
                f"{r['A_U']} {r['only1']} {r['shared2']} {r['control_read_cols']} "
                f"{r['read_cols']} {ctrl_nib} {panel_nib} {saved_nib} "
                f"{scale_saved} {dense_waste} {r['forced_cons']} "
                f"{r['preserve_only']} {r['preserve_padding']}"
            )
    # forced-read classes (whole expert full groups + partial last group used=24)
    rc = analyze("conservative_bits", 2)
    rp = analyze("preserve_zero_fixture", 2)
    rtail = analyze("preserve_zero_fixture", 2, g=224, k_live=32 * 223 + 24)
    print(
        "forced-read classes: conservative_live_bits="
        f"{rc['forced_cons']} cols={rc['forced_cons'] * NX} B; "
        f"preserve_zero_only={rp['preserve_only']} cols="
        f"{rp['preserve_only'] * NX} B; preserve_padding_tail="
        f"{rtail['preserve_padding']} cols={rtail['preserve_padding'] * NX} B "
        "(G=224 K_live=7160 last used=24)"
    )
    assert rc["forced_cons"] == 4 * G
    assert rp["preserve_only"] == 18 * G
    assert rtail["preserve_padding"] == 8

    # ------------------------------------------------------------------
    # Actual load expressions and 32/128B granularity
    # ------------------------------------------------------------------
    print("\n=== load expressions per panel launch (24 tiles, S tokens) ===")
    print(
        "Each warp-level expression = one source load across 32 lanes; raw "
        "sector/line bytes count each expression's touched 32B sectors/128B "
        "lines; uniq = unique bytes in address footprint (128B-aligned bases)."
    )
    print(
        "S pattern site panel_expr panel_lane a139_expr a139_lane "
        "warp_req_B raw_sec_B raw_line_B uniq_B uniq_sec_B uniq_line_B "
        "saved_expr saved_raw_line_B"
    )
    key_patterns = [("overlap_identical", 2), ("overlap_identical", 4),
                    ("rolling_overlap", 2), ("rolling_overlap", 4),
                    ("disjoint_full", 2), ("disjoint_full", 4),
                    ("disjoint_sparse", 4), ("conservative_bits", 2),
                    ("preserve_zero_fixture", 2),
                    ("one_sparse_one_dense", 2)]
    sites = [
        ("scale", "scale", 2, 1, 64), ("nib", "nibble", 1, 1, 32),
        ("mask", "mask", 1, 1, 4), ("asc", "asc", 1, 1, 4),
        ("act", "act", 1, 1, 4),
    ]
    for pattern, S in key_patterns:
        r = results[(pattern, S)]
        p, a = account(r)
        for key, site, sec, line, req in sites:
            pe, ae = p[key + "_expr"], a[key + "_expr"]
            pl, al = p[key + "_lane"], a[key + "_lane"]
            rb = pe * req
            rs = p[key + "_raw_sec_B"]
            rl = p[key + "_raw_line_B"]
            ub = p[key + "_uniq_B"]
            us = p[key + "_uniq_sec_B"]
            ul = p[key + "_uniq_line_B"]
            saved_expr = ae - pe
            saved_line = a[key + "_raw_line_B"] - rl
            print(
                f"{S} {pattern:22s} {site:6s} {pe:8d} {pl:9d} {ae:8d} {al:9d} "
                f"{rb:9d} {rs:10d} {rl:11d} {ub:9d} {us:10d} {ul:11d} "
                f"{saved_expr:10d} {saved_line:14d}"
            )

    # Compact sum of warp-level load expressions for key patterns.
    print("\n=== total global load expressions (warp-level) per panel ===")
    print("S pattern panel_expr a139_expr panel_lds_expr a139_lds_expr blocks_panel blocks_a139 barriers_panel barriers_a139")
    for pattern, S in key_patterns:
        r = results[(pattern, S)]
        p, a = account(r)
        pe = p["scale_expr"] + p["nib_expr"] + p["mask_expr"] + p["asc_expr"] + p["act_expr"]
        ae = a["scale_expr"] + a["nib_expr"] + a["mask_expr"] + a["asc_expr"] + a["act_expr"]
        ple = p["lds_w"] + p["lds_r"] + p["y_store"]
        ale = a["lds_w"] + a["lds_r"] + a["y_store"]
        print(
            f"{S} {pattern:22s} {pe:10d} {ae:10d} {ple:14d} {ale:14d} "
            f"{TILES:12d} {TILES * S:10d} {TILES:14d} {TILES * S:12d}"
        )

    # Raw data-path bytes comparison (executed requests, no cache sharing).
    print("\n=== executed data-path bytes per panel (no cross-block sharing) ===")
    print("S pattern panel_B a139_B saved_B panel_scale_B a139_scale_B panel_nib_B a139_nib_B dense_nib_B")
    for pattern, S in key_patterns:
        r = results[(pattern, S)]
        p, a = account(r)
        pb = p["scale_expr"] * 64 + p["nib_expr"] * 32
        ab = a["scale_expr"] * 64 + a["nib_expr"] * 32
        print(
            f"{S} {pattern:22s} {pb:8d} {ab:8d} {ab - pb:8d} "
            f"{p['scale_expr'] * 64:12d} {a['scale_expr'] * 64:12d} "
            f"{p['nib_expr'] * 32:12d} {a['nib_expr'] * 32:12d} {NX * K:12d}"
        )

    # ------------------------------------------------------------------
    # Mask / union / validation overhead
    # ------------------------------------------------------------------
    print("\n=== mask/union/validation overhead per panel ===")
    print(
        "S mask_expr mask_lane mask_uniq_B union_or_lane_source union_or_lane_eff "
        "union_or_warp_source union_or_warp_eff per_token_check_lane_both_arms"
    )
    tgj = TILES * BLOCK * G_PER_WAVE * 32  # thread-group-j lane slots per panel
    assert tgj == 5505024
    for S in (2, 4):
        mask_expr = TILES * S * G
        mask_lane = mask_expr * LANES
        union_src = tgj * S
        union_eff = tgj * (S - 1)
        warp_src = union_src // LANES
        warp_eff = union_eff // LANES
        act_lane = tgj * S  # same total as S controls (per-token-j)
        print(
            f"{S} {mask_expr:9d} {mask_lane:9d} {4 * S * G:10d} {union_src:18d} "
            f"{union_eff:16d} {warp_src:18d} {warp_eff:16d} {act_lane:26d}"
        )
    print(
        "mask loads/validations/act checks/preserve updates/FMA gating per token "
        "equal S controls; only union OR chain is extra: "
        f"source {tgj}*S lane-ops, effective {tgj}*(S-1) lane-ops/panel "
        f"(S=2: {tgj} = {tgj // LANES} warp-instr; S=4: {3 * tgj} = {3 * tgj // LANES} warp-instr)."
    )
    print(
        "No host/W1 precomputed union buffer is needed: panel still needs each "
        "token's mask for per-token FMA gating; a precomputed union array "
        f"({4 * G} B) would add traffic/store without removing per-token mask loads. "
        "e224 W1 bridge writes union_mask[z*G+g] (4*G B per route entry plus "
        "one lane0 store/group); that is single-token dispatch, not this panel."
    )

    # ------------------------------------------------------------------
    # LDS overhead
    # ------------------------------------------------------------------
    print("\n=== LDS partial storage and traffic ===")
    print("S partial_B/block partial_total_B lds_write_B lds_read_B lds_total_B blocks@64KiB blocks@128KiB")
    for S in (1, 2, 4):
        part = 2048 * S
        total_part = TILES * part
        wr = TILES * BLOCK * 2 * S * 4
        rd = TILES * 64 * 8 * S * 4
        print(
            f"{S} {part:14d} {total_part:15d} {wr:12d} {rd:11d} {wr + rd:11d} "
            f"{65536 // part:13d} {131072 // part:14d}"
        )
    print(
        "per-token LDS traffic unchanged (98,304 B/token); panel block uses "
        "4096 B (S=2) / 8192 B (S=4) partial shared memory and one barrier for "
        "all S tokens; A139 uses 2048 B per token block, 24*S blocks/barriers. "
        "LDS bank conflicts for finish col mapping t/2+(t%2)*32 are unknown "
        "until device measurement."
    )

    # ------------------------------------------------------------------
    # Peak live state
    # ------------------------------------------------------------------
    print("\n=== peak live state (per-thread lower bound; actual VGPR unknown) ===")
    print(
        "S accum_fp32 token_live_vals named_live_values "
        "est_regs_lower_bound lds_partial_B"
    )
    for S in (1, 2, 4):
        accum = 10 * S
        # x[S], asc_v[S], m[S], preserve[S], need[S] = 5*S named 32-bit-ish values
        token_live = 5 * S
        live = accum + token_live
        est = live + 8  # ~8 common scalars/address/temp lower bound
        print(f"{S} {accum:10d} {token_live:15d} {live:18d} {est:21d} {2048 * S:13d}")
    print(
        "named live: p[S][2][4]=8S + sum[S][2]=2S accumulators (10S FP32); "
        "x[S]+asc_v[S] (2S FP32), m[S] (S u32), preserve/need (2S bool). "
        "Common scalars/addresses/temporaries ~8+; e224 hipcc diagnostics for "
        "A139 w2<224> measured 36 VGPR/38 SGPR/2048 B LDS/0 spills, dense "
        "control 108 VGPR/4096 B. Panel S=2/S=4 actual VGPR/LDS/spills and "
        "occupancy are unknown until coordinator cross-build; S=4's 40 FP32 "
        "accumulators plus 20 token-live values is the spill-risk gate."
    )

    # ------------------------------------------------------------------
    # Precomputation, pack memory, buffers, block/launch/barrier counts
    # ------------------------------------------------------------------
    print("\n=== precomputation, peak pack memory, buffers ===")
    native_expert = N * (K // 2) + N * (K // 32)
    assert native_expert == 5849088
    peak_pack = native_expert + REC + BS
    print(
        f"native W2 expert bytes={native_expert} (weight {N * (K // 2)} + "
        f"scale {N * (K // 32)}); HMNL record={REC} (header 128 + body {BODY}); "
        f"streaming map scratch(block_stride)={BS}; peak pack resident="
        f"{peak_pack} B (native+record+scratch, if both resident)"
    )
    all_experts = 37 * 512
    layout_all_1rec = all_experts * native_expert + all_experts * 128
    layout_all_3shard = all_experts * native_expert + all_experts * 3 * 128
    assert layout_all_1rec == 110807547904
    assert layout_all_3shard == 110812397568
    print(
        f"all 37 layers x 512 experts={all_experts}: one whole-expert record "
        f"layout={layout_all_1rec} B vs 3-shard(75/75/74)={layout_all_3shard} B; "
        f"header saving={256} B/expert = {256 * all_experts} B (~4.85 MB) "
        "(whole-expert also avoids bit-changing cross-shard reduction)"
    )
    for S in (2, 4):
        mask_B = 4 * S * G
        asc_B = 4 * S * G
        act_B = 4 * 32 * S * G
        y_B = 4 * S * N
        tok_B = mask_B + asc_B + act_B + y_B
        print(
            f"S={S}: token buffers masks={mask_B} asc={asc_B} act={act_B} "
            f"y={y_B} total={tok_B} B (+record {REC} B = {tok_B + REC} B "
            "for one resident expert panel); precomputed union array: none"
        )
    print(
        "preflight: pack computes FNV64 over body 5,849,088 B + CRC32 over 120 B "
        "header; per-launch deep FNV64 revalidation would read 5,849,088 B "
        "(unknown whether cached/required by caller); host pointer/overlap/"
        "rec preflight bytes are O(1) except buffer range checks."
    )

    print("\n=== block / launch / barrier / wave balance ===")
    print("S arm blocks launches_if_batched launches_if_split barriers wave_idle_slots")
    for S in (2, 4):
        print(f"{S} panel {TILES:6d} {1:17d} {1:16d} {TILES:8d} {0:15d}")
        print(f"{S} a139  {TILES * S:6d} {1:17d} {S:16d} {TILES * S:8d} {0:15d}")
    print(
        "e224 A139 grid.y=U_slots can batch S token slots in one launch with "
        "24*S blocks; panel has 24 blocks (grid.y=panels for multiple experts). "
        "Launch-count saving is 0 when A139 is batched grid.y=S and S-1 when "
        "dispatched per token; block/barrier/scale-load saving is S always."
    )
    print(
        "wave balance G=224: groups/wave=[28]*8 idle=0 (rank G=75 had 5 idle "
        "wave-group slots/6.67%, G=74 had 6/8.11%); K-sharding changes bits."
    )

    # ------------------------------------------------------------------
    # Dense control crossover (parametric, no universal threshold)
    # ------------------------------------------------------------------
    print("\n=== dense control crossover (parametric; no universal density) ===")
    BW = 160.0
    density = 0.97
    grid = []
    for S in (2, 4):
        for ov in (0.1, 0.5, 1.0, 2.0):
            for lf in (1.0, 2.0, 4.0):
                ovS = ov * (1.0 + 0.15 * (S - 2))
                thresh = 1.0 - ovS * 1000.0 * BW / (NX * K * lf)
                thresh = max(0.0, thresh)
                saved_us = NX * K * (1.0 - density) * lf / (1000.0 * BW)
                winner = "sparse" if saved_us > ovS else "dense"
                grid.append((S, ov, lf, thresh, winner))
    print(f"S overhead_us line_factor critical_density winner@{density}")
    for S, ov, lf, th, w in grid:
        if ov in (0.5, 1.0, 2.0) and lf in (1.0, 2.0, 4.0):
            print(f"{S} {ov:.2f} {lf:.1f} {th:.4f} {w}")
    win = {(S, ov, lf): w for S, ov, lf, th, w in grid}
    # Same density flips with overhead and physical line factor.
    assert win[(2, 0.5, 1.0)] == "sparse" and win[(2, 2.0, 1.0)] == "dense"
    assert win[(2, 2.0, 2.0)] == "sparse" and win[(4, 1.0, 1.0)] == "dense"
    assert win[(4, 1.0, 2.0)] == "sparse"
    assert len({round(th, 6) for *_, th, _ in grid if 0 < th < 1}) > 10
    print(
        "dense wins at high effective density/overhead/line overfetch; sparse "
        "wins at low union density or when saved scale/nibble loads exceed "
        "union+register/LDS/occupancy cost. Tradeoff is scenario-specific."
    )

    # ------------------------------------------------------------------
    # Exact unknowns / non-claims
    # ------------------------------------------------------------------
    print("\n=== exact unknowns (no hardware/device evidence in D189) ===")
    print(
        "actual gfx1151 VGPR/SGPR/spills/occupancy and LDS bank conflicts; "
        "device FP mode/denorm parity; cross-block 128B line sharing and L2 "
        "reuse of duplicate scale/act reads; real mask sparsity/overlap/preserve "
        "distribution and router ties; token arrival/stagger panel wait; kernel "
        "launch and dispatch overhead; memory bandwidth and clock; native "
        "checkpoint/weights, W1 activation quantization, BF16 W2 output and TP "
        "all-reduce order (unresolved native backend gaps); full model step "
        "timing, TTFT, decode/prefill tok/s, p99, task success."
    )
    print("PASS accounting generated patterns, geometry, 32/128B granularity, mask/LDS/peak state, pack memory, crossover")


if __name__ == "__main__":
    main()
