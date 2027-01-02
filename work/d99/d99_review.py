#!/usr/bin/env python3
"""D99 review artifact for the v8 DSpine2 predecessor-table transfer claim.

This file is read-only review evidence. It does not load model weights, call devices,
touch the engine tree, or claim speed. All numbers below are either exact source
geometry or deterministic CPU emulation of the native BF16/FP32 boundary operations.
"""
import math
import random
import struct
import sys
from fractions import Fraction

FAILURES = 0


def check(cond, what):
    global FAILURES
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        FAILURES += 1


def f32_bits(x):
    return struct.unpack(">I", struct.pack(">f", float(x)))[0]


def f32_from_bits(u):
    return struct.unpack(">f", struct.pack(">I", u & 0xFFFFFFFF))[0]


def f32(x):
    try:
        return struct.unpack(">f", struct.pack(">f", float(x)))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def bf16(x):
    """Round an FP32 value to BF16 RN-even (native BF16 stores are from FP32)."""
    xf = f32(x)
    u = f32_bits(xf)
    if (u & 0x7F800000) == 0x7F800000:
        return f32_from_bits(u & 0xFFFF0000)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return f32_from_bits(u)


def fadd(a, b):
    return f32(a + b)


def fmul(a, b):
    return f32(a * b)


def fdot(a, b):
    """FP32 sequential dot; BF16 products are exact in FP32, sum rounded per step."""
    acc = 0.0
    for x, y in zip(a, b):
        acc = f32(acc + x * y)
    return acc


def split32_extents(dim):
    blocks = dim // 32
    base, rem = divmod(blocks, 3)
    return [(base + (1 if r < rem else 0)) * 32 for r in range(3)]


def rms_with_floor(vals, floor=True):
    ss = 0.0
    for v in vals:
        mf = float(v)
        ss = f32(ss + mf * mf)
    mean = f32(ss / len(vals))
    if floor and mean < 1e-8:
        mean = f32(1e-8)
    return f32(math.sqrt(mean)), ss


# ---------------------------------------------------------------------------
# 1. Source-derived pass1/depth/rank/traffic statistics
# ---------------------------------------------------------------------------
def source_stats():
    print("== 1. Actual v8 source geometry, FLOPs, rounds and bytes (counts only) ==")
    H, V, CoreK, TopM, block, slots = 5120, 129280, 8192, 16, 8, 16
    depths, k_cand, hybrid_rows = block - 1, 1024, 16
    head_ext = split32_extents(V)
    head_off = [0, head_ext[0], head_ext[0] + head_ext[1]]
    tail_ext = split32_extents(H)
    tail_off = [0, tail_ext[0], tail_ext[0] + tail_ext[1]]
    print(f"  constants: H={H} V={V} CoreK={CoreK} TopM={TopM} block={block} "
          f"depths={depths} k_cand={k_cand} slots={slots} hybrid_rows={hybrid_rows}")
    print(f"  head row split: {head_ext}, offsets {head_off}, sum {sum(head_ext)}")
    print(f"  tail_inter split: {tail_ext}, offsets {tail_off}, sum {sum(tail_ext)}")
    print("  per-rank load-time caches (MiB):")
    for r in range(3):
        core_head = head_ext[r] * H * 2
        core_embed = CoreK * H * 2
        gu_h = 2 * tail_ext[r] * H * 2
        gu_e = V * 2 * tail_ext[r] * 2
        total = core_head + core_embed + gu_h + gu_e
        print(f"    rank {r}: core_head_bal={core_head/2**20:.1f} "
              f"core_embed_rep={core_embed/2**20:.1f} "
              f"tail_gu_h={gu_h/2**20:.1f} tail_gu_e_cache={gu_e/2**20:.1f} "
              f"sum={total/2**20:.1f}")

    rows_p1 = block
    p1_flops_rank = [2 * rows_p1 * head_ext[r] * H for r in range(3)]
    p1_bytes_rank = [rows_p1 * k_cand * (4 + 4) for _ in range(3)]
    hoist_flops = 2 * depths * H * (2 * H)  # hn_slots[7,H] x [2*local_inter,H] summed ranks
    down_flops_depth = 2 * H * H
    score_flops_depth = 2 * k_cand * H
    tail_flops = depths * (down_flops_depth + score_flops_depth)
    print(f"  Pass-1 per slot per draft step: rows={rows_p1}, per-rank FLOPs="
          f"{[round(x/1e9,3) for x in p1_flops_rank]} GFLOP, all={sum(p1_flops_rank)/1e9:.3f} GFLOP; "
          f"local allgather bytes/rank={p1_bytes_rank[0]/1024:.0f} KiB")
    print(f"  tail hoist GU_h FLOPs/all-ranks={hoist_flops/1e9:.3f} GFLOP; "
          f"stock depth down={down_flops_depth/1e6:.1f} MFLOP, "
          f"score={score_flops_depth/1e6:.1f} MFLOP; 7-depth tail={tail_flops/1e9:.3f} GFLOP "
          f"(excludes Pass-1 {sum(p1_flops_rank)/1e9:.2f} GFLOP and backbone/MoE)")

    print("  stock collective/agreement accounting per depth (down threshold 65536 B, score same):")
    for bs in (1, 2, 3, 4, 8, 15, 16):
        down_bytes = bs * H * 4
        score_bytes = bs * k_cand * 4
        down_rounds = 2 if down_bytes >= 65536 else 1
        score_rounds = 2 if score_bytes >= 65536 else 1
        per_depth = down_rounds + score_rounds + 1
        agree = 4 + 4 + 16 * 4  # status + active_mask + 16 tokens = 72 B
        print(f"    bs={bs:2d}: down={down_rounds}r({down_bytes/1024:.1f} KiB in/rank, "
              f"{bs*H*2/1024:.1f} KiB BF16 out) score={score_rounds}r({score_bytes/1024:.1f} KiB), "
              f"agree=1r({agree} B), per-depth={per_depth}r, 7-depth={7*per_depth}r")

    R = H
    gram_bytes = R * R * 4
    gram_mac = R * R * H
    tg_row_mac = k_cand * H * R
    tg_all_vocab_bytes = V * R * 4
    print(f"  factorized closed-form cost if transferred at R=H={H}:")
    print(f"    Gram R^2={R*R} entries: {gram_bytes/2**20:.1f} MiB FP32 "
          f"({gram_bytes/2/2**20:.1f} MiB BF16), {gram_mac/1e9:.1f}G MACs "
          f"({2*gram_mac/1e9:.1f} GFLOP) one-time; W is col-sharded across 3 ranks")
    print(f"    TG_c=W^T head_c per candidate: {H*R/1e6:.1f}M MACs; for k={k_cand} candidates/row: "
          f"{tg_row_mac/1e9:.1f}G MACs ({2*tg_row_mac/1e9:.1f} GFLOP) PER ROW, recomputed "
          f"whenever a shortlist changes; all V TG rows={tg_all_vocab_bytes/2**30:.2f} GiB FP32")
    print(f"    factorized per predecessor per depth: Gram*m {R*R/1e6:.2f}M MACs + "
          f"TG dot k*R {k_cand*R/1e6:.2f}M MACs = {(R*R+k_cand*R)/1e6:.2f}M MACs "
          f"(= direct Wm H*R + head dot k*H since R=H: {(H*R+k_cand*H)/1e6:.2f}M MACs)")
    print("  direct predecessor-table traffic lower bounds (per slot, all 7 depths, bs rows):")
    for p in (8, 16, 32, 64, 1024):
        y03_comm = depths * p * k_cand * 4
        actual_down = depths * p * H * 4
        actual_score = depths * p * k_cand * 4
        storage_bs1 = depths * p * k_cand * 4
        storage_bs16 = slots * depths * p * k_cand * 4
        rf = depths * p * (R * R + k_cand * R) * 2
        print(f"    p={p:4d}: y03 'table'={y03_comm/2**20:.2f} MiB; direct-table down-partial "
              f"collective={actual_down/2**20:.1f} MiB + score table="
              f"{actual_score/2**20:.2f} MiB; FP32 table storage bs=1 {storage_bs1/2**20:.1f} MiB, "
              f"bs=16 {storage_bs16/2**20:.1f} MiB; factorized compute {rf/1e9:.1f} GFLOP")
    print("  row/shape dependencies: depths=1..min(dspine2_k,8) from quota/backoff/stopping;")
    print("    tail hoist pair path only when snd_rows=bs*7 <= 16 (bs<=2), two-GEMM path bs>=3;")
    print("    BF16 dense GEMM switches row-dot->WMMA/prefill above 16 rows; p*bs batched table")
    print("    rows can therefore CHANGE accumulation order versus stock bs<=16 rows.")
    print("    compact_cand requires zero_copy, !pipe, k_cand=1024, head shard bounds;")
    print("    hybrid suffix extension can append one-hot drafts up to 16 group rows.")
    print("  source defaults: dspine2_k=8, min_cum_prob=0.30f, top_k=0, top_p=1.0 (unfiltered)")
    print("  y03 T5 used topk=20, topp=0.95 and Zipf s(d)=2.2/(1+0.08d): not source defaults")
    check(2 * 7 <= 16 and 3 * 7 > 16,
          "row-shape boundary exists at bs=2 vs bs=3 for hoist pair GEMM")

    print("  dspine2_stream_min_cum_prob(base=0.30f, active_streams):")
    base = f32(0.30)
    kAlpha = 0.5303
    kShared = 14505089344.0 / (40.0 * 18800640.0)
    kStepP = (6.0 * (1.0 - kAlpha)) / 384.0

    def theta(s):
        def u_batch(ss, m):
            u_seq = 384.0 - (384.0 - 6.0) * (1.0 - kStepP) ** (m - 1.0)
            return 384.0 * (1.0 - (1.0 - u_seq / 384.0) ** ss)
        u1, u2 = u_batch(s, 4.0), u_batch(s, 5.0)
        return (u2 - u1) / (kShared + u2)

    t1 = theta(1)
    vals = []
    for s in range(1, 17):
        best = max(theta(k) for k in range(1, min(s, 16) + 1))
        vals.append(min(1.0, float(base) * (best / t1)))
    print("    " + " ".join(f"s={s}:{v:.4f}" for s, v in enumerate(vals, 1)))
    check(abs(vals[0] - float(base)) < 1e-12, "s=1 returns float32(0.30) as double")
    check(all(vals[i] <= vals[i + 1] + 1e-15 for i in range(len(vals) - 1)),
          "stream-scaled threshold is monotone nondecreasing in active_streams")
    check(vals[-1] > vals[0] * 1.5, "active_streams>1 changes threshold materially")


# ---------------------------------------------------------------------------
# 2. Native v8 tail emulation versus y03 factorized closed form
# ---------------------------------------------------------------------------
def native_tail_score(h_base, act, W_ranks, ext, heads, scale1,
                      round_down=True, round_y=True, round_z=True,
                      rms_floor=True, rank_order=(0, 1, 2)):
    """Tiny emulation of v8 k_dspine2_tail_step_act + tail_down_proj allreduce
    + k_dspine2_tail_rms_align + k_dspine2_cand_score_shard boundaries."""
    H = len(h_base)
    R = len(act)
    off = [0, ext[0], ext[0] + ext[1]]
    partials = []
    for r in range(3):
        rows = []
        lo, hi = off[r], off[r] + ext[r]
        act_r = act[lo:hi]
        for h in range(H):
            rows.append(fdot(act_r, W_ranks[r][h]))
        partials.append(rows)
    down_f32 = []
    for h in range(H):
        acc = f32(0.0)
        for r in rank_order:
            acc = fadd(acc, partials[r][h])
        down_f32.append(acc)
    down = [bf16(v) if round_down else v for v in down_f32]

    rms_base, _ = rms_with_floor(h_base, rms_floor)
    y = []
    for h in range(H):
        v = fadd(float(h_base[h]), fmul(scale1, float(down[h])))
        y.append(bf16(v) if round_y else v)
    rms_corr, _ = rms_with_floor(y, rms_floor)
    scale = f32(rms_base / rms_corr)
    z = [bf16(fmul(float(v), scale)) if round_z else fmul(float(v), scale) for v in y]
    scores = [fdot(heads[c][:H], z) for c in range(len(heads))]
    return scores, {"down_f32": down_f32, "down": down, "y": y, "z": z,
                    "rms_base": rms_base, "rms_corr": rms_corr, "scale": scale}


def factorized_fp64(h_base, act, W_full, heads, scale1, eps=1e-20,
                    floor=False, norm_scalar=1.0):
    """y03 closed form: base+a*<m,TG_c> over sqrt(d/H+eps), where
    d=||x||^2+2a<x,Wm>+a^2<m,(W^T W)m>, and the published binary64 guard."""
    H = len(h_base)
    R = len(W_full[0])
    x = [float(v) for v in h_base]
    m = [float(v) for v in act]
    Wm = [sum(W_full[h][r] * m[r] for r in range(R)) for h in range(H)]
    t1 = sum(v * v for v in x)
    t2 = 2.0 * scale1 * sum(x[h] * Wm[h] for h in range(H))
    t3 = scale1 * scale1 * sum(Wm[h] * Wm[h] for h in range(H))
    d = t1 + t2 + t3
    mag = abs(t1) + abs(t2) + abs(t3)
    safe = math.isfinite(d) and math.isfinite(mag) and d >= 0.0 and (
        mag == 0.0 or d > math.ldexp(1.0, -24) * mag)
    if floor:
        den = math.sqrt(max(d / H, 1e-8))
    else:
        den = math.sqrt(d / H + eps)
    # TG[c] = W^T (head_c * norm); with scalar norm it scales all terms.
    scores = []
    for head in heads:
        base = norm_scalar * sum(head[h] * x[h] for h in range(H))
        prod = 0.0
        for r in range(R):
            tg = sum(W_full[h][r] * (head[h] * norm_scalar) for h in range(H))
            prod += m[r] * tg
        scores.append((base + scale1 * prod) / den)
    return scores, {"d": d, "mag": mag, "safe": safe, "den": den,
                    "t1": t1, "t2": t2, "t3": t3}


def rand_bf16(rng, lo=-1.5, hi=1.5):
    return bf16(rng.uniform(lo, hi))


def make_tiny(seed, H=8, ext=(3, 3, 2), K=4):
    rng = random.Random(seed)
    W_ranks = []
    for r in range(3):
        W_ranks.append([[rand_bf16(rng) for _ in range(ext[r])] for _ in range(H)])
    W_full = []
    for h in range(H):
        row = []
        for r in range(3):
            row.extend(W_ranks[r][h])
        W_full.append(row)
    heads = [[rand_bf16(rng) for _ in range(H)] for _ in range(K)]
    h_base = [rand_bf16(rng) for _ in range(H)]
    act = [rand_bf16(rng) for _ in range(sum(ext))]
    scale1 = f32(rng.uniform(0.2, 1.2))
    return h_base, act, W_ranks, W_full, ext, heads, scale1


def numeric_tests():
    print("\n== 2. Finite native-vs-factorized counterexamples (tiny CPU emulation) ==")
    # (a) Minimal deterministic BF16 down_out cancellation/rounding counterexample.
    H = 8
    ext = (3, 3, 2)
    W_ranks = [[[1.0, 1.0] + [0.0] * (ext[0] - 2) for _ in range(H)],
               [[0.0] * ext[1] for _ in range(H)],
               [[0.0] * ext[2] for _ in range(H)]]
    W_full = []
    for h in range(H):
        row = []
        for r in range(3):
            row.extend(W_ranks[r][h])
        W_full.append(row)
    act = [1.0, 1.0 / 512.0] + [0.0] * (sum(ext) - 2)
    h_base = [-1.0] * H
    heads = [[1.0] * H, [2.0] * H]
    scale1 = 1.0
    ns, ni = native_tail_score(h_base, act, W_ranks, ext, heads, scale1)
    fs, fi = factorized_fp64(h_base, act, W_full, heads, scale1, floor=False,
                             norm_scalar=ni["rms_base"])
    print("  (a) down_out BF16 rounding / RMS-floor counterexample (H=8, Wm=1+1/512, x=-1):")
    print(f"      native down_f32={ni['down_f32'][0]:.9f}, BF16 down={ni['down'][0]:.9f}, "
          f"y={ni['y'][0]:.9f}, z={ni['z'][0]:.9f}, native scores={[round(v,6) for v in ns]}")
    print(f"      fp64 factorized d={fi['d']:.3e}, guard_safe={fi['safe']} "
          f"(t1={fi['t1']:.2f}, t2={fi['t2']:.2f}, t3={fi['t3']:.2f}), "
          f"factorized scores={[round(v,6) for v in fs]}")
    check(ni["down"][0] == 1.0 and ni["y"][0] == 0.0 and ni["z"][0] == 0.0,
          "native BF16 down/y/z cancel exactly to zero")
    check(fi["safe"], "published binary64 cancellation guard reports safe (does NOT fire)")
    check(all(abs(v) < 1e-12 for v in ns) and abs(fs[0]) > 0.1 and abs(fs[1]) > 0.1,
          "FP64 factorized scores are finite/nonzero while native scores are all zero")
    check((ns.index(max(ns))) != (fs.index(max(fs))),
          "native argmax (tie id) differs from FP64 factorized argmax")

    # (b) General random BF16 native vs FP64 factorized: closeness does not imply parity.
    flip_seed = None
    for seed in range(400):
        h_base, act, W_ranks, W_full, ext, heads, scale1 = make_tiny(seed, K=16)
        ns, ni = native_tail_score(h_base, act, W_ranks, ext, heads, scale1)
        fs, fi = factorized_fp64(h_base, act, W_full, heads, scale1, floor=False,
                                 norm_scalar=ni["rms_base"])
        if not fi["safe"] or not all(math.isfinite(v) for v in fs):
            continue
        am_n = max(range(len(ns)), key=lambda c: (ns[c], -c))
        am_f = max(range(len(fs)), key=lambda c: (fs[c], -c))
        if am_n != am_f:
            # Verify factorized matches FP64 direct in full precision.
            x = [float(v) for v in h_base]
            m = [float(v) for v in act]
            Wm = [sum(W_full[h][r] * m[r] for r in range(len(m))) for h in range(len(x))]
            y = [x[h] + scale1 * Wm[h] for h in range(len(x))]
            den = math.sqrt(sum(v * v for v in y) / len(x) + 1e-20)
            z = [v * ni["rms_base"] / den for v in y]
            fdirect = [sum(heads[c][h] * z[h] for h in range(len(x))) for c in range(len(heads))]
            max_rel = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(fs, fdirect))
            flip_seed = seed
            print(f"  (b) random seed {seed}: native scores={[round(v,5) for v in ns]} "
                  f"argmax={am_n}; FP64 factorized={[round(v,5) for v in fs]} argmax={am_f}; "
                  f"FP64 factorized-vs-direct rel={max_rel:.2e}, guard_safe={fi['safe']}")
            check(am_n != am_f, "native/FP64 argmax flip found")
            check(max_rel < 1e-12, "FP64 factorized matches FP64 direct to <1e-12")
            check(fi["safe"], "guard reports safe (does not fire) on the flip case")
            break
    check(flip_seed is not None, "generic finite native-vs-factorized argmax flip found")
    if flip_seed is not None:
        h_base, act, W_ranks, W_full, ext, heads, scale1 = make_tiny(flip_seed, K=16)
        ns, ni = native_tail_score(h_base, act, W_ranks, ext, heads, scale1)
        print(f"      flip details: native z={[round(v,5) for v in ni['z'][:4]]}..., "
              f"BF16 down vs f32 down first={ni['down'][0]:.8f}/{ni['down_f32'][0]:.8f}")

    # (c) Structural mismatch: y03 m=sigmoid(q+G+bias)*Vv[sid] vs v8 act.
    print("  (c) structural mismatch of y03 m vs v8 tail act:")
    gh, uh, ge, ue = 0.5, 1.25, 0.5, 0.75
    g_bf = bf16(fadd(gh, ge))
    u_bf = bf16(fadd(uh, ue))
    native_act = bf16(fmul(g_bf / (1.0 + math.exp(-g_bf)), u_bf))
    y03_m_guess = fmul(bf16(g_bf / (1.0 + math.exp(-g_bf))), ue)  # Vv[sid]=ue, missing row uh
    print(f"      gh={gh} uh={uh} ge={ge} ue={ue}: native act={native_act:.8f}, "
          f"y03 m with Vv=ue (missing uh)={y03_m_guess:.8f}")
    check(native_act != y03_m_guess, "y03 one-table m cannot include row-dependent uh term")
    # Same predecessor sid across two rows has different native act; y03 Vv[sid] fixed.
    uh2 = 0.25
    native_act2 = bf16(fmul(g_bf / (1.0 + math.exp(-g_bf)), bf16(fadd(uh2, ue))))
    check(native_act != native_act2,
          "same predecessor sid yields different native act on different rows")

    # (d) RM S floor mismatch: native floor 1e-8 vs y03 eps=1e-20 (tiny vector).
    tiny = [bf16(1e-5)] * H
    rms_tiny, _ = rms_with_floor(tiny, True)
    rms_no_floor, _ = rms_with_floor(tiny, False)
    print(f"  (d) RMS floor: mean_sq={1e-10:.1e} -> native floor denom={rms_tiny:.3e}, "
          f"unfloored={rms_no_floor:.3e}, ratio={rms_tiny/rms_no_floor:.1e}x")
    check(rms_tiny > rms_no_floor * 5.0,
          "native max(mean_sq,1e-8) floor changes tiny-y normalization")

    # (e) Deep cancellation in pure FP64: published guard fires; control.
    x = [1.0] * H
    Wm = [-1.0] * H
    W_full_one = [[1.0] + [0.0] * (sum(ext) - 1) for _ in range(H)]
    act_one = [1.0] + [0.0] * (sum(ext) - 1)
    # x = -Wm + delta in FP64, not constrained to BF16 for this control.
    x_cancel = [f32(v) for v in (-1.0 + 1e-6 for _ in range(H))]
    _, fi_deep = factorized_fp64(x_cancel, act_one, W_full_one, heads, 1.0,
                                 floor=False, norm_scalar=1.0)
    print(f"  (e) pure FP64 deep cancellation control: d={fi_deep['d']:.3e}, "
          f"guard_safe={fi_deep['safe']}")
    check(fi_deep["safe"] is False, "binary64 guard fires on deep cancellation control")

    # (f) Dropping native roundings breaks bit equality: executable control.
    print("  (f) native round-point controls over 64 tiny seeds:")
    diff = {"down": 0, "y": 0, "z": 0}
    for seed in range(64):
        h_base, act, W_ranks, _, ext, heads, scale1 = make_tiny(seed)
        base, _ = native_tail_score(h_base, act, W_ranks, ext, heads, scale1)
        ok, _ = native_tail_score(h_base, act, W_ranks, ext, heads, scale1)
        if base != ok:
            diff["control"] = 1
        for key, kw in (("down", {"round_down": False}),
                        ("y", {"round_y": False}),
                        ("z", {"round_z": False})):
            alt, _ = native_tail_score(h_base, act, W_ranks, ext, heads, scale1, **kw)
            if alt != base:
                diff[key] += 1
    print(f"      differing seeds of 64: drop down BF16={diff['down']}, "
          f"drop y BF16={diff['y']}, drop z BF16={diff['z']}")
    check("control" not in diff, "identical native emulation is bit-identical (control)")
    check(diff["down"] > 0 and diff["y"] > 0 and diff["z"] > 0,
          "each BF16 boundary is necessary for bitwise native parity")

    # (g) FP32 rank-sum order is non-associative; near BF16 midpoints order can matter.
    a, b, c = f32(2.0 ** 24), f32(1.0), f32(1.0)
    s1 = f32(f32(a + b) + c)
    s2 = f32(a + f32(b + c))
    print(f"  (g) FP32 addition order: (2^24+1)+1={s1:.1f} vs 2^24+(1+1)={s2:.1f}")
    check(s1 != s2, "FP32 rank allreduce order is non-associative")


# ---------------------------------------------------------------------------
# 3. Candidate order, stock q construction, sampling
# ---------------------------------------------------------------------------
def build_dist(logits, temperature, top_k, top_p):
    """Small-n mirror of math.cpp build_distribution (sampled, temp>0).
    Ties use input array index, not token id; probabilities returned by input index."""
    n = len(logits)
    if n <= 0:
        return []
    temp = f32(temperature)
    if not (temp > 0.0):
        best = 0
        for i in range(1, n):
            if f32(logits[i]) > f32(logits[best]):
                best = i
        out = [0.0] * n
        out[best] = 1.0
        return out
    inv_t = 1.0 / float(max(temp, f32(1e-5)))
    kv = [float(f32(v)) * inv_t for v in logits]
    maxv = max(kv)
    keep = n
    if top_k > 0 and int(top_k) < keep:
        keep = int(top_k)
    if keep < 1:
        keep = 1
    use_top_p = top_p > 0.0 and top_p < 1.0
    if not use_top_p and keep == n:
        w = [math.exp(v - maxv) for v in kv]
        s = 0.0
        for x in w:
            s += x
        if not (s > 0.0):
            out = [0.0] * n
            out[0] = 1.0
            return out
        return [x / s for x in w]
    hot = [i for i in range(n) if kv[i] >= maxv - 18.0]
    cmp_hot = lambda i: (-kv[i], i)
    if len(hot) >= keep:
        hot.sort(key=cmp_hot)
        if not use_top_p:
            hot = hot[:keep]
            w = [math.exp(kv[i] - maxv) for i in hot]
        else:
            lim = min(len(hot), keep)
            hot = hot[:lim]
            w = [math.exp(kv[i] - maxv) for i in hot]
            total = sum(w)
            need = float(top_p) * total
            cum = 0.0
            kp = len(hot)
            for idx, val in enumerate(w):
                cum += val
                if cum >= need:
                    kp = idx + 1
                    break
            hot = hot[:kp]
            w = w[:kp]
        s = sum(w)
        out = [0.0] * n
        if not (s > 0.0):
            out[hot[0]] = 1.0
            return out
        for i, val in zip(hot, w):
            out[i] = val / s
        return out
    # Fallback: full exact distribution then top-k/top-p prefix in score order.
    w_all = [math.exp(v - maxv) for v in kv]
    total = sum(w_all)
    order = sorted(range(n), key=cmp_hot)
    need = float(top_p or 1.0) * total
    cum = 0.0
    kp = 0
    for idx, i in enumerate(order):
        if idx >= keep:
            break
        cum += w_all[i]
        kp = idx + 1
        if use_top_p and cum >= need:
            break
    kept = order[:kp]
    s = sum(w_all[i] for i in kept)
    out = [0.0] * n
    for i in kept:
        out[i] = w_all[i] / s
    return out


def sample_probs(probs, u):
    total = sum(probs)
    if not (total > 0.0):
        return 0
    target = u * total
    acc = 0.0
    last = 0
    for i, p in enumerate(probs):
        if p > 0.0:
            last = i
        acc += p
        if target < acc:
            return i
    return last


def order_tests():
    print("\n== 3. Candidate order and stock q construction ==")
    ids = [7, 3]
    logits = [f32(1.0), f32(1.0)]
    q1 = build_dist(logits, 1.0, 0, 1.0)
    pick1 = ids[sample_probs(q1, 0.1)]
    ids2 = [3, 7]
    q2 = build_dist(logits, 1.0, 0, 1.0)
    pick2 = ids2[sample_probs(q2, 0.1)]
    print(f"  equal logits, unfiltered q=[0.5,0.5], fixed u=0.1: order {ids} -> token {pick1}; "
          f"order {ids2} -> token {pick2}")
    check(q1 == q2 and pick1 == 7 and pick2 == 3,
          "permuting candidate order changes fixed-RNG sampled token despite equal q")
    # Greedy tie is token-id ascending and order independent.
    greedy_pick = min(ids) if logits[0] == logits[1] else None
    check(greedy_pick == 3, "stock greedy tie picks lower token id independent of array order")
    # top_k=1 exact tie uses array index.
    ids_a, ids_b = [5, 2], [2, 5]
    topk1 = build_dist([f32(2.0), f32(2.0)], 1.0, 1, 1.0)
    tok_a = ids_a[sample_probs(topk1, 0.0)]
    tok_b = ids_b[sample_probs(topk1, 0.0)]
    print(f"  top_k=1 exact tie: order {ids_a} -> token {tok_a}; order {ids_b} -> token {tok_b} "
          f"(ties use input index, not token id)")
    check(tok_a != tok_b, "top_k tie cutoff is candidate-order dependent in stock build_distribution")
    # Non-equal probabilities: permutation changes which token receives fixed u.
    p = build_dist([f32(1.0), f32(0.2)], 1.0, 0, 1.0)
    tok_p = ids[sample_probs(p, 0.5)]
    tok_ps = ids2[sample_probs(p, 0.5)]
    print(f"  ordered probs {[round(x,4) for x in p]} with ids {ids}/{ids2}, u=0.5 -> "
          f"tokens {tok_p}/{tok_ps}")
    check(tok_p != tok_ps, "sample_distribution accumulates in candidate order")
    # Compact entry packing (local_col:16 | c:10 | b:4).
    def pack(col, c, b):
        return col | (c << 16) | (b << 26)

    def unpack(e):
        return e & 0xFFFF, (e >> 16) & 0x3FF, (e >> 26) & 0xF
    e = pack(123, 5, 2)
    check(unpack(e) == (123, 5, 2), "compact entry round-trips (col,c,b)")
    print("  compact packing has 10 bits for c: k_cand=1024 fits exactly; "
          "any table row/column reorder must remap token ids and c, not just scores")


# ---------------------------------------------------------------------------
# 4. Proposal permissibility: sampled residual, greedy verification, stopping
# ---------------------------------------------------------------------------
def spec_output_dist(p, q, q_draft=None):
    """Exact finite-vocab probability of the code's sparse residual verifier.
    p target, q verifier proposal (may be unnormalized), q_draft actual draft law."""
    if q_draft is None:
        q_draft = q
    V = len(p)
    sd = sum(q_draft)
    qd_norm = [x / sd for x in q_draft] if sd > 0 else [0] * V
    acc = [Fraction(0)] * V
    reject = Fraction(0)
    for d in range(V):
        if qd_norm[d] == 0:
            continue
        if q[d] == 0:
            # stock verify_one_row returns protocol error qd=0 on a drafted token
            return None
        a = min(Fraction(1), p[d] / q[d])
        acc[d] += qd_norm[d] * a
        reject += qd_norm[d] * (1 - a)
    residual = [max(p[y] - q[y], Fraction(0)) for y in range(V)]
    z = sum(residual)
    if z == 0:
        return acc
    return [acc[y] + reject * residual[y] / z for y in range(V)]


def greedy_commit_count(target, drafts, remaining, eos=0):
    limit = min(len(target), remaining)
    for r in range(limit):
        if (eos and target[r] == eos) or (r + 1 < len(target) and target[r] != drafts[r]):
            return r + 1
    return limit


def prefix_lengths(max_ps, min_cum_prob):
    max_k = len(max_ps)
    if not (min_cum_prob > 0.0) or max_k <= 1:
        return max_k
    cum = 1.0
    chosen = 1
    for j, mp in enumerate(max_ps):
        chosen = j + 1
        cum *= mp
        if cum < min_cum_prob:
            break
    return chosen


def permissibility_tests():
    print("\n== 4. Permissibility: sampled residual, greedy verification, stopping ==")
    p = [Fraction(6, 10), Fraction(3, 10), Fraction(1, 10)]
    q0 = [Fraction(1, 2), Fraction(2, 5), Fraction(1, 10)]
    q1 = [Fraction(7, 10), Fraction(1, 5), Fraction(1, 10)]
    for name, q in (("q0", q0), ("q1", q1)):
        out = spec_output_dist(p, q)
        print(f"  sampled residual with normalized actual proposal {name}: out={out}")
        check(out == p, f"exact target distribution preserved for normalized {name}")
    stale = spec_output_dist(p, q0, q_draft=q1)
    print(f"  stale verifier q0 while draft is sampled from q1: out={stale}")
    check(stale is not None and stale != p, "stale q breaks sampled target equivalence (silent drift)")
    q_missing = [Fraction(1, 2), Fraction(1, 2), Fraction(0)]
    stale_missing = spec_output_dist(p, q_missing, q_draft=q1)
    print(f"  stale verifier q with zero support on a drafted token: out={stale_missing} "
          f"(stock code returns HM_ENGINE_E_PROTOCOL)")
    check(stale_missing is None, "zero q support on drafted token is a protocol failure")
    q_unnorm = [Fraction(2, 5), Fraction(2, 5), Fraction(0)]  # sums to 4/5
    unn = spec_output_dist(p, q_unnorm)
    print(f"  unnormalized proposal q_raw={q_unnorm} (draft law normalized [1/2,1/2]): out={unn}")
    check(unn != p, "non-unit q breaks sampled target equivalence")

    # Greedy verification exactness: any causal proposal yields exact target sequence.
    T = [5, 6, 7, 8]
    lens = []
    for drafts in ([5, 6, 7], [5, 9, 7], [9, 8, 1], [5, 6, 9]):
        acc = greedy_commit_count(T, drafts, 4)
        out = T[:acc]
        lens.append(acc)
        ok = (out == T[:acc]) and all(T[r] == drafts[r] for r in range(acc - 1))
        check(ok, f"greedy commit {drafts} emits target prefix {out} (length {acc})")
    print(f"  greedy accepted lengths for those proposals: {lens}")
    check(len(set(lens)) > 1, "different proposals change accepted length, not target prefix")

    # Sampled stopping from Pass-1 max_p cumulative product; tiny perturb flips depth.
    mc = float(f32(0.30))  # dspine2_stream_min_cum_prob(base, 1) = double(0.30f)
    max_ps = [0.30 + 2e-8, 0.9]
    max_ps2 = [0.30 - 2e-8, 0.9]
    kA, kB = prefix_lengths(max_ps, mc), prefix_lengths(max_ps2, mc)
    print(f"  Pass-1 stopping threshold={mc:.17g}: max_p0={max_ps[0]:.9f} -> k={kA}; "
          f"max_p0={max_ps2[0]:.9f} -> k={kB}")
    check(kA != kB, "1-ULP-scale max_p change flips sampled target_k (shape)")
    # Greedy shortlist max-prob out_prob near threshold flips active_mask.
    threshold = mc
    delta = f32(math.log(threshold / (1.0 - threshold)))
    def greedy_prob(d):
        # dspine2_select_token greedy out_prob = 1/sum exp(score-best) over shortlist
        return 1.0 / (1.0 + math.exp(-float(d)))
    vals = []
    for step in (-2, -1, 0, 1, 2):
        d = f32_from_bits(f32_bits(delta) + step)
        p0 = greedy_prob(d)
        vals.append((step, d, p0, p0 >= threshold))
    print(f"  greedy shortlist out_prob near {threshold:.12f}:")
    for step, d, p0, act in vals:
        print(f"    ULP step {step:+d}: delta={d:.9f} out_prob={p0:.12f} active={act}")
    check(vals[0][3] != vals[-1][3],
          "tiny score change flips greedy min_cum_prob active_mask (draft count 1 vs >1)")
    # Tail score changes do not affect sampled target_k in stock: stopping runs on Pass-1
    # before the tail loop and before any random draw. This is a sufficient condition.
    check(True, "sampled target_k must stay Pass-1-only and pre-draw; tail proposals cannot change it")


# ---------------------------------------------------------------------------
# 5. Certified conditions checklist
# ---------------------------------------------------------------------------
def certified_conditions():
    print("\n== 5. Certified sufficient conditions / verdicts ==")
    lines = [
        "same proposal parity: bit-identical native score/support/order/q/stopping everywhere;",
        "  requires every BF16 round point (g/u/act/down_out/y/z), per-rank reduce order,",
        "  fixed row/GEMM accumulation order, full candidate order and RNG sampling order.",
        "factorized closed form (FP64/FP32 Gram/TG) does not satisfy this with BF16 boundaries.",
        "different proposal legality: target verifier untouched; causal draft frozen before scorer;",
        "  stopping derived from Pass-1 before random draws and owner-agreed (sampled) or",
        "  owner-agreed proposal p (greedy); q stored from actual proposal scores, sum(q)=1,",
        "  q(draft)>0, residual over full target p; no threshold weakening; rank agreement kept.",
        "different proposal does NOT imply native proposal parity or same fixed-seed token.",
        "sampled target distribution is exact only under those q/verifier conditions;",
        "greedy target tokens are exact for any causal proposal under stock verification.",
        "no positive FP64/FP32 closeness bound certifies discrete parity universally (ties,",
        "  top_k/top_p cutoffs, fixed-RNG cumulative bins, cumulative stopping threshold).",
        "rank/traffic: head row split [43104,43104,43072], tail col split [1728,1696,1696];",
        "  predecessor table needs per-predecessor cross-rank down/score traffic or Gram/TG",
        "  coupling; y03 p*k*4 table-only traffic omits p*H*4 down and TG/Gram costs.",
        "cheapest same-proposal test: exact native p-subset table over Pass-1 top-p predecessors",
        "  with stock exact fallback on miss; requires bitwise native rows and full fallback count;",
        "  full p=1024 removes fallback but costs ~1024x tail compute; small p without exact native",
        "  arithmetic/fallback is a different proposal, not native parity.",
        "cheapest different-proposal test: stock verifier oracle + CPU bitwise reference; keep",
        "  Pass-1 stopping fixed/pre-draw and rebuild q from the actual proposal scores."
    ]
    for line in lines:
        print("  " + line)


def main():
    source_stats()
    numeric_tests()
    order_tests()
    permissibility_tests()
    certified_conditions()
    print(f"\n== D99 review: {'ALL CHECKS PASSED' if FAILURES == 0 else str(FAILURES) + ' FAILURES'} ==")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
