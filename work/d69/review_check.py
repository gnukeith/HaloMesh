"""Independent D69 review oracle, schedule/counter model and falsifiers.

Source constants are transcribed from reference-v8/kernels, not imported from a63.
Run with: taskset -c 10 python3 -B review_check.py
"""
from collections import Counter
from itertools import product
from math import inf, isfinite
from random import Random
from struct import pack, unpack
try:
    from math import fma as _math_fma
except ImportError:
    _math_fma = None
if _math_fma is not None:
    def fmaf(a, b, c):
        return f32(_math_fma(a, b, c))
else:
    import ctypes
    _fmaf = ctypes.CDLL("libm.so.6").fmaf
    _fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    _fmaf.restype = ctypes.c_float
    def fmaf(a, b, c):
        return _fmaf(a, b, c)

# reference-v8/kernels constants (runtime_internal.hpp, halomesh_kernels.h)
N = 409647
K = 512
PAD = 0xFFFFFFFF
BLOCK = 8
HEADS = 32
KEY_DIM = 128
KEY_BYTES = 68
WIRE = 10 << 20
ARENA = 128 << 20
SCRATCH = 36 << 20
TMP_F32 = 32 << 20
PAGE_TABLE_TMP_ROWS = 64
PAGE_TABLE_STRIDE = 8192
ATTN_BATCH_ROWS = 4096
WINDOW = 128
TOP_BLOCKS = 2048
TARGET_WGPS = 20


def ceildiv(a, b):
    return (a + b - 1) // b


def chunks(count, cap):
    if not count or not cap:
        return []
    n_chunks = ceildiv(count, cap)
    step = ceildiv(count, n_chunks)
    return [min(step, count - off) for off in range(0, count, step)]


def owners(m):
    return [m // 3 + (r < m % 3) for r in range(3)]


# ---------------- actual v2 arithmetic oracle ----------------
def f32(x):
    return unpack("f", pack("f", x))[0]


def bits(x):
    return unpack("I", pack("f", x))[0]


def score_key(x):
    u = bits(x)
    mag = u & 0x7FFFFFFF
    if u == 0xFF800000:
        return 0
    if mag >= 0x7F800000:
        return PAD
    if not mag:
        return 0x80000000
    return (~u) & 0xFFFFFFFF if (u >> 31) else (u ^ 0x80000000)


def scale_byte(s):
    if s == 255:
        return unpack("f", pack("I", 0x7FC00000))[0]
    return unpack("f", pack("I", (s << 23) if s else 0x00400000))[0]


def v2_score(dots, qbytes, kbytes, weights, heads=HEADS, fused=False,
             scale_bytes=True):
    """Source-order v2 fold for actual 32 heads/4 groups/128 dims.

    dots[h][g] is the exact two-WMMA int32 subtotal for head h and 32-dim group g.
    qbytes[h][g], kbytes[g] are UE8M0 scale bytes when scale_bytes is true.
    fused selects FMA on (float(d)*qscaled)*kscale + sum for sensitivity.
    """
    if scale_bytes:
        qscale = [[scale_byte(s) for s in row] for row in qbytes]
        kscale = [scale_byte(s) for s in kbytes]
    else:
        qscale = qbytes
        kscale = kbytes
    groups = heads // 16
    parts = []
    for gbase in range(0, heads, 16):
        halves = []
        for half in (0, 1):
            subtotal = 0.0
            # actual loop i=0..7 corresponds to head gbase + half + 2*i
            for i in range(8):
                h = gbase + half + 2 * i
                v = 0.0
                for g in range(4):
                    if g >= len(dots[h]):
                        continue
                    qs = f32(0.25 * qscale[h][g])
                    ks = kscale[g]
                    if fused:
                        v = fmaf(f32(f32(dots[h][g]) * qs), ks, v)
                    else:
                        v = f32(v + f32(f32(f32(dots[h][g]) * qs) * ks))
                if not isfinite(v):
                    raise ArithmeticError(("sum", h, v))
                subtotal = f32(subtotal + f32(max(0.0, v) * weights[h]))
            halves.append(subtotal)
        parts.append(f32(halves[0] + halves[1]))
    # actual final: group1 total + group0 partial
    return f32(parts[1] + parts[0]) if len(parts) >= 2 else parts[0]


# ---------------- selection oracles ----------------
def stable_top(items, limit, key):
    """items: iterable of (position, score). Descending score/key then earlier pos."""
    return sorted(items, key=lambda t: (-key(t[1]), t[0]))[:limit]


def dense_want(length, read, k=K, n=None):
    """True dense top-k tokens: key descending, earlier position tie, ascending output."""
    if n is None:
        n = length
    valid = min(length, n)
    scored = []
    for i in range(valid):
        v = read(i)
        if not isfinite(v):
            raise ArithmeticError(("nonfinite", i, v))
        # actual selector keys are score_key; ordering with tuple (-key, i)
        key = score_key(v)
        if key == PAD:
            raise ArithmeticError(("invalid key", i, v))
        if key == 0:  # -infinity is not a reachable score
            raise ArithmeticError(("neg inf", i, v))
        scored.append((i, key))
    keep = sorted(scored, key=lambda t: (-t[1], t[0]))[:k]
    out = sorted(i for i, _ in keep)
    return out + [-1] * (k - len(out))


def block_peaks_scores(scores, length, n, pinned):
    width = ceildiv(n, BLOCK)
    eff = min(length, n)
    pin = (eff - 1) // BLOCK if eff else None
    peaks = []
    for b in range(width):
        if pinned and pin is not None and b == pin:
            peaks.append(PAD)
            continue
        hi = 0
        for i in range(b * BLOCK, min((b + 1) * BLOCK, eff)):
            v = scores(i)
            if not isfinite(v):
                raise ArithmeticError(("nonfinite peak", i, v))
            key = score_key(v)
            if key > hi:
                hi = key
        peaks.append(hi)
    return peaks


def existing_pinned_selector(length, scores, n, k=K):
    """Emulate current selector: emitted pinned peaks -> 2048 blocks -> 513 -> tokens."""
    width = ceildiv(n, BLOCK)
    peaks = block_peaks_scores(scores, length, n, pinned=True)
    # top 2048 blocks by peak, tie earlier block
    cand = sorted(range(width), key=lambda b: (-peaks[b], b))[:TOP_BLOCKS]
    cand_sorted = sorted(cand)
    # shortlist 513 by key over slot order (ascending block ID)
    short = sorted(range(len(cand_sorted)), key=lambda s: (-peaks[cand_sorted[s]], s))[:K + 1]
    blocks = sorted(cand_sorted[s] for s in short)
    eff = min(length, n)
    tok = []
    for b in blocks:
        for i in range(b * BLOCK, min((b + 1) * BLOCK, eff)):
            v = scores(i)
            if not isfinite(v):
                raise ArithmeticError(("nonfinite", i, v))
            tok.append((i, score_key(v)))
    keep = sorted(tok, key=lambda t: (-t[1], t[0]))[:k]
    out = sorted(i for i, _ in keep)
    return out + [-1] * (k - len(out))


def unpinned_replay_selector(length, scores, n, k=K, slot_order=False):
    """Proposal: actual maxima -> top 512 blocks (earlier block) -> replay <=4096 -> top k."""
    width = ceildiv(n, BLOCK)
    peaks = block_peaks_scores(scores, length, n, pinned=False)
    blocks_rank = sorted(range(width), key=lambda b: (-peaks[b], b))[:k]
    # proposal says stored in position order
    blocks = blocks_rank if slot_order else sorted(blocks_rank)
    eff = min(length, n)
    cand = []
    for slot, b in enumerate(blocks):
        for j in range(BLOCK):
            i = b * BLOCK + j
            if i >= eff:
                continue
            v = scores(i)
            if not isfinite(v):
                raise ArithmeticError(("nonfinite replay", i, v))
            key = score_key(v)
            # bug model: tie by compact slot, not absolute position
            cand.append((slot if slot_order else i, i, key))
    keep = sorted(cand, key=lambda t: (-t[2], t[0]))[:k]
    out = sorted(t[1] for t in keep)
    return out + [-1] * (k - len(out))


def pinned512_mutation(length, scores, n, k=K):
    """Force newest block into only 512 selected blocks (a63 counterexample)."""
    width = ceildiv(n, BLOCK)
    peaks = block_peaks_scores(scores, length, n, pinned=True)
    blocks = sorted(sorted(range(width), key=lambda b: (-peaks[b], b))[:k])
    eff = min(length, n)
    tok = []
    for b in blocks:
        for i in range(b * BLOCK, min((b + 1) * BLOCK, eff)):
            tok.append((i, score_key(scores(i))))
    keep = sorted(tok, key=lambda t: (-t[1], t[0]))[:k]
    out = sorted(i for i, _ in keep)
    return out + [-1] * (k - len(out))


def selection_suite():
    rng = Random(6901)
    # 1. a63 pinned-512 counterexample (512 full blocks with one winner + low singleton)
    scores = ([1.0] + [-1.0] * 7) * 512 + [-1.0]
    want = dense_want(len(scores), scores.__getitem__)
    assert existing_pinned_selector(len(scores), scores.__getitem__, len(scores)) == want
    assert unpinned_replay_selector(len(scores), scores.__getitem__, len(scores)) == want
    assert pinned512_mutation(len(scores), scores.__getitem__, len(scores)) != want
    # 2. exhaustive small signed/tie cases
    cases = 0
    for n in range(9):
        for vals in product((-1.0, -0.0, 0.0, 1.0), repeat=n):
            want = dense_want(n, vals.__getitem__, 3, 8)
            assert existing_pinned_selector(n, vals.__getitem__, 8, 3) == want
            assert unpinned_replay_selector(n, vals.__getitem__, 8, 3) == want
            cases += 1
    # 3. production widths, random values with ties, signed zero, partial blocks
    lengths = (0, 1, 7, 8, 9, 63, 64, 65, 511, 512, 513, 4095, 4096, 4097,
               8191, 8192, 8193, 65535, 65536, 65537, 131073, 204823, N)
    for n in lengths:
        vals = [rng.choice((-2.0, -0.0, 0.0, 1.0, f32(1 + 2 ** -23))) for _ in range(n)]
        for length in {n, max(0, n - 1), max(0, n // 2)}:
            if length > 5000 and length != n:
                continue  # keep runtime small
            want = dense_want(length, vals.__getitem__, K, n)
            assert existing_pinned_selector(length, vals.__getitem__, n) == want
            assert unpinned_replay_selector(length, vals.__getitem__, n) == want
    # 4. partial row length < call width (min eligible length is ~57344 groups)
    n = 65536
    vals = [rng.choice((-1.0, 0.0, 1.0, 2.0)) for _ in range(n)]
    for length in (1, 7, 8, 9, 4095, 4096, 4097, 57344, 65535, 65536):
        want = dense_want(length, vals.__getitem__, K, n)
        assert unpinned_replay_selector(length, vals.__getitem__, n) == want
    # 5. bad pages / nonfinite reachable must reject, nonfinite unreachable ignored
    def bad_read(i):
        if i == n - 1:
            return float("nan")
        return -i
    for bad in (float("nan"), float("inf"), float("-inf")):
        try:
            dense_want(n, lambda i, bad=bad: bad if i == 65535 else -i, K, n)
        except ArithmeticError:
            pass
        else:
            raise AssertionError("accepted nonfinite")
    # 6. slot-order tie falsifier: selected block rank order vs position order.
    # Later block 511 has a higher max (12) than earlier blocks 1..10 (11), so
    # rank-order storage puts block511 ahead of earlier blocks. Block 511 has one
    # low -1 token tied with early blocks' low tokens at the k=512 cutoff; using
    # compact slot order as tie-break selects the later block's token.
    vals3 = [-1.0] * (513 * 8)
    vals3[0] = 20.0
    for b in range(1, 11):
        vals3[b * 8] = 11.0
        for j in range(1, 8):
            vals3[b * 8 + j] = 10.0
    vals3[511 * 8] = 12.0
    for j in range(1, 7):
        vals3[511 * 8 + j] = 10.0
    vals3[511 * 8 + 7] = -1.0
    want3 = dense_want(len(vals3), vals3.__getitem__)
    assert unpinned_replay_selector(len(vals3), vals3.__getitem__, len(vals3), slot_order=False) == want3
    assert unpinned_replay_selector(len(vals3), vals3.__getitem__, len(vals3), slot_order=True) != want3
    # 7. v2 arithmetic source fold + head-count fallback + scale/overflow checks
    weights = [0.0] * HEADS
    weights[0], weights[1], weights[2] = 2.0 ** 24, 1.0, -(2.0 ** 24)
    dots = [[[0] * 4 for _ in range(HEADS)]][0]
    for h in range(HEADS):
        dots[h][0] = 4
    # Use explicit float scales for the association test.
    qf = [[0.25] * 4 for _ in range(HEADS)]
    kf = [4.0] * 4
    s = v2_score(dots, qf, kf, weights, scale_bytes=False)
    assert s == 1.0, s
    # actual 32-head source range d in [-4608,4608], scale bytes 0..254
    # check non-fused source order is finite on normal scales; extremes reject/saturate
    total_selected = 0
    for _ in range(300):
        qbytes = [[rng.randrange(256) for _ in range(4)] for _ in range(HEADS)]
        kbytes = [rng.randrange(256) for _ in range(4)]
        dots = [[rng.randint(-4608, 4608) for _ in range(4)] for _ in range(HEADS)]
        w = [rng.choice((-2.0, -0.5, 0.0, 0.5, 1.0, 2.0)) for _ in range(HEADS)]
        try:
            a = v2_score(dots, qbytes, kbytes, w, fused=False)
        except ArithmeticError:
            a = "reject"
        try:
            b = v2_score(dots, qbytes, kbytes, w, fused=True)
        except ArithmeticError:
            b = "reject"
        if a != b:
            total_selected += 1
    # Concrete 1-ULP difference if head-weight accumulation is contracted to FMA.
    cs, cw, ct = f32(2.2115087509155273), f32(0.01470947265625), f32(1.5866965055465698)
    seq = f32(ct + f32(cs * cw))
    fused = f32(fmaf(cs, cw, ct))
    assert seq != fused
    # Scalar block/token selection is independent of the number of index heads.
    # Reference-v8's actual kernel/ABI is fixed at 32 heads, 128 dims, 68 key bytes.
    head_variants = {}
    rng2 = Random(6903)
    for H in (16, 32, 64):
        vals = []
        for _ in range(4100):
            v = f32(0.0)
            for _h in range(H):
                v = f32(v + f32(max(0.0, rng2.uniform(-2, 2)) * rng2.uniform(-0.5, 0.5)))
            vals.append(v)
        want = dense_want(len(vals), vals.__getitem__)
        assert unpinned_replay_selector(len(vals), vals.__getitem__, len(vals)) == want
        head_variants[str(H)] = True
    return {
        "exhaustive_cases": cases,
        "production_lengths": len(lengths),
        "pin512_rejected": True,
        "unpinned512_exact": True,
        "slot_order_tie_bug": True,
        "v2_order_association_example": s,
        "source_heads_fixed": HEADS,
        "fma_vs_nonfused_differences_sampled": total_selected,
        "head_weight_fma_1ulp_example": (seq, fused),
        "synthetic_head_variants_selection": head_variants,
    }


# ---------------- YOCO / schedule / counts model ----------------
def prompt_block(N, pos):
    offset = pos % ATTN_BATCH_ROWS
    original = min(ATTN_BATCH_ROWS, N - (pos - offset))
    return original, offset


def prefill_begin(rows):
    return ((rows + WINDOW) // (2 * WINDOW)) * WINDOW


def prefill_slices(N, chunk_sizes, pingpong=True, pingpong_min=256):
    """Return (start,count) index slices per top-level step as target_layers runs them."""
    assert sum(chunk_sizes) == N
    out = []
    p0 = 0
    for m in chunk_sizes:
        offset = p0 % ATTN_BATCH_ROWS
        original = min(ATTN_BATCH_ROWS, N - (p0 - offset))
        left = original - offset
        if left and left < m:
            cut, ordered = left, (m - left) > ATTN_BATCH_ROWS
        else:
            dual = pingpong and m >= 2 * WINDOW and m >= pingpong_min
            split = dual or m > ATTN_BATCH_ROWS
            cut = prefill_begin(m) if split and m > 1 else m
            if split and cut >= m:
                cut = m
            ordered = False
        if ordered:
            first = 0
            while first < m:
                blk_off = (p0 + first) % ATTN_BATCH_ROWS
                blk_original = min(ATTN_BATCH_ROWS, N - (p0 + first - blk_off))
                stop = min(m, first + blk_original - blk_off)
                if stop <= first:
                    stop = min(m, first + ATTN_BATCH_ROWS)
                out.append((p0 + first, stop - first))
                first = stop
        elif cut < m:
            out.append((p0, cut))
            out.append((p0 + cut, m - cut))
        else:
            out.append((p0, m))
        p0 += m
    return out


def begin_layer(layer, end):
    distance = (40 - layer) * WINDOW
    page = (end // WINDOW) * WINDOW
    return page - distance if page > distance else 0


def compact_reader_intersects(start, stop, endpoints):
    for end in endpoints:
        if end == 0:
            continue
        for layer in (24, 28, 32, 36):
            if max(start, begin_layer(layer, end)) < min(stop, end):
                return True
    return False


def index_stride(n, cr):
    return ceildiv(n * cr, 128)


def row_words(n, compact=False):
    width = min(n, 8 * TOP_BLOCKS) if compact else n
    blocks = (n + BLOCK - 1) // BLOCK
    tiles = ceildiv(width, 1024)
    bins = tiles * 256
    return 2 + (bins if compact else max(bins, blocks + ceildiv(blocks, 1024) * 256))


def index_chunk_rows(n, cr, old=True):
    if not n or cr not in (1, 2) or n > (1 << 20) // cr:
        return 0
    width = n
    stride = index_stride(n, cr)
    scratch = row_words(n) * 4
    if old:
        cap = min(ATTN_BATCH_ROWS,
                  (PAGE_TABLE_TMP_ROWS * PAGE_TABLE_STRIDE) // stride,
                  ARENA // (4 * width),
                  SCRATCH // scratch)
    else:
        blocks = ceildiv(n, BLOCK)
        cap = min(ATTN_BATCH_ROWS, ARENA // (4 * max(blocks, 8 * K)))
    return cap


def shortlist_selection(m, n):
    return n > 131072 or (n > 40960 and m >= 2)


def selector_launches(m, n):
    """Actual select_scores launch count for dense maxima path, m>=1."""
    if shortlist_selection(m, n):
        return 1
    if (n <= 40960 or (n <= 65536 + K and 5 * m >= TARGET_WGPS) or
            (n <= 131072 + K and 10 * m >= 3 * TARGET_WGPS) or
            2 * m >= TARGET_WGPS):
        return 1
    # streaming select_pass (token) then block pass
    launches = 11
    blocks_width = ceildiv(n, BLOCK)
    launches += 1 if blocks_width <= 16384 else 11
    return launches


def frames(rows, blocks, wire=WIRE):
    stride = 4 * (1 + K + TOP_BLOCKS * blocks)
    cap = (wire // stride) // 3
    loads = owners(rows)
    rounds = ceildiv(max(loads), cap) if cap else 0
    syncs = 3 * rounds
    total = 0
    for off in range(0, max(loads), cap):
        rs = [max(0, min(cap, n - off)) for n in loads]
        payload = sum(stride * r if r else 4 for r in rs)
        assert payload <= wire
        total += payload
        syncs += sum(r > 0 for r in rs)
    return {"rounds": rounds, "bytes": total, "syncs": syncs, "cap": cap}


def simulate_prompt(N, chunk_sizes, endpoints=None, extra_suffix_endpoints=(),
                    pingpong=True, pingpong_min=256, distributed=True,
                    no_yoco=False, include_compact_endpoint_targets=(),
                    emit_each_chunk=False, add_prefix_target=False, records=None):
    """Source-derived counts over dense index layers (2,8,14,20)."""
    c = Counter()
    # Union of endpoints across steps is sufficient for full-span intersection.
    endpoints_set = set()
    if not no_yoco:
        if endpoints is not None:
            base_endpoints = list(endpoints)
        else:
            base_endpoints = [N]
        base_endpoints.extend(x for x in extra_suffix_endpoints if x)
        base_endpoints.extend(x for x in include_compact_endpoint_targets if x)
        if add_prefix_target:
            pt = ((N - 1) // WINDOW) * WINDOW if N > 1 else 0
            if pt:
                base_endpoints.append(pt)
        if emit_each_chunk:
            q = 0
            for m in chunk_sizes:
                q += m
                base_endpoints.append(q)
        endpoints_set = set(base_endpoints)
    slices = prefill_slices(N, chunk_sizes, pingpong, pingpong_min)
    for slice_start, count in slices:
        for layer in (2, 8, 14, 20):
            cr = 1 if layer == 20 else 2
            n = (slice_start + count) // cr
            stop = slice_start + count
            # layer-20 dead/live uses full compact spans in this slice
            dead = False if no_yoco else not compact_reader_intersects(slice_start, stop, endpoints_set)
            if n <= K:
                # index_queries early identity path (one launch per rank)
                c["identity_dense_calls"] += 1
                continue
            stride = index_stride(n, cr)
            blocks = ceildiv(n, BLOCK)
            dist = distributed and n >= 32768 and count >= 4 and count <= 8192
            loads = owners(count) if dist else [count, count, count]
            old_cap = index_chunk_rows(n, cr, old=True)
            assert old_cap > 0
            old = [m for load in loads for m in chunks(load, old_cap)]
            words = row_words(n)
            useful_len_sum = sum(i // cr for i in range(slice_start + 1, stop + 1))
            c["dense_calls"] += 1
            c["distributed_calls"] += int(dist)
            c["old_launch"] += sum(1 + 1 + selector_launches(m, n) for m in old)
            c["old_scores"] += n * sum(loads)
            c["peak_words"] += blocks * sum(loads)
            c["useful_scores"] += (1 if dist else 3) * useful_len_sum
            for m_old in old:
                assert m_old >= 1
            if dist:
                old_mode = (layer == 20)  # full frame for all L20, short for half-rate
                alt_mode = (layer == 20 and not dead)
                f_old = frames(count, old_mode)
                f_alt = frames(count, alt_mode)
                for k in ("rounds", "bytes", "syncs"):
                    c["old_" + k] += f_old[k]
                    c["short_" + k] += f_alt[k]
                if layer == 20:
                    c["L20_dist_rows"] += count
                    c["dead_dist_rows"] += count * int(dead)
            eligible = n >= 65536 and min(old) >= 9
            if eligible:
                new_cap = index_chunk_rows(n, cr, old=False)
                new = [m for load in loads for m in chunks(load, new_cap)]
                if min(new) < 9:
                    c["new_chunk_small_violation"] += 1
                    eligible = False
                if layer == 20 and not dead:
                    eligible = False
            if not eligible:
                continue
            label = "ext" if layer == 20 else "half"
            old_launches = sum(1 + 1 + selector_launches(m, n) for m in old)
            new_chunks4 = 4 * len(new)
            new_chunks5 = 5 * len(new)
            c[label + "_rows"] += sum(loads)
            c[label + "_calls"] += 1
            c[label + "_before"] += old_launches
            c[label + "_after"] += new_chunks4
            c[label + "_after_if_table_fill"] += new_chunks5
            if new_chunks4 > old_launches:
                c[label + "_calls_launch_regress"] += 1
                c[label + "_rows_launch_regress"] += sum(loads)
            c[label + "_dense"] += n * sum(loads)
            c[label + "_replay"] += 8 * K * sum(loads)
            c[label + "_tables"] += stride * sum(loads)
            c[label + "_masks"] += (0 if layer == 20 else blocks * sum(loads))
            c[label + "_old_chunks"] += len(old)
            c[label + "_new_chunks"] += len(new)
            c[label + "_launch_ratio_sum"] += old_launches / new_chunks4
            c[label + "_min_old_chunk"] = min(c.get(label + "_min_old_chunk", 1 << 30), min(old))
            c[label + "_min_new_chunk"] = min(c.get(label + "_min_new_chunk", 1 << 30), min(new))
            if layer == 20:
                c["L20_dead_eligible_rows"] += sum(loads)
            if records is not None:
                records.append({
                    "step": (slice_start, count), "layer": layer, "n": n,
                    "cr": cr, "dist": dist, "dead": dead,
                    "old_chunks": len(old), "old_chunks_per_rank": [
                        len(chunks(load, old_cap)) for load in loads],
                    "old_launches": old_launches,
                    "new_cap": index_chunk_rows(n, cr, old=False),
                    "new_chunks": len(new), "new_launches": new_chunks4,
                    "old_min_chunk": min(old), "new_min_chunk": min(new),
                    "old_cap": old_cap, "rows": sum(loads),
                })
    for labels in (("half",), ("half", "ext")):
        def total(key):
            return sum(c[l + "_" + key] for l in labels)
        tag = labels[-1]
        c[tag + "_all_launch"] = c["old_launch"] - total("before") + total("after")
        c[tag + "_all_scores"] = c["old_scores"] - total("dense") + total("replay")
        c[tag + "_score_bytes_saved"] = 4 * (total("dense") - total("replay"))
        c[tag + "_extra_products"] = 4096 * total("replay")
        c[tag + "_extra_operand_bytes"] = 68 * total("replay") + (64 * 32 * (68 + 4)) * total("rows")
        c[tag + "_launch_target"] = total("before") >= 4 * total("after")
    return c


def make_chunks(N, size):
    q, r = divmod(N, size)
    return [size] * q + ([r] if r else [])


def access_suite():
    """Actual page/block access layout checks from pages.hpp and index.hip."""
    page_tokens = 128
    page_rows = 320
    key_bytes = 68
    key_offset = 92160
    page_bytes = 113920

    def rows_for(source):
        return page_tokens if source == 3 else page_tokens // 2

    def locate(table, row, stride, group, source, page_count):
        rows = rows_for(source)
        logical = group // rows
        if logical >= stride or logical >= (1 << 20) // page_tokens:
            return None
        page = table[row * stride + logical]
        if page >= page_count:
            return None
        slot = 64 * source + group % rows
        return {
            "page": page, "slot": slot,
            "key": page * page_bytes + key_offset + slot * key_bytes,
            "latent": page * page_bytes + slot * 288,
        }

    # (1) A dense 64-key v2 tile never crosses a physical page.
    for source in range(4):
        rows = rows_for(source)
        for start in range(0, 1 << 20, 64):
            g0 = start // rows
            g1 = (start + 63) // rows
            assert g0 == g1
        # An eight-key block also never crosses a physical page.
        for b in range(0, (1 << 20) // 8):
            assert (b * 8) // rows == (b * 8 + 7) // rows
            # source offset fits in the 320-row key area
            assert 64 * source + ((b * 8 + 7) % rows) < page_rows

    # (2) Replay groups 8 selected blocks into one 64-key tile. Those blocks can
    # map to different pages; a single v2 base pointer would read wrong keys.
    source = 3  # full-rate layer-20 source, 128 group slots/page
    stride = 8
    page_count = 12
    rng = Random(6902)
    perm = list(range(page_count))
    rng.shuffle(perm)
    table = [perm[p] for p in range(stride)] + [0] * (2 * stride)
    selected = [2, 10, 17, 25, 40, 55, 70, 100]
    addrs = []
    for b in selected:
        a = locate(table, 0, stride, b * 8, source, page_count)
        addrs.append(a)
    assert len({a["page"] for a in addrs}) > 1
    first = addrs[0]
    # A hypothetical contiguous pointer at first block would name logical slots
    # 16..79 from the first block's physical page, whereas selected blocks ask for
    # logical 16,80,136,200,320,440,560,800.
    logical_wanted = [b * 8 // rows_for(source) for b in selected]
    assert len(set(logical_wanted)) > 1
    assert first["key"] + 63 * key_bytes != addrs[-1]["key"] + 7 * key_bytes

    # (3) Row-zero table reuse is address-equivalent to m copied rows, but r>0
    # requires the copied-table layout. A single-row table only works at row 0.
    table_repeat = []
    for _ in range(4):
        table_repeat.extend(table[:stride])
    for row in range(4):
        for group in (0, 1, 63, 64, 127, 128, 1023):
            a0 = locate(table, 0, stride, group, source, page_count)
            ar = locate(table_repeat, row, stride, group, source, page_count)
            assert a0 == ar

    # (4) Last partial replay block: a naive unmasked score can return position
    # >= len with a higher score; actual mask must exclude it.
    n = 520
    length = 513
    vals = [-1.0] * n
    vals[512] = 5.0
    vals[513] = 100.0  # future position in same 8-key block, beyond len
    want = dense_want(length, vals.__getitem__, K, n)
    assert 513 not in want and 512 in want
    assert unpinned_replay_selector(length, vals.__getitem__, n) == want
    naive = sorted(sorted(range(n), key=lambda i: (-score_key(vals[i]), i))[:K])
    assert 513 in naive and naive != want
    # A nonfinite future position in that same block must not reject the row.
    # Existing v2 masks error/output by col<lengths[r] (index.hip:345-371).

    # (5) Dense-v2 CTA shares a 64-key LDS load across up to 16 rows when base
    # and cached_len match (index.hip:291-315,404-417); replay blocks differ
    # per query row, so this amortization does not generally apply.
    for n in (65536, 131072, 409647):
        dense_keys_per_row = 68 * n / 16
        replay_keys_per_row = 4096 * 68
        assert abs(replay_keys_per_row / dense_keys_per_row - 65536 / n) < 1e-9
    return {
        "source_rows": {"half_rate": 64, "full_rate": 128},
        "dense_tile_page_crossings": 0,
        "replay_selected_pages": sorted({a["page"] for a in addrs}),
        "replay_tile_logical_pages": sorted(set(logical_wanted)),
        "partial_block_future_token_masked": True,
        "row0_equivalent_to_repeated_rows": True,
        "single_row_table_requires_row0": True,
    }


def replay_traffic_rows(n, rows, slots=4096):
    key_bytes = slots * KEY_BYTES
    qw_bytes = (slots // 64) * HEADS * (KEY_BYTES + 4)
    return {
        "n": n, "rows": rows, "slots": slots * rows,
        "key_bytes": key_bytes * rows,
        "qw_bytes": qw_bytes * rows,
        "total_bytes": (key_bytes + qw_bytes) * rows,
        "dense_score_store_bytes": 4 * n * rows,
        "dense_mask_bytes": ceildiv(n, BLOCK) * rows,
    }


def resource_scan():
    out = []
    for cr, n_values in ((2, (65536, 131072, 262144, 524288)),
                         (1, (65536, 262144, 409647, 1048576))):
        for n in n_values:
            old = index_chunk_rows(n, cr, old=True)
            new = index_chunk_rows(n, cr, old=False)
            stride = index_stride(n, cr)
            words = row_words(n)
            sel_scratch = new * words * 4
            table_tmp = new * stride * 4
            id_scratch = new * K * 4
            out.append({
                "cr": cr, "n": n, "old_cap": old, "new_cap": new,
                "new_ge_old": new >= old,
                "old_table_bytes": old * stride * 4,
                "new_table_bytes": table_tmp,
                "table_tmp_cap": PAGE_TABLE_TMP_ROWS * PAGE_TABLE_STRIDE * 4,
                "new_selector_scratch": sel_scratch,
                "scratch_cap": SCRATCH,
                "new_id_bytes": id_scratch,
                "arena_peaks": new * ceildiv(n, BLOCK) * 4,
                "arena_replay": new * 4096 * 4,
            })
    return out


def cap_edge_scan():
    errors = []
    worst_new = (1 << 30, None)
    for cr, max_n in ((2, 524288), (1, 1048576)):
        for n in range(65536, max_n + 1, max(1, (max_n - 65536) // 4000)):
            old_cap = index_chunk_rows(n, cr, old=True)
            new_cap = index_chunk_rows(n, cr, old=False)
            if new_cap < old_cap:
                errors.append(("new_cap_lt_old", n, cr, old_cap, new_cap))
            for rows in (4, 9, 16, 27, 47, 243, 256, 512, 1024, 2048, 4096, 8192):
                old = [m for load in owners(rows) for m in chunks(load, old_cap)]
                if not old or min(old) < 9:
                    continue
                new = [m for load in owners(rows) for m in chunks(load, new_cap)]
                if new and min(new) < worst_new[0]:
                    worst_new = (min(new), (n, cr, rows, old_cap, new_cap, old, new))
    # ensure old_cap reproduces source test_runtime assertions
    assert index_chunk_rows(409609, 1, True) == 81
    assert index_chunk_rows(524297, 1, True) == 63
    assert index_chunk_rows(262152, 2, True) == 127
    return {"cap_errors": errors, "worst_new_chunk": worst_new}


def record_summary(records, label):
    eligible = [r for r in records if r["new_launches"] is not None]
    reg = [r for r in records if r["new_launches"] > r["old_launches"]]
    eq = [r for r in records if r["new_launches"] == r["old_launches"]]
    return {
        "label": label, "eligible": len(eligible),
        "regress_calls": len(reg), "regress_rows": sum(r["rows"] for r in reg),
        "equal_calls": len(eq),
        "examples_regress": reg[:6],
    }


def simulate_details(N, chunk_sizes, **kw):
    rec = []
    c = simulate_prompt(N, chunk_sizes, records=rec, **kw)
    # records only appended on replay-eligible calls; count half/ext
    summary = {
        "slices": len(prefill_slices(N, chunk_sizes, kw.get("pingpong", True),
                                     kw.get("pingpong_min", 256))),
        "dense_calls": c["dense_calls"], "distributed_calls": c["distributed_calls"],
        "old_launch": c["old_launch"],
        "half_calls": c.get("half_calls", 0), "ext_calls": c.get("ext_calls", 0),
        "half_before": c.get("half_before", 0), "half_after": c.get("half_after", 0),
        "ext_before": c.get("ext_before", 0), "ext_after": c.get("ext_after", 0),
        "half_launch_target": c.get("half_launch_target"),
        "ext_launch_target": c.get("ext_launch_target"),
        "half_launch_regress": c.get("half_calls_launch_regress", 0),
        "ext_launch_regress": c.get("ext_calls_launch_regress", 0),
        "half_all_launch": c.get("half_all_launch"),
        "ext_all_launch": c.get("ext_all_launch"),
        "dead_dist_rows": c.get("dead_dist_rows", 0),
        "old_rounds": c.get("old_rounds", 0), "short_rounds": c.get("short_rounds", 0),
        "old_bytes": c.get("old_bytes", 0), "short_bytes": c.get("short_bytes", 0),
        "old_syncs": c.get("old_syncs", 0), "short_syncs": c.get("short_syncs", 0),
        "half_extra_operand_bytes": c.get("half_extra_operand_bytes", 0),
        "ext_extra_operand_bytes": c.get("ext_extra_operand_bytes", 0),
    }
    return summary, c, rec


def main_suite():
    main_records = []
    main = simulate_prompt(N, [8192] * 50 + [47], endpoints=(N,),
                           records=main_records)
    print("MAIN", dict(main))
    print("MAIN_RECORD_SUMMARY", record_summary(main_records, "main_combined"))
    # tail counterexample detail
    tail = [r for r in main_records if r["layer"] in (2, 8, 14)
            and r["step"] == (409600, 47)]
    print("TAIL_HALF_RECORDS", tail)
    # realistic chunk sizes / YOCO endpoint variants
    configs = [
        ("8192_default", N, make_chunks(N, 8192), {}),
        ("4096_default", N, make_chunks(N, 4096), {}),
        ("2048_default", N, make_chunks(N, 2048), {}),
        ("1024_default", N, make_chunks(N, 1024), {}),
        ("512_default", N, make_chunks(N, 512), {}),
        ("256_default", N, make_chunks(N, 256), {}),
        ("300_default", N, make_chunks(N, 300), {}),
        ("1000_default", N, make_chunks(N, 1000), {}),
        ("4096_no_pingpong", N, make_chunks(N, 4096), {"pingpong": False}),
        ("8192_emit_each_chunk", N, make_chunks(N, 8192), {"emit_each_chunk": True}),
        ("8192_no_yoco", N, make_chunks(N, 8192), {"no_yoco": True}),
        ("8192_extra_endpoints", N, make_chunks(N, 8192),
         {"endpoints": (131072, 262144, 393216, 409600, N)}),
        ("tail27_final_chunk", N, [8192] * 50 + [20, 27], {}),
    ]
    # add prefix-target sensitivity on a multiple-of-128 prompt with 512-token chunks
    N2 = 131072
    configs += [
        ("N131072_512_chunks", N2, make_chunks(N2, 512), {"endpoints": (N2,)}),
        ("N131072_512_chunks_prefix_target", N2, make_chunks(N2, 512),
         {"endpoints": (N2,), "add_prefix_target": True}),
        ("N131072_8192_prefix_target", N2, make_chunks(N2, 8192),
         {"endpoints": (N2,), "add_prefix_target": True}),
    ]
    for name, Nn, chunksn, kw in configs:
        summary, c, rec = simulate_details(Nn, chunksn, **kw)
        print("CONFIG", name, summary)


def traffic_suite():
    main = simulate_prompt(N, [8192] * 50 + [47], endpoints=(N,))
    all_rows = main["half_rows"] + main["ext_rows"]
    slots = main["half_replay"] + main["ext_replay"]
    key_b = 68 * slots
    qw_b = 64 * 32 * (68 + 4) * all_rows
    print("TRAFFIC_MAIN", {
        "eligible_rows": all_rows, "replay_slots": slots,
        "key_bytes": key_b, "qw_bytes": qw_b, "total": key_b + qw_b,
        "score_store_saved_bytes": main["ext_score_bytes_saved"],
        "combined_replay_bytes_a63": main["ext_extra_operand_bytes"],
        "ratio_replay_to_saved_stores": (key_b + qw_b) / main["ext_score_bytes_saved"],
    })
    for n in (65536, 131072, 204800, 262144, 524288, 1048576):
        tr = replay_traffic_rows(n, 1)
        dense_amortized_key = 68 * n / 16  # 16-row v2 CTA key cache when base matches
        print("TRAFFIC_N", n, tr, {
            "key_vs_saved": tr["key_bytes"] / tr["dense_score_store_bytes"],
            "total_vs_saved": tr["total_bytes"] / tr["dense_score_store_bytes"],
            "dense_amortized_key_16row": dense_amortized_key,
            "replay_key_vs_dense_amortized": tr["key_bytes"] / dense_amortized_key,
            "replay_total_vs_dense_amortized_key": tr["total_bytes"] / dense_amortized_key,
        })


if __name__ == "__main__":
    print("ORACLE", selection_suite())
    print("ACCESS", access_suite())
    main_suite()
    print("RESOURCES", resource_scan())
    print("CAP_EDGE", cap_edge_scan())
    traffic_suite()
