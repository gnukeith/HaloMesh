#!/usr/bin/env python3
"""Audit archived sanitized W2 dense-vs-sparse summaries (development CPU only).

The harness never executes upstream code. It parses archived summaries, re-derives
route populations and byte totals from the source-defined deterministic generators,
checks internal consistency and numerical-law properties on synthetic data, rejects
incompatible comparisons, and reports recurring/excluded costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections import Counter, OrderedDict, defaultdict
from fractions import Fraction
from functools import lru_cache

PIN_MANIFEST = "d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59"
DEFAULT_INPUTS = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons"

# W2 routed MXFP4 geometry (all relu2_w2 versions).
N_W2 = 1536
K_W2 = 2400
G_W2 = 75
TOPK = 10
ARENA = 36
EXPERT_BYTES = N_W2 * (K_W2 // 2) + N_W2 * G_W2  # 1,958,400
assert EXPERT_BYTES == 1_958_400

# W1 fused geometry (different operator, same bytes/expert).
N_W1 = 2400
K_W1 = 1536
NG_W1 = 75
G_W1 = 48

# BF16 trunk W2 geometry.
N_BF16 = 5632
K_BF16 = 7552
K_BF16_SHARED = 2432
SPLITS_BF16 = 16

SVALS_W2 = [0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0]
M_VALUES = [4, 1]
U_BY_M = {4: 36, 1: 10}
US_W2 = {4: 36, 1: 10}

RUN_FILES = OrderedDict(
    [
        ("w2_v1", "runs/relu2_bitmask_w2_bench.txt"),
        ("w2_v2", "runs/relu2_w2_v2_bench.txt"),
        ("w2_v3", "runs/relu2_w2_v3_bench.txt"),
        ("w2_v4", "runs/relu2_w2_v4_bench.txt"),
        ("bf16_v1", "runs/bf16_relu2_w2_bench.txt"),
        ("bf16_v2", "runs/bf16_relu2_w2_v2_bench.txt"),
        ("w1_fused_v3", "runs/w1_relu2_fused_v3_bench.txt"),
    ]
)
FILE_TO_FAMILY = {v: k for k, v in RUN_FILES.items()}

FAMILY_META = {
    "w2_v1": {
        "operator": "routed MXFP4 W2 down_proj",
        "precision": "MXFP4 (E2M1+E8M0) weights, F32 activations/output",
        "geometry": "N=1536 K=2400 G=75 arena=36",
        "layout_pair": ("dense SwizzlePanel16 row-major", "gated neuron-major"),
        "law": "w2_canonical_fma_tree",
        "parity_definition": "dense-vs-gated bitwise on sweep; no build_err; no canonical oracle in run",
        "clock_scope": "cold-flush AB/BA median of 10; build_ms excluded from speedup; no traffic bytes",
        "route_population": "fixed M=4/U=36 (32 C1+4 C2), M=1/U=10; symmetric permutation zeros",
        "strict_pair": False,
        "strict_reasons": ["LAYOUT_CONTROL_MISMATCH", "PARITY_WEAK_NO_BUILD_ERR", "NO_CANONICAL_ORACLE"],
        "build_included_in_gated": False,
        "byte_scope": "logical unique bytes only; no traffic fields",
    },
    "w2_v2": {
        "operator": "routed MXFP4 W2 down_proj",
        "precision": "MXFP4 (E2M1+E8M0) weights, F32 activations/output",
        "geometry": "N=1536 K=2400 G=75 arena=36",
        "layout_pair": ("v2 neuron-major", "v2 neuron-major"),
        "law": "w2_canonical_fma_tree",
        "parity_definition": "dense-vs-gated bitwise + err=0 + build_err=0; no canonical oracle in run",
        "clock_scope": "cold-flush AB/BA median of 10; build_ms excluded from speedup; logical bytes only",
        "route_population": "fixed M=4/U=36 (32 C1+4 C2), M=1/U=10; symmetric permutation zeros",
        "strict_pair": True,
        "strict_reasons": [],
        "build_included_in_gated": False,
        "byte_scope": "logical unique bytes only",
    },
    "w2_v3": {
        "operator": "routed MXFP4 W2 down_proj",
        "precision": "MXFP4 (E2M1+E8M0) weights, F32 activations/output",
        "geometry": "N=1536 K=2400 G=75 arena=36",
        "layout_pair": ("v3 64-row tile layout", "v3 64-row tile layout"),
        "law": "w2_canonical_fma_tree",
        "parity_definition": "verify CPU canonical vs GPU dense/gated small shape + sweep dense-vs-gated + build_err=0",
        "clock_scope": "cold-flush AB/BA median of 10; build_ms excluded; C-pass traffic bytes (no out bytes)",
        "route_population": "fixed M=4/U=36 (32 C1+4 C2), M=1/U=10; symmetric permutation zeros",
        "strict_pair": True,
        "strict_reasons": [],
        "build_included_in_gated": False,
        "byte_scope": "logical unique bytes; traffic=C-weighted weight passes, no output bytes",
        "control_note": "dense and gated both use one-token passes; C=2 entries re-read weights twice",
    },
    "w2_v4": {
        "operator": "routed MXFP4 W2 down_proj",
        "precision": "MXFP4 (E2M1+E8M0) weights, F32 activations/output",
        "geometry": "N=1536 K=2400 G=75 arena=36",
        "layout_pair": ("v4 128-row tile layout", "v4 128-row tile layout"),
        "law": "w2_canonical_fma_tree",
        "parity_definition": "verify SPECIAL+FAST canonical vs GPU dense/gated + sweep dense-vs-gated + build_err=0",
        "clock_scope": "cold-flush AB/BA median of 10; build_ms excluded; traffic=logical+out bytes",
        "route_population": "fixed M=4/U=36 (32 C1+4 C2), M=1/U=10; symmetric permutation zeros",
        "strict_pair": True,
        "strict_reasons": [],
        "build_included_in_gated": False,
        "byte_scope": "logical unique bytes; traffic=logical+out bytes",
        "control_note": "dense and gated both use C=2 paired one-pass fast path",
    },
    "bf16_v1": {
        "operator": "BF16 trunk W2 down_proj (dense + shared experts)",
        "precision": "BF16 weights, F32 activations/output",
        "geometry": "N=5632 K=7552/2432 single TP3 shard",
        "layout_pair": ("transposed BF16 col layout", "same raw col layout; bf12 CSR differs"),
        "law": "bf16_single_chain",
        "parity_definition": "full CPU reference vs GPU dense/sparse/bf12 bitwise memcmp (synthetic positives)",
        "clock_scope": "cold-flush AB/BA median of 12 (source); sparse/bf12 include build kernel; host readback excluded",
        "route_population": "iid/correlation rho synthetic active union over T=1..4",
        "strict_pair": True,
        "strict_reasons": [],
        "build_included_in_gated": True,
        "byte_scope": "weights only (no partial/reduce, not printed per point)",
    },
    "bf16_v2": {
        "operator": "BF16 trunk W2 down_proj (dense + shared experts)",
        "precision": "BF16 weights, F32 activations/output",
        "geometry": "N=5632 K=7552/2432, Split-K=16",
        "layout_pair": ("uint4 row-tile col layout", "same uint4 layout; Split-K=16"),
        "law": "bf16_splitk16_tree",
        "parity_definition": "dense-vs-gated full bitwise + 32-row host oracle subset + list/build_err/err checks",
        "clock_scope": "each stage cold-flushed; dense=median(proj+reduce); gated=median(build+proj+reduce)",
        "route_population": "iid/correlation rho synthetic active union over T=1,4",
        "strict_pair": True,
        "strict_reasons": [],
        "build_included_in_gated": True,
        "byte_scope": "weights only (partial/reduce/output omitted from dense_bytes/gated_bytes)",
    },
    "w1_fused_v3": {
        "operator": "W1 up_proj + clamped relu2 + bitmask (not W2 dense-vs-sparse)",
        "precision": "MXFP4 (E2M1+E8M0) weights, F32 x/mid/masks",
        "geometry": "N=2400 K=1536 NG=75 G=48 arena=36",
        "layout_pair": ("W1 coalesced tile v2/v3", "unfused W1 + standalone builder"),
        "law": "w1_fused_operator",
        "parity_definition": "CPU oracle vs v2/v3/unfused on mid+masks; W2 v2 mask contract; SPECIAL err bits",
        "clock_scope": "cold-flush AB/BA median; unfused=W1+builder single event; build_ms separate cold",
        "route_population": "fixed M=4/U=36, M=1/U=10; fixture forces exact per-expert active count",
        "strict_pair": False,
        "strict_reasons": ["DIFFERENT_OPERATOR_W1_VS_W2", "NOT_A_DENSE_VS_SPARSE_PAIR"],
        "build_included_in_gated": False,
        "byte_scope": "warp_bytes=U*1,958,400 constant; sparsity affects activations/masks only",
    },
}


def add_diag(bag, code, detail, file=None):
    bag.append({"code": code, "detail": detail, "file": file})


def parse_float(val):
    return float(val)


def parse_int(val):
    if isinstance(val, int):
        return val
    s = str(val)
    if s.startswith("0x") or s.startswith("0X"):
        return int(s, 16)
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return int(float(s))


KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


def parse_kv_line(line):
    out = OrderedDict()
    for m in KV_RE.finditer(line):
        out[m.group(1)] = m.group(2)
    return out


def split_diff_zero(val):
    return all(parse_int(x) == 0 for x in str(val).split("/"))


def interval_tokens(text, decimals):
    val = float(text)
    half = 0.5 * (10.0 ** (-decimals))
    return val - half, val + half


def ratio_print_consistent(num_s, den_s, ratio_s, dnum, dden, dratio):
    nlo, nhi = interval_tokens(num_s, dnum)
    dlo, dhi = interval_tokens(den_s, dden)
    if dlo <= 0.0 or nhi <= 0.0:
        return False
    lo = nlo / dhi
    hi = nhi / dlo
    rlo, rhi = interval_tokens(ratio_s, dratio)
    return max(lo, rlo) <= min(hi, rhi) + 1e-12


def value_x_k_consistent(bytes_s, ms_s, gbps_s, dms, dgbps):
    blo = float(bytes_s)
    mlo, mhi = interval_tokens(ms_s, dms)
    if mlo <= 0.0:
        return False
    lo = blo / (mhi * 1.0e6)
    hi = blo / (mlo * 1.0e6)
    glo, ghi = interval_tokens(gbps_s, dgbps)
    return max(lo, glo) <= min(hi, ghi) + 1e-9


# ---------------------------------------------------------------------------
# Exact float32 helpers (synthetic verification only; no upstream execution)
# ---------------------------------------------------------------------------

def is_nan_bits(b):
    return (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF) != 0


def is_inf_bits(b):
    return (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF) == 0


def is_zero_bits(b):
    return (b & 0x7FFFFFFF) == 0


def _bits_to_frac(b):
    sign = -1 if (b & 0x80000000) else 1
    exp = (b >> 23) & 0xFF
    mant = b & 0x007FFFFF
    if exp == 0:
        val = Fraction(mant, 1 << 149)
    else:
        val = Fraction((1 << 23) | mant, 1 << 23) * _pow2(exp - 127)
    return sign * val


def _pow2(e):
    if e >= 0:
        return Fraction(1 << e, 1)
    return Fraction(1, 1 << (-e))


def _floor_log2_frac(ax):
    n, d = ax.numerator, ax.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        if n < (d << e):
            e -= 1
    else:
        if (n << (-e)) < d:
            e -= 1
    return e


def _round_half_even(fr):
    q, r = divmod(fr.numerator, fr.denominator)
    twice = 2 * r
    if twice > fr.denominator or (twice == fr.denominator and (q & 1)):
        q += 1
    return q


def frac_to_f32_bits(x):
    if not isinstance(x, Fraction):
        x = Fraction(x)
    if x == 0:
        return 0
    sign = 0x80000000 if x < 0 else 0
    ax = abs(x)
    e = _floor_log2_frac(ax)
    if e < -126:
        q = _round_half_even(ax / _pow2(-149))
        if q == 0:
            return sign
        if q >= (1 << 23):
            return sign | 0x00800000
        return sign | q
    q = _round_half_even(ax / _pow2(e - 23))
    if q == (1 << 24):
        e += 1
        q = 1 << 23
    if e > 127:
        return sign | 0x7F800000
    return sign | ((e + 127) << 23) | (q - (1 << 23))


def f32_add_bits(a, b):
    if is_nan_bits(a) or is_nan_bits(b):
        return 0x7FC00000
    if is_inf_bits(a) and is_inf_bits(b):
        if ((a ^ b) & 0x80000000):
            return 0x7FC00000
        return a
    if is_inf_bits(a):
        return a
    if is_inf_bits(b):
        return b
    if is_zero_bits(a) and is_zero_bits(b):
        return 0x80000000 if (a == 0x80000000 and b == 0x80000000) else 0
    x = _bits_to_frac(a) + _bits_to_frac(b)
    if x == 0:
        return 0
    return frac_to_f32_bits(x)


def f32_mul_bits(a, b):
    if is_nan_bits(a) or is_nan_bits(b):
        return 0x7FC00000
    s = (a ^ b) & 0x80000000
    if is_inf_bits(a) or is_inf_bits(b):
        if is_zero_bits(a) or is_zero_bits(b):
            return 0x7FC00000
        return s | 0x7F800000
    if is_zero_bits(a) or is_zero_bits(b):
        return s
    return frac_to_f32_bits(_bits_to_frac(a) * _bits_to_frac(b))


def f32_fma_bits(a, b, c):
    if is_nan_bits(a) or is_nan_bits(b) or is_nan_bits(c):
        return 0x7FC00000
    if (is_inf_bits(a) and is_zero_bits(b)) or (is_inf_bits(b) and is_zero_bits(a)):
        return 0x7FC00000
    if is_inf_bits(a) or is_inf_bits(b):
        ps = (a ^ b) & 0x80000000
        if is_inf_bits(c):
            if ((ps ^ c) & 0x80000000):
                return 0x7FC00000
            return ps | 0x7F800000
        return ps | 0x7F800000
    if is_inf_bits(c):
        return c
    if is_zero_bits(a) or is_zero_bits(b):
        ps = (a ^ b) & 0x80000000
        if is_zero_bits(c):
            return 0x80000000 if (ps == 0x80000000 and c == 0x80000000) else 0
        return c
    if is_zero_bits(c):
        x = _bits_to_frac(a) * _bits_to_frac(b)
        if x == 0:
            return 0x80000000 if (((a ^ b) & 0x80000000) and c == 0x80000000) else 0
        return frac_to_f32_bits(x)
    x = _bits_to_frac(a) * _bits_to_frac(b) + _bits_to_frac(c)
    if x == 0:
        return 0
    return frac_to_f32_bits(x)


def py_float_to_f32_bits(x):
    return frac_to_f32_bits(Fraction(x))


def f32_bits_to_py(b):
    return float(_bits_to_frac(b))


# ---------------------------------------------------------------------------
# Weight decode (reproduced from source definitions; all bit operations)
# ---------------------------------------------------------------------------

E2M1_TABLE_BITS = [
    0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
    0x40000000, 0x40400000, 0x40800000, 0x40C00000,
    0x00000000, 0xBF000000, 0xBF800000, 0xBFC00000,
    0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
]
TWO_M64 = 0x1F800000  # 2^-64
TWO_M63 = 0x20000000  # 2^-63


def canonical_weight_bits(nib, sc):
    if nib == 0 or nib == 8:
        ebits = 0
    else:
        m = nib & 7
        mag = (m * 0x3F000000) if m < 2 else ((252 + m) << 22)
        ebits = (mag | ((nib & 8) << 28)) & 0xFFFFFFFF
    if sc == 0xFF:
        return 0x7FC00000
    if sc == 0:
        return f32_mul_bits(f32_mul_bits(ebits, TWO_M64), TWO_M63)
    return f32_mul_bits(ebits, (sc & 0xFF) << 23)


def v2_weight_bits(nib, sc):
    m = nib & 7
    mag = (m * 0x3F000000) if m < 2 else ((252 + m) << 22)
    sign = ((nib & 8) << 28) if m != 0 else 0
    e = (mag | sign) & 0xFFFFFFFF
    w_norm = f32_mul_bits(e, (sc & 0xFF) << 23)
    w_zero = f32_mul_bits(f32_mul_bits(e, TWO_M64), TWO_M63)
    wb = w_zero if sc == 0 else w_norm
    if sc == 0xFF:
        wb = 0x7FC00000
    return wb


def v2_weight_fast_bits(nib, sc):
    m = nib & 7
    mag = (m * 0x3F000000) if m < 2 else ((252 + m) << 22)
    sign = (nib & 8) << 28
    eb = 0 if m == 0 else ((mag | sign) & 0xFFFFFFFF)
    return f32_mul_bits(eb, (sc << 23) & 0xFFFFFFFF)


def v3_weight_bits(nib, sc):
    return v2_weight_bits(nib, sc)


def v3_weight_fast_bits(nib, sc):
    m = nib & 7
    sign = ((nib & 8) << 28) if m != 0 else 0
    if m == 0:
        mag = 0
    elif m == 1:
        mag = 0x00400000 if sc == 1 else ((sc - 1) << 23)
    else:
        mag = ((sc + (m >> 1) - 1) << 23) | ((m & 1) << 22)
    return (mag | sign) & 0xFFFFFFFF


def v4_weight_bits(nib, sc):
    return v2_weight_bits(nib, sc)


def v4_weight_fast_bits(nib, sc):
    return f32_mul_bits(E2M1_TABLE_BITS[nib & 15], (sc & 0xFF) << 23)


def scale_word_bad_bits(sw):
    sw &= 0xFFFFFFFF
    zero_bad = (sw - 0x01010101) & (~sw) & 0x80808080
    ge253_bad = (((sw & 0x7F7F7F7F) + 0x03030303) & 0x80808080) & (sw & 0x80808080)
    return (zero_bad | ge253_bad) != 0


def scale_word_bad_scalar(sw):
    for b in range(4):
        v = (sw >> (8 * b)) & 0xFF
        if v < 1 or v > 252:
            return True
    return False


# ---------------------------------------------------------------------------
# Route / activation generators (source-defined synthetic fixtures)
# ---------------------------------------------------------------------------

MASK64 = (1 << 64) - 1


def sm64(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def gcd_u32(a, b):
    while b:
        a, b = b, a % b
    return a


def make_mid_rows(rows, K, s, seed):
    active = K
    if s >= 1.0:
        active = 0
    elif s > 0.0:
        zeros = int(s * float(K) + 0.5)
        active = 0 if zeros >= K else K - zeros
    out = []
    for r in range(rows):
        h0 = sm64(seed ^ ((r * 0x9E3779B97F4A7C15) & MASK64))
        mult = (h0 & 0x7FFFFFFF) | 1
        while gcd_u32(mult, K) != 1:
            mult += 2
        mult &= 0xFFFFFFFF
        off = sm64(h0 + 7) % K
        row = bytearray(K)
        if active >= K:
            row = bytearray([1]) * K
        elif active > 0:
            for k in range(K):
                if ((k * mult + off) % K) < active:
                    row[k] = 1
        out.append(row)
    return out, active


def make_route_entries(M, top_k=TOPK):
    ids = []
    if M == 1:
        ids = list(range(top_k))
    elif M == 4:
        ids = list(range(10)) + list(range(10, 20)) + list(range(20, 30))
        ids += list(range(30, 36)) + list(range(0, 4))
    else:
        raise ValueError("unsupported route fixture")
    entries = []
    index = {}
    for q, eid in enumerate(ids):
        if eid not in index:
            index[eid] = len(entries)
            entries.append(
                {"expert_id": eid, "token_mask": 0, "slots": [0, 0, 0, 0]}
            )
        z = entries[index[eid]]
        m = q // top_k
        sl = q % top_k
        if (z["token_mask"] >> m) & 1:
            raise ValueError("duplicate route")
        z["token_mask"] |= 1 << m
        z["slots"][m] = sl
    return entries


def entry_active_rows(e, M, top_k=TOPK):
    return [m * top_k + e["slots"][m] for m in range(M) if (e["token_mask"] >> m) & 1]


def mix32(i):
    i &= 0xFFFFFFFF
    i ^= i >> 16
    i = (i * 0x7FEB352D) & 0xFFFFFFFF
    i ^= i >> 15
    i = (i * 0x846CA68B) & 0xFFFFFFFF
    i ^= i >> 16
    return i & 0xFFFFFFFF


@lru_cache(maxsize=None)
def bf16_active_count(K, T, s, rho):
    seed = 187

    def draw():
        nonlocal seed
        seed = (seed + 1) & 0xFFFFFFFF
        return mix32(seed) * (2.0 ** -32)

    active = [False] * K
    for k in range(K):
        shared = draw() < rho
        live = draw() >= s
        for _t in range(T):
            if live if shared else (draw() >= s):
                _ = draw()
                active[k] = True
    return sum(active)


@lru_cache(maxsize=None)
def reproduce_w2_point(M, si, s):
    seed = 0xB0000000 ^ (M << 20) ^ (si * 0x10001)
    rows = M * TOPK
    mid, active_per_row = make_mid_rows(rows, K_W2, s, seed)
    entries = make_route_entries(M)
    U = len(entries)
    zero_count = sum(K_W2 - active_per_row for _ in range(rows))
    zero_frac = zero_count / float(rows * K_W2)
    act_neurons = 0
    act_groups = 0
    pass_nibble_bytes = 0
    c_dist = Counter()
    entry_active = []
    total_rows = 0
    for e in entries:
        rs = entry_active_rows(e, M)
        C = len(rs)
        c_dist[C] += 1
        total_rows += C
        masks = []
        for g in range(G_W2):
            word = 0
            for j in range(32):
                k = (g << 5) + j
                if any(mid[r][k] for r in rs):
                    word |= 1 << j
            masks.append(word)
        counts = [sum((masks[g] >> j) & 1 for g in range(G_W2)) for j in range(32)]
        az = sum(counts)
        act_neurons += az
        act_groups += sum(1 for w in masks if w)
        pass_nibble_bytes += C * az * (N_W2 // 2)
        entry_active.append(az)
    dense_bytes = U * EXPERT_BYTES
    gated_bytes = (
        act_neurons * (N_W2 // 2) + act_groups * N_W2 + U * 64 + act_neurons
    )
    out_bytes = sum(
        len(entry_active_rows(e, M)) * N_W2 * 4 for e in entries
    )
    dense_traffic_v3 = total_rows * EXPERT_BYTES
    gated_traffic_v3 = (
        pass_nibble_bytes + act_groups * N_W2 + U * 64 + act_neurons
    )
    dense_traffic_v4 = dense_bytes + out_bytes
    gated_traffic_v4 = gated_bytes + out_bytes
    return {
        "M": M,
        "U": U,
        "s": s,
        "si": si,
        "rows": rows,
        "active_per_row": active_per_row,
        "zero_frac": zero_frac,
        "entry_c_dist": dict(c_dist),
        "total_rows": total_rows,
        "entry_active_neurons": entry_active,
        "active_neurons": act_neurons,
        "active_groups": act_groups,
        "pass_nibble_bytes": pass_nibble_bytes,
        "dense_bytes": dense_bytes,
        "gated_bytes": gated_bytes,
        "byte_reduction": 100.0 * (1.0 - float(gated_bytes) / float(dense_bytes)),
        "out_bytes": out_bytes,
        "dense_traffic_v3": dense_traffic_v3,
        "gated_traffic_v3": gated_traffic_v3,
        "dense_traffic_v4": dense_traffic_v4,
        "gated_traffic_v4": gated_traffic_v4,
    }


# ---------------------------------------------------------------------------
# Summary parsing
# ---------------------------------------------------------------------------

BF16_V1_POINT_RE = re.compile(
    r"^K=(\d+) T=(\d+) s=([0-9.]+) rho=([0-9.]+) active=(\d+) diffs=(\d+) "
    r"medians_ms dense=([0-9.]+) sparse=([0-9.]+) bf12=([0-9.]+)$"
)
BF16_V1_HEADER_RE = re.compile(
    r"^K=(\d+) device=(\d+) host=(\d+) total=(\d+) bytes$"
)


def parse_run_text(family, relpath, text):
    info = {
        "family": family,
        "file": relpath,
        "sha": None,
        "headers": [],
        "alloc": None,
        "shards": [],
        "points": [],
        "special": [],
        "sweep_end": None,
        "wall_ms": None,
        "exit": None,
        "raw_lines": len(text.splitlines()),
    }
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("REMOTE_SHA="):
            info["sha"] = line.split("=", 1)[1].strip()
        elif line.startswith("BENCH_DEVICE "):
            info["headers"].append(parse_kv_line(line))
        elif line.startswith("BENCH_ALLOC "):
            info["alloc"] = parse_kv_line(line)
        elif line.startswith("SHARD "):
            info["shards"].append(parse_kv_line(line))
        elif BF16_V1_HEADER_RE.match(line):
            m = BF16_V1_HEADER_RE.match(line)
            info["headers"].append(
                {
                    "kind": "bf16_v1_header",
                    "K": m.group(1),
                    "device": m.group(2),
                    "host": m.group(3),
                    "total": m.group(4),
                }
            )
        elif line.startswith("RESULT "):
            info["points"].append(
                {"kind": "RESULT", "fields": parse_kv_line(line), "raw": raw}
            )
        elif line.startswith("POINT "):
            info["points"].append(
                {"kind": "POINT", "fields": parse_kv_line(line), "raw": raw}
            )
        elif line.startswith("SPECIAL "):
            info["special"].append(
                {"kind": "SPECIAL", "fields": parse_kv_line(line), "raw": raw}
            )
        elif BF16_V1_POINT_RE.match(line):
            m = BF16_V1_POINT_RE.match(line)
            info["points"].append(
                {
                    "kind": "BF16_V1",
                    "fields": {
                        "K": m.group(1),
                        "T": m.group(2),
                        "s": m.group(3),
                        "rho": m.group(4),
                        "active": m.group(5),
                        "diffs": m.group(6),
                        "dense": m.group(7),
                        "sparse": m.group(8),
                        "bf12": m.group(9),
                    },
                    "raw": raw,
                }
            )
        elif line.startswith("SWEEP_END"):
            info["sweep_end"] = parse_kv_line(line)
        elif line.startswith("WALL_MS="):
            kv = parse_kv_line(line)
            info["wall_ms"] = parse_int(kv.get("WALL_MS", "0"))
            info["exit"] = parse_int(kv.get("EXIT", "0"))
    return info


# ---------------------------------------------------------------------------
# Audit individual families
# ---------------------------------------------------------------------------

def audit_w2_run(info, errors, warnings):
    fam = info["family"]
    f = info["file"]
    meta = FAMILY_META[fam]
    res = {
        "family": fam,
        "file": f,
        "sha": info["sha"],
        "meta": meta,
        "points": [],
        "reproduced": {},
        "warnings": [],
        "errors": [],
    }
    if not info["sha"]:
        add_diag(errors, "REMOTE_SHA_MISSING", f"{fam}: REMOTE_SHA absent", f)
    if len(info["headers"]) != 1:
        add_diag(errors, "HEADER_MISMATCH", f"{fam}: expected one BENCH_DEVICE header", f)
    hdr = info["headers"][0] if info["headers"] else {}
    expected_hdr = {
        "arch": "gfx1151",
        "N": str(N_W2),
        "K": str(K_W2),
        "G": str(G_W2),
        "arena": str(ARENA),
        "flush_mb": "64",
        "reps": "10",
        "warmup": "2",
    }
    for k, v in expected_hdr.items():
        if str(hdr.get(k)) != v:
            add_diag(
                errors,
                "HEADER_GEOMETRY_MISMATCH",
                f"{fam}: header {k}={hdr.get(k)} expected {v}",
                f,
            )
    if fam in ("w2_v3", "w2_v4"):
        if not info["alloc"]:
            add_diag(errors, "MISSING_ALLOC_BUDGET", f"{fam}: BENCH_ALLOC missing", f)
        else:
            lim = info["alloc"].get("limit_mib")
            if lim != "200.00":
                add_diag(
                    errors,
                    "ALLOC_LIMIT_MISMATCH",
                    f"{fam}: limit_mib={lim} expected 200.00",
                    f,
                )
    else:
        res["warnings"].append(
            {"code": "NO_ALLOC_BUDGET_PRINTED", "detail": f"{fam}: peak/alloc budget not printed"}
        )
    exp_n = 12 if fam == "w2_v1" else 14
    if len(info["points"]) != exp_n:
        add_diag(
            errors,
            "POINT_COUNT_MISMATCH",
            f"{fam}: got {len(info['points'])} points expected {exp_n}",
            f,
        )
    sweep = info["sweep_end"] or {}
    if parse_int(sweep.get("parity_points", "-1")) != len(info["points"]):
        add_diag(
            errors,
            "SUMMARY_PARITY_POINTS_MISMATCH",
            f"{fam}: SWEEP_END parity_points={sweep.get('parity_points')} points={len(info['points'])}",
            f,
        )
    # Expected route/byte reproduction cache keyed by (M, si).
    all_point_ok = True
    seen_keys = set()
    svals_expected = SVALS_W2 if fam != "w2_v1" else SVALS_W2[:6]
    # Config order in source: M=4 then M=1, si inner.
    cfg_order = [(M, si, s) for M in M_VALUES for si, s in enumerate(svals_expected)]
    if len(info["points"]) != len(cfg_order):
        cfg_order_iter = []
    else:
        cfg_order_iter = cfg_order
    for idx, p in enumerate(info["points"]):
        fields = p["fields"]
        tag = f"{fam}[{idx}]"
        if idx < len(cfg_order_iter):
            exp_M, exp_si, exp_s = cfg_order_iter[idx]
        else:
            exp_M = exp_si = exp_s = None
        missing = []
        required = [
            "M", "U", "s", "zero_frac", "dense_ms", "gated_ms", "speedup",
            "dense_mean", "gated_mean", "build_ms", "dense_bytes", "gated_bytes",
            "byte_reduction", "parity_diffs", "err", "verdict",
        ]
        if fam != "w2_v1":
            required += ["dense_gbps", "gated_gbps"]
        if fam == "w2_v2":
            required.append("build_err")
        if fam in ("w2_v3", "w2_v4"):
            required += [
                "build_err", "dense_traffic_bytes", "gated_traffic_bytes",
                "dense_traffic_gbps", "gated_traffic_gbps",
            ]
        for k in required:
            if k not in fields:
                missing.append(k)
                add_diag(errors, "MISSING_FIELD", f"{tag}: missing {k}", f)
        if missing:
            res["points"].append({"index": idx, "raw": p["raw"], "fields": fields, "errors": missing})
            all_point_ok = False
            continue
        try:
            M = parse_int(fields["M"])
            U = parse_int(fields["U"])
            s = parse_float(fields["s"])
            zero_frac = parse_float(fields["zero_frac"])
            dense_ms = parse_float(fields["dense_ms"])
            gated_ms = parse_float(fields["gated_ms"])
            speedup = parse_float(fields["speedup"])
            dense_mean = parse_float(fields["dense_mean"])
            gated_mean = parse_float(fields["gated_mean"])
            build_ms = parse_float(fields["build_ms"])
            dense_bytes = parse_int(fields["dense_bytes"])
            gated_bytes = parse_int(fields["gated_bytes"])
            byte_reduction = parse_float(fields["byte_reduction"])
            parity_diffs = parse_int(fields["parity_diffs"])
            err = parse_int(fields["err"])
            dense_gbps = parse_float(fields["dense_gbps"]) if "dense_gbps" in fields else None
            gated_gbps = parse_float(fields["gated_gbps"]) if "gated_gbps" in fields else None
            verdict = fields["verdict"]
        except (ValueError, KeyError) as exc:
            add_diag(errors, "FIELD_PARSE_ERROR", f"{tag}: {exc}", f)
            all_point_ok = False
            continue
        build_err = parse_int(fields["build_err"]) if "build_err" in fields else 0
        has_build_err = "build_err" in fields
        key = (M, round(s, 6))
        if key in seen_keys:
            add_diag(errors, "DUPLICATE_POINT", f"{tag}: duplicate {key}", f)
        seen_keys.add(key)
        if exp_M is not None:
            if M != exp_M or abs(s - exp_s) > 1e-9 or U != U_BY_M.get(M):
                add_diag(
                    errors,
                    "ROUTE_CONFIG_MISMATCH",
                    f"{tag}: got M={M} U={U} s={s} expected M={exp_M} U={U_BY_M.get(exp_M)} s={exp_s}",
                    f,
                )
        if M not in U_BY_M or U != U_BY_M[M]:
            add_diag(errors, "ROUTE_POPULATION_MISMATCH", f"{tag}: bad M/U {M}/{U}", f)
        # Reproduction from source generator.
        if exp_si is not None:
            rep = reproduce_w2_point(M, exp_si, SVALS_W2[exp_si])
        else:
            nearest = min(range(len(SVALS_W2)), key=lambda i: abs(SVALS_W2[i] - s))
            rep = reproduce_w2_point(M, nearest, SVALS_W2[nearest])
        # zero fraction
        if abs(zero_frac - rep["zero_frac"]) > 5.1e-5:
            add_diag(
                errors,
                "ZERO_FRAC_MISMATCH",
                f"{tag}: zero_frac={zero_frac} expected {rep['zero_frac']:.6f}",
                f,
            )
        if dense_bytes != rep["dense_bytes"]:
            add_diag(
                errors,
                "BYTE_DENSE_MISMATCH",
                f"{tag}: dense_bytes={dense_bytes} expected {rep['dense_bytes']}",
                f,
            )
        if gated_bytes != rep["gated_bytes"]:
            add_diag(
                errors,
                "BYTE_GATED_MISMATCH",
                f"{tag}: gated_bytes={gated_bytes} expected {rep['gated_bytes']} "
                f"(route active_neurons={rep['active_neurons']} active_groups={rep['active_groups']})",
                f,
            )
        exp_reduction = 100.0 * (1.0 - float(rep["gated_bytes"]) / float(rep["dense_bytes"]))
        if abs(byte_reduction - round(exp_reduction, 2)) > 0.0051:
            add_diag(
                errors,
                "BYTE_REDUCTION_MISMATCH",
                f"{tag}: byte_reduction={byte_reduction} expected {exp_reduction:.2f}",
                f,
            )
        if fam in ("w2_v3", "w2_v4"):
            try:
                dtr = parse_int(fields["dense_traffic_bytes"])
                gtr = parse_int(fields["gated_traffic_bytes"])
            except ValueError as exc:
                add_diag(errors, "FIELD_PARSE_ERROR", f"{tag}: traffic {exc}", f)
                dtr = gtr = None
            if dtr is not None:
                exp_dtr = rep["dense_traffic_v3"] if fam == "w2_v3" else rep["dense_traffic_v4"]
                exp_gtr = rep["gated_traffic_v3"] if fam == "w2_v3" else rep["gated_traffic_v4"]
                if dtr != exp_dtr:
                    add_diag(
                        errors,
                        "TRAFFIC_DENSE_MISMATCH",
                        f"{tag}: dense_traffic_bytes={dtr} expected {exp_dtr}",
                        f,
                    )
                if gtr != exp_gtr:
                    add_diag(
                        errors,
                        "TRAFFIC_GATED_MISMATCH",
                        f"{tag}: gated_traffic_bytes={gtr} expected {exp_gtr}",
                        f,
                    )
        else:
            if "dense_traffic_bytes" in fields or "gated_traffic_bytes" in fields:
                add_diag(errors, "UNEXPECTED_FIELD", f"{tag}: traffic field present for {fam}", f)
        # Derived fields.
        if dense_ms <= 0 or gated_ms <= 0 or not math.isfinite(dense_ms) or not math.isfinite(gated_ms):
            add_diag(errors, "INVALID_TIMING", f"{tag}: nonpositive/nonfinite timing", f)
        if build_ms <= 0 or not math.isfinite(build_ms):
            add_diag(errors, "BUILD_COST_INVALID", f"{tag}: build_ms={build_ms} must be > 0 and finite", f)
        if not ratio_print_consistent(fields["dense_ms"], fields["gated_ms"], fields["speedup"], 4, 4, 3):
            add_diag(
                errors,
                "DERIVED_SPEEDUP_MISMATCH",
                f"{tag}: speedup={speedup} inconsistent with dense_ms/gated_ms",
                f,
            )
        if fam != "w2_v1":
            if not value_x_k_consistent(fields["dense_bytes"], fields["dense_ms"], fields["dense_gbps"], 4, 2):
                add_diag(
                    errors,
                    "DERIVED_GBPS_MISMATCH",
                    f"{tag}: dense_gbps={dense_gbps} inconsistent with dense_bytes/dense_ms",
                    f,
                )
            if not value_x_k_consistent(fields["gated_bytes"], fields["gated_ms"], fields["gated_gbps"], 4, 2):
                add_diag(
                    errors,
                    "DERIVED_GBPS_MISMATCH",
                    f"{tag}: gated_gbps={gated_gbps} inconsistent with gated_bytes/gated_ms",
                    f,
                )
        if fam == "w2_v1":
            res["warnings"].append(
                {"code": "SUMMARY_OMITS_GBPS_FIELDS", "detail": f"{tag}: v1 summary has no dense_gbps/gated_gbps"}
            )
        if fam in ("w2_v3", "w2_v4") and "dense_traffic_gbps" in fields:
            if not value_x_k_consistent(
                fields["dense_traffic_bytes"], fields["dense_ms"],
                fields["dense_traffic_gbps"], 4, 2
            ):
                add_diag(
                    errors,
                    "DERIVED_GBPS_MISMATCH",
                    f"{tag}: dense_traffic_gbps inconsistent",
                    f,
                )
            if not value_x_k_consistent(
                fields["gated_traffic_bytes"], fields["gated_ms"],
                fields["gated_traffic_gbps"], 4, 2
            ):
                add_diag(
                    errors,
                    "DERIVED_GBPS_MISMATCH",
                    f"{tag}: gated_traffic_gbps inconsistent",
                    f,
                )
        # Parity gate.
        parity_ok = (parity_diffs == 0 and err == 0 and (not has_build_err or build_err == 0) and verdict == "PASS")
        if parity_diffs != 0 or err != 0 or (has_build_err and build_err != 0) or verdict != "PASS":
            add_diag(
                errors,
                "PARITY_GATE_FAIL",
                f"{tag}: parity_diffs={parity_diffs} err={err} build_err={build_err} verdict={verdict}",
                f,
            )
            all_point_ok = False
        if fam == "w2_v1" and not has_build_err:
            res["warnings"].append(
                {"code": "PARITY_WEAK_NO_BUILD_ERR", "detail": f"{tag}: v1 summary has no build_err field"}
            )
        if fam in ("w2_v1", "w2_v2"):
            res["warnings"].append(
                {"code": "PARITY_NO_CANONICAL_ORACLE_IN_RUN",
                 "detail": f"{tag}: archived sweep checks dense-vs-gated only; no CPU canonical verify line"}
            )
        # Mean/median anomaly.
        if dense_ms > 0 and abs(dense_mean - dense_ms) / dense_ms > 0.20:
            res["warnings"].append(
                {
                    "code": "NOISE_MEAN_MEDIAN_OUTLIER",
                    "detail": f"{tag}: dense_mean={dense_mean} vs dense_ms={dense_ms}",
                }
            )
        if gated_ms > 0 and abs(gated_mean - gated_ms) / gated_ms > 0.20:
            res["warnings"].append(
                {
                    "code": "NOISE_MEAN_MEDIAN_OUTLIER",
                    "detail": f"{tag}: gated_mean={gated_mean} vs gated_ms={gated_ms}",
                }
            )
        charged_ms = gated_ms + build_ms
        charged_speedup = dense_ms / charged_ms if charged_ms > 0 else 0.0
        degenerate = (abs(s - 1.0) < 1e-9) or rep["active_neurons"] == 0
        if degenerate:
            res["warnings"].append(
                {
                    "code": "DEGENERATE_ALL_ZERO",
                    "detail": f"{tag}: s=1.0 active_neurons=0; speedup is launch/build floor, not weight-read sparsity",
                }
            )
            add_diag(
                warnings,
                "DEGENERATE_ALL_ZERO",
                f"{tag}: all-zero active route; degenerate sparse speedup",
                f,
            )
        point = {
            "index": idx,
            "M": M,
            "U": U,
            "s": s,
            "zero_frac": zero_frac,
            "dense_ms": dense_ms,
            "gated_ms": gated_ms,
            "dense_mean": dense_mean,
            "gated_mean": gated_mean,
            "build_ms": build_ms,
            "speedup_printed": speedup,
            "charged_ms": charged_ms,
            "charged_speedup": charged_speedup,
            "build_ms_fraction_of_gated_total": build_ms / charged_ms if charged_ms > 0 else 0.0,
            "dense_bytes": dense_bytes,
            "gated_bytes": gated_bytes,
            "byte_reduction_pct": byte_reduction,
            "parity_diffs": parity_diffs,
            "err": err,
            "build_err": build_err if has_build_err else None,
            "verdict": verdict,
            "parity_ok": parity_ok,
            "degenerate": degenerate,
            "strict_pair": bool(meta["strict_pair"]),
            "strict_reasons": list(meta["strict_reasons"]),
            "reproduced": {
                "active_neurons": rep["active_neurons"],
                "active_groups": rep["active_groups"],
                "entry_c_dist": rep["entry_c_dist"],
                "entry_active_neurons": rep["entry_active_neurons"],
                "dense_bytes": rep["dense_bytes"],
                "gated_bytes": rep["gated_bytes"],
                "dense_traffic_v3": rep["dense_traffic_v3"],
                "gated_traffic_v3": rep["gated_traffic_v3"],
                "dense_traffic_v4": rep["dense_traffic_v4"],
                "gated_traffic_v4": rep["gated_traffic_v4"],
                "byte_reduction": rep["byte_reduction"],
                "zero_frac": rep["zero_frac"],
            },
            "fields": dict(fields),
        }
        res["points"].append(point)
    # Monotonicity warning per (M) across s.
    by_M = defaultdict(list)
    for p in res["points"]:
        if "gated_ms" in p:
            by_M[p["M"]].append(p)
    for M, pts in by_M.items():
        pts.sort(key=lambda x: x["s"])
        for a, b in zip(pts, pts[1:]):
            if b["s"] > a["s"] and b["gated_ms"] > a["gated_ms"] * 1.02:
                res["warnings"].append(
                    {
                        "code": "GATED_TIME_NONMONOTONIC",
                        "detail": (
                            f"{fam} M={M}: gated_ms {a['gated_ms']} at s={a['s']} -> "
                            f"{b['gated_ms']} at s={b['s']} (+{100*(b['gated_ms']/a['gated_ms']-1):.1f}%)"
                        ),
                    }
                )
    # Summary parity consistency.
    sw_parity = sweep.get("parity")
    expected_sw = "PASS" if all_point_ok else "FAIL"
    if sw_parity != expected_sw:
        add_diag(
            errors,
            "SUMMARY_PARITY_INCONSISTENT",
            f"{fam}: SWEEP_END parity={sw_parity} expected {expected_sw}",
            f,
        )
    res["reproduced"] = {
        f"M={M} s={s}": reproduce_w2_point(M, si, s)
        for M in M_VALUES
        for si, s in enumerate(svals_expected)
    }
    return res


def audit_w1_run(info, errors, warnings):
    fam = "w1_fused_v3"
    f = info["file"]
    res = {"family": fam, "file": f, "sha": info["sha"], "points": [], "special": [], "warnings": [], "errors": []}
    if info["sha"]:
        add_diag(warnings, "REMOTE_SHA_ABSENT", f"{fam}: no REMOTE_SHA in summary", f)
    if len(info["headers"]) != 1:
        add_diag(errors, "HEADER_MISMATCH", f"{fam}: expected one BENCH_DEVICE header", f)
    hdr = info["headers"][0] if info["headers"] else {}
    expected_hdr = {
        "arch": "gfx1151",
        "N": str(N_W1),
        "K": str(K_W1),
        "NG": str(NG_W1),
        "G": str(G_W1),
        "arena": str(ARENA),
        "flush_mb": "64",
        "reps": "10",
        "warmup": "2",
    }
    for k, v in expected_hdr.items():
        if str(hdr.get(k)) != v:
            add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{fam}: {k}={hdr.get(k)} expected {v}", f)
    if len(info["points"]) != 8:
        add_diag(errors, "POINT_COUNT_MISMATCH", f"{fam}: got {len(info['points'])} expected 8", f)
    if len(info["special"]) != 2:
        add_diag(errors, "SPECIAL_COUNT_MISMATCH", f"{fam}: got {len(info['special'])} expected 2", f)
    svals = [0.0, 0.7, 0.85, 0.9]
    cfg_order = [(M, s) for M in (4, 1) for s in svals]
    all_parity_ok = True
    any_speed_fail = False
    for idx, p in enumerate(info["points"]):
        fields = p["fields"]
        tag = f"{fam}[{idx}]"
        required = [
            "M", "U", "s", "zero_frac", "active_frac", "v2_ms", "v3_ms", "fused_ms",
            "v2_mean", "v3_mean", "fused_mean", "a_min", "a_max", "b_min", "b_max",
            "speedup", "speed_ok", "unfused_ms", "unfused_mean", "u_min", "u_max",
            "build_ms", "saved_ms", "v2_gbps", "v3_gbps", "fused_gbps", "unfused_gbps",
            "mid_diffs", "active_diffs", "force_diffs", "mask_diffs", "v2v3_diffs",
            "uf_v3_diffs", "err_oracle", "err_v2", "err_v3", "err_unfused", "verdict",
        ]
        missing = [k for k in required if k not in fields]
        for k in missing:
            add_diag(errors, "MISSING_FIELD", f"{tag}: missing {k}", f)
        if missing:
            all_parity_ok = False
            continue
        M = parse_int(fields["M"])
        U = parse_int(fields["U"])
        s = parse_float(fields["s"])
        if idx < len(cfg_order):
            exp_M, exp_s = cfg_order[idx]
            if M != exp_M or abs(s - exp_s) > 1e-9 or U != U_BY_M.get(M):
                add_diag(errors, "ROUTE_CONFIG_MISMATCH", f"{tag}: M/U/s mismatch", f)
        active_count = N_W1 - int(math.floor(s * N_W1 + 0.5))
        zeros_per_row = N_W1 - active_count
        exp_zero_frac = zeros_per_row / float(N_W1)
        exp_active_frac = active_count / float(N_W1)
        zf = parse_float(fields["zero_frac"])
        af = parse_float(fields["active_frac"])
        if abs(zf - exp_zero_frac) > 5.1e-5:
            add_diag(errors, "ZERO_FRAC_MISMATCH", f"{tag}: zero_frac={zf} expected {exp_zero_frac:.6f}", f)
        if abs(af - exp_active_frac) > 5.1e-5:
            add_diag(errors, "ROUTE_POPULATION_MISMATCH", f"{tag}: active_frac={af} expected {exp_active_frac:.6f}", f)
        v2 = parse_float(fields["v2_ms"])
        v3 = parse_float(fields["v3_ms"])
        unf = parse_float(fields["unfused_ms"])
        build = parse_float(fields["build_ms"])
        for nm, val in (("v2_ms", v2), ("v3_ms", v3), ("unfused_ms", unf), ("build_ms", build)):
            if not (val > 0 and math.isfinite(val)):
                add_diag(errors, "INVALID_TIMING", f"{tag}: {nm}={val}", f)
        if not ratio_print_consistent(fields["v2_ms"], fields["v3_ms"], fields["speedup"], 4, 4, 3):
            add_diag(errors, "DERIVED_SPEEDUP_MISMATCH", f"{tag}: speedup inconsistent with v2/v3", f)
        speed_ok = parse_int(fields["speed_ok"])
        exp_speed_ok = 1 if v3 < v2 else 0
        if speed_ok != exp_speed_ok:
            add_diag(errors, "W1_SPEED_GATE_MISMATCH", f"{tag}: speed_ok={speed_ok} expected {exp_speed_ok}", f)
        if not (parse_float(fields["a_min"]) <= parse_float(fields["v2_ms"]) <= parse_float(fields["a_max"])):
            add_diag(errors, "W1_MINMAX_INCONSISTENT", f"{tag}: v2_ms outside [min,max]", f)
        if not (parse_float(fields["b_min"]) <= parse_float(fields["v3_ms"]) <= parse_float(fields["b_max"])):
            add_diag(errors, "W1_MINMAX_INCONSISTENT", f"{tag}: v3_ms outside [min,max]", f)
        if not (parse_float(fields["u_min"]) <= parse_float(fields["unfused_ms"]) <= parse_float(fields["u_max"])):
            add_diag(errors, "W1_MINMAX_INCONSISTENT", f"{tag}: unfused_ms outside [min,max]", f)
        saved = parse_float(fields["saved_ms"])
        if abs(saved - (unf - v3)) > 2e-4:
            add_diag(errors, "W1_SAVED_MS_MISMATCH", f"{tag}: saved_ms={saved} expected {unf-v3:.4f}", f)
        warp_bytes = U * EXPERT_BYTES
        for nm, ms, gname in (("v2", v2, "v2_gbps"), ("v3", v3, "v3_gbps"), ("unfused", unf, "unfused_gbps")):
            gb = parse_float(fields[gname])
            exp_gb = warp_bytes / (ms * 1.0e6)
            if abs(gb - exp_gb) > max(0.015, exp_gb * 0.003):
                add_diag(errors, "DERIVED_GBPS_MISMATCH", f"{tag}: {gname}={gb} expected {exp_gb:.2f}", f)
        parity_ok = True
        for k in ("mid_diffs", "active_diffs", "force_diffs", "mask_diffs", "v2v3_diffs", "uf_v3_diffs"):
            if not split_diff_zero(fields[k]):
                parity_ok = False
        errs = [parse_int(fields[k]) for k in ("err_oracle", "err_v2", "err_v3", "err_unfused")]
        if any(e != 0 for e in errs):
            parity_ok = False
        point_ok = parity_ok and (speed_ok == 1)
        exp_verdict = "PASS" if point_ok else "FAIL"
        if fields["verdict"] != exp_verdict:
            add_diag(errors, "W1_VERDICT_MISMATCH", f"{tag}: verdict={fields['verdict']} expected {exp_verdict}", f)
        if not parity_ok:
            all_parity_ok = False
            add_diag(errors, "PARITY_GATE_FAIL", f"{tag}: diff/err fields nonzero", f)
        if parity_ok and speed_ok == 0:
            any_speed_fail = True
        res["points"].append(
            {
                "index": idx,
                "M": M,
                "U": U,
                "s": s,
                "zero_frac": zf,
                "active_frac": af,
                "v2_ms": v2,
                "v3_ms": v3,
                "fused_ms": parse_float(fields["fused_ms"]),
                "unfused_ms": unf,
                "build_ms": build,
                "speedup": parse_float(fields["speedup"]),
                "speed_ok": speed_ok,
                "parity_ok": parity_ok,
                "saved_ms": saved,
                "verdict": fields["verdict"],
            }
        )
    for idx, p in enumerate(info["special"]):
        fields = p["fields"]
        tag = f"{fam} SPECIAL[{idx}]"
        required = [
            "M", "U", "err_oracle", "err_v2", "err_v3", "err_unfused", "err_bits_ok",
            "mid_diffs", "active_diffs", "force_diffs", "mask_diffs", "v2v3_diffs",
            "uf_v3_diffs", "verdict",
        ]
        missing = [k for k in required if k not in fields]
        for k in missing:
            add_diag(errors, "MISSING_FIELD", f"{tag}: missing {k}", f)
        if missing:
            all_parity_ok = False
            continue
        want = 0x0E
        errs = [parse_int(fields[k]) for k in ("err_oracle", "err_v2", "err_v3", "err_unfused")]
        bits_ok = parse_int(fields["err_bits_ok"])
        diffs_ok = all(
            split_diff_zero(fields[k])
            for k in ("mid_diffs", "active_diffs", "force_diffs", "mask_diffs", "v2v3_diffs", "uf_v3_diffs")
        )
        ok = all(e == want for e in errs) and bits_ok == 1 and diffs_ok
        if not ok:
            add_diag(errors, "PARITY_GATE_FAIL", f"{tag}: special phase mismatch {fields}", f)
            all_parity_ok = False
        exp_verdict = "PASS" if ok else "FAIL"
        if fields["verdict"] != exp_verdict:
            add_diag(errors, "W1_VERDICT_MISMATCH", f"{tag}: verdict={fields['verdict']} expected {exp_verdict}", f)
        res["special"].append({"index": idx, "fields": dict(fields), "parity_ok": ok})
    sweep = info["sweep_end"] or {}
    exp_points = len(info["points"]) + len(info["special"])
    if parse_int(sweep.get("parity_points", "-1")) != exp_points:
        add_diag(errors, "SUMMARY_PARITY_POINTS_MISMATCH", f"{fam}: parity_points mismatch", f)
    exp_sw = "PASS" if all_parity_ok and any_speed_fail is False else "FAIL"
    if sweep.get("parity") != exp_sw:
        add_diag(
            errors,
            "SUMMARY_PARITY_INCONSISTENT",
            f"{fam}: SWEEP_END parity={sweep.get('parity')} expected {exp_sw}",
            f,
        )
    if sweep.get("parity") == "FAIL" and all_parity_ok and any_speed_fail:
        res["warnings"].append(
            {
                "code": "SWEEP_END_PARITY_LABEL_CONFLATES_SPEED_GATE",
                "detail": (
                    "W1 fused v3 all numerical diff fields are 0; SWEEP_END parity=FAIL is "
                    "set by speed_ok=0 points (v3_ms >= v2_ms), not a numerical mismatch"
                ),
            }
        )
    return res


def audit_bf16_v1_run(info, errors, warnings):
    fam = "bf16_v1"
    f = info["file"]
    res = {"family": fam, "file": f, "sha": info["sha"], "points": [], "headers": [], "warnings": [], "errors": []}
    if not info["sha"]:
        add_diag(errors, "REMOTE_SHA_MISSING", f"{fam}: REMOTE_SHA absent", f)
    expected_peaks = {7552: 221984856, 2432: 117188056}
    header_by_K = {}
    for h in info["headers"]:
        if h.get("kind") != "bf16_v1_header":
            add_diag(errors, "HEADER_MISMATCH", f"{fam}: unexpected header {h}", f)
            continue
        K = parse_int(h["K"])
        dev = parse_int(h["device"])
        host = parse_int(h["host"])
        tot = parse_int(h["total"])
        header_by_K[K] = {"device": dev, "host": host, "total": tot}
        if K not in expected_peaks:
            add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{fam}: unexpected K={K}", f)
        else:
            if tot != expected_peaks[K] or dev + host != tot:
                add_diag(
                    errors,
                    "HEADER_GEOMETRY_MISMATCH",
                    f"{fam}: K={K} device+host/total mismatch ({dev}+{host}={dev+host}, total={tot}, expected peak={expected_peaks[K]})",
                    f,
                )
        res["headers"].append({"K": K, "device": dev, "host": host, "total": tot})
    if set(header_by_K) != {7552, 2432}:
        add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{fam}: header K set {sorted(header_by_K)}", f)
    # Expected 44 points: per K, rho in {0,.5,.7,.85} x T=1..4 at s=.85 (16), plus T=4 s!={.85} rho=0 (6).
    exp_keys = set()
    for K in (7552, 2432):
        for rho in (0.0, 0.5, 0.7, 0.85):
            for T in (1, 2, 3, 4):
                exp_keys.add((K, T, 0.85, rho))
        for s in (0.0, 0.5, 0.7, 0.9, 0.95, 1.0):
            exp_keys.add((K, 4, s, 0.0))
    seen = set()
    for idx, p in enumerate(info["points"]):
        fields = p["fields"]
        tag = f"{fam}[{idx}]"
        required = ["K", "T", "s", "rho", "active", "diffs", "dense", "sparse", "bf12"]
        missing = [k for k in required if k not in fields]
        for k in missing:
            add_diag(errors, "MISSING_FIELD", f"{tag}: missing {k}", f)
        if missing:
            continue
        try:
            K = parse_int(fields["K"])
            T = parse_int(fields["T"])
            s = parse_float(fields["s"])
            rho = parse_float(fields["rho"])
            active = parse_int(fields["active"])
            diffs = parse_int(fields["diffs"])
            dense = parse_float(fields["dense"])
            sparse = parse_float(fields["sparse"])
            bf12 = parse_float(fields["bf12"])
        except ValueError as exc:
            add_diag(errors, "FIELD_PARSE_ERROR", f"{tag}: {exc}", f)
            continue
        key = (K, T, round(s, 6), round(rho, 6))
        seen.add(key)
        if K not in (7552, 2432) or T not in (1, 2, 3, 4) or not (0.0 <= s <= 1.0) or not (0.0 <= rho <= 1.0):
            add_diag(errors, "ROUTE_CONFIG_MISMATCH", f"{tag}: K/T/s/rho out of range", f)
        if diffs != 0:
            add_diag(errors, "PARITY_GATE_FAIL", f"{tag}: diffs={diffs}", f)
        if not all(x > 0 and math.isfinite(x) for x in (dense, sparse, bf12)):
            add_diag(errors, "INVALID_TIMING", f"{tag}: nonpositive/nonfinite medians", f)
        exp_active = bf16_active_count(K, T, s, rho)
        if active != exp_active:
            add_diag(
                errors,
                "ROUTE_POPULATION_MISMATCH",
                f"{tag}: active={active} expected {exp_active}",
                f,
            )
        dense_bytes = K * N_BF16 * 2
        gated_bytes = active * N_BF16 * 2
        speedup = dense / sparse if sparse > 0 else 0.0
        if abs(s - 1.0) < 1e-9 or active == 0:
            res["warnings"].append(
                {"code": "DEGENERATE_ALL_ZERO", "detail": f"{tag}: active=0; all-zero input only"}
            )
        res["points"].append(
            {
                "index": idx,
                "K": K,
                "T": T,
                "s": s,
                "rho": rho,
                "active": active,
                "diffs": diffs,
                "dense_ms": dense,
                "sparse_ms": sparse,
                "bf12_ms": bf12,
                "dense_over_sparse": speedup,
                "dense_over_bf12": dense / bf12 if bf12 > 0 else 0.0,
                "sparse_over_bf12": sparse / bf12 if bf12 > 0 else 0.0,
                "dense_bytes": dense_bytes,
                "gated_bytes": gated_bytes,
                "degenerate": (abs(s - 1.0) < 1e-9 or active == 0),
                "strict_pair": True,
                "law": "bf16_single_chain",
            }
        )
    if seen != exp_keys:
        add_diag(
            errors,
            "POINT_COUNT_MISMATCH",
            f"{fam}: missing {len(exp_keys - seen)} expected points, extra {len(seen - exp_keys)}",
            f,
        )
    res["warnings"].append(
        {
            "code": "SUMMARY_OMITS_REPS_WARMUP_BUILD_SEPARATION",
            "detail": (
                "bf16 v1 summary omits reps/warmup/flush_mb; source has warm=4 reps=12 "
                "64 MiB; sparse/bf12 ms include cold build_active kernel time (source) but "
                "build_ms is not separately printed; host readback excluded"
            ),
        }
    )
    res["warnings"].append(
        {
            "code": "PARITY_SYNTHETIC_POSITIVE_ONLY",
            "detail": "archived bf16 v1 sweep uses positive x and finite weights only; no SPECIAL lines",
        }
    )
    return res


def audit_bf16_v2_run(info, errors, warnings):
    fam = "bf16_v2"
    f = info["file"]
    res = {"family": fam, "file": f, "sha": info["sha"], "points": [], "shards": [], "warnings": [], "errors": []}
    if not info["sha"]:
        add_diag(errors, "REMOTE_SHA_MISSING", f"{fam}: REMOTE_SHA absent", f)
    expected_shards = {}
    for h in info["shards"]:
        K = parse_int(h["K"])
        N = parse_int(h["N"])
        weight_bytes = parse_int(h["weight_bytes"])
        partial_bytes = parse_int(h["partial_bytes"])
        dev_bytes = parse_int(h["device_and_flush_bytes"])
        host_bytes = parse_int(h["host_peak_bytes"])
        peak_mib = parse_float(h["total_peak_mib"])
        splits = parse_int(h["splits"])
        reps = parse_int(h["reps"])
        warmup = parse_int(h["warmup"])
        flush_mb = parse_int(h["flush_mb"])
        fw = (K + 31) // 32
        exp_weight = K * N * 2
        exp_partial = SPLITS_BF16 * 4 * N * 4
        exp_dev = (
            exp_weight + fw * 4 + (4 * K) * 4 + K * 4 + 4 + 4
            + exp_partial + 2 * (4 * N) * 4 + flush_mb * (1 << 20)
        )
        exp_host = (
            128 * N * 2 + (4 * K) * 4 + fw * 4 + K * 4
            + 2 * (4 * N) * 4 + SPLITS_BF16 * 4 * 32 * 4
        )
        exp_mib = (exp_dev + exp_host) / float(1024 * 1024)
        if N != N_BF16 or K not in (7552, 2432):
            add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{fam}: SHARD K={K} N={N}", f)
        if splits != SPLITS_BF16 or reps != 10 or warmup != 2 or flush_mb != 64:
            add_diag(errors, "SHARD_FIELD_MISMATCH", f"{fam}: SHARD runtime fields mismatch", f)
        if weight_bytes != exp_weight:
            add_diag(errors, "SHARD_FIELD_MISMATCH", f"{fam}: K={K} weight_bytes={weight_bytes} expected {exp_weight}", f)
        if partial_bytes != exp_partial:
            add_diag(errors, "SHARD_FIELD_MISMATCH", f"{fam}: K={K} partial_bytes={partial_bytes} expected {exp_partial}", f)
        if dev_bytes != exp_dev:
            add_diag(errors, "SHARD_FIELD_MISMATCH", f"{fam}: K={K} device_and_flush_bytes={dev_bytes} expected {exp_dev}", f)
        if host_bytes != exp_host:
            add_diag(errors, "SHARD_FIELD_MISMATCH", f"{fam}: K={K} host_peak_bytes={host_bytes} expected {exp_host}", f)
        if abs(peak_mib - exp_mib) > 0.002:
            add_diag(errors, "SHARD_FIELD_MISMATCH", f"{fam}: K={K} total_peak_mib={peak_mib} expected {exp_mib:.3f}", f)
        expected_shards[K] = True
        res["shards"].append(
            {"K": K, "N": N, "weight_bytes": weight_bytes, "partial_bytes": partial_bytes,
             "device_and_flush_bytes": dev_bytes, "host_peak_bytes": host_bytes,
             "total_peak_mib": peak_mib, "splits": splits, "reps": reps, "warmup": warmup,
             "flush_mb": flush_mb}
        )
    if expected_shards and set(expected_shards) != {7552, 2432}:
        add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{fam}: SHARD K set {sorted(expected_shards)}", f)
    hdr = next((h for h in info["headers"] if "arch" in h), {})
    expected_hdr = {
        "arch": "gfx1151", "warp": "32", "N": str(N_BF16),
        "splits": str(SPLITS_BF16), "reps": "10", "warmup": "2", "flush_mb": "64",
    }
    for k, v in expected_hdr.items():
        if str(hdr.get(k)) != v:
            add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{fam}: header {k}={hdr.get(k)} expected {v}", f)
    if not info["shards"]:
        res["warnings"].append(
            {
                "code": "SHARD_ALLOC_METADATA_OMITTED",
                "detail": "bf16 v2 archived summary omits SHARD device/partial/peak allocation lines present in source",
            }
        )
    exp_keys = set()
    for K in (7552, 2432):
        for T in (1, 4):
            for s in (0.0, 0.75, 0.85, 0.90):
                for rho in (0.50, 0.70, 0.85):
                    exp_keys.add((K, T, s, rho))
    seen = set()
    required = [
        "K", "N", "T", "s", "rho", "active", "dense_ms", "gated_ms", "speedup",
        "dense_proj_ms", "gated_proj_ms", "build_ms", "dense_reduce_ms",
        "gated_reduce_ms", "dense_gbps", "dense_proj_gbps", "gated_gbps",
        "gated_proj_gbps", "dense_mean", "gated_mean", "dense_bytes", "gated_bytes",
        "dense_vs_gated_diffs", "oracle_diffs", "list_diffs", "build_err",
        "parity_err", "timed_err", "verdict",
    ]
    for idx, p in enumerate(info["points"]):
        fields = p["fields"]
        tag = f"{fam}[{idx}]"
        missing = [k for k in required if k not in fields]
        for k in missing:
            add_diag(errors, "MISSING_FIELD", f"{tag}: missing {k}", f)
        if missing:
            continue
        try:
            K = parse_int(fields["K"])
            N = parse_int(fields["N"])
            T = parse_int(fields["T"])
            s = parse_float(fields["s"])
            rho = parse_float(fields["rho"])
            active = parse_int(fields["active"])
            dense_ms = parse_float(fields["dense_ms"])
            gated_ms = parse_float(fields["gated_ms"])
            speedup = parse_float(fields["speedup"])
            dproj = parse_float(fields["dense_proj_ms"])
            gproj = parse_float(fields["gated_proj_ms"])
            build = parse_float(fields["build_ms"])
            dred = parse_float(fields["dense_reduce_ms"])
            gred = parse_float(fields["gated_reduce_ms"])
            dense_bytes = parse_int(fields["dense_bytes"])
            gated_bytes = parse_int(fields["gated_bytes"])
            dv_g = parse_int(fields["dense_vs_gated_diffs"])
            oracle_d = parse_int(fields["oracle_diffs"])
            list_d = parse_int(fields["list_diffs"])
            build_err = parse_int(fields["build_err"])
            parity_err = parse_int(fields["parity_err"])
            timed_err = parse_int(fields["timed_err"])
            verdict = fields["verdict"]
        except ValueError as exc:
            add_diag(errors, "FIELD_PARSE_ERROR", f"{tag}: {exc}", f)
            continue
        key = (K, T, round(s, 6), round(rho, 6))
        seen.add(key)
        if N != N_BF16 or K not in (7552, 2432):
            add_diag(errors, "HEADER_GEOMETRY_MISMATCH", f"{tag}: K/N mismatch", f)
        exp_active = bf16_active_count(K, T, s, rho)
        if active != exp_active:
            add_diag(errors, "ROUTE_POPULATION_MISMATCH", f"{tag}: active={active} expected {exp_active}", f)
        exp_dense_bytes = K * N * 2
        exp_gated_bytes = active * N * 2
        if dense_bytes != exp_dense_bytes:
            add_diag(errors, "BYTE_DENSE_MISMATCH", f"{tag}: dense_bytes={dense_bytes} expected {exp_dense_bytes}", f)
        if gated_bytes != exp_gated_bytes:
            add_diag(errors, "BYTE_GATED_MISMATCH", f"{tag}: gated_bytes={gated_bytes} expected {exp_gated_bytes}", f)
        for nm, val in (
            ("dense_ms", dense_ms), ("gated_ms", gated_ms), ("dense_proj_ms", dproj),
            ("gated_proj_ms", gproj), ("build_ms", build), ("dense_reduce_ms", dred),
            ("gated_reduce_ms", gred),
        ):
            if not (val > 0 and math.isfinite(val)):
                add_diag(errors, "INVALID_TIMING", f"{tag}: {nm}={val}", f)
        if build <= 0 or not math.isfinite(build):
            add_diag(errors, "BUILD_COST_INVALID", f"{tag}: build_ms={build}", f)
        if not ratio_print_consistent(fields["dense_ms"], fields["gated_ms"], fields["speedup"], 6, 6, 3):
            add_diag(errors, "DERIVED_SPEEDUP_MISMATCH", f"{tag}: speedup inconsistent", f)
        if not value_x_k_consistent(fields["dense_bytes"], fields["dense_ms"], fields["dense_gbps"], 6, 2):
            add_diag(errors, "DERIVED_GBPS_MISMATCH", f"{tag}: dense_gbps mismatch", f)
        if not value_x_k_consistent(fields["gated_bytes"], fields["gated_ms"], fields["gated_gbps"], 6, 2):
            add_diag(errors, "DERIVED_GBPS_MISMATCH", f"{tag}: gated_gbps mismatch", f)
        if not value_x_k_consistent(fields["dense_bytes"], fields["dense_proj_ms"], fields["dense_proj_gbps"], 6, 2):
            add_diag(errors, "DERIVED_GBPS_MISMATCH", f"{tag}: dense_proj_gbps mismatch", f)
        if not value_x_k_consistent(fields["gated_bytes"], fields["gated_proj_ms"], fields["gated_proj_gbps"], 6, 2):
            add_diag(errors, "DERIVED_GBPS_MISMATCH", f"{tag}: gated_proj_gbps mismatch", f)
        parity_ok = (
            dv_g == 0 and oracle_d == 0 and list_d == 0 and build_err == 0
            and parity_err == 0 and timed_err == 0 and verdict == "PASS"
        )
        if not parity_ok:
            add_diag(
                errors,
                "PARITY_GATE_FAIL",
                f"{tag}: dense_vs_gated={dv_g} oracle={oracle_d} list={list_d} build_err={build_err} parity_err={parity_err} timed_err={timed_err} verdict={verdict}",
                f,
            )
        # median-of-sums vs sum-of-medians, and stage-scope checks
        dsum = dproj + dred
        gsum = build + gproj + gred
        d_delta_rel = abs(dense_ms - dsum) / dense_ms if dense_ms > 0 else 0.0
        g_delta_rel = abs(gated_ms - gsum) / gated_ms if gated_ms > 0 else 0.0
        if d_delta_rel > 0.05 or g_delta_rel > 0.05:
            res["warnings"].append(
                {
                    "code": "MEDIAN_STAGE_SUM_DISCREPANCY",
                    "detail": f"{tag}: dense_ms vs sum {d_delta_rel*100:.2f}%, gated_ms vs sum {g_delta_rel*100:.2f}%",
                }
            )
        if dense_ms > 0 and abs(parse_float(fields["dense_mean"]) - dense_ms) / dense_ms > 0.20:
            res["warnings"].append(
                {"code": "NOISE_MEAN_MEDIAN_OUTLIER",
                 "detail": f"{tag}: dense_mean={fields['dense_mean']} vs dense_ms={dense_ms}"}
            )
        if gated_ms > 0 and abs(parse_float(fields["gated_mean"]) - gated_ms) / gated_ms > 0.20:
            res["warnings"].append(
                {"code": "NOISE_MEAN_MEDIAN_OUTLIER",
                 "detail": f"{tag}: gated_mean={fields['gated_mean']} vs gated_ms={gated_ms}"}
            )
        partial_T = SPLITS_BF16 * T * N * 4
        # Logical step traffic: weights + activation read + build list/count + partial write/read + output.
        x_bytes = T * K * 4
        out_bytes = T * N * 4
        dense_full = exp_dense_bytes + x_bytes + 2 * partial_T + out_bytes
        gated_full = exp_gated_bytes + x_bytes + x_bytes + active * 4 + 4 + 2 * partial_T + out_bytes
        weight_reduction = 100.0 * (1.0 - float(exp_gated_bytes) / float(exp_dense_bytes))
        full_reduction = 100.0 * (1.0 - float(gated_full) / float(dense_full))
        res["points"].append(
            {
                "index": idx,
                "K": K,
                "N": N,
                "T": T,
                "s": s,
                "rho": rho,
                "active": active,
                "dense_ms": dense_ms,
                "gated_ms": gated_ms,
                "dense_proj_ms": dproj,
                "gated_proj_ms": gproj,
                "build_ms": build,
                "dense_reduce_ms": dred,
                "gated_reduce_ms": gred,
                "dense_sum_delta_rel": d_delta_rel,
                "gated_sum_delta_rel": g_delta_rel,
                "speedup_printed": speedup,
                "dense_bytes": dense_bytes,
                "gated_bytes": gated_bytes,
                "dense_vs_gated_diffs": dv_g,
                "oracle_diffs": oracle_d,
                "list_diffs": list_d,
                "build_err": build_err,
                "parity_err": parity_err,
                "timed_err": timed_err,
                "verdict": verdict,
                "parity_ok": parity_ok,
                "build_included_in_gated": True,
                "weight_only_byte_reduction_pct": weight_reduction,
                "full_logical_byte_reduction_pct": full_reduction,
                "omitted_dense_logical_bytes": dense_full - exp_dense_bytes,
                "omitted_gated_logical_bytes": gated_full - exp_gated_bytes,
                "strict_pair": True,
                "law": "bf16_splitk16_tree",
            }
        )
    if seen != exp_keys:
        add_diag(
            errors,
            "POINT_COUNT_MISMATCH",
            f"{fam}: missing {len(exp_keys - seen)} expected points, extra {len(seen - exp_keys)}",
            f,
        )
    res["warnings"].append(
        {
            "code": "PARITY_ORACLE_SUBSET_ONLY",
            "detail": "bf16 v2 oracle_subset checks only 32 rows (16 each edge) of 5632; dense_vs_gated covers full output",
        }
    )
    res["warnings"].append(
        {
            "code": "BYTE_SCOPE_WEIGHT_ONLY_OMITS_PARTIAL_REDUCE",
            "detail": "dense_bytes/gated_bytes omit Split-K partial write/read, build list, activation and output traffic",
        }
    )
    res["warnings"].append(
        {
            "code": "EACH_STAGE_COLD_FLUSHED",
            "detail": "proj and reduce each get a cold flush; reduce reads cold partials; not a single warm pipeline",
        }
    )
    res["warnings"].append(
        {
            "code": "NUMERICAL_LAW_DIFFERS_FROM_BF16_V1",
            "detail": "Split-K=16 balanced tree reassociates sums vs bf16 v1 single ascending-k chain",
        }
    )
    return res


# ---------------------------------------------------------------------------
# Numerical law / layout / index self-tests
# ---------------------------------------------------------------------------

def layout_checks():
    import random
    rng = random.Random(0xD144)
    out = {}

    # Decode equivalence all 4096 pairs.
    mismatches = Counter()
    for sc in range(256):
        for nib in range(16):
            c = canonical_weight_bits(nib, sc)
            if v2_weight_bits(nib, sc) != c:
                mismatches["v2_slow"] += 1
            if v3_weight_bits(nib, sc) != c:
                mismatches["v3_slow"] += 1
            if v4_weight_bits(nib, sc) != c:
                mismatches["v4_slow"] += 1
            if 1 <= sc <= 252:
                if v2_weight_fast_bits(nib, sc) != c:
                    mismatches["v2_fast"] += 1
                if v3_weight_fast_bits(nib, sc) != c:
                    mismatches["v3_fast"] += 1
                if v4_weight_fast_bits(nib, sc) != c:
                    mismatches["v4_fast"] += 1
    out["decode_4096_mismatches"] = dict(mismatches)
    # scale word bad property.
    bad_checks = 0
    bad_mismatch = 0
    svals = [0, 1, 2, 127, 252, 253, 254, 255]
    for a in svals:
        for b in svals:
            for c in svals:
                for d in svals:
                    sw = a | (b << 8) | (c << 16) | (d << 24)
                    bad_checks += 1
                    if scale_word_bad_bits(sw) != scale_word_bad_scalar(sw):
                        bad_mismatch += 1
    out["scale_word_bad_checks"] = bad_checks
    out["scale_word_bad_mismatches"] = bad_mismatch

    # Tree reduce order: exact 16,8,4,2,1 on float32 values; sequential differs.
    lanes = [py_float_to_f32_bits(float(i + 1) * 0.125) for i in range(32)]
    lanes[0] = py_float_to_f32_bits(1.0e8)
    lanes[5] = py_float_to_f32_bits(1.0e8)

    def tree_bits(vals):
        t = list(vals)
        s = 16
        while s > 0:
            for j in range(s):
                t[j] = f32_add_bits(t[j], t[j + s])
            s >>= 1
        return t[0]

    def seq_bits(vals):
        acc = 0
        for v in vals:
            acc = f32_add_bits(acc, v)
        return acc

    out["tree_order_bits"] = hex(tree_bits(lanes))
    out["sequential_bits"] = hex(seq_bits(lanes))
    out["tree_is_exact_16_8_4_2_1"] = (
        tree_bits(lanes) == tree_bits(list(lanes)) and tree_bits(lanes) != seq_bits(lanes)
    )

    # Layout invertibility (v2/v3/v4 + W1) on synthetic dense arrays.
    def make_dense(N, K):
        G = K // 32
        scales = bytearray(N * G)
        nibbles = bytearray(N * G * 16)
        for i in range(N * G):
            # mix normal and special scales
            scales[i] = [0, 1, 2, 120, 127, 252, 253, 254, 255][i % 9]
        for i in range(len(nibbles)):
            nibbles[i] = rng.randrange(256)
        return G, scales, nibbles

    def dense_nibble(blk, j):
        idx = (j >> 3) * 4 + (j & 3)
        sh = ((j >> 2) & 1) * 4
        return (blk[idx] >> sh) & 0xF

    def set_dense_nibble(blk, j, q):
        idx = (j >> 3) * 4 + (j & 3)
        sh = ((j >> 2) & 1) * 4
        blk[idx] = (blk[idx] & ~(0xF << sh) & 0xFF) | ((q & 0xF) << sh)

    # v2
    N, K = 64, 128
    G, scales, nibbles = make_dense(N, K)
    v2n = bytearray((N // 2) * K)
    v2s = bytearray(N * G)
    force = [0] * G
    for n0 in range(0, N, 32):
        for n in range(n0, n0 + 32):
            for g in range(G):
                v2s[g * N + n] = scales[n * G + g]
        for g in range(G):
            tile = [[0] * 16 for _ in range(32)]
            fm = 0
            for r in range(32):
                n = n0 + r
                sc = scales[n * G + g]
                blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
                for j in range(32):
                    q = dense_nibble(blk, j)
                    if r & 1:
                        tile[j][r >> 1] |= q << 4
                    else:
                        tile[j][r >> 1] |= q
                    if is_nan_bits(canonical_weight_bits(q, sc)) or is_inf_bits(canonical_weight_bits(q, sc)):
                        fm |= 1 << j
            force[g] |= fm
            for j in range(32):
                k = (g << 5) + j
                v2n[k * (N // 2) + (n0 // 2):k * (N // 2) + (n0 // 2) + 16] = bytes(tile[j])
    # invert v2
    inv_scales = bytearray(N * G)
    inv_nibbles = bytearray(N * G * 16)
    for n in range(N):
        for g in range(G):
            inv_scales[n * G + g] = v2s[g * N + n]
    for n in range(N):
        for g in range(G):
            blk = bytearray(16)
            for j in range(32):
                k = (g << 5) + j
                b = v2n[k * (N // 2) + (n >> 1)]
                q = (b >> 4) & 0xF if (n & 1) else b & 0xF
                set_dense_nibble(blk, j, q)
            inv_nibbles[(n * G + g) * 16:(n * G + g + 1) * 16] = blk
    out["v2_layout_roundtrip"] = (bytes(inv_scales) == bytes(scales) and bytes(inv_nibbles) == bytes(nibbles))

    # v3
    N, K = 128, 96
    G, scales, nibbles = make_dense(N, K)
    v3n = bytearray((N // 2) * K)
    v3s = bytearray(N * G)
    force3 = [0] * G
    safe3 = bytearray(G * 32)
    for g in range(G):
        for j in range(32):
            safe3[g * 32 + j] = 1
    tiles = N // 64
    for n in range(N):
        tile = n // 64
        in_tile = n % 64
        half = in_tile // 32
        r = in_tile % 32
        rshift = (r & 1) * 4
        rbyte = r >> 1
        for g in range(G):
            sc = scales[n * G + g]
            v3s[g * N + n] = sc
            blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
            for j in range(32):
                q = dense_nibble(blk, j)
                off = (((g * tiles + tile) * 32 + j) * 32 + half * 16 + rbyte)
                v3n[off] = (v3n[off] | (q << rshift)) & 0xFF
                wb = canonical_weight_bits(q, sc)
                if is_nan_bits(wb) or is_inf_bits(wb):
                    force3[g] |= 1 << j
                elif not is_zero_bits(wb):
                    mag = wb & 0x7FFFFFFF
                    ef = (mag >> 23) & 0xFF
                    fl = (ef - 127) if ef else ((mag & 0x7FFFFF).bit_length() - 1 - 149)
                    field = 27 - fl
                    field = 1 if field <= 1 else (255 if field >= 255 else field)
                    safe3[g * 32 + j] = max(safe3[g * 32 + j], field)
    # invert v3 using v3_nibble_at / scale offset
    inv_scales = bytearray(N * G)
    inv_nibbles = bytearray(N * G * 16)
    inv_ok = True
    for n in range(N):
        tile = n // 64
        in_tile = n % 64
        half = in_tile // 32
        r = in_tile % 32
        for g in range(G):
            inv_scales[n * G + g] = v3s[g * N + n]
            blk = bytearray(16)
            for j in range(32):
                off = (((g * tiles + tile) * 32 + j) * 32 + half * 16 + (r >> 1))
                b = v3n[off]
                q = (b >> 4) & 0xF if (r & 1) else b & 0xF
                set_dense_nibble(blk, j, q)
            inv_nibbles[(n * G + g) * 16:(n * G + g + 1) * 16] = blk
    out["v3_layout_roundtrip"] = (
        bytes(inv_scales) == bytes(scales) and bytes(inv_nibbles) == bytes(nibbles)
        and all((((g * tiles + t) * 32 + j) * 32 + h * 16) % 16 == 0
                for g in range(G) for t in range(tiles) for j in range(32) for h in range(2))
    )

    # v4
    N, K = 128, 96
    G, scales, nibbles = make_dense(N, K)
    v4n = bytearray((N // 2) * K)
    v4s = bytearray(N * G)
    tiles4 = N // 128
    for n in range(N):
        tile = n // 128
        r = n % 128
        rshift = (r & 1) * 4
        rbyte = r >> 1
        for g in range(G):
            sc = scales[n * G + g]
            v4s[g * N + n] = sc
            blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
            for j in range(32):
                q = dense_nibble(blk, j)
                off = (((g * tiles4 + tile) * 32 + j) * 64 + rbyte)
                v4n[off] = (v4n[off] | (q << rshift)) & 0xFF
    inv_scales = bytearray(N * G)
    inv_nibbles = bytearray(N * G * 16)
    for n in range(N):
        tile = n // 128
        r = n % 128
        for g in range(G):
            inv_scales[n * G + g] = v4s[g * N + n]
            blk = bytearray(16)
            for j in range(32):
                off = (((g * tiles4 + tile) * 32 + j) * 64 + (r >> 1))
                b = v4n[off]
                q = (b >> 4) & 0xF if (r & 1) else b & 0xF
                set_dense_nibble(blk, j, q)
            inv_nibbles[(n * G + g) * 16:(n * G + g + 1) * 16] = blk
    out["v4_layout_roundtrip"] = (
        bytes(inv_scales) == bytes(scales) and bytes(inv_nibbles) == bytes(nibbles)
        and all((((g * tiles4 + t) * 32 + j) * 64 + l * 2) % 2 == 0
                for g in range(G) for t in range(tiles4) for j in range(32) for l in range(32))
    )

    # W1 layout roundtrip
    N, K = 64, 96
    G, scales, nibbles = make_dense(N, K)
    NG = N // 32
    w1n = bytearray((N // 2) * K)
    w1s = bytearray(N * G)
    for ng in range(NG):
        for b in range(G):
            for lane in range(32):
                n = ng * 32 + lane
                blk = nibbles[(n * G + b) * 16:(n * G + b + 1) * 16]
                tile = bytearray(16)
                for j in range(32):
                    q = dense_nibble(blk, j)
                    tile[j >> 1] |= q << ((j & 1) * 4)
                dst = (ng * G + b) * 512 + lane * 16
                w1n[dst:dst + 16] = tile
                w1s[(ng * G + b) * 32 + lane] = scales[n * G + b]
    inv_scales = bytearray(N * G)
    inv_nibbles = bytearray(N * G * 16)
    for ng in range(NG):
        for b in range(G):
            for lane in range(32):
                n = ng * 32 + lane
                src = (ng * G + b) * 512 + lane * 16
                tile = w1n[src:src + 16]
                blk = bytearray(16)
                for j in range(32):
                    q = (tile[j >> 1] >> ((j & 1) * 4)) & 0xF
                    set_dense_nibble(blk, j, q)
                inv_nibbles[(n * G + b) * 16:(n * G + b + 1) * 16] = blk
                inv_scales[n * G + b] = w1s[(ng * G + b) * 32 + lane]
    out["w1_layout_roundtrip"] = (
        bytes(inv_scales) == bytes(scales) and bytes(inv_nibbles) == bytes(nibbles)
    )

    # BF16 v1 encode/decode/validate indexing model.
    N, K = 64, 128
    row = [0] * (N * K)
    for r in range(N):
        for k in range(K):
            if (r * 7 + k * 13) % 31 == 0:
                w = 0
            elif (r * 5 + k * 3) % 37 == 0:
                w = 0x8000  # -0.0
            elif (r + k) % 53 == 0:
                w = (255 << 7) | (0x80 if (r & 1) else 0) | ((r * 3 + k) & 0x7F)  # NaN/Inf exp
            else:
                e = 100 + ((r * 11 + k * 17) % 40)
                w = (e << 7) | ((r * 19 + k * 23) & 0x807F)
            row[r * K + k] = w & 0xFFFF
    hist = [0] * 256
    for w in row:
        if w:
            hist[(w >> 7) & 255] += 1
    code = [15] * 256
    lut = [0] * 16
    for c in range(15):
        best = 256
        for e in range(256):
            if code[e] == 15 and (best == 256 or hist[e] > hist[best]):
                best = e
        lut[c] = best
        code[best] = c
    col = [0] * (N * K)
    for r in range(N):
        for k in range(K):
            col[k * N + r] = row[r * K + k]
    sm = bytearray(N * K)
    nib = bytearray(N * K // 2)
    ptr = [0] * (K + 1)
    nonfinite = [0] * (K // 32)
    negative = [0] * (N * K // 32)
    csr = []
    for k in range(K):
        for r in range(N):
            w = row[r * K + k]
            i = k * N + r
            e = (w >> 7) & 255
            c = code[e] if w else 15
            if e == 255:
                nonfinite[k // 32] |= 1 << (k % 32)
            if w >> 15:
                negative[i // 32] |= 1 << (i % 32)
            nib[i // 2] |= c << (4 * (i & 1))
            if c != 15:
                sm[i] = ((w >> 8) & 128) | (w & 127)
            elif w:
                csr.append((w << 16) | r)
        ptr[k + 1] = len(csr)

    def bit_get(arr, i):
        return (arr[i // 32] >> (i % 32)) & 1

    def decode_bf16(k, r):
        i = k * N + r
        c = (nib[i // 2] >> (4 * (i & 1))) & 15
        if c != 15:
            s = sm[i]
            return ((s & 128) << 8) | (lut[c] << 7) | (s & 127)
        lo, hi = ptr[k], ptr[k + 1]
        while lo < hi:
            mid = (lo + hi) // 2
            ent = csr[mid]
            er = ent & 0xFFFF
            if er == r:
                return ent >> 16
            if er < r:
                lo = mid + 1
            else:
                hi = mid
        return 0

    roundtrip_ok = all(decode_bf16(k, r) == row[r * K + k] for k in range(K) for r in range(N))
    neg_ok = all(
        bit_get(negative, k * N + r) == ((row[r * K + k] >> 15) & 1)
        for k in range(K) for r in range(N)
    )
    out["bf16_v1_encode_decode_roundtrip"] = roundtrip_ok
    out["bf16_v1_negative_index_ok"] = neg_ok
    out["bf16_v1_escape_count"] = len(csr)
    # gap logic: acc -0, skipped positive weight clears -0; negative weight keeps -0.
    neg_bits = [0] * ((N * K + 31) // 32)
    # synthetic negative weight at neuron k=4, positive at k=5 for row r=1
    neg_bits[(4 * N + 1) // 32] |= 1 << ((4 * N + 1) % 32)
    def gap(acc_bits, first, end, r):
        if acc_bits != 0x80000000:
            return acc_bits
        for kk in range(first, end):
            if not bit_get(neg_bits, kk * N + r):
                return 0x00000000
        return acc_bits
    out["bf16_v1_gap_sign_rule"] = (
        gap(0x80000000, 4, 5, 1) == 0x80000000 and gap(0x80000000, 5, 6, 1) == 0
    )

    # BF16 v2 uint4 low-halfword-first indexing.
    vals = [0x3F80 + i for i in range(8)]  # distinct BF16 bit patterns
    packed_words = []
    for p in range(4):
        packed_words.append(vals[2 * p] | (vals[2 * p + 1] << 16))
    u4_ok = True
    for p in range(4):
        pw = packed_words[p]
        w0 = (pw << 16) & 0xFFFFFFFF
        w1 = pw & 0xFFFF0000
        if (w0 >> 16) != vals[2 * p] or (w1 >> 16) != vals[2 * p + 1]:
            u4_ok = False
    out["bf16_v2_uint4_indexing"] = u4_ok
    # row coverage
    N, kWaveRows, kBlockWaves = N_BF16, 256, 4
    tiles = N // kWaveRows
    gridx = (tiles + kBlockWaves - 1) // kBlockWaves
    seen_rows = []
    for bx in range(gridx):
        for w in range(kBlockWaves):
            tile = bx * kBlockWaves + w
            if tile >= tiles:
                continue
            for lane in range(32):
                row0 = tile * kWaveRows + lane * 8
                seen_rows.extend(range(row0, row0 + 8))
    out["bf16_v2_row_coverage"] = sorted(seen_rows) == list(range(N_BF16))
    # split coverage
    split_ok = True
    for K in (K_BF16, K_BF16_SHARED):
        covered = []
        for s in range(SPLITS_BF16):
            L = K // SPLITS_BF16
            covered.extend(range(s * L, (s + 1) * L))
        split_ok = split_ok and covered == list(range(K))
    out["bf16_v2_split_coverage"] = split_ok
    # lower_bound 16-step check
    def lower_bound_dev(lst, count, key):
        lo, hi = 0, count
        for _ in range(16):
            if lo >= hi:
                break
            mid = lo + ((hi - lo) >> 1)
            if (lst[mid] & 0xFFFF) < key:
                lo = mid + 1
            else:
                hi = mid
        return lo
    import bisect
    lb_ok = True
    for trial in range(100):
        count = rng.randrange(0, 200)
        ks = sorted(rng.sample(range(K_BF16), count)) if count <= K_BF16 else []
        lst = [k | ((trial & 15) << 16) for k in ks]
        key = rng.randrange(0, K_BF16 + 1)
        if lower_bound_dev(lst, len(lst), key) != bisect.bisect_left(ks, key):
            lb_ok = False
            break
    out["bf16_v2_lower_bound_ok"] = lb_ok

    # BF16 v1 vs v2 numerical law example (sequential chain vs Split-K=16 tree).
    Ktest = 256
    ones_w = py_float_to_f32_bits(1.0)
    xs = [py_float_to_f32_bits(2.0 ** 24)] + [ones_w] * (Ktest - 1)
    acc = 0
    for k in range(Ktest):
        acc = f32_fma_bits(ones_w, xs[k], acc)
    v1_out = acc
    splits = []
    for s in range(16):
        a = 0
        for k in range(s * 16, (s + 1) * 16):
            a = f32_fma_bits(ones_w, xs[k], a)
        splits.append(a)

    def tree16(vals):
        cur = list(vals)
        while len(cur) > 1:
            cur = [f32_add_bits(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
        return cur[0]

    v2_out = tree16(splits)
    out["bf16_v1_vs_v2_law_example"] = {
        "v1_single_chain": hex(v1_out),
        "v2_splitk16_tree": hex(v2_out),
        "same_law": v1_out == v2_out,
        "values": [f32_bits_to_py(v1_out), f32_bits_to_py(v2_out)],
    }

    # Published clamped_relu2 BF16 rounding point vs research W1 F32 relu2.
    y_bits = py_float_to_f32_bits(1.0)
    y = f32_bits_to_py(y_bits)
    x_div = py_float_to_f32_bits(Fraction(y) / 16)
    tanh_val = math.tanh(f32_bits_to_py(x_div))
    clamped_bits = py_float_to_f32_bits(16.0 * tanh_val)
    clamped = f32_bits_to_py(clamped_bits)
    research_relu = f32_mul_bits(clamped_bits, clamped_bits)
    # BF16 round-to-nearest-even of clamped, then square in BF16 (published path rounds to input dtype).
    b16 = clamped_bits & 0xFFFF0000
    lsb = (clamped_bits >> 16) & 1
    rounded = (clamped_bits + 0x7FFF + lsb) & 0xFFFF0000
    bf16_clamped_bits = rounded & 0xFFFF0000
    pub_squared = f32_mul_bits(bf16_clamped_bits, bf16_clamped_bits)
    pub_b16 = (pub_squared + 0x7FFF + ((pub_squared >> 16) & 1)) & 0xFFFF0000
    research_b16 = (research_relu + 0x7FFF + ((research_relu >> 16) & 1)) & 0xFFFF0000
    out["published_activation_rounding_example"] = {
        "y": f32_bits_to_py(y_bits),
        "clamped_f32_bits": hex(clamped_bits),
        "clamped_bf16_bits": hex(bf16_clamped_bits),
        "research_f32_relu2_bits": hex(research_relu),
        "published_bf16_relu2_bits": hex(pub_b16),
        "research_vs_published_bf16_differ": research_b16 != pub_b16,
    }

    # W2 dense/gated guard models on synthetic fixtures.
    def tree32(vals):
        t = list(vals)
        s = 16
        while s > 0:
            for j in range(s):
                t[j] = f32_add_bits(t[j], t[j + s])
            s >>= 1
        return t[0]

    def make_blocks(N, K, scale_fn, nib_fn):
        G = K // 32
        scales = bytearray(N * G)
        nibbles = bytearray(N * G * 16)
        for n in range(N):
            for g in range(G):
                sc = scale_fn(n, g)
                scales[n * G + g] = sc
                blk = bytearray(16)
                for j in range(32):
                    set_dense_nibble(blk, j, nib_fn(n, g, j))
                nibbles[(n * G + g) * 16:(n * G + g + 1) * 16] = blk
        return G, scales, nibbles

    def w2_dense_rows(N, K, scales, nibbles, mid_bits_rows):
        G = K // 32
        outs = []
        for tb in mid_bits_rows:
            per_n = []
            for n in range(N):
                lanes = [0] * 32
                for g in range(G):
                    sc = scales[n * G + g]
                    blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
                    for j in range(32):
                        q = dense_nibble(blk, j)
                        wb = canonical_weight_bits(q, sc)
                        k = (g << 5) + j
                        lanes[j] = f32_fma_bits(wb, tb[k], lanes[j])
                per_n.append(tree32(lanes))
            outs.append(per_n)
        return outs

    def w2_gated_v2(N, K, scales, nibbles, mid_bits_rows):
        G = K // 32
        # builder: mid != 0.0f (NaN !=0 true, -0 false)
        masks = []
        for g in range(G):
            word = 0
            for j in range(32):
                k = (g << 5) + j
                act = False
                for tb in mid_bits_rows:
                    if is_nan_bits(tb[k]):
                        act = True
                    else:
                        if f32_bits_to_py(tb[k]) != 0.0:
                            act = True
                if act:
                    word |= 1 << j
            masks.append(word)
        lists = []
        for j in range(32):
            lists.append([g for g in range(G) if (masks[g] >> j) & 1])
        outs = []
        for tb in mid_bits_rows:
            per_n = []
            for n in range(N):
                lanes = [0] * 32
                for j in range(32):
                    glist = lists[j]
                    acc = 0
                    for g in glist:
                        sc = scales[n * G + g]
                        blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
                        wb = canonical_weight_bits(dense_nibble(blk, j), sc)
                        acc = f32_fma_bits(wb, tb[(g << 5) + j], acc)
                    replay = False
                    if is_zero_bits(acc):
                        for g in glist:
                            xb = tb[(g << 5) + j]
                            if is_nan_bits(xb) or f32_bits_to_py(xb) != 0.0:
                                replay = True
                                break
                    if is_nan_bits(acc):
                        replay = True
                    if replay:
                        acc = 0
                        for g in range(G):
                            sc = scales[n * G + g]
                            blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
                            wb = canonical_weight_bits(dense_nibble(blk, j), sc)
                            acc = f32_fma_bits(wb, tb[(g << 5) + j], acc)
                    lanes[j] = acc
                per_n.append(tree32(lanes))
            outs.append(per_n)
        return outs, masks, lists

    def w2_gated_v34(N, K, scales, nibbles, mid_bits_rows, use_safe=True):
        G = K // 32
        force = [0] * G
        safe = [[1] * 32 for _ in range(G)]
        for g in range(G):
            for j in range(32):
                for n in range(N):
                    sc = scales[n * G + g]
                    blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
                    wb = canonical_weight_bits(dense_nibble(blk, j), sc)
                    if is_nan_bits(wb) or is_inf_bits(wb):
                        force[g] |= 1 << j
                    elif not is_zero_bits(wb):
                        mag = wb & 0x7FFFFFFF
                        ef = (mag >> 23) & 0xFF
                        fl = (ef - 127) if ef else ((mag & 0x7FFFFF).bit_length() - 1 - 149)
                        field = 27 - fl
                        field = 1 if field <= 1 else (255 if field >= 255 else field)
                        safe[g][j] = max(safe[g][j], field)
        unsafe_mask = 0
        masks = []
        for g in range(G):
            word = force[g]
            for j in range(32):
                k = (g << 5) + j
                act = ((force[g] >> j) & 1) != 0
                unsafe = False
                for tb in mid_bits_rows:
                    bits = tb[k]
                    if is_zero_bits(bits):
                        continue
                    act = True
                    ef = (bits >> 23) & 0xFF
                    if use_safe and (ef == 0 or ef == 255 or ef < safe[g][j]):
                        unsafe = True
                if act:
                    word |= 1 << j
                if unsafe:
                    unsafe_mask |= 1 << j
            masks.append(word)
        if unsafe_mask:
            masks = [w | unsafe_mask for w in masks]
        lists = [[g for g in range(G) if (masks[g] >> j) & 1] for j in range(32)]
        outs = []
        for tb in mid_bits_rows:
            per_n = []
            for n in range(N):
                lanes = [0] * 32
                for j in range(32):
                    acc = 0
                    for g in lists[j]:
                        sc = scales[n * G + g]
                        blk = nibbles[(n * G + g) * 16:(n * G + g + 1) * 16]
                        wb = canonical_weight_bits(dense_nibble(blk, j), sc)
                        acc = f32_fma_bits(wb, tb[(g << 5) + j], acc)
                    lanes[j] = acc
                per_n.append(tree32(lanes))
            outs.append(per_n)
        return outs, masks, lists

    # Random fixture with zero, normal, subnormal, nonfinite, special scales.
    N, K = 4, 64
    rng2 = random.Random(0xD1442)

    def sc_fn(n, g):
        pat = [0, 1, 2, 120, 127, 252, 253, 254, 255]
        return pat[(n * 3 + g * 5) % len(pat)]

    def nib_fn(n, g, j):
        return rng2.randrange(16)

    G, scales, nibbles = make_blocks(N, K, sc_fn, nib_fn)
    mid_rows_bits = []
    for t in range(3):
        row = []
        for k in range(K):
            sel = rng2.randrange(10)
            if sel == 0:
                b = 0x00000000
            elif sel == 1:
                b = 0x80000000
            elif sel == 2:
                b = 0x00000001
            elif sel == 3:
                b = 0x7F800000
            elif sel == 4:
                b = 0xFF800000
            elif sel == 5:
                b = 0x7FC00000
            else:
                b = py_float_to_f32_bits((rng2.random() - 0.5) * 2.0)
            row.append(b)
        mid_rows_bits.append(row)
    dense_rand = w2_dense_rows(N, K, scales, nibbles, mid_rows_bits)
    v2_rand, _, _ = w2_gated_v2(N, K, scales, nibbles, mid_rows_bits)
    v34_rand, _, _ = w2_gated_v34(N, K, scales, nibbles, mid_rows_bits, True)
    out["w2_guard_random_equal"] = (
        dense_rand == v2_rand == v34_rand
    )
    # Signed-zero underflow fixture.
    N2, K2 = 4, 64

    def sc2(n, g):
        return 0 if g == 0 else 127

    def nib2(n, g, j):
        return 9 if g == 0 else 2  # -0.5 at scale0 -> -2^-128; +1.0 at scale127

    G2, sc2b, nib2b = make_blocks(N2, K2, sc2, nib2)
    mid_zero = []
    for k in range(K2):
        if k < 32:
            mid_zero.append(97 << 23)  # 2^-30; product -2^-158 -> -0
        else:
            mid_zero.append(0x00000000)  # +0.0; dense +1*+0 clears -0
    dense_z = w2_dense_rows(N2, K2, sc2b, nib2b, [mid_zero])
    v2_z, masks2, lists2 = w2_gated_v2(N2, K2, sc2b, nib2b, [mid_zero])
    v34_z, masks34, lists34 = w2_gated_v34(N2, K2, sc2b, nib2b, [mid_zero], True)
    v_naive, _, _ = w2_gated_v34(N2, K2, sc2b, nib2b, [mid_zero], False)
    out["w2_signed_zero_guard"] = {
        "dense_bits": hex(dense_z[0][0]),
        "v2_bits": hex(v2_z[0][0]),
        "v34_bits": hex(v34_z[0][0]),
        "naive_no_guard_bits": hex(v_naive[0][0]),
        "guard_required": dense_z[0][0] == 0x00000000 and v_naive[0][0] == 0x80000000,
        "guards_equal_dense": dense_z == v2_z == v34_z,
        "v2_replay_path_triggered": lists2[0] == [0] and dense_z == v2_z,
        "v34_escalated_all_groups": masks34[0] & 1 == 1 and masks34[1] & 1 == 1,
    }
    # Law summary
    all_fail = any(out["decode_4096_mismatches"].values()) or out["scale_word_bad_mismatches"] != 0
    all_fail = all_fail or not out["tree_is_exact_16_8_4_2_1"]
    for k in (
        "v2_layout_roundtrip", "v3_layout_roundtrip", "v4_layout_roundtrip",
        "w1_layout_roundtrip", "bf16_v1_encode_decode_roundtrip",
        "bf16_v1_negative_index_ok", "bf16_v1_gap_sign_rule",
        "bf16_v2_uint4_indexing", "bf16_v2_row_coverage",
        "bf16_v2_split_coverage", "bf16_v2_lower_bound_ok",
        "w2_guard_random_equal",
    ):
        all_fail = all_fail or not out[k]
    all_fail = all_fail or not out["w2_signed_zero_guard"]["guards_equal_dense"]
    all_fail = all_fail or not out["w2_signed_zero_guard"]["guard_required"]
    all_fail = all_fail or out["bf16_v1_vs_v2_law_example"]["same_law"]
    out["pass"] = not all_fail
    return out


@lru_cache(maxsize=None)
def law_checks_cached():
    return layout_checks()


# ---------------------------------------------------------------------------
# Bundle audit
# ---------------------------------------------------------------------------

def audit_bundle(files):
    """Audit a dict {relative_path: text} of archived summaries."""
    errors = []
    warnings = []
    runs = OrderedDict()
    for fam, rel in RUN_FILES.items():
        if rel not in files:
            add_diag(errors, "MISSING_RUN", f"missing {rel}", rel)
            continue
        info = parse_run_text(fam, rel, files[rel])
        runs[fam] = info
    parsed = {}
    for fam, info in runs.items():
        if fam in ("w2_v1", "w2_v2", "w2_v3", "w2_v4"):
            parsed[fam] = audit_w2_run(info, errors, warnings)
        elif fam == "w1_fused_v3":
            parsed[fam] = audit_w1_run(info, errors, warnings)
        elif fam == "bf16_v1":
            parsed[fam] = audit_bf16_v1_run(info, errors, warnings)
        elif fam == "bf16_v2":
            parsed[fam] = audit_bf16_v2_run(info, errors, warnings)
    # Cross-file route population equality for BF16 v1 vs v2 overlapping points.
    overlap_checks = []
    if "bf16_v1" in parsed and "bf16_v2" in parsed:
        v1map = {
            (p["K"], p["T"], round(p["s"], 6), round(p["rho"], 6)): p["active"]
            for p in parsed["bf16_v1"]["points"]
        }
        v2map = {
            (p["K"], p["T"], round(p["s"], 6), round(p["rho"], 6)): p["active"]
            for p in parsed["bf16_v2"]["points"]
        }
        common = sorted(set(v1map) & set(v2map))
        mism = [k for k in common if v1map[k] != v2map[k]]
        if mism:
            add_diag(errors, "ROUTE_POPULATION_MISMATCH", f"bf16 v1/v2 active mismatch at {mism[:3]}")
        overlap_checks = {
            "overlapping_points": len(common),
            "active_matches": len(common) - len(mism),
            "mismatches": mism,
        }
    # Strict pairs and winners.
    strict_pairs = []
    for fam, r in parsed.items():
        meta = FAMILY_META[fam]
        for p in r["points"]:
            if fam.startswith("w2_"):
                sp = {
                    "family": fam,
                    "run_file": r["file"],
                    "sha": r["sha"],
                    "M": p.get("M"),
                    "U": p.get("U"),
                    "s": p.get("s"),
                    "dense_ms": p.get("dense_ms"),
                    "gated_ms": p.get("gated_ms"),
                    "build_ms": p.get("build_ms"),
                    "speedup_printed": p.get("speedup_printed"),
                    "charged_ms": p.get("charged_ms"),
                    "charged_speedup": p.get("charged_speedup"),
                    "parity_ok": p.get("parity_ok"),
                    "strict_pair": p.get("strict_pair"),
                    "strict_reasons": p.get("strict_reasons"),
                    "degenerate": p.get("degenerate"),
                    "build_included_in_gated": False,
                }
            elif fam == "bf16_v1":
                sp = {
                    "family": fam,
                    "run_file": r["file"],
                    "sha": r["sha"],
                    "K": p.get("K"),
                    "T": p.get("T"),
                    "s": p.get("s"),
                    "rho": p.get("rho"),
                    "dense_ms": p.get("dense_ms"),
                    "sparse_ms": p.get("sparse_ms"),
                    "charged_speedup": p.get("dense_over_sparse"),
                    "speedup_printed": None,
                    "parity_ok": p.get("diffs") == 0,
                    "strict_pair": True,
                    "strict_reasons": [],
                    "degenerate": p.get("degenerate"),
                    "build_included_in_gated": True,
                    "note": "sparse/bf12 ms include build kernel (source); bf12 excluded as different CSR layout",
                }
            elif fam == "bf16_v2":
                sp = {
                    "family": fam,
                    "run_file": r["file"],
                    "sha": r["sha"],
                    "K": p.get("K"),
                    "T": p.get("T"),
                    "s": p.get("s"),
                    "rho": p.get("rho"),
                    "dense_ms": p.get("dense_ms"),
                    "gated_ms": p.get("gated_ms"),
                    "build_ms": p.get("build_ms"),
                    "charged_speedup": p.get("speedup_printed"),
                    "speedup_printed": p.get("speedup_printed"),
                    "parity_ok": p.get("parity_ok"),
                    "strict_pair": True,
                    "strict_reasons": [],
                    "degenerate": abs(p.get("s", 0.0)) >= 1.0 or p.get("active", 1) == 0,
                    "build_included_in_gated": True,
                }
            else:
                continue
            if sp["strict_pair"]:
                strict_pairs.append(sp)
    # Rank only within each family; cross-family rank explicitly forbidden.
    by_family = {}
    for fam in RUN_FILES:
        cand = [x for x in strict_pairs if x["family"] == fam and x["parity_ok"] and not x["degenerate"]]
        if cand:
            best = max(cand, key=lambda x: x["charged_speedup"])
            by_family[fam] = best
    all_strict_nondeg = [
        x for x in strict_pairs if x["parity_ok"] and not x["degenerate"] and x["family"] != "w1_fused_v3"
    ]
    fastest_any = max(all_strict_nondeg, key=lambda x: x["charged_speedup"]) if all_strict_nondeg else None
    law = law_checks_cached()
    if not law["pass"]:
        add_diag(errors, "NUMERICAL_LAW_SELF_TEST_FAIL", "synthetic layout/decode/guard self-test failed")
    for fam in parsed:
        for w in parsed[fam].get("warnings", []):
            warnings.append({"code": w["code"], "detail": w["detail"], "file": parsed[fam]["file"]})
    result = {
        "errors": errors,
        "warnings": warnings,
        "runs": OrderedDict((fam, parsed[fam]) for fam in parsed),
        "raw_summaries": OrderedDict((fam, runs[fam]) for fam in runs),
        "route_reproduction": {
            fam: parsed[fam].get("reproduced", {})
            for fam in ("w2_v1", "w2_v2", "w2_v3", "w2_v4")
            if fam in parsed
        },
        "bf16_route_overlap": overlap_checks,
        "strict_pairs": strict_pairs,
        "fastest_strict_by_family": by_family,
        "fastest_strict_any_family": fastest_any,
        "ranking_policy": (
            "Only within-run, same-layout/same-law dense-vs-sparse pairs with clean parity are ranked; "
            "cross-run/cross-version/cross-family ranking is rejected because REMOTE_SHA, GPU clock/power "
            "state, dense baseline/token-pass schedule, parity definition and byte scope differ. "
            "Costs are shown both as printed (build excluded where applicable) and charged (build added)."
        ),
        "law": law,
        "missing_measurements": MISSING_MEASUREMENTS,
    }
    return result


MISSING_MEASUREMENTS = {
    "E_portability_correctness": [
        "Same binary/REMOTE_SHA paired A/B of dense vs gated for v2/v3/v4 on identical shapes; archived runs have different SHA and dense_ms varies 0.54-1.38 ms for the same geometry.",
        "Record GPU clock/power/temperature and runner state during timing; report per-rep samples, median, min/max, p95, bootstrap CI, not just mean/median.",
        "Full-output canonical CPU oracle on every sweep point (v2/v3/v4 sweeps only dense-vs-gated; v1 lacks build_err; bf16 v2 oracle is 32 of 5632 rows); include special scales (0,253,254,255), signed-zero underflow, subnormals, NaN payloads, Inf, -0 inputs, and scaled error flags.",
        "Sequential build->gated single cold-flush timing and hot-mask variant; charge launch, build, reads, metadata, sync, host validation, cleanup and failure/replay/escalation paths; report peak packing memory separately (v1/v2 summaries lack allocation budget).",
        "BF16 numerical-law decision: bf16 v1 single-chain vs bf16 v2 Split-K=16 tree produce different bits; publish full-output diff and choose one canonical law or report both. Include partial/reduce/output bytes and warm-pipeline reduce time; include all TP3 shards (7552,7552,7424 dense; 2432,2432,2304 shared).",
        "Reconcile research kernels with published ML5 path: published clamped_relu2 rounds clamped value to input dtype before square (official-moe.txt:196-200), routed experts serve MXFP4 x MXFP8 with online dynamic MXFP8 activation quantization (official-mxfp4), research kernels use F32 activations and a 1-ULP tanh polynomial with no BF16 rounding point; measure end-to-end greedy/sampled parity against published path.",
        "Real route populations and distributions: 512 experts, top_k=10, M=1..4, actual router overlap/C=1..4 entries, per-layer/per-expert ReLU^2 active fraction and correlation rho; current fixtures are fixed M=4/U=36 or M=1/U=10 and iid/permutation zeros.",
        "Whole-step/full-model/cold-prefill/per-session measurements: W1+relu+W2 dense vs sparse, W1 fused mask emission -> W2 gated, S=1,2,4,8 sessions, TTFT, decode/prefill tok/s, ITL p99, slowest-stream floor, failure costs; archived runs are W2-only or W1-only microbench and cannot establish 3x whole-step or 100 tok/s.",
        "Fix W1 summary field conflation: separate numerical parity from speed_ok; rerun v3 vs v2 with CIs; include s=0.5,0.95,1.0; never compare W1 ms to W2 ms as the same operator.",
    ],
    "D_hardware": [
        "Measured gfx1151 memory bandwidth under cold-MALL flush and actual HBM/L2 traffic counters to validate byte formulas (v3 C-weighted traffic vs v4 logical+out; v2/v1 missing traffic); explain 2.5x cross-run dense_ms spread via clock/power/thermal/driver state.",
        "Measure empty-kernel/event launch and host sync/readback overhead; build_ms 0.013-0.075 ms for tiny masks suggests a launch/cold-read floor; measure separately from compute.",
        "Measure real sector amplification and cache reuse for v2/v3/v4 layouts (16-byte aligned sectors, C>1 cached vs streaming path, v3 two token passes vs v4 paired C=2 pass, v4 balanced pair order).",
        "Verify peak GPU+host packing allocation/residency for all versions (v1/v2 summaries lack BENCH_ALLOC; v3/v4 report 140.27 MiB under 200 MiB logical; W1 reports 199.18 MiB; bf16 v2 SHARD peak is logical bytes).",
        "Measure failure/replay/escalation costs: v1/v2 runtime dense replay on zero leaf/NaN, v3/v4 safe_min_exp escalation forcing all groups, v4 checked slow path for special scales, error atomicOr paths and cleanup latency; none are in archived summaries.",
        "Measure dense/sparse at M=2,3 and C=3,4 route populations, real expert overlap, and S=1,2,4,8 whole-step fairness; measure cold prefill and true per-session speed with complete matched work.",
    ],
}


# ---------------------------------------------------------------------------
# Claim / comparison evaluator (used by tests and CLI policy checks)
# ---------------------------------------------------------------------------

def find_point(result, family, match):
    run = result["runs"].get(family)
    if not run:
        return None
    for p in run["points"]:
        ok = True
        for k, v in match.items():
            if k in p:
                pv = p[k]
                if isinstance(v, float):
                    if abs(float(pv) - v) > 1e-9:
                        ok = False
                elif pv != v:
                    ok = False
            elif k in p.get("fields", {}):
                if abs(float(p["fields"][k]) - float(v)) > 1e-9 if isinstance(v, (int, float)) else p["fields"][k] != v:
                    ok = False
            else:
                ok = False
        if ok:
            return p
    return None


def evaluate_claim(result, claim):
    """Return {accepted, reasons, detail, value?} for a proposed comparison/claim."""
    kind = claim.get("kind")
    reasons = []
    detail = {}
    if kind in ("compare_points", "rank_speedup_across_runs", "compare_arrays"):
        fa, fb = claim.get("run_a"), claim.get("run_b")
        pa = find_point(result, fa, claim.get("point_a", {}))
        pb = find_point(result, fb, claim.get("point_b", {}))
        if pa is None or pb is None:
            return {"accepted": False, "reasons": ["POINT_NOT_FOUND"], "detail": {}}
        if fa == fb and pa is pb:
            # same point comparison of dense vs gated is allowed only for ratio with clean parity
            if kind == "compare_points" and claim.get("metric") in ("dense_ms", "gated_ms", "speedup"):
                if pa.get("parity_ok"):
                    metric = claim.get("metric")
                    if metric == "speedup":
                        val = pa.get("speedup_printed")
                        if val is None:
                            val = pa.get("dense_over_sparse")
                        if val is None:
                            val = pa.get("charged_speedup")
                    else:
                        val = pa.get(metric)
                    return {"accepted": True, "reasons": [], "detail": {"same_run": True, "value": val}}
                return {"accepted": False, "reasons": ["PARITY_GATE_FAIL"], "detail": {}}
        if result["runs"][fa].get("sha") != result["runs"][fb].get("sha"):
            reasons.append("CROSS_RUN_SHA_MISMATCH")
        reasons.append("CROSS_RUN_ABSOLUTE_OR_RANK_FORBIDDEN_WITHOUT_SAME_CLOCK_CONTROLS")
        if fa != fb:
            ma, mb = FAMILY_META[fa], FAMILY_META[fb]
            if ma["operator"] != mb["operator"] and {fa, fb} == {"w1_fused_v3", "w2_v2"} or "w1_fused_v3" in (fa, fb):
                reasons.append("DIFFERENT_OPERATOR_W1_VS_W2")
            if ("bf16" in fa) != ("bf16" in fb):
                reasons.append("WEIGHT_FORMAT_OR_STACK_MISMATCH")
            if {fa, fb} == {"bf16_v1", "bf16_v2"} or (
                ma["law"] != mb["law"] and "w2_" in fa and "w2_" in fb
            ):
                reasons.append("NUMERICAL_LAW_MISMATCH")
            if {fa, fb} == {"w2_v1", "w2_v2"} or {fa, fb} == {"w2_v1", "w2_v3"} or {fa, fb} == {"w2_v1", "w2_v4"}:
                reasons.append("LAYOUT_OR_DENSE_CONTROL_MISMATCH")
            if {fa, fb} == {"w2_v2", "w2_v3"} or {fa, fb} == {"w2_v2", "w2_v4"} or {fa, fb} == {"w2_v3", "w2_v4"}:
                reasons.append("DENSE_CONTROL_OR_TRAFFIC_ACCOUNTING_MISMATCH")
            if ma["parity_definition"] != mb["parity_definition"]:
                reasons.append("PARITY_DEFINITION_MISMATCH")
            if ma["clock_scope"] != mb["clock_scope"]:
                reasons.append("CLOCK_SCOPE_MISMATCH")
            if ma["byte_scope"] != mb["byte_scope"]:
                reasons.append("TRAFFIC_BYTE_DEFINITION_MISMATCH")
            if ma["build_included_in_gated"] != mb["build_included_in_gated"]:
                reasons.append("COST_SCOPE_MISMATCH")
            if ma["route_population"] != mb["route_population"]:
                reasons.append("ROUTE_POPULATION_MISMATCH")
        # Additional comparison-specific mismatches within same family points.
        if fa == "w2_v3" and fb == "w2_v4" and claim.get("metric", "").endswith("traffic_bytes"):
            reasons.append("TRAFFIC_BYTE_DEFINITION_MISMATCH")
        if claim.get("metric", "").startswith("dense") and fa == "w2_v3" and fb == "w2_v4":
            reasons.append("DENSE_CONTROL_MISMATCH_C_PASS_VS_CHUNKED")
        if fa == fb and pa is not pb:
            reasons.append("DIFFERENT_CONFIG_POINT")
        detail = {
            "point_a": {"family": fa, "fields": pa.get("fields")},
            "point_b": {"family": fb, "fields": pb.get("fields")},
        }
        return {"accepted": False, "reasons": sorted(set(reasons)), "detail": detail}
    if kind == "claim_full_path_speedup":
        fam = claim.get("family")
        p = find_point(result, fam, claim.get("point", {}))
        if p is None:
            return {"accepted": False, "reasons": ["POINT_NOT_FOUND"], "detail": {}}
        if fam.startswith("w2_"):
            if not FAMILY_META[fam]["build_included_in_gated"]:
                reasons.append("OMITTED_RECURRING_BUILD_COST")
                reasons.append("GATED_TIMING_EXCLUDES_BUILD_MS")
            charged = p.get("charged_speedup")
        else:
            charged = p.get("speedup_printed") or p.get("dense_over_sparse")
        claimed = claim.get("claimed_speedup")
        if claimed is not None and charged is not None and abs(float(claimed) - charged) > max(0.05, 0.02 * charged):
            reasons.append("CLAIMED_SPEEDUP_OMITS_OR_MISSTATES_CHARGED_COST")
        return {
            "accepted": not reasons,
            "reasons": sorted(set(reasons)),
            "detail": {"charged_speedup": charged, "printed_speedup": p.get("speedup_printed")},
        }
    if kind == "claim_byte_reduction":
        fam = claim.get("family")
        p = find_point(result, fam, claim.get("point", {}))
        if p is None:
            return {"accepted": False, "reasons": ["POINT_NOT_FOUND"], "detail": {}}
        basis = claim.get("basis", "logical")
        claimed = claim.get("claimed_pct")
        if fam == "bf16_v2" and basis in ("weight", "full_path") and claim.get("label") == "full_path":
            if basis == "weight":
                reasons.append("OMITTED_PARTIAL_REDUCE_AND_OUTPUT_BYTES")
            exp = p.get("full_logical_byte_reduction_pct") if basis == "weight" else p.get("weight_only_byte_reduction_pct")
        else:
            exp = p.get("byte_reduction_pct")
            if fam == "bf16_v2":
                exp = p.get("weight_only_byte_reduction_pct") if basis == "weight" else p.get("full_logical_byte_reduction_pct")
            if fam == "w2_v3" and basis == "traffic":
                rep = p.get("reproduced", {})
                exp = 100.0 * (1.0 - rep.get("gated_traffic_v3", 0) / max(1, rep.get("dense_traffic_v3", 1)))
            if fam == "w2_v4" and basis == "traffic":
                rep = p.get("reproduced", {})
                exp = 100.0 * (1.0 - rep.get("gated_traffic_v4", 0) / max(1, rep.get("dense_traffic_v4", 1)))
            if fam == "w2_v2" and basis == "traffic":
                reasons.append("TRAFFIC_BYTES_NOT_DEFINED_FOR_FAMILY")
                exp = None
        if exp is not None and claimed is not None and abs(float(claimed) - exp) > 0.05:
            reasons.append("BYTE_REDUCTION_MISMATCH")
        if claim.get("cross_version_traffic") and fam in ("w2_v3", "w2_v4"):
            reasons.append("TRAFFIC_BYTE_DEFINITION_MISMATCH")
        return {"accepted": not reasons and exp is not None, "reasons": sorted(set(reasons)), "detail": {"expected_pct": exp}}
    if kind == "claim_parity_status":
        fam = claim.get("family")
        run = result["runs"].get(fam)
        if not run:
            return {"accepted": False, "reasons": ["RUN_NOT_FOUND"], "detail": {}}
        if claim.get("claim") == "w1_parity_failed_numerically":
            reasons.append("MISATTRIBUTED_PARITY_LABEL_W1_SWEEP_END_PARITY_FAIL_IS_SPEED_GATE")
        if claim.get("claim") == "v2_canonical_oracle_verified_in_run":
            reasons.append("PARITY_NO_CANONICAL_ORACLE_IN_RUN")
        if claim.get("claim") == "v1_strict_layout_control":
            reasons.append("LAYOUT_CONTROL_MISMATCH")
        if claim.get("claim") == "bf16_v1_v2_same_law":
            reasons.append("NUMERICAL_LAW_MISMATCH")
        if claim.get("claim") == "w2_v2_canonical_law_identical_to_v3_v4" and claim.get("rank", False):
            reasons.append("SAME_W2_LAW_BUT_NOT_CROSS_RUN_RANKABLE")
        return {"accepted": not reasons, "reasons": sorted(set(r for r in reasons if r)), "detail": {}}
    if kind == "claim_degenerate_speedup":
        fam = claim.get("family")
        p = find_point(result, fam, claim.get("point", {}))
        if p is None:
            return {"accepted": False, "reasons": ["POINT_NOT_FOUND"], "detail": {}}
        if p.get("degenerate"):
            reasons.append("DEGENERATE_ALL_ZERO_NO_WEIGHT_READS")
        if fam.startswith("w2_") and not FAMILY_META[fam]["build_included_in_gated"]:
            reasons.append("GATED_TIMING_EXCLUDES_BUILD_MS")
        return {"accepted": not reasons, "reasons": sorted(set(reasons)), "detail": {"degenerate": p.get("degenerate")}}
    if kind == "claim_route_population":
        fam = claim.get("family")
        p = find_point(result, fam, claim.get("point", {}))
        if p is None:
            return {"accepted": False, "reasons": ["POINT_NOT_FOUND"], "detail": {}}
        if fam == "bf16_v1" or fam == "bf16_v2":
            exp = bf16_active_count(p["K"], p["T"], p["s"], p["rho"])
            exp_bytes = exp * N_BF16 * 2
            if p.get("active") != exp or (p.get("gated_bytes") is not None and p.get("gated_bytes") != exp_bytes):
                reasons.append("ROUTE_POPULATION_MISMATCH")
            return {"accepted": not reasons, "reasons": reasons, "detail": {"expected_active": exp, "expected_gated_bytes": exp_bytes}}
        rep = p.get("reproduced", {})
        if p.get("gated_bytes") != rep.get("gated_bytes"):
            reasons.append("BYTE_GATED_MISMATCH")
        if not rep:
            reasons.append("ROUTE_REPRODUCTION_MISSING")
        return {"accepted": not reasons, "reasons": reasons, "detail": {"expected_gated_bytes": rep.get("gated_bytes")}}
    if kind == "claim_bandwidth_scope":
        fam = claim.get("family")
        if fam == "bf16_v2":
            reasons.append("WEIGHT_ONLY_BYTES_OMIT_PARTIAL_REDUCE_AND_OUTPUT")
        if fam in ("w2_v1", "w2_v2"):
            reasons.append("NO_TRAFFIC_BYTES_FIELDS")
        if fam == "w2_v3":
            reasons.append("V3_TRAFFIC_IS_C_WEIGHTED_PASSES_WITHOUT_OUTPUT_BYTES")
        if fam == "w2_v4":
            reasons.append("V4_TRAFFIC_IS_LOGICAL_PLUS_OUTPUT_NOT_SECTOR_TRAFFIC")
        return {"accepted": not reasons, "reasons": sorted(set(reasons)), "detail": {}}
    if kind == "claim_noisy_point":
        fam = claim.get("family")
        p = find_point(result, fam, claim.get("point", {}))
        if p is None:
            return {"accepted": False, "reasons": ["POINT_NOT_FOUND"], "detail": {}}
        dm, dn = p.get("dense_ms"), p.get("dense_mean")
        gm, gn = p.get("gated_ms"), p.get("gated_mean")
        noisy = False
        if dm and dn and abs(dn - dm) / dm > 0.20:
            noisy = True
        if gm and gn and abs(gn - gm) / gm > 0.20:
            noisy = True
        if noisy:
            reasons.append("NOISE_MEAN_MEDIAN_OUTLIER")
        return {"accepted": not noisy, "reasons": reasons, "detail": {"dense_ms": dm, "dense_mean": dn, "gated_ms": gm, "gated_mean": gn}}
    return {"accepted": False, "reasons": ["UNKNOWN_CLAIM_KIND"], "detail": {}}


# ---------------------------------------------------------------------------
# Manifest pin verification and CLI
# ---------------------------------------------------------------------------

def verify_manifest(inputs_dir):
    errors = []
    warnings = []
    manifest_path = os.path.join(inputs_dir, "manifest.sha256")
    if not os.path.isfile(manifest_path):
        return [], [{"code": "MANIFEST_MISSING", "detail": manifest_path, "file": "manifest.sha256"}], {}
    with open(manifest_path, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PIN_MANIFEST:
        add_diag(errors, "INPUT_PIN_MISMATCH", f"manifest sha256={digest} expected {PIN_MANIFEST}", "manifest.sha256")
    manifest = {}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        h, p = parts
        p = p.strip()
        if p.startswith("*"):
            p = p[1:]
        if p.startswith("./"):
            p = p[2:]
        manifest[p] = h
    assigned = []
    for name in sorted(os.listdir(inputs_dir)):
        if name.endswith(".txt") and os.path.isfile(os.path.join(inputs_dir, name)):
            assigned.append(name)
    for sub in ("src", "runs"):
        root = os.path.join(inputs_dir, sub)
        for dp, _dn, fns in os.walk(root):
            for fn in fns:
                full = os.path.join(dp, fn)
                assigned.append(os.path.relpath(full, inputs_dir))
    assigned = sorted(set(assigned))
    verified = 0
    for rel in assigned:
        full = os.path.join(inputs_dir, rel)
        if rel not in manifest:
            add_diag(errors, "MANIFEST_ENTRY_MISSING", f"{rel} not listed in manifest", rel)
            continue
        if not os.path.isfile(full):
            add_diag(errors, "INPUT_FILE_MISSING", f"{rel} missing", rel)
            continue
        h = hashlib.sha256()
        with open(full, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        if h.hexdigest() != manifest[rel]:
            add_diag(errors, "INPUT_HASH_MISMATCH", f"{rel} sha256={h.hexdigest()} manifest={manifest[rel]}", rel)
        else:
            verified += 1
    skipped = [p for p in manifest if p not in assigned]
    return errors, warnings, {
        "manifest_sha256": digest,
        "pin_match": digest == PIN_MANIFEST,
        "assigned_verified": verified,
        "assigned_total": len(assigned),
        "non_assigned_manifest_entries_skipped": len(skipped),
    }


def run_audit(inputs_dir=None, verify_inputs=True, include_law=True):
    inputs_dir = inputs_dir or DEFAULT_INPUTS
    errors = []
    warnings = []
    manifest_info = {}
    if verify_inputs:
        m_err, m_warn, manifest_info = verify_manifest(inputs_dir)
        errors.extend(m_err)
        warnings.extend(m_warn)
    files = {}
    for _fam, rel in RUN_FILES.items():
        path = os.path.join(inputs_dir, rel)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                files[rel] = fh.read()
    res = audit_bundle(files)
    res["errors"] = errors + res["errors"]
    res["warnings"] = warnings + res["warnings"]
    res["manifest"] = manifest_info
    if not include_law:
        res["law"] = {"pass": True, "skipped": True}
    return res


def _print_summary(res, stream=sys.stdout):
    print("=== input pin ===", file=stream)
    m = res.get("manifest", {})
    print(f"manifest_sha256={m.get('manifest_sha256')} pin_match={m.get('pin_match')} verified={m.get('assigned_verified')}/{m.get('assigned_total')}", file=stream)
    print("=== audit ===", file=stream)
    for fam, r in res["runs"].items():
        print(f"{fam}: file={r['file']} sha={r.get('sha')} points={len(r['points'])}", file=stream)
    print(f"errors={len(res['errors'])} warnings={len(res['warnings'])}", file=stream)
    for e in res["errors"][:20]:
        print(f"ERROR {e['code']}: {e['detail']}", file=stream)
    if len(res["errors"]) > 20:
        print(f"... {len(res['errors'])-20} more errors", file=stream)
    print("=== strict-compatible fastest by family (charged) ===", file=stream)
    for fam, p in res["fastest_strict_by_family"].items():
        if fam.startswith("w2_"):
            print(f"{fam}: M={p['M']} U={p['U']} s={p['s']} raw={p['speedup_printed']:.3f}x charged={p['charged_speedup']:.3f}x build_ms={p['build_ms']}", file=stream)
        elif fam.startswith("bf16"):
            print(f"{fam}: K={p['K']} T={p['T']} s={p['s']} rho={p['rho']} charged={p['charged_speedup']:.3f}x", file=stream)
    fa = res.get("fastest_strict_any_family")
    if fa:
        print(f"fastest_strict_any_family (no cross-family rank): {fa['family']} charged={fa['charged_speedup']:.3f}x", file=stream)
    print("=== law ===", file=stream)
    law = res["law"]
    print(f"law_pass={law.get('pass')} decode_mismatches={law.get('decode_4096_mismatches')} bf16_v1_vs_v2_same_law={law.get('bf16_v1_vs_v2_law_example', {}).get('same_law')}", file=stream)
    print("=== warnings (unique) ===", file=stream)
    wc = Counter(w["code"] for w in res["warnings"])
    for code, cnt in sorted(wc.items()):
        sample = next(w["detail"] for w in res["warnings"] if w["code"] == code)
        print(f"WARN {code} x{cnt}: {sample}", file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit archived W2 dense-vs-sparse summaries")
    ap.add_argument("--inputs", default=DEFAULT_INPUTS)
    ap.add_argument("--json", action="store_true", help="print full JSON result")
    ap.add_argument("--no-hash-check", action="store_true")
    ap.add_argument("--summary", action="store_true", help="print concise summary instead of JSON")
    args = ap.parse_args(argv)
    res = run_audit(args.inputs, verify_inputs=not args.no_hash_check)
    if args.json or not args.summary:
        if args.json:
            print(json.dumps(res, indent=2, sort_keys=False))
        else:
            _print_summary(res)
    else:
        _print_summary(res)
    return 0 if not res["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
