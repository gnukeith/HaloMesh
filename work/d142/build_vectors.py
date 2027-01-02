"""Build static vectors.json for the D1 native MLP oracle.

Expected values for the hardcoded adversarial cases are asserted against
hand-derived bits before serialization. Complex end-to-end traces are stored
as canonical bit patterns produced by native_oracle.py and backed by the
primitive/libm cross-checks in run_vectors.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import native_oracle as o


def h32(u: int) -> str:
    return f"0x{u & 0xFFFFFFFF:08x}"


def h16(u: int) -> str:
    return f"0x{u & 0xFFFF:04x}"


def bf_hex_list(ws):
    return [h16(w) for w in ws]


def f32_hex_list(xs):
    return [h32(x) for x in xs]


def pack_row(K: int, entries: list[tuple[int, int]], scales: list[int]) -> tuple[str, str]:
    """entries: (k, nibble code 0..15). Unspecified nibbles are 0."""
    if K % 32:
        raise ValueError("K must be multiple of 32")
    nib = bytearray(K // 2)
    for k, code in entries:
        nib[k >> 1] |= (code & 0xF) << (4 * (k & 1))
    if len(scales) != K // 32:
        raise ValueError("scale count")
    return nib.hex(), bytes(scales).hex()


V = []


def add(vec):
    V.append(vec)


# ---------------------------------------------------------------------------
# fma / signed-zero primitives
# ---------------------------------------------------------------------------
fma_cases = [
    ("fma_pos_zero_neg_zero", 0x3F800000, 0x00000000, 0x80000000, 0x00000000),
    ("fma_neg_zero_neg_zero", 0x3F800000, 0x80000000, 0x80000000, 0x80000000),
    ("fma_tiny_negative_underflow", 0x80200000, 0x1E800000, 0x00000000, 0x80000000),
    ("fma_exact_cancel_positive_zero", 0x3F800000, 0x3F800000, 0xBF800000, 0x00000000),
    ("fma_inf_times_zero_nan", 0x7F800000, 0x00000000, 0x00000000, 0x7FC00000),
    ("fma_pos_inf_neg_inf_nan", 0x3F800000, 0x7F800000, 0xFF800000, 0x7FC00000),
    ("fma_nan_canonical", 0x3F800000, 0x7FC01234, 0x00000000, 0x7FC00000),
    ("fma_tie_even_down", 0x33800000, 0x3F800000, 0x3F800000, 0x3F800000),
    ("fma_tie_round_up", 0x33C00000, 0x3F800000, 0x3F800000, 0x3F800001),
]
for name, a, b, c, exp in fma_cases:
    got = o.fma32_bits(a, b, c)
    assert got == exp, (name, hex(got), hex(exp))
    add({
        "id": name, "category": "fma_primitive", "profile": "ieee_f32",
        "inputs": {"a": h32(a), "b": h32(b), "c": h32(c)},
        "expect": {"result_f32": h32(exp)},
    })

# ---------------------------------------------------------------------------
# activation vectors (dense/shared vs routed rounding points)
# ---------------------------------------------------------------------------
act_cases = [
    ("act_y_1_0", 0x3F80, 0x3F7F, 0x3F80, 0x3F7F55B6, 0x3F80, 0x3F80),
    ("act_y_2_0", 0x4000, 0x407D, 0x407E, 0x407D5B53, 0x4080, 0x4080),
    ("act_y_0_155", 0x3E1F, 0x3CC5, 0x3CC6, 0x3CC57ED4, None, None),
]
for name, y, dense, routed, f32v, plain, _ in act_cases:
    assert o.dense_activation(y) == dense, (name, "dense")
    assert o.routed_activation(y) == routed, (name, "routed")
    assert o.dense_activation_f32_research_variant(y) == f32v, (name, "f32")
    if plain is not None:
        assert o.dense_activation_plain_relu2_variant(y) == plain, (name, "plain")
    add({
        "id": name, "category": "activation", "profile": "dense_vs_routed",
        "inputs": {"y_bf16": h16(y)},
        "expect": {
            "clamped_f32": h32(o.clamped_fp32(y)),
            "dense_bf16": h16(dense),
            "routed_bf16": h16(routed),
            "research_f32": h32(f32v),
            "dense_plain_relu2_bf16": h16(o.dense_activation_plain_relu2_variant(y)),
        },
        "rivals": {
            "routed_pre_round_equals_dense": dense == routed,
            "dense_plain_relu2_differs": o.dense_activation_plain_relu2_variant(y) != dense,
        },
    })

special_acts = [
    ("act_y_pos_zero", 0x0000, 0x0000, 0x0000, 0x00000000),
    ("act_y_neg_zero", 0x8000, 0x0000, 0x0000, 0x00000000),
    ("act_y_pos_inf", 0x7F80, 0x4380, 0x4380, 0x43800000),
    ("act_y_neg_inf", 0xFF80, 0x0000, 0x0000, 0x00000000),
    ("act_y_qnan", 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC00000),
    ("act_y_snan", 0x7F81, 0x7FC0, 0x7FC0, 0x7FC00000),
    ("act_y_max_finite", 0x7F7F, 0x4380, 0x4380, 0x43800000),
    ("act_y_min_normal", 0x0080, 0x0000, 0x0000, 0x00000000),
    ("act_y_min_subnormal", 0x0001, 0x0000, 0x0000, 0x00000000),
    ("act_y_neg_smallest_normal", 0x8080, 0x0000, 0x0000, 0x00000000),
]
for name, y, dense, routed, f32v in special_acts:
    assert o.dense_activation(y) == dense, (name, "dense", hex(o.dense_activation(y)))
    assert o.routed_activation(y) == routed, (name, "routed")
    assert o.dense_activation_f32_research_variant(y) == f32v, (name, "f32")
    entry = {
        "id": name, "category": "activation", "profile": "dense_vs_routed",
        "inputs": {"y_bf16": h16(y)},
        "expect": {
            "clamped_f32": h32(o.clamped_fp32(y)),
            "dense_bf16": h16(dense),
            "routed_bf16": h16(routed),
            "research_f32": h32(f32v),
        },
    }
    if o.is_nan_bits(o.clamped_fp32(y)):
        assert o.routed_activation_naive_fmax_variant(y) != routed
        entry["expect"]["routed_naive_fmax_bf16"] = h16(o.routed_activation_naive_fmax_variant(y))
        entry["rivals"] = {"naive_fmax_differs": True}
    add(entry)

# clamp saturation probes
for name, y in (("act_y_128", 0x4300), ("act_y_144", 0x4310), ("act_y_256", 0x4380)):
    add({
        "id": name, "category": "activation", "profile": "dense_vs_routed",
        "inputs": {"y_bf16": h16(y)},
        "expect": {
            "clamped_f32": h32(o.clamped_fp32(y)),
            "dense_bf16": h16(o.dense_activation(y)),
            "routed_bf16": h16(o.routed_activation(y)),
            "research_f32": h32(o.dense_activation_f32_research_variant(y)),
        },
    })

# ---------------------------------------------------------------------------
# MXFP4 dequant vectors
# ---------------------------------------------------------------------------
dequant_cases = [
    ("deq_code0_sc127_pos_zero", 0, 127, 0x0000, 0x0000),
    ("deq_code8_sc127_native_neg_zero", 8, 127, 0x8000, 0x0000),
    ("deq_code8_sc0_native_neg_zero", 8, 0, 0x8000, 0x0000),
    ("deq_code1_sc127_half", 1, 127, 0x3F00, 0x3F00),
    ("deq_code2_sc127_one", 2, 127, 0x3F80, 0x3F80),
    ("deq_code7_sc127_six", 7, 127, 0x40C0, 0x40C0),
    ("deq_code15_sc127_neg_six", 15, 127, 0xC0C0, 0xC0C0),
    ("deq_code1_sc0_subnormal", 1, 0, 0x0020, 0x0020),
    ("deq_code7_sc0_small_normal", 7, 0, 0x0140, 0x0140),
    ("deq_code2_sc253_pow126", 2, 253, 0x7E80, 0x7E80),
    ("deq_code6_sc253_overflow", 6, 253, 0x7F80, 0x7F80),
    ("deq_code2_sc254_pow127", 2, 254, 0x7F00, 0x7F00),
    ("deq_code6_sc254_overflow", 6, 254, 0x7F80, 0x7F80),
    ("deq_code2_sc255_native_inf_vs_qnan", 2, 255, 0x7F80, 0x7FC0),
    ("deq_code7_sc255_native_inf_vs_qnan", 7, 255, 0x7F80, 0x7FC0),
    ("deq_code15_sc255_native_neg_inf_vs_qnan", 15, 255, 0xFF80, 0x7FC0),
    ("deq_code9_sc255_native_neg_inf_vs_qnan", 9, 255, 0xFF80, 0x7FC0),
    ("deq_code0_sc255_zero_times_inf_nan", 0, 255, 0x7FC0, 0x7FC0),
    ("deq_code8_sc255_negzero_times_inf_nan", 8, 255, 0x7FC0, 0x7FC0),
]
for name, code, sc, n_exp, g_exp in dequant_cases:
    n = o.dequant_mxfp4_weight_bf16_native(code, sc)
    g = o.dequant_mxfp4_weight_bf16_ggml_canonical(code, sc)
    assert (n, g) == (n_exp, g_exp), (
        name, hex(n), hex(g), hex(n_exp), hex(g_exp)
    )
    add({
        "id": name, "category": "dequant", "profile": "mxfp4_e2m1_e8m0",
        "inputs": {"code": code, "scale": sc},
        "expect": {
            "native_bf16": h16(n),
            "ggml_canonical_bf16": h16(g),
        },
    })

# Low-nibble-first packed row check
nib_hex, sc_hex = pack_row(32, [(0, 1), (1, 2)], [127])
row_w = o.dequant_mxfp4_weights_bf16(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), 32)
assert row_w[0] == 0x3F00 and row_w[1] == 0x3F80, (hex(row_w[0]), hex(row_w[1]))
add({
    "id": "deq_row_low_nibble_first", "category": "dequant_row_order",
    "profile": "mxfp4_packed_row",
    "inputs": {"K": 32, "nibbles_hex": nib_hex, "scales_hex": sc_hex},
    "expect": {"first_two_bf16": [h16(row_w[0]), h16(row_w[1])]},
    "rivals": {"swapped_high_first": [h16(row_w[1]), h16(row_w[0])]},
})

# ---------------------------------------------------------------------------
# W2 rows: signed zero, skip naive, nonfinite, scale-sensitive
# ---------------------------------------------------------------------------
# Block0 scale0 k0 code9 = -2^-128; block1 scale127 k1 code2 = +1.0
nib_hex, sc_hex = pack_row(64, [(0, 9), (32 + 1, 2)], [0, 127])
x_clearing = [o.f32_to_bits(2.0 ** -66)] + [0] * 63
# k1 is x[33] = +0.0
w_row = o.dequant_mxfp4_weights_bf16(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), 64)
dense_bf = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_clearing, 64)
dense_acc = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_clearing, 64, out_bf16=False)
assert dense_bf == 0x0000 and dense_acc == 0, (hex(dense_bf), hex(dense_acc))
# naive skip: skip any k with x == +/-0.0
acc_skip = 0
for k, (w, xb) in enumerate(zip(w_row, x_clearing)):
    if (xb & 0x7FFFFFFF) == 0:
        continue
    acc_skip = o.fma32_bits(o.bf16_bits_to_f32_bits(w), xb, acc_skip)
naive_bf = o.bf16_bits_from_f32_bits(acc_skip)
assert naive_bf == 0x8000, hex(naive_bf)
add({
    "id": "w2_signed_zero_clearing_skip", "category": "w2_row",
    "profile": "mxfp4_row",
    "inputs": {"K": 64, "nibbles_hex": nib_hex, "scales_hex": sc_hex,
               "x_f32": f32_hex_list(x_clearing)},
    "expect": {
        "dense_bf16": h16(dense_bf),
        "dense_acc_f32": h32(dense_acc),
        "naive_skip_zero_bf16": h16(naive_bf),
        "naive_skip_acc_f32": h32(acc_skip),
    },
    "rivals": {"naive_skip_differs": naive_bf != dense_bf},
})

# Negative-zero activation input + negative weight clears -0 accumulator; naive
# skip (treat -0.0 == 0.0 inactive) preserves -0.
x_negzero = [o.f32_to_bits(2.0 ** -66), 0x80000000] + [0] * 62
# put weight -1.0 at k=1 in block1 (k=32+1? Wait k=1 is same block0 scale 0!)
# Use K=96: block0 k0 tiny weight, block1 k32 -1.0, block2 unused scale127.
nib_hex, sc_hex = pack_row(96, [(0, 9), (32, 10)], [0, 127, 127])
x_nz = [o.f32_to_bits(2.0 ** -66)] + [0] * 31 + [0x80000000] + [0] * 63
dense_bf = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_nz, 96)
dense_acc = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_nz, 96, out_bf16=False)
assert (dense_bf, dense_acc) == (0x0000, 0), (hex(dense_bf), hex(dense_acc))
acc_skip = 0
for k, xb in enumerate(x_nz):
    if (xb & 0x7FFFFFFF) == 0:
        continue
    w = o.dequant_mxfp4_weights_bf16(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), 96)[k]
    acc_skip = o.fma32_bits(o.bf16_bits_to_f32_bits(w), xb, acc_skip)
assert acc_skip == 0x80000000
add({
    "id": "w2_negative_zero_input_clearing", "category": "w2_row",
    "profile": "mxfp4_row",
    "inputs": {"K": 96, "nibbles_hex": nib_hex, "scales_hex": sc_hex,
               "x_f32": f32_hex_list(x_nz)},
    "expect": {
        "dense_bf16": h16(dense_bf),
        "dense_acc_f32": h32(dense_acc),
        "naive_skip_zero_bf16": h16(o.bf16_bits_from_f32_bits(acc_skip)),
        "naive_skip_acc_f32": h32(acc_skip),
    },
    "rivals": {"naive_skip_differs": True},
})

# Nonfinite weight (scale 254 code 6 -> +inf) with zero input: dense FMA -> NaN.
nib_hex, sc_hex = pack_row(32, [(0, 6)], [254])
x_zero = [0] * 32
dense_bf = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_zero, 32)
assert dense_bf == 0x7FC0
naive_bf = 0x0000  # all x == 0 skipped, acc +0
add({
    "id": "w2_nonfinite_weight_zero_input", "category": "w2_row",
    "profile": "mxfp4_row",
    "inputs": {"K": 32, "nibbles_hex": nib_hex, "scales_hex": sc_hex,
               "x_f32": f32_hex_list(x_zero)},
    "expect": {
        "dense_bf16": h16(dense_bf),
        "dense_acc_f32": h32(0x7FC00000),
        "naive_skip_zero_bf16": h16(naive_bf),
        "naive_skip_acc_f32": h32(0),
    },
    "rivals": {"naive_skip_differs": True},
})

# Signed-zero weight nibble 8 (-0) vs GGML canonical +0 after -0 accumulator.
# Every other nibble is code 8 so the native dense zero products are -0 and
# preserve the -0 accumulator; the GGML canonical rival turns k=1 into +0.
nib_hex, sc_hex = pack_row(
    64, [(0, 9)] + [(k, 8) for k in range(1, 64)], [0, 127]
)
x_szw = [o.f32_to_bits(2.0 ** -66), o.f32_to_bits(1.0)] + [0] * 62
dense_bf = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_szw, 64)
ggml_bf = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_szw, 64,
                              weights_fn=o.dequant_mxfp4_weight_bf16_ggml_canonical)
assert (dense_bf, ggml_bf) == (0x8000, 0x0000), (hex(dense_bf), hex(ggml_bf))
add({
    "id": "w2_signed_zero_weight_native_vs_ggml", "category": "w2_row",
    "profile": "mxfp4_row",
    "inputs": {"K": 64, "nibbles_hex": nib_hex, "scales_hex": sc_hex,
               "x_f32": f32_hex_list(x_szw)},
    "expect": {
        "dense_bf16": h16(dense_bf),
        "ggml_canonical_dense_bf16": h16(ggml_bf),
        "dense_acc_f32": h32(0x80000000),
    },
    "rivals": {"ggml_canonical_differs": ggml_bf != dense_bf},
})

# NaN activation input with finite weight; positive-only skip treats NaN inactive.
nib_hex, sc_hex = pack_row(32, [(0, 2)], [127])
x_nan = [0x7FC00000] + [0] * 31
dense_bf = o.dot_mxfp4_row_seq(bytes.fromhex(nib_hex), bytes.fromhex(sc_hex), x_nan, 32)
assert dense_bf == 0x7FC0
add({
    "id": "w2_nan_input_finite_weight", "category": "w2_row",
    "profile": "mxfp4_row",
    "inputs": {"K": 32, "nibbles_hex": nib_hex, "scales_hex": sc_hex,
               "x_f32": f32_hex_list(x_nan)},
    "expect": {
        "dense_bf16": h16(dense_bf),
        "dense_acc_f32": h32(0x7FC00000),
    },
    "rivals": {"positive_only_skip_bf16": h16(0x0000)},
})

# ---------------------------------------------------------------------------
# residual vectors (fused Triton vs Python fallback)
# ---------------------------------------------------------------------------
wl01 = o.f32_to_bits(0.1)
rl05 = o.f32_to_bits(0.5)
res_cases = [
    ("residual_fused_vs_python_update_pos", [0x3F80], 0x3F80, None, [wl01], [rl05], 0.1, 0x4001, 0x4000),
    ("residual_fused_vs_python_update_neg", [0x3F80], 0xBF80, None, [wl01], [rl05], 0.1, 0xBDB4, 0xBDB0),
]
for name, streams, upd, extra, wlb, rlb, mf, fused, py in res_cases:
    f = o.wide_write_fused(streams, upd, extra, wlb, rlb, mf)
    p = o.wide_write_python_fallback(streams, upd, extra, wlb, rlb, mf)
    assert f == [fused] and p == [py], (name, f, p)
    add({
        "id": name, "category": "residual", "profile": "wide_write_bf16",
        "inputs": {
            "streams_bf16": bf_hex_list(streams),
            "update_bf16": h16(upd),
            "extra_update_bf16": None if extra is None else h16(extra),
            "write_logit_f32": f32_hex_list(wlb),
            "retention_logit_f32": f32_hex_list(rlb),
            "max_forget": mf,
        },
        "expect": {
            "fused_bf16": bf_hex_list(f),
            "python_fallback_bf16": bf_hex_list(p),
        },
        "rivals": {"fused_vs_fallback_differs": f != p},
    })

# 3-stream residual with shared+routed extra update
streams3 = [0x3F80, 0x4000, 0xBF80]
wlb3 = [o.f32_to_bits(0.1), o.f32_to_bits(0.1), o.f32_to_bits(0.1)]
rlb3 = [o.f32_to_bits(0.5), o.f32_to_bits(0.5), o.f32_to_bits(0.5)]
f3 = o.wide_write_fused(streams3, 0x4000, 0x3F00, wlb3, rlb3, 0.1)
p3 = o.wide_write_python_fallback(streams3, 0x4000, 0x3F00, wlb3, rlb3, 0.1)
assert f3 != p3, (f3, p3)
add({
    "id": "residual_3stream_extra_update", "category": "residual",
    "profile": "wide_write_bf16",
    "inputs": {
        "streams_bf16": bf_hex_list(streams3),
        "update_bf16": h16(0x4000),
        "extra_update_bf16": h16(0x3F00),
        "write_logit_f32": f32_hex_list(wlb3),
        "retention_logit_f32": f32_hex_list(rlb3),
        "max_forget": 0.1,
    },
    "expect": {
        "fused_bf16": bf_hex_list(f3),
        "python_fallback_bf16": bf_hex_list(p3),
    },
    "rivals": {"fused_vs_fallback_differs": True},
})

# Signed zero stream/update vector
fz = o.wide_write_fused([0x8000], 0x8000, None, [o.f32_to_bits(0.0)], [o.f32_to_bits(0.0)], 0.1)
pz = o.wide_write_python_fallback([0x8000], 0x8000, None, [o.f32_to_bits(0.0)], [o.f32_to_bits(0.0)], 0.1)
assert fz == [0x8000] and pz == [0x8000], (fz, pz)
add({
    "id": "residual_neg_zero_stream_update", "category": "residual",
    "profile": "wide_write_bf16",
    "inputs": {
        "streams_bf16": [h16(0x8000)],
        "update_bf16": h16(0x8000),
        "extra_update_bf16": None,
        "write_logit_f32": [h32(0)],
        "retention_logit_f32": [h32(0)],
        "max_forget": 0.1,
    },
    "expect": {"fused_bf16": bf_hex_list(fz), "python_fallback_bf16": bf_hex_list(pz)},
})

# Nonfinite residual flow: +inf/-inf/NaN streams with finite write/update.
streams_nf = [0x7F80, 0xFF80, 0x7FC0]
wf = o.wide_write_fused(streams_nf, 0x3F80, None, [0, 0, 0], [0, 0, 0], 0.1)
wp = o.wide_write_python_fallback(streams_nf, 0x3F80, None, [0, 0, 0], [0, 0, 0], 0.1)
assert wf == [0x7F80, 0xFF80, 0x7FC0] and wp == wf, (wf, wp)
add({
    "id": "residual_nonfinite_streams", "category": "residual",
    "profile": "wide_write_bf16",
    "inputs": {
        "streams_bf16": bf_hex_list(streams_nf),
        "update_bf16": h16(0x3F80),
        "extra_update_bf16": None,
        "write_logit_f32": f32_hex_list([0, 0, 0]),
        "retention_logit_f32": f32_hex_list([0, 0, 0]),
        "max_forget": 0.1,
    },
    "expect": {"fused_bf16": bf_hex_list(wf), "python_fallback_bf16": bf_hex_list(wp)},
})

# ---------------------------------------------------------------------------
# dense / shared BF16 end-to-end
# ---------------------------------------------------------------------------
def make_dense_vec(vid, profile, x_vals, w1_rows_vals, w2_rows_vals, streams, wls, rls):
    x = [o.f32_to_bits(v) for v in x_vals]
    w1 = [[o.float_to_bf16_bits(v) for v in row] for row in w1_rows_vals]
    w2 = [[o.float_to_bf16_bits(v) for v in row] for row in w2_rows_vals]
    wlb = [o.f32_to_bits(v) for v in wls]
    rlb = [o.f32_to_bits(v) for v in rls]
    out = o.dense_mlp_step(x, w1, w2, streams, wlb, rlb, 0.1, "fused", "dense")
    pyout = o.dense_mlp_step(x, w1, w2, streams, wlb, rlb, 0.1, "python", "dense")
    # routed activation on same values for rival comparison
    routed_act = [o.routed_activation(w) for w in out["w1_bf16_bits"]]
    routed_w2 = [o.dot_bf16_seq(row, [o.bf16_bits_to_f32_bits(v) for v in routed_act]) for row in w2]
    add({
        "id": vid, "category": "dense_step" if profile == "dense_bf16" else "shared_step",
        "profile": profile,
        "inputs": {
            "x_f32": f32_hex_list(x),
            "w1_rows_bf16": [bf_hex_list(r) for r in w1],
            "w2_rows_bf16": [bf_hex_list(r) for r in w2],
            "streams_bf16": bf_hex_list(streams),
            "write_logit_f32": f32_hex_list(wlb),
            "retention_logit_f32": f32_hex_list(rlb),
            "max_forget": 0.1,
        },
        "expect": {
            "w1_bf16": bf_hex_list(out["w1_bf16_bits"]),
            "activation_bf16": bf_hex_list(out["activation_bf16_bits"]),
            "w2_bf16": bf_hex_list(out["w2_bf16_bits"]),
            "residual_fused_bf16": bf_hex_list(out["residual_streams_bf16_bits"]),
            "residual_python_bf16": bf_hex_list(pyout["residual_streams_bf16_bits"]),
            "routed_activation_rival_bf16": bf_hex_list(routed_act),
            "routed_w2_rival_bf16": bf_hex_list(routed_w2),
        },
        "rivals": {
            "routed_activation_differs": routed_act != out["activation_bf16_bits"],
            "residual_paths_differ": out["residual_streams_bf16_bits"] != pyout["residual_streams_bf16_bits"],
        },
    })

make_dense_vec(
    "dense_bf16_step", "dense_bf16",
    [2.0, 0.0, 0.0, 0.0],
    [[1.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]],
    [[1.0, 0.5, 1.0]],
    [0x3F80, 0x4000, 0xBF80],
    [0.1, 0.2, -0.3],
    [0.5, 1.0, -0.5],
)
make_dense_vec(
    "shared_bf16_step", "shared_bf16",
    [1.0, 0.0, 0.0, 0.0],
    [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]],
    [[1.0, 0.5, 0.0]],
    [0x3F80, 0x3F00, 0xBF80],
    [0.1, 0.2, -0.3],
    [0.5, 1.0, -0.5],
)

# ---------------------------------------------------------------------------
# routed MXFP4 end-to-end
# ---------------------------------------------------------------------------
K = 32
x_r = [0x3F800000, 0x3F000000] + [0] * (K - 2)  # 1.0, 0.5, zeros
w1_nib = []
w1_sc = []
for r in range(16):
    nib, sc = pack_row(K, [(0, r)], [127])
    w1_nib.append(nib); w1_sc.append(sc)
for r in range(16):
    nib, sc = pack_row(K, [(1, r)], [127])
    w1_nib.append(nib); w1_sc.append(sc)
# W2 row0: weight 1.0 at k=2 (activation 1.0 exact);
# W2 row1: 1.5 at k=1 (activation 0.25 exact) and 0.5 at k=3
# (activation ~2.234, not E4M3-exact under the candidate group scale).
w2_nib = []; w2_sc = []
nib0, sc0 = pack_row(32, [(2, 2)], [127])
nib1, sc1 = pack_row(32, [(1, 3), (3, 1)], [127])
w2_nib = [nib0, nib1]; w2_sc = [sc0, sc1]
rout = o.routed_expert_step(
    x_r, [bytes.fromhex(s) for s in w1_nib], [bytes.fromhex(s) for s in w1_sc],
    [bytes.fromhex(s) for s in w2_nib], [bytes.fromhex(s) for s in w2_sc],
    K1=K, K2=32, activation_quant="none", weight_mode="native_bf16_dequant",
)
rout_cand = o.routed_expert_step(
    x_r, [bytes.fromhex(s) for s in w1_nib], [bytes.fromhex(s) for s in w1_sc],
    [bytes.fromhex(s) for s in w2_nib], [bytes.fromhex(s) for s in w2_sc],
    K1=K, K2=32, activation_quant="mxfp8_candidate", weight_mode="native_bf16_dequant",
)
qbits, sbits = o.mxfp8_quant_candidate([o.bf16_bits_to_f32_bits(v) for v in rout["activation_bf16_bits"]])
assert rout["w1_bf16_bits"][2] == 0x3F80, hex(rout["w1_bf16_bits"][2])
assert rout["activation_bf16_bits"][2] == 0x3F80, hex(rout["activation_bf16_bits"][2])
add({
    "id": "routed_mxfp4_step", "category": "routed_step", "profile": "routed_mxfp4",
    "inputs": {
        "K1": K, "K2": 32,
        "x_f32": f32_hex_list(x_r),
        "w1_nibbles_hex": w1_nib, "w1_scales_hex": w1_sc,
        "w2_nibbles_hex": w2_nib, "w2_scales_hex": w2_sc,
    },
    "expect": {
        "w1_bf16": bf_hex_list(rout["w1_bf16_bits"]),
        "activation_bf16": bf_hex_list(rout["activation_bf16_bits"]),
        "w2_bf16": bf_hex_list(rout["w2_bf16_bits"]),
        "candidate_qbits": qbits,
        "candidate_sbits": sbits,
        "candidate_w2_bf16": bf_hex_list(rout_cand["w2_bf16_bits"]),
    },
    "rivals": {
        "candidate_differs_w2": rout_cand["w2_bf16_bits"] != rout["w2_bf16_bits"],
    },
})

# Routed W1 special scales: scale 0 subnormal weight, scale 254 finite power,
# scale 255 inf with zero input -> NaN propagation through activation, and a
# full block of code2 at scale 255: native dequant -> +inf weights -> +inf W1;
# GGML canonical -> qNaN weights -> NaN W1. Active vector is all ones so the
# scale-255 rows have no zero*inf NaN from inactive lanes.
w1s_nib = []
w1s_sc = []
for code, sc in ((1, 0), (2, 253), (2, 254), (7, 0), (2, 255), (7, 255), (8, 127), (9, 127)):
    nib, s = pack_row(K, [(0, code)], [sc])
    w1s_nib.append(nib); w1s_sc.append(s)
nib_all, sc_all = pack_row(K, [(k, 2) for k in range(K)], [255])
w1s_nib.append(nib_all); w1s_sc.append(sc_all)
x_special = [o.f32_to_bits(1.0)] * K
w1s_out = [o.dot_mxfp4_row_seq(bytes.fromhex(nib), bytes.fromhex(sc), x_special, K)
           for nib, sc in zip(w1s_nib, w1s_sc)]
w1s_ggml = [o.dot_mxfp4_row_seq(bytes.fromhex(nib), bytes.fromhex(sc), x_special, K,
                                weights_fn=o.dequant_mxfp4_weight_bf16_ggml_canonical)
            for nib, sc in zip(w1s_nib, w1s_sc)]
assert w1s_out[-1] == 0x7F80 and w1s_ggml[-1] == 0x7FC0, (hex(w1s_out[-1]), hex(w1s_ggml[-1]))
act_s = [o.routed_activation(v) for v in w1s_out]
act_g = [o.routed_activation(v) for v in w1s_ggml]
assert act_s[-1] == 0x4380 and act_g[-1] == 0x7FC0, (hex(act_s[-1]), hex(act_g[-1]))
add({
    "id": "routed_w1_special_scales", "category": "routed_w1_scales",
    "profile": "routed_mxfp4",
    "inputs": {
        "K": K, "x_f32": f32_hex_list(x_special),
        "w1_nibbles_hex": w1s_nib, "w1_scales_hex": w1s_sc,
    },
    "expect": {
        "w1_native_bf16": bf_hex_list(w1s_out),
        "w1_ggml_canonical_bf16": bf_hex_list(w1s_ggml),
        "activation_native_bf16": bf_hex_list(act_s),
        "activation_ggml_bf16": bf_hex_list(act_g),
    },
    "rivals": {"w1_special_dequant_differs": w1s_out != w1s_ggml},
})

# ---------------------------------------------------------------------------
# accumulation order / backend gap
# ---------------------------------------------------------------------------
w_acc = [0x3F80, 0x3F80, 0xBF80]  # 1, 1, -1
x_acc_seq = [o.f32_to_bits(2.0 ** 24), o.f32_to_bits(1.0), o.f32_to_bits(2.0 ** 24)]
r_seq = o.dot_bf16_seq(w_acc, x_acc_seq)
r_f32 = o.dot_bf16_dense_f32(w_acc, x_acc_seq)
r_paired = o.dot_bf16_seq([w_acc[0], w_acc[2], w_acc[1]], [x_acc_seq[0], x_acc_seq[2], x_acc_seq[1]])
assert r_seq == 0x0000 and r_paired == 0x3F80, (hex(r_seq), hex(r_paired))
add({
    "id": "accum_order_cancel_order", "category": "accumulation",
    "profile": "bf16_dot_oracle_contract",
    "inputs": {
        "w_bf16": bf_hex_list(w_acc),
        "x_f32": f32_hex_list(x_acc_seq),
        "w_bf16_reordered": bf_hex_list([w_acc[0], w_acc[2], w_acc[1]]),
        "x_f32_reordered": f32_hex_list([x_acc_seq[0], x_acc_seq[2], x_acc_seq[1]]),
    },
    "expect": {
        "seq_fma_f32": h32(r_f32),
        "seq_fma_bf16": h16(r_seq),
        "reordered_bf16": h16(r_paired),
    },
    "rivals": {"order_changes_bf16_output": r_seq != r_paired},
})

w_acc2 = [0x3F80, 0x3F80, 0x3F80]
x_acc2 = [o.f32_to_bits(1.0), o.f32_to_bits(2.0 ** -8), o.f32_to_bits(2.0 ** -8)]
r_seq2 = o.dot_bf16_seq(w_acc2, x_acc2)
r_bf2 = o.dot_bf16_bf16_accum_variant(w_acc2, x_acc2)
assert r_seq2 == 0x3F81 and r_bf2 == 0x3F80, (hex(r_seq2), hex(r_bf2))
add({
    "id": "accum_fp32_vs_bf16_accum", "category": "accumulation",
    "profile": "bf16_dot_oracle_contract",
    "inputs": {"w_bf16": bf_hex_list(w_acc2), "x_f32": f32_hex_list(x_acc2)},
    "expect": {"fp32_accum_bf16": h16(r_seq2), "bf16_accum_variant_bf16": h16(r_bf2)},
    "rivals": {"fp32_vs_bf16_accum_differs": r_seq2 != r_bf2},
})

# ---------------------------------------------------------------------------
# MXFP8 dynamic activation quant candidate (UNRESOLVED)
# ---------------------------------------------------------------------------
vals = [0.0] * 32
vals[0] = 448.0
vals[1] = 432.0
vals[2] = 424.0
vals[3] = 1.0625
vals[4] = 1.09375
vals[5] = 0.5
vals[6] = 2.0 ** -9
vals[7] = 2.0 ** -10
vals[8] = 1.0
val_bits = [o.f32_to_bits(v) for v in vals]
qbits, sbits = o.mxfp8_quant_candidate(val_bits)
assert sbits == [127], sbits
assert qbits[0] == 0x7E and qbits[1] == 0x7E and qbits[2] == 0x7D, (hex(qbits[0]), hex(qbits[1]), hex(qbits[2]))
assert qbits[3] == 0x38 and qbits[4] == 0x39, (hex(qbits[3]), hex(qbits[4]))
assert qbits[6] == 0x01 and qbits[7] == 0x00 and qbits[8] == 0x38, (hex(qbits[6]), hex(qbits[8]))
add({
    "id": "mxfp8_activation_candidate", "category": "mxfp8_candidate",
    "profile": "dynamically_quantized_activation_candidate",
    "inputs": {"vals_f32": f32_hex_list(val_bits)},
    "expect": {
        "q_e4m3_bits": qbits,
        "s_e8m0_bits": sbits,
        "dequant_f32": f32_hex_list(o.dequant_mxfp8_candidate(qbits, sbits)),
    },
    "note": "candidate modeled after _rms_norm_store; native routed activation quant kernel not in packet",
})

# Candidate scale round-up (max/448 has nonzero mantissa) and zero group.
vals_ru = [0.0] * 32
vals_ru[0] = 1.0
vals_ru[1] = 0.5
vals_ru[2] = 0.25
val_ru_bits = [o.f32_to_bits(v) for v in vals_ru]
q_ru, s_ru = o.mxfp8_quant_candidate(val_ru_bits)
assert s_ru == [119], s_ru
add({
    "id": "mxfp8_activation_candidate_scale_roundup", "category": "mxfp8_candidate",
    "profile": "dynamically_quantized_activation_candidate",
    "inputs": {"vals_f32": f32_hex_list(val_ru_bits)},
    "expect": {
        "q_e4m3_bits": q_ru,
        "s_e8m0_bits": s_ru,
        "dequant_f32": f32_hex_list(o.dequant_mxfp8_candidate(q_ru, s_ru)),
    },
    "note": "candidate; tests E8M0 round-up branch in _rms_norm_store-style quant",
})

vals_zero = [0] * 32
q_z, s_z = o.mxfp8_quant_candidate(vals_zero)
assert s_z == [0] and all(q == 0 for q in q_z), (s_z, q_z[:4])
add({
    "id": "mxfp8_activation_candidate_zero_group", "category": "mxfp8_candidate",
    "profile": "dynamically_quantized_activation_candidate",
    "inputs": {"vals_f32": f32_hex_list(vals_zero)},
    "expect": {
        "q_e4m3_bits": q_z,
        "s_e8m0_bits": s_z,
        "dequant_f32": f32_hex_list(o.dequant_mxfp8_candidate(q_z, s_z)),
    },
    "note": "candidate; zero group yields E8M0 scale 0 and q=0",
})

# ---------------------------------------------------------------------------
# routed end-to-end residual combine (3-stream wide write) for shared+routed
# ---------------------------------------------------------------------------
streams_r = [0x3F80, 0x4000, 0xBF80]
wlb_r = [o.f32_to_bits(0.1), o.f32_to_bits(0.2), o.f32_to_bits(-0.3)]
rlb_r = [o.f32_to_bits(0.5), o.f32_to_bits(1.0), o.f32_to_bits(-0.5)]
rf = o.wide_write_fused(streams_r, rout["w2_bf16_bits"][0], rout["w2_bf16_bits"][1], wlb_r, rlb_r, 0.1)
rp = o.wide_write_python_fallback(streams_r, rout["w2_bf16_bits"][0], rout["w2_bf16_bits"][1], wlb_r, rlb_r, 0.1)
add({
    "id": "routed_residual_combine", "category": "routed_residual",
    "profile": "routed_mxfp4_wide_write_bf16",
    "inputs": {
        "streams_bf16": bf_hex_list(streams_r),
        "update_bf16": h16(rout["w2_bf16_bits"][0]),
        "extra_update_bf16": h16(rout["w2_bf16_bits"][1]),
        "write_logit_f32": f32_hex_list(wlb_r),
        "retention_logit_f32": f32_hex_list(rlb_r),
        "max_forget": 0.1,
    },
    "expect": {
        "fused_bf16": bf_hex_list(rf),
        "python_fallback_bf16": bf_hex_list(rp),
    },
    "rivals": {"fused_vs_fallback_differs": rf != rp},
})

out = {
    "schema_version": 1,
    "pin_manifest_sha256": "d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59",
    "clamp_scale": 16.0,
    "max_forget": 0.1,
    "vectors": V,
}
path = Path(__file__).with_name("vectors.json")
path.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", path, "vectors:", len(V))
