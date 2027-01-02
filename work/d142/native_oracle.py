# SPDX-License-Identifier: Apache-2.0
"""Independent host oracle for the Mistral 5 Flash (ML5) squared-ReLU MLP step.

Input pin: source-only neurons packet manifest sha256
d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59.

Source-pinned scalar semantics (see REPORT.md for line citations):
  * dense/shared BF16 activation: official-mlp `_clamped_relu2_kernel`:
      c = 16 * tanh(fp32(y) * 0.0625)
      r = max_propagate_nan(0, c)
      out = round_bf16(r * r)              # one BF16 rounding after square
  * routed activation: official-moe `clamped_relu2` / vllm-activation:
      c = 16 * tanh(fp32(y) * 0.0625)
      c_bf16 = round_bf16(c)               # BF16 rounding BEFORE square
      out = round_bf16(relu(c_bf16) * relu(c_bf16))
  * MXFP4 dequant: vllm-ocp `_dequant_routed_mxfp4_kernel`:
      code -> E2M1 float (preserving -0 for code 8),
      scale byte 0 -> 2^-127 (0x00400000), 1..254 -> 2^(s-127), 255 -> +Inf,
      product in fp32 then round_bf16; low nibble first per byte.
  * residual wide write:
      fused Triton kernel: fp32 coefficients, fp32 update(+extra), one BF16
      rounding after fma(update, write, stream*retention).
      Python fallback: coefficients cast to stream dtype before elementwise
      ops; update+extra added in stream dtype first.

The oracle does not claim bit-exactness for source-undefined backend internals:
GEMM accumulation order, GPU tanh/sigmoid lowering, PyTorch BF16 elementwise
opmath, FlashInfer/Humming kernels, or dynamic MXFP8 activation quantization.
Those are represented by explicit `oracle_*` conventions or clearly named
`candidate_*` helpers and flagged unresolved in REPORT.md.
"""

from __future__ import annotations

import math
import struct
from typing import Sequence

U32 = int  # bit pattern views use plain ints

F32_INF = 0x7F800000
F32_NEG_INF = 0xFF800000
F32_QNAN = 0x7FC00000
F32_NEG_ZERO = 0x80000000
BF16_INF = 0x7F80
BF16_NEG_INF = 0xFF80
BF16_QNAN = 0x7FC0
BF16_NEG_ZERO = 0x8000

CLAMP_SCALE = 16.0
INV_CLAMP_SCALE = 1.0 / 16.0  # exact 0.0625 in binary32
E8M0_ZERO_SCALE_BITS = 0x00400000  # 2^-127, source comment "subnormal"

# ---------------------------------------------------------------------------
# binary32 / BF16 bit primitives
# ---------------------------------------------------------------------------


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_bits(x: float) -> int:
    if math.isnan(x):
        return F32_QNAN
    try:
        packed = struct.pack("<f", x)
    except OverflowError:
        return F32_INF if x > 0 else F32_NEG_INF
    return struct.unpack("<I", packed)[0]


def f32(x: float) -> float:
    """Round a Python binary64 value to IEEE binary32 (RNE)."""
    return bits_to_f32(f32_to_bits(x))


def is_nan_bits(u: int) -> bool:
    return ((u & 0x7F800000) == 0x7F800000) and ((u & 0x007FFFFF) != 0)


def is_inf_bits(u: int) -> bool:
    return ((u & 0x7F800000) == 0x7F800000) and ((u & 0x007FFFFF) == 0)


def is_zero_bits(u: int) -> bool:
    return (u & 0x7FFFFFFF) == 0


def _decompose_f32(u: int):
    """Return kind and exact (sign, significand, exponent) for finite nonzero.

    kind: 'nan' | 'inf' | 'zero' | 'fin'
    For 'fin': value = (-1)^sign * sig * 2^exp.
    """
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if exp == 0xFF:
        return ("nan" if frac else "inf"), sign, 0, 0
    if exp == 0:
        if frac == 0:
            return "zero", sign, 0, 0
        return "fin", sign, frac, -149
    sig = (1 << 23) | frac
    return "fin", sign, sig, exp - 150


def _rne_shift(mag: int, shift: int) -> int:
    """Round mag * 2^shift to an integer, ties to even."""
    if mag == 0:
        return 0
    if shift >= 0:
        return mag << shift
    s = -shift
    if s > mag.bit_length() + 2:
        return 0
    q, r = divmod(mag, 1 << s)
    half = 1 << (s - 1)
    if r > half or (r == half and (q & 1)):
        q += 1
    return q


def _round_exact_to_f32_bits(sign: int, mag: int, exp2: int) -> int:
    """Round exact (-1)^sign * mag * 2^exp2 to binary32 (RNE)."""
    if mag == 0:
        return (sign << 31) & 0xFFFFFFFF
    e = mag.bit_length() - 1 + exp2
    if e >= -126:
        m = _rne_shift(mag, 24 - mag.bit_length())
        if m >= (1 << 24):
            m >>= 1
            e += 1
        if e > 127:
            return (sign << 31) | F32_INF
        return (sign << 31) | ((e + 127) << 23) | (m & 0x7FFFFF)
    # subnormal / zero
    m = _rne_shift(mag, exp2 + 149)
    if m == 0:
        return (sign << 31)  # sign of exact nonzero underflow is preserved
    if m >= (1 << 23):
        return (sign << 31) | (1 << 23) | (m & 0x7FFFFF)
    return (sign << 31) | m


def fma32_bits(a_bits: int, b_bits: int, c_bits: int) -> int:
    """Exact IEEE binary32 fused multiply-add, RNE, single rounding.

    NaN results are canonicalized to 0x7FC00000 (payload selection is not
    specified by native source; see REPORT.md).
    """
    ka, sa, ma, ea = _decompose_f32(a_bits)
    kb, sb, mb, eb = _decompose_f32(b_bits)
    kc, sc, mc, ec = _decompose_f32(c_bits)
    if "nan" in (ka, kb, kc):
        return F32_QNAN
    sp = sa ^ sb
    if ka == "inf" or kb == "inf":
        if (ka == "zero") or (kb == "zero"):
            return F32_QNAN  # inf * 0
        if kc == "inf" and sc != sp:
            return F32_QNAN  # +inf + -inf
        return (sp << 31) | F32_INF
    if kc == "inf":
        return (sc << 31) | F32_INF
    if ka == "zero" or kb == "zero":
        # exact product is signed zero
        if kc == "zero":
            return (1 << 31) if (sp == 1 and sc == 1) else 0
        return c_bits  # adding signed zero leaves nonzero c unchanged
    if kc == "zero":
        return _round_exact_to_f32_bits(sp, ma * mb, ea + eb)
    # finite nonzero product + finite nonzero c
    ep = ea + eb
    p_mag = ma * mb
    ex = min(ep, ec)
    p_align = p_mag << (ep - ex)
    c_align = mc << (ec - ex)
    total = (p_align if sp == 0 else -p_align) + (c_align if sc == 0 else -c_align)
    if total == 0:
        return 0  # exact cancellation -> +0 in RNE
    sign = 1 if total < 0 else 0
    return _round_exact_to_f32_bits(sign, abs(total), ex)


def fma32(a: float, b: float, c: float) -> float:
    return bits_to_f32(fma32_bits(f32_to_bits(a), f32_to_bits(b), f32_to_bits(c)))


def mul32_bits(a_bits: int, b_bits: int) -> int:
    ka, sa, ma, ea = _decompose_f32(a_bits)
    kb, sb, mb, eb = _decompose_f32(b_bits)
    if "nan" in (ka, kb):
        return F32_QNAN
    sp = sa ^ sb
    if ka == "inf" or kb == "inf":
        if ka == "zero" or kb == "zero":
            return F32_QNAN
        return (sp << 31) | F32_INF
    if ka == "zero" or kb == "zero":
        return (sp << 31)
    return _round_exact_to_f32_bits(sp, ma * mb, ea + eb)


def mul32(a: float, b: float) -> float:
    return bits_to_f32(mul32_bits(f32_to_bits(a), f32_to_bits(b)))


def add32_bits(a_bits: int, b_bits: int) -> int:
    return fma32_bits(0x3F800000, a_bits, b_bits)


def add32(a: float, b: float) -> float:
    return bits_to_f32(add32_bits(f32_to_bits(a), f32_to_bits(b)))


def sub32_bits(a_bits: int, b_bits: int) -> int:
    return fma32_bits(0x3F800000, a_bits, b_bits ^ 0x80000000)


def div32(a: float, b: float) -> float:
    # Native GPU div_rn is round-to-nearest; binary64 intermediate is exact
    # enough for all vector values (cross-checked against glibc in tests).
    if math.isnan(a) or math.isnan(b):
        return bits_to_f32(F32_QNAN)
    if b == 0.0:
        if a == 0.0:
            return bits_to_f32(F32_QNAN)
        sign = (f32_to_bits(a) ^ f32_to_bits(b)) >> 31
        return bits_to_f32((sign << 31) | F32_INF)
    return f32(a / b)


def bf16_bits_from_f32_bits(u: int) -> int:
    """RNE binary32 -> BF16 bits; NaN canonicalized to 0x7FC0 (sign kept)."""
    sign = (u >> 16) & 0x8000
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if exp == 0xFF:
        if frac:
            return sign | BF16_QNAN
        return sign | BF16_INF
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) >> 16
    return rounded & 0xFFFF


def bf16_bits_to_f32_bits(w: int) -> int:
    return (w & 0xFFFF) << 16


def bf16_bits_to_float(w: int) -> float:
    return bits_to_f32(bf16_bits_to_f32_bits(w))


def float_to_bf16_bits(x: float) -> int:
    return bf16_bits_from_f32_bits(f32_to_bits(x))


def bf16_round(x: float) -> float:
    return bf16_bits_to_float(float_to_bf16_bits(x))


# ---------------------------------------------------------------------------
# tanh / sigmoid host conventions (GPU backend lowering unresolved)
# ---------------------------------------------------------------------------


def tanh_f32(x: float) -> float:
    """Float32 tanh convention: binary64 math.tanh then round to binary32.

    Native `tl.tanh`/`torch.tanh` GPU implementation is not in the packet.
    `run_vectors.py` cross-checks this value against glibc `tanhf` on every
    activation input used by the vectors and reports any mismatch.
    """
    xb = f32_to_bits(x)
    k, s, _, _ = _decompose_f32(xb)
    if k == "nan":
        return bits_to_f32(F32_QNAN)
    if k == "inf":
        return 1.0 if s == 0 else -1.0
    if k == "zero":
        return bits_to_f32((s << 31))
    return f32(math.tanh(x))


def sigmoid_f32(x: float) -> float:
    """`1 / (1 + exp(-x))` in fp32; exp/sigmoid GPU lowering unresolved."""
    xb = f32_to_bits(x)
    k, s, _, _ = _decompose_f32(xb)
    if k == "nan":
        return bits_to_f32(F32_QNAN)
    if k == "inf":
        return 1.0 if s == 0 else 0.0
    # Compute -x, exp via binary64, round, then fp32 add/div.
    neg_x = bits_to_f32(xb ^ 0x80000000)
    e = f32(math.exp(neg_x))
    denom = add32(1.0, e)
    return div32(1.0, denom)


# ---------------------------------------------------------------------------
# Activation variants
# ---------------------------------------------------------------------------


def clamped_fp32(y_bf16_bits: int) -> int:
    """c = 16 * tanh(fp32(y) * 0.0625) in fp32 (bits), NaN canonical."""
    y = bf16_bits_to_float(y_bf16_bits)
    x = mul32(y, INV_CLAMP_SCALE)
    t = tanh_f32(x)
    c = mul32(CLAMP_SCALE, t)
    return f32_to_bits(c)


def relu_propagate_nan_f32(c_bits: int) -> int:
    if is_nan_bits(c_bits):
        return F32_QNAN
    # max(0, c) with PropagateNan.ALL; sign of zero is immaterial after square.
    c = bits_to_f32(c_bits)
    if c > 0.0:
        return c_bits
    return 0  # +0.0


def dense_activation(y_bf16_bits: int) -> int:
    """official-mlp `_clamped_relu2_kernel`: BF16 output bits."""
    c_bits = clamped_fp32(y_bf16_bits)
    r_bits = relu_propagate_nan_f32(c_bits)
    a_bits = mul32_bits(r_bits, r_bits)
    return bf16_bits_from_f32_bits(a_bits)


def dense_activation_f32_research_variant(y_bf16_bits: int) -> int:
    """Earlier research w1 kernels keep FP32 mid and square without BF16."""
    c_bits = clamped_fp32(y_bf16_bits)
    r_bits = relu_propagate_nan_f32(c_bits)
    return mul32_bits(r_bits, r_bits)


def routed_activation(y_bf16_bits: int) -> int:
    """official-moe `clamped_relu2` / vllm-activation: BF16 output bits."""
    c_bits = clamped_fp32(y_bf16_bits)
    c_bf16_bits = bf16_bits_from_f32_bits(c_bits)
    c_bf16 = bf16_bits_to_float(c_bf16_bits)
    if math.isnan(c_bf16):
        return BF16_QNAN
    r = c_bf16 if c_bf16 > 0.0 else 0.0  # relu; sign of -0 vanishes in square
    a_bits = mul32_bits(f32_to_bits(r), f32_to_bits(r))
    return bf16_bits_from_f32_bits(a_bits)


def routed_activation_naive_fmax_variant(y_bf16_bits: int) -> int:
    """Negative-control rival: a non-propagating max drops NaN to 0."""
    c_bits = clamped_fp32(y_bf16_bits)
    if is_nan_bits(c_bits):
        return 0
    c_bf16_bits = bf16_bits_from_f32_bits(c_bits)
    c_bf16 = bf16_bits_to_float(c_bf16_bits)
    r = c_bf16 if c_bf16 > 0.0 else 0.0
    a_bits = mul32_bits(f32_to_bits(r), f32_to_bits(r))
    return bf16_bits_from_f32_bits(a_bits)


def dense_activation_plain_relu2_variant(y_bf16_bits: int) -> int:
    """Negative-control rival: squared ReLU without tanh clamp."""
    y = bf16_bits_to_float(y_bf16_bits)
    if math.isnan(y):
        return BF16_QNAN
    r = y if y > 0.0 else 0.0
    return bf16_bits_from_f32_bits(mul32_bits(f32_to_bits(r), f32_to_bits(r)))


# ---------------------------------------------------------------------------
# MXFP4 E2M1 / UE8M0 decode
# ---------------------------------------------------------------------------

# Positive E2M1 codes 0..7 -> float values.
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1_to_f32_bits_native(code: int) -> int:
    """Faithful vllm-ocp `_e2m1_to_f32`: nibble 8 -> -0.0 (0x80000000)."""
    code &= 0xF
    exp = (code >> 1) & 0x3
    mantissa = code & 0x1
    nonzero = (exp > 0) or (mantissa > 0)
    f32_exp = (exp + 126) if nonzero else 0
    f32_mantissa = mantissa if exp > 0 else 0
    return (((code >> 3) & 1) << 31) | (f32_exp << 23) | (f32_mantissa << 22)


def e2m1_to_f32_bits_signed(code: int) -> int:
    """Canonical E2M1 decode preserving -0 (same bits as native helper)."""
    code &= 0xF
    sign = (code & 8) << 28
    mag = _E2M1_POS[code & 7]
    if mag == 0.0:
        return sign  # +/- zero
    # All E2M1 magnitudes are exact binary32.
    return sign | f32_to_bits(mag)


def native_scale_f32_bits(sc: int) -> int:
    sc &= 0xFF
    if sc == 0:
        return E8M0_ZERO_SCALE_BITS
    return (sc << 23) & 0xFFFFFFFF  # sc=255 -> 0x7F800000 (+inf)


def dequant_mxfp4_weight_bf16_native(code: int, sc: int) -> int:
    """vllm-ocp dequant: fp32 product then `.to(tl.bfloat16)` -> BF16 bits."""
    e_bits = e2m1_to_f32_bits_native(code)
    s_bits = native_scale_f32_bits(sc)
    prod_bits = mul32_bits(e_bits, s_bits)
    return bf16_bits_from_f32_bits(prod_bits)


def dequant_mxfp4_weight_bf16_ggml_canonical(code: int, sc: int) -> int:
    """Rival earlier research/GGML convention.

    * nibble 0/8 canonicalize to +0.0;
    * scale 255 -> canonical qNaN (with error flag in research kernels);
    * scale 0 applied as two-step 2^-64 * 2^-63 to avoid FTZ.
    """
    code &= 0xF
    sc &= 0xFF
    if sc == 255:
        return BF16_QNAN
    e = 0.0 if (code & 7) == 0 else bits_to_f32(e2m1_to_f32_bits_signed(code) & 0x7FFFFFFF) * (-1.0 if code & 8 else 1.0)
    if sc == 0:
        tiny = mul32(e, f32(2.0 ** -64))
        tiny = mul32(tiny, f32(2.0 ** -63))
        return bf16_bits_from_f32_bits(f32_to_bits(tiny))
    scale = bits_to_f32(sc << 23)
    prod = mul32(e, scale)
    return bf16_bits_from_f32_bits(f32_to_bits(prod))


def dequant_mxfp4_weights_bf16(
    nibbles: bytes | Sequence[int],
    scales: bytes | Sequence[int],
    K: int,
    weights_fn=dequant_mxfp4_weight_bf16_native,
) -> list[int]:
    """Decode one MXFP4 row: low nibble of byte q is k=2q, high is k=2q+1."""
    if K % 32:
        raise ValueError("MXFP4 K must be multiple of 32")
    if len(nibbles) != K // 2 or len(scales) != K // 32:
        raise ValueError("MXFP4 row length mismatch")
    out: list[int] = []
    for k in range(K):
        byte = nibbles[k >> 1] & 0xFF
        code = (byte >> (4 * (k & 1))) & 0xF
        sc = scales[k >> 5] & 0xFF
        out.append(weights_fn(code, sc))
    return out


# ---------------------------------------------------------------------------
# GEMM / W2 accumulation reference contract
# ---------------------------------------------------------------------------


def dot_bf16_seq(
    w_bf16_bits: Sequence[int],
    x_f32_bits: Sequence[int],
    acc_bits: int = 0,
) -> int:
    """FP32 sequential FMA over k ascending from +0, round BF16 at output.

    This accumulation order is the oracle contract, NOT defined by native
    cuBLAS/Humming/CuTe source; see REPORT.md unresolved backend gaps.
    """
    acc = acc_bits
    for w, x in zip(w_bf16_bits, x_f32_bits):
        acc = fma32_bits(bf16_bits_to_f32_bits(w), x, acc)
    return bf16_bits_from_f32_bits(acc)


def dot_bf16_dense_f32(
    w_bf16_bits: Sequence[int],
    x_f32_bits: Sequence[int],
    acc_bits: int = 0,
) -> int:
    """Same as dot_bf16_seq but return raw F32 accumulator bits (for tests)."""
    acc = acc_bits
    for w, x in zip(w_bf16_bits, x_f32_bits):
        acc = fma32_bits(bf16_bits_to_f32_bits(w), x, acc)
    return acc


def dot_mxfp4_row_seq(
    nibbles: bytes | Sequence[int],
    scales: bytes | Sequence[int],
    x_f32_bits: Sequence[int],
    K: int,
    weights_fn=dequant_mxfp4_weight_bf16_native,
    out_bf16: bool = True,
    acc_bits: int = 0,
) -> int:
    """Dequant weights to BF16 then sequential FP32 FMA; round BF16 output."""
    w = dequant_mxfp4_weights_bf16(nibbles, scales, K, weights_fn)
    acc = dot_bf16_dense_f32(w, x_f32_bits, acc_bits)
    return bf16_bits_from_f32_bits(acc) if out_bf16 else acc


def dot_bf16_bf16_accum_variant(
    w_bf16_bits: Sequence[int],
    x_f32_bits: Sequence[int],
) -> int:
    """Negative-control rival: accumulate in BF16 after each product."""
    acc = 0.0
    for w, x in zip(w_bf16_bits, x_f32_bits):
        prod = mul32(bf16_bits_to_float(w), bits_to_f32(x))
        prod_bf16 = bf16_round(prod)
        acc = bf16_round(add32(acc, prod_bf16))
    return float_to_bf16_bits(acc)


# ---------------------------------------------------------------------------
# Dynamic MXFP8 activation quant candidate (UNRESOLVED backend)
# ---------------------------------------------------------------------------


def _round_e4m3fn_bits_from_f32_bits(u: int) -> int:
    """Convert binary32 bits to float8_e4m3fn bits (RNE, max 448, NaN 0x7F)."""
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    if exp == 0xFF:
        if frac:
            return (sign << 7) | 0x7F  # canonical NaN
        # clamp overflow to max finite
        return (sign << 7) | 0x7E
    if exp == 0 and frac == 0:
        return sign << 7
    # exact decomposition
    if exp == 0:
        sig, e2 = frac, -149
    else:
        sig, e2 = (1 << 23) | frac, exp - 150
    e = sig.bit_length() - 1 + e2
    if e < -6:
        # subnormal in E4M3: unit = 2^-9
        m = _rne_shift(sig, e2 + 9)
        if m == 0:
            return sign << 7
        if m >= 8:
            # rounded up to min normal 2^-6
            return (sign << 7) | (1 << 3)
        return (sign << 7) | m
    # normal E4M3: 4 significant bits, ulp = 2^(e-3)
    m = _rne_shift(sig, e2 - (e - 3))
    if m >= 16:
        m >>= 1
        e += 1
    if e > 8:
        return (sign << 7) | 0x7E  # clamp to max finite
    exp_field = e + 7
    return (sign << 7) | (exp_field << 3) | (m & 7)


def e4m3fn_bits_to_float(u: int) -> float:
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0xF
    frac = u & 7
    if exp == 0xF and frac == 7:
        return bits_to_f32(F32_QNAN)
    if exp == 0:
        val = math.ldexp(frac, -9)
    else:
        val = math.ldexp(8 + frac, (exp - 7) - 3)
    return -val if sign else val


def mxfp8_quant_candidate(vals_f32_bits: Sequence[int]) -> tuple[list[int], list[int]]:
    """Candidate dynamic MXFP8 activation quant (kMxfp8Dynamic).

    Modeled after `_rms_norm_store` in official-wide_residual.txt (group 32,
    scale=maxabs/448 rounded up to E8M0, q=clamp(y*inv_scale, +-448) -> E4M3
    RTNE). Native routed activation quant kernel is NOT in the packet; results
    from this helper are labeled candidate/unresolved.
    """
    if len(vals_f32_bits) % 32:
        raise ValueError("MXFP8 candidate expects groups of 32")
    qbits: list[int] = []
    sbits: list[int] = []
    for base in range(0, len(vals_f32_bits), 32):
        group = vals_f32_bits[base : base + 32]
        maxabs = 0.0
        for b in group:
            if is_nan_bits(b):
                maxabs = float("inf")
                break
            v = abs(bits_to_f32(b))
            if v > maxabs:
                maxabs = v
        scaled = mul32(maxabs, f32(1.0 / 448.0))
        sb = f32_to_bits(scaled)
        exponent = (sb >> 23) & 0xFF
        mantissa = sb & 0x7FFFFF
        round_up = (mantissa != 0) and ((exponent != 0) or (mantissa > 0x400000))
        if exponent == 0xFF:
            e8m0 = 254
        else:
            e8m0 = min(exponent + int(round_up), 254)
        if e8m0 == 0:
            inv_scale = 0.0
        else:
            inv_scale = bits_to_f32(((254 - e8m0) << 23) & 0xFFFFFFFF)
        sbits.append(e8m0)
        for b in group:
            y = bits_to_f32(b)
            if math.isnan(y):
                qf = bits_to_f32(F32_QNAN)
            else:
                v = mul32(y, inv_scale)
                if is_nan_bits(f32_to_bits(v)):
                    qf = v
                else:
                    if v > 448.0:
                        v = 448.0
                    elif v < -448.0:
                        v = -448.0
                    qf = v
            qbits.append(_round_e4m3fn_bits_from_f32_bits(f32_to_bits(qf)))
    return qbits, sbits


def dequant_mxfp8_candidate(qbits: Sequence[int], sbits: Sequence[int]) -> list[int]:
    """Return FP32 bits for candidate MXFP8 values (q * 2^(s-127)).

    `sbits` has one E8M0 byte per 32-value group, matching
    `mxfp8_quant_candidate`.
    """
    out: list[int] = []
    for i, q in enumerate(qbits):
        s = sbits[i // 32]
        qf = e4m3fn_bits_to_float(q)
        if math.isnan(qf):
            out.append(F32_QNAN)
            continue
        if s == 0:
            scale_bits = E8M0_ZERO_SCALE_BITS
        else:
            scale_bits = (s << 23) & 0xFFFFFFFF
        prod_bits = mul32_bits(f32_to_bits(qf), scale_bits)
        out.append(prod_bits)
    return out


# ---------------------------------------------------------------------------
# Residual wide write (fused Triton vs Python fallback)
# ---------------------------------------------------------------------------


def wide_write_fused(
    streams_bf16: Sequence[int],
    update_bf16: int,
    extra_update_bf16: int | None,
    write_logit_f32_bits: Sequence[int],
    retention_logit_f32_bits: Sequence[int],
    max_forget: float,
) -> list[int]:
    """Triton fused kernel semantics: BF16 stream output bits per stream."""
    u_bits = bf16_bits_to_f32_bits(update_bf16)
    if extra_update_bf16 is not None:
        u_bits = add32_bits(u_bits, bf16_bits_to_f32_bits(extra_update_bf16))
    mf = f32(max_forget)
    out: list[int] = []
    for s in range(len(streams_bf16)):
        w = mul32(2.0, sigmoid_f32(bits_to_f32(write_logit_f32_bits[s])))
        ret_sig = sigmoid_f32(-bits_to_f32(retention_logit_f32_bits[s]))
        ret = fma32(ret_sig, -mf, 1.0)
        x_f32_bits = bf16_bits_to_f32_bits(streams_bf16[s])
        prod_bits = mul32_bits(x_f32_bits, f32_to_bits(ret))
        res_bits = fma32_bits(u_bits, f32_to_bits(w), prod_bits)
        out.append(bf16_bits_from_f32_bits(res_bits))
    return out


def wide_write_python_fallback(
    streams_bf16: Sequence[int],
    update_bf16: int,
    extra_update_bf16: int | None,
    write_logit_f32_bits: Sequence[int],
    retention_logit_f32_bits: Sequence[int],
    max_forget: float,
) -> list[int]:
    """`WideResidualConnection.write` fallback, oracle opmath assumption.

    Coefficients and update are cast to residuals.dtype (BF16) as source
    shows; `residuals * retention` then `torch.addcmul(...)` are modeled as
    one BF16 rounding per PyTorch op with FP32 internal arithmetic. PyTorch
    BF16 pointwise opmath is an unresolved backend detail.
    """
    upd_bits = update_bf16
    if extra_update_bf16 is not None:
        upd_bits = float_to_bf16_bits(add32(bf16_bits_to_float(update_bf16), bf16_bits_to_float(extra_update_bf16)))
    u_float = bf16_bits_to_float(upd_bits)
    mf = f32(max_forget)
    out: list[int] = []
    for s in range(len(streams_bf16)):
        w_full = mul32(2.0, sigmoid_f32(bits_to_f32(write_logit_f32_bits[s])))
        ret_sig = sigmoid_f32(-bits_to_f32(retention_logit_f32_bits[s]))
        ret_full = fma32(ret_sig, -mf, 1.0)
        w_bf16 = bf16_bits_to_float(float_to_bf16_bits(w_full))
        ret_bf16 = bf16_bits_to_float(float_to_bf16_bits(ret_full))
        res_scaled = bf16_round(mul32(bf16_bits_to_float(streams_bf16[s]), ret_bf16))
        prod = mul32(u_float, w_bf16)
        added = bf16_round(add32(res_scaled, prod))
        out.append(float_to_bf16_bits(added))
    return out


# ---------------------------------------------------------------------------
# Small end-to-end MLP step helpers (oracle contract)
# ---------------------------------------------------------------------------


def dense_mlp_step(
    x_f32_bits: Sequence[int],
    w1_rows_bf16: Sequence[Sequence[int]],
    w2_rows_bf16: Sequence[Sequence[int]],
    stream_bf16: Sequence[int],
    write_logit_bits: Sequence[int],
    retention_logit_bits: Sequence[int],
    max_forget: float = 0.1,
    residual_mode: str = "fused",
    activation_variant: str = "dense",
) -> dict[str, object]:
    """W1 BF16 -> activation -> W2 BF16 -> wide residual write (one stream set)."""
    w1_out = [dot_bf16_seq(row, x_f32_bits) for row in w1_rows_bf16]
    if activation_variant == "dense":
        act = [dense_activation(v) for v in w1_out]
    elif activation_variant == "routed":
        act = [routed_activation(v) for v in w1_out]
    elif activation_variant == "research_f32":
        act = [dense_activation_f32_research_variant(v) for v in w1_out]
    else:
        raise ValueError(activation_variant)
    act_f32 = [bf16_bits_to_f32_bits(v) for v in act] if activation_variant != "research_f32" else act
    w2_out = [dot_bf16_seq(row, act_f32) for row in w2_rows_bf16]
    if residual_mode == "fused":
        streams = wide_write_fused(
            stream_bf16,
            w2_out[0],
            w2_out[1] if len(w2_out) > 1 else None,
            write_logit_bits,
            retention_logit_bits,
            max_forget,
        )
    elif residual_mode == "python":
        streams = wide_write_python_fallback(
            stream_bf16,
            w2_out[0],
            w2_out[1] if len(w2_out) > 1 else None,
            write_logit_bits,
            retention_logit_bits,
            max_forget,
        )
    else:
        raise ValueError(residual_mode)
    return {
        "w1_bf16_bits": w1_out,
        "activation_bf16_bits": act,
        "w2_bf16_bits": w2_out,
        "residual_streams_bf16_bits": streams,
    }


def routed_expert_step(
    x_f32_bits: Sequence[int],
    w1_nibbles: Sequence[Sequence[int]],
    w1_scales: Sequence[Sequence[int]],
    w2_nibbles: Sequence[Sequence[int]],
    w2_scales: Sequence[Sequence[int]],
    K1: int,
    K2: int,
    activation_quant: str = "none",
    weight_mode: str = "native_bf16_dequant",
) -> dict[str, object]:
    """Routed MXFP4 W1 -> routed activation -> (MXFP8?) -> MXFP4 W2."""
    if weight_mode == "native_bf16_dequant":
        wfn = dequant_mxfp4_weight_bf16_native
    elif weight_mode == "ggml_canonical":
        wfn = dequant_mxfp4_weight_bf16_ggml_canonical
    else:
        raise ValueError(weight_mode)
    w1_out = [
        dot_mxfp4_row_seq(nib, sc, x_f32_bits, K1, weights_fn=wfn)
        for nib, sc in zip(w1_nibbles, w1_scales)
    ]
    act = [routed_activation(v) for v in w1_out]
    if activation_quant == "none":
        act_for_w2 = [bf16_bits_to_f32_bits(v) for v in act]
    elif activation_quant == "mxfp8_candidate":
        qbits, sbits = mxfp8_quant_candidate([bf16_bits_to_f32_bits(v) for v in act])
        act_for_w2 = dequant_mxfp8_candidate(qbits, sbits)
    else:
        raise ValueError(activation_quant)
    w2_out = [
        dot_mxfp4_row_seq(nib, sc, act_for_w2, K2, weights_fn=wfn)
        for nib, sc in zip(w2_nibbles, w2_scales)
    ]
    return {
        "w1_bf16_bits": w1_out,
        "activation_bf16_bits": act,
        "activation_for_w2_f32_bits": act_for_w2,
        "w2_bf16_bits": w2_out,
    }
