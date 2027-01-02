"""D184 independent bit-level oracle.

Fresh implementation using exact integer significands and explicit RNE rounding.
It does not copy ME10/e224 expressions: FP32 add/mul/FMA, flush modes, E2M1/E8M0,
e224's actual w2.hip stage/finish body, ME10's reader, and validation are modeled
from their stated contracts.  Host-only, stdlib only, no hardware.
"""
from fractions import Fraction
import math

F32_POS_ZERO = 0x00000000
F32_NEG_ZERO = 0x80000000
F32_POS_INF = 0x7F800000
F32_NEG_INF = 0xFF800000
F32_QNAN = 0x7FC00000
F32_MIN_NORMAL = 0x00800000
FLUSH_T = 25 << 23  # e224 preserve_zero threshold 2^-102

MODE_NAMES = {
    0: "daz+ftz",
    1: "ftz_only",
    2: "daz_only",
    3: "no_flush",
}


def is_nan(u):
    return (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0


def is_inf(u):
    return (u & 0x7FFFFFFF) == 0x7F800000


def is_zero(u):
    return (u & 0x7FFFFFFF) == 0


def is_sub(u):
    return (u & 0x7F800000) == 0 and (u & 0x007FFFFF) != 0


def signbit(u):
    return (u >> 31) & 1


def absbits(u):
    return u & 0x7FFFFFFF


def flush_sub(u):
    return u & 0x80000000 if is_sub(u) else u


def flush_in(u, mode):
    return u if (mode & 1) else flush_sub(u)


def flush_out(u, mode):
    return u if (mode & 2) else flush_sub(u)


def decode_fin(u):
    """Finite nonzero FP32 -> (significand, exponent) with value sig*2**exp."""
    ef = (u >> 23) & 0xFF
    if ef == 0:
        return (u & 0x7FFFFF), -149
    sig = (u & 0x7FFFFF) | 0x800000
    return sig, ef - 150


def _round_shift_right(mag, s):
    if s <= 0:
        raise ValueError("shift must be positive")
    q, rem = divmod(mag, 1 << s)
    half = 1 << (s - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return q


def _round_scaled(mag, sh):
    """Round nonnegative integer mag * 2**sh to an integer, ties-to-even."""
    if mag == 0:
        return 0
    if sh >= 0:
        return mag << sh
    return _round_shift_right(mag, -sh)


def _round_exact_to_f32(sign, mag, exp2):
    """Exact nonzero magnitude sign/mag/exp2 -> FP32 bits, RNE, signed underflow."""
    if mag == 0:
        return (sign & 1) << 31
    bitlen = mag.bit_length()
    e = bitlen - 1 + exp2
    if e >= -126:
        m = _round_scaled(mag, 24 - bitlen)
        if m >= (1 << 24):
            m >>= 1
            e += 1
        if e > 127:
            return ((sign & 1) << 31) | F32_POS_INF
        return ((sign & 1) << 31) | ((e + 127) << 23) | (m & 0x7FFFFF)
    m = _round_scaled(mag, exp2 + 149)
    if m == 0:
        return (sign & 1) << 31
    if m >= (1 << 23):
        # value was below min normal; rounding can land exactly on min normal
        return ((sign & 1) << 31) | m
    return ((sign & 1) << 31) | m


def add_exact(a, b):
    if is_nan(a) or is_nan(b):
        return F32_QNAN
    if is_inf(a):
        if is_inf(b) and signbit(a) != signbit(b):
            return F32_QNAN
        return a
    if is_inf(b):
        return b
    if is_zero(a) and is_zero(b):
        return (signbit(a) & signbit(b)) << 31
    if is_zero(a):
        return b
    if is_zero(b):
        return a
    siga, ea = decode_fin(a)
    sigb, eb = decode_fin(b)
    base = min(ea, eb)
    va = siga << (ea - base)
    vb = sigb << (eb - base)
    if signbit(a):
        va = -va
    if signbit(b):
        vb = -vb
    total = va + vb
    if total == 0:
        return F32_POS_ZERO  # exact cancellation is +0 in RN
    sign = 1 if total < 0 else 0
    return _round_exact_to_f32(sign, abs(total), base)


def mul_exact(a, b):
    if is_nan(a) or is_nan(b):
        return F32_QNAN
    sp = signbit(a) ^ signbit(b)
    if is_inf(a) or is_inf(b):
        if is_zero(a) or is_zero(b):
            return F32_QNAN
        return (sp << 31) | F32_POS_INF
    if is_zero(a) or is_zero(b):
        return sp << 31
    siga, ea = decode_fin(a)
    sigb, eb = decode_fin(b)
    return _round_exact_to_f32(sp, siga * sigb, ea + eb)


def fma_exact(a, b, c):
    if is_nan(a) or is_nan(b) or is_nan(c):
        return F32_QNAN
    sp = signbit(a) ^ signbit(b)
    prod_inf = False
    prod_zero = False
    prod_sig = 0
    prod_exp = 0
    if is_inf(a) or is_inf(b):
        if is_zero(a) or is_zero(b):
            return F32_QNAN
        prod_inf = True
    elif is_zero(a) or is_zero(b):
        prod_zero = True
    else:
        siga, ea = decode_fin(a)
        sigb, eb = decode_fin(b)
        prod_sig = siga * sigb
        prod_exp = ea + eb

    if is_inf(c):
        if prod_inf and sp != signbit(c):
            return F32_QNAN
        return c
    if prod_inf:
        return (sp << 31) | F32_POS_INF
    if prod_zero:
        if is_zero(c):
            zero_sign = 1 if (sp == 1 and signbit(c) == 1) else 0
            return zero_sign << 31
        return c
    if is_zero(c):
        # Single rounding of the exact product preserves sign on underflow to zero.
        return _round_exact_to_f32(sp, prod_sig, prod_exp)
    sigc, ec = decode_fin(c)
    base = min(prod_exp, ec)
    vp = prod_sig << (prod_exp - base)
    vc = sigc << (ec - base)
    if sp:
        vp = -vp
    if signbit(c):
        vc = -vc
    total = vp + vc
    if total == 0:
        return F32_POS_ZERO
    sign = 1 if total < 0 else 0
    return _round_exact_to_f32(sign, abs(total), base)


def add_mode(a, b, mode):
    return flush_out(add_exact(flush_in(a, mode), flush_in(b, mode)), mode)


def mul_mode(a, b, mode):
    return flush_out(mul_exact(flush_in(a, mode), flush_in(b, mode)), mode)


def fma_mode(a, b, c, mode):
    return flush_out(
        fma_exact(flush_in(a, mode), flush_in(b, mode), flush_in(c, mode)), mode
    )


def me10_ftz(u):
    return (u & 0x80000000) if (not is_zero(u) and absbits(u) < F32_MIN_NORMAL) else u


E2M1_BITS = [
    0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
    0x40000000, 0x40400000, 0x40800000, 0x40C00000,
    0x80000000, 0xBF000000, 0xBF800000, 0xBFC00000,
    0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
]


def e2m1_bits(code):
    return E2M1_BITS[code & 15]


def e8m0_bits(code):
    code &= 0xFF
    if code == 0:
        return 0x00400000  # 2^-127 subnormal
    if code == 255:
        return F32_POS_INF
    return code << 23


def e8m0_v8_bits(code):
    return F32_QNAN if (code & 0xFF) == 255 else e8m0_bits(code)


def asc_bad_actual(ab):
    """True when e224 w2.hip:39-41 flags this asc bit pattern as scale error."""
    if ab == 0 or ab >= 0x7F800000:
        return True
    if (ab & 0x7FFFFF) != 0 and (ab & (ab - 1)) != 0:
        return True
    return False


def bits_to_float(u):
    import struct
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def bf16_to_f32_bits(bf):
    return (bf & 0xFFFF) << 16


def _pow2_frac(k):
    return Fraction(1 << k, 1) if k >= 0 else Fraction(1, 1 << (-k))


def round_fraction_to_bf16(sign, frac):
    """Round exact positive Fraction frac to BF16 (RNE), return uint16 bits."""
    if frac == 0:
        return (sign & 1) << 15
    # BF16: 8 significand bits, min normal 2^-126, min subnormal 2^-133.
    num, den = frac.numerator, frac.denominator
    # floor(log2(frac))
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if Fraction(1 << e, 1) > frac:
            e -= 1
    else:
        if Fraction(1, 1 << -e) > frac:
            e -= 1
    if e >= -126:
        scaled = frac * _pow2_frac(7 - e)  # 8 sig bits: 1.xxx * 2^7
        q = scaled.numerator // scaled.denominator
        rem = scaled - q
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (q & 1)):
            q += 1
        if q >= (1 << 8):
            q >>= 1
            e += 1
        if e > 127:
            return ((sign & 1) << 15) | 0x7F80
        return ((sign & 1) << 15) | ((e + 127) << 7) | (q & 0x7F)
    scaled = frac * Fraction(1 << 133, 1)
    q = scaled.numerator // scaled.denominator
    rem = scaled - q
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (q & 1)):
        q += 1
    if q == 0:
        return (sign & 1) << 15
    return ((sign & 1) << 15) | q


def f32_bits_to_fraction(u):
    if is_zero(u):
        return Fraction(0)
    sig, e = decode_fin(u)
    v = Fraction(sig, 1)
    if e >= 0:
        v *= 1 << e
    else:
        v /= 1 << (-e)
    return -v if signbit(u) else v


def _fraction_to_f32_bits(fr, empty_sign=0):
    """Round a finite Fraction to FP32 bits (RNE), preserving sign of nonzero underflow."""
    if fr == 0:
        return (empty_sign & 1) << 31
    sign = 1 if fr < 0 else 0
    mag = -fr if sign else fr
    num, den = mag.numerator, mag.denominator
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if Fraction(1 << e, 1) > mag:
            e -= 1
    else:
        if Fraction(1, 1 << (-e)) > mag:
            e -= 1
    if e >= -126:
        scaled = mag * _pow2_frac(23 - e)
        q = scaled.numerator // scaled.denominator
        rem = scaled - q
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (q & 1)):
            q += 1
        if q >= (1 << 24):
            q >>= 1
            e += 1
        if e > 127:
            return (sign << 31) | F32_POS_INF
        return (sign << 31) | ((e + 127) << 23) | (q & 0x7FFFFF)
    scaled = mag * Fraction(1 << 149, 1)
    q = scaled.numerator // scaled.denominator
    rem = scaled - q
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (q & 1)):
        q += 1
    if q == 0:
        return sign << 31
    return (sign << 31) | q


def _f32_from_double(x):
    if math.isnan(x):
        return F32_QNAN
    if math.isinf(x):
        return F32_NEG_INF if x < 0 else F32_POS_INF
    if x == 0.0:
        return F32_NEG_ZERO if math.copysign(1.0, x) < 0 else F32_POS_ZERO
    return _fraction_to_f32_bits(Fraction.from_float(x))


def routed_activation_bf16(y_bf16):
    """official-moe clamped_relu2: clamp rounded BF16 before relu/square."""
    y = bits_to_float(bf16_to_f32_bits(y_bf16))
    if math.isnan(y):
        return 0x7FC0
    clamped = _f32_from_double(16.0 * math.tanh(y / 16.0))
    c_bf = round_fraction_to_bf16(signbit(clamped), abs(f32_bits_to_fraction(clamped)))
    if (c_bf & 0x7F80) == 0x7F80 and (c_bf & 0x7F):
        return 0x7FC0
    if (c_bf & 0x8000) or ((c_bf & 0x7FFF) == 0):
        return 0x0000
    cval = abs(f32_bits_to_fraction(bf16_to_f32_bits(c_bf)))
    sq = cval * cval
    return round_fraction_to_bf16(0, sq)


def dense_activation_bf16(y_bf16):
    """official-mlp clamped_relu2: FP32 clamp/relu/square, one BF16 store."""
    y = bits_to_float(bf16_to_f32_bits(y_bf16))
    if math.isnan(y):
        return 0x7FC0
    clamped = _f32_from_double(16.0 * math.tanh(y / 16.0))
    if is_nan(clamped):
        return 0x7FC0
    if signbit(clamped) or is_zero(clamped):
        return 0x0000
    x = f32_bits_to_fraction(clamped)
    sq_bits = _fraction_to_f32_bits(x * x)
    return round_fraction_to_bf16(signbit(sq_bits), abs(f32_bits_to_fraction(sq_bits)))


def validate_mid_me10(a, sc_codes, rows, groups):
    """ME10 validate_mid: shape, sc!=255, no infinite a (NaN allowed)."""
    if len(a) != rows * groups * 32 or len(sc_codes) != rows * groups:
        return False, "shape"
    for s in sc_codes:
        if (s & 0xFF) == 255:
            return False, "activation scale 255"
    for u in a:
        if is_inf(u):
            return False, "infinite activation value"
    return True, ""


def build_force_mask_me10(weight_scales, rows=1, groups=1):
    """Load-time block force mask for N=1 row: whole group if row scale 255."""
    force = []
    for g in range(groups):
        hit = False
        for n in range(rows):
            if weight_scales[n][g] == 255:
                hit = True
        force.append(0xFFFFFFFF if hit else 0)
    return force


def me10_read(a, sc_codes, weight_codes, weight_scales, cfg=None):
    """ME10 w2_read model for N=1 row, one row of activations.

    a: [groups][32] FP32 bits; sc_codes:[groups] uint8; weight_codes[groups][32];
    weight_scales[groups] uint8.  cfg keys: selective, force, zero_contrib,
    guard_zero, strict, fma, dot_init, skip_below, block_desc, ftz,
    scale255_nan.  Returns (ok, out_bits, err, stats).
    """
    c = {
        "selective": False, "force": None, "zero_contrib": True,
        "guard_zero": False, "strict": True, "fma": False,
        "dot_init": F32_POS_ZERO, "skip_below": 0.0,
        "block_desc": False, "ftz": False, "scale255_nan": False,
    }
    if cfg:
        c.update(cfg)
    groups = len(a)
    if c["selective"] and c["strict"] and c["dot_init"] != 0:
        return False, None, "selective read refused: init not +0", {}
    total = F32_POS_ZERO
    stats = {"lanes": 0, "skipped": 0, "full_skip": 0, "replayed": 0}
    order = range(groups - 1, -1, -1) if c["block_desc"] else range(groups)
    for g in order:
        act = 0xFFFFFFFF
        if c["selective"]:
            act = (c["force"][g] if c["force"] is not None and g < len(c["force"]) else 0)
            for j in range(32):
                x = a[g][j]
                nz = (not is_zero(x)) if c["skip_below"] == 0 else not (
                    abs(float(bits_to_float(x))) < c["skip_below"]
                    if not is_nan(x) and not is_inf(x) else False
                )
                if nz:
                    act |= 1 << j
        if act == 0:
            stats["full_skip"] += 1
            stats["skipped"] += 32
            if c["zero_contrib"]:
                sa = e8m0_bits(sc_codes[g])
                zc = mul_exact(c["dot_init"], sa)
                total = add_exact(total, zc)
                if c["ftz"]:
                    total = me10_ftz(total)
            continue
        dot = c["dot_init"]
        nonzero_active = False
        for j in range(32):
            if not ((act >> j) & 1):
                stats["skipped"] += 1
                continue
            stats["lanes"] += 1
            x = a[g][j]
            w = e2m1_bits(weight_codes[g][j])
            if not is_zero(x):
                nonzero_active = True
            if c["fma"]:
                dot = fma_exact(x, w, dot)
            else:
                dot = add_exact(dot, mul_exact(x, w))
            if c["ftz"]:
                dot = me10_ftz(dot)
        if c["guard_zero"] and c["selective"] and is_zero(dot) and nonzero_active and act != 0xFFFFFFFF:
            stats["replayed"] += 1
            dot = c["dot_init"]
            for j in range(32):
                x = a[g][j]
                w = e2m1_bits(weight_codes[g][j])
                if c["fma"]:
                    dot = fma_exact(x, w, dot)
                else:
                    dot = add_exact(dot, mul_exact(x, w))
                if c["ftz"]:
                    dot = me10_ftz(dot)
        sa = e8m0_bits(sc_codes[g])
        sbyte = weight_scales[g] & 0xFF
        sb = e8m0_v8_bits(sbyte) if c["scale255_nan"] else e8m0_bits(sbyte)
        contrib = mul_exact(mul_exact(dot, sa), sb)
        if c["ftz"]:
            contrib = me10_ftz(contrib)
        total = add_exact(total, contrib)
        if c["ftz"]:
            total = me10_ftz(total)
    return True, total, "", stats


def actual_body(
    weight_codes, weight_scales, act, asc, masks, mode, K_live=None,
    policy="guard",
):
    """e224 w2.hip stage/finish for N=1 row, one slot.

    policy:
      guard     - actual source: skip !live until preserve_zero, then execute
      dense     - execute every lane (full read reference)
      noreplay  - ME10 no-replay rule in e224 arithmetic: execute only x != 0
      liveonly  - skip zero lanes regardless of guard (no preserve_zero)
    Returns dict(bits, bad, written, partial); bad bits shape=1, activity=2,
    scale=4, result=8.
    """
    G = len(weight_codes)
    if K_live is None:
        K_live = G * 32
    bad = 0
    partial = [0] * 8
    if G <= 0 or K_live <= (G - 1) * 32 or K_live > G * 32:
        return {"bits": None, "bad": 1, "written": False, "partial": partial}
    for wave in range(8):
        s = F32_POS_ZERO
        for g in range(wave, G, 8):
            sc = weight_scales[g]
            if (sc & 0xFF) == 255:
                bad |= 4
            ab = asc[g]
            if asc_bad_actual(ab):
                bad |= 4
            used = (K_live - 32 * g) if g == G - 1 else 32
            if used < 1 or used > 32:
                return {"bits": None, "bad": 1, "written": False, "partial": partial}
            mask = masks[g] & 0xFFFFFFFF
            used_mask = 0xFFFFFFFF if used == 32 else ((1 << used) - 1)
            if mask & (~used_mask & 0xFFFFFFFF):
                bad |= 2
            p = [F32_POS_ZERO] * 4
            preserve = False
            for j in range(32):
                x = act[g][j]
                mag = absbits(x)
                live = ((mask >> j) & 1) != 0
                if mag >= F32_POS_INF or (mag != 0 and ((not live) or j >= used)):
                    bad |= 2
                if mag != 0 and mag < FLUSH_T:
                    preserve = True
                if policy == "guard":
                    execute = live or preserve
                elif policy == "dense":
                    execute = True
                elif policy == "noreplay":
                    execute = (mag != 0)
                elif policy == "liveonly":
                    execute = live
                else:
                    raise ValueError("unknown policy")
                if not execute:
                    continue
                w = e2m1_bits(weight_codes[g][j])
                q = (j // 2) % 4
                p[q] = fma_mode(x, w, p[q], mode)
            v = add_mode(add_mode(p[0], p[1], mode), add_mode(p[2], p[3], mode), mode)
            ws = 0x00400000 if (sc & 0xFF) == 0 else ((sc & 0xFF) << 23)
            term = mul_mode(mul_mode(v, asc[g], mode), ws, mode)
            s = add_mode(s, term, mode)
        partial[wave] = s
    vfin = [add_mode(partial[i], partial[i + 4], mode) for i in range(4)]
    z = add_mode(add_mode(vfin[0], vfin[2], mode), add_mode(vfin[1], vfin[3], mode), mode)
    if absbits(z) >= F32_POS_INF:
        bad |= 8
        return {"bits": None, "bad": bad, "written": False, "partial": partial}
    return {"bits": z, "bad": bad, "written": True, "partial": partial}


def actual_full_read_reference(weight_codes, weight_scales, act, asc, K_live=None):
    """e224 full dense arithmetic with no mask and no guard, no validation."""
    G = len(weight_codes)
    if K_live is None:
        K_live = G * 32
    partial = [0] * 8
    for wave in range(8):
        s = F32_POS_ZERO
        for g in range(wave, G, 8):
            sc = weight_scales[g] & 0xFF
            p = [F32_POS_ZERO] * 4
            for j in range(32):
                w = e2m1_bits(weight_codes[g][j])
                q = (j // 2) % 4
                p[q] = fma_mode(act[g][j], w, p[q], 3)
            v = add_mode(add_mode(p[0], p[1], 3), add_mode(p[2], p[3], 3), 3)
            ws = 0x00400000 if sc == 0 else (sc << 23)
            term = mul_mode(mul_mode(v, asc[g], 3), ws, 3)
            s = add_mode(s, term, 3)
        partial[wave] = s
    vfin = [add_mode(partial[i], partial[i + 4], 3) for i in range(4)]
    z = add_mode(add_mode(vfin[0], vfin[2], 3), add_mode(vfin[1], vfin[3], 3), 3)
    return z


# ---------- slow Fraction reference used only by self-tests ----------

def frac_round_f32(sign, fr, allow_neg=True):
    """Slow Fraction reference; sign is ignored when fr != 0 and allow_neg."""
    return _fraction_to_f32_bits(fr if not (sign and fr > 0) else -fr)


def frac_add(a, b):
    if is_nan(a) or is_nan(b):
        return F32_QNAN
    if is_inf(a):
        return F32_QNAN if (is_inf(b) and signbit(a) != signbit(b)) else a
    if is_inf(b):
        return b
    if is_zero(a) and is_zero(b):
        return (signbit(a) & signbit(b)) << 31
    fr = f32_bits_to_fraction(a) + f32_bits_to_fraction(b)
    if fr == 0:
        return F32_POS_ZERO
    return _fraction_to_f32_bits(fr)


def frac_mul(a, b):
    if is_nan(a) or is_nan(b):
        return F32_QNAN
    sp = signbit(a) ^ signbit(b)
    if is_inf(a) or is_inf(b):
        if is_zero(a) or is_zero(b):
            return F32_QNAN
        return (sp << 31) | F32_POS_INF
    if is_zero(a) or is_zero(b):
        return sp << 31
    fr = f32_bits_to_fraction(a) * f32_bits_to_fraction(b)
    return _fraction_to_f32_bits(fr)


def frac_fma(a, b, c):
    if is_nan(a) or is_nan(b) or is_nan(c):
        return F32_QNAN
    sp = signbit(a) ^ signbit(b)
    if is_inf(a) or is_inf(b):
        if is_zero(a) or is_zero(b):
            return F32_QNAN
        if is_inf(c) and signbit(c) != sp:
            return F32_QNAN
        return c if is_inf(c) else ((sp << 31) | F32_POS_INF)
    if is_inf(c):
        return c
    fr = f32_bits_to_fraction(a) * f32_bits_to_fraction(b) + f32_bits_to_fraction(c)
    if fr == 0:
        if is_zero(a) or is_zero(b):
            if is_zero(c):
                return 0x80000000 if (sp == 1 and signbit(c) == 1) else 0
            return c
        return F32_POS_ZERO
    sign = 1 if fr < 0 else 0
    return _fraction_to_f32_bits(fr)
