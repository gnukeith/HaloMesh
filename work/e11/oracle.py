#!/usr/bin/env python3
"""Independent oracle for the E11 shared-contribution + residual operator.

Written from the official vLLM ML5 excerpts in cycle/public and from the
declared contract, with no shared code and no use of the E09 loader.  It
parses the safetensors container itself and re-derives every rank slice from
the published ownership rule instead of reading the native side's answer.

  oracle.py <scratch-dir> [--s255 reject|official-inf|v8-nan]
"""
import json
import math
import struct
import sys
from fractions import Fraction

ALT = None


def round_to_f32(fr):
    """Round an exact Fraction to the nearest IEEE binary32, ties to even."""
    if fr == 0:
        return 0.0
    sign = -1.0 if fr < 0 else 1.0
    fr = abs(fr)
    n, d = fr.numerator, fr.denominator
    e = n.bit_length() - d.bit_length()
    if Fraction(2) ** e > fr:
        e -= 1
    ulp_exp = max(e - 23, -149)
    scaled = fr / (Fraction(2) ** ulp_exp)
    m = scaled.numerator // scaled.denominator
    rem = scaled - m
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (m & 1)):
        m += 1
    val = float(m) * math.ldexp(1.0, ulp_exp)
    if val >= 2.0 ** 128:
        return sign * float("inf")
    return f32(sign * val)


def fma_f32(a, b, c):
    """Exactly rounded fp32 fused multiply-add."""
    if a != a or b != b or c != c or math.isinf(a) or math.isinf(b) or math.isinf(c):
        return f32(a * b + c)
    return round_to_f32(Fraction(a) * Fraction(b) + Fraction(c))

CLAMP = 16.0
TOPK = 3
RANKS = 3
TOKENS_E10 = 4
MAX_FORGET = None   # set from the published spec
EPS = None
ROUTED_SCALE = None


def f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def from_bits(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def expand(b):
    return from_bits((b & 0xFFFF) << 16)


def bf16_bits(f):
    u = bits(f)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF) >> 16


def sigmoid(x):
    return f32(1.0 / (1.0 + math.exp(-float(x))))


# ---------------------------------------------------------------- MXFP4 ----
def e2m1(code):
    ex = (code >> 1) & 3
    man = code & 1
    nonzero = ex > 0 or man > 0
    fexp = ex + 126 if nonzero else 0
    fman = man if ex > 0 else 0
    return from_bits(((code >> 3) << 31) | (fexp << 23) | (fman << 22))


def e8m0(s, policy):
    if s == 255:
        if policy == "reject":
            raise SystemExit("REJECT: E8M0 scale byte 255 with policy=reject")
        if policy == "v8-nan":
            return from_bits(0x7FC00000)
    return from_bits(0x00400000 if s == 0 else (s << 23))


def e4(u):
    ex = (u >> 3) & 15
    m = u & 7
    if (u & 127) == 127:
        return float("nan")
    v = math.ldexp(float(8 + m if ex else m), ex - 10 if ex else -9)
    return f32(-v if (u & 128) else v)


def exponent_of(x):
    e = math.frexp(x)[1] - 1
    return e + 127 + (1 if math.ldexp(1.0, e) < x else 0)


def nearest8(x):
    a = abs(x)
    lo, hi = 0, 126
    while lo < hi:
        mid = (lo + hi) // 2
        boundary = f32(e4(mid) + e4(mid + 1)) * 0.5
        if a > boundary or (a == boundary and (mid & 1)):
            lo = mid + 1
        else:
            hi = mid
    return lo | (128 if math.copysign(1.0, x) < 0 else 0)


def dequant(rows, cols, data, scales, policy):
    blocks = cols // 32
    out = [0] * (rows * cols)
    for r in range(rows):
        for b in range(blocks):
            sf = e8m0(scales[r * blocks + b], policy)
            for j in range(16):
                packed = data[r * (cols // 2) + b * 16 + j]
                out[r * cols + b * 32 + 2 * j] = bf16_bits(f32(e2m1(packed & 0xF) * sf))
                out[r * cols + b * 32 + 2 * j + 1] = bf16_bits(f32(e2m1(packed >> 4) * sf))
    return out


def project(x, rows, cols, data, scales, n, k, policy):
    """Declared contract: MXFP4 weights x E4M3 activations, 32-element blocks."""
    m = len(x) // k
    sa = [0.0] * (m * k // 32)
    a = [0.0] * (m * k)
    for i in range(len(sa)):
        peak = 1e-4
        for j in range(32):
            peak = max(peak, abs(expand(x[32 * i + j])))
        sa[i] = e8m0(exponent_of(f32(peak / 448.0)), "official-inf")
        for j in range(32):
            a[i * 32 + j] = e4(nearest8(f32(expand(x[i * 32 + j]) / sa[i])))
    b = [0.0] * (n * k)
    for i in range(n * k):
        b[i] = e2m1((data[i // 2] >> (4 * (i % 2))) & 0xF)
    sb = [e8m0(s, policy) for s in scales]
    wb = cols // 32
    y = [0.0] * (m * n)
    for row in range(m):
        for col in range(n):
            total = 0.0
            for z in range(0, k, 32):
                dot = 0.0
                for j in range(32):
                    dot = f32(dot + f32(a[row * k + z + j] * b[col * k + z + j]))
                total = f32(total + f32(f32(dot * sa[(row * k + z) // 32]) *
                                        sb[col * wb + z // 32]))
            y[row * n + col] = total
    return y


def clamped_relu2_routed(a):
    """Routed activation: the clamp is rounded to bf16 before relu and square."""
    c = f32(float(CLAMP) * math.tanh(float(a) / float(CLAMP)))
    r = expand(bf16_bits(c))
    if not (r > 0.0):
        r = r if r != r else 0.0
    return bf16_bits(f32(r * r))


def shared_act(x):
    """Shared activation: official triton kernel, fp32 until the store."""
    inv = float(f32(1.0 / CLAMP))
    c = f32(float(CLAMP) * math.tanh(float(x) * inv))
    r = c
    if not (r > 0.0):
        r = r if r != r else 0.0
    return bf16_bits(f32(r * r))


def route(logits, bias, experts):
    keys = []
    for e in range(experts):
        k = f32(logits[e] + bias[e])
        if k != k:
            k = float("inf")
        keys.append(k)
    order = sorted(range(experts), key=lambda e: (-keys[e], e))
    ids = order[:TOPK]
    w = [sigmoid(logits[i]) for i in ids]
    s = 0.0
    for v in w:
        s = f32(s + v)
    return ids, [f32(f32(v / s) * ROUTED_SCALE) for v in w]


# ------------------------------------------------------------- container ---
def read_safetensors(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    hlen = struct.unpack_from("<Q", blob, 0)[0]
    head = json.loads(blob[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out = {}
    for name, info in head.items():
        if name == "__metadata__":
            continue
        lo, hi = info["data_offsets"]
        out[name] = (info["dtype"], info["shape"], blob[base + lo:base + hi])
    return out


def split_units(units, ranks):
    """E09's declared rule: contiguous blocks, remainder to the low ranks."""
    base, rem = units // ranks, units % ranks
    out, cursor = [], 0
    for r in range(ranks):
        n = base + (1 if r < rem else 0)
        out.append((cursor, n))
        cursor += n
    return out


def rms_norm(x, w, n):
    v = 0.0
    for f in x:
        v = f32(v + f32(f * f))
    v = f32(v / float(n))
    r = f32(1.0 / math.sqrt(float(v) + float(EPS)))
    if ALT == "normbf16":
        return [bf16_bits(f32(expand(bf16_bits(f32(f * r))) * w[i])) for i, f in enumerate(x)]
    return [bf16_bits(f32(f32(f * r) * w[i])) for i, f in enumerate(x)]


def main():
    d = sys.argv[1]
    global ALT
    policy = "reject"
    if "--s255" in sys.argv:
        policy = sys.argv[sys.argv.index("--s255") + 1]
    if "--alt" in sys.argv:
        ALT = sys.argv[sys.argv.index("--alt") + 1]
    spec = json.load(open(d + "/mini_params.json"))
    global MAX_FORGET, EPS, ROUTED_SCALE
    MAX_FORGET = f32(spec["residual"]["wide_residual"]["retention"]["max_forget"])
    EPS = f32(spec["norm_eps"])
    ROUTED_SCALE = f32(spec["moe"]["routed_scale"])
    D = spec["dim"]
    R = spec["residual"]["wide_residual"]["num_residuals"]
    E = spec["moe"]["num_experts"]
    LAT = spec["moe"]["expert_latent_dim"]
    INTER = spec["moe"]["expert_hidden_dim"]

    st = read_safetensors(d + "/mini.safetensors")
    with open(d + "/inputs.bin", "rb") as fh:
        raw = fh.read()
    assert raw[:4] == b"E11I"
    tokens, latent, experts, dim, residuals = struct.unpack_from("<IIIII", raw, 4)
    off = 24
    x = list(struct.unpack_from("<%dH" % (tokens * latent), raw, off))
    off += 2 * tokens * latent
    logits = list(struct.unpack_from("<%df" % (tokens * experts), raw, off))
    off += 4 * tokens * experts
    streams = list(struct.unpack_from("<%dH" % (tokens * residuals * dim), raw, off))
    assert (dim, residuals, latent, experts) == (D, R, LAT, E)

    bias_name = [n for n in st if n.endswith("router_biases")][0]
    bias = list(struct.unpack("<%df" % E, st[bias_name][2]))

    w1, w2 = [], []
    for e in range(E):
        n1 = "layers.0.experts.%d.w1.weight" % e
        s1 = "layers.0.experts.%d.w1.weight_scale" % e
        n2 = "layers.0.experts.%d.w2.weight" % e
        s2 = "layers.0.experts.%d.w2.weight_scale" % e
        w1.append((st[n1][1][0], st[n1][1][1] * 2, st[n1][2], st[s1][2]))
        w2.append((st[n2][1][0], st[n2][1][1] * 2, st[n2][2], st[s2][2]))

    own = split_units(E, RANKS)
    owner = {}
    for r, (start, n) in enumerate(own):
        for e in range(start, start + n):
            owner[e] = r

    dq = bytearray()
    for e in range(E):
        for (rows, cols, data, scales) in (w1[e], w2[e]):
            for v in dequant(rows, cols, data, scales, "official-inf"):
                dq += struct.pack("<H", v)
    if ALT is None:
        with open(d + "/oracle_e10_dequant.bin", "wb") as fh:
            fh.write(dq)

    # ---- routed path ------------------------------------------------------
    route_txt, out = [], bytearray()
    ys, ybs, routes = [], [], []
    for t in range(tokens):
        ids, weights = route(logits[t * E:(t + 1) * E], bias, E)
        routes.append(ids)
        partial = [[0.0] * LAT for _ in range(RANKS)]
        for slot in range(TOPK):
            e = ids[slot]
            rows1, cols1, d1, s1 = w1[e]
            rows2, cols2, d2, s2 = w2[e]
            xt = x[t * LAT:(t + 1) * LAT]
            a = project(xt, rows1, cols1, d1, s1, rows1, cols1, policy)
            mid = [clamped_relu2_routed(a[i]) for i in range(rows1)]
            if ALT == "routebefore":
                mid = [bf16_bits(f32(weights[slot] * expand(m))) for m in mid]
            b = project(mid, rows2, cols2, d2, s2, rows2, cols2, policy)
            r = owner[e]
            for k in range(LAT):
                if ALT == "routebefore":
                    partial[r][k] = f32(partial[r][k] + expand(bf16_bits(b[k])))
                else:
                    partial[r][k] = f32(partial[r][k] + f32(weights[slot] * expand(bf16_bits(b[k]))))
        y = [0.0] * LAT
        for r in range(RANKS):
            for k in range(LAT):
                y[k] = f32(y[k] + partial[r][k])
        yb = [bf16_bits(v) for v in y]
        ys.append(y)
        ybs.append(yb)
        if t < TOKENS_E10:
            route_txt.append("ids %d %s" % (t, " ".join(str(i) for i in ids)))
            route_txt.append("w %d %s" % (t, " ".join("%08x" % bits(v) for v in weights)))
            for v in y:
                out += struct.pack("<f", v)
            for v in yb:
                out += struct.pack("<H", v)
    if ALT is None:
        with open(d + "/oracle_e10_route.txt", "w") as fh:
            fh.write("\n".join(route_txt) + "\n")
        with open(d + "/oracle_e10_out.bin", "wb") as fh:
            fh.write(out)

    # ---- epilogue ---------------------------------------------------------
    def vec(name):
        return [expand(v) for v in struct.unpack("<%dH" % (len(st[name][2]) // 2), st[name][2])]

    ffn_norm = vec("layers.0.ffn_norm.weight")
    lat_norm = vec("layers.0.routed_expert_norm.weight")
    read_logit = vec("layers.0.ffn_connection.reader.read_logit")
    write_logit = vec("layers.0.ffn_connection.writer.write_logit")
    ret_logit = vec("layers.0.ffn_connection.writer.discount.retention_logit")

    w1s = split_units(INTER, RANKS)   # row split over the intermediate
    w2s = split_units(INTER, RANKS)   # column split over the intermediate
    ups = split_units(D, RANKS)       # row split over the output width
    sw1 = st["layers.0.shared_experts.w1.weight"][2]
    sw2 = st["layers.0.shared_experts.w2.weight"][2]
    sup = st["layers.0.routed_expert_up_proj.weight"][2]

    def w1_at(i, k):
        return expand(struct.unpack_from("<H", sw1, (i * D + k) * 2)[0])

    def w2_at(j, k):
        return expand(struct.unpack_from("<H", sw2, (j * INTER + k) * 2)[0])

    def up_at(j, k):
        return expand(struct.unpack_from("<H", sup, (j * LAT + k) * 2)[0])

    desc = ["oracle slices (re-derived from the published ownership rule)"]
    for r in range(RANKS):
        desc.append("rank %d: w1 rows [%d,%d) w2 cols [%d,%d) up rows [%d,%d)" %
                    (r, w1s[r][0], w1s[r][0] + w1s[r][1], w2s[r][0], w2s[r][0] + w2s[r][1],
                     ups[r][0], ups[r][0] + ups[r][1]))
    with open(d + "/oracle_desc.txt", "w") as fh:
        fh.write("\n".join(desc) + "\n")

    wf = [f32(2.0 * sigmoid(v)) for v in write_logit]
    rf = [f32(1.0 - f32(MAX_FORGET * sigmoid(-v))) for v in ret_logit]
    rd = [sigmoid(v) for v in read_logit]

    epi = bytearray()
    for t in range(tokens):
        mix = [0.0] * D
        for s in range(R):
            f = expand(bf16_bits(rd[s]))
            for j in range(D):
                mix[j] = f32(mix[j] + f32(f * expand(streams[(t * R + s) * D + j])))
        mixb = [expand(bf16_bits(v)) for v in mix]
        ffn = rms_norm(mixb, ffn_norm, D)

        pre = [0] * INTER
        for r in range(RANKS):
            start, n = w1s[r]
            for i in range(n):
                acc = 0.0
                for k in range(D):
                    acc = f32(acc + f32(expand(ffn[k]) * w1_at(start + i, k)))
                pre[start + i] = bf16_bits(acc)
        mid = [shared_act(expand(v)) for v in pre]

        part = [[0.0] * D for _ in range(RANKS)]
        for r in range(RANKS):
            start, n = w2s[r]
            for j in range(D):
                acc = 0.0
                for k in range(n):
                    acc = f32(acc + f32(expand(mid[start + k]) * w2_at(j, start + k)))
                part[r][j] = acc
        shared_b = []
        for j in range(D):
            if ALT == "arbf16":
                p0 = expand(bf16_bits(part[0][j]))
                p1 = expand(bf16_bits(part[1][j]))
                p2 = expand(bf16_bits(part[2][j]))
                y = expand(bf16_bits(expand(bf16_bits(f32(p0 + p1))) + p2))
            else:
                y = f32(f32(part[0][j] + part[1][j]) + part[2][j])
            shared_b.append(bf16_bits(y))

        latn = rms_norm([expand(v) for v in ybs[t]], lat_norm, LAT)
        routed_b = [0] * D
        for r in range(RANKS):
            start, n = ups[r]
            for j in range(n):
                acc = 0.0
                for k in range(LAT):
                    acc = f32(acc + f32(expand(latn[k]) * up_at(start + j, k)))
                routed_b[start + j] = bf16_bits(acc)

        combf = [f32(expand(routed_b[j]) + expand(shared_b[j])) for j in range(D)]
        comb = [bf16_bits(v) for v in combf]
        ns = []
        for s in range(R):
            if ALT == "fused":
                w, rr = wf[s], rf[s]
            else:
                w = expand(bf16_bits(wf[s]))
                rr = expand(bf16_bits(rf[s]))
            for j in range(D):
                xv = expand(streams[(t * R + s) * D + j])
                if ALT == "fused":
                    ns.append(bf16_bits(fma_f32(combf[j], w, f32(xv * rr))))
                else:
                    keep = expand(bf16_bits(f32(xv * rr)))
                    add = expand(bf16_bits(f32(expand(comb[j]) * w)))
                    ns.append(bf16_bits(f32(keep + add)))
        for arr in (ffn, mid, shared_b, routed_b, comb, ns):
            for v in arr:
                epi += struct.pack("<H", v)
    name = "oracle_alt_%s.bin" % ALT if ALT else "oracle_epi.bin"
    with open(d + "/" + name, "wb") as fh:
        fh.write(epi)
    print("oracle wrote %s (%d bytes)" % (name, len(epi)))


if __name__ == "__main__":
    main()
