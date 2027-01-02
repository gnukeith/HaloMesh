#!/usr/bin/env python3
"""Independent oracle for the E10 routed-expert step.

Written from the official vLLM ML5 excerpts in cycle/public and from the
declared GEMM contract, with no shared code and no use of the E09 loader.
It parses the safetensors container itself and re-derives expert ownership
from the published rule instead of reading the native side's answer.
"""
import json
import math
import struct
import sys

CLAMP = 16.0
TOPK = 3
RANKS = 3


def f32(x):
    """Round a Python float to IEEE binary32, round-to-nearest-even."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


ROUTED_SCALE = f32(3.16)   # the published value is an fp32 constant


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


def e2m1(code):
    """Official _e2m1_to_f32 bit construction."""
    ex = (code >> 1) & 3
    man = code & 1
    nonzero = ex > 0 or man > 0
    fexp = ex + 126 if nonzero else 0
    fman = man if ex > 0 else 0
    return from_bits(((code >> 3) << 31) | (fexp << 23) | (fman << 22))


def e8m0(s):
    """Official dequant scale: 0 -> 2^-127, otherwise 2^(s-127); 255 -> +inf."""
    return from_bits(0x00400000 if s == 0 else (s << 23))


def e4(u):
    ex = (u >> 3) & 15
    m = u & 7
    if (u & 127) == 127:
        return float("nan")
    v = math.ldexp(float(8 + m if ex else m), ex - 10 if ex else -9)
    return f32(-v if (u & 128) else v)


def ilogb(x):
    """C ilogb for positive normal x: frexp gives x = m * 2**e with 0.5 <= m < 1."""
    return math.frexp(x)[1] - 1


def exponent_of(x):
    e = ilogb(x)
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


def dequant(rows, cols, data, scales):
    """Official dequant_routed_mxfp4: bf16 out, low nibble first."""
    blocks = cols // 32
    out = [0] * (rows * cols)
    for r in range(rows):
        for b in range(blocks):
            sf = e8m0(scales[r * blocks + b])
            for j in range(16):
                packed = data[r * (cols // 2) + b * 16 + j]
                out[r * cols + b * 32 + 2 * j] = bf16_bits(f32(e2m1(packed & 0xF) * sf))
                out[r * cols + b * 32 + 2 * j + 1] = bf16_bits(f32(e2m1(packed >> 4) * sf))
    return out


def project(x, rows, cols, data, scales, n, k):
    """Declared contract: v8 reference.hpp::project, MXFP4 weights x E4M3 acts."""
    m = len(x) // k
    sa = [0.0] * (m * k // 32)
    a = [0.0] * (m * k)
    for i in range(len(sa)):
        peak = 1e-4
        for j in range(32):
            peak = max(peak, abs(expand(x[32 * i + j])))
        sa[i] = e8m0(exponent_of(f32(peak / 448.0)))
        for j in range(32):
            a[i * 32 + j] = e4(nearest8(f32(expand(x[i * 32 + j]) / sa[i])))
    b = [0.0] * (n * k)
    for i in range(n * k):
        b[i] = e2m1((data[i // 2] >> (4 * (i % 2))) & 0xF)
    sb = [e8m0(s) for s in scales]
    wb = cols // 32
    y = [0.0] * (m * n)
    for row in range(m):
        for col in range(n):
            total = 0.0
            for z in range(0, k, 32):
                dot = 0.0
                for j in range(32):
                    dot = f32(dot + f32(a[row * k + z + j] * b[col * k + z + j]))
                total = f32(total + f32(f32(dot * sa[(row * k + z) // 32]) * sb[col * wb + z // 32]))
            y[row * n + col] = total
    return y


def clamped_relu2(a, clamp):
    """Official torch clamped_relu2: bf16 rounding point before relu and square."""
    c = f32(float(clamp) * math.tanh(float(a) / float(clamp)))
    r = expand(bf16_bits(c))
    if not (r > 0.0):
        r = r if r != r else 0.0
    return bf16_bits(f32(r * r))


def route(logits, bias, experts, topk, routed_scale):
    """Official sigmoid_bias_routing, logit-space bias, lower id wins ties."""
    keys = []
    for e in range(experts):
        k = f32(logits[e] + bias[e])
        if k != k:
            k = float("inf")
        keys.append(k)
    order = sorted(range(experts), key=lambda e: (-keys[e], e))
    ids = order[:topk]
    w = [f32(1.0 / (1.0 + math.exp(-float(logits[i])))) for i in ids]
    s = 0.0
    for v in w:
        s = f32(s + v)
    return ids, [f32(f32(v / s) * routed_scale) for v in w]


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


def owner_of(expert, experts, ranks):
    base, rem = experts // ranks, experts % ranks
    cursor = 0
    for r in range(ranks):
        n = base + (1 if r < rem else 0)
        if cursor <= expert < cursor + n:
            return r
        cursor += n
    raise ValueError("expert has no owner")


def main():
    d = sys.argv[1]
    st = read_safetensors(d + "/mini.safetensors")
    with open(d + "/inputs.bin", "rb") as fh:
        raw = fh.read()
    assert raw[:4] == b"E10I"
    tokens, latent, experts = struct.unpack_from("<III", raw, 4)
    off = 16
    x = list(struct.unpack_from("<%dH" % (tokens * latent), raw, off))
    off += 2 * tokens * latent
    logits = list(struct.unpack_from("<%df" % (tokens * experts), raw, off))

    bias_name = [n for n in st if n.endswith("router_biases")][0]
    bias = list(struct.unpack("<%df" % experts, st[bias_name][2]))

    w1, w2 = [], []
    for e in range(experts):
        n1 = "layers.0.experts.%d.w1.weight" % e
        s1 = "layers.0.experts.%d.w1.weight_scale" % e
        n2 = "layers.0.experts.%d.w2.weight" % e
        s2 = "layers.0.experts.%d.w2.weight_scale" % e
        inter = st[n1][1][0]
        w1.append((st[n1][1][0], st[n1][1][1] * 2, st[n1][2], st[s1][2]))
        w2.append((st[n2][1][0], st[n2][1][1] * 2, st[n2][2], st[s2][2]))
        assert inter == st[n2][1][1] * 2

    dq = bytearray()
    for e in range(experts):
        for (rows, cols, data, scales) in (w1[e], w2[e]):
            for v in dequant(rows, cols, data, scales):
                dq += struct.pack("<H", v)
    with open(d + "/oracle_dequant.bin", "wb") as fh:
        fh.write(dq)

    route_txt = []
    out = bytearray()
    for t in range(tokens):
        ids, weights = route(logits[t * experts:(t + 1) * experts], bias, experts, TOPK, ROUTED_SCALE)
        route_txt.append("ids %d %s" % (t, " ".join(str(i) for i in ids)))
        route_txt.append("w %d %s" % (t, " ".join("%08x" % bits(v) for v in weights)))
        partial = [[0.0] * latent for _ in range(RANKS)]
        for slot in range(TOPK):
            e = ids[slot]
            rows1, cols1, d1, s1 = w1[e]
            rows2, cols2, d2, s2 = w2[e]
            xt = x[t * latent:(t + 1) * latent]
            a = project(xt, rows1, cols1, d1, s1, rows1, cols1)
            mid = [clamped_relu2(a[i], CLAMP) for i in range(rows1)]
            b = project(mid, rows2, cols2, d2, s2, rows2, cols2)
            r = owner_of(e, experts, RANKS)
            for k in range(latent):
                partial[r][k] = f32(partial[r][k] + f32(weights[slot] * expand(bf16_bits(b[k]))))
        y = [0.0] * latent
        for r in range(RANKS):
            for k in range(latent):
                y[k] = f32(y[k] + partial[r][k])
        for v in y:
            out += struct.pack("<f", v)
        for v in y:
            out += struct.pack("<H", bf16_bits(v))
    with open(d + "/oracle_route.txt", "w") as fh:
        fh.write("\n".join(route_txt) + "\n")
    with open(d + "/oracle_out.bin", "wb") as fh:
        fh.write(out)
    print("oracle wrote dequant %d bytes, out %d bytes" % (len(dq), len(out)))


if __name__ == "__main__":
    main()
