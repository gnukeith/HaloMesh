"""Check the c06 assumption-2 claim: legacy vs v2 multiply association.

Legacy dense kernel: sum += ((float(d) * .25f) * qs) * ks
v2 16-row kernel:    qs_folded = qs * .25f; sum += (float(d) * qs_folded) * ks
E8M0 scales are powers of two; .25f is an exact power of two. Check modeled
FP32 bit equality across all finite e8m0 scale pairs for representative signed
IU8 WMMA dot subtotals (845,325 products). NaN payload propagation is
hardware-specific and not claimed bit-identical.
"""
from math import isfinite
from struct import pack, unpack

F32_MAX = 3.4028234663852886e38


def f32(x):
    if isfinite(x) and x > F32_MAX:
        return float("inf")
    if isfinite(x) and x < -F32_MAX:
        return float("-inf")
    return unpack("f", pack("f", x))[0]


def bits(x):
    return unpack("I", pack("f", x))[0]


def scale(s):
    u = 0x7FC00000 if s == 255 else (s << 23 if s else 0x00400000)
    return unpack("f", pack("I", u))[0]


def mul(a, b):
    return f32(a * b)


def check():
    # WMMA signed IU8 16x16x16 sum <= 16*127*127; two accumulate into d.
    ds = [0, 1, -1, 3, -3, 127, -127, 16384, -16384, 258064, -258064,
          516128, -516128]
    scales = [scale(s) for s in range(256)]
    pairs = 0
    for s in range(255):
        qs = scales[s]
        folded = mul(qs, 0.25)
        # .25 scaling is exact for every finite e8m0 scale.
        assert bits(mul(folded, 4.0)) == bits(qs), s
        for k in range(255):
            ks = scales[k]
            for d in ds:
                legacy = mul(mul(mul(f32(float(d)), 0.25), qs), ks)
                v2 = mul(mul(f32(float(d)), folded), ks)
                assert bits(legacy) == bits(v2), (s, k, d, legacy, v2)
                pairs += 1
    return pairs


if __name__ == "__main__":
    assert __debug__
    n = check()
    print("PASS association model: %d scale pairs x d values bit-identical "
          "(finite e8m0; NaN payloads excluded)" % n)
