#!/usr/bin/env python3
"""Independent Python oracle for D304 row0 projection + conv channel 0 witnesses."""
import math
import struct
import sys

D = 5632
TAPS = 4


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_val(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf16_rne(x):
    u = f32_bits(x)
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF):
        return (u >> 16) | 0x0040
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_trunc(x):
    return (f32_bits(x) >> 16) & 0xFFFF


def proj_row0(w, x, tile):
    acc = f32(0.0)
    if tile == 0:
        for j in range(D):
            acc = f32(acc + f32(w[j] * x[j]))
    else:
        for j0 in range(0, D, tile):
            part = f32(0.0)
            for j in range(j0, min(D, j0 + tile)):
                part = f32(part + f32(w[j] * x[j]))
            acc = f32(acc + part)
    return acc


def conv0(past, cur, taps):
    u = f32(0.0)
    for t in range(3):
        u = f32(u + f32(past[t] * taps[t]))
    u = f32(u + f32(cur * taps[3]))
    sig = f32(1.0 / (1.0 + math.exp(-u)))
    silu = f32(u * sig)
    return u, silu, bf16_rne(silu)


def main():
    if len(sys.argv) != 3:
        print("usage: oracle.py oracle_inputs.bin oracle_expected.txt")
        return 2
    with open(sys.argv[1], "rb") as f:
        blob = f.read()
    if len(blob) < 8 + 8 + 2 * TAPS + 2 * D * 3:
        print("ORACLE FAIL short fixture")
        return 1
    magic, d, t, t0, t1, t2, t3 = struct.unpack_from("<8sII4H", blob, 0)
    if magic != b"D304ORCL" or d != D or t != 2:
        print("ORACLE FAIL header", magic, d, t)
        return 1
    taps = [bf16_val(v) for v in (t0, t1, t2, t3)]
    off = 8 + 8 + 2 * TAPS
    xs = []
    for _ in range(t):
        xs.append([bf16_val(v) for v in struct.unpack_from("<%dH" % D, blob, off)])
        off += 2 * D
    w = [bf16_val(v) for v in struct.unpack_from("<%dH" % D, blob, off)]

    got = {}
    for ti in range(t):
        s = proj_row0(w, xs[ti], 0)
        p = proj_row0(w, xs[ti], 512)
        got[f"t{ti}_row0_serial_fp"] = f"{f32_bits(s):08x}"
        got[f"t{ti}_row0_serial_bf"] = f"{bf16_rne(s):04x}"
        got[f"t{ti}_row0_tiled512_fp"] = f"{f32_bits(p):08x}"
        got[f"t{ti}_row0_tiled512_bf"] = f"{bf16_rne(p):04x}"
        if ti == 0:
            got["t0_row0_trunc_bf"] = f"{bf16_trunc(s):04x}"
    x0_row0 = bf16_val(bf16_rne(proj_row0(w, xs[0], 0)))
    x1_row0 = bf16_val(bf16_rne(proj_row0(w, xs[1], 0)))
    c0 = conv0([0.0, 0.0, 0.0], x0_row0, taps)
    c1 = conv0([0.0, 0.0, x0_row0], x1_row0, taps)
    for name, c in (("t0_conv0", c0), ("t1_conv0", c1)):
        got[name + "_u"] = f"{f32_bits(c[0]):08x}"
        got[name + "_silu"] = f"{f32_bits(c[1]):08x}"
        got[name + "_narrow"] = f"{c[2]:04x}"

    exp = {}
    with open(sys.argv[2], "r", encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            k, v = line.split("=", 1)
            exp[k] = v

    checks = 0
    fails = 0
    for k, v in exp.items():
        checks += 1
        if got.get(k) != v:
            fails += 1
            print(f"ORACLE_MISMATCH {k} expected={v} got={got.get(k)}")
    print(f"ORACLE {'PASS' if fails == 0 else 'FAIL'} checks={checks} failures={fails}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
