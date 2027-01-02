#!/usr/bin/env python3
"""D206 independent cross-check: parse observed.txt from d206.cpp and recompute
witness / mutation / extreme-table rows with Q/d184/oracle.py's exact integer
FP32 primitives (different code path from C++ host float + wrappers)."""
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OBS = HERE / "observed.txt"


def load_oracle(qroot):
    sys.path.insert(0, str(qroot / "d184"))
    import oracle as o  # noqa: E402
    return o


def e4m3_decode_bits(code):
    sign = ((code & 0x80) << 24) & 0xffffffff
    m = code & 0x7f
    if m == 0x7f:
        return 0x7fc00000
    if m == 0:
        return sign
    ex, man = (m >> 3) & 0xf, m & 7
    if ex == 0:
        h = 2 if man >= 4 else (1 if man >= 2 else 0)
        ef = 127 - 9 + h
        frac = (man << (23 - h)) & 0x7fffff
        return sign | (ef << 23) | frac
    return sign | ((ex + 120) << 23) | (man << 20)


def e2m1(code):
    return [0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
            0x40000000, 0x40400000, 0x40800000, 0x40C00000,
            0x80000000, 0xBF000000, 0xBF800000, 0xBFC00000,
            0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000][code & 15]


def bits_f(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f_bits(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xffffffff))[0]


def mk_group(wc, ws, x, asc, active, force=0):
    return {"wc": list(wc), "ws": ws, "x": list(x), "asc": asc, "active": active, "force": force}


def run(o, gs, K_live, mode, pol, fold):
    G = len(gs)
    bad = 0
    part = []
    for wave in range(8):
        s = 0
        for g in range(wave, G, 8):
            q = gs[g]
            if (q["ws"] & 0xff) == 255:
                bad |= 4
            ab = 0x00400000 if q["asc"] == 0 else (q["asc"] << 23)
            if o.asc_bad_actual(ab):
                bad |= 4
            used = (K_live - 32 * g) if g == G - 1 else 32
            mask = (q["active"] | q["force"]) & 0xffffffff
            um = 0xffffffff if used == 32 else ((1 << used) - 1)
            if mask & (~um & 0xffffffff):
                bad |= 2
            asc_b = 0x00400000 if q["asc"] == 0 else (q["asc"] << 23)
            ws_b = 0x00400000 if q["ws"] == 0 else (q["ws"] << 23)
            p = [0, 0, 0, 0]
            preserve = False
            for j in range(32):
                xb = q["x"][j]
                if fold == 0:
                    xop = xb
                elif fold == 1:
                    xop = o.mul_mode(xb, asc_b, mode)
                else:
                    xop = o.mul_mode(o.mul_mode(xb, asc_b, mode), ws_b, mode)
                mag = xb & 0x7fffffff
                live = ((mask >> j) & 1) != 0
                if mag >= 0x7f800000 or (mag != 0 and ((not live) or j >= used)):
                    bad |= 2
                omag = xop & 0x7fffffff
                if fold == 0:
                    if mag != 0 and mag < (25 << 23):
                        preserve = True
                else:
                    if omag != 0 and omag < (25 << 23):
                        preserve = True
                if pol == "dense":
                    ex = True
                elif pol == "guard":
                    ex = live or preserve
                elif pol == "noreplay":
                    ex = (omag != 0) or (((q["force"] >> j) & 1) != 0)
                else:
                    ex = live
                if not ex:
                    continue
                qq = (j // 2) % 4
                p[qq] = o.fma_mode(xop, e2m1(q["wc"][j]), p[qq], mode)
            v = o.add_mode(o.add_mode(p[0], p[1], mode), o.add_mode(p[2], p[3], mode), mode)
            if fold == 0:
                term = o.mul_mode(o.mul_mode(v, asc_b, mode), ws_b, mode)
            elif fold == 1:
                term = o.mul_mode(v, ws_b, mode)
            else:
                term = v
            s = o.add_mode(s, term, mode)
        part.append(s)
    v = [o.add_mode(part[i], part[i + 4], mode) for i in range(4)]
    z = o.add_mode(o.add_mode(v[0], v[2], mode), o.add_mode(v[1], v[3], mode), mode)
    if (z & 0x7fffffff) >= 0x7f800000:
        bad |= 8
        written = False
    else:
        written = True
    return {"bits": z, "bad": bad, "written": written, "part": part}


def d184_raw():
    gs = [mk_group([0] * 32, 127, [0] * 32, 127, 0) for _ in range(17)]
    for w in range(8):
        gs[w]["x"][0] = 0x00800000
        gs[w]["wc"][0] = 11
        gs[w]["active"] = 1
        gs[w + 8]["x"][0] = 0x00800000
        gs[w + 8]["wc"][0] = 2
        gs[w + 8]["active"] = 1
    g = gs[16]
    g["active"] = 0x55
    for q in range(4):
        g["x"][2 * q] = 0x00800000
        g["wc"][2 * q] = 9
    g["wc"][1] = 2
    for j in range(3, 32):
        if j % 2 == 1 or j >= 8:
            g["wc"][j] = 8
    return gs


def mapped():
    gs = [mk_group([0] * 32, 64, [0] * 32, 64, 0) for _ in range(17)]
    x1 = e4m3_decode_bits(56)
    for w in range(8):
        gs[w]["x"][0] = x1; gs[w]["wc"][0] = 11; gs[w]["active"] = 1
        gs[w + 8]["x"][0] = x1; gs[w + 8]["wc"][0] = 2; gs[w + 8]["active"] = 1
    # 0.5 encode code: 8*2^-4=0.5 -> ex=6? (8)*2^(6-10)=0.5 => code 48
    assert e4m3_decode_bits(48) == 0x3f000000
    gs[16]["x"][0] = e4m3_decode_bits(48); gs[16]["wc"][0] = 2; gs[16]["active"] = 1
    return gs


def fold_witness(ac, wc):
    gs = [mk_group([0] * 32, wc, [0] * 32, ac, 0) for _ in range(17)]
    x9 = e4m3_decode_bits(1)
    for w in range(8):
        gs[w]["x"][0] = x9; gs[w]["wc"][0] = 11; gs[w]["active"] = 1
        gs[w + 8]["x"][0] = x9; gs[w + 8]["wc"][0] = 2; gs[w + 8]["active"] = 1
    g = gs[16]
    g["active"] = 0x55
    for q in range(4):
        g["x"][2 * q] = x9; g["wc"][2 * q] = 9
    g["wc"][1] = 2
    for j in range(3, 32):
        if j % 2 == 1 or j >= 8:
            g["wc"][j] = 8
    return gs


def expect(lines, exact):
    if exact not in lines:
        raise SystemExit(f"MISMATCH missing line:\n  {exact}")


def main():
    qroot = Path(sys.argv[1])
    o = load_oracle(qroot)
    lines = [l.rstrip("\n") for l in OBS.read_text().splitlines()]
    checks = 0

    # 1. D184 raw
    w = d184_raw()
    for m in range(4):
        d = run(o, w, 544, m, "dense", 0)
        gd = run(o, w, 544, m, "guard", 0)
        n = run(o, w, 544, m, "noreplay", 0)
        expect(lines, f"D184_RAW mode={m} dense={d['bits']:08x}/{d['bad']} guard={gd['bits']:08x}/{gd['bad']} "
                      f"noreplay={n['bits']:08x}/{n['bad']} part0={d['part'][0]:08x} p1={d['part'][1]:08x}")
        checks += 1

    # 2. MAPPED
    mp = mapped()
    for m in range(4):
        d = run(o, mp, 544, m, "dense", 0)
        gd = run(o, mp, 544, m, "guard", 0)
        n = run(o, mp, 544, m, "noreplay", 0)
        expect(lines, f"MAPPED mode={m} legal=1 dense={d['bits']:08x}/{d['bad']} guard={gd['bits']:08x}/{gd['bad']} "
                      f"noreplay={n['bits']:08x}/{n['bad']} part0={d['part'][0]:08x} p1={d['part'][1]:08x} p4={d['part'][4]:08x}")
        checks += 1

    # 3. mutation fold asc / fold both
    for fold, name in ((1, "FOLD_ASC"), (2, "FOLD_BOTH")):
        mw = fold_witness(10, 127)
        mism = []
        for m in range(4):
            d = run(o, mw, 544, m, "dense", fold)
            gd = run(o, mw, 544, m, "guard", fold)
            n = run(o, mw, 544, m, "noreplay", fold)
            mism.append(1 if d["bits"] != n["bits"] else 0)
            expect(lines, f"MUT_{name} mode={m} legal=1 dense={d['bits']:08x}/{d['bad']} guard={gd['bits']:08x}/{gd['bad']} "
                          f"noreplay={n['bits']:08x}/{n['bad']} p0_dense={d['part'][0]:08x} p0_norep={n['part'][0]:08x}")
            checks += 1
        expect(lines, f"MUT_{name} mismatch_modes=" + "".join(str(x) for x in mism))
        if mism != [1, 1, 1, 0]:
            raise SystemExit(f"bad mutation mismatch pattern {mism}")

    # 4. separate-scale G17 kernel search negative control: mapped dense==noreplay already checked;
    #    check D184 raw expected exact bits from Q/d184 report
    assert any(l.startswith("D184_RAW mode=0 dense=00000000/0 guard=00000000/0 noreplay=80000000/0") for l in lines)
    assert any(l.startswith("D184_RAW mode=3 dense=81c00000/0 guard=81c00000/0 noreplay=81c00000/0") for l in lines)

    # 5. D186 quantizer on BF16 0x0080 -> scale0 / active0 (float32 reasoning)
    x = f_bits(0x00800000)  # 2^-126
    q = struct.unpack("<f", struct.pack("<f", x * (1.0 / 448.0)))[0]
    pbits = bits_f(q)
    exponent = (pbits >> 23) & 0xff
    mant = pbits & 0x7fffff
    round_up = mant != 0 and (exponent != 0 or mant > 0x400000)
    e8 = min(exponent + (1 if round_up else 0), 254)
    assert e8 == 0 and (not round_up), (hex(pbits), e8, round_up)
    expect(lines, "D186_QUANT bf16_lane0=0080 scale_code=0 active=00000000 decoded0=00000000 all_zero=1")
    expect(lines, "D184_PRODUCER total_active=0 distinct_scales=1 scale_code=0 m0=00000000/00000000 "
                  "m1=00000000/00000000 m2=00000000/00000000 m3=00000000/00000000")
    checks += 2

    # 6. EXTREME_TERM table exact
    for m in range(4):
        for ac in (0, 1, 127, 254):
            ab = 0x00400000 if ac == 0 else (ac << 23)
            for wc in (0, 1, 127, 254):
                wb = 0x00400000 if wc == 0 else (wc << 23)
                tp = o.mul_mode(o.mul_mode(0x3f800000, ab, m), wb, m)
                tn = o.mul_mode(o.mul_mode(0xbf800000, ab, m), wb, m)
                expect(lines, f"EXTREME_TERM mode={m} ac={ac} wc={wc} vp1={tp:08x} vn1={tn:08x}")
                checks += 1

    # 7. no-replay legal search summary must be zero diffs and result fails=0
    ks = [l for l in lines if l.startswith("KERNEL_SEARCH ")]
    assert ks and "diff=0 " in ks[0], ks
    assert any(l == "RESULT fails=0" for l in lines)
    print(f"ORACLE_CHECK pass checks={checks + 2} lines={len(lines)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
