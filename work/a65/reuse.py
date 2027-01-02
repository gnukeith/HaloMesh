"""A65 host falsification, binary32 RNE, gradual underflow. No device emulation."""
from math import ceil, comb, ldexp
from random import Random
from struct import Struct

F, U = Struct("<f"), Struct("<I")
K, N, V = 2048, 25600, 129280


def bits(x):
    return U.unpack(F.pack(x))[0]


def real(u):
    return F.unpack(U.pack(u))[0]


def f32(x):
    return F.unpack(F.pack(x))[0]


def fp8(c):
    m = c & 127
    if m == 127:
        raise ValueError("E4M3 NaN")
    return (-1 if c & 128 else 1) * (m / 512 if m < 8 else real((960 + m) << 20))


def bf16(x):
    u = bits(x)
    return (u + 32767 + ((u >> 16) & 1)) >> 16


def reference(row):
    """Translate peak, activation_scale, inverse_activation_scale, round_e4m3."""
    high = max(x & 32767 for x in row)
    if high >= 0x7f80:
        raise ValueError("nonfinite")
    p = bits(max(real(high << 16), f32(1e-4)))
    s = ((p + 0x1fffff) & 0x7f800000) - (8 << 23)
    inv = real((254 << 23) - s)
    out = []
    for b in row:
        v = abs(f32(real(b << 16) * inv))
        bias = real((bits(max(v, 2**-6)) & 0x7f800000) + (20 << 23))
        out.append((b & 0x8000) | (bits(f32(v + bias) - bias) >> 16))
    return s, tuple(out)


def encode(row):
    """Independent dyadic oracle. Round the significand to the nearest E4M3 step."""
    if len(row) != 32 or any((x & 32767) >= 0x7f80 for x in row):
        raise ValueError("invalid BF16 group")
    peak = max(1e-4, *(abs(real(x << 16)) for x in row))
    exp = ((bits(peak) >> 23) - 127) - 8
    exp += peak > ldexp(448.0, exp)
    out = bytearray()
    for b in row:
        a = ldexp(abs(real(b << 16)), -exp)
        if a < 2**-6:
            code = round(a * 512)
        else:
            e = (bits(a) >> 23) - 127
            code = (e + 6) * 8 + round(ldexp(a, 3 - e))
        assert 0 <= code <= 126
        out.append(code | ((b >> 8) & 128))
    return bytes(out) + bytes([exp + 127])


def decode(pkt):
    if len(pkt) != 33 or not 105 <= pkt[-1] <= 247:
        raise ValueError("invalid packet")
    return pkt[-1] << 23, tuple(bits(fp8(c)) >> 16 for c in pkt[:-1])


def rejects(fn, arg):
    try:
        fn(arg)
    except ValueError:
        return
    raise AssertionError("missing rejection")


def differential():
    low, high = 255, 0
    for b in range(65536):
        row = [b] + [0] * 31
        if (b & 32767) >= 0x7f80:
            rejects(reference, row)
            rejects(encode, row)
            continue
        pkt = encode(row)
        low, high = min(low, pkt[-1]), max(high, pkt[-1])
        assert reference(row) == decode(pkt)
    assert (low, high) == (105, 247)
    print("BF16 singleton peaks", 65536, "scale codes", low, high)
    for size in (0, 31, 33):
        rejects(encode, [0] * size)
        rejects(decode, bytes(size) + bytes([127]))
    for s in (0, 104, 248, 255):
        rejects(decode, bytes(32) + bytes([s]))
    for c in (127, 255):
        rejects(decode, bytes([c])*32 + bytes([127]))
    # All effective scales, midpoints, tiny values and both signs, plus mixed groups.
    rng = Random(65)
    count = 0
    for s in range(low, high+1):
        for _ in range(32):
            row = [bf16(ldexp(240.0, s - 127))]
            for _ in range(31):
                c = rng.randrange(126)
                mid = (fp8(c) + fp8(c+1)) / 2
                b = bf16(ldexp(mid, s-127)) if s < high else rng.randrange(0x7f80)
                row.append(b | (rng.randrange(2) << 15))
            assert decode(encode(row)) == reference(row)
            count += 1
    print("mixed finite groups", count)
    # Engram payload: dequantize first, preserve the actual BF16 round trip.
    bad = changed = valid = 0
    for s in range(256):
        for c in range(256):
            if s == 255 or c & 127 == 127:
                bad += 1
                continue
            x = ldexp(fp8(c), s - 127)
            if abs(x) >= 2**128:
                bad += 1
                continue
            row = [bf16(x)] * 32
            pkt = encode(row)
            assert reference(row) == decode(pkt)
            valid += 1
            changed += pkt[:1] != bytes([c]) or pkt[-1] != s
    print("constant payloads valid/rejected/different from raw", valid, bad, changed)
    assert valid + bad == 65536 and changed > 0
    tiny = bf16(2**-40)
    assert tiny and reference([tiny]*32)[1][0] == 0


def add(seq):
    acc = 0.0
    for x in seq:
        acc = f32(acc + x)
    return acc


def projection(groups, weights, waves):
    # Ordered FP32 stand-in inside each K32. Compare identical operands before any dot.
    terms = []
    for (s, values), (scale, w) in zip(groups, weights, strict=True):
        part = add(real(x << 16) * fp8(y) for x, y in zip(values, w, strict=True))
        terms.append(f32(f32(part * real(s)) * scale))
    return bits(add(add(terms[j::waves]) for j in range(waves)))


def check_reuse():
    a, b, c = 2**24, 1, -2**24
    assert add([a, b, c]) == 0 and add([a, c, b]) == 1
    assert add([-a, a, b]) == 1 and add([-a, add([a, b])]) == 0
    one, two = (encode([bf16(x)]*32) for x in (1., 2.))
    assert one[:-1] == two[:-1] and one[-1] != two[-1]
    assert decode(encode([0x8000]*32))[1][0] == 0x8000
    rng = Random(650)
    rows = [[tuple(bf16(rng.uniform(-2, 2)) for _ in range(32))
             for _ in range(K//32)] for _ in range(3)]
    rows[1][0] = rows[0][0]
    old = [list(map(reference, r)) for r in rows]
    new = [list(map(decode, map(encode, r))) for r in rows]
    assert old == new and new[0][0] == new[1][0] and new[0] != new[1]
    requests = ((0, 1, 2, 0), (2, 0, 0, 1))
    outputs = []
    for _ in range(16):
        w = [(2.0**rng.randrange(-8, 9), [rng.randrange(127) | rng.randrange(2)*128
                                          for _ in range(32)]) for _ in range(K//32)]
        for waves in (1, 8):
            # Compile the entire synthetic vocabulary before reading any request.
            table = tuple(projection(row, w, waves) for row in new)
            for tokens in requests:
                direct = [projection(old[t], w, waves) for t in tokens]
                assert direct == [table[t] for t in tokens]
                outputs.extend(direct)
    assert outputs[:8] != outputs[8:16] and outputs[:8] != outputs[16:24]
    print("projection bit checks", len(outputs), "counterexamples order/scale/shape PASS")


def history_control():
    # Exact four-symbol history is sufficient within one immutable projection.
    rng = Random(652)
    for period in (1, 64, 65, 192, 256, 409600):
        tokens = [rng.randrange(V) for _ in range(period)]
        history = (-1, -1, -1)
        unique = tiles = 0
        for base in range(0, 409600, 256):
            keys = []
            for i in range(base, base+256):
                key = (tokens[i % period],) + history
                keys.append(key)
                history = key[:3]
            # Restore original row order, retaining the first representative.
            reps = {}
            indexes = [reps.setdefault(k, i) for i, k in enumerate(keys)]
            assert [keys[i] for i in indexes] == keys
            unique += len(reps)
            tiles += ceil(max(65, len(reps))/64)
        print("period/unique rows/64-row tiles vs 6400", period, unique, tiles)
    assert len(set(keys)) > 1 and any(k != keys[0] for k in keys)  # one-bucket hash fails
    assert tiles == 6400


def model():
    rng = Random(651)
    for alphabet in (2, 16, 256):
        rows = [bytes(rng.randrange(alphabet) for _ in range(K)) for _ in range(256)]
        hits = sum(len(rows)-len({r[i:i+32] for r in rows}) for i in range(0, K, 32))
        expected_pairs = comb(len(rows), 2) * (K//32) / alphabet**32
        print("iid alphabet/hits/expected pairs", alphabet, hits, f"{expected_pairs:.4g}")
    print("per-row BF16 hash bytes / exact all-pairs bytes at m32", K*2, comb(32, 2)*K*4)
    print("weight+scale", K*N + (K//32)*(N//32), "all K32 dots/row", K//32*N*4)
    for m in (1, 4, 16, 32, 33, 64, 65, 256):
        cols = 8 if m == 1 else 16 if m <= 32 else 64 if m <= 64 else 128
        copies = N//cols
        print("m/tiles/BF16 reads/packet reads/pack write", m, copies,
              copies*m*K*2, copies*m*K*33//32, m*K*33//32)
    print("v8 256-row allgather total old/new", 3*256*K*2, 3*256*K*33//32)
    for width in (1792, 8192+512, 12288+512):
        mac = 5120*1792 + (width-512)*1280 if width > 1792 else 5120*width
        print("table width/B per row/resident B/build MACs", width, width*2, V*width*2, V*mac)
    print("Q-A/KV table BF16 read crossover rows", 5120,
          "409600-token lookup B", 409600*1792*2)
    print("cold table work fraction", V/409600, "solo and eight floor cuts",
          1-39.37/100, 1-8.64/40)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    differential()
    check_reuse()
    model()
    history_control()
