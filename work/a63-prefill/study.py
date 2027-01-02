"""CPU-only checks on synthetic scores and exact source work counts."""
from heapq import nlargest
from itertools import product
from math import isfinite
from random import Random
from struct import pack, unpack

N = 409647
K = 512
PAD = 0xffffffff


def best(values, limit):
    return sorted(i for _, i in sorted((-v, i) for i, v in values)[:limit])


def pinned(scores, k=K, width=8, extra=1):
    peaks = [max(scores[i:i+width]) for i in range(0, len(scores), width)]
    if peaks:
        peaks[-1] = float("inf")
    candidates = best(enumerate(peaks), 2048)
    short = best(((i, peaks[i]) for i in candidates), k+extra)
    return best(((i, scores[i]) for b in short
                 for i in range(b*width, min(len(scores), (b+1)*width))), k)


def pin_counterexample():
    # Exactly one distinct winner in each of 512 blocks, then a losing pin.
    scores = [1, -1, -1, -1, -1, -1, -1, -1] * K + [-1]
    want = list(range(0, 8*K, 8))
    assert pinned(scores) == want and pinned(scores, extra=0) != want
    assert replay(len(scores), scores.__getitem__) == want


def replay(n, read, k=K, width=8):
    def key(i):
        value = read(i)
        if not isfinite(value):
            raise ArithmeticError(i)
        u = unpack("I", pack("f", value))[0]
        if u & 0x7fffffff == 0:
            return 0x80000000
        return u ^ (PAD if u >> 31 else 0x80000000)

    def indices(b):
        return range(width*b, min(n, width*(b+1)))

    peaks = [max(map(key, indices(b))) for b in range(ceildiv(n, width))]
    short = nlargest(k, range(len(peaks)), key=lambda b: (peaks[b], -b))
    ids = (i for b in short for i in indices(b))
    return sorted(nlargest(k, ids, key=lambda i: (key(i), -i)))


def ceildiv(n, d):
    return (n+d-1)//d


def f32(x):
    return unpack("f", pack("f", x))[0]


def score(dots, qscale, kscale, weights):
    # Input is the exact 32x4 integer WMMA subtotal array, before de-scaling.
    parts = []
    for base in (0, 16):
        halves = []
        for parity in (0, 1):
            subtotal = 0
            for h in range(base+parity, base+16, 2):
                v = 0
                for b in range(4):
                    q = f32(.25*qscale[h][b])
                    v = f32(v+f32(f32(dots[h][b]*q)*kscale[b]))
                if not isfinite(v):
                    raise ArithmeticError(h)
                subtotal = f32(subtotal+f32(max(0., v)*weights[h]))
            halves.append(subtotal)
        parts.append(f32(halves[0]+halves[1]))
    return f32(parts[1]+parts[0])


def arithmetic(rng):
    scales = [[1]*4]*32
    w = [2**24, 1, -2**24]+[0]*29
    assert score([[4, 0, 0, 0]]*32, scales, [1]*4, w) == 1
    assert f32(f32(w[0]+w[1])+w[2]) == 0
    dots = [[[rng.randint(-32, 32) for _ in range(4)] for _ in range(32)]
            for _ in range(521)]
    weights = [rng.randint(-10, 10)/64 for _ in range(32)]
    q = [[2.**rng.randrange(-6, 7) for _ in range(4)] for _ in range(32)]

    def read(i):
        return score(dots[i], q, [1, .5, 4, 2], weights)

    want = best(((i, read(i)) for i in range(len(dots))), K)
    assert replay(len(dots), read) == want
    # Two half-rate neighbours may have equal lengths and different head weights.
    assert replay(len(dots), lambda i: -read(i)) != want


def rejected(fn, error):
    try:
        fn()
    except error:
        return
    raise AssertionError("invalid case accepted")


def pages(rng):
    # Token numbers stand for both projected KV and gate state.
    for source, cr in enumerate((2, 2, 2, 1)):
        for chunks in ([521], [1]*521, [1, 126, 1, 1, 128, 255, 9]):
            table = [3, 0, 4, 1, 2]
            rng.shuffle(table)
            state, pool, start = [None, None], {}, 0

            def address(i):
                page, slot = divmod(i, 128//cr)
                assert 0 <= table[page] < len(table)
                return table[page], 64*source+slot

            for count in chunks:
                stop = start+count
                for j in range(stop//cr-start//cr):
                    last = start+j if cr == 1 else start+(1-start%2)+2*j
                    first = last-cr+1
                    pair = (state[0] if first < start else first, last)
                    pool[address(last//cr)] = pair
                if cr == 2:
                    for p in range(max(start, stop-2), stop):
                        state[p%2] = p
                for p in range(start, stop):
                    length = (p+1)//cr
                    assert length == sum(i <= p for i in range(cr-1, stop, cr))
                    if length:
                        assert pool[address(length-1)] == ((length-1)*cr, length*cr-1)
                    if p in (0, 1, 126, 127, 128, 129, 255, 511, 512, 520):
                        want = best(((i, i*cr) for i in range(length)), K)
                        assert replay(length, lambda i: pool[address(i)][0]) == want
                start = stop
            assert start == 521 and len(pool) == start//cr
            table[0] = PAD
            rejected(lambda: replay(start//cr, lambda i: pool[address(i)][0]), AssertionError)
    assert (128+1)//2 != ceildiv(129, 2)


def differential():
    pin_counterexample()
    rng = Random(63)
    cases = 0
    for n in range(10):
        for vals in product((-1., 0., 1.), repeat=n):
            want = best(enumerate(vals), 2)
            assert want == pinned(vals, 2, 2) == replay(n, vals.__getitem__, 2, 2)
            cases += 1
    lengths = (0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 511, 512, 513, 4095,
               4096, 4097, 4104, 16384, 16385, 65535, 65536, 204823, N)
    for n in lengths:
        vals = [rng.choice((-2., -0., 0., 1., f32(1+2**-23))) for _ in range(n)]
        vals.extend([float('nan')]*8)
        want = best(enumerate(vals[:n]), K)
        assert want == pinned(vals[:n]) == replay(n, vals.__getitem__)
    # A partial last block may have only one live score. Check both replay reads.
    reads = [0]*65537
    def increasing(i):
        reads[i] += 1
        return i
    assert replay(len(reads), increasing) == list(range(len(reads)-K, len(reads)))
    assert reads.count(2) == 511*8+1 and reads.count(1)+reads.count(2) == len(reads)
    for bad in (float("nan"), float("inf"), -float("inf")):
        rejected(lambda: replay(65536, lambda i: bad if i == 65535 else -i), ArithmeticError)
    arithmetic(rng)
    pages(rng)
    print("PASS toy exhaustive", cases, "real-width lengths", len(lengths),
          "pin, nonfinite, order, distinct Q, fragmented pages and pair state")


if __name__ == "__main__":
    assert __debug__, "run with checks enabled"
    differential()
