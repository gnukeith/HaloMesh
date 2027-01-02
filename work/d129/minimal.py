"""Minimal D129 test: production random-tape indexing, one reject among seven
successes, K3 vs recovery at H=10, j=2, seed 77. Affinity must be core 5.

Keys derived from V:
  forward.cpp:496-501,3139-3141 (verify: mix64 adds G, then DOMAIN)
  spec.cpp:12-19,930-931     (propose: mix64 without G, depth j, prior step)
  math.cpp:191-199         (Rng state+=G then splitmix; 53-bit uniform)
  runtime_internal.hpp:375 (Rng seed 0 -> G)
"""
from os import sched_getaffinity

assert __debug__ and sched_getaffinity(0) == {5}
M = (1 << 64) - 1
G = 0x9E3779B97F4A7C15
A = 0xBF58476D1CE4E5B9
B = 0x94D049BB133111EB
D = 0xD1B54A32D192ED03
SEED = 77


def core(z):
    z &= M
    z = ((z ^ (z >> 30)) * A) & M
    z = ((z ^ (z >> 27)) * B) & M
    return (z ^ (z >> 31)) & M


def fwd(x):                         # forward.cpp:496-501
    return core((x + G) & M)


def spc(x):                         # spec.cpp:12-19
    return core(x)


class Rng:                          # runtime_internal.hpp:375, math.cpp:191-199
    def __init__(self, s):
        self.s = (s & M) if s else G

    def uniform(self):
        self.s = (self.s + G) & M
        return (core(self.s) >> 11) * 2.0 ** -53


def vstate(step, seq, emit):        # forward.cpp:3139-3141 / 2493-2495
    return fwd(SEED ^ ((step * G) & M) ^ (seq << 32) ^ (emit & 0xFFFFFFFF) ^ D)


def pstate(step, seq, emit, j):     # spec.cpp:930-931 / 129-130
    return spc(SEED ^ ((step * G) & M) ^ (seq << 32) ^
               ((emit * 131 + 1000 + j) & 0xFFFFFFFF))


def law(t, p, prior, bad=False):
    a = 10 + ((t * 13 + p * 17 + prior * 7) % 510) * 4 + 2 * int(bad)
    return ((a, 0.75), (a + 1, 0.25))


def draw(dist, u):
    total = sum(w for _, w in dist)
    x = u * total
    acc = 0.0
    last = 0
    for t, w in dist:
        if w > 0:
            last = t
        acc += w
        if x < acc:
            return t
    return last


def run(arm):
    lanes = []
    for seq in range(1, 9):
        hist = [1 + (p + seq) % 997 for p in range(409599 - 128, 409599)] + [seq + 7]
        lanes.append({"seq": seq, "pos": 409599, "emit": 1, "h": hist, "done": 0})
    widths_by_pass = []
    passes = 0
    while min(l["done"] for l in lanes) < 10:
        step = 101 + passes
        live = [i for i, l in enumerate(lanes) if l["done"] < 10]
        widths = {}
        for i in live:
            left = 10 - lanes[i]["done"]
            if arm == "K3":
                k = min(3, left - 1)
            else:
                lag = max(l["done"] for l in lanes) - lanes[i]["done"]
                k = min(3 + lag, 5, left - 1)
            widths[i] = k
        widths_by_pass.append([widths.get(i) for i in range(8)])
        assert len(live) == 8 and sum(k + 1 for k in widths.values()) <= 576
        assert max(widths.values()) <= 5
        offers = {}
        for i in live:
            l = lanes[i]
            anchor = l["h"][-1]
            prior = l["h"][-2]
            t = anchor
            off = []
            for j in range(1, widths[i] + 1):
                q = law(t, l["pos"] + j - 1, prior)
                tok = draw(q, Rng(pstate(step - 1, l["seq"], l["emit"], j)).uniform())
                off.append((tok, q))
                prior, t = t, tok
            offers[i] = off
        outs = {}
        for i in live:
            l = lanes[i]
            off = offers[i]
            k = len(off)
            T = [l["h"][-1]] + [d for d, _ in off]
            out = []
            for r in range(k + 1):
                prior = l["h"][-2] if r == 0 else T[r - 1]
                pdist = law(T[r], l["pos"] + r, prior,
                            passes == 0 and i == 0 and r == 1)
                rng = Rng(vstate(step, l["seq"], l["emit"] + r))
                u1 = rng.uniform()
                if r < k:
                    d, q = off[r]
                    qd = dict(q).get(d, 0.0)
                    pd = dict(pdist).get(d, 0.0)
                    if u1 * qd < pd:
                        out.append(d)
                        continue
                    rem = tuple((t, w - dict(q).get(t, 0.0)) for t, w in pdist
                                if w - dict(q).get(t, 0.0) > 0.0)
                    out.append(draw(rem, rng.uniform()))
                    break
                out.append(draw(pdist, u1))
                break
            outs[i] = out
        for i in live:
            l = lanes[i]
            out = outs[i]
            l["h"].extend(out)
            l["pos"] += len(out)
            l["emit"] += len(out)
            l["done"] += len(out)
        passes += 1
        assert passes <= 10
    assert all(l["done"] == 10 for l in lanes) and passes == 3
    return lanes, widths_by_pass


k3, w3 = run("K3")
rec, wr = run("recover")
assert [l["h"][-10:] for l in k3[1:]] == [l["h"][-10:] for l in rec[1:]]
o3, orc = k3[0]["h"][-10:], rec[0]["h"][-10:]
diffs = [i + 1 for i in range(10) if o3[i] != orc[i]]
assert diffs and diffs[0] == 6
print("minimal K3 widths", w3)
print("minimal recover widths", wr)
print("minimal peers equal True; first unequal output", diffs[0])
print("minimal output6 K3 token", o3[5], "recover token", orc[5],
      "verify_key 0x%016x" % vstate(102, 1, 6),
      "proposal_key(101,1,3,4) 0x%016x" % pstate(101, 1, 3, 4))
