#!/usr/bin/env python3
"""ME13 sensitivity analysis over the three supplied relu2_w2 bench aggregates.

No cutoff is fitted.  Every number below is either read from an aggregate or
derived by arithmetic that is printed so it can be rechecked.  The script
exits non-zero if the pre-registered disproof (threshold oscillation) does not
hold, so a passing run is evidence and a failing run is a reportable surprise.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get(
    "ME13_RUNS",
    "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons/runs",
)
FILES = ["relu2_w2_v2_bench.txt", "relu2_w2_v3_bench.txt", "relu2_w2_v4_bench.txt"]

# Native whole-expert geometry, from ../neurons/params.json and Q/e224/w2.hip.
N, K, G = 1536, 7168, 224
SS = (N + 127) // 128 * 128
CS = (N + 255) // 256 * 128
STRIDE = SS + 32 * CS
NIB = G * 32 * CS
SCL = G * SS
MASK_B = G * 4
ACT_B = G * 32 * 4
PAYLOAD = NIB + SCL

fails = []


def check(cond, what):
    print("  %-62s %s" % (what, "PASS" if cond else "FAIL"))
    if not cond:
        fails.append(what)


def parse(path):
    rows, dev, alloc = [], None, None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("BENCH_DEVICE"):
                dev = dict(kv.split("=", 1) for kv in line.split()[1:])
            elif line.startswith("BENCH_ALLOC"):
                alloc = dict(kv.split("=", 1) for kv in line.split()[1:])
            elif line.startswith("RESULT "):
                rows.append(dict(kv.split("=", 1) for kv in line.split()[1:]))
    return rows, dev, alloc


def f(row, key):
    return float(row[key])


def main():
    print("ME13 sensitivity: relu2_w2 v2/v3/v4 aggregates, no fitting")
    print("native reference geometry: N=%d K=%d G=%d" % (N, K, G))
    print("  ss=%d cs=%d stride=%d payload=%d (nibbles %d + scales %d)"
          % (SS, CS, STRIDE, PAYLOAD, NIB, SCL))

    data = {}
    for name in FILES:
        path = os.path.join(RUNS, name)
        rows, dev, alloc = parse(path)
        data[name] = (rows, dev, alloc)
        print("\n== %s ==" % name)
        print("  device: %s" % " ".join("%s=%s" % kv for kv in sorted(dev.items())))
        print("  records=%d" % len(rows))
        check((dev["N"], dev["K"], dev["G"]) == ("1536", "2400", "75"),
              "device header is N=1536 K=2400 G=75 (K-shard, not native)")
        check(not (dev["N"] == str(N) and dev["G"] == str(G)),
              "device header is NOT the native whole-expert G=224 geometry")

    # ---- arm-time ratio surface -------------------------------------------
    print("\n== arm-time ratio r = gated_ms/dense_ms (build_ms excluded, as reported) ==")
    surface = {}
    for name in FILES:
        rows = data[name][0]
        for r in rows:
            key = (name, int(r["M"]), int(r["U"]))
            surface.setdefault(key, []).append(
                (f(r, "zero_frac"), f(r, "gated_ms") / f(r, "dense_ms"),
                 (f(r, "gated_ms") + f(r, "build_ms")) / f(r, "dense_ms"),
                 f(r, "gated_bytes") / f(r, "dense_bytes")))
    for key in sorted(surface):
        pts = sorted(surface[key])
        line = "  %-22s M=%d U=%-3d " % (key[0], key[1], key[2])
        line += " ".join("s=%.2f:%.4f" % (s, r) for s, r, _, _ in pts)
        print(line)

    # ---- crossover brackets ----------------------------------------------
    print("\n== break-even zero fraction (bracket on the supplied grid, no fit) ==")
    brackets, interp = {}, {}
    for key in sorted(surface):
        pts = sorted(surface[key])
        br, z = None, None
        for i in range(len(pts) - 1):
            s0, r0 = pts[i][0], pts[i][1]
            s1, r1 = pts[i + 1][0], pts[i + 1][1]
            if r0 >= 1.0 > r1:
                br = (s0, s1)
                z = s0 + (s1 - s0) * (r0 - 1.0) / (r0 - r1)
                break
        brackets[key] = br
        interp[key] = z
        if br is None:
            print("  %-22s M=%d U=%-3d no crossover on the grid (r<1 everywhere)"
                  % (key[0], key[1], key[2]))
        else:
            print("  %-22s M=%d U=%-3d bracket (%.2f, %.2f)  linear interp %.4f"
                  % (key[0], key[1], key[2], br[0], br[1], z))

    zs = [z for z in interp.values() if z is not None]
    print("  interpolated break-even zero fraction: min %.4f max %.4f spread %.4f"
          % (min(zs), max(zs), max(zs) - min(zs)))
    grid = sorted({s for pts in surface.values() for s, _, _, _ in pts})
    print("  supplied zero-fraction grid: %s" % grid)
    check(max(zs) - min(zs) > 0.25,
          "break-even moves by more than a quarter of the live range")
    check(any(v is None for v in interp.values()),
          "at least one arm has no break-even at all (sign of the prize flips)")
    check(len({b for b in brackets.values() if b}) > 1,
          "break-even brackets are not all the same interval")

    # ---- non-monotonicity -------------------------------------------------
    print("\n== monotonicity of r in the zero fraction ==")
    nonmono = []
    for key in sorted(surface):
        pts = sorted(surface[key])
        for i in range(len(pts) - 1):
            if pts[i + 1][1] > pts[i][1]:
                nonmono.append((key, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
    for key, s0, r0, s1, r1 in nonmono:
        print("  %-22s M=%d U=%-3d s %.2f->%.2f  r %.4f->%.4f  (more sparsity, relatively slower)"
              % (key[0], key[1], key[2], s0, s1, r0, r1))
    check(len(nonmono) >= 3,
          "at least three arms are non-monotone in the zero fraction")

    # ---- the prize an intra-kernel dense arm could win --------------------
    print("\n== prize at zero sparsity: what a dense arm could win over the gated arm ==")
    print("  (this is the whole budget for a record-uniform dense branch)")
    prizes = []
    for key in sorted(surface):
        pts = sorted(surface[key])
        s0, r0, rc0, _ = pts[0]
        assert s0 == 0.0, s0
        prizes.append((key, r0, rc0))
        print("  %-22s M=%d U=%-3d r(0)=%.4f  charged r(0)=%.4f  prize %+.2f%% / %+.2f%%"
              % (key[0], key[1], key[2], r0, rc0, 100.0 * (r0 - 1.0), 100.0 * (rc0 - 1.0)))
    lo = min(p[1] for p in prizes)
    hi = max(p[1] for p in prizes)
    print("  prize range across the six arms: %+.2f%% .. %+.2f%%" % (100 * (lo - 1), 100 * (hi - 1)))
    check(lo < 1.0 < hi, "the prize changes sign across arms")

    # ---- byte model versus native ----------------------------------------
    print("\n== exposed-byte model: bench representation versus native HMNL v1 ==")
    row0 = data[FILES[0]][0][0]
    u = int(row0["U"])
    per_slot_extra = (int(row0["gated_bytes"]) - int(row0["dense_bytes"])) / u
    print("  bench extra bytes per slot at s=0: %.1f" % per_slot_extra)
    model = 2400 * (N // 2) + 75 * N + 64 + 2400
    print("  A*(N/2)+Ag*N+64+A with A=2400 Ag=75: %d" % model)
    check(abs(model - int(row0["gated_bytes"]) / u) < 0.5,
          "bench byte model is A*(N/2)+Ag*N+64+A exactly")
    print("  native mask array G*4 = %d B fixed; bench per-(g,j) metadata = A bytes" % MASK_B)
    check(per_slot_extra - 64 == 2400, "bench mask metadata is 1 byte per K element")
    print("  at full activity: bench 2400 B vs native %d B (%.2fx smaller)" % (MASK_B, 2400 / MASK_B))
    print("  at zero activity: bench 64 B vs native %d B (%.1fx larger)"
          % (MASK_B, MASK_B / 64))
    floor_native = MASK_B + ACT_B + SCL
    print("  native read floor at L=0: mask %d + act %d + scales %d = %d B"
          % (MASK_B, ACT_B, SCL, floor_native))
    print("  native max traffic reduction at L=0: %.4f%%"
          % (100.0 * (1.0 - floor_native / PAYLOAD)))
    check(floor_native == 373632, "native read floor == 373,632 B")
    print("  bench claims byte_reduction=100.00%% at s=1.0; native floor allows %.2f%%"
          % (100.0 * (1.0 - floor_native / PAYLOAD)))
    check(100.0 * (1.0 - floor_native / PAYLOAD) < 99.0,
          "the bench's 100% reduction is unreachable in HMNL v1")

    # ---- traffic accounting consistency -----------------------------------
    print("\n== traffic accounting conventions ==")
    have = {}
    for name in FILES:
        rows = data[name][0]
        if "dense_traffic_bytes" not in rows[0]:
            have[name] = None
            print("  %-22s no traffic field" % name)
            continue
        bad = []
        for r in rows:
            d = int(r["dense_traffic_bytes"]) - int(r["dense_bytes"])
            uu = int(r["U"])
            if d % uu:
                bad.append((r["M"], r["U"], d, d / uu))
        have[name] = bad
        print("  %-22s per-slot deltas not divisible by U: %d of %d records"
              % (name, len(bad), len(rows)))
        for m, uu, d, q in bad:
            print("      M=%s U=%s delta=%d delta/U=%.4f" % (m, uu, d, q))
    check(have[FILES[0]] is None, "v2 has no traffic accounting at all")
    check(any(have[FILES[2]] or []), "v4 has a per-slot traffic delta that is not an integer")
    ratios = set()
    for name in FILES:
        for r in data[name][0]:
            if "dense_traffic_bytes" in r:
                ratios.add((name, r["M"], round(int(r["dense_traffic_bytes"]) / int(r["dense_bytes"]), 6)))
    print("  dense traffic/bytes ratio by (file, M): %s" % sorted(ratios))
    check(len({x[2] for x in ratios}) > 1, "traffic/bytes ratio is not one convention")

    # ---- efficiency spread at one byte ratio ------------------------------
    print("\n== same byte ratio, different time ratio ==")
    print("  grouped by shape so the byte ratio is genuinely identical")
    groups = {}
    for key in sorted(surface):
        for ss, rr, _, bb in surface[key]:
            groups.setdefault((key[1], key[2], ss), []).append((key[0], bb, rr))
    worst = 1.0
    for gkey in sorted(groups):
        vals = groups[gkey]
        if len(vals) < 2:
            continue
        bs = {round(v[1], 9) for v in vals}
        rs = [v[2] for v in vals]
        same = len(bs) == 1
        spread = max(rs) / min(rs)
        if same:
            worst = max(worst, spread)
        print("  M=%d U=%-3d s=%.2f  byte ratio %s  time ratios %s  spread %.3fx%s"
              % (gkey[0], gkey[1], gkey[2], sorted(bs),
                 ["%.4f" % x for x in rs], spread,
                 "" if same else "  (byte ratios differ, not comparable)"))
    check(worst > 1.25,
          "an identical byte ratio gives a time-ratio spread above 1.25x")

    print("\n== verdict ==")
    print("failures: %d" % len(fails))
    for x in fails:
        print("  FAILED: %s" % x)
    print("ME13_OSCILLATION_%s" % ("CONFIRMED" if not fails else "NOT_CONFIRMED"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
