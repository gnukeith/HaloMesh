#!/usr/bin/env python3
"""ma5 - source-derived counterfactual for deeper-speculation deterioration at S8.

Counts only. No time in seconds is ever produced: every timing constant stays symbolic.
No model, no device, no network, one job, bounded generators, standard library only.
"""
import sys
from collections import Counter
from fractions import Fraction as F

PROBE = "probe.txt"

# ----------------------------------------------------------------- source constants
K_HIDDEN = 5120            # runtime_internal.hpp:36
K_MOE_INTER = 2304         # runtime_internal.hpp:47
K_LOCAL_INTER = K_MOE_INTER // 3
K_EXPERTS = 384            # runtime_internal.hpp:48
K_TOPK = 6                 # runtime_internal.hpp:49
K_LAYERS = 40              # runtime_internal.hpp:39
K_DEDUP_CHUNK = 64         # runtime_internal.hpp:237 kDedupChunkRows
K_GROUPED_CHUNK = 4096     # kMoeGroupedMaxRows = kAttnBatchRows
K_MAX_DRAFT_BLOCK = 8      # runtime_internal.hpp:102
K_SPEC_BATCH_ROWS = 576    # runtime_internal.hpp:112
K_SPEC_MAX_DRAFTS = 512
K_SPEC_MAX_ROWS = 513
GROUPED_MIN_DEFAULT = 65   # runtime_internal.hpp:1521
GROUPED_MIN_ENV_MIN = 17   # engine.cpp:1171 lower bound of HALOMESH_MOE_GROUPED_MIN_M
SPEC_MAX_ACTIVE_DEFAULT = 3   # runtime_internal.hpp:1520
SPEC_MULTI_K_DEFAULT = 2      # runtime_internal.hpp:1520
DRAFT_BACKOFF_EMA = 1.25
DRAFT_BACKOFF_REJECTS = 3
DRAFT_PROBE_STEPS = 4

# q01_planner.hpp:40-52 byte model for rank-local shards (w1/w3 [768,5120], w2 [5120,768]).
ROUTED_BUNDLE = 3 * (K_LOCAL_INTER * K_HIDDEN // 2 + K_LOCAL_INTER * (K_HIDDEN // 32))
SHARED_BUNDLE = 3 * (K_LOCAL_INTER * K_HIDDEN + ((K_LOCAL_INTER + 31) // 32) * (K_HIDDEN // 32))
assert ROUTED_BUNDLE == 6266880 and SHARED_BUNDLE == 11808000

ALL_HIT = 1 << 30

FAIL = []


def check(name, cond, detail=""):
    if cond:
        print("  ok   %s %s" % (name, detail))
    else:
        print("  FAIL %s %s" % (name, detail))
        FAIL.append(name)


# ----------------------------------------------------------------- shipped geometry
def expert_rows(m, experts=K_EXPERTS):
    """hip/grouped.hpp expert_rows."""
    if 6 * m <= 16 * experts:
        return 16
    return 32 if 6 * m < 32 * experts else 64


def tile_limit(m, experts=K_EXPERTS):
    active = 6 * m if 6 * m < experts else experts
    return active + (6 * m - active) // expert_rows(m, experts)


def tile_capacity(m, experts=K_EXPERTS):
    if 6 * m <= 16 * experts:
        return tile_limit(m, experts)
    dense = experts + (6 * m + 31) // 32
    return 2 * experts if dense < 2 * experts else dense


def schedule_bytes(m):
    return 9296 if m <= 16 else 135440


def load_probe():
    geo = {}
    extra = {}
    for line in open(PROBE):
        t = line.split()
        if not t:
            continue
        if t[0] == "m":
            geo[int(t[1])] = dict(rows=int(t[3]), limit=int(t[5]), cap=int(t[7]), sched=int(t[9]))
        else:
            extra[t[0]] = t[1:]
    return geo, extra


# ----------------------------------------------------------------- dispatch (forward.cpp:1500-1631)
def launches(R, grouped_min=GROUPED_MIN_DEFAULT, base=0):
    """Launch list for one MoE stage. slice.original == plan rows when e.pipe and R <= 4096
    (forward.cpp:1869 prompt_shape -> runtime_internal.hpp:1904)."""
    original = R
    out = []
    if original >= grouped_min:
        r0 = 0
        while r0 < R:
            cnt = min(K_GROUPED_CHUNK, R - r0)
            out.append(("grouped", cnt, base + r0))
            r0 += cnt
        return out
    r0 = 0
    while r0 < R:
        pos = base + r0
        tile_original = min(K_DEDUP_CHUNK, original - (pos // K_DEDUP_CHUNK) * K_DEDUP_CHUNK)
        tile_offset = pos % K_DEDUP_CHUNK
        cnt = min(tile_original - tile_offset, R - r0)
        assert cnt > 0, (R, base, r0, tile_original, tile_offset)
        out.append(("dedup" if tile_original > 1 else "m1", cnt, base + r0))
        r0 += cnt
    return out


def dedup_template(m):
    """linear.hip launch_dedup ladder with native=false, allow_split=false (the do_ffn call)."""
    if m >= 9:
        if m <= 16:
            return (3, 16, 16)
        if m <= 32:
            return (3, 64, 32)
        return (3, 64, 64)
    if 5 <= m <= 8:
        return (1, 16, 8)
    if m <= 4:
        return (4, 16, 16)
    return None


def streams(family, m, ids):
    """(routed bundle streams, shared bundle streams, tile rows, distinct experts) for one launch."""
    counts = Counter(ids)
    if family == "m1":
        return 6 * m, m, 1, len(counts)
    if family == "dedup":
        return len(counts), 1, K_DEDUP_CHUNK, len(counts)
    tile = expert_rows(m)
    tiles = sum((c + tile - 1) // tile for c in counts.values())
    return tiles, (m + 63) // 64, tile, len(counts)


# ----------------------------------------------------------------- routes
class Rng:
    def __init__(self, seed):
        self.s = (seed * 0x9E3779B97F4A7C15 + 0x1234567) & 0xFFFFFFFFFFFFFFFF

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def below(self, n):
        return self.next() % n

    def unit(self):
        return (self.next() >> 11) / 9007199254740992.0


def gen_routes(rows, mode, seed):
    """rows lists of K_TOPK distinct expert ids. Modes are synthetic shapes, never model data."""
    rng = Rng(seed)
    out = []
    if mode == "skew":
        base = []
        while len(base) < K_TOPK:
            c = rng.below(K_EXPERTS)
            if c not in base:
                base.append(c)
        return [list(base) for _ in range(rows)]
    if mode == "disjoint":
        assert rows * K_TOPK <= K_EXPERTS
        pool = list(range(K_EXPERTS))
        for i in range(K_EXPERTS, 1, -1):
            j = rng.below(i)
        pool[i - 1], pool[j] = pool[j], pool[i - 1]
        return [pool[r * K_TOPK:(r + 1) * K_TOPK] for r in range(rows)]
    zipf = None
    if mode == "zipf":
        zipf = [1.0 / ((i + 1) ** 1.1) for i in range(K_EXPERTS)]
        tot = sum(zipf)
        zipf = [v / tot for v in zipf]
    for _ in range(rows):
        ids = []
        while len(ids) < K_TOPK:
            if mode == "uniform":
                c = rng.below(K_EXPERTS)
            else:
                u = rng.unit()
                acc = 0.0
                c = K_EXPERTS - 1
                for i, w in enumerate(zipf):
                    acc += w
                    if u <= acc:
                        c = i
                        break
            if c not in ids:
                ids.append(c)
        out.append(ids)
    return out


def launch_ids(routes, launch):
    family, m, base = launch
    ids = []
    for r in range(base, base + m):
        ids.extend(routes[r])
    return ids


# ----------------------------------------------------------------- quota port (spec.cpp:1096, runtime_internal.hpp:657)
def draft_cap(active, adaptive, max_active, multi_k, suffix_hit=False,
              backed_off=False, probe_due=False, ema=4.0):
    if (not adaptive) or active <= 1:
        return K_SPEC_MAX_DRAFTS
    if suffix_hit:
        if backed_off:
            return 1 if probe_due else 0
        return K_SPEC_MAX_DRAFTS if active <= max_active else 16
    if active > max_active:
        return 0
    limit = min(K_MAX_DRAFT_BLOCK, multi_k)
    if not limit:
        return 0
    if backed_off:
        return 1 if probe_due else 0
    if ema < 1.75:
        return min(limit, 1)
    if ema <= 2.3:
        return min(limit, 2)
    return min(limit, max(2, int(ema * 2.0)))


def allocate_drafts(limits, weights, budget):
    granted = [0] * len(limits)
    if sum(limits) <= budget:
        return list(limits)
    b = budget
    for i, lim in enumerate(limits):
        granted[i] = 1 if (lim and b) else 0
        b -= granted[i]
    while b:
        best = None
        for i, lim in enumerate(limits):
            if granted[i] == lim:
                continue
            if best is None or weights[i] * (1 + granted[best]) > weights[best] * (1 + granted[i]):
                best = i
        if best is None:
            break
        granted[best] += 1
        b -= 1
    return granted


# ----------------------------------------------------------------- step model
class Step:
    def __init__(self, name, grants, accept_cap, routes, grouped_min=GROUPED_MIN_DEFAULT,
                 phases=0, note=""):
        self.name = name
        self.grants = list(grants)
        self.slots = len(grants)
        self.R = self.slots + sum(grants)
        self.accepted = [min(k, accept_cap) for k in grants]
        self.C = self.slots + sum(self.accepted)
        self.U = self.R - self.C
        self.K = sum(grants)
        self.phases = phases
        self.grouped_min = grouped_min
        self.note = note
        self.launches = launches(self.R, grouped_min)
        self.fam = "grouped" if self.launches[0][0] == "grouped" else (
            "mixed" if len({l[0] for l in self.launches}) > 1 else self.launches[0][0])
        self.Nr = self.Ns = 0
        self.detail = []
        for l in self.launches:
            ids = launch_ids(routes, l)
            nr, ns, tile, distinct = streams(l[0], l[1], ids)
            self.Nr += nr
            self.Ns += ns
            self.detail.append((l[0], l[1], tile, distinct, nr, ns))
        self.bytes_layer = self.Nr * ROUTED_BUNDLE + self.Ns * SHARED_BUNDLE
        self.bytes_step = K_LAYERS * self.bytes_layer

    def exposure(self):
        # order: routed streams, shared streams, verify rows, draft rows, rolled-back rows, phases, 1
        return [F(K_LAYERS * self.Nr), F(K_LAYERS * self.Ns), F(self.R), F(self.K),
                F(self.U), F(self.phases), F(1)]


def step_at(R, routes, grouped_min=GROUPED_MIN_DEFAULT, accept_cap=8, phases=0):
    """A step with exactly R rows, used only to tabulate dispatch geometry."""
    grants = [0] * 8
    for i in range(R - 8):
        grants[i % 8] += 1
    return Step("R%d" % R, grants, accept_cap, routes, grouped_min, phases)


def nullspace(M):
    rows = [list(r) for r in M]
    ncols = len(rows[0])
    pivots = []
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, len(rows)):
            if rows[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][c]
        rows[r] = [x / pv for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
        if r == len(rows):
            break
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for fc in free:
        v = [F(0)] * ncols
        v[fc] = F(1)
        for i, pc in enumerate(pivots):
            v[pc] = -rows[i][fc]
        basis.append(v)
    return basis


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    print("ma5 counterfactual - counts only, no seconds, no model, no device")
    print("")

    geo, extra = load_probe()
    print("=== 0. probe binding (shipped selection.hpp/grouped.hpp compiled on the host) ===")
    bad = [m for m in geo if (geo[m]["rows"] != expert_rows(m) or geo[m]["limit"] != tile_limit(m)
                              or geo[m]["cap"] != tile_capacity(m) or geo[m]["sched"] != schedule_bytes(m))]
    check("geometry transcription matches shipped header for %d probed m" % len(geo), not bad,
          str(bad[:6]))
    check("expert_rows(65)=16", geo[65]["rows"] == 16, "rows=%d" % geo[65]["rows"])
    check("expert_order rejects a duplicate route", extra["order_dup"] == ["4294967295"])
    check("expert_order rejects an out-of-range id", extra["order_bad"] == ["4294967295"])
    print("")

    print("=== 1. exact dispatch choices, shipped defaults (grouped_min=65, pipe, R<=4096) ===")
    print("  R  family   launches  template(M,Size,Limit)  tile  routed  shared  MiB/layer  MiB/step")
    routes72 = gen_routes(72, "uniform", 1)
    for R in (8, 32, 33, 48, 56, 63, 64, 65, 66, 72):
        st = step_at(R, routes72)
        tmpl = "-"
        if st.launches[0][0] == "dedup":
            tmpl = str(dedup_template(st.launches[0][1]))
        elif st.launches[0][0] == "m1":
            tmpl = "m1"
        print("  %2d %-8s %-8s  %-22s  %-4s  %6d  %6d  %10.1f  %10.1f" % (
            R, st.launches[0][0], len(st.launches), tmpl,
            st.detail[0][2] if st.detail[0][0] == "grouped" else "-",
            st.Nr, st.Ns, st.bytes_layer / 1048576.0, st.bytes_step / 1048576.0))
    print("")

    print("=== 2. the 63/64/65 boundary, matched routes (first 63/64/65 rows of one frozen table) ===")
    for R in (63, 64, 65):
        ls = launches(R)
        ids = launch_ids(routes72, ls[0])
        nr, ns, tile, distinct = streams(ls[0][0], ls[0][1], ids)
        cnt = Counter(ids)
        print("  R=%d family=%-8s m=%d tile_rows=%-3d distinct=%d max_expert_jobs=%d routed=%d shared=%d"
              % (R, ls[0][0], ls[0][1], tile, distinct, max(cnt.values()), nr, ns))
        print("       bytes/layer=%d B  bytes/step=%d B  (routed %d B + shared %d B per layer)" % (
            nr * ROUTED_BUNDLE + ns * SHARED_BUNDLE, K_LAYERS * (nr * ROUTED_BUNDLE + ns * SHARED_BUNDLE),
            nr * ROUTED_BUNDLE, ns * SHARED_BUNDLE))
    d64 = streams("dedup", 64, launch_ids(routes72, launches(64)[0]))
    d65 = streams("grouped", 65, launch_ids(routes72, launches(65)[0]))
    print("  delta 64->65: routed %+d streams, shared %+d streams, bytes/step %+d B" % (
        d65[0] - d64[0], d65[1] - d64[1],
        K_LAYERS * ((d65[0] * ROUTED_BUNDLE + d65[1] * SHARED_BUNDLE)
                    - (d64[0] * ROUTED_BUNDLE + d64[1] * SHARED_BUNDLE))))
    check("shared streams are ceil(R/64) at 63,64,65", [streams(*launches(R)[0][:2], launch_ids(routes72, launches(R)[0]))[1] for R in (63, 64, 65)] == [1, 1, 2])
    alt = launches(65, grouped_min=66)
    alt_ids = [launch_ids(routes72, l) for l in alt]
    alt_nr = sum(streams(l[0], l[1], i)[0] for l, i in zip(alt, alt_ids))
    alt_ns = sum(streams(l[0], l[1], i)[1] for l, i in zip(alt, alt_ids))
    print("  counterfactual grouped_min=66 at R=65: launches=%s routed=%d shared=%d" % (
        [(l[0], l[1]) for l in alt], alt_nr, alt_ns))
    check("raising grouped_min does not remove the shared-stream step at R=65", alt_ns == 2,
          "shared=%d" % alt_ns)
    print("")

    print("=== 3. route sensitivity of the R=65 grouped switch ===")
    for mode in ("uniform", "zipf", "skew"):
        rt = gen_routes(65, mode, 1)
        a = streams("dedup", 64, [e for r in rt[:64] for e in r])
        b = streams("grouped", 65, [e for r in rt for e in r])
        print("  %-8s R=64 dedup routed=%3d shared=%d | R=65 grouped routed=%3d shared=%d | ratio %.2f"
              % (mode, a[0], a[1], b[0], b[1], (b[0] * ROUTED_BUNDLE + b[1] * SHARED_BUNDLE)
                 / float(a[0] * ROUTED_BUNDLE + a[1] * SHARED_BUNDLE)))
    check("grouped tiles stay inside tile_limit and tile_capacity at R=65",
          streams("grouped", 65, [e for r in routes72 for e in r])[0] <= tile_limit(65)
          and streams("grouped", 65, [e for r in routes72 for e in r])[0] <= tile_capacity(65))
    print("")

    print("=== 4. ragged S8: which grant vectors reach 63/64/65 ===")
    print("  default config, S8 (active=8 > spec_max_active=3): learned draft_cap=%d, suffix cap=%d"
          % (draft_cap(8, True, SPEC_MAX_ACTIVE_DEFAULT, SPEC_MULTI_K_DEFAULT),
             draft_cap(8, True, SPEC_MAX_ACTIVE_DEFAULT, SPEC_MULTI_K_DEFAULT, suffix_hit=True)))
    print("  raised config (spec_max_active>=8, multi_k=8, ema=4.0): learned draft_cap=%d"
          % draft_cap(8, True, 8, 8, ema=4.0))
    budget = K_SPEC_BATCH_ROWS - 8
    for name, n in (("R=63", (16, 16, 16, 7, 0, 0, 0, 0)),
                    ("R=64", (16, 16, 16, 8, 0, 0, 0, 0)),
                    ("R=65", (16, 16, 16, 8, 1, 0, 0, 0))):
        limits = [min(v, 16) for v in n]
        weights = [max(1.0, float(v)) for v in n]
        granted = allocate_drafts(limits, weights, budget)
        R = 8 + sum(granted)
        print("  %s suffix matches %s -> granted %s -> R=%d family=%s"
              % (name, n, granted, R, launches(R)[0][0]))
        check("%s reached by the quota port" % name, R == int(name[2:]))
    check("budget at S8 is 576-8=568", budget == 568)
    print("")

    print("=== 5. exposure per mechanism (counts only) ===")
    names = ["routed", "shared", "verify_row", "draft_row", "rollback_row", "phase", "const"]
    # Naive depth sweep: same acceptance cap at every depth, so rows, waste and streams move together.
    naive = [Step("N0 depth 0", [0] * 8, 2, routes72),
             Step("N1 depth 3", [3] * 8, 2, routes72),
             Step("N2 depth 5", [5] * 8, 2, routes72),
             Step("N3 depth 8", [8] * 8, 2, routes72)]
    # Designed set: acceptance cap and row count vary independently.
    designed = [Step("O1 no drafts", [0] * 8, ALL_HIT, routes72),
                Step("O2 suffix short", [4, 4, 4, 4, 4, 4, 0, 0], 1, routes72),
                Step("O3 suffix medium", [8, 8, 8, 8, 8, 8, 0, 0], ALL_HIT, routes72),
                Step("O4 ragged R=64", [16, 16, 16, 8, 0, 0, 0, 0], 1, routes72),
                Step("O5 ragged R=65", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72)]
    for title, obs in (("naive depth sweep", naive), ("designed set", designed)):
        print("  -- %s" % title)
        print("  %-16s %5s %5s %5s %5s %7s %7s %7s %8s %11s %13s" % (
            "config", "R", "C", "U", "K", "routed", "shared", "phases", "family",
            "MiB/step", "MiB/committed"))
        for s in obs:
            print("  %-16s %5d %5d %5d %5d %7d %7d %7d %8s %11.1f %13.1f" % (
                s.name, s.R, s.C, s.U, s.K, K_LAYERS * s.Nr, K_LAYERS * s.Ns, s.phases, s.fam,
                s.bytes_step / 1048576.0, s.bytes_step / 1048576.0 / s.C))
    print("  (routed/shared are bundle streams per step = per layer x %d; phases are 0 for suffix drafts)"
          % K_LAYERS)

    M = [s.exposure() for s in naive]
    basis = nullspace(M)
    print("")
    print("  naive set: %d observations, %d mechanisms -> null space dimension %d"
          % (len(naive), len(names), len(basis)))
    check("the naive depth sweep does not identify the mechanisms", len(basis) >= 1)

    # Reference timing vector in arbitrary units. Illustrative only, never a measurement.
    tau_a = [F(1), F(4), F(2), F(1), F(1, 2), F(1, 5), F(50)]
    net = [dot(tau_a, row) for row in M]
    print("  explanation A (reads dominate), arbitrary units, NOT a measurement:")
    print("   " + "  ".join("%s=%s" % (n, tau_a[i]) for i, n in enumerate(names)))

    best = None
    for v in basis:
        for sign in (1, -1):
            vv = [sign * x for x in v]
            lam = None
            for i in range(len(vv)):
                if vv[i] < 0:
                    bound = tau_a[i] / (-vv[i])
                    lam = bound if lam is None else min(lam, bound)
            if not lam:
                continue
            tau_b = [tau_a[i] + lam * vv[i] for i in range(len(vv))]
            gain = tau_a[1] - tau_b[1]
            if best is None or gain > best[0]:
                best = (gain, tau_b, vv, lam)
    if best is None:
        print("  no non-negative move of the shared-stream constant exists on this set")
        tau_b = list(tau_a)
    else:
        _, tau_b, vv, lam = best
    net_b = [dot(tau_b, row) for row in M]
    check("explanation B reproduces every naive observation exactly", net_b == net)
    print("  explanation B (same net, different attribution):")
    print("   " + "  ".join("%s=%s" % (n, tau_b[i]) for i, n in enumerate(names)))
    print("  shared-stream constant %s -> %s, rollback constant %s -> %s" % (
        tau_a[1], tau_b[1], tau_a[4], tau_b[4]))
    for s, a, b in zip(naive, net, net_b):
        share_a = (K_LAYERS * s.Ns * tau_a[1]) / a
        share_b = (K_LAYERS * s.Ns * tau_b[1]) / b
        print("   %-14s net=%-7s A=%-7s B=%-7s shared share A=%.3f B=%.3f" % (
            s.name, a, a, b, float(share_a), float(share_b)))
    b_c, c_c = naive[0].C, naive[3].C
    ratio = net[3] / net[0]
    print("  commits per step b=%d c=%d, whole-step time ratio r=%s, speedup c/(b*r)=%s under both" % (
        b_c, c_c, ratio, c_c / (b_c * ratio)))

    Md = [s.exposure() for s in designed]
    basis_d = nullspace(Md)
    moves = {"shared": any(v[1] != 0 for v in basis_d), "rollback": any(v[4] != 0 for v in basis_d)}
    print("  designed set: null space dimension %d; shared constant movable: %s; rollback constant movable: %s"
          % (len(basis_d), moves["shared"], moves["rollback"]))
    sep = [dot(tau_a, row) != dot(tau_b, row) for row in Md]
    print("  designed set separates A from B on %d of %d observations" % (sum(sep), len(sep)))
    check("the designed set separates the two explanations", any(sep))
    print("")

    print("=== 6. measurements that separate the two explanations ===")
    skew = gen_routes(72, "skew", 1)
    disc = [
        ("D1 matched path A/B at R=65 (grouped_min 65 vs 66)",
         Step("R65 grouped", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72),
         Step("R65 dedup+M1", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72, grouped_min=66)),
        ("D2 control R=63 vs R=64, same family, matched routes",
         Step("R63", [16, 16, 16, 7, 0, 0, 0, 0], ALL_HIT, routes72),
         Step("R64", [16, 16, 16, 8, 0, 0, 0, 0], ALL_HIT, routes72)),
        ("D3 same R=65, all-hit vs all-miss",
         Step("R65 hit", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72),
         Step("R65 miss", [16, 16, 16, 8, 1, 0, 0, 0], 0, routes72)),
        ("D4 matched switch, concentrated routes, R=64 vs R=65",
         Step("skew R64", [16, 16, 16, 8, 0, 0, 0, 0], ALL_HIT, skew),
         Step("skew R65", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, skew)),
        ("D5 matched switch, dispersed routes, R=64 vs R=65",
         Step("uniform R64", [16, 16, 16, 8, 0, 0, 0, 0], ALL_HIT, routes72),
         Step("uniform R65", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72)),
        ("D6 same R=65, disjoint vs uniform routes",
         Step("R65 uniform", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72),
         Step("R65 disjoint", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT,
              gen_routes(64, "disjoint", 1) + routes72[64:])),
    ]
    print("  A measurement separates two explanations exactly when its exposure delta is not")
    print("  orthogonal to the null space of the design it is added to.")
    for title, bs in (("naive sweep", basis), ("designed set", basis_d)):
        print("  -- null space of the %s (a timing vector may move along these for free)" % title)
        for v in bs:
            print("     " + "  ".join("%s:%s" % (names[i], v[i]) for i in range(len(v)) if v[i] != 0))
    print("  %-54s %-34s %-9s %-9s" % ("measurement", "loads on", "sep/naive", "sep/design"))
    for name, x, y in disc:
        delta = [b - a for a, b in zip(x.exposure(), y.exposure())]
        loads = " ".join("%s%+d" % (names[i][:6], delta[i]) for i in range(len(delta)) if delta[i] != 0)
        sn = any(dot(delta, v) != 0 for v in basis)
        sd = any(dot(delta, v) != 0 for v in basis_d)
        print("  %-54s %-34s %-9s %-9s" % (name[:54], loads[:34], "yes" if sn else "no", "yes" if sd else "no"))
    print("")
    print("  normalized exposure per committed token, matched R=64 vs R=65 (same routes):")
    for label, cap in (("all accepted", ALL_HIT), ("one accepted per slot", 1), ("none accepted", 0)):
        a = Step("R64", [16, 16, 16, 8, 0, 0, 0, 0], cap, routes72)
        b = Step("R65", [16, 16, 16, 8, 1, 0, 0, 0], cap, routes72)
        print("   %-22s R=64 C=%2d %8.1f MiB/token | R=65 C=%2d %8.1f MiB/token | %+6.2f%%" % (
            label, a.C, a.bytes_step / 1048576.0 / a.C, b.C, b.bytes_step / 1048576.0 / b.C,
            100.0 * ((b.bytes_step / b.C) / (a.bytes_step / a.C) - 1.0)))
        print("   %-22s per offered row: R=64 %8.1f MiB | R=65 %8.1f MiB | %+6.2f%%" % (
            "", a.bytes_step / 1048576.0 / a.R, b.bytes_step / 1048576.0 / b.R,
            100.0 * ((b.bytes_step / b.R) / (a.bytes_step / a.R) - 1.0)))

    print("")
    print("=== 6b. byte-exposure break-even against the no-draft step (timing free) ===")
    base = step_at(8, routes72)
    base_per_token = base.bytes_step / base.C
    print("  baseline R=8: %d bytes/step, %d commits, %.1f MiB per committed token"
          % (base.bytes_step, base.C, base_per_token / 1048576.0))
    print("  %5s %7s %8s %14s %14s %16s" % ("R", "family", "K", "bytes/step", "MiB/token@all",
                                            "commits to break even"))
    for R in (32, 48, 56, 63, 64, 65, 72):
        s = step_at(R, routes72)
        need = s.bytes_step / base_per_token
        print("  %5d %7s %8d %14d %14.1f %16.2f" % (
            R, s.fam, R - 8, s.bytes_step, s.bytes_step / 1048576.0 / s.R, need))
    print("  (commits to break even = commits at which this step costs the same MoE weight bytes per")
    print("   committed token as the no-draft step; a step that commits fewer has worse byte exposure)")
    print("")

    print("=== 7. negative controls ===")
    s63 = Step("R63", [16, 16, 16, 7, 0, 0, 0, 0], 8, routes72)
    s64 = Step("R64", [16, 16, 16, 8, 0, 0, 0, 0], 8, routes72)
    s65 = Step("R65", [16, 16, 16, 8, 1, 0, 0, 0], 8, routes72)
    check("R=63 and R=64 take the same family and template",
          s63.fam == s64.fam == "dedup" and dedup_template(63) == dedup_template(64))
    check("R=63 -> R=64 adds no shared stream", s64.Ns - s63.Ns == 0)
    check("R=64 -> R=65 adds exactly one shared stream", s65.Ns - s64.Ns == 1)
    check("all-hit control has no rolled-back rows",
          Step("hit", [16, 16, 16, 8, 1, 0, 0, 0], ALL_HIT, routes72).U == 0)
    check("all-miss control commits only the anchors",
          Step("miss", [16, 16, 16, 8, 1, 0, 0, 0], 0, routes72).C == 8)
    check("disjoint routes give distinct = 6R at R=64",
          streams("dedup", 64, [e for r in gen_routes(64, "disjoint", 1) for e in r])[3] == 384)
    check("no draft at S8 under shipped defaults", draft_cap(8, True, 3, 2) == 0)
    check("quota port grants the full limit when demand fits the budget",
          allocate_drafts([16] * 8, [16.0] * 8, 568) == [16] * 8)
    check("quota port gives one draft each before sharing by weight",
          allocate_drafts([4, 4], [1.0, 1.0], 3) == [2, 1])
    print("")

    print("=== 8. explicit unknowns ===")
    for u in ("every timing constant (routed stream, shared stream, verify row, draft row, "
              "rollback row, phase, constant)",
              "whether a repeated bundle stream is served from cache",
              "acceptance per depth (modelled only as a cap parameter)",
              "route concentration of real traffic",
              "attention/dense weight traffic (constant in R, folded into the constant term)",
              "draft phases for suffix drafts (zero here; a107 counts apply to learned drafts only)",
              "whether the DSpine2 hybrid 16-row envelope binds at S8 (a107 L2)"):
        print("  unknown: " + u)
    print("")
    print("FAILURES: %d" % len(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
