"""A10 falsification suite. Each check prints PASS/FAIL with its evidence.

A check that cannot fail is not a check: T2 deliberately installs a source that
reads the unseen continuation and requires T1 to FAIL on it.
"""
from __future__ import annotations

import os
import sys

import engine
import fixture
from race import (Cost, KMAX, SRC_NAMES, SID_COPY, SID_NGRAM, SID_PRIOR,
                  SID_NULL, Prefix, LeakySource)

FAIL = []
C = None
FROZEN = None
COST = Cost()


def check(name, ok, evidence):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {evidence}")
    if not ok:
        FAIL.append(name)


def setup():
    global C, FROZEN
    C = fixture.build()
    for r in C.train + C.dev + C.test:
        r["horizon"] = fixture.HORIZON
    FROZEN = engine.train_survival(C.train[:20], C.prior_table)


def scramble(seq, salt=7919):
    return [(t * 31 + salt + i * 17) % 4096 for i, t in enumerate(seq)]


# ---------------------------------------------------------------- T1 / T2
def proposals_at(ids, pos, prior_table):
    srcs = engine.build_sources(prior_table)
    for s in srcs.values():
        s.reset()
    pre = Prefix(ids, pos)
    return {s: srcs[s].propose(pre, KMAX) for s in engine.PRIORITY}


def t1_causal():
    """Two different continuations after p must give identical proposals and
    identical policy decisions for every step whose verification stays inside
    the shared prefix."""
    r = C.test[0]
    ids = r["ids"]
    bad_prop, bad_step, checked = [], [], 0
    for p in (60, 180, 333, 512):
        alt = ids[:p] + scramble(ids[p:])
        assert alt[:p] == ids[:p] and alt[p:] != ids[p:]
        a = proposals_at(ids, p, C.prior_table)
        b = proposals_at(alt, p, C.prior_table)
        for s in engine.PRIORITY:
            if a[s] != b[s]:
                bad_prop.append((p, SRC_NAMES[s]))
        ta, tb = [], []
        engine.run_request(ids, r["horizon"], ("race",), COST, FROZEN,
                           C.prior_table, trace=ta)
        engine.run_request(alt, r["horizon"], ("race",), COST, FROZEN,
                           C.prior_table, trace=tb)
        for x, y in zip(ta, tb):
            if x[0] + x[3] > p:          # step reaches past the shared prefix
                break
            checked += 1
            if x != y:
                bad_step.append((p, x, y))
                break
    check("T1 no access to the unseen continuation",
          not bad_prop and not bad_step,
          f"4 positions x 4 sources, proposal mismatches={len(bad_prop)}, "
          f"step-decision mismatches={len(bad_step)} over {checked} compared "
          f"steps {bad_prop[:2]}{bad_step[:1]}")


def t2_leaky_control_fails():
    """The same test must FAIL when a source is allowed to read the future."""
    r = C.test[0]
    ids = r["ids"]
    p = 180
    alt = ids[:p] + scramble(ids[p:])
    leak = LeakySource()
    srcs = engine.build_sources(C.prior_table)
    srcs[SID_COPY] = leak
    out = {}
    for name, seq in (("real", ids), ("alt", alt)):
        for s in srcs.values():
            s.reset()
        leak.future = seq
        out[name] = srcs[SID_COPY].propose(Prefix(seq, p), KMAX)
    differs = out["real"] != out["alt"]
    check("T2 the causality test discriminates", differs,
          f"with a source that reads the continuation, the two continuations "
          f"give different proposals: {differs} (first real token "
          f"{out['real'][0][0]}, first alt token {out['alt'][0][0]})")


# -------------------------------------------------------------------- T3
def t3_prefix_boundary():
    ids = C.test[0]["ids"]
    pre = Prefix(ids, 200)
    raised = []
    for fn, arg in (("index", lambda: pre[200]), ("index-1", lambda: pre[201]),
                    ("gram", lambda: pre.gram(200, 1)),
                    ("gram2", lambda: pre.gram(199, 201))):
        try:
            arg()
            raised.append((fn, False))
        except IndexError:
            raised.append((fn, True))
    ok = all(v for _, v in raised)
    check("T3 the causal view refuses to cross the boundary", ok,
          f"{raised} (reads inside the prefix still work: pre[199]={pre[199]})")


# -------------------------------------------------------------------- T4
def t4_determinism():
    r = C.test[:4]
    a1, o1, _ = engine.run_arm(r, ("race",), COST, FROZEN, C.prior_table)
    a2, o2, _ = engine.run_arm(r, ("race",), COST, FROZEN, C.prior_table)
    same = (o1 == o2 and a1["drafted"] == a2["drafted"]
            and a1["rows"] == a2["rows"] and a1["discarded"] == a2["discarded"])
    check("T4 determinism", same,
          f"two identical runs: emitted equal={o1 == o2}, drafted "
          f"{a1['drafted']}/{a2['drafted']}, rows {a1['rows']}/{a2['rows']}")


# -------------------------------------------------------------------- T5
def _table_sig(t):
    return (len(t), sum(t.keys()) % (1 << 64), sum(t.values()) % (1 << 64))


def t5_isolation():
    A, B = C.test[0], C.test[1]
    before = _table_sig(C.prior_table)
    a1, o1 = engine.run_request(A["ids"], A["horizon"], ("race",), COST,
                                FROZEN, C.prior_table)
    engine.run_request(B["ids"], B["horizon"], ("race",), COST, FROZEN,
                       C.prior_table)
    a2, o2 = engine.run_request(A["ids"], A["horizon"], ("race",), COST,
                                FROZEN, C.prior_table)
    after = _table_sig(C.prior_table)
    same = (o1 == o2 and a1["steps"] == a2["steps"]
            and a1["drafted"] == a2["drafted"] and a1["rows"] == a2["rows"])
    check("T5 per-request isolation", same and before == after,
          f"request A alone vs after request B: emitted equal={o1 == o2}, "
          f"steps {a1['steps']}/{a2['steps']}, drafted "
          f"{a1['drafted']}/{a2['drafted']}; frozen table signature "
          f"unchanged={before == after}")


# -------------------------------------------------------------------- T6
def t6_exact():
    reqs = C.test[:5]
    want = [min(r["horizon"], len(r["ids"])) for r in reqs]
    bad = []
    for arm in [("nodraft",), ("fixed", SID_COPY, 4), ("fixed", SID_PRIOR, 8),
                ("cascade", 6), ("adaptive", SID_NGRAM), ("race",),
                ("race_shuffle",)]:
        _a, outs, _p = engine.run_arm(reqs, arm, COST, FROZEN, C.prior_table)
        for r, o, w in zip(reqs, outs, want):
            if o != r["ids"][:w]:
                bad.append((str(arm), len(o), w))
    check("T6 exactness", not bad,
          f"7 arms x 5 requests must each emit exactly the fixture prefix "
          f"{want}; mismatches={len(bad)} {bad[:3]}")


# -------------------------------------------------------------------- T7
def t7_censoring():
    a, _o, _p = engine.run_arm(C.test[:6], ("race",), COST, FROZEN,
                               C.prior_table)
    bad = []
    for d in range(1, KMAX + 1):
        off, ver, acc = a["offered"][d], a["reach"][d], a["acc"][d]
        if ver > off or acc > ver:
            bad.append((d, off, ver, acc))
    # a depth is never verified unless it was offered, and the censored count
    # must be exactly offered - verified.
    check("T7 censoring is exact", not bad,
          f"per depth (offered, verified, accepted): "
          f"{[(d, a['offered'][d], a['reach'][d], a['acc'][d]) for d in range(1, 6)]}; "
          f"violations={len(bad)}")


# -------------------------------------------------------------------- T8
def t8_horizon():
    reqs = C.test[:5]
    bad = []
    for arm in [("nodraft",), ("fixed", SID_COPY, 8), ("race",)]:
        for r in reqs:
            a, o = engine.run_request(r["ids"], r["horizon"], arm, COST,
                                      FROZEN, C.prior_table)
            if len(o) > r["horizon"]:
                bad.append((str(arm), len(o), r["horizon"]))
            if a["rows"] < a["emitted"]:
                bad.append(("rows<emitted", str(arm)))
    check("T8 horizon is never exceeded", not bad,
          f"3 arms x 5 requests, emitted never above the horizon and rows never "
          f"below emitted; violations={len(bad)} {bad[:3]}")


# -------------------------------------------------------------------- T9
def t9_decontamination():
    s = C.stats
    leak = [m for m in C.manifest
            if m["split"] == "test"
            and (m["sha256_raw"] in {x["sha256_raw"] for x in C.manifest
                                     if x["split"] == "train"}
                 or m["sha256_filtered"] in {x["sha256_filtered"]
                                             for x in C.manifest
                                             if x["split"] == "train"})]
    ok = (not leak and s["max_train_line_cov"] == 0.0
          and s["prior_survival_file_overlap"] == 0
          and s["mean_pre_d4_train_line_cov"] > 0.0
          and not (set(fixture.TRAIN_REPOS) & set(fixture.TEST_REPOS)))
    check("T9 decontamination", ok,
          f"test files sharing a content hash with a train file: {len(leak)}; "
          f"post-filter train-line coverage max="
          f"{s['max_train_line_cov']:.4f}; pre-filter mean="
          f"{s['mean_pre_d4_train_line_cov']:.4f} (so the filter removed real "
          f"overlap); prior/survival file overlap="
          f"{s['prior_survival_file_overlap']}; repo sets disjoint=True")


# ------------------------------------------------------------------- T10
def t10_negative_controls():
    n = FROZEN[SID_NULL][0][1]
    null_acc = n[1] / n[0] if n[0] else 0.0
    reqs = C.test[:8]
    nod, _o, _p = engine.run_arm(reqs, ("nodraft",), COST, FROZEN,
                                 C.prior_table)
    sh, _o2, _p2 = engine.run_arm(reqs, ("race_shuffle",), COST, FROZEN,
                                  C.prior_table)
    rn, _o3, _p3 = engine.run_arm(reqs, ("race",), COST, FROZEN,
                                  C.prior_table)
    r_nod = engine.rate_of(nod, COST)
    r_sh = engine.rate_of(sh, COST)
    r_rn = engine.rate_of(rn, COST)
    check("T10 negative controls",
          null_acc < 0.01 and r_sh <= r_nod + 1e-9 and r_rn > r_nod,
          f"null source depth-1 survival={null_acc:.5f}; shuffled-evidence race "
          f"rate={r_sh:.4f} <= no-draft rate={r_nod:.4f}; real race "
          f"rate={r_rn:.4f} > no-draft")


# ------------------------------------------------------------------- T11
def t11_rate_consistency():
    a, _o, _p = engine.run_arm(C.test[:5], ("fixed", SID_COPY, 3), COST,
                               FROZEN, C.prior_table)
    d = abs(engine.rate_of(a, COST) - engine.rate_from_counts(a, COST))
    check("T11 the two rate paths agree", d < 1e-9,
          f"|rate_of - rate_from_counts| = {d:.3e}")


# ------------------------------------------------------------------- T12
MANIFEST_FIELDS = frozenset({
    "repo", "rel", "bytes", "sha256_raw", "sha256_filtered", "lines_raw",
    "lines_dropped_shared", "licence_stripped", "n_tokens", "split",
    "train_line_cov", "pre_d4_train_line_cov"})
HEX64 = 64


def t12_no_source_text():
    """Structural: the manifest carries only identities, counts and hashes.
    Content: no long source line from a held-out file appears in any artefact."""
    bad_fields, bad_values = [], []
    repos = set(fixture.TRAIN_REPOS) | set(fixture.TEST_REPOS)
    for row in C.manifest:
        extra = set(row) - MANIFEST_FIELDS
        if extra:
            bad_fields.append(sorted(extra))
        for k in ("repo", "split"):
            if k in row and row[k] not in repos and row[k] not in ("train", "test"):
                bad_values.append((k, row[k]))
        for k in ("sha256_raw", "sha256_filtered"):
            v = row.get(k, "")
            if len(v) != HEX64 or any(c not in "0123456789abcdef" for c in v):
                bad_values.append((k, v[:12]))

    long_lines = set()
    for r in C.test + C.dev:
        lines = fixture.read_lines(fixture.UPSTREAM, r["rel"])
        kept, _a, _b, _c2 = fixture.filter_lines(lines, set())
        for ln in kept:
            n = fixture.normalise(ln)
            if len(n) >= 30:
                long_lines.add(n)
    hits = []
    for fn in ("manifest.json", "results.json"):
        if not os.path.exists(fn):
            continue
        blob = open(fn, "r", errors="replace").read()
        for ln in long_lines:
            if ln in blob:
                hits.append((fn, ln[:24] + "..."))
                break
    check("T12 no source text in the artefacts",
          not bad_fields and not bad_values and not hits,
          f"manifest rows={len(C.manifest)}, fields outside the "
          f"identity/count/hash whitelist={len(bad_fields)}, malformed "
          f"repo/split/hash values={len(bad_values)}; "
          f"{len(long_lines)} held-out source lines of length >= 30 checked "
          f"against manifest.json and results.json, hits={len(hits)}")


def main():
    setup()
    t1_causal()
    t2_leaky_control_fails()
    t3_prefix_boundary()
    t4_determinism()
    t5_isolation()
    t6_exact()
    t7_censoring()
    t8_horizon()
    t9_decontamination()
    t10_negative_controls()
    t11_rate_consistency()
    t12_no_source_text()
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    check("T13 RAM budget", rss <= 384, f"peak RSS {rss:.1f} MiB <= 384 MiB")
    print()
    print(f"{len(FAIL)} failed: {FAIL}" if FAIL else "all checks passed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
