#!/usr/bin/env python3
"""D240 regressions: actual arm order/label/epoch/delta/closure + inter-pair gap.

Run against a private md1 root: python3 -B work/d240/test_d240.py work/d240/scratch/md1
Baseline copy must fail order/label/gap/forged/partial-start checks; patched passes all.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "src"))

import md1_controller as mc  # noqa: E402

MANIFEST = ROOT / "manifest/comparison_manifest.json"
RULES = ROOT / "manifest/decision_rules.json"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
MAN, RUL, PROBS = mc.load_and_verify(MANIFEST, RULES)
FAST = {"base_period_ns": 18_000_000}
TINY = {"base_period_ns": 18_000_000, "steps": 1}
CACHE = {}


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def tempdir():
    return tempfile.TemporaryDirectory(dir=str(ARTIFACTS))


def run_raw(profile=None, interruption_ns=mc.DEFAULT_INTERRUPTION_NS, negative=False,
            pairs=2, run_id="d240", noise_band=None):
    td = tempdir()
    out = Path(td.name)
    dec = mc.run_comparison(MAN, RUL, "y12", out, profile, interruption_ns,
                            negative=negative, pairs=pairs, run_id=run_id,
                            noise_band=noise_band)
    jpath = out / "journal.jsonl"
    recs = []
    if jpath.exists():
        recs = [json.loads(x) for x in jpath.read_text(encoding="utf-8").splitlines()
                if x.strip()]
    raw = jpath.read_bytes() if jpath.exists() else b""
    return dec, recs, raw, td


def valid_journal():
    if "neg" not in CACHE:
        dec, recs, raw, td = run_raw(negative=True, pairs=2)
        CACHE["neg"] = (dec, recs, raw, td)
    return CACHE["neg"][:3]


def decode(raw):
    return [json.loads(x) for x in raw.decode().splitlines() if x.strip()]


def encode(recs):
    return ("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)).encode()


def t01_valid_ab_ba_negative_binding():
    dec, recs, raw, td = run_raw(negative=True, pairs=2)
    try:
        expect(recs and recs[0]["type"] == "run_open", "missing run_open")
        arms = [r for r in recs if r["type"] == "arm_open"]
        expect([(r["pair"], r["slot"]) for r in arms] ==
               [(0, "baseline"), (0, "candidate"), (1, "candidate"), (1, "baseline")],
               "journal arm order is not actual AB then BA: %r"
               % [(r["pair"], r["slot"]) for r in arms])
        expect([r["order"] for r in arms] == ["AB", "AB", "BA", "BA"], "order fields")
        expect(all(r["arm"] == "original" for r in arms),
               "negative control arm labels: %r" % [r["arm"] for r in arms])
        for p, res in enumerate(dec["pairs"]):
            for slot in ("baseline", "candidate"):
                side = res[slot]
                o = next(r for r in recs if r["type"] == "arm_open"
                         and r["pair"] == p and r["slot"] == slot)
                c = next(r for r in recs if r["type"] == "arm_close"
                         and r["pair"] == p and r["slot"] == slot)
                expect(o["order"] == res["order"] and c["order"] == res["order"],
                       "pair %d %s order" % (p, slot))
                expect(o["arm"] == side["arm"] and c["arm"] == side["arm"],
                       "pair %d %s label" % (p, slot))
                expect(o["epoch"] == side["cache_epoch"] and c["epoch"] == side["cache_epoch"],
                       "pair %d %s epoch" % (p, slot))
                expect(o["start_ns"] == side["min_event_ns"] and
                       c["start_ns"] == side["min_event_ns"] and
                       c["end_ns"] == side["max_event_ns"],
                       "pair %d %s extents" % (p, slot))
                expect(c["status"] == side["status"], "pair %d %s closure" % (p, slot))
            ai = next(r for r in recs if r["type"] == "interruption"
                      and r.get("scope") == "arms" and r["pair"] == p)
            expect(ai["order"] == res["order"], "pair %d arm order" % p)
            expect(ai["delta"] == res["observed_interruption_ns"],
                   "pair %d arm delta %r != %r"
                   % (p, ai["delta"], res["observed_interruption_ns"]))
        pg = [r for r in recs if r["type"] == "interruption" and r.get("scope") == "pairs"]
        expect(len(pg) == 1 and pg[0]["pair"] == 0 and pg[0]["next_pair"] == 1,
               "missing/extra between-pair interruption: %r" % pg)
        p0, p1 = dec["pairs"][0], dec["pairs"][1]
        hi0 = max(p0["baseline"]["max_event_ns"], p0["candidate"]["max_event_ns"])
        lo1 = min(p1["baseline"]["min_event_ns"], p1["candidate"]["min_event_ns"])
        expect(pg[0]["delta"] == lo1 - hi0,
               "between-pair delta %r != %r" % (pg[0]["delta"], lo1 - hi0))
        expect(pg[0]["delta"] >= mc.DEFAULT_INTERRUPTION_NS, "pair gap below rule")
        close = recs[-1]
        expect(close["type"] == "run_close" and close["run_id"] == "d240"
               and close["outcome"] == dec["outcome"], "closure mismatch")
        ok, probs = mc.journal_verify(Path(td.name) / "journal.jsonl",
                                     dec["pairs"], "d240", dec["outcome"],
                                     mc.DEFAULT_INTERRUPTION_NS, "y12", True)
        expect(ok, "journal_verify rejected valid journal: %r" % (probs,))
        return "AB/BA order, original labels, epochs, extents, deltas, closure bound"
    finally:
        td.cleanup()


def t02_valid_positive_label_and_closed():
    dec, recs, raw, td = run_raw(profile=FAST, pairs=2, noise_band=0.001)
    try:
        arms = [r for r in recs if r["type"] == "arm_open"]
        expect([r["pair"] for r in arms] == [0, 0, 1, 1], "arm count")
        expect(recs[1]["type"] == "lease_open"
               and recs[-1]["type"] == "run_close", "journal envelope")
        expect(all((r["arm"] == "y12") if r["slot"] == "candidate" else
                   (r["arm"] == "original") for r in arms), "candidate label")
        ok, probs, _ = mc.journal_state(Path(td.name) / "journal.jsonl")
        expect(ok, "valid journal_state: %r" % (probs,))
        ok2, probs2 = mc.journal_verify(Path(td.name) / "journal.jsonl",
                                        dec["pairs"], "d240", dec["outcome"],
                                        mc.DEFAULT_INTERRUPTION_NS, "y12", False)
        expect(ok2, "valid journal_verify: %r" % (probs2,))
        return "candidate label/order; journal_state+verify closed"
    finally:
        td.cleanup()


def t03_pair_cap_before_build():
    original = mc.evaluate_pair
    calls = []

    def explode(*a, **k):
        calls.append(1)
        raise AssertionError("evaluate_pair reached before pair cap check")

    mc.evaluate_pair = explode
    try:
        for bad in (0, -1, 11, 10 ** 6, True):
            with tempdir() as td:
                out = Path(td) / "out"
                try:
                    dec = mc.run_comparison(MAN, RUL, "y12", out, None,
                                            mc.DEFAULT_INTERRUPTION_NS,
                                            negative=True, pairs=bad, run_id="cap")
                except Exception as exc:
                    raise AssertionError("pairs=%r crashed after building: %s"
                                         % (bad, exc))
                expect(dec.get("outcome") == "void"
                       and "frozen plan" in dec.get("reason", ""),
                       "pairs=%r not refused as void: %r" % (bad, dec))
                expect(not (out / "journal.jsonl").exists(),
                       "pairs=%r wrote journal before refusing" % (bad,))
        expect(not calls, "evaluate_pair was called for invalid pair counts")
    finally:
        mc.evaluate_pair = original
    return "0/-1/11/1e6/True refused before build/journal; cap=plan pairs"


def t04_prefixed_interruption_every_event():
    # Actual journal-with-steps=1 has identical 17-event structure, fast to crash.
    dec, recs, raw, td = run_raw(profile=TINY, pairs=2)
    td.cleanup()
    expect(recs and recs[-1]["type"] == "run_close", "tiny run not closed")
    lines = raw.splitlines(keepends=True)
    for k in range(1, len(lines)):
        with tempdir() as td2:
            p = Path(td2) / "j.jsonl"
            p.write_bytes(b"".join(lines[:k]))
            ok, probs, _ = mc.journal_state(p)
            expect(not ok and probs, "prefix of %d events verified closed" % k)
    # Crash every append boundary with real run_comparison and refuse restart.
    total = len(lines)
    for cut in range(1, total + 1):
        original = mc.journal_append
        state = {"n": 0}

        def crash(path, record):
            original(path, record)
            state["n"] += 1
            if state["n"] == cut:
                raise RuntimeError("simulated crash after journal event %d" % cut)

        mc.journal_append = crash
        try:
            with tempdir() as td2:
                out = Path(td2)
                try:
                    mc.run_comparison(MAN, RUL, "y12", out, TINY,
                                      mc.DEFAULT_INTERRUPTION_NS, negative=True,
                                      pairs=2, run_id="crash")
                except RuntimeError:
                    pass
                ok, probs, _ = mc.journal_state(out / "journal.jsonl")
                if cut < total:
                    expect(not ok, "cut %d/%d verified closed: %r"
                           % (cut, total, probs))
                    before = (out / "journal.jsonl").read_bytes()
                    restart = mc.run_comparison(MAN, RUL, "y12", out, TINY,
                                                mc.DEFAULT_INTERRUPTION_NS,
                                                negative=True, pairs=2, run_id="re")
                    expect(restart.get("outcome") == "void"
                           and "strictly closed" in restart.get("reason", ""),
                           "cut %d restart not refused: %r" % (cut, restart))
                    expect((out / "journal.jsonl").read_bytes() == before,
                           "cut %d restart appended to partial journal" % cut)
                    expect(not (out / "decision.json").exists(),
                           "cut %d wrote decision" % cut)
                else:
                    expect(ok, "complete journal after final append rejected: %r"
                           % (probs,))
        finally:
            mc.journal_append = original
    return "%d event prefixes and crash/restart boundaries checked" % (total - 1)


def t05_intra_hook_every_pair():
    for p in (0, 1):
        with tempdir() as td:
            out = Path(td)
            dec = mc.run_comparison(MAN, RUL, "y12", out, TINY,
                                    mc.DEFAULT_INTERRUPTION_NS, negative=True,
                                    pairs=2, run_id="int", interrupt_after=p)
            expect(dec.get("outcome") == "interrupted" and "pairs" not in dec,
                   "interrupt_after=%d result %r" % (p, dec))
            expect(not (out / "decision.json").exists(), "interrupt wrote decision")
            ok, probs, _ = mc.journal_state(out / "journal.jsonl")
            expect(not ok and any("never be resumed" in x for x in probs),
                   "interrupted journal %d: %r" % (p, probs))
    return "interrupt_after 0 and 1 return interrupted, no decision, unclosed"


def t06_forged_missing_redundant_wrong_epoch_zero_gap():
    dec, base, raw = valid_journal()
    raw = encode(base)
    # valid baseline
    with tempdir() as td2:
        p = Path(td2) / "j.jsonl"
        p.write_bytes(raw)
        expect(mc.journal_state(p)[0], "base journal invalid: %r" % (mc.journal_state(p),))

    def check_bad(label, recs, verify_expected=False):
        with tempdir() as td2:
            p = Path(td2) / "j.jsonl"
            p.write_bytes(encode(recs))
            if verify_expected:
                ok, probs = mc.journal_verify(p, dec["pairs"], "d240",
                                              dec["outcome"],
                                              mc.DEFAULT_INTERRUPTION_NS, "y12", True)
                expect(not ok and probs, "forged closure accepted: %s" % label)
            else:
                ok, probs, _ = mc.journal_state(p)
                expect(not ok and probs, "bad journal accepted: %s" % label)

    def find(recs, typ, **kw):
        return next(i for i, r in enumerate(recs) if r["type"] == typ
                    and all(r.get(k) == v for k, v in kw.items()))

    # forged label (negative candidate recorded as candidate_arm)
    m = copy.deepcopy(base)
    i = find(m, "arm_open", pair=0, slot="candidate")
    m[i]["arm"] = "y12"
    check_bad("forged negative label", m)

    # forged order on pair 0
    m = copy.deepcopy(base)
    for j in (find(m, "arm_open", pair=0, slot="baseline"),
              find(m, "arm_close", pair=0, slot="baseline")):
        m[j]["order"] = "BA"
    check_bad("forged order", m)

    # forged wrong epoch on arm (both open/close)
    m = copy.deepcopy(base)
    for j in (find(m, "arm_open", pair=0, slot="baseline"),
              find(m, "arm_close", pair=0, slot="baseline")):
        m[j]["epoch"] = 99
    check_bad("wrong arm epoch", m)

    # wrong lease epoch sequence
    m = copy.deepcopy(base)
    for i, r in enumerate(m):
        if r["type"] in ("lease_open", "lease_close") and r["epoch"] == 0:
            r["epoch"] = 5
    check_bad("wrong lease epoch", m)

    # forged arm delta
    m = copy.deepcopy(base)
    i = find(m, "interruption", scope="arms", pair=0)
    m[i]["delta"] += 1
    check_bad("forged arm delta", m)

    # forged pair delta
    m = copy.deepcopy(base)
    i = find(m, "interruption", scope="pairs", pair=0)
    m[i]["delta"] -= 1
    check_bad("forged pair delta", m)

    # missing interruption between arms (record removed)
    m = copy.deepcopy(base)
    del m[find(m, "interruption", scope="arms", pair=0)]
    check_bad("missing arm interruption", m)

    # missing pair gap (record removed)
    m = copy.deepcopy(base)
    del m[find(m, "interruption", scope="pairs", pair=0)]
    check_bad("missing between-pair gap", m)

    # missing arm close
    m = copy.deepcopy(base)
    del m[find(m, "arm_close", pair=1, slot="baseline")]
    check_bad("missing arm_close", m)

    # missing run_close
    m = copy.deepcopy(base)
    m.pop()
    check_bad("missing run_close", m)

    # redundant interruption
    m = copy.deepcopy(base)
    i = find(m, "interruption", scope="arms", pair=0)
    m.insert(i + 1, copy.deepcopy(m[i]))
    check_bad("redundant interruption", m)

    # redundant lease_close
    m = copy.deepcopy(base)
    i = find(m, "lease_close", epoch=0)
    m.insert(i + 1, copy.deepcopy(m[i]))
    check_bad("redundant lease_close", m)

    # forged closure status/outcome via exact binding
    m = copy.deepcopy(base)
    i = find(m, "arm_close", pair=0, slot="candidate")
    m[i]["status"] = "failed" if m[i]["status"] != "failed" else "ok"
    check_bad("forged arm status", m, verify_expected=True)
    m = copy.deepcopy(base)
    m[-1]["outcome"] = "change" if m[-1]["outcome"] != "change" else "no_change"
    check_bad("forged run outcome", m, verify_expected=True)

    # lone close / mismatched run_id
    check_bad("lone run_close", [{"type": "run_close", "run_id": "x",
                                 "outcome": "no_change"}])
    check_bad("mismatched run_id", [
        {"type": "run_open", "run_id": "a", "candidate": "y12", "negative": True},
        {"type": "run_close", "run_id": "b", "outcome": "no_change"}])

    # partial start: drop run_open and start mid-journal
    check_bad("partial start", copy.deepcopy(base[1:]))
    # partial start at arbitrary mid-record
    check_bad("partial start at arm_open", copy.deepcopy(base[2:]))

    # zero gap: real run with interruption_ns=0 produces delta 0/ns 0, unclosed
    dec0, recs0, raw0, td0 = run_raw(profile=TINY, pairs=2, interruption_ns=0)
    try:
        ai = next(r for r in recs0 if r["type"] == "interruption"
                  and r.get("scope") == "arms")
        expect(ai["delta"] == 0 and ai["ns"] == 0, "zero-gap record not emitted")
        ok, probs, _ = mc.journal_state(Path(td0.name) / "journal.jsonl")
        expect(not ok and any("positive integer" in x or "below declared" in x
                             for x in probs), "zero-gap journal closed: %r" % (probs,))
    finally:
        td0.cleanup()
    return "forged/missing/redundant/wrong epoch/partial start/zero gap all refused"


def t07_valid_controls_full_pairs():
    dec, recs, raw, td = run_raw(profile=FAST, pairs=10, noise_band=0.001)
    try:
        expect(dec["outcome"] == "change" and dec["direction"] == "improvement",
               "positive control %r/%r" % (dec["outcome"], dec.get("direction")))
        expect(recs[-1]["type"] == "run_close" and recs[-1]["outcome"] == "change",
               "positive run_close")
        expect(mc.journal_state(Path(td.name) / "journal.jsonl")[0],
               "positive journal not closed")
        gaps = [r for r in recs if r["type"] == "interruption"
                and r.get("scope") == "pairs"]
        expect(len(gaps) == 9 and all(g["delta"] >= mc.DEFAULT_INTERRUPTION_NS
                                      for g in gaps), "pair gaps not emitted")
        # alternation actual arm_open sequence: AB BA ...
        firsts = []
        seen = set()
        for r in recs:
            if r["type"] == "arm_open" and r["pair"] not in seen:
                seen.add(r["pair"])
                firsts.append((r["pair"], r["slot"], r["order"]))
        expect(firsts == [(p, "baseline" if p % 2 == 0 else "candidate",
                           "AB" if p % 2 == 0 else "BA") for p in range(10)],
               "actual first arm sequence wrong: %r" % (firsts,))
        return "10-pair positive: AB/BA actual order, 9 inter-pair gaps, closure"
    finally:
        td.cleanup()


TESTS = [
    ("T01 valid AB/BA negative journal binding", t01_valid_ab_ba_negative_binding),
    ("T02 valid candidate label/journal closed", t02_valid_positive_label_and_closed),
    ("T03 pair cap before build", t03_pair_cap_before_build),
    ("T04 interruption at every journal event", t04_prefixed_interruption_every_event),
    ("T05 interrupt_after every pair", t05_intra_hook_every_pair),
    ("T06 forged/missing/redundant/epoch/zero-gap", t06_forged_missing_redundant_wrong_epoch_zero_gap),
    ("T07 full 10-pair valid controls", t07_valid_controls_full_pairs),
]


def main():
    failed = 0
    for name, fn in TESTS:
        try:
            detail = fn()
            print("PASS %s: %s" % (name, detail))
        except Exception as exc:
            failed += 1
            print("FAIL %s: %s: %s" % (name, type(exc).__name__, exc))
    print("SUMMARY %d total, %d passed, %d failed"
          % (len(TESTS), len(TESTS) - failed, failed))
    for item in CACHE.values():
        item[3].cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
