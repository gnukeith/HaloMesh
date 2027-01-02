#!/usr/bin/env python3
"""d236 v1 controls: mf3 37 suite, d140 8 modes/65 mutations, v4==v5 diff, strict v1 rows."""
import copy, json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
V4 = ROOT / "consumer" / "validate_frames_v4.py"
V5 = ROOT / "consumer" / "validate_frames_v5.py"
OUT = ROOT / "out" / "v1ctl"; OUT.mkdir(parents=True, exist_ok=True)
CYCLE = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
fails, checks, rows = [], 0, []
def ck(name, cond, detail=""):
    global checks; checks += 1
    if not cond: fails.append(f"{name}: {detail}")
def run(reader, cap, fin=None, extra=(), tag="x"):
    rp = OUT / f"{tag}.json"
    cmd = [sys.executable, str(reader), str(cap)]
    if fin is not None: cmd += ["--final-snapshot", str(fin)]
    cmd += ["--json", str(rp), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return p.returncode, (json.loads(rp.read_text()) if rp.is_file() else {}), p.stdout
def codes(d): return sorted({f["code"] for f in d.get("findings", [])})
def acct(d):
    v = list(d.get("accounting", {}).values()); return v[0] if len(v) == 1 else {}
def blocks(d): return sorted({b["code"] for b in d.get("eligibility", {}).get("block_reasons", [])})
def row(tag, rc, d, verdict, valid, elig):
    rows.append({"tag": tag, "exit": rc, "verdict": d.get("verdict"),
                 "validity": d.get("capture_validity"), "eligible": d.get("eligibility", {}).get("performance_eligible"),
                 "codes": codes(d), "blocks": blocks(d)})
    ck(f"{tag}.verdict", d.get("verdict") == verdict, f"{d.get('verdict')} want {verdict} c={codes(d)}")
    ck(f"{tag}.validity", d.get("capture_validity") == valid, d.get("capture_validity"))
    if elig is not None:
        ck(f"{tag}.eligible", d.get("eligibility", {}).get("performance_eligible") is elig, blocks(d))
    ck(f"{tag}.task", d.get("task_success") is None)
    ck(f"{tag}.exit", rc == (0 if verdict == "clean" or (verdict == "loss" and rc == 0) else 1), rc)
# 1. mf3 37 suite frames: v4 == v5 on all v1 semantics
mf3 = ROOT / "mf3suite"
caps = sorted(mf3.glob("frames/*.jsonl")) + sorted(mf3.glob("frames/neg/*.jsonl"))
ck("mf3.frames_present", len(caps) >= 37, len(caps))
old_acct_keys = ("step_frames", "scope", "accounting_complete", "committed_tokens",
                 "committed_tokens_run_total", "emitted_tokens_delivery_accepted",
                 "refused_tokens", "suppressed_tokens", "unattempted_tokens",
                 "unattributed_commits_recorded", "unattributed_commits_unknown",
                 "unknown_records", "unknown_record_outcomes", "unknown_fields",
                 "steps_without_telemetry_record", "engine_step_counter_last_record",
                 "engine_step_counter_terminal", "callback_ms", "callback_ms_source")
for cap in caps:
    fin = cap.with_name(cap.name.replace(".jsonl", ".final.json"))
    # neg negatives share source final? try exist
    if not fin.is_file():
        fin = None
    tag = cap.stem
    rc4, d4, _ = run(V4, cap, fin, tag="v4_" + tag)
    rc5, d5, _ = run(V5, cap, fin, tag="v5_" + tag)
    ck(f"diff.{tag}.rc", rc4 == rc5, f"{rc4} != {rc5}")
    ck(f"diff.{tag}.verdict", d4.get("verdict") == d5.get("verdict"), f"{d4.get('verdict')} vs {d5.get('verdict')}")
    ck(f"diff.{tag}.codes", codes(d4) == codes(d5), f"{codes(d4)} vs {codes(d5)}")
    ck(f"diff.{tag}.valid", d4.get("capture_validity") == d5.get("capture_validity"))
    ck(f"diff.{tag}.elig", d4["eligibility"]["performance_eligible"] == d5["eligibility"]["performance_eligible"])
    ck(f"diff.{tag}.blocks", blocks(d4) == blocks(d5), f"{blocks(d4)} vs {blocks(d5)}")
    a4, a5 = acct(d4), acct(d5)
    for k in old_acct_keys:
        ck(f"diff.{tag}.acct.{k}", a4.get(k) == a5.get(k), f"{a4.get(k)!r} vs {a5.get(k)!r}")
    r4 = {k: v for k, v in (d4.get("runs") or [{}])[0].items() if k in ("run","frames","steps","complete","terminal","unknown_records","steps_without_telemetry_record","engine_step_counter_last_record","engine_step_counter_terminal","callback_time_unaccounted","detail_frames","failed_steps","failed_streams","cancelled","unverified_failed","unverified_cancelled","unverified_partial","delivery")}
    r5 = {k: v for k, v in (d5.get("runs") or [{}])[0].items() if k in r4}
    ck(f"diff.{tag}.run", r4 == r5, f"{r4} vs {r5}")
# 2. d140 modes + 65 mutations through pair_repro (base mf3 assertions unchanged, v5 side)
pp = ROOT / "results_paired.json"
if pp.is_file():
    pr = json.loads(pp.read_text())
    ck("d140.base_reproduces", not pr.get("d140_base_failures"), pr.get("d140_base_failures"))
    ck("d140.pair_failures_zero", not pr.get("failures"), pr.get("failures"))
    modes = {m["mode"]: m for m in pr["modes"]}
    for name, verdict, elig in (("normal","clean",True),("split","clean",True),("reuse","clean",True),
                                ("refuse","clean",False),("absent","clean",False),
                                ("throw","clean",False),("prefill","clean",False),("incomplete","errors",False)):
        m = modes[name]
        ck(f"d140.{name}.verdict", m["v4_verdict"] == verdict, m["v4_verdict"])
        ck(f"d140.{name}.exit", m["v4_exit"] == (1 if verdict == "errors" else 0), m["v4_exit"])
        ck(f"d140.{name}.elig", m["v4_eligible"] is elig, m["v4_eligible"])
    ck("d140.throw.run_total_null", modes["throw"]["v4_committed_run_total"] is None)
    ck("d140.throw.unattrib_null", modes["throw"]["v4_unattributed_unknown"] is None)
    ck("d140.prefill.run_total_null", modes["prefill"]["v4_committed_run_total"] is None)
    ck("d140.prefill.callback", modes["prefill"]["v4_callback_ms"] not in (None, 0, 0.0))
    ck("d140.gaps_errors", len([m for m in pr["mutations"] if m["expect_clean_d140"] and m["mutations"] and m["v4_verdict"] != "errors"]) == 0)
else:
    ck("d140.results_paired_present", False, "run tests/v1/pair_repro.py first")
# 3. strict v1 rows on mf3suite frames
for name in ("cancelled_failed", "combined"):
    cap, fin = mf3/"frames"/f"{name}.jsonl", mf3/"frames"/f"{name}.final.json"
    rc, d, _ = run(V5, cap, fin, tag="strict_" + name); a = acct(d)
    row("strict_" + name, rc, d, "clean", "valid", False)
    ck(f"strict_{name}.unknown", "unknown_record_counts" in codes(d))
    ck(f"strict_{name}.nulls", a.get("committed_tokens_run_total") is None and a.get("unattributed_commits_unknown") is None)
    ck(f"strict_{name}.blocks", {"unknown_accounting","unknown_record_counts","accounted_failure"} <= set(blocks(d)))
for name, elig in (("healthy_inline", None), ("delivery_refused", False)):
    cap, fin = mf3/"frames"/f"{name}.jsonl", mf3/"frames"/f"{name}.final.json"
    rc, d, _ = run(V5, cap, fin, tag="strict_" + name)
    row("strict_" + name, rc, d, "clean", "valid", elig)
    ck(f"strict_{name}.accounting", acct(d).get("accounting_complete") is True, acct(d).get("accounting_complete"))
    if elig is False: ck(f"strict_{name}.block", "delivery_incomplete" in blocks(d), blocks(d))
# loss vs allow-loss
cap, fin = mf3/"frames"/"generation_overflow.jsonl", mf3/"frames"/"generation_overflow.final.json"
rc, d, _ = run(V5, cap, fin, tag="v1_loss"); row("v1_loss", rc, d, "loss", "invalid", False)
rc2, d2, out2 = run(V5, cap, fin, ("--allow-loss",), tag="v1_loss_allow")
ck("v1_loss_allow.rc", rc2 == 0 and d2.get("verdict") == "loss" and "WARNING" in out2)
# invalid-success: null->0 on failed record; v1 snapshot v2 key; v2 schema no key
cap, fin = mf3/"frames"/"cancelled_failed.jsonl", mf3/"frames"/"cancelled_failed.final.json"
fr = [json.loads(l) for l in cap.read_text().splitlines() if l.strip()]
sn = json.loads(fin.read_text())
hit = False
for o in fr:
    if o.get("event") == "step":
        for r in o.get("slots", []):
            if r.get("outcome") in ("failed", "cancelled") and r.get("committed") is None:
                r["committed"] = 0; hit = True; break
    if hit: break
d = OUT/"null0"; d.mkdir(exist_ok=True)
(d/"capture").write_bytes(b"".join(json.dumps(o,separators=(",",":")).encode()+b"\n" for o in fr))
(d/"final").write_text(json.dumps(sn))
rc, rep, _ = run(V5, d/"capture", d/"final", tag="null0")
ck("v1.null0.errors", rc == 1 and "unknown_as_value" in codes(rep), codes(rep))
fr = [json.loads(l) for l in (mf3/"frames"/"healthy_inline.jsonl").read_text().splitlines() if l.strip()]
sn = json.loads((mf3/"frames"/"healthy_inline.final.json").read_text())
sn["interrupted_streams"] = 0
d = OUT/"snapv2"; d.mkdir(exist_ok=True)
(d/"capture").write_bytes((mf3/"frames"/"healthy_inline.jsonl").read_bytes())
(d/"final").write_text(json.dumps(sn))
rc, rep, _ = run(V5, d/"capture", d/"final", tag="snapv2")
ck("v1.snapshot_v2_rejected", rc == 1 and "v2_key_on_v1_snapshot" in codes(rep), codes(rep))
fr = [json.loads(l) for l in (mf3/"frames"/"healthy_inline.jsonl").read_text().splitlines() if l.strip()]
for o in fr:
    if o.get("event") == "step":
        o["schema"] = "halomesh.spec_telemetry.v2"; break
d = OUT/"schemanokey"; d.mkdir(exist_ok=True)
(d/"capture").write_bytes(b"".join(json.dumps(o,separators=(",",":")).encode()+b"\n" for o in fr))
(d/"final").write_text((mf3/"frames"/"healthy_inline.final.json").read_text())
rc, rep, _ = run(V5, d/"capture", d/"final", tag="schemanokey")
ck("v1.v2_no_key_rejected", rc == 1 and "bad_schema" in codes(rep), codes(rep))
# real MF8 v1 compact snapshots accepted
for name, want_comm in (("normal", 8), ("split", 96), ("cancel", 2)):
    p = ROOT/"out/mf8"/name
    rc, d, _ = run(V5, p/"capture", p/"final", tag="compact_" + name)
    row("compact_" + name, rc, d, "clean", "valid", name == "normal" or name == "split")
    ck(f"compact_{name}.committed", acct(d).get("committed_tokens") == want_comm, acct(d).get("committed_tokens"))
(OUT/"summary.json").write_text(json.dumps({"checks": checks, "failures": fails, "rows": rows}, indent=1))
print(f"v1 controls: checks={checks} cases={len(rows)} failures={len(fails)}")
for f in fails[:40]: print("  FAIL:", f)
sys.exit(1 if fails else 0)
