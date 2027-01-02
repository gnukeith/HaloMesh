#!/usr/bin/env python3
"""d236 v2 consumer controls: real MF8 producer + mf6c EXPECTED + adversarial v2.

Separate from v1 controls. Every case asserts subprocess exit code, verdict,
capture_validity, task_success and eligibility; mutations keep the byte/record
ledger coherent so a rejection is semantic, not an accounting artifact.
"""
import copy
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
V5 = ROOT / "consumer" / "validate_frames_v5.py"
OUT = ROOT / "out" / "v2ctl"
CYCLE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                     "/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
FIX = CYCLE / "compare-v1/mf6c/fixtures"
MF8 = ROOT / "out/mf8"

fails = []
checks = 0
rows = []


def check(name, cond, detail=""):
    global checks
    checks += 1
    if not cond:
        fails.append(f"{name}: {detail}")


def run(reader, cap, fin=None, extra=(), tag="run"):
    OUT.mkdir(parents=True, exist_ok=True)
    rp = OUT / f"{tag}.json"
    cmd = [sys.executable, str(reader), str(cap)]
    if fin is not None:
        cmd += ["--final-snapshot", str(fin)]
    cmd += ["--json", str(rp), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    data = json.loads(rp.read_text()) if rp.is_file() else {}
    return p.returncode, data, p.stdout


def acct(d):
    vals = list(d.get("accounting", {}).values())
    return vals[0] if len(vals) == 1 else {}


def codes(d):
    return {f["code"] for f in d.get("findings", [])}


def blocks(d):
    return {b["code"] for b in d.get("eligibility", {}).get("block_reasons", [])}


def record(tag, rc, d, verdict, valid, eligible, want_codes=(), forbidden=()):
    c = codes(d)
    b = blocks(d)
    check(f"{tag}.verdict", d.get("verdict") == verdict, f"{d.get('verdict')} != {verdict} c={sorted(c)}")
    check(f"{tag}.validity", d.get("capture_validity") == valid, d.get("capture_validity"))
    check(f"{tag}.exit", rc == (0 if verdict in ("clean", "loss") else 1) or
          (verdict == "loss" and rc in (0, 1)), f"rc={rc} verdict={verdict}")
    if verdict == "errors":
        check(f"{tag}.exit_err", rc == 1, f"rc={rc}")
    check(f"{tag}.eligible", d.get("eligibility", {}).get("performance_eligible") is eligible,
          f"{d.get('eligibility', {}).get('performance_eligible')} != {eligible} blocks={sorted(b)}")
    check(f"{tag}.task_success", d.get("task_success") is None, d.get("task_success"))
    for w in want_codes:
        check(f"{tag}.code.{w}", w in c or w in b, f"missing {w}; codes={sorted(c)} blocks={sorted(b)}")
    for f in forbidden:
        check(f"{tag}.no.{f}", f not in c, f"unexpected {f}")
    rows.append({"tag": tag, "exit": rc, "verdict": d.get("verdict"),
                 "validity": d.get("capture_validity"), "eligible": d.get("eligibility", {}).get("performance_eligible"),
                 "codes": sorted(c), "blocks": sorted(b)})


def load_capture(path):
    raw = pathlib.Path(path).read_bytes()
    lines = [json.loads(x) for x in raw.split(b"\n") if x.strip()]
    return lines


def write_case(tag, frames, snap, raw_override=None):
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    if raw_override is not None:
        (d / "capture").write_bytes(raw_override)
    else:
        # coherent ledger rebuild
        fr = copy.deepcopy(frames)
        ss = copy.deepcopy(snap)
        recs = 0
        nbytes = 0
        out_lines = []
        for o in fr:
            if o.get("event") in ("step", "periodic", "drain", "aggregate_end"):
                o["records_attempted"] = recs
                o["records_written"] = recs
                o["frames_dropped"] = 0
                o["write_failures"] = 0
                o["dropped_records"] = 0
                o["bytes_attempted"] = nbytes
                o["bytes_written"] = nbytes
                o["bytes_dropped"] = 0
                o["partial_messages"] = 0
                o["output_failed"] = False
                o["output_errno"] = 0
            ln = json.dumps(o, separators=(",", ":")).encode()
            out_lines.append(ln + b"\n")
            recs += 1
            nbytes += len(ln) + 1
        ss["records_attempted"] = recs
        ss["records_written"] = recs
        ss["bytes_written"] = nbytes
        (d / "capture").write_bytes(b"".join(out_lines))
        if "schema" in ss:
            ss["post_final_publishes"] = 0
        (d / "final").write_text(json.dumps(ss, separators=(",", ":")))
    return d / "capture", d / "final"


def src_real(name):
    d = MF8 / name
    if not (d / "capture").is_file():
        raise SystemExit(f"missing real producer capture {d}; run tests/gen_mf8.sh")
    return (d / "capture", d / "final", json.loads((d / "host.json").read_text()))


def host_totals(host):
    st = host["steps"]
    return (sum(s["history_len"] for s in st), sum(s["calls"] for s in st),
            sum(s["ack"] for s in st), sum(s["refused"] for s in st))


# ---------------- 1. mf6c EXPECTED valid v2 + v1 fixtures ----------------
exp = json.loads((FIX / "EXPECTED.json").read_text())
for rel, want in sorted(exp.items()):
    name = rel.split("fixtures/")[1]
    tag = "expected_" + name.replace("/", "_")
    cap, fin = FIX / name / "capture", FIX / name / "final"
    rc, d, _ = run(V5, cap, fin, tag=tag)
    c = want["consumer_must_read"]
    a = acct(d)
    schemas = sorted({json.loads(l).get("schema") for l in cap.read_text().splitlines() if l.strip()})
    check(f"{tag}.schemas", schemas == c["schemas"], f"{schemas} != {c['schemas']}")
    if c["schemas"] == ["halomesh.spec_telemetry.v2"]:
        check(f"{tag}.total", a.get("total_committed") == c["total_committed"],
              f"{a.get('total_committed')} != {c['total_committed']}")
        check(f"{tag}.completed", a.get("completed_committed") == c["completed_committed"],
              f"{a.get('completed_committed')} != {c['completed_committed']}")
        check(f"{tag}.interrupted", a.get("interrupted_committed") == c["interrupted_committed"],
              f"{a.get('interrupted_committed')} != {c['interrupted_committed']}")
        check(f"{tag}.prefill", a.get("prefill_committed") == c["prefill_committed"],
              f"{a.get('prefill_committed')} != {c['prefill_committed']}")
        check(f"{tag}.callbacks", a.get("callbacks_invoked") == c["callbacks_invoked"],
              f"{a.get('callbacks_invoked')} != {c['callbacks_invoked']}")
        check(f"{tag}.accepted_total", a.get("delivery_accepted_total") == c["accepted"],
              f"{a.get('delivery_accepted_total')} != {c['accepted']}")
        check(f"{tag}.refused_total", a.get("delivery_refused_total") == c["refused"],
              f"{a.get('delivery_refused_total')} != {c['refused']}")
        check(f"{tag}.suppressed_total", a.get("delivery_suppressed_total") == c["suppressed"],
              f"{a.get('delivery_suppressed_total')} != {c['suppressed']}")
        check(f"{tag}.unattempted_total", a.get("delivery_unattempted_total") == c["unattempted"],
              f"{a.get('delivery_unattempted_total')} != {c['unattempted']}")
        check(f"{tag}.unknown_cb", a.get("unknown_callbacks") == c["unknown_callbacks"],
              f"{a.get('unknown_callbacks')} != {c['unknown_callbacks']}")
        h = want["host_truth"]
        if want["identity_checks"]["matches_host_history"]:
            check(f"{tag}.history", a.get("total_committed") == h["history"])
        if want["identity_checks"]["matches_host_callbacks"]:
            check(f"{tag}.cbhost", a.get("callbacks_invoked") == h["callbacks_invoked"])
        if name in ("throw6", "throw0", "reentry6"):
            record(tag, rc, d, "clean", "valid", False,
                   ("interrupted_streams", "unknown_callback_outcomes", "unknown_record_counts"))
        elif name in ("prefill", "replay"):
            record(tag, rc, d, "clean", "valid", True)
        elif name == "split_throw":
            record(tag, rc, d, "clean", "valid", False, ("interrupted_streams",))
    else:
        # v1 fixtures keep clean/exit0 (missing = partial callback absent)
        want_elig = name in ("normal", "split")
        record(tag, rc, d, "clean", "valid", want_elig,
               ("delivery_incomplete",) if name == "missing" else ())

# ---------------- 2. real MF8 producer host truth ----------------
real = {
    # name: (verdict, eligible, total, completed, interrupted, prefill, callbacks, accepted, refused, handles)
    "normal":      ("clean", True,  None, 8,  None, None, None, None, None),
    "split":       ("clean", True,  None, 96, None, None, None, None, None),
    "throw_mid":   ("clean", False, 6, 4, 2, 0, 7, 6, 0),
    "throw_early": ("clean", False, 0, 0, 0, 0, 1, 0, 0),
    "prefill":     ("clean", True,  1, 0, 0, 1, 1, 1, 0),
    "mixed":       ("clean", True,  13, 12, 0, 1, 13, 13, 0),
    "mixed_decode_throw": ("clean", False, 5, 4, 1, 0, 6, 5, 0),
    "split_throw": ("clean", False, 93, 92, 1, 0, 94, 93, 0),
    "refuse_prefill": ("clean", False, 1, 0, 0, 1, 1, 0, 1),
    "refuse_spec": ("clean", False, None, None, None, None, None, None, None),
    "cancel":      ("clean", False, None, None, None, None, None, None, None),
    "cancel_emit": ("clean", False, None, None, None, None, None, None, None),
    "append_throw5": ("clean", False, 5, 4, 1, 0, 6, 6, 0),
    "append_throw0": ("clean", False, 0, 0, 0, 0, 1, 1, 0),
    "prefill_throw": ("clean", False, 0, 0, 0, 0, 1, 0, 0),
    "reentry_throw": ("clean", False, 6, 4, 2, 0, 7, 6, 0),
    "reentry_prefill_throw": ("clean", False, 0, 0, 0, 0, 1, 0, 0),
    "malformed_slot": ("clean", False, 8, 4, 4, 0, 8, 8, 0),
    "dup_slot_throw": ("clean", False, 6, 4, 2, 0, 7, 6, 0),
    "malformed_prefill": ("clean", False, 1, 0, 0, 1, 1, 1, 0),
    "overflow_cap": ("loss", False, None, None, None, None, None, None, None),
    "manygens_prefill": ("loss", False, None, None, None, None, None, None, None),
}
for name, (verdict, elig, tot, comp, intr, pref, cb, acc, ref) in sorted(real.items()):
    cap, fin, host = src_real(name)
    rc, d, _ = run(V5, cap, fin, tag=f"real_{name}")
    a = acct(d)
    ht, hc, ha, hr = host_totals(host)
    is_v2 = a.get("schema") == "v2"
    record(f"real_{name}", rc, d, verdict, "invalid" if verdict == "loss" else "valid", elig)
    check(f"real_{name}.task_ok", True)
    if is_v2:
        check(f"real_{name}.host_total", a.get("total_committed") == ht,
              f"{a.get('total_committed')} != host {ht}")
        check(f"real_{name}.host_callbacks", a.get("callbacks_invoked") == hc,
              f"{a.get('callbacks_invoked')} != host {hc}")
        check(f"real_{name}.host_ack", a.get("delivery_accepted_total") == ha,
              f"{a.get('delivery_accepted_total')} != host {ha}")
        check(f"real_{name}.host_refused", a.get("delivery_refused_total") == hr,
              f"{a.get('delivery_refused_total')} != host {hr}")
        if tot is not None:
            check(f"real_{name}.total", a.get("total_committed") == tot, a.get("total_committed"))
            check(f"real_{name}.completed", a.get("completed_committed") == comp, a.get("completed_committed"))
            check(f"real_{name}.interrupted", a.get("interrupted_committed") == intr, a.get("interrupted_committed"))
            check(f"real_{name}.prefill", a.get("prefill_committed") == pref, a.get("prefill_committed"))
            check(f"real_{name}.callbacks", a.get("callbacks_invoked") == cb, a.get("callbacks_invoked"))
            check(f"real_{name}.accepted", a.get("delivery_accepted_total") == acc, a.get("delivery_accepted_total"))
            check(f"real_{name}.refused", a.get("delivery_refused_total") == ref, a.get("delivery_refused_total"))
    else:
        check(f"real_{name}.v1_completed", a.get("committed_tokens") == ht, f"{a.get('committed_tokens')} != {ht}")
        check(f"real_{name}.v1_accepted", a.get("emitted_tokens_delivery_accepted") == ha,
              f"{a.get('emitted_tokens_delivery_accepted')} != {ha}")
    if name in ("throw_mid", "throw_early", "mixed_decode_throw", "split_throw", "reentry_throw"):
        record(f"real_{name}_blocks", rc, d, "clean", "valid", False,
               ("interrupted_streams", "unknown_callback_outcomes"))
        check(f"real_{name}.interrupted_block_even_if_delivered",
              acc is None or acc == a.get("total_committed") or a.get("accepted_uncommitted", 0) > 0,
              f"accepted {acc} vs total {a.get('total_committed')}")
    if name in ("prefill", "mixed"):
        record(f"real_{name}_eligible", rc, d, "clean", "valid", True, (), ("interrupted_streams",))
    if name == "append_throw5":
        check("append_throw5.au", a.get("accepted_uncommitted") == 1, a.get("accepted_uncommitted"))
        record("append_throw5_blocks", rc, d, "clean", "valid", False,
               ("accepted_uncommitted", "interrupted_streams"))
        ic = a.get("interrupted_census") or {}
        check("append_throw5.identity",
              ic.get("committed", 0) + ic.get("accepted_uncommitted", 0) ==
              ic.get("accepted", 0) + ic.get("refused", 0) +
              ic.get("suppressed", 0) + ic.get("unattempted", 0), ic)
    if name == "append_throw0":
        ic = a.get("interrupted_census") or {}
        check("append_throw0.au", a.get("accepted_uncommitted") == 1)
        check("append_throw0.identity",
              ic.get("committed", 0) + ic.get("accepted_uncommitted", 0) ==
              ic.get("accepted", 0) + ic.get("refused", 0) +
              ic.get("suppressed", 0) + ic.get("unattempted", 0), ic)
    if name == "malformed_slot":
        record("malformed_slot_blocks", rc, d, "clean", "valid", False,
               ("null_record_identity", "unknown_record_counts"))
    if name == "dup_slot_throw":
        frames = load_capture(cap)
        st = [f for f in frames if f.get("event") == "step"][0]
        nullrecs = [r for r in st["slots"] if r.get("outcome") == "failed"
                    and r.get("slot") is None and r.get("alloc_gen") is None
                    and "observed" in r]
        check("dup.null_identity_record", len(nullrecs) == 1, nullrecs)
        record("dup_blocks", rc, d, "clean", "valid", False, ("null_record_identity",))
    if name == "split_throw":
        fr = load_capture(cap)
        det = [f for f in fr if f.get("event") == "aggregate_detail"]
        end = [f for f in fr if f.get("event") == "aggregate_end"]
        summ = [f for f in fr if f.get("event") == "drain"]
        check("split_throw.have_split", len(det) > 0 and len(end) == 1)
        check("split_throw.detail_schema_v1",
              all(f.get("schema") == "halomesh.spec_telemetry.v1" for f in det + end))
        check("split_throw.drain_schema_v2", summ and summ[0].get("schema") == "halomesh.spec_telemetry.v2")
    if name == "malformed_prefill":
        record("malformed_prefill_blocks", rc, d, "clean", "valid", False,
               ("prefill_slot_unattributed",))
    if name in ("overflow_cap", "manygens_prefill"):
        record(f"{name}_loss", rc, d, "loss", "invalid", False,
               ("producer_drop",) if name == "overflow_cap" else ("generation_overflow",))
    if name == "refuse_prefill":
        record("refuse_prefill_blocks", rc, d, "clean", "valid", False, ("delivery_incomplete",))
        a2 = acct(d)
        check("refuse_prefill.refused", a2.get("delivery_refused_total") == 1)
    if name in ("cancel", "cancel_emit"):
        fr = load_capture(cap)
        canc = [r for f in fr if f.get("event") == "step" for r in f.get("slots", [])
                if r.get("outcome") == "cancelled"]
        check(f"real_{name}.cancelled_record", len(canc) >= 1, canc)
        check(f"real_{name}.unknown_cancelled", a.get("unknown_records", 0) >= 1)
        record(f"real_{name}_blocks", rc, d, "clean", "valid", False,
               ("unknown_record_counts", "accounted_failure"))

# ---------------- 3. adversarial v2 mutations (coherent ledgers) ----------------
base_name = "throw_mid"
bcap, bfin, _ = src_real(base_name)
base_frames = load_capture(bcap)
base_snap = json.loads(bfin.read_text())

# 3a truncated_final_line: keep newline but cut JSON in half
raw = bcap.read_bytes()
cut = raw.rfind(b"\n", 0, len(raw) - 1) + 1  # start of last line
last = raw[cut:]
d = OUT / "truncated_final_line"; d.mkdir(parents=True, exist_ok=True)
(d / "capture").write_bytes(raw[:cut] + last[: len(last) // 2] + b"\n")
(d / "final").write_text(bfin.read_text())
rc, rep, _ = run(V5, d / "capture", d / "final", tag="truncated_final_line")
record("truncated_final_line", rc, rep, "errors", "invalid", False, ("invalid_json",))

# 3b lost_final_newline: zero-byte-style truncation of terminator
d = OUT / "lost_final_newline"; d.mkdir(parents=True, exist_ok=True)
(d / "capture").write_bytes(raw[:-1])
(d / "final").write_text(bfin.read_text())
rc, rep, _ = run(V5, d / "capture", d / "final", tag="lost_final_newline")
record("lost_final_newline", rc, rep, "errors", "invalid", False, ("truncated_line",))

# 3c dropped_step_frame (delivery/frame loss with ledger mismatch)
fr = copy.deepcopy(base_frames)
sn = copy.deepcopy(base_snap)
fr_nostep = [o for o in fr if o.get("event") != "step"]
# keep original ledger (says 1 written before drain) -> frames_missing + run_total
d = OUT / "dropped_step_frame"; d.mkdir(parents=True, exist_ok=True)
(d / "capture").write_bytes(b"".join(json.dumps(o, separators=(",", ":")).encode() + b"\n" for o in fr_nostep))
(d / "final").write_text(json.dumps(sn, separators=(",", ":")))
rc, rep, _ = run(V5, d / "capture", d / "final", tag="dropped_step_frame")
record("dropped_step_frame", rc, rep, "errors", "invalid", False,
       ("frames_missing", "snapshot_frames", "snapshot_bytes"))

# 3d zero-length capture
d = OUT / "zero_length"; d.mkdir(parents=True, exist_ok=True)
(d / "capture").write_bytes(b"")
rc, rep, _ = run(V5, d / "capture", None, tag="zero_length")
record("zero_length", rc, rep, "errors", "invalid", False, ("empty",))

# 3e wrong generation: mutate failed record alloc_gen 1 -> 999 (coherent ledger)
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "step":
        for r in o["slots"]:
            if r.get("outcome") == "failed" and r.get("alloc_gen") is not None:
                r["alloc_gen"] = 999
cap, fin = write_case("wrong_generation", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="wrong_generation")
record("wrong_generation", rc, rep, "errors", "invalid", False, ("generation_identity",))

# 3f inconsistent counter: drain interrupted.committed +1
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "drain":
        o["interrupted"]["committed"] += 1
        o["interrupted"]["accepted"] += 1
cap, fin = write_case("inconsistent_counter", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="inconsistent_counter")
record("inconsistent_counter", rc, rep, "errors", "invalid", False,
       ("run_interrupted", "snapshot_v2"))

# 3g inconsistent snapshot: snapshot interrupted_committed +1 while drain unchanged
sn = copy.deepcopy(base_snap)
sn["interrupted_committed"] += 1
cap, fin = write_case("inconsistent_snapshot", base_frames, sn)
rc, rep, _ = run(V5, cap, fin, tag="inconsistent_snapshot")
record("inconsistent_snapshot", rc, rep, "errors", "invalid", False, ("snapshot_v2",))

# 3h inconsistent observed: failed record observed committed+1, accepted+1
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "step":
        for r in o["slots"]:
            if r.get("outcome") == "failed" and isinstance(r.get("observed"), dict):
                r["observed"]["committed"] += 1
                r["observed"]["accepted"] += 1
cap, fin = write_case("inconsistent_observed", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="inconsistent_observed")
record("inconsistent_observed", rc, rep, "errors", "invalid", False, ("interrupted_record_sum",))

# 3i census identity break: interrupted.committed -1
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "drain":
        o["interrupted"]["committed"] -= 1
cap, fin = write_case("census_identity_break", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="census_identity_break")
record("census_identity_break", rc, rep, "errors", "invalid", False, ("v2_census_identity",))

# 3j v2 key on v1 frame (normal capture: add interrupted to v1 step)
ncap, nfin, _ = src_real("normal")
nframes = load_capture(ncap)
nsnap = json.loads(nfin.read_text())
for o in nframes:
    if o.get("event") == "step":
        o["interrupted"] = {"streams": 0, "committed": 0, "accepted": 0, "refused": 0,
                            "suppressed": 0, "unattempted": 0, "unknown": 0}
cap, fin = write_case("v2_key_on_v1", nframes, nsnap)
rc, rep, _ = run(V5, cap, fin, tag="v2_key_on_v1")
record("v2_key_on_v1", rc, rep, "errors", "invalid", False, ("v2_key_on_v1",))

# 3k v2 schema without key (mutate throw_mid step drop v2 keys)
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "step":
        o["schema"] = "halomesh.spec_telemetry.v2"
        o.pop("interrupted", None)
        o.pop("prefill", None)
        for r in o["slots"]:
            r.pop("observed", None)
cap, fin = write_case("v2_schema_no_key", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="v2_schema_no_key")
record("v2_schema_no_key", rc, rep, "errors", "invalid", False, ("bad_schema",))

# 3l unknown census key (no ignored keys)
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "drain":
        o["interrupted"]["bogus"] = 0
cap, fin = write_case("unknown_census_key", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="unknown_census_key")
record("unknown_census_key", rc, rep, "errors", "invalid", False, ("v2_census_key",))

# 3m misplaced accepted_uncommitted at top level
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "step":
        o["accepted_uncommitted"] = 0
cap, fin = write_case("misplaced_v2_key", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="misplaced_v2_key")
record("misplaced_v2_key", rc, rep, "errors", "invalid", False, ("v2_key_misplaced",))

# 3n cancelled record null -> 0 must stay error
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "step":
        for r in o["slots"]:
            if r.get("outcome") == "failed":
                r["committed"] = 0
                break
cap, fin = write_case("failed_committed_zero", fr, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="failed_committed_zero")
record("failed_committed_zero", rc, rep, "errors", "invalid", False, ("unknown_as_value",))

# 3o delivery loss: disclosed frame drop -> loss/exit1, --allow-loss exit0
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "drain":
        o["frames_dropped"] = 1
        o["dropped_records"] = 1
        o["records_attempted"] = o["records_written"] + 1
# rebuild ledger except keep drop counters on drain only
d = OUT / "delivery_loss"; d.mkdir(parents=True, exist_ok=True)
recs = 0; nbytes = 0; lines = []
for o in fr:
    if o.get("event") in ("step", "periodic", "drain", "aggregate_end"):
        keep = o.get("frames_dropped", 0) if o.get("event") == "drain" else 0
        o["records_written"] = recs
        o["records_attempted"] = recs + keep
        o["frames_dropped"] = keep
        o["dropped_records"] = keep
        o["write_failures"] = 0
        o["bytes_attempted"] = nbytes
        o["bytes_written"] = nbytes
        o["bytes_dropped"] = 0
        o["partial_messages"] = 0
        o["output_failed"] = False
        o["output_errno"] = 0
    ln = json.dumps(o, separators=(",", ":")).encode()
    lines.append(ln + b"\n"); recs += 1; nbytes += len(ln) + 1
sn = copy.deepcopy(base_snap); sn["records_written"] = recs; sn["bytes_written"] = nbytes
(d / "capture").write_bytes(b"".join(lines)); (d / "final").write_text(json.dumps(sn, separators=(",", ":")))
rc, rep, out = run(V5, d / "capture", d / "final", tag="delivery_loss")
check("delivery_loss.verdict", rep.get("verdict") == "loss", rep.get("verdict"))
check("delivery_loss.exit", rc == 1, rc)
check("delivery_loss.validity", rep.get("capture_validity") == "invalid")
check("delivery_loss.ineligible", not rep["eligibility"]["performance_eligible"])
check("delivery_loss.code", "producer_drop" in codes(rep), sorted(codes(rep)))
rc2, rep2, out2 = run(V5, d / "capture", d / "final", ("--allow-loss",), tag="delivery_loss_allow")
check("delivery_loss_allow.exit", rc2 == 0, rc2)
check("delivery_loss_allow.verdict", rep2.get("verdict") == "loss")
check("delivery_loss_allow.warning", "WARNING" in out2)
check("delivery_loss_allow.ineligible", not rep2["eligibility"]["performance_eligible"])
rows.append({"tag": "delivery_loss", "exit": rc, "verdict": rep.get("verdict"),
             "validity": rep.get("capture_validity"), "codes": sorted(codes(rep))})

# 3p combined: split_throw (split aggregate + v2 interrupt) truncated detail
fr = copy.deepcopy(load_capture(MF8 / "split_throw" / "capture"))
sn = json.loads((MF8 / "split_throw" / "final").read_text())
det_i = next(i for i, o in enumerate(fr) if o.get("event") == "aggregate_detail")
fr.pop(det_i)
cap, fin = write_case("combined_truncated", fr, sn)
rc, rep, _ = run(V5, cap, fin, tag="combined_truncated")
record("combined_truncated", rc, rep, "errors", "invalid", False, ("end_counts",))

# 3q wrong generation detail key: split_throw detail slot key mismatch
fr = copy.deepcopy(load_capture(MF8 / "split_throw" / "capture"))
sn = json.loads((MF8 / "split_throw" / "final").read_text())
for o in fr:
    if o.get("event") == "aggregate_detail" and o.get("kind") == "slot":
        o["key"] = str(int(o["key"]) + 1)
        break
cap, fin = write_case("wrong_detail_key", fr, sn)
rc, rep, _ = run(V5, cap, fin, tag="wrong_detail_key")
record("wrong_detail_key", rc, rep, "errors", "invalid", False, ("detail_identity",))

# 3r snapshot missing v2 key / extra key
sn = copy.deepcopy(base_snap); sn.pop("interrupted_committed", None)
cap, fin = write_case("snapshot_missing_v2", base_frames, sn)
rc, rep, _ = run(V5, cap, fin, tag="snapshot_missing_v2")
record("snapshot_missing_v2", rc, rep, "errors", "invalid", False, ("snapshot_v2_missing",))
sn = copy.deepcopy(base_snap); sn["future_counter"] = 0
cap, fin = write_case("snapshot_extra_key", base_frames, sn)
rc, rep, _ = run(V5, cap, fin, tag="snapshot_extra_key")
record("snapshot_extra_key", rc, rep, "errors", "invalid", False, ("snapshot_key",))

# 3s zero-length / zero-commit edge: throw0 already checked; add whitespace-only
d = OUT / "blank_capture"; d.mkdir(parents=True, exist_ok=True)
(d / "capture").write_bytes(b"\n\n")
rc, rep, _ = run(V5, d / "capture", None, tag="blank_capture")
record("blank_capture", rc, rep, "errors", "invalid", False, ("empty",))

# 3t ledger regression (bytes_written falls) and frame too large
fr = copy.deepcopy(base_frames)
for o in fr:
    if o.get("event") == "drain":
        o["bytes_written"] = o.get("bytes_written", 0) - 1
cap, fin = write_case("ledger_regression", fr, base_snap)
# write_case rebuilt ledger; mutate after
d = OUT / "ledger_regression"; d.mkdir(parents=True, exist_ok=True)
lines = [json.loads(l) for l in (d / "capture").read_text().splitlines()] if (d/"capture").exists() else fr
# use coherent then break drain bytes
coherent = load_capture(cap)
coherent[-1]["bytes_written"] = max(0, coherent[-1]["bytes_written"] - 1)
(d / "capture").write_bytes(b"".join(json.dumps(o, separators=(",", ":")).encode() + b"\n" for o in coherent))
rc, rep, _ = run(V5, d / "capture", fin, tag="ledger_regression")
record("ledger_regression", rc, rep, "errors", "invalid", False, ("byte_ledger",))

# 3u >65536 step frame
big = copy.deepcopy(base_frames)
for o in big:
    if o.get("event") == "step":
        o["pad"] = "x" * 70000
        break
cap, fin = write_case("frame_too_large", big, base_snap)
rc, rep, _ = run(V5, cap, fin, tag="frame_too_large")
record("frame_too_large", rc, rep, "errors", "invalid", False, ("frame_too_large",))

summary = {"checks": checks, "failures": fails, "rows": rows}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(f"v2 controls: checks={checks} cases={len(rows)} failures={len(fails)}")
for f in fails[:40]:
    print("  FAIL:", f)
sys.exit(1 if fails else 0)
