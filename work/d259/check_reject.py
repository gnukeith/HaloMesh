#!/usr/bin/env python3
"""Apply D259 rejection criteria to combined matrix/minimal/submitlast outputs."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

def load(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("call="):
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
            d[kv["call"]] = kv
    return d

orig = load(HERE / "logs/matrix_orig.txt")
comb = load(HERE / "logs/matrix_combined.txt")
issues = []

# 1. Invalid late layout: original returns BAD_LAYOUT (22) on the first call.
inv = [k for k in orig
       if k.startswith("badlayout/") and k.endswith("/first")
       and orig[k]["status"] == "22"]
if not inv:
    issues.append("no invalid layout cases found")
for k in inv:
    o, c = orig[k], comb[k]
    if c["status"] != "22":
        issues.append(f"{k}: status {c['status']} != 22")
    for f, want in (("subs", "0"), ("pub_n", "0"), ("cb_rows", "0"),
                    ("scattered", "0"), ("pending", "0"),
                    ("reader_failed", "0"), ("oracle", "0")):
        if c[f] != want:
            issues.append(f"{k}: {f}={c[f]} != {want}")
    if c["sink"] != o["sink"]:
        issues.append(f"{k}: sink changed on invalid layout")
    nk = k[:-len("/first")] + "/next"
    if nk in orig:
        if orig[nk]["status"] == "0" and comb[nk]["status"] != "0":
            issues.append(f"{nk}: next valid request failed")
        for f in ("status", "ready", "pub_n", "pub_seq", "cb_rows", "cb_bad",
                  "oracle"):
            if orig[nk].get(f) != comb[nk].get(f):
                issues.append(f"{nk}: next {f} {comb[nk].get(f)} != {orig[nk].get(f)}")

# 2. Any adversarial case where original serves the next call OK and combined fails.
for k in orig:
    if k.endswith("/next") and orig[k]["status"] == "0" and comb[k]["status"] != "0":
        issues.append(f"{k}: next valid request failure {comb[k]['status']}")

# 3. No callback or publication difference under any adversarial case.
adv_prefix = ("badlayout/", "fault/", "dup8192fault/", "topupfault/",
              "submit/", "malformed/", "cancel/", "timeout/", "poison/",
              "cb_abort", "cb_cancel")
for k in orig:
    if not k.startswith(adv_prefix):
        continue
    if k.startswith("badlayout/") and orig[k]["status"] == "0":
        continue
    for f in ("cb_rows", "cb_bad", "cb_depth", "cb_reentry", "cancel", "oracle"):
        if orig[k].get(f) != comb[k].get(f):
            issues.append(f"{k}: callback {f} {comb[k].get(f)} != {orig[k].get(f)}")
    for f in ("pub_n", "pub_seq", "ready"):
        if orig[k].get(f) != comb[k].get(f):
            issues.append(f"{k}: publication {f} {comb[k].get(f)} != {orig[k].get(f)}")
    if int(comb[k]["subs"]) > int(orig[k]["subs"]):
        issues.append(f"{k}: extra submit {orig[k]['subs']}->{comb[k]['subs']}")

# 4. dup8192 success/fault read set equals original.
for k in orig:
    if k.startswith("dup8192fault/") or k.startswith("late/dup8192/"):
        for f in ("subs", "bytes", "distinct", "offhash", "offfirst"):
            if orig[k].get(f) != comb[k].get(f):
                issues.append(f"{k}: read set {f} {comb[k].get(f)} != {orig[k].get(f)}")

# 5. First/last submit failure + retry: first call and next status match original.
so = load(HERE / "logs/submitlast_orig.txt")
sc = load(HERE / "logs/submitlast_combined.txt")
for k in so:
    for f in ("status", "subs", "reader_failed", "pending", "queued",
              "pub_n", "cb_rows", "oracle", "fault"):
        if so[k].get(f) != sc[k].get(f):
            issues.append(f"{k}: submitlast {f} {sc[k].get(f)} != {so[k].get(f)}")

# 6. Minimal counterexample set strict parity (excluding slot_active on FATAL).
mo = load(HERE / "logs/minimal_orig.txt")
mc = load(HERE / "logs/minimal_combined.txt")
for k in mo:
    for f in ("status", "ready", "pub_n", "pub_seq", "cancel", "cb_rows",
              "cb_bad", "oracle", "reader_failed", "pending", "queued",
              "cqback", "fault"):
        if mo[k].get(f) != mc[k].get(f):
            issues.append(f"{k}: minimal {f} {mc[k].get(f)} != {mo[k].get(f)}")

print(f"invalid_late_layout_cases={len(inv)}")
print(f"adversarial_cases_checked={sum(1 for k in orig if k.startswith(adv_prefix))}")
print(f"reject_issues={len(issues)}")
for x in issues:
    print("REJECT", x)
print("VERDICT", "PASS" if not issues else "REJECT")
sys.exit(0 if not issues else 1)
