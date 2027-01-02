#!/usr/bin/env python3
import json, pathlib, sys
W = pathlib.Path(__file__).resolve().parent.parent
OUT = W / "out" / "controls"
fail = 0; checks = 0
def ck(c, m):
    global fail, checks
    checks += 1
    if not c: fail += 1; print("FAIL", m)
for name, want_count in (("smp_boundary_exact.jsonl", True), ("smp_boundary_refused.jsonl", False)):
    raw = (OUT / name).read_text()
    ck(raw.endswith("\n"), f"{name} newline")
    fr = json.loads(raw)
    ck(fr["schema"] == ("halomesh.spec_telemetry.v2" if want_count else "halomesh.spec_telemetry.v1"),
       f"{name} schema")
    if want_count:
        ck("decisions" in fr and "decisions_refused" not in fr, f"{name} decisions full")
        ck(len(raw) == 65536, f"{name} exact 65536 got {len(raw)}")
        ck(all(len(x["smp"]) == 9 for x in fr["decisions"]), "smp width 9")
    else:
        ck("decisions" not in fr and "decisions_refused" in fr, f"{name} refused marker")
        ck(len(raw) + 1 <= 65536, f"{name} bounded {len(raw)}")
        m = fr["decisions_refused"]
        ck(m["limit_bytes"] == 65536 and m["need_bytes"] > 65536 and m["count"] >= 1,
           f"{name} marker {m}")
ck(fail == 0, "failures")
print(f"SMP JSON checks={checks} failed={fail}")
sys.exit(1 if fail else 0)
