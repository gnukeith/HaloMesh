#!/usr/bin/env python3
"""Independent JSON checks over D263 control/disposable fixture frames."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CTL = ROOT / "out" / "controls"
checks = 0
fails = []


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        fails.append(msg)


def load(name):
    raw = (CTL / name).read_bytes()
    lines = raw.splitlines()
    return raw, lines, [json.loads(x) for x in lines]


raw, lines, objs = load("max_one.jsonl")
check(len(raw) == len(lines[0]) + 1 and len(raw) <= 65536, "max_one line bound")
f = objs[0]
d = f["decisions"][0]
check(f["schema"] == "halomesh.spec_telemetry.v2", "max_one schema")
check(d["run"] == "0123456789abcdef", "max_one run")
check(d["emitted_in_run"] == 255 and d["o"] == 0xFFFFFFFF, "max_one eir/o max")
check(d["st"] == 0xFFFFFFFFFFFFFFFF and d["g"] == 0xFFFFFFFFFFFFFFFF, "max_one u64 max")
check(d["in"]["tok"] == 0xFFFFFFFF and d["pk"][0][1] == 0xFFFFFFFF, "max_one nested max")

raw, lines, objs = load("boundary_exact.jsonl")
check(len(raw) == 65536 and len(raw.splitlines(keepends=True)[0]) == 65536,
      f"boundary exact bytes {len(raw)}")
f = objs[0]
check(len(f["decisions"]) == 61, f"boundary exact decisions {len(f.get('decisions', []))}")
check("decisions_refused" not in f, "boundary exact no refusal")
check(f["schema"] == "halomesh.spec_telemetry.v2", "boundary exact schema")

raw, lines, objs = load("boundary_refused.jsonl")
check(len(raw) <= 65536, "boundary refused size")
f = objs[0]
r = f["decisions_refused"]
check(r == {"count": 61, "need_bytes": 65537, "limit_bytes": 65536},
      f"boundary refused marker {r}")
check("decisions" not in f and f["schema"] == "halomesh.spec_telemetry.v1",
      "boundary refused v1/base")
check(f["ok"] is True and f["committed"] == 1, "boundary refused accounting")
check(f["records_attempted"] == 0 and f["frames_dropped"] == 0,
      "boundary refused ledger pre-write")

raw, lines, objs = load("boundary_refused_v2.jsonl")
f = objs[0]
check(f["schema"] == "halomesh.spec_telemetry.v2" and "prefill" in f,
      "boundary refused v2 census kept")
check(f["decisions_refused"]["count"] == 61 and
      f["decisions_refused"]["need_bytes"] > 65536 and
      f["decisions_refused"]["limit_bytes"] == 65536 and "decisions" not in f,
      "boundary refused v2 marker")

raw, lines, objs = load("refused_576.jsonl")
f = objs[0]
check(f["decisions_refused"]["count"] == 576, "576 refused count")
check(f["invalid"]["clamps"] == 1, f"576 clamps {f.get('invalid')}")

raw, lines, objs = load("multistep.jsonl")
check(len(objs) == 4, f"multistep lines {len(objs)}")
check(objs[0]["step"] == 1 and objs[0]["prefill"]["committed"] == 1 and
      len(objs[0]["decisions"]) == 1 and objs[0]["decisions"][0]["emitted_in_run"] == 0 and
      objs[0]["decisions"][0]["run"] == "0102030405060708", "multistep step1 prefill")
check(objs[1]["step"] == 2 and objs[1]["cancels"] == 1 and
      objs[1]["slots"][0]["outcome"] == "cancelled" and
      objs[1]["decisions"][0]["emitted_in_run"] == 1, "multistep step2 cancel+decision")
check(objs[2]["step"] == 3 and objs[2]["decisions"][0]["st"] == 3, "multistep step3 decode")
check("decisions" not in objs[3] and objs[3]["schema"] == "halomesh.spec_telemetry.v1",
      "multistep stop disables")
check(objs[3]["step"] == 4 and objs[3]["committed"] == 1, "multistep stop accounting")

raw, lines, objs = load("ordinary_pure.jsonl")
check("decisions" not in objs[0] and "decisions_refused" not in objs[0],
      "ordinary pure no decisions")

v5cap = ROOT / "out" / "v5" / "capture"
if v5cap.exists():
    lines = v5cap.read_bytes().splitlines()
    f2 = json.loads(lines[1])
    check(f2["schema"] == "halomesh.spec_telemetry.v1" and
          f2["decisions_refused"]["count"] == 70 and "decisions" not in f2,
          "v5 fixture refusal frame")

print(f"D263 FIXTURE CHECKS checks={checks} failures={len(fails)}")
for x in fails:
    print("FAIL", x)
sys.exit(1 if fails else 0)
