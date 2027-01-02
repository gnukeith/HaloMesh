#!/usr/bin/env python3
"""D294 independent check of integrated aggregate statuses + summary/bounds + frame smp."""
import json, pathlib, sys

W = pathlib.Path(__file__).resolve().parent.parent
OUT = W / "out"
checks = 0
fails = []

def ck(c, m):
    global checks
    checks += 1
    if not c:
        fails.append(m)

EXPECT = {
    "int_equal_single": ("EQUAL", "none", "-", -1, -1, -1),
    "int_equal_mixed_slots": ("EQUAL", "none", "-", -1, -1, -1),
    "int_state_before_logits": ("MISMATCH", "history_state", "epoch", 0, -1, 1),
    "int_mid_prefix_flip": ("MISMATCH", "history_state", "history", 0, -1, 1239),
    "int_last_shard_nonwinner": ("MISMATCH", "logits", "logits", 0, 2, 43071),
    "int_ordinal0_non_top_17": ("MISMATCH", "logits", "logits", 0, 0, 17),
    "int_legal_all_zero_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "int_rank_absent_all_zero": ("UNKNOWN", "rank_evidence", "rank_evidence", 0, 2, 0),
    "int_missing_gpu_draw": ("UNKNOWN", "selection_draw", "selection_draw", 0, -1, 5),
    "int_draw_one_sided": ("MISMATCH", "selection_draw", "selection_draw", 0, -1, 4),
    "int_unknown_origin_side": ("UNKNOWN", "selection_draw", "selection_draw", 0, -1, 0),
    "int_origin_mismatch": ("MISMATCH", "selection_draw", "selection_draw", 0, -1, 0),
    "int_draw_mismatch": ("MISMATCH", "selection_draw", "selection_draw", 0, -1, 5),
    "int_mixed_slot_epoch": ("MISMATCH", "history_state", "epoch", 1, -1, 1),
    "int_mixed_slot_scope": ("MISMATCH", "history_state", "epoch", 1, -1, 2),
    "int_mixed_slot_mode": ("MISMATCH", "history_state", "sampling_mode", 1, -1, 0),
    "int_mixed_slot_history": ("MISMATCH", "history_state", "history", 1, -1, 8),
    "int_rejected_callback": ("MISMATCH", "commit_cancel", "commit_cancel", -1, -1, 2),
    "int_callback_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "int_cancelled": ("MISMATCH", "commit_cancel", "commit_cancel", -1, -1, 1),
    "int_cancel_equal": ("EQUAL", "none", "-", -1, -1, -1),
    "int_logits_before_commit": ("MISMATCH", "logits", "logits", 0, 2, 43071),
    "int_evidence_before_logits": ("UNKNOWN", "rank_evidence", "rank_evidence", 0, 2, 0),
}

def load_jsonl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

rows = load_jsonl(OUT / "integrated.jsonl")
ck(len(rows) == len(EXPECT), f"case count {len(rows)} != {len(EXPECT)}")
seen = set()
for r in rows:
    seen.add(r["case"])
    e = EXPECT.get(r["case"])
    ck(e is not None, f"unexpected case {r['case']}")
    if not e:
        continue
    got = (r["verdict"], r["stage"], r["sub"], r["ordinal"], r["rank"], r["local"])
    ck(got == e, f"{r['case']} got {got} want {e}")
    ck(set(r.keys()) == {"case","verdict","stage","sub","ordinal","rank","local","words"},
       f"{r['case']} key surface")
ck(seen == set(EXPECT), "all expected cases present")
by = {r["case"]: r for r in rows}
ck(by["int_equal_single"]["words"] == 129280, "equal_single full words")
ck(by["int_equal_mixed_slots"]["words"] == 2 * 129280, "mixed full words")
ck(by["int_legal_all_zero_equal"]["words"] == 129280, "all-zero full words")
for bad in ["int_mid_prefix_flip","int_last_shard_nonwinner","int_ordinal0_non_top_17",
            "int_rank_absent_all_zero","int_missing_gpu_draw","int_mixed_slot_epoch",
            "int_mixed_slot_scope","int_mixed_slot_history","int_rejected_callback",
            "int_cancelled","int_draw_mismatch","int_evidence_before_logits"]:
    ck(by[bad]["words"] == 0, f"{bad} no logits fetch on earlier issue")

summary = (OUT / "integrated_summary.txt").read_text()
ck("INTEGRATED cases=23" in summary, "summary cases=23")
import re
m = re.search(r"max_decision_json_bytes=(\d+)", summary)
ck(bool(m) and 0 < int(m.group(1)) <= 1280, "max decision json <=1280")
m2 = re.search(r"sampled_max_decision_json_bytes=(\d+)", summary)
ck(bool(m2) and int(m2.group(1)) <= 1280, "sampled max decision json <=1280")
m3 = re.search(r"wrapper_row_bytes=(\d+)", summary)
ck(bool(m3) and int(m3.group(1)) < 1024, "wrapper row bytes bounded")
# Emitted frames: smp present on every decision row in sampled/mixed/sharded scenarios.
fr = OUT / "delta" / "frames.jsonl"
if fr.exists():
    frames = [json.loads(l) for l in fr.read_text().splitlines() if l.strip()]
    def decs(sc):
        out = []
        for f in frames:
            if f["scenario"] != sc or not f.get("frame"):
                continue
            line = json.dumps(f["frame"])  # string
            out.append(line)
        return out
    # direct parse of frame line via raw text: f["frame"] is already JSON string
    def parse_frame(s):
        p = s.find('"decisions":[')
        if p < 0: return []
        p = s.find('[', p) + 1; res = []
        while True:
            ob = s.find('{', p)
            if ob < 0: break
            d = 0; i = ob; instr = False
            while i < len(s):
                c = s[i]
                if c == '"': instr = not instr
                elif not instr and c == '{': d += 1
                elif not instr and c == '}':
                    d -= 1
                    if d == 0: i += 1; break
                i += 1
            res.append(json.loads(s[ob:i])); p = i
        return res
    for f in frames:
        fr = f.get("frame")
        if not isinstance(fr, dict):
            continue
        ds = fr.get("decisions", [])
        sc = f["scenario"]
        if sc in ("mixed_sampling", "sampled_sharded", "sampled_placeholder",
                  "plain_decode", "cancel_reject", "sampled_filtered"):
            ck(len(ds) >= 1, f"{sc} decisions present")
            for d in ds:
                ck("smp" in d and len(d["smp"]) == 9, f"{sc} smp 9-field")
        if sc == "sampled_sharded":
            ck(len(ds) == 1 and ds[0]["smp"][0] == 2 and ds[0]["smp"][1] == 11,
               f"sharded smp path {ds}")
            ck(ds[0]["smp"][5] == 0 and len(ds[0]["smp"][4]) == 16 and
               set(ds[0]["smp"][4]) == {"0"}, "sharded honest draw0")
        if sc == "mixed_sampling":
            ck(len(ds) == 2 and ds[0]["smp"][0] == 1 and ds[1]["smp"][0] == 2,
               "mixed frame greedy/sample origins")
            ck(ds[0]["out"] == 77 and ds[1]["out"] == 99, "mixed emitted tokens")
# Enabled/refused counts from C++ stdout are checked in run.sh; ensure no stray FAIL.
err = (W / "logs" / "harness.err").read_text() if (W / "logs" / "harness.err").exists() else ""
ck("FAIL" not in err, "no FAIL in harness stderr")

print(f"D294 VERIFY checks={checks} failures={len(fails)}")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
