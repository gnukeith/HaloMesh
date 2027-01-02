#!/usr/bin/env python3
"""Build the integration fixture: normalized sampling evidence + raw v2 frames."""
import json
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parent.parent
SRC = W / "out" / "delta" / "frames.jsonl"
DST = W / "out" / "fixture"
ORIGINS = {0: "unknown", 1: "greedy", 2: "sample"}
PATHS = {
    0: "unknown", 1: "greedy_pick", 2: "greedy_accept", 3: "greedy_correct",
    4: "greedy_bonus", 5: "sample_direct", 6: "sample_gumbel",
    7: "sample_accept", 8: "sample_correct", 9: "sample_residual",
    10: "sample_bonus", 11: "sample_sharded",
}
RELS = {0: "unknown", 1: "equal", 2: "unequal", 3: "no_pick", 4: "partial"}
SELECT = [
    "plain_decode", "spec_bonus", "spec_correction", "pure_prefill",
    "sampled_placeholder", "mixed_sampling", "greedy_unequal",
    "mixed_sampling_equal", "sampled_filtered", "sampled_onehot_correct",
    "sampled_onehot_bonus", "sampled_lossless_correction",
    "sampled_lossless_accept_bonus", "sampled_sharded", "cancel_reject",
    "unknown_origin", "partial_pick",
]

def pick_complete(d):
    pk = d["pk"]
    return d["prs"] == 7 and all(pk[r][0] != 0xFFFFFFFF for r in range(3))

def main():
    DST.mkdir(parents=True, exist_ok=True)
    frames = {}
    for line in SRC.read_text().splitlines():
        rec = json.loads(line)
        frames.setdefault(rec["scenario"], []).append(rec)
    rows, raw = [], []
    for sc in SELECT:
        for step in frames.get(sc, []):
            fr = step["frame"]
            if fr is None:
                continue
            raw.append(json.dumps(fr, sort_keys=True, separators=(",", ":")))
            for i, d in enumerate(fr.get("decisions", [])):
                smp = d["smp"]
                rows.append({
                    "schema": "halomesh.decision_sampling_fixture.v1",
                    "scenario": sc, "step": step["step"], "decision_index": i,
                    "origin": ORIGINS[smp[0]], "path": PATHS[smp[1]],
                    "chosen_row": smp[2], "result": smp[3],
                    "draw_id": smp[4], "draws": smp[5],
                    "relation": RELS[smp[6]], "accepted_before": smp[7],
                    "flags": smp[8],
                    "pick": {"winner": d["win"][0], "winner_rank": d["win"][1],
                             "ranks_present": d["prs"], "complete": pick_complete(d)},
                    "out": d["out"], "seq": d["seq"], "slot": d["s"],
                    "st": d["st"], "ss": d["ss"],
                    "run": d["run"], "emitted_in_run": d["emitted_in_run"],
                })
    (DST / "rows.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows))
    (DST / "frames.jsonl").write_text("\n".join(raw) + "\n")
    print(f"fixture rows={len(rows)} frames={len(raw)} -> {DST}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
