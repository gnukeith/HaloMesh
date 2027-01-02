#!/usr/bin/env python3
"""Deterministic negative histories derived from real v1 captures.

Every case mutates a genuine producer capture. Unless a case is explicitly
about the ledger, the sink ledger is rebuilt so the mutated history stays
record- and byte-coherent: a consumer that only compares ledgers passes all of
them, which isolates the structural checks.

usage: make_negatives.py FRAMES_DIR OUT_DIR
"""
import copy
import json
import os
import sys

HEALTH = ("step", "periodic", "drain", "aggregate_end")
SUMMARIES = ("periodic", "drain")
MAX_SLOTS = 256


def load(path):
    with open(path, "rb") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def dump(frames, path, rebuild=True):
    before_records = 0
    before_bytes = 0
    lines = []
    for obj in frames:
        if rebuild and obj.get("event") in HEALTH:
            obj["records_attempted"] = before_records
            obj["records_written"] = before_records
            obj["frames_dropped"] = 0
            obj["write_failures"] = 0
            obj["dropped_records"] = 0
            obj["bytes_attempted"] = before_bytes
            obj["bytes_written"] = before_bytes
            obj["bytes_dropped"] = 0
            obj["partial_messages"] = 0
            obj["output_failed"] = False
            obj["output_errno"] = 0
        line = json.dumps(obj, separators=(",", ":")).encode()
        lines.append(line)
        before_records += 1
        before_bytes += len(line) + 1
    with open(path, "wb") as fh:
        for line in lines:
            fh.write(line + b"\n")


def group_index(frames):
    groups = {}
    for i, o in enumerate(frames):
        if o.get("event") == "step":
            continue
        groups.setdefault(o["aggregate_id"], []).append(i)
    return groups


def summary_idx(frames, idxs):
    for i in idxs:
        if frames[i]["event"] in SUMMARIES:
            return i
    return None


def end_idx(frames, idxs):
    for i in idxs:
        if frames[i]["event"] == "aggregate_end":
            return i
    return None


def detail_idxs(frames, idxs):
    return [i for i in idxs if frames[i]["event"] == "aggregate_detail"]


def terminal(frames):
    g = group_index(frames)
    aid = max(g)
    return aid, g[aid]


# --- cases ------------------------------------------------------------------

def case_missing_terminal(frames):
    aid, idxs = terminal(frames)
    e = end_idx(frames, idxs)
    return {"frames": [o for i, o in enumerate(frames) if i != e], "rebuild": True,
            "expect": ["missing_terminal"], "discriminating": True,
            "desc": "terminal split aggregate loses its terminator frame"}


def case_missing_summary_and_terminal(frames):
    aid, idxs = terminal(frames)
    s, e = summary_idx(frames, idxs), end_idx(frames, idxs)
    return {"frames": [o for i, o in enumerate(frames) if i not in (s, e)], "rebuild": True,
            "expect": ["missing_summary", "missing_terminal"], "discriminating": True,
            "desc": "terminal aggregate keeps its details but loses summary and terminator"}


def case_missing_summary_disclosed(frames):
    aid, idxs = terminal(frames)
    s, e = summary_idx(frames, idxs), end_idx(frames, idxs)
    out = [o for i, o in enumerate(frames) if i != s]
    end = next(o for o in out if o.get("aggregate_id") == aid and o["event"] == "aggregate_end")
    end["summary_written"] = False
    return {"frames": out, "rebuild": True,
            "expect": ["missing_summary"], "discriminating": True,
            "desc": "summary never written and the terminator discloses summary_written=false"}


def case_detail_dropped_disclosed(frames):
    aid, idxs = terminal(frames)
    dets = detail_idxs(frames, idxs)
    drop = dets[-1]
    out = [o for i, o in enumerate(frames) if i != drop]
    end = next(o for o in out if o.get("aggregate_id") == aid and o["event"] == "aggregate_end")
    end["detail_sent"] -= 1
    end["detail_dropped"] += 1
    return {"frames": out, "rebuild": True,
            "expect": ["detail_dropped", "generation_identity"], "discriminating": True,
            "desc": "one detail chunk lost, terminator discloses the drop"}


def _duplicate_detail(frames, kind):
    aid, idxs = terminal(frames)
    dets = detail_idxs(frames, idxs)
    src = next(i for i in dets if frames[i]["kind"] == kind)
    s, e = summary_idx(frames, idxs), end_idx(frames, idxs)
    out = copy.deepcopy(frames)
    chunks = out[s]["detail_chunks"] + 1
    for i in dets:
        out[i]["detail_total"] = chunks
    out[s]["detail_chunks"] = chunks
    out[e]["detail_chunks"] = chunks
    out[e]["detail_sent"] += 1
    clone = copy.deepcopy(out[src])
    clone["detail_index"] = out[dets[-1]]["detail_index"] + 1
    clone["detail_total"] = chunks
    out.insert(e, clone)
    return out


def case_duplicate_slot_detail(frames):
    return {"frames": _duplicate_detail(frames, "slot"), "rebuild": True,
            "expect": ["detail_duplicate_key"], "discriminating": True,
            "desc": "a slot detail chunk is emitted twice inside one aggregate"}


def case_duplicate_generation_detail(frames):
    return {"frames": _duplicate_detail(frames, "generation"), "rebuild": True,
            "expect": ["detail_duplicate_key"], "discriminating": True,
            "desc": "a generation detail chunk is emitted twice inside one aggregate"}


def case_chunk_regroup(frames):
    """A chunk is relabelled: its key names a different slot than its value."""
    aid, idxs = terminal(frames)
    dets = detail_idxs(frames, idxs)
    out = copy.deepcopy(frames)
    src = next(i for i in dets if out[i]["kind"] == "slot")
    used = {out[i]["key"] for i in dets if out[i]["kind"] == "slot"}
    for cand in range(0, MAX_SLOTS):
        if str(cand) not in used:
            out[src]["key"] = str(cand)
            break
    return {"frames": out, "rebuild": True,
            "expect": ["detail_identity"], "discriminating": True,
            "desc": "a detail chunk is regrouped under a key that is not its own value"}


def case_chunk_renumbered(frames):
    aid, idxs = terminal(frames)
    dets = detail_idxs(frames, idxs)
    s, e = summary_idx(frames, idxs), end_idx(frames, idxs)
    out = copy.deepcopy(frames)
    chunks = out[s]["detail_chunks"] + 1
    for i in dets:
        out[i]["detail_index"] += 1
        out[i]["detail_total"] = chunks
    out[s]["detail_chunks"] = chunks
    out[e]["detail_chunks"] = chunks
    out[e]["detail_sent"] += 1
    return {"frames": out, "rebuild": True,
            "expect": ["end_counts"], "discriminating": False,
            "desc": "control: detail chunks renumbered without adding the claimed chunk"}


def case_detail_moved_between_aggregates(frames):
    aid_t, idxs_t = terminal(frames)
    groups = group_index(frames)
    aid_p = max(a for a in groups if a < aid_t)
    idxs_p = groups[aid_p]
    prev_keys = {frames[i]["key"] for i in detail_idxs(frames, idxs_p)
                 if frames[i]["kind"] == "slot"}
    src = next(i for i in detail_idxs(frames, idxs_t)
               if frames[i]["kind"] == "slot" and frames[i]["key"] in prev_keys)
    moving = copy.deepcopy(frames[src])
    moving["aggregate_id"] = aid_p
    out = [o for i, o in enumerate(frames) if i != src]
    groups = group_index(out)
    idxs_p = groups[aid_p]
    idxs_t = groups[aid_t]
    s_p, e_p = summary_idx(out, idxs_p), end_idx(out, idxs_p)
    s_t, e_t = summary_idx(out, idxs_t), end_idx(out, idxs_t)
    chunks_p = out[s_p]["detail_chunks"] + 1
    for i in detail_idxs(out, idxs_p):
        out[i]["detail_total"] = chunks_p
    out[s_p]["detail_chunks"] = chunks_p
    out[e_p]["detail_chunks"] = chunks_p
    out[e_p]["detail_sent"] += 1
    moving["detail_total"] = chunks_p
    moving["detail_index"] = max(out[i]["detail_index"] for i in detail_idxs(out, idxs_p)) + 1
    end_t = out[e_t]
    out.insert(e_p, moving)
    end_t["detail_sent"] -= 1
    end_t["detail_dropped"] += 1
    return {"frames": out, "rebuild": True,
            "expect": ["detail_duplicate_key"], "discriminating": True,
            "desc": "a detail chunk is regrouped into the previous aggregate"}


def case_generation_overflow_disclosed(frames):
    aid, idxs = terminal(frames)
    s = summary_idx(frames, idxs)
    out = copy.deepcopy(frames)
    out[s]["generation_overflow"] = 44
    return {"frames": out, "rebuild": True,
            "expect": ["generation_overflow"], "discriminating": True,
            "desc": "generation table reported as overflowed although it is whole"}


def case_generation_overflow_type(frames):
    aid, idxs = terminal(frames)
    s = summary_idx(frames, idxs)
    out = copy.deepcopy(frames)
    out[s]["generation_overflow"] = -1
    return {"frames": out, "rebuild": True,
            "expect": ["generation_overflow"], "discriminating": True,
            "desc": "generation_overflow is not an unsigned counter"}


def case_oversized_split_frame(frames):
    aid, idxs = terminal(frames)
    dets = detail_idxs(frames, idxs)
    out = copy.deepcopy(frames)
    out[dets[0]]["pad"] = "x" * 5000
    return {"frames": out, "rebuild": True,
            "expect": ["frame_too_large"], "discriminating": True,
            "desc": "a split detail frame exceeds the unchanged 4096-byte gate"}


def case_step_reordered(frames):
    out = copy.deepcopy(frames)
    steps = [i for i, o in enumerate(out) if o["event"] == "step"]
    a, b = steps[4], steps[5]
    out[a], out[b] = out[b], out[a]
    return {"frames": out, "rebuild": True,
            "expect": ["step_order"], "discriminating": True,
            "desc": "two step frames arrive out of order"}


def case_step_duplicated(frames):
    out = copy.deepcopy(frames)
    steps = [i for i, o in enumerate(out) if o["event"] == "step"]
    out.insert(steps[6], copy.deepcopy(out[steps[6]]))
    return {"frames": out, "rebuild": True,
            "expect": ["step_order"], "discriminating": True,
            "desc": "a step frame is delivered twice"}


def case_step_duplicated_raw(frames):
    out = copy.deepcopy(frames)
    steps = [i for i, o in enumerate(out) if o["event"] == "step"]
    out.insert(steps[6], copy.deepcopy(out[steps[6]]))
    return {"frames": out, "rebuild": False,
            "expect": ["frame_duplication"], "discriminating": True,
            "desc": "a step frame is delivered twice and the ledger is untouched"}


def case_head_truncated(frames):
    return {"frames": copy.deepcopy(frames[5:]), "rebuild": True,
            "expect": ["run_total"], "discriminating": True,
            "desc": "the first five frames never reach the consumer"}


def case_head_truncated_raw(frames):
    return {"frames": copy.deepcopy(frames[5:]), "rebuild": False,
            "expect": ["frames_missing"], "discriminating": True,
            "desc": "head loss with the original ledger, so the ledger discloses it"}


def case_mid_frame_lost(frames):
    steps = [i for i, o in enumerate(frames) if o["event"] == "step"]
    drop = steps[len(steps) // 2]
    return {"frames": [o for i, o in enumerate(frames) if i != drop], "rebuild": True,
            "expect": ["run_total"], "discriminating": True,
            "desc": "one step frame in the middle never arrives"}


def case_tail_lines_dropped(frames):
    return {"frames": copy.deepcopy(frames[:-3]), "rebuild": True,
            "expect": ["missing_terminal"], "discriminating": True,
            "desc": "the tail of the terminal aggregate is lost"}


def case_tail_cut_midline(frames):
    lines = [json.dumps(o, separators=(",", ":")).encode() for o in frames]
    blob = b"\n".join(lines[:-1]) + b"\n" + lines[-1][:120]
    return {"raw": blob, "rebuild": False,
            "expect": ["truncated_line"], "discriminating": False,
            "desc": "control: the final frame is cut mid-line"}


def case_invalid_json_line(frames):
    lines = [json.dumps(o, separators=(",", ":")).encode() for o in frames]
    lines.insert(3, b"{not json")
    blob = b"\n".join(lines) + b"\n"
    return {"raw": blob, "rebuild": False,
            "expect": ["invalid_json"], "discriminating": False,
            "desc": "control: a malformed line inside an otherwise valid history"}


def case_delivery_overreport(frames):
    out = copy.deepcopy(frames)
    for o in out:
        if o["event"] != "step":
            continue
        for r in o["slots"]:
            if r["outcome"] in ("plain", "all_accepted", "rejected", "truncated"):
                r["delivered_accepted"] += 5
                return {"frames": out, "rebuild": True,
                        "expect": ["delivery_overreport", "delivery_sum"], "discriminating": True,
                        "desc": "a record reports more callback outcomes than commits"}
    raise SystemExit("no completed record found")


def case_step_sum_mismatch(frames):
    out = copy.deepcopy(frames)
    for o in out:
        if o["event"] == "step":
            o["committed"] += 1
            return {"frames": out, "rebuild": True,
                    "expect": ["step_sum"], "discriminating": True,
                    "desc": "a step total disagrees with its own records"}
    raise SystemExit("no step frame found")


def case_dropped_records_mismatch(frames):
    out = copy.deepcopy(frames)
    for o in out:
        if o["event"] in HEALTH:
            o["dropped_records"] = o["frames_dropped"] + o["write_failures"] + 1
            return {"frames": out, "rebuild": False,
                    "expect": ["dropped_records"], "discriminating": True,
                    "desc": "dropped_records disagrees with frames_dropped + write_failures"}
    raise SystemExit("no health frame found")


def case_ledger_regression(frames):
    out = copy.deepcopy(frames)
    for o in out:
        if o["event"] in HEALTH:
            o["records_attempted"] = 100000
            o["records_written"] = 100000
            return {"frames": out, "rebuild": False,
                    "expect": ["ledger_regression"], "discriminating": True,
                    "desc": "a cumulative ledger counter falls between frames"}
    raise SystemExit("no health frame found")


def case_unknown_as_zero(frames):
    out = copy.deepcopy(frames)
    for o in out:
        if o["event"] != "step":
            continue
        for r in o["slots"]:
            if r["outcome"] in ("cancelled", "failed"):
                r["delivered_accepted"] = 0
                return {"frames": out, "rebuild": True,
                        "expect": ["unknown_as_value"], "discriminating": True,
                        "desc": "an unknown delivery is reported as a measured zero"}
    raise SystemExit("no cancelled or failed record found")


def case_delivery_ok_lie(frames):
    out = copy.deepcopy(frames)
    for o in out:
        if o["event"] != "step":
            continue
        d = o.get("delivery", {})
        if d.get("refused") or d.get("suppressed") or d.get("unattempted"):
            d["ok"] = True
            return {"frames": out, "rebuild": True,
                    "expect": ["delivery_ok"], "discriminating": True,
                    "desc": "delivery claims ok while refused tokens exist"}
    raise SystemExit("no incomplete delivery found")


CASES = [
    ("missing_terminal", "healthy_split", case_missing_terminal),
    ("missing_summary_and_terminal", "healthy_split", case_missing_summary_and_terminal),
    ("missing_summary_disclosed", "healthy_split", case_missing_summary_disclosed),
    ("detail_dropped_disclosed", "healthy_split", case_detail_dropped_disclosed),
    ("duplicate_slot_detail", "healthy_split", case_duplicate_slot_detail),
    ("duplicate_generation_detail", "healthy_split", case_duplicate_generation_detail),
    ("chunk_regroup", "healthy_split", case_chunk_regroup),
    ("chunk_renumbered", "healthy_split", case_chunk_renumbered),
    ("detail_moved_between_aggregates", "healthy_split", case_detail_moved_between_aggregates),
    ("generation_overflow_disclosed", "healthy_split", case_generation_overflow_disclosed),
    ("generation_overflow_type", "healthy_split", case_generation_overflow_type),
    ("oversized_split_frame", "healthy_split", case_oversized_split_frame),
    ("step_reordered", "healthy_split", case_step_reordered),
    ("step_duplicated", "healthy_split", case_step_duplicated),
    ("step_duplicated_raw", "healthy_split", case_step_duplicated_raw),
    ("head_truncated", "healthy_split", case_head_truncated),
    ("head_truncated_raw", "healthy_split", case_head_truncated_raw),
    ("mid_frame_lost", "healthy_split", case_mid_frame_lost),
    ("tail_lines_dropped", "healthy_split", case_tail_lines_dropped),
    ("tail_cut_midline", "healthy_split", case_tail_cut_midline),
    ("invalid_json_line", "healthy_split", case_invalid_json_line),
    ("delivery_overreport", "healthy_split", case_delivery_overreport),
    ("step_sum_mismatch", "healthy_split", case_step_sum_mismatch),
    ("dropped_records_mismatch", "healthy_split", case_dropped_records_mismatch),
    ("ledger_regression", "healthy_split", case_ledger_regression),
    ("unknown_as_zero", "cancelled_failed", case_unknown_as_zero),
    ("delivery_ok_lie", "delivery_refused", case_delivery_ok_lie),
]


def main():
    if len(sys.argv) != 3:
        print("usage: make_negatives.py FRAMES_DIR OUT_DIR", file=sys.stderr)
        return 2
    frames_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for name, base, fn in CASES:
        frames = load(os.path.join(frames_dir, base + ".jsonl"))
        spec = fn(frames)
        path = os.path.join(out_dir, name + ".jsonl")
        if "raw" in spec:
            with open(path, "wb") as fh:
                fh.write(spec["raw"])
        else:
            dump(spec["frames"], path, rebuild=spec["rebuild"])
        manifest.append({"case": name, "base": base, "file": path,
                         "expect_codes": spec["expect"],
                         "discriminating": spec["discriminating"],
                         "description": spec["desc"]})
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"negatives={len(manifest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())