#!/usr/bin/env python3
"""Verify f20 delta actual emitted decision frames against pre-state expectations and
run the acceptance/rejection controls (cross-owner, stale, missing rank,
non-top change, 165/120 mismatches)."""
import copy
import json
import math
import struct
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT.parent / "out" / "delta"
KN = 128  # kNoPrefix
U32MAX = 0xFFFFFFFF
SIZES = [43104, 43104, 43072]
OFFS = [0, 43104, 86208]

checks = 0
failures = []
blockers = []
notes = []

def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        failures.append(msg)

def parse_hex(s):
    return int(s, 16)

def flatten_actual(dec):
    d = dec
    inp = d["in"]
    pg = inp["pg"]
    pr = inp["pr"]
    pd = inp["pd"]
    sp = d["sp"]
    ds = d["ds"]
    pk = d["pk"]
    win = d["win"]
    return {
        "o": d["o"], "r": d["r"], "s": d["s"], "g": d["g"], "sl": d["sl"], "es": d["es"],
        "seq": d["seq"], "st": d["st"], "ss": d["ss"],
        "run": parse_hex(d["run"]) if isinstance(d.get("run"), str) else None,
        "emitted_in_run": d.get("emitted_in_run"),
        "prior_len": inp["pl"], "prior_lo": parse_hex(inp["ph"][0]),
        "prior_hi": parse_hex(inp["ph"][1]), "abs_pos": inp["pos"], "in_token": inp["tok"],
        "kind": inp["k"], "row_flags": inp["fl"], "mask": inp["msk"],
        "row_index": inp["row"], "rows": inp["rows"], "slot_index": d["sl"],
        "nslots": inp["ns"], "token_offset": inp["off"], "token_count": inp["cnt"],
        "plan_flags": inp["pf"], "spec_cell": inp["cell"],
        "pages_used": pg[0], "page_last": pg[1], "pages_lo": parse_hex(pg[2]),
        "pages_hi": parse_hex(pg[3]),
        "prefix_scope": parse_hex(pr[0]), "prefix_target": pr[1], "prefix_id": pr[2],
        "prefix_start": pr[3], "prefix_end": pr[4], "cuts": pr[5],
        "prefix_digest_lo": parse_hex(pd[0]), "prefix_digest_hi": parse_hex(pd[1]),
        "temp_bits": sp[0], "top_p_bits": sp[1], "top_k": sp[2], "max_tokens": sp[3],
        "eos_id": sp[4], "sp_flags": sp[5], "external_source": sp[6],
        "seed": parse_hex(sp[7]),
        "draft_source": ds[0], "eos_hit": ds[1],
        "pk": pk, "win": win, "prs": d["prs"], "out": d["out"], "ev": d["ev"],
        "t": d["t"],
        "smp": d.get("smp"),
        "smp_org": d["smp"][0] if d.get("smp") else None,
        "smp_path": d["smp"][1] if d.get("smp") else None,
        "smp_row": d["smp"][2] if d.get("smp") else None,
        "smp_res": d["smp"][3] if d.get("smp") else None,
        "smp_draw": parse_hex(d["smp"][4]) if d.get("smp") else None,
        "smp_draws": d["smp"][5] if d.get("smp") else None,
        "smp_rel": d["smp"][6] if d.get("smp") else None,
        "smp_acc": d["smp"][7] if d.get("smp") else None,
        "smp_flags": d["smp"][8] if d.get("smp") else None,
        # raw for comparator
        "raw": d,
    }

def load(dirpath=None):
    base = dirpath or OUT
    frames = {}
    for line in (base / "frames.jsonl").read_text().splitlines():
        rec = json.loads(line)
        frames.setdefault(rec["scenario"], []).append(rec)
    expected = {}
    for line in (base / "expected.jsonl").read_text().splitlines():
        rec = json.loads(line)
        expected.setdefault(rec["scenario"], []).append(rec)
    return frames, expected

def actual_decisions(frames_for_scenario):
    out = []
    for step in frames_for_scenario:
        fr = step["frame"]
        if fr is None:
            continue
        check(fr.get("schema") == "halomesh.spec_telemetry.v2",
              f"frame schema {fr.get('schema')}")
        for dec in fr.get("decisions", []):
            out.append(parse_hex_decision(dec))
    return out

def parse_hex_decision(dec):
    return flatten_actual(dec)

def compare_expected(name, expected_rows, actual_rows):
    count_ok = len(expected_rows) == len(actual_rows)
    if not count_ok:
        if name == "pure_prefill" and len(actual_rows) == 0 and len(expected_rows) == 1:
            blockers.append(f"{name}: emitted decisions 0 vs expected 1 (frame dropped by "
                            "build_step early return)")
        elif name == "pure_prefill" and len(actual_rows) == 1:
            notes.append(f"{name}: delta emitted 1 decision row (early-return fixed)")
        else:
            check(False, f"{name}: decision count expected={len(expected_rows)} "
                         f"actual={len(actual_rows)}")
            blockers.append(f"{name}: emitted decisions {len(actual_rows)} vs expected "
                            f"{len(expected_rows)} (dropped/missing)")
    field_map = [
        ("o", "emitted"), ("r", "rank"), ("s", "slot"), ("g", "alloc_gen"),
        ("sl", "slot_index"), ("es", "engine_slot"), ("seq", "seq_id"),
        ("st", "step_id"), ("ss", "step_seq"),
        ("run", "run"), ("emitted_in_run", "emitted_in_run"),
        ("prior_len", "prior_len"), ("prior_lo", "prior_lo"), ("prior_hi", "prior_hi"),
        ("abs_pos", "abs_pos"), ("in_token", "in_token"), ("kind", "kind"),
        ("row_flags", "row_flags"), ("mask", "mask"), ("row_index", "row_index"),
        ("rows", "rows"), ("nslots", "nslots"), ("token_offset", "token_offset"),
        ("token_count", "token_count"), ("plan_flags", "plan_flags"),
        ("spec_cell", "spec_cell"), ("pages_used", "pages_used"),
        ("page_last", "page_last"), ("pages_lo", "pages_lo"), ("pages_hi", "pages_hi"),
        ("prefix_scope", "prefix_scope"), ("prefix_target", "prefix_target"),
        ("prefix_id", "prefix_id"), ("prefix_start", "prefix_start"),
        ("prefix_end", "prefix_end"), ("prefix_digest_lo", "prefix_digest_lo"),
        ("prefix_digest_hi", "prefix_digest_hi"), ("temp_bits", "temp_bits"),
        ("top_p_bits", "top_p_bits"), ("top_k", "top_k"), ("max_tokens", "max_tokens"),
        ("eos_id", "eos_id"), ("sp_flags", "sp_flags"),
        ("external_source", "external_source"), ("seed", "seed"),
        ("draft_source", "draft_source"), ("eos_hit", "eos_hit"),
        ("out", "out_token"), ("ev", "event_flags"), ("t", "tier"),
        ("smp_org", "smp_org"), ("smp_path", "smp_path"), ("smp_row", "smp_row"),
        ("smp_res", "smp_res"), ("smp_draw", "smp_draw"), ("smp_draws", "smp_draws"),
        ("smp_rel", "smp_rel"), ("smp_acc", "smp_acc"), ("smp_flags", "smp_flags"),
    ]
    for i, (exp, act) in enumerate(zip(expected_rows, actual_rows)):
        for ak, ek in field_map:
            if exp[ek] != act[ak]:
                failures.append(f"{name}[{i}] {ek}: expected {exp[ek]} actual {act[ak]}")
        check(exp["cuts"] == act["cuts"], f"{name}[{i}] cuts expected {exp['cuts']} "
              f"actual {act['cuts']}")
        # pick fields
        for r in range(3):
            check(exp["pick_tok"][r] == act["pk"][r][0],
                  f"{name}[{i}] pick_tok[{r}] expected {exp['pick_tok'][r]} "
                  f"actual {act['pk'][r][0]}")
            check(exp["pick_score"][r] == act["pk"][r][1],
                  f"{name}[{i}] pick_score[{r}] expected {exp['pick_score'][r]} "
                  f"actual {act['pk'][r][1]}")
            check(exp["pick_chk"][r] == act["pk"][r][2],
                  f"{name}[{i}] pick_chk[{r}] expected {exp['pick_chk'][r]} "
                  f"actual {act['pk'][r][2]}")
        check(exp["pick_winner"] == act["win"][0],
              f"{name}[{i}] winner expected {exp['pick_winner']} actual {act['win'][0]}")
        check(exp["pick_winner_rank"] == act["win"][1],
              f"{name}[{i}] winner_rank expected {exp['pick_winner_rank']} "
              f"actual {act['win'][1]}")
        check(exp["pick_ranks_present"] == act["prs"],
              f"{name}[{i}] ranks_present expected {exp['pick_ranks_present']} "
              f"actual {act['prs']}")
        check(exp["pick_ranks_present"] == act["win"][2],
              f"{name}[{i}] win[2] ranks_present mismatch")
        if exp["pick_placeholder"]:
            if act["smp_org"] == 2 and act["smp_rel"] == 3:
                notes.append(f"{name}[{i}]: sampled no-pick explicit org=2 rel=3 "
                             "pick stays placeholder (no invented ranks)")
            else:
                blockers.append(f"{name}[{i}]: placeholder pick ranks_present={act['prs']} "
                                f"out_token={act['out']} smp={act['smp']}")
        if exp["pick_valid"] and not exp["pick_placeholder"]:
            if act["win"][0] != act["out"]:
                if act["smp_org"] in (1, 2) and act["smp_rel"] == 2:
                    notes.append(f"{name}[{i}]: diagnostic argmax {act['win'][0]} "
                                 f"!= result {act['out']} separated by smp org={act['smp_org']} rel=2")
                else:
                    blockers.append(f"{name}[{i}]: pick.winner={act['win'][0]} != "
                                    f"out_token={act['out']} without sample rel (smp={act['smp']})")
        if exp["emitted_in_run"] != 0 or True:
            # emitted_in_run and run are POD-only, not in render_json
            pass
    notes.append(f"{name}: expected={len(expected_rows)} actual={len(actual_rows)}")

# ------------------------------ comparator ------------------------------

def tok_in_rank(tok, rank):
    return tok != U32MAX and OFFS[rank] <= tok < OFFS[rank] + SIZES[rank]

def validate_ranks(rec, tag):
    pk = rec["pk"]
    prs = rec["prs"]
    if prs == 0 or all(pk[r][0] == U32MAX for r in range(3)):
        return f"{tag}: PLACEHOLDER_PICK"
    if prs != 0x7:
        return f"{tag}: MISSING_RANK prs={prs}"
    for r in range(3):
        if pk[r][0] == U32MAX:
            return f"{tag}: MISSING_RANK rank={r}"
        if not tok_in_rank(pk[r][0], r):
            return f"{tag}: RANK_RANGE rank={r} tok={pk[r][0]}"
    return None

def validate_stale(rec, tag):
    if rec["prefix_id"] == KN:
        if (rec["prefix_scope"] or rec["prefix_digest_lo"] or rec["prefix_digest_hi"]
                or rec["prefix_start"] or rec["prefix_end"] or any(rec["cuts"])):
            return (f"{tag}: STALE_PREFIX_FIELDS id=kNoPrefix scope={rec['prefix_scope']} "
                    f"start={rec['prefix_start']} end={rec['prefix_end']} "
                    f"digest={rec['prefix_digest_lo']:016x}:{rec['prefix_digest_hi']:016x}")
    return None

def validate_owner(rec, binding, tag):
    for k in ("seq", "es", "g", "r", "s"):
        if k in binding and rec[k] != binding[k]:
            return f"{tag}: CROSS_OWNER {k}={rec[k]} expected {binding[k]}"
    return None

CMP_FIELDS = [
    ("prior_len", "prior_len"), ("prior_lo", "prior_lo"), ("prior_hi", "prior_hi"),
    ("abs_pos", "abs_pos"), ("in_token", "in_token"), ("kind", "kind"), ("mask", "mask"),
    ("pages_used", "pages_used"), ("pages_lo", "pages_lo"), ("pages_hi", "pages_hi"),
    ("prefix_scope", "prefix_scope"), ("prefix_target", "prefix_target"),
    ("prefix_id", "prefix_id"), ("prefix_start", "prefix_start"),
    ("prefix_end", "prefix_end"), ("prefix_digest_lo", "prefix_digest_lo"),
    ("prefix_digest_hi", "prefix_digest_hi"), ("temp_bits", "temp_bits"),
    ("top_p_bits", "top_p_bits"), ("top_k", "top_k"), ("seed", "seed"),
    ("eos_id", "eos_id"), ("sp_flags", "sp_flags"), ("plan_flags", "plan_flags"),
    ("draft_source", "draft_source"), ("external_source", "external_source"),
]

def compare_arms(a, b, tierB=False, strict_prefix=False, tag=""):
    if len(a) != len(b):
        return {"status": "REJECTED", "code": "TRUNCATION", "ordinal": min(len(a), len(b))}
    for i, (ra, rb) in enumerate(zip(a, b)):
        for rec, who in ((ra, "A"), (rb, "B")):
            err = validate_ranks(rec, f"{tag}[{i}]{who}")
            if err:
                return {"status": "REJECTED", "code": err.split(": ")[-1], "ordinal": i}
            if strict_prefix:
                err = validate_stale(rec, f"{tag}[{i}]{who}")
                if err:
                    return {"status": "REJECTED", "code": err.split(": ")[-1], "ordinal": i}
        if (ra["row_flags"] & 2) != (rb["row_flags"] & 2):
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "emit_flag"}
        for ak, _ in CMP_FIELDS:
            if ra[ak] != rb[ak]:
                return {"status": "FIRST_MISMATCH", "ordinal": i, "field": ak}
        if ra["cuts"] != rb["cuts"]:
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "prefix_cuts"}
        for r in range(3):
            if ra["pk"][r][0] != rb["pk"][r][0]:
                return {"status": "FIRST_MISMATCH", "ordinal": i, "field": f"pick_tok{r}"}
            if ra["pk"][r][1] != rb["pk"][r][1]:
                return {"status": "FIRST_MISMATCH", "ordinal": i, "field": f"pick_score{r}"}
            if tierB and ra["pk"][r][2] != rb["pk"][r][2]:
                return {"status": "FIRST_MISMATCH", "ordinal": i, "field": f"pick_chk{r}"}
        if ra["win"][0] != rb["win"][0]:
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "winner"}
        if ra["win"][1] != rb["win"][1]:
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "winner_rank"}
        if ra["prs"] != rb["prs"]:
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "ranks_present"}
        if ra["out"] != rb["out"]:
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "out_token"}
        if ra["ev"] != rb["ev"]:
            return {"status": "FIRST_MISMATCH", "ordinal": i, "field": "event_flags"}
    return {"status": "NO_DIVERGENCE", "ordinal": -1}


MASK64 = (1 << 64) - 1
GAMMA = 0x9e3779b97f4a7c15

def mix64(x):
    x = (x + GAMMA) & MASK64
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK64
    return (x ^ (x >> 31)) & MASK64

def rng_next(state):
    z = (state + GAMMA) & MASK64
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK64
    return (z ^ (z >> 31)) & MASK64

def rng_init(seed):
    return seed if seed else GAMMA

def tag_filtered(seed, step, seq, emit):
    return rng_next(rng_init(mix64(mix64(seed ^ step) ^ ((seq << 32) & MASK64) ^ emit)))

def tag_spec(seed, step, seq, emit):
    s = mix64(seed ^ ((step * GAMMA) & MASK64) ^ ((seq << 32) & MASK64) ^ emit ^
              0xD1B54A32D192ED03)
    return rng_next(rng_init(s))

def tag_gumbel(seed, step, seq, emit, rank, result):
    s = mix64(seed ^ ((step * GAMMA) & MASK64) ^ ((seq << 32) & MASK64) ^ emit)
    counter = s ^ ((emit * 0x517cc1b727220a95) & MASK64)
    return mix64(seed ^ ((counter * GAMMA) & MASK64) ^ ((rank << 48) & MASK64) ^ result)

def pick_complete(rec):
    pk, win, prs = rec["pk"], rec["win"], rec["prs"]
    if prs != 7 or any(pk[r][0] == U32MAX for r in range(3)):
        return False
    best = win_tok = wr = None
    for r in range(3):
        f = struct.unpack("<f", struct.pack("<I", pk[r][1]))[0]
        if not math.isfinite(f):
            return False
        tok = pk[r][0]
        if best is None or f > best or (f == best and tok < win_tok):
            best = f; win_tok = tok; wr = r
    return win[0] == win_tok and win[1] == wr and win[2] == prs

def expect_rel(rec):
    any_tok = any(rec["pk"][r][0] != U32MAX for r in range(3))
    if rec["prs"] == 0 and not any_tok and rec["win"][0] == U32MAX:
        return 3
    if pick_complete(rec):
        return 1 if rec["out"] == rec["win"][0] else 2
    return 4

def verify_smp(actual_by, frames):
    # Independent relation/no-invented-equality rule on every row.
    for name, recs in actual_by.items():
        for i, r in enumerate(recs):
            check(r["smp"] is not None and len(r["smp"]) == 9,
                  f"{name}[{i}] smp array present")
            check(r["smp_row"] == r["raw"]["in"]["row"],
                  f"{name}[{i}] chosen row {r['smp_row']} == in.row")
            check(r["smp_res"] == r["out"],
                  f"{name}[{i}] sampled result {r['smp_res']} == out {r['out']}")
            er = expect_rel(r)
            check(r["smp_rel"] == er,
                  f"{name}[{i}] relation {r['smp_rel']} expected {er} "
                  f"(prs={r['prs']} win={r['win'][0]} out={r['out']})")
            if not pick_complete(r):
                check(r["smp_rel"] in (3, 4),
                      f"{name}[{i}] incomplete pick must be no_pick/partial")
            if r["smp_org"] == 1:
                check(r["smp_draws"] == 0 and r["smp_draw"] == 0,
                      f"{name}[{i}] greedy must have no draw")
                check(r["smp_flags"] & 1, f"{name}[{i}] greedy explicit flag")
            if r["smp_org"] == 2 and r["smp_draws"] > 0:
                check(r["smp_draw"] != 0, f"{name}[{i}] sampled draw tag nonzero")
            if r["smp_org"] == 2 and r["smp_path"] == 11:
                check(r["smp_draws"] == 0 and r["smp_draw"] == 0,
                      f"{name}[{i}] sharded must not invent draw tag")
    # Exact tuple checks for the requested cases: (org,path,draws,rel,acc)
    def row(sc, idx=0):
        return actual_by[sc][idx]
    checks_tuple = [
        ("plain_decode", 0, (1, 1, 0, 1, 0)),
        ("greedy_unequal", 0, (1, 1, 0, 2, 0)),
        ("mixed_sampling", 0, (1, 1, 0, 1, 0)),
        ("mixed_sampling", 1, (2, 6, 1, 2, 0)),
        ("mixed_sampling_equal", 1, (2, 6, 1, 1, 0)),
        ("sampled_placeholder", 0, (2, 6, 1, 3, 0)),
        ("sampled_filtered", 0, (2, 5, 1, 3, 0)),
        ("sampled_onehot_correct", 0, (2, 7, 1, 3, 0)),
        ("sampled_onehot_correct", 1, (2, 8, 1, 3, 1)),
        ("sampled_onehot_bonus", 0, (2, 7, 1, 3, 0)),
        ("sampled_onehot_bonus", 1, (2, 7, 1, 3, 1)),
        ("sampled_onehot_bonus", 2, (2, 10, 1, 3, 2)),
        ("sampled_lossless_correction", 0, (2, 9, 2, 3, 0)),
        ("sampled_lossless_accept_bonus", 0, (2, 7, 1, 3, 0)),
        ("sampled_lossless_accept_bonus", 1, (2, 10, 1, 3, 1)),
        ("sampled_sharded", 0, (2, 11, 0, 3, 0)),
        ("cancel_reject", 0, (2, 6, 1, 3, 0)),
        ("unknown_origin", 0, (0, 0, 0, 1, 0)),
        ("partial_pick", 0, (1, 1, 0, 4, 0)),
        ("spec_correction", 0, (1, 2, 0, 1, 0)),
        ("spec_correction", 1, (1, 3, 0, 1, 1)),
        ("spec_bonus", 3, (1, 4, 0, 1, 3)),
    ]
    for sc, idx, want in checks_tuple:
        recs = actual_by.get(sc, [])
        check(len(recs) > idx, f"smp tuple {sc}[{idx}] missing")
        if len(recs) <= idx:
            continue
        r = recs[idx]
        got = (r["smp_org"], r["smp_path"], r["smp_draws"], r["smp_rel"], r["smp_acc"])
        check(got == want, f"smp {sc}[{idx}] tuple {got} != {want}")
    # Rejected flag on corrections/bonus expectations: 0x8 on rejected draft rows.
    for sc, idx in (("spec_correction", 1), ("sampled_onehot_correct", 1),
                    ("sampled_lossless_correction", 0)):
        check(row(sc, idx)["smp_flags"] & 0x8, f"{sc}[{idx}] rejected flag set")
    # Exact draw tags recomputed from public formulas (seed=0 default, step=1).
    tag_cases = [
        ("sampled_placeholder", 0, "gumbel", dict(seq=7, emit=0, rank=0, res=123)),
        ("sampled_filtered", 0, "filtered", dict(seq=7, emit=0)),
        ("mixed_sampling", 1, "gumbel", dict(seq=8, emit=0, rank=0, res=99)),
        ("mixed_sampling_equal", 1, "gumbel", dict(seq=8, emit=0, rank=0, res=88)),
        ("sampled_onehot_correct", 0, "filtered", dict(seq=8, emit=0)),
        ("sampled_onehot_correct", 1, "filtered", dict(seq=8, emit=1)),
        ("sampled_onehot_bonus", 2, "filtered", dict(seq=8, emit=2)),
        ("sampled_lossless_correction", 0, "spec", dict(seq=8, emit=0)),
        ("sampled_lossless_accept_bonus", 0, "spec", dict(seq=8, emit=0)),
        ("sampled_lossless_accept_bonus", 1, "spec", dict(seq=8, emit=1)),
        ("cancel_reject", 0, "gumbel", dict(seq=7, emit=0, rank=0, res=555)),
    ]
    for sc, idx, kind, kw in tag_cases:
        r = row(sc, idx)
        if kind == "filtered":
            want = tag_filtered(0, 1, kw["seq"], kw["emit"])
        elif kind == "spec":
            want = tag_spec(0, 1, kw["seq"], kw["emit"])
        else:
            want = tag_gumbel(0, 1, kw["seq"], kw["emit"], kw["rank"], kw["res"])
        check(r["smp_draw"] == want,
              f"{sc}[{idx}] draw {r['smp_draw']:016x} != {want:016x}")
        check(r["smp_res"] == r["out"], f"{sc}[{idx}] res==out")
    # Cancellation + callback refusal preserved.
    cr = frames["cancel_reject"][0]["frame"]
    check(cr["cancels"] == 1, f"cancel_reject cancels {cr['cancels']}")
    check(cr["interrupted"]["streams"] == 1 and cr["interrupted"]["refused"] == 1,
          f"cancel_reject interrupted {cr['interrupted']}")
    check(len(cr["decisions"]) == 1 and cr["decisions"][0]["seq"] == 7 and
          cr["decisions"][0]["out"] == 555, "cancel_reject decision preserved")
    check(all(d["seq"] != 9 for d in cr["decisions"]), "no decision for cancelled seq 9")
    # Path names check: partial/missing pick never equal.
    check(actual_by["partial_pick"][0]["smp_rel"] == 4, "partial pick rel=4")
    return {"tag_cases": len(tag_cases), "tuple_cases": len(checks_tuple)}


def main():
    frames, expected = load()
    base_frames, _ = load(ROOT.parent / "out" / "baseline")
    bp = [step["frame"] for step in base_frames.get("pure_prefill", [])]
    check(bp == [None], f"baseline pure_prefill reproduction expected dropped frame, got {bp}")
    bd = [d for step in base_frames.get("plain_decode", []) if step["frame"]
          for d in step["frame"].get("decisions", [])]
    check(len(bd) == 1 and "run" not in bd[0] and "emitted_in_run" not in bd[0],
          "baseline reproduction expected plain_decode decision without run/emitted_in_run")
    notes.append("baseline_repro: pure_prefill frame=null; rendered row omits run/emitted_in_run")
    scenarios = list(expected.keys())
    actual_by = {}
    for name in scenarios:
        acts = actual_decisions(frames.get(name, []))
        actual_by[name] = acts
        compare_expected(name, expected[name], acts)

    # Notes about render_json omissions and bounds.
    diag = (OUT / "diagnostics.txt").read_text().splitlines()
    for line in diag:
        if line.startswith("render_json_bounds") and ("run_key=NO" in line or "eir_key=NO" in line):
            blockers.append("render_json_bounds: max-width record lacks run/emitted_in_run")
        if line.startswith("render_json_bounds") and "run_key=YES" in line and "eir_key=YES" in line:
            notes.append(line)
        if line.startswith("inline_pick_zero_peer") and "missing_rank_rejected=NO" in line:
            blockers.append("inline_pick_zero_peer: zeroed peer accepted as ranks_present=7 "
                            "with tok1=43104 tok2=86208 (missing rank not rejected by actual "
                            "inline_pick_batch)")
        if line.startswith("restored_tail_collision") and "same_tail_collision=YES" in line:
            blockers.append("restored_tail_collision: share_prefix resets history chain and "
                            "rebuilds from only the <=32768-token tail; two different full "
                            "histories with the same tail produce identical prior_lo/hi")
    # 165/120 mismatch controls on actual emitted rows.
    cold = compare_arms(actual_by["cold_base"], actual_by["cold_cand"], tag="cold")
    check(cold["status"] == "FIRST_MISMATCH" and cold["ordinal"] == 165,
          f"cold mismatch control expected ordinal 165, got {cold}")
    cached = compare_arms(actual_by["cached_base"], actual_by["cached_cand"],
                          strict_prefix=False, tag="cached")
    check(cached["status"] == "FIRST_MISMATCH" and cached["ordinal"] == 120,
          f"cached mismatch control expected ordinal 120, got {cached}")
    notes.append(f"cold_mismatch={cold}")
    notes.append(f"cached_mismatch={cached}")

    # Non-top change earlier: actual f20 cannot see it (shard_chk always 0).
    all_chk_zero = all(rec["pk"][r][2] == 0 for name in scenarios
                       for rec in actual_by[name] for r in range(3))
    check(all_chk_zero, "actual capture unexpectedly populated shard_chk")
    nontop_actual = compare_arms(actual_by["nontop_base"], actual_by["nontop_actual"],
                                 tierB=True, tag="nontop_actual")
    check(nontop_actual["status"] == "NO_DIVERGENCE",
          f"nontop actual expected NO_DIVERGENCE, got {nontop_actual}")
    diag_cand = copy.deepcopy(actual_by["nontop_base"])
    diag_cand[37]["pk"][2][2] = 0x12345678
    nontop_diag = compare_arms(actual_by["nontop_base"], diag_cand, tierB=True,
                               tag="nontop_diag")
    check(nontop_diag["status"] == "FIRST_MISMATCH" and nontop_diag["ordinal"] == 37
          and nontop_diag["field"] == "pick_chk2",
          f"nontop diagnostic expected ordinal 37 pick_chk2, got {nontop_diag}")
    blockers.append("non_top_logit_change: actual f20 capture has shard_chk=0 for every rank "
                    "and no full vector; a non-top change at ordinal 37 is invisible "
                    "(actual frames NO_DIVERGENCE)")
    notes.append(f"nontop_actual={nontop_actual}")
    notes.append(f"nontop_diag={nontop_diag}")

    # Missing rank diagnostic rejection (comparator preserves the control).
    miss = copy.deepcopy(actual_by["plain_decode"])
    miss[0]["pk"][1][0] = U32MAX
    miss[0]["prs"] = 0x5
    miss[0]["win"][2] = 0x5
    miss_err = validate_ranks(miss[0], "missing_rank_diag")
    check(miss_err is not None and "MISSING_RANK" in miss_err,
          f"missing rank diagnostic expected MISSING_RANK, got {miss_err}")
    notes.append(f"missing_rank_diag={miss_err}")

    # Cross-owner rejection.
    bind_plain = {"seq": 7, "es": 0, "g": 3, "r": 0, "s": 0}
    for i, rec in enumerate(actual_by["plain_decode"]):
        err = validate_owner(rec, bind_plain, f"plain_decode[{i}]")
        check(err is None, f"plain_decode owner {err}")
    mixed = actual_by["plain_mixed"]
    # plain_mixed[0] is prefill owner (seq8/engine_slot1/alloc4), [1] decode owner.
    check(len(mixed) == 2, f"plain_mixed decisions {len(mixed)}")
    cross = validate_owner(mixed[0], bind_plain, "cross_owner_inject")
    check(cross is not None and "CROSS_OWNER" in cross,
          f"cross-owner injection expected CROSS_OWNER, got {cross}")
    # Same frame carries two distinguishable owners.
    check(mixed[0]["seq"] == 8 and mixed[0]["es"] == 1 and mixed[0]["g"] == 4 and
          mixed[1]["seq"] == 7 and mixed[1]["es"] == 0 and mixed[1]["g"] == 3,
          "plain_mixed owner identity fields")
    notes.append(f"cross_owner={cross}")

    # Stale restored-boundary fields on the decode step after restore.
    stale = actual_by["cached_decode_stale"]
    stale_err = validate_stale(stale[0], "cached_decode_stale")
    check(stale_err is not None and "STALE_PREFIX_FIELDS" in stale_err,
          f"cached decode stale expected STALE_PREFIX_FIELDS, got {stale_err}")
    pre = actual_by["cached_prefill_mixed"]
    pre_err = validate_stale(pre[0], "cached_prefill_mixed[0]")
    check(pre_err is None, f"cached prefill record should be consistent, got {pre_err}")
    notes.append(f"stale_decode={stale_err}")

    # Sampled placeholder / sampled argmax mismatch now carry explicit smp origin.
    samp = validate_ranks(actual_by["sampled_placeholder"][0], "sampled_placeholder")
    check(samp is not None and "PLACEHOLDER_PICK" in samp,
          f"sampled placeholder expected PLACEHOLDER_PICK, got {samp}")
    sp0 = actual_by["sampled_placeholder"][0]
    check(sp0["smp_org"] == 2 and sp0["smp_rel"] == 3 and sp0["smp_res"] == 123 and
          sp0["smp_row"] == 0 and sp0["smp_draws"] == 1 and sp0["smp_draw"] != 0,
          f"sampled_placeholder smp {sp0['smp']}")
    ms = actual_by["mixed_sampling"]
    check(len(ms) == 2 and ms[1]["win"][0] == 88 and ms[1]["out"] == 99,
          f"mixed_sampling sampled row win/out {ms[1]['win'][0] if len(ms)>1 else None}/"
          f"{ms[1]['out'] if len(ms)>1 else None}")
    check(ms[0]["smp_org"] == 1 and ms[0]["smp_rel"] == 1 and ms[0]["smp_draws"] == 0 and
          ms[0]["smp_draw"] == 0, f"mixed_sampling greedy row smp {ms[0]['smp']}")
    check(ms[1]["smp_org"] == 2 and ms[1]["smp_rel"] == 2 and ms[1]["smp_res"] == 99 and
          ms[1]["smp_path"] == 6 and ms[1]["smp_draw"] != 0,
          f"mixed_sampling sampled row smp {ms[1]['smp']}")
    notes.append("sampled_rows baseline blocker resolved: placeholder/no-pick rel=3 and "
                 "diagnostic-argmax mismatch rel=2 with explicit org/path/draw")
    pp = actual_by["pure_prefill"]
    check(len(pp) == 1, f"pure_prefill delta decisions {len(pp)}")
    if len(pp) == 0:
        blockers.append("pure_prefill_step: decision row still dropped")
    missing_prov = [n for n in scenarios for r in actual_by[n]
                    if r["run"] is None or r["emitted_in_run"] is None]
    if missing_prov:
        blockers.append(f"json_omissions: {len(missing_prov)} emitted rows lack run/emitted_in_run")
    check(not missing_prov, "all emitted rows carry run and emitted_in_run")
    notes.append("prefix_id for no-prefix rows remains kNoPrefix=128")

    # ---------------- D278 independent smp semantics ----------------
    check_smp = verify_smp(actual_by, frames)
    summary = {
        "checks": checks,
        "failed": len(failures),
        "failures": failures,
        "blockers": blockers,
        "notes": notes,
        "mismatch_controls": {"cold": cold, "cached": cached,
                              "nontop_actual": nontop_actual,
                              "nontop_diag": nontop_diag},
        "rejections": {"missing_rank": miss_err, "cross_owner": cross,
                       "stale_decode": stale_err, "sampled_placeholder": samp},
    }
    (OUT / "verify.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"verify checks={checks} failed={len(failures)} blockers={len(blockers)}")
    for f in failures[:40]:
        print("FAIL", f)
    for b in blockers:
        print("BLOCKER", b)
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
