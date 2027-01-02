#!/usr/bin/env python3
"""Verify the HALO-12 forensics evidence against the primary log files.

Takes the two read-only evidence directories as arguments (no paths are
embedded). Recomputes source SHA-256 digests and every reported count, hash,
timing and hold frame. Request hashes are compared for equality between
attempts but never printed or stored here. Exit 0 only when all facts match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_SHA256 = {
    "observed-03.jsonl": "5b599ed0acb05c449030f822f728604b720eb3e5b79fe5e941032b2c1e1f6b91",
    "observed-04.jsonl": "28170330a8c9ecdee156456257c81831b0c04dcedeed416876d1a5039a7eb125",
    "observed-05.jsonl": "b61b158e54dfc88aaee2f82bffe335565f5a881465bf691e2e0c7b79beacaa94",
    "observed-06.jsonl": "2744488220ce70eec47c0ee0989aaff671caf95bf7e5da24af4cea39a0025c2f",
    "observed-18.jsonl": "32e95515b44ce0dce1229ace9cfa09b70fcb081fa0b21984b9ee6f8c37861c82",
    "ordinary-03.py": "dcd7153444f823b6bd1bc23ef8c1a788aa5790a110622a8c651085f0b847937b",
    "ordinary-06.py": "31e15fbb4130b81843932d8a03a2972b9b26913b7868046072a044a30f054bf0",
    "ordinary-12.py": "e5c8d4817d2614dcbd05a454723c620cbcf3d0b9f71b327f81742af6fdc547dc",
    "ordinary-13.py": "398d868519304f310b38b1813270d5cebf0f4295fd89a702137ed1f0ae472ce7",
    "ordinary-14.py": "e71eb0ff0a0d05b9e3311081b570a32d4d5ec6b2ad3036e2b1a3cb74859f8a25",
}
EXPECTED_WAVE_SHA256 = {
    "delivery.json": "43f7bcccbaba05a731745096725989bd6809056f56b3f1e54586ed6f8fe8ac90",
    "delivery-r4.json": "a71071c7e4d87a8561934e84a35b16c3fb4a46cc0d8923ad5fee5747a3c2ac4b",
    "solo-pairs.json": "2df8c2f75e9c48efbb24480352d62c591fb6e06776fb6a2c8aec9559923d4700",
}
EXPECTED_LAUNCH_REPORT_SHA256 = "0e01125a2fcec1fedca3218b58223eac3482e223b600cc5b3399fcdf296db6a0"
FLOOR_3136_MIB = 3136 * 1024 * 1024


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _one(events, event):
    matches = [item for item in events if item.get("event") == event]
    if len(matches) != 1:
        raise AssertionError(f"expected one {event} event, found {len(matches)}")
    return matches[0]


def _fact(errors, label, actual, expected):
    if actual != expected:
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spell1-dir", required=True)
    parser.add_argument("--wave8-dir", required=True)
    args = parser.parse_args(argv)
    spell = Path(args.spell1_dir)
    wave = Path(args.wave8_dir)
    errors = []
    facts = {}
    for name, expected in EXPECTED_SHA256.items():
        path = spell / name
        if not path.exists():
            errors.append(f"missing {name}")
            continue
        _fact(errors, f"sha256:{name}", _sha256(path), expected)
    for name, expected in EXPECTED_WAVE_SHA256.items():
        path = wave / name
        if not path.exists():
            errors.append(f"missing {name}")
            continue
        _fact(errors, f"sha256:{name}", _sha256(path), expected)
    report = wave / "cycle1" / "records" / "launch-1820" / "REPORT.md"
    if report.exists():
        _fact(errors, "sha256:launch-1820/REPORT.md", _sha256(report), EXPECTED_LAUNCH_REPORT_SHA256)
        report_text = report.read_text(encoding="utf-8")
        _fact(errors, "report:mentions_28_greedy_mismatches", "28 greedy mismatches" in report_text, True)
        _fact(errors, "report:candidate_diagnosis", "candidate for diagnosing the 28 greedy mismatches" in report_text, True)
        _fact(errors, "report:no_live_attribution", "No live attribution or approval follows" in report_text, True)
        _fact(errors, "report:14_kernel_3_transport_10_runtime", "14 kernel, 3 transport and 10 runtime tests" in report_text, True)
        _fact(errors, "report:1050_wave32", "1,050 wave32 kernels" in report_text, True)
    else:
        errors.append("missing launch-1820/REPORT.md")

    ev03 = _events(spell / "observed-03.jsonl")
    start03 = _one(ev03, "start")
    obs03 = _one(ev03, "observation")
    mem03 = _one(ev03, "memory")["report"]
    rel03 = _one(ev03, "released")
    facts["attempt_03"] = {
        "prompt_tokens": obs03["prompt_tokens"],
        "limit": start03["limit"],
        "kind": start03["kind"],
        "completion_tokens": obs03["completion_tokens"],
        "visible_events": obs03["visible_events"],
        "finish": obs03["finish"],
        "cached": obs03["cached"],
        "reasoning": obs03["reasoning"],
        "assertions": obs03["facts"]["assertions"],
        "correct": obs03["facts"]["correct"],
        "first_visible_ms": obs03["first_visible_ns"] / 1e6,
        "last_visible_ms": obs03["last_visible_ns"] / 1e6,
        "longest_gap_ms": obs03["gaps"]["longest_ns"] / 1e6,
        "p95_ms": obs03["gaps"]["p95_ns"] / 1e6,
        "p99_ms": obs03["gaps"]["p99_ns"] / 1e6,
        "done_ms": obs03["done_ns"] / 1e6,
        "eof_ms": obs03["eof_ns"] / 1e6,
        "tokens_per_s": obs03["client_completion_tokens_per_s"],
        "memory_status": mem03["status"],
        "rank0_low": mem03["samples"][0]["low"],
        "rank0_high": mem03["samples"][0]["high"],
        "rank1_low": mem03["samples"][1]["low"],
        "rank2_low": mem03["samples"][2]["low"],
        "same_units": rel03["same_units"],
        "original_mappings": rel03["original_mappings"],
    }
    for label, actual, expected in (
        ("03.prompt", obs03["prompt_tokens"], 82),
        ("03.limit", start03["limit"], 512),
        ("03.completion", obs03["completion_tokens"], 360),
        ("03.visible_events", obs03["visible_events"], 356),
        ("03.finish", obs03["finish"], "stop"),
        ("03.cached", obs03["cached"], 0),
        ("03.reasoning", obs03["reasoning"], 0),
        ("03.visible_digest_present", isinstance(obs03["facts"].get("visible_sha256"), str) and len(obs03["facts"]["visible_sha256"]) == 64, True),
        ("03.assertions", obs03["facts"]["assertions"], 5),
        ("03.correct", obs03["facts"]["correct"], None),
        ("03.first_visible_ns", obs03["first_visible_ns"], 342339797),
        ("03.last_visible_ns", obs03["last_visible_ns"], 8400626173),
        ("03.longest_gap_ns", obs03["gaps"]["longest_ns"], 274420562),
        ("03.p95_ns", obs03["gaps"]["p95_ns"], 111850537),
        ("03.p99_ns", obs03["gaps"]["p99_ns"], 187081507),
        ("03.done_ns", obs03["done_ns"], 8506279270),
        ("03.eof_ns", obs03["eof_ns"], 8506359542),
        ("03.memory_status", mem03["status"], "ok"),
        ("03.rank0_low", mem03["samples"][0]["low"], 3318493184),
        ("03.rank0_high", mem03["samples"][0]["high"], 3418537984),
        ("03.same_units", rel03["same_units"], True),
        ("03.original_mappings", rel03["original_mappings"], 9),
    ):
        _fact(errors, label, actual, expected)

    ev04 = _events(spell / "observed-04.jsonl")
    start04 = _one(ev04, "start")
    hold04 = _one(ev04, "hold")
    mem04 = _one(ev04, "memory")["report"]
    facts["attempt_04"] = {
        "started": True,
        "same_request_as_03": start04.get("request_sha") == start03.get("request_sha"),
        "observation_present": any(item.get("event") == "observation" for item in ev04),
        "memory_status": mem04["status"],
        "rank0_low": mem04["samples"][0]["low"],
        "rank0_high": mem04["samples"][0]["high"],
        "hold_reason": hold04["reason"],
        "hold_frames": hold04["frames"],
        "below_3136_mib_floor": mem04["samples"][0]["low"] < FLOOR_3136_MIB,
    }
    _fact(errors, "04.same_request_as_03", start04.get("request_sha") == start03.get("request_sha"), True)
    _fact(errors, "04.no_observation", any(item.get("event") == "observation" for item in ev04), False)
    _fact(errors, "04.memory_status", mem04["status"], "memory rank 0")
    _fact(errors, "04.rank0_low", mem04["samples"][0]["low"], 3275800576)
    _fact(errors, "04.rank0_high", mem04["samples"][0]["high"], 3353579520)
    _fact(errors, "04.hold_reason", hold04["reason"], "IncompleteRead")
    _fact(errors, "04.hold_frames", hold04["frames"], [["ordinary-02.py", 148], ["ordinary-02.py", 127], ["ordinary-02.py", 99], ["client.py", 77], ["client.py", 712], ["client.py", 753], ["client.py", 616]])

    ev05 = _events(spell / "observed-05.jsonl")
    hold05 = _one(ev05, "hold")
    mem05 = _one(ev05, "memory")["report"]
    facts["attempt_05"] = {
        "start_event_present": any(item.get("event") == "start" for item in ev05),
        "hold_reason": hold05["reason"],
        "hold_frames": hold05["frames"],
        "rank0_low": mem05["samples"][0]["low"],
        "memory_status": mem05["status"],
        "below_3136_mib_floor": mem05["samples"][0]["low"] < FLOOR_3136_MIB,
    }
    _fact(errors, "05.no_start_event", any(item.get("event") == "start" for item in ev05), False)
    _fact(errors, "05.hold_reason", hold05["reason"], "TimeoutError")
    _fact(errors, "05.hold_frames", hold05["frames"], [["ordinary-03.py", 156], ["ordinary-03.py", 135], ["ordinary-03.py", 98]])
    _fact(errors, "05.rank0_low", mem05["samples"][0]["low"], 3315707904)
    _fact(errors, "05.memory_status", mem05["status"], "ok")

    ev06 = _events(spell / "observed-06.jsonl")
    start06 = _one(ev06, "start")
    obs06 = _one(ev06, "observation")
    mem06 = _one(ev06, "memory")["report"]
    hold06 = _one(ev06, "hold")
    facts["attempt_06"] = {
        "same_request_as_03": start06.get("request_sha") == start03.get("request_sha"),
        "prompt_tokens": obs06["prompt_tokens"],
        "limit": start06["limit"],
        "completion_tokens": obs06["completion_tokens"],
        "visible_events": obs06["visible_events"],
        "finish": obs06["finish"],
        "cached": obs06["cached"],
        "reasoning": obs06["reasoning"],
        "assertions": obs06["facts"]["assertions"],
        "correct": obs06["facts"]["correct"],
        "first_visible_ms": obs06["first_visible_ns"] / 1e6,
        "last_visible_ms": obs06["last_visible_ns"] / 1e6,
        "longest_gap_ms": obs06["gaps"]["longest_ns"] / 1e6,
        "p95_ms": obs06["gaps"]["p95_ns"] / 1e6,
        "p99_ms": obs06["gaps"]["p99_ns"] / 1e6,
        "done_ms": obs06["done_ns"] / 1e6,
        "eof_ms": obs06["eof_ns"] / 1e6,
        "tokens_per_s": obs06["client_completion_tokens_per_s"],
        "memory_status": mem06["status"],
        "rank0_low": mem06["samples"][0]["low"],
        "rank0_high": mem06["samples"][0]["high"],
        "below_3136_mib_floor": mem06["samples"][0]["low"] < FLOOR_3136_MIB,
        "hold_reason": hold06["reason"],
        "hold_frames": hold06["frames"],
    }
    for label, actual, expected in (
        ("06.same_request_as_03", start06.get("request_sha") == start03.get("request_sha"), True),
        ("06.prompt", obs06["prompt_tokens"], 82),
        ("06.completion", obs06["completion_tokens"], 264),
        ("06.visible_events", obs06["visible_events"], 261),
        ("06.finish", obs06["finish"], "stop"),
        ("06.cached", obs06["cached"], 0),
        ("06.reasoning", obs06["reasoning"], 0),
        ("06.visible_digest_present", isinstance(obs06["facts"].get("visible_sha256"), str) and len(obs06["facts"]["visible_sha256"]) == 64, True),
        ("03_06.visible_digest_differs", obs03["facts"]["visible_sha256"] != obs06["facts"]["visible_sha256"], True),
        ("06.assertions", obs06["facts"]["assertions"], 4),
        ("06.first_visible_ns", obs06["first_visible_ns"], 338128535),
        ("06.last_visible_ns", obs06["last_visible_ns"], 5790816784),
        ("06.longest_gap_ns", obs06["gaps"]["longest_ns"], 1060919762),
        ("06.p95_ns", obs06["gaps"]["p95_ns"], 114405603),
        ("06.p99_ns", obs06["gaps"]["p99_ns"], 298442419),
        ("06.done_ns", obs06["done_ns"], 5912039457),
        ("06.eof_ns", obs06["eof_ns"], 5912110592),
        ("06.memory_status", mem06["status"], "memory rank 0"),
        ("06.rank0_low", mem06["samples"][0]["low"], 3282857984),
        ("06.rank0_high", mem06["samples"][0]["high"], 3425972224),
        ("06.below_floor", mem06["samples"][0]["low"] < FLOOR_3136_MIB, True),
        ("06.hold_reason", hold06["reason"], "RuntimeError"),
        ("06.hold_frames", hold06["frames"], [["ordinary-04.py", 163], ["ordinary-04.py", 155], ["localio.py", 158]]),
    ):
        _fact(errors, label, actual, expected)

    ev18 = _events(spell / "observed-18.jsonl")
    start18 = _one(ev18, "start")
    obs18 = _one(ev18, "observation")
    mem18 = _one(ev18, "memory")["report"]
    rel18 = _one(ev18, "released")
    facts["attempt_18"] = {
        "prompt_tokens": obs18["prompt_tokens"],
        "limit": start18["limit"],
        "kind": start18["kind"],
        "completion_tokens": obs18["completion_tokens"],
        "visible_events": obs18["visible_events"],
        "finish": obs18["finish"],
        "exact_format_and_value": obs18["facts"]["exact_format_and_value"],
        "correct": obs18["facts"]["correct"],
        "first_visible_ms": obs18["first_visible_ns"] / 1e6,
        "last_visible_ms": obs18["last_visible_ns"] / 1e6,
        "done_ms": obs18["done_ns"] / 1e6,
        "eof_ms": obs18["eof_ns"] / 1e6,
        "tokens_per_s": obs18["client_completion_tokens_per_s"],
        "memory_status": mem18["status"],
        "rank0_low": mem18["samples"][0]["low"],
        "same_units": rel18["same_units"],
        "original_mappings": rel18["original_mappings"],
    }
    for label, actual, expected in (
        ("18.prompt", obs18["prompt_tokens"], 62),
        ("18.limit", start18["limit"], 16),
        ("18.kind", start18["kind"], "reason"),
        ("18.completion", obs18["completion_tokens"], 2),
        ("18.visible_events", obs18["visible_events"], 1),
        ("18.finish", obs18["finish"], "stop"),
        ("18.visible_digest_present", isinstance(obs18["facts"].get("visible_sha256"), str) and len(obs18["facts"]["visible_sha256"]) == 64, True),
        ("18.exact", obs18["facts"]["exact_format_and_value"], False),
        ("18.correct", obs18["facts"]["correct"], None),
        ("18.first_visible_ns", obs18["first_visible_ns"], 362339367),
        ("18.last_visible_ns", obs18["last_visible_ns"], 362339367),
        ("18.done_ns", obs18["done_ns"], 499139962),
        ("18.eof_ns", obs18["eof_ns"], 499212810),
        ("18.memory_status", mem18["status"], "ok"),
        ("18.rank0_low", mem18["samples"][0]["low"], 3311271936),
        ("18.same_units", rel18["same_units"], True),
        ("18.original_mappings", rel18["original_mappings"], 9),
    ):
        _fact(errors, label, actual, expected)
    facts["attempt_18"]["response_fingerprint_withheld"] = True

    same_wrong = []
    for name, expected_prompt in (("observed-08.jsonl", 69), ("observed-11.jsonl", 69)):
        path = spell / name
        if not path.exists():
            errors.append(f"missing {name}")
            continue
        events = _events(path)
        start = _one(events, "start")
        obs = _one(events, "observation")
        _fact(errors, f"{name}.prompt", obs["prompt_tokens"], expected_prompt)
        _fact(errors, f"{name}.completion", obs["completion_tokens"], 2)
        _fact(errors, f"{name}.finish", obs["finish"], "stop")
        _fact(errors, f"{name}.same_visible_sha_as_18", obs["facts"]["visible_sha256"] == obs18["facts"]["visible_sha256"], True)
        same_wrong.append(
            {
                "prompt_tokens": obs["prompt_tokens"],
                "limit": start["limit"],
                "completion_tokens": obs["completion_tokens"],
                "exact_format_and_value": obs["facts"]["exact_format_and_value"],
            }
        )
    facts["attempts_08_11_same_wrong_two_token_answer"] = same_wrong

    ev15 = _events(spell / "observed-15.jsonl")
    obs15 = _one(ev15, "observation")
    _fact(errors, "15.prompt", obs15["prompt_tokens"], 71)
    _fact(errors, "15.completion", obs15["completion_tokens"], 16)
    _fact(errors, "15.finish", obs15["finish"], "length")
    _fact(errors, "15.visible_digest_present", isinstance(obs15["facts"].get("visible_sha256"), str) and len(obs15["facts"]["visible_sha256"]) == 64, True)
    _fact(errors, "15.exact", obs15["facts"]["exact_format_and_value"], False)
    facts["attempt_15"] = {
        "prompt_tokens": obs15["prompt_tokens"],
        "completion_tokens": obs15["completion_tokens"],
        "finish": obs15["finish"],
        "exact_format_and_value": obs15["facts"]["exact_format_and_value"],
    }

    ev17 = _events(spell / "observed-17.jsonl")
    hold17 = _one(ev17, "hold")
    mem17 = _one(ev17, "memory")["report"]
    _fact(errors, "17.no_start_event", any(item.get("event") == "start" for item in ev17), False)
    _fact(errors, "17.hold_reason", hold17["reason"], "TimeoutError")
    _fact(errors, "17.hold_frames", hold17["frames"], [["ordinary-09.py", 172], ["ordinary-09.py", 149], ["ordinary-09.py", 104]])
    _fact(errors, "17.rank0_low", mem17["samples"][0]["low"], 3303047168)
    facts["attempt_17"] = {
        "start_event_present": False,
        "hold_reason": hold17["reason"],
        "hold_frames": hold17["frames"],
        "rank0_low": mem17["samples"][0]["low"],
        "memory_status": mem17["status"],
    }

    delivery = json.loads((wave / "delivery.json").read_text(encoding="utf-8"))
    delivery_r4 = json.loads((wave / "delivery-r4.json").read_text(encoding="utf-8"))
    solo = json.loads((wave / "solo-pairs.json").read_text(encoding="utf-8"))
    same_size = delivery_r4["same_size_comparisons"]
    archive = {
        "delivery": {
            "files": delivery["files"],
            "traces": delivery["traces"],
            "traced_requests": delivery["traced_requests"],
            "matched": delivery["matched"],
            "unmatched": delivery["unmatched"],
            "stream_rows": delivery["stream_rows"],
            "ambiguous_slots": delivery["ambiguous_slots"],
            "reasoning_only_length": delivery["reasoning_only_length"],
            "chunk_mismatches": delivery["chunk_mismatches"],
            "unmatched_eight_tokens": delivery["unmatched_eight_tokens"],
            "cases": len(delivery["cases"]),
            "comparisons": len(delivery["comparisons"]),
            "comparison_workloads": {
                "prose_steady": sum(1 for item in delivery["comparisons"] if item.get("workload") == "prose_steady"),
                "edit_steady": sum(1 for item in delivery["comparisons"] if item.get("workload") == "edit_steady"),
            },
            "comparisons_with_nonnull_first_difference": sum(
                1 for item in delivery["comparisons"] if any(v is not None for v in (item.get("first_differences") or []))
            ),
        },
        "delivery_r4": {
            "same_size_comparisons": len(same_size),
            "changed_text_any": sum(1 for item in same_size if any(item.get("changed_text") or [])),
            "first_differences_all_null": sum(
                1 for item in same_size if all(v is None for v in (item.get("first_differences") or []))
            ),
            "changed_incomplete_any": sum(1 for item in same_size if any(item.get("changed_incomplete") or [])),
            "pair_exclusions": delivery_r4["pair_exclusions"],
            "exploratory": delivery_r4["exploratory"],
            "build_attested": delivery_r4["build_attested"],
            "producer_timestamps_available": delivery_r4["producer_timestamps_available"],
            "scope": delivery_r4["scope"],
        },
        "solo_pairs": {
            "build_attested": solo["build_attested"],
            "distribution_verified": solo["distribution_verified"],
            "comparisons": [],
        },
    }
    for label, actual, expected in (
        ("delivery.files", delivery["files"], 36),
        ("delivery.traces", delivery["traces"], 26),
        ("delivery.traced_requests", delivery["traced_requests"], 779),
        ("delivery.matched", delivery["matched"], 742),
        ("delivery.unmatched", delivery["unmatched"], 37),
        ("delivery.stream_rows", delivery["stream_rows"], 686),
        ("delivery.length", delivery["length"], 686),
        ("delivery.ambiguous_slots", delivery["ambiguous_slots"], 10),
        ("delivery.reasoning_only_length", delivery["reasoning_only_length"], 564),
        ("delivery.chunk_mismatches", delivery["chunk_mismatches"], 420),
        ("delivery.unmatched_eight_tokens", delivery["unmatched_eight_tokens"], 36),
        ("delivery.cases", len(delivery["cases"]), 147),
        ("delivery.comparisons", len(delivery["comparisons"]), 96),
        ("delivery.comparison_prose", archive["delivery"]["comparison_workloads"]["prose_steady"], 48),
        ("delivery.comparison_edit", archive["delivery"]["comparison_workloads"]["edit_steady"], 48),
        ("delivery.comparisons_nonnull", archive["delivery"]["comparisons_with_nonnull_first_difference"], 96),
        ("r4.same_size", len(same_size), 486),
        ("r4.changed_text", archive["delivery_r4"]["changed_text_any"], 485),
        ("r4.all_null_first_differences", archive["delivery_r4"]["first_differences_all_null"], 1),
        ("r4.pair_exclusions", delivery_r4["pair_exclusions"]["different_model_or_mode"], 234),
        ("r4.exploratory", delivery_r4["exploratory"], True),
        ("r4.build_attested", delivery_r4["build_attested"], False),
        ("r4.producer_timestamps", delivery_r4["producer_timestamps_available"], False),
        ("solo.build_attested", solo["build_attested"], False),
        ("solo.distribution_verified", solo["distribution_verified"], False),
    ):
        _fact(errors, label, actual, expected)
    for index, comparison in enumerate(solo["comparisons"]):
        cases = {}
        for case_name, row in comparison["cases"].items():
            cases[case_name] = {
                "first_difference": row.get("first_difference"),
                "same_tokens": row.get("same_tokens"),
                "same_text": row.get("same_text"),
                "visible": [client.get("visible") for client in row["client"]],
                "limited": [client.get("limited") for client in row["client"]],
            }
        archive["solo_pairs"]["comparisons"].append({"files": comparison["files"], "cases": cases})
    _fact(errors, "solo.comparisons", len(solo["comparisons"]), 4)
    facts["archive"] = archive
    facts["raw_28_pair_records_found"] = False
    facts["notes"] = [
        "Raw per-pair records for the 28/28 concurrent mismatches were not found in the inspected cycle1/records summaries; only archive summaries and launch-1820 REPORT.md were available.",
        "Request hashes are compared for equality between attempts and are never printed or stored in evidence.",
        "Low-entropy response fingerprints and response-recovery details are withheld from shareable forensics outputs; raw logs remain private.",
    ]
    output = {"ok": not errors, "errors": errors, "facts": facts}
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
