#!/usr/bin/env python3
"""Independent verifier for D272 synthetic rank-completeness evidence."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
U32MAX = 4294967295


def fbits(x: float) -> int:
    import struct
    return struct.unpack("<I", struct.pack("<f", x))[0]


def load():
    rows = []
    for line in (OUT / "results.jsonl").read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def find(rows, suite, case, row=0):
    hits = [r for r in rows if r.get("suite") == suite and r.get("case") == case
            and r.get("row", 0) == row]
    if len(hits) != 1:
        raise AssertionError(f"expected one {suite}/{case}/{row}, got {len(hits)}")
    return hits[0]


def main() -> int:
    rows = load()
    checks = 0
    failures = []

    def eq(label, got, want):
        nonlocal checks
        checks += 1
        if got != want:
            failures.append(f"{label}: got {got!r} want {want!r}")

    # --- fake-transport cases against the real extracted inline_pick_batch ---
    fake_expect = {
        "conforming_rank0": dict(inline_status=0, adapter_status=0, ranks_present=7,
                                 winner=100, winner_rank=0, chosen=100, tok0=100,
                                 tok1=43109, tok2=86215, evidence_count=1, calls=1),
        "conforming_rank1_reverse": dict(inline_status=0, adapter_status=0,
                                         ranks_present=7, winner=43114, winner_rank=1,
                                         chosen=43114, tok0=5, tok1=43114, tok2=86215,
                                         evidence_count=1, calls=1),
        "conforming_rank2": dict(inline_status=0, adapter_status=0, ranks_present=7,
                                 winner=86217, winner_rank=2, chosen=86217, tok0=5,
                                 tok1=43111, tok2=86217, evidence_count=1, calls=1),
        "legit_zero_score": dict(inline_status=0, adapter_status=0, ranks_present=7,
                                 winner=10, winner_rank=0, chosen=10, tok0=10,
                                 tok1=43109, tok2=86208, score1_bits=0, score2_bits=0,
                                 evidence_count=1, calls=1),
        "legit_zero_id": dict(inline_status=0, adapter_status=0, ranks_present=7,
                              winner=10, winner_rank=0, chosen=10, tok0=10,
                              tok1=43104, tok2=86208, score1_bits=fbits(0.25),
                              score2_bits=fbits(0.125), evidence_count=1, calls=1),
        "legit_neg_zero": dict(inline_status=0, adapter_status=0, ranks_present=7,
                               winner=43104, winner_rank=1, chosen=43104, tok0=5,
                               tok1=43104, tok2=86208, score1_bits=0x80000000,
                               score2_bits=0x80000000, evidence_count=1, calls=1),
        "missing_overwrite_fresh": dict(inline_status=0, adapter_status=9,
                                        pre_ranks_present=7, ranks_present=0,
                                        winner=U32MAX, winner_rank=255, tok0=U32MAX,
                                        tok1=U32MAX, tok2=U32MAX, evidence_count=1,
                                        calls=1),
        "missing_overwrite_one_link": dict(inline_status=0, adapter_status=9,
                                           pre_ranks_present=7, ranks_present=0,
                                           winner=U32MAX, winner_rank=255, evidence_count=1,
                                           calls=1),
        "duplicate_ranks": dict(inline_status=0, adapter_status=9,
                                pre_ranks_present=7, ranks_present=0, winner=U32MAX,
                                winner_rank=255, evidence_count=1, calls=1),
        "duplicate_peer_link": dict(inline_status=9, adapter_status=9,
                                    pre_ranks_present=0x5A, ranks_present=0,
                                    winner=U32MAX, winner_rank=255, chosen=0xDEADBEEF,
                                    evidence_count=0, calls=0),
        "truncated_bytes": dict(inline_status=0, adapter_status=9,
                                pre_ranks_present=7, ranks_present=0, winner=U32MAX,
                                winner_rank=255, evidence_count=1, calls=1),
        "incorrect_count_extra_bytes": dict(inline_status=0, adapter_status=9,
                                            pre_ranks_present=7, ranks_present=0,
                                            winner=U32MAX, winner_rank=255,
                                            evidence_count=1, calls=1),
        "one_invalid_peer_payload": dict(inline_status=9, adapter_status=9,
                                         pre_ranks_present=3, ranks_present=0,
                                         winner=U32MAX, winner_rank=255,
                                         tok0=U32MAX, tok1=U32MAX, tok2=U32MAX,
                                         evidence_count=1, calls=1),
        "one_transport_error": dict(inline_status=4, adapter_status=4,
                                    pre_ranks_present=0x5A, ranks_present=0,
                                    winner=U32MAX, winner_rank=255, evidence_count=1,
                                    calls=1),
        "count_zero": dict(inline_status=0, adapter_status=0, evidence_count=0, calls=0),
    }
    for case, exp in fake_expect.items():
        r = find(rows, "fake", case, 0)
        for k, v in exp.items():
            eq(f"fake/{case}/{k}", r.get(k), v)

    # Edge/byte detail for legitimate zero payloads and stale/partial cases.
    r = find(rows, "fake", "legit_zero_score", 0)
    eq("legit_zero_score/pre_tok2", r.get("pre_tok2"), 86208)
    r = find(rows, "fake", "stale_exchange", 0)
    eq("stale_exchange/row0/inline", r.get("inline_status"), 0)
    eq("stale_exchange/row0/adapter", r.get("adapter_status"), 9)
    eq("stale_exchange/row0/pre_prs", r.get("pre_ranks_present"), 7)
    eq("stale_exchange/row0/evidence", r.get("evidence_count"), 2)
    r = find(rows, "fake", "stale_exchange", 16)
    eq("stale_exchange/row16/inline", r.get("inline_status"), 0)
    eq("stale_exchange/row16/adapter", r.get("adapter_status"), 9)
    eq("stale_exchange/row16/pre_prs", r.get("pre_ranks_present"), 7)
    # Row 16 reads row-0 stale peer bytes (local 100/200) rather than 116/216.
    eq("stale_exchange/row16/pre_tok1", r.get("pre_tok1"), 43104 + 100)
    eq("stale_exchange/row16/pre_tok2", r.get("pre_tok2"), 86208 + 200)
    eq("stale_exchange/row16/chosen", r.get("chosen"), 17)
    r = find(rows, "fake", "incorrect_count_partial_rows", 0)
    eq("partial_rows/row0/inline", r.get("inline_status"), 0)
    eq("partial_rows/row0/adapter", r.get("adapter_status"), 9)
    eq("partial_rows/row0/pre_tok1", r.get("pre_tok1"), 43109)
    r = find(rows, "fake", "incorrect_count_partial_rows", 1)
    eq("partial_rows/row1/inline", r.get("inline_status"), 0)
    eq("partial_rows/row1/adapter", r.get("adapter_status"), 9)
    eq("partial_rows/row1/pre_tok1", r.get("pre_tok1"), 43104)
    eq("partial_rows/row1/pre_tok2", r.get("pre_tok2"), 86208)
    r = find(rows, "fake", "missing_overwrite_fresh", 0)
    eq("missing_fresh/pre_tok1", r.get("pre_tok1"), 43104)
    eq("missing_fresh/pre_tok2", r.get("pre_tok2"), 86208)
    r = find(rows, "fake", "duplicate_ranks", 0)
    eq("duplicate_ranks/pre_tok1", r.get("pre_tok1"), 43109)
    eq("duplicate_ranks/pre_tok2", r.get("pre_tok2"), 86213)

    # --- source-derived transport model ---
    transport_expect = {
        "t_full": dict(status=0, peer0_byte0=0x5A, peer1_byte0=0xA5, seq_after=1),
        "t_zero_payload": dict(status=0, peer0_byte0=0, peer1_byte0=0, seq_after=1),
        "t_missing_link1": dict(status=13, peer0_byte0=0, peer1_byte0=0, seq_after=0),
        "t_truncated_link0": dict(status=13, seq_after=0),
        "t_extra_link0": dict(status=13, seq_after=0),
        "t_stale_seq_primed": dict(status=15, seq_after=1),
        "t_duplicate_seq": dict(status=15, seq_after=0),
        "t_second_consecutive": dict(status=0, peer0_byte0=0x5A,
                                     peer1_byte0=0xA5, seq_after=2),
    }
    for case, exp in transport_expect.items():
        r = find(rows, "transport", case)
        for k, v in exp.items():
            eq(f"transport/{case}/{k}", r.get(k), v)

    peerid_expect = {
        "peerid_distinct_ok": 1,
        "peerid_duplicate_rejected": 0,
        "peerid_self_rejected": 0,
    }
    for case, want in peerid_expect.items():
        r = find(rows, "peerid", case)
        eq(f"peerid/{case}/valid", r.get("valid"), want)

    # Conforming multi-chunk: both chunks valid, adapter accepts all 17 rows.
    mc_rows = [r for r in rows if r.get("suite") == "fake"
               and r.get("case") == "conforming_multi_chunk"]
    eq("conforming_multi_chunk/rows", len(mc_rows), 17)
    for i, r in enumerate(mc_rows):
        eq(f"conforming_multi_chunk/{i}/inline", r.get("inline_status"), 0)
        eq(f"conforming_multi_chunk/{i}/adapter", r.get("adapter_status"), 0)
        eq(f"conforming_multi_chunk/{i}/ranks", r.get("ranks_present"), 7)
        eq(f"conforming_multi_chunk/{i}/chosen", r.get("chosen"), i + 1)
        eq(f"conforming_multi_chunk/{i}/evidence", r.get("evidence_count"), 2)
    r = mc_rows[16]
    eq("conforming_multi_chunk/16/tok1", r.get("tok1"), 43104 + 116)
    eq("conforming_multi_chunk/16/tok2", r.get("tok2"), 86208 + 216)

    # Expected row counts for multi-row cases.
    stale_rows = [r for r in rows if r.get("suite") == "fake"
                  and r.get("case") == "stale_exchange"]
    eq("stale_exchange/rows", len(stale_rows), 17)
    partial_rows = [r for r in rows if r.get("suite") == "fake"
                    and r.get("case") == "incorrect_count_partial_rows"]
    eq("partial_rows/rows", len(partial_rows), 2)

    summary = {"checks": checks, "failures": len(failures), "failed": failures[:20]}
    (OUT / "verify.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        print(f"FAIL checks={checks} failures={len(failures)}")
        for f in failures[:20]:
            print("  " + f)
        return 1
    print(f"PASS checks={checks} failures=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
