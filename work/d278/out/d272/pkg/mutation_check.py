#!/usr/bin/env python3
"""Two-edit negative controls for the D272 synthetic rank-evidence adapter.

Builds mutated adapter headers in out/mutant/<name>/ and compiles a copy of the
real harness against each. Every mutation must flip the paired negative control
without changing the legitimate zero cases.
"""
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review")
F20 = ROOT / "cycle" / "pinned" / "f20" / "candidate"
LIMIT = ROOT / "cycle" / "limits" / "4"
CXXFLAGS = ["-std=c++20", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
            "-fno-fast-math", "-ffp-contract=off"]


def run(cmd):
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def parse_rows(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def find(rows, case, row=0):
    hits = [r for r in rows if r.get("suite") == "fake" and r.get("case") == case
            and r.get("row", 0) == row]
    if len(hits) != 1:
        raise AssertionError(f"missing {case}/{row}")
    return hits[0]


def main() -> int:
    src = (HERE / "rank_evidence_adapter.hpp").read_text()
    marker = "inline hm_engine_status_t finalize_pick_batch("
    if marker not in src:
        print("adapter marker missing", file=sys.stderr)
        return 2
    head = src[:src.index(marker)]
    tail = "\n} // namespace hmrt::dec_cap::synthetic\n\n#endif\n"

    no_gate_body = """inline hm_engine_status_t finalize_pick_batch(
    hm_engine_status_t inline_st, const RankEvidenceLog &log,
    const int peer_link[3], uint32_t me, uint32_t count, uint32_t inline_picks,
    dec_cap::PickTrace *trace) {
    (void)log; (void)peer_link; (void)me; (void)inline_picks;
    if (inline_st != HM_ENGINE_OK) {
        clear_pick_trace(trace, count);
        return inline_st;
    }
    return HM_ENGINE_OK;
}
"""
    no_seq = src.replace(
        "if (ok && k != 0) ok = (e.seq == log.ex[k - 1].seq + 1u);\n", "")
    if no_seq == src:
        print("no_seq mutation did not apply", file=sys.stderr)
        return 2
    no_bytes = src.replace(
        "if (e.written_bytes[link] != need) {\n                    ok = false;\n                    break;\n                }\n",
        "")
    if no_bytes == src:
        print("no_bytes mutation did not apply", file=sys.stderr)
        return 2

    mutations = {
        "no_gate": head + no_gate_body + tail,
        "no_seq": no_seq,
        "no_bytes": no_bytes,
    }
    results = {"mutations": {}, "failures": []}
    checks = 0
    for name, text in mutations.items():
        d = OUT / "mutant" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "rank_evidence_adapter.hpp").write_text(text)
        shutil.copyfile(HERE / "harness.cpp", d / "harness.cpp")
        exe = d / "harness"
        run(["g++", *CXXFLAGS, f"-I{d}", f"-I{HERE}",
             f"-I{F20 / 'runtime' / 'src'}", f"-I{F20 / 'include'}",
             f"-I{F20 / 'transport' / 'include'}", str(d / "harness.cpp"),
             "-o", str(exe)])
        proc = run([str(exe)])
        rows = parse_rows(proc.stdout)
        info = {}
        for case, row in [("legit_zero_score", 0), ("legit_zero_id", 0),
                          ("legit_neg_zero", 0), ("missing_overwrite_fresh", 0),
                          ("stale_exchange", 16), ("duplicate_ranks", 0),
                          ("truncated_bytes", 0),
                          ("incorrect_count_partial_rows", 1),
                          ("missing_overwrite_one_link", 0)]:
            r = find(rows, case, row)
            info[f"{case}:{row}"] = {
                "inline_status": r["inline_status"],
                "adapter_status": r["adapter_status"],
                "ranks_present": r["ranks_present"],
            }
        results["mutations"][name] = info

    # Expected flips: mutation must let its targeted negative control pass.
    def expect(mut, key, adapter_status, ranks_present):
        nonlocal checks
        checks += 1
        got = results["mutations"][mut][key]
        if got["adapter_status"] != adapter_status or got["ranks_present"] != ranks_present:
            results["failures"].append(
                f"{mut}/{key}: got {got} want adapter={adapter_status} prs={ranks_present}")

    for key in ["legit_zero_score:0", "legit_zero_id:0", "legit_neg_zero:0"]:
        expect("no_gate", key, 0, 7)
        expect("no_seq", key, 0, 7)
        expect("no_bytes", key, 0, 7)
    expect("no_gate", "missing_overwrite_fresh:0", 0, 7)
    expect("no_gate", "stale_exchange:16", 0, 7)
    expect("no_gate", "duplicate_ranks:0", 0, 7)
    expect("no_gate", "truncated_bytes:0", 0, 7)
    expect("no_gate", "incorrect_count_partial_rows:1", 0, 7)
    expect("no_seq", "stale_exchange:16", 0, 7)
    expect("no_seq", "missing_overwrite_fresh:0", 9, 0)
    expect("no_bytes", "truncated_bytes:0", 0, 7)
    expect("no_bytes", "incorrect_count_partial_rows:1", 0, 7)
    expect("no_bytes", "missing_overwrite_one_link:0", 0, 7)
    expect("no_bytes", "stale_exchange:16", 9, 0)

    results["checks"] = checks
    results["failure_count"] = len(results["failures"])
    (OUT / "mutation.json").write_text(json.dumps(results, indent=2) + "\n")
    if results["failures"]:
        print(f"MUTATION FAIL checks={checks} failures={len(results['failures'])}")
        for f in results["failures"][:20]:
            print("  " + f)
        return 1
    print(f"MUTATION PASS checks={checks} failures=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
