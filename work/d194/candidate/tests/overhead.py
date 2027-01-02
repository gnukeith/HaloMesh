#!/usr/bin/env python3
"""mf7: cost of the repaired reader against the base reader, same bytes.

This is validation cost on the dev machine only. It is not an inference-speed,
TTFT or decode measurement and must not be quoted as one: no model, no GPU and
no cluster is involved, and the captures are synthetic.

usage: overhead.py CYCLE_DIR   (needs the paired repro's captures)
"""
import json
import pathlib
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CYCLE = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
MODES = ("normal", "split", "reuse", "throw", "prefill")
REPS = 7


def main():
    if len(sys.argv) != 2:
        print("usage: overhead.py CYCLE_DIR", file=sys.stderr)
        return 2
    base = CYCLE / "compare-v1/mf3/consumer/validate_frames_v2.py"
    v4 = ROOT / "consumer" / "validate_frames_v4.py"
    runs = ROOT / "out" / "build" / "runs"
    if not runs.is_dir():
        print("missing out/build/runs: run tests/pair_repro.py first", file=sys.stderr)
        return 2
    tmp = ROOT / "out" / "overhead"
    tmp.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"{'mode':<9} {'frames':>6} {'bytes':>8} {'base ms':>9} {'v4 ms':>9} "
          f"{'delta ms':>9} {'ratio':>6}")
    for mode in MODES:
        d = runs / mode
        if not (d / "capture").is_file():
            continue
        frames = sum(1 for ln in (d / "capture").read_bytes().split(b"\n") if ln.strip())
        nbytes = (d / "capture").stat().st_size
        times = {}
        for label, reader in (("base", base), ("v4", v4)):
            samples = []
            for i in range(REPS):
                out_json = tmp / f"{mode}_{label}_{i}.json"
                t0 = time.perf_counter()
                p = subprocess.run([sys.executable, str(reader), str(d / "capture"),
                                    "--final-snapshot", str(d / "final"),
                                    "--json", str(out_json)],
                                   capture_output=True, text=True, timeout=120)
                samples.append((time.perf_counter() - t0) * 1000.0)
                if p.returncode not in (0, 1):
                    print(f"reader {label} failed on {mode}: rc={p.returncode}",
                          file=sys.stderr)
                    return 2
            times[label] = statistics.median(samples)
        row = {"mode": mode, "frames": frames, "bytes": nbytes,
               "base_median_ms": round(times["base"], 2),
               "v4_median_ms": round(times["v4"], 2),
               "delta_ms": round(times["v4"] - times["base"], 2),
               "ratio": round(times["v4"] / times["base"], 3),
               "reps": REPS}
        rows.append(row)
        print(f"{mode:<9} {frames:>6} {nbytes:>8} {row['base_median_ms']:>9.2f} "
              f"{row['v4_median_ms']:>9.2f} {row['delta_ms']:>9.2f} {row['ratio']:>6.3f}")

    worst = max((r["ratio"] for r in rows), default=1.0)
    print(f"median of {REPS} process runs per reader per mode; "
          f"worst v4/base ratio {worst:.3f}")
    print("validation cost only: not an inference-speed, TTFT or decode claim")
    (ROOT / "out" / "overhead.json").write_text(json.dumps(
        {"rows": rows, "reps": REPS,
         "note": "dev-machine validation cost; no model, GPU or cluster involved"},
        indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
