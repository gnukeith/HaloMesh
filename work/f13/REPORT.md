# F13 report: compact truthful fix for F12 telemetry framing

Status: **preliminary, offline development scratch only**. No approval, merge,
deployment, commit, cluster action, service, network, HIP build, Cargo build,
global write, or extra agent was used.

## Artifacts (relative to worktree root)

- `work/f13/PLAN.md`
- `work/f13/delta_f13_vs_f12.patch` — unified delta against F12 (applies clean,
  zero fuzz, to the F12-patched tree)
- `work/f13/tests/f13_adverse_framing.cpp` — direct SpecTelemetry adverse
  framing/failure-injection tests
- `work/f13/tests/f13_sink_mixed_overflow.cpp` — real F12 TokenSink slice
  mixed-callback overflow test
- `work/f13/evidence/final_checks.txt` — bounded verification results
- `work/f13/evidence/repro_f12_failures.txt` — pre-fix failure evidence
- `work/f13/evidence/validate_*.out`, `evidence/mm_*.txt` — validator and
  `-MM` dependency evidence

## Checksums (sha256)

- Base supplied `spec_telemetry.hpp`:
  `d2e0094af82047766682ade08b32939ee1abcf66ce713b651bf1b97dcf3b10dd`
- Supplied F12 patch `delta_f12_delivery_honesty.patch`:
  `89666733663f372c71719d963e487d8d774e0f6e9626e675a6f1193cfd6adda0`
- F12-patched `spec_telemetry.hpp` before F13:
  `860d160ca6bba8e9652ec3c23d70f75ebcb15ed050a61206843f97bb65820b2d`
- Final F13-patched `spec_telemetry.hpp`:
  `9811986442eedd9149bd19cc1860c12e3d73e1a8d95887ef60b51b1c9b61b317`
- `delta_f13_vs_f12.patch`:
  `63b3b6872bb2e7ecd3e3fa703137eae91b5522e2d3ff6892b7b98ddfb726c60a`
- `tests/f13_adverse_framing.cpp`:
  `4cde30c6c7e76cfc6df721338eb99450e9bd40bb0b257cb43dfebd1ca2078bd9`
- `tests/f13_sink_mixed_overflow.cpp`:
  `34a2fb2fd366cb0589ef45319cc1b0da7e261de19deb7e4df77f1d137e30ef63`
- Extracted patched TokenSink slices:
  decl `82f9d28385e20c939ee26bc4b5fd825a95df7ff0b95a4fcc67ed49567128c2d8`,
  emit `002d64726f45148ef7b589215b5f060398dedd96553c3240e47a5b2823fcb609`.

## F12 failures reproduced before the fix

With the supplied original `runtime/tests/test_spec_telemetry.cpp` compiled
directly from the read-only test path against the F12-patched header (the F12
harness had accidentally resolved copied tests to the adjacent base header for
three cases), the real CTest assertions failed exactly:

```
FAIL line 170: line.find('\n') == line.size() - 1u
FAIL line 616: agg.find("\"by_S\":{\"1\":{\"steps\":1") != std::string::npos
FAIL line 617: agg.find("\"9\":{\"steps\":1") != std::string::npos
FAIL line 2000: lines.front().size() <= 4096u
FAIL line 2004: lines[i].size() <= 4096u
checks=108440 failures=5
```

Causes: F12 appended five fields to every slot/generation row, pushing the
ordinary 7-slot concurrency aggregate from 11407 bytes past the unchanged 12288
inline threshold, and appended the delivery/timing suffix to every split
summary, pushing the largest realistic split summary from 3963 to 4176 bytes over
the unchanged 4096-bound.

## Fix applied (only `runtime/src/spec_telemetry.hpp`)

1. **Slot/generation rows**: existing fields unchanged. New
   `partial_streams`/`partial_unreached` are emitted when nonzero; per-row
   `delivered_accepted/refused/suppressed/unattempted` are emitted (all four
   distinctions) when any is nonzero. Zero-valued additions are omitted, matching
   the existing census convention (absent means all-zero). This restores the
   ordinary row shape/size without silently losing a nonzero value.
2. **Split summary fallback**: build the full-name F12 summary first; only if it
   would exceed the existing 4096 framing bound (`kMaxSplitSummaryBytes`), rewrite
   it with documented compact value-complete aliases:
   - `delivery`: `{a=accepted,r=refused,s=suppressed,u=unattempted,n=streams,i=incomplete_streams,ok=ok}`
   - `cb` = `callback_ms`
   - `phase_scope` = `"batch_nonadd;no_cb"`, equivalent to
     `"shared_batch_non_additive;verify_excludes_client_callback"`
   Every value is preserved; no field is dropped silently. Smaller split
   summaries, step frames, inline aggregates, detail rows and `aggregate_end`
   keep the full F12 field names and exact `phase_scope` string.
3. **Kept unchanged**: all existing JSON keys/semantics, F12 callback
   distinctions, verify-scope callback exclusion, `callback_ms` publication,
   F10 explicit terminal completeness (`complete`, `aggregate_end`,
   `summary_written`, split census, `AggregateDelivery` fail-closed drain),
   thresholds (12288 inline, 4096 summary bound, 65536 record bound, no tolerance
   or timeout changes), every existing test, and old API behavior for completed
   streams without a supplied `TokenDelivery`.

## Verification run after the last edit

All builds were single-job host CPU builds with
`g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread`,
`taskset -c 8`, `ulimit -f 16384`, bounded outputs. Exact original test sources
were compiled from the read-only `frontier-review/telemetry-kernels/runtime/tests`
path with `-I` pointing at the F13 scratch header; `-MM` output for every test
and harness resolves `spec_telemetry.hpp` to the patched scratch header and no
`scratch/base` path (see `evidence/mm_*.txt`).

| Check | Result |
|---|---|
| exact original `test_step_profile` | rc=0, `SUMMARY: 28 run, 0 failed` |
| exact original `test_spec_telemetry` | rc=0, `checks=108440 failures=0` |
| exact original `test_spec_telemetry_f10` | rc=0, `f10 checks=173 failures=0` |
| D90 `review_regression.cpp` | rc=0, `review_checks=1621 failures=0` |
| `d90/validate_frames.py` on D90 frames | rc=0, `validation_errors=0` |
| F12 real TokenSink `f12_delivery.cpp` | rc=0, `f12_checks=110 failures=0` |
| F12 `F12_BUG_NO_EXCLUDE` negative control | rc=1, 6 failures (expected) |
| F12 `F12_BUG_SUPPRESSED_AS_ACCEPTED` negative control | rc=1, 14 failures (expected) |
| F12 `F12_BUG_UNATTEMPTED_AS_ACCEPTED` negative control | rc=1, 4 failures (expected) |
| F12 `f12_defect.cpp` patched build | rc=0, `f12_defect_checks=12 failures=0` |
| F12 `f12_defect.cpp` base build (defect assertion) | rc=0, `f12_defect_checks=10 failures=0` |
| F13 adverse framing test | rc=0, `f13_checks=16082 failures=0` |
| `validate_frames.py` on F13 adverse frames | rc=0, `validation_errors=0` (553 frames, 6 groups) |
| F13 real TokenSink mixed overflow test | rc=0, `f13_sink_checks=2914 failures=0` |
| `validate_frames.py` on F13 sink frames | rc=0, `validation_errors=0` (264 frames, 2 groups) |
| F13 negative mutants m1/m2/m3 (misclassify compact suppressed, always compact, drop partial) | rc=1 each (7, 3, 1 failures; discriminating) |

Measured bounds on the original `test_spec_telemetry --dump-json` output after
the fix: max split summary 4073 bytes (compact fallback), max full-name split
summary 3584 bytes, max detail line 587 bytes; no summary/detail over 4096.
The new F13 adverse test also asserts summary/details/end <=4096 with nonzero
mixed callbacks, callback_ms=30ms, partial rows, and explicit end-missing/split
verdicts under injected write failures (summary missing, first detail missing,
mid-details missing, end missing). F12 `f12_delivery.cpp` includes the real-clock
slow callback test (2ms busy wait) and callback-refusal injection.

### Reproduce (from worktree root)

```bash
W="$PWD/work/f13"
R=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
rm -rf "$W/scratch" "$W/out" "$W/gen"
mkdir -p "$W/scratch/base" "$W/scratch/f12" "$W/scratch/f12-src" "$W/out" "$W/gen"
cp -a "$R/frontier-review/telemetry-kernels/." "$W/scratch/base/"
cp -a "$R/frontier-review/telemetry-kernels/." "$W/scratch/f12/"
cp -a "$R/f12-repro/src/." "$W/scratch/f12-src/"
cp "$R/frontier-review/review_regression.cpp" "$W/scratch/"
cp "$R/d90/validate_frames.py" "$W/scratch/"
patch -p1 -F0 -d "$W/scratch/f12" < "$R/f12-repro/delta_f12_delivery_honesty.patch"
patch -p1 -F0 -d "$W/scratch/f12" < "$W/delta_f13_vs_f12.patch"
CXX="g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread"
T="$R/frontier-review/telemetry-kernels/runtime/tests"
ulimit -f 16384
for t in test_step_profile test_spec_telemetry test_spec_telemetry_f10; do
  $CXX -I"$W/scratch/f12/runtime/src" -MM "$T/$t.cpp" > "$W/evidence/mm_$t.txt"
  $CXX -I"$W/scratch/f12/runtime/src" "$T/$t.cpp" -o "$W/out/$t"
  taskset -c 8 timeout 120 "$W/out/$t" > "$W/evidence/run_$t.out" 2>&1
done
$CXX -I"$W/scratch/f12/runtime/src" "$W/scratch/review_regression.cpp" -o "$W/out/review_regression"
taskset -c 8 timeout 120 "$W/out/review_regression" "$W/evidence/review_regression_frames.jsonl" > "$W/evidence/review_regression.out" 2>&1
python3 "$W/scratch/validate_frames.py" "$W/evidence/review_regression_frames.jsonl"
bash "$W/scratch/f12-src/slice.sh" patched "$W/scratch/f12/runtime/src/runtime_internal.hpp" "$W/scratch/f12/runtime/src/forward.cpp" "$W/gen"
bash "$W/scratch/f12-src/slice.sh" base "$W/scratch/base/runtime/src/runtime_internal.hpp" "$W/scratch/base/runtime/src/forward.cpp" "$W/gen"
mkdir -p "$W/scratch/gen" && cp -a "$W/gen/." "$W/scratch/gen/"
$CXX -I"$W/scratch/f12/runtime/src" -I"$W/scratch/f12/include" -I"$W/scratch/f12-src" \
  -DF12_SINK_DECL_INC='"../gen/patched_sink_decl.inc"' \
  -DF12_SINK_EMIT_INC='"../gen/patched_sink_emit.inc"' \
  "$W/scratch/f12-src/f12_delivery.cpp" -o "$W/out/f12_delivery"
taskset -c 8 timeout 120 "$W/out/f12_delivery"
# negative controls add -D F12_BUG_NO_EXCLUDE / F12_BUG_SUPPRESSED_AS_ACCEPTED / F12_BUG_UNATTEMPTED_AS_ACCEPTED
$CXX -I"$W/scratch/f12/runtime/src" "$W/tests/f13_adverse_framing.cpp" -o "$W/out/f13_adverse_framing"
taskset -c 8 timeout 120 "$W/out/f13_adverse_framing" "$W/evidence/f13_adverse_frames.jsonl"
python3 "$W/scratch/validate_frames.py" "$W/evidence/f13_adverse_frames.jsonl"
$CXX -I"$W/scratch/f12/runtime/src" -I"$W/scratch/f12/include" -I"$W/scratch/f12-src" \
  -DF12_SINK_DECL_INC='"../gen/patched_sink_decl.inc"' \
  -DF12_SINK_EMIT_INC='"../gen/patched_sink_emit.inc"' \
  "$W/tests/f13_sink_mixed_overflow.cpp" -o "$W/out/f13_sink_mixed_overflow"
taskset -c 8 timeout 120 "$W/out/f13_sink_mixed_overflow" "$W/evidence/f13_sink_frames.jsonl"
python3 "$W/scratch/validate_frames.py" "$W/evidence/f13_sink_frames.jsonl"
```

## Limitations and open points

- No CMake/CTest invocation: this runtime CMake requires `hipcc` and AMD
  libraries and the assignment forbids HIP/Cargo/installs. The exact original
  test translation units and CMake-equivalent warnings/flags were compiled
  directly with `g++`; all pre-existing CTest assertions in the touched test
  file passed, including lines 170/616/617/2000/2004.
- No compute node, service, network, deployment, commit, global write, or
  independent reviewer/approval was performed. Independent paired review remains
  required by the program setting.
- Compact summary aliases are intentionally a second schema only for split
  summaries whose full-name form would exceed 4096. Full official F12 names are
  always present on step frames, inline aggregates, detail rows, and
  `aggregate_end`. A consumer reading only an oversized split summary must use
  the documented alias mapping in `write_delivery_compact` / this report.
- All measurements are offline host checks, not target inference speed or
  deployed reliability. No existing test, quota, tolerance, timeout, threshold,
  or gate was changed.
