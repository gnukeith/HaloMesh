# D300 REPORT · compose D285 ordered16 selector onto Y22

**Disposition: REJECT the D285 ordered16 join onto Y22. Minimal accepted delta
vs pinned Y22 is empty (do not apply `candidate.patch`).** The candidate is
bit-exact and cleanup-clean on both compilers, and it keeps the common ordered
width16 gain, but the guarded join still fails the equal paired gate on both
compilers: single/row0 exceptional cases regress in GCC and Clang, systematic
interior exception regresses in Clang, and the added selector perturbs Clang
unordered k=1024 recheck shapes. No guard variant is claimed accepted.

## Inputs verified at outset (read-only)

- `Q/d284`, `Q/d285` (incl. `full_check`), `Q/y22-recheck`, `Q/y21-recheck`,
  `Q/p9`: all `manifest.sha256` OK.
- `cycle/pinned/y21/manifest.sha256` OK; `cycle/pinned/y22/manifest.sha256` OK
  and sha256 `1ca0b710d72707651d4927bdb665188cf4dd3206fec4609f0625580be904ae53`.
- Pinned Y22 candidate `runtime/src/dspine2.cpp` sha256
  `062ad94755aaa1cb57e19be14059e6337021f5d6656c667272b978ea0b6b5569`
  (matches `Q/d284/cand_m4.cpp`). Pinned Y21 candidate sha256
  `eb9aa841fccd49cfe7fef58ad2d3085ec77ed64d0f7531336927298a1e93cb21`.
- Pinned Y22 base sha256 `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`.
- Pins were re-checked after work; no pinned/tracked/global edits were made.
  All work stayed in `work/d300` of this isolated checkout, core 3, lock 3.

## Candidate under test (rejected)

`cand_dspine2.cpp` = pinned Y22 candidate `dspine2.cpp` plus D285
`dspine2_merge_topk_ordered16_fast` inserted by symbol before
`dspine2_merge_topk_unordered_fast`, and an ordered dispatch branch in
`dspine2_merge_topk`. Cheap reject guard: before entering the ordered16 helper,
check row 0's ends via `dspine2_merge_row_ends_exceptional`, then scan the
remaining row 0 entries for sentinel/high-ID/nonfinite/subnormal and reject to
generic on first hit. Purpose: avoid the helper's 48-entry key pack plus 384 B
wipe on row0/systematic fallback. Unordered path logic and tests unchanged.
Delta: one file, +97 lines, `candidate.patch` sha256
`6e0756e7311e3a82d953508eaad6cb8316758744969e7611f956a21fc29115bd`.
The helper itself is `[[gnu::noinline]]` with 384 B fixed stack scratch and
`WipeGuard` `explicit_bzero` on every exit; stack frame is 560 B GCC / 968 B
Clang per `full_check` build logs (`-fstack-usage`). `dspine2_merge_topk` frame
stays 24,960 B GCC (`dynamic,bounded`).

## Correctness and protection status (all PASS)

Flags: `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`, `ulimit -c 0 -f 16384`, `TMPDIR=work/d300`, every compile
and run under `flock -x .../limits/3 taskset -c 3`.

- `diff_test.cpp` (GCC/Clang): **PASS cases=2504 live_rows=29840 dead_rows=18920**.
  Exact equality vs Y22 for both ordered and unordered (including unordered
  sequence), exact vs v8 live words, MXCSR flags equal Y22 and live-only v8,
  sorted ordered fast rows, untouched dead rows, shapes 1..8 slots `rows=bs*7`,
  rows 1/7/8/15, depths 0/1..8/9/1000/`UINT32_MAX`, widths 16/1024 and boundary
  shapes `21/22/40/64/65/66/1024/1025`, patterns finite, ties/±0, sentinel/high
  ID, NaN/Inf/subnormal, forced middle/last row fallback, first-row fallback.
- `cleanup_test.cpp` with `--wrap=explicit_bzero,--wrap=_Znwm` (GCC/Clang): PASS
  both:
  - fast ordered16 normal: exactly 1 wipe x 384 B, zeroed, exact output;
  - depth 0: untouched, no guard/scratch/wipe;
  - systematic sentinel: guard rejects, no 384 wipe, generic exact;
  - row0 exception bad_alloc in `fb.reserve`: helper skipped, TLS live words
    zeroed, output untouched, retry exact;
  - later-row exception bad_alloc: helper 384 wipe + TLS wipe all zero,
    rows0..1 written, row2.. untouched, retry exact;
  - partial fast + fallback + depth padding 1/3/8/9: all wipe bytes zero, exact;
  - width1024 ordered/unordered generic/selectors: zero wipe bytes, exact.
- `guard.cpp` Clang `-O1 -fsanitize=address,undefined
  -fno-sanitize-recover=all`: **PASS ASan-poisoned inactive input/output
  calls=2880 k=16,64,66,1024 depth=0..8 row/entry positions=0,1,7,8**.
- Full Y22 `y22-recheck` check harness adapted to symbol-extracted candidate
  (`full_check/build.sh`), GCC and Clang release:
  - `tests`: PASS four complete DSpine2 CPU test functions;
  - `diff`: PASS packets=492 live_rows=69012 untouched_rows=44970
    MXCSR_live_checks=5412 (dead-only log lines recorded);
  - `protocol`: PASS production gather-to-pack pairs=137 depths=1..8
    pos=0,1,7,8 rank=1 + three pre-gather rejection checks;
  - `staging`: PASS transitions=21 ordered(default) and pre-synced pass1 +
    three device-boundary errors;
  - `scrub`: PASS verified bzero bytes on fast completion, exceptional resume,
    generic shrink, high-ID, bad_alloc unwind and reuse;
  - `negative` oracle mutation: exits 1 with `CHECK failed:
    got.same(ref,r*out,out)` on both compilers.
  - Compile RSS peak: GCC check 576,788 KiB (<650 MiB), Clang check logged
    (build_clang.log); binaries/logs retained as logs.

## Equal paired focused gate (candidate vs Y22, 48 paired blocks, warmup 16 disclosed)

`bench_focus.cpp`: arms `y22` and `cand` interleaved, output checked against
Y22 every sample, `direct_us` times the full merge call including guard scan,
stack/TLS wipes and all cleanup; `full_us` additionally copies input and memcmps
full output every rep. Shapes:
- `ordered16`: `bs=1..8`, `rows=bs*7`, `k=kout=16`, `ordered=true`, `depth=8`,
  patterns 0 finite, 1 ties/±0, 2 systematic sentinel/NaN/Inf, 3 systematic
  subnormal, 4 late fallback per block, 5 single first-row interior high-ID,
  6 single middle-row subnormal, 7 single last-row subnormal, 8 systematic
  interior high-ID at rank0 i=8 every row, 9 systematic last-entry subnormal at
  rank2 i=15 every row, 10 single row0 last-entry high-ID.
- `recheck`: the 12 `y22-recheck/measure.cpp` shapes:
  `{1,16,8,0},{8,16,8,0},{1,1024,1,0},{1,1024,8,0},{8,1024,2,0},{8,1024,7,0},
  {8,1024,8,0},{16,1024,8,0},{8,1024,8,1..4}` (k=1024 unordered).
Gate: `perf_gate.py --metric us:lower --match-keys mode,bs,k,depth,pat,threads
--min-runs 10`. Full CSVs retained.

### Direct_us gate result (FAIL)

| compiler | mode | groups | PASS | FAIL | INCONCLUSIVE | worst median ratio |
|---|---|---:|---:|---:|---:|---:|
| GCC | ordered16 | 88 | 80 | 5 | 3 | 1.0180 (bs1 pat5) |
| Clang | ordered16 | 88 | 83 | 2 | 3 | 1.0194 (bs1 pat8) |
| GCC | recheck | 12 | 12 | 0 | 0 | 1.0033 |
| Clang | recheck | 12 | 9 | 3 | 0 | 1.0372 (bs8 k1024 d8 pat1) |

Key ordered16 medians (Y22 -> candidate us, ratio; lower better):
- GCC pat0 bs1 `0.9529 -> 0.5841 (0.6130)`, bs8 `7.6419 -> 4.5250 (0.5921)`;
  pat1 bs1 `0.9018 -> 0.5396 (0.5983)`, bs8 `7.4679 -> 4.4616 (0.5974)`.
  Clang pat0 bs1 `0.8788 -> 0.6461 (0.7353)`, bs8 `7.0655 -> 4.9104 (0.6950)`;
  pat1 bs1 `0.8223 -> 0.5995 (0.7290)`, bs8 `6.8893 -> 4.7739 (0.6929)`.
- Guarded systematic sentinel/subnormal pat2/pat3 pass on both compilers at
  bs1/bs8, e.g. GCC bs1 pat2 `0.8035 -> 0.7992`, pat3 `0.9430 -> 0.9450`;
  Clang bs1 pat2 `0.7676 -> 0.7580`, pat3 `0.8602 -> 0.8439`.
- Late fallback pat4 wins: GCC bs1 `0.9229 -> 0.5758`, Clang `0.8785 -> 0.6282`.
- **Regressions:** GCC pat5 (single row0 interior high-ID) bs1
  `0.9644 -> 0.9818 (+1.80%)` and bs4 `3.6961 -> 3.7370 (+1.11%)`; GCC pat9
  bs4 `3.6253 -> 3.6639 (+1.06%)`; GCC pat10 (row0 last-entry high-ID) bs4
  `3.8643 -> 3.9247 (+1.56%)`, bs5 `4.7675 -> 4.8443 (+1.61%)`; GCC
  inconclusive pat2 bs5, pat9 bs5, pat5 bs7. Clang pat8 (systematic interior
  high-ID every row) bs1 `1.1663 -> 1.1889 (+1.94%)`, bs7
  `7.7190 -> 7.7984 (+1.03%)`, bs2/3/4 inconclusive; Clang pat5/pat10 pass.
- Recheck Clang fails on unchanged unordered k=1024 code: bs8 d7 pat0
  `292.63 -> 295.86 (+1.10%)`, bs8 d8 pat1 `560.91 -> 581.75 (+3.72%)`,
  bs8 d8 pat4 `458.15 -> 465.03 (+1.50%)`, consistent with code-layout/codegen
  perturbation from adding the ordered helper/dispatch. GCC recheck all pass
  (worst 1.0033).

`full_us` is recorded in the CSVs for every shape and includes input copy,
output check, guard scan and cleanup; not separately gated because `direct_us`
already fails the gate on both compilers.

## Why reject / falsifier triggered

The dispatch allowed cheap dispatch or reject. The chosen guard eliminated the
known D285 systematic sentinel/subnormal regression (pat2/pat3 both compilers
now pass vs Y22) and retained the 0.59-0.74 common ratio, but:
1. Any row0 exception still pays the guard scan before generic; this is a
   measurable regression on single first-row interior/end exceptions (GCC pat5
   +1.80%, pat10 +1.56 to 1.61%) and systematic interior exceptions in Clang
   (pat8 +1.94%), so "no exceptional regression" is not met.
2. Adding the selector changed Clang unordered k=1024 recheck timings by up to
   +3.72% despite unchanged unordered logic, which is a hidden blast-radius
   risk on the stronger Y22 path.
Therefore the falsifier (any real candidate vs Y22 gate regression on either
compiler) triggered. Minimal delta vs Y22 is empty; `candidate.patch` is kept
only as a tested negative artifact.

## Costs / uncertainty / gaps

- L3 host CPU synthetic only (`AMD Ryzen 7 9800X3D`, GCC 16.2.1, Clang 23.1.8,
  core 3 lock 3, 650 MiB cap); no GPU, RDMA, native weights, full model or
  compute-node claim.
- 48 interleaved paired blocks with disclosed warmup and per-shape bootstrap
  gate; noise remains (baseline CV up to 6.19% on one recheck shape) but the
  failing CI bounds were significant after 48 pairs.
- Only one guard design was tested (row-ends precheck plus row0 early-exit
  scan). Not tried: vectorized/branchless row0 reject, moving the ordered
  helper after `dspine2_merge_topk_unordered_fast` or isolating dispatch to
  preserve Clang layout, or rejecting D285 earlier. Those are the next
  falsifiable attempts if the coordinator reopens ordered16; no speedup is
  claimed from them.
- `full_us` gate was not run separately; only `direct_us` gate logs are
  recorded.

## Repro commands (from repo root, core 3 lock 3)

```bash
D=work/d300
P=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y22
run() { flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3 "$@"; }
ulimit -c 0 -f 16384
export TMPDIR="$PWD/$D" PYTHONDONTWRITEBYTECODE=1
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$D")
# diff / cleanup / ASan
run g++ "${flags[@]}" "$D/diff_test.cpp" -o "$D/diff_gcc" && run "$D/diff_gcc"
run clang++ "${flags[@]}" "$D/diff_test.cpp" -o "$D/diff_clang" && run "$D/diff_clang"
run g++ "${flags[@]}" "$D/cleanup_test.cpp" -Wl,--wrap=explicit_bzero,--wrap=_Znwm -o "$D/cleanup_gcc" && run "$D/cleanup_gcc"
run clang++ "${flags[@]}" "$D/cleanup_test.cpp" -Wl,--wrap=explicit_bzero,--wrap=_Znwm -o "$D/cleanup_clang" && run "$D/cleanup_clang"
run clang++ -std=c++20 -O1 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I"$P/candidate/runtime/src" -I"$P/candidate/runtime/include" -I"$P/candidate/include" -I"$P/candidate/transport/include" -I"$D" "$D/guard.cpp" -o "$D/guard_clang" && run "$D/guard_clang"
# full_check (GCC/Clang): cd "$D/full_check"; run bash build.sh O3 g++; ./run tests|diff|protocol|staging|scrub; ./run negative (expect rc=1)
# gate
run g++ "${flags[@]}" "$D/bench_focus.cpp" -o "$D/bench_gcc"
run clang++ "${flags[@]}" "$D/bench_focus.cpp" -o "$D/bench_clang"
run "$D/bench_gcc" ordered16 48 > "$D/bench_order_gcc.csv"
run "$D/bench_clang" ordered16 48 > "$D/bench_order_clang.csv"
run "$D/bench_gcc" recheck 48 > "$D/bench_recheck_gcc.csv"
run "$D/bench_clang" recheck 48 > "$D/bench_recheck_clang.csv"
for cc in gcc clang; do for m in order recheck; do
  run python3 -B "$D/gate_focus.py" "$D/bench_${m}_${cc}.csv" direct_us y22 cand > "$D/gate_${m}_${cc}_direct.log" || true
done; done
```

## Named next test for coordinator

Do not integrate `candidate.patch`; keep pinned Y22 as the width16/1024
baseline. If ordered16 is revisited, first test a layout-preserving dispatch
(helper placed after the unordered fast function, independent `if (ordered ...)`
branch before unchanged Y22 unordered branch) and a cheaper O(1) reject that
does not scan row0 on every generic fallback; require 48-pair gate pass on both
compilers for all 100 shape/pattern groups above, especially Clang k=1024
pat1/pat4/d7 and ordered pat5/pat8/pat10, before integration build.
