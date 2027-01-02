# D285 REPORT · ordered width16 fixed-width merge specialization

**Disposition: ACCEPT the isolated ordered-only candidate for integration
review.** One-slot and 1..8-slot ordered width16 K8 spine merges are faster than
both Y21 and v8 on GCC and Clang, with exact live words, score bits, MXCSR flags,
protocol/consumer behavior, cleanup and allocation-error behavior preserved.
The fallback cost on adversarial all-invalid/all-subnormal patterns is measured
and reported below; D284 owns fast fallback.

[Local workflow details omitted.]
edited. No commit or deployment. Work stayed in `work/d285`, core 11 lock 11.

## Inputs verified at outset

All four manifests checked with `sha256sum -c --quiet` before reading:

- `Q/y21-recheck/manifest.sha256` OK
- `Q/p8/manifest.sha256` OK
- `Q/d230/manifest.sha256` OK
- `cycle/pinned/y21/manifest.sha256` OK, hash
  `a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17`

Pinned Y21 source hashes:

- candidate `runtime/src/dspine2.cpp`:
  `eb9aa841fccd49cfe7fef58ad2d3085ec77ed64d0f7531336927298a1e93cb21`
- base/v8 `runtime/src/dspine2.cpp`:
  `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`

## Change

Only `runtime/src/dspine2.cpp`, 76 added lines plus one dispatch hunk. No header,
API, flag, config or test-file change. Unordered merge function is untouched.

`dspine2_merge_topk_ordered16_fast` handles `ordered && k_per_rank == 16 &&
k_out == 16` (all ordered width16 spine merges) with:

- fixed stack `uint64_t keys[48]` = 384 B; no TLS vector allocation, no
  `push_back`, no histogram, no TLS guard;
- branchless packed-key construction and branchless exceptional-value/ID check
  (sentinel/high ID, NaN/Inf, subnormal emit one fallback branch per row);
- exact `std::nth_element` + `std::sort` over the 384 B stack keys, same packed
  key order as Y21 (`score desc`, `id asc`, `+0` before `-0`);
- `explicit_bzero(keys, 384)` on every non-empty fast call including early
  fallback/unwind; rows==0 returns before scratch use; depth 0 returns untouched;
- `[[gnu::noinline]]` keeps Clang's generic fallback code layout separated;
  chosen after paired measurement (inlined Clang was slower on both hot and
  partial-fallback patterns);
- any exceptional entry returns the first live row to the exact Y21 generic path
  (which handles that row and remaining live rows with the unchanged cleanup).

Max depth keeps the Y21 block geometry (blocks of 8, `min(depth, 8)`, partial
tail/padding and dead-row skips preserved). No new flag.

## Artifacts and hashes (relative to `work/d285`)

| artifact | sha256 |
|---|---|
| `cand_dspine2.cpp` | `dd3b2ac170af7dd1320cd0bcafc79a2040b1ea781d9268652817dde5a39a0a56` |
| `candidate.patch` | `07f00e2ba701637d442629803f47928b61d7c90019c1313d6d5480e945817f53` |
| `cand.inc` | `8419f787847516be2e2907f5d3fdbb92acf0d3e51a7ede608049ff5d48e55f40` |
| `bench.cpp` | `0674634cb1f62173f16a89cb76256dfbe56dfea070c7c364505fe5065c9b0966` |
| `bench_gcc.csv` | `77be02d2810f63b957b7b90cfbe6490ef02cbb19d155f05aedd9a2fb0df7cb59` |
| `bench_clang.csv` | `1301f7b08983c4f454e4ffe179c04847e93415b4031a201d7ffcfeb83daf6d44` |
| `gate_pairs.py` | `2da68e4d9244775a071bd141b4f9cb464d1bbbf288b9156d125b6c2c26ac8f6b` |
| `diff_test.cpp` | `3cabe0353cb02171a076b0b0a36c550558be958345193223aafedc28bd8b3980` |
| `cleanup_test.cpp` | `2de2b6fcda1476f4d8643041a58100e23f95d3f7f24c15101bc92414b8cf79f0` |
| `guard_check.cpp` | `7009175c27de9e3576ab7139bd9afee503d8266dd10f8925e32b8ffb828d03b8` |
| `full_check/build_check.sh` | `fea7ddd053b58b1d20513f10c5dc8525c9afa1894f1165d65b696af6e780f863` |
| `components_gcc.csv` | `9a657345abd92cc26d488ad9e64e23262b5ab8abcaefe9155baf26b418aaf39b` |
| `components_clang.csv` | `23997f6e17df664521d423fbfb3bdfdc9ff1a04f00c5ed3128e3916ce2f1bca1` |
| `stack_gcc.su` | `28d2ff9f67b8467daa0af4becd1083bb79a4482565fb96e219b2596cf1b1da1d` |
| `stack_clang.su` | `a2984d53cc2c5425385c17df7598bc9c0f54a02518d729f42d3042cb3ee6ab00` |
| `negative_sort.patch` | `bbd3bc767914988f14c051b9417e774b35752ce89d4a1d4d7d8fc53780152921` |
| `negative_wipe.patch` | `42b084d72f144190251e7f3b3b18ff868ab4ec26499494a68dcb8b259fecd7f8` |

`candidate.patch` dry-applied with `patch -p1` to a scratch copy of pinned Y21
`dspine2.cpp`; result `cmp`-equal to `cand_dspine2.cpp`. `cand.inc` is the exact
extracted merge region (lines 627-1104) used by all harnesses.

## Exactness and edge controls (all PASS)

Commands used C++20 `-O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`, `ulimit -c 0 -f 16384`, `TMPDIR=work/d285`, compile/run
serialized with `flock -x .../limits/11 taskset -c 11`.

- `diff_test.cpp` (GCC and Clang, identical PASS): **2504 cases, 29840 live
  rows, 18920 dead rows**. Compares candidate against v8 and Y21 across slots
  1..8 (`rows=bs*7`), explicit rows 1/7/8/15, ordered and unordered flags, depth
  0..8/9/1000/UINT_MAX, partial-block padding, ties, duplicates, signed zero,
  sentinel/invalid/high/out-of-range IDs, NaN/Inf/subnormal and mid-call
  fallback; checks exact ID and raw float bits, sentinel tails, sorted key order
  on all-valid width16 rows, untouched poison on dead rows, and live-row MXCSR
  flags equal v8. Unordered output is bit-identical to Y21 and multiset-equal to
  v8 for every case.
- `cleanup_test.cpp` with `--wrap=explicit_bzero,--wrap=_Znwm` (GCC and Clang):
  fast normal call performs exactly 1 wipe x 384 B and all bytes are zero;
  depth 0 untouched with no scratch wipe; fresh fallback `bad_alloc` unwinds
  after stack wipe; high-ID fallback `bad_alloc` after 47 keys wipes stack and
  TLS live words; partial fast + fallback + depth padding exact; generic
  ordered/unordered k=1024 cleanup, bad_alloc unwind and retry exact.
- `guard_check.cpp` built with Clang `-O1 -fsanitize=address,undefined
  -fno-sanitize-recover=all`: **2880 ASan-poisoned inactive calls PASS** for
  k=16/64/66/1024, depth 0..8, row/entry positions 0,1,7,8. GCC ASan could not
  link (`libasan.so.8.0.0` missing); recorded gap.
- Full `y21-recheck`-style harness adapted to candidate (`full_check/`), GCC and
  Clang logs `final_gcc.log` / `final_clang.log`:
  - `tests`: PASS four complete DSpine2 CPU functions incl. y16/y20 regressions
  - `diff`: `packets=492 live_rows=69012 untouched_rows=44970
    MXCSR_live_checks=5412` PASS
  - `protocol`: `gather-to-pack pairs=137 depths=1..8 pos=0,1,7,8` + three
    pre-gather rejection checks PASS
  - `staging`: `21 transitions ordered(default) and pre-synced pass1`, three
    device-boundary errors PASS
  - `scrub`: bzero bytes on fast completion, exceptional resume, generic shrink,
    high-ID, bad_alloc unwind and reuse PASS
  - built-in `negative` oracle mutation exits 1 with expected CHECK failure.
  Compile RSS peak: GCC check `576,524 KiB` (<650 MiB limit), Clang check
  `298,524 KiB`; test binaries RSS <=21 MiB.
- Source-level negative mutations:
  - `negative_sort.patch` reverses the 16-key sort ->
    `diff_test` fails at `same_words(candout, y21out, r)` (rc 1).
  - `negative_wipe.patch` removes the stack `explicit_bzero` ->
    `cleanup_test` fails `wipe_calls == 1 && wipe_bytes == 384 ...` (rc 1).
  Outputs in `negative_sort.out`, `negative_wipe.out`.

## Stack, erase and branch cost

- **Stack** (`-fstack-usage`, `stack_gcc.su` / `stack_clang.su`): new
  `ordered16_fast` frame is **560 B GCC / 968 B Clang**, static bounded, fixed
  384 B key array. Existing generic `dspine2_merge_topk` frame is unchanged from
  Y21: 24,960 B GCC (`dynamic,bounded`, same as Y21) / 24,952 B Clang; no
  unbounded recursion added. Worst stack path on the fast branch is therefore
  25,520 B (GCC) / 25,920 B (Clang), bounded and dominated by the pre-existing
  generic frame.
- **Erase**: non-empty fast call executes exactly one `explicit_bzero(384)` on
  the stack key array (wrapper-verified count/bytes/zero-fill), included in all
  gate timings. Diagnostic arms (`components.cpp`, 48 paired blocks, 15k/bs
  reps, pattern0): `cand`/`nowipe`/`novalid` GCC bs1 = 572.50 / 574.05 / 517.96
  ns (erase delta -1.55 ns; validation+branch 54.54 ns = 9.5%), bs8 = 4594.46 /
  4616.54 / 4077.19 ns; Clang bs1 = 656.01 / 629.18 / 549.16 ns (erase delta
  26.83 ns = 4.1%; validation+branch 106.85 ns = 16.3%), bs8 = 5057.37 / 4918.50
  / 4223.76 ns. Diagnostic no-wipe/no-validation copies change codegen, so these
  deltas bound erase/validation+branch cost in context rather than isolating one
  instruction; measured gate timings include the real cleanup.
- **Branch**: fast hot path has one predictable exceptional branch per live row
  (always not-taken on valid finite rows) and no per-entry data-dependent branch;
  the 3-rank/16-entry loops are fixed. Fallback branch is taken once when a bad
  entry appears; its cost is visible in the unfavorable pattern table below.
  `[[gnu::noinline]]` prevents Clang from folding the helper into
  `dspine2_merge_topk`, keeping generic fallback layout isolated.

## Reproducible paired gate (L3 host)

`bench.cpp` runs 48 interleaved paired blocks per shape/pattern, cyclic arm
order `v8`/`y21`/`cand`, 16 disclosed pre-block warmup calls, `(1500/bs)+1`
repeated merge calls per sample, output verified against expected every sample;
`direct_us` times the merge call (including cleanup), `full_us` times input
copy + merge + full output memcmp check. Patterns: 0 finite normal, 1 ties/
duplicated/signed zero, 2 live sentinel/NaN/Inf every row, 3 live subnormals
every row, 4 late fallback at last row of each 8-row block. `gate_pairs.py`
writes one JSONL pair per shape/pattern and invokes
[Local workflow details omitted.]
match keys bs,rows,pat,threads). No timed work excluded; preparation/checks are
explicitly included in `full_us`.

### Ordered fast-path results (candidate/Y21 median ratio, lower is better)

| compiler | pattern | bs1 ratio | bs8 ratio | bs1..8 range | verdict |
|---|---|---:|---:|---|---|
| GCC | pat0 finite | 0.5643 | 0.5935 | 0.554..0.593 | all PASS |
| GCC | pat1 ties/zero | 0.5612 | 0.5852 | 0.561..0.585 | all PASS |
| Clang | pat0 finite | 0.6819 | 0.6954 | 0.659..0.695 | all PASS |
| Clang | pat1 ties/zero | 0.6676 | 0.6692 | 0.656..0.679 | all PASS |
| GCC | full_us pat0 bs1 | 0.5759 | 0.5840 | — | gate PASS |
| Clang | full_us pat0 bs1 | 0.7001 | 0.6767 | — | gate PASS |

One-slot spine (`bs=1, rows=7, k=16, ordered`), pattern0, direct merge:
- GCC: v8 `0.9281 us` -> Y21 `0.9777 us` -> candidate **`0.5518 us`**
  (candidate/Y21 0.564; candidate/v8 0.595).
- Clang: v8 `0.8544 us` -> Y21 `0.9174 us` -> candidate **`0.6256 us`**
  (candidate/Y21 0.682; candidate/v8 0.732).
- Full matched work (`full_us`) one-slot: GCC Y21 `0.9996` -> candidate
  `0.5757`; Clang Y21 `0.9266` -> candidate `0.6486`.
- Eight-slot (`bs=8, rows=56`) direct pat0: GCC Y21 `7.8527` -> candidate
  `4.6604`; Clang Y21 `7.3583` -> candidate `5.1173`; full_us: GCC `7.8303 ->
  4.5728`, Clang `7.6048 -> 5.1462`.

Our independent run measured Y21's one-slot regression over v8 at
`0.9281 -> 0.9777 us` (GCC) and `0.8544 -> 0.9174 us` (Clang); same direction
and order as the dispatch's `0.9223 -> 0.9420` / `0.8375 -> 0.8867`, not a claim
of exact reproduction. Candidate removes that regression and improves past v8.

### Unfavorable/fallback patterns (explicit cost, not hidden)

Candidate/Y21 direct ratio range over bs1..8:
- pat2 (live sentinel/NaN/Inf every row): GCC `0.964..1.018` (bs1 gate FAIL
  +1.75%); Clang `1.008..1.045` (bs1 FAIL +4.53%, 10 shape/pat gate fails, 2
  inconclusive). Against v8 pat2 is up to +4.2% GCC / +14.1% Clang because Y21
  generic fallback already carries cleanup cost and candidate pays one scan/wipe
  before handing off.
- pat3 (live subnormal every row): GCC `0.970..0.994`; Clang `0.994..1.037`
  (bs1 FAIL +3.67%).
- pat4 (late fallback on last row of each block): GCC `0.583..0.943`; Clang
  `0.680..0.989` vs Y21 (still a win vs Y21 at all slots; vs v8 Clang bs8 is
  +3.1% because Y21's generic fallback path is slower than v8).
- Full matched work shows the same fallback overhead (GCC bs1 pat2 1.45%
  inconclusive; Clang bs1 pat2/pat3 +5.85%/+5.19% gate fails), while hot
  pat0/pat1 full_us remains 0.57..0.70 of Y21.

Interpretation: fast-path regressions are eliminated; the only remaining
slowdown is the one-time validation scan/wipe before handing adversarial rows to
the unchanged generic ordered fallback. D284 owns fast fallback; this candidate
should not be used to claim fallback speedup.

## Integration and next named test

1. Coordinator applies `work/d285/candidate.patch` to pinned Y21 candidate
   `runtime/src/dspine2.cpp` (or copies `cand_dspine2.cpp`, hash above) and runs
   the project's full compiler/test integration on both GCC and Clang. No extra
   flag or test edit required.
2. Named next test (coordinator + D284): integrate with D284 fast fallback and
   run paired measurements on the actual `dspine2_spine_hop` width16 K8 path
   (bs=1..8) using production top-16 score distributions, verifying GPU/host
   protocol order and exact output, then verify fallback patterns no longer
   regress once D284 lands.

## Reproduction commands (from repo root, core 11)

```bash
D=work/d285
R=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y21/candidate
ulimit -c 0 -f 16384
export TMPDIR="$PWD/$D" PYTHONDONTWRITEBYTECODE=1
run() { flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 taskset -c 11 "$@"; }
# Differential and cleanup/alloc tests
run g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$D" "$D/diff_test.cpp" -o "$D/diff_gcc" && run "$D/diff_gcc"
run g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$D" "$D/cleanup_test.cpp" -Wl,--wrap=explicit_bzero,--wrap=_Znwm -o "$D/cleanup_gcc" && run "$D/cleanup_gcc"
# ASan/UBSan witness
run clang++ -std=c++20 -O1 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -I"$R/runtime/src" -I"$R/runtime/include" -I"$R/include" -I"$R/transport/include" -I"$D" "$D/guard_check.cpp" -o "$D/guard_check_clang" && run "$D/guard_check_clang"
# Full y21-recheck-style harness (tests/diff/protocol/staging/scrub/negative)
(cd "$D/full_check" && run bash build_check.sh O3 g++ && for x in tests diff protocol staging scrub; do run ./run "$x"; done && run ./run negative; rc=$?; test "$rc" = 1)
# Paired gate (rebuild bench for the compiler under test)
run g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$D" "$D/bench.cpp" -o "$D/bench_gcc" && run "$D/bench_gcc" 48 5 > "$D/bench_gcc.csv"
python3 -B "$D/gate_pairs.py" "$D/bench_gcc.csv" direct_us y21 cand
python3 -B "$D/gate_pairs.py" "$D/bench_gcc.csv" full_us y21 cand
```

## Gaps / uncertainty

- L3 host CPU only; no GPU, RDMA, native weights, full-model or compute-node
  claim. Synthetic spine shapes validate software behavior only.
- Full-check harness compiles extracted upstream source snippets (not a complete
  HaloMesh build); coordinator owns full integration build.
- GCC ASan/UBSan link unavailable in this environment (`libasan.so.8.0.0`
  missing); Clang ASan+UBSan passed.
- Benchmarks are single-core host timings on this machine; clock/frequency noise
  remains, mitigated by 48 interleaved paired blocks and per-shape bootstrap
  gate. Fallback regression magnitudes are compiler- and shape-dependent as
  reported.
