# d158 REPORT — pin y16 review (merge_topk unordered fast path + generic hist width)

## Disposition
**PASS for pin `manifest f5fa3508e4e0adf921e03919ccaebe478432db94393268a4490575993b49c1db`, patch `0a006bcc34e71ec1e141ff96fcd4ce4c1dff4c830ac2e42324cc8a146fcb6282`.**
Exact closure/replay, bit-identical candidate==base on all 1058 differential cases ×5 seeds, independent oracle 0 diffs (high-ID rows use untouched generic fallback), 8/8 mutation controls caught, ASan+UBSan clean, no blocker. Two non-blocking notes: scratch over-allocation `7*cap` vs used `5*cap`; repo tests cover fast path but miss same-id ±0 boundary tie and mixed exceptional-row fallback. No deployment approval implied.

## Evidence level
L1 key/threshold proof + **L3 host CPU** differential/memory/timing. No HIP build, no real runtime binary, no device/hardware claim.

## Pin closure / replay (`replay.log`)
- `manifest.sha256`: given f5fa3508… verified; `sha256sum -c` quiet OK; 253 entries = 126 `base/` + 126 `candidate/` + `candidate.patch` hash 0a006bcc….
- Only diff: `runtime/src/dspine2.cpp` (2082 → 2223 lines), +156/-15 (fast fn + wrapper + `hist` `uint32_t`→`size_t`).
- Forward: base + patch → byte-exact candidate tree, dspine2 sha `b4258035…`; reverse: candidate − patch → byte-exact base, `64846281…`. Clean.

## Code review (actual caller contract)
- **Callers**: only hot unordered caller is `dspine2` stage pass-1 at `dspine2.cpp:1931-1932` (`rows=batch.rows()`=8·bs ≤128, `k_per_rank=k_out=1024`, `ordered=false, already_synced=true`). Core Top-16 (`:236`) and `dspine2_allgather_topk` default use `ordered=true` (std::sort k=16≤64 unchanged). Tests k=1024 ordered/unordered hit fast path; k=16 stays generic.
- **Transport**: fast path consumes the same `[rank][rows][k]` gathered IDs/vals; output layout `(r*k_out+i)` unchanged; output **sequence is byte-identical to generic unordered** (buckets<cut in input rank order → cut-prefix<thresh → ==thresh input order; all-cut case = input order), so rank agreement, greedy scan, `dspine2_pass1_prefix_lengths` (score order irrelevant after build_distribution), and sampled shrink order see identical arrays.
- **Key**: `desc` formula is exact inverse of generic `pack_key` for +0/-0/normals/subnormals; bit0=nz only; `desc<<32 | id<<1 | nz` requires id<2^31; id≥2^31, UINT32_MAX, NaN/±Inf all OR into `exceptional` → returns row index `r` → generic reruns full row (also row loop resumes fast at `r+1` via `merge_run`, no skipped/double rows). No FP arithmetic in fast path → no FE flag change; bits via memcpy preserve denormals/signed zero.
- **Buckets/narrow**: top-11 desc bucket `K>>53`; cumulative `cut_b` correct; split preserves input order. `need_bnd==m` memcpy matches generic append-all. `need_bnd<m`: 11/11/11/11/9-bit narrowing covers all 53 low bits (`42,31,20,9,0`); `kept==n` early exit still valid (nth_element over full 64-bit keys); in-place compaction forward `w≤i`; invariant `rank_need<n`; `n>1` guard; `thresh=K[rank_need]&~1` exactly matches generic masked ±0 tie class; equal-prefix count ≥need_bnd proven → full `keep` slots written (no stale scratch), writes bounded `w<keep`.
- **Bounds**: prechecks `kpr≤1024, kout≤1024, kout<3*kpr`; `n_valid≤3072` fits `uint32_t hist`; `acc` size_t; bucket index ≤2047; narrow buckets ≤2048; scratch regions disjoint (K 0..3c, KEEP 3c..4c, BND 4c..5c, allocated 7c). Generic `hist[size_t]` fixes >2^32 key-count truncation; mixed size_t adds safe.
- **Errors/security**: no source/network/alloc-size change; bad rows fall back; OOB read/write none (ASan). TLS scratch 56 KiB/thread persistent (vs generic ~64 KiB vector reserves only on fallback); no locks; no inputs trusted for pointer/layout beyond existing ABI. `keep=n_valid/kout=0/rows=0` handled.
- **Dead code**: `scratch(7*cap)` wastes 2·cap=16 KiB; `keep` alias minor. Defensive `cut_b>=2048/m==0/need_bnd==0` returns generic (fine).
- **Regression tests**: existing k=1024 ordered/unordered + ±0 tests pass path; **gap**: no same-id ±0 threshold tie (would miss unmasked thresh) and no NaN/high-ID row inside multi-row fast merge. Suggested targeted test, not blocking (proved by harness/mutants).

## Independent CPU differential + oracle (`harness.cpp`, `gen.py` → `funcs.inc`)
- `gen.py` extracts verbatim base/cand functions + 8 mutated candidates; `harness.cpp` builds independent oracle.
- **1058 cases/seed**; seeds `123456789`,1,2,3,4 → **all `diff_base=0 diff_oracle=0`**. Covers: signed-zero duplicate-id boundary ties, unique/dup keys, ±0/subnormal/FLT_MAX pools, tight exponent, single-rank concentration, all-dup, exceptional rows (NaN, ±Inf, UINT32_MAX, 0x80000000, 0x80000001) at first/mid/last among normal rows, kpr 65/66/96/100/128/193/255/256/257/400/513/700/1023/1024, kout 65..2·nvalid, kpr/kout>cap fallback, rows 0/1/2/3/4/7/16/128, ordered+unordered. Unordered exact sequence; ordered exact multiset+masked nondecreasing (+exact std::sort path), high-ID rows exact cand==base.
- **Mutation controls (8/8 caught)**: `thresh_nomask` (keep nz in thresh → drops/reorders ±0 tie), `keep_off1` (skip KEEP[0]), `no_highid` (forget id≥2^31 fallback), `narrow_shift` (42→41), `compact_le` (`≤d` compaction), `narrow_rank` (no `-=below`), `boundary_rev` (reverse equal-prefix order), `nth_off` (`need_bnd` vs `need_bnd-1`). (Note: naive `>=keep`→`>keep` mutant is semantically equivalent via need_bnd==0→generic fallback; replaced.)
- Sanitizer: clang++ `-O1 -fsanitize=address,undefined -fno-sanitize-recover=all` → 0 errors/leaks, RSS 399 MiB (<650), 3.6 s; native RSS 10.7 MiB.
- Host timing core4 `-O2` (k=1024 unordered): rows=8 0.072→0.126 ms cand/base; rows=64 0.578→1.551 ms; rows=128 1.174→3.204 ms (~1.75×/2.7×/2.7×; solo rows=8 gain smaller but positive). First TLS alloc amortized; no fallback cost regression measured.

## Reproduce
```
cd work/d158
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
python3 gen.py /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y16 funcs.inc
ulimit -c 0 -f 16384
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 g++ -O2 -std=c++17 -Wall -Wextra -o harness harness.cpp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4 ./harness   # results.txt
# san: clang++ ... -fsanitize=address,undefined ...; ./harness_clang_san (clang_san_results.txt)
```
Artifacts: `PLAN.md`, `gen.py`, `harness.cpp`, `funcs.inc`, `harness`, `results.txt`, `clang_san_results.txt`, `clang_san_run.log`, `seeds.txt`, `replay.log`, `replay/{base,candidate}_dspine2.cpp`, `SHA256SUMS`.

## Limits
Extracted verbatim units not whole HIP binary; CPU libstdc++/clang; timing one core/noisy (relative ~2.7× stable across 2 runs); oracle models ordered radix masked-key tie order (nz bit0 unsorted by pre-existing radix—unchanged, visible only duplicate-id ±0 in ordered path, unreachable for disjoint vocab shards). No other reports/inputs read; no checkout edits.
