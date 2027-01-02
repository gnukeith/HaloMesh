# D252 · PLAN · Validate rolling prefill against the next actual cache read

[Local workflow details omitted.]
network, target/hardware access, HIP build, cargo, tracked/source edits, or deployment.
Inputs read-only and verified first: `cycle/pinned/c19` manifest
`e9826a8b6b086f2ebf6f71f2225dba9fe20740a755c9a25d40056f6934004d55`,
`cycle/pinned/c20` manifest `161a18901922f8700eec65bff94d05abdef614c6a0a65786665fe8e536f1d2fa`,
`Q/d218` (`roll191.patch`), `Q/d214`, `Q/d213`, `Q/d215`. All six `sha256sum -c --quiet
manifest.sha256` checks passed at outset. Q = `cycle/compare-v1`; parent aliases are read-only.

## Decision and falsifier

Does the actual C20 producer (`runtime/src/forward.cpp` unselected/rolling branch +
`runtime/src/runtime_ops.hip:k_attn_kv_build_batch` with `roll_first=(off==0)`, plus C19 split and
C20 single-decode producers) leave every value and failure flag that the next actual CPU
reader (`hip/pages.hpp:attention_index/visible/attention_row`; `hip/attention.hip`,
`hip/attention_prefill.hpp` scan order) consumes bit-exact, across the last two 4096-row
prefill tiles and the first 1, 2, and 8 decode steps, including p=127/128/191, 405504, 409599?

**Falsifier (must fail if false):** Any one of:
1. C20-roll191 ordered visible keys, raw BF16 words, consumer error status, page/map values,
   or continuation state differs from an independent scalar source-derived oracle, from
   base/original, or from C19 on any covered scenario.
2. C20-roll191 aliases two positions that are simultaneously visible, overwrites a needed
   slot, misses a bad-scale failure flag, or authorizes a read outside the ordered visible
   window/n.
3. Base/original and C19 split disagree on the same cache reads, or selected→unselected /
   split→ordinary transitions expose stale rows from the previous route.
4. Deliberate `Cap=190` rolling mutation is not rejected by the same detector on roll-active
   cases (it must alias/overwrite or lose failure flags).
5. Missing first page mutation produces stale bytes, an error, or a non-`-1` index; page
   writes from prefill/decode are not observed by the consumer.

## Source-grounded model

- Exact arithmetic mirrors from C20 `hip/formats.hpp`, `cache.hip`, `runtime_ops.hip`,
  `runtime_internal.hpp`, `hip/pages.hpp`, `hip/attention.hip`, `hip/attention_prefill.hpp`:
  BF16 round/NaN, E8M0/E4M3/FP4 decode, valid latent scale 1..126, `unpack_window_row`,
  `unpack_latent_row`, `zero_kv_row`, `gather_latent`, `LongKvBatch`, `long_attention_rows`,
  `roll_kv_slots`, split layout/plan/index, `attention_index/visible/attention_row`.
- Four arms on identical deterministic inputs:
  - **original** = base producer (no split, batch `roll=false`; selected/single paths as base);
  - **C19** = pinned c19 candidate (split where `split_kv_plan.use`, batch `roll=false`);
  - **roll191** = pinned c20 candidate (same split dispatch; unselected batch `roll=true`,
    `kRollKvRows=191`; `roll_first=(off==0)`);
  - **roll190** = same as roll191 with deliberate `Cap=190` mutation, expected to fail
    roll-active comparisons (not used to judge split-only routes).
- Actual-producer fidelity: row grid/block ownership, window `pos % Cap` slot mapping,
  `row.windows` wrap, pick slots `Cap + bi*max_picks + t`, `zero_kv_row` on padding/missing,
  grid bounds `((reuse?0:max_picks)+windows, rows)`, split bank/hi unordered row order and
  `split_kv_index` staged remap, single decode `attention_kv_build` and page pack arithmetic.
- Actual-consumer fidelity: scan rows/columns in order, `attention_index` bounds (`-2` invalid),
  `attention_row<Split>` base select, reads every ordered visible key's 512 raw `uint16_t`
  words (head-0 cache row; heads repeat identical accesses, not sampled). A read log rejects
  any slot not authorized by the oracle's visible key list, any out-of-`n` read, any word
  mismatch, and any nonfinite produced value when no failure flag was raised.
- Continuation state: per-layer 128-slot packed `window_ring` (`window_build_temp` /
  `window_ring_update`), `window_tmp`, page table logical→physical mapping, exact sparse page
  writes (`pack_pages` latent 288 B + key 68 B), ratio-2 pair carry/group completion
  (`gcount=(p+cnt)/2-p/2`), top-k availability, split route scratch and route flags.

## Scenario matrix (all must run; bounded memory/time)

- **Small boundaries:** p=0,1,127,128,129,191,192 and tails c=1,2,31,32,33,48,63,64,65,97,
  113,129,200, cr=0/1/2, sources 0..3; original/C19/roll191 (+roll190 where roll active).
- **Last two 4096-row prefill tiles:** p0=401408 and p0=405504, cnt=4096, carrying real
  continuation state from before the first tile; ratio-2 split-eligible route and ratio-1
  ordinary rolling route; compare every query row's all ordered visible keys and 512 BF16
  words against oracle and across arms. Explicit p=405504 (tile start) and p=409599 (last
  row of tile / window wrap at slot 95/`409599 % 191`).
- **First 1,2,8 decode steps:** sequential single-token steps at p=409600..409607 after
  each prefill arm, including window-ring continuation, ratio-2 pair carry (0 completed
  groups after step 1; 1 after step 2; 4 after step 8), page-3200 writes, consumer reads,
  and checkpoint state comparisons. Also batch decode step sizes cnt=1,2,8 at p0=409600
  (selected/stable and forced-unselected) to cover selected→unselected and vice versa.
- **Route transitions:** split(ratio-2) → ordinary(ratio-1) on adjacent tiles/calls, and
  selected→unselected→selected with reused scratch buffers poisoned before each route.
- **Page/map/fault controls:** page boundary rows (63/64, 127/128), logical page 8191/8192,
  map boundaries (`-1`, `-2`, `0`, `n-1`, `n`, `INT32_MIN/MAX`, `split-1/split`), injected
  window E8M0=255 / E4M3 NaN and latent scale 0/127/128/255 (expected error only when
  causally consumed; batch immediate vs split deferred), missing first page mutated
  `table[0]=UINT32_MAX` then restored with changed bytes, page aliasing/write checksum, raw
  BF16 signed-zero/all-word codec tests and 191-row wrap identity.
- **Negative controls (must be rejected):** roll190 alias/overwrite; bank/index buffer
  aliasing mutation; extra read beyond authorized window; post-producer overwritten value;
  ignored bad-scale error flag; stage-2 split/route stale buffer.

## Cost / exactness / limits

- L1 exact-arithmetic proofs + L3 host CPU integration simulation only. No GPU/HIP, no
  native weights, no AI/target arithmetic approximation. Kernel-call counts, unpack row
  counts, cache write bytes (KV BF16 rows, index int32s, packed page bytes) and reads are
  reported separately from measured host elapsed and RSS. No physical device time claim.
- One locked core `flock -x .../limits/1 taskset -c 1`; compile flags
  `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`;
  `ulimit -c 0 -f 16384`, RSS target <450 MiB, scratch under `work/d252` <64 MiB.
- Memory plan: split bank one arm at a time (~200 MiB for dense+hi), synthetic sparse pages
  (only active written pages materialized; older rows synthesized by physical page/row),
  decoded oracle cache bounded; no 409,600-token full history materialized.
- Failure preservation: if any required input or build fails, keep the command/output and
  fall back to a tiny boundary witness over the same source. Report exact gaps.

## Expected vs observed / integration / next test

- Expected: original == C19 == roll191 == independent oracle on all required cases;
  roll190 rejected on roll-active cases; all negative controls rejected; continuation state
  and page writes exact; no overwritten/missed-failure/extra reads for roll191.
- Observed: fill in `REPORT.md` with statuses, counts/traffic, host cost, hashes, mismatches,
  and any residual gap (no hardware/device timing, no native model weights, no full
  multi-sequence/distributed run).
- Integration: hand `d252.cpp`, `run.sh`, manifests, `results.txt`, `REPORT.md` to
  coordinator C; no source edits or approvals. Named next test for coordinator C:
  `next-c-roll191-device-parity`: apply C20 candidate to the pinned source, run existing
  `test_split_kv*` plus a device parity fixture derived from this matrix on synthetic
  packed pages (last tiles + first decode steps, missing first page, bad scales,
  selected↔unselected, split→ordinary) with native greedy/sampled parity and matched
  TTFT/prefill/decode/traffic/timing measurement.
