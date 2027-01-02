# REPORT.md - y11 (DSpine2 Pass-1 host merge row-skip)

Assignment: independent minimal CPU-only DSpine2 optimization, core 5, one job, 800 MiB.
Read `cycle/review policy`, `cycle/frontier.md`, `cycle/brief.md` first; they were
observed. Writable area `work/y11` only; read-only inputs limited to `reference-v8/kernels`.
[Local workflow details omitted.]
Nothing here is merged, approved or deployed. **No speed claim is made anywhere in this
report, and no approval is claimed.**

## 1. What changed (production diff)

Patch: `patch/y11-dspine2-pass1-merge-row-skip.patch` (-p1, applies cleanly to the
pristine reference-v8 tree; round-trip verified byte-for-byte).

| file | + | - | what |
|---|---|---|---|
| `runtime/src/dspine2.cpp` | 28 | 17 | gathered in-place strided merge, depth bound, dead staging removed |
| `runtime/src/runtime_internal.hpp` | 4 | 3 | declaration + defaulted `rank_stride`; 2 dead members removed |
| `runtime/src/engine.cpp` | 0 | 2 | 2 now-impossible scrub lines removed |
| `runtime/tests/test_runtime.cpp` | 149 | 0 | permanent regression test |

Mechanism, in order:

1. Pass-1 D2H into `dspine2_pkt_local_pin` - **unchanged**.
2. `allgather_equal_bytes` 3 x `per_rank_bytes` into `dspine2_pkt_all` - **unchanged**
   (wire layout, payload, sync, RDMA rounds all identical).
3. `dspine2_merge_topk_gathered(...)` reads the gathered packet **in place** with the
   native `per_rank_bytes` rank stride (rank r ids at `r*per_rank_bytes`, rank r vals at
   `r*per_rank_bytes + n*4`), and merges only rows whose depth `r % kDspine2Block` is
   below `max_depth`. No secondary buffer, no row expansion, no row compaction.
4. Merged output row indexing is unchanged: row `r` still lands at
   `out_ids[r*k_out + i]`, so every consumer's `(b*kDspine2Block + j)*k_cand` addressing
   is untouched.
5. `dspine2_merge_topk` gained one defaulted parameter `size_t rank_stride = 0`
   (`0` keeps the old `rows * k_per_rank` stride). All existing callers, including the
   four call sites in `test_runtime.cpp`, are unaffected.
6. The spine-hop call (`kDspine2TopM`, `ordered = true`) uses the same strided path with
   the default `max_depth = kDspine2Block`, which never skips. Its rows are `bs*7`, not a
   multiple of 8; that is safe because `r % 8 >= 8` is never true. Covered by the
   `snd_rows-bs*7` case.
7. `dspine2_rank_ids` / `dspine2_rank_vals` (3 x 1.5 MiB host staging) are deleted
   together with their two `scrub_host_staging` lines and their two `reserve` calls.
   `dspine2_pkt_all` is now the only host copy of gathered candidate bytes and is still
   scrubbed by `scrub_host_vec(e.dspine2_pkt_all, true)`.

Explicitly **not** touched: wire layout, D2H transfer, device work, validation,
synchronization, RNG, sampling semantics, rank preflight, `pack_key`/`unpack_key`,
the `ordered`/`!ordered` boundary tie-break rule, `kDspine2Pass1TopK`, and the
`already_synced` path.

Two fail-fast guards were added rather than any fallback:
`max_depth == 0 || max_depth > kDspine2Block -> HM_ENGINE_E_INVALID`, and
`pkt_all` 4-byte misalignment `-> HM_ENGINE_E_PROTOCOL`.

## 2. The non-observation contract

Rows are `(b*kDspine2Block + j) * k_cand`, so `j = r % 8` is the draft depth.
`max_count = max_b batch.slots[b].count` (dspine2.cpp:1745-1746).

Every Pass-1 consumer of `dspine2_merged_ids_pin` / `dspine2_merged_vals_pin`:

| # | consumer | site | rows read | bound |
|---|---|---|---|---|
| C1 | `dspine2_pass1_prefix_lengths` | dspine2.cpp:1808 -> 397-420 | `(b, j)`, `j < batch.slots[b].count` | `j < max_count` |
| C2 | slot-0 selection | dspine2.cpp:1850-1851 | `(b, 0)` | `0 < max_count` |
| C3 | tail candidate packing | dspine2.cpp:1938 | `(b, j)`, `1 <= j < eff_max_count` | `j < max_count` |

`eff_max_count = max_b target_k[b]` and `target_k[b] <= batch.slots[b].count` by
construction (initialised to it; the sampled path replaces it with `agreed_k[b]`, validated
`1 <= agreed_k[b] <= batch.slots[b].count`). `max_count >= 1` because
`Dspine2Batch::add` rejects `count == 0`. Therefore the maximum observed depth is
`max_count - 1`, and rows at depth `>= max_count` are never read.

**Invalid state.** Skipped rows are deliberately left *unwritten*: the merge performs no
store into them, so they hold whatever the pinned slab held before. That is an invalid,
undefined state by design, and the poisoning test below is the control that makes it safe.
Rejected alternative: writing `UINT32_MAX` / `-INFINITY` sentinels into skipped rows.
It would cost up to `(8 - max_count) * bs * 1024 * 8` bytes of extra stores (917 KiB at
bs=16, max_count=1), would enlarge the diff, and is not needed once non-observation is
tested. Flagged for the reviewer as an explicit trade, not a silent choice.

**Wiping.** `scrub_host_staging` still scrubs `dspine2_pkt_all`; the two deleted lines
referred to buffers that no longer exist. The pinned merged slab is still zeroed by
`explicit_bzero(e.dspine2_host_stage, e.dspine2_host_stage_bytes)`. The merge is proven
read-only on its source (`CHECK(pkt == pkt_before)` in both harnesses), so no new host
copy and no new wipe obligation is created.

**Rank agreement.** The merge is pure host work; no collective follows it that depends on
merged bytes. The only downstream agreement (`dspine2_agree_error_and_payload` on
`p1_st`/`target_k`) is derived exclusively from rows `j < max_count`, which are
bit-identical to the full path, so no rank can diverge because of the skip.

## 3. Operation count vs the full path

Exact counts, not estimates. A merged row performs exactly `3 * k` candidate visits
(`for rank < 3 { for i < k }`; the only early exit is `id >= 2^31`, unreachable for ids
below `kVocab`), plus the 2048-bucket histogram and `k_out` unpacked stores. Skipped rows
perform zero. Rows actually written were *measured* with a canary fill, not assumed.

`k = kDspine2Pass1TopK = 1024`, `rows = bs * 8`.

| case | bs | max_count | rows full | rows opt | visits full | visits opt | row ratio |
|---|---|---|---|---|---|---|---|
| solo-depth1 | 1 | 1 | 8 | 1 | 24576 | 3072 | 8.0000x |
| solo-depth8 | 1 | 8 | 8 | 8 | 24576 | 24576 | 1.0000x |
| bs2-mixed-1-4 | 2 | 4 | 16 | 8 | 49152 | 24576 | 2.0000x |
| bs3-mixed-1-2-8 | 3 | 8 | 24 | 24 | 73728 | 73728 | 1.0000x |
| bs4-mixed-2-2-5-1 | 4 | 5 | 32 | 20 | 98304 | 61440 | 1.6000x |
| bs8-mixed-max3 | 8 | 3 | 64 | 24 | 196608 | 73728 | 2.6667x |
| bs8-signedzero-m2 | 8 | 2 | 64 | 16 | 196608 | 49152 | 4.0000x |
| bs16-all-depth1 | 16 | 1 | 128 | 16 | 393216 | 49152 | 8.0000x |
| bs16-mixed-max2 | 16 | 2 | 128 | 32 | 393216 | 98304 | 4.0000x |
| bs16-mixed-max4 | 16 | 4 | 128 | 64 | 393216 | 196608 | 2.0000x |
| bs16-sentinel-m3 | 16 | 3 | 128 | 48 | 393216 | 147456 | 2.6667x |
| bs16-highid-m2 | 16 | 2 | 128 | 32 | 393216 | 98304 | 4.0000x |
| bs16-ordered-m4 | 16 | 4 | 128 | 64 | 393216 | 196608 | 2.0000x |
| **bs16-depth8** | 16 | 8 | 128 | 128 | 393216 | 393216 | **1.0000x** |
| bs16-mixed (max 8) | 16 | 8 | 128 | 128 | 393216 | 393216 | 1.0000x |

Aggregate over all 23 `k = 1024` cases: rows merged 1928 -> 1279 (1.5074x), candidate
visits 5,922,816 -> 3,929,088.

Deleted host staging memcpy, exact: `3 * n * (4 + 4)` bytes in the full path, zero in the
optimised path. At bs=16 that is 3,145,728 bytes per step removed; over the harness suite
45,470,976 bytes -> 0.

**Depth 8 is the negative control: the saving is exactly zero.** Any batch whose widest slot
speculates 8 deep gets no reduction at all, and the change is then pure overhead (one extra
guard). The gain exists only when the batch-wide maximum depth is small. This is an operation
count, not a time or throughput statement, and it says nothing about what fraction of a step
this host merge occupies - that fraction is unmeasured here.

## 4. Evidence

Commands (dev machine, CPU only, `taskset -c 5`, one job, `ulimit -f 16384`,
`ulimit -v 819200`):

```
work/y11/harness/build.sh
taskset -c 5 bash -c "ulimit -f 16384; ulimit -v 819200; ./build/y11_base"
taskset -c 5 bash -c "ulimit -f 16384; ulimit -v 819200; ./build/y11_shim"
```

Toolchain: `g++ (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)`, Linux 7.3.8-300.fc45.x86_64,
flags `-std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra`.

### 4a. Bounded CPU harness (`harness/y11_harness.cpp`)

Compiles the **real** `dspine2_merge_topk` + `dspine2_merge_topk_gathered` extracted from
the patched `src/dspine2.cpp` (cross-checked against an independent `awk` brace-balanced
extraction; 203 lines, sha256 prefix `c1a45d619b1333fe`), plus the **unmodified**
pre-patch `dspine2_merge_topk` extracted from read-only reference-v8 as the differential
reference (190 lines, sha256 prefix `3f79c76ce1650b68`). No reimplementation of the merge.
The only difference between the two merge bodies is 4 changed lines (signature + stride).

29 cases, all pass: 23 at `k = 1024` (solo depth 1 and 8; mixed bs 2/3/4/8/16; bs16 all
depth 1; bs16 max 2/3/4; bs16 depth 8; signed zeros; sentinels + NaN + +-inf; ids >= 2^31
fallback; `ordered = true`; `eff_max` shrunk below `max_count`), 5 at small `k`
(1, 2, 7, 64, 65 - covering the `n_valid <= 64` and `> 64` selection branches), and the
`bs*7` spine-hop shape. Each case asserts:

* every row with depth `< max_count` is **bit-identical** to the full path
  (`memcmp` on ids and on raw float bits, so `-0.0f` sign and boundary-tie losers are
  covered);
* every row with depth `>= max_count` is **untouched** (still the 0xDEADBEEF canary), and
  the untouched count equals `(8 - max_count) * bs`;
* the gathered packet is byte-identical afterwards (merge is read-only on its source);
* an **independent content oracle** (written from the contract: value desc, id asc, `+0.0f`
  before `-0.0f`) matches every used row - exact sequence when `ordered`, exact multiset
  when not. This validates the reference itself, not just self-consistency;
* consumer models for C1/C2/C3, re-derived from the cited sites, read no row at depth
  `>= max_count` (`max_depth_seen < max_count`) and produce an identical digest and read
  count from the full and the optimised buffers, with the skipped rows left poisoned.

### 4b. Permanent regression test (`runtime/tests/test_runtime.cpp`)

`test_dspine2_pass1_merge_row_skip()` (149 lines), registered in `main()`. It uses the
real linked `dspine2_merge_topk`, `dspine2_merge_topk_gathered`,
`dspine2_pass1_prefix_lengths` and `dspine2_select_token`, over 7 batch shapes, and
asserts bit parity, untouched skipped rows, real-consumer equality with skipped rows left
poisoned, and the `bs*7` shape.

**This test body was executed.** Because a HIP build is not authorised, `harness/y11_shim.cpp`
compiles the *verbatim* test function (extracted from the patched `test_runtime.cpp`,
146 lines, braces 38/38) against the *real* extracted production functions
(`dspine2_mix64`, `dspine2_merge_topk`, `dspine2_merge_topk_gathered`,
`dspine2_select_token`, `dspine2_pass1_prefix_lengths`, `exact_exp_into`, `Rng::next`,
`Rng::uniform01`, `build_distribution`, `sample_distribution`) with a minimal CPU
`Engine`/`SeqState`/`Dspine2Batch`. Result: `PERMANENT TEST BODY OK`, exit 0.
math.cpp's `ExpPool` thread pool is stubbed to abort if reached; it is unreachable because
every `build_distribution` call here passes `n <= 1024 < 4096`. That keeps the shim at one
job and turns the assumption into a runtime assertion.

**Not verified:** the full HIP-linked `test_runtime` binary was never built or run. The
permanent test is compiled and executed only in the CPU shim; `runtime/CMakeLists.txt`,
the HIP kernel archive and the transport library were out of scope and untouched.

### 4c. Mutation controls

Every mutant is the real patched code with one deliberate defect. The pristine reference is
never mutated, so each mutant must fail.

| mutant | defect | harness | permanent test body |
|---|---|---|---|
| `offbyone` | `>= max_depth` -> `> max_depth` | FAIL (14) | FAIL |
| `stride` | gathered call passes `rank_stride = 0` | FAIL (29) | not built |
| `skipall` | depth predicate always true | FAIL (14) | FAIL |
| `rankorder` | rank scan order reversed | FAIL (21) | not built |
| `rowindex` | `out_ids[r*k_out]` -> `out_ids[(r%3)*k_out]` | FAIL (28) | not built |

Baseline harness and baseline permanent-test body both pass. Note the `rankorder` mutant
initially passed: the reference and the patched path shared one merge function, so a defect
inside the merge was invisible to a pure differential test. Introducing the unmodified
reference-v8 merge as the differential reference is what made that control discriminating.
Order matters observably: sampled slot-0 selection indexes `probs` by position, and the
compact tail scatter packs the within-row index `c` into `(gid - head_off) | (c << 16) |
(b << 26)`.

## 5. Exactness and floating point

No arithmetic is added, removed or reordered. `pack_key` / `unpack_key`, the 2048-bucket
histogram, the `nth_element` boundary partition and the 5-pass radix sort are untouched, so
signed zero, exact ties and the `(val desc, id asc)` boundary rule are bit-preserved. Built
with the project's `-fno-fast-math -ffp-contract=off`. Nothing about weights, precision,
greedy or sampled semantics changes.

## 6. Assumptions and what would falsify them

* A1 `max_count >= 1` - falsified if a batch could carry `count == 0`;
  `Dspine2Batch::add` rejects it, and the new `max_depth == 0` guard fails fast.
* A2 `target_k[b] <= batch.slots[b].count` - falsified if the agreement path ever returned a
  larger value; the existing `agreed_k[b] > batch.slots[b].count` check returns
  `HM_ENGINE_E_PROTOCOL`.
* A3 No collective depends on merged bytes from skipped rows - falsified by any new Pass-1
  consumer reading depth `>= max_count`; the consumer read offsets are enumerated in
  section 2 and are the thing a reviewer should re-check against a later revision.
* A4 `dspine2_pkt_all` is 4-byte aligned and `per_rank_bytes` is a multiple of 8 -
  guarded at runtime, `HM_ENGINE_E_PROTOCOL` on violation, no fallback.

## 7. Limitations and open items

1. **No speed claim, no approval.** Only operation counts are reported. No hardware, HIP or
   cluster run was performed or authorised. Independent paired review under
   `review policy` remains mandatory and was not requested here.
2. **Strict aliasing.** `dspine2_merge_topk_gathered` reads `std::vector<uint8_t>` storage
   as `uint32_t`/`float` via `reinterpret_cast`. The pre-patch code only ever read that
   buffer through `memcpy`, so this is a genuinely new typed access. It matches patterns
   already pervasive in this codebase (`reinterpret_cast<const uint16_t *>(t.ptr)`,
   `reinterpret_cast<uint32_t *>(cur)` over the pinned byte slab), and the build does not
   pass `-fno-strict-aliasing`. The strictly conforming alternative is `memcpy`-based
   loads inside the merge (about 4 extra lines, bit-identical, compiler emits plain loads).
   Flagged rather than silently chosen; a reviewer should decide.
3. **Per-row call.** The gathered path calls `dspine2_merge_topk` once per merged row
   (`rows = 1`, explicit `rank_stride`) instead of once for the batch. The per-call fixed
   cost is the `thread_local` capacity checks and the `hist[2048]` stack array; the
   `thread_local` scratch is not reallocated after the first call. This is a deliberate
   trade for keeping the generic merge primitive unchanged and all existing callers intact.
4. **Sentinel writes rejected.** See section 2. If a reviewer prefers defence in depth over
   the smallest diff, that is a one-line-per-row change with a measured byte cost.
5. **Single rank topology assumption unchanged.** The merge still assumes exactly 3 ranks
   (`for rank < 3`), as before. Not touched.
6. **Scope.** Only `runtime/` in reference-v8 was read. `reference-wave8`, other cycle
   directories, archives and sibling worktrees were not opened.

## 8. Files

| path | what |
|---|---|
| `work/y11/PLAN.md` | plan written before implementation |
| `work/y11/patch/y11-dspine2-pass1-merge-row-skip.patch` | -p1 patch, 309 lines |
| `work/y11/src/` | private scratch copies of the 4 patched files |
| `work/y11/harness/y11_harness.cpp` | bounded CPU differential harness |
| `work/y11/harness/y11_shim.cpp` | CPU shim that runs the verbatim permanent test body |
| `work/y11/harness/build.sh` | extracts real code, builds baseline + 7 mutants |
| `work/y11/REPORT.md` | this file |

Checksums (sha256):

```
fcb759e2fd0c4cf6d21b32ce56c166c1d574c682f9940d6ce5b9fab7f3a541c4  patch/y11-dspine2-pass1-merge-row-skip.patch
5675362070c9ac6cd4a60eaaccc4a3abccbc39865b71e421d5164c681df4838b  PLAN.md
1f137ab1fd93f86aba1e10214eb3782b22ec8924a244820645da0cace9310471  harness/y11_harness.cpp
4a00a29b53eb381a0a11c073767c469ba9758f9f6b8454ea7fccd14bc4ccf58c  harness/y11_shim.cpp
703da050962ab5b779e30682c9795ec1cf7a37f90c3f670942a7d51e5fbf369f  harness/build.sh
178010a0167b4f6cedfa47f63a86ff86dc31af6870f67853cac431ba66d8c7ef  src/dspine2.cpp (patched)
c4a51a264259b847e20ac173cb140988f5734ba1e787aaf9e00ae8185722a20a  src/runtime_internal.hpp (patched)
20ff513816123a952a272c894416ce3e07c0863e79e9d45c5dfe022e36c6183a  src/engine.cpp (patched)
ad5c1ed1874aeedb22e88ec3ce893cfe172b2235e36f7b54b5bbe2301e1153ed  src/test_runtime.cpp (patched)
6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab  reference-v8 dspine2.cpp (read-only)
aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c  reference-v8 runtime_internal.hpp (read-only)
eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8  reference-v8 engine.cpp (read-only)
2642743b670dfabec3d2eb5c31335dc8701f1b3bdd1d4fae0be4a5c749eb0cfa  reference-v8 test_runtime.cpp (read-only)
```

Generated build outputs were removed; `harness/build.sh` regenerates them.

## 9. Blockers

None for the assigned lane. Two items need a decision outside this lane: the strict-aliasing
choice in section 7.2, and the sentinel-write alternative in section 2. Independent paired
review under `review policy` has not been requested and is not satisfied by this work.
