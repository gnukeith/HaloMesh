# D228: native C++ fork journal at V's actual `spec_snap` offsets

**Assignment:** D228, core 7, work dir `work/d228` (isolated checkout only). Inputs:
Q/d197, Q/ma13, Q/a154, V = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
Dev CPU only, one job, lock 7; no network, device, model, HIP, Cargo, commits, engine
edits or real payloads. Inputs are pinned in `inputs.sha256` (28 files); the `d197`,
`ma13` and `a154` `manifest.sha256` checks passed (exit 0) and V source was readable.
No referenced input was missing. One archived omission: `Q/d197` does not contain the
`inputs.sha256` that its own `run.sh` references, so d197 was read, not re-executed.

## Decision

Yes on the supported host shape: D197's one-fork/two-child state simulation is now
native C++ (`fork_journal.hpp`) using V's actual `spec_snap` offsets, and it is
bit-exact against the serial append oracle on every tested legal hybrid shape
(`R = 1+C+2S <= 16`), with **47/47 checks passing** and **0 state mismatches** across
216 two-winner matrix states. The unsafe V row-order control fails **212/216** states
and the abs-position-corrected V control fails **216/216**; the whole-page copy rival
is exact on all 216 states but moves more logical bytes than the new path in every base
case. This is L1 math + L2 simulation + L3 CPU host verification only. It is not GPU
integration, native arithmetic parity, or a speed claim.

## Actual V offsets implemented (source-grounded)

| Item | Source | Value / behavior |
|---|---|---|
| geometry | `runtime_internal.hpp:40,45,86,110,123-124,130,136-137,190,292-305`; `include/halomesh_kernels.h:245-262` | 40 layers, 128 window, 528 B/window row, 576 batch rows, 512 drafts, 513 single-seq rows, 256 slots, 512 KV dim, 576 comp rows, 8192 page entries, 16 legal hybrid rows |
| ring | one sequence-slot view; `ring_global_off(slot,layer,pos) = slot*2,703,360 + ((layer*128 + pos%128)*528)` | `kSpecSnapWinBytes = 2,703,360`; tested global slot 3 offset `8,246,304` |
| journal | `runtime_internal.hpp:293`; `runtime_ops.hip:999-1009,1446-1460` | `kJournalBytes = 40*576*528 = 12,165,120`, layout `[layer][576][528]`; first-touch slot map writes pre-step 528 B slice at actual `(layer*576 + suffix_j)*528`; layer 39 row 575 ends at 12,165,120 |
| comp snapshots / reused scratch | `runtime_internal.hpp:294-308`; `workspace.cpp:141` | `kSpecSnapCompBytes = 24,576`; plan-slot-5 snapshot at 12,288,000..12,312,576; `kSpecSnapCompSaveOff = 18,456,576`; `kSpecSnapBytes = 25,534,464 <= 25 MiB`; fork record/COW scratch at 18,456,576..18,980,864 (524,288 B); private child state A/B at 18,980,864 and 19,005,440 |
| comp state | `runtime_ops.hip:812-846` | literal `k_compress_step` final state equals last row of each parity; checked over rows 0..8 and starts 0/1/125/127, and only touched parity slices are promoted |
| pages | `hip/pages.hpp:11-12,77-90`; `hip/cache.hip:15-50` | 128-token page, 320 records/page, 288 B latent + 68 B key = 356 B/record at `i*288` and `92160+i*68`, physical page 113,920 B; source 3 uses `192+pos%128`, sources 0..2 use `64*s + (pos//2)%64`; position span `[p0, p0+C+S]`, never row count `R` |
| new path | `fork_journal.hpp` | first-touch ring slot journal, private child parity slices in reclaimed scratch, suffix-only record journal, position-span page allocation, committed-record promotion/restoration, release of newly allocated pages with no committed token, slot-granular winner scatter/restore |

## Shape caps and unsupported cases (exercised first)

- `C=0, S=1/2/3` -> `R = 1+2*1/2/3 = 3/5/7`: accepted; full miss/partial/bonus/EOS/
  cancel matrix on both winners is exact.
- All 56 legal hybrid shapes with `S>=1` and `1+C+2S <= 16` accepted; all 56 full-accept
  cases (both winners = 112 states) exact for new and COW rival. Boundary `R=16`
  trunk-heavy/balanced/suffix-heavy shapes (`C,S = 13,1; 7,4; 1,7`) exact for full miss
  and full bonus on both winners (12 additional states).
- `R=17` (`C=0,S=8`) and D197's larger cases are **unsupported** and rejected before a
  state transaction, with distinct reasons:
  - `S=127, C=0, R=255`: exceeds hybrid cap 16, fits single-sequence 513
    (`unsupported_hybrid_cap`).
  - `S=287, C=0, R=575`: exceeds hybrid 16 and single-sequence 513, fits batch 576
    (`unsupported_single_seq_cap`).
  - `S=288, R=577`: `unsupported_batch_cap`; span beyond `HM_CONTEXT_MAX`:
    `unsupported_span`.
  No exactness or performance claim is made for `S=127` or `S=287`; those D197 runs are
  historical and outside this helper's supported hybrid shape.

## Expected vs observed

Expected from D197/new-path hypothesis: first-touch pre-step journaling, private parity
slices, position-span page handling and winner scatter are bit-exact vs serial oracle,
preserve common prefix and sibling bytes, and remain cheaper in counted bytes than
row-order V and whole-page copying. Observed:

- **47/47 checks pass**, `exit 0`, deterministic `results.txt` across repeated runs
  (byte-identical `cmp`; 47 checks, 0 failures).
- **New path:** exact on all 216 matrix states (full miss, partial, last reject,
  bonus/full accept, trunk EOS, suffix EOS, trunk-mid reject, cancellation/all-lost,
  both winners), including all 40 seam/wrap states at `p0=126/127/128` plus long
  `R=15` wraps; kept=0 states equal the parent state exactly; prefix evaluation/final
  invariants hold on every state; winner-only token check holds; first-touch journal
  always has `S` entries and `S*40*528` bytes, independent of trunk `C`.
- **Whole-page copy rival:** exact on all 216 states; copies exactly
  `2*span_pages` full 113,920 B pages (`copyB = 227,840` for one span page), but moves
  more logical bytes than the new path in every base case (table below).
- **Unsafe V row-order control:** mismatches 212/216 states (row-position formula);
  abs-position-corrected control mismatches 216/216. Four row-mode matches are retained
  and printed as `VROW_MATCH`: `seam_full_miss p0=126 kept=2` (both winners; trunk-only
  commit with rejected suffix in a released page) and `seam_cancel p0=128 kept=0` (both
  winners; page 1 released and no page 0 record written). They are not hidden.
  Base-shape V row counts match D197's literals exactly (`D1b`).
- **D197 literal cross-check:** all eight base `p0=200,C=1,S=4` new-path byte/launch
  records match D197 (e.g. full accept: journal 84,480; ring 295,680; comp 73,728;
  page-record bytes 16,020; launches 1; moved 557,952), confirming the native port
  reproduces the Python model rather than merely compiling.
- **Elapsed local harness cost:** one complete release process run includes parent
  construction, all 216 matrix states and comparators, checks, 1,048,576-position
  overcount sweep, unfavorable cancel/all-lost cases, and cleanup/destruction. Pinned
  release run (`timing.txt`): `process_elapsed_s=0.48`, internal
  `total_elapsed_s=0.483167`, peak RSS `102,992 KiB` (~100.6 MiB, within 450/650 MiB
  limits; one 25.5 MiB workspace); repeated release runs were 0.46-0.52 s at the same
  peak RSS. Timing varies run-to-run and is harness cost only, never inference speed.
  No warmup was dropped and no work was excluded.
- **Sanitizer check (extra):** Clang 23.1.8 `-fsanitize=address,undefined` with
  leak detection and halt on error exited 0 with 47/47 checks and no sanitizer report.
  The sanitizer binary was removed; only source/results/report artifacts remain.

## Counted cost (synthetic logical bytes; not time or model speed)

Base `p0=200, C=1, S=4, R=10`, one span page; winner A (winner B byte/launch counts are
identical). `moved = write+read`; COW `copyB` counts each 113,920 B page copy once,
while its moved bytes include source read and destination write for every copy, plus
private evaluation and committed-record writes/reads.

| case | kept | new moved | COW copyB / moved | V row moved | new launches | V row launches |
|---|---:|---:|---:|---:|---:|---:|
| first_reject | 2 | 645,992 | 227,840 / 1,087,432 | 1,226,184 | 1 | 4 |
| last_reject | 5 | 580,496 | 227,840 / 1,028,344 | 1,160,904 | 1 | 4 |
| full_accept | 6 | 557,952 | 227,840 / 1,010,072 | 1,155,528 | 1 | 4 |
| eos_trunk | 2 | 645,992 | 227,840 / 1,087,432 | 1,226,184 | 1 | 4 |
| eos_first_suffix | 3 | 624,516 | 227,840 / 1,067,024 | 1,196,232 | 1 | 4 |
| trunk_mid_reject | 1 | 611,160 | 227,840 / 1,052,600 | 1,219,272 | 1 | 4 |
| cancellation / all_lost | 0 | 577,396 | 227,840 / 1,018,836 | 1,236,936 | 1 | 1 |

- New path moved bytes are **1.90x-2.14x lower** than V row-order control on these
  base cases (ratio of counted logical bytes, not elapsed time); COW moved bytes are
  1.68x-1.81x higher than new path because it copies whole pages per child.
- Legal `R=16, C=7, S=4, full_accept` boundary: new moved `690,012`, COW copyB
  `227,840` / moved `1,142,132`, V row moved `1,762,212`; new launches 1, V row
  launches 4; both new and COW exact, V row mismatches.
- Counters cover ring journal save/restore, eval/promotion ring bytes, comp eval/
  promotion plus V snapshot/replay bytes, page-record journal/eval/promotion/restore,
  whole-page copies, page snapshot/alloc/release, D2D copies and launches. These are
  synthetic logical bytes; they are not measured device traffic or inference time.

## Modified-byte witnesses and negative controls (all detected)

- **E1/E2 sibling overwrite vs first-touch:** V row-indexed abs-position journal entry
  for row 3 layer 0 equals sibling A's 528 B row and differs from pre-step; new
  first-touch journal row 0 equals the pre-step ring slot and differs from both A and B;
  new state exact. Witness slot 74, layer 0, row 0.
- **E3 actual snapshot offsets:** all 160 journal slices for S=4 layers (rows 0..3,
  including layers 0/1/39 boundary), both children's 12 private parity slices at
  `18,980,864`/`19,005,440`, and all 10 first-touch record-journal entries at
  `18,456,576 + slot*356` match the corresponding pre-step/generated bytes. Journal
  row 575 ends at 12,165,120; `spec_snap` end 25,534,464.
- **E4/E5/E6 no prefix or sibling overwrite:** winner A promotion equals A and differs
  from B at all 4 suffix slots × 40 layers; live prefix slot 71 and page-1 record 263
  stay byte-identical to parent; uncommitted suffix ring slots and full/half-rate page
  records return to pre-step bytes (not either sibling), and state matches serial
  reference. First-touch journal never stores a sibling.
- **E7/E8/E9 modified bytes:** kept=1 changes only touched comp parity slices (promoted
  12,288 B) and leaves the other parity equal to parent; committed page record 266
  (latent offset 76,608) equals the serial winner and differs from parent/loser; seam
  `p0=128` keeps newly allocated page 1 while `p0=126 kept=2` allocates and releases
  page 1 with 3 launches (ring scatter + alloc + release).
- **NC1 stale per-step maps:** poisoned stale journal/map reuse mismatches 160 ring
  slices and 10 page records; clean reset is exact.
- **NC2 offset ignoring C:** restoring suffix journal at `(p0+jrow)%128` corrupts 240
  ring slices including committed trunk and is detected.
- **NC3 V floor bug:** `spec_valid_rows(rows,0)=1` advances `processed` from 200 to 201
  with zero emitted tokens and mismatched `pos_tokens`; new kept=0 equals parent.
- **NC4 row-span page bug:** for `R=16`, V row span over-counts at 8,192 start
  positions and reads past the 8192-entry table at 15 positions (1 with a still-valid
  position span).
- **NC5 dirty reuse:** three consecutive fork steps on one shared dirty workspace are
  exact, including alternating trunk lengths and winners.

## Hypothesis vs rivals, conditional claim, gaps

- **Hypothesis supported on host:** replacing D197 Python with native C++ at V's real
  offsets preserves exactness and counted-byte advantage on legal hybrid shapes.
- **Rival 1 (whole-page copy per child):** exact but pays 2×span_pages×113,920 B copies
  plus private record writes; more logical bytes than new path on all base cases.
- **Rival 2 / controls (V row/abs):** not exact for forks; retained as unsafe controls.
- **Conditional whole-step gain:** if the state path is an exposed fraction `f` of a
  step, state-path speedup `s`, added overhead `h`, fixed-overlap gain is
  `1/(1-f+f/s+h)`. `f`, device `s`, `h`, GPU integration and native arithmetic parity
  are unmeasured here; no speed claim or model gain is made. A 3x whole-step gain is
  not claimed or derivable from this host harness.
- **Limits/unknowns:** synthetic words, one sequence slot view, synthetic page pool
  capacity 16, synthetic zero-fill on page acquire (V does not zero, but unwritten
  records are not read), no multi-fork/tree generality, no device sync/launch timing,
  no actual upstream execution, no real weights or logits. COW copies zero fill for
  missing pages and counts source read + destination write symmetrically; that is a
  host-model competitor, not a device kernel.
- **Unsupported:** `S=127` (R=255) and `S=287` (R=575) are intentionally rejected by
  the hybrid shape boundary; D197's larger-case numbers are not re-claimed.
- **Evidence level:** L1 math + L2 simulation + L3 host prototype. Not L4+.

## Integration and named next test for coordinator A

Carry forward the helper's tested mechanics: (1) position-indexed first-touch ring
journal rows in V's real `spec_snap` journal region, (2) private per-child comp parity
slices instead of snapshot+row-prefix replay, (3) position-span page allocation with
suffix record journal/restore (or explicit whole-page rival trade-off), (4) slot/record
granular winner-only promotion and page invalidation, (5) keep V unchanged as fallback.
Smallest next test after coordinator review and GPU implementation: run matched
synthetic and real-weight single-fork/two-child steps through the actual runtime path,
compare full ring/comp/page/token/Engram state to serial append and seeded/greedy
outputs, then gate TTFT/decode/prefill/lossless parity only on target hardware.
Do not use this host harness as a speed claim or as permission for larger unsupported
shapes.

## Reproduce and artifacts

```
cd work/d228
./run.sh
```

`run.sh` checks `inputs.sha256`, compiles on lock 7 / core 7 with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
(`g++ 16.2.1`), runs the executable under the same exclusive lock/core with
`ulimit -c 0 -f 16384`, captures deterministic `results.txt` and non-deterministic
`timing.txt` via `/usr/bin/time`, rechecks inputs, removes `build/`, and writes
`manifest.sha256`. Artifacts: `PLAN.md`, `REPORT.md`, `fork_journal.hpp`,
`test_fork_journal.cpp`, `run.sh`, `inputs.sha256`, `results.txt`, `timing.txt`,
`manifest.sha256`. No temporary build binaries, scratch files or external state remain.
