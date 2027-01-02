# D296 report: single-fork R11 state bridge from D265 plan to D255 commit

**Decision for coordinator A.** A minimal synthetic CPU bridge (`r11_bridge.hpp`) now
validates the real D265 R11 plan as a legal single-slot tree call, walks its exact tree
topology and full-width `uint16_t` ancestor masks on a frozen target tape, and commits the
path-specific result through the pinned D228/D255 `run_fork_transaction` state transaction.
All **186/186 checks pass, 0 failures** across 72 bridge scenarios at p0=126/127/128
(24 scenarios per frame), publication/rollback/EOS/cancellation/release witnesses, negative
ancestor/position/owner/stale mutations, unchanged-ABI R16/shared-call refusals, and V
linear K2/K3 source comparisons.

The bridge is **L1 math + L2 deterministic host simulation + L3 CPU host prototype only**.
It does not issue R11 through unchanged V, does not change transport, and makes no GPU,
runtime enablement or inference-speed claim. The first unsatisfied V source edge stops
the real issue path: unchanged `engine.cpp:1880-1891` builds only linear rows and
`runtime_internal.hpp:852` carries only 64 mask bits (`tree_lo/tree_hi`); even if a tree
`StepPlan` were supplied, `forward.cpp:2826` rejects R11 at row 10 because
`abs_pos = p0+9` vs expected `p0+10`. The synthetic bridge stops there, with an executable
discriminator for the flat V commit path.

## 1. Inputs and accessibility

At outset all referenced inputs were present and accessible:
`Q/d277` plus `supplement.sha256`, `Q/d255`, `Q/d265` plus `supplement.sha256`, `Q/d228`,
`Q/d247`, and `V/runtime/src`. All five archived `manifest.sha256` checks and the three
supplied `supplement.sha256` checks passed (`sha256sum -c --quiet`, exit 0). `inputs.sha256`
pins 88 read-only files (common briefs, dispatch briefs, the five Q study directories, and
all `V/runtime/src` files). No referenced input was missing. No other workspace, private
log, weight, payload, service or target was accessed. Pinned inputs and tracked files were
not edited; no commit was made.

`work/d296` is the only writable destination. All compilation and execution used
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5 taskset -c 5 ...`, one job,
with `ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`,
`LC_ALL=C`, and flags
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.

## 2. What was built

Artifacts in `work/d296`:
- `r11_bridge.hpp`: bridge types and exact guards:
  - `validate_r11_call`: single-slot R11 only, step/owner epoch check, exact 11-row
    topology (rows 0..7 U2 chain, row 8 fork, rows 9/10 distinct leaf siblings), parent
    acyclic/topological, `abs_pos = p0+depth`, `owner_rank = row % 3`, and exact
    ancestor+self `uint16_t` masks with no bits beyond 11 rows and no sibling bits.
  - `validate_r16_refusal` / `validate_shared_refusal`: unchanged-ABI refusals for R16 and
    shared tree calls, respectively.
  - `to_fork_plan`: exact `C=8,S=1,T=9,R=11` mapping of D265 R11 rows into D228
    `hm::fork::ForkPlan`; the shared root is row 0 and appears once.
  - `walk_r11`: walks the real D265 R11 parent/topology/children on frozen per-row target
    outputs; handles full accept (leaf bonus), first mismatch at every depth, EOS at
    root/trunk/fork/leaf, and remaining-token truncation; returns path rows, emitted
    tokens, kept count, winner branch, terminal token, EOS/finished/correction/full/truncated
    flags.
  - `commit_r11`: checks the call, parent state, walk/path agreement and D228
    `build_committed_path` identity, then calls pinned `hm::fork::run_fork_transaction`.
  - `serial_reference`: the exact serial path oracle using D228 `write_position_state`
    primitives and the same committed path tokens/branches/emits.
  - `probe_unchanged_v_source_abi`: transcribes the V linear row predicate and reports the
    first source edge and mask width gap.
- `d296.cpp`: includes pinned D265 source (main renamed), D277 `partitioner.hpp`, D228
  `fork_journal.hpp`, and D255 `v_interface_delta.hpp`. Builds the real D265 R11/R16 plans,
  runs the full matrix, publication/late-sibling/cancel witnesses, negative mutations,
  stale page/journal/owner controls, the V runtime/src linear K2/K3 source-path model and
  the D277 logical pass/row/launch comparison.
- `run.sh`, `inputs.sha256`: input/manifest/supplement verification before and after,
  isolated build, deterministic `results.txt`, `timing.txt`, `manifest.sha256`.

## 3. Exact bridge matrix (real D265 plan to D228/D255 commit)

Source plan: real `::build_r11(p0)` from pinned `d265.cpp`, validated by pinned
`::validate_plan`. Bridge validation passed on all p0 frames. Each of p0=126, 127 and 128
ran 24 scenarios: full accept winner A and B; mismatch at every depth 1..9; alternate
top-2 correction at depths 1/4/8; EOS at root row0, trunk row4, fork row8, leaf A row9 and
leaf B row10; remaining-token truncation L=1/2/5/9 on full B; and explicit cancellation
`kept=0`. **72/72 scenarios are exact (`exact=1`), 24/24 per p0.**

Every scenario checks, against the serial path oracle and parent snapshot:
- exact state diff: 40-layer ring bytes, comp bytes, logical page table and device page
  table, all live page payload records, `eng_hist`, `pos_tokens`, `emitted_tokens`,
  `processed`, `emitted`, `anchor`, `finished`, pool refcounts, free-page order and live
  payloads;
- `diag.prefix_ok` plus all five evaluation prefix invariants (pages/table/comp/tokens/records);
- journal entry count = 1 (one first-touch suffix ring slot), ring scatter launches = 1;
- page allocation/release counts equal the span rule: newly allocated span pages are kept
  only when the committed path reaches them, otherwise released; `p0=126/127/128` each
  allocate one new page1;
- for kept>0: state has exactly one shared root occurrence in `pos_tokens[p0..]`, final
  `anchor = terminal`, and `finished` equals EOS or parent-finished;
- for kept=0: full state equals parent, emitted/processed unchanged, page1 allocated and
  released;
- for non-EOS, non-truncated outcomes: bridge emitted tokens equal both D265 `tree_exec`
  and D265 `serial_exec` on the same frozen target tape.

Representative exact-state transport/cost lines (host-model logical bytes, not device
traffic):

| p0, scenario | kept | moved B (W/R) | state launches | copied scratch B | alloc/rel | retained delta B |
|---|---:|---:|---:|---:|---:|---:|
| 126 full accept A/B | 10 | 384,012 (361,460/22,552) | 2 | 71,696 | 1/0 | 351,600 |
| 127 full accept A/B | 10 | 379,740 (358,256/21,484) | 2 | 70,628 | 1/0 | 351,244 |
| 128 full accept A/B | 10 | 384,008 (361,460/22,548) | 2 | 71,696 | 1/0 | 349,820 |
| 126 reject depth1 | 1 | 215,340 (171,668/43,672) | 3 | 71,696 | 1/1 | 33,808 |
| 127 reject depth1 | 1 | 212,136 (169,532/42,604) | 3 | 70,628 | 1/1 | 34,876 |
| 128 reject depth1 | 1 | 218,184 (173,092/45,092) | 2 | 71,696 | 1/0 | 147,380 |
| 127 reject depth5 | 5 | 313,176 (270,216/42,960) | 2 | 70,628 | 1/0 | 245,604 |
| 127 reject depth9 | 9 | 401,216 (358,256/42,960) | 2 | 70,628 | 1/0 | 330,116 |
| 126 cancel kept0 | 0 | 181,576 (137,904/43,672) | 3 | 71,696 | 1/1 | 0 |
| 127 cancel kept0 | 0 | 177,304 (134,700/42,604) | 3 | 70,628 | 1/1 | 0 |
| 128 cancel kept0 | 0 | 181,572 (137,904/43,668) | 3 | 71,696 | 1/1 | 0 |

Cross-check with D277: the p0=127 R11 bridge full-accept moved bytes 379,740 and middle
reject bytes 313,176 reproduce D277's published D228 join numbers exactly. The bridge
reports `launches=2` for full accept (one ring scatter launch plus one page-table store
launch), `launches=3` for cancellation and early reject at p0=126/127 (ring scatter + page
allocate store + page release store), consistent with D228 counters.

### Publication, shared root, late failed sibling, EOS, cancellation and release

- Full accept winner A and winner B at p0=127 and p0=128: suffix ring bytes at layer 0 and
  39 equal the winning leaf row and differ from the losing sibling; full page record at
  `192 + pos%128` equals winner record and differs from loser; comp slice for the suffix
  parity and compressor 0 equals winner comp bytes and differs from loser; shared root
  appears exactly once in committed tokens and root ring rows at layer 0/39 are the
  branch-0 root row. **4/4 publication/root checks pass** (plus the 2 late-sibling and 2
  cancellation checks below).
- Late failed sibling: mismatch at fork depth 9 (`kept=9`, both leaf rows evaluated then
  rejected) at p0=127 and p0=128 restores the suffix ring slot to the pre-step parent bytes
  (layers 0 and 39), restores the suffix page record to zero on the retained page (neither
  winner nor loser record), and leaves the page accounted correctly. **2/2 pass.**
- EOS: root EOS keeps 1 row and finishes; trunk row4 EOS keeps 5; fork row8 EOS keeps 9;
  leaf A row9 EOS and leaf B row10 EOS keep 10 with `full_accept=1, eos=1, finished=1`.
  All match the serial reference at p0=126/127/128 and stop with no later row committed.
- Cancellation `kept=0`: parent bytes exact (ring, comp, pages, records, tokens/history),
  page1 allocated and released at all three frames, and `retained delta = 0`.
- Truncation by output budget: L=1/2/5/9 on full branch B commits the first L path rows,
  emits L tokens (last terminal may be the next matched token), sets `truncated=1`, releases
  or retains pages by the committed prefix, and matches serial exactly at all three frames.
  L=0 is refused before publication (`V spec_verify_plan rows=0` semantics).

## 4. Negative controls and unchanged-ABI refusals

All negative controls were rejected before commit, with parent state unchanged:

- Ancestor mask: omit ancestor bit 8 from row10 (`0x05ff -> 0x01ff`) rejected
  `REJECT_MASK_ANCESTOR` at row10 and changes the visibility fingerprint; leak sibling bit9
  (`0x05ff -> 0x07ff`) rejected `REJECT_MASK_SIBLING` at row10 and changes poison-row
  fingerprint; alias row9 mask to row10 rejected `REJECT_MASK_SIBLING` at row9; set bit11
  rejected `REJECT_MASK_WIDTH` at row10; truncate row10 mask to `0x00ff` rejected
  `REJECT_MASK_ANCESTOR` at row10. D255 packed ABI check independently flags the u8
  truncation.
- Position: linearizing row10 to `p0+10` rejected `REJECT_POSITION` row10; moving row3 to
  `p0+4` rejected row3. The legal sibling control where rows 9 and 10 share `p0+9` passes.
- Owner: setting row10 owner to 0 rejected `REJECT_OWNER_RANK` row10; swapping row9/10
  owners rejected row9; mutating row8 owner to 1 rejected row8.
- Stale owner/step: `step_id=1` with `expected_step_id=2` rejected `REJECT_STALE_STEP`;
  partitioner stale request rejected `REJECT_STALE_STATE`; stale journal map reuse with
  `reset_workspace=false` corrupted 40 ring slices relative to parent, then a clean reset
  returned exact. Poisoned free pages and `spec_snap` scratch were ignored by the clean
  bridge; the raw poison remains detectable as unreferenced free-page bytes but is outside
  live state and pool references.
- Shape truncation: removing row10 rejected `REJECT_SHAPE`; truncating to 7 rows was
  rejected even though D255's 56-bit packed mask ABI would fit those first 7 rows, so no
  silent fallback to the 7-row ABI occurs; duplicate sibling token rejected `REJECT_SHAPE`.
- R16 refusal on unchanged ABI: D265 R16 validates as a 16-row/256-bit tree with
  asymmetric branches l=(6,9), but D228 `ForkPlan` is symmetric `1+C+2S` and D255 packs
  only 7 rows x 8 bits. Bridge `validate_r16_refusal` rejects `REJECT_R16_UNCHANGED_ABI`;
  partitioner rejects shared R16 S=2 (`m=32>16`). No R16 proxy is claimed as exact.
- Shared-call refusal on unchanged ABI: R11 S=2 shared tree is rejected
  `REJECT_SHARED_CALL` and partitioner reports `attention_m=22 >16`; D265 tree ABI
  requires one active slot; D255/D277 shared tree is legal only S=1. Independent per-slot
  R11 calls at S=2 are legal in the partitioner (two m=11 calls, 22 rows, owner order
  preserved), but the bridge itself is scoped to single-slot state commit.
- D255 current-V refusal remains active: `current_v_issue_one_fork(127)` returns
  `accepted=false` with 7 blockers.
- Owner/rank audit: canonical single-slot R11 rows have owners
  `4/4/3` for ranks 0/1/2, exactly `row % 3`, with `max_owned=4`, inline bytes 32<=96,
  idle rank slots 1. Segmented branch calls are rejected `REJECT_OWNER_RANK` without the
  explicit owner-rank ABI; with that ABI they are legal and report
  `needs_missing_owner_abi=1`. The bridge uses the canonical BFS single call, so no hidden
  owner-rank change occurs. Linear K2 rows=3 have idle 0; linear K3 rows=4 have idle 2.

## 5. D255 mask format and the first unsatisfied V source edge

- D255 `kTreeRows=7`, `kTreeMaskBitsPerRow=8`, packed bits 56. The first 7 R11 masks pack
  to `0x7f3f1f0f070301`; row8 mask `0x1ff` is rejected by `pack_tree_masks` (returns 0);
  row9 `0x03ff`, row10 `0x05ff` and row count 11 cannot fit. R11 has 121 mask bit positions
  (11 `uint16_t` masks = 22 B storage; 65 set bits across the 11 masks). The bridge uses
  full `uint16_t` per-row masks and refuses width/truncation changes.
- First unsatisfied V `runtime/src` edge:
  1. `engine.cpp:1880-1891`: plan builder always emits `abs_pos=start_pos+k` rows from
     token/pending drafts, with no parent/depth/rank/mask; `runtime_internal.hpp:852`
     carries only `tree_lo/tree_hi` (64 bits). No legal R11 tree plan can be built from the
     unchanged batch ABI.
  2. `forward.cpp:2826`: even with a manually supplied tree `StepPlan`, `forward_execute`
     checks `plan.rows[k].abs_pos == run.p0 + k - i`; R11 row10 has `p0+9` and fails at
     row10 (single-slot `spec_verify` bypasses `valid_spec_batch`, which is only invoked
     for multi-slot plans at `engine.cpp:1683`/`forward.cpp:2765`; the direct row check is
     still the first hard failure).
  Next source edges found and left untouched: `pa.tree=nullptr` in all non-multi and multi
  attention paths (`forward.cpp:1357,1404,1446,1460`), flat greedy commit
  (`forward.cpp:527`), flat `greedy_commit_count` (`runtime_internal.hpp:1664-1669`),
  `spec_valid_rows(0)=1` floor (`runtime_internal.hpp:1671-1675`), row-count `SpecPages`
  (`runtime_internal.hpp:1713-1715`, overcounts at p0=118 and indexes page 8192 at
  p0=1048566), rollback loop underflow at start=0/keep=0 (`runtime_internal.hpp:1719`),
  row-indexed ring journal (`forward.cpp:1168`, `runtime_ops.hip:984-988,1216-1223`), and
  row-indexed comp replay (`forward.cpp:3255-3258`).
- Discriminating executable: on the R11 branch-B full-accept target tape, the bridge walk
  commits 10 rows and emits leaf bonus; unchanged V flat `greedy_commit_count` over the
  same 11 rows stops at flat index8 (sibling A token0 vs branch-B leaf token1) and accepts
  only 9, missing the leaf/bonus continuation. The executable prints this counterexample
  and `SOURCE_EDGE_STOP ... runtime_enablement=0 gpu_support_claim=0 transport_unchanged=1`.

## 6. Comparison with V linear K2/K3 (source-level model, not hardware traffic)

Model definitions (both L2/L3 host counters):
- **Bridge**: D228 `run_fork_transaction` counters on R11 C=8,S=1. `moved` counts all
  read+write state bytes in the transaction; `copied` = ring journal prestate + record
  journal prestate + private comp slice writes; `launches` = D228 launch counters
  (ring scatter + page table stores + comp replay, with comp snapshot D2D in `d2d`). No
  measured device traffic is claimed.
- **V linear K2/K3**: source arithmetic from V `runtime/src`: per pass, comp snapshot D2D
  (`forward.cpp:2848-2850`), ratio-2 `spec_comp_save` on layers 2/8/14
  (`forward.cpp:1206-1212`), row-indexed ring journal save and ring update
  (`runtime_ops.hip:984-995`), page-record forward writes (`forward.cpp:1260-1270`), page
  alloc stores; if `valid_rows<count`, combined ring restore (`runtime_ops.hip:997-1008`),
  comp snapshot restore plus 3 compression replays (`forward.cpp:3248-3259`), and
  `SpecPages` release/page-table stores (`forward.cpp:3260-3263`,
  `runtime_internal.hpp:1710-1726`) with **no page-record journal or restore**.
  `linear_launch` counts state-control commands: snapshot D2D, comp-save kernels,
  page-table stores, ring restore, comp restore, comp replay; `journal_kernels=40` per
  V>1 pass are reported separately because they are embedded in the per-layer
  `window_build_temp` attention kernel. Linear sequence pass counts use unlimited
  `remaining`, so the final bonus/mismatch step rolls back unused draft rows.

Matched R11 paths at p0=127 and p0=128 (bridge exact vs linear V):

| p0, scenario | arm | passes | moved B | state launch | d2d | journal kernels | copied B | stale retained records |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 127 full accept B | bridge | 1 | 379,740 | 2 | 0 | 0 | 70,628 | 0 |
| 127 full accept B | linear K2 | 4 | 1,436,476 | 22 | 5 | 160 | 499,200 | 5 rec / 1,780 B |
| 127 full accept B | linear K3 | 3 | 1,399,612 | 18 | 4 | 120 | 474,624 | 5 rec / 1,780 B |
| 128 full accept B | bridge | 1 | 384,008 | 2 | 0 | 0 | 71,696 | 0 |
| 128 full accept B | linear K2 | 4 | 1,457,596 | 22 | 5 | 160 | 499,200 | 5 rec / 1,780 B |
| 128 full accept B | linear K3 | 3 | 1,420,732 | 18 | 4 | 120 | 474,624 | 5 rec / 1,780 B |
| 127 reject first | bridge | 1 | 212,136 | 3 | 0 | 0 | 70,628 | 0 |
| 127 reject first | linear K2 | 1 | 490,124 | 11 | 2 | 40 | 124,800 | 0 |
| 127 reject first | linear K3 | 1 | 620,656 | 11 | 2 | 40 | 158,208 | 0 |
| 128 reject first | bridge | 1 | 218,184 | 2 | 0 | 0 | 71,696 | 0 |
| 128 reject first | linear K2 | 1 | 510,172 | 10 | 2 | 40 | 124,800 | 5 rec / 1,780 B |
| 128 reject first | linear K3 | 1 | 641,772 | 10 | 2 | 40 | 158,208 | 9 rec / 3,204 B |
| 127 reject mid depth5 | bridge | 1 | 313,176 | 2 | 0 | 0 | 70,628 | 0 |
| 127 reject mid depth5 | linear K2 | 2 | 775,264 | 14 | 3 | 80 | 249,600 | 1 rec / 356 B |
| 127 reject mid depth5 | linear K3 | 2 | 1,025,108 | 14 | 3 | 80 | 316,416 | 6 rec / 2,136 B |
| 128 reject mid depth5 | bridge | 1 | 318,512 | 2 | 0 | 0 | 71,696 | 0 |
| 128 reject mid depth5 | linear K2 | 2 | 796,384 | 14 | 3 | 80 | 249,600 | 4 rec / 1,424 B |
| 128 reject mid depth5 | linear K3 | 2 | 1,046,228 | 14 | 3 | 80 | 316,416 | 9 rec / 3,204 B |
| 127 late sibling depth9 | bridge | 1 | 401,216 | 2 | 0 | 0 | 70,628 | 0 |
| 127 late sibling depth9 | linear K2 | 3 | 926,308 | 13 | 3 | 120 | 374,400 | 0 |
| 127 late sibling depth9 | linear K3 | 3 | 1,429,564 | 18 | 4 | 120 | 474,624 | 6 rec / 2,136 B |
| 128 late sibling depth9 | bridge | 1 | 406,552 | 2 | 0 | 0 | 71,696 | 0 |
| 128 late sibling depth9 | linear K2 | 3 | 946,360 | 13 | 3 | 120 | 374,400 | 0 |
| 128 late sibling depth9 | linear K3 | 3 | 1,450,684 | 18 | 4 | 120 | 474,624 | 9 rec / 3,204 B |

Linear V state matches the serial oracle in ring, comp, page table, pool refs/free order,
history and metadata in every matched case; the only differences are **stale uncommitted
page records** in `diff_vs_ref` on retained pages (and the corresponding live-payload diff).
That is exactly the record-journal gap: V's rollback restores ring/comp and releases whole
new pages past the committed edge, but does not restore page records overwritten during
forward for rejected rows inside a retained page. The bridge's D228 record journal restores
those bytes exactly. This is a correctness finding about byte-exact state, not a claim that
the stale bytes are necessarily read by normal causal inference.

Retained-state deltas (`ring + comp + live payload changes + new retained page bytes +
page table + history metadata`) are equal between bridge and linear V for each matched
committed path (for example full accept p127 = 351,244 B; full accept p128 = 349,820 B;
reject first p127 = 34,876 B; full accept and reject path values in `results.txt`). The
bridge's exact state includes zero stale bytes; linear V retains the extra uncommitted
record bytes listed above inside those retained pages (for p0=127/128, new page1 is
113,920 B and is counted in full for both). Linear V also cannot represent `kept=0`
because `spec_valid_rows(rows,0)` returns 1, and `SpecPages::rollback` underflows its
release start for `start=0,keep=0`.

Unfavorable/negative comparison: at first rejection, R11 still schedules 11 target rows in
one tree call while linear K2/K3 schedules only 3/4 rows, and serial remains even smaller
(1 row); the state bridge result does not overturn D277's dominance finding for early
rejection. The D277 logical counts (source-grounded, not measured hardware) are:
- R11 one call: rows 11, passes 1, attention launches 120, staging 6, exchange 1,
  gather 1, idle rank slots 1, tree mask copy 1.
- Linear K2 full 10 tokens: 4 passes, scheduled rows 12 (2 aborted), attention launches
  480, staging 20, exchange 4, gather 4, idle 0.
- Linear K3 full 10 tokens: 3 passes, scheduled rows 12 (2 aborted), attention launches
  360, staging 15, exchange 3, gather 3, idle 6.
- Linear K2 reject first: 1 pass, rows 3 (2 aborted), attention 120, staging 5, idle 0.
  Linear K3 reject first: 1 pass, rows 4 (3 aborted), attention 120, staging 5, idle 2.
No elapsed timing or hardware speed is inferred from these counts.

## 7. Cost, reproducibility, hashes and cleanup

Command: `cd work/d296 && bash run.sh` (it re-execs under lock/core 5). Observed complete
compile + run: compile about 4.1-4.2 s, process elapsed 0.08-0.09 s, peak RSS
56,408-56,628 KiB (about 55-56 MiB, within 450/650 MiB). Two consecutive release runs
produced byte-identical `results.txt` (deterministic comparison passed). No temporary
build directory, binary, lock file, or scratch remains. All inputs and archived manifests
were reverified after the run (including the three supplement hashes).

Current artifact hashes (also recorded in final `manifest.sha256`):
- `PLAN.md` `280b3261dcff13400e6e3251547b21863c4f18b1fca1bbd595fa362ffdb75c05`
- `r11_bridge.hpp` `e45f381e2b12e0bbd816b3fd540f0b3ab9e3909ab4a8c5670cfa2494725a7c6a`
- `d296.cpp` `d3647d216440cea4ad2ac5730b05542b3d93c6758e2f3f228a0c9eb0e210a7a6`
- `run.sh` `bbd3e319667b380791b3996f5cf164ac3e9d6f4d37a34ff7f039819df8b6c4e9`
- `inputs.sha256` `7f140a439a8b26773adf1f7cc0b8947daa993dfbde2ea992f0e389fcb46f3c6a`
- `results.txt` `99c2042176ce2559e49ce6eb13a718a097c834f62586980c1db735cfebc37bd9`
- `timing.txt` and `REPORT.md` hashes are in `manifest.sha256` generated by the final
  run; `timing.txt` varies by run because it records `compile_ns` and process time.

## 8. Gaps, uncertainty and limits

- Host synthetic arithmetic only: D228 synthetic word/record generators and state geometry,
  no real KV activations, weights, logits, WMMA/device rounding, or sampled distribution.
  The bridge validates state transaction semantics, not target model arithmetic parity.
- V linear K2/K3 numbers are source-level operation/byte models transcribed from allowed
  `V/runtime/src`; they are not measured GPU memory traffic or kernel timings. The D228
  bridge counters also count host-model logical read+write bytes; scopes differ (private
  final comp slices vs per-layer comp saves/snapshot) and must not be read as an actual
  device ratio.
- Token-budget truncation uses the bridge's explicit `remaining` contract; it does not
  claim V's unchanged plan builder can emit a tree with truncated rows.
- R16 remains refused on unchanged ABI; only a labeled D228 proxy exists elsewhere and is
  not re-claimed. Shared tree S>=2 remains refused; independent per-slot calls are legal
  in the partitioner but only single-slot state commit is covered here.
- The source-edge probes are transcribed predicates/source facts, not execution of V. The
  first unsatisfied real-runtime edge is the unchanged plan builder/linear row predicate;
  no runtime wiring, transport change or GPU support is asserted.
- `SpecPages` stale-record finding is a source-level rollback gap; whether a particular
  later consumer reads stale tail bytes after overwrite is outside this CPU witness.

## 9. Integration and named next test for coordinator A

Use `r11_bridge.hpp` as the exact semantic contract for single-slot R11 C=8,S=1 state
commit: keep the D265 plan's full `uint16_t` masks, canonical BFS owner order, single
shared root, path walker with EOS/correction/truncation, and D228 first-touch journal,
private comp parity, record journal and slot-granular publication. Do not merge the bridge
as a runtime path or relax the unchanged-ABI refusals for R16/shared calls. The next
implementation work, after coordinator integration and paired review, is to wire the D265
tree-plan ABI, tree bank/U2 sparse-Q producer, branch-aware commit walk, explicit owner-rank
plumbing where needed, and D228 state transaction into a separate reviewed change, fixing
the source edges above (`forward_execute` row predicate, flat greedy/one-hot commits,
`spec_valid_rows(0)`, `SpecPages` depth-span/keep=0 rollback, and page-record journal or
proven-safe tail overwrite policy).

Named next test: after that wiring and separate hardware authorization, run native
serial vs independent single-slot R11 parity on the target at S=1/2/3/8 with exact full
state bytes (40-layer ring, comp, pages/page table/payload records, token/history,
eng_hist), mismatch at every depth, EOS root/trunk/fork/leaf, cancellation and page
release, late failed sibling, and linear K2/K3 comparisons on the same tape; then gate
TTFT, decode, cold prefill and lossless greedy/sampled parity under the four-dimensional
contract. No speed or GPU claim is made until that gate passes.
