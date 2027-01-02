# D255 — one-fork journal joined to exact tree causal visibility at V state offsets

**Assignment.** D255, core/lock 4, work dir `work/d255`. Inputs: `Q=review/cycle/compare-v1/{d228,d229,ma13,d197,a154}` and read-only `V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`. Dev CPU only; no network, device, model, weights, HIP/Cargo build, upstream execution, tracked edit, or commit. Evidence: **L1 math + L2 simulation + L3 CPU host** only. No GPU inference, sampled distribution, or speed claim.

## 1. Inputs and decision

Before coding, all five Q directories and V were accessible and their archived `manifest.sha256` checks passed (exit 0). No required input source was missing. Archived `inputs.sha256` files referenced by those studies' own `run.sh` are absent in the supplied Q directories; their manifests pin all present files. `inputs.sha256` here pins 48 read-only input files and passes before/after reproduction.

**Decision: supported on host for the 1+2x3 shape at p0=127/128.** D228's native one-fork state transaction and D229's position-aware attention source witness were joined into one executable, not two examples. The executable derives attention KV rows from real D228 state bytes (parent ring and parent page records) plus D228's exact row/record formulas, drives the fork decision from the D229 replay, and checks all committed IDs, continuations, state digests, rows, BF16 bank bytes and real CPU state-transaction cost against serial, strongest two-choice, and whole-page COW. **54/54 scenarios are exact**, **20/20 parity configurations exact (mismatches 0)**, and **97/97 checks pass**. Current V still cannot issue the shape end-to-end; the executable refuses it (`--v-refuse` exit 3) and a minimal interface delta is supplied.

Definition fixed in PLAN: `strongest two-choice` is two independent exact branch chains sharing read-only prefix/compressed rows but duplicating the root row (8 projected rows; 201 vs 200 BF16 bank rows at p0=127/layer2), with both chain transactions executed and the loser aborted. It is not a re-run of ma13's dense-q distribution; ma13's G2/G3/G4/G6 gaps and a154's consecutive-draw/correction bonuses are carried into the interface delta and correction/continuation controls.

## 2. What was built

Files: `d255.cpp`, `bind.py`, `v_interface_delta.hpp`, `v_state_interface.patch`, `run.sh`, `inputs.sha256`, `PLAN.md`, `REPORT.md`, plus generated `results.txt`, `timing.txt`, `refusal.txt`, `manifest.sha256`.

- **Direct D228 integration:** `d255.cpp` includes the pinned `fork_journal.hpp` and calls `hm::fork::run_fork_transaction` for the one-fork arm. A single-chain counterpart (`run_chain_transaction`, using the same D228 ring/record journal, private comp slices, position-span page snapshot and promotion primitives) models the two-choice arm's two independent transactions and their aborted loser. The whole-page rival is D228's COW rival (two child copies of every span page in the reclaimed comp-save region, then winner-record promotion).
- **Direct D229 integration:** `d255.cpp` includes the pinned `d229.cpp` source witness with its `main` renamed and uses its `build_plan`, `build_serial_indices`, `attention_index_pred`, `visible_ids`, `replay_impl`, BF16/RoPE/softmax/window-pack arithmetic and `HeadsLayout`. It was not reimplemented.
- **State-derived bank:** prefix window Vecs are expanded from the actual parent ring bytes at V's 528 B offsets; shared compressed rows below p0 are expanded from actual parent page payload records (356 B); root/private/current-position records use D228's exact `page_record_bytes` with branch-specific rows; tree rows come from D228 `row_bytes`. Row tags are position-based so a committed row read from state ring is bit-identical to the same row generated in the tree bank.
- **Target draws and paths:** one deterministic target draw per visited tree row from head 0 of the exact D229 replay at layer 2 (`source=0`, ratio 2); mismatch emits a correction, EOS stops inclusively, leaf match emits a bonus. Full 24-head `HeadsLayout` parity is separately checked at layers 2/20/0 (plus heads=16 at layer2). Ordinary serial steps build their bank from the evolving state's ring/pages and must match both the committed path and the tree serial reference bits.
- **Matrix:** p0=127,128; histories 0,1,2 (all executed); winners A/B; reject first/middle/last; full accept/bonus; early EOS (hist=0/p0=127 found by deterministic scan); cancel `kept=0`; accepted branch followed by two continuations; stale page/journal injection; sibling/position/loser mutations.
- **Cost:** D228 logical counters plus real `steady_clock` timings for every scenario and a 64-iteration interleaved fork/COW probe per representative case (all iterations included, no discarded warmup; clone baseline also measured). Process cost and peak RSS from `/usr/bin/time`.

## 3. Exactness and comparison results

`results.txt` ends `CHECKS total=97 failures=0`. `timeout`-free complete production run: ~3.6-3.9 s internal/process elapsed, peak RSS ~98 MiB (observed 97,620 KiB; exact final values in `timing.txt`).

### Attention parity (state-derived bank)

20 configurations, 0 mismatches: 2 p0 × 3 histories × 3 layers (2/20/0) × 7 rows × 24 heads = 168 head-replays/config; plus heads=16 for p0=127/128 at layer2. Each row matched visible key sequence, denominator FP bits, peak bits, BF16 output and packed bytes against the serial reference. Bank geometry matched D229:

| p0 | layer | tree n / tree_start / width | shared / private comp | tree bank bytes |
|---:|---:|---|---:|---:|
| 127 | 2 | 200 / 193 / 198 | 64 / 2 | 204,800 |
| 127 | 20 | 268 / 261 / 262 | 128 / 6 | 274,432 |
| 127 | 0 | 134 / 127 / 134 | 0 / 0 | 137,216 |
| 128 | 2 | 202 / 195 / 198 | 64 / 4 | 206,848 |
| 128 | 20 | 269 / 262 / 263 | 129 / 6 | 275,456 |
| 128 | 0 | 134 / 127 / 134 | 0 / 0 | 137,216 |

### BF16 attention-bank bytes (rows × 512 BF16 = rows × 1024 B)

Per-step working set, not the ordinary serial token-by-token path's total:

| p0 | layer | serial branch rows / bytes | two-choice rows / bytes | one-fork rows / bytes | COW state copy bytes |
|---:|---:|---:|---:|---:|---:|
| 127 | 2 | 196 / 200,704 | 201 / 205,824 | 200 / 204,800 | 455,680 |
| 127 | 20 | 262 / 268,288 | 269 / 275,456 | 268 / 274,432 | 455,680 |
| 127 | 0 | 131 / 134,144 | 135 / 138,240 | 134 / 137,216 | 455,680 |
| 128 | 2 | 197 / 201,728 | 203 / 207,872 | 202 / 206,848 | 227,840 |
| 128 | 20 | 263 / 269,312 | 270 / 276,480 | 269 / 275,456 | 227,840 |
| 128 | 0 | 131 / 134,144 | 135 / 138,240 | 134 / 137,216 | 227,840 |

One fork saves exactly one projected tree row and 1,024 BF16 bytes per layer versus strongest two-choice (shared root); COW uses the same attention bank but copies whole pages into reclaimed scratch. Serial's one branch has fewer bank rows than the 7-row tree, but pays one bank/step per committed token rather than amortizing a branch.

### 54-scenario matrix (all `result=EXACT`)

| outcome | count |
|---|---:|
| reject_first (correction) | 12 |
| reject_middle (correction) | 11 |
| reject_last (correction) | 11 |
| full_accept (bonus + 2 continuations) | 10 |
| early_eos (root/intermediate, inclusive stop) | 3 |
| eos_bonus (leaf EOS) | 1 |
| cancel_abort (kept=0 rollback) | 6 |

Correction cases total 34; every terminal correction matched the serial target draw and differed from the rejected proposal. Every scenario compared all committed IDs (combined initial + continuation) across serial, two-choice, one-fork and COW, exact state diff and final SHA-256 state digest; all equal. Accepted branches (full_accept, non-EOS) ran two further independent continuation steps per arm and matched IDs/digests. `EARLY_EOS_FIXTURE hist=0 p0=127` (early stop at depth1, kept=2, terminal EOS=1) was produced naturally by the frozen fixture, not special-cased. Multiple histories produced distinct first committed IDs.

Example accepted-branch scenario `p127_h1_wA_m4`: `ids=[51,61,35,29,6,18]`, `cont=[6,18]`, rows projected/verified/traversed `serial:6/6/6,two:10/10/7,fork:9/9/6,cow:9/9/6`, digest `99aaa1f0...d544`. Totals across all 54 scenarios: projected/verified rows `serial:217,two:532,fork:478,cow:478`; traversed rows `serial:217,two:265,fork:217,cow:217` (continuations included; cancel scenarios project 7/8/0 fork/two/serial rows with traversed=0, counting aborted work).

### State counters and whole-copy comparison (54 scenarios total)

- Fork `moved_bytes=24,561,096` vs COW `61,134,756` (**40.17% of COW; 2.49x lower**), COW whole-page copies `18,455,040 B` (`copyB`), two-choice two-transaction moved bytes `47,990,844`.
- Every individual scenario had fork moved bytes below COW; representative `full_accept_p127` fork 423,760 vs COW 1,332,984; `full_accept_p128` 428,028 vs 880,504; `reject_first_p127` 472,696 vs 1,379,784; `cancel_p127` 437,864 vs 1,344,952. Counters include aborted/loser evaluation, restoration and promotion; COW copies are counted read+write in moved bytes.
- **Launch trade-off exposed:** aggregate `fork_launches=120` vs `cow_launches=96` (`two_launches=258`). Fork preallocates the whole position-span page set and records table stores for allocations/releases, so cases with uncommitted span pages issue more table-store launches than COW, which only ensures pages for committed rows. Byte savings do not imply lower launch count.

### Real CPU scatter cost (host wall time, not device timing)

Scenario timings include prep, bank build, attention, state transactions, digests/checks, continuations and cleanup; no warmup is discarded. `TIME_PROBE` runs 64 interleaved iterations per case including parent clone, journal/restore/promotion, checks and state destruction; clone median ~55-66 µs is common to both and dominates the ~133-175 µs fork / ~136-190 µs COW transaction medians observed across production passes (noisy host; exact final per-case numbers are in `timing.txt`):

| case | fork moved vs COW | fork median advantage |
|---|---|---:|
| full_accept p127 | 423,760 vs 1,332,984 | 0-5% |
| full_accept p128 | 428,028 vs 880,504 | 0-3% |
| reject_first p127 | 472,696 vs 1,379,784 | 0-3% |
| reject_middle p127 | 467,780 vs 1,371,664 | 0-5% |
| reject_last p128 | 450,572 vs 898,776 | 0-2% |
| early_eos p127 | 467,780 vs 1,371,664 | 0-4% |
| cancel p127 | 437,864 vs 1,344,952 | 0-6% |

Real CPU transaction time is only ~0-6% lower (within host noise on some cases), not proportional to the 2.5-3.3x moved-byte cut, because cloning/zero-initializing the 2.7 MiB ring, checks and state destruction dominate at this tiny 1+2x3 shape and whole-page memcpy is fast; single-pass aggregate medians were ~0.45-0.50 ms for both arms. Exact final timings are in `timing.txt`; no inference speed claim follows.

## 4. Mutations, negative controls, rollback and interface checks (all detected)

- **Sibling visibility:** chain mask 0xffff changed all 7 rows and 7 token draws; poisoning branch A changed only A's 3 rows (3/3), left B and root bit-identical (3/3, 1/1); poisoning B symmetric.
- **Moved position:** query positions `p0+row` instead of `p0+depth` mismatched 5 rows and changed 5 token draws.
- **Loser restore:** D228 wrong restore offset (`control_offset_no_common`) on reject_middle gave 120 ring-slice mismatches; explicit loser-B ring restore into the committed state changed state digest and the next continuation's replay bits.
- **Stale page/journal injection:** poisoned free-page payloads + workspace bytes were ignored (exact digest equal); stale per-step journal map reuse gave 120 ring-slice mismatches then clean reset exact; missing page1 masked group64 as `-1` (C=64) and matched serial; injecting zero/stale group64 rows changed 4 rows.
- **Rollback:** cancel `kept=0` restored parent with page1 released (alloc=1/release=1) and prefix invariants true; p0=128 kept=1 kept newly allocated page1 (alloc=1/release=0); every matrix scenario checked D228 eval/final prefix invariants.
- **SHA-256 self-test:** `abc` digest matched `ba7816bf...15ad` (state digests use this implementation).
- **Executable refusal and delta:** `--v-refuse` exits 3 with 7 source-grounded blockers (not a pass for shape issuance). Ancestor masks `[0x01,0x03,0x05,0x0b,0x15,0x2b,0x55]` pack into 56 of the existing 64 ABI bits (`0x552b150b050301`) and round-trip exactly. `v_state_interface.patch` applies with `-F0` to private copies of V (adds `runtime/src/fork_state_interface.hpp`, documents the packed-mask ABI convention, adds D229's tree+packed-pages guard); pinned V untouched.

Current-V blockers include: linear `abs_pos==slot.pos+j` in `valid_spec_batch` (`engine.cpp:1589`) and `forward_execute` (`forward.cpp:2826`); only 64 mask bits in `StepPlan`/`hm_step_batch_t`; position-indexed shared verify bank with `pa.tree=nullptr` (`forward.cpp:1330-1364`); row-indexed journal/row-prefix rollback (`forward.cpp:3239-3285`); `spec_valid_rows(0)=1`; tree+packed-pages sibling ambiguity (`hip/attention.hip:380-392`). The packed 8-bit/row convention is exact for the 7-row shape (masks ≤0x55); general 16-row trees need a wider ABI field.

## 5. Gaps and limits

CPU source witness only: D229 logical arithmetic models the `attention_heads<32>` ordering and four-wave/HeadsLayout dots, not WMMA silicon rounding; no HIP build/device/model/weights; synthetic tokens/words; token draws from head 0 are deterministic fixture law, not a sampled distribution proof; strongest two-choice is the defined independent-branch baseline, not dense-q distribution; cancel is an explicit zero-commit transaction; no multi-fork or larger hybrid shapes (D228 caps R≤16); no speed claim from CPU order. The timing margin is small and clone-dominated; launch count is higher for fork in these cases. `v_state_interface.patch` is an interface delta, not full V wiring or compiled HIP proof.

## 6. Integration and named next test for coordinator A

Carry forward: (1) D228 first-touch ring journal + private comp parity + record journal + position-span pages + slot-granular scatter; (2) D229 ordered causal indices with trailing masked siblings, per-row 16-bit ancestor masks, tree rows last at `tree_start=n-7`, branch-private compressed rows at p0 parity; (3) state-derived BF16 bank mapping; (4) packed 8-bit/row masks into the existing 64 ABI bits for the 7-row shape (and widen for general trees); (5) tree+packed-pages rejection guard. Named next test: after coordinator review and wiring of the interface delta into a separate hardware change, run matched single-fork 1+2x3 steps on target devices comparing full ring/comp/page/token state, committed IDs and BF16 bank bytes against serial and two-choice, then gate TTFT/decode/prefill plus greedy and `temp>0` sampled parity; do not deploy this host witness as a V implementation or speed claim.

## 7. Reproduce, artifacts, scanners, cleanup

Command: `cd work/d255 && bash run.sh` (re-execs under `flock -x .../limits/4 taskset -c 4`, verifies inputs + five Q manifests, generates `pins.hpp` from read-only V, compiles with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, checks patch `-F0` dry-run, runs witness, requires refusal exit 3, re-verifies inputs/manifests, removes build dir, writes manifest). Exact G++ 16.2.1 and Clang 23.1.8 (ASan+UBSan, leak detection on, halt on error) runs passed; sanitizer results were byte-identical to release and max RSS 399,244 KiB (~390 MiB), no sanitizer report; production peak RSS ~98 MiB. `results.txt` is deterministic (two consecutive release runs and sanitizer output byte-identical). No temporary build/sanitizer binaries remain.

Key SHA-256 hashes: `d255.cpp=ee769e404ab2bcb16e7282b6a63add3e8430b1d0545cc15d682b5c25df872cf3`, `bind.py=bf249d2069af924f5ef4d8239d7e99cf7883480546bf992bc2637281be93a0f7`, `v_interface_delta.hpp=b000f67194fbdd2cb10a0ebca79b1d11efe557a801a9cae4bb150c43dc63239c`, `v_state_interface.patch=92561c6b4e88c12305e041bfe6a6082a47b2ca775f27046b1c33656c94b3cc12`, `inputs.sha256=88bc249c32f873d9e092db82b5d6c781d6a63d34a9d0437aa84f2d6279eaa82d`, `results.txt=e543a36db55d49960696de6dc95c4701b595e20f64cf6912c2c5192de945aa71` (manifest pins final timing/refusal/report hashes).

Scanners: `ml_redflag_scan.py` 9 hits — 2 HIGH `rm -rf` in `run.sh` (temporary `mktemp` build dir + `__pycache__`, justified/owned scratch cleanup); 7 CHECK SEED hits are deterministic synthetic fixture seed derivations, all histories/seeds executed and reported, justified. `perf_redflag_scan.py` 45 hits — all host test-harness `printf`/`cerr` output (plus `bind.py` generated-header print), no engine/kernel hot path; justified false positives. `find_litter.py` on source/artifact files: 0 candidates. No temp scripts, servers, containers, or external state remain; pinned inputs untouched.
