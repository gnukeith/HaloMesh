# PLAN d255 — join one-fork journal and exact causal visibility at V state offsets

Assignment D255, core/lock 4, work dir `work/d255` only. Inputs: `Q=review/cycle/compare-v1/{d228,d229,ma13,d197,a154}`
and read-only `V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
At outset all five Q directories and V exist; `sha256sum -c --quiet manifest.sha256` passed for
d228, d229, ma13, d197 and a154 (exit 0). Archived `inputs.sha256` files referenced by their own
`run.sh` are absent for d197/d228/d229/ma13/a154; the archived manifests pin every present file.
No required source is missing and no other workspace was accessed. Dev CPU only, one job, no
network/device/model/HIP/Cargo/upstream execution, no tracked edits or commits.

## Decision this study serves

Can D228's exact one-fork state transaction and D229's exact position-aware tree attention be
joined into one executable witness at the real eligible `1+2x3` shape (7 rows, one fork into two
length-3 branches) and p0=127/128, with committed IDs, state digests and BF16 bank bytes matching
serial and a strongest two-choice alternative, and with real CPU scatter cost (including rejected
and aborted work) measured against D228's whole-page COW baseline?

Definitions fixed before coding to avoid ambiguity:
- `serial`: ordinary one-row-per-committed-token append; rows carry the committed path's branch
  identity so synthetic row bytes are comparable to D228's own serial oracle.
- `strongest two-choice`: two independent exact branch chains sharing read-only prefix/private
  compressed rows, but duplicating the root row (8 projected rows; D229's "two independent serial
  branches" counter, 201 bank rows vs tree 200 at p0=127/layer2). Both chain transactions run; the
  loser is aborted work.
- `one fork`: one shared root + two length-3 branches, 7 projected rows, D228 first-touch journal,
  private child comp slices, position-span pages/record journal and slot-granular winner scatter.
- `whole-copy baseline`: D228's whole-page COW rival (two child copies of every span page in the
  reclaimed comp-save region, then winner record promotion).

## Real V source constraints read (production offsets/interfaces)

- Geometry/page/window/journal/comp offsets: V `runtime_internal.hpp:292-308` and D228 header
  (`kSpecSnapWinBytes=2,703,360`, `kJournalBytes=12,165,120`, `kSpecSnapCompSaveOff=18,456,576`,
  `kSpecSnapBytes=25,534,464`, page 113,920 B/320 records/356 B record).
- D229 exact predicate/arithmetic/witness: `hm_attention` tree mask is `uint16_t[M]`, tree rows
  <=16, `m<=16`, positions absolute, per-row independent `attention_heads<32` blocks
  (`include/halomesh_kernels.h:308-327`, `hip/attention.hip:380-410`, `hip/pages.hpp:56-65`).
- Current V cannot issue this shape end-to-end: `valid_spec_batch` enforces
  `row.abs_pos == slot.pos+j` and chain drafts (`engine.cpp:1568-1595`), `forward_execute` enforces
  `plan.rows[k].abs_pos == run.p0+k-i` (`forward.cpp:2815-2829`), plan builder emits linear rows
  (`engine.cpp:1888-1902`), the shared verify bank is position-indexed with `pa.tree=nullptr`
  (`forward.cpp:1330-1364`), ABI/StepPlan carries only 64 mask bits (`halomesh_engine.h:62-80`,
  `runtime_internal.hpp:845-859`) while the kernel interface needs per-row `uint16_t` masks, and
  V state rollback is row-indexed/row-prefix (`forward.cpp:3239-3285`). Tree + packed pages also
  share one record per absolute position (`d229.patch` guard). Therefore the executable must
  refuse the current-V issue path, and this study supplies a minimal interface delta.

## Hypothesis and counterargument

Hypothesis: using state-derived KV bytes for the D229 bank (parent ring + parent page records +
D228 row/record generators) and driving the D228 fork decision from D229 tree attention yields
bit-exact committed IDs/state against serial and two-choice, detects sibling/moved-position/loser
mutations, and puts D228's record-journal path below whole-page COW in measured CPU scatter time
and moved bytes after counting aborted/rejected work. Counterargument: D228 row/record generation
uses a branch tag, so a naive ordinary branch-0 serial arm would not be state-identical; the
serial oracle must carry the same committed path branch identity (as D228 itself does). Also the
host attention bank and token law are synthetic; no sampled-law or device claim follows.

## Falsifier (minimal disproof)

Any one kills the result: (a) any committed ID or continuation ID differs between serial,
two-choice, one-fork or COW on a tested 1+2x3 outcome; (b) any full state digest/byte diff differs,
including prefix ring/page records, page table or comp state; (c) sibling poison/chain-mask changes
the other branch or fails to change the poison-owning branch; (d) moved-position or loser-restore
mutation is not detected; (e) stale page/journal injection is not ignored by the clean path or not
detected by its mutant; (f) COW is not exact or fork scatter cost is not lower than COW on matched
cases; (g) current V issue refusal does not fire/exit nonzero; (h) any legal 7-row requested shape
is silently altered to pass.

## Work to build (all under work/d255)

1. `d255.cpp` + `bind.py` + generated build-local `pins.hpp`: include D228 header directly and
   include D229 `d229.cpp` source witness (main renamed) so predicate/arithmetic are the supplied
   witness, not a reimplementation. Build a state-derived bank for the tree plan: prefix window
   rows read from the real parent ring at V's 528 B offsets; shared compressed rows below p0 read
   from real parent page records; root/private/current-position records generated with D228's
   exact 356 B record formulas; tree rows from D228 row_bytes; Vecs deterministically expanded
   from those bytes. Token draws use head 0 of the exact D229 replay (layer 2); full 24-head
   HeadsLayout parity is checked separately for layers 2/20/0, p0=127/128, multiple histories.
2. Scenario matrix: p0=127,128; histories 0,1,2 plus a deterministic searched early-EOS history;
   winner A and B; reject first/middle/last (correction token must match serial target draw),
   full accept/bonus, early EOS at root or intermediate, cancel/kept=0 rollback, stale page/journal
   injection, and accepted branch followed by two continuation steps. Compare committed IDs,
   SHA-256 state digests, exact state diffs, attention BF16 bank bytes, projected/verified/traversed
   rows, D228 byte/copy/launch counters and COW page-copy bytes.
3. Real CPU cost: measure every scenario's whole arm work with `steady_clock` (parent/plan prep,
   bank builds, attention replay, D228 transaction/COW/chain transactions including aborted rows,
   digest/check work and continuation/cleanup; first run included, no discarded warmup). Print
   deterministic correctness to `results.txt` and nondeterministic per-case/total timings plus
   `/usr/bin/time` process cost to `timing.txt`.
4. Mutation controls: chain-mask/sibling visibility, duplicated sibling poison isolation, moved
   query position (`p0+row` vs `p0+depth`), D228 wrong-offset rollback and explicit loser-row
   restore into committed state, stale per-step map reuse and missing/stale page record injection.
5. Minimal V interface delta + executable refusal: `v_interface_delta.hpp` defines the 7-row
   interface (including exact 8-bit-per-row packing of 7 ancestor masks into the existing 64 ABI
   bits; 49 bits used, unpacked to `uint16_t[7]` for `hm_attention`), and `v_state_interface.patch`
   carries the minimal source delta to plan rows, validation, tree bank call and state transaction
   routing. `d255 --v-refuse` must print blockers and exit 3 when current V cannot issue the shape.
6. `run.sh`, `inputs.sha256`, manifests, `REPORT.md`, `refusal.txt`. Verify inputs before/after,
   compile/run under `flock -x .../limits/4 taskset -c 4` with required flags, remove build dir,
   run redflag/litter scans and record all hits/justifications.

## Exactness, limits, retention

Exactness is CPU-source witness only: D229's logical scalar/HeadsLayout replay is not WMMA
silicon rounding; no HIP build/device execution; synthetic tokens/words only; token draws from
head 0 are not a sampled distribution proof. No GPU inference or speed claim from CPU order.
`strongest two-choice` is the defined independent-branch baseline, not a re-run of ma13's dense-q
distribution. All inputs stay read-only; fallback is V unchanged. Next decision for coordinator A:
review the packed-mask interface delta and, only if accepted, wire the tree bank builder and
D228 transaction into a separate reviewed hardware change with matched device tests.
