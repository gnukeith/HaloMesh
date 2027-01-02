# PLAN d228: fork journal in native C++ at actual V snapshot offsets

Assignment D228, core 7, work dir `work/d228` (isolated checkout only). Inputs: Q/d197,
Q/ma13, Q/a154, V = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
At outset all four inputs were present and `sha256sum -c --quiet manifest.sha256` passed
for d197, ma13 and a154 (exit 0); V source files were readable. No other workspace was
inspected. Dev CPU only, one job, lock 7, no network/device/model/HIP/Cargo/commits/
engine edits. Source is read only; never execute upstream code.

## Decision

Can D197's Python one-fork/two-children state transaction be replaced by a small native
C++ helper that uses V's actual `spec_snap` offsets and is bit-exact against a serial
append oracle on V's legal hybrid shapes (`R = 1 + C + 2S <= 16`), while preserving
byte/copy/launch counts and all negative controls?

## Actual V layout used (source-grounded)

- Geometry (`runtime_internal.hpp:40,45,110,123,124,130,136,137,190,292-305`,
  `include/halomesh_kernels.h:245-262`): 40 layers, 128-token window, 528 B/window row,
  576 spec batch rows, 512 max drafts, 513 single-sequence spec rows, 256 slots,
  512 KV dim, 576 comp rows, 8192-entry page table, 16 legal hybrid rows
  (`kDspine2HybridMaxRows`, `runtime_internal.hpp:86`).
- Page record: 128-token logical page, 320 records/page, 288 B latent + 68 B key =
  356 B/record at offsets `i*288` and `92160+i*68`, physical page 113,920 B; full-rate
  source 3 at record `192 + pos%128`, half-rate sources 0..2 at `64*s + (pos/2)%64`
  (`hip/pages.hpp:11-12,77-90`, `hip/cache.hip:15-50`).
- `spec_snap` (`runtime_internal.hpp:292-308`, `workspace.cpp:141`):
  `kSpecSnapWinBytes = 40*128*528 = 2,703,360`; `kJournalBytes = 40*576*528 =
  12,165,120` at offset 0 with `[layer][576][528]`; per-plan-slot comp snapshot at
  `kJournalBytes + slot_index*24,576`; `kSpecSnapCompSaveOff =
  align256(12,165,120 + 256*24,576) = 18,456,576`; `kSpecSnapBytes = 25,534,464`.
- New-path reuse inside `spec_snap` (D197): ring first-touch journal uses
  `[layer][576][528]` rows 0..S-1; private child parity slices use two 24,576 B blocks
  at `18,980,864`; compressed-page scratch (record journal or whole-page rival) uses the
  reclaimed comp-save region `[18,456,576, 18,980,864)` (524,288 B). All offsets are
  compile-time checked and bounded.
- `k_compress_step` final state is the last row of each parity (`runtime_ops.hip:812-846`);
  literal update is compared with last-row-per-parity slices over rows 0..8 and starts
  0,1,125,127.

## Shape caps and unsupported cases

- Supported helper shapes: one fork into two chains, trunk `T=C+1 >=1`, suffix `S>=1`,
  `R = 1+C+2S <= 16` (`kDspine2HybridMaxRows`), and `p0+C+S < HM_CONTEXT_MAX` with the
  position-span page inside the 8192-entry table.
- First cap exercises: `C=0`, `S=1,2,3` -> `R=1+2*1/2/3 = 3,5,7`.
- Full legal-shape sweep: every `(C,S)` with `S>=1` and `R<=16`; boundary `R=16`
  representatives include `(C=1,S=7)` and `(C=13,S=1)`. `R=17` is rejected.
- Unsupported larger D197 shapes are deliberately not run as supported states:
  `S=127, C=0` (`R=255`) exceeds hybrid cap 16 but fits single-sequence 513;
  `S=287, C=0` (`R=575`) exceeds both hybrid 16 and single-sequence 513 while fitting
  multi-sequence 576. The boundary checker reports those distinct statuses and tests
  assert no state transaction is claimed for them.

## Components to build (smallest runtime-compatible helper)

1. `fork_journal.hpp`: constants/offsets with `static_assert`s, synthetic word generators
   matching D197, state/page pool, V-offset workspace and ring/record maps, serial-path
   write primitive, `run_fork_transaction` (first-touch ring slot journal, private comp
   parity slices, position-span page handling, committed-record journal/restore, precise
   winner scatter/restore, page allocation/invalidation), and shape-cap checker.
2. `test_fork_journal.cpp`: serial oracle, whole-page copy rival (two child page copies in
   reclaimed scratch; committed path writes to main pages), unsafe V row-order and
   abs-position-corrected controls, modified-byte witnesses, outcomes, negative controls,
   count/byte/launch accounting, internal complete-run timing.
3. `run.sh`: binds input hashes before/after, compiles with required C++20 release flags on
   lock/core 7, runs the executable under the same lock/core with file/core limits, writes
   deterministic `results.txt` and non-deterministic `timing.txt`, removes build output,
   writes `manifest.sha256`.

## Falsifier (minimal disproof)

On `p0=200, C=1, S=4`, full bonus/accept for either winner, any of the following kills the
claim: (a) final state differs from serial append oracle in ring bytes, comp_state, page
table/entries, live page payload, Engram history, tokens, counters or EOS/finished;
(b) common-prefix live ring slot or prefix page record bytes change; (c) first-touch
journal entry equals sibling bytes instead of pre-step bytes, or promotion leaks a
loser's row/record; (d) COW rival is not bit-exact while paying whole-page copies; or
(e) unsafe row-order control does not fail. A shape-cap disproof is any legal `R<=16`
shape rejected, or `R=17`/`S=127`/`S=287` accepted as supported. A witness disproof is
missing/incorrect modified bytes at the named journal, ring, comp or page offsets.

## Test matrix

- Constants/offsets and compression-state equivalence (D197 A0-A13).
- Cap order: `R=3,5,7` (`1+2*1/2/3`) full miss / partial / bonus / EOS / cancel for both
  winners; legal shape sweep to `R=16`; unsupported `R=17`, `S=127`, `S=287` rejected
  with distinct reasons.
- Page seams `p0=126,127,128` and ring wrap (`p0+pos` crossing 128; plus non-seam
  `p0=200`), outcomes full miss (`kept=T`), partial (`T+1`, `T+S-1`), bonus/full
  (`T+S`), trunk EOS, suffix EOS, trunk-mid reject, cancel/all-lost (`kept=0`), both
  winners. Policy `eos_id=0` disables termination; nonzero EOS must be last committed emit.
- Whole-page copy rival runs the same representative matrix and must be exact; counts
  reported alongside new path and unsafe row-order control.
- Unsafe row-order and abs-position-corrected V controls run on every matrix state;
  mismatches are recorded, not hidden.
- Modified-byte witnesses: pre-step vs sibling journal bytes; winner vs loser ring bytes;
  uncommitted suffix record restore vs parent; untouched prefix ring/page/comp bytes;
  committed comp parity slice and page record equal serial oracle and differ from parent;
  exact journal/page/comp scratch offsets within `spec_snap`.
- Negative controls: sibling overwrite journal witness, stale per-step map reuse with
  poisoned journal bytes, wrong restore offset ignoring C corrupting common trunk/prefix,
  V `spec_valid_rows` floor=1 advancing `processed` with zero emitted, row-span page
  over-count/OOB sweep for `R=16`, dirty-workspace three-step reuse.

## Cost, timing and evidence

- Counters count every modeled state-path read/write byte, D2D copy, whole-page copy
  (source read + destination write), page allocation/release, and ring/comp/page-table
  launch. `moved_bytes = write_bytes + read_bytes`; launch and copy counts separate.
  D197 base expected counts are cross-checked as literals for `p0=200,C=1,S=4`.
- Elapsed time is one complete process run: build parents, all matrix/control runs,
  checks, cleanup and unfavorable cases; no warmup, no excluded work. Per-section times
  are reported only as harness cost. No inference or GPU speed claim is made; L1 math +
  L2 simulation + L3 host prototype only.
- Conditional whole-step gain if exposed fraction `f` and state-path speedup `s` with
  added overhead `h` is `1/(1-f+f/s+h)`; `f`, device `s` and `h` are unmeasured here.
  GPU integration and native arithmetic parity remain later work.

## Retention and fallback

Keep V and all inputs untouched. Implement only under `work/d228`. If exactness,
common-prefix preservation, or cap rejection fails, report the failing witness and
counts; do not wire anything into runtime or claim larger-case support. Fallback is V
unchanged; next consumer is coordinator A for review and later GPU integration.
