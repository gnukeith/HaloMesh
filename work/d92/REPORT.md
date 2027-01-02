# D92 report: single-fork verification plan (production-facing)

## Result summary

- Level: **L3 host structural prototype** (not hardware speed; no GPU/HIP run).
- Delivered an extractable header grounded in reference-v8 production types and
  a host differential harness. **1590 PASS / 0 FAIL** over layout/validation,
  walk/commit-map controls, greedy+sampled single-step differential (14
  scenarios x 4 prompt positions x 2 modes), EOS/max_tokens controls, negative
  controls, multi-step streams, and cost accounting.
- Result: contiguous verification/masking is insufficient for siblings because
  `seq.pages`, `window_ring`, compressor parity state, `eng_hist`, and
  predecessor selection alias or assume contiguous rows. The single-fork plan
  fixes this with:
  1. an explicit shared trunk + two candidate continuations with fixed,
     shape-stable leaf rows/positions (`leaf_row`, `leaf_depth`, `leaf_pos`);
  2. per-row ancestor ranges (<=2 contiguous ranges) never including the
     sibling branch;
  3. branch-local COW KV overlays and compressor/engram shadows, per-plan-row
     router/drafter scratch, and `TokenHistory` untouched until commit;
  4. a `ForkCommitMap` selecting accepted depth-prefix rows, predecessor row,
     n-gram/engram replay tokens, compressor replay rows, ring restore subset
     and rejected-row dispositions.
- Measured host-model commit rate: greedy 120 tokens / 36 passes (3.33/pass),
  120 / 31 traversed fork decisions = **3.87**; sampled 57 / 18 passes
  (3.17/pass), 57 / 14 = **4.07**. Both exceed 1 commit per traversed branch
  decision on the modeled workloads.
- Negative findings preserved: naive mask-only shared storage, contiguous
  suffix rollback, compressor sibling pair mixing, eager n-gram history append,
  contiguous prefix `eng_hist` rollback, last-row predecessor save, forgotten
  overlay page release, and identical-branch double commit all fail and are
  detected; see Negative controls.
- Limitation / fail-closed: the token-match walk is exact for production
  `SpecVerifyMode::Greedy` and `OneHot`/sample-and-match (deterministic suffix
  or learned one-hot drafts). General q-distribution `Lossless` sampling at a
  fork needs a joint proposal distribution over branch children; per-child
  acceptance is not used. `single_fork_supports_sampling(sp, pending_deterministic)`
  returns false for that case; callers must keep the linear path.
- Nothing deployed, merged, approved or signed off. No compute nodes, Cargo,
  HIP builds, model weights, network, or service changes.

## Artifacts (relative to `work/d92/`)

- `PLAN.md` — pre-implementation plan.
- `single_fork_plan.hpp` — extractable single-fork planning header; includes
  `runtime_internal.hpp` and uses production `RowPlan`, `SeqState`,
  `SampleParams`, `SpecPages`, `journal_restore_count`, `spec_valid_rows`,
  `greedy_commit_count`, `verify_one_hot`, and geometry constants.
- `host_production_defs.cpp` — host definitions of production pure helpers
  residing in GPU TUs (`spec.cpp`/`forward.cpp`) needed to link the host
  differential; no engine source modified.
- `fork_differential.cpp` — host CPU differential harness and controls.

SHA-256:

```
a1bd04262d9f700b22c9e3622268ce7a65171a7027675e1444e9155b8e2f6cb3  PLAN.md
fa30a7110f9d7245525237afa53e7ed575e930606c535f0eda5253b3fdc12f83  single_fork_plan.hpp
0b498389a29365078984777b563ce1ea0cc2908cae041ca5777a8fb8113fa806  host_production_defs.cpp
7cde34132f3ea406cf938f3f5ac0e4ee13ebe033678737e0c98789dce0e3a4a2  fork_differential.cpp
```

(REPORT.md checksum is omitted here; source/header checksums above are the
reviewed artifacts.)

## Exact command and build/run environment

Reference tree read-only: `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
CPU 0 via `taskset -c 0`; `ulimit -f 16384`; GCC 16.2.1; no Cargo/HIP.

```sh
cd work/d92
REF=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
mkdir -p build
ulimit -f 16384
CXXFLAGS="-std=c++20 -O2 -ffunction-sections -fdata-sections -Wall -Wextra \
  -I$REF/include -I$REF/runtime/include -I$REF/transport/include \
  -I$REF/runtime/src -I$REF -I."
taskset -c 0 g++ $CXXFLAGS -c "$REF/runtime/src/math.cpp" -o build/math.o
taskset -c 0 g++ $CXXFLAGS -c host_production_defs.cpp -o build/host_defs.o
taskset -c 0 g++ $CXXFLAGS -c fork_differential.cpp -o build/fork_diff.o
taskset -c 0 g++ -O2 -Wl,--gc-sections build/math.o build/host_defs.o \
  build/fork_diff.o -o build/fork_diff
taskset -c 0 ./build/fork_diff
```

Observed: build clean (`-Wall -Wextra`), runtime ~0.8 s CPU, exit 0,
`1590 PASS`, `0 FAIL`; generated `build/` outputs were cleared after recording.

## Production grounding and inspected lines

Reference-v8 only (read-only):

- `runtime/src/runtime_internal.hpp`
  - constants: `kHidden=5120`, `kVocab=129280`, `kLayers=40`, `kKVDim=512`,
    `kExperts=384`, `kTopK=6`, `kWindow=128`, `kIndexTopK=512`,
    `kSpecMaxDrafts=512`, `kSpecMaxRows=513`, `kSpecBatchRows=576`,
    `kSpecCompMaxRows=576`, `kSpecSlots=HM_STEP_MAX_SLOTS=256`.
  - `TokenHistory` (469-487), `SeqState` (591-706: `processed`, `pages`,
    `eng_hist[3]`, `history`, `pending_drafts`, `pending_q_*`, `suffix_hit`,
    `dfly_prev_*`), `RowPlan` (824-833), `StepPlan` (845-868), `SlotMeta`
    (834-844), `MoeBucket` (1610-1621).
  - `SpecVerifyMode`/`spec_verify_mode`/`verify_one_hot`/`SpecVerifyPlan`/
    `greedy_commit_count`/`spec_valid_rows`/`eng_hist_*` declarations
    (1629-1708); `SpecPages` (1710-1730); `journal_restore_count` (1683-1687).
  - snapshot/workspace constants (292-309): `kSpecSnapWinBytes`,
    `kJournalBytes`, `kSpecSnapCompBytes`, `kSpecSnapCompSaveOff`,
    `kSpecSnapBytes`.
- `runtime/src/spec.cpp`: `TokenHistory::grow/append` and `ngram_draft`
  (944-998); `spec_greedy` (24); `spec_verify_mode/spec_verify_plan` (188-217);
  `plan_drafts` suffix n-gram path (1150-1170).
- `runtime/src/forward.cpp`: `moe_bucket_fill`/`moe_bucket_experts` (130-160);
  `TokenSink::emit` (2732-2760); `save_predecessor` last-row assumption
  (2247-2259); snapshot `SpecPages`/`comp_state` (2837-2848); eager compressor
  save/step and window ring journal (1080-1230, 2940-2950); verification and
  contiguous rollback/commit (3040-3306), including `greedy_commit_count`
  (3088), sampled `verify_one_row` (3125-3210), `valid_rows` rollback span
  (3240-3277), predecessor save (3282-3290), observe/processed/emit/clear
  (3293-3308); tree mask always `pa.tree=nullptr` (1357, 1404, 1446).
- `runtime/src/dspine2.cpp`: predecessor save last-row assumption
  (1228-1246) and batch tail save (1490-1501).
- `runtime/src/runtime_ops.hip`: `k_compress_step` (812-846), `k_compress_multi`
  (1095-1158), `k_window_temp`/`k_window_update`/`k_window_restore_span`
  (977-1014), declarations/wrappers `compression_step` (5216-5223),
  `window_build_temp`/`window_ring_update`/`window_restore_span`/`spec_comp_save`
  (5263-5286).
- `runtime/src/math.cpp`: `route_topk_ref` (92-123), `engram_comp_id`,
  `eng_hist_step`, `eng_hist_rollback` (689-704), `Rng`/distribution helpers.
- `include/halomesh_engine.h` (`hm_step_batch_t` tree_mask fields 69-71),
  `include/halomesh_kernels.h` (tree mask comment 310-319, `HM_PAGE_TOKENS=128`,
  `HM_WINDOW_BYTES=528`, `HM_KV_PAGE_BYTES=113920`, `HM_CONTEXT_MAX`),
  `hip/pages.hpp` (tree mask application 59-60), `hip/formats.hpp`
  (`hm::pool` 293-296).

Prior allowed inputs: `cycle/a02` (tree verify prototype demonstrated ancestor
ranges, depth-indexed ring journal, path commit, page/collision negative
controls and generic-tree complexity); `cycle/a06` (compressor rollback can
replay only last two rows; reference-v8 baseline still replays `valid_rows`);
`cycle/a72` (tree cost/shape interaction and full-vs-line bounds). This work
uses none of their code; it restricts to one fork and production types.

## Plan and commit/rollback map semantics

Layout order is fixed and shape-stable for `(p0, shared_len, lenA, lenB)`:

```
row 0                         anchor token at p0 (depth 0)
rows 1..shared_len            shared trunk tokens at p0+1..p0+shared_len
rows baseA..baseA+lenA-1      branch A tokens at p0+shared_len+1..+lenA
rows baseB..baseB+lenB-1      branch B tokens at p0+shared_len+1..+lenB
```

- `fork_row = shared_len` predicts the first branch token. `leaf_row`,
  `leaf_depth = shared_len+len`, `leaf_pos = p0+leaf_depth` are pure functions
  of the declared shape and never move with token values or target outcomes.
- Ancestor ranges: branch A rows attend `[0, r)` (trunk + earlier A);
  branch B rows attend `[0, fork_row+1)` plus `[baseB, r)`; sibling rows are
  never included and validation rejects injected sibling ranges.
- `walk_single_fork` matches production greedy/one-hot semantics: shared
  tokens are compared and committed in order; at the fork one branch token
  matches (identical first tokens choose canonical branch A, no double count);
  continuation tokens are compared within the chosen branch; leaf row emits
  the bonus token. Stops on mismatch (corrected token), EOS, or max_tokens.
- Kept input rows are always the contiguous depth prefix `0..valid_rows-1` of
  the accepted path; `valid_rows == emitted_count`. For branch B this is
  `[0, 1, ..., shared_len, baseB, ..., ...]`, not a layout row prefix.
- `ForkCommitMap` stores: per-row keep mask, keep rows, rollback rows,
  predecessor row/pos, emitted tokens, accepted branch, ngram/engram replay
  tokens and validity, compressor replay rows, eager-trunk ring restore rows,
  branch keep/reject counts.
- Isolation contract (`ForkIsolationContract`): KV uses branch COW overlays
  built from committed pages and own-path rows only; rejected overlays are
  released; TokenHistory is read-only during verification and appended only
  in commit emit order; eng_hist and comp_state use branch shadows and commit
  replay via keep rows; router rows are plan scratch and only the predecessor
  row feeds drafter state; drafter predecessor is `keep_rows[valid_rows-1]`.

## Host model assumptions / floating-point behavior

- Structural model: production dimensions/geometry and types, but KV payloads
  are deterministic 64-bit per-layer digests rather than GPU FP8/FP32 kernels;
  target logits are deterministic hashed candidates; router uses production
  `route_topk_ref` on synthetic logits with `kExperts=384`, `kTopK=6`,
  40 layers; `MoeBucket` counts unique expert loads.
- Compressor state has production shape `3 x 4 x kKVDim` and parity-slot
  update/pooling formula `hm::pool` (float `expf` softmax gates) at pair
  positions; host uses scalar `std::exp`/`std::max` deterministically. All
  paths execute the same binary/order for corresponding rows, so state
  comparisons are bit-exact (`comp_state` memcmp; ring/history arrays exact).
- No GPU kernel numerical parity, synchronization/launch timing, or hardware
  speed is claimed. Deterministic seeds only.
- Lifetime: overlay pages live from prepare until commit/rollback; commit
  adopts accepted branch COW pages and releases rejected/extra pages; scratch
  prepared structures do not alter committed SeqState. `TokenHistory` never
  mutated by prepare.

## Differential and control results

Harness sections (all PASS):
1. Plan layout/shape/validation/walk controls: valid plan rows=8, branch A
   leaf row5/pos131, branch B leaf row7/pos130; same shape with different
   tokens yields identical geometry; rejects bad token/leaf/ancestors/context/
   oversize/empty branch; full A/B accept, trunk/fork/mid-branch rejection,
   identical-token canonical commit and mismatch, EOS, max_tokens, linear
   equivalence descriptors.
2. Single-step differential: 14 scenarios x prompt lengths {126,127,128,130}
   x {greedy, sampled}; each compares fork vs unmodified linear path (eager
   `SpecPages` snapshot, window journal restore, compressor replay, `eng_hist`
   rollback, predecessor last kept row, production `greedy_commit_count` /
   `verify_one_hot`) and serial oracle; fork verification leaves committed
   state untouched; fork always matches linear/serial tokens and state; policy
   `observe` checked separately for width/censor edge cases.
3. EOS/max_tokens: forced EOS at emitted offsets 0..3 and max_tokens=2 match
   linear tokens/state; artifacts clean.
4. Negative controls (all detected):
   - mask-only shared page/ring sibling writes corrupt accepted KV (pos127
     digest mismatch, compare reason `window ring`);
   - contiguous suffix rollback when branch B accepted: fails (`eng_hist` and
     subsequent state);
   - compressor sibling pair mixing changes B-row pair digest
     (`10448213523260060305` vs `5239755139182806982`) and KV artifact detected;
   - minimal failing production example: `TokenHistory` append-only hash index
     cannot be rolled back by rewinding `end` (tokens/previous/latest diverge);
   - eager sibling TokenHistory append detected (`TokenHistory`);
   - `eng_hist` contiguous-prefix rollback detected (`eng_hist`);
   - `save_predecessor` last-row assumption leaks sibling B leaf to drafter
     (`drafter pos/valid`, topk differs);
   - contiguous replay/ring/comp/eng fault detected;
   - forgotten rejected-overlay release detected (`leaked live pages live=4
     used=2`);
   - identical-token double commit/append detected (`basic counters`).
5. Streams:
   - greedy 36 steps, prompt 240, processed 360, tokens 120, passes 36,
     reached_fork 31, branch A/B 12/14, commits/reached=3.87; fork matches
     serial token stream/state and per-step linear reference; artifacts clean.
   - sampled 18 steps, prompt 240, processed 297, tokens 57, passes 18,
     reached_fork 14, A/B=5/6, commits/reached=4.07; matches serial sampled
     stream/state and per-step linear reference.
6. Costs (representative s=2, lenA=3, lenB=2, p0=126, branch A accepted):
   - verification width fork V=8 vs linear-equivalent V=6 (E=6);
   - unique expert loads (40 layers x 384 experts, top6): fork 1160, linear
     987, pathA 987, pathB 883, separate-sum 1870; job rows 1920 vs 1440;
   - overlay scratch pages 4 x `HM_KV_PAGE_BYTES` (113,920) = 455,680 bytes
     (2 branches x 2 logical pages; base used 1, live after prepare 5, after
     commit 2);
   - production workspace: `kSpecSnapWinBytes=2,703,360`,
     `kJournalBytes=12,165,120`, `kSpecSnapCompBytes=24,576`,
     `kSpecSnapCompSaveOff=18,456,576`, `kSpecSnapBytes=25,534,464`
     (fits existing 25 MiB static assert; max fork rows 513 <= 576 batch);
   - rollback map: fork rejected rows=2, ring restore rows=0, comp replay
     rows=6, ngram prefix rows=6;
   - launch/sync rounds: not measured; host model counts rows/experts/pages
     only. Production would add branch overlay page COW/copies and attention
     mask-range plumbing, not extra target forward rounds.

## Commits per traversed branch decision and falsifiable 3x conditions

For shared acceptance `p` per token, fork coverage `q` (probability target next
token matches a candidate branch first token), branch continuation acceptance
`b` per token, branch length `L`, shared trunk length `s`:

```
E[commits/pass] = sum_{k=0..s} p^k + p^s * q * A
A = sum_{j=1..L-1} b^(j-1) + b^(L-1)
P(reach fork) = p^s
commits per traversed fork decision = E / p^s  (for p>0)
```

- `E > 1` iff `q*A > 0` when `s=0` (e.g. s=0,L=1: E=1+q>1 for q>0; s=2,
  p=.8, b=.8, q=.25 gives E=2.728). With `s>0`, accepted shared drafts can
  already push E>1 even if the fork misses (`q=0`): the fork adds cost without
  commits in that case.
- Cost proxy `C = V + lambda*U` using measured V/U: fork vs linear ratio
  `C_f/C_l` ranges 1.175 (expert-dominated, 1160/987) to 1.333 (row-dominated,
  8/6). For s=2, perfect branch continuation b=1, q_linear=0, p=.8, r=1.2
  requires `qA*3 + qB*2 > 0.762`; row-only s=0,L=1 requires
  `q_fork > 0.5 + 1.5*q_linear` (e.g. q_linear=.2 needs q_fork>.8, impossible
  if q_linear>=1/3). Unique expert union dedups shared-trunk loads (fork 1160
  vs two separate linear passes 1870), but fork still pays +173 expert loads
  and +2 rows over one linear path in this plan.
- **3x falsification:** single-fork max emitted tokens per pass is
  `s+max(L)+1` while verification width is `V=1+s+LA+LB`; hence max
  emitted/V < 1 under row-only cost. Single fork alone cannot deliver
  row-normalized 3x; it is an incremental decode refinement unless combined
  with larger multi-token acceptance per target row (longer verified blocks /
  better drafter), lower verification width (pruning/dedup) or lower
  expert/rollback cost. Any 3x claim must specify whether denominator is
  rows, unique expert loads, weight bytes, or wall time and measure the
  complete critical path.

## First failure / blockers / limitations

- General sampled-q `Lossless` fork verification is not implemented; fail
  closed via mode helper. A joint proposal distribution over both branch
  children is required (independent per-child q acceptance is wrong; a02
  documented TV failure).
- Host KV payloads are digests, not FP8/FP32 kernel math; router logits are
  synthetic. No GPU kernel/launch/sync measurement exists.
- Header is extractable but not wired into `runtime_internal.hpp`/`forward.cpp`
  (no in-place edits allowed); integration patch is the next step.
- Attention tree mask in production kernels is limited to `m<=16` and 16
  draft rows (`halomesh_kernels.h:310-319`); current plan validates production
  `kSpecMaxRows=513` bounds and encodes ranges in the header, so kernel wiring
  for wider plans would need multi-range gather support or a 16-row limit.
- Branch COW overlays duplicate trunk pages per branch (4 pages / 455,680
  bytes in the representative plan); optimizing with shared trunk pages and
  refcounts is future work.
- Adaptive policy fields are width-dependent (`observe(rows,valid_rows)`):
  fork vs linear can legitimately differ at rows<=1 or 2-row censor edge; the
  harness checks each path against production `observe` rules rather than
  forcing equality.
- No independent reviewer sign-off performed here (mandatory independent reviewer review
[Local workflow details omitted.]

[Local workflow details omitted.]

- Applicability: any speculative engine whose persistent sequence state has
  prefix-shared KV pages/window, n-gram history, ratio compressor, per-row
  router outputs and drafter predecessor can use the same plan/map contract:
  fixed single-fork layout + explicit ancestor ranges + branch-local state
  shadows + row-map commit/rollback. It does not depend on HaloMesh-specific
  kernels, but each model family must re-qualify its sampled modes and state
  classes.
- Smallest next implementation: in a separate approved worktree/patch, include
  `single_fork_plan.hpp` from `runtime_internal.hpp`; extend `StepPlan`/slot
  metadata for two branches in validators (relax contiguous draft check only
  for `spec_verify` single-fork), wire branch-local page/compressor/engram
  shadows and commit map into `forward.cpp`, and pass existing 16-row attention
  `pa.tree` mask for row key visibility only (never as storage isolation) for
  small trees, failing closed to unmodified linear path for general q-lossless
  sampling and >16 rows. Dev GPU test must compare exact greedy/one-hot parity,
  unique expert loads, rollback rows/bytes and complete critical path before
  any cluster consideration (pre-deploy gate, independent independent reviewer review).
- Retention/fallback: keep header + differential harness + controls in
  `work/d92/`; keep unmodified linear path as fallback and gate fork plan off
  until separately reviewed and hardware-qualified.
