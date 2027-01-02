# X08 — one extra frozen alternative row in the production verify row planner

Lane: correctness / decode. Evidence level **L2 (host prototype)**. No hardware, no
[Local workflow details omitted.]
All writes under work/x08. The worktree source is untouched (git status shows only
the untracked work/).

Inputs read, read-only: ../reference-v8/kernels, cycle/d92, cycle/y02,
cycle/y05, cycle/{review policy,frontier.md,brief.md}. Nothing else.

## 1. What was built

An isolated, opt-in production patch that adds **one** extra row to the real verify row
planner, carrying a frozen alternative token at the same absolute position as the primary
leaf, plus the ancestry and attention selection that make that row exact.

patch/x08_leaf_fork.patch (723 lines, applies cleanly with `patch -p1` against pristine
reference-v8/kernels) touches six files:

| File | Change |
|---|---|
| runtime/src/spec_leaf_fork.hpp (new) | gate word, layout, planner/validator API, ancestry selector, tree mask, walk, commit map, cross-slot consistency, device-gap ledger |
| runtime/src/spec_leaf_fork.cpp (new) | host implementation; no HIP include, no device call |
| runtime/src/runtime_internal.hpp | SeqState::pending_alt_token / pending_alt_valid (the proposer-side freeze slot) |
| runtime/src/engine.cpp | #include, the opt-in branch in step_plan_build, fork-aware valid_spec_batch |
| runtime/src/forward.cpp | #include, explicit fail-closed guard in forward_execute |
| runtime/CMakeLists.txt | the new TU added to SOURCES |

**No existing function is modified.** Every new symbol is additive; production call sites are
new gated branches. There is no new ABI field and no new wire word:

* the alternative token rides the **existing** per-row journal word
  plan.spec_drafts[row_base + V - 1] (engine.cpp:1581 already keys row j to journal word
  base + j - 1);
* the opt-in gate rides the **existing, currently dead** tree_mask_lo/hi words
  (halomesh_engine.h:70, serialised at engine.cpp:1513, parsed at engine.cpp:1610, read
  nowhere else in v8) plus batch.flags bit 2, which the ABI already documents as
  "tree mask valid".

Shape, a pure function of (start_pos, V) and never of tokens or target output:

    rows 0 .. V-1   unchanged production rows, abs_pos = start_pos + k, flags = 1u|2u
    row  V          alternative leaf, abs_pos = start_pos + V - 1  (== row V-1's position)
    fork row        V-2; its logits predict the contested position

Ancestry of row V: committed prefix below start_pos (untouched), plan rows 0 .. V-2
(all strictly below its own position), its own window KV in a tail bank slot, and its own
latent in a second tail slot. Its sibling row V-1 is never an ancestor.

## 2. The first real interface that prevents exact sibling exclusion

**hmrt::ops::shared_kv_index, runtime/src/runtime_internal.hpp:2316.**

It is a pure function of the query row's *absolute position*:

    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) return int32_t(lo - w_start + col);   // window keys, contiguous
    ...
    uint32_t available = cr ? (pos + 1) / cr : 0;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    return group < available ? unpacked[win_span + group] : -1;

Two rows at the same position therefore receive an identical key list, and the bank they
index has exactly one window row per absolute position. hm_attention.tree can mask a key
that exists, but it cannot supply the alternative row's own key. So exact exclusion is
blocked at the *selection* interface, before any mask question.

Immediately behind it, in the same function, is the second blocker: the compressed-group
term available = (pos + 1) / cr. On layers 20..39 compress_ratio is 1, so the group
covering the alternative position is already complete and is written from the **sibling's**
token. Dropping it (the first design) is not exact either, because a one-row decode forward
at the same position would select it. The patch therefore *redirects* rather than drops:
fork_key_index maps the alt_pos window column to tail_index and the alt_pos/cr
group to tail_group_index.

Both are exercised, not asserted. host/x08_replay.cpp compiles the real
ops::shared_kv_index, the real lfk::fork_key_index, and the real
hm::attention_index from hip/pages.hpp.

## 3. Differential result

Command (one job, core 11, 800 MiB address space, 16 MiB file cap):

    bash work/x08/host/run.sh

| Run | Checks | Failures | Verdict |
|---|---|---|---|
| clean | 14437 | 0 | PASS |
| --mutant=1 (alternative row resolved by the unmodified selector, sibling visible) | 14437 | 48 | FAIL |

The mutant run is the discriminating control: swapping only the alternative row's selector
back to ops::shared_kv_index breaks 48 checks, including
"alt row must not see the sibling's window KV",
"sibling exclusion must change the alt row's key set", and
"alt row must resolve its own window KV". The suite is not decorative.

What the clean run establishes, using actual production code:

1. **Gate.** gate_enabled rejects a zero word, a wrong magic, reserved bits, a non-zero
   tree_mask_hi, and more than one extra row. Gate word for depth 3 is 0x0000013a.
2. **Fail-closed.** validate_fork accepts a well-formed greedy request and rejects each of:
   sampled verify, V+1 > 16, wrong fork depth, out-of-vocabulary token, alternative equal
   to the primary leaf, context overflow, odd alternative position, prefix capture inside
   the run, exhausted output budget. plan_fork then returns DeviceIncomplete because
   DeviceGaps::complete() is false.
3. **Default untouched.** Rows 0 .. V-1 from materialize_rows are memcmp-identical to
   an independent mirror of engine.cpp:1880-1896, for V in {2, 3, 6, 15}.
4. **Selection.** For cr in {0, 1, 2} and V in {2, 4, 9}: no key falls outside pa.n; no
   production row resolves a tail key; the alternative row resolves its own window KV, and
   on cr=1 layers its own latent; the alternative row never sees content derived from the
   sibling token; p.n - p.tree_start == 2, inside the kernel's limit of 16; m <= 16.
   A tail-injection control shows the mask hides a leaked tail key that is visible without it.
5. **Per-outcome equivalence.** 1152 cases over 12 shapes. Trunk and primary-leaf contexts
   are identical to the production pass (5781 context comparisons). On the alternative
   branch the alternative row's context equals the context a one-row decode forward builds
   for the same token at the same position. Emitted tokens match the production
   greedy_commit_count path up to the contested depth, and the extra token equals the
   leaf bonus at that depth. commit_map verifies on every case.
6. **Cross-session collision.** fork_plan_consistent accepts a good two-slot plan and
   rejects: slot 1's alternative token written into slot 0's journal word, a mislabelled
   alternative row, two slots on one sequence, an interleaved row layout, an alternative
   row off the leaf position, a second extra row, an alternative equal to the primary.
   Corrupting slot 0's journal leaves slot 1 consistent, so there is no cross-talk.
7. **Cost accounting.** The extra row adds 409,600 B of per-layer BF16 allreduce plus
   517,120 B of FP32 head logits = 926,720 B, charged in full on every step, taken or not.

## 4. Material possibility of sharing target work, and what it is not

Per step, one pass of V+1 rows versus the unmodified V rows:

| Outcome | Production emits | Fork emits | Rows | Passes |
|---|---|---|---|---|
| primary branch (all drafts accepted) | V | V | +1 | 1 -> 1 |
| alternative branch | V-1 | V | +1 | 1 -> 1, and the next decode pass is saved |
| contested-depth mismatch (neither) | V-1 | V-1 | +1 | 1 -> 1 |
| earlier mismatch at row r | r+1 | r+1 | +1 | 1 -> 1 |

The saving is **one full target pass per alternative-branch step, at a cost of one extra row
on every step**. The falsifiable condition is

> P(alt) x (cost of one decode pass) > (cost of one extra row).

Active weight bytes per pass are **not** derivable from the sources supplied here (they need
the model manifest), so no ratio and no speedup is claimed. P(alt) is unknown for any real
model; the replay's p_alt = 0.05 is a synthetic world parameter and says nothing about
DeepSeek-V4.1-Flash.

**This is not a 3x lever, and no assumption makes it one.** One extra row can convert a
V-1-token step into a V-token step, i.e. at most +1 token on the fraction of steps
where the alternative is taken. A sustained 3x decode gain would need roughly two thirds of
all steps to gain at least two tokens each. That is unreachable with one row and reachable
only by widening the fan-out, which multiplies rows and destroys the row-cost advantage. The
mechanism is incremental by construction; its value is that it is exact and nearly free, not
that it is large.

## 5. Every implementation gap for end-to-end exactness

The patch is host-side complete and device-side refused. plan_fork returns
DeviceIncomplete while any of these is outstanding, and forward_execute returns
HM_ENGINE_E_PROTOCOL for any fork plan, so nothing incomplete can be enabled even by an
explicit opt-in. The gaps, with anchors:

1. **Ring excludes the alternative row.** do_attention_layer (forward.cpp:1140-1160)
   derives w_start, w_end = p0 + cnt - 1, win_span and gcount from the run's row
   count. With the extra row, w_end would be one position too far and
   ops::window_ring_update(ring, packed_qkv + r0, p0, cnt) would write the alternative row
   at position p0 + V, corrupting the ring. The run must pass ring_rows = V to the ring,
   the window span, the compressor count and the page packer.
2. **Bank tail slots.** ops::attention_kv_build_direct /
   ops::ring_update_and_shared_indices must append the alternative row's packed window KV at
   total_width and its latent at total_width + 1, and pa.n must become
   tail_group_index + 1.
3. **Fork selector in the kernels.** k_shared_kv_indices (runtime_ops.hip:915) and
   k_ring_update_and_shared_indices (runtime_ops.hip:1370) must call fork_key_index for
   the alternative row. fork_key_index is already __host__ __device__.
4. **Tree mask plumbed.** The three non-multi call sites set pa.tree = nullptr
   (forward.cpp:1357, 1404, 1446) and the multi path never sets it. The shared-bank path must
   set pa.tree and pa.tree_start. m <= 16 and n - tree_start <= 16 are already
   satisfied by construction.
5. **Compressor and pages exclude the alternative row.** gcount,
   ops::compression_step, ops::spec_comp_save and hm_kv_pack_pages must skip row V.
   The alternative position is required to be **even**, so its cr=2 pair is still open and no
   group is written for it; that restriction can be lifted only once a branch-local
   compressor pair exists.
6. **Keep-set rollback.** forward_execute (forward.cpp:3220+) rolls back a contiguous
   prefix: window_restore_span(..., p0, valid_rows, count - valid_rows, run.row0),
   a valid_rows-row compressor replay, SpecPages::rollback, eng_hist_rollback,
   save_predecessor(run.row0, valid_rows). CommitMap already states the exact
   ring_restore_start, ring_restore_rows, ring_restore_packed, replay_rows and
   predecessor_row; the call sites must consume them instead of valid_rows.
7. **Alternative commit write-back.** If the alternative branch is committed, ring row
   V-1 currently holds the sibling's KV and the alt_pos group holds the sibling's latent.
   Both must be rewritten from the alternative row before s->processed advances.
8. **Fork head walk.** greedy_verify_picks (forward.cpp:527) compares out[r] with
   plan.spec_drafts[r] for every r + 1 < rows, which would compare the primary leaf's
   bonus against the alternative token. It must be replaced by walk_two_leaf.
9. **Proposer freeze.** Nothing fills SeqState::pending_alt_token /
   pending_alt_valid. The drafter must freeze the alternative in the same pass that freezes
   pending_drafts, from its own candidate set, before any target output exists. y02's
   "riskiest draft position" scan is the natural source; this lane does not touch spec.cpp.
10. **Multi-sequence path.** do_attention_layer's multi branch builds one bank across
    slots. A fork plan must be refused there, or the tail slots must be per-run.
11. **Uncompiled call sites.** engine.cpp and forward.cpp include hip/hip_runtime.h.
    No HIP build was permitted here, so those two TUs are **not compile-verified**. The new TU
    and runtime_internal.hpp are compile-verified with
    -std=c++20 -Wall -Wextra -Werror.

## 6. Four-dimensional contract

* **TTFT** — unchanged. The patch touches no Token-0 path, no prefill path, no prefix path.
* **Decode tok/s** — unchanged by default (gate off). When enabled, one extra row per verify
  step; no speed measured, none claimed.
* **Cold prefill tok/s** — unchanged; prefill slots are refused by valid_spec_batch.
* **Exact lossless parity** — greedy only. validate_fork refuses temperature > 0, because
  a token-match walk over a fork needs a joint proposal distribution over both branch
  children and per-child acceptance would not be exact. Weights, precision, positions and
  rollback are untouched.

Outcome classes kept separate: this lane covers **greedy verify only**. Sampled verify,
ordinary generation, repetitive editing and task completion are out of scope and unaddressed;
no claim is made about them.

[Local workflow details omitted.]

The mechanism is model-agnostic given a causal decoder with a paged KV cache and a window
plus compressed-group key layout: the only model-specific constants are kWindow,
compress_ratio and kIndexTopK. It does not apply to encoders, to bidirectional
attention, or to any sampler that needs a joint proposal over branch children.

**Smallest next implementation:** in ops::attention_kv_build_direct, take an extra
ring_rows argument, append the alternative row's packed window KV at total_width, and
switch k_shared_kv_indices to fork_key_index for that row. That is enough to make the
device path read-exact for the window keys; everything else in section 5 can then be closed
one item at a time, each with its own differential.

## 8. Limitations

* L2 only. No hardware, no timing, no tok/s, no measured bandwidth.
* engine.cpp / forward.cpp call sites are uncompiled (no HIP build permitted).
* The replay's target model is synthetic; its outcome mix (51 primary / 21 alternative /
  648 contested mismatch / 432 early mismatch over 1152 cases) is a property of the chosen
  world parameters, not of any real model.
* P(alt) and the active weight bytes per pass are unknown; the break-even is stated as a
  condition, not a number.
[Local workflow details omitted.]
  produces no approval, and nothing may be merged or deployed.

## 9. Artifacts (paths relative to work/x08)

| Path | sha256 |
|---|---|
| PLAN.md | eba2cb8ded289f6b09c9b5b6ee01fbba3b645fbd64dc078c498cfbc6397cf5c8 |
| patch/x08_leaf_fork.patch | 07ade8777af5247970934f80640b3edf16eb44bc021ae968e8005668a7681132 |
| host/x08_replay.cpp | 58788ee6dfb82f311cb0a32bb8337fb3c73f7a15d02020f4c960db0d0f9774fe |
| host/run.sh | 7bf15a1855587d8f1d9df8425dfbee1fad5519b2f9913d0d521147828dd954da |
| host/run.txt | d32bcb265aabc6d9f91dc593fa16dbbcaf6766c3ffa8a13545a7b0271ead0a03 |
| host/run_mutant.txt | d37a07400b22360e80e653a79257f2e442ed226d9cf7c906f8ae2994d96b8525 |
| scratch/kernels/runtime/src/spec_leaf_fork.hpp | a59c4919e931baa3c6a8c13d91d29fb902c70ff8f36f2f7662114f3469828860 |
| scratch/kernels/runtime/src/spec_leaf_fork.cpp | 77dbeccdaf9689188ff984f4717f73cec0802ddec5ddd7fa34cf126ff41fe1d1 |

scratch/kernels is a private patched copy of ../reference-v8/kernels; the supplied input
is unmodified. Rebuild and rerun with: bash work/x08/host/run.sh