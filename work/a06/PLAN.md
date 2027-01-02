# A06 plan — reusable target state after partial speculative rejection

[Local workflow details omitted.]
no targets. Output under `work/a06/`. Evidence level ceiling: L1 (math) / L2 (simulation).

## 1. Current full path and cost (traced in reference-v8)

One speculative verification step for one decode sequence, `count = V` rows
(`V-1` drafts plus one bonus row), `valid` rows committed:

1. `forward_execute` resolves drafts (`spec.cpp:1228`), then snapshots
   (`forward.cpp:2835-2852`): host page-table copy (`SpecPages`), host `eng_hist[3]`,
   and one 24,576 B device copy of `comp_state` per decode slot.
2. `target_layers` runs all `V` rows through all 40 layers. Inside the fused KV build,
   every row saves the ring value it is about to displace into the journal
   `[40][576][528]` (`runtime_ops.hip:1188-1222`, `1448-1460`). The ring is written for
   every row (single-run path) or only the last 128 rows (multi path).
3. Verification picks `valid = spec_valid_rows(V, emitted)` (`runtime_internal.hpp:1671`).
4. If `valid < V`: `window_restore_span` restores `min(V-valid,128)` ring rows
   (40 layers, 528 B each), `comp_state` is restored (24,576 B) and re-advanced with
   `compression_step` over `valid` rows (`forward.cpp:3242-3279`), pages are released
   and the device table patched, `eng_hist` is replayed on the host.
5. Drafter predecessor state (DSpine2 / DFly / DSpark seed) is saved **after** verification
   for exactly `valid` rows (`forward.cpp:3280-3292`, `3017-3320`). Nothing is saved for
   rejected rows, so there is no drafter rollback.

Cost per rejected step (K=3, `V=4`): ~85 KB journal writes, ~25 KB compressor snapshot,
up to ~127 KB ring restore, ~25 KB compressor restore, 3 compressor replay launches,
0-1 page-patch launches. No recomputation of any target row, hidden state or attention.

## 2. Work I intend to remove

Only two things in the whole path are *recomputed* rather than copied:

- `compression_step` replay of `valid` rows after restoring the snapshot.
- host `eng_hist` replay of `valid` rows.

The compressor "recurrent" state is not recurrent: `k_compress_step`
(`runtime_ops.hip:812-843`) writes only the **last two rows** into the two parity slots,
so post-commit state is a function of rows `valid-2` and `valid-1` alone. That makes the
snapshot, the restore and the replay all removable by an exact two-row commit write.
A second, larger structural saving is available in the ring: nothing inside a step reads
ring slots at positions `>= p0`, so the ring write can be deferred to after verification
and issued only for accepted rows, which removes the journal entirely.

## 3. Assumptions

- Constants and control flow as read in reference-v8 at the cited lines; `kWindow=128`,
  `kWindowBytes=528`, `kLayers=40`, `kKVDim=512`, `kSpecMaxRows=513`,
  `kSpecBatchRows=576`, `kPageTableStride=8192`, `HM_CONTEXT_MAX=1048576`.
- `valid >= 1` always (`spec_valid_rows` clamps), so journal row 0 is never restored.
- `valid_spec_batch` caps a multi verify batch at 576 rows, so the `kSpecCompMaxRows`
  guard on the compressor save never fires and `base == 0` for verify steps.
- Sparse-index reads are masked by `group < (pos+1)/cr` (`runtime_ops.hip:1040`), which
  is what keeps stale rejected latents unread.

## 4. Conditional end-to-end opportunity, and the counterargument

Opportunity: delete ~49 KB of compressor copies, 3 replay launches, the whole journal
(`V*40*528` B) and the ring restore (`<=128*40*528` B read plus write) per rejected step.

Counterargument: that is 1e-4 to 3e-3 of one decode step even at `K=512`, and the deferred
ring commit needs 40 x `min(V,128)` x 528 B of retained packed rows (2.7 MB worst case)
because `packed_qkv` is per-layer scratch. If the accounting confirms that ratio, the honest
verdict is *falsified as a performance lever*, and the value of the work is the exactness
statement plus a simpler rollback, not tok/s.

## 5. Minimal disproof

A differential state simulator: model the persistent per-sequence state (ring, host and
device page tables, page contents, three compressor registers, Engram history, drafter
predecessor state, token history) and run the same scripted steps through
(A) reference-v8 rollback, (T) transactional prefix commit, and
(C) an oracle that simply re-executes the step with `count = valid`.
If A or T differs from C in any case, the protocol is wrong. Mutants of both A and T must be
caught, otherwise the test proves nothing.

## 6. Exactness

All compared state is bit-exact in the model. No tolerance, no sampling, no re-quantization.
Sampled and greedy acceptance are both modelled, including EOS and `max_tokens` truncation.
The emitted token list is checked separately: accepted rows must emit exactly the drafts,
and the stopping row must emit the target's own prediction.

## 7. Independent validation

Read-only reviewers build their own blind test from this PLAN.md. I do not self-approve.
The simulator is a *model* of reference-v8, so A == C validates the model, not silicon.

## 8. Future isolated hardware protocol

Only if the accounting were favourable: (1) land the two-row compressor commit behind a
flag and A/B it on a dev machine with an interleaved gate; (2) land the deferred ring commit
with a 2.7 MB commit buffer and re-run the parity gate; (3) measure TTFT, decode, prefill and
parity together. None of that is authorized here.

## 9. Retention and fallback experiment

Keep the reference rollback as the fallback path. The transactional path must be selectable
and must be able to fall back without changing outputs. Retention: PLAN.md, the simulator,
its output, and REPORT.md stay in `work/a06/`; nothing is written outside it.
