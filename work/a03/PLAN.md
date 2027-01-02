# A03 plan — exact target selections without projecting or exchanging every verification row

Lane: A03 (CPU 2). Scope: the target head and the speculative verification row path in
`../reference-v8` (proposed v8 kernels + runtime). Read-only inputs: `brief.md`,
`../reference-v8`, and `upstream/{DeepInfer,atlas,exllamav3}`. No network, no hardware,
[Local workflow details omitted.]

## 1. Current full path and cost (from source, not from assumption)

Verification step for one speculative slot, `kernels/runtime/src/forward.cpp`:

1. `HeadRows::build` collects every emitting row (all V rows of a verify slot,
   V = min(K+1, kSpecMaxRows, ctx_rem, out_rem); the learned-draft path caps K at
   kMaxDraftBlock = 8, so V <= 9).
2. `HeadProjection::prepare/load` projects the whole head tile at once:
   `linear_bf16_to_f32(e, x_norm, e.w.head, current.count, e.index_logits)`.
   The head is vocab-sharded: `head_rows` = 43104 of `kVocab` = 129280, `kHidden` = 5120.
3. Selection depends on mode (`spec_verify_mode`):
   - Greedy: `logits_local_argmax` per row, then `inline_pick_batch`
     (kPickBytes = 6 B/row) and `greedy_commit_count` short-circuits at the first
     mismatch. Every row is still projected and every pick still exchanged.
   - One-hot / single row: `verify_one_hot` walks rows in order and breaks at the
     first mismatch, but `projection.sample` re-projects whenever the row leaves the
     cached chunk.
   - Lossless, unfiltered q (temp>0, top_k=0, top_p>=1) with sharded q:
     `verify_sharded_unfiltered_batch` keeps everything on device and exchanges only
     softmax stats, residual sums and picked tokens. **No row is gathered.**
   - Lossless, everything else (top-k / top-p, dense or sparse q):
     `gather_full_logits_batch` moves g rows (g = min(want-r0, avail,
     kMaxBatchLogitsRows = 20)) of 129280 FP32 to the host, then per row
     `build_distribution` (full vocab, double) + accept test + full-vocab residual +
     `sample_distribution`. With `use_cyclic_spec_verify` each rank owns every third
     row and only 8 B/row of decisions are exchanged, but the allgather still moves
     every row of the chunk.
4. `spec_valid_rows` then rolls back KV / window / journal / engram state for the
   invalidated successors.

So today the head is projected once per step for all V rows, and the sampled filtered
path additionally moves and host-processes every row of the chunk, including rows that
a rejection at row 0 invalidates.

## 2. Work to remove

- W1: rows after the first rejection (projection + exchange + host work).
- W2: full-row exchange for filtered sampled verification.
- W3: host O(kVocab) work per verification row.

## 3. Assumptions I will test, not assume

- A1: the head GEMM's per-row arithmetic is independent of the tile row count. Source
  says it is not obviously so: `dense_rows<M>` selects the final reduction tree from
  `M > 8`, `dense_scalar` (Mode A) uses a rotating accumulator, and `launch_prefill`
  switches to the WMMA tile family for m >= 17. This is the gate.
- A2: skipping invalidated successors cannot change the surviving prefix. The per-row
  RNG is seeded from `(seed, step_id, seq_id, emitted+r)`, i.e. position-indexed, so it
  should hold — must be demonstrated, not asserted.
- A3: chunking trades weight touches for rows. The head weight is read once per tile
  regardless of row count, so a smaller tile is a *loss* in weight traffic.

## 4. Conditional end-to-end opportunity

If A1 holds for m <= 16 (the solo / low-concurrency regime), deferred elimination is
bit-exact and removes W1's exchange and host work. It does not remove weight traffic.
At the 8-session target concurrency the head tile is ~72 rows (m >= 17), where A1 is
not established, so the opportunity is conditional on a hardware A/B.

## 5. Minimal disproof

- D1: if `sum_wave` and the `shfl_xor` tree are not bit-identical, m<=8 vs m>=9 changes
  logits and deferred projection is unsafe everywhere.
- D2: if a WMMA-style k-blocking changes the selection at realistic logit gaps, the
  m>=17 family is unsafe.
- D3: if the deferred emitted sequence differs from the ordinary one on any gate case,
  deferral is not exact.

## 6. Exactness

Every gate is a bit-level comparison of emitted token sequences against the ordinary
path, over: greedy hard ties, near ties, top-k, top-p, top-k+top-p, unfiltered,
rejection at row 0 / mid / last, all-accept, EOS inside the draft, max_tokens clamp, and
invalidated successors. A proposal-only shortcut is included specifically so it can be
rejected and never counted as target-head elimination.

## 7. Independent validation

Self-checks inside the prototype: (a) the `build_distribution` transliteration must
agree with an independent brute-force reference and with its own full-sort fallback;
(b) the two reduction trees are compared on random 32-lane float vectors, not on one
example; (c) all strategy comparisons are randomized over many seeds.

## 8. Future isolated hardware protocol

A/B the head tile at m in {1,2,4,8,9,16,17,32,72} on identical x and identical head
weights, dump raw FP32 logits for a fixed column set, compare bitwise. That single test
decides A1 for the whole lane. No cluster change, no deployment.

## 9. Retention and fallback experiment

Keep the ordinary path as the fallback. The prototype prints a per-strategy verdict so a
rejected strategy stays rejected in the record.

## 10. What I will not claim

- No simulated count will be reported as hardware speed.
- Any saving that comes from skipping the target head (trusting the draft) is a
  proposal-only shortcut, not target-head elimination, and is reported as a
  counterexample.
- Device-side (float32) and host-side (double) selections are already different
  contracts in v8; I will measure that fork rather than call it a bug or a win.