# Concrete delta proposal against `reference-v8/kernels/runtime/src/dspine2.cpp`

Status: unbuilt, unapplied proposal only. No HIP build or original-source edit was
performed, per the assignment. This is the delta that matches the CPU differential in
`dspine2_decision_proto.cpp`; it must not be deployed or treated as verified on device
until it is built on the dev machine, run through the exact parity tests below, and
independently reviewed.

## 1. Qualification and dispatch

In `dspine2_draft_batch`, after `min_cum_prob` and `target_k` are computed, the tail loop
at `dspine2.cpp:1968-2079` should take an alternate branch only when:

- greedy and `min_cum_prob == 0.0` (this is the non-default
  `HALOMESH_DSPINE2_MIN_CUM_PROB=0` configuration), or
- sampled and every sequence in the batch has `sp.top_k == 1`.

All unqualified batches keep the existing `F32HostReduction` allreduce,
`dspine2_select_token`, and `dspine2_agree_error_and_payload` path unchanged. No
silent fallback is allowed inside the qualified branch: a sampled non-finite
rank-owned valid score returns `HM_ENGINE_E_HIP` through status consensus instead of
emitting a partial sparse Q.

The branch still runs the existing per-depth tail computation

- `ops::dspine2_tail_step_act`,
- the `tail_down_proj` reduction,
- `ops::dspine2_tail_rms_align`,

so the autoregressive tail hidden state is unchanged. It replaces only the candidate
scoring/select/agreement block (`dspine2.cpp:1995-2075`) and does not touch Pass-1
allgather (`1787-1792`), slot-0 selection, spine hops, or model weights.

## 2. Wire payload

Use a fixed 92-byte inline exchange (`HM_RDMA_INLINE_MAX_BYTES == 96`):

| bytes | field |
|---:|---|
| 0..3 | `uint32_t status` (little endian) |
| 4..67 | 16 raw FP32 candidate scores (owner score, 4 bytes each) |
| 68..87 | 16 x 10-bit candidate slots packed little-endian |
| 88..89 | `uint16_t active_mask` |
| 90..91 | `uint16_t valid_mask` |

Port the pack/unpack bit layout and validation rules from
`dspine2_decision_proto.cpp` (`encode_candidate_payload`, `decode_candidate_payload`).
A naive 6-byte score+slot record plus status is 100 bytes at `bs=16` and must not be
used.

Each record valid bit means this rank has a finite owned candidate for that sequence.
`score` is the raw owner FP32 score, and `slot` is the candidate index in the shared
Pass-1 candidate array (0..1023). Ownership is checked against the sender rank's
`head_off..head_off+head_rows` shard; no weights or replicated head rows are added.

## 3. New helpers in `dspine2.cpp`

Add helpers equivalent to these prototype functions, using the existing Engine fields:

```cpp
constexpr size_t kDspine2OnePickBytes = 92u;
constexpr size_t kDspine2OnePickScoresOff = 4u;
constexpr size_t kDspine2OnePickSlotsOff = 68u;
constexpr size_t kDspine2OnePickActiveOff = 88u;
constexpr size_t kDspine2OnePickValidOff = 90u;
static_assert(kDspine2OnePickBytes <= HM_RDMA_INLINE_MAX_BYTES);

struct Dspine2OnePickRecord {
    float score = 0.0f;
    uint16_t slot = 0;
    bool valid = false;
    bool active = false;
};
struct Dspine2OnePickPayload {
    uint32_t status = HM_ENGINE_OK;
    Dspine2OnePickRecord rec[kDspine2Slots]{};
};
```

`dspine2_one_pick_qualified(e, batch, greedy, min_cum_prob)` returns true only for the
two qualifications in section 1.

`dspine2_one_pick_depth(...)` receives the existing `step_ids`, `step_scores`, the host
batch metadata (`bs`, `k_cand=1024`, `target_k`, `ran_mask=active_mask`, `depth`), and
finds the local winner for each processed sequence on each rank:

- Skip `id >= kVocab` (invalid ID) before reading the score.
- Skip any ID outside this rank's `head_off..head_off+head_rows` range.
- Greedy: skip non-finite scores; compare higher FP32 score, ties by lower global ID.
- Sampled `top_k == 1`: compute `inv_t = 1.0 / double(max(temperature, 1e-5f))` and
  compare higher `double(score) * inv_t`, ties by lower candidate slot. This reproduces
  `build_distribution`'s comparator for one-hot output, including `temperature=+inf`
  (`inv_t == 0`, all keys equal, earliest slot wins). If a valid owned score is
  non-finite, set local status `HM_ENGINE_E_HIP` and fail closed; do not include it in
  the valid mask.

Build the 92-byte local payload, then call the existing inline exchange directly:

```cpp
hm_rdma_inline_exchange_t ex{};
ex.length = uint32_t(kDspine2OnePickBytes);
std::memcpy(ex.local, local_wire, kDspine2OnePickBytes);
auto st = exchange_inline(e, ex, 0);
if (st != HM_ENGINE_OK) return st;
```

Do not call `F32HostReduction::begin` on this branch, so no RDMA collective slot is
acquired or skipped. Assemble peer payloads using
`e.fabric.peer_link[peer_rank]`, never by assuming the `ex.peer` array is in rank order.

Combine on every rank:

- Sort the three 32-bit status codes ascending and return the first nonzero code, matching
  `dspine2_agree_error_and_payload`.
- Validate every valid record: slot `< k_cand`, candidate ID `< kVocab`, ID owned by the
  sending rank, finite score, and equal active bits across ranks. Reject malformed
  records with `HM_ENGINE_E_PROTOCOL`.
- Validate the owner rank's active mask (owner rank 0 for greedy, `depth % 3` for sampled)
  against `allowed = ran_mask & (depth+1 < target_k[b])`; reject extra bits.
- Combine local winners across ranks:
  - greedy: higher score, ties lower global token ID;
  - sampled: higher `double(score) * inv_t`, ties lower candidate slot.
- If a processed sequence has no finite winner, return `HM_ENGINE_E_HIP`.
- For sampled, reconstruct `SeqState::SparseQRow` exactly: iterate shared candidate slots
  `0..k_cand-1`, skip IDs `>= kVocab`, keep IDs in candidate order, write `probs[i] = 1.0`
  only for the winning slot and `0.0` for every other valid slot. `count` is the number
  of valid IDs. This matches the one-hot `build_distribution` output bitwise.
- Commit `pending_drafts[depth]`, `pending_draft_count = depth + 1`,
  `pending_q_deterministic = greedy`, and `active_mask = agreed_active` only after all
  validation succeeds. No RNG draw is needed for one-hot sampling; the source's local RNG
  state is not persistent.

## 4. Local score readback in the qualified branch

The minimal delta reuses existing storage and adds no weights:

- If `compact_cand`, call `ops::dspine2_cand_score_shard_compact` with
  `scores_out = e.dspine2_cand_vals` (device) using the already-built
  `step_compact_off/cnt` entries; otherwise call `ops::dspine2_cand_score_shard` with
  `scores_out = e.dspine2_cand_vals` as the existing non-compact fallback does.
- Copy `bs * k_cand * sizeof(float)` bytes from `e.dspine2_cand_vals` to the existing
  pinned host buffer `e.dspine2_step_scores_pin` with one async D2H copy and one
  `sync_producer` wait. Host then scans its owned slots and builds the local payload.
- The host scan is `O(bs * k_cand)`; a later device-local winner kernel can reduce the
  readback to `8 * bs` bytes per depth. That fusion is required for the smallest-batch
  net-gain case and is a separate hardware-verified change.

No new allocation is needed for this minimal delta; `e.dspine2_cand_vals` and
`e.dspine2_step_scores_pin` already exist with capacity for `bs<=16, k_cand<=1024`.
`e.dspine2_step_ids_pin` already holds the shared candidate IDs for every depth.

## 5. Unqualified path retained

For all other inputs, the existing code in `dspine2.cpp` remains authoritative:

- greedy with `min_cum_prob > 0` (including the default `0.30f`);
- sampled with any sequence `top_k != 1`;
- batches with `bs > kDspine2Slots`, `k_cand` outside `1..1024`, malformed candidate IDs,
  or an unverified precondition.

The default greedy path must retain candidate-order sequential `exp` summation because
rank-block summation changes `out_prob` and can flip the `cum_prob < min_cum_prob` stop
at an adverse threshold (demonstrated in the CPU negative control).
