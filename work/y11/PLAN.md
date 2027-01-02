# PLAN.md - y11 (DSpine2 Pass-1 host merge row-skip)

Assignment: independent minimal CPU-only DSpine2 optimization. Core 5, one job, 800 MiB.
[Local workflow details omitted.]

## 1. Current full path and cost (read from source, not assumed)

Pass-1 in `dspine2_draft_batch` (`runtime/src/dspine2.cpp`):

| step | line | what | changeable? |
|---|---|---|---|
| head projection + local top-k | 1752-1756 | device | no |
| D2H of `rows*k` ids+vals into `dspine2_pkt_local_pin` | 1758-1762 | device->host | **no** (frozen) |
| `allgather_equal_bytes` 3x `per_rank_bytes` | 1790 -> 52 | RDMA wire | **no** (frozen) |
| host memcpy pkt_all -> `dspine2_rank_ids`/`dspine2_rank_vals` | 56-63 | host copy, 24*n bytes | candidate |
| `dspine2_merge_topk(... rows ...)` over **all** `rows = bs*8` | 64 | host merge | candidate |

`rows = batch.rows() = bs * kDspine2Rows = bs * 8` (runtime_internal.hpp:72,810).
`k = kDspine2Pass1TopK = 1024` (runtime_internal.hpp:83).
Per merged row the merge performs exactly `3 * k = 3072` candidate visits
(`for rank<3 { for i<k }`, early `break` only when an id >= 2^31 is seen, which is
unreachable for ids < kVocab), plus a 2048-bucket histogram and `k_out` unpacked stores.

## 2. Work to remove

Rows are addressed `(b*kDspine2Block + j) * k_cand`, so `j = row % 8` is the draft depth.
Every Pass-1 consumer reads only `j < max_count`, where
`max_count = max_b batch.slots[b].count` (dspine2.cpp:1745-1746):

* C1 `dspine2_pass1_prefix_lengths` - `j < batch.slots[b].count <= max_count` (dspine2.cpp:1808, 397-420)
* C2 slot-0 selection - `j == 0` (dspine2.cpp:1850-1851)
* C3 tail candidate packing - `1 <= j < eff_max_count <= max_count` (dspine2.cpp:1938)

So `(8 - max_count) * bs` rows are merged and never observed. Remove them, and remove the
secondary `dspine2_rank_ids`/`dspine2_rank_vals` staging by reading the gather result
in place with the native `per_rank_bytes` rank stride.

Not touched: wire layout, D2H transfer, device work, validation, sync, RNG, semantics,
rank preflight, `dspine2_merge_topk`'s existing signature behaviour and callers.

## 3. Assumptions

A1 `max_count >= 1` - `Dspine2Batch::add` rejects `count == 0` (runtime_internal.hpp:812).
A2 `target_k[b] <= batch.slots[b].count` - initialised to it, and the sampled path replaces it
   with `agreed_k[b]` validated `1 <= agreed_k[b] <= batch.slots[b].count` (dspine2.cpp:1806-1827).
A3 The merge is pure host work; no collective follows it that depends on merged bytes other
   than `dspine2_agree_error_and_payload` on values derived from observed rows only.
A4 `std::vector<uint8_t>::data()` is at least 4-byte aligned and `per_rank_bytes` is a
   multiple of 8; guarded at runtime, fail fast, no fallback.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: host merge work drops by the factor `8 / max_count` on the Pass-1 critical path,
plus 24*n bytes of host memcpy deleted. This is **not** a speed claim: the fraction of step
time spent in this host merge is unmeasured here, and no hardware or HIP run is authorised.

Counterargument: for `max_count == 8` the saving is exactly zero, and for a full 8-deep batch
the change is pure overhead (one extra guard). The win only exists when the batch-wide max
depth is small, which is the low-speculation case. Do not extrapolate.

## 5. Minimal disproof

Extract the real patched `dspine2_merge_topk` + `dspine2_merge_topk_gathered` from the
patched `dspine2.cpp` (byte-identical, checksummed) into a CPU-only harness, and prove:
(a) every row with `j < max_count` is bit-identical to the full path, including -0.0f sign
    bits and boundary-tie losers; (b) skipped rows are never written and never observed, even
when pre-poisoned with UINT32_MAX / NaN / +-inf / -0.0f; (c) op counts.

## 6. Exactness

Bit-exact, no arithmetic added or reordered. `pack_key`/`unpack_key` untouched, so signed
zero, ties and the unordered boundary rule are unchanged. Release FP semantics
(`-fno-fast-math -ffp-contract=off`) as in the project.

## 7. Independent validation

Permanent regression tests added to `runtime/tests/test_runtime.cpp` (real linked code).
Bounded CPU harness with mutation controls: baseline must pass, 4 mutants must fail.

## 8. Future isolated hardware protocol

Not authorised here. If ever pursued: run both paths on one node under `taskset`, same
pinned revision, same batch shape, compare step time and bit-identical merged rows. That is
out of scope for this task.

## 9. Retention and fallback experiment

Keep if all parity + non-observation + mutation gates pass; otherwise revert. Fallback
experiment: a variant that writes sentinels into skipped rows is *rejected* here because it
adds up to `(8-max_count)*bs*1024*8` bytes of writes and enlarges the diff; the poisoning
test is the control that makes the no-write choice safe.
