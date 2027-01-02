# D213 plan — append each immutable layer-two latent group once

[Local workflow details omitted.]
target access, or tracked edits. Inputs are pinned cycle/pinned/c19 candidate
and compare-v1/a156 for the layer-two source/remat facts. Q = compare-v1.

## Decision

Build a minimal C++ host prototype of the layer-two append-only source bank and
compare it with C19 rematerialization for the split path at
`p0=405504, count=4096` and for cold growing lengths. Decide whether the
reusable bank interface preserves every selected BF16 bit, every error status,
ordered/duplicate index maps, guard bytes, rollback, generation and reset
semantics while replacing repeated layer-2 group unpack with one append.

## Falsifier

The append-only bank is rejected if any of these fail:

1. Any selected BF16 bit, index-map entry/order, device error word, or API
   status differs from C19 rematerialization for the same packed source/window
   bytes, including malformed latent scales (selected vs unselected), malformed
   window rows, missing pages, odd carry, chunk sizes 1/63/64/4096, and the
   golden split plan.
2. A stale generation, odd/misaligned neighbor, or rolled-back group is
   accepted and consumed instead of failing before consumption. A deliberately
   unguarded reader must fail these tests (negative control), and a one-bit
   mutation of a bank row must be detected.
3. Guard bytes or unrelated cache/scratch state are modified on append,
   rollback, generation/reset, failure, or page move.
4. Live payload bytes at 409600 tokens differ from the 210534400 B one-source
   estimate (204800 groups * (1024 BF16 + 4 map)), or peak live bytes in any
   tested shape exceed 650 MiB.
5. Any native unpack arithmetic (528-byte window FP8/E8M0 to BF16, 288-byte
   latent FP4/E4M3 to BF16, invalid marker/NaN handling) is approximated or
   changed relative to pinned c19 `runtime_ops.hip`.

## Method

- Source-bind c19 candidate `runtime/src/forward.cpp` split request/caller,
  `runtime/src/runtime_internal.hpp` `SplitKv`/`split_kv_plan`/`split_kv_index`/
  `LongKvBatch`, and `runtime/src/runtime_ops.hip` `unpack_window_row`,
  `unpack_latent_row`, `gather_latent`, `k_attn_kv_split_build` and
  `k_split_kv_indices` by SHA-256 manifest and line references.
- Implement exact host mirrors of the native arithmetic with
  `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
  -ffp-contract=off` and no suppressions.
- Model C19 rematerialization: per participating layer, unpack `win_span`
  window rows (528 B -> 512 BF16) and all `n_run` dense/overflow groups
  (288 B -> 512 BF16) into lane bank/tmp and build ordered indices.
- Model the bank: at layer 2 append only completed ratio-2 groups after the
  native pack step, page-aligned 64 groups/page with 1024 B BF16 + 4 B signed
  map entry, plus page generation/first-group/count metadata. Later layers
  resolve groups from the bank without re-unpacking; window rows still use the
  original 528-byte conversion per layer.
- Count instrumented reads/writes and live bytes, including guards, for
  golden and held-out cold growing lengths; report host elapsed timing
  separately as optional and not a model/GPU speed claim.

## Limits

Host CPU only, one core via
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2`,
650 MiB max RSS, 64 MiB scratch, no real weights, no HIP, no network, no
upstream execution, no commits. Keep only reproducible artifacts in work/d213.
