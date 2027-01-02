# D323 PLAN — split-prefill fence before first publication (3 ranks, CPU)

Owner `work/d323` only; lock 5. Q=`review/cycle/compare-v1`, C21=`review/cycle/pinned/c21/candidate`, V=`review/reference-v8/kernels`. No HIP/transport/network/target.

## Decision / falsifier
After C21 `SplitKvRun::run()` launches build + N remap + N attention splits, put one boundary before the first cross-rank publish (stage OutputReduction/`allreduce_bf16_inplace`): **wait queued device completion** (`check_device_error`: stream sync / signal_seq+device_error mirror) **then exchange 1 u32 status** (`exchange_inline`, timeout 0 = 1 s `collective_timeout_ns`, 4 B replicated to 2 peers). Any rank error aborts all ranks before wo_a/wo_b/allreduce/callback; a dead peer costs exactly one exchange timeout (E_RDMA), never a hang.
Falsifier: (a) wait-before-exchange still lets a queued delayed device_error publish an OK ack/poison callback in any case; (b) missing/partial peer blocks past timeout or returns OK; (c) early build/remap error regresses from fast fail to timeout when it should join the exchange with its error word; (d) overhead is not one stream drain + 4 B/link/inline-seq per split layer.

## Cases
Original controls: V batch (all_success, imm, delayed, absent, ack-withheld) and C21 no-fence (same + remap#2). Candidate: all_success, delayed build complete at t=0 / t=+5 (before exchange), delayed remap#2, immediate build/remap (earlier error: joins exchange with E_HIP word, all ranks E_HIP, fence ack=7, no 1 s timeout, 0 consumers? immediate build: 0 attentions; remap#2: 0 attentions), absent rank2 (fence posts 3, missing_post 4, timeout 3, no publish), partial ack (rank2 mailbox ack seen on one link only -> E_RDMA timeout, no publish), ack-withheld publish control, final/tail chunk cnt=544 (9 chunks, delayed error on last 32-row attention; fence catches, stale rows only tail=32), post-boundary wo_b queued error (boundary OK; publish poisons rank0 cb -> uncovered window measured), dual-lane/pipe (fence guarded off; reported as uncovered, not executed).
Ordering rivals: exchange-only (no wait) and exchange-then-wait on queued completion t=+5 show wait-first is required.
All statuses, stale rows/cols, fence post/ack/missing/timeout/word, publish post/ack, host r0/r1/r2, callback poison, waits/bytes/tick.

## Source delta (minimal)
`fix.patch` on C21: `runtime_internal.hpp` decl; `collectives.cpp` `split_peer_status(Engine&, hm_engine_status_t)` (check_device_error if local OK, encode word, exchange_inline 0, max nonzero peer word, preserve local error over exchange timeout); `forward.cpp` 1 call after `run.run()` guarded `if (!e.pipe)` (dual-lane pipe needs per-turn paired exchange; gap). Harness extracts the exact function text from patched copy (`fence.inc`), asserts call anchor, patch --dry-run.

## Cost
Per split layer/rank: +1 host stream drain (check_device_error), +1 inline exchange: 4 B local -> 8 B egress/8 B ingress over 2 links (vs BF16 allreduce wire 640*7168*2=9,175,040 B -> 8.7e-7), 1 inline_seq, 2 WR+2 CQE; no extra allreduce. Tick model uses logical 1 s timeout, no sleep; host ns measured on stub only.
