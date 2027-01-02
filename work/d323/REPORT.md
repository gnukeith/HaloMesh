# D323 REPORT — split-prefill fence before first publish (3 ranks, CPU)

**Verdict: PASS (83 checks, 0 fails), L1 extracted patched fn + L2 deterministic 3-rank sim + L3 host stub.** C21 delayed device_error reproduces: rank2 640 stale rows / 409,600 cols, publish ack 111, rank0 callback poison. Fix: after `SplitKvRun::run()` (before wo_a/wo_b/allreduce/callback) one `split_peer_status`: `check_device_error` (queued stream drain + device_error word) then 4-byte `exchange_inline(e,ex,0)` 1 s timeout. Delayed t=0 / t=+5 / during-exchange, immediate build/remap, absent, partial-ack, ack-withheld, tail final chunk (864 rows: 13×64+32, error on chunk 14 → only 32 stale rows/20,480 cols) all abort before publish; success unchanged.

## Delta (`fix.patch`, 3 files, 1 fn + 1 decl + 1 call)
- `runtime_internal.hpp`: declare `split_peer_status`.
- `collectives.cpp`: `split_peer_status(Engine&, local)`: if local OK call `check_device_error(e)` (existing wait: mapped stream sync / gpu_spin signal_seq+mirror / sync+memcpy); word=status; `exchange_inline(e, ex, 0)` (existing 96-byte mailbox, default 1 s `collective_timeout_ns`); timeout → local error if any else E_RDMA; else read 2 `ex.peer[peer_link[r]]`, return max nonzero word (rank2 E_HIP → all E_HIP).
- `forward.cpp:1430` after `st = run.run()`: `if (!e.pipe) st = split_peer_status(e, st);`.
`extract_fence.py` applies patch to pinned copy, verifies header/call anchors, extracts fn into `fence_fn.inc`; `run.sh` `cmp`s regenerated == pinned inc.

## Expected vs observed (`results.txt`; g++ 16.2.1 == clang++ 23.1.8 byte-identical)
| arm/case | host r0/r1/r2 | F post/ack/miss/tout | words | P post/ack | stale r2 | cb/poison/use |
|---|---|---|---|---|---|---|
| c21 all_success | OK×3 | 0 | 0 | 7/7 | 0 | 1/0/0 |
| c21 delayed build | OK/OK/E_HIP | 0 | 0 | 7/7 | 640/409600 | 1/1/1 |
| c21 imm build/remap2 | E_RDMA/E_RDMA/E_HIP | 0 | 0 | 3/0 | 0 | 0 |
| c21 final_chunk nofence | OK/OK/E_HIP | 0 | 0 | 7/7 | 32/20480 | 1/1/1 |
| V all/imm/delayed | OK/OK/OK,E_HIP | 0 | 0 | 7/7 | 64/40960 | 1/1/1 (imm/del) |
| fix all_success | OK×3 | 7/7/0/0 | 0,0,0 | 7/7 | 0 | 1/0/0 |
| fix delayed t=0,t=5,t=1 | E_HIP×3 | 7/7/0/0 | 0,0,2 | 0 | 640 | 0 |
| fix delayed remap2 | E_HIP×3 | 7/7/0/0 | 0,0,2 | 0 | 64 | 0 |
| fix earlier build/remap2 | E_HIP×3 | 7/7/0/0 (no 1 s) | 0,0,2 | 0 | 0 | 0 |
| fix earlier return-early | E_RDMA/E_RDMA/E_HIP | 3/0/4/3 | 0 | 0 | 0 | 0 |
| fix absent rank2 | E_RDMA/E_RDMA/UNK | 3/0/4/3 (L4) | 0 | 0 | 0 | 0 |
| fix partial ack | E_RDMA×3 | 7/0/0/7 (L4) | 0 | 0 | 0 | 0 |
| fix publish ack withheld | E_RDMA×3 | 7/7/0/0 (L4) | 0 | 7/0 | 0 | 0 |
| fix final chunk t=5 | E_HIP×3 | 7/7/0/0 | 0,0,2 | 0 | 32/20480 | 0 |
| rival exchange-only t=5/during | OK/OK/E_HIP | 7/7/0/0 | 0,0,0 | 7/7 | 640 | 1/1/1 |
| rival exchange-then-wait t=5 | E_RDMA/E_RDMA/E_HIP | 7/7/0/0 | 0,0,0 | 3/0 | 640 | 0 (1 s wasted) |
| fix post-wo_b t=5 (uncovered) | OK/OK/E_HIP | 7/7/0/0 | 0,0,0 | 7/7 | 0 | 1/1/1 |
| fix delayed build L4 | E_HIP×3 | L4 7/7/0/0 | 0,0,2 | 0 | 640 | 0 |

Ordering proof: wait must precede exchange. Exchange-only snapshot misses queued t=5 and during-exchange t=1; exchange-then-wait catches local rank2 after peers already got OK → 1 s publish timeout. Earlier error joins exchange with its code → fast all-E_HIP Fack=7; returning early gives peers bounded Ftimeout=3.

## Cost / uncovered
- Per split layer per rank: +1 stream drain (`check_device_error`, forces host wait for 21 queued split launches before wo_a; loses split-attn/wo overlap), +1 inline exchange seq: 4 B local → 8 B egress + 8 B ingress (16 B/rank, 48 B/stage 3 ranks), 2 WR/2 CQE; 1.744 ppm of 640-row BF16 allreduce wire 9,175,040 B (1 s logical timeout only when peer dead/partial). Stub fence body host time 5.0 ns/rep (run.sh bench; 13.1 ns prior run), no device wait cost included.
- Covered: build+all remaps+all 10/14 consumer launches in layer (incl. tail chunk), async device_error visible after wait; fence rejects before wo_a/wo_b/acquire/allreduce. Uncovered earlier/after: (1) wo_a/wo_b/FFN after fence — `post_wo_b_t5_uncovered`: boundary OK, publish 7/7, rank2 E_HIP only at end `check_device_error`, rank0 poisoned cb; to cover requires post-wo_b local check (local sync in finish doesn't read device_error) or moving acquire after fence. (2) `e.pipe` dual-lane split (`dual_prefill`) skips fence in patch (two lanes share RDMA engine, needs paired per-turn exchange); unchanged original hazard. (3) pre-split q/kv/indexer kernels between previous fence and this one: caught at this fence (local stale work already consumed inside layer, not published); previous layer's post-fence work caught only at next layer fence (L4 delayed test caught at L4; if in L4 FFN after fence, L5 fence sees it).

## Inputs / hashes
Bindings verified by `run.sh`: C21 manifest `8eefbfbf…3229` OK, d316/d298/V files via `inputs.sha256` OK; `inputs.sha256` hashes of `d316/peer_chain.inc`, `d316/results.txt`, C21/forward.cpp+collectives.cpp+runtime_internal.hpp, V forward/internal. Final `manifest.sha256` local: run `cd work/d323 && sha256sum -c --quiet manifest.sha256`.

## Integration / next named test
Coordinator C: apply `fix.patch` to C21 candidate; `test_split_peer_status` in runtime/tests can include the 83-check matrix via `d323.cpp` or seam (call `split_peer_status` after run.run()). Reproduce `bash work/d323/run.sh` (lock 5/taskset 5; 0.14 s, 30,436 KiB). Next named test: **`next-c-d323-split-fence-device`** — 3-rank device run injecting delayed build/remap#2/final-chunk/wo_b device_error and kill-rank, confirm E_HIP all ranks with Fack=7, zero poisoned allreduce/callback, measure matched TTFT/prefill/decode + fence wait ns (expect 1 drain/participating layer).
