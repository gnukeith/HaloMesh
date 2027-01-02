# D316 PLAN — split-prefill rank propagation, 3-rank CPU harness

Owner `work/d316` only; lock 9; no HIP/transport/target. Q=`cycle/compare-v1`. Inputs checked: C21 manifest `8eefbfbf...3229` OK, D298 manifest OK, V sources readable, C21 base==V for route/collective/engine/attention files.

## Decision / falsifier
Compare original V (void batch build, per-batch loop) vs C21 (`SplitKvRun::run` → `do_attention_layer` split tail → eager `allreduce_bf16_inplace` → `target_stage`/`target_layers` → `forward_execute` end `check_device_error` → rank0 TokenSink callback). Falsifier: C21 local immediate build fail-stop is insufficient beyond rank2 (peers only get missing-post+timeout, not error) or delayed build fault still posts poisoned TP reduction, giving rank0 completion ack/callback (first unprotected edge).

## Harness
Extract real C21 `SplitKvRun`/caller tail and V batch caller from pinned sources into generated `.inc`; run layers 4+5 (both cr=2, split plan p0=327416 cnt=640). Three rank mutable caches/device_error + board posts/acks (post mask 111 => ack; else bounded 1 s logical timeout, missing-post distinct). Scenarios: all-success, rank2 immediate fault on layer5 build, rank2 delayed device_error on layer5 build (launch OK, stale consumer, posts), absent rank2, ack-withheld timeout control. Assert fresh/stale reads, host status, posted/ack, missing, timeout, callback, downstream poison are separate observables.

## Exactness / controls / evidence
L1 source extraction + L2 deterministic simulator + L3 host timing. No stale consumer on immediate C21; delayed C21 must show rank2 stale read >0, ack 111, rank0 callback poisoned; V ignored immediate must show stale+ack+callback. Preserve D298 147 checks by compiling/running unmodified d298.cpp. Fit: additive `test_split_peer_chain.cpp` + CMake name patch. Cost: host timer + test wall/RSS. Next consumer: coordinator C integration/review; next device test after guard: 3-rank fault injection at split build/remap/attn with device_error + transport collectives.
