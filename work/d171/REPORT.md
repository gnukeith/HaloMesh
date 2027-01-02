# d171 blind review — y17 greedy DSpine2 tail gather (exact pin)

## Verdict

**PASS on correctness / losslessness / sampled-path preservation / protocol wiring at the exact
pin; 0 correctness blockers, 1 performance blocker-to-speed-claim, 1 medium hardening gap
(ordered-id digest), 2 low edges.** Ship only as a measured trade: wire is cut 3x (1-round) or
~2x + one phase (bs=16 two-round), but host pack+rebuild adds ~53 µs/step at max bs16 k1024 and
~27 µs/step at bs8 (my host measurement). Break-even vs stock needs the saved RDMA/shards phase
to exceed that; on fast links the added host scans can make it slower. Measure before claiming
tok/s; minimal fix below cuts the added scan roughly in half.

Pin verify: manifest `3b57a3eb…cec9`, patch `8ff72762…2d88`, `sha256sum -c manifest.sha256` =
255/255 OK (`manifest-check.log`). `cp base replay; patch -p1 < candidate.patch` gives 0-line
diff vs candidate (`replay.diff`); reverse patching gives 0-line diff vs base after deleting
the two zero-byte new headers plain `patch -R` leaves (`rollback.diff`, `rollback.log`).
Inputs only `cycle/pinned/y17` + constants/source references in it; no network/build/deploy.

## Actual call chain (candidate lines)

- `runtime_internal.hpp:1276-1280` closes `hmrt`, includes tail header at global scope
  (`:1279`), reopens; `:1412` head view; `:1693` sync decl; `:2112` current_stream; `:2563`
  gather_bytes decl. Tail header constants (`kVocab:37`, `kDspine2Slots:85`, max scores `:90`)
  precede include → declaration order clean; `g++ -fsyntax-only -Wall -Wextra dspine2.cpp` empty
  (`syntax-dspine2.log`), `collectives.cpp -c -Wall -Wextra` empty (`build-collectives.log`).
- `dspine2.cpp:1933-1935` greedy eligibility once before j loop; `:2013-2051` compact/full kernel
  writes `step_scores_pin` directly in gather mode (no `score_red.begin`), pack+gather+rank0
  rebuild; `:2056-2086` owner decides select/active_mask, peers still bump pending_draft_count;
  `:2097-2109` existing 96B inline agreement carries toks/active_mask + layout digest, peers
  verify `agreed` before writing `prev_toks/pending_drafts`.
- `collectives.cpp:69-80` `dspine2_greedy_gather_bytes`: same retire_next_slot+allgather pattern
  as `gather_bytes:56-62` / `allgather_equal_bytes:747-762`; `:175-181`
  `sync_producer_stream`: same-stream = stock `sync_producer` (gpu-spin flag + retire), other =
  `hipStreamSynchronize(producer)` only.
- `dspine2_greedy_tail.hpp:32-42` rank-order canonical; `:71-101` owner/count; `:118-185`
  pack/rebuild; `:192-207` digest; `:53-101` engine header vote/capability/partition;
  `:122-165` step driver (plan overlaps kernel, sync, pack into thread_local `full`, allgather,
  rank0 rebuild).

## Evidence (commands, artifacts; all under work/d171)

- `./run.sh` (core0+flock `limits/0`): syntax, collectives.o, harness build, run, bench.
  `run.log`: **596,787 checks / 0 failures**, scan-line sums exact, `rss=5524 KB`, 0.04 s.
- Coverage (harness includes actual `runtime_internal.hpp` Engine layout, actual
  `dspine2_greedy_tail*.hpp`, links actual `collectives.o` + 3-thread mock fabric):
  - parity: 4 head sets (real 43104/43104/43072, nonuniform+gap 1000/100000/28280, tiny
    1/2/1, uneven 100/200/300) × MIX/EDGE/TIES × compact/full × bs1-4 × k1/37/1024 + max
    bs16×1024 + j=1..7 multi-step + zero-owner/all-unowned/invalid/only-rank0/1/2 patterns,
    partial ran_mask/target_k, duplicates; bitwise `memcmp` vs stock rank-order
    `reduce3(rank0,rank1,rank2)` for every active cell + token equal; inactive rows 0; fill-on-
    sync variant proves sync-before-read; zero-slice/all-zero wire validated.
  - signed zero/NaN: `edge bits -0 owner1 stock=00000000 canonical=00000000; sNaN owner2
    stock=7fc00001 canonical=7fc00001`; ±inf/subnormal/-NaN payloads bit-exact.
  - agreement: nonuniform bounds exchanged once/engine then 5 repeats `ex_calls==1`; zero rows,
    overlap, off/rows out of vocab, overflow -> all ranks `agreed=false`, eligible false,
    stock fallback; one rank pipe/zero-copy false -> vote `capable=false` all ranks fallback;
    disconnected early valid/no exchange/fallback; missing capability later -> PROTOCOL on
    flipped rank + 0 exchanges; tag/status corruption asymmetric (self OK 90/91, peers error).
  - ordered ids: same set permuted (counts equal) → same digest; rank0 rebuild differs from
    stock positional reduce (`out pos3=30 vs stock=0`), run OK (no digest error).
  - scratch: persistent 3 worker threads same Engine across 6 steps (16k fill→bs1 tiny→all-
    unowned total0→tie mask→max→edge): bit-exact each step; no stale tail; rank0-only rebuild.
  - pack/reconstruct errors: null/bs/k/rank invalids, expect mismatch E_PROTOCOL, tampered count
    E_PROTOCOL, null out/full E_INVALID, fits boundary, ineligible E_PROTOCOL; `full_gather_fits`
    unreachable-capacity branch unit-tested only.
  - actual `collectives.o`: same-stream stock sync + retire marks (retired==consume_gen,
    consuming false); gpu-spin flag path (signal=1, flag=1, no HIP sync); alt stream sync only
    alt, no flag/no retire; negative control `sync_producer` fires queued flag early (flag=2)
    while alt unsynced; sync fail -> false->E_HIP; gather_bytes ok/pipe/no-retire/disconnected/
    no-rdma/transport-fail E_RDMA; all rank sync fail -> E_HIP×3 and 0 gathers.
- Sanitizer: clang++ `-fsanitize=address,undefined` harness+collectives: same PASS
  (`san-harness.log`), no UB/OOB; intentional leaked Engines only (leak detection off).
- Wire (max bs16 k1024 all-owned): dense P=65536; stock `F32HostReduction::begin:531-538` picks
  TWO_ROUND at `n*4>=65536`; shard bounds `rdma_fabric.cpp:1727-1749` → 21888/21824/21824;
  stock wire/rank ≈2 phases·2 peers·(P/3)=~87380 (+2-phase sync); candidate slices
  21768/21916/21852 sum P=65536, wire/rank 2·own, cluster wire 2P=131072 vs stock ~4P one-round
  comparison 6P=393216 (output line). bs<16: stock ONE_ROUND 6P cluster vs cand 2P → 3x.
  Inactive rows: stock still reduces bs·k (candidate only active ran_mask&j<target_k; mask 00ff
  at bs16 = 32768 B vs stock 65536, extra 2x).
- Host cost `bench_cpu.log` (O2, core0): bs16 k1024 all active plan 26.2 µs (overlaps kernel),
  pack3 97.5 µs→33 µs/rank, rank0 rebuild 40.4 µs, select 15.5 µs vs stock memcpy 0.7+select
  15.5+scalar sum 2.3 (~AVX512 lower). Rank0 post-sync delta ≈ +53 µs/step (pack+rebuild minus
  stock copy/sum); bs8 ≈ +27 µs. Mask 00ff cand total 84.7 µs (plan 13.2, pack3 49.8, rebuild
  21.6). Condition for net win: saved stock wire+phase+reduce latency > 4P/3 / BWperlink-ish +
  phase; at bs16 need saved phase/wire >~53 µs per step; at 100GbE-class links (~3–12 µs) host
  dominates → likely slower unless scan optimized. Falsifiable hardware A/B: time tail j step
  with gather on/off at bs1/8/16, min 200 reps, wire byte counters + phase count; expect
  crossover ~0.7–1.5 GB/s effective per-link (two-round bs16 one phase extra can move it).
  Minimal next impl: one pre-sync pass per rank builds plan counts + owned-index table (reuse
  for pack/rebuild), removing second owner_of scan (~26–33 µs/rank); or pack (pos,val) pairs so
  rebuild has no ids scan (wire 8B/owned, tradeoff).

## Prior objections tested independently

1. **Stream ordering / missing writes — clear.** Real chain sets ctx once
   (`dspine2.cpp:1524`), current==e.stream → stock flag path (tested), alt branch syncs producer
   only (tested; negative control shows stock flag would fire early). Full kernel writes all
   bs·k; compact pre-zero + invalid -INF (`dspine2.cpp:2022-2035`) covers entry_count=0 early
   return (`runtime_ops.hip:4910 if(!entry_count) return OK`); inactive rows forced 0; stale
   scratch reuse safe.
2. **Namespace/declaration order — clear** (syntax/compile logs above; harness includes both
   headers + Engine).
3. **Nonuniform ownership / repeated eligibility — clear.** Variable offsets/bytes + zero slices
   exercised; agree once cached + capability re-check; partitions fallback stock; stale bounds
   after load not detected (low: `load_done` blocks reload; `engine.cpp:2489`).
4. **Matching wire/participant on cancellation/any failure — clear normal, low asym edge.**
   Decision replicated before loop; ran_mask/target_k same traversal; peers update draft meta;
   sync fail returns before collective on both stock/cand; transport fail maps E_RDMA all.
   Corrupt/mixed vote: self OK, peers PROTOCOL; exchange fail only self E_RDMA, peers proceed
   (test); pack/rebuild mismatch could strand peers in gather/inline until timeout (low, only
   replicated-state corruption; same blast radius as stock collective sync error).
5. **Ordered ids — medium hardening, nonblocking:** digest covers counts/offsets/head only;
   control shows swap passes digest & diverges from stock positional. Upstream `merge_topk`
   (`dspine2.cpp:648-815`) consumes identical allgather bytes + integer/bit keys, no libm → same
   order today; fold ids into digest scan (counts pass already visits ids) if want defense-in-
   depth; ~few ns if fused.
6. **Scratch lifetime/cleanup — clear.** Per-thread `full` 64 KiB max, never shrinks (documented
   64 KiB persistent per host thread), destruct at thread exit; sequence reuse tested; sanitizer
   clean; `explicit_bzero` only init/free like stock stage; last scores stay in process heap
   (non-secret, stock does same in step_scores/merged_vals).
7. **Signed zero/NaN — clear** exact bits incl -0→+0 and sNaN quiet payload/rank order.
8. **Protocol compatibility — clear.** Reuses ENGRAM_GATHER allgather (zero-length readiness
   supported `test_collectives.cpp:667-712`, offsets/bytes checks `rdma_fabric.cpp:4662-4720`);
   Vote 20B, StepAgree 4+4+64+4=76B ≤96 static_assert; sampled path same ops (guards are all
   `greedy_gather ?`, digest 0, owner_decides true in sampled; extra 4B inline only). Rollback
   patch -R exact (delete 2 new headers); no shared input edits.
9. **Privacy — clear.** Vote = tag/status/vote/head off/rows; error log bytes/mode only; no ids/
   scores/tokens printed; no new file/service/network.

## Dead code / minimalism

- `dspine2_greedy_gather_fits` capacity branch unreachable legal (max 65536 B vs kRdmaMaxPayload
  83.9 MB; only matters if constants shrink) — keep cheap or assert compile-time.
- `Dspine2GreedyVote.status` always OK locally; status sort loop is forward-vote scaffolding
  (also source of asymmetric-corrupt self-OK); could omit 4B or enforce equality.
- `<limits>` include and `greedy_owner` check (`dspine2.cpp:2048`) defensive-only; harmless.
- No duplicate/alternative paths; ~385 new header LOC + 115 changed lines, net small.

## Limits / unknowns

No cluster/device/model run; L2/L3 host only: exact lossless software semantics, wire math,
host-cycle cost; actual kernel/RDMA phase time unknown. Sampled path verified by diff/static not
a sampled numeric run (all changed lines guarded false → identical expressions). Digest
blind spot/reload/low asym documented above. Next consumer: coordinator A to decide scan-fusion
first, then pair-altitude hardware A/B for tail j step before tok/s claims.
