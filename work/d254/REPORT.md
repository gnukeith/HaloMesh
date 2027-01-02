# D254 REPORT — generation leases wired into D185/D204/D207 and inverse

**Verdict: PASS (L3 synthetic host).** D244 `GuardedTable`/`LeaseTx` leases are
wired into the actual D185 HMNL publish/rollback transaction, the D204 checked
dispatch join, D187 inverse scatter, and the D207 D5 single-copy loader.
All 18,748 checks pass under g++ 16.2.1 `-O3`, clang++ 23.1.8 `-O3`, and
clang++ 23.1.8 ASan+UBSan (18,748 each); 4/4 mutation controls killed.
Evidence is L3 synthetic production-geometry host only: no device/HIP/native
weight arithmetic parity, no real weights, no timing or speed claim.

## Inputs, pins, repro
- Owner `work/d254`; lock 3 core 3 (`flock -x <cycle>/limits/3 taskset -c 3`).
- At outset all named inputs accessible: `Q/d244, d185, d182, d204, d207, d202,
  d187, e-match, e224`; every `manifest.sha256` passed `sha256sum -c --quiet`
  (including `Q/e224/manifest.sha256` = `35009d2a...3de50cb`). No missing input.
- `inputs.sha256`: 18 frozen input hashes verified in `run.sh` (headers, M loader
  h/cpp/json, e-match matched.cpp/d168_mapper_test.cpp/d168_mapper.hpp/hip files,
  d202 REPORT reference). No frozen input was edited.
- Derived local file `ematch_host.hpp` is `Q/e-match/matched.cpp` lines 1-221
  (same namespace `matched` definitions, original `int main()` omitted) so our
  harness can call e-match's exact `reference/pack/launch/mismatch` directly.
- Reproduce: `bash work/d254/run.sh` (from the isolated worktree, or with
  `CYCLE_ROOT=<cycle>`). Script verifies manifests/inputs, builds/runs three
  configurations, then runs 4 mutant rebuilds, cleans its scratch. Measured
  wall 61.42 s; scratch after builds 10,060 KiB (<64 MiB); test VmHWM
  165,804 KiB g++, 160,120 KiB clang++, 191,704 KiB ASan+UBSan (<650 MiB);
  compiler child peak reported 541,108 KiB. Fixture payload 35,094,528 B.

## Artifacts and hashes (see `manifest.sha256`)
- `d254_lease_wire.hpp` `9229783da42b15713819802ca8fe029fd37f929794ef7e0a915c16b08623e3c4`
  — `LeaseHandle`, `LeasedJoin` (D244 lease around D204 Join), `LeasedD5` /
  `Lease5Handle` (D244-style lease around D207 slots). Host-only C++20.
- `test_d254.cpp` `b4d9e759f4d5f446edcff47329a9bf165608a1e3a074624a73ac7c8387077caf`
  — permanent harness with fixture, 3 builds, all edge/negative controls.
- `ematch_host.hpp` `97d36c39f649d13e361df43c7b519a987c2803ec194c0ecc38ebd738159a43fd`
- `run.sh` `90d2bcbd03f334ac5cb9789c0b64b4d2e0cc98551bff801078c8c894db69ff3a`
- `PLAN.md` `bd82fb0fe364dfaa6a277b49a116278d3cf07b26b0949d2fefdb8578f7278930`
- `inputs.sha256` `42faa2e2989aa509a21ef134e4fff9ea15b8425f8d5f5851fc2e81d7daba6b64`
- `results.txt` `f8e115f6f35456fb1855684858372b3379f4e584312219ff818aa95190401bf1`

## Expected vs observed (all statuses)
1. **Real fixture / loader / table.** 3 rank shards, 512-expert M metadata with
   real `hml5::Loader`, `d185::collect_w2`, `d185::build_record`, 6 boundary
   experts `{0,170,171,341,342,511}`; 5 initially published (`341` left free).
   Observed: partition `171/171/170`, start `0/171/342`, published 5, each gen 1,
   record stride 5,849,216 B. Matches expected.
2. **Lease API edges.** Raw acquire/validate/release, double release
   `LeaseInvalid`, unpublished acquire `Unpublished`, two lanes refs 2, eight
   upper-layer leases refs 8 with commit blocked until last release, RAII
   `LeaseHandle` move-ctor/move-assign/destructor, moved-from release
   `LeaseInvalid`. Observed all exact; `active_leases` returns to 0.
3. **Three rank launches, one cancels, long-lived reader, unrelated advance.**
   Route S=3 top-1 to experts `{0,171,342}` (ranks 0/1/2). Long-lived lease on
   expert 0 held across all launches. While held: same-slot publish commit →
   `Busy`, staged rollback OK, gen stays 1; unrelated free slot expert 341
   publishes and advances to gen 1 (`full_scan` valid); rank0 launch holds 2
   leases (long + per-launch), drain releases per-launch (1 left); rank1 cancel
   returns `Cancelled`, `y_ready=0`, `gate=0`, output sentinel, long lease
   survives; rank2 exact; rank0/rank2 rows bit-exact oracle, cancelled gslot
   stays sentinel; retry all 3 ranks bit-exact 4608 outputs; release long lease
   leaves 0 active.
4. **ABA A→B→A and free while reading.** Expert 170: failed short/IO stage
   rejected with no leak and original bytes preserved; duplicate stage rejected
   `Duplicate`; lease A blocks commit B (`Busy`) and preserves A/ptr/unfreed;
   release → commit B gen 2; lease B blocks committed rollback (`Busy`) and
   preserves B/ptr/unfreed; duplicate commit `TxErr`; stale B lease copy
   `LeaseInvalid`; release → rollback restores gen 1, same pointer, same digest
   and exact original A bytes, frees B, never frees A; fresh A lease validates.
   `LeaseTx` destructor paths on expert 511: committed with no lease rolls back
   and frees staged B; committed with active lease finalizes, frees only old A,
   keeps B, lease survives. All expected.
5. **Winner/inverse 3072 outputs.** S=2 top-1 distinct experts `0` and `171`
   (same N=1536,G=224,K=7168 dims). D204 bind/begin/sim_rows/drain + D187
   `scatter_inverse` produce 3072 outputs bit-exact vs independent oracle;
   wrong winner/inverse row order differs (>0 mismatches); reuse second bind
   keeps seal count unchanged; republish expert 0 changed record reseals exactly
   +1 row and 3072 new outputs exact. Stale saved binding rejected
   `StalePublication` and stale begin explicitly rejected with leases released.
   E-match cross-check: D185 record bodies/digests equal `matched::pack` for both
   experts; D187 oracle equals e-match `reference` on all 3072 words; all 5
   e-match paths (`dense4, dense2, masked, d5, d5_adaptive`) return err 0 and
   mismatch 0 over 3072 outputs.
6. **D207 D5 loader with leases.** Rank0/rank1 bind, load expert 0/171; D5
   records byte-identical to e-match tiled records (5,849,088 B). Lease blocks
   zeroize (`Busy`), blocks load over leased slot (`Busy`), allows unrelated slot
   1 to publish, refs 2→1; double release `LeaseInvalid`; stale lease
   `LeaseInvalid`; zeroize after release scrubs record to zero and preserves
   gen; reload restores exact original bytes (gen 2); short-read load rejected
   with slot Empty, no publish, record scrubbed; retry exact; D5 ABA
   A(gen2)→zeroize→B expert170(gen3)→zeroize→A expert0(gen4) exact original
   bytes; `Lease5Handle` move/destructor/double-release exact.
7. **Leases vs copy vs original.** Observed:
   - leases: count 2 leases, 0 copies, `blocked=1`, extra 144 B metadata
     (`2*sizeof(Lease)+2*ref`), total resident 93,587,088 B;
   - copy: 0 leases, 2 copies, `blocked=0`, extra 11,698,432 B
     (`2*5,849,216`), total resident 105,285,376 B; copies remain exact;
   - original: 0 leases/copies, `blocked=0`, extra 0, total resident
     93,586,944 B, but publish frees pointer while reader active
     (`read_past_free=1`), so rejected as unsafe.
   Expected: leases add metadata only and block affected slot; copy is safe but
   pays one full record per reader; original is zero-storage but unsafe.

## Negative / edge controls
- Permanent original-unsafe witness in comparison (`read_past_free=1`,
  `rejected=1`), plus stale replay binding/lease/epoch, duplicate stage/commit,
  D5 load-over-published/leased, zeroize-while-leased, failed load scrub/retry,
  moved-from/double release, no-lease vs lease `LeaseTx` destructor, and wrong
  winner/inverse order.
- 4/4 mutation controls killed with named markers:
  `lease_acquire_off → FAIL rank0 launch`,
  `drain_release_off → FAIL rank0 drain releases launch lease`,
  `d5_zeroize_busy_off → FAIL d5 zeroize blocked while leased`,
  `d5_stale_accept → FAIL stale d5 lease rejected`.

## Cost, uncertainty, gaps
- Deterministic single-process interleavings only; no threads/races/atomics, no
  real 110 GB tables, no page-cache/RDMA/HBM, no HIP/device/native arithmetic
  parity, no timing/TTFT/decode/prefill claim. L3 synthetic host bytes only.
- D5 leases are wrapper-level (`LeasedD5` around frozen D207 `Loader`); D207
  itself was not edited. `LeaseTx::finalize()` has no lease check in D244, but
  commit is blocked while any affected lease is held, so finalize can only free
  the old generation, not the current leased generation; this was observed safe
  and is noted as a remaining API nuance. FNV64 digest collisions not modeled
  (matches D182/D204/D185).

## Integration and named next test for Coordinator E
- Integrate `d254::LeasedJoin` at every D204 `bind_window/begin_step/drain_step`
  site and `d254::LeasedD5` at D207 slot publish/zeroize; keep all D185 table
  mutations through `d244::LeaseTx`. Reject any build/path where leases do not
  block affected publish/rollback/zeroize, allow unrelated slots, release on
  cancel/error/destructor, or preserve exact bytes.
- **Named next test (E):** wire `LeasedJoin`/`LeasedD5` into the 3-rank cross-build
  gate, run the same three-launch/cancel, ABA, retry, duplicate/stale, and
  3072-output winner/inverse checks against the device differential (`w2.hip`,
  `d5.hip`, rec-aware `dense2`), rejecting on any byte/digest/output/status or
  lease-lifetime mismatch before any timing.
