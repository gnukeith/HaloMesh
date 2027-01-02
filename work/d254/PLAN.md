# D254 PLAN — generation leases wired into D185/D204/D207 and inverse transaction

## Scope and inputs (verified at outset)
- Owner `work/d254`, lock 3 (`flock -x <cycle>/limits/3 taskset -c 3`), dev CPU host only.
- Inputs accessible and manifest-checked before work:
  `Q/d244`, `Q/d185`, `Q/d182`, `Q/d204`, `Q/d207`, `Q/d202`, `Q/d187`, `Q/e-match`,
  `Q/e224` (manifest sha256 `35009d2a...3de50cb`), M loader under
  `cycle/e09/kernels/runtime/src/hm_ml5`. No missing input; no other workspace read.
- No edits to frozen inputs, no HIP/Rust/Cargo, no real weights, no network/targets.

## Decision
Wire D244's enforced reader lease (`GuardedTable`/`LeaseTx`) into the real D185
HMNL publish/rollback transaction, the real D204 checked dispatch join (pre/post
publication gate, planner seal/reuse), the D187 inverse scatter, and the D207 D5
single-copy loader slots. Prove that a reader lease held across three rank launches
(one cancelled) blocks same-slot publish/rollback/free, allows an unrelated free
slot to advance, survives/forbids ABA A->B->A and free-while-reading, and that the
guard is load-bearing versus copy and unsafe original.

## Hypothesis vs rival
- H1: D244 lease guards only table publication; when wired at D204 bind/begin/drain,
  D185 LeaseTx commit/rollback/finalize, and D207 zeroize/load, no admitted sequence
  mixes generations, publishes duplicate/stale records, frees a held pointer, or
  loses exact 3072-output winner/inverse mapping. Leases cost metadata only, block
  only affected slots, and keep original record bytes.
- Rival (copy): copy each record per reader (safe, no blocking, pays one full
  5,849,216 B copy per reader and copy traffic). Original (no lease): zero extra
  storage and no blocking but admits mixed A/B/A reads, stale replay and free while
  reading (D244 counterexample).
- Conditions for total gain: lease metadata << record copy, commit/rollback block
  only while affected readers active, and all error/cancel/move/destructor/retry
  paths release exactly once with no stale pass.

## Falsifier (disproof)
Any of the following observed in the permanent harness refutes H1:
1. A commit, committed rollback, finalize free, or D207 zeroize succeeds while a
   reader lease on that slot/generation is active; or an active lease pointer is
   freed.
2. A stale lease copy, stale D204 binding/stamp, stale epoch, or duplicate publish
   (stage same slot twice, commit twice, D207 load over Published, publish while
   leased) is accepted.
3. ABA A->B->A changes restored original bytes, or a reader sees mixed A/B/A with
   leases, or rollback/finalize frees a leased pointer.
4. Two distinct expert IDs with identical logical dimensions fail to produce all
   3072 (2 x 1536) exact winner/inverse outputs, or a wrong inverse order passes,
   or rejection leaves a published/partial output.
5. Lease metadata exceeds a full record copy per reader or an unrelated free slot
   is blocked by a lease on another slot.
6. Removing any lease guard (mutation control) still passes the named check.

## Test plan (L3 host, synthetic production geometry N=1536,G=224,K=7168, 3 ranks)
1. Real fixture: 3 rank shards, 512-expert M metadata, 6 loaded boundary experts
   (0,170,171,341,342,511); two winner experts (0,171) sourced from e-match Synth
   seeds; real `hml5::Loader`, `d185::collect_w2`, `d185::build_record`, `d244::GuardedTable/LeaseTx`,
   `d204::Join`, `d187::build_plan/build_union_masks/w2_record_slot/scatter_inverse`,
   `d207::Loader` + PosixReader, e-match `matched::Batch/pack/launch` host replay.
2. Lease API edges: acquire/validate/release, double/foreign/moved-from release,
   unpublished acquire, RAII move/destructor, two lanes refcount, eight-layer count.
3. Three-rank launches with one cancel and long-lived reader lease: cancel gate
   false/sentinel, other ranks exact, unrelated free slot publishes/advances,
   same-slot commit Busy, cancel retry exact, per-launch leases released.
4. ABA A->B->A: commit blocked under lease, release/commit B, rollback blocked
   under lease B, release/rollback restores exact A bytes and frees B; stale B
   lease rejected; finalize path frees A only after release; LeaseTx destructor
   committed-with-lease finalizes vs committed-without-lease rolls back.
5. Winner/inverse: route S=2 top_k=1 to distinct experts 0 and 171 (same dims),
   require all 3072 outputs bit-exact vs oracle and e-match 5-path replay, wrong
   inverse/winner order differs, stale rejection leaves sentinel.
6. D207 D5 leases: load/publish/digest vs e-match tiled record, zeroize blocked
   while leased, failed short-read load scrubs/no publish/retry exact, zeroize+
   reload restores original bytes, stale lease rejected, move/destructor.
7. Comparison leases vs copy vs original: counts, blocking, extra/peak resident
   record storage, and unsafe original free-while-reading detection.
8. Negative controls: permanent original-unsafe witness plus mutation controls
   disabling commit-busy, rollback-busy, D207 zeroize-busy, stale-binding check.

## Cost, uncertainty, evidence level
- L3 host synthetic bytes only; no device/HIP/native-weight parity, no timing or
  speed claim. Logical bytes/counters exact; process RSS bounded under 650 MiB and
  scratch under 64 MiB. No concurrency/races: deterministic single-process
  interleavings; API-admitted sequences only.

## Named next consumer
Coordinator E: integrate `d254::LeasedJoin`/`LeasedD5` guard into the E cross-build
gate and reject any build whose 3-rank launch/inverse fails the same lease, ABA,
cancel, retry, duplicate/stale, and 3072-output checks.
