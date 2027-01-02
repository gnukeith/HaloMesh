# D244 PLAN — immutable W2 slot lifetime across publication and rollback

Assignment: E critical engineering, owner `work/d244` only, lock 1
(`flock -x <cycle>/limits/1 taskset -c 1`), one job, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, TMPDIR inside work/d244, <=650 MiB RSS,
<=64 MiB generated payload/scratch, no hardware/network/payloads/HIP/Cargo/
agents/commits. Q=`<cycle>/compare-v1`; read-only inputs Q/d204, d185, d182,
d198, d207, e-match and M (manifests checked first).

## Decision
Test whether endpoint metadata equality (gen/ptr/digest/subject) in the
D204/D185 publication path actually protects a W2 consumer while a record is
republished and rolled back. Use the real `d185::Table`/`d185::Tx` transaction
and `hm_w2p::Planner` lifetime in deterministic single-process sequences. If
the API admits a mixed-generation read or reuse/free while a reader is active,
provide the executable counterexample plus a minimal enforced reader-lease
patch and bounded positive/negative controls.

## Falsifier
- Counterexample exists if, using only public D185 Tx operations (stage,
  commit, rollback, finalize) and no races/raw byte writes, a reader lane can
  consume bytes from a transient generation while the slot metadata at start
  and end are identical (gen, pointer, digest), or a record known to the lane
  is freed/reused before it releases.
- Patch is falsified if a publication/rollback can proceed while any reader
  lease is active, if an untouched generation or concurrent reader lane is
  blocked/corrupted, or if stale/double/foreign leases are accepted.
- Planner is falsified if a slot can be zeroized/reloaded/begun while
  InFlight, if stale epoch completion mutates a newer flight, or if
  cancel/quarantine/ownership-change paths reuse a slot without explicit
  release/zeroize.

## Cases
1. Actual D185 Tx ABA (change -> execute -> restore metadata): gen1 A,
   reader starts at gen1, commit gen2 B, reader executes middle rows from
   current slot B, rollback restores gen1 A, reader finishes; endpoint
   metadata equal but output mixes A/B.
2. Live reuse: reader holds gen1 pointer; commit gen2 + finalize frees it
   while reader still active (tracked hook deallocation).
3. Enforced lease patch: acquire/validate/release reader leases; commit and
   committed rollback reject `Busy` while any lease on affected slots is
   active; two lanes and eight lanes refcount; independent untouched slot
   remains readable/publishable; release then rollback/commit; stale and
   double leases reject.
4. Actual D182 Planner lifetime: in-flight zeroize/load/bind/begin rejected;
   stale epoch completion preserves newer flight; cancel yields Cancelled,
   y_ready=false, Ready and correct retry; kernel fault quarantines Dirty/
   faulted, recover blocked until zeroize; ownership change zeroize+load
   different expert invalidates prior expert stamp; correct reader/retry on
   untouched generation.
5. Actual D185 Tx + Planner snapshot: republish+rollback leaves planner copy
   on untouched gen1 digest while table transient gen2 differs; after
   rollback endpoint metadata matches and planner record still exact gen1.

## Deliverables
`work/d244`: PLAN.md, d244_lease.hpp (minimal lease wrapper for actual
D185 Table/Tx), test_d244.cpp, run.sh, inputs.sha256, results.txt,
manifest.sha256, REPORT.md. Evidence L1 source/math + L3 synthetic host
state sequence only; no timing or hardware claim.
