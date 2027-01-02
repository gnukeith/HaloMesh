# D311 REPORT: disprove starvation freedom of D301 short reservations under replenishment

Status: **L2 deterministic event model executed green** (`bash work/d311/run.sh`,
`results.txt` ends `D311 MODEL OK`, 98 lines) and **L0 compile-ready additive
Rust test** (`rustfmt --edition 2024 --check` clean; not compiled or run here
by rule). Owner `work/d311` only, lock/core 3, one job. No Cargo, Rust build,
network, target, hardware, payload, commit, or pinned/tracked edit.

## Decision

**D301 active admission reservation is not starvation-free under sustained
replenishment.** A short newcomer is admitted, marked `deferred`, and holds one
active slot and one admission lease, but dispatch skips it until
`has_unfinished_cold(active)` is false. That predicate is true whenever **one**
non-deferred cold prefill (`total >= COLD_PREFILL = 409600`, `!prefill_done`,
`terminal.is_none()`) remains. Repeated staggered cold arrivals, with one
explicit cancellation per cycle once the active batch fills to recycle a slot,
keep that predicate true indefinitely at capacity8 and default64, for valid and
mismatched returning prompts, and for cold generation 2, 8192, and 409600.
`first_visible` and total completion stay unset (`None`) at the cutoff with no
deadline refusal, no client refusal, no lease error, and no progress-at reset.
This rejects D301 for a finite first-visible or total deadline; with no finite
deadline it still violates starvation freedom.

There is no aging or deadline escape in the delta: `deferred` is cleared only
by `release_deferred`, and `progress_at_batch` stays anchored at submit batch
803 throughout deferral and after release. A deferred sequence is never
dispatched, so its silence is unbounded while cold prefill is continuously
replenished.

## Inputs verified at outset (none missing)

All assigned manifests verify with `sha256sum -c --quiet`: `d301`, `d288`,
`d275-ready`, `d251b-ready`, `d264`, `d287`, `d279`, `mb8`. `inputs.sha256`
binds 63 files; verification from Q (`compare-v1`) passed (`INPUTS_OK`).
`H = ../../reference-v8/control-plane` has `src/ffi.rs`, `scheduler.rs`,
`session.rs`, `prefix.rs` (they are `.rs` files, not directories); hashes match
the pinned values:
- `src/ffi.rs` `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`
- `src/scheduler.rs` `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41`
- `src/session.rs` `4883b5e06d577f95a23fffa6d5e41c129282362efaf8ce8f03f9e43c1060ffc1`
- `src/prefix.rs` `f8a27cb09313b4d8882889fc6186a5fee2928d52804b4a85e237d2c2f2f4ac75`

`H/src/ffi.rs` source anchors used: `COLD_PREFILL=409_600`, `SHORT_PREFILL=1024`
(lines 2271-2272); `run_prefill_batch` and YOCO/pending-cancel packing
(4262-4462); `run_mixed_batch` and cold refusal (4038-4270); worker loop order
(4513-4740); `admit_pending`, session resume/orphan, active construction
(3464-3780); `drain_terminals` swap_remove and park lease transfer
(3219-3260, 3134-3210); `expire_parked` orphan enqueue (2853-2868). D301 delta
adds `deferred`, `should_defer_newcomer`, `has_unfinished_cold`,
`release_deferred`, and skip predicates in `d301-runtime-defer.patch`.

## Controls preserved (expected vs observed)

### H+MB8 unchanged baseline

| control | observed | expected anchor |
|---|---|---|
| default64 2-token mismatch | `C8 deadline@805`, `R seq10 length/2 vis815 done816`, batches 816, deadlines 1 | D288 compiled `R seq10`, cold8 deadline |
| capacity8 2-token mismatch | cold all `length/2 done806`, `R seq10 done809 vis807`, batches 809 | D275/D288 compiled `R done809` |
| default64 nonprefix newcomer 1024 | `C8 deadline@805`, `R vis815 done816`, `N seq11 done881 vis879`, batches 881 | D275 compiled `N done881` |
| default64 8192 generation | `C8 deadline@805`, `R seq10 vis815 done816`, no post-804 seq1 visible, batches 8996 | D275 compiled `None` / D288 `R seq10 vis815` |

### D301 active controls (13 cases, all green)

| case | observed |
|---|---|
| default64 mismatch | all 8 cold `length/2 done807`, first visible 797..804; `R seq10 length/2 done817 vis816`; first grant 806/pos768/count16/flags2; seq1 orphan cancel 1; batches 817 |
| valid resume fixed prefix | all 8 cold `length/2 done806`; `R seq1 done816 vis815`; first grant 805/pos768/count16/flags0; seq1 cancel 0; batches 816 |
| nonprefix newcomer 1024 | `R done817 vis816`; `N seq11 length/2 done882 vis880`; first grant 817/pos0/count16/flags2/n_decode1; batches 882 |
| default64 8192 generation | all 8 cold `length/8192 done8997` first visible 797..804; `R done817 vis816`; batches 8997 |
| capacity8 mismatch | cold all `length/2 done806`; `R seq10 done809 vis807`; batches 809 |
| capacity8 8192 + TTL wait | cold `done8997`; `R fresh seq10 vis8998 done8999`; expiry@900 seq1; orphan cancel@902; batches 8999 |
| TTL pre-admit fixed (block@803) | cold done807; `R fresh seq10 vis816 done817`; first grant 806; expiry@803; batches 817 |
| TTL post-admit fixed (block@804) | cold done806; `R resumes seq1 vis815 done816`; first grant 805; expiry=0; batches 816 |
| cancel R mismatch deferred | `R cancel@805`; cold done807; seq1 cancel 1; batches 807 |
| cancel R valid-resume deferred | `R cancel@805`; cold done806; seq1 cancel 1; batches 806 |
| cancel cohort while R deferred | cold all `cancel@806`; `R vis806 done807`; first grant 806/count164/flags7; seq1 cancel 1; batches 807 |
| fatal failure@804 | all cold/R `rejected@804`; T1 length; failed=1; broken=true; batches 804 |
| nonfatal failure@804 | all cold/R `rejected@805`; failed=1; broken=false; batches 806 |

Queue-only rival controls also preserved: `q-post` expiry@804 and `q-pre`
expiry@803 both give `R fresh seq10 vis816 done817`, batches 817, with one
expiry each. All control runs pass `lease_violations=[]`; after `purge_user(9)`
`running=0`, `kv_used=0`; every admission/outcome keeps
`progress_at_batch == submit_batch`.

## Sustained replenishment result (D301 active)

Offsets are exact dispatch batches; `R` submits at 803. Cold generation `G=2`,
`8192`, and `409600` all use the actual 4096-row solo cut (100 grants per
409600-row prompt) and 16-row mixed request cut; `G` only changes post-prefill
decode length. Cutoffs: cap64 `14000`; cap8 `14002 + G` (the initial 8-cold
cohort decodes before the queued replacements and R are admitted, so its
generation length adds directly to admission batch).

| cap / return / G | cutoff (wait from admit) | at cutoff | explicit cold cancels | after replenishment stops | tail after cutoff |
|---|---|---|---|---|---|
| 64 mismatch G=2 | 14000 (13197) | active 64, deferred `['R']`, R vis None, lease live | 79 | R vis14216 done14217 | vis216 done217 |
| 64 valid G=2 | 14000 (13197) | active 64, deferred `['R']`, R vis None | 79 | R vis14215 done14216 | vis215 done216 |
| 64 mismatch/valid G=8192 | 14000 (13197) | same (held colds do not decode) | 79 | vis216/215, done217/216 | 216/215 |
| 64 mismatch/valid G=409600 | 14000 (13197) | same | 79 | vis216/215, done217/216 | 216/215 |
| 8 mismatch G=2 | 14002 (13199) | active 8, deferred `['R']`, R vis None, lease live | 126 | R vis14118 done14119 | vis116 done117 |
| 8 valid G=2 | 14002 (13199) | active 8, deferred `['R']`, R vis None | 126 | R vis14117 done14118 | vis115 done116 |
| 8 mismatch G=8192 | 22192 (21389) | active 8, deferred `['R']`, R vis None | 126 | R vis22308 done22309 | vis116 done117 |
| 8 valid G=8192 | 22192 (21389) | active 8, deferred `['R']`, R vis None | 126 | R vis22307 done22308 | vis115 done116 |
| 8 mismatch G=409600 | 423600 (422797) | active 8, deferred `['R']`, R vis None | 126 | R vis423716 done423717 | vis116 done117 |
| 8 valid G=409600 | 423600 (422797) | active 8, deferred `['R']`, R vis None | 126 | R vis423715 done423716 | vis115 done116 |

Short newcomer long generation, same mechanism:

| case | at cutoff | after stop | tail after cutoff |
|---|---|---|---|
| cap64 mismatch G=2 short_tokens=8192 | R deferred, vis None | vis14216 done22407 | vis216 done8407 |
| cap8 valid G=2 short_tokens=8192 | R deferred, vis None | vis14117 done22308 | vis115 done8306 |
| cap64 mismatch G=2 short_tokens=409600 | R deferred, vis None | vis14216 done423815 | vis216 done409815 |
| cap8 valid G=2 short_tokens=409600 | R deferred, vis None | vis14117 done423716 | vis115 done409714 |

All D301 rows have zero client `Capacity` refusals, zero deadline events, zero
rejected/unavailable outcomes, no lease violations, and R `progress_at_batch == 803`
both while deferred and after release. Cancellations are explicit user cancel
flags on old held colds; canceled outcomes are `cancel`, not hidden refusals.
Sustained replacements without that explicit slot recycling hit the active cap
and become bounded; the finite maximum without cancellation is shown next.

## Tightest finite tail and shortest counterexample

Calendar policy for the table: one replacement cold is submitted at batch 803
(cap64) or seven replacements are queued ahead of R (cap8), and each replacement
target at offset >= 204800 submits the next cold; once active is full, one old
held cold is explicitly canceled to recycle a slot. `tail_after_last_vis` is
R first visible minus the last replacement submit batch.

| cap / G | K | cancels | last submit | R vis / done | tail after last | total batches |
|---|---|---|---|---|---|---|
| 64 G=2/8192/409600 | 1 | 0 | 803 | 916 / 917 | 113 | 917 / 9097 / 410505 |
| 64 G=2/8192/409600 | 10 | 0 | 1647 | 1816 / 1817 | 169 | 1817 / 9997 / 411405 |
| 64 G=2/8192/409600 | 55 | 0 | 6102 | 6316 / 6317 | 214 | 6317 / 14497 / 415905 |
| 64 G=2/8192/409600 | 60 | 5 | 6597 | 6816 / 6817 | 219 | 6817 / 14997 / 416405 |
| 64 G=2/8192/409600 | 100 | 45 | 10596 | 10816 / 10817 | 220 | 10817 / 18997 / 420405 |
| 8 G=2 | 7 | 0 | n/a (prequeued) | 1518 / 1519 | n/a | 1519 |
| 8 G=8192 | 7 | 0 | n/a | 9708 / 9709 | n/a | 17889 |
| 8 G=409600 | 7 | 0 | n/a | 411116 / 411117 | n/a | 820705 |
| 8 G=2/8192/409600 | 10 | 3 | 1653 / 9843 / 411251 | 1818/1819, 10008/10009, 411416/411417 | 165 | 1819 / 18189 / 821005 |
| 8 G=2/8192/409600 | 20 | 13 | 2702 / 10892 / 412300 | 2818/2819, 11008/11009, 412416/412417 | 116 | 2819 / 19189 / 822005 |
| 8 G=2/8192/409600 | 50 | 43 | 5702 / 13892 / 415300 | 5818/5819, 14008/14009, 415416/415417 | 116 | 5819 / 22189 / 825005 |

Shortest counterexample (no T1, no returning prefix): two cold prompts of
exactly `COLD_PREFILL=409600` plus one nonprefix newcomer with prompt total 1
(`max_tokens=2`) submitted at batch 0. N is deferred on admission. Pre-queued
replacement colds add exactly 100 batches of first-visible/total delay each:

| K replacements | N first visible | N done | batches |
|---|---|---|---|
| 0 | 201 | 203 | 203 |
| 1 | 301 | 303 | 303 |
| 2 | 401 | 403 | 403 |
| 5 | 701 | 703 | 703 |
| 61 | 6301 | 6303 | 6303 |
| 62 | 6301 | 6303 | 6405 (extra queued job fills a later slot; no further delay without cancellation) |

The minimal sustained chain with 2 cold + N prompt1 + slot-recycling
cancellations at cutoff 12000 has active 64, N deferred, `N.first_visible=None`,
live N lease, 59 explicit cold cancels, 0 deadlines/refusals; after stopping
replenishment N first visible 12201, done 12203 (tail 201/203). Thus the
tightest finite tail after the last replenishment stop is observed at 115
batches to first visible / 116 to done (cap8 valid) and 215/216 (cap64 valid)
in the control-compatible chain; minimal 2-cold chain tails are 201/203. No
uniform finite deadline exists because wait grows linearly with replenishment
cycles and then remains indefinite while the chain continues.

Without cancellation, the active cap forces a finite maximum: cap64 55 extra
replacements (63 cold + R = 64) gives R vis 6316 / done 6317; cap8 seven
replacements gives R vis 1518 / done 1519 (G2), or 9708/9709 (G8192), or
411116/411117 (G409600). This is the exact cancellation-free finite bound; the
single explicit cancellation per cycle removes it.

## Arrivals near finish and cancellation boundary

D301 default64 mismatch, one replacement D1 submitted at the listed batch:

| arrival batch | R vis / done | D1 outcome | deadline events |
|---|---|---|---|
| 803, 804, 805 (during/at final cohort finish and orphan flush) | 916 / 917 | `length/2@907` | 0 |
| 806, 807, 808 (after release into decoder/mixed phase) | 816 / 817 | `deadline@816` | 1 (D1) |

So held-finish timing gives a clean 100-batch deferral extension for arrivals
through 805; an arrival one batch later reaches mixed prefill with active cold
decoders and is explicitly deadline-refused at 816. H+MB8 under arrival@803
loses both `C8` and `D1` to deadline at 804 while R completes 815/816.

Cancellation while R is deferred in the sustained chain at batch 1000:
mismatch R outcome `cancel@1000` (touched_engine false, direct completion);
valid-resume R outcome `cancel@1001` (resumed seq1, pending cancel slot);
both have `first_visible=None`, seq1 cancel count 1, zero deadlines/refusals,
R lease released, and all explicit cold cancellations still finish with zero
leases after purge. The D301 control cases cancel R and cancel cohort above
remain unchanged.

## Lease, deadline anchor, and hidden-refusal checks

Every model run asserts:
- `running == live_leases` and `kv_used == live_kv_bytes`, no negative/underflow,
  no double decrement (`AdmissionLease::release` idempotent release calls only).
  At sustained cutoffs, R's lease is intentionally live while it is active and
  deferred; after stopping replenishment and after `purge_user(9)`, running=0
  and kv_used=0.
- `progress_at_batch == submit_batch` for every admission and outcome. R stays
  anchored at submit batch 803 through deferral, release, and completion; no
  deadline reset exists in D301 or the control.
- No hidden refusals: all D301 replenishment/finite/minimal/cancellation rows
  have empty `client_refusals`, empty `deadline_events`, and no rejected or
  unavailable outcomes unless failure is the explicit control. Only explicit
  user cancel outcomes appear. H+MB8 controls retain their expected explicit
  deadline refusals.

## Logical rolling-window check (not an elapsed claim)

The model audits committed token counts in a logical 400-dispatch-batch slot
window. **This is not a wall-clock 10 second claim.** Long nonprefix N with
`short_max_tokens=8192` or `409600` (cap64, no replenishment) has:
- G=8192: N vis 868, done 9060, emission-to-last-commit runs `[868,9059]`,
  emit-window min 400 bad 0, completion-window min 399 bad 1 (final pending-cancel
  silence).
- G=409600: N vis 868, done 410468, runs `[868,410467]`, emit min 400 bad 0,
  completion min 399 bad 1.
- With an orphan-cancel step at 1002 (parked T1 TTL expiry, 500us TTL, 600us
  block at batch 1000): G=8192 runs `[868,1001],[1003,9060]`, done 9061, emit
  min 399 bad 2, completion min 399 bad 3; G=409600 runs
  `[868,1001],[1003,410468]`, done 410469, emit min 399 bad 2, completion min
  399 bad 3.

Under this logical 400-slot convention, a 399 floor witness exists in D301
(orphan cancel gap and final cancel silence), which would reject D301 if that
convention is imposed. However the same convention flags the untouched 8192
control itself: C1 emit/completion min 392, C8 min 399, due the MB8 hold gap.
Therefore 399 here is not a D301-unique real-time violation and cannot be
reported as measured elapsed; actual 10 second floor qualification needs the
compiled timed harness. The primary rejection stands on indefinite wait and
unbounded first-visible/total completion in logical batches alone.

## Strongest existing H+MB8 under replenishment

| H+MB8 row | observed |
|---|---|
| cap8 prequeued D1..D7 + R, G=2 | R vis 807 done 809; deadlines `D1..D7`; batches 809 |
| cap8 prequeued D1..D7 + R, G=8192 | R vis 8997 done 8999; deadlines `D1..D7`; batches 8999 |
| default64 replenishment with D1@803 | R vis 815 done 816; deadlines `D1`, `C8`; batches 816 |

H+MB8 does not starve the short newcomer; it trades away existing or
replacement cold sessions by explicit mixed deadline refusal. D301 preserves
cold sessions but starves the short newcomer. Neither is a safe merge.

## Additive Rust test (L0 compile-ready)

File: `d311_replenishment_starvation.rs`. Command run here: `rustfmt --edition
2024 --check d311_replenishment_starvation.rs` passed; no Cargo build. It uses
the same real Scheduler + FfiBackend + EngineWorker synchronous mock harness as
D301, with the batch4 and batch803 Condvar gates.

1. `d311_default64_two_replacements_extend_short_join_deferral`:
   max_batch_seqs=64; at batch803 submits R then D1,D2 replacement cold prompts
   (409600 rows, max_tokens2). Asserts cold C1..C8 and D1/D2 all `length/2`
   done1007, cold first visible 797..804, R `length/2` done1017 first visible
   1016 seq10, R first grant 1006/pos768/count16/flags2/n_decode10, seq1
   orphan cancel 1, batches 1017, purge running0/kv0, no deadline/rejected.
2. `d311_capacity8_seven_replacements_defer_short_newcomer`:
   max_batch_seqs=8; at batch803 submits D1..D7 then R. Asserts initial cold all
   `length/2` done806 first visible 797..804; D1..D7 all `length/2` done1509
   first visible 1501..1507; D1 first grant 807/pos0/count4096/flags2; R seq17
   `length/2` done1519 first visible 1518, first grant 1508/pos768/count16/
   flags2/n_decode7; seq1 orphan cancel 1; batches 1519; purge running0/kv0;
   no deadline/rejected.

Expected discrimination: both tests are expected green on H+MB8+D301, and red
on H+MB8 without D301 (default64 cold deadline and cap8 D1..D7 deadline). The
model, not the finite Rust tests alone, proves indefinite continuation with
slot-recycling cancellation. Coordinator compile command on a private copy:

```bash
patch --batch --fuzz=0 -p1 < Q/d275-ready/mb8-cohort-finish.patch
patch --batch --fuzz=0 -p1 < Q/d301/d301-runtime-defer.patch
cp work/d311/d311_replenishment_starvation.rs tests/
cargo test --offline --locked -j1 --test d311_replenishment_starvation -- --test-threads=1 --nocapture
```

## Cost, uncertainty, gaps

- Model command `bash work/d311/run.sh` is deterministic integer Python under
  `flock -x .../limits/3 taskset -c 3`, `ulimit -c 0 -f 16384`,
  `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d311`. Host tool timing observed
  about 8.3 s for the full matrix. No wall-clock engine or hardware timing,
  model weights, real prompts, or target access.
- Rust test not compiled or executed here by wave-c rule; exact batch rows are
  source/model predictions. If coordinator observes a differing grant/outcome,
  preserve the failure and report the first diff; do not weaken assertions.
- Logical window counts are not elapsed seconds. Cancellation-sustained
  indefinite starvation requires explicit user cancellations to recycle active
  slots once max_batch_seqs fills; without cancellation the exact finite caps
  are 6317 batches (cap64 G2) and 1519 / 9709 / 411117 batches (cap8 G2 / G8192
  / G409600). The unbounded wait before the first cancellation cap is already
  linear in replenishment count and has no aging escape.
- No production patch; no original tests changed; no SHA of pinned input changes.
- `G=8192` and `G=409600` here are generation lengths with full 409600-row cold
  prompts; prompt cuts are the actual 4096 solo / 16 mixed cuts. An 8192-row
  prompt is below `COLD_PREFILL=409600` and cannot form the MB8 cold reserve.

## Integration and named next test for coordinator B

1. Verify `inputs.sha256` and `manifest.sha256`; compile/run
   `d311_replenishment_starvation.rs` on private H+MB8 and H+MB8+D301 copies
   (never pinned inputs). Expected: D301 both green, H+MB8 both red; report any
   row mismatch without relaxing assertions.
2. Reject D301 as a mergeable fix: it trades H+MB8 cold-session deadline loss
   for unbounded short-newcomer starvation and a live held slot/lease while
   emitting nothing. Do not integrate without a bounded-release redesign.
3. Named next test: on the dev timed harness, add a finite-release aging or
   admission-queue redesign that preserves parked TTL and cold sessions, then
   run the same sustained capacity8/default64 matrix plus real `[start,start+10s)`
   floor audit for short_tokens=8192 and 409600; require a finite first-visible
   and total bound under continuous replacements/cancellation and zero hidden
   refusal. Keep D288/D275/D301 11-case controls green.

## Artifacts and hashes

- `d311_model.py` `38f30f9e8846c9fa75818de5b42933af88deec0bed5c395f7f09353e65fce893`
- `run_d311.py` `ed853274f279de61b5702a3ca22c474b6af77716a5765c0d220f73d9cec2279b`
- `d311_replenishment_starvation.rs` `6ee31bc5c40caa03b1b81426625f164dcd71530298aa199fab35e8e3baa8b4ac`
- `run.sh` `fc498ab0e4d47bbc01c77fd429bf87411c7578a914a5b454d04d2d7079beafd5`
- `results.txt` `423853c6b94668e65cf7542c8297d0519c581e84f200924ad29e63b22d314677`
- `inputs.sha256` binds all assigned inputs; `manifest.sha256` binds work/d311.
