# D329 REPORT — finite lease escape for deferred short requests

Status: **L2 deterministic integer/wall-us model executed green** (`bash work/d329/run.sh`,
`results.txt` ends `D329 MODEL OK`, byte-identical on repeat; 1.33 s wall, 43,400 KiB max
RSS, lock 3 / core 3) and **L0 compile-ready additive Rust delta + 7 tests**
(`d329-finite-lease.patch`, `d329_finite_lease.rs`; rustfmt parse/format clean; patch
fuzz-0 applies to H+MB8+D301). No Cargo/Rust build, no production/pinned edit, no
network/target/payload/hardware/commit. Owner `work/d329`, lock 3, one job.

## 1. Decision

Give D301's `deferred` row a **500 ms wall-clock lease from active admission** and a
minimal two-branch exit on expiry:

1. **safe eligible progress (pure regime)** — no non-waiting decoder and no YOCO:
   set `escaped=true`, `deferred=false`. Escaped rows stay skipped by MB8 cohort
   reserve/release predicates (same as deferred), get one solo pure chunk
   (164 returning rows or 1024 newcomer rows) oldest-`seq_id` first, then the worker
   alternates `run_decode_batch` (escaped decoder) with `run_prefill_batch` (cold pure)
   until escaped work is gone. Cold held tails stay held; no cold enters mixed.
2. **explicit reported refusal (exclusive work)** — decoder/YOCO present: terminal
   `Err(BackendError::Rejected("deferred short request lease expired behind active
   exclusive work"))`, normal `drain_terminals` -> direct completion for untouched
   fresh R, or pending CANCEL slot for touched/resumed R; lease/slot release normally.

This removes D311 indefinite starvation (cap64 escape at admit+20 steps/500 ms:
R vis 824/done 825 vs stop-only tail 2116/2117; cap8 G=409600 R 410425/410426 vs
425116/425117), keeps every cold/D alive with zero hidden deadline, and yields a
reported refusal only when no pure solo slot exists. Normal D301 release still wins
when cold rows drain before 500 ms (13 controls byte-identical).

## 2. Inputs verified at outset (none missing)

`cd Q && sha256sum -c --quiet <abs>/work/d329/inputs.sha256` -> `INPUTS_OK` (100 files):
`Q/{d311,d322,d301,d288,d275-ready,d251b-ready,d264,d287,d279,mb8}`, dispatch/wave/briefs,
and H (`../../reference-v8/control-plane/src/{ffi,scheduler,session,prefix}.rs`). Manifests
of all ten dirs verified `sha256sum -c --quiet` OK. H hashes match pins:
ffi `f4f33493…a334`, scheduler `6cd7099d…ce41`, session `4883b5e0…ffc1`,
prefix `f8a27cb0…ac75`. H+MB8+D301 base ffi sha `0556ce89…f622`; D329 patched
`3e0478d5…db7f`.

## 3. Minimal delta (`d329-finite-lease.patch`, only `src/ffi.rs`, +240/-11 approx)

- `DEFER_LEASE = 500 ms`, `DEFER_LEASE_REFUSED` literal; `ActiveSeq` adds
  `defer_deadline: Option<Instant>, escaped: bool`; `FfiBackend`/`WorkerConfig`/
  `EngineWorker` carry `defer_lease` (default 500 ms) + `with_defer_lease` test/tune builder.
- Admission computes `deferred = should_defer_newcomer(...)` and deadline once;
  existing test helper + 4 `WorkerConfig` test literals default `defer_deadline: None`,
  `escaped:false` / `DEFER_LEASE` (no existing test/assert changed).
- `expire_deferred`: seq_id sorted expired rows; pure = no non-deferred/non-escaped
  `prefill_done`; exclusive = pure && no YOCO. `total<COLD` and exclusive -> escape;
  else terminal explicit reject. Called loop-top after cancel flags (cancel wins tie)
  and before `drain_terminals`.
- Cohort predicates skip `deferred || escaped` (`cohort_finish_reserved`,
  `release_finished_cohort`, `has_unfinished_cold`, `oldest_cold`,
  `has_active_yoco_prefill`). `choose_prefill`/`choose_prefill_reserved` pick escaped
  min seq_id first. `run_prefill_batch` internal `has_decode` ignores escaped (so a
  cold chunk stays pure full solo and does not set `prefill_mixed`); escaped last chunk
  sets `prefill_done=true` directly. Worker has `prefer_escape_prefill` alternate
  decode/prefill when `has_escaping`. No Scheduler/MixedBudget/constants/TTL/window edit.

`rustfmt --edition 2024 --check` on patched ffi reports only the 2 pre-existing MB8
diffs (lines 4118/4235); new test file is fully rustfmt-clean. Patch applies fuzz-0
to a fresh H+MB8+D301 copy and re-hashes to `3e0478d5…db7f`.

## 4. Executed model (`results.txt`, command `bash work/d329/run.sh`)

Model extends D311 exact loop with lease deadline `now_us + 500000`, expiry before
drain, escaped priority + pure alternate, `lease_refused` terminal, idle poll
`min(ttl,1s)`, peak act/run/kv, lease release batch, cancel slot queue.

### 4.1 Preserved controls
13 D301 fixtures (default64 mis/fix/nonprefix/8192, cap8, TTL pre/post/cap8-TTL,
cancel R/cohort, fatal/nonfatal) run `active` vs `lease` with no expiry: **fingerprint
byte-equal** (batches, outcomes, grants, cancels, admissions, release events):
default64 R816/817, cap8 R807/809, nonprefix N880/882, 8192 done8997.
H+MB8/D288 calibration in d329_model unchanged (default64 cold8 deadline, cap8 809).

### 4.2 Sustained replenishment (3 arms; step_us=25 ms realistic, cutoff then stop)
| cap/G | arm | cutoff | R at cutoff / after stop | honest failures | peak act/run/kv | cold service |
|---|---|---|---|---|---|---|
| 64/2,8192,409600 | none | 2000 | 815/816 | 2 deadline | 10/11/28.6 | 7/8 cold + D1 deadline |
| 64/any | active(D301) | 2000 | pending deferred; stop 2116/2117 tail116 | 0 | 22/22/57.3 | 8/8 cold length, D all |
| 64/any | lease(D329) | 2000 | **824/825** escape@823 | 0 | 21/22/57.3 | 8/8 cold length, D all; fin batches 2109 vs 2117 |
| 8/2 | none | 15000 | 807/809 | 7 deadline (D1..D7) | 8/17/44.3 | 8/8 cold |
| 8/2 | active | 15000 | pending; stop 15018/15019 tail18 | 0 | 8/17/44.3 | 8/8 cold; cancels135 |
| 8/2 | lease | 15000 | **827/828** (admit806->escape826) | 0 | 8/17/44.3 | 8/8 cold; cancels135; fin15111 |
| 8/8192 | none | 15000 | 8997/8999 | 7 deadline | 8/17/44.3 | 8/8 cold |
| 8/8192 | active | 15000 | pending; stop 15108/15109 tail108 | 0 | 8/17/44.3 | 8/8 cold; fin23289 |
| 8/8192 | lease | 15000 | **9017/9018** (admit8996->escape9016) | 0 | 8/17/44.3 | 8/8 cold; fin23291 |
| 8/409600 | none | 425000 | 410405/410407 | 7 deadline | 8/17/44.3 | 8/8 cold |
| 8/409600 | active | 425000 | pending; stop 425116/425117 tail116 | 0 | 8/17/44.3 | 8/8 cold; fin834705 |
| 8/409600 | lease | 425000 | **410425/410426** (admit410404->escape410424) | 0 | 8/17/44.3 | 8/8 cold; fin834607 |

All lease rows `esc=1 ref=0`, zero deadline/client refusal, `progress_at_batch==803`
preserved, long prompts run actual 4096 solo cuts (100 grants/409600), post-drain
purge running0/kv0. D301 “failures=0” still hides R wait; D329 bounds wait to 20 steps.

### 4.3 Controlled 900 ms hold / exact Rust rows (step_us=0, rids from model)
- **K=1 or K=10, cap64, block@900**: escaped@900 (admit803, waited97 batches/900000 us);
  R grant 901 pos768 rows164 flags7 (FIRST|LAST|EMIT) late1; vis901/done902.
  K1 batches909 (C1..C7 vis797..803, C8 vis906, D1 vis907, all length2@909);
  K10 batches1809 (D1..D10 vis1798..1807 done1809). zero failures.
- **cap8 prequeue D1..D7 then R, block@900**: R admitted806 deferred; escape@900
  (94 batches); seq17 grant 901/768/164/7; vis901/done902; C1..C8 length2@806
  vis797..804; D1..D7 length2@1511 vis1503..1509; batches1511; zero failures.
- **simultaneous R+N(1024), K1 block@900**: both escape same batch 900, FIFO prefill.
  valid: R seq1 grant901 pos768 count164 flags5, vis901/done902; N seq10 grant903
  pos0 count1024 flags7, vis903/done906; seq1 orphan cancel 0; D1 done910; batches910.
  mismatch: R seq10 flags7; N seq11; orphan seq1 cancel1@805; D1 done911; batches911.
- **cancel lifetime**: at expiry tick900 mismatch direct `cancel` done900 (lease-R
  admitted803 release900, no escape grant); valid resumed `cancel` done901 (adopts T1
  lease admitted_batch0, pending seq1 cancel slot901, release901). After escape
  prefill (cancel@901) mismatch/valid: grant901 pos768 rows164 then `cancel` done902
  first_visible901, 1 engine CANCEL slot (seq10/seq1), lease release902. Compare
  D301 active on same K1 cancel@901: `cancel` done901 firstvis None (still 16-row
  mixed), no slot; no-reservation already length816/815 vis.
- **yoco exclusive refusal** (R arrival750, cancel C1..C7@752, hold@760):
  | arm | mismatch | valid | failures |
  |---|---|---|---|
  | none | R len810/811, C8 799/801 | R 762/763, **C8 deadline@752** | 0 / 7 deadline |
  | active D301 | R 809/810, C8 798/800 | R 808/809, C8 797/799 | 0 |
  | lease D329 | **R lease_refused@760** direct, C8 798/800 | **R lease_refused@798** pending seq1 cancel, C8 797/799 | 1 explicit refusal |
  All peak kv 26.034 MiB (8 colds + R/T1); R never granted; C1..C7 cancel@753;
  D329 preserves C8 service and bounds wait (~10/48 batches after admit750).
- **decode/mixed ticket refusal** (old 8 cold decoders G8192 + one cold D injected per
  refusal loop, `loop_us=5000` = simulated host loop clock):
  none: at iter1200 batches815, R active/pending, 384 D deadlines; after stop R 815/816,
  385 deadlines. active D301: batches805, R deferred/pending lease live, 394 deadlines;
  after stop R816/817. lease D329: **R lease_refused@done805**, waited2 batches/500000 us,
  99 D deadlines, peak kv28.638; no-inject control R815/816 only 1 deadline.
- **idle clocks**: TTL500us -> 1 poll (500us,due), expiry batch4, orphan CANCEL batch5,
  cancel seq1 pos767; TTL1.1s -> polls [(1s,false),(1s,true)], now2s (900ms overdue),
  same expiry/orphan; lease never adds idle waits (active deferred rows are active,
  never sleep) and D258/B21 flush order preserved; model & Rust idle test expect batch5.

### 4.4 Memory / failure summary
Peak admission accounting is equal for lease vs active in same scenario (cap64 active
22 leases/57.276 MiB vs lease 21/57.276; cap8 8 act/17 run/44.258 MiB both; yoco
26.034 MiB; K1 block 10/11/28.638). Lease drops R slot/lease early on explicit refusal
and finishes R 1 pure grant+1 decode vs D301 11 mixed grants; cold peak memory
unchanged. Honest failures: sustained none = 2 (cap64)/7 (cap8) deadline losses;
D301 =0 but pending R at cutoff/stop tail; D329 =0 on sustained/N, 1 explicit
reported refusal on yoco/decode-exclusive. No hidden refusal in any lease row.

## 5. Blocking caller invariant (named)

Two invariants block naive "timer clears deferred":
1. **Caller has no timed dequeue**: `Scheduler::submit_async_with_prefix_hints` only
   creates lease + queue job; no timeout/refresh/dequeue hook exists. Expiry must be
   worker-owned (as here) or parked TTL/queue wait loses the session.
2. **Decode+prefill routes to mixed, and MB8 reserve is all-or-nothing**: worker
   `has_decode && has_prefill -> run_mixed_batch`; `cohort_finish_reserved` returns
   false as soon as one non-waiting non-cold row exists; `run_mixed_batch` picks
   `oldest_cold` and `MixedBudget::grant`'s global `minimum*400+2*extra > WINDOW`
   refuses under turn-1 EMA, then **terminals the cold** with deadline. So releasing
   deferred early while a decoder/YOCO exists kills a cold; that is why D329 keeps
   escaped rows skipped by reserve predicates, ignores escaped decoders in pure
   prefill `has_decode`, alternates pure decode/prefill, and explicitly refuses only
   when non-escaped decoder/YOCO means no pure slot.

## 6. Cost, uncertainty, gaps

- Model: 1.33 s wall, 1.32 s user, 43,400 KiB RSS; deterministic byte-identical;
  no network/threads. Inputs verified 100 files.
- Rust L0: 7 tests in `d329_finite_lease.rs` (1030 lines, rustfmt clean): K1 escape,
  K10 chain, cap8 prequeue, simultaneous/FIFO/prefix, cancel expiry/escape, yoco
  refusal, idle TTL/B21. Expected rows above; not compiled by rule. Tests use 900 ms
  hold vs 500 ms lease (prior ~900 mock steps expected tens ms, D322 same margin;
  no other sleeps). Idle test requires D258/B21 guard (H alone strands orphan as D322).
- Sustained 20-step expiry assumes 25 ms/step (D264 host calibration), not measured
  native engine; real wall expiry depends step time (500 ms lease fixed). Decode ticket
  simulation uses 5 ms/no-step loop assumption; model `block` tests pin exact batch.
- Escaped `total<COLD` newcomer up to 409591 rows could take several solo chunks
  (4096 rows each) but each chunk pure/priority; 164/1024 fixtures finish 1 grant.
  `with_defer_lease` is builder-only (LiveRuntimeConfig uses default 500 ms).
- No production/scheduler/KV/TTL/window/timeout/constant change; no flush/floor timing
  claim; no compiled wall-clock floor audit.

## 7. Coordinator integration / named next test

Apply in private copy (never pinned):
```bash
patch --batch --fuzz=0 -p1 < Q/d275-ready/mb8-cohort-finish.patch
patch --batch --fuzz=0 -p1 < Q/d301/d301-runtime-defer.patch
patch --batch --fuzz=0 -p1 < Q/d258-ready/d258-runtime-repair.patch   # idle test/B21
patch --batch --fuzz=0 -p1 < work/d329/d329-finite-lease.patch
cp work/d329/d329_finite_lease.rs tests/
cargo test --offline --locked -j1 --test d329_finite_lease -- --test-threads=1 --nocapture
```
Expected: 7 green (~9-10 s sleeps), patched ffi `3e0478d5…db7f`, rustfmt check only
2 pre-existing MB8 diffs. Named next test: run D329 suite (+ D301/D275/D288/D322
regression suites) on compiled H+MB8+D301+D258; report first row mismatch without
weakening. Then timed harness: one cold-prefill 25 ms step and mixed n=2/4/8 probe to
replace model 25 ms/500 ms parameter with measured lease batch/wall distribution.

## 8. Artifacts
- PLAN.md `3c5a347183dda5ec592274bf5ae03c886950027cc4d9ee17a22a6d66e16ecc64`
- d329_model.py `642bc7e19686f2fc80b9c2b7d15d4459f4320ac436cf20a7dac7c6a6972eb858`
- run_d329.py `5f7e241e98c89b983f9b84b15ab76a6783d81eab94ab639e1a04fdba6879fac6`
- run.sh `01efbbefb002bfec1e971732245836c6ff84a1242e9761006803bb62c10ede83`
- results.txt `393278b71bb2c12d3373e684b949524c9ac9ea61ced0238001eb368c10e1c715`
- d329-finite-lease.patch `04d430e7fe352ae5ea073c372dcb1d3971a693c8a82cd41e2b4355edd3329dac`
- d329_finite_lease.rs `2620d63b9b2a5142e1d6e9db2dcc1ec8f453adfa3920b79a4fe4210472630f76`
- inputs.sha256 binds 100 inputs; manifest.sha256 binds work/d329.
