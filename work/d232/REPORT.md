# REPORT — D232 · cohort reservations under an arrival after the first emission

**Status: preliminary test delta ready for coordinator B; no Rust compilation or execution ran in this lane.**
L1 source analysis + L2 integer oracle (executed twice, identical) + L0 Rust delta and mutant patch (static apply check only). No production edit, no commit, no hardware, no network.

## 1. Inputs verified at outset

- `Q/mb8` manifest: **OK**.
- `Q/b-worker` manifest: **FAILED** — `PLAN.md` is listed but absent from the pinned packet. The other eight listed files verify individually (OK). Recorded, not repaired; no other workspace was accessed.
- `H.sha256` and `Q.sha256`: **OK**. `H` (`reference-v8/control-plane`) and `V` (`reference-v8/kernels`) accessible. Lock file `cycle/limits/0` exists. Pinned input hashes are in `inputs.sha256`.

## 2. What the real H+MB8 loop does at batches 793..800

Traced from H `src/ffi.rs:4513-4730` (`EngineWorker::run`) and the MB8 patch hunks adding `planned_chunk`, `cohort_finish_reserved`, `release_finished_cohort`, `choose_prefill_reserved` and the deferred `prefill_done` assignment.

With eight simultaneous cold prompts (409,600 rows, `max_tokens = 2`, `prefill_chunk = 512`), the first 792 pure grants rotate to offset 405,504 on every sequence. `choose_prefill_reserved` then holds each final 4,096-row chunk: batches 793..800 emit token 0 while leaving `prefill_done = false` (held rows). Key transitions when a new request is admitted during that window:

| arrival at 793 | transition observed (oracle + source) | outcome/report |
|---|---|---|
| short (`total=1024`, chunk 16) | `release_finished_cohort` sees short total `< COLD_PREFILL`, releases seq1 without an engine step; mixed path runs at batch 794 | seq1 succeeds (2 tokens, done 795); seq2..8 rejected `mixed prefill cannot meet decode or progress deadline` (done 794); seq9 succeeds 1 token (done 858); 858 batches, 857 grants, 3,249,152 staged rows; 9 cancel slots |
| non-cold (`total=1040`, chunk 16) | same release; mixed gate refuses oldest cold seq2..8; seq9 finishes in mixed then pure chunk 16 | seq1 done 795; seq2..8 rejected 794; seq9 succeeds done 859; 859 batches, 858 grants, 3,249,168 staged rows |
| pre-cancelled (`cancel=true`) | `admit_pending` pops it and completes `Cancelled` before adding active; no engine cancel for it | seq9 cancel done 793; seq1..8 all succeed 2 tokens done 802; 802 batches, 800 grants, 8*409,600 staged rows; seq9 staged 0 rows |
| fresh cold (`total=409,600`) | reserve remains true; `choose_prefill_reserved` skips remaining finishing rows and serves seq9's 99 pure chunks at 794..892, then finals 893..900; release; decode 901; cleanup 902 | all 9 succeed 2 tokens done 902; 900 grants, 9*409,600 staged rows; seq1 token emits 793,901 (gap 108 batches; **+100 batches vs no-arrival gap 8**); all final grants late-flag YOCO=1 |
| cancel seq1 before held (at 792) | cancellation drains seq1 (touched) into pending; packed with seq2 final at batch 793; seq1 emits 0 tokens | seq1 cancel done 793; seq2..8 succeed done 801; 801 batches, 799 grants, 3,272,704 staged rows; cancel slot 793 `(seq1,pos 409599)` |
| cancel seq1 after held (at 793) | token 0 already emitted 793; cancel packed with seq2 final 794 | seq1 cancel done 794 (1 emitted token kept in callback trace); seq2..8 succeed done 802; 802 batches, 800 grants, 3,276,800 staged rows; cancel slot 794 `(seq1,pos 409600)` |
| YOCO row | no new job can acquire `prefill_yoco` at the held boundary while `active.len() > 1`; a `prefill_yoco` row disables reserve at the singleton guard; final pure chunks carry `late_flags=SKIP_LATE_LAYERS` (cancel-before batch 793 suppresses it because pending cancels make `can_yoco=false`) | direct release test: held releases, progress_at unchanged, YOCO row not completed/rewritten |
| strict purge parked (user 99, seq77) | purge control processed after held at 793; removes parked entry, sends one orphan cancel step 794, calls purge_scope 0x7777, ack Ok(1); cohort reserve stays true | cohort seq1..8 all succeed done 803; 803 batches, 800 grants; cancel slots `(794,77,77)` + 8 cleanup at 803 (order `1,8,7,6,5,4,3,2`); parked lease dropped |
| strict purge active user 1 | all 8 active (incl. held seq1) cancelled into 8 pending cancels, executed as one step 794; all callbacks delivered done 794; active emptied; queue closed by last callback; ack Ok(8) | all 8 cancel outcomes done 794; seq1 emitted 1 token before cancel, others 0; 794 batches, 793 grants, 0 decodes, 3,248,128 staged rows; empty cohort exits cleanly |

Other required edges (direct, real `EngineWorker` methods + mock engine):
- **Expiry boundary**: TTL=60 s; `last_used = now-120s` and exact boundary `now-ttl` are removed, fresh `last_used=now` is kept. Two orphan cancels are sent once in one engine step with no staging; second `expire_parked` does nothing; expired leases release exactly once and fresh lease releases on worker drop. No TTL extension.
- **Release guard matrix**: empty cohort is a no-op; held + rows left + reserve holds; short, non-cold, YOCO, decoder, terminal and held-only paths release exactly as expected; reserved picker skips a finishing 4,096-row chunk while another row can advance; `progress_at` never changes; no engine call/staging/callback on release.
- **Staged-once / no-replay / no duplicate callback**: the Rust mock rejects non-contiguous grants, duplicate `(seq,pos,count)`, token mismatch, replayed emitted grant, wrong ring count, wrong decode token, duplicate callback ids and unconsumed staging. Every test asserts exact staged-row totals, grant/decode/cancel counts and each job's outcome exactly once.

## 3. Negative mutant

`mutant_release.patch` replaces the middle wait guard in `release_finished_cohort`:

```rust
let _guard = rows_left && Self::cohort_finish_reserved(active);
```

It applies cleanly after H+MB8+MB8 fixture. Oracle mutant run (`results.txt` line `mutant_fresh_cold`) predicts 795 batches, seq1 only successful length-2, seq2..8 deadline done 794, seq9 deadline done 793, 3,248,128 staged rows. Positive fresh-cold serves all 9 with 3,686,400 staged rows. The Rust test `d232_arrival_fresh_cold_extends_reserve_and_serves_all` (and existing MB8 all-success) must fail under this mutant; this was proven in the integer model, not compiled here.

## 4. Rust test delta for H+MB8

Artifact: `d232-test.patch` (test-only append after MB8 fixture; no production code). Apply order:

```bash
cp reference-v8/control-plane/src/ffi.rs /tmp/private/src/ffi.rs   # or coordinator's private H copy
git apply /path/to/Q/mb8/mb8-cohort-finish.patch
git apply /path/to/Q/mb8/mb8-cohort-finish-test.patch
git apply work/d232/d232-test.patch
# optional negative control:
git apply work/d232/mutant_release.patch
```

Static apply check passed with `patch -p1 --batch --fuzz=0` on a fresh H copy for all four patches; final line count 13,400. No Cargo/rustc was run.

Coordinator compile/run (one job, coordinator's offline locked private target, e.g. lock 0/assigned N):

```bash
cargo test --offline --locked -j 1 --lib d232_ -- --test-threads=1 --nocapture
```

Eight named tests:
- `d232_arrival_short_and_non_cold_release_held_row`
- `d232_arrival_fresh_cold_extends_reserve_and_serves_all`
- `d232_arrival_pre_cancelled_does_not_change_cohort`
- `d232_cancel_active_before_and_after_held_row`
- `d232_purge_parked_after_held_emits_one_orphan_cancel`
- `d232_purge_active_after_held_empties_cohort`
- `d232_expiry_boundary_sends_one_orphan_cancel`
- `d232_release_guards_yoco_empty_cohort_and_no_deadline_extension`

Each full-loop test prints `D232 <case>: batches=... grants=... staged_rows=... outcomes=[(id,kind,tokens,done_batch,emitted)] ...`; compare lines against `results.txt`. For the mutant, re-apply a fresh copy and run `d232_arrival_fresh_cold_extends_reserve_and_serves_all --exact`; expect failure (8 deadline outcomes instead of 9 lengths).

Note: deterministic mixed-floor refusals rely on the unmodified default decode EMA 70.4 ms and row floor ≥10 us (`minimum * 400 > 10 s` before any decode step); non-full mixed/pure chunks use request `prefill_chunk=16`; pure full chunks use solo 4096. No sleeps, wall-clock delays or future-token selection.

## 5. Oracle execution

Command (run twice, outputs byte-identical):

```bash
cd work/d232
TMPDIR="$PWD" flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 \
  taskset -c 0 prlimit --as=450000000 -- python3 -B oracle.py | tee results.txt
```

`oracle.py` is integer-only, no floats/clock/engine. `results.txt` has H baseline control (102 batches, 1 length + 7 deadline), MB8 unchanged control (802 batches, 8 lengths), all arrival/cancel/purge/mutant cases, release seam and expiry boundary. Direct release/expiry lines are asserted in `main()`.

## 6. Known 900th-call mock abort (not edited)

Existing MB8 test `mb8_truncated_observation_never_reports_a_deadline_refusal` uses `fatal_after: Some(900)`. The 900th mock call returns `HM_ENGINE_E_HIP` before emitting, so the coordinator's earlier run observed `left: 100, right: 101` at `src/ffi.rs:12074` in `mb8_step`/assertion path. This lane leaves that assertion and test untouched, as required. It is a pre-existing MB8 fixture issue, separate from D232.

## 7. Evidence statuses, cost and gaps

- **Verified here**: all pinned input checks except missing `b-worker/PLAN.md`; source-level path citations; oracle positive/control/mutant/direct checks executed twice under lock 0 at 450 MiB cap; patch application with zero fuzz on a private copy; delimiter/placeholder static checks of the test delta.
- **Not verified here**: Rust compile/run/format/clippy (forbidden in this lane; L0), real engine/router/GPU behavior, native token parity, throughput, hardware, deployment, review/approval. The fresh-cold arrival shows a +100 engine-call held-row delay (reported, not hidden); continuous fresh cold arrivals can extend this further. YOCO cannot be acquired by a brand-new job at this boundary while another active row exists; covered at predicate/final-flag seam.
- **Cost**: Rust delta is ~1,193 patch lines of test-only code; mock validation checks every prompt row once and runs in-process with no sleeps. Oracle run is seconds/bounded RSS.
- **Named next test for coordinator B**: compile and run the seven `d232_` tests on H+MB8+fixture, compare printed outcomes/staged rows against `results.txt`, then apply `mutant_release.patch` and confirm `d232_arrival_fresh_cold_extends_reserve_and_serves_all` fails with 8 deadline outcomes; separately triage the 900th-call MB8 mock abort without changing its assertion.

## 8. Artifact hashes

See `manifest.sha256`. Key hashes:
- `oracle.py` `55f618c8060c311f9e3ae6e0ad911d1454723de901fddfc59627218662a9668d`
- `results.txt` `55be6dea6fe3c19b4537571667afbb563e44566dcd67aafcf4bca6469911ad2b`
- `d232-test.patch` `ea50ced05a175b311b9931d8c1efd1465871ca7cb262b69846d08bc568355016`
- `mutant_release.patch` `095e187c1053bf5fe1f78d15d87fa1a60e53357310142d5e05d53faab7d7c04f`
- `PLAN.md` `b29f1e7338f0016fc3dd6d5dc84075a1144011d86b0922fea065d1c27ab36445`
- `inputs.sha256` `1d30fadc6f8320cc7eecbdec88e855d06c610a974614127c8b41507d1c7984b9`
