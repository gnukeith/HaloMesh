# D221 report — protect active decode and concurrent cold progress without earlier refusal

Development research only. **L2 deterministic integer replay + source-level delta and
static checks.** No Rust/Cargo compilation, no engine/hardware run, no network/service,
no commit, no approval. All artifacts are in `work/d221` of this assigned worktree.
Owner lock 11; one job. Coordinator B is the integration owner and sole consumer.

## 1. Decision

**Implementable alternative found: D221-P.** It preserves the 400-committed-tokens /
complete 10 s floor for every active decode stream, preserves the 250 ms cold-progress
deadline, preserves the first-token anchors (61,200 / 86,200 us on the a155 two-decoder
schedule), the full unrelated 409,600-token prompt, the 512-row prefill cap, the
8,192 output allowance, and door/admission lease accounting. It uses **control only**
for the refusal regression: `MixedBudget::grant` and all gate constants are
byte-identical to H. The delta keeps D172's honest window accounting (retain history
across non-delivery steps, record every committed decode-turn token, right-limit /
duplicate record check, pace-aware slack) and adds:

1. **Door control.** A newly submitted cold request (`input_len >= COLD_PREFILL`) is
   held in the existing job queue while another cold prefill is active or while any
   active decoder has not filled its 400-token history. Active decoders keep running
   pure decode batches (`run_decode_batch`), which deliver real tokens and fill the
   window lead. No prefill is faked, no queue entry is admitted secretly, and non-cold
   tool-return prefills are never held. The cold progress anchor is stamped at actual
   admission for a non-resumed cold sequence (not at the earlier submission lease
   timestamp).
2. **Pure-decode lead control.** After admission, when the cold prefill is the chosen
   mixed candidate and the unchanged gate's grant is absent or below the EMA-stable
   chunk target `n_decode * prefill_us_per_tok / 10 + 1` rows (the point where the
   9/10 integer EMA no longer rises), and a pure decode step still fits under the
   250 ms progress deadline and the progress-age limit is not what capped the grant,
   the worker runs a real pure decode batch instead of the mixed batch. Otherwise the
   mixed batch proceeds with the gate's grant; a missing grant is rejected only when
   pure decode cannot fit before the progress deadline.

No artificial pause (pure decode batches emit real tokens for all active decoders),
no hidden admissions, no gate/constant change, no change to the 409,600 prompt, cap,
8192 output allowance or tenant/scope isolation.

## 2. Inputs verified and missing-input note

All referenced inputs were accessible and hash-checked (`inputs.sha256`):

- `Q/b-worker` (`REPORT.md`, `H.sha256`, `Q.sha256`, `rendered.sha256`, `debt.rs`,
  `generate.py`, `oracle.py`, `predicted.txt`) — `b-worker/manifest.sha256` lists
  `PLAN.md`, which is **absent from the b-worker directory**; its manifest hash
  `723690b2...c908` matches `Q/a155/PLAN.md` byte-for-byte, so the content is
  available in the referenced `a155` packet. Everything else in all four input
  manifests verifies (`sha256sum -c --quiet`: `d172`, `a155`, `mb8` OK; `b-worker`
  OK ignoring the missing PLAN.md).
- `Q/d172` (`minimal_window_debt.patch` sha256 `8fc78d3b...219d`, `window_debt.rs`,
  `REPORT.md`, `PLAN.md`, `test-output.txt`, `run.sh`)
- `Q/a155` and `Q/mb8` packets; `Q/{wave-c,wave-b,brief}.md`, parent `cycle/brief.md`,
  `frontier.md`, `review policy`, `events.md`.
- `H/src/ffi.rs` `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`
  and `H/src/scheduler.rs` `6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41`
  (H = `review/reference-v8/control-plane`).

Pinned input hashes are in `inputs.sha256`.

## 3. Independent replay and validation

`replay.py` is a standalone stdlib integer model of the pinned H worker/scheduler and
D172 source paths: step ids, H `begin_step` clearing, D172 record/slack, both window
implementations, `MixedBudget::grant`, admission queue and leases, purge/expiry orphan
cancel timing, pending-cancel completion (a refused cold completes one engine step
later), warm-up EMA calibration, divergent token counts, door hold/wait, delayed
steps, full per-stream rolling-window audit (integer nanoseconds; half-open `[s,s+10s)`
plus right-limit successors `t+1ns`, endpoints, terminal silence), worst gap, refusal
list, and door accounting.

**Independent validation against the pinned Rust run in `b-worker/coord.log` /
`predicted.txt`:** all 12 H/D172 rows (none/purge/expiry × 10000/9750 us) match
exactly on `(cancel_step, start_us, next_rows)`, grants, rows, refusal completion
time, per-stream `(min, bad)` and completion times (`a155_check.txt`, 0 mismatches of
12). E.g., H purge 9750: cancel `(41, 1011200)` next 51, 414 grants, 21,089 rows,
refusal 10,464,700, D1 `(399,18)`, D2 `(399,17)`; D172 purge 9750: cancel
`(41,1011200)` next 16, 230 grants, 8,344 rows, refusal 5,809,602, D1 `(668,0)`,
D2 `(669,0)`.

Reproduce (locked core 11, one job):

```bash
cd <this worktree>/work/d221
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11
flock -x "$LOCK" taskset -c 11 python3 replay.py --a155
flock -x "$LOCK" taskset -c 11 python3 replay.py --matrix --summary --json matrix.jsonl
```

`matrix.jsonl` has 68 deterministic scenarios (H 21, D172 21, D221 26); the summary
matrix is captured in `matrix.summary.txt`, and `matrix.jsonl` holds full per-stream
records. No wall clock or randomness; all times are integer microseconds.

## 4. Matrix results

### 4.1 Two-decoder 9750 us baseline (purge / expiry, 8192 output allowance)

| arm | case | floor min / bad starts | worst gap us | refusals | refused rows / completion us | cold first token / cold time from arrival us |
|---|---|---|---|---|---|---|
| H | purge | **399** / 18,17 | 50,000 | 1 | 21,089 / 10,464,700 | none |
| H | expiry | **399** / 19,18 | 50,000 | 1 | 21,140 / 10,489,700 | none |
| D172 | purge | 668,669 / 0,0 | 41,250 | 1 | 8,344 / 5,809,602 | none |
| D172 | expiry | 666,668 / 0,0 | 41,250 | 1 | 8,395 / 5,834,602 | none |
| D221-P | purge | **400,400 / 0,0** | 120,000 | **0** | — | 184,151,200 / 184,065,000 |
| D221-P | expiry | **400,400 / 0,0** | 120,000 | **0** | — | 184,151,200 / 184,065,000 |

H reproduces the 399-token complete-window violation and refuses cold at 10.4647 s
(purge, 9750). D172 restores the floor (0 violating starts) but refuses cold at
5.8096 s after only 8,344 rows (row EMA 688). D221-P completes the full 409,600-row
cold prompt with zero floor violations and zero refusals; decoders emitted
7,652 / 7,651 tokens at the cold first token (≤ 8,192 allowance), 2,821 mixed grants,
row EMA 250, max chunk 431 ≤ 512, min non-tail chunk 58 ≥ 16.

Both deadlines: `min_window ≥ 400` and `bad_starts = 0` for every stream in every
non-witness D221-P scenario; `worst_gap` (including terminal silence) is 120,000 us
normally, 145,000 us with a late 25 ms delayed step at n=8, and ≤ 250,000 us always.
Cold progress `on_time` never exceeded 250 ms.

### 4.2 Required coverage (all D221-P scenarios green; all 68 rows in `matrix.jsonl`)

| requirement | scenarios | D221-P result |
|---|---|---|
| cancel/purge after 40 events | purge, 2/4/8, both decode speeds | cancel orphan 25 ms step executed; 0 floor violations; cold completes |
| expiry (1 s TTL, orphan next loop top) | expiry, 2/4/8 | same, cancel one step later than purge; 0 violations; cold completes |
| 25 ms interruption | purge/expiry cancel; standalone 25 ms steps at 1.5/3 s and 10/20/30 s; 25 ms delay immediately after mixed at 100/300/500 and 3× consecutive at 100; n=4/8 | recovered by pure decode lead; min window 400; worst gap ≤145 ms |
| multiple delayed steps | int 1/3 s, int 10/20/30 s, delay-after-mixed 25 ms ×3 separated and ×3 consecutive (75 ms) | all pass, 0 refusals, row EMA 250–251 |
| divergent decoder speeds | `[2,1]`, `[1,2]` n=2; `[2,1,1,1]` n=4; `[2,1×7]` n=8; decode 10000 `[2,1]` n=2 and n=8 | slowest stream governs; fast stream reaches its 8,192 token cap exactly (charged, `tokens_at_cold = 8192`), slow streams 7,804–7,971; 0 floor violations; cold completes |
| 2/4/8 decoders | purge + expiry (+ divergent) | cold first token 184.065 s (n2), 182.032 s (n4), 182.663 s (n8); tokens at cold 7,652 / 7,591 / 7,641; all ≤ 8,192; max chunk 425–431 ≤ 512 |
| queued cold arrivals | `queue_delay=300 ms` (arrival later) and `queue_wait=300 ms` (submitted at 86,200 us, admission held 300 ms) | D221-P holds at door until windows full (admit 4,001,450 us; anchor = admission), charges queue wait 3,915,250 us, completes; H and D172 keep submission anchor 86,200 us and refuse with 0 rows at 388,450 us detected / 398,200 us completion (age 302,250 us > 250 ms) |
| queued second cold | `cold_count=2`, n=2 | first cold completes 184.065 s; second admitted at 188.041 s after first cold's decoder window fills, completes first token at 373.253 s; no refusals; all leases 0 |
| no-gap / 10,000 us negative controls | none / 10000 purge | H and D221-P clean (H min 435/436 or 709/711, bad 0); D172 still refuses (4.81 s at 10000) |
| 8192 output allowance | all scenarios | `tokens_at_cold ≤ 8192` for every active decoder stream; non-divergent max 7,962 (n2 decode 10000), margin ≥ 230 tokens; divergent fast streams use exactly 8,192 and exit |
| cap / grant bounds | all | mixed grants 16..=512 or exact remaining tail `<16`; max observed 432; request cap 512, latency max 512, ring cap respected |
| door accounting | all | admitted = submitted, refusals charged with rows/time, leases open = 0 at shutdown, purge/expiry parked lease released at 1.01 s/expiry, running/KV zero in Rust fixture |

H floor violations appear in 10 of 21 H scenarios; D172 has 0 floor violations in all
21 but refuses cold in all 21. D221-P has 0 floor violations in 26 of 26 and refuses
only the two deliberate infeasibility witnesses (`rows = 18,306` each, charged).

## 5. Minimal infeasibility witness and budget (fixed calls)

Fixed-call D221-P is feasible for all required 25 ms / multiple-delay / 2-4-8 /
divergent / queued cases, but a single contiguous delay after a saturated mixed step
eventually exceeds the slack-recovery budget. With integer search at mixed step 100
(n=2, decode 9750 us, row 250 us):

- **Minimal witness:** delay **91,001 us** immediately after mixed step 100 →
  D221-P refuses cold: detected 11,356,451 us, completion 11,366,201 us, rows 18,306
  charged, floor min 521 / bad 0, decoders finish 8,192 tokens, worst gap 120,000 us.
- **Boundary pass:** **91,000 us** → 0 refusals, cold first token 187,813,780 us,
  cold time 187,727,580 us, row EMA 258, tokens at cold 7,878 / 7,877, floor 400/0.
- **Progress-deadline witness:** a **235,000 us** contiguous delay after mixed step 100
  leaves less than the minimum mixed step before `MIXED_GAP = 250 ms` → refused at
  11,363,950/11,373,700 us with 18,306 rows; floor stays 506/0, worst gap 244,750 us.

Precise budget, from source constants at `MIXED_GAP = 250,000 us`:

- On-progress anchor hard progress bound:
  `D_progress_max = MIXED_GAP - minimum_step_us`,
  `minimum_step_us = decode_us + 2000 + (n + 16) * row_us`.
  At decode 9750 / row 250: **233,750 us** (n=2), **232,500 us** (n=4),
  **230,250 us** (n=8). Any contiguous non-delivery gap above this cannot fit even the
  smallest legal (16-row) mixed step after the anchor; no control can satisfy both
  deadlines. A gap ≥ 250,000 us is impossible under the 250 ms progress deadline.
- Slack-recovery bound at a saturated mixed boundary (n=2, decode 9750, row 250):
  each pure decode step restores `G = 2000 + (n + 16) * row = 6,500 us` of slack
  headroom while spending `decode = 9,750 us`; pure recovery must fit
  `D + p*decode + minimum_step <= MIXED_GAP` and `p*G >= D`, giving
  `D_rec <= G * (MIXED_GAP - minimum_step) / (decode + G)`
  = `6500 * 233750 / 16250 = 93,500 us` upper bound; measured integer boundary is
  **91,000/91,001 us** at mixed step 100 (phase/one-row remainder). n=8: `G = 8000 us`,
  `minimum_step = 19,750 us`, bound `8000 * 230250 / 17750 = 103,808 us` (not integer-
  searched in full matrix).
- Smaller/faster step sizes: to tolerate a post-mixed delay `T` (below the progress
  bound), need `G * (MIXED_GAP - decode - G) / (decode + G) >= T` where `G = 2000 +
  (n + 16)*row`. For `T = 100 ms` at n=2 and row 250 this requires `decode_us ≤ ~8,758`
  (≈1 ms faster than 9,750 us), or a proportionally smaller fixed/row cost; reducing
  `row` alone shrinks `G` and hurts, while increasing `G` via a larger minimum chunk
  helps until the minimum-step term dominates. For `T >= 233,750 us` at n=2 no
  positive step size can fit both the 250 ms progress deadline and the final mixed
  step. For the 8192 allowance budget, the measured requirement is ≥ 7,652 tokens at
  n=2 d9750 (≥ 7,962 at d10000, ≥ 7,641 at n=8; ≥ 7,878 under a 91,000 us delay);
  smaller/faster step sizes reduce the steady-state pure-decode count but the
  admission-fill lead is fixed at 400 tokens per active decoder window.

## 6. Delta (minimal H patch)

`d221_policy.patch` (430 lines, applies with `patch -p1 --batch --fuzz=0` to H;
dry-run applied to a private H copy and reproduced patched hashes exactly):

- `src/scheduler.rs`: replaces `DecodeWindow` step-id clearing with retained history;
  `record` gains the honest right-limit/duplicate check; `slack` gains pace-aware
  catch-up (D172 accounting); adds `pub(crate) fn is_full`. `MixedBudget::grant` and
  all constants (`FLOOR`, `WINDOW`, `MIXED_GAP`, `MIXED_FIXED_US`, min/max chunk) are
  untouched. Existing scheduler test renamed/updated to assert retained debt across a
  non-delivery step and reject overflow; duplicate right-limit boundary test added.
- `src/ffi.rs`: D172 token recording in `run_decode_batch`, `run_prefill_batch`,
  `run_mixed_batch` (remove `begin_step`); admission door control
  (`cold_is_waiting_at_door`, pop predicate) and cold admission progress anchor;
  control `defer_mixed_for_decode` invoked from `run_mixed_batch` to run a real pure
  decode batch when the gate grant is absent/below EMA-stable target and progress
  age permits. No gate formula, constant, refusal message, timeout, cap, output
  allowance or lease accounting was changed.

Patched source hashes: `src/ffi.rs`
`6a839975c3c3c6d1046fe6807117da773cbde3aff8bb020ec5a17780b600cbaf`,
`src/scheduler.rs`
`b5dea15be721f156a42c3bd76173f591bc125c3558448c10c9d690e3b337bab2`;
patch sha256 `fdcdb9d10b09f561251956836e7d25369673283e75e8991895df22e0dd8b4766`.
Brace counts balanced; no TODOs, `unsafe`, suppressions, `dbg!` or `println!` added.

[Local workflow details omitted.]

`rust_gen.py` + `d221_test.rs` are adapted from the pinned b-worker/a155 runner and
drive the real `EngineWorker` with a mock FFI only. `rust_gen.py` embeds the exact
pinned scheduler/FFI sources and redirects only EngineWorker clock reads to the
thread-local logical clock; arm pins:

- H `(f4f33493…a334, 6cd7099d…ce41)`
- D172 `(16d6e046…ef36, 60cfd712…77a1)`
- D221 `(6a839975…cbaf, b5dea15b…bab2)`

The test sets decoders `max_tokens = 8192` (the 8,192 output allowance), keeps the
full 409,600-token prompts (decoders: 409,472 warm rows + 128 tail rows; cold:
unrelated 409,600 rows and 1-token completion so cold first token is the measured
endpoint), exercises purge/expiry/NoGap at 9750 and 10000 us (FailedPurge retained
for H/D172 controls), and asserts: first tokens 61,200/86,200 us; H purge/expiry
9750 witness `min = 399` with `bad > 0`; D172/D221 `bad = 0` and `min >= 400`;
worst gap ≤ 250,000 us; D221 cold completes Length with `input_tokens = 409600`,
`output_tokens = 1`, `cold_rows = 409600`, first cold grant step > 100 (door hold),
tokens at cold first token ≤ 8192, grants 1000–3000, all cancels/leases/running/KV
accounted and zero at shutdown; H/D172 cold refused with the exact deadline error.
The generator was rendered statically for H, D172 and D221 (balanced braces; renders
13,591 / 13,678 / 13,797 lines; D221 render sha256 `a2130967…9824`) but **not
compiled or run here**.

Coordinator command sketch (private copy of H, private Cargo target, manifest checks
from the coordinator's build environment — not run in this lane):

```bash
# apply delta to private H copy and run the named test for each pinned arm
cd <private H copy>
python3 <packet>/rust_gen.py H . > tests/d221_h.rs
# D172: apply Q/d172/minimal_window_debt.patch to another private copy, generate
# D221: apply <packet>/d221_policy.patch to another private copy, generate
python3 <packet>/rust_gen.py D172 <d172-copy> > tests/d221_d172.rs
python3 <packet>/rust_gen.py D221 <d221-copy> > tests/d221_d221.rs
cargo test --offline --locked -j 1 --test d221_h --test d221_d172 --test d221_d221 -- \
  ffi::tests::d221::worker_service_debt --exact --test-threads=1 --nocapture
```

Expected per arm: 3 printed schedules × 2 decode speeds (NoGap/Purge/Expiry) and the
extra FailedPurge for H/D172; H reproduces 399 on purge/expiry 9750, D172 refuses all
cold with 0 floor violations, D221 prints `emitted=[0,1,8192,8192,1]`, `cold_rows=409600`,
grants 2,821 (9750) / 2,907 (10000), floor min 400 / bad 0. Coordinator should run
`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and the control-plane
test suite on the patched copy; format may need a touch-up.

## 8. Evidence level, cost, uncertainty, gaps

- **L2** deterministic integer replay and **source-level L1** patch/static checks;
  **L0** for the uncompiled Rust fixture. No L3 host run, no hardware, no native
  weights, no throughput or TTFT claim.
- Cost of the policy: cold admission is delayed by the lead fill (400 decoder tokens
  at pure-decode spacing: 3.915 s on the a155 9750 schedule, 4.015 s at 10000 us;
  n=4 admission 4.086 s, n=8 4.256 s). Cold first token moves from never (H/D172
  refusal) to 184.0–190.4 s after arrival on the synthetic schedule; total cold
  completion time is ~182–190 s plus 540 decoder pure-decode steps after cold first
  token. Pure decode steps spend decoder output tokens; measured worst concurrent
  usage 7,962 of 8,192 non-divergent, and exactly 8,192 on a 2×-speed fast stream
  (which then exits while slow streams complete). No speed claim is made; this is a
  deadline/refusal policy result under the synthetic cost model.
- Assumptions: synthetic mixed cost `decode + 2000 + (chunk + n_decode) * row` from
  a155; pure decode = decode; 250 us/row; warm-up for n>2 calibrated to row EMA 250;
  divergent streams modeled as different accepted token counts per step (same step
  time); solo cold pure-prefill fallback (not used in the single-cold matrix; used
  only if decoders finish before cold) at 400 us/row. Real engine per-step costs and
  tool-return preemption/5xx paths are not measured here.
- Gaps: (1) `cold_is_waiting_at_door` keys on `input_tokens.len() >= COLD_PREFILL`
  before prefix attach; a prefixed cold prompt that would reduce below 409,600 is
  conservatively held, and a non-cold request that is held only if cold; (2) the
  queued-anchor fix applies only to non-resumed cold sequences, leaving the existing
  resumed-tool-return behavior/test unchanged; (3) admission hold interacts with
  `max_batch_seqs`, YOCO and live-prefix deferral not exhaustively replayed (the
  first check is inside `admit_pending`'s existing filter); (4) a contiguous delay
  beyond ~91 ms (n=2) / progress bound is honestly refused, with the witness/budget
  above; (5) H/D172/FailedPurge legacy behavior in the Rust fixture not changed; the
  old a155 fixture keeps its own assertions.
- Exactness: all times integer microseconds/ns; no floating-point decisions added;
  `MixedBudget::grant` unchanged; no re-quantization/native weights involved.

## 9. Integration and named next test

Coordinator B: (1) verify `inputs.sha256` and artifact `manifest.sha256`; (2) apply
`d221_policy.patch` to a private H copy; (3) run the generated Rust test for H, D172
and D221 plus fmt/clippy/full control-plane tests; (4) compare printed per-stream
totals with this report; (5) decide whether the door-hold admission latency and the
8192 output-token consumption are acceptable service contract. **Named next test:**
on a dev build with the patched delta, run a real-worker trace with a short
tool-return prefill arriving during a cold mixed prefill (tool continuation ≤500 ms)
and a queued cold arrival behind live-prefix/YOCO deferral, recording admission,
first token, per-step times, rolling windows and lease counts; then a matched
dev-only hardware replay before any speed or TTFT qualification.

## 10. Artifacts and checksums

See `manifest.sha256` in this directory. Key artifacts: `PLAN.md`, `REPORT.md`,
`replay.py`, `matrix.jsonl`, `matrix.summary.txt`, `a155_check.txt`,
`d221_policy.patch`, `rust_gen.py`, `d221_test.rs`, `inputs.sha256`.
