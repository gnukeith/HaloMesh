# d155 Core 6 challenger report

## Decision

No. Under H plus `mb7-loop.patch`, the interleave, admission, progress-clock, and decode-window decisions do not preserve the stated service semantics or the >=400 committed tokens in every complete 10 s active-decode window across new-arrival, tool-return, idle-expiry, cancellation, and progress-reset transitions.

Evidence level: **L2 simulation plus exact unit arithmetic**, not L3/L4/L5. No Rust/Cargo, upstream execution, hardware, network, checkout edits, or delegation. The model matches H's scheduler unit expectations and `cold-v2` warm-age grid exactly.

Three independent executable counterexamples were found. Shortest overall disproof is **S0** (2 requests, 1 engine step). Shortest patch-caused disproof is **S1** (3 text-only requests, 3 prefill steps). Shortest 400-window worker disproof is **S2** (3 requests, injected purge/expiry, one standalone cancel step, complete 10 s window with 399 tokens on both engine-callback and zero-delay client timelines).

## Inputs and references

- H gateway: `reference-v8/control-plane/src/ffi.rs` (sha256 `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`) and `src/scheduler.rs` (`6cd7099d7885cbf0008ecb118cc724d6edc07966b398ea183f890783d1d0ce41`).
- Patch: `compare-v1/mb7/mb7-loop.patch` (`7f22a5554704861af54acbb2efe4c8e10563785d10cf0cf6c1642f810da84b57`).
- Cold harness: `compare-v1/cold-v2/cohort.rs` (`92759a21cd0764a1a4ba4e951e144c1ba6f2a25137374bfb417ac8aed4f90773`).
- Required semantics: `compare-v1/events.md` (`98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d`), especially line 3.
- No other reports were read.

## Source path and cost that matters

- Admission stamps `progress_at` from `lease.admitted_at` at `ffi.rs:3501` and installs it at `ffi.rs:3731`; `tool_reserved` starts true at `ffi.rs:3733`. `Send`/parked resume uses the new turn's lease origin captured before the parked lease swap (`ffi.rs:3501-3510`); runtime tests already assert this (`ffi.rs:6785-6786`).
- Pure-prefill selection is by `(offset == 0, remaining)` plus cursor/seq id (`ffi.rs:3955-3982`). The patch adds `initial_grant_interleave` (`mb7-loop.patch:24-61`), invokes it in `run_prefill_batch` (`mb7-loop.patch:66-74`), and stamps `progress_at = Instant::now()` after a successful pure step (`mb7-loop.patch:78-88`).
- Mixed admission picks the oldest cold (`ffi.rs:3984-3993`), takes `age = now - progress_at` at `ffi.rs:4003`, and rejects the cold if `MixedBudget::grant` returns `None` (`ffi.rs:4024-4031`, `scheduler.rs:737-791`). The precheck at `scheduler.rs:771-777` rejects whenever `minimum * 400 + 2 * extra > 10 s`; with H's un-warmed defaults (`decode = 70.4 ms`, `row = 1.39 ms/tok`, one decoder), `minimum = 96.03 ms`, so this is `38.41 s > 10 s` on the first mixed decision. No cold can mix until the EMA is warmed down.
- Mixed post-step logic computes cold age (`ffi.rs:4235-4242`), updates the chosen sequence's clock (`ffi.rs:4239`), records decode windows only when the decode is non-terminal (`ffi.rs:4259-4264`), and overwrites any non-`Err` cold terminal state with `Rejected` if `on_time` is false (`ffi.rs:4266-4273`).
- `DecodeWindow::begin_step` clears the token history on any non-consecutive step id (`scheduler.rs:664-672`); `record` uses worker-side `Instant::now()` after the engine step (`ffi.rs:4260-4263`) and accepts equality (`<= WINDOW`, `<= MIXED_GAP`) (`scheduler.rs:674-684`); `slack` reserves future `minimum` step cost per token occurrence plus two reserved `extra` slices (`scheduler.rs:687-726`).
- Cancellation/purge of a parked user emits orphan cancels and calls `send_cancel_only` synchronously (`ffi.rs:4560-4586`); parked expiry adds orphan cancels (`ffi.rs:2853-2868`, sent at `ffi.rs:4656-4662`). Each standalone cancel step consumes a step id without a decode slot. `run_mixed_batch` still sees mixed prefill+decode, but next `begin_step` clears the decoder history.

## Bounded search and executable artifacts

- `model.py`: independent integer-nanosecond discrete-event model of admission, parked resume, pure/mixed/decode runs, purge/TTL expiry, pending cancels, step ids, `DecodeWindow`, `MixedBudget`, EMA updates, engine callback and client receipt timelines, and complete-window checks.
- `search.py`: self-tests, bounded semantic grid, bounded purge/cancel sweep, deterministic schedules, negative controls, overwrite fixture, client-timing separation.
- `result.json`: serialized results from the last run.
- Reproduce: `cd work/d155 && ulimit -c 0 -f 16384 && PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" python3 search.py > result.json`.
- Exactness: integer ns for decisions; microsecond truncation for EMA mirrors `Duration::as_micros()`; no wall-clock or floating point in model decisions. The model's `DecodeWindow`/`MixedBudget` matches H scheduler test values `[50,50,None,None]`, `376`, `512`, `None`, late-replacement true/false, and the `cold-v2` `warm_age_ns` grid `[51,51,50,16,None,None]`.

## Shortest disproof: S0, zero-work refusal (2 requests, 1 engine step)

Classify: **shortest overall service/clock disproof**; not introduced by the patch and not fixed by it. It rejects a valid new arrival before any work on it.

Config: patch on or off; `ema = {prefill_us_per_tok: 250, decode_step_us: 10_000}` (the calibrated values used by H scheduler tests and `cold-v2`), `solo_prefill_chunk = 4096`, default latency budget, `stage_prefill_tokens` present, mixed enabled.

Deterministic schedule:
1. At `t = 0`, submit and admit A (`rid=1`, prompt `409600`, `max_tokens=1`) and B (`rid=2`, prompt `4096`, `max_tokens=2`). Both leases have `admitted_at = 0`.
2. Pure `choose_prefill` orders by `(offset == 0, remaining)` and picks B (`4096 < 409600`). Engine prefill B consumes `4096` rows; set that mock step duration to `235 ms` for the exact grid boundary, or `260 ms` for a robust Rust schedule. B emits its last-chunk token, becomes `prefill_done` and (because `max_tokens=2`) a decode.
3. At the next iteration, `has_decode` and `has_prefill` are true. Mixed picks cold A (`oldest_cold`). With `now - A.progress_at = 260 ms`, `adaptive_chunk`/`MixedBudget::grant` returns `None` (limit is already below `fixed` or zero). H sets A terminal `Err(Rejected("mixed prefill cannot meet decode or progress deadline"))` before any A slot runs.
4. Observed model result: A rejected at `t = 260 ms`, `prefill_offset = 0`; B decodes and completes `Ok(Length)`; patch-off is identical.

Boundary/negative controls:
- B duration `234 ms`: A is not rejected at `t = 234 ms`; a mixed step is granted (first grant 16 rows in S0 context).
- B duration `235 ms`: A is rejected at `t = 235 ms` in the exact grid, because `row_ema = 230 us`, `fixed = 12.230 ms`, `minimum = 15.910 ms`, and limit `= 250 - 235 = 15 ms < 15.910 ms`.
- `patch=False` with `260 ms`: same rejection, so this is an existing admission/clock failure that the new interleave does not repair.
- The default un-warmed H EMA fails earlier for a second reason: `minimum*400 > 10 s` at `scheduler.rs:771-777`, independent of age.

What executes: yes, standard text-only `EngineWorker` path with `stage_prefill_tokens` and mixed enabled. The engine mock need only delay B's 4096-row prefill step to 260 ms; H accepts any elapsed duration and updates its EMAs from it. No image/vision hook is needed.

## Patch-caused disproof: S1, interleave ages a progressing cold (3 text-only requests)

Classify: **shortest patch-caused service/clock disproof**. Patch-off control completes all three `Ok(Length)`.

Config: same EMA `(250 us/row, 10 ms/decode)`, default latency budget, text-only, patch on.

Deterministic schedule:
1. At `t = 0`, admit C (`rid=1`, prompt `32`, `max_tokens=1`) and A (`rid=2`, cold `409600`, `max_tokens=2`). Submit B (`rid=3`, prompt `4096`, `max_tokens=2`) at `t = 5 ms` (during C's step).
2. Step 1, `0..10 ms`: pure prefill C, chunk 32, last, emits 1 token; C reaches `max_tokens=1`, terminal `Ok(Length)`. It will produce a pending cancel, and B is now queued.
3. Step 2, `10..20 ms`: pending cancel from C is non-empty and B is queued, so `has_other_ready` is true and `can_yoco` is false for A. Pure prefill A runs chunk `4096` (`pos=0..4096`), slot 2 carries cancel for C's seq. Completion of C runs after the step. Patch stamps A `progress_at = 20 ms`.
4. At `20 ms`, admit B. Pure `choose_prefill` selects started A (offset `> 0`) over B. Patch `initial_grant_interleave` sees A remaining `405504 > 4096`, no active YOCO, A not mixed, and eligible B at offset 0; it hands this step to B.
5. Step 3, `20..280 ms`: pure prefill B consumes its `4096` rows in one step (set duration `260 ms`), emits 1 token, becomes decode. Patch stamps B `progress_at = 280 ms`; A remains at `20 ms`, `offset=4096`.
6. Iteration at `280 ms`: mixed cold A, chosen A; `age = 280 - 20 = 260 ms > 250 ms`. `adaptive_chunk` returns `None` (`MIXED_GAP - age = 0`), so A is set `Err(Rejected("mixed prefill cannot meet decode or progress deadline"))` with `offset=4096` and no mixed step runs for A.
7. Patch-off control: A continues 100 pure chunks of 4096, finishes, B and A complete `Ok(Length)`; no rejection.

Vision-enabled 2-request variant: replace C with `A.images` non-empty on a cold A (`409600`, `max_tokens=2`) to suppress YOCO without a helper request; A takes its first 4096 chunk at `0..10 ms`, B arrives at 5 ms and is admitted at 10 ms, interleave runs B `10..270 ms`, then A is rejected at 270 ms with `offset=4096`. This requires `set_seq_images_scoped`/vision ABI; the text-only S1 above uses only `stage_prefill_tokens`.

What executes: both variants are in-tree FFI paths. S1 text-only requires only the standard ring staging extension. The mock engine plans the 260 ms B step and the 10 ms other steps; no impossible clock or token distribution is used.

## 400-window disproof: S2, cancel/expiry resets decoder clock origin (3 requests)

Classify: **shortest worker-reachable 400 disproof found**. Both engine callbacks and zero-delay client receipts show 399 tokens in a complete 10 s active-decode window; H accepts every recorded mixed step and never rejects D or A until after the window closes.

Config: EMA `(250 us/row, 10 ms/decode)`; default latency budget/mixed enabled; patch on (same result expected with patch off; patch is not on this path while D is the only decode until after A enters mixed); `solo_prefill_chunk=4096`; `max_batch_seqs=64`; default parked capacity/TTL (or TTL=1 s for the expiry variant).

Deterministic schedule (exact ns):
1. `t=0`: E (`rid=1`, user 2, prompt 15, `max_tokens=1`, session key `(2,1,0,...)`, `park_on_finish=true`, lease `admitted_at=0`) arrives. Step 1 prefill `0..10 ms`: chunk 15, last, emits 1 token at `10 ms`; E reaches `max_tokens=1` and is parked with `seq_id=1`, `last_pos=15`, `last_used=10 ms`; no cancel step is sent.
2. At `t=10 ms`: submit D (`rid=2`, user 1, prompt 15, `max_tokens=1000`, lease `admitted_at=10 ms`) and A (`rid=3`, user 1, cold prompt `409600`, `max_tokens=1`, lease `admitted_at=10 ms`). Step 2 pure prefill D `10..20 ms`: chunk 15 (less than 16, so prefill EMA row stays `250 us`), emits D's first token at `20 ms`; D becomes decode.
3. Iteration at `20 ms`: mixed with cold A and decode D. First budget grant: `fixed=12.250 ms`, `minimum=16.250 ms`, `remaining` large, chunk 51; mock mixed step duration = `fixed + 250 us * 51 = 25 ms`, emits one D token at each step end. A's row advances 51; A/D `progress_at` update every step; row EMA remains 250 us by integer update. D tokens occur at `45,70,95,... ms` until the cancellation.
4. At `t=1000 ms`, purge user 2 (admin revoke/cancel). Because the worker is in a step ending at `1020 ms`, it processes the purge at the `1020 ms` loop top. Removing parked E creates an orphan cancel `(seq1, pos15)`. `send_cancel_only` runs a standalone cancel engine step `1020..1045 ms` with duration `25 ms`, consuming `step_id=43` and emitting no D token. (This mirrors `ffi.rs:4560-4586`; an idle TTL expiry with `session_ttl=1 s` produces the same at `park_expire=1020 ms` via `ffi.rs:2853-2868` and `4656-4662`.)
5. At `1045 ms`, next mixed step calls `begin_step(44)` on D's window. Previous `window.step=42` (mixed step ending `1020 ms`), so `42+1 != 44`; `scheduler.rs:665-666` clears all 40 recorded timestamps. The fresh slack imposes a new first-400 deadline from the post-reset origin.
6. Mixed steps resume at `1045..1070 ms` and every `25 ms` after. A is not rejected until `10.480 s` (`reject_pre_step`, offset `21258`), after the violating window has already completed at `10.020 s`. D finishes `Ok(Length)` at `16.315 s` with 1000 tokens.
7. D token timeline: first at `20 ms`; pre-purge mixed tokens `45..1020 ms` (40); cancel gap `1020..1045 ms` has no token; post-purge tokens `1070,1095,...,10020 ms` on the shifted `25 ms` grid.
8. For every window `[20 ms + eps, 10020 ms + eps)` with `0 <= eps < 25 ms`, count is **399** (one slot was consumed by the cancel step, and the reset erased the pre-reset history/origin). The window is fully inside D's active decode interval `[20 ms, 16.315 s]`. `result.json` shows 20 complete-window violations (engine callback) and 20 on the zero-delay client timeline; the representative sample is `[20 ms, 10020 ms)` count 399.

Bounded sweep and controls:
- `search.py` sweeps purge times `200..9500 ms` in 200 ms steps and cancel durations `5, 10, 25 ms`: first hit at `purge_ms=600` for all three cancel lengths (5 ms: 1 violation; 10 ms: 2; 25 ms: 4); chosen schedule uses `purge_ms=1000, cancel_ms=25` for a wide timing margin.
- Negative control no purge: 0 engine violations, 0 client violations. Negative control purge at `9500 ms` (after A's late refusal): 0/0. TTL expiry variant (`ttl_ms=1000`, no purge): 21 engine and 21 client violations.
- If the cancel engine step is omitted or replaced by a mixed step that emits D's token, the grid has no missing slot and the bounded sweep reports no violation.

What executes: standard text-only mixed path with `stage_prefill_tokens`; E parks via a normal terminal `Ok` and R1. Purge via `QueueControl::PurgeUser` is a public admin/revoke path (`FfiBackend::purge_sessions_ack`), and the TTL expiry variant uses `session_ttl=1 s` (default 60 s). The mock engine steps have exact target durations; use a shared start `Instant` and busy-wait/sleep-until absolute target step ends, emitting the decode token at the end of each mixed step before returning, so worker scheduling overhead does not accumulate. The 399-token window count is stable over a 25 ms range of window starts, far above microsecond loop overhead.

## Simultaneous-completion overwrite (fixture-level code defect)

At `ffi.rs:4249-4273`, if the chosen cold prefill is on its last chunk and `apply_track` sets it terminal `Ok` (for example `max_tokens=1` or final token), and either `on_time` was false from cold age or a non-terminal decoder's `window.record` returns false, the final block checks only `!matches!(terminal, Some(Err(_)))` and overwrites `Ok` with `Err(Rejected("mixed prefill exceeded decode or progress deadline"))`.

`make_overwrite_fixture()` exercises one mixed step with:
- Cold A (`total=409600`, `max_tokens=1`, fixture `prefill_offset=409584`, so remaining 16 rows, `progress_at=now-200 ms`), tool_reserved true.
- Decode B (prompt 15, prefill_done, empty window), max_tokens large.
- Mock mixed step duration 60 ms (above the granted ~16 ms estimate; also realizable with callback/step overrun or stale EMA shape). `adaptive_chunk` grants A chunk 16 last. Post-step cold age `=260 ms > MIXED_GAP`, `on_time=false`, A's `apply_track` produces `("ok","Length")`, then lines 4266-4273 overwrite it to `Err(Rejected)`. The fixture reports `overwrite_ok=true`, step slots `[prefill A last 16, decode B]`.

Reachability caveat: setting `prefill_offset=409584` directly is a private unit-fixture shortcut, not reachable from admission in one step. A full admission path needs >=49-50 pure prefill chunks (`solo_prefill_chunk=8192` maximum, cold threshold `409600`) plus mixed warm steps before the final chunk; images can suppress YOCO for the warmup. Treat the fixture as a code-path proof requiring a warmup/overrun schedule for service translation, not as a minimal service schedule.

## Direct `DecodeWindow::record` boundary hole

`self_tests()` constructs a direct `DecodeWindow` history with per-step counts <=8, every inter-record gap <=250 ms, and every `record` returning true:
- `2` tokens at `t=0`;
- `49` calls of `8` tokens at `t=200,400,...,9800 ms` (392 tokens; total 394);
- `6` tokens at `t=9950 ms` (gap 150 ms, total 400);
- `1` token at `t=10000 ms` (gap 50 ms; at `at - times[0] == WINDOW`, accepted by `<=` at `scheduler.rs:675`).

After the last call, right-limit window `[1 ns, 10000 ms + 1 ns)` contains only `399` tokens because both oldest tokens at `t=0` are excluded while the last token at `10000 ms` is included. On the worker path, `slack` may refuse a step before this exact configuration, which is why S2 is the service-reachable 400 disproof; the direct test shows the `record` predicate alone does not enforce the rolling window contract. The bound is equality plus duplicate oldest timestamps; with multiplicity 1 equality is safe under this right-limit rule.

## Client timing and engine completion separation

- H timestamps `DecodeWindow` on the engine worker at `Instant::now()` after the post-step work (`ffi.rs:4260-4263`), not at the engine token callback and not at client receipt. Production HTTP streams tokens through `TokenRing` and an independent SSE consumer (`http.rs` ring/SSE path), so client receipt can lag or burst; `events.md:3` requires actual delivery times and separate callback/receipt counts.
- `client_timing_separation()`: engine emits 1 token every 20 ms for 12 s (600 tokens, 50 tok/s); a client delivery stall buffers 150 tokens from 7.5 s to 10.5 s inside the 1024-slot ring and delivers them in a burst at 10.5 s. Engine minimum complete 10 s window = 500; client minimum complete window = 350; client window `[0,10 s)` = 375. Both timelines are deterministic; no ring overflow (150 < 1024).
- In S2, even the engine callback timeline (zero client lag) violates with 399, so S2 is not a client-lag artifact. For a real Rust test, timestamp both the `TokenSink::emit` callback and an independent client receipt sink; do not infer client 400 from the worker's `DecodeWindow` result.

## Idle return, cancellation, and progress reset coverage

- **Idle return before expiry**: `idle_return_probe()` parks turn 1 (15-token prompt, 1 token), waits 1 s, resumes with turn 2 (input 31 = 16 prefix + 15 suffix, new lease at `1000 ms`). The admitted active sequence has `progress_at == 1000 ms`, `resumed=true`, `total=15`, fresh window. It uses the new turn lease, not the stale turn-1 lease (`admit` event at `1000 ms`; both turns complete `Ok(Length)`). This specific clock origin is preserved in the model/H.
- **Idle expiry**: with `session_ttl=1000 ms`, `expire_parked()` removes E at `1020 ms`; `run()` sends the orphan cancel at the following loop top; the same step-id gap/reset as S2 produces 21 complete-window 399 violations (engine and client).
- **Cancellation/purge**: admin purge of parked user 2 (S2) or an idle parked expiry both call standalone cancel engine steps, consuming a step id and a decode slot without emitting a token. `begin_step` sees the gap and clears decoder history (`scheduler.rs:665-666`), moving the 10 s origin and losing the missed slot from the check. This is the core progress-reset / clock-origin defect.
- **Progress reset in patch**: `progress_at = Instant::now()` after a successful pure prefill (`mb7-loop.patch:86`) makes S1 possible by keeping A's clock fresh through its chunk and then letting B's 260 ms interleaved pure step age A past `MIXED_GAP` before mixed admission. Patch off avoids S1.
- **Simultaneous completions**: S2 has D still active when A is late-rejected at 10.48 s; the overwrite fixture covers a cold `Ok` completion overwritten by post-step `on_time=false`. No counterexample showed an idle-returned parked lease clock itself being stale.

## Overhead, assumptions, and limitations

- No runtime speed claim. This is a scheduling correctness counterexample search; no model/hardware throughput is asserted.
- H's default un-warmed EMA rejects all cold mixed admissions by the precheck `minimum*400 > WINDOW` at `scheduler.rs:771-777`; S0/S1 use test-calibrated EMA `(decode 10 ms,row 250 us)` from `cold-v2`/H tests, while S2 additionally requires the EMA to be warmed/calibrated so mixed steps are granted. A production translation should either warm the EMA with a disposable session or configure equivalent calibrated timing, and record the actual initial EMA.
- The model does not model memory budget, image expansion rows, tokenizer hashes/parked hash validation, speculative draft contents, or HTTP socket backpressure; it models their relevant control-flow decisions. It uses sequence IDs/cohorts directly and simplifies parked matching to session key, matching the tested control paths but not a full security test.
- Trusted inputs remain read-only. No upstream code executed. No hardware, network, Cargo, checkout edits, or global changes. All artifacts are under `work/d155`.

## Next named consumer and smallest next implementation

Next consumer: **coordinator B** (concurrent/admission owner). Smallest next implementation is a real Rust unit/integration schedule in owned work:
1. Add/keep `mixed_batch_enabled=true`, `stage_prefill_tokens` mock, and a mock `step_batch` with absolute target end times.
2. Translate S2 first (the unambiguous 400 violation): park E, admit D+A, run 25 ms mixed steps, purge user 2 at 1 s, run the standalone 25 ms cancel step and post-reset mixed steps; assert every complete 10 s window from the first D token has >=400 at both `TokenSink::emit` and client receipt timestamps.
3. Add S0 (2-request 260 ms short-before-cold control) and S1 (text-only C/A/B patch-on vs patch-off control), plus `DecodeWindow::new` direct duplicate-boundary test from `self_tests()`.
4. For a real fix, preserve decoder history across control/cancel step-id gaps (for example, update the window step id only on mixed decode steps, or carry across control steps), and make `slack`/`record` use a consistent right-limit origin including the cancel slot; do not fix by relaxing the 400 check.

## Checksums

See `SHA256SUMS` in this directory for artifacts and pinned inputs.
