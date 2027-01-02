# F02 blind review — cycle/d62 optional speculative telemetry vs ../reference-v8

[Local workflow details omitted.]
`review/reference-v8`. No other cycle artefacts, no prior reports, no network, no target,
[Local workflow details omitted.]

## Verdict

The patch does count proposed / accepted / committed / verification rows / phase costs /
per-position survival / rejection depth / waste / rollback / channel loss directly from
engine facts, and the counting arithmetic is exact in every case I could construct
(2,268 + 128 + 36 checks, 0 failures). The disabled path really is a pointer check
(1.6 ns per 8-stream step, zero clock calls, zero allocations, zero records).

It is **not complete**, and four gaps are material:

1. **Failed streams vanish from the aggregates.** A stream that never completes contributes
   nothing to proposed / reached / accepted / verify_rows / wasted, so acceptance and waste
   are computed on a survivor-only denominator.
2. **Clamping and invalid-stream events are silent.** `invariant_clamps` and
   `invalid_streams` exist but are never serialised, so a consumer cannot tell that a
   record's reached/accepted/committed were rewritten.
3. **Terminal health is not observable when the channel dies, and the "final" snapshot is not
   final.** The drain record fails on a dead peer and the in-process snapshot is never read by
   any engine code; after `stop_output()` a later step keeps publishing with `final=true`
   and advancing counters.
4. **A split aggregate can lose its own terminator.** `aggregate_end` is the only record that
   carries `detail_sent` / `detail_dropped`, and it is the last one sent, so under
   backpressure it is the first record lost.

Nothing here changes weights, precision, sampling or emitted tokens; the patch is
observation-only. No claim about hardware speed is made or supported.

## What was verified, and how

```
sha256sum review/cycle/d62/delta_vs_v8.patch
  30c9841f242098bcfb035e23fb8029d2dbdf6d84f7a21f696760f602555be417   (matches the assignment)
sha256sum review/cycle/d62/spec_telemetry.hpp
  68d3e3327e4fe68de9a5d834e9acb87fad6593e197f296cb89978a81f974949d
# the header embedded in the patch is byte-identical to the standalone file
# the patch applies cleanly to ../reference-v8 (patch -p1 --dry-run, 4 files, exit 0)

cd work/f02
taskset -c 14 g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o out/f02_accounting src/f02_accounting.cpp
taskset -c 14 g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o out/f02_sink      src/f02_sink.cpp
taskset -c 14 g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o out/f02_overhead  src/f02_overhead.cpp
taskset -c 14 ./out/f02_accounting   # 2268 checks, 0 failures
taskset -c 14 ./out/f02_sink         #  128 checks, 0 failures
taskset -c 14 ./out/f02_overhead     #   36 checks, 0 failures
```

Own tests only; the shipped `test_spec_telemetry.cpp` and `validate_telemetry_json.py` were
read for claims but not executed and not relied on. Engine facts were read directly from
`../reference-v8` (`forward.cpp` runs grouping, `runtime_internal.hpp` row flag bit1 =
"emit logits", `TokenSink::emit`, `verify_one_hot`, `greedy_commit_count`,
`kMaxDraftBlock = 8`, `HM_STEP_MAX_SLOTS = 256`, plan validation in `engine.cpp`).
The patched engine itself was **not** built (no HIP, no RDMA, no kernel archive here).

## Coverage of the required quantities

| Quantity | Counted | From an engine fact | Caveat |
|---|---|---|---|
| proposed | yes | `run.count - 1` under `spec_verify` | failed streams excluded from aggregates (F1) |
| accepted | yes | verifier decision (`decision_from_tokens` / sampled / sharded) | silently clamped (F2); EOS-truncated blocks misfiled (F7) |
| committed | yes | `sink.emit` calls | engine-side commits, not client-visible deliveries (F7) |
| verification | yes | `verify_rows`, `reached`, `verify_ms` | `verify_ms` contains the client callback and rollback (F5) |
| costs | yes | draft / proposal / verify / rollback / wall ns | nested, not additive; wall excludes telemetry's own cost (F5) |
| survival | yes | `reached_by_pos`, `accepted_by_pos`, `cond_survival_by_pos` | `0.0` means "never reached" or "always rejected"; needs `reached_by_pos` |
| rejection | yes | count + `rejection_depth_hist` + per-stream `reject_depth` | histogram covers `rejected` only |
| waste | yes | `verify_rows - committed` | non-zero on plain multi-row decode runs (F7) |
| rollback | flag + ns | `valid_rows < count` | boolean only, no rolled-back row count or reason |
| channel loss | yes, exact | one ledger in every record | a lost record's own loss is only visible in a later record (F3) |
| terminal health | partial | drain record + in-process final snapshot | invisible when the channel is dead; final snapshot mutates (F3) |

## Findings

### F1 — failed streams disappear from the aggregate accounting (material)
`build_step` marks any still-pending record `Failed` and `continue`s before adding
proposed / reached / accepted / committed / verify_rows / waste. Test S7a: a stream that
proposed 4 drafts and verified 5 rows and never completed yields
`failed_streams=1, proposed=0, verify_rows=0, wasted=0`, while the step record's own
`slots[]` entry still shows `"K":4,"M":5`. So step records and aggregates disagree, and any
acceptance or waste rate computed from an aggregate is a survivor-only rate. Every early
`return st` inside the verify loop takes this path.

### F2 — clamping and invalid-stream events are invisible in the stream (material)
`complete_stream` clamps `reached`, `accepted`, `committed` into a self-consistent shape and
counts the events in `invariant_clamps`; `add_stream` / `note_cancel` count out-of-range
slots and record-array overflow in `invalid_streams`. Neither counter is written to any
record (checked against every record in all three test programs). Test S11: a stream whose
verifier accepted 4 drafts but whose sink committed 1 token is emitted as
`proposed=4, reached=1, accepted=1, committed=1` with `invariant_clamps=2` and no marker.
The clamp is conservative for `committed` but silently understates acceptance, and a consumer
cannot detect that it happened.

### F3 — terminal health is not observable on a dead channel, and "final" is not final (material)
* Dead peer (test E): `attempted=3, written=0, write_failures=3, errno=EPIPE, drain_ok=0`.
  The drain record fails, every later record is a write failure, and the only witness is
  `SpecTelemetry::diagnostics()`, which no engine code in the patch ever calls.
* `stop_output()` publishes `final=true`, but any later step keeps publishing into the same
  channel with `final` still set (test H: after stop, `committed` 2 → 4 and
  `records_attempted` 2 → 3). The header's "final snapshot published by stop_output() ... once"
  is therefore not what ships.
* Reachable in the engine: `engine_release_fabric` calls `emit_drain_queued` and
  `stop_output()` **before** the `if (!drained) return false;` early return, so a live prefill
  worker can keep stepping after the drain and after the fd is closed; those steps are counted
  as dropped and no drain record ever covers them (a second drain is refused).

### F4 — a split aggregate can lose its own terminator (material)
Above `kInlineAggregateBytes` (12,288) the aggregate becomes summary + detail records +
`aggregate_end`. `aggregate_end` is the only record carrying `detail_sent` / `detail_dropped`,
and it is sent last. Measured:

| state | records | bytes | wall |
|---|---|---|---|
| 8 slots x 8 generations | 75 | 35,291 | 0.10 ms |
| 256 generations | 260 | 116,232 | 0.47 ms |

With the default socket buffer the 256-generation aggregate delivered 164 records
(1 summary + 163 details) and **zero** `aggregate_end`; the summary reports
`"detail_dropped":null`, so the consumer cannot know how many details are missing. With
`SO_SNDBUF` = 4 MiB all 260 arrive. Note how early the split happens: 8 concurrent sessions
with 8 generations is already 75 records.

### F5 — cost: small per step, spiky at the aggregate, and the reported wall time hides it
Measured on core 14 (median of 5 runs; the figures below are from the logged run in
`work/f02/out/f02_overhead.log` and move by a few percent between runs):

| path | cost |
|---|---|
| disabled, 8-stream step | 1.6 ns, 0 clock calls, 0 allocations, 0 records |
| enabled, no sink, 8-stream step | 6.25 µs (3,218 B/record) |
| enabled, drained sink, 8-stream step | 6.50 µs writer side (0.90 µs of the 7.40 µs total is my in-loop reader) |
| `begin_step()` alone | 55 ns (resets a 12,912-byte `StepScratch`) |
| 1-stream step | 2.59 µs |
| aggregate burst, 8x8 / 256 gens | 0.10 ms / 0.47 ms, 75 / 260 sends |

At the programme's 8 x 40 tok/s target (~25 ms/step) the per-step cost is ~0.03 % and the
aggregate burst is ~1.3 % of one step every 128 steps, so this does not threaten the
four-dimensional contract. It is still not free and must be reported with any measurement
taken with telemetry on. Two measurement-honesty issues:
* `wall_ms` is stamped **before** `finalize_step_queued`, so the reported step wall time
  excludes the record build and send. An A/B built on these records cannot see the
  instrumentation's own cost.
* `verify_ms` spans `target_layers` through the per-run loop, so it includes
  `TokenSink::emit` (tokenizer text plus the client callback) and rollback; `draft_ms`
  includes `draft_gen_ms`. The phase numbers are nested, not additive — summing them
  double-counts.

### F6 — `source` is inferred from loaded weights, not observed
The DraftSource label is `sm.draft_source` if suffix/template, otherwise `dspine2` if
`e.w.dspine2`, else `dfly` if `e.w.dfly`, else `dspark`. Both optional drafter tables can be
present in one model (`w.dspine2` and `w.dfly` are independent `unique_ptr`s), so with both
loaded every internal draft is labelled `dspine2` regardless of which drafter produced it, and
`dspark` is a fallback name rather than a measurement. `source` cannot support a per-drafter
comparison.

### F7 — taxonomy and scope deviations (recoverable, undocumented)
* Every draft accepted but the block ended on EOS (or on `remaining`) is filed as
  `truncated`, not `all_accepted` (S4b: accepted=3=proposed, committed=3, outcome
  `truncated`, stop `eos`). `all_accepted` undercounts "all drafts accepted"; `stop` plus
  `accepted == K` recovers it.
* A non-speculative multi-row decode run reports waste (S5b: `verify_rows=3, committed=1,
  wasted=2`), because only the last row of a slot carries the "emit logits" flag.
* A decode run with no emitting row never reaches `add_stream` (engine guard
  `row_emitting(flags & 2)`), so its forward work is invisible (S12).
* `committed` counts `sink.emit` calls. `TokenSink::emit` can still fail the step through the
  callback (`status = HM_ENGINE_E_PROTOCOL`) after appending to history, so a failed step can
  report `committed > 0` (S7b). Producer / visible / completion are not distinguished.

### F8 — drain/stop are not serialised against a step
`engine_release_fabric` calls `emit_drain_queued` / `stop_output()` without `step_mu` or
`fabric_mu`, while `run_step` holds `step_mu`. If destroy ever races a step, `SpecState` and
the sink fd are unsynchronised and `stop_output()` closes the fd under a concurrent `send()`.
Not reproduced (all my tests are single-threaded); reachable only if the API permits destroy
concurrent with a step. Separately, `run_step` now releases `fabric_mu` before building and
sending the record — good for contention, but it puts the periodic burst outside `fabric_mu`
(inside `step_mu`).

### F9 — minor
* Cancel records and stream records share one 256-entry array, and `HM_STEP_MAX_SLOTS` is also
  256, so a step with 256 runs plus one cancel silently drops a record into `invalid_streams`.
* `parse_output_config` fails engine startup when `HALOMESH_SPEC_TELEMETRY_FD` is set without
  the flag, or when the flag is not exactly "0"/"1". Consistent with no-silent-fallback, but it
  is a new hard failure on a stray environment variable.
* `run_step` returns before `begin_step()` when the fabric is not ready or already fatal, so
  those failing steps produce no record at all.

## What holds up

* **Disabled path**: 1.6 ns/step, zero clock calls (proved with an injected counting clock),
  zero allocations, zero records. The header's claim is accurate.
* **Output contract**: blocking fds, pipes, regular files, `SOCK_STREAM`, `SOCK_DGRAM`,
  path-bound endpoints (named local *or* named peer), aliased endpoints and fd < 3 are all
  rejected with the caller's flags untouched; `FD_CLOEXEC` is set and verified on accept; no
  descriptor is opened; no `SIGPIPE`; exactly one atomic message per record; `partial_messages`
  is always 0 on a seqpacket socket.
* **Loss ledger**: `attempted == written + frames_dropped + write_failures` and
  `bytes_attempted == bytes_written + bytes_dropped` held under backpressure (93 written,
  1 dropped, 138,190 B written), dead peer, oversize frames and empty frames.
* **Accounting identities** (all 2,268 checks): per-position sums plus overflow equal totals;
  `accepted <= reached <= proposed`; `committed <= verify_rows`;
  `wasted == verify_rows - committed`; outcome partition; per-slot sums equal totals;
  `by_S` sums equal bucket sums; rejection-depth histogram plus overflow equals `rejected`;
  the diagnostic snapshot equals the totals; `loss_consistent()` always true.
* **Sampled-rejection correctness**: the `VerifierDecision` path separates a sampled rejection
  whose residual token happens to equal the rejected draft from a real acceptance. The
  token-compare fallback used by the greedy and one-hot paths is exact, because
  `greedy_commit_count` and `verify_one_hot` break on `token != draft` — I checked both.
* **Privacy/exactness**: no token value ever appears in a record (draft ids 700001+ and
  residual ids 800001+ were absent from every record).
* **No hidden machinery**: the header contains no writer thread, no poll, no signal-mask
  change, no stderr or path writer; the only output call is `::send(MSG_NOSIGNAL|MSG_DONTWAIT)`
  (the `FILE*` serializer is never called by the engine).
* The patch applies cleanly to `../reference-v8`.

## Limitations of this review

* The patched runtime was not compiled or run (no HIP, RDMA or kernel archive in this
  environment). Call-site symbols were checked by reading: `boot_ns` exists, `<cstdlib>` is
  included, `spec_telem` resolves inside `namespace hmrt`, `alloc_gen` / `next_alloc_gen` and
  the `cyclic_verify_exchange` default argument are added.
* The `kMaxSendAttempts` EINTR retry could not be forced.
* The destroy-vs-step race (F8) is reasoned from the locking, not reproduced.
* The shipped `test_spec_telemetry.cpp` / `validate_telemetry_json.py` were not executed, and
  the patch does not register the test with CMake, so `ctest` does not build or run it.
* Nothing here is hardware evidence; no L4+ claim is made.

## Artifacts

* `work/f02/PLAN.md`
* `work/f02/src/spec_telemetry.hpp` (read-only copy, sha256 68d3e332…4949d)
* `work/f02/src/f02_common.hpp`, `f02_accounting.cpp`, `f02_sink.cpp`, `f02_overhead.cpp`
* `work/f02/out/f02_accounting.log`, `f02_sink.log`, `f02_overhead.log`
