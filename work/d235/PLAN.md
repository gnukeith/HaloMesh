# D235 PLAN — exact rolling delivery oracle and paired-scorer tests

## Scope and inputs

Owner `work/d235` only; core/lock 3; coordinator D is the integration owner and consumer.
No edits to pinned inputs, D188, MD4, or any tracked file. Dev CPU only, one job, native
[Local workflow details omitted.]

Input access checked at outset:

- `Q/events.md` readable; SHA256 `98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d`.
- `Q/md1/manifest.sha256` OK and `nested.sha256` OK.
- `Q/d188/manifest.sha256` OK.
- `Q/md2/manifest.sha256` OK.
- `Q/b-worker/manifest.sha256` FAILED only on missing `PLAN.md`; every other listed file
  (REPORT.md, H.sha256, Q.sha256, rendered.sha256, debt.rs, generate.py, oracle.py,
  predicted.txt) verified OK. No other workspace was accessed.
- `cycle/pinned/md4/manifest.sha256` OK (paths under `base/` and `candidate/` plus patch).
- `b-worker/PLAN.md` is the only missing referenced input; its absence is recorded, not
  reconstructed from another location.

## Directive contract

`Q/events.md`: every eligible session independently delivers `>= 40` committed tokens/s and
`>= 400` tokens in every complete rolling 10 seconds of active decode. Windows are
`[start, start + 10 s)` with integer nanoseconds, actual delivery times, and full stall
accounting including initial and final silence. Report p99 gap, maximum stall, completion,
censored intervals and explicit unknowns. Engine target commits, callbacks and client
receipts stay distinct; only client receipt is delivery.

## Oracle (independent of existing scorers)

Input per session: unique session id, integer active start/end, completion status,
client-arrival chunks `(time_ns, token_count)`, and separate engine/callback arrays for
domain-distinction tests. Expand chunks to one integer nanosecond per token.

Validation is fail-closed: integer types, positive active span, nondecreasing arrival times,
nonnegative/positive counts, active bounds, and terminal completion status. A missing,
cancelled, failed or length-capped completion is incomplete/censored, never a pass.

Window audit:

- Candidate start `s` ranges over integers in `[active_start, active_end - W]` when
  `active_end - active_start >= W`; otherwise no complete window exists (`censored`).
- Window membership is exactly `[s, s + W)`: arrivals at `s` count; arrivals at `s + W`
  do not.
- The oracle computes the exact minimum over all candidate starts by enumerating the
  start endpoint, the right-limit start `active_end - W`, and every `t + 1` after an exit,
  and also verifies against direct `bisect_left` counts. Separately, an exhaustive small
  integer grid (`W=3`, spans and multisets) compares the candidate method against brute
  force over every integer start.
- Outputs: `complete`, `censored`, `span_ns`, `delivered`, `delivered_in_windows`,
  `rate_ok` (with explicit active-end convention), `worst_10s_tokens`, `worst_start_ns`,
  `floor_ok`, `qualified`, `initial_silence_ns`, `final_silence_ns`, `max_stall_ns`,
  `p99_inter_arrival_ns`, `p99_with_edge_silence_ns`, `end_edge_tokens`, `unknowns`.

Endpoint convention to prove explicitly: `[s, s+W)` closed-left/open-right; left candidate
`s=active_start` and right-limit `s=active_end-W` both included; `s=active_end-W+1` is not
complete; tokens at `active_start` count; tokens at `active_start + W - 1` count; tokens at
`active_start + W` are outside that window; tokens at `active_end - 1` count in the last
complete window; a token at `active_end` is never in any complete window. The event at the
active right edge is reported explicitly rather than silently dropped or used to inflate
the floor. Any `8s/399/400/401/10s-1/10s+1` differences are classified against the directive,
not against another implementation.

## Deterministic corpus

Literal, bounded cases (no randomness, no wall clock):

1. `arrivals_399`, `arrivals_400`, `arrivals_401`; identical timestamps via multi-token
   chunks and duplicate-time chunks.
2. `10s_minus_1`, `10s`, `10s_plus_1`: active span boundaries, including both candidate
   starts at `s=0` and `s=1` and a right-edge arrival at `end`.
3. `left_edge_counted`, `right_edge_minus_1_counted`, `right_edge_excluded`: tokens at
   `0`, `W-1`, `W`, and `end`.
4. `pause_without_release`: a long internal pause with no release event; window floor fails
   while average can pass.
5. `missed_deadline_under_decode`: active decode with one complete window at 399 while
   average rate passes and other windows pass.
6. `initial_silence`, `delayed_final_chunk_before_end`, `delayed_final_chunk_at_end`.
7. `cancelled_partial`, `truncated_length`, `truncated_missing_completion`: status and
   completion gates override numeric delivery passes.
8. `disjoint_sessions`: one failing and one passing session at identical timestamps; no
   cross-session pooling.
9. `domains_distinguished`: engine/callback ticks meet 400 while client arrival ticks do
   not; client arrival alone decides delivery.

## Existing paired-scorer integration (no input rewrite)

Import read-only under `PYTHONDONTWRITEBYTECODE=1`:

- `Q/md1/src/md1_controller.py`: `worst_window`, `rolling_10s`, and `analyse_arm` on
  minimal/fixture arms including completion-status mutations.
- `pinned/md4/candidate/scratch/vendor/a114/adjudicate.py`: `delivery`.
- `pinned/md4/candidate/scratch/vendor/d133/oracle.py`: `delivery` and `stream_state`.
- `Q/b-worker/oracle.py`: `check`, invoked in-process with stdout redirected, for cases
  whose active start equals its first arrival (and its missing initial-silence scope is
  recorded explicitly).
- `pinned/md4/candidate/scratch/md1/src/md4_gate.py`: `arm_rows` / relevant source-level
  extraction check if needed, with no edits to MD4 or D188.

Each integration result records pass/fail/error, floor, rate, censored flag, and the exact
definition difference. Existing failures are findings for D, never rewritten here.

## Falsifier / minimal disproof

The oracle is disproved if the exhaustive small grid disagrees with brute force, if any
named boundary case returns a floor/qualified value different from the worked expectation,
if engine/callback ticks change delivery, if cross-session tokens pool, or if a missing or
cancelled completion qualifies. The existing-scorer claim is disproved if a recorded
scorer output does not match the actual imported function result or if any input hash
changes. The smallest policy-sensitive difference will be emitted as a standalone witness
(input, scorer outputs, directive-based disposition).

## Cost / evidence level

L1 math for window membership and critical-point minimality; L2 synthetic host tests only.
No model, cluster, hardware timing or primary run is implied. Every compile/compute runs
under `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, TMPDIR inside `work/d235/tmp`.

## Deliverables

`work/d235/oracle.py`, `work/d235/integration_check.py`, `work/d235/run.sh`,
`work/d235/artifacts/corpus.json`, `work/d235/artifacts/results.json`,
`work/d235/artifacts/results.txt`, `work/d235/REPORT.md`, `work/d235/manifest.sha256`.
