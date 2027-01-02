# d461.patch audit against frozen baseline

Baseline: installed `e8c43d4220d1ea83fd6a71a505dfc9f10b7ea207` (base `db0143abed1c91c5c69f984f0cd69f7df934949d`, diff `b24a4a2835eab7e418a16469f0300c4f3e8ebe23c2fc5071c22e7c200b946e3`) + `live-e8` manifest `224f1747` + `guard-04/overlay.patch` (`9cbf2d9d`) + `reference-host/control.patch`. HEAD `b57436c52299ba973a1c7a84e73e5d15824e40fd` is a pruned 71-file dev checkout, not the cluster baseline.

d461 snapshot: `~/.local/share/halomesh/work/HALO-14/d461/d461.patch`, sha256 `8207ddce153eefd76a7407198d36c57e28aa6f8459181c6632d23640af1986ef`, 21,690 B; private applied copy `~/.local/share/halomesh/work/HALO-14/d461/applied` over cohort20 (`MANIFEST.sha256` `4a1fddcf…`, blocked per HALO-10 report/evidence index G4/P5).

## Findings

1. **Blocked controller coupling.** `drive.py:3-5` imports `control`, `tasks`, `snapshot`; `drive.py:7-9` requires `SP` and `REVIEWED_LAUNCH`; `control.py:5` imports `survey_live`; `prefill.py:5` imports `unit`, which pins `options.json`/`health.json` (`unit.py:7-9`); `prefill.py:128` imports `drive`. Cohort20 is blocked (`C20-BLK-1/2`: ack history accepted missing `.creating`; evidence-index rows G4/P5). d461 is therefore not a clean decoupled prefill test.
2. **Fail-closed 409,600 instead of verified quota.** `prefill.py:86-91` `_policy` raises `ValueError('checkpoint quota undeclared')` for `target >= CHECKPOINT_TARGET (409600)` before locks/launch/gateway mutation. `build()` (`prefill.py:92-110`) calls only `_args` and bypasses `_policy`, then invokes external native oracle at 409,600; `plan()` (`prefill.py:122-125`) and `require_ceiling()` (`prefill.py:111-121`) reject 409,600. This avoids, rather than verifies, the checkpoint/KV quota requirement in G4/P5.
3. **Missing 262,144 rung.** `LADDER=(2048,8192,32768,131072,409600)` (`prefill.py:6`); P5 requires intermediate 131,072 and 262,144 timing evidence and 131,072→262,144→409,600 progression.
4. **No server timeout coverage.** `verify_prefill.py:152-166` tests only the client-side `Protocol(u, stop, 0.05)` socket timeout against a socketpair; it does not assert `HALOMESH_BACKEND_TIMEOUT_SECS`, `backend_timeout`, or `stream_idle_timeout`. Baseline defaults are 120 s each (`http.rs:73,80`); keepalive every 15 s does not update `last_activity` (`http.rs:1883-1884,2170-2188`), so a >120 s cold prefill fails with 504 unless `BACKEND_TIMEOUT_SECS` raises both (`main.rs:446-450`). Historical cold 409,647 first-event observations are 275.242–385.541 s; 3x slowest historical anchor is 128.51 s, both >120 s.
5. **External fixture/oracle dependencies.** `prefill.py:28-47` requires `S/research128/workloads/{recipes.py,test_native.py,native}` and `TEST_TOK` with pinned SHA-256; `Oracle.run` uses a 30 s select timeout (`prefill.py:64`). `verify_prefill.py:30-69` requires `S/research128/workloads/screen2.jsonl` (sha `325fb1fe…`) and builds every ladder rung, including 409,600 via `payload(409600,16)`, which invokes the native oracle. Tests are not self-contained on the repo/worktree.
6. **Metric assumptions match installed baseline, not pruned HEAD.** `verify_prefill.py:19-23` and `prefill.py:146` expect `halomesh_decode_tokens_per_second_{min,avg,max}`. Baseline `control-plane/src/metrics.rs:330-340,456-458` has those metrics; `git show HEAD:control-plane/src/metrics.rs` lacks them (only `ttft_ms`, `tokens_per_second`). HEAD is 71 tracked files and uses `parallel_draft` rather than DSpine2; baseline is 197 files including the engine .cpp files. d461 cannot be validated against HEAD as a substitute baseline.
7. **No phase-separated timing / ttft attribution.** `run_prefill` logs `halomesh_ttft_ms_avg` and `halomesh_decode_tokens_per_second_avg` (`prefill.py:146`), but baseline `ttft_ms` starts at handler entry (`http.rs:1094`) and ends at first emit (`http.rs:1402-1405,2055-2061`), lumping body/parse, tokenization, prefix lookup/attach, queue, prefill delta, and first token. `trace_sink.rs:28-52` has no enqueue timestamp or phase marks. Receipt check requires `qualifies is False`, `exact_token_parity is None`, `actual_prefill_ns is None` (`prefill.py:148`), so it cannot prove cold-prefill phase elapsed or guarded tool-return budget.
8. **Armor guard not exercised.** Synthetic runner stream has `visible` event and usage but no tool call / Armor verdict; d461 has no test that a tool-call event is withheld until a fail-closed Armor Allow verdict.

## Dev-test result in private copy

Commands (private `TMPDIR=$HOME/.local/share/halomesh/work/HALO-14/tmp`, no cluster access):

```text
cd ~/.local/share/halomesh/work/HALO-14/d461/applied
python3 -m py_compile prefill.py verify_prefill.py drive.py
# PY_COMPILE_OK
python3 - <<'PY'  # import verify_prefill with env unset
import verify_prefill
PY
# KeyError: 'R' at control.py:5 (import survey_live) via drive.py:3
# before any test runs
```

Private copy needed cohort20's `options.json`/`health.json` copied in for `unit.py` import; with those present the import still fails at `control.py:5` (`KeyError: 'R'`). Full `verify_prefill.py` was not executed because it requires external `S`/`TEST_TOK` files, `SP`/`REVIEWED_LAUNCH` controller env, and the native oracle; running it would not be a decoupled dev test.

## Verdict

**Reject as-is for P5.** Required revisions:

- Rebase on an approved controller (cohort20 blocked; cohort21 unparsed; matched20-dev unfinished).
- Replace `_policy` blanket 409,600 rejection with verified checkpoint/KV quota declaration: candidate 1 GiB KV pool default user quota 268,424,000 B is 98,849,902 B short for a 409,600-token software checkpoint (101,579,804 B with active lease); set `HALOMESH_USER_KV_QUOTA_BYTES >= 370,003,804 B` (recommend 512 MiB = 536,870,912 B) or use installed 4 GiB options (quota 7,179,432,000 B). Engine prefix arena is fixed 128 slots × 3,137,536 B = 401,604,608 B total (not per slot); one 409,600-token checkpoint occupies one slot. Note the baseline gateway still calls `publish_checkpoint` on completion (`http.rs:1287-1296,1513-1522`) even when live engine prefix cache is active; with insufficient quota it silently drops after preflighting pages, and with sufficient quota it runs page preflight/copy on the completion critical path (`prefix.rs:745-792`) — measure/move off critical path.
- Add 262,144 rung; record 131,072→262,144→409,600 cold prefill elapsed separately from first visible output and guarded tool-return time using HALO-18 base fields (`arrival_ns`, `enqueued_ns`, `first_scheduled_ns`, `first_token_ns`, `done_ns`, `eof_ns`) plus Track C hook points in `prefill_analysis.py`.
- Assert server timeout configuration explicitly (`HALOMESH_BACKEND_TIMEOUT_SECS` present; `backend_timeout` and `stream_idle_timeout` strictly greater than required cold duration; keepalive 15 s < client socket timeout 40 s for streaming). Installed options use 3600 s; default 120 s fails historical/3x cold.
- Remove or freeze/self-contain external `S`/`TEST_TOK`/`SP` dependencies; inject transport/API in dev tests as in `work/halo14/`.
- Add fail-closed Armor test proving tool events are withheld until verdict and that preflight/fabric/inspect/verdict marks are recorded; never bypass Armor.
