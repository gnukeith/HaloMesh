# D263 REPORT — exact synthetic emit records, provenance, 64 KiB refusal

Owner `work/d263`, core/lock 5, one job. Delta touches only
`runtime/src/decision_capture.hpp` + `runtime/src/spec_telemetry.hpp` against pinned f20
(`5f8cee64…e235a`). Inputs verified accessible/manifest-clean first: Q/d241, d242,
d236+supplement, d253+supplement, mf8, pinned f20 (+patch dry-run clean). No missing input.
Repro command: `bash work/d263/run.sh` -> **rv=0, 21.57 s wall, 340,876 KiB peak RSS**
(all stages under `flock -x limits/5 taskset -c 5`, `ulimit -c 0 -f 16384`,
`TMPDIR=work/d263/out`, `PYTHONDONTWRITEBYTECODE=1`).

## Delta (2 files, 108-line patch, `patch/d263_decision_framing.patch`)

1. `decision_capture.hpp` (`render_json`): identity/provenance group now renders
   `"run":"%016llx"` (same 16-hex domain as step/snapshot `run`) and
   `"emitted_in_run":%u` (POD `run`, `emitted_in_run`). Max-width JSON measured
   **1005 B -> 1051 B** on the D241 max row (eir=0); all-max incl. eir=255 = **1060 B**
   <= existing `kMaxDecisionJsonBytes=1088`; atomic `render_json` (cap need->0 untouched,
   cap need+1->need+NUL) preserved.
2. `spec_telemetry.hpp::write_step_line`: exact required line bytes computed as
   `out.size(base pre-}) + overhead(14 + (n-1) + 1 + 2) + Σ render_len`;
   `need <= 65536` appends `decisions[]` (exact equality accepted). Over-budget
   (or bad record render) keeps the accounting frame and emits explicit
   `"decisions_refused":{"count":N,"need_bytes":NEED,"limit_bytes":65536}`;
   schema stays v2 if an MF8 v2 key exists, else downgrades to v1 as before;
   near-full base falls back to `"decisions_refused":N` before ever overflowing the line.
   Base totals/census/health/sink ledger untouched.
3. `spec_telemetry.hpp::build_step`: early-return guard adds
   `&& !(synthetic_decisions && dec_n != 0)` so a pure-prefill step
   (`record_count=0, dec_n=1`) is framed instead of discarded; all existing census folding
   remains on the normal path.

No env switch, no ABI/public API change, no ordinary-path work added; `note_decision`
still explicit-opt-in only.

## Baseline reproduction vs delta (actual f20 source slices, early opt-in at HostEngine ctor)

`src/extract_sources.py` binds f20 slices (`build_decision`, real `note_decision` lambda,
real plain/spec emit loops, `TokenSink::emit`, `dec_picks` init, prepare, share/restore).
Both binaries configured + `enable_synthetic_decisions()` **before** prompt/history appends.

| observation | f20 baseline | delta |
|---|---|---|
| `pure_prefill` (record_count=0, dec_n=1) | `frame_dropped=YES frame_len=0` | `frame_dropped=NO frame_len=2077`, 1 row, all D241 fields match, `run`+`emitted_in_run` present |
| max width render (actual D241 max row) | `need=1005`, `run_key=NO eir_key=NO` | `need=1051`, `run_key=YES eir_key=YES` (all-max incl 255 = 1060 <= 1088) |
| all scenarios field compare incl new fields | baseline omits 2 fields | **10,192 verifier checks, 0 fail**, 668 decision rows; cold 165 / cached 120 / nontop diag 37, cross-owner, stale, missing-rank controls retained |
| remaining D241 blockers | 7 | 6 (only sampled placeholder/mixed argmax, nontop invisible, zero-peer missing rank, tail-only restored chain; pure-prefill + json omissions cleared) |

## Framing / edge controls (`src/controls.cpp`, 139 checks 0 fail; `src/check_controls.py`, 26 JSON checks 0 fail)

* **Exact 64 KiB**: 61 mixed-width max-family records land line+newline = **65536 B**,
  `decisions` count=61, no refusal, valid JSON, schema v2. Widen one decimal by one digit
  -> **65537 B needed**: no `decisions`, marker `{count:61,need_bytes:65537,limit_bytes:65536}`,
  frame 1726 B, schema v1, `ok:true`, `committed:1`, ledger pre-write 0 drops. Same refusal
  with prefill census keeps schema v2 + `prefill` block (marker needed=65643).
* **576 clamp**: 577th `note_decision` -> accepted 576 + `invalid.clamps=1`; refusal marker
  count=576 and clamps=1 simultaneously preserved.
* **Multi-step + cancellation**: step1 pure prefill (prefill census + decision, step=1);
  step2 cancel-planned(3,6,7) + decision (`emitted_in_run=1`, `outcome:"cancelled"`,
  `planned_proposed:6`, `cancels:1`); step3 decode; totals steps=3 committed=1 cancelled=1.
  `stop_output()` disables synthetic; step4 hostile decision ignored, no decisions, v1,
  steps=4 committed=2 cancelled=1 retained.
* **Explicit disabled**: disabled hostile note ignored (`clamps=0`) and frame byte-equal to
  no-note ordinary; enable-then-disable same; disabled pure-prefill still old empty step.
* **Write failure**: read-only FILE* -> `finalize=false`, attempted=1, dropped=1,
  bytes_dropped=2231, `loss_consistent=1`, totals steps/committed preserved.
* **Determinism**: identical two runs byte-for-byte.
* **Ordinary bytes**: S=1/8/16 decode + prefill-only + cancel/fail + stop sequence baseline
  vs delta **byte-identical** `9fe34897…f8d22` (16,781 B, `out/ordinary*.txt`).

## Prior consumers (all run pinned/unchanged)

| consumer | expected | observed |
|---|---|---|
| D242 `host_control.cpp -DD242_DELTA` f20 baseline vs delta | 7772/0 both | `checks=7772 failures=0` both (incl 200-row refusal expecting v1/no `"decisions"`, allocation/write/stop/per-stream matrix) |
| upstream `test_spec_telemetry` | 108440/0 | `checks=108440 failures=0` |
| upstream `test_spec_telemetry_f10` | 173/0 | `f10 checks=173 failures=0` |
| upstream `test_step_profile` | 28/0 | `SUMMARY: 28 run, 0 failed` |
| D236 `validate_frames_v5.py` on ordinary step + explicit refusal step + drain + compact snapshot | clean/valid | `verdict=clean capture_validity=valid validation_errors=0` (`out/v5/v5.txt`); refusal marker ignored as additive v1 key, accounting/frames intact |
| D241 adapted verifier | 0 failures | 10192/0; baseline repro asserted dropped prefill + missing keys, delta emits both |

Note: fitted synthetic `decisions` frames are schema v2 with no MF8 v2 key; D236 v5 still
classifies them `bad_schema` exactly as baseline did (its v2 rule only knows
interrupted/prefill/observed). Fitted `decisions`/`decisions_refused` consumer support is
the next F integration step, not a regression.

## Cost / uncertainty / gaps

* L1 math + L2 extracted-source simulation + L3 host headers; no HIP linked build, no
  engine run, no real payloads. Each frame pays one extra size-query pass over `dec_n`
  (<=576 * ~1 µs snprintf) only when synthetic+dec_n; +46 B/row JSON; zero ordinary cost.
* `decisions_refused` new top-level key documented here; future v6 reader should parse it
  (count/need/limit) and reject silently-omitted arrays. Near-full base fallback drops
  detail to count-only; base itself never overflows due to marker.
* D241 blockers outside scope remain (sampled decision, nontop checksum, zero-peer rank,
  tail-only restored chain); D266 owns chain/prefix lifecycle.
* Refusal precheck recomputes lengths (2x render) when fitting; no allocations, fixed
  1088 B stack buffer.

## Integration + named next test for coordinator F

Apply `patch -p1 -d <f20-candidate-root> < work/d263/patch/d263_decision_framing.patch`
(dry-run clean); F merges + links. Named next test: F updates D241 verifier mapping
`run` (hex->int) + `emitted_in_run` and its v6/v5 consumer to accept `decisions[]` and
`decisions_refused{count,need_bytes,limit_bytes}`; join each decision to TokenSink event by
`(run,seq,st,o,eir)` across multi-run/multi-emission steps and reject `decisions_refused`
when scoring. Artifacts/hashes: `out/checksums.txt`, `src/`, `delta/`, `patch/`, `out/`.
