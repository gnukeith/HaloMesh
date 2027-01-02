# D57 admission — eight independent cold histories, fallback vs rejection, and J69 corrections

Local synthetic study only. Inputs: `review/reference-wave8/` (control-plane `ffi.rs` SHA256 `f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b` plus archived v7b runtime), `review/d46-residency/`, and `review/J69-review.md`. No production-source changes, commits, engine, service, GPU, target, network, tokenizer/model, or raw token rows/sequences. No signoff.

Deliverables in `work/d57-admission/`:
- `admission_model.py` — corrected occupancy/draft/terminal/rollback/EMA/admission model.
- `test_model.py` — 13 green model tests.
- `red_baseline.py` — red-first evidence: 6/6 checks fail on old D46 model.
- `rust/d57_tests.rs` — 8 green tests injected into a private `reference-wave8/control-plane` copy, using the existing mock engine backend.
- `rust/d57_red_window_gap.rs` — red reproduction of a real source accounting gap (pure decode window not recorded after mixed).
- `run_rust_tests.sh` — offline CPU-11 runner; one compiler job; local temp target; red/green modes.

## 1. What really happens with 8 × 409,600 + 8,192

### 1.1 Actual admission

The wave-8 knobs are `HALOMESH_ADAPTIVE_MIXED_ALL=1`, `HALOMESH_SPEC_MAX_ACTIVE=8`, `HALOMESH_SPEC_MULTI_K=3`, adaptive speculation on, HIP graphs on, DSpine2 batch-save on, 4 GiB KV, gateway/worker Engram 7.5/8 GiB, mixed chunk 128..512, 250 ms budget, solo 8,192 (`main.rs:124-187,264,296,298-299`; runtime `engine.cpp:1076-1116,1088-1091`; `worker_config.hpp:64,120`; D46 §1). The gateway default for `adaptive_mixed_all` is false (`main.rs:296`); wave 8 explicitly enables it.

- HTTP validation accepts 409,600 + 8,192 = 417,792 ≤ 1,048,576 (`wire.rs:213-234`; `http.rs:1041-1105`). `max_tokens=0` and `max_tokens=384,001` are rejected by HTTP (`wire.rs:228,231`), and `max_tokens=0` is also rejected by `Scheduler` (`scheduler.rs:1297`).
- `Scheduler::submit_async_with_prefix_hints` checks context/key/capacity and reserves only `ACTIVE_SEQ_STATE_BYTES = 2,729,902 B` per sequence in the logical KV budget; 8 leases = `21,839,216 B` (`scheduler.rs:1277-1390`; `prefix.rs:43,168-173`). It does **not** reserve physical KV pages or gateway Engram (gateway `engram_used=0`; `reserve_engram_hot_cache` is API-only; `main.rs:397-408`; `prefix.rs:84-94,168-173`). Rust `d57_scheduler_admission_and_http_max_tokens` confirms 8 accepted submissions, `prefill_chunk=512`, `max_tokens=8,192`, `kv_used=8*2,729,902=21,839,216`, then `0` after lease release; a `max_tokens=0` submission is `SchedulerError::Invalid`.
- `admit_pending` admits all 8 independent cold histories when they are queued together (no live-prefix collision, no active YOCO); Rust `d57_admission_pending_admits_eight_independent_cold_histories` confirms 8 active prefills, 8,192 output budgets, `prefill_chunk=512`.
- `MemoryBudget::new(node=134,217,728,000, backbone=99,000,000,000, drafter=6,500,000,000)` gives logical `kv_limit=28,717,728,000 B`; if gateway Engram were reserved it would be `20,664,664,320 B`; both dwarf the rank physical 4 GiB pool. D46's `first_hard_gate` was a hypothetical combined preflight, not the actual admission path; it also failed to reject `max_tokens=0/384001` (corrected in model/tests).

### 1.2 Fresh-worker schedule: fallback, not rejection

`run_mixed_batch` has no adaptive-EMA/progress rejection path (`ffi.rs:4138-4411`). On a cold primary:

- Fresh default EMA: `decode_step_us=70,400`, `prefill_us_per_tok=1,390`, `decode_tok_per_step_x100=100` (`ffi.rs:88-89,2560-2563`).
- Minimum grant fixed/minimum at 250 ms budget, 1 decoder: fixed `73,790 µs`, minimum `96,030 µs`, 400-grant floor steps `400`; `96,030 × 400 = 38.412 s > 10 s`, so `adaptive_chunk` returns `None` (`scheduler.rs:757-843`; `ffi.rs:4095-4136`).
- Fallback: target is the cold sequence; `run_mixed_batch` clamps its chunk to `clamp(1, 16)` = **16 rows** (`ffi.rs:4195-4230`). It refreshes `progress_at` on first mixed entry when not starved (`ffi.rs:4173-4179`). No terminal error is set. If even minimum cannot fit but wall age < 250 ms and `can_fit_minimum` holds, it instead yields one pure-decode step and retries (`ffi.rs:4201-4208`).
- Rust `d57_fresh_warm_ema_and_pure_decode_yield_are_not_rejection` confirms fresh default → 16-row chunk, no terminal; warm EMA (10 ms/250 µs/4 tok) → 351-row grant; expired warm window → pure-decode yield, no prefill, no terminal.
- Structural result for the eight-cold fresh run: the first prompt prefills solo in 8,192-row chunks while 7 other prefills are already active (`active.len()=8` prevents lingering YOCO on non-final chunks; `ffi.rs:4441-4455`). Then one decoder is active while one cold target advances in 16-row mixed chunks. The decoder finishes before that cold prefill (at most 8,191 mixed steps for 1 token/step, 2,048 for 4 tokens/step), is drained, and the partial cold prefill finishes without decode at the default 129-row budget chunk (tail absorbed at 162/152 rows). This repeats through all 7 remaining prompts, ending in pure decode of the last sequence.

Pinned fresh EMA Rust canary (`d57_fresh_fallback_eight_cold_schedule_no_rejection`, synthetic mock, 1 and 4 decode tokens/step):

| Metric | 1 tok/step | 4 tok/step (K3 max accept) |
|---|---:|---:|
| Completed / terminal errors | 8 / 0 | 8 / 0 |
| Finish / output tokens | Length, 8,192 each | Length, 8,192 each |
| Peak decoders | 1 | 1 |
| Max prefill/decode slots per step | 1 / 1 | 1 / 1 |
| Max mixed prefill chunk | 16 | 16 |
| Mixed steps | 57,337 | 14,336 |
| Pure-prefill steps (8,192 solo + 129 + tail) | 15,163 (50, 15,106, 7) | 20,497 (50, 20,440, 7) |
| Pure-decode steps | 8,191 | 2,048 |
| Total steps | 80,691 | 36,881 |
| Peak committed model pages | **4,288** | **3,520** |
| Static 8 full-budget pages | 26,112 | 26,112 |

Phase transitions include pure-prefill → mixed → pure-prefill/mixed → pure-decode. Thus the fresh eight-cold run is **not** 7 decoders + 1 prefill; it is 1 decoder + 1 prefill during mixed steps, with 8 admitted prefills initially but only one prefill slot per step.

### 1.3 Warm EMA and occupancy

Warm feasible EMA can grant much larger chunks (351 rows at 10 ms/250 µs/4 tok); warm Strix-like 18.6 ms/615 µs gives a 16-row grant (equal to the hard minimum). Warm fast canary (`d57_speculative_k3_warm_occupancy_canary`) completed 8 with 0 errors, peak decoders ≥2 and ≤7, max mixed chunk >16, ending in pure decode. The structural mixed occupancy limit is **7 decoders + 1 prefill** (`run_mixed_batch` selects one prefill and includes only other sequences as decoders; `ffi.rs:4148-4161`). Reaching 7+1 is conditional: with ideal 512-row chunks and 1-token/step decoders, decoder lifetime 8,191 steps > 7×800 prefill steps → all 7 prior decoders can survive to the last prefill; at 4 tokens/step (lifetime 2,048), ideal peak is only 2 decoders + 1 prefill. Fresh fallback (25,600 mixed steps per prefill) can never accumulate 7. J69's D46 mixed table using 8 decoders + 1 prefill is nine requests; corrected 7+1 occupancy is used throughout the model.

## 2. Corrections to J69

1. **“Fresh v8 workers reject the first adaptive mixed grant” — corrected for reference-wave8.** J69 compared a bare v8 reference with a different scheduler. In reference-wave8, fresh EMA makes `adaptive_chunk` return `None`, but `run_mixed_batch` falls back to 16-row cold chunks (or pure-decode yield) with no terminal rejection. J69's underlying arithmetic that fresh EMA cannot meet the 10 s/400-token floor is right; actual source minimum is `400 × 96,030 µs = 38.412 s` (J69's `29.028 s` used the 10 µs row floor), but the consequence is fallback/progress, not rejection. The full fresh eight-cold mock run completed all 8 with zero errors.

2. **Scheduler/defaults/cold predicate.** Reference-wave8 does contain `ADAPTIVE_MIXED_ALL` and `record_if_active` (`main.rs:296`; `ffi.rs:3976,4046-4078`). Source defaults remain 16 min mixed rows, 120 ms budget, 4,096 solo rows, adaptive-mixed-all off (`ffi.rs:78-95`; `main.rs:296`), but wave 8 overrides 128..512, 250 ms, 8,192 solo and enables mixed-all. With `adaptive_mixed_all=true`, primary eligibility is `total >= 1,024`; with false it is `total >= 409,600` (`ffi.rs:2280-2281,4046-4078`). A 128-token prefix hit leaves `total=409,472`, eligible with wave 8 and ineligible without the flag (verified with mock `attach_prefix` matched 128/127 and Rust `d57_prefix_127_128_and_live_prefix_deferral`).

3. **Occupancy/capacity is a budget bound, not necessarily actual simultaneous occupancy, and physical allocation is not admission.** Per-stream completion budget is `ceil((409,600+8,192-1)/128)=3,264` pages; 8 streams = 26,112 pages = 2,974,679,040 B; usable = 37,701 pages = 4,294,897,920 B; margin = 11,589 pages = 1,320,218,880 B. Eleven full-budget streams fit; the 12th fails at page 1,798 (short 1,467 pages). Twelve prompt-only streams (3,200 pages each) exceed the pool by 699 pages; twelve full budgets exceed by 1,467. J69's static `11,589/11,590` threshold and 699/1,798 numbers are arithmetically right, but are conditional on other nonreclaimable pages and on all streams holding their full budget at once. The fresh scheduler actually peaks at 4,288 committed pages (1 tok/step) or 3,520 (4 tok/step), far below 26,112; warm/fast schedules can raise this. The allocator supports scattered pages; the real hazard is distinct pages held by active/parked sequences and pinned checkpoints (evicting a checkpoint shared with a live sequence frees zero pages; `prefix.cpp:50-57,684-698`; `forward.cpp:531-543`). With ≥11,590 other nonreclaimable pages, physical capacity fails by one page despite admission and logical-budget success; runtime returns `E_CAPACITY`/fatal, not a scheduler rejection. Admission reserves only per-sequence state.

4. **Mixed 7+1, hybrid total cap, and terminal truncation.** For 8 total histories, a mixed step is at most 1 prefill + 7 decoders: at C=512 base rows = 512+7 = 519, draft budget = **57** (not 56 from an impossible 8-decoder+prefill table). Corrected allocations (`spec.cpp:1096-1128`; `engine.cpp:1594-1630`):
   - 7 CP/internal long suffix streams → `[9,8,8,8,8,8,8]`, total 576.
   - 7 learned K3 streams → `[3,3,3,3,3,3,3]`, total 540 (36 rows unused).
   - 1 learned K3 + 6 CP long suffix → `[1,10,10,9,9,9,9]`, total 576.
   - Pure decode 8 decoders: learned K3 `[3]*8` (32 rows), CP long `[32]*8` (264), internal long `[71]*8` (576).
   DSpine2 hybrid extension is bounded by **both** global `kSpecBatchRows=576` (via `global_room`) and shared `kDspine2HybridMaxRows=16` (including anchors/current rows across all deferred groups via `hybrid_used`/`hybrid_reserved`), plus live output/context and per-slot caps (`runtime_internal.hpp:86,110,2035-2048`; `spec.cpp:1273-1300,1432-1485`; `dspine2.cpp:469-553,1884-1913`). In the full 576-row scenario global room is 0, so the learned stream gets 0 extension even though local 16-row room minus its 2 rows is 14; D46's separate helper would allow 14. Earlier DSpine2 shrink can free global rows for a later group, but only within 576/16 and live caps (model example: first group shrink frees 2, second extends 2, total 576, hybrid-used 8 ≤16). Terminal clipping: `spec_verify_plan` bounds V by remaining output `max_tokens-emitted` (`spec.cpp:202-216`); `resolve_drafts` bounds deferred rows by live `max_tokens/ctx`; `dspine2_hybrid_suffix_extend` uses `max_tokens-emitted-1`; greedy commit clips to `min(rows,remaining)` and sampled verification stops at remaining (`runtime_internal.hpp:1654-1665`; `dspine2.cpp:516-522`; `spec.cpp:1273-1288`). At emitted=8,190 (remaining 2), each learned slot is clipped to 1 draft (total rows 526); at emitted=8,191 (remaining 1), drafts are 0 (base rows 519). Terminal truncation keeps final pages at 3,264 and prevents draft/page overshoot.

5. **Rollback observations.** Re-verified against `SpecPages` (`runtime_internal.hpp:1700-1716`; `forward.cpp:2772-2784,3175-3200`): the page journal has `1+(512+128-1)/128 = 5` page slots (integer floor) and the window journal restores up to 128 ring positions; rollback releases only newly acquired pages strictly after the page containing the last committed row (original snapshot pages are kept), then forward clears device page-table entries for released pages. For one stream, K512, first-draft rejection every step, 8,192 output budget: 8,191 steps, final/peak **3,264** pages, final response delta **64** pages beyond the 3,200 prompt pages, decode allocations **31,552**, returned **31,488**, total allocations including prompt 34,752. These match J69's K512 numbers; `64` is the retained final response budget, not a rollback leak (each step's transient pages are returned). For 8 streams: decode allocations 252,416, returned 251,904, retained 512. Accept-all K512 takes 16 steps, allocates 64 decode pages, returns 0, final 3,264.
   - K3 first-draft-rejection schedule allocates 253 / returns 189, still final 3,264. No implicit +9 token/page allowance; D46's old `simulate_decode_pages` accepted every row and exposed no rejection/rollback split (red baseline).
   - **Real accounting gap found (red test):** pure decode after a mixed step calls `DecodeWindow::record_if_active` without `begin_step` (`ffi.rs:3878,3976`; `scheduler.rs:664-690`). The mixed step set `window.step = mixed_step`; the following pure decode step has `step_id = mixed_step+1`, so `record_if_active` is a no-op. Red test `d57_red_pure_decode_window_is_not_recorded_after_mixed` fails: `mixed_step=1 pure_step=1 window_entries=1->1`. When mixed resumes, the next `begin_step` sees a step discontinuity and clears the window, so pure-decode progress is omitted from the adaptive 10 s floor accounting (conservative, delays grants). No production source was changed, per task.

6. **Hypothetical gate vs actual admission and max_tokens validation.** D46's combined gate combined physical KV, leases, slots, soft quota and mixed rows, and accepted single requests with `max_tokens=0` or `384001`. Actual HTTP rejects both (`wire.rs:213-234`); actual Scheduler rejects `max_tokens=0`/empty input (`scheduler.rs:1297`); actual admission does not check physical pages, gateway Engram, or mixed draft rows. Those remain runtime/allocator/model concerns. The logical vs physical split, Engram layout (10M rows/layer, 7,482,177,280 B ≈6.9683 GiB estimate; 7.5 GiB gateway headroom 570,886,400 B; 8 GiB worker headroom 1,107,757,312 B), and the unmeasured 2.9075 GiB vs 3 GiB floor projection (-0.0925 GiB) are kept separate from admission.

## 3. Tests and verification

Commands run in `work/d57-admission` on `taskset -c 11` (offline, one compiler job):

- `taskset -c 11 python3 -m unittest -v test_model.py` → **13/13 passed**.
- `taskset -c 11 python3 red_baseline.py` → **6/6 RED on D46** (exit 1 expected): hybrid global cap 14 vs 0, hybrid terminal cap 1 vs 0, 8 decoders+prefill accepted, 9-request budget 56 vs 57, HTTP max_tokens validation missing, rollback split missing.
- `./run_rust_tests.sh green` → **8/8 passed** against a private copy (SHA verified); local temp target **464,853,820 B** (<900 MiB = 943,718,400 B); no engine/service/GPU. Tests: scheduler admission + HTTP limits, 8 cold `admit_pending`, 127/128 prefix + attach alignment + live deferral, YOCO solo queueing, 7+1 mixed slots, fresh fallback 1/4 tok full run, fresh/warm EMA + pure-decode yield, warm K3 occupancy canary.
- `./run_rust_tests.sh red` → expected red exit 101 reproduced; script exits 0 after confirming the assertion (`pure decode step did not record: mixed_step=1 pure_step=1 window_entries=1->1`); local temp target **464,858,207 B**; `~/.cargo` cache mtimes unchanged during the run.

Runtime C++ (`kernels/runtime`) was read but not compiled or executed. Its deterministic math is in `admission_model.py` with source citations (`spec.cpp`, `dspine2.cpp`, `engine.cpp`, `forward.cpp`, `runtime_internal.hpp`, `prefix.cpp`).

## 4. Strongest countercase

- **No runtime/hardware evidence.** Rust tests substitute the existing mock engine backend, pin or synthesize EMAs, and use zero-delay steps. Real wall-clock timing changes `decode_step_us`, `prefill_us_per_tok`, `DecodeWindow` slack and occupancy. The warm canary reaches only 2 observed peak decoders (not 7); the ideal 7+1 case requires 512-row prefills plus 1-token/step (low acceptance) decoders, while 4-token/step caps the ideal at 2 decoders+prefill. Actual GPU/CPU memory and throughput are unmeasured.
- **Capacity can fail despite admission, or be overstated by static sums.** With ≥11,590 other nonreclaimable pages (parked sequences, pinned checkpoints, other sessions/caches), eight full-budget histories need 26,112 pages against 26,111 free and runtime fails fatally while admission succeeds; shared checkpoints may free zero pages. Conversely, the fresh schedule peak is only 4,288 committed pages, so the static 26,112 sum is not the fresh occupancy; treating 8×3,264 as guaranteed simultaneous occupancy is wrong for the fresh fallback schedule. Worst-case admission still cannot prove free memory or host headroom: the projected 2.9075 GiB vs 3 GiB floor is negative by 0.0925 GiB and based on a stale anchor, with graph/IBV/allocator overhead absent.
- **“No rejection” is only about adaptive EMA/progress.** HTTP/scheduler/runtime still reject or fail for `max_tokens=0/>384000`, context, capacity, revoked keys, cancellation, backend errors, physical page exhaustion (`E_CAPACITY` fatal), or runtime protocol violations. Pure-decode window tracking is a real source accounting gap and is conservative, not a safety guarantee.

## 5. Admission vs guaranteed progress vs free memory

- **Admission:** actual HTTP validation + Scheduler checks + per-sequence logical lease (`2,729,902 B` each) + worker/scheduler slot limits. Eight × 409,600 + 8,192 pass; only 21,839,216 B logical lease is reserved; no physical KV pages or Engram are reserved.
- **Guaranteed progress:** once active, fresh fallback guarantees a chosen cold prefill advances (16-row clamp, or 1-token floor near tail) and does not reject for EMA/progress; starved primary selection and `progress_at` refresh avoid convoy starvation. It is conditional on no cancel/revoke/backend/capacity failure and gives no wall-clock completion/throughput guarantee. Queued arrivals can be deferred by live prefix or solo YOCO; they are not rejected. Pure decode does not update the rolling window after mixed, so adaptive floor accounting resets when mixed resumes.
- **Free memory:** physical KV pool 37,701 pages per rank; eight full budgets (26,112 pages) fit if at most 11,589 pages are otherwise nonreclaimable (0 pages margin at 11,589; 11,590 fails by one page). Actual fresh peak is far lower, but scratch/host free memory is not measured; Engram layout estimate and host projection are not admission gates and not evidence of actual free RAM. Decouple all three in any hardware qualification.

No signoff.
