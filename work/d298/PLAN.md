# D298 · PLAN · Independent CPU oracle for first stale cache offset read

Private developer study. Owner `work/d298` only, lock 7 (`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7`), one job, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, TMPDIR inside `work/d298`, bounded fixtures/RSS. Dev CPU only; no HIP build, cargo, hardware, target, network, weights, kernel/repair authoring, source edits, commits, or approvals.

## Inputs checked at outset (all accessible)

Q = `cycle/compare-v1`; parent cycle = `cycle`. All referenced inputs exist and manifests pass:

- `Q/d252/manifest.sha256` OK (`d252` continuation/read fixture, 134 checks)
- `Q/d244/manifest.sha256` OK
- `Q/d240/manifest.sha256` OK
- `cycle/pinned/c19/manifest.sha256` OK (`e9826a8b...4d55`)
- `cycle/pinned/c20/manifest.sha256` OK (`161a1890...d2fa`)
- `V/runtime/src` and `V/hip` accessible; `V` = `../reference-v8/kernels` relative to parent cycle. `pinned/c19/base` and `pinned/c20/base` equal V for the read sources.

No missing input; no sibling workspace accessed. `inputs.sha256` binds the manifests, patches, read source files and reference records; `run.sh` rechecks them.

## Decision and falsifier

Decision: provide an independent CPU oracle that detects the **first stale physical offset read** by the actual pinned attention consumer after a lost cache-build launch, and maps it to the first affected visible event (`wrong continuation` or `suppressed callback`), distinguishing it from a **delayed split-prefill failure** (status error before any consumer launch, no stale read).

Rival hypotheses:
1. A lost void cache-build launch (`attention_kv_build_batch`, `window_build_temp`/`window_ring_update`, etc.) is harmless because a later `check_device_error` or continuation check catches it. **Falsifier:** if a chunk launch is skipped without setting `device_error` or returning status, the consumer still launches and reads physical offsets whose contents/provenance belong to an earlier valid chunk/prefix, so the oracle must report a first stale read and a wrong continuation even though counts/status look clean.
2. Delayed split-prefill failure behaves like a lost rolling launch. **Falsifier:** if `SplitKvRun::run()` returns a non-OK status on build or any staged remap chunk before phase-2 attention, then no consumer reads occur, no stale physical offset is read, and the callback is suppressed by status; the oracle must distinguish this from a stale read with status OK.
3. A count/byte-count-only check suffices. **Falsifier:** corrupting a physical cache word while keeping written-row/byte counters equal must still be detected by content/provenance comparison.

## Source-grounded model (read directly from pinned c20/c19)

- Producer/consumer anchors: `runtime/src/forward.cpp:1330-1510` (route selection, `selected`, `split_kv_plan`, `roll=!selected`, `roll_first=off==0`, `pa.n=roll?roll_kv_slots(batch):batch.slots()`, `SplitKvRun`), `runtime/src/runtime_internal.hpp:202-240` (`kRollKvRows=191`, `LongKvBatch`, `long_attention_rows`, `roll_kv_slots`), `:2330-2500` (`SplitKv`, `split_kv_plan`, `split_kv_index`, `SplitKvRun`), `runtime/src/runtime_ops.hip:1027-1080` (unpack/gather/zero), `:1289-1485` (window temp/ring, `k_attn_kv_build`), `:1488-1590` (`k_attn_kv_build_batch`, split build/index), `:5307-5319` (window/ring wrappers), `:5468-5495` (batch/split wrappers), `hip/pages.hpp:14-90` (`attention_index`, `visible`, `attention_row<Split>`, page locate), `hip/attention.hip:30-120,130-340,396-433` (64-key visible scan and split row select), `hip/attention_prefill.hpp:60-210` (visible scan), `hip/cache.hip:1-110` (pack/group), `hip/formats.hpp` (BF16/E8M0/E4M3/E2M1), `runtime/src/dist_index.hpp:79-92` (`boundary`, `eligible`), `runtime/src/forward.cpp:2777-2800` (callback only rank 0 and status OK), `runtime/src/collectives.cpp:1141-1175` (`check_device_error`).
- Source mirror arithmetic in `d298.cpp` is separate from an independent reference LUT (explicit FP8/FP4/E8M0/BF16 math) and both are cross-checked exhaustively for all 65,536 window code×scale pairs and all 65,536 latent byte×scale pairs, plus signed zero.
- Producer mirror implements actual `LongKvBatch` grid/ownership, rolling `%191` window writes and index wrap, non-roll span slots, selected/forced routes only where explicitly named, split layout/dense/overflow/staged remap, page pack/gather, `window_build_temp`/`window_ring_update` continuation (128-slot ring), prefix pages and table.
- Consumer mirror implements actual `attention_index` bounds (`k<-1 || k>=n` -> `-2`/`HM_INVALID_ARGUMENT`), `attention_row<Split>` base select, 64-key scan order, and reads all 512 BF16 words. `same_attention_keys` only transposes query/head grouping, not cache addresses, so the oracle checks the full ordered key list.
- Physical memory model records provenance `(epoch, kind, logical position/group)` for every written row and actual words. A read is stale when the actual physical slot/content/provenance differs from the independently computed expected logical source for that consumer `(row,col)`, including legitimate earlier prefix reads which are accepted when their provenance matches the expected logical source.

## Required scenarios (all executed)

Arms: `original` (base/C19 base: no split, batch roll=false), `C19` (pinned c19: split where planned, batch roll=false), `C20` (pinned c20: split where planned, unselected batch roll=true, cap 191).

1. **No failure controls:** rolling route (cr=1, p0=405504, cnt=512, stable) for original/C19/C20; split route (cr=2, p0=327416, cnt=640, prefill, not distributed) for original/C19/C20; prefix/history ring and pages present. Expect zero stale reads, status OK, callback emitted rank 0.
2. **Two consecutive same-sized chunks + missed second launch:** rolling route cnt=512 (chunks 64+64+...), miss chunk index 1 (second 64-row chunk). Expect first stale physical offset read in second chunk row 0, col 0; wrong continuation.
3. **Nonmatching tail:** cnt=544 cr=1 (eight 64-row chunks then 32-row tail), miss tail chunk. Expect first stale read in tail row 0 col 0; no false positives on leftover slots not read.
4. **Two consecutive 4096-row tiles, missed second tile cache build:** tile1 p0=401408 cnt=4096 cr=1 no failure; tile2 p0=405504 cnt=4096 cr=1 with all tile2 cache-build chunk launches missed (earlier valid tile1 continuation remains). Count affected stale rows (target 4096) and report first stale read.
5. **Missed second launch, cr=2 distributed rolling route:** p0=405504 cnt=512 cr=2, distributed=true (split disabled), miss second chunk; expect stale read/wrong continuation.
6. **Delayed split-prefill failure:** split route p0=327416 cnt=640 cr=2; inject remap failure at a later chunk (5) after earlier staged remaps, and build failure at chunk 0. Expect status error, zero consumer launches/reads, no stale read, callback suppressed by status. Also mutate to ignore split status and run consumers -> oracle must detect stale read/wrong continuation (checked mutation).
7. **Changed rank:** rank 0/1/2 vs rank 3 at p0=327416 cnt=640 cr=2: rank<3 eligible -> distributed disables split -> C20 rolling; rank=3 ineligible -> split enabled. Also rank=1 no-failure callback suppressed by rank (expected), and rank=1 missed launch still reports stale read while callback is rank-suppressed.
8. **One-past-end:** corrupt consumer index to `n` (one past `p.n`) -> `attention_index` rejects -> range error, no physical read, suppressed callback; and window wrap boundary `base=190,col=127` mutation omitting the `%191` wrap yields 191 (one past window region into pick rows) -> slot mismatch/stale read.
9. **Corrupted state with equal byte counts:** flip one BF16 word in a physical KV row after a valid build; written-row/byte counters remain equal to the clean run; oracle must still detect the first corrupted read and wrong continuation.
10. **Checked mutations:** `roll190` (cap=190) on span-191 rolling chunk rejected by alias/slot mismatch; `no_wrap` one-past-window rejected; `ignore_split_status` rejected; `miss_second_launch` detected.
11. **No failure:** clean controls across arms/routes; zero stale reads, callback emitted/expected.

## Evidence level, cost, uncertainty

L1 exact arithmetic cross-check + L2 source-derived simulation / L3 host CPU fixture only. No GPU/HIP execution, no WMMA/softmax output parity, no native weights, no model token/logit parity, no timing or bandwidth claim. Visible continuation mapping is at the cache-consumer boundary (ordered visible KV reads and a deterministic probe fingerprint); exact attention/model output difference is an explicitly unresolved condition if not modeled. Host cost reported as elapsed wall time and max RSS; deterministic results checked across g++/clang++.

## Integration and named next test

Coordinator C owns integration. Artifacts in `work/d298`: `PLAN.md`, `d298.cpp`, `run.sh`, `inputs.sha256`, `results.txt`, `REPORT.md`, `manifest.sha256`. Named next test for coordinator C: **`next-c-d276-d298-roll-launch-fault`** — after D276 launch-side repair, run this oracle's missed-second-launch matrix on the repaired candidate and on the pinned pre-repair candidate; repaired must convert lost launches to status error with zero consumer reads, while preserving no-failure parity; then device parity on synthetic pages for the same two-tile/nonmatching-tail/split-delayed-failure matrix.
