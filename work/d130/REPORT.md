# D130 — split-bank prefill recurrence, exact continuation, and failure boundary

**Role:** C independent challenger. No review authority, no approvals, no deployment. Private development evidence only. Inputs: `V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels` and `cycle/a108`. Sole writable destination: `work/d130`. No source edits, commits, upstream execution, network, devices or agents.

## Decision

a108's dense split bank is **byte-exact in the modeled supported domain** (ratio-two late lanes, single-run eager prefill, immediate successor recurrence, full-window row layout, causal selector, capacity within `tmp_bf16`), **not universal**.

Minimal counterexamples and hard domain edges found:

1. **Tile exhaustion at lane end 450,116**: `n=225058`, `span=4223`, per-lane bank `164000`, overflow `65281` slots, bytes `65281*1028 = 67,108,868` = `64 MiB + 4 B`. End 450,114 (`65,280`, `67,107,840 B`) is the last fitting even endpoint (1,024 B spare). At `HM_CONTEXT_MAX=1,048,576`, needed `374,717,308 B`. Context 409,600 last lane uses `45,023*1,028 = 46,283,644 B` (20,825,220 B spare).
2. **Early fixed 128-window bulk layout**: for pos 100 (`row.windows=101`, `row.picks=50`), default first pick is index 101 (64-key tile 1); a fixed split index pads to 128 and places the first pick at 128 (tile 2). Logical keys match, but 64-key tile grouping changes; `attention_prefill.hpp:64-118` computes online max/rescale/BF16 probabilities/denominator/PV per tile, so byte-exactness is not established. Use layout-preserving per-row `row.windows` + batch stride (test passes), or restrict fixed 640 layout to `p0>=127` full windows.
3. **Error contract mismatch on selected malformed scale**: default private `unpack_latent_row` rejects `HM_NONFINITE` (`runtime_ops.hip:1025-1075`); a108-style deferred dense map returns `kInvalidScale=-2`, which `shared_kv_index` rejects as `HM_INVALID_ARGUMENT` (`runtime_internal.hpp:2298,2316-2327`, `runtime_ops.hip:919-924`, `hip/pages.hpp:56-62`). Unselected malformed groups must be deferred without rejection; selected ones must preserve the private error code if error codes are an observable contract. Otherwise restrict the domain to valid scales, which is not general parity.
4. **Malformed future positive ID**: row at `p0=405504` with `picks[0]=avail=202752`: default private batch loads the future page (no availability check in `k_attn_kv_build_batch`), split shared map masks `group>=available` to `-1`. Restrict to the verified causal selector or retain original behavior.

## Actual default source trace (read-only V)

- Geometry: `runtime_internal.hpp:40-60` (40 layers; ratio two on layers 2–19; `kv_owner` 2/8/14/20; index sources 2/8/14/20/24/28/32/36, lines 327-350); `190-232` (`kAttnBatchWidth=328000`, `kSoloKvWidth=164000`, `LongKvBatch` 64-row tiles, `span`, `max_picks`, `stride`, `slots`); `238-263` (64 MiB `tmp_bf16`, 32 MiB `tmp_f32`, 36 MiB `index_scratch`, `10,485,760 B` index batch, static asserts).
- Arena/lifetime: `workspace.cpp:22-39,87-101,163-169` places two 164,000-row bank/map halves and aliases `index_scratch = tmp_bf16`; `tmp_bf16` is also used later by `apply_wo_a` (`forward.cpp:1481`, `192-193`). Overflow must not survive a successor layer.
- Tag/reuse: `workspace.cpp:5-11` — `UnpackedRows::update` returns true only for `next==layer+1 && !is_index_source(next) && next>2 && same slot/start/count`, and **always advances `*this`** even on reuse. `forward.cpp:1106-1118` resets tags at `target_layers` entry (`2100-2101`) and ordered tiles (`2188-2190`), and selects per-lane `unpacked` vs `serial_second` plus bank/map half offsets.
- Window/page/compression order: `forward.cpp:1172-1187` calls `window_build_temp` (snapshot of old ring + current packed), copies prefix window captures from `window_tmp`, then `window_ring_update`; `1198-1229` updates compression state, saves spec comp inputs, copies prefix comp pairs; `1231-1260` fills group bounds, `ensure_pages`, and packs pages. `forward.cpp:1300-1305` runs index selection before attention. Any split build must run after index users release `tmp_bf16`.
- Late private dispatch: `forward.cpp:1379-1407`: `selected = stable && cnt*(128+512) <= 164000` is false for 4096/2048-row lanes; `kv_batch = tmp_bf16`; the kernel is called with `selected && reuse = false`. Default does **not** reuse private picks across layers, hence a108's opportunity.
- Private kernel: `runtime_ops.hip:1370-1530`; layout is shared window span `0..span-1`, then row-private pick slots `span+i*max_picks+t`. Missing page -> zero row and index `-1`; selected malformed scale rejects immediately; padding -> zero row and `-1`. Deferred dense `gather_latent` (`1025-1075`) uses zero + `-1` for missing and `-2` (`kInvalidScale`) for malformed.
- Attention: `hip/attention_prefill.hpp:31,64-118` (64-key tiles, visible/index order, per-tile online softmax, BF16 probabilities, ordered FP32 denominator/PV); `hip/pages.hpp:39-62` (row-pair key equality and `attention_index` bounds/tree filtering). `same_attention_keys` pairing is safe because window index values differ per row.
- Speculation/continuation: `forward.cpp:3090-3290`; rollback `3244-3273` restores ring slots past `valid_rows` via journal, restores comp snapshot then recomputes `compression_step` using saved comp inputs for valid rows, rolls back pages via `SpecPages` (only pages newly allocated wholly past `valid_rows`), and rolls Engram history. Next step starts at `p0+valid_rows`. `spec.cpp:444-448` and `runtime_ops.hip:1980-1995` rebuild `attn_kv`/indices for draft context. Partial pages keep stale draft rows until the continuation step overwrites the completed groups.

## Hypotheses and results

| Claim | Verdict in this L2 host model | Evidence |
|---|---|---|
| Full-lane late logical key sequences equal default for scattered/repeated/boundary/duplicate queries | **Supported** | 4096 rows ×640 keys ×4 families, 0 mismatches; 4 source/refresh layers boundary, 0 mismatches; odd-p0 lane and partial 1000-row lane, 0 mismatches. |
| Actual fetched 512-BF16 row bytes equal default | **Supported on tested late lane/batch** | Actual 164,000-row bank (167,936,000 B) and full 45,023-row overflow + map (46,283,644 B) materialized; 40,960 compared keys per family on default 64-row private tile vs split addresses, 0 byte mismatches; all 45,023 overflow rows/map words verified; all 4,223 window bank rows verified. |
| Layer recurrence: refresh at 2/8/14, reuse prefix across 5 successors, rebuild window every layer, rebuild overflow every successor | **Supported with tag advancing** | Modeled 2 lanes: source dense builds `1,222,656 = 3*(202752+204800)`; overflow rebuilds `1,319,970 = 15*(42975+45023)`; prefix reuses `30` (15×2 lanes); window builds `152,028 = 18*4223*2`; stale errors 0. Negative controls require tag update, refresh, window rebuild, overflow rebuild. |
| Exact continuation through prefill, decode, speculative rejection, rollback, next odd-p0 step | **Supported in modeled state/byte schedule** | Two-lane 8192 prefill (p0=401408..409600, two captures) → decode p0=409600 → spec p0=409601 rows 8 valid 4 → continuation p0=409605. Default vs split state bytes equal for ring (2,703,360 B), comp (24,576 B), page table, page-written/version, two prefix captures (2×2,727,936 B), Engram history, processed count, page allocator. Rejected rows 4..7 restored to exact journal bytes; committed rows 0..3 keep draft bytes; stale groups 204802/204803 remain in retained page 3200 and are overwritten at next step (group 204802 generation 12→13). Second spec p0=409599 valid 1 releases newly allocated page 3200. |
| Fixed 128-window bulk layout on partial-window rows | **Refuted for byte-exactness** | Minimal structural counterexample pos 100: default pick position 101 (tile 1) vs split fixed position 128 (tile 2). Layout-preserving split matches positions/tiles. |
| Capacity at 409,600 | **Supported** | 45,023×1,028 = 46,283,644 B ≤ 64 MiB. |
| Capacity beyond 450,114 | **Refuted** | 450,116 needs 67,108,868 B = 64 MiB + 4 B; 1,048,576 needs 374,717,308 B. |
| Selected malformed scale error parity | **Refuted as written** | Private immediate `HM_NONFINITE` vs deferred dense `HM_INVALID_ARGUMENT`. |
| Causal producer with future positive ID | **Refuted** | Default loads future group; split masks. Precondition required. |
| Default and split states differ because split writes state? | **No state write by split** | Modeled split adds read-only scratch actions; state writes are shared source-order functions. Equality checks boundary/rollback/capture ordering, not an independent implementation differential. Negative controls below prove sensitivity. |

## Required-state byte parity and deliberate stale reuse

**Required state compared:** `window_ring` (all 40 layers), `comp_state` (3 compressors × 4×512 FP32 slots), `page_table` (8,192 entries), `page_written` + `page_ver` (3 sources × 204,900 groups), prefix captures (window 40×128×528 B and 3 comp pairs), Engram history (3×int64), `processed`, page allocator/free list. All compared bytewise default vs split after prefill, decode, spec rollback, and continuation: equal.

**Scratch vs persistent:** split bank/window/overflow/maps are scratch, not required state. They are reset/invalidated per lane/step; no cross-step or cross-half reuse is assumed. a108's "no cross-step state" is necessary; a stale tag across steps or lanes fails.

**Deliberate stale/reuse controls (each detected):**
- Prefix reused across source refresh 2→8: source 0 vs 1 canonical group row differs bytewise.
- Window reused across layer 2→3: expanded packed rows differ bytewise; split must rebuild window every layer.
- Overflow reused after `tmp_bf16` overwrite by FFN/`apply_wo_a`: poisoned bytes differ from canonical; split must rebuild overflow each successor.
- Shape/start tag omitted: same row count at shifted p0 changes `w_start` and window bytes.
- Missing page mapped to valid zero-row slot instead of `-1`: map sentinel `-1` preserved; a valid zero row would add an extra key.
- Unselected malformed group 200000: dense map holds `-2`, no rejection; immediate reject mutant would fail.
- Index scratch alias: overflow (46,283,644 B) overlaps 36 MiB `index_scratch`; launching overflow build before selector consume changes selector input bytes.
- Ring update before `window_build_temp`: corrupts lane prehistory (lane window union needs old ring for first 127 rows).
- Skipping ring restore, comp recompute, page overwrite, or page rollback: each produces a detected state/window/version difference.

## Peak scratch and alias arithmetic

- Engine `tmp_bf16` at 409,600: split overflow `46,283,644 B` vs default 64-row tile `33,750,016 B` (`+12,533,628 B`); split leaves `20,825,220 B` headroom in 64 MiB. Map starts at `45,023*1,024 = 46,103,552` (4-byte aligned) and ends at 46,283,644.
- Active scratch excluding bank: default `33,750,016 + window_tmp 2,230,272 + per-tile idx 163,840 = 36,144,128 B`; split chunked `46,283,644 + 2,230,272 + 163,840 + per-lane map 656,000 = 49,333,756 B` (`+13,189,628 B`). Bulk split attention activates all `4,096×640×4 = 10,485,760 B` of `attn_idx_batch` (vs 163,840 B per 64-row tile), and the bank touches `164,000×1,024 = 167,936,000 B` (existing arena). Total touched split bulk ≈ `227,591,676 B` (bank + window_tmp + overflow + full idx batch + map), excluding other persistent state.
- Host test peak RSS: `247,868 KiB` (byte-level bank/overflow/default-tile materialization), below 650 MiB. No disk scratch beyond small artifacts; binary removed by `run.sh`.
- `window_tmp`: 4,224×528 = 2,230,272 B ≥ 4,223×528 = 2,229,744 B. `attn_idx_batch` exactly fits 4,096×640; no width >640 generated.
- Minimal exhaustion: 450,114 fits `67,107,840 B`; 450,116 fails `67,108,868 B` by 4 B. Full `HM_CONTEXT_MAX` fails by 307,608,444 B.

## Build, launch, overhead and improvement conditions

- a108 22-lane dense count reproduced: initial `12,097,536` + overflow `7,761,270` = `19,858,806` vs baseline `830,472,192` ratio `41.818838`.
- Last lane only: split dense builds `1,289,745` vs baseline `37,748,736` (`29.27x`); split window builds `76,014` vs baseline `220,032` (`2.89x`).
- **Data-independent waste:** repeated family selects `512` groups, all in bank prefix (`ov_keys=0`), yet dense split still builds `3*204,800 + 15*45,023 = 1,289,745` rows/lane. A selected-union bitmap/epoch build would reduce this case far more and avoid reading unselected malformed/missing rows; dense all-group addresses are only justified when selected union is near `n` (scatter).
- **Launch/sync:** split bulk can use one dense build + one index fill + one attention launch per layer; default uses 64 build/attention pairs (`1,188` vs `50,688` launches over the 22 lanes under a108's bulk assumption, not measured). Chunked split attention keeps 64-row launches with one global dense build/window per layer. No new rank rounds or fences; all on the existing stream. Bulk index fill activates 10.5 MB; pointer-select per fetch adds branches/divergence and cannot be hoisted across mixed bank/overflow keys.
- **3x condition:** with affected slowest-rank elapsed fraction `f`, local phase speedup `r`, added fraction `a`, total speedup is `1/(1-f+f/r+a)`; 3x requires `f(1-1/r) >= 2/3 + a`. At zero added cost: `f>=66.7%`. For a108 traffic ratios: coherent `r=4.581 -> f>=85.28%`; saturated `r=9.815 -> f>=74.23%`; count-ratio optimism `r=41.82 -> f>=68.30%`; scatter `r=1.996` needs `f>100%` (impossible from that transaction ratio alone). Any added `a` (index build, divergence, extra memory traffic) raises these thresholds. No measured `f`, `r`, `a` exists; this report makes **no elapsed speed claim**. Full four-dimensional contract (TTFT, solo/concurrent decode, cold prefill, exact parity) remains unmeasured.
- **Single-lane full-bank alternative:** at 409,600, `n+span=209,023 < 328,000` total `attn_kv` slots; if a scheme can give one 4096-row lane the full bank, overflow vanishes (`0 B`) with 118,977 slots spare. Alternatively enlarge each lane bank by 46,283,644 B (two lanes 92,567,288 B) to eliminate overflow rebuilds; test cache/memory impact. If two lanes must share the 164,000-slot halves, current split remains needed.
- **Fallback/retention:** explicit dispatch to the original private batch path (or fail-fast with a capacity error) when `ov*1028 > 64 MiB` or unsupported layout/spec/lane conditions. Original v8 remains unchanged and is the fallback control. Retain both; no silent precision or contract downgrade.

## Exact reproduction and checksums

Command run (one core, exclusive core-6 lock, one job):

```
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 taskset -c 6 \
  sh -c 'cd work/d130 && ./run.sh'
```

`run.sh` sets `umask 077`, `ulimit -c 0`, `ulimit -f 16384`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`, compiles with `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, sets `ulimit -v 655360`, runs once, writes `results.txt`, removes its temporary binary. Exit `0`; `checks=97 failures=0 maxrss_kib=247868`.

Artifact SHA-256 (manifest in `manifest.sha256`):

- `PLAN.md`: `8348dbdd602c0997b389a8dcb59ab7fe008fed7a7806ab95f8340a39078a91fa`
- `splitbank.cpp`: `fd2014e32cf01104d088b8b3c31eab09d60b956b0a8ffcf3fcec4261ef28fe58`
- `run.sh`: `2827a898657e1d79d6e0431774c09f76a6acd3b53881d9da120b0e333b2e2b0b`
- `results.txt`: `596add63f2581dc6fad16d8c7fd5291c266364ebb7169d810326f90a20c008e8`

Pinned V source fingerprints read (read-only): `forward.cpp 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718`; `runtime_internal.hpp aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c`; `workspace.cpp 1b8cbb2e84d23e250fb5dc643b5ba3cde90ba335b58b263058cbe5e816ae1119`; `runtime_ops.hip 891af0af8897c3b757b8dd909f43ba1d3b7467be61fe0ba15da0b31056213cf3`; `attention_prefill.hpp 1eb7572d31e1236be00b6c302f7c0c6ab52d0562ce0e6d5a122d580e07499c61`; `pages.hpp f4058ff1b66f2b7960c2a08efd3a7847e0bc417eeddbaf887410cada75428543`; `cache.hip 86fd6a64d3c5596c91fda0d733ac9666000db11142f0a6452d95383f45472242`; `prefix.cpp 7aa43b574444fb197730e91385fd9926b56a5c554547f31b1cef5d27394e3d70`; `spec.cpp 3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c`.

**Evidence level:** L1 arithmetic + L2 CPU byte/memory and source-order state model. No L3+ hardware, no native kernel execution, no speed measurement.

## Negative results / limits

- No GPU/HIP execution, no actual `attention_prefill` WMMA/expf or `unpack_latent_row` numerical simulation; expansion/FP8 fixtures are byte-format models. Actual device instruction parity, FP contraction, exception/NaN behavior, cache/TLB/writeback, occupancy, divergence and wave scheduling are unverified.
- No model weights/inference, logits, token sampling, RNG, Tool Armor or delivery timing measured.
- State parity is by shared source-order state machine plus negative controls, not an independent split implementation; full hardware implementation must re-run byte parity against this harness and tests.
- Split bank cannot cover ratio-one late history or full `HM_CONTEXT_MAX`; malformed future IDs and selected malformed error code require fixes/preconditions.
- ML red-flag scan: 4 CHECK hits, all justified/false positive: 3 deterministic fixture seeds (single run each, no seed sweep), 1 threshold string literal in address print. No eval/test weakening, no upstream change.

## Next test for C and coordinator

1. **C (prefill prototype):** Implement selected-union dense split addressing: fixed global group slots, epoch/bitmap over `n` groups populated only for selected groups at refresh, compact selected-overflow map, window rebuilt from pre-resolved `window_tmp` each layer, tags advancing/resetting exactly as `UnpackedRows::update` plus shape/source/lane/step generation. Preserve per-row `row.windows` + batch stride for early rows (or gate fixed 640 to `p0>=127`); preserve `HM_NONFINITE` for selected malformed scales and defer unselected ones; dispatch explicitly to original path above 450,114 or on unsupported `(spec_verify, lane, shape)`. Test against default on scattered, repeated, boundary, odd-p0, partial, 450,114/450,116, speculative rejection/continuation before any hardware timing.
2. **C (second lever):** Test single-lane 4096-row schedule using the full 328,000-slot bank at 409,600 (zero overflow, 209,023 used) vs two-lane split; measure whether serialization/collective cost outweighs removing 46.28 MB overflow traffic and 15 overflow rebuilds. Also compare per-lane enlarged bank (+46.28 MB/lane) if memory budget allows.
3. **Coordinator:** Require a measured worst-rank full-path `f`, local `r`, incremental `a` for any 3x claim (`f(1-1/r) >= 2/3+a`), using actual default v8 controls with exact state/logit/continuation parity; choose dense all-group vs selected-union vs election split per overlap distribution (scatter favors dense all-group; coherent/repeated favors selected union/election). Keep original v8 as explicit fallback; paired independent review remains mandatory before integration or hardware deployment.
