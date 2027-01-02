# D97 report: corrected-token native MTP beside DSpine2 or DFly2

## Bottom line

Metadata-only verdict against the assigned `reference-v8` binder and the two supplied targets:

| Target | Native MTP alone | Beside DSpine2 | Beside DFly2 |
|---|---|---|---|
| `consolidated` (`params.json` + consolidated index) | REFUTED | REFUTED | REFUTED |
| `ds_stock` (`ds-stock-config.json` + stock index) | Metadata complete | REFUTED at namespace (2,392 duplicate keys) unless target-MTP keys are namespaced | Metadata complete, current code REFUTED (runtime patch required) |

- The consolidated target is a different model/schema: 96,063 of 96,081 stock binder names are absent (only 18 coincidental names match: `norm.weight` and 17 `layers.N.ffn_norm.weight`), 26 geometry fields differ, and every native MTP layer/top projection is absent. Even the stock-shaped DSpine2 and DFly2 drafters cannot bind to its target taps. No minimal pairing patch exists.
- The stock target exposes every target and native MTP/DSpark projection name required by `loader.cpp` (0 missing of 96,081). Its 4 extra keys (`layers.1.engram.embed.{weight,scale}`, `layers.14.engram.embed.{weight,scale}`) have no `resolve_layout` branch, so the runtime hmidx packer must omit them or loading fails closed (`loader.cpp:425-675`, `917`, `1077`). This is an explicit prerequisite, not a relaxed check.
- Stock + DSpine2 + native MTP is refuted at the flat tensor map: DSpine2's 2,456 names include 2,392 keys in the `mtp.0..2` namespace that collide with stock target MTP names (example `mtp.0.attn.attn_sink`). `load_shards` inserts into one `w.tensors` map and fails at `w.tensors.emplace` (`loader.cpp:2242-2243`). DSpine2 has 2,419 MTP keys; 2,392 of stock's 2,401 MTP keys collide. The 64 DSpine2-only keys are 37 bridge/aux keys and 27 SWA/context extras.
- Stock + DFly2 + native MTP has zero tensor-name collisions and all required names. It is feasible only after a runtime patch: currently `load_shards` erases the MTP section (`loader.cpp:2059-2060`), `build_model_table` sizes `w.layers` to 40 (`loader.cpp:1743-1747`), `workspace_layout` allocates `mtp_ring=0` and no MTP hidden taps with an external drafter (`workspace.cpp:62-63`, `118-125`), target capture and `mtp_seed` are gated off (`forward.cpp:1891-1897`, `2992-3010`, `3280-3292`, `3317-3319`), and `run_drafts` dispatches exactly one proposal source (`spec.cpp:1474-1523`).
- Workspace cost if coexistence is patched: **+402,653,184 bytes (384 MiB) of arena per rank** for either drafter, plus 73,872 bytes of expert-descriptor storage. That is 96 MiB `mtp_ring`, 240 MiB separate MTP hidden taps, and 48 MiB prefix storage. Without a separate buffer, DSpine2's 4-layer `main_hidden` stride collides with native MTP's 3-layer stride (5 shared element blocks across the first 2 rows), and MTP prefix writes overwrite 393,216 bytes per prefix slot of the external drafter's prefix state.
- Corrected-token row ownership in the existing native path is sound and causal: valid rows are `spec_valid_rows(count, emitted)` (`runtime_internal.hpp:1671-1676`, `forward.cpp:3240`), rejected rows are excluded (`forward.cpp:3289-3291` single, `3317-3319` multi via `committed_only`, `spec.cpp:299-303`), and `emitted_tokens.back()` becomes the next anchor (`forward.cpp:3305`, `3308`). Coexistence requires one proposal/Q owner per sequence and step; sampled mixing of DSpine2 sparse-Q with DSpark dense/sharded-Q is rejected by `spec_verify_mode` as `Missing` (`spec.cpp:188-200`, `forward.cpp:3145-3146`).

No model, GPU, shard contents, network, or live service was used. All workspace and row results are static calculations from actual source constants and logic.

## Evidence and reproduction

All commands below ran in the assigned worktree under `work/d97/`, on core 5 with `ulimit -f 16384`:

```sh
cd work/d97
ulimit -f 16384 && taskset -c 5 python3 check_mtp_pairing.py --out results.json > checker.out
echo $?   # 0
ulimit -f 16384 && taskset -c 5 python3 counterexample.py > counterexample.out
echo $?   # 0
```

The checker verifies source anchors before using them, generates the binder name sets from parsed source constants, checks literal coverage against the C++ binder bodies, and exits nonzero on drift. `results.json` is the full bounded result (46,406 bytes); `checker.out` and `counterexample.out` are the concise outputs.

### Input checksums (SHA-256, read-only)

| Input | SHA-256 |
|---|---|
| `params.json` | `3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65` |
| `consolidated.safetensors.index.json` | `54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f` |
| `ds-stock-config.json` | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` |
| `ds-stock-model.safetensors.index.json` | `defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e` |
| `drafters/dspine2-config.json` | `f01c4a021ed9af3cec88cb2339328e2ab025daf371056ac8ad6283b053f0c20f` |
| `drafters/dspine2-model.safetensors.index.json` | `f9eb0cb95e8ddbb39420ea002b5548bd7e5b88d51fd587507d60b9a7e27c9fcc` |
| `drafters/dfly2-config.json` | `0d53324203ab18c69927da96aa27566195602b9ab0aac4867b2819d6a46a051e` |
| `drafters/dfly2-model.safetensors.index.json` | `7192e8294c56f3a9064d7b3dfa4494dc7486009f3229e98e9c6d0d2fbdaf6786` |

Source file hashes read by the checker are in `results.json:inputs.source_sha256`.

### Artifact checksums (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `PLAN.md` | `1f753b694f8f039a06715df9a8ca4409d3530417aec20a296db21a2153f7c0f7` |
| `check_mtp_pairing.py` | `f4701e188de28668e0cb66b907ec3fae17a8f70c7f75f4b58a397700ffcff709` |
| `counterexample.py` | `b3ac3c37c2ab4662bae6729724492b7dbfc143b62b47d2da54f718f97ccc8ed5` |
| `patch-sketch.diff` | `8633bd96f1c5689c010816ea26800ea1164fbc6d602aff75e1cc4c7297ea1b24` |
| `results.json` | `cfa6b451b30ce4aa1fd1c3022317a0308362f6bae2bb273d9f23886550a1f75d` |
| `checker.out` | `8aac96cc8827c5dc952ecd18788324a911277e07b34be0314b71957f5e971f0c` |
| `counterexample.out` | `0a628fc0e2e155446c02e4e2b08c6dc3d577fbb949b1d454f632f768193099ed` |

## 1. Binder, namespace and projection results

The runtime hardcodes DeepSeek-V4.1 geometry (`runtime_internal.hpp:36-104`): hidden 5120, vocab 129280, 40 layers, 64 heads, head dim 512, q-LoRA 1280, KV 512, MoE intermediate 2304, 384 experts top-6, 3 MTP layers with 128 experts top-3 and block 5, DSpine2 block 8, DFly2 6 rows. The stock config matches these fields with **0 mismatches**. The consolidated config matches none of the key geometry: hidden 5632, vocab 262144, 92 layers, 32 heads, head dim 256, q-LoRA/KV absent, MoE expert intermediate 7168, 512 experts top-10, MTP `n_layers=1` versus 3 required, no DSpark fields. 26 consolidated mismatches are listed in `results.json:geometry.consolidated.mismatches`.

| Binder-generated set | Required | Present in inventory | Result |
|---|---:|---:|---|
| Stock target text + MTP | 96,081 | 96,085 | 0 missing, 4 unbound extras |
| Stock target text without MTP | 93,680 | 96,085 | 0 missing |
| Consolidated target | 96,081 | 77,432 | 96,063 missing |
| DSpine2 shard | 2,456 | 2,456 | exact, 0 missing/extra |
| DFly2 shard | 2,392 | 2,392 | exact, 0 missing/extra |

Projection groups for the stock target all have 0 missing: embed/head/norm, target attention LoRA, target HC, DSpine2 target taps (`layers.21/37/38/39`), DFly2 target taps (`layers.28/32/36` indexer/WKV/output), native MTP layers, and native MTP top (`mtp.0.main_proj.{weight,scale}`, `mtp.0.main_norm.weight`, `mtp.2.markov_head.{embed,head}.weight`, `mtp.2.confidence_head.proj.weight`, `mtp.2.norm.weight`; see `loader.cpp:1905-1916`). Consolidated is missing 2/3 embed/head/norm, 5/5 attention LoRA, 4/4 HC, 6/8 DSpine2 taps, 12/12 DFly2 taps, 9/9 sampled native MTP layer names, and 7/7 native MTP top projections.

Binder generation ties to the actual source: `dfly_table` (`loader.cpp:77-190`) yields 2,392 names, `dspine2_table` (`loader.cpp:220-395`) yields 2,456, matching `want_tensors = use_dspine2 ? 2456u : 2392u` (`loader.cpp:2053`). All quoted binder literals are covered by the generated sets; the checker fails closed if not.

### Combination matrix

| Combination | Metadata verdict | Current-code verdict | First failure |
|---|---|---|---|
| consolidated + DSpine2 + native MTP | REFUTED | REFUTED | namespace: 96,063 missing, first `aligner.w1.bias` |
| consolidated + DFly2 + native MTP | REFUTED | REFUTED | namespace: 96,063 missing, first `aligner.w1.bias` |
| ds_stock + DSpine2 + native MTP | REFUTED | REFUTED | namespace collision: 2,392 duplicate keys, e.g. `mtp.0.attn.attn_sink` |
| ds_stock + DFly2 + native MTP | PASS with target-MTP prefix + patch | REFUTED | current loader erases MTP section and sets layers=40 (`loader.cpp:2059-2060`, `1743`) |

Conditional patched path on `ds_stock`: after prefixing target MTP keys when an external drafter is loaded, both DSpine2 and DFly2 combinations pass namespace, projection, binder-count and geometry checks. They still need the runtime patch and require a 384 MiB arena increase; sampled proposal mixing remains invalid.

## 2. Stride and state-layout findings

- **MTP hidden tap stride:** `mtp_seed` reads `e.main_hidden` with a row stride of `kMtpLayers * kHidden = 3 * 5120` (`spec.cpp:260-261`), and `forward.cpp:1895-1897` stores target hidden taps at layers 37..39 in that 3-layer layout. DSpine2 stores four aux layers including layer 21 at `kDspine2AuxLayers * kHidden = 4 * 5120` (`forward.cpp:1891-1893`, `dspine2.cpp:1133`, `1318`, `1357`, `1367`). Sharing the buffer cannot work without changing the stride contract.
- **Concrete aliasing counterexample:** with element-block index `3r+s` for MTP row `r`, stage `s` and `4r+l` for DSpine2 row `r`, layer slot `l`, the first two rows share five blocks: `(0,0,0)`, `(0,1,1)`, `(0,2,2)`, `(1,1,0)`, `(1,2,1)`, at byte offsets 0, 10,240, 20,480, 40,960 and 51,200. Writing MTP taps would overwrite DSpine2 layer 21/37/38 slots and DSpine2 layer 39 would be overwritten by row 1's MTP taps.
- **Prefix stride:** current `prefix_bytes(dfly)` is `kPrefixDraftOffset + (dfly ? kPrefixDflyBytes : kPrefixMtpBytes)` (`runtime_internal.hpp:493-500`). For an external drafter, one slot stores hidden/picks at offset `kPrefixDraftOffset = 2,727,936` for 16,384 bytes, then the external window at `kPrefixDflyWindow = 2,744,320` for 393,216 bytes (total 3,137,536). Native MTP writes `kPrefixMtpBytes = 393,216` bytes starting at `kPrefixDraftOffset` (`spec.cpp:311-313`) when `mtp_seed` captures a prefix. That overlaps all 16,384 bytes of hidden/picks and 376,832 bytes of the external window, 393,216 bytes total per slot. `prefix.cpp:791-807` also uses only `else if` between external and MTP restore paths, and `snapshot.cpp:140` encodes only one drafter mode in `flags`; `prefix.cpp:341`, `snapshot.cpp:149`, `380` use `prefix_bytes(has_ext_draft())` and would use the wrong stride.
- **Prefix capacity needed for coexistence:** 3,530,752 bytes per slot, a delta of 393,216 bytes per slot. Across 128 prefix slots this is 50,331,648 bytes (48 MiB).
- **External-specific buffers:** with an external drafter, workspace also allocates `dfly_hidden`, `dfly_picks`, `dfly_topk_save`, `dfly_window`, and `dfly_global_kv` (`workspace.cpp:119-124`, `144-146`). DSpine2 uses `dfly_window` for its own SWA residual rings (`dspine2.cpp:1181-1187`) and `dfly_topk_save` for its l32/l36 union (`dspine2.cpp:1236-1244`); these cannot be aliased with the MTP ring.

## 3. Workspace (source-derived, not measured)

Calculated with current parsed constants and default layout flags (1 compute lane, 2,048 KV pages, GPU spin sync and zero-copy on, hardware CP graph off, Engram all-gather off). `total` includes arena, KV pages, expert descriptors, staging and the 4-byte device error word.

| Mode | Arena bytes | KV pages | Experts bytes | Staging bytes | Total bytes | `mtp_ring` | `main_hidden` | Prefix/slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native MTP/DSpark only | 4,191,394,048 | 233,422,080 | 3,024,912 | 83,794,432 | 4,511,635,476 | 100,663,296 | 251,658,240 | 3,121,152 |
| DFly2 only | 4,243,167,488 | 233,422,080 | 2,969,472 | 83,794,432 | 4,563,353,476 | 0 | 0 | 3,137,536 |
| DSpine2 only | 4,557,544,192 | 233,422,080 | 3,024,912 | 83,794,432 | 4,877,785,620 | 0 | 335,544,320 | 3,137,536 |
| DFly2 + MTP, patched required | 4,645,820,672 | 233,422,080 | 3,043,344 | 83,794,432 | 4,966,080,532 | 100,663,296 | 0 (+251,658,240 separate taps) | 3,530,752 |
| DSpine2 + MTP, patched required | 4,960,197,376 | 233,422,080 | 3,098,784 | 83,794,432 | 5,280,512,676 | 100,663,296 | 335,544,320 (+251,658,240 separate taps) | 3,530,752 |

Coexistence arena delta for either drafter: **402,653,184 bytes (384 MiB)** exactly = 100,663,296 (96 MiB `mtp_ring`) + 251,658,240 (240 MiB separate MTP taps) + 50,331,648 (48 MiB prefix). Device-total delta is 402,727,056 bytes including 73,872 bytes of newly billed MTP layer expert descriptors. This is a calculated requirement, not a measured allocation.

Current source failure details: `workspace.cpp:118` evaluates `region(&Engine::mtp_ring, ext ? 0 : ...)`, so with either external drafter `mtp_ring` is null while `mtp_seed` unconditionally dereferences it when enabled (`spec.cpp:291-292`). `workspace.cpp:62-63` makes `main_hidden` either 0 for DFly2 or 4-layer for DSpine2; there is no MTP hidden buffer. Existing tests already encode the mutual exclusion: `test_runtime.cpp:1704` asserts external DFly2 leaves `layers.size()==kLayers` and no `mtp_main_proj`, and `test_runtime.cpp:7231` asserts DSpine2 has `main_hidden != nullptr` and `mtp_ring == nullptr`.

The historical V16 numbers in `PERF_LEDGER.md` are not used as current measurements: the ledger describes a 64-slot ABI (`PERF_LEDGER.md:42`) and 3,576-byte step structure, while this source uses `HM_STEP_MAX_SLOTS=256` (`include/halomesh_engine.h:16`) and a 13,560-byte step descriptor. The source-derived workspace model above follows the current source layout line by line (`workspace.cpp:15-177`).

## 4. Corrected-token and valid-row ownership

The corrected-token path is causal and uses only observed tokens:

1. After target verification, `valid_rows = prefill ? count : spec_valid_rows(count, emitted_tokens.size())` (`forward.cpp:3240`, formula at `runtime_internal.hpp:1671-1676`).
2. Accepted/anchor rows `0..valid_rows-1` are the only rows whose hidden state is valid. Rejected draft rows are excluded by rollback and by seeding.
3. For single-sequence verification, `mtp_seed(e, valid_rows, ...)` seeds exactly those rows (`forward.cpp:3289-3291`). For multi-sequence verification, `mtp_seed(e, rows, ..., committed_only=true)` runs after each sequence's `processed` is advanced and scatters only `min(j-i, seq.processed-pos)` for rows with `pos < seq.processed`, skipping non-decode slots (`forward.cpp:3294`, `3317-3319`, `spec.cpp:299-303`).
4. The next anchor is `emitted_tokens.back()` (`forward.cpp:3305`, `3308`), which is the corrected token on a rejection or the bonus token on full acceptance. At the next step it is placed at row 0 (`engine.cpp:1880-1889`); `mtp_seed` has already written the committed history ring, and `dspark_draft_batch` embeds the anchor token and noise rows (`spec.cpp:363-366`, `runtime_ops.hip:1972-1979`) without looking at future target tokens.
5. External drafters use the same valid rows: `save_predecessor`/`dspine2_save_predecessor` receive `valid_rows` (`forward.cpp:3280-3288`), and `dspine2_save_predecessor` sets `dfly_prev_pos` to the last valid row `first+count-1` (`dspine2.cpp:1114-1248`). The subsequent draft batch requires `dfly_prev_pos == s.pos - 1` (`spec.cpp:1444-1448`, `1506-1509`), matching the corrected token at `s.pos`.

Executable row model results (`results.json:row_ownership`):

| Case | Rows | Emitted | Valid rows | Next anchor | Rejected rows seeded |
|---|---:|---:|---:|---|---|
| reject first draft | 4 | 1 | 1 | pos 129, token 10 | no (rows 1..3 excluded) |
| accept one then reject | 4 | 2 | 2 | pos 130, token 99 | no |
| all six drafts accepted + bonus | 7 | 7 | 7 | pos 135, token 77 | none |
| EOS on second output | 4 | 2 | 2 | pos 130, token 1 | no |
| multi-sequence committed-only | slots A(4 rows,2 emitted), B(5 rows,1 emitted) | 3 total | 3 | n/a | no, 3 seeded as expected |

The negative control is explicit: a mistaken rule that seeds all `rows` would seed row positions `[128,129,130,131]` for the first case instead of `[128]`, injecting the rejected draft at `p0+1` into the MTP ring; `counterexample.py` asserts that difference includes exactly the rejected rows.

Proposal/Q ownership when both sources exist:

- `spec_verify_mode` accepts Greedy, OneHot, sharded-Q, sparse-Q or dense `pending_q_probs`, not a mix (`spec.cpp:188-200`). The verification loop branches on `!s.pending_q_sparse.empty()` for all rows (`forward.cpp:3145-3146`).
- With 2 DSpine2 sparse-Q drafts appended to 2 DSpark dense/sharded drafts (`rows=5`), `q_sparse_count=2`, `q_probs_size=258,560` versus `517,120` needed for 4 drafts, and `q_sharded_count=2`; `spec_verify_mode` returns `Missing` (`results.json:row_ownership.mixed_sampled_q`). Per-sequence sharded rows are capped at `kMaxDraftBlock=8` (`runtime_internal.hpp:102`, `700`) while DSpine2 can hybrid-extend to 15 drafts (`kDspine2HybridMaxRows=16`, `runtime_internal.hpp:86`). The minimal safe policy is one proposal source per sequence/step; greedy concatenation would need its own count/Q/budget proof and is not part of the patch sketch.

## 5. Mistaken compatibility claim and executable counterexample

`counterexample.py` tests the claim that stock + DSpine2 + native MTP can share the flat runtime tensor map and run beside each other without namespace/workspace changes, with both drafters and both controls:

- **Claim refuted at namespace:** inserting stock's 96,085 keys and DSpine2's 2,456 keys into the loader's flat map yields 2,392 duplicate emplace failures (example `mtp.0.attn.attn_sink`). Loader returns `HM_ENGINE_E_LOAD` at `loader.cpp:2242-2243`. DSpine2's binder and the stock binder are individually exact, so this is specifically the namespace-collision failure, not a missing-weight failure.
- **Claim refuted at runtime even after namespacing:** current DSpine2 and DFly2 workspaces both have `mtp_ring=0` versus 100,663,296 required; MTP prefix writes overlap 393,216 bytes per slot; aliasing `main_hidden` yields five shared element blocks in two rows; `forward.cpp:1895` skips capture with an external drafter; `spec.cpp:1474-1523` dispatches one proposal source.
- **Positive control:** stock + DFly2 namespace has 0 duplicate keys, DFly2 binder exact (2,392/2,392), stock text+MTP complete (96,081/96,081); still needs the runtime patch.
- **Negative control:** consolidated is missing 96,063 stock binder names (first `aligner.w1.bias`), so no pairing patch can make it work under this runtime.
- **Row-ownership negative control:** seeding all rows instead of `valid_rows` seeds rejected rows; the checker's row model rejects that rule.

`counterexample.py` exited 0 with all assertions holding; raw output is in `counterexample.out`.

## 6. Minimal patch sketch (not applied, not compiled)

`patch-sketch.diff` is limited to sources justified by the trace:

1. **`runtime/src/loader.cpp`:**
   - Keep the MTP section when an external drafter loads; namespace only target MTP keys as `target_mtp.*` when an external index is present, avoiding DSpine2 collisions without editing its fixture/manifest contract.
   - In `build_model_table`, use the `target_mtp.` prefix for target MTP layer/top-level bindings and size `w.layers` to `kLayers + kMtpLayers` only when MTP is present. Existing DSpine2-only and DFly2-only fixtures keep `layers=40` and no `mtp_main_proj`.
   - Existing 4 GiB section cap, 2,456/2,392 tensor counts, single-external exclusivity and fail-closed paths remain intact. The hmidx packer must omit the 4 unbound `engram.embed` keys.
2. **`runtime/src/runtime_internal.hpp`:**
   - Add `prefix_bytes(ext, mtp)` and `prefix_mtp_offset(ext)` with non-overlapping combined layout (external hidden/picks, external window, MTP window); preserve the one-argument overload so existing tests and non-MTP callers keep identical sizes.
   - Add `ModelWeights::mtp_loaded()` (requires 3 bound MTP layers and `mtp_main_proj`), `Engine::mtp_hidden`, and `Engine::mtp_beside_external`.
3. **`runtime/src/workspace.cpp`:**
   - Allocate `mtp_hidden` only when MTP + external coexist; preserve `main_hidden` semantics for DSpark-only (3 layers) and DSpine2 (4 layers). Allocate `mtp_ring` whenever MTP is loaded, not only when no external drafter is loaded. Use `prefix_bytes(ext, mtp)`.
4. **`runtime/src/forward.cpp`:**
   - Capture target hidden taps for DSpine2 and native MTP independently; select `mtp_hidden` when present, else `main_hidden` for DSpark-only.
   - Gate MTP prefill/decode seeding on `mtp_loaded()`, not `!has_ext_draft()`, and make external predecessor save and MTP seed independent blocks so both consume the same valid rows.
5. **`runtime/src/spec.cpp`:**
   - `mtp_seed` uses `mtp_loaded()`, chooses `mtp_hidden` when present, and writes prefix captures via `prefix_mtp_offset(ext)`.
   - Add an opt-in `HALOMESH_MTP_BESIDE=1` one-source selector that routes deferred/external proposal requests through the existing native DSpark path while keeping external drafter state updates. Default behavior (external drafter precedence) is unchanged. Sampled Q is never mixed; greedy concatenation is not claimed.
6. **`runtime/src/prefix.cpp`, `runtime/src/snapshot.cpp`, `runtime/src/engine.cpp`:**
   - Restore and scrub both external and MTP prefix states independently; use combined prefix stride and a new snapshot mode bit; zero `mtp_hidden`; negotiate the opt-in mode bit across ranks (`fabric_preflight_mode` and `fabric_readiness_signature`).

Explicitly not in the sketch: consolidated-target support, simultaneous sampled proposals, greedy multi-source concatenation, or any deployment/commit. The sketch has not been compiled or tested; actual hardware load/parity remains future work.

## 7. Build/load/use prerequisite trace

| Stage | Source lines | Prerequisite verified |
|---|---|---|
| Build | `runtime/CMakeLists.txt:4,10-11,77-78` | Runtime target must be gfx11; loader, spec, dspine2, workspace, prefix, snapshot and engine are compiled into `halomesh_runtime`. No build run. |
| Shard config | `runtime/src/worker_config.hpp:50-82` | `HALOMESH_INDEX`, `HALOMESH_TEXT`, `HALOMESH_MTP`, optional vision; byte checks for each section. |
| Section model | `include/halomesh_engine.h:124-130,227-236` | Five sections (text, MTP, vision, DFLY, DSPINE2); `mtp_path` is a real separate shard. |
| Loader selection | `loader.cpp:2030-2045,2053-2061` | One external drafter only (`dfly_index && ds2_index` invalid); exact tensor counts 2,456/2,392; 4 GiB section cap; MTP section currently erased. |
| Binder tables | `loader.cpp:77-190,220-395,425-675` | DFly2/DSpine2/target tensor names and TP shape rules; binder literal coverage checked. |
| Manifest parsing | `loader.cpp:794-951,996-1093` | Section-to-tensor resolution; external sections resolved via `resolve_dspine2`/`resolve_dfly`; unknown non-draft names fail closed (hence `engram.embed` caveat). |
| Model table | `loader.cpp:1721-1920` | Target text layers, MTP layers and top-level `main_proj`/`markov`/`confidence` bindings; layers size 40 with external drafters today. |
| Allocation/load | `loader.cpp:2096-2109,2127-2135,2239-2250` | External arena and combined side arena; missing shard path fails; flat `w.tensors.emplace` rejects duplicate names; bind external then build table. |
| Workspace | `workspace.cpp:15-20,62-63,118-146,148-177`; `engine.cpp:731-825` | Region layout, mutual-exclusive `mtp_ring`/`main_hidden`/prefix, expert descriptor accounting, workspace initialization. |
| Sequence init | `engine.cpp:879-881,903-908`; `prefix.cpp:341-356,405-430,510-512` | External predecessor pointers, per-slot zeroing of window/ring/draft state, prefix scrub and slot zeroing. |
| Target taps | `forward.cpp:1891-1897`; `dspine2.cpp:1133,1318,1357,1367` | MTP taps layers 37..39 with 3-layer stride; DSpine2 taps include layer 21 with 4-layer stride; DSpine2-only branch skips MTP when external is present. |
| Proposal use | `forward.cpp:2992-3010,3240-3247,3280-3292,3294-3308,3317-3319`; `spec.cpp:47-66,188-200,250-324,354-356,1134-1226,1228-1430,1431-1523` | Corrected-token valid rows, anchor selection, MTP ring seed/prefix copy, Q reservation/verification mode, proposal planning, budgeted dispatch and exclusive source selection. |
| External predecessor | `dspine2.cpp:1114-1248,1250-1512,1514-1523`; `prefix.cpp:791-807`; `snapshot.cpp:140,149,380` | DSpine2 fused hidden/window/top-k saves from valid rows; prefix restore is `if external ... else if MTP`; snapshot mode/stride encode one drafter. |
| Engine/cache init | `engine.cpp:1390-1392`; `dspine2.cpp:815-...` | DSpine2 caches and host staging allocate at startup only when `w.dspine2` is present; requires no extra config beyond binder. |

## 8. Exactness, assumptions, limitations and independent validation

- All inputs were metadata only: JSON configs/indexes and C++/header source. Index files provide names and shard filenames, not tensor headers/shapes. Strides come from supplied configs and runtime constants; actual safetensors bytes were not opened.
- `total_size` in the safetensors indexes is logical bytes and is not equated to the runtime's post-ZIP3/U2 section size cap. No claim is made that the 2.45 GiB / 4 GiB test bounds are met without hmidx evidence.
- No network, external sources, model weights, GPU execution, builds, or live operations were used. No claims of acceptance, throughput, TTFT, or parity are made.
- Source anchors were checked at runtime; `results.json` records exact hashes and line numbers. If the assigned source changes, the checker fails closed on missing anchors or literal coverage.
[Local workflow details omitted.]
- The four extra `engram.embed` stock keys cannot be loaded by current `resolve_layout`; either the packer excludes them or a separate binder change is required. They are unrelated to MTP proposal semantics but are a real load prerequisite.

## 9. Future isolated hardware protocol and retention/fallback

- **Future hardware protocol (not authorized or executed here):** after the patch clears review, build on a dev machine for gfx11/gfx1151, never on compute nodes. Load stock target with MTP and one drafter on 3 ranks; verify exact greedy parity and sampled-output parity against the unmodified target, including rejection at first draft, partial acceptance, full acceptance plus bonus, EOS, and multi-slot mixed prefill/decode. Verify prefix restore and snapshot mode for both sources. Then measure TTFT cold/warm/queued, decode tok/s solo/concurrent/floor/p99, cold prefill tok/s, and native memory cost with interleaved A/B controls and the release workspace numbers above.
- **Retention:** keep native MTP + external coexistence only if the reviewed patch passes load, valid-row rollback, prefix/snapshot and exact parity gates. Otherwise retain the current mutual exclusion: MTP-only or external-only.
- **Fallback:** `HALOMESH_MTP_BESIDE` defaults to 0 in the sketch, preserving existing external precedence. Never silently drop MTP, switch proposal sources, or mix sparse/dense sampled Q. Fail closed on duplicate tensor names, missing projections, wrong strides, null ring/taps, or Q-mode mismatch.

## 10. Relative artifacts

- `PLAN.md`: scope, assumptions, falsifiers, resource plan.
- `check_mtp_pairing.py`: source-coupled metadata checker, binder generator, workspace and row model.
- `counterexample.py`: mistake-claim counterexample with positive/negative controls.
- `results.json`: full structured results and input/source hashes.
- `checker.out`, `counterexample.out`: bounded command outputs.
- `patch-sketch.diff`: minimal conditional patch sketch (not applied).
- `REPORT.md`: this report.
