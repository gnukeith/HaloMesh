# Independent Stage 4 Pre-Deploy Review: Spellbreak (`dfly2`) Tier-0 Port (`A30`)

[Local workflow details omitted.]
**Base commit:** `fb57e40b4e04c64790212a190717879d1accedd8` (`docs(perf): record V18.5 non-cooperative selection and auto-recovery gate`)
**Date:** 2026-12-30

---

## Verdicts

| Target Gate | Verdict | Conditions / Notes |
|---|---|---|
| **(a) Isolated `--v16b-check` on `framework-3`** | **APPROVE** | Zero Critical/High/Medium findings. Only `kernels/hip/index.hip` changed in the kernel library, ISA audit is clean (`wave32`, 0 spills, 0 scratch, 0 FP64), binary hygiene is clean, and all pinned hashes match start-to-end. |
[Local workflow details omitted.]

---

## What This Change Does

This patch ports the Tier-0 lossless runtime, kernel, and control-plane optimizations onto clean Spellbreak base `fb57e40b` across 11 files (`+546 / -113` lines) while keeping DFly2 (`kDflyRows = 6`, `HALOMESH_DFLY_SHORTLIST_K = 4096`) and the existing RDMA fabric API untouched. Specifically, it:

1. Mirrors `device_error` from cached VRAM into offset 64 of the existing coherent `gpu_sync_flag` page inside `k_signal_seq`, eliminating a blocking `hipStreamSynchronize` + `hipMemcpy` on the unmapped spin-sync error check path while keeping timeout fallback and zero-error overwrite.
2. Expands solo decode/verify HIP graph shapes from `{1, 6, 8, 12, 16}` to all widths `1..=16`, adds long-context solo HIP graphs (CP off, replicated projections, 8 index-source layers eager, 32 non-index-source attention layers graphed in separate storage, 40 FFN layers sharing graph storage), stages row metadata into disjoint pinned `arg_host_buf + 8192` for `<= 4096` rows, and balances `index_queries` chunk splits (`72/63 -> 36+36`, `128/127 -> 64+64`).
3. Extends non-cooperative streaming `select_local<512, 0, false, true>` in `kernels/hip/index.hip` through `65536 + 512` (`M >= 4`) and `131072 + 512` (`M >= 6`) on 20-WGP `gfx1151`.
4. Avoids double-hashing parked session prefixes on resume via a rolling `SessionHasher` returned from `ParkedSeq::verified_prefix` (`A16`), adds greedy suffix trimming (`SuffixStats`) plus concurrent greedy suffix widening (`6..=9 -> 31` for 2-3 pure greedy decoders), and wires concurrent suffix backoff (`A19`) through `SeqState::draft_cap` and `plan_drafts`.

### Changes and Why

| File | What Changed | Why |
|---|---|---|
| `control-plane/src/ffi.rs` | Adds `ParkedSeq::verified_prefix` returning verified rolling `SessionHasher`; adds `concurrent_suffix_limit` widening `6..=9 -> 31` for 2-3 pure greedy decoders; adds 2 unit tests | Cuts duplicate prefix hashing on multi-turn session resume; widens safe greedy suffix verification without shifting sampled peer step boundaries |
| `control-plane/src/scheduler.rs` | Updates 2 doc/comments on `MAX_VERIFY_TOKENS_PER_SLOT` | Clarifies DRR learned-proposal cap vs native suffix budget (no behavioral change) |
| `kernels/hip/index.hip` | Adds `65536+512` (`5*m >= WGPS`) and `131072+512` (`10*m >= 3*WGPS`) clauses to combined streaming `select_local<512, 0, false, true>` | Keeps non-cooperative streaming selection active when rows fill `>= 40%` / `>= 60%` of WGPs without cooperative deadlock risk |
| `kernels/runtime/src/collectives.cpp` | Adds `sync_producer_impl` with optional coherent error mirror; updates `clear_device_error` and `check_device_error` | Removes blocking `hipMemcpy` + `hipStreamSynchronize` on the default unmapped spin-sync error check while preserving timeout and mapped fallbacks |
| `kernels/runtime/src/engine.cpp` | Allocates `device_error_mirror` at `gpu_sync_flag + 64`; adds `long_attn_graphs` / `long_attn_warmed` lifecycle; adds `wipe_seq_state` (`explicit_bzero`); wires `verify_drafts` into `batch_draft_counts` and `step_plan_build` | Lifecycle/memory safety for mirror and long graphs; scrubs scalar speculation telemetry on seq teardown; trims greedy suffix bursts |
| `kernels/runtime/src/forward.cpp` | Uses `index_chunk_step`; adds `long_attn` graph dispatch and sparse `decode_gather`; stages row metadata in pinned `arg_host_buf + 8192`; passes `span(plan.rows)` to `eng_hist_rollback`; observes greedy non-EOS suffix stats | Eliminates tail-chunk imbalance, cuts CPU launch overhead on solo long-context decode, avoids 5 pageable stack H2D copies, and feeds `SuffixStats` |
| `kernels/runtime/src/math.cpp` | Updates `eng_hist_rollback` to take `std::span<const RowPlan>` | Decouples rollback from temporary/staged `tok`/`valid` buffers |
| `kernels/runtime/src/runtime_internal.hpp` | Adds `kDecodeMetaOff = 8192` + 4 `static_assert`s, `index_chunk_step`, `SuffixStats`, `SeqState::verify_drafts`, `draft_cap` suffix backoff, `kDecodeRows = {1..16}`, `decode_row_shape`, `decode_sparse_width`, and `Engine` fields | Centralizes bounds checks, compile-time layout invariants, and adaptive suffix math |
| `kernels/runtime/src/runtime_ops.hip` | Generalizes `k_compress_step` and `k_decode_groups` for odd `rows in 1..16`; adds error mirror in `k_signal_seq`; adds sparse `topk` paths in `k_attn_kv_build<true>` and `k_decode_update` | Supports all 16 decode widths (including odd widths on even starts) and sparse long-context graphed attention |
| `kernels/runtime/src/spec.cpp` | Clears `pending_q_deterministic` and `suffix_hit` in `plan_drafts` when `draft_cap` yields 0 drafts | Prevents backed-off suffix streams from carrying stale suffix flags |
| `kernels/runtime/tests/test_runtime.cpp` | Tightens `test_device_graphs` scratch checks across all 16 widths; adds `test_balanced_index_chunks` and `test_suffix_backoff`; updates `test_decode_graphs` and `test_eng_hist_rollback` | Verifies chunk balance, 16-shape parity bounds, rollback spans, and backoff/probe recovery |

---

## 1. Provenance, Hashes, Clean Apply, and Tree Parity

All 5 pinned artifacts matched their expected SHA-256 checksums at **both** audit start and audit end:

| Artifact | Expected & Verified SHA-256 (Start = End) | Mode | Size (bytes) |
|---|---|---|---|
| `spellbreak_tier0_vs_fb57e40b.patch` | `8f95bae692f2c3499d635a01c5c0dd15c1a37bb23e1014e3d9005339d8275b75` | `0600` | 66,974 |
| `build-kernels/libhalomesh_kernels.so` | `c007e58042856d3df97349c59cfd16d836d82644d2afa1440c0afbf8c5ad3da5` | `0555` | 10,701,048 |
| `build-kernels/libhalomesh_kernels.a` | `73e240d47e7464560d633f0bf7ea5c15bda3304700cb00b9808392e8d2b08907` | `0644` | 10,949,226 |
| `build-kernels/halomesh_kernel_bench` | `0a7f48c721bcc6632b9dc9fefa505c1b76165cf8090acca6d04d724d8a925ba5` | `0555` | 11,358,264 |
| `build-runtime/libhalomesh_runtime.so` | `aa6a2ce517245f2959eef264c83a171eeb93394e16ad61ccb2dc654061ac8bfc` | `0555` | 12,460,480 |

*Minor note:* `libhalomesh_kernels.a` is mode `0644` (standard for non-executable static archives), while the three ELF artifacts are `0555`.

- **Base commit check:** `git -C /workspace/HaloMesh-dfly2-fast rev-parse --verify fb57e40b4e04c64790212a190717879d1accedd8^{commit}` resolved cleanly.
- **Clean archive & apply:** Extracted clean `git archive fb57e40b4e04c64790212a190717879d1accedd8` into `/tmp/neon-a30-review-418173/` (removed before exit). Both forward (`git apply --check -C3 --whitespace=error`, `git apply -C3 --whitespace=error`) and reverse (`git apply --reverse --check -C3 --whitespace=error`) succeeded with zero warnings or fuzz.
- **Cross-build tree parity:** `diff -rq --no-dereference -x build -x target "$TMPDIR/patched" "$CROSS/src"` returned zero differences. The only symlink in `$CROSS/src` is `src/kernels/build -> .../build-kernels`. `control-plane/core` is byte-for-byte untouched.

---

## 2. ISA Audit, Build Flags, and Binary Hygiene

- **CMake Release flags (both `build-kernels` and `build-runtime`):**
  - `CMAKE_BUILD_TYPE=Release`, `TARGET_GPU_ARCH=gfx1151`, `HALOMESH_TIER1_EAGER_FUSIONS=OFF`.
  - `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`, `CMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG`.
  - Prefix-map hygiene active: `-ffile-prefix-map=/home/user=/build -fmacro-prefix-map=/home/user=/build`.
- **Mandatory ISA audit (`audit_isa.py -v gfx1151`):**
  - `libhalomesh_kernels.so`: PASS (`gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 790, 'images': 6, 'wmma': 2020, 'bpermute': 4030, 'bfi': 1997}`).
  - `halomesh_kernel_bench`: PASS (`gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 801, 'images': 7, 'wmma': 2052, 'bpermute': 4064, 'bfi': 1997}`).
  - `libhalomesh_runtime.so`: PASS (`gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 912, 'images': 7, 'wmma': 2104, 'bpermute': 4371, 'bfi': 2069}`).
  - Touched kernels verified individually in `-v` output:
    - `select_local<512u, 0u, false, true>`: `30 VGPR, 48 SGPR, 16456 LDS, 0 spills, 0 scratch`.
    - `k_signal_seq`: `3 VGPR, 12 SGPR, 0 LDS, 0 spills, 0 scratch`.
    - `k_compress_step`: `13 VGPR, 21 SGPR, 0 LDS, 0 spills, 0 scratch`.
    - `k_decode_groups`: `5 VGPR, 16 SGPR, 0 LDS, 0 spills, 0 scratch`.
    - `k_attn_kv_build<true>`: `10 VGPR, 26 SGPR, 0 LDS, 0 spills, 0 scratch`.
    - `k_decode_update`: `12 VGPR, 28 SGPR, 0 LDS, 0 spills, 0 scratch`.
  - Cooperative grid launches: zero new `hipLaunchCooperativeKernel` calls introduced.
- **Binary hygiene (`ldd`, `readelf -d`, `strings -a`):**
  - All 4 artifacts have **0** matches for `/home/`, **0** for username, **0** for `framework-*`, private IPs, or personal domains.
  - No stray `RPATH`/`RUNPATH` entries in `readelf -d`; dynamic dependencies are standard system libraries (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libc.so.6`, etc.).

---

## 3. Deep Line-by-Line Code, Concurrency, and Safety Review

### 3.1 Coherent Error Mirror, Ordering, Teardown, and Fabric Compatibility (`collectives.cpp`, `engine.cpp`, `runtime_ops.hip`)

- **Allocation and address invariance (`engine.cpp:771-780`):** `coherent_alloc(4096, nullptr)` routes through `coherent_pool` (`runtime_internal.hpp:113-122`), which verifies `4096`-byte alignment and `hipHostGetDevicePointer(host) == host`. Placing `e.device_error_mirror` at byte offset `64` puts it on a separate 64-byte cache line from `e.gpu_sync_flag` (`[0..7]`) inside the same mapped coherent page, preventing false sharing and guaranteeing host/device pointer equality.
- **Memory ordering (`runtime_ops.hip:860-869`, `collectives.cpp:104-128, 851-872`):**
  - Prior kernels write `*device_error` via `hm::reject` (`atomicCAS(err, 0u, code)` in `kernels/hip/common.hpp:41-43`).
  - `k_signal_seq<<<1, 1>>>` runs strictly after prior kernels on `e.stream` (including `lane_b` work, which `dual_prefill` joins onto `e.stream` via `hipStreamWaitEvent` at `forward.cpp:1563`).
  - When both pointers are passed, `k_signal_seq` performs `__hip_atomic_load(device_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)`, writes `err` (including `0`) to `device_error_mirror` at `__HIP_MEMORY_SCOPE_SYSTEM`, executes `__threadfence_system()`, and release-stores `seq` to `flag` at `__HIP_MEMORY_SCOPE_SYSTEM`.
  - Host `sync_producer_impl` spins on `__atomic_load_n(e.gpu_sync_flag, __ATOMIC_ACQUIRE) == seq`, and `check_device_error` subsequently loads `e.device_error_mirror` with `__ATOMIC_ACQUIRE`.
  - Ordinary `sync_producer(e, count)` passes `mirrored = nullptr`, so `k_signal_seq` receives `nullptr, nullptr` and skips touching `device_error_mirror` on intermediate collectives.
- **Zero-error overwrite & timeout fallback (`collectives.cpp:112-127, 840-872`):**
  - `clear_device_error` clears both `e.device_error_mirror` (release store `0`) and `e.device_error` (`hipMemsetAsync`). `k_signal_seq` always overwrites `device_error_mirror` with the current `err` value (including `0`).
  - If the 20 ms spin window expires, `sync_producer_impl` increments `e.gpu_sync_timeouts`, leaves `*mirrored = false`, and runs `hipStreamSynchronize(e.stream)`. `check_device_error` sees `mirrored == false` and reads `e.device_error` directly via `hipMemcpy(..., hipMemcpyDeviceToHost)`. Because the timeout branch synchronizes `e.stream` before returning, the next `++e.gpu_sync_seq` cannot race a lingering `k_signal_seq`.
  - If `ops::signal_seq` fails to launch or `hipStreamSynchronize` fails, `sync_producer_impl` returns `false` and `check_device_error` fails closed with `HM_ENGINE_E_HIP`.
- **Memory safety & teardown (`engine.cpp:183-189, 256-291, 570-575`):**
  - `wipe_seq_state` calls `explicit_bzero` only on 5 trivial scalar/POD fields (`suffix_stats`, `suffix_hit`, `ema_accept`, `reject_streak`, `backoff_steps`) immediately prior to `delete` in both `seq_reset` and `workspace_free`. Zero UB.
  - `workspace_free` nulls `e.device_error_mirror` immediately after `hipHostFree(e.gpu_sync_flag)` (no dangling pointer, no double free) and resets/clears `e.long_attn_graphs` and `e.long_attn_warmed`.
- **Fabric API compatibility:** Verified against `kernels/transport/src/rdma_fabric.cpp:2711, 3525-3566`: Spellbreak `fb57e40b` uses `rc.slots = HM_RDMA_RING_DEPTH = 8` with `tx_slot = slot = seq % 8`, and `collectives.cpp` adds zero unsupported slot-retirement calls.

### 3.2 Long-Context Solo HIP Graphs, `arg_host_buf`, and Balanced Index Chunks (`forward.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`)

- **Long-context solo graph gating (`forward.cpp:1333-1338, 1408-1481, 1608-1684`):**
  - `graph_shape` restricts graphs to `e.hip_graphs`, 1 run, 1 decode slot (`!kind`), `!n_image_rows`, `spec_verify == (rows > 1)`, `!captures.size`, and `replicated_decode(e.w)`. When `e.cp_graph` is enabled, it stays restricted to `decode_shape(rows, p0)` (`p0 + rows <= 512`), so `long_graph` is always `false` under CP graphs.
  - When `long_graph == true`, `stage_shape = (long_graph && !ffn && is_index_source(layer)) ? -1 : shape`. All 8 index sources (`{2, 8, 14, 20, 24, 28, 32, 36}`, which strictly contain all 4 KV sources `{2, 8, 14, 20}` and all 3 DFly pick layers `{28, 32, 36}`) execute eagerly. `do_attention_layer` also has a fail-closed guard: `if (long_attn && (idx_src || kv_src)) return HM_ENGINE_E_PROTOCOL;`.
  - The 32 non-index-source attention stages capture into `e.long_attn_graphs` (`16 * 40 * rc.slots`); all 40 FFN stages reuse `e.graphs`. `is_warm` warms FFN once either short or long warmup completes, while keeping short and long attention warmups independent (`e.warmed` vs `e.long_attn_warmed`). Verified `batch.cur`/`batch.next` buffer parity and `do_ffn` inputs are invariant across short vs long context for a given `shape`.
  - `reuse = e.kv_unpack_reuse && layer > 2 && !idx_src && !(long_attn && is_index_source(layer - 1))` forces a full sparse unpack on the first graphed layer after every eager index source (`3, 9, 15, 21, 25, 29, 33, 37`), then safely reuses unpacked sparse KV on subsequent layers in that span.
  - For `long_graph == true`, `p0 + rows > 512` and `rows <= 16` implies `p0 >= 497 >= kWindow (128)`, so `d->start = p0 - 127` and `d->span = kWindow + rows - 1`. Verified `k_attn_kv_build<true>` and `k_decode_update` handle boundary transitions (`p0 = 500..512`, `cr = 2` where `avail < 512`, `pos == -1` padding, and fail-closed `hm::reject` on out-of-range `pos`), gather through the full 8192-entry `d->table`, and match `hm_sparse_mla` `pa.width = 640`, `pa.n = kWindow + cnt - 1 + cnt * 512` with exact `-1` masking parity against eager attention.
  - Odd widths in `kDecodeRows = {1..16}` are handled cleanly: `k_compress_step` zeros any incomplete pair `pair_end(start_pos, g) >= rows` under `decode != nullptr`, `ops::compression_step` launches `(rows + 1) / 2` blocks, and `k_decode_groups` (`<<<1, 64>>>`, checked by `static_assert(std::size(kDecodeRows) * kDecodePages <= 64)`) redirects all `t >= live` groups to the scratch page.
- **`arg_host_buf` non-aliasing (`runtime_internal.hpp:72-83`, `forward.cpp:2348-2378, 1625, 1755, 1872`):**
  - `arg_host_buf` is allocated as `kMaxRows * 2 * sizeof(uint32_t) = 65,536 B` (`engine.cpp:477`).
  - Pinned metadata stages `[8192, 8192 + 14 * rows)` for `rows <= kAttnBatchRows (4096)` (max end `65,536 B`, 4-byte aligned for `pos`/`tok`/`erow`).
  - Disjoint from `DecodeState` staging `[0, <= 128)` (`static_assert(sizeof(DecodeState) <= kDecodeMetaOff)`).
  - `embed_rows` and `target_layers` finish with `check_device_error(e)` (`forward.cpp:2428`), synchronizing `e.stream` before `HeadProjection::prepare` / `readback_args` (`[0, 4608)` for `<= 576` rows), `verify_sharded_unfiltered_batch` (`[32768, 65536)`), or `propose_batch` touch `arg_host_buf`.
  - During `spec_verify`, `rows <= kSpecBatchRows (576)` keeps metadata in `[8192, 16256)`, strictly disjoint from both `[0, 4608)` and `[32768, 65536)`.
  - `eng_hist_rollback` now reads directly from `std::span(plan.rows).subspan(run.row0, valid_rows)`, eliminating any dependency on `arg_host_buf` surviving past `target_layers`.
- **Balanced `index_chunk_step` (`runtime_internal.hpp:244-248`, `forward.cpp:535-541`):**
  - `n_chunks = 1 + (count - 1) / cap`, `step = 1 + (count - 1) / n_chunks`.
  - Proven algebraically for all `count >= 1, cap >= 1`: `1 <= step <= cap` and `ceil(count / step) == ceil(count / cap)`. Produces `72 / 63 -> 36 + 36` and `128 / 127 -> 64 + 64`. Guarded by `if (!count) return HM_ENGINE_OK;`.

### 3.3 DFly2 Integrity, A16 Rolling `SessionHasher`, and Explicit A19 Replay / Lossless Evaluation (`spec.cpp`, `ffi.rs`, `scheduler.rs`, `runtime_internal.hpp`, `engine.cpp`, `forward.cpp`)

- **DFly2 intact:** Verified `kDflyRows = 6`, `e.shortlist = 4096` (`HALOMESH_DFLY_SHORTLIST_K`), `dfly_draft_batch`, `dfly_shortlist`, `28/32/36` picks, `dfly_global_kv`, predecessor save, and learned Q/sampler paths are untouched. `spec.cpp` changes only the 4-line zero-offer cleanup in `plan_drafts:1090-1093`.
- **A16 rolling `SessionHasher` security & isolation (`ffi.rs:1946-1960, 2628-2650, 2812-2814`, `session.rs:64-107`):**
  - `self.parked` is keyed by `SessionKey { user_id, model_id, tokenizer, session_id }` derived from `auth.user_id` (`http.rs:380`), never client-spoofable `target_user`.
  - `self.parked.remove(&sreq.key)` enforces one-shot consumption; any mismatch queues `orphan_cancels` and drops the lease.
  - `ParkedSeq::verified_prefix` requires all four conditions before returning `Some(SessionHasher)`: (1) `self.scope_hash == scope`, (2) `!has_images`, (3) strict prefix extension `self.total_len < tokens.len()`, and (4) full 256-bit BLAKE3 digest equality `hasher.hash() == self.state_hash`.
  - Verified `SessionHasher::hash(&self)` calls `blake3::Hasher::finalize(&self)`, which does not mutate internal hasher state, so extending `&request.input_tokens[matched_prefix..]` yields the exact same digest as hashing from index 0. Zero cross-tenant or cache-poisoning vector.
- **Explicit Evaluation of A19 (`SuffixStats`, `verify_drafts`, `concurrent_suffix_limit`, `draft_cap` backoff) and Replay / Lossless Note:**
  1. **Greedy (`temp == 0.0`) output:** 100% lossless and bit-exact invariant. Widening `6..=9 -> 31` (`ffi.rs:2971`), Dinkelbach trimming (`SuffixStats::trim`), and `draft_cap` backoff only change the draft count `K`; greedy target verification (`greedy_commit_count`) is invariant to `K`. Verified `SuffixStats::observe` cannot underflow (`spec_valid_rows` clamps `valid_rows >= 1`), cannot NaN/overflow (`accepted <= 2048`, `rejected <= 4`), and ignores EOS steps.
  2. **Sampled (`temp > 0.0`) token distribution:** 100% **distribution-exact**.
     - `concurrent_suffix_limit` (`wide`) and `SuffixStats::trim` (`verify_drafts` / `batch_draft_counts`) explicitly exclude any batch with a `temp != 0.0` (including negative/`NaN`) peer.
     - `SeqState::draft_cap` (`runtime_internal.hpp:589-593`) *does* back off concurrent (`active >= 2`) sampled suffix hits to `0` drafts (or `1` on every 4th probe step) after 3 consecutive full rejections, and `plan_drafts` clears `suffix_hit`/`pending_q_deterministic` when capped to 0 (emitting pure target decode instead of suffix drafts).
     - Because suffix drafts verify via `verify_one_hot` (`runtime_internal.hpp:1346-1356`), which draws each token directly from the exact target distribution `P(x_t | x_{<t})` via `projection.sample`, reducing the suffix draft count from `16` to `0` or `1` draws from the **exact same target joint probability distribution** with zero distortion.
  3. **Sampled (`temp > 0.0`) seeded replay (`sp.seed`):**
     - **Solo (`active <= 1`):** 100% unchanged (`draft_cap` returns `kSpecMaxDrafts` when `active <= 1`, and `verify_drafts` bypasses `temp != 0.f`).
     - **Concurrent (`active >= 2`):** Because `sample_row` (`forward.cpp:414`) and `filtered_rng` (`forward.cpp:370`) mix `step_id` into the per-token RNG counter, backing off a concurrent sampled suffix hit can shift `step_id` on subsequent tokens if a suppressed suffix draft would have matched the random draw.
     - **Assessment (Acceptable vs Blocker):** **NOT a blocker** for lossless compliance or A/B benchmarking. Concurrent multi-sequence `step_id` is already schedule-dependent under arrival jitter, mixed prefill interleaving, and existing concurrent learned-draft backoff (`draft_cap` already backed off `!suffix_hit` for `temp > 0` in `fb57e40b`), and the lossless contract requires exact greedy parity plus exact `temp > 0` distribution integrity. **Caveat for test harnesses:** run fixed-seed token-for-token replay checks solo (or with `HALOMESH_BATCH_SPEC_ADAPTIVE=0`), and evaluate concurrent `temp > 0` parity on distribution/log-prob/greedy equivalence (or gate suffix backoff on `sp.temperature == 0.f` only if an automated harness strictly demands concurrent fixed-seed replay parity vs `fb57e40b`).

### 3.4 Combined Streaming Selection Bounds (`kernels/hip/index.hip`)

- Checked `index.hip:625-629` against `select_local<512, 0, false, true>` (`index.hip:289-375`) and `selection.hpp:64-75`:
  - On 20-WGP `gfx1151`: `65536 + 512` activates at `m >= 4` (`8+` blocks = `40%` WGPs); `131072 + 512` activates at `m >= 6` (`12+` blocks = `60%` WGPs); `2 * m >= 20` (`m >= 10`) activates at any context up to `HM_CONTEXT_MAX`.
  - No uint32 overflow (`m <= 65535`, `10 * m <= 655,350`).
  - No 16-bit tie-counter overflow even on all-equal logits at 1M context: `wave_winners` clamps per-wave ties to `rank <= HM_TOP_BLOCKS (2048)`, and `16 * 2048 = 32768 < 65536` (`static_assert` on `index.hip:293`).

---

## 4. Rust Verification and Static Red-Flag Scans

All commands ran pinned to CPU 1 (`nice -n 19 ionice -c 3 taskset -c 1`) inside an isolated `/tmp` extract (subsequently deleted):

- `cargo fmt --manifest-path control-plane/Cargo.toml --check`: **PASS** (exit 0)
- `cargo clippy --manifest-path control-plane/Cargo.toml --offline --all-targets -- -D warnings`: **PASS** (exit 0, 0 warnings)
- `cargo test --manifest-path control-plane/Cargo.toml --offline --lib`: **PASS** (`30 passed; 0 failed; 0 ignored`, including `parked_hash_requires_a_matching_text_prefix_and_extends_once` and `concurrent_suffix_widths`)
- Additional pure-CPU tests verified in `/tmp`:
  - `control-plane/core` unit tests: **PASS** (`4 passed; 0 failed`)
  - `cache_and_budget`: **PASS** (`12 passed; 0 failed`)
  - `speculation_and_scheduler`: **PASS** (`17 passed; 0 failed`)
  - `security_and_keys`: **PASS** (`8 passed; 0 failed`)
  - `verified_decisions`: **PASS** (`4 passed; 0 failed`)
  - `live_components` mock FFI tests `ffi_session_park_restore_is_tenant_scoped_and_purged_on_revoke` and `ffi_seed_drafts_suffix_and_commit_steps`: **PASS** (`2 passed; 0 failed`). *(Integration suites requiring `HALOMESH_TOKENIZER_PATH` were not run because no model tokenizer file is staged in `/tmp`.)*

### Red-Flag Scan Dispositions

1. **Performance slowdown scan (`perf_redflag_scan.py`):** 10 hits (3 HIGH, 7 CHECK), **all justified / false positive**:
   - `HIGH HOST_SYNC` (`collectives.cpp:855, 867`) and `HIGH BLOCKING_COPY` (`collectives.cpp:870`): **Justified** (existing mapped/non-spin/timeout fallback paths retained for correctness; the default unmapped spin-sync hot path now bypasses both via the coherent mirror).
   - `CHECK REMOVED_FAST_PATH` (`forward.cpp:1355, 1612, 2336-2340`): **False positive** (signature extension adding `long_graph` parameter, and switching 5 `hipMemcpyAsync` calls from pageable stack arrays to pinned `arg_host_buf + 8192`).
2. **ML integrity scan (`ml_redflag_scan.py`):** 2 hits (1 HIGH, 1 CHECK), **all justified / false positive**:
   - `HIGH HARDCODED_METRIC` (`runtime_internal.hpp:504`, `double reward = 1, survival = p;`): **False positive** (Dinkelbach anchor-token constant inside `SuffixStats::trim`, unrelated to evaluation metrics).
   - `CHECK EVAL_CODE_TOUCHED` (`kernels/runtime/tests/test_runtime.cpp`): **Justified** (adds unit tests for balanced chunks, 16-shape long decode graphs, and suffix backoff; tightens scratch-page check from lane 0 to all 4 entries; weakens zero assertions or tolerances).
3. **Privacy / PII / litter scan on patch:** **0 matches** for `/home/`, usernames, private IPs, personal hostnames, secrets, or `TODO`/`FIXME`/`HACK` markers.

---

## 5. Non-Blocking Observations and Required On-Node Checks Before Full Rollout

1. **Control-plane binary pairing (operational):** The 4 pinned cross-built artifacts in `spellbreak-a30-cross/` are C++/HIP only. `libhalomesh_runtime.so` stays ABI-v3 compatible with the existing gateway, but testing `A16` rolling `SessionHasher` and `ffi.rs` concurrent greedy suffix widening (`6..=9 -> 31`) requires building and staging a Release `halomesh-control-plane` binary from the same patched tree.
2. **Lazy HIP graph RAM headroom (`>= 3 GiB` margin):** Expanding `kDecodeRows` from 5 to 16 widths plus adding `long_attn_graphs` raises the upper bound of lazy-captured `hipGraphExec_t` handles from `3,200` (`5 * 80 * 8`) to `14,336` (`16 * 112 * 8`). Monitor per-rank RSS / free RAM on the drained 3-node A/B run across varied solo spec widths (`m = 1..16`) at short and long context to verify the `>= 3 GiB` free headroom requirement holds.
3. **On-node GPU parity checks to run during Stage 5:** `test_device_graphs` in `test_runtime.cpp` currently exercises short-context `decode_gather(..., sparse=false)` rather than `sparse=true` (`reuse=false -> reuse=true`) or live GPU `k_signal_seq` mirror error/clear transitions. On the drained cluster, run `halomesh_kernel_bench --v16b-check` on `framework-3`, `runtime_tests` (including `--fabric-parity`), and an explicit eager (`HALOMESH_HIP_GRAPHS=0`) vs graphed (`HALOMESH_HIP_GRAPHS=1`) bit-exact logit/token parity check at `p0 >= 512` (e.g. `512`, `1024`, `131072`) for both `m = 1` and `m = 2..16`.
4. **Minor comment nit:** `kernels/runtime/src/runtime_internal.hpp:1010` still mentions `"shared by the five graph shapes"` (now 16 shapes).
