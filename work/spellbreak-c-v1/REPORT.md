# Spellbreak Next-Wave Stack (`spellbreak-c-v1`) Report

Assembles Track 2 Spellbreak (`dfly2`) candidate `spellbreak-c-v1` cleanly on top of base commit `fb57e40b4e04c64790212a190717879d1accedd8` plus approved `spellbreak-a30b` (`c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a`). Host-only assembly and verification ran pinned to CPU 6; zero tracked repository files, global configs, `hipcc`, `ssh`, `scp`, `hw-runs/`, or GPU nodes were touched.

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `spellbreak_c_v1_delta_vs_a30b.patch` | 21,858 | 895,363 | `ff97e251793874f113fe4bd1738cefb29d9f4f7993ce88a206a8797fde5e925a` |
| `spellbreak_c_v1_overlay_vs_fb57e40b.patch` | 22,713 | 940,672 | `2f7ccf4d32db6bdcd77ec1469e969a55a1fc0f0cb7951b43707a81ac20d16655` |
| `test_spellbreak_c_v1_host.cpp` | 368 | 15,131 | `8b1755fbed2b305766d79517994999eb89aa974c85b0169377114d453082dd0d` |

## Verified Input SHA-256 Digests

| Input | SHA-256 |
|---|---|
| `spellbreak_a30b_overlay_vs_fb57e40b.patch` | `c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a` |
| `a36_grouped_bm128_v2_vs_b8.patch` | `bfebcb81db5c5329bf29c0231602c19825ec5bd4fb83d8f1a958719c3d416a49` |
| `cand_c_v4_delta_vs_cand_c_v3.patch` | `8ffd20dcac8b8d3ba8d58e01c4373ae187ffeff94cad499e882f5ce44da3b6db` |
| `cand_c_v4b_delta_vs_cand_c_v4.patch` | `cda57aa9c39b74349f48d1e0abc02d4b28e12d57116242208130526ce688ae84` |
| `cand_c_v3c_overlay_vs_b8.patch` | `0807323b012bc85416059808fb52f243e428fa8bbaa1fc2f2e8d5e117d5969c8` |

## Verified `index.hip` Geometry and `index_513` Decision

Checked directly in `fb57e40b4e04c64790212a190717879d1accedd8`:

- `kernels/include/halomesh_kernels.h:267`: `enum { HM_TOP_TOKENS = 512, HM_TOP_BLOCKS = 2048, HM_CANDIDATE_KEYS = 8 * HM_TOP_BLOCKS };`
- `kernels/hip/index.hip`: Sparse-attention `select_scores` uses the exact same `HM_TOP_TOKENS = 512`, `HM_TOP_BLOCKS = 2048`, and `maxima` geometry as `dspine2-b8` (the only base difference was `query_tile(unsigned m)` vs `query_tile(unsigned m, bool compact)`).
- `4096` is strictly `HALOMESH_DFLY_SHORTLIST_K` (the `dfly2` vocab shortlist, separate from sparse-attention index selection).
- **Decision:** Ported `index_513` (`kernels/hip/index.hip`, `kernels/hip/selection.hpp::shortlist_selection`, `kernels/tests/test_index_513.cpp`, `kernels/CMakeLists.txt`) while preserving `spellbreak-a30b`'s streaming WGP thresholds (`p.n <= 65536u + HM_TOP_TOKENS` and `p.n <= 131072u + HM_TOP_TOKENS`) right below the `shortlist_selection(p.m, p.n)` dispatch.

## Why Coordinated `cand-c-v3c` (Not `{ffi.rs,http.rs,scheduler.rs}` Alone)

`cand-c-v3c`'s `control-plane/src/ffi.rs` requires `hm_engine_revoke_scope` via `lib.required_symbol(HM_REVOKE_SCOPE_SYMBOL)` at startup, optional `hm_engine_get_parked_state` for `LH-A15` multimodal parked-session reuse, plus `keys.rs::owner_of`, `prefix.rs::next_purge_token`, and `main.rs` shutdown hooks. Porting only `{ffi.rs,http.rs,scheduler.rs}` would not compile or load `libhalomesh_runtime.so`. Therefore `spellbreak-c-v1` carries the full approved `cand-c-v3c` revocation/shutdown/LH-A15/A23/v3c foundation across `control-plane/`, `kernels/runtime/`, and `kernels/transport/` (excluding `cand-c-v3d`, `dspine2.cpp`, and all `dspine2`-only symbols).

## Preserved Spellbreak (`dfly2`) Invariants

- `kDflyRows = 6`, `shortlist = 4096` (`HALOMESH_DFLY_SHORTLIST_K`), `HM_TIER1_EAGER_FUSIONS=0` and `=1` compatibility intact.
- `spellbreak-a30b`'s `sharded_softmax_prob` exact float32 scaling fix intact in `runtime_internal.hpp`, `spec.cpp`, `forward.cpp`, and `test_runtime.cpp`.
- `SuffixStats`, `SeqState::suffix_stats`, and `SeqState::verify_drafts`: **0 occurrences** across the entire tree (enforced by C++20 `static_assert` concept checks in `test_spellbreak_c_v1_host.cpp`).
- `dspine2` under `kernels/`: **0 occurrences** (`dspine2.cpp`, `hm_topk3_dedup_schedule`, `grouped_fp8` `M=9`, `k_dspine2_cand_score_shard_compact`, and `ngram_draft_extended` excluded).
- `dist_index::kMinGroups = 32768u` (from `cand-c-v4b`), and all new performance levers default OFF:
  - `HALOMESH_DIST_INDEX=0` (`Engine::dist_index = false`)
  - `HALOMESH_GROUPED_BM128=0` (`grouped_bm128_enabled()` checks exact `"1"`)
  - `HALOMESH_MULTIRUN_FFN_GRAPHS=0` (`Engine::multirun_ffn_graphs = false`)
- `cand-c-v3c` markers verified present (zero `cand-c-v3d` code included): `DecodeWindow::record_if_active`, `MixedBudget::grant` `window_tool_cap`, `SessionDiscardGuard` `cancel`, `drain_terminals` `!seq.cancel.load`, `HM_REVOKE_SCOPE_SYMBOL`, and `hm_engine_get_parked_state`.
- `engine_connect_fabric` calls both `fabric_preflight_mode(e)` (with Stage-3 rev 7 `kCmdRevoke` agreement, no `dspine2` bit) and `fabric_readiness_signature(e)` (hashing `kCmdRevoke`, `kRevokeVersion`, `e.dist_index`, `e.multirun_ffn_graphs`, `e.shortlist`, and `dfly` flags). Catching both unused helpers via `clang++ -Werror` prevented silent omission of startup signature negotiation.
- `run_mixed_batch` clears `active[cold].tool_reserved` when `chosen != cold`, and `run_prefill_batch` refreshes `active[chosen].progress_at = Instant::now()`.

## File-by-File Summary (`spellbreak_c_v1_delta_vs_a30b.patch`)

35 files changed, 17,694 insertions(+), 1,163 deletions(-).

| Component | Files | Summary |
|---|---|---|
| Control plane (`cand-c-v3c`) | `control-plane/src/{ffi,http,keys,main,prefix,scheduler}.rs`, `control-plane/tests/{common/mod,revocation_purge_contract}.rs` | Full `eval11` revocation/purge/shutdown, `A23` adaptive 400K mixed chunking, `LH-A15` multimodal parked reuse, and `cand-c-v3c` fixes (`record_if_active`, `window_tool_cap`, `SessionDiscardGuard` cancel, `!seq.cancel.load`). `TokenRing` drops unused `b8` `created_at`/`first_emit_ns`/`last_emit_ns` fields; `concurrent_suffix_limit` and `scheduler.rs` comments from `spellbreak-a30b` preserved. |
| HIP kernels (`A36 v2` + `index_513`) | `kernels/CMakeLists.txt`, `kernels/hip/{grouped.hpp,index.hip,linear.hip,selection.hpp}`, `kernels/tests/test_index_513.cpp` | `A36 v2` zero-spill `BM=128` grouped MoE (opt-in `HALOMESH_GROUPED_BM128=1`) and `index_513` single-CTA shortlist with `spellbreak-a30b` WGP thresholds preserved. No `topk3` or `M=9` changes. |
| Runtime (`eval11` + `A31` + `A22` + `a30b`) | `kernels/runtime/{CMakeLists.txt,runtime.map,include/halomesh_runtime.h,tests/fabric_parity.cpp,tests/test_runtime.cpp}`, `kernels/runtime/src/{collectives.cpp,dist_index.hpp,engine.cpp,forward.cpp,multirun_ffn_graph.hpp,prefix.cpp,runtime_internal.hpp,schedule.cpp,snapshot.cpp,snapshot.hpp,spec.cpp,vision.cpp,worker_config.hpp}` | `hm_engine_revoke_scope`, `hm_engine_get_parked_state`, bounded teardown/scrubbing, `A31` `dist_index.hpp` (`kMinGroups = 32768u`, `allgather_index_chunk`), `A22` `multirun_ffn_graph.hpp` (Phase A 2..8-run FFN graphs + `purge_rank` retirement), `prefix.cpp` and `snapshot.cpp` updated to `bool(e.weights().dfly)` with `dspine2` allocations removed. `math.cpp` and `runtime_ops.hip` stay byte-identical to `spellbreak-a30b`. |
| Transport (`eval11`) | `kernels/transport/{include/halomesh_transport.h,src/rdma_fabric.cpp,src/rdma_runtime.hpp}` | Strict two-phase `kCmdRevoke` transport scrub protocol from `cand-c-v3c`. |

Overlay vs `fb57e40b` (`spellbreak_c_v1_overlay_vs_fb57e40b.patch`): 37 files changed, 18,125 insertions(+), 1,210 deletions(-) (includes `math.cpp` and `runtime_ops.hip` from `spellbreak-a30b`).

## Patch Algebra and Roundtrip Verification

| Tree / Check | Result |
|---|---|
| `BASE_TREE` (`fb57e40b`) | `ef445c964e536d1dc0f74ee2c003d8d855071e31` |
| `A30B_TREE` (`fb57e40b + spellbreak_a30b_overlay`) | `8a0d04b68ff10f09b75f26913a56fc7746cff2f9` |
| `SCV1_TREE` (`spellbreak-c-v1`) | `20634847ff8823099beb4f8c93fdd498d728a65b` |
| `spellbreak_c_v1_delta_vs_a30b.patch` forward & reverse `-C3 --whitespace=error` | `DELTA_FWD_REV_C3=OK` |
| `spellbreak_c_v1_overlay_vs_fb57e40b.patch` forward & reverse `-C3 --whitespace=error` | `OVERLAY_FWD_REV_C3=OK` |
| `diff -ruN --exclude=.git` `(fb57e40b + a30b + delta)` vs `(fb57e40b + overlay)` | `ALGEBRA_A_EQ_B=EXACT` |
| `diff -ruN --exclude=.git` vs staged commit | `ALGEBRA_A_EQ_STAGE=EXACT` |
| Reverse overlay vs `fb57e40b` | `OVERLAY_REVERSE_EQ_BASE=EXACT` |

## Verification Logs (CPU 6, Host Only)

Toolchain: `rustc 1.100.0`, `cargo 1.100.0`, `g++ 16.2.1`, `clang++ 23.1.8`, all pinned with `taskset -c 6`.

### Rust (`control-plane/`)

| Command | Result |
|---|---|
| `cargo fmt --manifest-path control-plane/Cargo.toml --check` | **PASS** (`CARGO_FMT=OK`, exit 0) |
| `cargo clippy --offline --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings` | **PASS** (`CARGO_CLIPPY=OK`, exit 0, 0 warnings) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --lib -- --test-threads=1` | **PASS** (`114 passed; 0 failed; 0 ignored`) |
| `cargo test --offline --manifest-path control-plane/core/Cargo.toml -- --test-threads=1` | **PASS** (`4 passed; 0 failed; 0 ignored`) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --test cache_and_budget -- --test-threads=1` | **PASS** (`12 passed; 0 failed; 0 ignored`) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --test security_and_keys -- --test-threads=1` | **PASS** (`8 passed; 0 failed; 0 ignored`) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --test speculation_and_scheduler -- --test-threads=1` | **PASS** (`17 passed; 0 failed; 0 ignored`) |
| `cargo test --offline --manifest-path control-plane/Cargo.toml --test verified_decisions -- --test-threads=1` | **PASS** (`4 passed; 0 failed; 0 ignored`) |
| `live_components` (offline, no `HALOMESH_TOKENIZER_PATH`) | `34 passed; 3 failed` (tokenizer-gated tests) |
| `template_and_parser` (offline, no `HALOMESH_TOKENIZER_PATH`) | `3 passed; 16 failed` (tokenizer-gated tests) |
| `http_gateway`, `revocation_purge_contract`, `timeout_lease`, `tokenizer_parity`, `wire_contract` | Failed on missing `HALOMESH_TOKENIZER_PATH` (not set in offline environment) |

### C++ Host Unit Tests (`g++ -O2`, `clang++ -O2`, `clang++ -fsanitize=undefined`)

All compiled with `-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`-march=native -D_GLIBCXX_ASSERTIONS` for `A36` `-O2`, `-fsanitize=undefined -fno-sanitize-recover=all` with `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` for UBSan):

- `test_spellbreak_c_v1_host.cpp`: `ALL spellbreak-c-v1 host checks PASSED` (GCC, Clang, UBSan). Covers `dfly2` invariants, default-OFF flags, `shortlist=4096`, `sharded_softmax_prob` across 8 temperatures x sharp peaks `20/25/40` + non-finite/overflow/zero-sum, `SuffixStats`/`verify_drafts` absence `static_assert`s, `A19` concurrent backoff, `A31` `dist_index` (`kMinGroups=32768u`, 3-rank pack/validate/corrupt-status/empty-tail), `A36 v2` BM=128 geometry/planning/packing, `A22` `MrFfn` eligibility/key/table lifecycle, and `shortlist_selection(m, n)`.
- `kernels/tests/test_index_513.cpp`: `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30` (GCC, Clang, UBSan).
- `test_a36_grouped_bm128_host.cpp`: `OK host cases=18` (GCC, Clang, UBSan).

### C++20 Syntax-Only Checks (48/48 OK)

Checked `collectives.cpp`, `engine.cpp`, `forward.cpp`, `math.cpp`, `prefix.cpp`, `schedule.cpp`, `snapshot.cpp`, `spec.cpp`, `vision.cpp`, `fabric_parity.cpp`, `test_runtime.cpp`, and `rdma_fabric.cpp` with `-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__` across both `g++` and `clang++` and both `HM_TIER1_EAGER_FUSIONS=0` and `HM_TIER1_EAGER_FUSIONS=1` (after wiring `fabric_preflight_mode`/`fabric_readiness_signature` in `engine.cpp`): **48/48 OK**.

## Scans and Cleanup

- Privacy/PII/path/secret/em-dash scan across all added lines in both patches and `test_spellbreak_c_v1_host.cpp`: **`TOTAL_SCAN_HITS=0`**.
- `perf_redflag_scan.py` on `spellbreak_c_v1_delta_vs_a30b.patch`: `448 hit(s): 51 HIGH, 397 CHECK` (`CACHED_RESULT=1`, `DEBUG_BUILD=1`, `CORRECTNESS_SKIPPED=2`, `HOST_SYNC=25`, `SLEEP_OR_SPIN=22`, `LOCK=325`, `ATOMIC_OR_VOLATILE=33`, `LOGGING_IN_PATH=31`, `BENCH_FEW_RUNS=1`, `BARRIER_ADDED=5`). Inspected hits: `CACHED_RESULT` (`let cached_tokens`), `DEBUG_BUILD` (pinned `-fno-fast-math -ffp-contract=off`), `CORRECTNESS_SKIPPED` (`bool verify = false;` field in `MrFfn*`), `BENCH_FEW_RUNS` (`uint32_t runs = 0;` field), and `ALLOC_IN_PATH` (`SnapshotStore::Core` init) are false positives/justified; remaining `eval11`/`A31`/`A36 v2` hits come verbatim from the approved reference patches, with `A31` and `A36 v2` gated default-OFF.
- Cleanup: deleted all `/tmp/sb-c-v1-*` scratch directories and files (`TMP_CLEAN=OK`). Read-only base checkout HEAD unchanged at `fb57e40b4e04c64790212a190717879d1accedd8`; worktree only contains untracked `work/`.

## Not Verified Here / Pending Gates

1. **Cross-build & ISA audit (`gfx1151`):** `hipcc` is prohibited here. Cross-build `libhalomesh_kernels.so`, `libhalomesh_runtime.so`, and `halomesh-control-plane` (with `HM_TIER1_EAGER_FUSIONS=0` and `=1`), run `ctest`, and run `audit_isa.py gfx1151` on an authorized build host.
2. **Tokenizer-gated Rust integration tests:** Re-run `http_gateway`, `revocation_purge_contract`, `live_components`, `template_and_parser`, `timeout_lease`, `tokenizer_parity`, and `wire_contract` with `HALOMESH_TOKENIZER_PATH` set.
3. **Independent Stage 4 review:** Required before any cross-build deploy or cluster push.
4. **Live 3-node Spellbreak 4D A/B qualification:** Default-OFF parity against `spellbreak-a30b` plus opt-in sweeps for `HALOMESH_DIST_INDEX=1`, `HALOMESH_GROUPED_BM128=1`, `HALOMESH_MULTIRUN_FFN_GRAPHS=1`, and `index_513`.
