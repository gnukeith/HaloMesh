# Stage 4 Independent Pre-Deploy Review: `spellbreak-c-v1` (Reviewer B, independent review)

- **Verdict: `BLOCK`** on one artifact packaging defect only: `halomesh-control-plane-spellbreak-c-v1` was built without the repo's standing `--remap-path-prefix` release flag and embeds 345 `/home/user/.cargo/...` panic paths. Rebuild the control-plane binary with `RUSTFLAGS="--remap-path-prefix=$HOME=/build"` (same as all 9 prior `cp-release-bins`), update its pinned SHA, and re-run the one-line strings check. Zero code/runtime/ISA/test/invariant blockers found; the two shared objects and `halomesh_kernel_bench` are deployable as pinned.
- Target: `spellbreak-c-v1` (`a30b` + 35-file delta, 17,694+/1,163-), audited for `HALOMESH_GROUPED_BM128=0` deployment with `index_513`, `HALOMESH_DIST_INDEX=1`, `HALOMESH_MULTIRUN_FFN_GRAPHS=1`, `A23`/`LH-A15`/`cand-c-v3c`, `sharded_softmax_prob`.
- Date: 2026-12-30. All CPU commands pinned to `taskset -c 2` (CPU 2). Read-only artifacts; locked dirs untouched; scratch in `/tmp/rev-sbc1-sec` removed.

## What this change does

`spellbreak-c-v1` puts the approved `cand-c-v3c` control plane (admin key revoke/delete with strict engine scope scrub, `A23` adaptive mixed chunking, `LH-A15` multimodal parked-session reuse, graceful shutdown hooks) on top of `spellbreak-a30b`, adds `A36 v2` opt-in `BM=128` grouped MoE, `A31` rank-distributed dense index (`kMinGroups=32768`), `A22` 2/4/8-run FFN capture-replay graphs, and `index_513` single-CTA shortlist selection, while keeping every new perf lever default OFF and preserving Spellbreak `dfly2` invariants (`kDflyRows=6`, `shortlist=4096`, `sharded_softmax_prob`, no `SuffixStats`/`verify_drafts`, no `dspine2` kernel code).

| Area | Delta | What changed / why |
|---|---|---|
| `control-plane/src/{ffi,http,keys,main,prefix,scheduler}.rs` + 2 tests | +13.5k | `eval11`/`v3c`: mandatory `hm_engine_revoke_scope` on `DlLibrary` open (`ffi.rs:5133,5160`), optional `hm_engine_get_parked_state` (`ffi.rs:5159`), admin lock + tombstone-then-purge endpoints (`http.rs:2510,2584`), `SessionDiscardGuard`/`DecodeWindow::record_if_active`/`window_tool_cap` fixes, shutdown fences; HTTP/streaming rewritten on tokio axum |
| `kernels/hip/{index.hip,selection.hpp,grouped.hpp,linear.hip}` | +814 | `index_513` kernel + dispatch before WGP fast path (`index.hip:857`); `A36 v2` BM=128 kernels behind exact `HALOMESH_GROUPED_BM128=="1"` (`linear.hip:33,2302`) |
| `kernels/runtime/src/{engine,forward,prefix,snapshot,collectives,vision,spec,worker_config}.cpp` + `dist_index.hpp`, `multirun_ffn_graph.hpp` | +3.9k | Strict two-phase `kCmdRevoke` scrub + bounded teardown + host/GPU scrubs; `A31` allgather index; `A22` `MrFfnTable`; `LH-A15` parked dims/key; new `SnapshotStore` writer with generation fencing |
| `kernels/transport/*` | +277 | `hm_rdma_engine_scrub_{begin,exchange,finish}`, dirty-pool/control-ring/inline cleanses, `HM_TRANSPORT_E_BUSY` |
| `runtime.map`, `halomesh_runtime.h`, `CMakeLists.txt` | +52 | Exports +2 (`hm_engine_revoke_scope`, `hm_engine_get_parked_state`); `test_index_513`; `-Wl,-z,nodelete` for detached bounded writers |

## Evidence (all commands run by this reviewer on CPU 2)

### 1. Pins, modes, patch algebra

| Artifact | Mode | SHA-256 (start == end == pinned) |
|---|---:|---|
| `spellbreak_a30b_overlay_vs_fb57e40b.patch` | 644 | `c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a` |
| `spellbreak_c_v1_delta_vs_a30b.patch` | 644 | `ff97e251793874f113fe4bd1738cefb29d9f4f7993ce88a206a8797fde5e925a` |
| `spellbreak_c_v1_overlay_vs_fb57e40b.patch` | 644 | `2f7ccf4d32db6bdcd77ec1469e969a55a1fc0f0cb7951b43707a81ac20d16655` |
| `build-runtime/libhalomesh_runtime.so` | **0555** | `e1291e19b940674cd91c01c53d5ebf45161ef0d4b767aecc613c0e9433c4711c` |
| `build-kernels/libhalomesh_kernels.so` | **0555** | `4a2c4be003e0d2d405a5dbc13d4308cf32ec6fa878c3734354257b0981c29098` |
| `build-kernels/halomesh_kernel_bench` | **0555** | `828d4c67105e1b3393d03e5320615334d3086ac77217ad372c4d7f197c754372` |
| `cp-release-bins/halomesh-control-plane-spellbreak-c-v1` | **0555** | `cded23763fa629e1c3a98d0caca4baccdc0d24feca85a95c79b4faffc4b3c333` |
| `lab/spellbreak-c-v1/test_spellbreak_c_v1_host.cpp` | 644 | `8b1755fbed2b305766d79517994999eb89aa974c85b0169377114d453082dd0d` (matches REPORT) |

- `cross/src/overlay.patch` == lab overlay patch (`cmp` sha), `sources.sha256 -c` from `cross/src`: **456/456 OK** (452 tracked + 4 new files; file count matches tree).
- `git archive fb57e40b` + a30b overlay: `--check -C3 --whitespace=error` OK, apply OK.
- a30b + delta: `--check -C3 --whitespace=error` OK, apply OK; reverse delta (`-R`) == a30b **byte-exact** (`diff -ruN` empty).
- base + overlay: check/apply OK; reverse overlay == base **byte-exact**.
- `diff -ruN --exclude=.git --exclude=target (base+overlay) cross/src`: **0 lines** (exact). Delta-only files match overlay (`diff` exact).
- `HALOMESH_TIER1_EAGER_FUSIONS=0` was what `build-*` CMake compiled (`CMAKE_BUILD_TYPE=Release`, `-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`); pinned ctest logs show **15/15** kernel tests and **10/10** runtime tests pass.

### 2. ISA audit (`audit_isa.py -v gfx1151` on `/tmp` copies, ROCm LLVM `/usr/lib64/rocm/llvm/bin`)

- `libhalomesh_kernels.so`: rc 0 `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 799, 'images': 6, 'wmma': 2308, 'bpermute': 4030, 'bfi': 1997}`
- `libhalomesh_runtime.so`: rc 0 `{'kernels': 921, 'images': 7, 'wmma': 2392, 'bpermute': 4371, 'bfi': 2069}`
- `halomesh_kernel_bench`: rc 0 `{'kernels': 810, 'images': 7, 'wmma': 2340, 'bpermute': 4064, 'bfi': 1997}`
- `index_513_shortlist_kernel` present in all 3 with identical **27 VGPR / 51 SGPR / 44120 B LDS**. Counts match 799/810/921 and 27/51/44120 exactly.

### 3. ABI, security, Spellbreak invariants

- **Exports**: `nm -D --defined-only` runtime = 22 `T hm_engine_*`; vs a30b runtime = **+2 only** (`hm_engine_revoke_scope`, `hm_engine_get_parked_state`), zero removals. Matches `runtime.map` exactly.
- **ffi.rs match**: `HmRevokeScopeFn = fn(*mut c_void, u64) -> c_int` (`ffi.rs:535`), required via `HM_REVOKE_SCOPE_SYMBOL` (`ffi.rs:536,5133,5160`); `HmGetParkedStateFn` (`ffi.rs:561`) matches C `(eng, seq_id, out_state, out_images, image_cap)`; `HmRuntimeParkedState` 40 B / `HmRuntimeParkedImage` 64 B match header `HM_RUNTIME_ASSERT`s (`halomesh_runtime.h:98-103`; Rust `const _: assert` `ffi.rs:490-495`). All 15 `hm_engine_*` symbols the binary strings reference exist in runtime exports; ffm `hm_*` undefined count in control-plane = 0 (dlopen).
- **Revoke**: engine two-phase (`engine.cpp:28-29,1050-1068,2071-2160`), transport `scrub_begin/finish/exchange` (`rdma_fabric.cpp:470,552,4354`), preflight `7<<16` + signature includes `kCmdRevoke/kRevokeVersion/dist_index/multirun/shortlist`; strict path requires idle worker/CP, fences both streams, scrubs KV pages/tails, DFly side cache, prefix checkpoints, per-seq GPU buffers, workspace, host staging, snapshot store (`prefix.cpp:90-650`, `snapshot.cpp:777`), transport dirty pools/control ring/inline parities (`rdma_fabric.cpp:412-588`); `hm_rdma_engine_destroy` cleanses credit/dummy/inline/control buffers; allocation sizes all 4096 so `OPENSSL_cleanse(...,4096)` is in-bounds (`rdma_fabric.cpp:3012-3016`). Fail-closed on any rank error (`merge_vote` + `fabric_fatal`).
- **cand-c-v3c markers**: `SessionDiscardGuard` (`http.rs:1530,1550`, drop sets cancel before `discard_parked_session`; disarm `http.rs:1323`); `DecodeWindow::record_if_active` (`scheduler.rs:687`, call `ffi.rs:3937`); `can_fit_minimum` (`scheduler.rs:782`) + `window_tool_cap` (`scheduler.rs:808-814`); `drain_terminals` `!seq.cancel.load` (`ffi.rs:3212`); `tool_reserved=false` when `chosen != cold` (`ffi.rs:4256-4259`); `progress_at` refresh (`ffi.rs:4254`). Admin routes require admin + recheck `dispatch_gate` (`http.rs:370,2610`), owner-serialized lock, tombstone before purge; keys constant-time (`keys.rs:326`), `owner_of` (`keys.rs:352`), `revoke_with_user_status` counts `active && !revoked`.
- **Spellbreak invariants**: `kDflyRows=6` (`runtime_internal.hpp:71,708`), `shortlist=4096` default + `HALOMESH_DFLY_SHORTLIST_K` clamp 0..kVocab + `FULL_HEAD`->0 (`runtime_internal.hpp:1396`, `engine.cpp:1021,1046`); `sharded_softmax_prob` fn byte-identical to a30b, `spec.cpp`/`forward.cpp` call blocks and `test_runtime.cpp` tests identical; `math.cpp` & `runtime_ops.hip` untouched vs a30b; `SuffixStats|suffix_stats|verify_drafts` = **0** across tree; `dspine2` = **0** under `kernels/` and **0** in all 3 C++/HIP ELF strings/nm (one test fn name in `ffi.rs:6651` only, harmless carry from v3c). `HM_TIER1_EAGER_FUSIONS=0/1`: 10 host TUs (`engine/forward/collectives/spec/prefix/snapshot/vision/schedule/math/fabric_parity`) `g++ -Wall -Wextra -Werror -fsyntax-only` clean at both tiers.
- **`HALOMESH_GROUPED_BM128=0` audit**: gate is exact `"1"` (`linear.hip:33-38`), BM128 branch only `padded && padded` (`linear.hip:2302`); `grouped.hpp` diff is purely additive helpers, classic schedule untouched; env `0`/unset takes classic path. `index_513` only when `combined && (block_ids||blocks) && shortlist_selection` (`n>131072 || (n>40960 && m>=2)`), WGP thresholds preserved verbatim below (`index.hip:857-863`, only comment reflow removed); WARP32 `#error` guards added.
- **Opt-in levers**: `dist_index=false` / `mr_ffn=false` defaults (`runtime_internal.hpp:1399,1413`); `dist_index::eligible` rejects compact/in_graph/decode<3/prefill<4/n_groups<32768/world!=3 (`dist_index.hpp:86-92`); `MrFfnTable` denies grouped/rows>64/verify<1/non-replicated/cp/pipe/yoco/dual/images/prefixes, table keyed on epoch/fabric_slots/layer/slot/tx/shape (`multirun_ffn_graph.hpp:153-210`), purge fences then `invalidate_after_fence`, teardown `destroy_all` (`engine.cpp:520,2027`). No hot-path sync when flags OFF; warm fence only on first cold MR-FFN shape (`forward.cpp:2103-2111`); dist-index host sync only when enabled (`forward.cpp:697-772`).
- **Snapshot/LH-A15/HTTP**: snapshot files `O_NOFOLLOW|O_CLOEXEC`, 0600, uid/nlink checks, SHA256 header+payload, scope dirs, generation-fenced purge (`snapshot.cpp:29,167,174,240,268,777`); parked reuse verifies scope/owner_key_id/armor/prefix hash/image blake3+sha256+meta/engine parked state (`ffi.rs:3033-3110`); 9 routes, chat/audio authenticate before body read (`http.rs:1037,2095`), body cap 16 MiB, multipart bounded (16 parts, 8 KiB headers, 70 B boundary), `requested_user_id` spoof blocked by `armor_decision` (`tenancy.rs:69`).
- **Hygiene scans**: C++ 3 ELFs `0` `/home/`, `0` private IPs/emails/secrets, no RPATH/RUNPATH; `ldd` expected set (hip64/ibverbs/crypto/stdlib); `hm1_` key literals = 0; patch/test added-line PII/IP/email/home/em-dash = 0; patches ASCII LF. **Control-plane binary: 345 `/home/` hits** (below). `perf_redflag_scan.py` on delta: 386 hits (39 HIGH: 20 sleeps all tests/teardown/snapshot poll, 17 host syncs all off-path/dist-index/warm/revoke, 2 `CORRECTNESS_SKIPPED` = `verify=false` field false positives; 347 CHECK: 283 locks in Rust, 11 removed-fast-path = teardown rewrite/comment/`fixture`, 5 barriers in BM128 opt-in or revoke comment, 1 alloc at `snapshot_start`, 1 bench field). All classified; no hot-path regression with default flags.

### 4. Offline tests (CPU 2, `/tmp` copy of `cross/src/control-plane`)

- `cargo fmt --check`: rc 0. `cargo clippy --offline --all-targets -- -D warnings`: rc 0, 0 warnings.
- `cargo test --offline`: `--lib` **114 passed**, `core` **4 passed**, `cache_and_budget` **12**, `security_and_keys` **8**, `speculation_and_scheduler` **17**, `verified_decisions` **4**; 0 failed/ignored.
- `test_spellbreak_c_v1_host.cpp`: GCC 16.2.1 `-O2 -march=native -D_GLIBCXX_ASSERTIONS` **PASS** (`ALL spellbreak-c-v1 host checks PASSED`); Clang 23.1.8 `-O2 -fsanitize=undefined -fno-sanitize-recover=all` **PASS** (same line, rc 0).
- `test_index_513.cpp`: GCC `-O2` **PASS**, Clang UBSan **PASS**, plus copied cross-built `test_index_513` **PASS**; all `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`. Copied `test_abi` rc 0.

## Blocking

1. **`research128/cp-release-bins/halomesh-control-plane-spellbreak-c-v1` (built at `cross/src/control-plane`) embeds 345 `/home/user/.cargo/registry/...` paths**
   Evidence: `strings -a | grep -c '/home/'` = **345** (594 unique paths, all `/home/user/.cargo/registry/src/index.crates.io-*/...`, e.g. `h2-0.4.21/src/proto/streams/store.rs`, `axum-0.8.9/...`). No project path, no IP/email/secret. Compare every prior `cp-release-bins` binary (`base`, `a30`, `cand-a/b/c`, `eval11`, `cand-c-v3c/v3d`): **home=0**, strings are `/build/.cargo/...`; release wrappers set `RUSTFLAGS="--remap-path-prefix=$HOME=/build"` (`research128/release/clean*/start-host.sh:11`). `rust-release.log` shows an in-tree `cargo build --release` without that flag.
   Fix: rebuild control-plane with `RUSTFLAGS="--remap-path-prefix=$HOME=/build" cargo build --offline --release --bin halomesh-control-plane` in the staged `cross/src/control-plane`, replace the 0555 artifact, update pinned SHA. Reproduced in `/tmp` from the same tree (`1m 24s`, rc 0): `home=0`, `build=345` (`/build/.cargo/...`), sha `20bed2cbe57e356e58f804b932bc4d0f467ca2a63e475f4941a26af042dd1d86` (new build, so pin must change; sizes 9,862,000 -> 9,857,264).
   Note: code/runtime itself has zero blockers; if path hygiene is waived, the binary runs as-is, but the pinned artifact should match the release recipe before push.

## Nits (non-blocking)

1. `kernels/runtime/src/runtime_internal.hpp:9-10`: duplicate `#include "multirun_ffn_graph.hpp"` (merge leftover; header guard makes it harmless).
2. `control-plane/src/ffi.rs:6651,6675`: test fn/message still says `dspine2` (`adaptive_dspine2_multitoken_decode_completes_cold_mixed_prefill`); no `dspine2` code/symbols anywhere.
3. `ffi.rs` omits `HM_PARKED_FLAG_FINISHED` (C bit 3). Harmless: resume clears `finished` on `kind==1` (`forward.cpp:2685` after `kind==1`), and Rust ignores unknown bits; adding the const would document the ABI.
4. `snapshot.cpp:167` purge fsyncs the scope dir only, not the parent; loss after crash just means a cache miss.

## Cleanup

`/tmp/rev-sbc1-sec` (scratch trees, `/tmp` copies, compiled tests, git scratch repo, remap rebuild) removed; locked build/cp dirs untouched; worktree only adds untracked `work/review-spellbreak-c1-sec/REPORT.md`. Re-hash/mode at exit == start pins.
