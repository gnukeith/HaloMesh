# Stage 4 Pre-Deploy Review — Candidate C v4b (`cand-c-v4b`, `LH-DEC21`)

**Reviewer:** Reviewer B (independent / independent review)
**Scope:** `cand-c-v4b` delta `+23 / -70` (`-47` net) on top of approved `cand-c-v4`: delete `SuffixStats`/`verify_drafts` + raise `dist_idx::eligible()` floor to `kMinGroups = 32768u`.
**Verdict: `APPROVE`** — zero blockers; 2 low-severity deploy/sweep notes in §6.
**Containment:** CPU-only, pinned `taskset -c 4` (`nice -n 19 ionice -c 3`); no ssh/scp/hipcc/GPU/weights; study paths read-only; scratch in `/tmp/halomesh/review-c4b.*` deleted before exit; only tracked-repo change is this untracked report.

---

## 1. Pinned Artifacts — Start == End SHA-256 & Modes

All five artifacts hashed at start and again after all checks; **start == end exactly**.

| Artifact | Expected SHA-256 | Start | End | Mode / Bytes |
|---|---|---|---|---|
| `lab/cand-c-v4b/cand_c_v4b_delta_vs_cand_c_v4.patch` | `cda57aa9c39b74349f48d1e0abc02d4b28e12d57116242208130526ce688ae84` | MATCH | MATCH | 0644 / 11,120 |
| `lab/cand-c-v4b/cand_c_v4b_overlay_vs_b8.patch` | `67dbcdf4fce40740ac11ad202ed177bdf43bc8639bed1a8159ca10de6264cc8a` | MATCH | MATCH | 0644 / 941,644 |
| `research128/cand-c-v4b-cross/runtime/libhalomesh_runtime.so` | `7bf06fee77fc67700dc3f71473ed431c972ed96c6c0e5fc4857250808f385b65` | MATCH | MATCH | **0555** / 14,291,328 |
| `research128/cand-c-v4b-cross/kernel/libhalomesh_kernels.so` | `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` | MATCH | MATCH | **0555** / 11,276,424 |
| `lab/cand-c-v4b/test_cand_c_v4b_host.cpp` | `2ce9efc97bdddf3f29686c265e9a0e1d03dd0e2c5131968dae644f52ac1d3e70` | MATCH | MATCH | 0644 / 22,033 |

`libhalomesh_kernels.so` is byte-identical to `cand-c-v4-cross/kernel/libhalomesh_kernels.so` (same `eda081b9…` SHA) and to `artifacts.sha256`.

---

## 2. Composition, Tree Identity, and Drift

Staged `git archive db0143a` (`b8`) under `/tmp/halomesh/review-c4b.*`, zero-fuzz `patch -p1 --fuzz=0 --batch`:

- `(b8 + v4_overlay + v4b_delta)` vs `(b8 + v4b_overlay)`: `diff -rq --no-dereference` **rc 0** (byte-identical).
- `cand-c-v4b-cross/src/` vs `(b8 + v4b_overlay)` (excluding staging `.git`): **rc 0**, full tree match.
- Reverse apply `git apply --check -R -C3 --whitespace=error` on overlay in `b8+v4b`: **OK**; forward `-C3` delta on `b8+v4`: **OK**; forward delta `-C3` on `b8+v4b`: **OK**.
- Delta diffstat = exactly the claimed 6 files, `23 insertions(+), 70 deletions(-)`:
  `dist_index.hpp (+4/-1)`, `dspine2.cpp (+1/-1)`, `engine.cpp (+2/-8)`, `forward.cpp (+0/-4)`, `runtime_internal.hpp (+0/-41)`, `test_runtime.cpp (+16/-15)`.
- **Zero drift vs `cand-c-v4-cross/src`** in `kernels/hip/`, `kernels/include/`, `kernels/runtime/include/`, `kernels/transport/`, `control-plane/`, and all other dirs; only the 6 runtime files above differ.
- Headers byte-identical to `cand-c-v3c` overlay (`b8 + cand_c_v3c_overlay_vs_b8.patch`):
  - `halomesh_engine.h` = `f61cebe3…`
  - `halomesh_kernels.h` = `fb7367e3…`
  - `halomesh_runtime.h` = `96723a45…`

---

## 3. Delta Audit (`+23 / -70`)

### 3.1 Clean `SuffixStats` / `verify_drafts` deletion

- `grep -rnE 'SuffixStats|suffix_stats|verify_drafts'` across staged `b8+v4b` and `cand-c-v4b-cross/src` (excl. `.git`): **0 hits**.
- `nm -C libhalomesh_runtime.so | grep -E 'SuffixStats|verify_drafts|suffix_stats'`: **0 hits** (binary also rebuilt from v4b source; mtime 02:29:02 > src 02:28).
- `engine.cpp`: `trim` local/`verify_drafts(trim,active)` → `available_drafts()` in `batch_draft_counts`; `verify_drafts(e.adaptive)` → `available_drafts()` in solo `step_plan_build`, matching stock-`b8` untrimmed suffix verification. `draft_cap(active,…)` and A19 concurrent `backed_off()` logic unchanged.
- `forward.cpp`: only the 4-line `suffix_stats.observe(...)` block removed; `s->observe(count,valid_rows)` kept.
- `runtime_internal.hpp`: `SuffixStats` struct, `SeqState::suffix_stats`, `verify_drafts()` removed; `wipe_seq_state` zeroing removed. `SeqState` is internal-only (not public ABI; `snapshot.cpp` has no `SeqState`/raw-struct serialization; no `sizeof(SeqState)` persisted).
- `test_runtime.cpp`: `SuffixStats` block removed; A19 sampled test now checks `available_drafts() == 16` + `draft_cap(8,true) == 0`; `test_switches` adds explicit threshold checks; both called from `main()` (lines 8645, 8692).

### 3.2 `kMinGroups = 32768u` + 3-rank lockstep

- `dist_index.hpp`: `kMinGroups = 32768u`; condition `n_groups >= kMinGroups` (signature unchanged). No other `eligible()` call site in production except `forward.cpp:808` (`index_queries`).
- Units confirmed in code: `compress_ratio` gives `cr=2` for layers 2/8/14 and `cr=1` for layer 20; `is_index_source` also covers compact 24/28/32/36 (`compact=true` → always false). `index_queries` receives single-run `n=(p0+cnt)/cr` (`forward.cpp:1238`) and multi-run `n=batch.max_groups` where `max_groups=max(end/cr)` (`runtime_internal.hpp:1836`, `forward.cpp:1082`). Boundary: `32767` groups off, `32768` on for decode rows ≥3 / prefill rows ≥4; `512/2828/5657/16384/32767` all off; `32768/204823/409647` on (layer 20), half-rate layers 2/8/14 turn on at `65,536` tokens.
- **Lockstep proof:** every `eligible` input is shared across ranks except `rank`: `enabled=e.dist_index` (env + included in `fabric_readiness_signature` readiness barrier `engine.cpp:1297`), `world_size=3`/`rank∈{0,1,2}` (all pass `rank<3`), `total_rows`/`n_groups` from same step plan/runs/layer, `compact`/`is_prefill` plan-derived, `in_graph`/`cp_capture` same step capture state. Deterministic function of `(layer, shared plan)`; no rank-local divergence at any layer/context boundary. At 5,657 tokens all 4 dense index layers local (no 12 allgathers/24 syncs); at 409,647 all 4 distributed.

### 3.3 ABI vs `halomesh-control-plane-cand-c-v3c`

- `nm -D --defined-only` full dynamic-symbol table of v4b runtime `.so` vs v4 runtime `.so`: **diff rc 0** (identical 22 `hm_*` C exports + all other dynamic exports).
- Staged `v3c` overlay `control-plane/src/ffi.rs`: `HM_ENGINE_ABI_VERSION=3`, `HM_RUNTIME_ABI_VERSION=3`; runtime headers byte-identical to v3c (above). All runtime `hm_*` symbols referenced by `halomesh-control-plane-cand-c-v3c` are present (only `hm_armor_*` / `hm_audio_*` strings are absent, loaded from separate optional libs). Zero ABI drift.

---

## 4. ISA Audit + Binary Hygiene + CTest Log

- **Re-ran** `audit_isa.py -v gfx1151` on `runtime/libhalomesh_runtime.so` (CPU 4, rc 0, ~11 s):
  `... gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 1065, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}`
  Matches pinned `runtime-isa.log` tail and required 1065 kernels / wave32 / 0 spills-scratch-FP64.
- `ldd`: runtime = `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++/m/gcc_s/libc` (+ transitive HSA/drm/numa/zstd from `/lib64`); kernels `.so` same minus verbs/crypto. No RPATH/RUNPATH in either (`readelf -d`).
- `strings -a` PII/path scan on both `.so`: **0 hits** for `/home/`, `/Users/`, `user`, email, `.local` path, RFC1918 IPs, private-key markers, ssh keys; no `/build` or `/tmp/` debug prefixes. Added-line scan: delta `0`, test `0`, overlay `0` real hits (21 `.local` regex hits are all C++ `ex.local`/`ex1.local`/`peer.local` member accesses).
- CTest evidence: `cand-c-v4b-cross.log` = build from `$CROSS/src` + **10/10 tests passed, 0 failed** (`runtime_tests` 1.24 s, `vision_exact` 0.73 s, all 10 passed) + `CAND_C_V4B_CROSS=PASS`. Cross `Testing/Temporary/LastTest.log` confirms `runtime_tests: all checks passed` and `vision_exact: all checks passed`; `runtime_tests` binary mtime 02:29:19 > test source 02:28:44, lib `.so` mtime 02:29:02.

---

## 5. `test_cand_c_v4b_host.cpp` — GCC 16 + Clang 23 (CPU 4)

Extracted verbatim `fabric_readiness_signature()` (`engine.cpp:1113`) and `spec_verify_plan()` (`spec.cpp:202`) from `cand-c-v4b-cross/src` into `extracted_under_test.inc` (wrapped in `namespace hmrt`), compiled against v4b headers with:
`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=1`.

| Compiler | Compile | Run | Output |
|---|---:|---:|---|
| GCC 16.2.1 | rc 0 | rc 0 | `SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716` / `PASS cand_c_v4b_host: LH-DEC20 9-step untrimmed, dist_index>=32768, 16 distinct sigs, parity+coexistence OK` |
| Clang 23.1.8 | rc 0 | rc 0 | identical stdout (`cmp` OK) |
| Clang 23.1.8 ASan+UBSan (`-O1 -g -fsanitize=address,undefined`, `detect_leaks=1:halt_on_error=1`) | rc 0 | rc 0 | identical stdout (`cmp` OK), no sanitizer reports |

Independent mutations (scratch header, same flags): old `n_groups > kTopTokens` → **CAUGHT** (`FAIL …:243`); strict `n_groups > kMinGroups` → **CAUGHT** (`FAIL …:251`). Test covers 9-step LH-DEC20 untrimmed widths (`ready=24/6/182/108/21` → `rows=25/7/183/109/22`, 204 copy tokens), 400K `ready=24→rows=25`/`ready=45→rows=46` even when `backed_off()`, threshold boundaries below/at/above on all ranks, 16 distinct 4-bit readiness signatures, chunk/self-pick parity, 3-rank pack/validate frame parity, MrFfn coexistence/default-off.

---

## 6. Findings / Notes (non-blocking)

| # | Severity | Finding | Disposition |
|---|---|---|---|
| N1 | Low (tuning/deploy) | `kMinGroups=32768` groups means half-rate layers 2/8/14 activate at **65,536** tokens (cr=2), while layer 20 activates at 32,768 tokens. At 32K–65K only layer 20 is distributed; at 32,767 all off. | Intentional/documented in header + test; live 16K/32K/64K sweep already pending hardware gate. |
| N2 | Low (rollout) | `fabric_readiness_signature()` is byte-unchanged vs v4 (no version bump), so a mixed v4/v4b cluster would pass the readiness barrier yet diverge on eligibility/trim at contexts 512..32K (one rank allgathers, peers local → hang/timeout). | Deploy all 3 ranks atomically from `cand-c-v4b`; document "same binary/flags on all ranks" (same rule as v4). Live 3-node preflight catches mismatched flags, not v4-vs-v4b; do not do rolling v4→v4b. |

No memory-safety, peer-validation, security, or ABI issues found; deleted code is clean (no `SuffixStats`/`suffix_stats`/`verify_drafts` remnants in source or binary).

---

## 7. Residual Hardware Gates (not run here, by containment)

1. 3-node live RDMA A/B: `short_solo_edit_greedy` recovery (~76→~91.7 tok/s), 5,657 TTFT drop (~4661→~4480 ms), 409,647 cold + 409,698 tool-return greedy parity vs stock-b8; sweep 16K/32K/64K to tune `kMinGroups`.
2. Pair `cand-c-v4b-cross` libs with `halomesh-control-plane-cand-c-v3c` (headers/ABI verified identical); atomic all-rank rollout (§6 N2).

**Final verdict: `APPROVE`** for `cand-c-v4b` (`cand_c_v4b_overlay_vs_b8` + pinned cross libs + host test), subject to the live 3-node gates above and atomic all-rank deployment.
