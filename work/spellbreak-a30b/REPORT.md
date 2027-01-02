# Spellbreak a30b Fix Report

Fixes two live 3-node Track 2 Spellbreak (`dfly2`) defects on top of base commit `fb57e40b4e04c64790212a190717879d1accedd8` + `spellbreak-a30` (`8f95bae692f2c3499d635a01c5c0dd15c1a37bb23e1014e3d9005339d8275b75`). The delta is **C++ runtime-only** (5 files under `kernels/runtime/`, `-49` net LOC, zero `control-plane/`, `kernels/hip/`, `kernels/transport/`, or C ABI changes).

## Deliverables and SHA-256 Digests

| Artifact | Lines | Bytes | SHA-256 |
|---|---:|---:|---|
| `spellbreak_a30b_delta_vs_a30.patch` | 226 | 11,172 | `7600bc3c32303a6303253e33fe18d13e7e184fd40e0d9f9809680b614e50395c` |
| `spellbreak_a30b_overlay_vs_fb57e40b.patch` | 1,233 | 63,464 | `c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a` |
| `test_spellbreak_a30b_host.cpp` | 332 | 13,690 | `04531f00dddf3926a26230cedfb9154f96d63c653f147c1e8aa6392c935e5485` |

Pinned inputs and staged git tree IDs:

| Input / Tree | Ref / SHA-256 / Tree ID |
|---|---|
| Base (`fb57e40b`) | `fb57e40b4e04c64790212a190717879d1accedd8` (tree `ef445c964e536d1dc0f74ee2c003d8d855071e31`) |
| `spellbreak_tier0_vs_fb57e40b.patch` | `8f95bae692f2c3499d635a01c5c0dd15c1a37bb23e1014e3d9005339d8275b75` |
| `fb57e40b + a30` | tree `f69b4fc19014d76f6eb5ab423e60303f1e10b638` |
| `fb57e40b + a30 + delta` | tree `8a0d04b68ff10f09b75f26913a56fc7746cff2f9` |
| `fb57e40b + overlay` | tree `8a0d04b68ff10f09b75f26913a56fc7746cff2f9` (byte-identical) |
| Reference `dspine2-b8` | `db0143abed1c91c5c69f984f0cd69f7df934949d` |

## Root Cause Analysis

### Defect #1: `HM_ENGINE_E_PROTOCOL` (`status 9`) on 409,647-token warm repeat (`Case 3b`)

Both `spellbreak-base` (`step=308`, `hip_last=0`) and `spellbreak-a30` (`step=320`, `hip_last=0`) completed cold prefill (`Case 3a`, 409,647 tokens, `temperature=0.0`), restored the 409,600-token prefix in `Case 3b` (`TTFT=359.68 ms` base, `353.16 ms` a30), decoded briefly (`11.3 tok/s` base, `21.85 tok/s` a30), and crashed identically on all 3 ranks with `forward_execute failed: 9`.

Tracing the trace logs and the diff between `fb57e40b` and `db0143ab` showed why:

- Every request before `Case 3b` (warmup, `Case 2a`, `Case 2b`, `Case 3a`, and all 15 requests of `spellbreak-base-conc`) ran with `temperature=0.0` (greedy). `Case 3b` was the first unfiltered sampled request (`temperature=0.6`, `top_p=1.0`, `top_k=0`, `seed=42`).
- `db0143ab` (`dspine2-b8`) passed `Case 3b` (`cached=409600`, `TTFT=352.82 ms`, `decode=32.83 tok/s`) because `dspine2_draft_batch` uses `pending_q_sparse` and never calls `draft_sample_sharded_depth`.
- Both `fb57e40b` and `spellbreak-a30` compile host C++ and `runtime_ops.hip` with `-fno-fast-math -ffp-contract=off` (`kernels/runtime/CMakeLists.txt`). The GPU softmax kernels scale logits in **float32**:
  - `kernels/runtime/src/runtime_ops.hip:1624,1640` (`k_logits_softmax_stats`): `float v = x * p.inv_t;`, `m = block_max(v);`, `sum += expf(row[c] * p.inv_t - m);`
  - `kernels/runtime/src/runtime_ops.hip:1660,1677` (`k_logits_verify_stats`): same float32 scaling.
- On the host, two lines promoted to `double` before multiplying:
  - `kernels/runtime/src/spec.cpp:170-175` (`draft_sample_sharded_depth`):
    `std::exp(double(out_logits[k]) * double(inv_t[k]) - double(globals[k].max_v)) / globals[k].sum_v`
    followed by `if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;`
  - `kernels/runtime/src/forward.cpp:1946` (`fb57e40b`) / `1968-1972` (`a30`, `verify_sharded_unfiltered_batch`):
    identical `double(ps.draft_logit) * double(qr.inv_t_p) - double(ps.max_v)` bug for `p_d`.
- At `T=0.6f`, `inv_t = 1.0f / 0.6f = 1.6666666269302368f`. When `float(x * inv_t)` rounds down by 0.5 ULP relative to `double(x) * double(inv_t)` (45,859/100,000 logits in `[1, 101)` and 9,228/20,000 in `[0.005, 100)`), e.g.:
  - `x=20.0f`: `max_v=33.33333206176758f`, `double(x)*double(inv_t) - double(max_v) = +4.768e-7`, giving `qd = 1.000000476837 > 1.0` at `sum_v=1.0`.
  - `x=25.0f`: `qd = 1.000001549722 > 1.0`.
  - `x=40.0f`: `qd = 1.000000953675 > 1.0`.
- Because `out_logits[k]`, `inv_t[k]`, `globals[k].max_v`, and `globals[k].sum_v` are identical on all 3 ranks after inline exchange, the very first sharp sampled draft token returns `HM_ENGINE_E_PROTOCOL` (`9`) on all 3 ranks with `hip_last=0`.

**Fix:** Added inline helper `sharded_softmax_prob(float logit, float inv_t, float max_v, double sum_v)` in `kernels/runtime/src/runtime_internal.hpp:1299-1304` that scales in float32 (`const float scaled = logit * inv_t;`) before subtracting `double(max_v)`, matching `k_logits_softmax_stats` and `k_logits_verify_stats` under `-fno-fast-math -ffp-contract=off`. Returns `0.0` for non-finite inputs, overflowed `scaled`, or `sum_v <= 0.0`. Replaced both `spec.cpp:170-174` and `forward.cpp:1968-1972` with `sharded_softmax_prob`, keeping the fail-closed check `if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;` strictly intact with zero clamping or tolerance loosening.

Note: For `scaled <= max_v` with `max_v = max_c(float(row[c] * inv_t))`, `double(scaled) - double(max_v) <= 0.0`, so `std::exp(...) <= 1.0`. The rank holding the argmax contributes exact `expf(0.0f) == 1.0f` to `local_sum`, so `sum_v >= 1.0` and `prob <= 1.0` mathematically for all finite float32 logits. Non-`dfly` `prefix.cpp` and `snapshot.cpp` diffs between `fb57e40b` and `db0143ab` are unrelated to this crash (`has_ext_draft()` / `dspine2` flag bit `8u`).

### Defect #2: Short file-edit `-21.7%` regression and 409,647 token-163 greedy divergence

Matching `LH-DEC21` (`cand-c-v4b`), removed `SuffixStats`, `SeqState::suffix_stats`, and `SeqState::verify_drafts` completely from `spellbreak-a30`:

- `kernels/runtime/src/runtime_internal.hpp`: deleted `struct SuffixStats` (old lines 485-517), `SuffixStats suffix_stats` (old line 556), and `SeqState::verify_drafts` (old lines 616-621).
- `kernels/runtime/src/engine.cpp`: deleted `explicit_bzero(&s.suffix_stats, ...)` (old line 184) and the `trim` local in `batch_draft_counts` (old lines 1159-1163); restored `s->available_drafts()` in `batch_draft_counts` (old line 1182) and `step_plan_build` (old line 1326).
- `kernels/runtime/src/forward.cpp`: deleted `s->suffix_stats.observe(count, valid_rows)` (old lines 2655-2659).
- `kernels/runtime/tests/test_runtime.cpp`: updated `test_suffix_backoff()` section 5 to verify `available_drafts() == 16u` and `draft_cap(8, true) == 0u`; added sharp-peak multi-temperature and fail-closed `sharded_softmax_prob` checks to `test_sharded_gpu_spec_sampling()`.

Preserved unchanged: DFly2 `kDflyRows = 6`, `HALOMESH_DFLY_SHORTLIST_K` default `shortlist = 4096`, long HIP graphs (`long_attn_warmed`), zero-alloc host mirror (`device_error_mirror`), `A16` / `A19` concurrent `draft_cap` backoff, balanced `index_chunk_step`, `kDecodeMetaOff = 8192u`, and `control-plane/` (`ffi.rs`, `scheduler.rs`).

Zero remaining references to `SuffixStats`, `suffix_stats`, or `verify_drafts` in the patched tree.

## Diff Stats

Delta vs `spellbreak-a30` (`spellbreak_a30b_delta_vs_a30.patch`):

```text
 kernels/runtime/src/engine.cpp           | 10 ++-----
 kernels/runtime/src/forward.cpp          | 10 +------
 kernels/runtime/src/runtime_internal.hpp | 49 ++++++--------------------------
 kernels/runtime/src/spec.cpp             |  7 ++---
 kernels/runtime/tests/test_runtime.cpp   | 33 ++++++++++-----------
 5 files changed, 30 insertions(+), 79 deletions(-)
```

Full overlay vs `fb57e40b` (`spellbreak_a30b_overlay_vs_fb57e40b.patch`):

```text
 control-plane/src/ffi.rs                 | 106 +++++++++++++++++----
 control-plane/src/scheduler.rs           |   4 +-
 kernels/hip/index.hip                    |  10 +-
 kernels/runtime/src/collectives.cpp      |  40 ++++++--
 kernels/runtime/src/engine.cpp           |  23 ++++-
 kernels/runtime/src/forward.cpp          | 109 ++++++++++++++--------
 kernels/runtime/src/math.cpp             |   8 +-
 kernels/runtime/src/runtime_internal.hpp |  64 ++++++++++---
 kernels/runtime/src/runtime_ops.hip      |  96 ++++++++++++++-----
 kernels/runtime/src/spec.cpp             |  11 ++-
 kernels/runtime/tests/test_runtime.cpp   | 153 +++++++++++++++++++++++++++++--
 11 files changed, 504 insertions(+), 120 deletions(-)
```

## Verification (CPU 5, Host Only)

All compilation and host tests ran pinned to CPU 5 with `taskset -c 5`, `-std=c++20 -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`. Rust `cargo test` was not run because `control-plane/` is unchanged vs `spellbreak-a30`.

- **RED before fix (`test_spellbreak_a30b_host.cpp` compiling real `spec.cpp`, `math.cpp`, `collectives.cpp`):**
  - `fb57e40b` (GCC 16.2.1): `peak=20.0 T=0.6 -> status=9 qd=0.000000000000 pick=0`, exit 1.
  - `fb57e40b` (Clang 23.1.8): `peak=20.0 T=0.6 -> status=9 qd=0.000000000000 pick=0`, exit 1.
  - `spellbreak-a30` (GCC 16.2.1): `peak=20.0 T=0.6 -> status=9 qd=0.000000000000 pick=0`, exit 1.
  - `spellbreak-a30` with `-DEXPECT_A30B` (GCC 16.2.1): failed `static_assert` for both `SeqState::suffix_stats` and `SeqState::verify_drafts`.
- **GREEN after fix (`-DEXPECT_A30B`, testing `T=0.6` sharp peaks `20/25/40`, 8-temperature sweep `0.1..1.2` x 64 logits, `sharded_softmax_prob` edge/fail-closed cases, `SuffixStats`/`verify_drafts` absence, untrimmed `available_drafts() == 16u`, and `A19` `draft_cap(8, true) == 0u`):**
  - GCC 16.2.1 `-O2`: `peak=20.0/25.0/40.0 T=0.6 -> status=0 qd=1.000000000000 pick=43881`, `ALL spellbreak-a30b host checks PASSED` (exit 0).
  - Clang 23.1.8 `-O2`: same output, `ALL spellbreak-a30b host checks PASSED` (exit 0).
  - Clang 23.1.8 `-O1 -g -fsanitize=address,undefined` with `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` (with temporary unreachable link stubs for 6 unused RDMA/CP symbols): `ALL spellbreak-a30b host checks PASSED`, `ASan+UBSan+LSan PASSED` (exit 0).
- **Syntax checks (`-fsyntax-only` across `src/engine.cpp`, `src/forward.cpp`, `src/spec.cpp`, `tests/test_runtime.cpp`):**
  - GCC 16.2.1: `HM_TIER1_EAGER_FUSIONS=0` 4/4 OK, `HM_TIER1_EAGER_FUSIONS=1` 4/4 OK.
  - Clang 23.1.8: `HM_TIER1_EAGER_FUSIONS=0` 4/4 OK, `HM_TIER1_EAGER_FUSIONS=1` 4/4 OK.
- **Patch integrity:**
  - `spellbreak_a30b_delta_vs_a30.patch`: forward and reverse `git apply --verbose --check -C3 --whitespace=error` passed; reverse tree matches `a30` (`diff -rq` clean).
  - `spellbreak_a30b_overlay_vs_fb57e40b.patch`: forward and reverse `git apply --verbose --check -C3 --whitespace=error` passed; reverse tree matches `fb57e40b` (`diff -rq` clean).
  - `(fb57e40b + a30 + delta)` and `(fb57e40b + overlay)` both produce tree `8a0d04b68ff10f09b75f26913a56fc7746cff2f9` (`diff -rq` empty, byte-identical).
- **Scans:**
  - `perf_redflag_scan.py` on `spellbreak_a30b_delta_vs_a30.patch`: 1 hit, **False positive** (comment text mentioning `-ffp-contract=off`, which is already the pinned CMake flag). No syncs, copies, allocations, locks, or hot-path slowdowns added.
  - Privacy/PII scan on delta, overlay, and test: clean (zero local paths, private IPs, hostnames, emails, or em-dashes).

## Not Verified (Requires Cross-Build & Cluster Qualification)

- No `hipcc` compile, GPU execution, or cluster deployment was run (forbidden in this host-only task).
- Independent non-author review is required before any cross-build or deploy.
- Full `Case 2a/2b/3a/3b/3c` 3-node hardware re-qualification (confirming `short_solo_edit` recovers to `81.0+ tok/s`, 409,647 cold prefill matches `spellbreak-base` bit-for-bit, `Case 3b` completes cleanly with `cached=409,600`, and `Case 3c` succeeds) remains pending.
