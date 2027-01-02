# Stage 4 Pre-Deploy Security & Correctness Review — Candidate C v4 (`LH-DEC17`) C++/HIP Delta

**Reviewer:** Reviewer B (independent / independent review)
**Scope:** `kernels/runtime/src/**` delta v4 vs v3 (opt-in `HALOMESH_MULTIRUN_FFN_GRAPHS` + opt-in `HALOMESH_DIST_INDEX`), paired with separately-reviewed `cand-c-v3b` Rust control plane
**Verdict: `APPROVE`** (no blockers; 5 low-severity notes in §7, all non-gating for deployment)

---

## 1. Pinned Artifact Verification (Start & End SHA-256 + Perms)

All 7 pinned artifacts were hashed at review start and re-hashed at review end; **start == end for every artifact**.

| Artifact | Expected SHA-256 | Start | End | Perms |
|---|---|---|---|---|
| Base commit `db0143abed1c91c5c69f984f0cd69f7df934949d` | exists in repo (`git cat-file -t` = `commit`) | OK | OK | — |
| `cand_c_v3_overlay_vs_b8.patch` | `150897e0f8c8f53ea03a64b00eeb107d4e9462ba912ca1bdfff5eebc3c8c2e37` | MATCH | MATCH | 0644 |
| `cand_c_v4_delta_vs_cand_c_v3.patch` | `8ffd20dcac8b8d3ba8d58e01c4373ae187ffeff94cad499e882f5ce44da3b6db` | MATCH | MATCH | 0644 |
| `cand_c_v4_overlay_vs_b8.patch` | `8e6e138a0f43e2d3fecba99ab512b186ea4ca05b5d2707fd827815ac3a40ca7a` | MATCH | MATCH | 0644 |
| `runtime/libhalomesh_runtime.so` | `4067ae5de3685a10c9a5dd6677369752686cf5cc407ea05e7fa6ee91d2257c97` | MATCH | MATCH | **0555** |
| `kernel/libhalomesh_kernels.a` | `b790fb03a50c93e6e3c3036191b4953bd9a73d3d8b73e4f7dd7e9c0c18ff8924` | MATCH | MATCH | **0555** |
| `kernel/libhalomesh_kernels.so` | `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` | MATCH | MATCH | **0555** |
| `kernel/halomesh_kernel_bench` | `380827f6726389e8e645b7be055a9091297df3777fef449958f8e9e86269f4ac` | MATCH | MATCH | **0555** |

Sizes: runtime `.so` 14,291,328 B; kernels `.a` 11,562,720 B; kernels `.so` 11,276,424 B; bench 11,933,640 B. All ELF64 x86-64 (`bench` = EXEC, `.so` = DYN, `.a` = ar archive). `artifacts.sha256` and `overlay.sha256` in the cross dir also re-verified clean.

---

## 2. Patch Scope, Composition, and Zero-Fuzz Apply

### 2.1 Delta scope (only `kernels/runtime/**`)

`cand_c_v4_delta_vs_cand_c_v3.patch` = 1,726 lines, 8 files, **all under `kernels/runtime/`**:

```text
kernels/runtime/src/collectives.cpp        +86  -0
kernels/runtime/src/dist_index.hpp         +282 -0   (new file 100644)
kernels/runtime/src/engine.cpp             +67  -3
kernels/runtime/src/forward.cpp            +410 -35
kernels/runtime/src/multirun_ffn_graph.hpp +496 -0   (new file 100644)
kernels/runtime/src/prefix.cpp             +2   -0
kernels/runtime/src/runtime_internal.hpp   +21  -0
kernels/runtime/tests/test_runtime.cpp     +9   -2
```

No renames, no mode changes beyond the two new `100644` files, no whitespace-only trailing hits, no CRLF. New header hashes on the assembled tree match the pinned LH reports:
- `multirun_ffn_graph.hpp` = `70ee4868691d2f0a7b40177706dc759c26f560dbd026d4f827e55980906ef089`
- `dist_index.hpp` = `d3345252a1201c8a113b40731840569ea725bd9ab2b8c661f6b1b784a7ae1e8f`

### 2.2 Byte-for-byte composition (`b8 + v3 + delta == b8 + overlay`)

Built four isolated trees under `/tmp/halomesh` from `git archive db0143a`:

1. `b8 + v3` (`patch -p1 --fuzz=0 --batch`) → OK
2. `(b8 + v3) + delta` (`patch -p1 --fuzz=0 --batch`) → OK
3. `b8 + overlay` (`patch -p1 --fuzz=0 --batch`) → OK
4. `diff -rq --no-dereference (b8+v3+delta) (b8+overlay)` → **rc 0, byte-identical**

Reverse zero-fuzz applies:
- delta `-R` on `(b8+v3+delta)` → `diff` vs `b8+v3` rc 0
- overlay `-R` on `(b8+overlay)` → `diff` vs `b8` rc 0

### 2.3 `sources.sha256` vs `$CROSS/src`

- `sha256sum -c sources.sha256 --quiet` from cross root: **OK, 436/436 match**.
- Exact file-set equality: `find src -type f` count = **436** = `sources.sha256` entry count; `comm -3` of hashed paths vs actual files → **empty**.
- Full subtree diff of the 7 hashed dirs (`armor audio control-plane kernels ocr ops verification`) between `b8+v3+delta` and `$CROSS/src` → **no differences**. (Root docs + `tools/` exist only in the full stage tree, not in the build-input `src/` snapshot.)

---

## 3. Cross-Build Artifact & Test Evidence (`gfx1151`, T1=1)

Build logs confirm both runtime and kernel targets were compiled with `-DHM_TIER1_EAGER_FUSIONS=1` and `--offload-arch=gfx1151` from `$CROSS/src`:
- `runtime-build.log`: `/usr/bin/c++ ... -DHM_TIER1_EAGER_FUSIONS=1 -D__HIP_PLATFORM_AMD__ ... -ffile-prefix-map=/home/user=/build -fmacro-prefix-map=/home/user=/build -O3 -DNDEBUG -std=c++20 ...`
- `kernel-build.log`: `hipcc --offload-arch=gfx1151 ... -DHM_TARGET_ARCH="gfx1151" -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=1 ...`

CTest results already in cross dir (inspected, not re-run; GPU binaries not executed):
- **runtime: 10/10 passed** (`runtime-tests.log`), incl. `9/10 runtime_tests ... Passed 1.40s` with `runtime_tests: all checks passed` (covers expanded `test_switches` in `test_runtime.cpp`, called at main line 8644).
- **kernel: 15/15 passed** (`kernel-tests.log`), incl. `index_513` `SUMMARY combos=30 shortlist_combos=23 baseline_combos=7 rows=770 mode_checks=2310 nonfinite_cases=60 invalid_cases=30`.
- **transport: 3/3 passed** (`transport-tests.log`), incl. three-rank collectives on 1/2/4 lanes + out-of-order chunks.

Artifact symbols confirm new code is linked in `libhalomesh_runtime.so`: `hmrt::allgather_index_chunk`, `hmrt::index_queries_dist`, `MrFfnTable<DecodeGraph>`, and env/error strings `HALOMESH_DIST_INDEX`, `HALOMESH_MULTIRUN_FFN_GRAPHS`, `halomesh_runtime: dist_index failed ...`. `index_513_shortlist_kernel` appears in all three ISA logs.

---

## 4. ISA Audit & Binary Hygiene (CPU 6 pinned)

### 4.1 `audit_isa.py -v gfx1151` (re-run, pinned `nice -n 19 ionice -c 3 taskset -c 6`)

| Binary | Exit | Result |
|---|---:|---|
| `runtime/libhalomesh_runtime.so` | 0 | `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 1065, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}` |
| `kernel/libhalomesh_kernels.so` | 0 | `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 829, 'images': 6, 'wmma': 2020, 'bpermute': 4530, 'bfi': 1997}` |
| `kernel/halomesh_kernel_bench` | 0 | `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 840, 'images': 7, 'wmma': 2052, 'bpermute': 4564, 'bfi': 1997}` |

All match `runtime-isa.log` / `kernel-isa.log` tails. Independently scanned every extracted gfx1151 bundle with `llvm-objdump -d --mcpu=gfx1151` for any `f64` mnemonic/symbol → **0 matches** in all 3 binaries (7/6/7 bundles). `llvm-readelf` metadata: wavefront_size 32, `uses_dynamic_stack=false`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0` (enforced by script).

### 4.2 `ldd`, RPATH, strings/PII

- `ldd`: runtime links expected `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++/m/gcc_s/libc`, transitive HSA/drm/numa/zstd from `/lib64`; kernels `.so`/bench same minus verbs/crypto. **No RPATH/RUNPATH entries** in any of the 3 binaries (`readelf -d`).
- `strings` scan for `/home/`, `/Users/`, `user`, emails, `.local`: **0 hits** in runtime `.so`, kernels `.so`, bench, kernels `.a`. Compile used `-ffile-prefix-map=/home/user=/build`.
- Added-line PII/secret/private-IP scan across delta + overlay: **0 hits** (`BEGIN PRIVATE KEY`, ssh keys, emails, `10.x`/`192.168.x`/`172.16-31.x`, `/home/`).

---

## 5. Security / Correctness Audit by Area

### 5.1 `dist_index.hpp` wire cap / `kGatherBytes` overflow & chunk plan

- `static_assert(kDefaultWireCapBytes == kGatherBytes)`, `<= kRdmaMaxPayload`, plus pinned `per_rank_cap(false)==1703`, `per_rank_cap(true)==341`, and both `3*cap*stride <= kDefaultWireCapBytes` (kGatherBytes = `4096*1280*2` = 10,485,760 B; half stride 2052 B, layer20 stride 10244 B).
- `build_chunk_plan`: checks `cnt` multiply overflow (`len/sb != cnt`), `len > cap`, `cursor > cap - len` before adding; empty trailing slice always sends a 4-byte status word (errors propagate). `chunk_count` bounded to `kMaxBatchRows=8192`; `boundary()` exact partition.
- `allgather_index_chunk` (`collectives.cpp`): requires `wire_buf` + connected RDMA, `rank < 3`; rejects `bytes[r]==0`, non-4-byte-aligned offsets/lengths, `off > kGatherBytes`, `bytes > kGatherBytes-off`, `bytes > kGatherBytes-total` (**no uint64 underflow/overflow**: each subtraction guarded, `total <= kGatherBytes` invariant), and pairwise interval overlap using `off < end` guarded sums. Transport `hm_rdma_allgather_bytes` independently re-checks payload/stride/overlap/end overflow.
- `RawGather` arrays are `HM_RDMA_WORLD_SIZE=3` == `dist_idx::kWorldSize=3`. **Note N1** (§7) — no static_assert tying the two constants, though both are fixed at 3 today.

### 5.2 Peer frame validation (`validate_chunk_frames`, `validate_id_list`, `pack_frame`)

- Status: per-row `uint32` (or one word for empty slice) OR-ed; unknown bits (`status & ~kStatusMask`) escalate to `status | kStatusProtocol`; any nonzero status returns early (no peer copy) → fail closed.
- Bounds: checks `len_bytes == expected` (row_count*stride or 4), 4-byte offset alignment, `off <= wire_cap && len <= wire_cap - off`, `row_hi-row_lo == cnt`, `len <= kMaxContext`; row pointer `base + i*sb` within `len_bytes` by construction; `lengths[row_lo+i]` within `count` in caller.
- Monotonic ascending: `validate_id_list` requires `ids[i] < valid_count` and strict `ids[i-1] < ids[i]` for `i < valid_count`; padding requires `ids[i] == kPad (UINT32_MAX)` for all trailing slots. Tokens: `valid_count = len` (≤ kMaxContext, checked `len ≤ n` and `≤ kMaxContext/cr` before packing); kernel emissions are index-ascending (verified `shortlist_scatter` wave-prefix/DST ordering and `scatter_tiles`), padding `-1 == UINT32_MAX`.
- Layer-20 pin: `n_blocks=(len+7)/8`; blocks validated with `valid_count=n_blocks`, cap 2048. When `len>0`, last picked block must equal `(len-1)/8`; `block_key()` returns `UINT32_MAX` for the pin block (`selection.hpp`), kernel emits sorted-ascending so pin is last. For `len=0`, `n_blocks=0` requires all 2048 kPad; kernel leaves blocks all kPad and tokens all pad.
- `pack_frame`: rejects null outputs, `row_count > SIZE_MAX/sw`, capacity too small, null token/block when status==0; status rows fill status + kPad; CPU frame bytes match `expected` exactly.
- `map_device_error`: 0→0, `HM_NONFINITE(3)`→nonfinite, `HM_INVALID_ARGUMENT(1)`→bad page, any other nonzero→protocol + fatal. Status path copies nothing; `index_queries_dist` logs and returns `HM_ENGINE_E_HIP`, escalates `fabric_fatal` on protocol bit or fatal GPU error. Only `badpage/nonfinite` return step error without fabric fatal (consistent with non-dist error handling; stream sync/error surfaces to control plane).
- `index_queries_dist` page preflight: `pages_valid_for_row` checks `cr∈{1,2}`, `len ≤ kMaxContext/cr`, computes `need = ((len-1)*cr)/128+1` (no overflow: ≤ 8192), `need ≤ table_stride`, and every `pages[p] < page_count`; passes `pages.size()` (fixed 8192 `kPageTableStride`). Since `len ≤ n`, `need ≤ index_stride(n,cr) ≤ 8192`, so all pages `locate()` can touch are validated. `pages[p]==UINT32_MAX` fails (`>= page_count`). Every rank validates all touched slots/rows including peers' rows, using per-slot max length.

### 5.3 RDMA / pipe worker path (`post_host_gather`, `allgather_index_chunk`)

- Non-pipe: `gather_bytes(root,g)` → `retire_next_slot` + `hm_rdma_allgather_bytes(..., local_src=g.buffer+off[rank], full_dst=g.buffer)`; any error sets `fabric_fatal` and returns error (matches existing gather_columns style).
- Pipe (`DualPipe`): `post_host_gather` mirrors `post_transfer`: `turns.submit(lane.owner!=nullptr)`, `drain_pipe`, fatal/idle/joinable/`fabric_slots`/read-ring size/ ticket-wrap checks, waits `old.consumed` before reusing ring slot, publishes `produced=ticket` release before setting `Worker::Async`; worker `run_pipe` checks produced/ticket, runs gather, sets `done=ticket` or `HM_RDMA_SIGNAL_ERROR`; caller waits `done` with fatal+stop abort and `valid_signal`. Every failure sets `fabric_fatal`, returns `E_RDMA/E_HIP`. Tested `wait_ready` ≥ semantics: stale/mismatched ticket rejected by exact `valid_signal`.
- Host/GPU ordering: `index_queries_dist` syncs stream after local scoring/device_error read **before** first `pack_frame`, syncs after owned-row D2H before CPU pack, syncs between chunks before reusing `gather_buf`/`dist_idx_buf`; last chunk H2D completes before next layer's pre-sync or step-end. `gather_buf` halves are lane-disjoint (`lane_b.gather_buf = root.gather_buf + kGatherBytes`). `dist_idx_buf` sizes verified: 2 × 872,960 words (~6.98 MB) per lane; peer token/block offsets fit exactly (`341*512 + 341*2048 = 872,960`; half rows 1703*512 < slot).
- DualPipe submit balance: for index layers `layer ≤ 20`, `YocoPlan::spans` returns one span per lane batch; `split_prefill` guarantees equal large halves (rows ≥ 2*kWindow / pingpong_min), so both lanes do 1 `post_host_gather` on eligible index layers → turns balanced. No capture-time collective: dist disabled when `graph` (`reserved!=nullptr`) or `cp_capture()`.

### 5.4 `scrub_host_staging` & `prefix.cpp` revoke fence

- `scrub_host_staging(e, true)` scrubs `e.dist_idx_buf` and `e.lane_b->dist_idx_buf` (`scrub_host_vec` resizes to capacity, `explicit_bzero`, restores size) alongside existing staging. `scrub_vision` already zeroes both `gather_buf` halves (condition `e.gather_buf` always true when allocated, syncs stream, fails closed on fence error).
- `prefix.cpp` strict-purge fence condition adds `e.dist_idx_buf.capacity()`, `lane_b->dist_idx_buf.capacity()`, and `mr_ffn_graphs && executable_count()`. `executable_count` counts only Ready execs; invariant holds between steps: `Capturing` either publishes (`+1`) or aborts/replay-fails (`reset_checked`, state Empty), so no hidden live exec with count 0 at purge time. `workspace_free` destroys graphs after stream sync/quiesce and before lane_b/stream teardown, with `scrub_host_staging(e,true)` called before `lane_b.reset()` (lane_b buffer scrubbed too).
- Scrub only occurs under `dma_safe = stream_synced && lane_b_synced`; on failed fence `scrub_host_staging(e,false)` returns early leaving vectors intact but `purge_rank` returns error/`fabric_fatal`, and process teardown frees; matches existing staging policy.

### 5.5 `purge_rank` graph destroy / epoch safety (`MrFfnTable`)

- On entry: `disable_admission()` immediately (before any fallible work); on failure admission stays disabled → later steps hit `Disabled`/`MissDenied` and run eager `launch()`, never stale exec replay.
- Fence: `can_retire = can_touch_gpu && snapshot_drained && lane_b_synced`; `synced = main_stream_synced` (set by prefix step-7 sync when execs present); if `!synced && has_execs` does `hipStreamSynchronize(e.stream)` once; on failure merges `HM_ENGINE_E_HIP` and skips destroy. When `has_execs==0` epoch bump/destroy_all is safe without stream sync (nothing GPU-resident to destroy).
- `invalidate_after_fence(next, destroy_fn)`: `destroy_all` resets all cells and calls `reset_checked` (`hipGraphExecDestroy`, nulls exec/tx), clears `exec_count_`; validates `next.generation > epoch`, `next.fabric_slots == epoch_.fabric_slots`, slots in 1..64; on any failure `enabled_=false` and returns false (epoch unchanged); on success sets epoch/enabled. `purge_rank` advances `e.mr_ffn_epoch` only on ok; if local error present disables admission again; `e.mr_ffn_epoch == UINT64_MAX` guarded both at connect and purge. `workspace_free` calls `destroy_all` then resets unique_ptr (table has no owning destructor — see N4).
- Key/table epoch coupling: `cell_for()` compares `key.epoch_.generation == epoch_.generation`, `fabric_slots`, `slot < fabric_slots`, `layer < 40`, `tx != 0`; cells index `slot*40+layer`; post-purge all cells Empty and new keys carry new generation. `Warm` cells hold key with no exec; cold-warm fence at end of step (`drain_reduction` + `hipStreamSynchronize` + `check_device_error`) ensures eager launch success before `warm_after_fence` promotes to Warm; capture/replay failures call `abort_capture`/`record_replay_failure` (decrement count if Ready, reset cell, disable admission on destroy failure); replay `Hit` verifies `exec && tx==slot.tx`.

### 5.6 `fabric_readiness_signature` 4-state distinctness

- Extracted verbatim `fabric_readiness_signature()` from assembled `engine.cpp` into `sig_under_test.inc` and ran `test_cand_c_v4_combined` on CPU 6:
  - `off=0x1b483a38`, `dist=0x9fbc25a1`, `mrffn=0xf55f78c3`, `both=0xc5a4e716` (hip=1 cp=0) — exact match to report.
  - Test verifies 4-state distinctness for all 4 `(hip_graphs, cp_graph)` combos (16/16). My extra matrix print over all 16 `(hip,cp,dist,mr)` states: **16/16 distinct** (`distinct: 16 / 16`).
  - Independent mutation check: removing `uint32_t(e.dist_index)` term makes test fail at `seen.insert(s).second` (`FAIL ... seen.insert(s).second`, rc 1) → test actually catches a dropped field.
  - Note N3: inserting two extra 0 words changes the hash even at `(0,0)` vs cand-c-v3, so v3/v4 binaries are wire-incompatible at preflight regardless of flags (safe fail-fast; deploy all ranks v4 atomically).

### 5.7 MrFfn admission / capture safety (`multirun_ffn_graph.hpp`, `forward.cpp`)

- Admission denies: disabled/cp/pipe/yoco/dual/ordered/invalid plan/image/any non-zero row kind/spec replay/not replicated/tier1-compiled mismatch/grouped_min≠65/runs∉{2,4,8} or slots≠runs/non-contiguous rows or base/offset/live/original mismatch/rows outside 2..64/grouped path (rows≥65)/context overflow/per-run row counts/duplicate slot or seq_id/active prefix capture/prefix attach/seq not active or seq_id/slot mismatch/processed≠p0/deferred/reserved prefix kind; all 40 layers must satisfy `hc_ffn_rows==24`, replicated HC+gate, gate not FP8, 384 experts, topk 6, experts_dev + gate_bias present.
- Key covers epoch gen+fabric_slots, layer, fabric slot, tx ptr, normalized, buffer_b (h_bf16 vs h_bf16_b), tier1, u2, mapped, verify, padded 8-run counts. `target_stage` independently requires `ffn && !cp_capture && base==0 && batch.start==0 && n==batch.count==rows && source.original==n && source.offset==0`. Since kind=1 slots are denied (`r.kind != 0 → ImageRows`), decode fallback source is always `{n,0}`; index stages (`!ffn`) are `NotFfnStage` (tested).
- Capture path: `reduction.begin(n*kHidden, fp32=true)` (overlap default false) acquires slot *outside* capture; `g.begin` → `g.end(e.stream, launch(&reduction))` records only sprintf-less GPU ops (grouped path with `hipMemsetAsync` denied; rows≥2 path uses same dedup/route kernels as existing decode graphs); `g.replay`; `reduction.finish` outside capture. Warm transitions only after full-step sync+device_error check. Error paths all destroy/reset or keep admission disabled. Shape conflict never destroys during unfenced step (`MissConflict` → eager).
- `stage_mr_ffn` checks `cur` is h_bf16/h_bf16_b and slot valid; `MrFfnStepState` on stack per target_layers; `pending_warm` capacity 40 exactly ≥ layer count.

### 5.8 Default-OFF zero-overhead audit

- `e.mr_ffn_graphs` stays null; `e.dist_idx_buf` unallocated; `target_layers` skips admission (`if(e.mr_ffn_graphs)` false); `target_stage` computes `stage_mr_ffn=false` (short-circuits `stage_shape<0`); `index_queries` calls `eligible(false,...)` false then `index_queries_chunk` (behavior byte-identical to v3, verified diff); no extra allocations, syncs, RDMA ops, host staging absent from fence due capacity 0/null graph; `scrub_host_staging`/`workspace_free`/purge blocks are null/cap-0 no-ops.
- Honest nuance (N2): not literally 0 cycles — `target_layers` stack-zero-inits `MrFfnStepState` (`pending_warm[40]` of 72-B `MrFfnKey` ≈ 3.2 KB) each call, and `do_attention_layer` computes `any_prefill` (O(runs), ≤8) / `is_prefill` + `cp_capture()` arg even when `dist_index=false`. No alloc/sync/extra memory traffic; negligible vs step work.

### 5.9 `test_runtime.cpp` switch coverage

- `test_switches` adds both env names to invalid-string loop (`""`, `"2"`, `"-1"`, `"true"`, `"0x1"`, `"1 "`), `"1"`, `"0"`, and default-off expectation (`default_on` now excludes `CP_GRAPH`, `MULTIRUN_FFN_GRAPHS`, `DIST_INDEX`). Matches `runtime_options` ordering/validation; cross `runtime_tests` passed.

---

## 6. `test_cand_c_v4_combined.cpp` on CPU 6 (`nice -n 19 ionice -c 3 taskset -c 6`)

Compiled against assembled `b8+v3+delta` headers (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=1 -I.../src -I.../runtime/include -I.../hip -I.../include -I.../transport/include`), with `sig_under_test.inc` extracted verbatim from assembled `engine.cpp`:

- **GCC 16.2.1**: compile rc 0, run rc 0:
  - `SIGS hip=1 cp=0: off=0x1b483a38 dist=0x9fbc25a1 mrffn=0xf55f78c3 both=0xc5a4e716`
  - `PASS cand_c_v4_combined: 4x4 distinct sigs, chunk_step+shortlist+dist_index parity, coexistence OK`
- **Clang 23.1.8**: compile rc 0, run rc 0, identical output.
- **Clang 23.1.8 ASan+UBSan** (`-O1 -g -fsanitize=address,undefined`): compile rc 0, run rc 0, identical output, no sanitizer reports.
- **16-state sig matrix**: 16/16 distinct (values listed in evidence; hip=1 cp=0 matches above).
- **Mutation**: drop `dist_index` term → test fails `FAIL ... seen.insert(s).second`.

(Test file SHA not pinned in brief; it is the lab copy `/workspace/HaloMesh-DSpine-study-20261228/lab/cand-c-v4/test_cand_c_v4_combined.cpp`, 425 lines.)

---

## 7. Findings / Notes (all non-blocking)

| # | Severity | Area | Finding | Suggested follow-up |
|---|---|---|---|---|
| N1 | Low | `collectives.cpp` / `dist_index.hpp` | Compile-time constants now assume `kWorldSize (3) == HM_RDMA_WORLD_SIZE (3)`; `allgather_index_chunk` validates/loops over `HM_RDMA_WORLD_SIZE` while `ChunkPlan` arrays are `kWorldSize`. Safe today (transport hard-fixes 3). | Add `static_assert(dist_idx::kWorldSize == HM_RDMA_WORLD_SIZE);` next to existing asserts. |
| N2 | Low (perf claim honesty) | `forward.cpp` | "Zero hot-path overhead" default-OFF: ~40×72 B `MrFfnStepState` stack zero-init per `target_layers` (~2.9 KB + arrays) and per-attention `any_prefill`/`is_prefill`/`cp_capture()` argument eval even when off; no alloc/sync/RDMA/scrub. | If desired, move `MrFfnStepState` behind `e.mr_ffn_graphs` or compute `is_prefill` only when `e.dist_index`; measure A/B before/after. |
| N3 | Low (deploy note) | `engine.cpp` sig | Adding two hashed 0 words changes FNV signature vs cand-c-v3 even at `(0,0)`; mixed v3/v4 cluster fails preflight. | Intended fail-fast; document "deploy all 3 ranks with same v4 binary/flags". |
| N4 | Low (maintainability) | `MrFfnTable` | Table owns `DecodeGraph` execs but has no owning destructor; correctness relies on `workspace_free`/`invalidate_after_fence` calling `destroy_all`. Today connect overwrite only happens before any exec exists and `fabric_ready` blocks reconnect. | Add debug assertion or destructive dtor / non-trivial ownership wrapper. |
| N5 | Low (observability/UX) | `collectives.cpp`, `engine.cpp` | `post_host_gather` misses the `old.consumed` wait-failure stderr line present in `post_transfer`; `HALOMESH_MULTIRUN_FFN_GRAPHS=1` with `HALOMESH_HIP_GRAPHS=0` silently no-ops (table never created) instead of failing options parse. | Optional log line; optional `if (mr_ffn && !graphs) return false;` in `runtime_options` (and matching test). |

None of these affect memory safety, peer-frame rejection, scrub/revoke fencing, epoch invalidation, or default behavior. No blockers found.

---

## 8. Residual Gates / Deployment Conditions

1. **Pairing:** deploy `cand-c-v4-cross` C++/HIP libs **only** with the separately-reviewed `cand-c-v3b` Rust control-plane binary (C++ delta does not depend on Rust beyond existing ABI; runtime `.so` ABI `HM_RUNTIME_ABI_VERSION` unchanged, export map unchanged in delta).
2. **All ranks consistent:** same v4 artifacts + same feature env flags (signature already enforces; v4 vs v3 also rejected by sig).
3. **Hardware stages still pending (as lab report notes):** real `hipStreamBeginCapture/Instantiate/Launch` for all admitted MrFfn shapes + TxMismatch/capture-fail/purge-epoch cycling/teardown leak check; live 3-node RDMA allgather for dist (incl. DualPipe + bad_page/nonfinite mid-step abort); 4D silicon A/B parity + perf gate; `revocation_purge_contract` Rust test (needs tokenizer path). Cross-build host verdict is clean.
4. **Cleanliness:** review wrote only `/tmp/halomesh/review-candc4-*` scratch (deleted before exit) and this report; project repos untouched (`git status` clean in `HaloMesh-dspine2`; cross/study dirs only read).

---

## 9. Review Commands (evidence quick-index)

All local checks pinned to CPU 6 via `nice -n 19 ionice -c 3 taskset -c 6`:
- SHA/perms: `sha256sum`, `stat -c '%a %s %n'` start/end (all match).
- Patch: `patch -p1 --fuzz=0 --batch` fwd/rev + `diff -rq --no-dereference`.
- Sources: `cd research128/cand-c-v4-cross && sha256sum -c sources.sha256 --quiet`; `find src -type f | wc -l` = 436 = hashes; `comm -3` empty.
- ISA: `PATH=/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH python3 .../audit_isa.py -v gfx1151 <bin>` ×3 rc 0; separate bundle `llvm-objdump -d --mcpu=gfx1151` f64 grep = 0.
- Binary hygiene: `strings -a | grep -E '/home/|/Users/|user|@...'` = 0 all 4; `readelf -d` no RPATH/RUNPATH; `ldd` expected libs only.
- Combined test: `g++` O2, `clang++` O2, `clang++` ASan/UBSan all pass; sig matrix 16/16; mutation caught.

**Final verdict: `APPROVE`** for deploying `cand-c-v4-cross` C++/HIP (runtime + kernels + bench) paired with `cand-c-v3b` Rust control plane, subject to the remaining on-hardware gates in §8.
