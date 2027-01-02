# D82 independent preliminary review: c05-dead-block-exchange

Preliminary only. No approval. Read-only reviewer; candidate inputs were not modified.
All writes are under `work/d82/` in the assigned worktree.

## Inputs and checksums

Read-only inputs relative to the cycle directory (`$CYCLE`):

| Input | sha256 |
|---|---|
| `c05/c05-dead-block-exchange.patch` | `68fce15802184d02662c271b5d93ab246c18acc532cd70df229cba850b55cddd` |
| `c05/c05_wire.cpp` | `44d16e5cabbca7552ce06bdb6cdf55eb76d38ee06caa44f05eaa239a434fc907` |
| `../reference-v8/kernels/runtime/src/dist_index.hpp` | `3096e654fba7dd8eb1a1b8935c353a6ef9a3c0dd310170e239d891cc2078b3e8` |
| `../reference-v8/kernels/runtime/src/runtime_internal.hpp` | `aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c` |
| `../reference-v8/kernels/runtime/src/schedule.cpp` | `d79114df96ad668d8490edee3700014c4be031dd3e6ac7fd9d13b86b2388364a` |
| `../reference-v8/kernels/runtime/src/forward.cpp` | `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718` |


Artifacts under `work/d82/`:

- `PLAN.md` (`cc91c15228daa0bb1db605c9192fbce157fac2001a2d2b939418d84a3ff91fc2`)
- `review_c05.cpp` (`2792714a4c106bdd8ec8840cb7ceb1ee0dca8406fce0e17475c0a9e758a33491`)
- `decl_call.cpp` (`97443c9dd1761d9bb201ab7bb88ba795c6efb15b8ab85517cf1b24650a5a87de`)
- `decl_def.cpp` (`23b68967c4cf2d76c0cb70a06f4bd40118211cb67615b9fa08268bcd719bc8b8`)
- `evidence/review_out.txt` (`261e6f0c53cace1154258ebb47180ca05c7903a8dbcfeeef73d17d1487c48f54`)
- `scratch/cand/`: private copy of the needed host headers/sources with the candidate patch applied (`patch -p1` clean, exit 0)

Patch applies cleanly to `../reference-v8/kernels` with zero fuzz and also offset-accepts on reference-wave8, but hunk line numbers match reference-v8.

## What the patch does

At layer 20 (`kCandidateLayer`), when TP3 distributed index is active and a step has a single solo prefill slot with a YocoPlan, the patch changes `index_queries_dist` to omit candidate-block payloads when `YocoPlan::late_dead(base+row,count)` says the whole call range is outside every compact index layer's non-kv span.

Changes:
- `dist_index.hpp`: adds `kBlockStageRows = kPeerSlotWords / kTopBlocks = 426`, three `static_assert`s, and factors block-list validation into `validate_block_list`.
- `runtime_internal.hpp` / `schedule.cpp`: adds `kCompactIndexLayer = 24` and `YocoPlan::late_dead`.
- `forward.cpp`: adds a `const YocoPlan *yoco` argument to `index_queries_dist`, `index_queries`, `do_attention_layer`; computes `wire_blocks = candidates && !(yoco && !batch && yoco->late_dead(base + row, count))`; uses `wire_blocks` for chunk plan, `pack_frame`, `validate_chunk_frames`, peer block pointers, and peer H2D; when `candidates && !wire_blocks`, validates owned block lists locally in 426-row host slices staged in the second peer slot and folds protocol failure into the frame status word.

## Blocking finding

### B1. `do_attention_layer` signature change is not propagated to its header declaration; `test_runtime` fails to link

Evidence:
- Patched definition in `work/d82/scratch/cand/runtime/src/forward.cpp:1021-1027` has 13 parameters ending `..., bool long_attn, const YocoPlan *yoco)` and no default argument.
- Declaration in `runtime_internal.hpp:1957-1963` still has 12 parameters ending `..., bool long_attn = false);` (unchanged by the patch).
- Existing callers in `../reference-v8/kernels/runtime/tests/test_runtime.cpp:5016` and `:5039` call `do_attention_layer` with 9 arguments, resolving through the defaults to the 12-parameter declaration.
- `../reference-v8/kernels/runtime/CMakeLists.txt:106` builds `test_runtime` unconditionally with `${SOURCES}`, which includes `forward.cpp`.

The patched definition is a new 13-parameter overload; the declared 12-parameter function has no definition. I proved the ABI mismatch on CPU by compiling two host objects against the patched header:

```
nm -uC decl_call.o:  U hmrt::do_attention_layer(hmrt::Engine&, hmrt::ModelWeights::LayerW&, int, unsigned int, unsigned short const*, std::span<hmrt::Run const, ...>, unsigned int, unsigned short const**, hmrt::OutputReduction*, hmrt::ProjectionSlice, bool, bool)
nm -C decl_def.o:    T hmrt::do_attention_layer(hmrt::Engine&, hmrt::ModelWeights::LayerW&, int, unsigned int, unsigned short const*, std::span<hmrt::Run const, ...>, unsigned int, unsigned short const**, hmrt::OutputReduction*, hmrt::ProjectionSlice, bool, bool, hmrt::YocoPlan const*)
```

Linking `decl_call.o` with `decl_def.o` fails with `undefined reference to hmrt::do_attention_layer(... bool, bool)`. That is exactly what `test_runtime` does. `halomesh_runtime` itself can build because the 13-parameter overload is legal, but the runtime test target cannot link.

Suggested fix: update the `runtime_internal.hpp:1957` declaration to add `const YocoPlan *yoco = nullptr` (matching the definition's parameter list) and rebuild/link `test_runtime`. Candidate's `c05_wire.cpp` only compiles `runtime_internal.hpp`, `dist_index.hpp`, and `schedule.cpp` and emulates `forward.cpp`; it cannot detect this link break.

## Logic and exactness review: no counterexample found

Independent host harness `work/d82/review_c05.cpp` compiles the real patched `dist_index.hpp`, `runtime_internal.hpp` inline planners (`prompt_partition`, `PrefillSchedule`, `prompt_tile_end`, `prompt_block`), and patched `schedule.cpp` (`YocoPlan`), and runs on CPU 6 via taskset. Final result: `ALL PASS checks=983803 failures=0` (`evidence/review_out.txt`).

Checks run after the last edit:

| Test | Result |
|---|---|
| T1 `validate_block_list` vs pre-patch inline oracle over len 0..1,048,577, `UINT32_MAX-7`, 6,000 random corruptions per len | 186,176 checks pass |
| T2 chunk plans for both caps over 22 fixed counts (1..8192) plus 200 random counts: ownership partition, coverage, caps, frame lengths, offsets, wire cap, token/block staging bounds | cumulative 190,663 checks pass |
| T3 `late_dead` vs oracle built from real clipped `spans()` (layers 24/28/32/36) and global spans, randomized plans (p0, rows, total prompt, prefix, cuts, emit rows, inactive cases, endpoint boundaries) | 193 active plans, 110,606 checks pass |
| T4 three-rank call emulation of base vs patched `index_queries_dist`: constructed dead/live windows, multi-chunk (count 1024), dead multi-slice (count 1300), dead multi-chunk with empty trailing peer frames (count 5110: rounds 5->2, wire 52,346,840->10,485,728 bytes, syncs 30->19, block rows checked 76,650->5,110), non-null batch guard, non-candidate layers, consumed-block and token exactness, scratch bounds | 938,279 cumulative checks pass |
| T5 failure/status parity: malformed block lists (pad hole, out of range, duplicate, wrong pin, random), malformed tokens, bad pages, nonfinite device error, unknown fatal device error, across dead/live plans | 2,505 additional checks pass |
| T6 reachability/work model using real planner logic on 409,600 and 409,647 token cold prefill, chunks 2048/4096/8192 and non-aligned 3000/5000/6000/8191, pingpong on/off, emitting final only vs every chunk | 43,015 additional checks, pass, monotonic invariants verified |
| T7 mutation/counterexample power | 4 checks, pass |

Key verified invariants:
- If `late_dead(row,count)` is true, no layer in {24,28,32,36} has a non-kv span covering `[row,row+count)` for that batch, using actual `YocoPlan::spans(...)`. `late_dead` returns false for zero count, inactive plans, decode/spec/multi-slot/image cases.
- `validate_block_list` is exactly equivalent to the old inline check on all tested legal lengths and corruptions.
- In dead mode, every owned row's block list is validated exactly once by its owner, status folds into the wire status word, all three ranks see the same status bits, protocol errors still set `fabric_fatal` and return `HM_ENGINE_E_HIP`; bad-page/nonfinite/unknown-device-error parity matches baseline. Empty-rank frames and multi-slice loops behave.
- Tokens are still copied and exchanged in both modes; all ranks end with identical `topk_pos`. Candidate blocks are exact on every rank for every row inside a compact non-kv span in both modes. In dead mode, nonexistent peer block copies do not cause consumers to read poison.
- Scratch bounds hold: live token+block staging `341 * 2560 = 872,960 <= 873,301` words; dead token slice `1703 * 512 = 871,936 <= 873,301`; block stage `426 * 2048 = 872,448 <= 873,301` in the second peer slot; combined `<= kHostScratchWords`. Stage and peer[1].tokens share the second slot only at disjoint times (validation finishes before `validate_chunk_frames` fills peer slots; pack_frame reads only `tok_src` in slot 0).
- `batch != nullptr` never enters dead mode; live path work is identical to baseline in the emulation.

Hidden dependency audit (read source, all call sites):
- Only compact `index_queries_chunk` at layers 24/28/32/36 reads `e.cand_ids` as candidate blocks (`forward.cpp:684`, `hm_index_iu8`, `hm_select_tiled`). Layers 21..23 attention reads `e.topk_pos`, which the patch still exchanges. Compact layers are not distributed (`eligible` requires `!compact`), so each rank runs them over the same yoco spans.
- `spec.cpp:863,883` uses `e.cand_ids` as a draft shortlist (`dfly_shortlist`, stride `k`) only inside `dfly_draft_batch`, called from `propose_batch` after `target_layers` in `forward_execute`; it writes and then reads only its own shortlist, not layer-20 blocks. `dspine2` uses separate `dspine2_cand_ids`.
- `prefix.cpp:509` only zeroes `e.cand_ids` during workspace scrub; no prefix/snapshot reader found. `snapshot.cpp` has no `cand_ids` reference. MTP layers 40..42 (`mtp_seed`, `dspark`) and dspine2 draft layers do not read `e.cand_ids` layer-20 blocks.
- No debug/profiling reader of `e.cand_ids` exists in the supplied kernels tree (full-repo grep); `topk_pos` handling is unchanged.
- Model-specific layers: `kLayers=40`, index sources fixed `{2,8,14,20,24,28,32,36}`, compact layers fixed `{24,28,32,36}`, `kCompactIndexLayer=24` matches this fixed geometry. External draft models use their own layers/buffers. Note: no `static_assert` ties `kCompactIndexLayer` to `kIndexSources`/`kLayers`; a geometry change would need review.

## Reachability and modeled work eliminated

Modeled from actual planner functions and exact code-line control flow. These are L1/L2 host counts, not hardware speed or wall-clock measurements. Requirements for the dead path: `HALOMESH_DIST_INDEX=1` (default off), TP3, solo prefill slot (`slots.size()==1`, kind 1), `late_flags & SKIP_LATE_LAYERS`, nonzero `total_prompt_tokens`, no spec/image, no decode/multi-slot, `n_groups >= 32768`, non-graph. All runs are assumed solo text prefill, cold prompt, late flags set.

| Shape (N, chunk, pingpong, emit) | Eligible calls / dead calls | Rounds | Wire frame bytes | H2D bytes | Syncs (all 3 ranks) | Block-validated rows (all 3 ranks) |
|---|---|---|---|---|---|---|
| 409,600, 8192, on, final | 93 / 92 | 465 -> 97 | 3,902,226,432 -> 815,218,688 (20.9% kept) | 7,801,405,440 -> 1,627,389,952 | 2,790 -> 1,410 (50.5%) | 1,142,784 -> 389,120 (34.1%) |
| 409,647, 8192, off, final | 94 / 92 | 466 -> 98 | 3,902,707,900 -> 815,700,156 (20.9% kept) | 7,802,368,000 -> 1,628,352,512 | 2,796 -> 1,416 (50.6%) | 1,142,925 -> 389,261 (34.1%) |
| 409,647, 8192, off, every chunk emits | 94 / 46 | 466 -> 282 (60.5% kept) | 3,902,707,900 -> 2,359,204,028 (60.5% kept) | 7,802,368,000 -> 4,715,360,256 | 2,796 -> 2,106 (75.3%) | 1,142,925 -> 766,093 (67.0%) |
| 409,647, 8191, on, final (ordered/tile path exercised) | 140 / 137 | 462 -> 143 (31.0% kept) | 3,860,789,452 -> 807,303,372 (20.9% kept) | 7,718,563,840 -> 1,611,591,680 | 2,772 -> 1,677 (60.5%) | 1,130,649 -> 385,169 (34.1%) |

D2H bytes are unchanged in all runs (blocks are still copied D2H for local validation; tokens unchanged). Local layer-20 candidate selection is unchanged. Example per-call work from `measure_call`:
- 8192-row dead call: rounds 9 -> 2; wire 83,918,848 -> 16,809,984 bytes (saves 64 MiB); H2D 167,772,160 -> 33,554,432 bytes; syncs 54 -> 27 (all ranks); block-validated rows 24,576 -> 8,192; D2H 83,886,080 bytes unchanged.
- 4096-row dead call: rounds 5 -> 1; wire 41,959,424 -> 8,404,992 bytes; H2D 83,886,080 -> 16,777,216; syncs 30 -> 15; block-validated rows 12,288 -> 4,096.
- 128-row dead call: rounds 1 -> 1; wire 1,311,232 -> 262,656 bytes; H2D 2,621,440 -> 524,288; syncs 6 -> 6; block-validated rows 384 -> 128.

Observations and limitations:
- The predicate is per `index_queries_dist` call, not per chunk or row. Mixed calls keep blocks for all rows. With every intermediate chunk emitting, 46/94 calls are dead and only ~39.5% wire is saved; in the remaining live lanes, roughly 2,048 rows per 8,192-row step are still outside the compact cone but keep blocks on the wire. This is conservative and correct, and a remaining optimization lever.
- Small chunk sizes (2048/4096 with pingpong) reduce fewer allgather rounds (50%/33.7% kept) but still cut wire/H2D bytes to ~20.5% of baseline. Non-aligned chunk sizes still save ~79% wire and host block validation, while sync savings vary (~60-71% kept).
- Dead-mode slice validation does multiple synchronous D2H copies per large chunk (4+3 syncs for 8,192 rows across two chunks vs 9 base D2H syncs plus inter-chunk syncs), so total sync count still falls, but hardware copy efficiency of 3.3 MiB pageable D2H slices and unaligned second-slot offset (odd word offset) were not measured.
- No HIP build, device, RDMA, or hardware timing was run. `forward.cpp` control flow was emulated from its exact lines because it includes HIP headers. `test_runtime` link failure was proven with host compiled objects and symbol inspection, not a full HIP build.
- Pre-existing note: old inline validation and new `validate_block_list` share the same `n_blocks = (len+7)/8` overflow/underflow behavior for `len >= UINT32_MAX-6` (n_blocks wraps to 0, `min(...)-1` underflows). Current callers bound `len <= HM_CONTEXT_MAX/cr <= kMaxContext`, so it is not reachable in `index_queries_dist`; the patch did not add exposure.
- Patch adds no in-repo regression test for the distributed dead path. Candidate `c05_wire.cpp` is external and ignores `forward.cpp`, so it also missed B1.

## Reproduction commands (CPU 6, one job)

```bash
# 1. Patch dry-run against read-only host source
cd /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
patch -p1 --dry-run < ../../cycle/c05/c05-dead-block-exchange.patch

# 2. Compile/run candidate harness against patched private copy (passes its own T1..T6, but cannot catch B1)
C=work/d82/scratch/cand
taskset -c 6 g++ -std=c++20 -O2 -Wall -Wextra \
  -I$C/runtime/src -I$C/include -I$C/runtime/include -I$C/transport/include -I$C -I$C/hip \
  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/c05/c05_wire.cpp \
  $C/runtime/src/schedule.cpp -o work/d82/c05_wire
taskset -c 6 work/d82/c05_wire

# 3. Compile/run independent review harness
taskset -c 6 g++ -std=c++20 -O2 -Wall -Wextra \
  -I$C/runtime/src -I$C/include -I$C/runtime/include -I$C/transport/include -I$C -I$C/hip \
  work/d82/review_c05.cpp $C/runtime/src/schedule.cpp -o work/d82/review_c05
taskset -c 6 work/d82/review_c05

# 4. Prove do_attention_layer declaration/definition symbol mismatch
taskset -c 6 g++ -std=c++20 -c -I$C/runtime/src -I$C/include -I$C/runtime/include \
  -I$C/transport/include -I$C -I$C/hip work/d82/decl_call.cpp -o work/d82/decl_call.o
taskset -c 6 g++ -std=c++20 -c -I$C/runtime/src -I$C/include -I$C/runtime/include \
  -I$C/transport/include -I$C -I$C/hip work/d82/decl_def.cpp -o work/d82/decl_def.o
nm -uC work/d82/decl_call.o | grep do_attention_layer
nm -C work/d82/decl_def.o | grep do_attention_layer
taskset -c 6 g++ work/d82/decl_call.o work/d82/decl_def.o -o work/d82/decl_link 2>&1 | head
```

(Paths above are relative to the assigned worktree; `C` points at the private patched copy; the cycle path is the supplied read-only input path.)

## Preliminary verdict

Not approvable as-is because B1 breaks the runtime test link on the patched source. On host-level logic verification I found no counterexample: `late_dead` matches real compact-layer spans, three-rank validation/status/failure behavior is preserved, scratch bounds hold, and the patch removes substantial modeled RDMA/H2D/round/sync/host-validation work in reachable solo long-prefill dead calls. Hardware validation is still required after fixing B1 and adding an in-repo distributed test; no approval is given.
