# c09 — combined c05-r2 + c08 patch against pristine v8 kernels

## 1. Outcome

One clean minimal combined patch exists and is safe to combine. It applies at `-p1` to pristine
v8 `kernels/`, touches 4 production files and **no test file**, and round-trips byte-identically.

A naive two-step apply does **not** work: the two input patches rewrite the same
`index_queries_dist` chunk loop, and applying them in either order fails. The hand merge is in
`combined.patch`.

All required reproducer checks pass (`FAILURES=0`) and all 11 mutation controls are detected
(`SURVIVORS=0`). **No device claim, no timing claim, no approval, nothing merged or deployed.**

## 2. Base

Pristine v8 `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`. This is the v8 kernels
baseline, not B8/wave8. The four patched sources match `c08/sources.sha256` byte for byte:

| file | sha256 |
|---|---|
| runtime/src/dist_index.hpp | 3096e654fba7dd8eb1a1b8935c353a6ef9a3c0dd310170e239d891cc2078b3e8 |
| runtime/src/forward.cpp | 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718 |
| runtime/src/runtime_internal.hpp | aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c |
| runtime/src/schedule.cpp | d79114df96ad668d8490edee3700014c4be031dd3e6ac7fd9d13b86b2388364a |

**`-p` level: 1, rooted at `kernels/`.** Both inputs carry `a/runtime/src/...`; `patch -p1`
applies cleanly, `-p2` fails with `can't find file to patch`.

## 3. The conflict, measured

| order | result |
|---|---|
| c05-r2 then c08 | c08 `forward.cpp` hunk #2 **FAILS** |
| c08 then c05-r2 | c05-r2 `forward.cpp` hunks #3,#4,#5 **FAIL** |

Worse than a reject: c08 hunk #1 *succeeds* on top of c05-r2 and inserts its own
`n_chunks = chunk_count(count, candidates, ...)` while c05-r2 keeps
`n_chunks = chunk_count(count, wire_blocks, ...)` — a redeclaration, so the naive sequence does
not even compile. `dist_index.hpp`, `runtime_internal.hpp` and `schedule.cpp` merge cleanly in
either order.

## 4. What the merge actually decides

1. **`produce` keys off `wire_blocks`, never `candidates`.** c08's lambda was written against a
   base with no `wire_blocks`. In the combined patch a dead chunk has `candidates == true` but
   publishes a half-stride frame, so keeping `candidates` for the stride and the block scatter
   writes a 2561-word row into a 513-word frame. Mutant `stride_candidates` reproduces it:
   **heap corruption, exit 134, `free(): invalid size`**. Every stride, plan, pack, stamp,
   validate and upload decision now uses `wire_blocks` — no divergent wire format.
2. **`dead_status` is kept out of `local_status`.** c05-r2 folds a dead chunk's local block
   violation into `local_status`, which changes the `local=0x%x` field of the failure line. The
   combined patch folds it into the frame status word only. Measured: on `l20_dead_blkviol`
   pristine prints three `local=0x0` lines, c05-r2 prints `local=0x4` for the offending rank,
   and the combined patch prints `local=0x0` exactly like pristine.
3. **Dead-chunk block staging runs after the publication fence.** The staging buffer is peer slot 1,
   which is also `peers[1].tokens`. Placing it after the fence is what retires the previous round's
   peer uploads before the slot is rewritten. Mutants `no_publication_fence` and `no_stage_sync`
   are both detected.
4. **Misleading `gather_buf` comments corrected.** The pristine comment claimed the pre-loop sync
   is "before reusing gather_buf". After c08 that is false: round 0's ID payload is written into
   `gather_buf` by the copy engine *before* that fence. The comment now says what the fence
   actually does (publish round 0, retire the previous call's uploads, still precede the sticky
   `device_error` read).
5. **The real declaration update is preserved.** `kCompactIndexLayer = 24`,
   `YocoPlan::late_dead`, and the 13th `const YocoPlan *yoco = nullptr` parameter on
   `do_attention_layer` are all present in the merged tree and absent from base
   (`runtime_internal.hpp:1962`). Extraction confirms `yoco_param=True late_dead=yes kCompact=yes`
   for c05r2 and combined, and `False/no/no` for base and c08.

## 5. Joint accounting (never summed across the two patches)

Summed over 3 ranks, 601 rows, harness wire cap 1,232,000 B. `c1`/`c2` are 1D/2D copy commands.

| spec | variant | syncs | c1 | c2 | D2H | H2D | D2D |
|---|---|---|---|---|---|---|---|
| l20_live_ok (full wire, 6 chunks) | base | 34 | 99 | 0 | 6,154,252 | 12,308,480 | 0 |
| | c08 | 18 | 67 | 32 | 12 | 12,308,480 | 6,154,240 |
| | combined | 18 | 67 | 32 | 12 | 12,308,480 | 6,154,240 |
| l20_dead_ok (dead wire, 2 chunks) | base | 34 | 99 | 0 | 6,154,252 | 12,308,480 | 0 |
| | c05r2 | 10 | 19 | 0 | 6,154,252 | 2,461,696 | 0 |
| | c08 | 18 | 67 | 32 | 12 | 12,308,480 | 6,154,240 |
| | combined | 10 | 15 | 4 | 4,923,404 | 2,461,696 | 1,230,848 |
| half_ok | base | 10 | 15 | 0 | 1,230,860 | 2,461,696 | 0 |
| | combined | 6 | 11 | 4 | 12 | 2,461,696 | 1,230,848 |

Read jointly, not added:

- **Full wire:** fences 34 -> 18 (-47%), host-visible bytes (D2H+H2D) 18,462,732 -> 12,308,492
  (-33%), and the host `pack_frame` memcpy of the ID payload disappears. **Total bytes moved do not
  change** (18,462,732 vs 18,462,732): 6,154,240 B moves D2D instead of D2H. On a unified-memory
  APU that substitution is not automatically cheaper — this harness cannot price it.
- **Dead wire:** combined vs c05r2 both cost 8,615,948 B and **both use 10 fences**. c08's fence
  saving is exactly cancelled by c05-r2's dead-chunk block-staging fences. The combination
  therefore does **not** beat c05-r2 on fences on the dead path; it only moves the token payload
  (1,230,848 B) from D2H to D2D and drops 4 one-dimensional copies. c08 alone on the dead path
  costs 18 fences. This is the counterargument to "the two savings add up": they do not.
- **Discarded first-round work on errors:** on `half_dev_nonfinite`, combined/c08 issue 1,228,800 B
  of D2D for chunk 0 *before* `map_device_error` runs; the 409,600 B belonging to the rank whose
  status becomes nonzero is then overwritten by the padded frame. base/c05r2 issue 0 D2D there.
  That waste is real and is counted, not hidden.

## 6. Verification

Reproducer: `repro/run.sh` builds one binary per variant from the **verbatim extracted** production
text (`index_queries_dist`, `YocoPlan::YocoPlan`, `YocoPlan::late_dead`, `stamp_frame_status`,
`validate_block_list`, `pack_frame`, `validate_chunk_frames`, `chunk_count`,
`build_chunk_plan`) against a CPU HIP stub. No HIP, no Cargo, no network, no listener.

16 specs x 4 variants, each run twice (deferred stream and immediate stream):

- `INTRA_FAIL=0` for all four variants: deferred == immediate in state *and* counters, and no
  stream-ordering hazard fired. The deferred stream hashes every in-flight source and destination
  range and reports a hazard if the host touches it before retirement; the allgather stub also
  reports a hazard if it reads `gather_buf` while device work is pending.
- Required cross-variant checks: **`FAILURES=0`**. Return code, `fabric_fatal` and the stderr line
  (chunk index normalised) are identical to pristine for base, c08 and combined on all 16 specs;
  wire frames and device arrays are identical to the correct reference for each spec's wire mode.
- Two-call specs exercise the cross-call lifetime created by removing the trailing sync.
- Peer tails are covered: with 601 rows and cap 200/40, the last chunk gives rank 0 one row and
  ranks 1 and 2 an empty trailing slice (single status word).
- Delayed H2D, sticky `device_error` (nonfinite / bad page / fatal), page-invalid, token
  corruption and block corruption are all covered.
- **11/11 mutants detected, `SURVIVORS=0`**: `stride_candidates` (heap corruption, exit 134),
  `upload_candidates` (segfault, exit 139), `no_round0_fence`, `no_publication_fence`,
  `no_stage_sync`, `dead_into_local`, `skip_dead_validation`, `stamp_candidates`,
  `pack_candidates`, `validate_candidates`, `plan_candidates`.

No original test was relaxed or modified; `combined.patch` touches no file under `tests/`.

## 7. Commands

```bash
cd work/c09
# apply the combined patch to pristine v8 kernels (from the kernels/ directory)
patch -p1 --batch < combined.patch
# rebuild and rerun everything (core 9, one job)
bash repro/run.sh
```

## 8. Hashes

| artifact | sha256 |
|---|---|
| combined.patch | 4f15f23f7a941f8e07ebd19b4fd873e0656ed150d41b100ec65c6854361970e2 |
| merge/runtime/src/forward.cpp | dead4a160cc713e51fca4521a8d804b582256cf434be65fa8419b652517dad86 |
| merge/runtime/src/dist_index.hpp | cc9cd936ad5cdef3b39dc482b3c44baada446dcb0784d4c9c98f1d8f7ce84735 |
| merge/runtime/src/schedule.cpp | ac633ff73c23ed14de4d153b5b6927aa937d259076fc3f6191b156ecad6106e9 |
| merge/runtime/src/runtime_internal.hpp | 299b1558763e3a800c8b3b1756fd03a133e45aa961fe0deeb3cd5b1fce5a3688 |
| repro/sim.hpp | a88ad7c199c66d6802415cb2a2e8192b6d0ba39a7475dbd35289ae8434523945 |
| repro/sim.cpp | 9da3e3f2b53d35f2292e882bbf8959827f2f556d7ccc615f5fa5c905106050d5 |
| repro/extract.py | 2df8d4813a44396606c0e38415e5ec0a87d69a0cde58891b0ab51234107abf29 |
| repro/compare.py | 3799d6220c899c3f59f4e073662c0b9e1c96b4255b369b7978cd3c343db62f9b |
| repro/mutants.py | e7d77449859663b0ce27e004ee68a7af955c6d245b81088f8e8ba085d36a7648 |
| repro/run.sh | adbe72007ae64a546aad464ae108a73f07f659561f6b606cb96b7c63433c01e5 |

## 9. Limits

- **No device, no HIP, no timing.** Every number above is an op count or a byte count from a
  modelled stream. None of it is speed. No TTFT, decode tok/s, prefill tok/s or parity figure is
  produced or implied.
- `index_queries_chunk` is a no-op stub; device IDs are pre-populated by the harness.
- `StepPlan`/`SlotMeta`/`RowPlan` are reduced stubs carrying only the fields the extracted text
  reads, so `late_dead` is exercised through a synthetic plan.
- `allgather_index_chunk` is a barrier-based re-implementation with the same argument checks, not
  the real RDMA path.
- `kGatherBytes` is 1,232,000 B in the harness, not 10 MiB, so a 601-row step still needs several
  chunks in both wire modes. `dist_index.hpp`'s own `static_assert`s use `kDefaultWireCapBytes`
  and are unaffected.
- 601 rows only. No 409,600-token context, no eight-session concurrency, no reasoning workload.
- The model proves ordering, lifetime and wire format under a simulated stream. It does not prove
  that `hipMemcpy2DAsync` D2D into the coherent `gather_buf` behaves on the real allocator.

## 10. Integration gaps

- The full `runtime_internal.hpp` was never compiled on the host, so no whole-tree typecheck was
  done. The declaration update is verified textually and by extraction, not by a full compile.
- `YocoPlan::late_dead` soundness is **inherited from c05-r2 and not re-proved here**. It decides
  whether a dead chunk may drop its blocks at all.
- Cross-rank agreement on `wire_blocks` is inherited: it depends on every rank deriving the same
  `YocoPlan` from the broadcast plan. The harness constructs one plan for all three ranks.
- `hipMemcpy2DAsync` D2D into an `ibv_reg_mr`-registered, coherently allocated `gather_buf`
  needs device confirmation before any of this is trusted.
- No ISA audit, static scan or dead-code scan was run (no HIP build), so the pre-deploy review gate
  is not satisfied and must not be treated as satisfied.

## 11. Remaining total-engine exposure

- This patch only touches `index_queries_dist` and its helpers. Everything else in the engine —
  prefill, decode, KV cache, speculative decoding, RDMA transport, Engram I/O, the control plane —
  is untouched and unmeasured here.
- **Postcondition change:** removing the trailing sync means `index_queries_dist` can return with
  peer H2D uploads still in flight. Verified safe for this function and for the next call's fence,
  and `dist_idx_buf` has no other reader. But any *future* caller that reads `topk_pos` or
  `cand_ids` from the host, or touches `dist_idx_buf`, without a fence would break. The
  `dma_safe` gate around `scrub_host_vec(e.dist_idx_buf, true)` (`engine.cpp:325`) now matters
  more than before.
- The one behaviour that legitimately changed is the `chunk=N/M` field of the failure line when
  the wire mode changes (6 chunks full wire vs 2 chunks dead wire). Return code, `fabric_fatal` and
  the rest of the line are byte-exact.
- The end-to-end question this patch cannot answer is whether dropping the host staging and the
  block payload actually moves TTFT or decode tok/s on three gfx1151 nodes. Nothing here is
  evidence for the 3x targets.
