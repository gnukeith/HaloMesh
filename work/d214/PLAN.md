# D214 · Plan — latent-bank reuse lifecycle (C)

[Local workflow details omitted.]

## Decision

Can one immutable expanded ratio-2 (source 2) bank be reused by attention layers 2 through 7 after each complete group without a stale row or a dropped error/status, and what is the minimal cheap guard set + publish/fence rule for its lifecycle? What does append cost/save against V's existing per-step/layer `UnpackedRows` reuse tag and C19's per-layer `SplitKvRun` rematerialize on identical real positions and statuses?

Modeled bank: a per-rank expanded BF16 shadow of the source-2 packed latent rows, keyed by `(physical page, row in 0..63)` exactly as `hm::locate`/`gather_latent` address it (`HM_LATENT_BYTES=288` -> `kHeadDim=512` BF16 = 1024 B; source slot base `64*HM_SOURCE_2`). A complete ratio-2 group `g` (positions `2g, 2g+1`) is appended once at layer 2 after `hm_kv_pack_pages`, then read by layers 2..7. This is not D213's append bank: no production implementation is written; all work is an executable bounded host model + exact format fixtures + cost accounting.

## Falsifiers (must be tested, not assumed)

F1. Some single-dimension guard ("only sequence", "only epoch", "only position", "only content") blocks every distinguishable stale use in the bounded lifecycle state space. If so the claimed minimal multi-atom guard set is falsified.
F2. The asserted minimal guard set is not minimal: removing any claimed atom still leaves zero stale uses, or a strict subset blocks all bounded stale uses.
F3. A guard mutation that removes one needed atom still never admits a distinguishable stale row (stale = guard accepts a bank view whose exact expanded BF16/status differs from rematerializing the current authoritative packed row through V/C19 `unpack_latent_row`).
F4. Append-bank never reduces expanded-row work on identical real positions and statuses relative to V's `UnpackedRows` tag reuse or C19 `SplitKvRun`, or the measured/modeled memory price exceeds the stated bound.
F5. The bounded model finds no stale use for an unguarded or naive-guarded bank across the required operations (append, rollback, prefix fork, slot reuse, cancellation, snapshot/restore, remap/two-lane/distributed orders), i.e. the model is too weak to discriminate.

## Model (bounded, exhaustive per scenario)

Real constants from V/C19 headers: `kWindow=128`, `kHeadDim=512`, `kLLatentBytes=288`, `HM_KV_PAGE_BYTES=113920`, source-2 rows/page=64, `kInvalidScale=-2`, `valid_latent_scale(code)=code>0 && code<127`. Exact arithmetic fixtures mirror `hm::fp4`, `hm::fp8`, `hm::encode4`, `hm::encode8`, `hm::bf16` (rotate-nearest-even) and `unpack_latent_row`; no approximation of target arithmetic. Three synthetic BF16 latent vectors are packed with the exact `cache.hip` compressed pack rule and unpacked to interned 512-word rows; stale detection compares exact BF16 words/status, and prints the differing word/value.

State is bounded to: 2 sequence slots, 3 physical pages (real 64 rows/page key space, active groups `G=8` around a real anchor), real initial anchors `0`, `327416` (C19 test fixture, group 163708 = page 2557 row 60, page 2558 starts at 327424), `405504` (a156 page-aligned anchor). Prior prefix is an explicit seeded baseline (not simulated). BFS explores all allowed transitions up to depth `D` with canonical state hashing and a state cap; states keep sparse page rows and sparse bank slots (canonical sorted).

Transitions:
- `create(seq_id)` — V `seq_lookup`: lowest free slot, slot incarnation epoch increments, page table all-none, comp_state init (pair carry restored by position/code history).
- `append1/append2/append4` on lane L — V layer-2 complete group: `ensure_pages` (LIFO free stack, refcount), `hm_kv_pack_pages` row write (bumps row write sequence), bank append (pending publication, metadata capture), processed advance; odd carry kept.
- `publish(lane)` — release/publication fence making lane-pending bank entries visible as committed (`cache_boundary`/`k_signal_seq`-style release).
- `spec_rollback(total, keep)` (valid_rows from `spec_valid_rows`, keep>=1) — speculative pack/append then ``SpecPages::rollback``: release pages beyond kept logical page, page-table entries back to none, restore pair carry, invalidate/mark rolled-back bank entries, rewind processed.
- `cancel_reset(seq)` — V slot kind=3 `seq_reset`: release all page refs (LIFO), free slot (`slot_seq` null), wipe per-slot state; shared bank entries are NOT wiped.
- `capture_fork(src, dst_id)` — prefix capture at 128-multiple boundary (`pin_prefix`/`share_prefix`): capture holds page refs, new sequence shares pages with refcounts and restored processed/carry; writes beyond boundary go to new pages.
- `snapshot_restore(capture, dst_id)` — V `snapshot.cpp` preload: allocate free pages, DMA-copy packed snapshot rows without `hm_kv_pack_pages`/bank append, map table; page allocation epoch bumps, source content replaces page bytes.
- `retire_prefix(capture)` — `discard_prefix`/`snapshot_retire`: bump snapshot generation, drop capture refs (pages freed only at refcount 0).
- `remap_scratch(layer)` — C19 `SplitKvRun`/`tmp_bf16`/`attn_idx_batch` lifetime: index scratch/tail overwrites shared temporary storage between layers; entries in the candidate variant that alias scratch become poisoned while owned-storage entries survive. Also models per-chunk remap staging before first consumer (`split_kv_indices`).
- `dist_step(pattern)` — 3-rank distributed index/group step (`dist_idx`/`index_queries_dist`): all-success in forward/reverse rank completion orders, one-rank failure/local-bad-page at first/middle/last order, canceled in-flight; only fully validated steps commit, failed-step appends remain as uncommitted/invalidated entries. Pick provenance/step commit is tracked as an atom.
- `check_no_guard_aliasing`: model-level negative mutation flag for scratch aliasing (see remap).

Oracle (checked exhaustively in every reached state, for both lanes, layers 2..7, every live sequence, every causal query position and every causal pick group in the active range):
- Authoritative rematerialize result from current `seq.page_table` -> `(phys,row)` -> current 288 packed bytes -> exact `unpack_latent_row` (missing page => zero row/`idx=-1`, invalid scale => `kInvalidScale` error).
- Bank views: same-lane pending (stream-ordered), committed entry, and torn cross-lane view (pending metadata/tag with committed payload) when another lane has an unpublished pending write.
- Guard atoms (cheap metadata unless noted): `seq_id`, `slot`, `seq_epoch` (slot/sequence incarnation), `step_gen` (plan `kv_generation`/step id), `group_logical` (recorded group + logical page = request), `range_complete` (`2g+1 < processed`), `page_epoch` (page allocation incarnation), `write_seq` (packed-row write sequence), `content_tag` (recorded packed-byte content id == current row content id), `owned_storage` (payload in owned bank storage, not layer scratch), `publish_current` (fresh visible committed/pending state with no invisible pending), `valid_commit` (entry live and from committed step, not invalidated by rollback/cancel/abort), `invalid_status` (recorded invalid-scale status matches current source), and expensive `exact_bytes` (compare exact 512-word payload+status = rematerialize-equivalent).
- Stale use = accepted view yields a payload or error status different from authoritative; categories wrong_payload (exact BF16 word mismatch printed), false_error, missed_error, missing_mismatch.

Outputs:
1. Shortest distinguishable stale trace per single-dimension guard (`{seq_id,slot}`, `{seq_epoch}`, `{page_epoch}`, `{step_gen}`, `{write_seq}`, `{group_logical,range_complete}`, `{content_tag}`, self-content). BFS from each scenario yields minimal transition count within the bound.
2. Minimal guard set = minimal hitting set over all collected stale witness false-atom clauses across explored states; verify full set yields zero accepted stale uses and each atom removal produces a failing trace (mutation per needed guard). Also report alternative sets and the expensive content-compare option.
3. Exact fixtures: pack/unpack bit equality vs independent scalar decode, invalid scale status (0x7fc0 + kInvalidScale), missing page zero/`-1`, odd carry, zero-filled stale page.
4. Append vs rematerialize on real V/C19 positions/statuses: 4096 pingpong, 8192 pingpong, 4096 serial cold solo over 409,600 positions (V tag reuse vs C19 split/remat vs append bank), plus C19 exact fixture `p0=327416,count=640`, `p0=405504,count=4096`, `p0=409600,count=1024`, prefix/rollback/invalid/missing/cancelled/distributed status counts. Reports expanded rows, packed reads (288 B), expanded writes/reads (1024 B), remap launches, publish/fence events, memory bytes (210,534,400 B at 409,600 for one source incl 4 B/group map; 65,536 B/page shadow; full 37,701-page reserve), and explicit unknown timing/overhead denominators. No speed claim.
5. Lifecycle tests for C: deterministic checks in the same executable (positive full guard; negative unguarded; per-atom failing mutation; single-dimension guard failures; rollback/fork/slot/cancel/snapshot/remap/two-lane/dist order scenarios; exact bit/status controls).

## Cost, uncertainty, controls, gaps

- Executable is a bounded host model: L1 exact fixture math + L2 lifecycle simulation, no HIP execution, no native weights, no target timing, no measured bandwidth; publish/fence round counts and bytes are logical model counts, not hardware time. Timing ceilings unknown.
- Scenario anchors are seeded at real positions with prior prefix baseline outside the bounded page pool; BFS depth/state cap and transition alphabet bound the claim to explored traces (report exact depth, state count, cap). Prefix fork at boundaries reachable in bounded transitions; full 3,200-page histories represented by active pages only.
- Negative controls: unguarded bank must fail; single-dimension guards must fail; removing each atom from minimal guard set must fail; scratch-aliasing variant must fail without `owned_storage`; publication mutation must fail without `publish_current`; snapshot DMA mutation must fail without page/content/seq-epoch atom; exact independent reference for unpack.
- Integration/next: lifecycle tests + guard schema handed to coordinator C; named next test for C: implement the chosen guard/publish protocol in the C19/C18-expanded path only after independent review and a targeted `attn_kv` bank prototype under matched frozen inputs, measuring native parity + end-to-end TTFT/prefill/decode with a matched baseline.
