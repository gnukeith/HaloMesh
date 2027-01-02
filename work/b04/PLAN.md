# B04 PLAN — per-rank page reservation (PPR) for safe execution

[Local workflow details omitted.]
Inputs read (read-only, designated): `../reference-wave8` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-wave8`
(v3d control plane + v7b kernels). No other inputs. No writes outside `work/b04/`.

## 1. Current full path / cost (measured from source, not from hardware)

Physical side, per rank (`kernels/runtime/src/{prefix.cpp,forward.cpp,workspace.cpp,snapshot.cpp,engine.cpp}`,
`kernels/include/halomesh_engine.h`, `kernels/include/halomesh_kernels.h`):

- Page = `HM_KV_PAGE_BYTES` = 113,920 B, holds `HM_PAGE_TOKENS` = 128 tokens of KV for all four
  KV sources (`pages.hpp:82-90`, `i = 64*source + group%rows`, `HM_PAGE_ROWS`=320).
- Pool per rank: `pages = min(HM_KV_PAGE_SLOTS=37701, kv_pool_bytes/113920)`
  (`workspace.cpp:169`), plus `e.hip_graphs` extra pages that are **not** in the free list.
  37,701 x 113,920 = 4,294,897,920 B (just under the 4 GiB cap).
- `kPageTableStride` = `HM_CONTEXT_MAX/HM_PAGE_TOKENS` = 1,048,576/128 = 8192 entries per slot.
- Allocation is lazy and best-effort: `ensure_pages()` (`forward.cpp:535-548`) calls `acquire_page()`
  (`prefix.cpp:683-691`), which on an empty free list calls `reclaim()` to evict the oldest
  **unpinned** prefix checkpoint, and if none is eligible returns `UINT32_MAX` ->
  `HM_ENGINE_E_CAPACITY` **in the middle of a step** (or `E_HIP` if `fabric_fatal`).
- Sharing is by refcount: `pin_prefix`/`share_prefix` (`prefix.cpp:745-763`) increment
  `kv_page_refcount`; `release_page` (`prefix.cpp:50-54`) throws `std::logic_error` on an
  invalid release and pushes to the free list at zero.
- Rollback is transactional and page-exact: `SpecPages` (`runtime_internal.hpp:1700-1715`) records
  the pre-step page ids for logical pages `[pos/128 .. (pos+rows-1)/128]` and `rollback(keep)`
  releases only pages that did not exist before the step and lie strictly after the page holding
  the last valid row. Journal capacity is `1+(kSpecMaxDrafts+kWindow-1)/kWindow` = 5 entries,
  and per-slot rows are capped at `kSpecMaxRows` = 513 (`valid_spec_batch`), so a step can create
  at most 4 pages beyond the committed page boundary.
- Cache fills take pool pages too: `snapshot_pages` (`snapshot.cpp:302-318`) selects pages from the
  free span **by class** (index < `dfly_kv_page_cap` = side-cache-covered vs. not) and requires
  `count < free.size()`; the preload commits refcounts only after a unanimous 3-rank
  `exchange_inline` vote (`snapshot.cpp:556-583`).
- Wire hooks that exist but are **unused** in wave8: `hm_step_slot_t.{kv_page_cur,kv_tok_in_page,
  new_pages[4],reserved0,reserved1}` and `hm_step_batch_t.{kv_generation,reserved0}`
  (`halomesh_engine.h:48-72`; the runtime never reads the page fields, and Rust always sends
  `kv_generation = 0`, `ffi.rs:214,253`). `plan_build_words`/`plan_parse_words`
  (`engine.cpp:1409-1560`) already carry everything a rank needs to compute a requirement:
  `seq_id, pos, token_count, kind/flags, sp.max_tokens, prefix.{scope,target,id,cuts},
  total_prompt_tokens, prefix_start`.

Logical side (`control-plane/src/{scheduler.rs,prefix.rs,http.rs}`, `control-plane/core/src/{budget.rs,tenancy.rs}`):

- `MemoryBudget` = four terms (backbone, drafter, KV pool 0, Engram pool 1) against `node_budget`;
  `budget_try_reserve` fails closed (`budget.rs:29-64`).
- `AdmissionLease` (`scheduler.rs:843-905`) reserves **only** `ACTIVE_SEQ_STATE_BYTES`
  (= ring 2,703,360 + compressor 24,576 = 2,727,936 B, `scheduler.rs:1346`, `prefix.rs:38-46`)
  per admitted sequence. **Live paged KV growth is not reserved anywhere.**
- KV bytes are charged only for *prefix-cache* pages (`PrefixCache::reserve_bytes`,
  per-user soft quota default `kv_limit()/4`, `prefix.rs:625-655`) and released by
  `PrefixLease` RAII (`http.rs:225-240`), which the backend task owns so a handler timeout
  cannot unpin pages under a live read.
- The 8x409,600+8,192 target needs 8 x 417,792/128 = **26,112 pages**; 16x = 52,224;
  32x = 104,448 — against a 37,701-page per-rank cap.

## 2. Work to remove

The gap is not "not enough memory", it is **no authority that can say no before a step starts**.
Today a step can begin, materialise pages for slots 0..k-1, and then fail at slot k with
`E_CAPACITY` because the pool ran dry after checkpoint reclaim. That is an unsafe-execution
event: a batch that was admitted cannot finish, and the failure lands mid-step, not at admission.
Static budget division (P/N pages per session) is the obvious alternative and it is *safe only if
enforced*; enforcement is the whole problem, and a fixed N cannot credit a shared prefix.

## 3. Assumptions (all checkable in the reference)

1. `total_prompt_tokens` is the absolute prompt length and `0` means unknown
   (`halomesh_engine.h:57`); `sp.max_tokens == 0` means **unbounded**
   (`spec.cpp:207`, `forward.cpp:2324`).
2. A prefix attach is always page-aligned: `PrefixRequest::valid()` requires `target%kWindow==0`
   and `restore_prefix` requires `cp.pages.size()*kWindow == slot.pos == cp.token_end`
   (`prefix.cpp:10-21,768-786`). So a shared page is never partially written by two owners.
3. A live sequence holds its own refcount on every shared page (`share_prefix`), so checkpoint
   eviction cannot steal a page a live sequence still reads; only a *pending* attach depends on
   the checkpoint surviving, and that is protected by the per-step `plan.pin(id)`
   (`engine.cpp:1645-1653`, `prefix.cpp:668`).
4. Pools are per rank and replicated in shape (KV rows are allgathered, `forward.cpp:project_compressor`),
   but their *contents* can differ per rank, so the binding constraint is per rank.
5. Reservations must be pure counters: no `hipMalloc`, no page touching, no zeroing, so they
   cannot create host memory pressure and cannot change the free-list order that the DFly BF16
   side cache depends on (`init_pages` fills low-first, `prefix.cpp:42-48`).

## 4. Conditional end-to-end opportunity, and the counterargument

Opportunity (L1 arithmetic, pool at the 4 GiB cap P = 37,701, spec bound
`ceil((target+513)/128)` = 3,269 pages per 417,792-token session):

| workload | pages needed | static P/N | reservation |
|---|---|---|---|
| 8 x (409,600+8,192) independent | 8 x 3,269 = 26,152 | N=8: 4,712 each, admits 8 | admits 8, 11,549 pages slack |
| 11 x same, independent | 35,959 | needs N=11 known a priori | admits 11 |
| 16 x same, independent | 52,224 | N=16: 2,356 < 3,269, admits 0 | **infeasible, must reject** |
| 16 x same, 409,600-token shared prefix | 3,200 + 16x69 = 4,304 | prefix-blind static: 0 | admits 16 |
| 32 x same, 409,600-token shared prefix | 3,200 + 32x69 = 5,408 | prefix-blind static: 0 | admits 32 |

Counterargument, stated plainly: the 16x/32x win exists **only** if prompts actually share a long
prefix. With independent 409,600-token prompts, 16x and 32x are physically impossible at a 4 GiB
pool and no allocator can admit them; the honest independent-prompt win is 11 vs 8 sessions and,
more importantly, the removal of mid-step `E_CAPACITY`. Also: a prefix-*aware* static cap
(`(P-shared)/N`) admits 16/32 too, so the real difference is per-sequence targets + enforcement,
not the sharing itself.

## 5. Minimal disproof

The design is falsified if the executable model shows any of:
(a) a step that starts and then cannot materialise a page (`reserve` policy must show **zero**
such events while `lazy` shows at least one);
(b) `sum(need) > |free|` at any reachable state;
(c) a page acquired by a cache fill that was inside another sequence's reservation;
(d) a reservation crediting a shared prefix that was evicted or purged underneath it;
(e) a release applied twice or against a stale generation;
(f) the checker failing to flag a deliberately broken variant (negative control).

## 6. Exactness

Pure accounting. No weight, precision, kernel, sampling or batching change; no fallback. The only
new decision is *whether a step may start*, and it is fail-closed. Lossless by construction; this
is L0/L1 design plus an L2 executable model, **not** a hardware result.

[Local workflow details omitted.]

1. A brute-force safety oracle (banker's feasibility: greedily run every admitted sequence to its
   declared target and check nothing fails) recomputed from scratch, compared against the
   incremental reservation accounting on every state.
2. Four deliberately broken policies as negative controls; the checker must flag each one.
3. A policy-independent invariant checker, so the same checks score `lazy`, `static`, `reserve`
   and the broken variants.

## 8. Future isolated hardware protocol (not run here)

On the dev/build machine only, never on a cluster node: instrument `acquire_page` with a counter
of "free list empty after reclaim" and of mid-step `E_CAPACITY` returns; run 8x409,600+8,192 with
the reference `lazy` path and record the count; then repeat with the reservation gate. Pass only
if mid-step capacity failures go to zero and admission rejections appear at admission instead.
Requires the pre-deploy review gate in `ops/AGENTS.md` before anything touches a node.

## 9. Retention and fallback experiment

Keep: the model, the checker, the negative controls, the reported numbers. Fallback if the
reservation gate is rejected: keep the reference `lazy` path and add only the *pre-step* capacity
pre-check (compute the step's page delta and refuse the step before GPU work), which removes the
mid-step failure without changing admission economics. Fallback if reservations prove too
conservative: shrink-on-evidence (release on EOS / reduced `max_tokens` / cancel), which the model
also measures.

## 10. Unresolved edge cases carried into REPORT.md

`total_prompt_tokens == 0`; `max_tokens == 0` (unbounded) at scale; multi-turn continuation
re-creating a sequence with a longer prompt; `SpecPages` journal capacity vs. a future
`kSpecMaxDrafts` increase; tree speculation (`tree_lo/tree_hi`) row bounds; snapshot **save**
reading pages while the pool recycles them (`snapshot_publish` copies page ids without taking a
refcount; `snapshot_retire` fences DMA but cannot un-read); asymmetric per-rank pool sizes;
`e.hip_graphs` pages outside the free list; and whether reservations should also be charged to
the Rust `MemoryBudget` (recommended, but it re-creates a second admission gate).
