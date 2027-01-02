# B04 REPORT — per-rank page reservation (PPR)

[Local workflow details omitted.]
Inputs read (read-only): `../reference-wave8` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-wave8`
(v3d control plane + v7b kernels). Nothing outside `work/b04/` was written. No engine edits.
Evidence level: **L1 arithmetic + L2 executable model**. No hardware number is claimed anywhere.

## 1. The gap, stated from the source

- Physical: `ensure_pages()` (`forward.cpp:535-548`) calls `acquire_page()` (`prefix.cpp:683-691`),
  which on an empty free list evicts the oldest unpinned prefix checkpoint and, if none is
  eligible, returns `UINT32_MAX` → the step fails **mid-step** with `HM_ENGINE_E_CAPACITY`
  (or `E_HIP` when `reclaim` hit a failed `snapshot_retire` and set `fabric_fatal`).
- Logical: `AdmissionLease` (`scheduler.rs:843-905`) reserves only `ACTIVE_SEQ_STATE_BYTES`
  (2,727,936 B, `scheduler.rs:1346`). **Live paged-KV growth is reserved nowhere**, so nothing
  can refuse an admission before a step starts.
- The 8x(409,600+8,192) target needs 26,112 pages of KV; the per-rank pool cap is
  `HM_KV_PAGE_SLOTS` = 37,701 pages (4 GiB at 113,920 B/page).

## 2. The scheme (minimal, no ABI change)

Per rank, per live sequence, one reservation record:

```
bound(seq) = ceil((min(total_prompt_tokens + max_tokens, HM_CONTEXT_MAX) + 513) / 128)
credited   = len(checkpoint.pages)   only if that checkpoint is live AND pinned by this reservation
need(seq)  = max(0, bound - max(materialized_pages, credited))
```

Invariants: **S1** `sum(need) <= |kv_free_pages|`; **S2** a credited checkpoint is live and
reservation-pinned; **S3** a cache fill may only take slack, never reserved pages; **S4** a
class-constrained fill (side-cache-exact) stays inside its class and inside slack; **S5** releases
are keyed by `(seq_id, epoch)` and applied at most once; **S6** a plan older than the rank's
epoch is refused.

Everything a rank needs is already on the wire (`plan_build_words`, `engine.cpp:1409-1466`):
`seq_id, pos, token_count, kind/flags, sp.max_tokens, prefix.{scope,target,id,cuts},
total_prompt_tokens, prefix_start`. The unused wire fields `hm_step_slot_t.{kv_page_cur,
kv_tok_in_page,new_pages[4]}` and `hm_step_batch_t.kv_generation` (`halomesh_engine.h:48-72`,
never read by the runtime; Rust always sends `kv_generation = 0`, `ffi.rs:214,253`) are the
natural home for the reservation epoch and a pre-step hint. Admission is **two-phase**: dry-run on
every rank, one `exchange_inline` vote (the primitive already used for the preload checksum vote,
`snapshot.cpp:568-575`), then commit — a rank that commits before the vote diverges (control
`reserve_no_two_phase`).

Reservations are **counts, never page sets**, so `init_pages`' low-page-first free-list order —
which the DFly BF16 side cache depends on — is untouched, and no page is touched, zeroed or
allocated, so a reservation cannot create memory pressure.

## 3. Core results

### 3.1 Admission frontier (pool 37,701 pages, session = 409,600 prompt + 8,192 generated)

`bound` = 3,269 pages per session (417,792 + 513 speculative rows, /128, rounded up).

| sessions | shared prefix | lazy | static (P/N) | static + charged cache | **reserve** |
|---|---|---|---|---|---|
| 8 | none | 8 admitted, 8 done | 8 / 8 | 8 / 8, **8 checkpoints evicted** | **8 / 8** |
| 11 | none | 11 / 11 | 11 / 11 | 11 / 11, 11 evicted | **11 / 11** |
| 16 | none | 16 admitted, **11 done, 5 mid-step failures, 5 evictions** | **0 admitted** (cap 2,356 < 3,269) | 0 admitted | **11 admitted, 5 refused, 11 done, 0 mid-step** |
| 32 | none | 32 admitted, **11 done, 21 mid-step failures, 21 evictions, A3 overcommit** | 0 admitted | 0 admitted | **11 admitted, 21 refused, 0 mid-step** |
| 8 / 11 | 409,600 | 8 / 11 done | 8 / 11 done | **0 admitted** (cache share 4–5 pages cannot hold a 3,200-page prefix) | **8 / 11 done** |
| 16 | 409,600 | 16 / 16 | **0** (holder cannot be admitted) | 0 | **16 / 16** |
| 32 | 409,600 | 32 / 32 | **0** | 0 | **32 / 32** |

Independent prompts: 11 sessions is the physical ceiling (11 x 3,269 = 35,959 ≤ 37,701;
12 x 3,269 = 39,228 does not fit). 16x and 32x with independent prompts are **infeasible at a
4 GiB pool for every policy** — no allocator can admit them. The 16x/32x row is only reachable
with a shared prefix (3,200 shared + 69 exclusive pages per session).

### 3.2 Cache pressure (8 warm sessions retained, then 4 more arrive; 11,589 pages free)

| policy | admitted | completed | mid-step failures | checkpoints evicted | pages destroyed |
|---|---|---|---|---|---|
| lazy | 4 | 4 | 0 | 1 | 3,264 |
| static | 4 | 4 | 0 | 1 | 3,264 |
| static + charged cache | 4 | 4 | 0 | 1 | 3,264 |
| **reserve** | **3** | **3** | **0** | **0** | **0** |

`lazy` does not fail here — it destroys a 3,264-page warm prefix to make room. That is a TTFT
cost, not a safety violation, and it is exactly what the reservation refuses to do.

### 3.3 Named hazards

| hazard | reserve | lazy / broken variant |
|---|---|---|
| speculative overhang + rollback | both spec steps run, 8 pages rolled back, 0 violations | `reserve_nospec`: edge step refused, `growth_outside_reservation` |
| tail / attach | unaligned attach refused, missing checkpoint refused, aligned attach admitted | same (both refuse correctly) |
| untouched shared prefix | pending attach admitted, `reclaim` **refused** (pinned), need stays 5 | `reserve_nopin`: `reclaim` succeeds, checkpoint dies, `A6_credit_on_dead_checkpoint` |
| stale snapshot | fresh load ok, stale load **refused** | `reserve_stale_snapshot`: `A9_revoked_scope_checkpoint` + `stale_snapshot_accepted` |
| cancellation / ABA | late release at an older epoch **refused**, sequence survives; exact duplicate ignored | `reserve_stale_epoch`: live sequence destroyed; `reserve_double_release`: `double_release` |
| reordering | 0 violations across a permuted admit/release script | `reserve_double_release` flagged |
| page-class fragmentation | load refused only on genuine class imbalance | same; a refused restore is best-effort, never a failure |
| reclaim hazard (busy snapshot writer) | 4th sequence **refused at admission**, no reclaim, no `fabric_fatal` | `lazy`: `snapshot_retire` fails → `fabric_fatal=true`, 1 mid-step failure |
| asymmetric ranks (37701/37701/20000) | two-phase vote: 6 admitted, 6 refused, **no divergence** | no two-phase: **divergent rank state** |

### 3.4 Small-state exploration (breadth) and fuzz (depth)

`python3 ppr_model.py --mode bfs --states 12000 --depth 7 --seed 1` — pool 10 pages,
`side_cap` 4, `spec_rows_max` 129 (the real 513 is used in the large scenarios):

| policy | states | transitions | violations |
|---|---|---|---|
| lazy | 107,068 | 373,882 | A3_overcommit 377,394 |
| static | 98,642 | 362,885 | A3_overcommit 323,096 |
| static + charged cache | 84,899 | 381,523 | **none** |
| **reserve** | 86,976 | 354,889 | **none** |
| reserve_nospec | 106,281 | 367,303 | growth_outside_reservation 7,081 |
| reserve_cachesteal | 101,582 | 360,234 | A3 193,336 + cache_stole 3,633 |
| reserve_nopin | 81,672 | 354,664 | A6_credit_without_pin 145,868, A3 93,924, A6_dead 21,598 |
| reserve_double_release | 86,976 | 354,889 | double_release 14,308 |
| reserve_stale_epoch | 86,976 | 354,889 | stale_plan_applied 2,867, stale_epoch_release 1,286 |
| reserve_stale_snapshot | 86,976 | 354,889 | stale_snapshot_accepted 21,725 |

Fuzz (12 trials x 120 ops, pool 256, `side_cap` 64): `reserve` 0 violations, 0 mid-step
failures; `lazy` A3 2,129 + 77 mid-step failures; every broken variant flagged
(`cache_stole_reserved_pages` 2, `growth_outside_reservation` 54, `double_release` 84,
`stale_epoch_release` 41, `stale_snapshot_accepted` 68, `A6_*` 2,474).

### 3.5 Independent validation

An oracle that uses **no reservation logic** — it deep-copies the pool and drives every live
sequence to its bound in a randomized interleaving with reclaim disabled — was run at 96 sampled
states per policy. In every state the reservation accounting declared safe, the oracle succeeded:
**96/96 for `reserve`, 0 soundness failures anywhere**. In states declared unsafe (`lazy`),
the oracle failed 64/65 times, so the A3 predicate is not merely conservative — it predicts real
failures.

## 4. Three predicates kept separate (as the task requires)

1. **Safe admission** = S1 on every rank + a unanimous vote. Deterministic, rank-local.
2. **Host free RAM** = not consulted, and the model shows why: a `gate_host_ram` policy whose
   oracle always answers "plenty" admitted 14 sessions of 409,600+8,192 and then suffered 3
   mid-step capacity failures. On unified memory `MemAvailable` does not reflect device
   residency, and a reservation is a counter that touches no page, so it can neither be gated on
   host RAM nor create memory pressure.
3. **Per-request progress** = a separate axis. `scn_progress_separation` shows a sequence holding
   a valid 3,269-page reservation that is granted **zero rows** by a DRR lead cap: no safety
   violation, no progress. Reservation buys capability, not rate; head-of-line blocking from a
   large reservation is a scheduling cost that must be reported, not hidden.

## 5. Negative findings (kept, not buried)

- **Static division is not the strawman it looks like.** `static + charged cache` is clean in the
  BFS (84,899 states, 0 violations). The cost is not safety, it is (a) a fixed N chosen a priori,
  (b) no prefix credit, and (c) a cache share of only **4–5 pages of 37,701** once N divides the
  pool, so it cannot retain a warm prefix at all — it evicted all 8 checkpoints in the 8-session
  run. Uncharged static division is genuinely unsafe: 323,096 A3 violations in the BFS.
- **The 16x/32x headline is conditional.** It requires a shared ~409,600-token prefix. With
  independent prompts the ceiling is 11 sessions and no policy reaches 16.
- **`lazy` is not always catastrophic.** It survived the 16-session independent case by evicting
  5 checkpoints; it only produced mid-step failures when reclaim was impossible (pinned
  checkpoints) or when the writer made `snapshot_retire` fail (`fabric_fatal`).
- **A bug in my own model, found by the model.** The first precheck compared a step's page delta
  against `slack()`, which double-counts the sequence's own reservation and refused safe steps
  (it silently made `reserve` look safer than it was). Corrected to "stay inside your own
  reservation" plus "the pool can physically supply this step"; all results above are post-fix.
  A second bug (a snapshot load accepting `exact_pages > count`, producing a checkpoint whose page
  count disagreed with its token extent) was caught by invariant A5 and fixed; `admit` now also
  enforces `len(cp.pages) * 128 == cp.token_end`, the reference's own `restore_prefix` guard.

## 6. Unresolved edge cases (explicit)

1. `total_prompt_tokens == 0` means "unknown" on the wire; no finite target exists. The model
   fails closed. Whether the gateway should reject or supply a bound is a policy decision.
2. `sp.max_tokens == 0` means **unbounded** (`spec.cpp:207`, `forward.cpp:2324`). The bound
   becomes `HM_CONTEXT_MAX` = 8,197 pages, which cannot be reserved 8 times. Unbounded requests
   are incompatible with reservation at scale and need an explicit cap.
3. `SpecPages::original` has exactly 5 entries and per-slot rows are capped at `kSpecMaxRows` =
   513, so the journal fits exactly. A future `kSpecMaxDrafts`/`kSpecBatchRows` increase breaks
   both the journal and the reservation bound; a `static_assert` tying `SPEC_EXTRA` to
   `kSpecMaxDrafts` is missing in the reference.
4. Tree speculation (`tree_lo/tree_hi`) does not change the linear page table, but the row bound
   used here is the per-slot cap, not a tree-specific one. Unverified against a tree batch.
5. `snapshot_publish` copies page **ids** into the writer job without taking a refcount
   (`snapshot.cpp:724-744`); `snapshot_retire` fences DMA before the addresses are reused, but
   it cannot un-read bytes already copied. A reservation scheme does not fix this, and a
   reservation must never bypass `snapshot_retire`.
6. Multi-turn continuation re-creating a sequence with a longer prompt: whether the old
   reservation's slack transfers is undefined here.
7. Asymmetric per-rank pools are handled by the vote, but if an operator configures different
   `kv_pool_bytes` per rank, admission becomes asymmetric by design; the vote is then the only
   arbiter and the smallest pool sets the concurrency.
8. `e.hip_graphs` pages exist outside the free list (`workspace.cpp:169-176`); the reservation
   must use `kv_page_slot_count`, never the allocation size.
9. Whether reservations should also be charged to the Rust `MemoryBudget` is unresolved. I
   recommend yes (it keeps the two layers consistent), but it re-creates a second admission gate
   and `kv_limit()` would have to be sized from the pool rather than from
   `node_budget - weights`.

## 7. Limitations

- L2 only. No hardware, no tok/s, no TTFT. Every number here is a page count or a state count.
- The BFS is breadth-limited: 12,000 processed nodes reach depth 5-6 on a 10-page pool. Depth is
  covered by the fuzz (120 ops per trial) instead, not by exhaustive search.
- The small explorer uses `spec_rows_max` = 129 rather than 513 so that a 10-page pool can hold
  two sequences; the real 513 is used in every large scenario.
- `simulate_concurrent` is a randomized oracle, not a proof. Its 96/96 soundness result bounds
  the sampled states, not all states.
- The 4 GiB pool cap is the reference's `HM_KV_PAGE_SLOTS`, not a measured node budget.
- A runtime snapshot-restore path does not exist in wave8 (preload only); it is modelled because a
  reservation scheme must state the rule, and it is labelled as such.

## 8. Commands, artifacts, checksums

```
cd work/b04
taskset -c 5 python3 ppr_model.py --mode all  --seed 1 --json results.json
taskset -c 5 python3 ppr_model.py --mode bfs  --states 12000 --depth 7 --seed 1 | tee bfs.txt
taskset -c 5 python3 ppr_model.py --mode fuzz --seed 1
taskset -c 5 python3 ppr_model.py --mode controls
taskset -c 5 python3 summarize.py results.json
```

Relative paths (all inside `work/b04/`): `PLAN.md`, `ppr_model.py`, `summarize.py`,
`results.json`, `bfs.txt`.

| file | sha256 |
|---|---|
| ppr_model.py | 29bc037472e18d1bbf10d7cada2225daa2c9c9498e00029bc50734e128c2d915 |
| summarize.py | ada1627a81199db17dba9971ff1fd899d0053dfbfa3079586b3165c7dfaa886b |
| results.json | 8e548b9dc64638b9c05866a5708c83eb55662939197eb7bc7f5fde444b31f56a |
| bfs.txt | 8ccbd73ee39fc51fbeef1f8962320670a70bf857a47aac06b81c22d510374314 |
| PLAN.md | c5438461932d6930146230b8dd53d05432f0961799827fb1be470b8a8ad5b9b2 |

## 9. Dependencies and flags for other lanes

- **B01 (concurrency)**: the 11-session independent ceiling and the 16x/32x shared-prefix result
  are admission arithmetic, not a throughput claim. If B01 measures real prefix sharing below
  ~409,600 tokens, the 16x/32x row does not apply.
- **C01 (cold prefill)**: `lazy` survives pressure by evicting warm prefixes; that eviction is a
  TTFT cost this lane can quantify in pages but not in milliseconds.
- **F01 (correctness)**: the scheme changes no kernel, weight, precision or sampling path. Its
  only new decision is whether a step may start, and it fails closed.
- **D01 (hardware)**: the future protocol in `PLAN.md` §8 needs the pre-deploy review gate in
  `ops/AGENTS.md` before anything touches a node.

## 10. Verdict

Not self-approved. The design is supported at L1/L2 by an executable model in which it shows zero
violations across 86,976 explored states, 354,889 transitions, 96/96 oracle soundness checks and
12 x 120 fuzzed operations, while eight deliberately broken variants are each flagged and the
reference's own `lazy` path shows 377,394 overcommit states and reproducible mid-step capacity
failures. Independent review remains mandatory.
