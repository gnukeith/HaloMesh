# B5 PLAN — executable per-rank memory reconciliation

Assignment: build an executable per-rank memory reconciliation for 8 private
409,600-token input histories plus generation, KV, cache, cold-prefill overlap,
speculative state, verified rollback, fragmented page, transient peer copies and
required reserve; check actual configurations and omitted reservations;
deliberately drop a separate allocation and mix full vs prefix-shared counts;
explicitly block unsupported shapes; hand off to B and the coordinator.
Inputs: G (reference-wave8/control-plane), H (reference-v8/control-plane),
W (reference-wave8/kernels), V (reference-v8/kernels). P (public) is **not**
used: the assignment forbids network access.

## 1. Decision this artifact serves
Can one rank hold 8 private 409,600-token histories *plus* the rest of the
resident set at peak, and can the control plane's admission guard actually
prevent the runtime KV pool from exhausting? The reconciliation answers both
with source-derived arithmetic, per rank, and refuses unsupported shapes
instead of computing a plausible-looking number.

## 2. Current full path / cost (read from source, not memory)
Per rank, resident memory is produced by four independent allocators that no
single component reconciles:
1. `workspace_layout()` + `workspace_init()` — one `hipMalloc` arena
   (`bytes.arena`), a separate KV page pool (`bytes.pages`), expert
   descriptors, signals, and host staging (`bytes.staging`).
2. `hm_rdma_engine_create_with_alloc()` — 4 registered pools of
   `slots x align_up(max_payload,4096)` plus per-link and control rings.
3. `engram_policy()` — tier-0 pin + tier-1 rows, after carving out
   `kEngramReserve` (256 MiB) from `engram_hot_bytes`.
4. Loader — resident weight shards (`resident_bytes`).
The control plane (`MemoryBudget`) models only four terms: backbone, drafter,
KV/prefix pool 0, Engram pool 1. Nothing ties those four terms to 1-4.

## 3. Work to remove
Nothing is removed from any input (read-only). The artifact removes the
*manual* reconciliation: it re-derives every term from the same constants the
engine uses, so a configuration change cannot silently invalidate a
hand-computed spreadsheet.

## 4. Assumptions (all flagged in output, none silent)
A1. KV is fully replicated on every rank. Evidence: `ensure_pages()` acquires
    pages from a rank-local free list; `hm_step_slot_t.new_pages` /
    `kv_page_cur` / `kv_tok_in_page` are never read by the runtime (0
    matches). So per-rank KV bytes are the *total* KV bytes, not total/3.
A2. "Private" histories share no prefix, so no page is shared between the 8
    sessions. Prefix-shared counting is therefore a *fault*, not a feature.
A3. Weight shards (`backbone`, `drafter`) and `node_budget` are operator
    inputs; no model payload is read. Engram tier-0 pin rows depend on the
    Engram column layout, which is not in the assigned inputs, so it is an
    input bounded by `engram_hot_bytes - kEngramReserve`.
A4. Drafter kind (MTP / DFly2 / DSpine2) changes the arena; it is a parameter
    because the loaded shard decides it.
A5. Unified memory: host staging and pinned host buffers are real RAM on
    gfx1151, so `WorkspaceBytes::total()`, not `device_total()`, is the
    comparable figure.

## 5. Conditional end-to-end opportunity and counterargument
Opportunity (arithmetic, not speed): if the omitted terms are real, the
control plane's `kv_limit()` overstates the runtime's usable KV by the sum of
every unaccounted resident term, so admission can pass while the runtime
returns `HM_ENGINE_E_CAPACITY`. Counterargument: an operator may fold the
fixed arena, RDMA pools and Engram reserve into `HALOMESH_BACKBONE_BYTES`,
which would make the four-term model correct by convention. The artifact
therefore reports both readings and never asserts the operator is wrong.

## 6. Minimal disproof
Recompute every term from the itemized ledger with an independent summation and
compare against (a) the manifest of terms that must exist for the shape and
(b) the shape-derived page count. If a term is dropped, or if history pages are
counted prefix-shared while generation pages are counted full, the checker must
fail. That is the negative control.

## 7. Exactness
All arithmetic is exact unsigned 64-bit with overflow checks; the KV and arena
terms are integers by construction. No floating point is used anywhere in the
reconciliation. Every constant carries a `file:line` citation and is
re-verified against the source by `source_audit.sh`.

## 8. Independent validation
`source_audit.sh` greps each constant out of G/H/W/V and fails on any
mismatch with the compiled table. The program's `--selftest` re-checks the
engine's own `static_assert` identities. No self-approval: this is a
preliminary artifact for the coordinator and for paired independent review.

## 9. Future isolated hardware protocol (not run here)
On a rank, with the engine idle: read `/proc/self/status` VmRSS and the HIP
allocator's reported bytes before and after `hm_engine_create`,
`hm_engine_load_shards`, `hm_engine_connect_fabric`, and one 409,600-token
prefill; compare each delta to the corresponding ledger row. Requires cluster
access, which this assignment forbids.

## 10. Retention and fallback experiment
Retention: `memrecon` writes one JSON ledger plus a table per run; both are
kept. Fallback: if a constant cannot be sourced it is emitted as `UNKNOWN`
with the reason and the run is marked incomplete rather than guessed.
