# B5 REPORT — executable per-rank memory reconciliation

Isolated development artifact. Nothing was merged, deployed, approved or run on
[Local workflow details omitted.]
(`reference-wave8/control-plane`), H (`reference-v8/control-plane`), W
(`reference-wave8/kernels`), V (`reference-v8/kernels`). **P (public) was not
used**: the assignment forbids network access, so no primary-source research is
claimed anywhere in this report.

## 1. Decision this serves

Can one rank hold 8 private 409,600-token histories plus the rest of the
resident set at peak, and can the control plane's admission guard actually stop
the runtime KV pool from exhausting? The artifact answers both from source
arithmetic, per rank, and refuses unsupported shapes instead of producing a
plausible-looking number.

No speed claim is made anywhere. There is no baseline/candidate pair, no phase
fraction, no step-time ratio, and no additive-overlap argument in this report.

## 2. What was built

| file | role |
|---|---|
| `memrecon.cpp` | the reconciliation: exact u64 arithmetic, no floating point in any decision |
| `source_audit.py` | re-derives every compiled constant from the cited source line and fails on mismatch |
| `run.sh` | reproducible driver: build, selftest, audit, primary runs, negative controls, blocked shapes, checksums |
| `constants.tsv`, `audit.txt` | the 85 audited constants and the audit result |
| `primary.json`, `primary_cold.json`, `illustrative.json` | the three passing ledgers |
| `neg_*.json`, `blocked.txt` | the discriminating negative controls and the blocked shapes |
| `PLAN.md` | the plan written before implementation |

`memrecon` re-implements the allocation arithmetic of `workspace_layout()`
(`W runtime/src/workspace.cpp`) region by region, adds the allocations that
`WorkspaceBytes` does not contain, models the control plane's
`MemoryBudget` four-term budget, and cross-checks the result three ways: an
independent recount of the ledger, a manifest of allocations that must exist
for the shape, and a shape-derived page expectation computed without the
ledger.

## 3. Core result — per rank, 8 private 409,600-token histories, MTP drafter

KV geometry, all from source: one physical page is 113,920 B and holds 128
tokens of **all four** KV sources (2, 8, 14, 20) at once, i.e. 890 B/token,
reconciling `HM_PAGE_ROWS * HM_LATENT_BYTES == HM_PAGE_KEY_OFFSET` and
`HM_PAGE_KEY_OFFSET + HM_PAGE_ROWS * HM_KEY_BYTES == HM_KV_PAGE_BYTES`.

| term | bytes | GiB | source |
|---|---:|---:|---|
| `workspace_arena` (one `hipMalloc`, 82 padded regions, 69 non-zero) | 4,765,581,312 | 4.438 | `W runtime/src/workspace.cpp` |
| `kv_page_pool` (37,701 usable + 1 graph page) | 4,295,011,840 | 4.000 | `workspace.cpp` `size.pages`, `engine.cpp` `hipMalloc(&e.kv_pages)` |
| `rdma_pools` (4 pools x 8 slots x 83,886,080 B) | 2,684,354,560 | 2.500 | `W transport/src/rdma_fabric.cpp` `create_engine` |
| `host_staging` | 94,284,288 | 0.088 | `workspace.cpp` `size.staging` |
| `host_seq_state` (8 x 819,200 B) | 6,553,600 | 0.006 | `spec.cpp` `TokenHistory::grow`, `engine.cpp` `SeqState::pages` |
| `expert_descriptors` | 3,024,912 | 0.003 | `engine.cpp` `experts_dev`/`experts_u2_dev` |
| `host_plan_buffers` | 1,808,456 | 0.002 | `engine.cpp` `workspace_init` |
| `rdma_control_ring` + `rdma_link_scratch` + signal blocks | 307,204 | 0.000 | `rdma_fabric.cpp`, `engine.cpp` |
| **resident per rank, excluding weights** | **11,850,926,172** | **11.037** | |
| `engram_required_reserve` (headroom, not resident) | 268,435,456 | 0.250 | `runtime_internal.hpp` `kEngramReserve` |
| **resident + required reserve** | **12,119,361,628** | **11.287** | |

Weights are **not** included: `HALOMESH_BACKBONE_BYTES` and
`HALOMESH_DRAFTER_BYTES` are required operator inputs and no model payload may
be read, so the run is marked `"complete": false` and the node total is not
computed. The requirement this yields is exact and non-invented:
`node_budget >= backbone + drafter + 12,119,361,628`.

Largest arena regions (all sized for 256 sequence slots, not 8):
`window_ring` 692,060,160; `moe_grouped_scratch` 597,159,424;
`prefix_storage` 399,507,456; `attn_kv` 335,872,000; `h_bf16` + `h_bf16_b`
671,088,640; `index_logits` 268,435,456; `main_hidden` 251,658,240.

### KV pool occupancy

| component | pages |
|---|---:|
| history (8 x 3,200, private, no sharing) | 25,600 |
| generation | 0 (requested) |
| speculative transient (8 drafts/session, 2 pages each) | 16 |
| checkpoint pinned (0 extra while the owner is live) | 0 |
| cold prefill overlap | 0 |
| **total** | **25,616 of 37,701 usable** |

Derived ceilings, not assumptions: at the default 4 GiB pool the shape leaves
**193,280 generation tokens per session**; with one additional 409,600-token
cold prefill admitted concurrently that falls to **142,080** tokens per session
(`primary_cold.json`). A ninth full-size session consumes the remaining
headroom.

## 4. Actual configurations checked

* **KV is fully replicated on every rank.** `ensure_pages()` acquires pages
  from a rank-local free list (`W runtime/src/prefix.cpp` `acquire_page`), and
  `hm_step_slot_t.kv_page_cur`, `kv_tok_in_page` and `new_pages[4]` are read
  **nowhere** in the runtime (0 matches). On the Rust side they are declared,
  offset-asserted and initialised to the `u32::MAX` sentinel
  (`G src/ffi.rs:154-175,296`) and never populated. Per-rank KV bytes are
  therefore the total KV bytes, not total/3.
* **The KV pool is hard-capped at 4 GiB.** `pages = min(HM_KV_PAGE_SLOTS,
  kv_pool_bytes / HM_KV_PAGE_BYTES)` with `HM_KV_PAGE_SLOTS = 37701 =
  floor(4 GiB / 113920)`. Setting `HALOMESH_KV_POOL_BYTES` above 4 GiB is
  silently ignored.
* **The pool is a fixed allocation, not a dynamic one.** `bytes.pages` is
  allocated once in `workspace_init`, so the runtime never grows into headroom
  and never shrinks.
* **RDMA scratch is 2.5 GiB per rank.** `hm_rdma_config_default` sets
  `slots = HM_RDMA_RING_DEPTH = 8`; `engine_connect_fabric` overrides
  `max_payload_bytes` to `kRdmaMaxPayload = 4096 * 5120 * 4 = 83,886,080`
  (80 MiB, 4096-aligned). `create_engine` allocates four pools of
  `slots * stride` (tx, out, rx link 0, rx link 1).
* **Engram hot cache defaults to zero.** `HALOMESH_ENGRAM_HOT_BYTES` and
  `HALOMESH_HOT_CACHE` both default to 0, so `engram_policy` returns an empty
  policy and the tier-0 pin and tier-1 rows are 0. `kEngramReserve` (256 MiB) is
  still a required reserve: `engram_policy` refuses to spend anything until it
  has been carved out.
* **Stack difference (V/H vs W/G).** All memory-relevant kernel constants are
  byte-identical between the two stacks. V adds an opt-in Engram allgather:
  `eng_embed_all` 3,145,728 B and `eng_partial_f32` 26,214,400 B as dual-lane
  scratch, plus root-only replicated peer wkv weights
  `2 * 2 * (52,428,800 + 51,200) = 209,920,000 B`. H removes
  `HALOMESH_ADAPTIVE_MIXED_ALL`; no memory constant changes with it.

## 5. Omitted reservations (control plane vs runtime)

The control plane models exactly four terms — backbone, drafter, KV/prefix
pool 0, Engram pool 1 (`G core/src/budget.rs`). Against the runtime:

1. **The entire fixed runtime allocation set (11.037 GiB) is outside the
   model** unless an operator folds it into `HALOMESH_BACKBONE_BYTES`. Nothing
   in the code enforces that convention.
2. **The Engram pool is always zero.** `Scheduler::reserve_engram_hot_cache`
   exists but has **no production caller** (only `tests/security_and_keys.rs`).
   `HALOMESH_ENGRAM_HOT_BYTES` is passed to the runtime fabric config and never
   reserved, so `kv_limit()` overstates usable KV by the Engram hot bytes, and
   `kEngramReserve` is not represented anywhere.
3. **The fragmented tail page is unaccounted.** `insert_checkpoint_with_images`
   uses `full_blocks = tokens.len() / PAGE_TOKENS` (floor) and stores `tail_len`
   separately. The runtime allocates page-granularly, so a partially filled tail
   page is real resident memory the control plane never counts. For this shape
   409,600 is 128-aligned so the waste is 0 at insert time, but it appears as
   soon as generation starts.
4. **Accounting lags the runtime by one request lifetime.** `publish_checkpoint`
   runs in the completion callback and only when `success && use_prefix_cache`
   (`G src/http.rs:1217,1424`). While 8 requests are live the control plane
   holds `8 * 2,729,902 = 21,839,216 B` of KV while the runtime holds
   2,916,352,000 B of history pages.
5. **`kv_limit` is never clamped to `kv_pool_bytes`.** `kv_limit =
   node_budget - backbone - drafter - engram_used`, and `kv_pool_bytes` is
   passed straight to the runtime. The two limits are independent. In the
   illustrative run `control_exceeds_runtime_pool = yes` (60 GiB limit vs a
   4 GiB pool).
6. **Host per-sequence state is unaccounted**: 819,200 B per live sequence
   (token ring, suffix index, host page table).
7. **RDMA pools and rings (2.5 GiB + 303,104 B) are unaccounted.**

Per-user quota: the default is `kv_limit / 4`, and each private user needs
`CHECKPOINT_BYTES + 3,200 * 113,920 = 367,273,902 B` for its history.

## 6. Hypothesis vs rival, and what discriminates them

* **H:** the four-term budget cannot prevent runtime KV exhaustion for this
  shape, because `kv_used` lags by a request lifetime and `kv_limit` is not tied
  to `kv_pool_bytes`.
* **Rival:** an operator who folds the fixed arena, RDMA pools and Engram
  reserve into `HALOMESH_BACKBONE_BYTES` and sets `HALOMESH_KV_POOL_BYTES`
  equal to the resulting KV limit gets a correct budget by convention, and the
  publish-timing gap is harmless because the shape needs 2.9 GiB of a 4 GiB
  pool.

The rival is not refuted by this artifact and is not claimed to be wrong. What
*is* established: the failure mode is reachable and is governed by
`kv_pool_bytes`, not by `node_budget`. Run 6b (`neg_pool.json`) sets a 2 GiB
pool with the same shape and the reconciliation fails with `KV pool exhausted:
25616 live pages > 18850 usable pages (runtime returns E_CAPACITY)` while the
control plane's own limit is untouched. The condition for the rival to hold is
therefore explicit: `kv_pool_bytes` must be at least the admitted shape, and
`node_budget` must be at least `backbone + drafter + 12,119,361,628`.

## 7. Negative controls (all discriminating, all exit 1)

| injection | detected by | message |
|---|---|---|
| `drop:rdma_pools` | manifest | `missing required allocation: rdma_pools` |
| `drop:engram_required_reserve` | manifest | `missing required allocation: engram_required_reserve` |
| `drop:kv.fragmented_page` | manifest | `missing required allocation: kv.fragmented_page` |
| `drop:kv.speculative_transient` | manifest | `missing required allocation: kv.speculative_transient` |
| `drop:arena.h_bf16` | arena itemisation | `regions sum 4430036992 vs workspace_arena 4765581312` |
| `mix-prefix-shared` (409,600 shared) | shape expectation | `history pages 3200 != private-history expectation 25600` + `kv page subtotal mismatch: 3216 vs 25616` |
| pool smaller than the shape | capacity | `KV pool exhausted: 25616 live pages > 18850 usable pages` |

The `mix-prefix-shared` control is the "mix full vs prefix-shared counts" fault:
history pages are counted once for a shared prefix while generation and
speculative pages stay full per session. The checker derives the expected
history pages from the shape alone, so the mixture cannot hide.

The clean runs pass all checks (`primary exit=0`, `cold exit=0`,
`illustrative exit=0`), so the controls discriminate rather than always fail.

## 8. Unsupported shapes explicitly blocked (all exit 2, no reconciliation)

`sessions 300`; `input-tokens 409601` (prefix target must be a multiple of 128,
and the control plane would floor away the tail page); `ranks 2`; 
`max-context-tokens 262144` with a 409,600-token input; `input-tokens 1048577`;
`spec-drafts 600`; `spec-drafts 100` (8 x 100 exceeds `kSpecMaxDrafts` and
8 x 101 exceeds `kSpecBatchRows`); `kv-pool-bytes 1000`;
`prefix-shared-tokens 409600` (the assignment requires private histories).

## 9. Verification performed

* `memrecon --selftest`: 0 failures. It re-checks the engine's own identities
  (page layout, `HM_KV_PAGE_SLOTS == floor(4 GiB / page)`, 890 B/token,
  `kSpecSnapBytes <= 25 MiB`, Engram chunk fits `tmp_f32` and one RDMA
  payload, `DecodeSchedule<16/64>` sizes, `tile_capacity(4096,384) == 1152`,
  and the three MoE scratch sizes).
* `source_audit.py`: **85 constants, 81 verified by evaluating the cited
  definition, 4 verified by an independent `static_assert` in the same file, 0
  unverified, 0 mismatches.** This is what makes the numbers above source
  facts rather than recollection.
* Cross-checks on the emitted ledger: the 69 non-zero arena regions sum exactly
  to `workspace_arena` (4,765,581,312), and the resident terms sum exactly to
  the reported resident total.

## 10. Evidence level and limitations

**L1 (exact arithmetic from source constants)** for every number in sections 3
and 4. **L2** for the workspace model: `memrecon` reproduces the arithmetic of
`workspace_layout()`, it does not run the allocator. No L3: nothing was run
against the real engine, no HIP, no hardware, no device.

Not verified, and not claimed:

* Weights: `backbone` and `drafter` are operator inputs; the node total is not
  computed.
* Engram tier-0 pin rows depend on the Engram column layout, which is not in
  the assigned inputs; the term is an input bounded by
  `engram_hot_bytes - kEngramReserve`.
* `dspine2` `tail_inter` is a weight property; `kDspine2TailInter = 5120` is
  used as the default when that drafter is selected.
* HIP graph objects (`e.graphs`, `e.long_attn_graphs`) are not quantified; their
  footprint needs a device.
* Allocator fragmentation and alignment beyond the 256-byte region padding are
  not modelled.
* Whether the running allocator produces exactly these offsets is not proven
  here; the source comment states a dry run computes the same offsets and
  `workspace_init` calls `workspace_layout` twice (dry then binding).

## 11. Handoff

**To B (B01 concurrent lead).** The per-rank fixed floor for this shape is
11.037 GiB resident plus a 256 MiB required reserve, before any weight bytes.
The KV pool admits 25,616 pages for 8 sessions, leaving 193,280 generation
tokens per session at the default 4 GiB pool and 142,080 with one concurrent
full-size cold prefill. Treat 193,280 tokens per session as a hard ceiling on
generation length at the default pool, and do not use the control plane's
`kv_used` to detect exhaustion: it reads 21.8 MB while the runtime holds
2.92 GB. `work/mb5/primary.json` and `primary_cold.json` are the per-term
ledgers to consume.

**To the coordinator.** Seven omitted reservations (section 5), one dead ABI
path (`kv_page_cur` / `kv_tok_in_page` / `new_pages` are sentinel-only and
unread by the runtime, which is *why* KV is replicated per rank), and one silent
cap (`HALOMESH_KV_POOL_BYTES` above 4 GiB is ignored). The smallest next
implementation, in the control plane only: clamp `kv_limit` to `kv_pool_bytes`,
reserve `ceil(tokens/128) * 113,920` at admission instead of `floor` at
publish, and reserve `engram_hot_bytes` plus `kEngramReserve` in pool 1. None of
these changes any engine behaviour; they make admission fail closed before the
runtime returns `HM_ENGINE_E_CAPACITY`. This is preliminary work for paired
independent review under `review policy`; it confers no approval.

## 12. Reproduce

```
bash work/mb5/run.sh          # from the worktree root
```

which is equivalent to, in order: `g++ -std=c++20 -O2 -Wall -Wextra -o memrecon
memrecon.cpp`; `./memrecon --selftest`; `./memrecon --constants >
constants.tsv`; `python3 source_audit.py constants.tsv`; then the runs in
`run.sh`. Every compile and compute step is serialized as
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4
COMMAND`, with `ulimit -c 0`, `ulimit -f 16384`, `PYTHONDONTWRITEBYTECODE=1`
and `TMPDIR` set to the output folder. Peak RSS of the whole pipeline is a few
MiB, well inside the 650 MiB ceiling.

Checksums are in `SHA256SUMS.txt` (regenerated by step 13 of `run.sh`).
