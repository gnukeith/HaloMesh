# D119 REPORT — Y09 explicit tail rank agreement

## Result

Fixed the Y09 tail rank agreement against `cycle/pinned/y09/candidate`:

- Replaced the 32-bit `plan_digest` summary with an explicit `TailStepPlan` carrying `bs` (`uint32_t`) and all 16 exact `target_k` bytes.
- Every tail agreement now sends `status + TailStepPlan + active_mask + toks[16]`: `4 + 20 + 4 + 64 = 92` bytes, within the 96-byte RDMA inline limit.
- Each rank compares its local plan against both peers before adopting the owner's payload. A disagreement on any rank causes every rank to return `HM_ENGINE_E_PROTOCOL`; allowed-to-differ owner decisions (`active_mask`, `toks`) still come from the step owner.
- Preserved error precedence: transport error, then sorted lowest non-OK status across all three ranks, then plan disagreement, then owner-link validation/propagation.
- Folded the pass-1 agreement validation (`agreed_k[b]` range vs local slot count) into the existing slot-0 status instead of returning locally before peers enter the tail exchange.
- Added distinct preflight bit `1u << 6` in `fabric_preflight_mode` so mixed prior/new binaries fail at the connect preflight barrier with `HM_ENGINE_E_PROTOCOL`.
- No new collective round, allocation, or synchronization on the accepted path: one inline exchange at each existing agreement point.

Artifacts (all under `work/d119/`):

| Artifact | SHA-256 |
|---|---|
| `d119_plan_agreement.patch` (259 lines, `-p1`, applies with `--fuzz=0`) | `3d9b9fecfd78fb2cf3cf695195ad4b558802c9a46ad070f7b5874a8fed6b812f` |
| `d119_plan_agree_host_test.cpp` | `89fcc114c177b5d64617368dbc7c297507cf0754940caed3821c4f40ac7f7d16` |
| `d119_extract_prod.sh` | `45e81f3dc7e6ee0f3cfc195cad4c9976a73fc7d122df78fead6e3b2e39b9ebc6` |
| `d119_earlier_mismatch_probe.cpp` | `21b5eb53d4af467c92a86fa5369450bb77d91675e24c5833ae5c7d643662df72` |
| `d119_run.sh` | `6b6d55d89e3b26732acac41495f0e8acaf25e9dacbf345dbafee64f0290e71db` |
| `PLAN.md` | `a9979378f87f64ea19647c39d988f6d8ca423ab2eebc153d0787450654d3f642` |

Patched production source hashes (from the patched copy applied by `d119_run.sh`):

| File | Original candidate SHA-256 | Patched SHA-256 |
|---|---|---|
| `runtime/src/dspine2.cpp` | `d92cb7b27d7f412c78ba0f042fd458e6ed2e0310b6ec1c2fbda5b137cdcda00d` | `a84a0d4b65d324265a9698103240f0147b73a8c244021c53d0a88b6f1e483c1e` |
| `runtime/src/runtime_internal.hpp` | `9510881724aec1c9b4065555d75a4fd4f1d4e662c7432c9dbec80454208ad162` | `8f67915795eed41c8fadef4e8ef0ff1478e341510afca76aea07b7d6c740ced1` |
| `runtime/src/dspine2_tail_live.hpp` | `bf512fb97890c35cc696fefcf5f2f638b5d221e459613975a5726d7d51cb5740` | `133bfb999c80d7a80c36484cda6d278b6a9344ec01f9083789fb9c46a6b95eb9` |
| `runtime/src/engine.cpp` | `eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8` | `6731592c84cd8e27dfc0f9f7a91bfa9ab9a990da6bc18e5c58001d36f82f039c` |

## Reproduction and verification

Run with the pinned candidate root passed as argument (no absolute paths embedded in artifacts):

```sh
sh d119_run.sh <pinned-y09-candidate-root>
```

The driver copies the candidate under `work/d119/scratch.*`, applies
`patch -p1 --batch --forward --fuzz=0 < d119_plan_agreement.patch`, runs
`d119_extract_prod.sh` to extract the exact production bodies/layout/status enum/inline limit from the patched tree, compiles with

```sh
g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
    -I <patched>/runtime/src -I <build> d119_plan_agree_host_test.cpp -o d119_plan_agree_host_test
g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
    d119_earlier_mismatch_probe.cpp -o d119_earlier_mismatch_probe
```

and runs both under `taskset -c 8`, `ulimit -f 16384`, `ulimit -v 819200` (one job).

Observed after the final patch:

```
patching file runtime/src/dspine2.cpp
patching file runtime/src/runtime_internal.hpp
patching file runtime/src/dspine2_tail_live.hpp
patching file runtime/src/engine.cpp
mismatch matrix: 306 rank/owner/order/slot cases
d119 host test: 3038 checks, 0 failures
d119 earlier-mismatch probe: 9 checks, 0 failures
```

Additional fail-closed control: running `d119_extract_prod.sh` against the unpatched candidate exits 1 with `obsolete plan_digest remains in production tail`; extraction also fails if preflight bit 6, either `sizeof(TailStepPlan)` call, both plan-population sites, the pass-1 fold, or exactly-one `exchange_inline` call in the helper is absent.

## Production-bound host test coverage

The test compiles:

- the exact patched `dspine2_agree_error_and_payload` and `fabric_preflight_mode` function bodies extracted from `runtime/src/dspine2.cpp` and `runtime/src/engine.cpp`;
- the exact `TailStepPlan`/`StepAgree` layout static assertions and `hm_engine_status_t` enum values from the patched tree;
- the actual patched `dspine2_tail_live.hpp` plan builders.

Coverage results:

- Layout: `TailStepPlan` = 20 bytes (`bs` + 16 `target_k`), `StepAgree` = 88 bytes, status + payload = 92 bytes <= 96.
- Peer order: both link orders (reversed/non-reversed) for every rank and every owner rank 0/1/2.
- Accepted path: all ranks return `HM_ENGINE_OK`, perform exactly one inline exchange per rank, and adopt the owner's `active_mask`/tokens even when local owner decisions differ; tested across all `bs` 1..16 and varied exact 16-byte `target_k`.
- Mismatch matrix: 306 cases over changed rank 0/1/2, owner rank 0/1/2, both peer orders, `bs` mismatch, and every `target_k` slot 0..15 (including bytes beyond `bs`), all returning protocol on all three ranks. Includes non-owner-pair mismatches where owner matches one peer, and the all-distinct three-plan case.
- Negative control: modeled old owner-only comparison returns 2 OK / 1 protocol on the same plan set; new all-peer comparison returns protocol on all 3.
- Error ordering: single-rank errors on each rank/owner/order propagate identically; mixed status codes return the lowest non-OK enum before any plan-mismatch protocol result; transport failure and disconnected paths checked.
- Preconditions/branches: invalid `owner_rank`, `plan_bytes > payload_bytes`, >96-byte message, null payloads, invalid owner link, `plan_bytes == 0` pass-1 owner-only adoption (16-byte target_k), and one-exchange accepted path.

## Earlier decision mismatch investigation

1. **Pass-1 validation asymmetry (fixed here).** `dspine2.cpp` previously returned `HM_ENGINE_E_PROTOCOL` locally when rank-0's adopted `agreed_k[b]` exceeded the local `batch.slots[b].count`. If counts diverged, that rank exited before the slot-0 exchange while peers entered it. The patch carries this status into the existing slot-0 agreement; the probe's old-early-return control is asymmetric, the folded control is symmetric.
2. **Earlier `bs`/metadata and collectives (remaining blocker).** `rows = batch.rows() = bs * kDspine2Rows` sizes entry/backbone collectives before the tail exchange (`dspine2.cpp:1549` and earlier). `Dspine2Batch` is built locally in `run_drafts_budgeted` (`spec.cpp:1431`) from local draft requests; with `suffix_limit == 0`, `propose_batch`/`plan_drafts` (`spec.cpp:1203`, `forward.cpp:3036`) computes drafts before the next broadcast plan, with input from rank-local requests/emitted tokens. If `bs` or batch counts diverge before `dspine2_draft_batch`, earlier collectives can already desynchronize and the new tail exchange cannot repair that. The exchange proves exact `bs`/`target_k` only once all ranks reach it.
3. **Deferred offer guard (remaining blocker).** With suffix offers, `resolve_drafts` (`spec.cpp:1253`) checks `slot.token_count - 1 > s->offer.count` locally before running drafts and before the tail exchange; offers were produced by local `plan_drafts` at the prior step. The probe models offer counts `{4,3,4}` against plan need `4`: one rank returns protocol early while two proceed. Identical offers in the model are symmetric.
4. **`finish_hybrid` local pre-exchange guard (remaining blocker).** `dspine2.cpp:489` returns `HM_ENGINE_E_PROTOCOL` for local `seq.pending_draft_count > batch.slots[b].count` before its own inline exchange; the probe models `{3,3,3}` pending vs local counts `{8,2,8}` and shows the same one-rank-early-exit shape. Its exchange does compare all peers' ext_lens/digests, but only after these local checks.
5. **`compact_cand`/`live_rows` not in the 92-byte plan (remaining assumption/blocker).** Live compaction also depends on `compact_cand` (`rdma_zero_copy`, `!pipe`, `bs`, `k_cand`, payload cap, head rows/offset; `dspine2.cpp:1969`) and compile-time `kLiveRows`. `rdma_zero_copy`, `suffix_limit`, `dspine2_k`, and related options are in the readiness signature (`engine.cpp:1230-1247`); `e.pipe` is transient during dual prefill and null during drafting; head geometry is fixed by the model split. These are not carried in the 92-byte message. The host-test negative control shows identical `(bs, target_k)` yielding `m=1` with live rows vs `m=8` with full rows if the flag differs; therefore configuration/geometry parity remains a precondition.
6. **Mixed binaries.** Preflight bit 6 rejects mixed prior/new before tail; additionally new/prior inline records are 92/76 bytes and production mailbox readiness requires exact length equality, so mixed ranks cannot complete the tail exchange. The host test checks all 8 old/new assignments for both preflight modes and wire-length readiness.

No hash-collision search was performed. Exact comparison of `bs` (4 bytes) and all 16 `target_k` bytes replaces the 32-bit digest.

## Assumptions

- All ranks enter `dspine2_draft_batch` with identical `bs` and per-slot request metadata from the broadcast step plan and synchronized prior decisions; pending verification/emission paths keep tokens and sequence state in lockstep.
- `compact_cand` is identical on all ranks under readiness-checked `rdma_zero_copy`, null drafting `pipe`, fixed head shard geometry, and the now-agreed `bs`; `kLiveRows` is compiled identically and mixed binaries are rejected by preflight bit 6.
- Owner decisions (`active_mask`, `toks`, and pass-1 rank-0 `target_k`) are allowed to differ locally and are adopted from the designated owner; plan fields (`bs`, all 16 `target_k` bytes) must be equal on all ranks.
- Error precedence required: transport failure, then lowest non-OK status from the sorted three-rank status set, then plan mismatch, then owner-link/propagation validation.
- No HIP/Cargo/GPU/hardware execution is required or claimed for these host checks.

## Correctness, cost, and falsifiable 3x boundary

- Correctness: live-row kernels map dense row `d` to canonical batch row `b` for reads and dense row `r/d` for writes; the plan builders preserve ascending `b` visit order and RNG draw order. Tail plan agreement now proves exact `(bs, target_k)` before any live-row collective size or dense mapping is used. Full-bs path remains unchanged when `compact_cand == false` or `kLiveRows == false`.
- Cost: accepted path has the same number of inline exchange rounds and AllReduces as the prior candidate. Added host work is copying 20 plan bytes into the existing payload and two 20-byte `memcmp` checks per rank per existing agreement. No new device allocation or synchronization.
- End-to-end exposure is unmeasured. Let `t` be the tail's measured fraction of total step time and `f` the fraction of tail-row work removed by live compaction. Under the ideal bound speedup <= `1 / (1 - t*f)`; >=3x requires `t*f >= 2/3`. This patch is a correctness/invariant fix for that mechanism, not a claim of 3x end-to-end or tail speedup. Original full-bs (`kLiveRows=false` / `compact_cand=false`) is the exact fallback/control; strongest known qualified option remains the unmodified full-bs tail until independent hardware parity and timing measurements exist.

## Limitations and remaining blockers

- No GPU/HIP build, engine run, service, network, or cluster validation was performed; only host-g++ production-bound agreement/preflight/plan-builder tests.
[Local workflow details omitted.]
- Earlier metadata/offer/finish_hybrid guards and the omitted `compact_cand` field noted above remain potential asymmetric/divergent paths; they must be resolved or guaranteed by a stricter pre-tail plan/offer agreement before claiming live compaction is safe on every failure path.
- The prior `cycle/y09/y09_tail_diff.cpp` references the removed `plan_digest` symbol and is now stale; it was not edited (read-only input). This work replaces that digest check with the production-bound explicit-field test.
