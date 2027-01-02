# D222 REPORT — earliest comparable stock boundary + minimal decision delta

Work: `work/d222`. Core 0 / lock 0. Inputs pinned in `out/inputs.sha256`; 51 source
anchors in `out/binding.json`; matrix in `out/binding.md`. No private traces, no raw
prompt/token text in any frame (only ids + 128-bit chains). No cause is claimed.

## Answer (decision)

At cold ordinal 165 / cached 120 the earliest **existing-trace** boundary is the rank-0
`HmTokenEvent` (`seq_id, slot_index, token_id, index, flags, step_id`) that
`TokenSink::emit` builds, after `batch_token_callback` subtracts `emitted_base`
(`relative_index`), and the `TokenSlot` pushed to the SSE ring / `completion_token_ids`.
`spec_telemetry` v1/v2 only names the **step** (`step`, `S`, `plan_rows`, `K/M`,
`reached/accepted/committed`, `outcome`, `stop`, delivery): it has no token id, input
row, cache map, prefix id, sampler or logits. In the fixture 180 plain stock frames are
identical (`stock_frames_cold_first_diff = -1`), while the callback tape flips at 165/120.

Everything earlier than the callback is **not** in existing traces:
`run_decode_batch`/`run_mixed_batch` build `HmStepBatch` (pos/token/offset/kind/flags,
sp seed/eos/topk/topp, prefix via `attach_prefix_ex`), `step_plan_build` makes
`RowPlan{abs_pos,in_token,kind,flags}` + `valid = kind==0`, `ensure_pages/restore_prefix`
set `seq.pages/prefix{cuts,digest}`, `HeadProjection::prepare`/`inline_pick_batch`
merge three rank picks. `attach_prefix_ex` computes `first_diff_page` /
`system_tools_page` in H `ffi.rs` but stores neither (only `matched` -> `cached_tokens`).
Parked resume checks prompt BLAKE3 + `processed+1==history_end` + last token, not the
committed chain after prefix.

## Two candidate callers vs callbacks (bound in `binding.json`)

| item | `run_decode_batch` | `run_mixed_batch` | callback / delta |
|---|---|---|---|
| slot layout | 1 slot, `pos=last_pos`, `cnt=1`, inline token | slot0 prefill chunk + slot1.. decode, `offset=chunk+i`, ring token | delta records row/slot/offset/rows/nslots |
| decode token | `inline_tokens[i]=last_token_id` | `mixed_tokens` tail + `last_token_id` | delta `in_token` |
| mask | rows `kind=0,flags=1|2`, `valid=1` | same for decode row; prefill rows emit only last | delta `kind,row_flags,mask` |
| cache | `seq.pages`, `last_pos=gen_start+idx-1` | same | delta pages digest/used/last |
| prefix | `prefix_tokens` after attach | same + `expanded_extra` | delta scope/target/id/start/end/cuts/digest |
| sampler/EOS | `hm_engine_set_seq_sampling` full params | same | delta bits+seed+eos+flags |
| vector | local `(tok,score)` 6 B pick -> `inline_pick_batch` merge | same | TierA 3x(tok,score_bits)+winner; TierB +chk |
| callback | `s.emitted` cumulative; H subtracts base | same | delta `emitted` + binding `base` |

Fixture: decode vs mixed **contract = NO_DIVERGENCE**; layout enforced only when asked
(`layout:row_layout` at 0). Cached/resumed arm uses `emitted_base=40`, engine
`emitted=40+o`, H relative index checked; base-shift control rejects (`BINDING_MISMATCH`
or `OFF_BY_ONE`).

## Result table (fixture, 4629 checks / 0 failed)

| control | stock callback | TierA (top1 tok+score ULP) | TierB (+shard chk) |
|---|---|---|---|
| cold split 165, hidden score 37, hidden chk 11 | 165 token | **37 pick rank_score0** | **11 vector rank_chk2** |
| cached 120, cache swap 20, hidden chk 11 | 120 token | **20 cache pages_digest** | **11 vector rank_chk2** |
| same ranking, cache-only swap 0 | NO_DIVERGENCE | 0 cache pages_digest | 0 |
| hidden score only (tokens equal) | NO_DIVERGENCE | 37 pick rank_score0 | 37 |
| non-top logit drift only | NO_DIVERGENCE | **NO_DIVERGENCE (miss)** | 11 vector rank_chk2 |
| decode vs mixed caller | NO_DIVERGENCE | NO_DIVERGENCE | NO_DIVERGENCE |
| mask/kind at 5 | — | 5 input kind | — |
| prefix cut at 0 | — | 0 prefix cut | — |
| missing rank / bad rank range | — | REJECTED MISSING_RANK / RANK_RANGE | — |
| truncated at 100 | — | REJECTED TRUNCATED_OR_LENGTH | — |
| temp 0.7 vs 0 | — | REJECTED BINDING_MISMATCH | — |
| EOS at 60 | flags=2, eos_hit | equal arm NO_DIVERGENCE | — |
| tie score -> smaller token | — | winner 50 rank1 | — |
| same-arm repeat | byte-identical JSON | — | — |
| long chain 409601 (>64k ring) | — | digest moves, bounded | — |

`out/frames_cold_stock.jsonl` v1 avg 1666 B/step; `out/frames_cold_delta.jsonl` v2 avg
2259 B/step (+592 B/step (1 decision), 571 B JSON; POD `DecisionRecord` 336 B). `spec_telemetry`
maintained suite on delta tree: 108440 checks, 0 failures.

## Minimal delta (`capture_delta.patch`, 6 files, applies on f15+mf2+mf6)

New `decision_capture.hpp` + hooks:
- `TokenHistory::chain_lo/hi` updated in `spec.cpp:append` (128-bit chain over prompt+commits),
  zero on scrub. Bounded 2 u64, no ring dependence.
- `collectives.cpp::inline_pick_batch(..., PickTrace *trace=null)`: fills per-rank
  `tok[3], score_bits[3], winner, winner_rank` from the **existing** 96 B inline exchange
  (rank0 sees all 3; workers get local+peers too). Zero extra wire/GPU work.
- `forward.cpp`: `HeadProjection::prepare` copies traces keyed by `head.source[row]`;
  `greedy_verify_picks` passes trace; plain/spec emit loops build one record per emitted
  token before `sink.emit` (history chain before commit, pages fold, prefix tuple, sp,
  row/mask/layout, pick, event flags). Prefill-only rows still record with emit flags.
- `spec_telemetry.hpp`: `SpecState::dec[576]` (`kSpecBatchRows` bound), `note_decision`,
  step frame emits `"decisions":[...]`, `schema_id` -> v2 iff any decision (or mf6 census).
  Reuses `HALOMESH_SPEC_TELEMETRY` fd; **no new env switch**, no new ABI/map symbol.

Sizes/hardware capture:
- Per decision: 336 B POD / 571 B JSON; record before emit, size independent of context
  (chain O(1); pages fold up to 3200 u32 = 12.8 KiB read per emit at 409k context, ~5-10 µs
  host rank0 estimate — if hot, fold in `ensure_pages`/rollback; not measured on target).
- TierA extra wire: **0 B** (reuses 16x6 B inline picks already exchanged; pick packet
  holds `{f32 score,u16 local}`). TierB: **+4 B/rank/pick** checksum (`kPickBytes` 6→10,
  `kInlinePicks` 16→9, or one 3*rows*4 B side exchange ≤96 B for ≤8 rows).
- Rollback: revert 6 hunks; v2 frames self-describe schema per mf6 rule; stock v1 bytes
  unchanged when `note_decision` is not called (fixture stock frames v1). Telemetry off
  = one `enabled()` test per emit, no alloc/clock.

## Specific missing observation for F / D

Per ordinal emit record (compare hard fields; layout separate):
`{emitted/relative, seq, slot, engine_slot, alloc_gen, rank}`
+ input `{prior_len, prior_lo/hi, abs_pos, in_token, kind, row_flags, mask, row_index, rows, slot_index, nslots, token_offset, token_count, plan_flags, spec_cell}`
+ cache `{pages_used, page_last, pages_lo/hi}`
+ prefix `{scope, target, id, prefix_start, prefix_end, cuts[7], digest_lo/hi}`
+ sampler/EOS `{temp_bits, top_p_bits, top_k, max_tokens, eos_id, sp_flags, seed, external_source, draft_source}`
+ vector `{3x(tok, score_bits[, shard_chk]), winner, winner_rank, present}`
+ output `{out_token, event_flags, eos_hit}`.

- **F integration**: apply `capture_delta.patch` after mf2+mf6; choose either v2 `decisions[]`
  in step frame (done) or a separate `"event":"decision"` (1 line per record, same JSON);
  reader must reject v2 if it ignores `decisions` (same mf6 rule). No reader change for v1.
- **D/MD6 hardware capture**: run stock at `HALOMESH_SPEC_TELEMETRY=1` + fd, delta tree;
  minimal tape = one v2 step frame per step with `decisions[]` + existing callback
  `HmTokenEvent` (verify relative index) + request binding (prompt chain, base, prefix).
  Tape size ≈ 2.26 KB/step vs 1.67 KB/step stock at S=1 (≈+35 %); per stream/step +591 B.
  TierA sufficient for bucket-1 same-token score drift; add TierB only if vector drift at
  equal top1 must be caught. Rollback by stopping capture / reverting patch; engine output
  path untouched.

## Gaps / limits

Historical cause at 165/120 remains unknown (no real logits/trace). Fixture arithmetic is
synthetic (live rank/score/checksum ints, not GPU kernels); no HIP build. TierB
checksum is modelled + wire-sized, not wired into the HIP argmax kernel. `record` is POD
336 B with 64-bit fields (could pack to ~200 B); sampled path records seed/temp/flags but
does not duplicate per-row RNG draws. `first_diff_page/system_tools_page` loss in H
`ffi.rs` is reported but not patched here (consumer decision).

## Repro

    bash test/run.sh   # (f15 manifest, rebuild base+mf2+mf6+delta, fixture, telemetry suite, binding, hashes)

Artifacts: `PLAN.md`, `capture_delta.patch`, `src/decision_capture.hpp`,
`src/d222_fixture.cpp`, `test/bind_sources.py`, `test/run.sh`, `out/{binding.json,
binding.md,inputs.sha256,result.json,frames_cold_stock.jsonl,frames_cold_delta.jsonl,
checksums.txt}`.
