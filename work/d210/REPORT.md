# D210 handoff | native MTP one-block depth-3 cache transaction

**Retain the L3 host fixture.** The one-physical-layer MTP block repeated to depth 3 owns a separate append-only group (`domain=mtp, m=0, group=6` mini / `56` full, row `1156 B`), target owns `(domain=trunk, layer=5, group=5, row 660 B)`, and `mtp_rows == tgt_rows - 1` at every boundary. The hard part is not the 3 rows: it is (1) `r==4` needs one chain backfill row at `s+3`, (2) EOS truncates both groups at `r=first_eos+1` without processing the EOS row, and (3) a committed MTP row carries a hidden-source coordinate (anchor target-h vs chain previous-MTP-h), so an all-target-h rebuild is byte-different and must reject reuse/reseed from the ledger.

## Replay

From this directory: `sha256sum -c manifest.sha256 && bash run.sh | cmp - replay.log` (bash). Runner pins 22 inputs from `review/cycle` via `inputs.sha256`, one locked core 10 job at a time, compiles only M + `txn.cpp`, runs the 189-entry mini container (real 256-KV/128-index widths, D=64), and verifies journal + `rows.bin` with an independent Python state machine; then flips a `rows.bin` byte and a `RESULT k` field and requires both rejects.

* Full `bash run.sh` `/usr/bin/time`: **13.14 s, peak RSS 329964 KiB** incl Python generator + GCC 16.2.1 compile (fixture alone **1.49 s / 10332 KiB**). Disposable Clang 23.1.8 `-fsanitize=undefined -fno-sanitize-recover=all` gave byte-identical `journal.txt`/`rows.bin` at 2.78 s / 10856 KiB. No payload, target, network, HIP, cargo or upstream execution.
* `journal.txt` SHA256 `0e8a7b7937f58554ecfcfa1c6c8456aef17aa4684124b77c2a6eb466dcde47f5` (111739 B, 625 events); `rows.bin` SHA256 `b4857faa0ba6d55e985b5cf80b4a52e055afa94a9766cb3d0aaf30590ef92168` (333152 B, 374 records).
* `txn.cpp` `ff42e927`; `check.py` `11f2362d`; `run.sh` `b7da88aa`; `inputs.sha256` `4f6c9aaa`; `replay.log` `a7876dce`; `manifest.sha256` final.
* Negative control: flipped byte 120 of `rows.bin` -> digest reject; mutated first `RESULT k=3` to `k=2` -> emitted/length reject. Both preserved in run output (`negative-control rows+journal tamper rejected`).

## Transition law observed (journal is exact)

`PREFILL L=4`: target rows pos 0..3 (`660 B`), MTP prompt rows pos 1..3 (`1156 B`) anchored `h[p-1]` target hidden, `pending=28` emitted; invariant `mtp_len = tgt_len-1`.

Each call: draft depth 0..2 stages MTP rows `pos=s..s+2` (`s=tgt_len`; depth0 `h_in=tgt_h`, src anchor; depth1/2 `h_in=prev_next`, src chain), target verify stages rows `pos=s..s+3`. `k = first i<3 where pred[i] != proposal[i]` else 3; `out = proposals[:k]+[pred[k]]`; `r = first EOS index+1` else `k+1`.

| Case | Session | Result |
|---|---|---|
| 3 rounds s1 | 1 | r0 all k3 r4 (tgt4->8, mtp3->7, backfill pos7); r1 all (8->12/7->11); r2 decline@2 k2 r3 (12->15/11->14, discard 1 target row 660 B); FINAL 15/14 = 9900+16184 B |
| decline@0 / @1 / @2 | 2(old),3,4 | k0 r1 (5/4, discard 2 mtp rows 2312 B+3 tgt 1980 B=4292 B); k1 r2 (6/5, discard 1 mtp+2 tgt); k2 r3 (7/6, discard 1 tgt 660 B) |
| native MTP head control | 5 | head=109,102,84 vs target pred=117,66,31,77 => k0 r1; no target pre-look |
| EOS root | 7 | prefill stops at pending=28; target 4/mtp3; post-stop draft rejected |
| EOS mid-draft d2=66 | 8 | all 3 target-match, EOS at out idx1 => k3/r2; keep tgt pos4,5 + mtp pos4,5; drop staged tgt2/mtp1; pending=66 stopped; 6/5 |
| EOS bonus=77 | 9 | k3/r4; keep 4 target + 3 draft + backfill pos7; pending EOS; 8/7 |
| reseed session2 | 2=rs | replay target rows + MTP modes exact 5/4, gen2->3; old gen stale reject; new all-accepted round 5->9/4->8 exact |
| interleaved A/B | 20/21 + solos22/23 | draft A open, draft B open, commit B then A; A/B bytes equal solos at every shared pos; same-session second draft `E_CALL_BUSY`, first still commits; stale handle `E_STALE_CALL` |

**Cross-boundary count = 6** (`CROSSBOUNDARY` events: s1 r0/r1, reseeded round, EOS bonus, A, Asolo). For r=4, row `s+3` token=`d3` is built with `H2` (draft depth2 `next_hidden`) + chain src, `prev` = digest row `s+2`; target has a distinct 660-B row at same pos. Next round starts at `s+4` anchored to `tgt_h` (pos `s+3` target hidden); Python checks positions contiguous 1..mtp_len and 0..tgt_len-1.

**Recompute** (`RECOMPUTE`, 12/12 exact `tgt_ok=mtp_ok=1`): fresh target replay from `target_tokens` and MTP replay pos1.. using row `src` ledger (`anchor` => target `h[p-1]`, `chain` => previous MTP `next_hidden`) matched every row/key/coord/bytes/digest. Rival **all-anchor** replay differed on every committed chain row: s1 `8` rows, decline1 `1`, decline2 `2`, reseed+round `3`, A `5`, EOS bonus `3`; decline0/native/EOS-root have only anchor rows (`0`). Knob flips `prev_hidden=post_norm` and `moe_down_src=pre_attn_y` changed the same counts (8 on s1), so both are live policy coordinates, not constants.

**Actual shape-bound bytes** (`SPEC`, from P/params + Flash header shapes, matches `sizeof` static_asserts):
`KV=1*256=256, IDX=8*128->one projected key 128, 128-lane FP32 scale=4`: target `2*(256+2*4)+(128+4)=660`; MTP `2*256*2+132=1156`. Per round staged `verify=4*660=2640`, `draft=3*1156=3468`, `backfill=1156`; row/replay pool 374 records (333152 B). Alignment/padding above 132-B block granularity is not assumed.

## Negative matrix (30/30 reject, `NEG ok=1`)

*Key coords*: model, epoch, session, slot, domain, layer, group, variant, bytes, pos; *state*: token, hidden_source, hidden_words, prev_digest/prompt seed; *bytes*: one byte diff + stale digest; *group/reuse*: `stale_shared_group_alias` (target group key at MTP pos -> `E_KEY_domain`), `stale_shared_group_pos`, `stale_shared_group_target_pos` (`E_KEY_group`), `stale_group_gen_after_reseed` (`E_STALE_GEN`), `reuse_discarded_draft_pos`; *EOS*: root/draft/bonus post-draft (`E_EOS_STOPPED`); *calls*: same-session busy, stale handle after commit, cross-session row; *availability*: `mtp_availability_not_inferred` (`E_MTP_DISABLED` with params mtp declared but explicit flag off); `cache_write_pos_gap`.

## Known declarations / operators vs cache-policy assumptions

**Known/pinned (L1 declarations + D196/a148 L3)**:
* `P/params.json 77-98`: mtp n_layers=1 depth=3, nope, megatron, is_moe, dsa topk2048 8x128 topk match_nope, `sharing:null`, `fp8_indexer:true`, `fp8_kv_cache:false`; target `dsa.topk=2048, n_heads=8, head_dim=128, fp8_kv_cache:true`; dim 5632/n_heads32/n_kv1/head256, norm_eps 1e-5.
* M `hm_ml5_loader.cpp 499-583`: MTP layer group `groups.size()+m` (mini 6, full 56), binding `layer=kNone`, `mtp_linear` row split D rows (mini22/21/21, real1878/1877/1877), experts 171/171/170 whole; no shortcut/residual ops on MTP; `layers.5` target `*E` group 5. `official-model.txt 472-474, 763-768, 828-831`: target hidden = stored normed readout; `276-279,1234-1235` drop `mtp_` (2 occurrences); no MTP body.
* D196 `mtp.cpp 54-210`: exact `[norm_e(tok), norm_h(h)] -> mtp_linear`; `target_read_norm` factor/mix/var/fp64-rsqrt/single bf16; `mtp_norm` is head norm after block; D196 row `2*256 bf16+132=1156`; a148 `star.cpp 154-182` 132-B FP8 block encode/at (`amax/448`, RNE) and 3-rank wo col fold. `mtp_linear.weight` real BF16 `[5632,11264]` =126877696 B.

**Operator assumptions (knobbed, `KNOBS` line)**:
* DSA: BF16 projection dot ordered fp32 -> bf16; index `norm_affine` eps1e-6, 8x128 query blocks, one 128 key, score `sum_h max(0,dot(q_h,key)*?)*w[h]/32`, stable descending tie lower pos, topk2048 all selected mini, softmax fp64 exp->fp32, weighted V ordered fp32 -> bf16, wo rank partials ordered fp32 one bf16 cast.
* Residual: target 3 streams start `embed(tok)` each pos; wide `write=bf16(2*sigmoid)`/`retain=bf16(1-0.1*sigmoid(-))`, one fp32 addcmul -> bf16; target shortcut MoE read from pre-attn streams (official 436-443); target hidden final `readout read_logit + norm.weight`; MTP plain width-1 BF16 add; depth `prev_hidden` default pre-`mtp_norm` block output (post-norm knob), `mtp_norm` only before shared head.
* MoE: NORMALIZED_SIGMOID top3 tie id, `w=sig/sum*3.16`; MTP down-proj source default `ffn_norm` output (pre-attn `y` knob; target uses official shortcut); latent down col-split rank fold -> BF16; latent RMSNorm eps1e-5; MXFP4 low nibble first, E2M1 `{0,.5,1,1.5,2,3,4,6}`, E8M0 `2^(u-127)` reject 255; clamped squared relu [0,16]; shared w1 row/ w2 col fold.
* Cache row crate: 5x132 packed target=660; raw BF16 K/V +132 index=1156; no 660/1156 alignment padding; `idx_keys=1`.

**Cache transaction policy (deliver to E)**:
* Group handle: `{model,epoch,session,slot,domain,layer/group,variant,row_bytes}` immutable; `gen` bumps every commit/rollback/reseed. `RowKey` above + `StateCoord{token, source∈{anchor,chain,target}, exact D hidden words, prev row digest}`. Lookup/reuse validates every key field, exact state words/source, bytes equality and digest; no overwrite/alias.
* Invariant: target rows `0..tgt_len-1`, MTP rows `1..mtp_len`, `mtp_len=tgt_len-1`; `emitted = target_tokens[L..] + [pending]`; `pending` sampled from `tgt_h` at pos `tgt_len`.
* `begin_draft`: snapshot `{call,gen,s,tgt_len,mtp_len,pending}`; stage 3 MTP rows. `verify_commit`: stage 4 target rows; compute k/r/EOS; commit target rows `s..s+r-1`; MTP keep first `min(r,3)` staged + backfill `s+3` iff `r==4` (chain `H2+d3`); pending=`out[r-1]`; `tgt_h=hs[r-1]`; append emitted `out[:r]`; gen++. Discard later rows; no partial commit on reject. `reseed`: replay target from `target_tokens`, MTP from row `src` ledger; new gen; old handles stale. `stopped`: any draft/commit rejected until new request/reseed.
* `mtp_enabled` is an explicit input (not inferred from `mtp.n_layers/depth`); default off rejects `E_MTP_DISABLED`.

## Disproof, gaps, cost, next E test

* **Disproof**: accept any of 30 coordinate/state/byte edits, or replay != incremental, or rival_diff==0, or bytes !=660/1156 from spec, or EOS commit includes pending row, or interleave != solo, or tampered rows/journal pass. All failed to break fixture; exact negative outputs in `replay.log` / verifier asserts.
* **Uncertainty / gaps**: native DSA kernel scale/tie/softmax order, MoE down source + prev_hidden norm order, BF16 vs fp32 residual carry, MXFP4 nibble/E8M0/255 and clamp semantics, actual row alignment, router bias/scale order, target wide gates exact `addcmul` backend are still assumptions; our forced-pattern proposals use target causal probe to exercise k=0..3, native-head control is causal only (k0). No native parity, full-size dense/HMNL/D5, hardware launch/time, or MTP-availability claim. `RESULT` k/r law verified for all 15 commits; prompt L=4; max pos15 << topk2048 so no eviction boundary here (a148 covers 2048/2049).
* **Cost**: one commit writes 4*660+3*1156 (+1156 backfill when r=4) = 6008/7164 staged/kept max; host CPU fixture 1.49 s isolated; join weights 126877696 B + head 2952790016 B per sequential draft token remain D196 costs.
* **Next named test for E**: swap the `cfg` DSA/MoE body in `txn.cpp` for the native/e224 block and replay the same s1 (all/all/decline2), decline1, EOS-bonus and reseed journals; compare row bytes/digests and check `r==4` backfill + EOS trim stay invariant. Then add aligned-row `1156+pad` variant to hit actual cache writer, and measure cold/warm prefix TTL only after native parity.

Evidence level: **L3 host transaction + L1 declarations**; paired review with coordinator.
