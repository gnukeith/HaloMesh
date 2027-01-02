| field | kernel_cb_HmTokenEvent | H_batch_token_callback_TokenSlot_Trace | H_parked_state | spec_telemetry_v1_step | spec_telemetry_v2_mf6 | delta_v2_decisions | caller_run_decode_batch | caller_run_mixed_batch |
|---|---|---|---|---|---|---|---|---|
| ordinal/index | yes(index cumulative) | yes(relative = index-base) | no(cumulative emitted) | implicit per-step only | implicit per-step only | yes emitted/relative | - | - |
| seq/slot/step | yes | yes | yes | slot/alloc_gen | slot/alloc_gen | yes plan+KV slot step_id | - | - |
| token_id | yes | yes | last_token only | no | no | yes out_token | - | - |
| flags/EOS | yes(bit0 first/bit1 eos/bit3 prefill) | yes(0x0f) | flags parked | no | no | yes event_flags/eos_hit | - | - |
| text | optional | yes | no | no | no | no(no raw text) | - | - |
| prior history/chain | no | derived(prefix+tokens; session hash only parked) | prompt BLAKE3 state_hash | no | no | yes 128b prior chain+len | - | - |
| input token | no | no | no | no | no | yes in_token | - | - |
| abs_pos | no | derived(gen_start+idx-1) | no | no | no | yes abs_pos | - | - |
| kind/mask | no | no | no | no | no | yes kind+mask+emit | - | - |
| row layout | no | no | no | plan_rows only | plan_rows only | yes row/rows/offset/count/nslots | - | - |
| K/M/outcome/stop | no | callback count only | no | yes(K/M/reached/accepted/committed/stop/reject_depth) | yes + interrupted/prefill/observed | yes plan_flags+cell+draft_source | - | - |
| draft source | no | no | no | yes | yes | yes | - | - |
| cache pages | no | no | no | no | no | yes pages hash+used+last | - | - |
| cache pos/page | no | derived(last_pos) | processed/history_end/prefix flags | no | no | yes pages_digest/used | - | - |
| prefix attach tuple | no | matched_tokens only(cached_tokens) | scope_hash/prefix_end flag | no | no | yes scope/target/id/start/end/cuts/digest | - | - |
| sampler temp/topk/topp | no | request | no | greedy bool only | greedy bool only | yes temp/top_p/top_k bits | - | - |
| seed | no | request | no | no | no | yes seed+eos+flags | - | - |
| rank identity | rank0 only (workers cb=NULL) | no | no | rank0 | rank0 | yes rank+all3 present | - | - |
| per-rank pick (token,score) | no | no | no | no | no | yes per rank tok+score_bits, winner/rank | - | - |
| logit vector/chk | no | no | no | no | no | TierB: shard_chk/rank(+4B); TierA top1 | - | - |
| delivery counts/timing | no | yes(ttft/tok_s/completion_ids) | no | wall/draft/verify/rollback/callback/delivery | yes + observed census | delivery stays in step | - | - |
