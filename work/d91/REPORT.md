# E06 independent review report

## Verdict

E06's byte inventory and its own verifier reproduce exactly from the supplied metadata, and its arithmetic is internally consistent. The review still rejects calling the result physically feasible, a valid traffic lower bound, or runtime-ready.

The strongest refutations are:

1. E06's placement-independent "floor" uses the expected number of distinct routed experts under uniform routing. It is neither a lower bound nor a worst-case bound. The minimum routing case is 41.744 GB total versus E06's 70.878 GB floor, and the worst distinct-expert case is 73.914 GB. On the E06 winner, worst-case routing raises the max rank step from 23.967 GB to 24.939 GB; on the E06 EP layout it raises the max rank step from 26.811 GB to 51.380 GB.
2. E06 charges the single repeated MTP layer's non-expert weights, MTP glue and shared LM head once while charging three draft rows. The published model has `mtp.n_layers = 1`, `mtp.depth = 3`, one repeated MTP layer, and the target's shared LM head. Repeating that layer for three drafts adds at least 1.064 GB of MTP trunk/glue reads on rank 1 and 8.858 GB of LM-head reads on rank 2, before sequential expert and verification corrections. The MTP-corrected max rank becomes rank 2 at 32.218 GB, 34.4% above E06's 23.967 GB.
3. E06 never charges the target verification pass for the three drafted tokens. A 3-draft speculative round has 32 target query rows, not 8. That adds 6.488/3.893/5.190 GB of indexer traffic per rank plus 24.938/23.020/21.101 GB of expected expert traffic per rank. The resulting round proxy is 55.523/51.964/58.614 GB per rank. Whether E06 meant a speculative round or one accepted token is undefined; in either case its per-step number is not a valid per-emitted-token bound.
4. E06's max-rank step is a throughput model for three concurrently busy stages, not a per-session latency or progress model. One 8-session batch has a serial path of 70.878 GB versus its 23.967 GB max-rank claim. Filling three stages with `[3,3,2]` microbatches re-reads stage weights and raises the bottleneck proxy to 47.657 GB (1.99x); `[4,4]` gives 35.635 GB (1.49x). It also undercounts the serial MTP dependency chain (4 hops claimed versus at least 10 required for a target pass plus three draft depths with shared LM-head sampling on rank 2).
5. The memory result is conditional, not physically established. E06 counts weights, active state and a guessed 9.461 GiB activation scratch, but no host/pinned workspace, RDMA pools, logit/selection buffers, top-k index buffer, graph scratch, vision scratch, usable-RAM reserve, or snapshot storage. Its own sensitivity check flips to infeasible at `gather_workspace_tokens = 32768` (rank 0 peak 132.222 GiB, V7 failure). The E06 "legal" TP=3 layout peaks at 123.819 GiB on rank 0, retains only 1.556 GiB after explicit missing items, and reaches 130.466 GiB once a current-runtime-scale non-KV device arena is included. The pipeline winner reaches 115.415 GiB on rank 0 with those omissions and 125.652 GiB if one 409,600-token target snapshot per session is retained in rank 0's state, leaving almost no reserve for OS, driver, allocator and ML5-specific scratch.
6. Current `reference-v8/kernels` runtime support is absent. It hardcodes DeepSeek-V4.1-Flash-1214 geometry (`kHidden=5120`, `kVocab=129280`, `kLayers=40`, `kHeads=64`, `kHeadDim=512`, `kExperts=384`, `kTopK=6`, three MTP layers), while ML5 has hidden 5,632, vocab 262,144, 52 blocks, 512 experts with top-10 routing, one repeated MTP layer at depth 3, GDP linear-attention, DSA sparse MQA with a separate indexer, and three wide-residual streams. There is no ML5 loader, GDP kernel path, DSA indexer path, 512-expert top-10 path, or native packed-MXFP4 layout path in the supplied runtime.

All throughput and cycle statements in this report are hypothetical byte-accounting projections. No hardware timing, weight payload, target run, or deployment was performed.

## Scope and method

Allowed inputs used: `cycle/public/params.json`, `cycle/public/consolidated.safetensors.index.json`, the `cycle/public/*.txt` extracts, `cycle/e06/*`, and `reference-v8/kernels/*`. No weight payload, no `public/flash/*.bin` header file, no other cycle directory, no network, no device, and no shared input was written.

The reviewer reconstructed every tensor's dtype, shape and byte count from the published index names, `params.json`, and public architecture text (`work/d91/ml5_meta.py`, `work/d91/independent_inventory.py`). The reconstruction sums to exactly `258,257,436,246` bytes, matching `metadata.total_size`, and passes E06's inventory/build checks using a `read_headers` monkeypatch (`work/d91/run_e06_controls.py`). E06's `test_e06.py` could not run unmodified because its `read_headers()` opens `public/flash/*.bin`; that path is outside the reviewer's allowed inputs. All E06 own controls pass against the metadata-only reconstruction.

## Independent native inventory

Source hashes:

| Input | SHA-256 |
|---|---|
| `brief.md` | `190ce806f8e78e5a86106e0baa5f017d893f2aef874fb41b0f2b59e9b4b03681` |
| `params.json` | `3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65` |
| `consolidated.safetensors.index.json` | `54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f` |

Exact totals from 77,432 indexed tensors in 13 shards:

| Class | Bytes | GiB |
|---|---:|---:|
| Base routed experts, 36 MoE blocks | 215,620,780,032 | 200.8125 |
| Embeddings plus untied LM head | 5,905,580,032 | 5.5000 |
| Shared experts | 5,813,305,344 | 5.4141 |
| GDP mixers, 40 blocks | 15,075,948,800 | 14.0405 |
| DSA attention plus indexers, 12 blocks | 2,440,869,888 | 2.2732 |
| Dense FFN, 4 blocks | 2,030,043,136 | 1.8906 |
| MoE latent projections and gates | 1,453,510,656 | 1.3537 |
| MTP routed experts, 1 block | 5,989,466,112 | 5.5781 |
| MTP non-expert payload | 532,195,840 | 0.4956 |
| Vision tower | 3,394,281,472 | 3.1610 |
| Residual logits, norms, router biases | small | <0.01 |

The checkpoint byte sum also pins the stored precision of small tensors: the first-order FP32 assumption exceeded `metadata.total_size` by exactly 8,278 bytes, equal to `80 * 40 * 2` bytes for GDP `A_log`/`dt_bias` and `313 * 3 * 2` bytes for connection/readout logits. Stored checkpoint values for those are 2-byte elements; public runtime code promotes them to FP32. Router biases remain 4-byte FP32. Any memory model must count the promoted runtime buffers if it counts the stored bytes separately.

Structural facts: 40 GDP mixers, 12 sparse-MQA mixers, 36 MoE blocks, 4 dense-FFN blocks, 12 mixer-only blocks; 512 experts per MoE block, 10 active plus one shared; one MTP DSA+MoE block repeated to depth 3. Continuous 3-way weight lower bound before state and workspace: `ceil(258,257,436,246 / 3) = 86,085,812,082` bytes, or `80.17366 GiB` per rank.

Major dimensions are not 3-way divisible: 512 experts mod 3 = 2; vocab 262,144 has 8,192 32-row blocks, mod 3 = 2; hidden 5,632 has 44 128-blocks, mod 3 = 2; shared-expert intermediate 7,168 has 56 128-blocks, mod 3 = 2; dense intermediate 22,528 has 176 128-blocks, mod 3 = 2; DSA has 32 query heads, mod 3 = 2; GDP has 40 heads, mod 3 = 1. E06's ragged splitting and its rejection of naive equal splits are correct in that narrow arithmetic sense.

## What E06 claims, reproduced

Using E06's untouched solver/layout/verifier with the metadata-only inventory:

| E06 layout | E06 legal | Peak GiB (rank 0/1/2) | Max step GB | Serial hops | Link total KiB/token |
|---|---|---:|---:|---:|---:|
| Pipeline `[19,34]`, MTP rank 1 (winner) | yes | 108.222 / 102.359 / 90.535 | 23.967 | 4 | 132.0 |
| Pipeline, streamed embedding | yes | 108.222 / 99.609 / 90.535 | 23.967 | 5 | 165.0 |
| Pipeline, MTP rank 2 | yes | 108.222 / 90.007 / 102.886 | 27.483 | 2 | 66.0 |
| EP, trunk pipelined, MTP rank 2 | yes | 105.015 / 92.378 / 104.477 | 26.811 | 76 | 4,506 |
| TP=3 aligned ragged | yes | 123.819 / 123.466 / 119.569 | 52.165 | 168 | 14,783 |
| EP, trunk replicated | no (V7) | over 128 GiB | n/a | n/a | n/a |

E06's winner per-rank step detail is:

| Rank | Trunk GB | Experts GB | Indexer GB | KV GB | GDP GB | Total GB |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 10.310 | 11.273 | 2.163 | 0.043 | 0.178 | 23.967 |
| 1 | 8.088 | 12.649 | 2.595 | 0.076 | 0.142 | 23.551 |
| 2 | 11.902 | 9.539 | 1.730 | 0.035 | 0.154 | 23.360 |

E06's placement-independent floor is 70.878 GB total, or 23.626 GB per rank. Its winner max is 23.967 GB, so the reported byte-efficiency is about 98.6%. That number is byte balance under E06's expected-routing assumption, not bandwidth or cycle utilization.

## Blocking findings

### B1. The "floor" is expected routing, not a lower bound and not a worst-case bound

E06 defines `expected_distinct(n, draws) = n * (1 - (1 - 1/n)**draws)` (`e06_solver.py:101-103`) and uses it in `step_cost()` (`e06_solver.py:233-236`), `floor_bytes()` (`e06_solver.py:304-331`), and `block_cost_table()` (`e06_solver.py:354-366`). For target MoE blocks, E06 uses 8 sessions times top-10 = 80 draws; for the MTP block it uses 24 draft rows times top-10 = 240 draws. Expected distinct counts are 74.130 and 191.745, respectively.

Countercheck arithmetic (`work/d91/countercheck_e06.py`, section 1):

| Quantity | E06 value | Countercheck |
|---|---:|---:|
| Floor total, all MoE expert component | 33.462 GB | expected case |
| Minimum possible distinct experts (all 8 rows share one top-10 set) | n/a | 4.328 GB; total 41.744 GB |
| Worst distinct experts (80 target rows, 240 MTP rows) | n/a | 36.498 GB; total 73.914 GB |
| E06 winner max rank step | 23.967 GB | 24.939 GB at worst-case routing |
| E06 EP trunk-pipelined max rank step | 26.811 GB | 51.380 GB at worst-case routing |

Calling the expected-distinct quantity a "lower bound" is false: it exceeds a valid minimum by 29.13 GB total, and it understates the worst case by 3.04 GB total. On EP, where a rank owns 171 or 170 of the 512 experts, worst-case routing can send all 80 target draws to 80 distinct experts owned by one rank (and all 171 owned experts can be touched across three MTP draft passes), raising a rank from 26.811 GB to 51.380 GB. The E06 test at `test_e06.py:166-182` only checks that max rank exceeds the expected floor and that `expected_distinct` is monotone and bounded; it does not test either extremal routing case.

The target MoE blocks in the E06 winner are whole-block owned by one rank, so worst-case routing shifts the expert component by +0.893/+1.388/+0.755 GB for ranks 0/1/2. That is smaller than EP's refutation, but it still refutes any claim that 23.967 GB is a worst-case rank bound.

### B2. MTP depth 3 is charged as one trunk pass plus three draft rows, not a repeated layer

Published facts: `params.json:77-79` sets `mtp.n_layers=1` and `mtp.depth=3`; `reference-readme.txt:55,182,199,215` specifies 3-token MTP with `num_speculative_tokens: 3`; `sglang-mistral_large_5.txt:434-435` describes `MistralLarge5MTP` as a "Single repeated MTP layer with sparse MQA attention and its own indexer", and `sglang-mistral_large_5.txt:478-498` shows every MTP forward needs the target's `lm_head` and calls `mtp_logits(..., self.lm_head, ...)`. `sglang-mistral_large_5.txt:503-509` shares the target embedding and LM head with the drafter.

E06 `step_cost()` counts MTP block trunk and all non-expert tensors once (`e06_solver.py:210-221, 230-231`), counts MTP globals (`mtp_linear`, `mtp_norm*`) once (`e06_solver.py:212-215, 223-231`), and counts `output.weight` once (`e06_solver.py:210-215`, owner rank 2 in `e06_layouts.py:105-114`). Yet it charges MTP expert draws for `toks = sessions * draft = 24` rows (`e06_solver.py:225-236`) and indexer/KV for `24` MTP query rows (`e06_solver.py:238-240`). That is neither a one-pass batch nor a three-pass sequential execution.

Countercheck deltas (section 2):

- MTP block non-expert bytes: `405,284,352` bytes. MTP glue (`mtp_linear.weight` plus three norms): `126,911,488` bytes. Repeating the layer for depth 3 requires two additional reads: `1.064 GB` on the MTP owner rank.
- Shared LM head `output.weight`: `2,952,790,016` bytes. One target verification head pass plus one head pass per draft depth is four reads total. E06 counts one; the missing three reads are `8.858 GB` on rank 2.
- MTP expert expected distinct reads: E06 charges one 240-draw batch at `191.745` distinct experts round to `2.243 GB`. Three sequential 80-draw passes have expected `3 * 74.130 = 222.390` distinct-expert reads, or `2.602 GB`, and a worst-case pass sequence can touch 240 distinct experts (`2.808 GB`).
- E06 winner MTP-corrected per-rank steps: `23.967 / 24.974 / 32.218 GB` instead of `23.967 / 23.551 / 23.360 GB`. The max rank changes from rank 0 to rank 2 and rises by 34.4%.

This also changes placement choices. The E06 candidate "MTP on rank 2" avoids the rank 1 to rank 2 LM-head round trips because MTP and the output head are co-located, but E06 rejected it only because its byte table put all MTP weight reads on rank 2 in one pass. Once the shared LM head is read per draft depth, putting MTP and the shared head on a rank that already owns a large pipeline stage is a different trade-off, not the settled winner E06 presents.

### B3. Target verification for drafted tokens is absent, and the per-step unit is undefined

E06 gives target blocks `toks = sessions = 8` and MTP blocks `toks = sessions * draft = 24` (`e06_solver.py:225-240, 354-366`). A speculative round that drafts three tokens per session for target verification presents up to four target query rows per session (the anchor plus three draft tokens), or 32 target rows, not 8. Every MTP draft token must be verified by the unmodified target to preserve exact greedy and sampled semantics; the public reference specifies exact native serving and MTP with three speculative tokens (`reference-readme.txt:53-55,182,199,213-215`).

Countercheck deltas (section 3):

- Extra target rows: `8 * 3 = 24`.
- Extra target indexer traffic: rank 0 `6.488 GB`, rank 1 `3.893 GB`, rank 2 `5.190 GB`.
- Extra target KV reads for those rows: rank 0 `0.130 GB`, rank 1 `0.078 GB`, rank 2 `0.104 GB`.
- Extra target MoE expert bytes when 32 rows are routed versus 8 rows, under E06's own expected-distinct model: rank 0 `24.938 GB`, rank 1 `23.020 GB`, rank 2 `21.101 GB`.
- Starting from the MTP-corrected step, the round proxy becomes `55.523 / 51.964 / 58.614 GB` per rank, over 2.3x E06's max-rank number.

If E06 intended its step to mean one accepted emitted token after verification, it must divide the draft and verification work by the accepted length and still include the verification rows. It does neither. Therefore the floor is not a valid per-emitted-token lower bound, and using 23.967 GB per rank as a denominator for any tok/s or cycle projection is unsupported.

### B4. Pipeline scheduling and microbatch bubbles are not modeled

E06's search minimizes `max(step.values())` across three pipeline stages (`e06_run.py:30-44`) after filtering on its peak memory model. That is a saturated-pipeline throughput objective only if at least three independent batches are in flight and the stages overlap. The winner's stage weights are unbalanced in block counts and types: 20 blocks with 13 MoE on rank 0, 15 blocks with 12 MoE plus MTP on rank 1, and 17 blocks with 11 MoE on rank 2. E06 counts link bytes per token (`e06_layouts.py:124-131`) but no per-stage latency, no launch or collective time, no pipeline fill/drain, and no per-session progress or rolling-ten-second floor.

Countercheck with E06's own block cost table (section 4):

| Microbatch split of 8 sessions | Rank 0 GB | Rank 1 GB | Rank 2 GB | Bottleneck GB | Versus E06 max |
|---|---:|---:|---:|---:|---:|
| `[8]` (single batch) | 23.967 | 23.551 | 23.360 | 23.967 | 1.00x |
| `[4,4]` | 34.675 | 32.231 | 35.600 | 35.600 | 1.49x |
| `[3,3,2]` | 45.128 | 40.542 | 47.623 | 47.623 | 1.99x |

With one batch of eight, the three stages run serially for that batch: the serial path is `sum = 70.878 GB`, about `2.96x` the reported max-rank number. Splitting sessions to fill three stages causes each stage to read its trunk weights once per microbatch; expected expert reads do not drop enough to compensate. E06's reported "efficiency" cannot be a pipeline utilization or session-progress bound. It also omits cold prefill for the 409,600-token inputs, prefill chunk boundaries, and queueing, all of which matter for the stated 8-stream progress requirement.

### B5. Serial MTP hops are undercounted

On the winner, stage 0 is rank 0, stages 1 plus MTP are rank 1, and stage 2 plus `output.weight` are rank 2 (`e06_layouts.py:87-142`; reproduced candidate table). E06 sets `serial_hops` to 4: two main pipeline boundaries plus two MTP hops (`e06_layouts.py:124-131`). The draft dependency requires at least:

1. rank 0 to rank 1 residual boundary,
2. rank 1 to rank 2 residual boundary,
3. rank 2 to rank 1 target hidden state for MTP,
4. for each of three draft depths: rank 1 to rank 2 hidden state for shared LM-head logits, and rank 2 to rank 1 sampled draft token for the next MTP input (6 transfers),
5. at least one return/control handoff so the next target token can reach rank 0's embedding table.

That is at least 10 sequential cross-rank transfers per round, versus 4 asserted. Even dropping the final return handoff gives 9. Link bytes for hidden states are small compared with weight reads, but these serial dependencies add latency and pipeline bubbles, and E06 uses `serial_hops` as a critical-path summary.

## High findings

### H1. Memory accounting omits mandatory workspaces and treats 128 GiB as fully usable

E06 `Cfg.budget_bytes = 128 * GIB` is a hardcoded "before reserves" cap (`e06_solver.py:20-31`). `peak_memory()` includes only weight shards, 256-byte per-shard padding, active KV/indexer/GDP state and the guessed `activation_scratch` (`e06_solver.py:262-301`). It does not include host or pinned memory, RDMA pools, graph instances, allocator rounding, pageable state, OS/driver reserve, vision scratch, logit/selection buffers, or snapshot storage.

Concrete omissions and countercheck results (sections 6 and 7):

- Reference runtime V17 requests `4,552,323,716` bytes at 2,048 pages for the DFly2 one-lane case, of which `233,422,080` bytes is KV and the remainder is a `4.022 GiB` non-KV arena/pinned/descriptor request (`PERF_LEDGER.md:88-95,154-161`). It separately requests `2,684,354,560 + 303,104` bytes per rank for RDMA pools (`PERF_LEDGER.md:107`), `33,554,432` pinned bytes per rank for snapshots, and `585,895,936` bytes of rank-0 vision/embedding requests (`PERF_LEDGER.md:161`). These figures are for the supplied DeepSeek-V4.1 geometry, not ML5, but they prove the categories are real and multi-GiB; ML5's larger vocabulary, hidden size, block count and expert count cannot make the corresponding ML5 workspace smaller by default.
- Native model mandatory buffers omitted by E06: `topk_indices_buffer = 8192 * 2048 * 4 = 67,108,864` bytes per model (`official-model.txt:711-719`), at least one decode logits buffer of `32 * 262,144 * 4 = 33,554,432` bytes for an 8-session 4-token round, and prefill-boundary staging `8192 * 3 * 5,632 * 2 = 276,824,064` bytes per direction. The current runtime's RDMA maximum payload is 80 MiB (`halomesh_transport.h:64`, enforced in `runtime_internal.hpp:142-143`), so one 8,192-token wide-residual boundary (264 MiB) cannot fit in one transfer and requires chunking and buffering that E06 does not cost.
- E06's own activation scratch contains an unverified `gather_workspace_tokens = 8192` term (`e06_solver.py:31,298-300`); it notes the workspace is not in the supplied excerpts (`e06_run.py:215-224`). At `gather_workspace_tokens = 32768`, E06's own verifier fails V7 with rank 0 peak `132.222 GiB`. The 8,192 default is therefore a feasibility-critical guess, not a primary-source bound.
- E06 TP=3 peaks at `123.819 / 123.466 / 119.569 GiB` before any of those items. Adding only `topk` buffer, decode logits, RDMA pool and snapshot pinned bytes gives `126.444 GiB` on rank 0, leaving `1.556 GiB`. Adding the reference-scale non-KV arena gives `130.466 GiB`, over 128 GiB. E06's verifier marks TP=3 "legal" (`test_e06.py:102`) because V7 checks only its own incomplete peak.
- E06 winner rank 0 peak is `108.222 GiB`; plus the explicit items and reference non-KV arena and rank-0 vision/embedding slots it reaches `115.415 GiB`, leaving `12.585 GiB`. That might fit a real 128 GiB node, but it is not evidence of feasibility until actual usable RAM, allocator overhead and ML5-specific logit/selection/graph/MTP workspaces are measured. E06's `128 GiB before reserves` should not be treated as a hardware fact; no usable memory capacity is supplied in the allowed inputs.

### H2. Prefix and snapshot storage is not modeled

E06 includes active KV/indexer state for eight sessions and four GDP state slots per session, but no snapshot or prefix-cache storage beyond that active state (`e06_solver.py:262-283`, `e06_inventory.py:303-318`). The reference runtime has a separate HMPS snapshot store and reserves `33,554,432` pinned bytes per enabled rank (`PERF_LEDGER.md:161,169`); its snapshot files store exact page images and side-cache rows.

For one target-only 409,600-token session snapshot, the lower bound from E06's own row model is:

- 12 target DSA blocks: `12 * 409,600 * (528 + 132) = 3,244,032,000` bytes,
- 40 GDP blocks: `40 * (1,310,720 + 168,960) = 59,187,200` bytes,
- total: `3,303,219,200` bytes (`3.076 GiB`) per session, or `24.611 GiB` for eight independent sessions.

Because the workload has 409,600 independent input tokens per session, those snapshots cannot be shared. Rank 0 alone owns 5 target DSA blocks plus part of the GDP state; a separate RAM snapshot copy for all eight sessions adds `10.236 GiB` to rank 0. If E06's pipeline is supposed to support tool continuation or prefix resume, it must either reserve that storage, write it to NVMe and charge restore time, or recompute it. E06 does none of these. With the winner peak and runtime omissions above, adding the rank-0 snapshot share reaches `125.652 GiB`, leaving very little OS/driver reserve. Snapshot/restore latency is not modeled at all.

### H3. Current runtime support is absent, not merely unverified

`reference-v8/kernels/runtime/src/runtime_internal.hpp:34-68` declares a "Fixed DeepSeek-V4.1-Flash-1214 geometry": `kHidden = 5120`, `kVocab = 129280`, `kLayers = 40`, `kHeads = 64`, `kHeadDim = 512`, `kExperts = 384`, `kTopK = 6`, `kMtpLayers = 3`, `kMtpExperts = 128`, and `kMtpTopK = 3`. ML5's metadata is different on every major axis (`params.json:2-12,24-56,77-99`: hidden 5,632, vocab 262,144, 52 blocks, 512 experts, top-10, one MTP layer at depth 3, GDP and DSA indexer).

Additional current-runtime blockers from the supplied snapshot:

- `engine.cpp:763-765` validates layer expert counts against `kLayers`, `kExperts` and `kMtpExperts`, so an ML5 manifest with 52 blocks and 512+1 experts fails load validation.
- The loader expects DeepSeek-style names and modules such as `ffn.shared_experts.w1.weight`, `ffn.shared_experts.w3.weight`, `ffn.experts.*`, and `.hmidx` storage formats (`loader.cpp` grep results at lines 163-183, 349-387, 601-634, 866-885). ML5's packed native names (`experts.N.w1.weight`, `w1.weight_scale`, `shortcut_moe`, `routed_expert_*`, `gate`, `router_biases`, `attention.decay.*`, `attention.indexer.*`) have no corresponding runtime model path.
- The supplied runtime has no GDP `ssm`/conv state API, no three-wide-residual-stream path, and no DeepSeek-free DSA indexer/attention path. Its `hm_sparse_mla` is a 512-wide MLA kernel with window/candidate machinery (`halomesh_kernels.h:258-327`), not ML5's 256-head-dim DSA MQA with indexer.
- Default worker KV pool is 4 GiB (`worker_config.hpp:64`), far below the rank state E06 itself needs for 8 x 409,600. The config knob exists, but the default configuration cannot run the workload and no ML5-aware workspace sizing exists.

E06 is therefore a hypothetical layout study for a future ML5 port, not a currently runnable three-rank layout. Its `verify()` "legal" result means only that shards cover tensors and respect E06's own alignment/ownership rules.

## Medium findings

### M1. Exactness and numerical parity are not established

E06 checks byte coverage, shapes, alignment and state ownership (`e06_verify.py:44-187`). It does not test numerical equivalence, greedy token parity, sampled distribution integrity, or accumulation order. The pipeline winner keeps whole blocks on one rank, which is the best of E06's candidates for preserving per-layer arithmetic, provided hidden-stream transport is exact and the kernels reproduce native BF16/FP8 semantics. The TP=3 and EP alternatives shard reductions or expert partial sums across ranks and therefore change arithmetic order; E06's "legal" status says nothing about exact parity under the native contract.

Stored precision adds a second exactness bookkeeping point: E06's `read_headers` sees checkpoint dtypes and its solver treats all residual streams as 2-byte (`e06_solver.py:30`), but public model code promotes `A_log`, `dt_bias`, connection logits and router biases to FP32 at runtime (`official-wide_residual.txt:439,468-479`; `official-moe.txt:307-318`). Those promoted buffers must be counted separately; E06's peak model does not include them. It also rejects residual-stream splitting as a finite-order rule (`e06_verify.py:143-149`), which is a design policy unless a fixed-order gather/reduction kernel is specified; a gather can preserve order at additional traffic and latency.

### M2. Row model assumptions lack local primary provenance and differ from the supplied v8 record format

E06's default `fp8_f32scale128` encodes 528 bytes per token per sparse-MQA block as two 256-value FP8 rows with two FP32 scales each, and 132 bytes per indexer row (`e06_inventory.py:222-257`). Its comments cite external vLLM documentation, a DeepSeek-V3.2 blog and arXiv 2611.28625 (`e06_inventory.py:234-238`), none of which are in the allowed inputs and none of which were independently verified in this review. The supplied v8 reference's 528-byte attention/window record is a different structure: 512 E4M3 bytes plus 16 UE8M0 scales (`halomesh_kernels.h:267-269`; `packed.hpp:269-275`), and its KV page format uses FP4 plus scales (`halomesh_kernels.h:258-262`). The row-model audit is useful: state at 8 x 409,600 is 29.462 GiB for E06's default, 28.903 GiB for UE8M0-128, 28.717 GiB for the invalid no-scale control, and 47.626 GiB for BF16 KV (`work/d91/countercheck_e06.out`). The main placement and traffic refutations do not depend on which 516-528 byte variant is correct, but a production layout must pin the actual native FP8-KV scale format rather than treating 132 bytes or 528 bytes as primary-source fact.

### M3. E06 has no PLAN.md or REPORT.md, and some control assertions overstate what was tested

The supplied `cycle/e06/` directory contains six Python files and no required PLAN.md or REPORT.md, even though `test_e06.py` says every report claim is asserted there. Some low-level test defects remain:

- `test_e06.py:174-177` asserts "the pipeline replicates nothing, so its total equals the floor total." The winner replicates `tok_embeddings.weight` on rank 1 (`e06_layouts.py:105-109,139-140`), adding `2,952,790,016` bytes to rank 1's owned bytes. The equality passes only because `not_read_each_step()` excludes the embedding table from step cost (`e06_solver.py:38-41`).
- `test_e06.py:199-200` labels `ragged_split(5632, 3, 128)` an unsplittable dimension, but 5,632 is splittable at 128; the expression passes vacuously through `_raises(... is None) is False`. The actual unsplittable control appears later at `test_e06.py:209-210`.
- E06 uses 128-row alignment for vocab and dense/shared splits (`e06_solver.py:27, e06_layouts.py:258-266,295-300; test_e06.py:205-206`). The current runtime performs vocabulary partitioning with 32-row blocks (`collectives.cpp:806,866,918`; `math.cpp:19`). E06's alignment is conservative and legal, but it is not the current runtime layout and makes TP imbalance look slightly worse than a 32-row split.
- `e06_verify.py:139-141` records unaligned shards only in `v.stats` and does not fail V4, despite the V4 docstring saying buffers must be aligned. This does not change the winner, whose shards are whole tensors, but the verifier is weaker than its documentation.

## Physical feasibility, current runtime support, and bandwidth/cycle

| Dimension | Verdict | Evidence |
|---|---|---|
| Physical feasibility of E06 winner | Conditional and unproven, not disproved under its own model | Native weights 240.521 GiB across three ranks; E06 peak 108.222/102.359/90.535 GiB under 128 GiB cap. Missing runtime/host/logit/selection/RDMA/snapshot storage, unverified 8,192 gather workspace, and unverified usable RAM cap leave no safety margin. E06's own 32,768 gather setting fails V7. |
| Physical feasibility of E06 TP=3 | Not physically established; over 128 GiB with current-runtime-scale workspace | E06 peak rank 0 123.819 GiB. Add explicit omissions (2.625 GiB) leaves 1.556 GiB; add reference non-KV device arena (4.022 GiB) reaches 130.466 GiB. |
| Physical feasibility of E06 EP layouts | Replicated-trunk rejected; pipelined EP passes E06 V7 but has severe worst-case routing and 76-hop all-to-all structure | EP worst-case rank step 51.380 GB vs E06 26.811 GB; EP replicated trunk V7 reject; EP pipelined peak 105.015/92.378/104.477 GiB before missing workspace. |
| Current runtime support | None in supplied `reference-v8/kernels` snapshot | Fixed DeepSeek-V4.1 geometry and loader path; no ML5 architecture, GDP state, DSA indexer, 512-top10 router, 3-stream residual, or native packed-MXFP4 layout support. |
| Hypothetical bandwidth/cycle projection | Not supplied and not derivable from E06 | E06 numbers are bytes per abstract step, with expected routing, one-pass MTP, no verification rows, no prefill, no pipeline bubbles, no collectives, and no hardware timing. After corrections, the bottleneck proxy is 32.218 GB for MTP-corrected winner and 58.614 GB for a verification-inclusive round, vs E06 23.967 GB. Any tok/s or cycle claim based on 23.967 GB is optimistic and conditional. |

## Countercheck and verification record

Commands run under `ulimit -f 32768`, `ulimit -v 524288`, `taskset -c 2`, one process at a time:

1. `taskset -c 2 python3 work/d91/independent_inventory.py /tmp/hm-delivery-study.CoKUaGGX/review/cycle/public --json work/d91/independent_inventory.json`
   - `exact_match=true`, 77,432 tensors, `258,257,436,246` bytes, 240.52098 GiB.
2. `taskset -c 2 env PYTHONDONTWRITEBYTECODE=1 python3 work/d91/countercheck_e06.py`
   - Exit 0, all counterchecks pass, including routing extremals, MTP depth controls, target verification rows, microbatch pipeline costs, serial hops, memory/workspace omissions, snapshot storage and runtime geometry mismatch. Output: `work/d91/countercheck_e06.out`.
3. `taskset -c 2 env PYTHONDONTWRITEBYTECODE=1 python3 work/d91/run_e06_controls.py`
   - Exit 0, all E06 controls pass against metadata-only tensor reconstruction. Output: `work/d91/e06_controls.out`.

Artifact checksums at the time of review:

| Artifact | SHA-256 |
|---|---|
| `work/d91/independent_inventory.py` | `fb9c669df05af2faa4ce5803acac9ae9d3a3473ff6dc05aed714c628d79af604` |
| `work/d91/independent_inventory.json` | `04115808e9fb5318a633dbb332bd19b7e3f219881cdc9d6f04c76ab1eef55e5d` |
| `work/d91/ml5_meta.py` | `deb1dae4c6bc340907f4bc659a3b2118c409cdd40702d71252cb60b84b537b13` |
| `work/d91/countercheck_e06.py` | `6bcc5b592ee5e9c3f1984c2c0ccda548431e05dea616832e9b11f57fc7de69ff` |
| `work/d91/countercheck_e06.out` | `70d34b73dda754646e7d1a44bf915c7dd96ea0b819e240a4549f2d76af82b68a` |
| `work/d91/run_e06_controls.py` | `fa859c0ec137475a84e5f22b3845b00b341a3f254143be1f3e363e948741cc74` |
| `work/d91/e06_controls.out` | `596de728c9614c03b3acb482f6902cb0d370bf718a5bf971098e27bab00e9c3a` |

E06 source hashes reviewed: `e06_inventory.py` `a46228f8d15f3a0682477e9bc342b6f1f67f780518a14c89b7a25d792aab41f8`; `e06_layouts.py` `97f71dab99206f6b7a0ac6d11b1f548d3a09e08a2d78328e9615b2d56e9a7098`; `e06_run.py` `b437c829431a5231beb20aea211ddc0ddca5c355c45354f063de4464ea5d0a8e`; `e06_solver.py` `563321dc4c0983feb1f73561dbac99f45295ec28a6316aa0a1f7257a1d33bb80`; `e06_verify.py` `92e12c3fd7ed4d326bcd02446adf6af6876de8bfbbc2a09a9e245da1746f6826`; `test_e06.py` `ab5fdd659e505a1f2aa95f19ce85959d214682b50622733cff58e1d2ba6a9466`.

## Limitations and retained dissent

- The reviewer did not read any weight payload or `public/flash/*.bin` header file. Tensor shapes and dtypes were reconstructed from the index, params and public architecture text and validated by exact total-byte equality and E06's inventory checks. E06 itself reads the flash headers; if those headers disagree with the index/params formulas, this review could not see it directly.
- Reference-runtime workspace and RDMA numbers come from the supplied `reference-v8` snapshot for a different DeepSeek-V4.1 model. They establish that the omitted categories exist and are multi-GiB; they are not an exact ML5 lower bound. Physical feasibility on the target ranks cannot be decided without the actual usable memory cap and an ML5 runtime memory map.
- No target hardware, compilation, kernel execution, greedy/sampled parity, prefill, scheduler or snapshot restore was run. All throughput, latency and cycle implications are hypothetical accounting consequences.
- Dissent preserved: E06's inventory, coverage accounting, alignment floor facts and its winner's arithmetic under its own stated model reproduce. If a 128 GiB usable cap is confirmed, the 8,192 gather workspace is confirmed, the omitted workspaces fit, and a future runtime implements the ML5 kernels and reduction semantics exactly, the winner could become a viable candidate. That is a future conditional path, not a current feasibility proof and not an approval.
