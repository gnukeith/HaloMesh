# F09 PLAN — Tool Armor CPU critical path (Decision model), taskset core 5

[Local workflow details omitted.]
engine edits, no Cargo, no network, no listeners, no commits, no children, no services.
Read-only inputs used: `armor` (cycle) and `../reference-wave8/control-plane`. Nothing else read.

## 1. Current full path (reconstructed from source, not measured on a cluster node)

Production entry (control-plane/src/ffi.rs:5838): `hm_armor_guard_tool_calls_ex`, preceded by
`hm_armor_guard_preflight` (ffi.rs:5900). Inside `armor/`:

1. `consent.cpp:239 prepare_consent_prompt` — normalise authority, JSON-parse each call's
   arguments, classify tool, run Fast-DENY pre-rails, order calls read-before-mutate, render
   `state_text` = `[authority]\ncurrent: ...` + `\n\n[calls]\nc1 (class) tool {args}`, render one
   immutable Choice question block per active call, then `build_choice_prompt` (consent.cpp:164)
   tokenises everything: `prefix + block0`, then `"QUESTION:\n" + block_k` per extra call.
   `state_len = |ids| - |encode(block0)|`; question labels `-1` for state, `k+1` for block k;
   answer slot = last token of each block; `request_end` = LCP of the authority-only render.
2. Fabric-idle wait, FairMutex acquire (serialises every forward pass), deadline checks.
3. `model.cpp:627 forward_logits` — one packed forward pass, zero output tokens.
4. `consent.cpp:476 score_choice_row` + `hm_armor_decide_choice` (conjunctive thresholds).

Per-row cost of step 3 (model.cpp:961-1238), H=2048, I=7680, 24 layers, NH=16, NKV=4, HD=128,
conv L=7 (shapes are hard-asserted at model.cpp:269):
- layers 0,1 (Conv) over the live region: conv_in 3H×H + conv_out H×H + FFN 3×I×H
  = 64.0 M params/row → 128 MFLOP/row/layer.
- layer 2 (Full): qkvg (H+2KV+NH)×H = 8.42 M params → 16.8 MFLOP/row, then attention + o_proj
  + FFN over all T rows.
- layers 3..21 over all T rows: FFN 47.2 M params (94.4 MFLOP) + projections 10.5–16.8 M params.
- layers 22,23 are already pruned to the causal lag-7 receptive field of the answer slots
  (model.cpp:1101-1238): S_out = answer slots, S_22 = union of [s-6, s].
- logits only at answer slots and only at `choice_option_ids` rows (model.cpp:1244-1261).
Total ≈ 2.67 GFLOP per token row, of which 2.40 GFLOP/row (90%) is FFN+projection GEMM.
Weight bytes streamed per call ≈ 1.46 G params × 2 B ≈ 2.9 GB, independent of T.

## 2. Work that is exactly eliminable (candidates, ranked by my current estimate)

(a) Immutable question-block interior through layers 0-1 + layer-2 qkvg. The consent path
    builds `consent_template` with a prefix but an **empty suffix** (armor.cpp:385-387), so the
    whole question-block region is recomputed every call although for every block row at least
    12 tokens past the state boundary the layers 0/1 hidden state and the layer-2 projections
    depend only on immutable template text. The mechanism for exactly this already exists and is
    already exercised for the legacy guard template (model.cpp:663-687, `suffix`/`reuse`,
    `2*history` boundary, `transfer()`). Estimated ceiling 273/2673 = 10.2% of per-row cost,
    times the share of rows in the immutable region.
(b) Attention key-set enumeration: `attention_allows` is evaluated T times per query row at
    every attention layer (model.cpp:838-841), i.e. T² branchy calls per layer, although the key
    set is a pure function of (layer type, q, state_len, question labels, window) and is therefore
    identical for every layer of the same type. O(T²) growth.
(c) Host-side duplication: the control plane runs the whole of step 1 twice per call (preflight
    then guard). `Tokenizer::encode_piece` (tokenizer.cpp:242-271) is an O(n²)-probe BPE merge
    loop and `plain()` (tokenizer.cpp:215-231) rescans the text once per special token until no
    change, so this is data-dependent and can reach milliseconds for an 8 KiB state.
(d) Thread cost: ≈190 parallel regions per forward pass (≈8 per layer), each a start+end
    `BoundedSpinBarrier` pair, with `default_threads()` = **all** allowed physical cores
    (kernels.cpp:408-420) while include/halomesh_armor.h:101 documents
    `min(hardware_threads/2, 12)`.
(e) `k_pack_/v_pack_` are rebuilt for cached rows even when their `qkvg` came from the cache
    (model.cpp:1067-1090). Small.

## 3. Assumptions

- Layer-type mix for layers 3..21 is unknown (config.json is not an authorised input); the
  per-row FFN cost is layer-type independent, so the dominant term does not depend on it.
- Typical T = authority + calls + ~56–87 tokens per Choice block (block text is 190 chars for
  read_only, 314 for mutating, counted from consent.cpp:60-81).
- 12-thread Zen 5 peak ≈ 12 × 2 VDPBF16PS/cycle × 32 MAC × 5 GHz ≈ 7.7 TFLOP/s; measured
  efficiency unknown, so every ms figure is a model, not a measurement.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: activating (a) for the consent path removes 3–6% of a call (n=1..16 calls); (b)
removes a further 0.7–7% depending on T; (c) removes ~2–4% for large states. Counterargument:
even all of them together do not reach the 12 ms target in armor/AGENTS.md, because 90% of the
cost is GEMM over T rows that the bidirectional Full mask (model.hpp:63-76) makes irreducible.
The single decision that would change that is the mask clause `q < state_len → allow all kv`
(state rows attend to question rows); if the reference `Sees.rows` semantics do **not** include
it, the state region becomes reusable through every layer and the ceiling moves from 10.2% to
roughly the state share of T. I cannot verify the reference semantics from my authorised inputs,
so this is flagged as a dependency, not a proposal.

## 5. Minimal disproof / test

One C++ binary, no Cargo, compiled against a private copy of the production `kernels.cpp` +
`thread_pool.cpp` so the arithmetic is the production arithmetic:
- `equiv`: two prompts differing only in the state tokens, identical question-block tokens.
  Measure the smallest boundary b for which all rows ≥ block_start+b are bitwise identical
  (expected exactly 2*history = 12). Then run the reuse path (recompute rows < b, copy rows ≥ b
  from the cache) and require the **entire** h_ and qkvg arrays to be bitwise identical to the
  full recompute. Falsification: a naive cache that includes the first 12 rows must differ.
- `cost`: at production shapes (H=2048, I=7680) on synthetic weights, single core, measure the
  eliminated slice (2 conv layers + qkvg) per row, so the saving can be expressed in ms and as a
  fraction of a 12 ms budget, and so the analytic MFLOP/row model can be checked against measured
  throughput.

## 6. Exactness

Bitwise (memcmp) equality of every output row. No reordering: rows are skipped, never
reordered; per-row accumulation stays ascending-kp VDPBF16PS with high-word-first pairs, the
production 4-accumulator rmsnorm order, and the production RNE BF16 pack. No weight modification,
no decision caching, no context dropped, no enforcement/guard/policy/timeout/scheduling change.

## 7. Independent validation

The reviewer must re-run `build.sh` on their own core and produce their own blind verdict from
the source, not from my numbers. Reported checksums and raw output lines are in REPORT.md.

## 8. Future isolated hardware protocol (not authorised here)

On one cluster node, pinned to the Armor's real core set: run `guard_tool_calls_ex` for
n = 1, 2, 4, 8, 16 synthetic calls with a fixed 4 KiB authority block, record per-call wall time,
per-layer time, barrier stats (`start_barrier_stats()/end_barrier_stats()`), and the token count.
Compare against the 2.67 GFLOP/row model. No change may be pushed without the ops review gate.

## 9. Retention and fallback experiment

Retention: keep the plan, the test source, the production-source copy with checksums, and the
negative findings. Delete the compiled binary and raw logs after transcribing results.
Fallback experiment if (a) is later implemented: A/B the same prompt set with the suffix cache
populated and empty, require bitwise-identical `choice_option_ids` logits and verdicts, and
require the miss path to still be exact (no silent fallback to a stale cache).
