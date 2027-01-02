# D209 | sparse layer five through the layer six transition

**Retain as an L3 host fixture. Native parity remains open.** The synthetic A157 layer-5 path (`*E`, loader group 5) now runs into the next physical operator of the declared hybrid pattern: the `ME` group at loader group 6 / sublayer leader 7 (GDP mixers + MoE FFN), on one generated shard and with an independent Python trace/state oracle. `E` is consumed by the preceding mixer, never independent. The first operator body absent from the supplied sources is the GDP mixer; its first unpinned arithmetic (conv tap orientation) and the A120 clamp-bound witness are executable earliest discrepancies.

## Replay

From this directory, on the assigned dev host:

```
sha256sum -c manifest.sha256
bash run.sh | cmp - replay.log
```

`run.sh` verifies all 38 pinned inputs relative to the cycle root, compiles the fixture with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, locks and pins core 9 for every compilation/computation (`flock -x cycle/limits/9 taskset -c 9`), uses `ulimit -c 0 -f 16384 -v 665600`, `PYTHONDONTWRITEBYTECODE=1`, one job, a private `mktemp` scratch removed on exit. No upstream/public code execution, network, targets, real weights, payloads, installs, cargo/HIP builds, checkout edits or commits.

* GCC 16.2.1, Python 3.15.2, NumPy 2.5.5. Full runner (`/usr/bin/time`): **7.86 s wall, 309,824 KiB peak RSS**; scratch tree 7.1 MiB; generated shard 6,369,676 B file (6,348,404 B payload). Separate step runs: compile 6.98 s / 337,928 KiB; generate 0.10 s / 64,132 KiB; C++ compare 0.47 s / 14,036 KiB; Python oracle verify 0.19 s / 62,700 KiB. Host correctness only; no speed claim.
* `inputs.sha256` SHA256 `501c49e27f9822683977f83b0c72eb135c38c6424361e66571536bd4061fff9a`
* `replay.log` SHA256 `1a4ec207d53f043b225d05e12c0f762fbafb893fcff1232229738c62906636bf`
* `layer.cpp` SHA256 `140cd81660f1a1a871d29eaebf206a5645a2c42e08737f42fb5dc392923b067b`
* `check.py` SHA256 `ac8b022e0abf4e075ae3ccf546cce997766c9974b916d5bc55d91e883d89ae46`
* `run.sh` SHA256 `c15aa5ed6a3fbd170acde710b640a8913313330b5ed6dba48e73bcafaca9093d`
* `PLAN.md` SHA256 `02189004f19ed2ff7e2330538d69c112e77450838a862264e168c2ab61320572`

Oracle outputs (`oracle PASS`): input streams SHA256 `85a54a02b9e980de82d769f967a3f0673807e71c91babfc6a4b94b788056abb5`; full two-stage trace 377,136 B / 804 records; layer-5 boundary 2,304 B SHA256 `48715cdfaba239ef2de808d3a0c983279aa1634d6ce0cc047ee0dfbc2f4c91ad`; final output 2,304 B SHA256 `882e95fe98d658951ed68b8525375d22cd3216ba7c2159f41cacfd7c8f761b58`; final GDP state 295,968 B SHA256 `9b1d2eaf4f69dbb9985308ca260165d0b984e11046d2565f89f31971d55a35f6`.

## Pattern grouping, E consumption, and position index

P = `cycle/public`, M = `cycle/e09/kernels/runtime/src/hm_ml5`, Q = `cycle/compare-v1`.

1. **E is consumed by the prior mixer.** `P/params.json` 99 declares `M-M-M*EMEMEM*...` (92 positions). M `hm_ml5_loader.cpp` 323–339 walks the pattern: `M`/`*` consume a following `E` as a two-member group (`members=2`), `-` is a one-member group, and a standalone `E` fails with `pattern position N is 'E' with no preceding mixer sublayer`. `groups.push_back(p)` at 345 stores the leader `p`; all tensors of a group use `layers.<p>.` (346).
2. **Full-model and miniature mapping.** On the real 92-position pattern the loader emits 56 groups / 52 runtime mixer blocks (`M-`:4, `M`:12, `*E`:12, `ME`:24; `-` dense FFNs attach to the preceding mixer in `official-model.txt` 317–445, whereas the loader keeps them as separate groups). A157's `*E` is **loader group 5**, leader/sublayer 5 (`layers.5.*`, sublayers 5 `*` + 6 `E`), runtime mixer block 3. The next physical operator is **loader group 6**, leader/sublayer 7 (`layers.7.*`, sublayers 7 `M` + 8 `E`), runtime mixer block 4. `consolidated.safetensors.index.json` has no `layers.6.` or `layers.8.` prefixes. On the miniature pattern `M-M-M*EME` (n_layers=9) the loader groups are `[0,1,2,3,4,5,7]`; spans for layer 5 have group 5 and 60 entries, spans for layer 7 have group 6 and 62 entries, and layers 6/8 have zero tensors. `bad.json` (`M-M-M*EE`) is rejected with exactly `pattern position 7 is 'E' with no preceding mixer sublayer`.
3. **Read/write normalization map** (`official-model.txt` 415–445, 530, 554–569, 665–667, 761–766; `official-wide_residual.txt` 441–446, 473–484, 503–528):
   * Mixer read: `layers.<leader>.attention_connection.reader.read_logit` + `attention_norm.weight`; factors are `sigmoid(logit)` cast to stream BF16 dtype, mixed in FP32 then rounded BF16 before RMSNorm.
   * Shortcut read (MoE blocks only): `layers.<leader>.shortcut_moe_reader.read_logit` + `shortcut_moe_pre_norm.weight`, reading the **incoming pre-mixer streams**.
   * Attention write: `layers.<leader>.attention_connection.writer.write_logit` / `discount.retention_logit`.
   * FFN read: `layers.<leader>.ffn_connection.reader.read_logit` + `ffn_norm.weight`, reading the **post-attention-write streams**.
   * FFN write: `layers.<leader>.ffn_connection.writer.write_logit` / `discount.retention_logit`; the shared expert consumes the FFN input and routed experts consume the shortcut read (`official-moe.txt` 383–452).
   Layer 5 uses `layers.5.*` for all five sites; layer 6 uses its own `layers.7.*` glue and reads post-layer-5 streams. Miniature tensor naming in `layer.cpp` derives every site from the layer prefix; no layer-5 glue is reused.
4. **Position index.** Token positions are absolute 0..T-1 shared by both stages (`official-model.txt` 447–569 forwards `positions` to every block). The sparse MQA cache appends row `t` for position `t` and selects self plus prior rows; the GDP recurrence carries a per-head cursor that starts at 0 for a fresh sequence and requires `pos == prev.next` (`Q/a120/gdp.hpp` 67–118; A120 REPORT). Layer/group indices (sublayer 5→7, loader group 5→6, mixer block 3→4) are **metadata**, not token positions. A wrong extra-E increment in either layer/group or token cursor is exercised below.

## Declared arithmetic and exactness

Compiled strict FP; BF16 round-to-nearest-even; finite checks at each cast. Supplied sources pin structure/order but not kernel rounding or the GDP/sparse/indexer bodies: `official-model.txt` imports `MistralGDPAttention`/`MistralSparseMQAAttention`/indexer without bodies; `official-wide_residual.txt` shows both eager fallback (441–528) and a fused Triton kernel with other rounding sites (144–299); `official-moe.txt` and `official-mlp.txt` pin activation and routing shapes. This fixture keeps A157's declared host proxies: A148 sparse MQA + E4M3 cache (`Q/a148/star.cpp` 129–194), A157 layer.cpp arithmetic, ME10 packed MXFP4 expert math (`Q/me10/me10_w2.hpp`), and A120 `gdp_fixture::candidate` as the GDP hypothesis (`Q/a120/gdp.hpp`). No native equivalence is claimed.

Fixture: miniature `M-M-M*EME`, D=64, T=6, R=3, 8 experts/top-3, latent/hidden 64, sparse MQA 32×256 with 8×128 indexer, GDP qk/v=128/64, 3 householder slots, conv kernel 4, and **GDP heads shrunk 40→8** so the generated shard fits the 16 MiB per-file bound (6,348,404 B payload). The published 40-head 14/13/13 ownership split is therefore not exercised; 8-head 3/3/2 is. Input streams are six synthetic BF16 [3,64] triplets; no earlier layers, embeddings, prefix or MTP/W2 geometry run. The generator is a deterministic counter hash seeded by tensor name; no real weights or payloads.

The independent Python oracle (`check.py`) reads only the generated shard and input streams plus `Q/me10/me10_oracle.py` for the MXFP8/expert codec, routing and activations; it re-derives wide-residual reads/writes, sparse MQA/cache/selector bytes, GDP projections/recurrence/wo, MoE glue, layer-5/6 boundaries, final streams and all 8 GDP final states. It matched the C++ trace byte-for-byte (377,136 B / 804 records), layer-5 boundary, final output and state on the first post-fix run (one C++ `act_shared` missing `expand` was caught at the first `shared_mid` word, `0x4380` vs expected zeroes, then fixed).

## Expected vs observed

All expectations below were observed; no failures.

| Check | Expected | Observed |
|---|---|---|
| Mini loader groups | `[0,1,2,3,4,5,7]` | `groups=0,1,2,3,4,5,7` |
| Layer 5 / layer 7 tensors | 60 / 62; bindings 60 / 62; groups 5 / 6 | 60 / 62; bindings 60 / 62; groups 5 / 6 |
| Layers 6 and 8 tensors | 0 (E consumed) | 0; `extra_e_prefix` and `extra_e_group` refuse |
| Standalone E spec `M-M-M*EE` | `ST_ERR_SPEC` exact message | `standalone E rejected: pattern position 7 is 'E' with no preceding mixer sublayer` |
| Two-stage serial vs interleaved vs 32 chunk masks | identical traces/outputs/final state | `schedules masks=32 interleaved_eq_two_stage_serial=1 all_equal=1 trace_bytes=377136` |
| Future input flip (token 5) | tokens 0–4 unchanged, token 5 changed | `future isolation OK tokens0_4_equal=1 token5_changed=1` |
| Resume mismatches | all refused | `resume refused 14 invalid restores` |
| Extra-E position | refused at cursor | `extra_e_position token=0 head=0 pos=1 cursor=0 error="position"` |
| Extra-E aligned cursor | outputs equal, cursor shifted +1 | `extra_e_aligned_cursor outputs_equal=1 cursor_base=6 cursor_shifted=7` |
| d199 pre-add witness | `a=1.0,b=0.00390625,logit=0.5` pin `0x3fa0`, preadd `0x3f9f` | `d199_preadd_witness ... pin=0x3fa0 preadd=0x3f9f` |
| A120 clamp witness | BF16 a `0x4115` (9.3125); g differs from direct clamp | `upper=0x411527f1 a_bf=0x4115 g_inverse=0xc19fd5ba g_direct=0xc1a00000` |
| Oracle trace/output/state | byte-exact | `oracle trace bytes 377136`, `base verify OK`, `oracle PASS` |

### Earliest divergences (synthetic fixture; stage 5 = `layers.5.*`, stage 7 = `layers.7.*`)

| Arm / mutant | First differing record | Word / value A (base) | Word / value B (mutant) |
|---|---|---|---|
| Fused transition (`d199` f32 add + f32 gates + FMA) | token 0 stage 5 `post` elem 1 | `0x3fab` = 1.3359375 | `0x3faa` = 1.328125 |
| Combine primary/extra swap (fused) | none | identical across 377,136 trace B | identical |
| Swap layer-6 mixer/shortcut reads+norm | token 0 stage 7 `normed` elem 0 | `0xbef7` = -0.482421875 | `0xbf25` = -0.64453125 |
| Swap MoE routed/shared inputs | token 0 stage 7 `logits` elem 0 | `0x3f0b6a0e` = 0.54458702 | `0x3efa2116` = 0.48853368 |
| Late shortcut read at layer 6 | token 0 stage 7 `shortcut` elem 1 | `0x3ee9` = 0.455078125 | `0x3eed` = 0.462890625 |
| GDP conv tap reversal (full arm) | token 0 stage 7 `h0.out` elem 0 | `0x3b4c` = 0.003112793 | `0x3a9b` = 0.001182556 |
| GDP conv tap reversal, first conv channel | token 0 head 0 channel 0 (before state update) | `0xbc64` = -0.013916016 | `0xbc44` = -0.011962891 |

## First undocumented transform and executable discrepancy

1. **Transition combine/write (documented structure, two arithmetic paths).** After A157's layer-5 MoE branches (`up`, `shared`), the model calls `connection.write_and_read(update, extra_update, next_wide_reads, reduce_update)` (`official-model.txt` 665–682): `reduce_update=false` gives `update=routed, extra=shared`. The supplied `official-wide_residual.txt` contains an eager fallback that BF16-adds `update+extra_update` and uses BF16 gates/rounded retained product (441–528), and a fused kernel that adds in FP32 with FP32 gates/FMA and one BF16 store (164–196); `Q/d199/d175_layout.hpp` 1028–1047 pins the latter. The executable discrepancy is at token 0, stage 5 `post` elem 1: `0x3fab` vs `0x3faa`; the d199 scalar witness gives `0x3fa0` vs `0x3f9f`. Which path the target dispatches/rounds is not established by the host fixture.
2. **GDP mixer body (first body wholly absent from the supplied sources).** `official-model.txt` imports `MistralGDPAttention` but supplies no implementation; `Q/a120/gdp.hpp` is an explicit hypothesis. Inside it, the causal depthwise convolution's tap orientation is unpinned: reversing kernel order changes the very first conv channel at token 0 head 0 channel 0 (`0xbc64` vs `0xbc44`) before any memory/state update, and the full trace first diverges at `h0.out` (`0x3b4c` vs `0x3a9b`). The A120 clamp witness is also executable: inverse bound `9.322251319885254` → BF16 `a=9.3125` (`0x4115`) gives `g=-19.979358673095703` (`0xc19fd5ba`), whereas direct clipping gives `-20.0` (`0xc1a00000`). Stop there: no native parity is implied and the clamp formula/order inside the fused target kernel remains unknown.

## Negative and edge controls

* **Resume identity (14 refusals):** different model object; cache mode 1; limit 3; stream 2; layer-5 identity `s1_layer=6`; layer-6 identity `s2_layer=8`; group identity `s2_group=7`; one-word-mutated prefix; empty prefix; empty chunk; misaligned chunk; over-long chunk; tampered GDP cursor; tampered `post5` history. Caller mutates only a copy and publishes on success; failed attempts leave published state untouched.
* **Branch swap:** swapping layer-6 mixer/shortcut reads changes `normed` immediately; swapping routed/shared inputs changes router logits immediately; swapping fused combine primary/extra is bitwise identical (FP32 add commutative), so it is not byte-discriminable in this single-process fixture; distributed ownership/all-reduce obligations remain as in D199.
* **Extra-E increment:** extra prefix `layers.8` has 0 tensors; extra group index 7 is out of range for 7 groups; shifted position 1 at cursor 0 is refused as `position`; consistently shifting cursor to 1 makes the GDP proxy outputs identical (position is only a cursor guard in `gdp_fixture::candidate`) and leaves cursor `T+1` vs `T`.
* **Future contamination:** flipping token 5 leaves tokens 0–4 traces/streams unchanged.
* **Standalone E:** rejected by loader with exact diagnostic.

## Gaps and uncertainty

* L3 host fixture only: no real weights, real checkpoint payload, native kernels, GPU/HIP arithmetic, communication, launches, memory traffic or latency measured.
* Sparse cache is A148's declared E4M3 writer (scale `peak/448`); scale rounding/255/FTZ and the true sparse_mqa/indexer bodies remain unresolved (A148/A157). T=6 < 2048 so selector eviction/limit-3 behavior is not exercised here (limit 3 is only an identity-mismatch control).
* GDP uses `gdp_fixture::candidate` (A120 hypothesis) with 8 miniature heads, BF16 projections, FP32 memory, 1e-6/1e-5 epsilon choices and double-precision libm; 40-head published ownership and any fused clamp/decay kernel are untested.
* Wide-residual eager arithmetic is the declared host policy; the target fused kernel's sigmoid/exp precision, reduction order and dispatch vs eager are unpinned. D199's fused ordering is tested only at the synthetic transition.
* MTP and W2 geometry are not touched (separate assignments). Private in-process cache copy is bound by fields/exact histories, not serialized or authenticated import.
* Evidence level is L3 host fixture only: no B8/v8 or qualified full-model baseline, no engine code changed, no performance gate applies. At fixed overlap a 3x gain needs exposed fraction `f`, local speed `s` and added normalized cost `h` satisfying `f(1-1/s)-h >= 2/3`; all three are unknown. The cost figures above are test execution cost, not inference performance.

## Integration and named next test for Coordinator E

Artifacts to retain: `work/d209/{PLAN.md,REPORT.md,check.py,layer.cpp,run.sh,inputs.sha256,replay.log,manifest.sha256}`. The fixture is the reproducible next-operator handoff beyond A157: `layers.5.*` `*E` (sparse MQA + MoE) feeding `layers.7.*` `ME` (GDP + MoE) through their own wide-residual glue with group/position identity checks.

Named next test for Coordinator E: on the real consolidated headers, verify the same group map (`layers.5` and `layers.7`, no `layers.6/8`, E consumed) and run a matched two-stage prefill/decode trace across the layer-5 → layer-6 boundary; resolve (a) eager vs fused `write_and_read` arithmetic at the `layers.5.ffn_connection` write, (b) the pinned `MistralGDPAttention` conv/decay/clamp implementation at the first divergent byte (`token 0, head 0, channel 0`), and (c) true 2048/2049 sparse cache eviction with distinct cache identity across resume. Compare full 40-head balanced/unbalanced ownership only after the nested-shard size bound is relaxed or the pattern is run through per-rank loaders.

No tracked files, global configs, inputs or other worktrees were modified; generated shard, traces, binary and scratch were removed. No approvals, deployments or commits.
