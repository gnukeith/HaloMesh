# D304 REPORT — 5632-wide read output -> first GDP projection (head0 x, conv channel 0)

Owner `work/d304` only, lock/core 7
(`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7 COMMAND`), one job,
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`.
Strict `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Dev CPU only; no HIP/Cargo/network/service/hardware/real checkpoint/upstream execution/commits.
Evidence **L1 math/ordering + L3 host**. **Native parity is NOT claimed.**

## 1. Disposition

**PASS (conditional host proxy only)** — `RESULT: PASS checks=18 failures=0`;
independent Python oracle `ORACLE PASS checks=15 failures=0`.
The proven `[T][5632] BF16` wide-read layout is connected to the declared first GDP
projection for head0 x (704 BF16 channels: q 128 + k 3x128 + v 3x64) and q-conv channel 0
at native width D=5632 for T=1 and T=2. The projection arithmetic is D245's declared
ordered-FP32-dot + single-BF16-cast host proxy, **not** native checkpoint arithmetic.
Native and fused-MXFP8 paths refuse at the first undefined edge with exit 2.

Cost: one strict CPU compile + host run, generated fixture only (~8 MiB weights, no real
weights/payloads). Measured whole-runner cost: `elapsed=0.87 s`, `maxrss=170,016 kB`
(`time.txt`, hashed in `manifest.sha256`); repeated results were byte-identical. No timing, speed, TTFT, decode, prefill, full-model
or native-parity claim is made or may be inferred.

## 2. Command and bound inputs

```
cd work/d304 && ./run.sh
```

`run.sh` verifies `inputs.sha256` (47 files: named Q/me17, Q/d281, Q/d245, Q/d246, Q/d262
artifacts, M loader sources, P/params.json, all 13 P/flash headers, cycle/neurons
official-{model,wide_residual}.txt, Q/wave-c.md) and the 5 named lane manifests
(`me17`, `d281`, `d245`, `d246`, `d262`) with `sha256sum -c --quiet manifest.sha256`.
It compiles `d304.cpp` under lock 7, runs the proxy checks, runs `oracle.py`, checks
raw loader positive/negative controls and native/fused refusals, writes `results.txt`,
`oracle.txt` and `manifest.sha256`, and removes the binary/scratch.

At outset all named inputs were accessible and all five manifests passed. No unlisted
workspace was accessed. Hashes of artifacts are in `manifest.sha256`:
`d304.cpp 42104ae5…`, `oracle.py 40c9a599…`, `run.sh 5bd9c1e3…`,
`results.txt 015d7741…`, `oracle.txt 82bf0322…`, `inputs.sha256 eb80bad5…`.

## 3. Proven layout and declared shapes

* **Declared shapes** (13 `P/flash/*-header.bin` JSON headers, layer 0; `P/params.json` dim=5632):
  `attention.wq.weight BF16 [5120,5632]`, `wk [15360,5632]`, `wv [7680,5632]`,
  `q_conv1d.weight BF16 [5120,4]`; gdp `n_qk_heads=40`, `qk_head_dim=128`,
  `n_v_heads=40`, `v_head_dim=64`, `num_householder=3`, `conv_kernel_size=4`.
  M loader binds these as row-major row-split tensors (split_axis=1 uses dim0 rows and
  row stride `shape[1]`, `hm_ml5_loader.cpp:1093-1108`), so head0 x is rows 0..127 of wq,
  rows 0..383 of wk, rows 0..191 of wv = 704 rows, each 5632 BF16.
* **Read output layout**: `ME17/results.txt` LAYOUT declares `read=[T][5632]bf16
  hex=token_major_be32_words`; `D281/results.txt` INPUT_CONTRACT declares
  `read_norm=[T][H]bf16` with H=5632 token-major. Layout is proven.
* **linear_input**: in the non-CUDA/eager branch `wide_reads` returns
  `tuple((x, x) for x in normed)` (`official-wide_residual.txt:514-528`), so
  `linear_input == normed` bit-for-bit there. In the fused CUDA branch `linear_input`
  may be a `QuantizedActivation` with E4M3 data and swizzled E8M0 scales
  (`official-wide_residual.txt:84-112,529-576`); the `MistralGDPAttention` consumer body
  is absent (`official-model.txt:80`, call at `:524-528`) and `wqkv_gate` is not defined
  in the supplied source. That branch is refused, not invented.
* **Real ME17/D281 raw bytes**: only layout declarations and D281 `read_fnv` anchors are
  present in the named inputs (`t1-k10=5c1aecfa0cb8dd7f`, `t8-k10=23f1055ebf2f95b2`);
  the raw `[T][5632]` bytes are not shipped in the named directories and reproducing them
  requires unlisted workspaces (`me16`, `d243`, `me14`, `d199`, `e-match`), which the
  assignment forbids accessing. We did not fabricate them. `--normed-raw` is provided
  with exact size/FNV validation so the same executable can consume real bytes when the
  coordinator supplies them.

## 4. Conditional proxy vs executable refusal

Proxy (printed in `results.txt`, matching D245's declared host proxy):
`projection = ordered FP32 dot over j=0..5631 + single BF16 RNE cast`
(`d245/layer.cpp:87-96`); weight rows are a host pack of the declared separate head0
`wq/wk/wv` rows, **not** a native fused `wqkv_gate` layout; `conv0` uses
oldest->current taps (`past[0..2]` then current) and `silu = f32(u) *
f32(1/(1+exp(-double(u))))`, narrowed with BF16 RNE.

Executable refusals (all verified exit 2):
```
--mode native:
UNSUPPORTED earliest=gdp_projection_body_absent source=official-model.txt:80,524-528
UNSUPPORTED detail=accumulation_order_tile_fma_and_cast_placement_unpinned; d245_ordered_fp32_dot_single_bf16_cast_is_host_proxy_only
UNSUPPORTED next=conv_4tap_orientation_and_silu_narrow_unpinned; native_checkpoint_not_supplied_and_not_loaded
--mode fused:
UNSUPPORTED earliest=gdp_fused_mxfp8_linear_input_consumer_absent source=official-model.txt:80,524-528;official-wide_residual.txt:84-112,529-576
UNSUPPORTED detail=fused_wqkv_gate_packing_and_quantized_activation_cast_unpinned; separate_wq_wk_wv_rows_declared_by_M_and_headers
--normed-raw with wrong byte count or FNV:
REFUSED layout_size_mismatch ... / REFUSED fnv_mismatch ...
```

## 5. Expected vs observed (generated native-width fixture, T=1/2)

Fixture seeds `0x5731` (weights), `0x58a7` (x), `0x7a95` (taps); finite BF16 values with
exponents 121..126. x0 FNV `5ef2933f24d8f2e0`, x1 FNV `e1618e94754e6fc1`,
taps `3ebc,3f44,3f08,3db1`. All expectations below were observed.

| Check | Expected | Observed |
|---|---|---|
| T=1 token0 vs T=2 token0 | identical | `LAYOUT_CHECK ... diff=0` |
| Serial vs tiled reduction (tiles 16..512) | FP32 differs; BF16 may absorb | `fp32_diff=673..684/704` (T=1), `1356..1374/1408` (T=2); `bf16_diff=0 or 1/704`; 6/6 tiles nonzero FP32 |
| First channel row0, serial vs tiled512 | report FP32/BF16 | `serial_row0_fp=3fbf2de4 tiled512_row0_fp=3fbf2de0`, both `row0_bf=3fbf`; conv0 narrow both `3d8d` (order hidden at BF16 first channel on this fixture) |
| Projection cast RNE vs trunc | non-vacuous | total `329/704` BF16 words differ; row0 both `3fbf` |
| Conv channel0 rounding | narrow differs from no-narrow; RNE differs from trunc | T=1 `u=3e040f00 silu=3d8c8feb RNE=3d8d trunc=3d8c narrow_as_f32=3d8d0000`; T=2 token1 `u=bfaaf200 silu=be8e65a2 RNE=be8e trunc=be8e` |
| Conv tap orientation | reversed taps differ | T=1 `u=3e040f00->3f0c4400 narrow=3d8d->3eb2`; T=2 token1 `u=bfaaf200->c0fcc900 narrow=be8e->bb40` |
| Wrong weight row stride (5631/5633) | changes output | `fp32_diff=703/704 bf16_diff=702/704 first=r1`; row0 unchanged (`3fbf/3fbf`) |
| Wrong token stride (5633) | token0 unchanged, token1 changes | `T=1_token0_diff=0 T=2_token1_diff=703 first_t1=r0 row0_bf=c1c5/befa` |
| Mutate last used x word | changes output | T=1 `index=5631 bf16_diff=660/704 first=r0`; T=2 `index=11263 bf16_diff=643/704 first=r1` |
| Mutate guard/future x | no effect on computed tokens | `MUT_GUARD_X T1_diff=0 T2_diff=0`; `MUT_FUTURE_X T1_diff=0` |
| Past token dependence of token1 conv0 | changes | `MUT_PAST_X T2_conv0_narrow=be8e/be8f T2_conv0_u=bfaaf200/bf9fca00` |
| Mutate last used weight word | changes its row only | row0 col5631 `bf16_diff=1 first=r0`; row703 col5631 `bf16_diff=1 first=r703` |
| Mutate unused guard weight row 704 | no effect | `MUT_GUARD_W row=704 col=7 T1_diff=0` |
| Raw loader positive | accepted | T=1 `fnv=5ef2933f24d8f2e0`, T=2 `fnv=4e4215afec67336a` |
| Raw loader wrong size/FNV | refused exit 2 | `REFUSED layout_size_mismatch`, `REFUSED fnv_mismatch` |
| Native/fused modes | refused exit 2 | `UNSUPPORTED earliest=...` (both) |
| Independent Python oracle | byte-exact witnesses | `ORACLE PASS checks=15 failures=0` |

## 6. Negative / edge controls and gaps

All negative and edge controls above ran and are recorded in `results.txt`; the
independent oracle recomputed row0 serial/tiled512, trunc, and conv0 witnesses from the
fixture without sharing C++ code. No test was skipped or weakened.

Gaps/uncertainty:
* Native GDP projection accumulation order, tile size, FMA/cast placement, fused
  `wqkv_gate` weight packing, and MXFP8 `linear_input` consumer/cast are absent from the
  supplied source. D245's ordered dot + single BF16 cast is a proxy; no native parity.
* Conv 4-tap orientation and SiLU narrowing are unpinned; the reversed-tap control shows
  the ambiguity is output-visible. Device `exp`/sigmoid realization is not pinned.
* Real ME17/D281 raw `[T][5632]` bytes were not present in the named inputs; the
  executed fixture is generated, not the checkpoint/ME17 bytes. The D281 FNV anchors are
  recorded as external claims only. `--normed-raw` is ready for coordinator-supplied bytes.
* Scope is T=1/2, head0 only, conv channel0 only; other heads, gate/wo, recurrence and
  full model are out of scope. No checkpoint was loaded; no upstream code was executed.
* Tiled-vs-serial differences were observable in FP32 (673+ rows) but hidden at the BF16
  first channel on this fixture; a fixture with BF16-midpoint cancellation would be
  needed to make projection order visible at BF16 row0.

## 7. Integration and named next test for Coordinator E

Retain `work/d304/{PLAN.md,REPORT.md,d304.cpp,oracle.py,run.sh,inputs.sha256,results.txt,oracle.txt,time.txt,manifest.sha256}`.
Coordinator E is integration owner and consumer; no review authority is claimed.

Named next test:
1. If the real ME17/D281 `[T][5632] BF16` raw read bytes can be placed in an authorized
   input path, run `./run.sh`-verified `d304-host --normed-raw <file> --T 1 --expect-fnv
   5c1aecfa0cb8dd7f` (and T=2 if bytes exist) to replace the generated fixture with the
   real read output; compare the same proxy witnesses and layout/FNV.
2. Obtain the missing `MistralGDPAttention` projection body (accumulation/tile/cast,
   `wqkv_gate` packing, MXFP8 dynamic quant/scale layout) or one target-device dump of
   head0 `h0.x` first 128 words + conv pre-narrow word for T=1/2; then compare against
   these serial/tiled/BF16/conv-rounding witnesses. Until that edge is pinned, native
   qualification remains refused.
