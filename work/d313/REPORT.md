# D313 REPORT — leased W2 responses -> 5632 norm/linear producer -> D304 first projection

**Verdict: PASS (conditional L1 math/ordering + L3 host synthetic only).**
`RESULT: PASS checks=7258 failures=0`; g++ 16.2.1 and clang++ 23.1.8 outputs are byte-identical
(`results.txt` == `results_clang.txt`, sha256 `3be86b67…f8708b7`). Both executable refusals
(`--mode native`, `--mode fused`) exit 2 with identical output under both compilers.
No native parity, checkpoint, target, speed, TTFT, decode, prefill, or full-model claim is made.

## 1. Command, inputs, and cost

From `work/d313` in the isolated checkout:

```
bash run.sh
```

`run.sh` verifies 37 assigned input hashes (`inputs.sha256`), 16 build-only transitive
compile-dependency hashes (`buildonly.sha256`), and the supplied manifests for
`d295 d304 d281 me17 d245 d246 d262 d273 e224` (all pass). All named inputs were accessible at
outset; none missing. Build-only transitive headers are pinned/disclosed and are not treated as
new evidence. No pinned input, tracked file, service, target, network, hardware, checkpoint, or
real payload was touched. No commits or delegation.

Strict flags: `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Compilation and every substantial run are serialized on
`flock -x cycle/limits/5 taskset -c 5`. Generated fixtures, binaries, and `.run` scratch are
removed at exit. Runtime limit: `ulimit -c 0 -f 16384 -v 665600` (650 MiB).

Measured whole-runner cost (`time.txt`):
- g++: `wall_s=20.66 maxrss_kb=644936`; clang++: `wall_s=19.29 maxrss_kb=645092` (< 665600 KiB).
- `RUN_TOTAL wall_s=67` for `run.sh` (compile both, both complete runs, refusals, manifest prep).
- Logical costs are summed in `results.txt` (`COST_TOTAL`, `PROJ_TOTAL`): 4 arms, 60 rows,
  240 slot-check calls, 13,440 asc words, 120 digest rows / 701,898,240 B, 240 route checks,
  92,160 part mul + 92,160 part add, 110,592 B wire, 36,864 B latent, 67,584 B read,
  351,133,440 B total copy extra, 350,949,120 B summed peak snapshot, 10,320 B summed peak
  lease metadata, 60/60 consumer pins; 28 projection passes, 24 tiled summaries,
  333,053,952 B weight loads, 473,088 B x loads, 166,526,976 muls + adds.
- D304 head0 used weight bytes 7,929,856; storage 7,952,416 B (includes 2 guard rows/16 guard words).

## 2. Connected path and carried provenance

The driver regenerates the pinned D295 path (D295 adapter symbols included directly,
`d295_adapter.hpp`; D273 leases; actual e224 masked/dense4/D5 host replay; ME16 F32_F32 Asc
rank reduction; ME14 1536 norm/up/shared/fused write; D262 5632 read norm) at **top-k=10,
G=224, N=1536, K=7168, T=1 and T=2**, with 10 whole active experts across ranks 171/171/170 and
both tokens sharing the same 10 experts (T=2 has 20 slots, 10 unique experts). Linkage uses the
unmodified pinned `Q/d304/d304.cpp` through `d304_link.cpp`; no D304 arithmetic was copied.

Producer evidence carried to the last consumer:
- **Epoch/layer/group**: `ProducerParams` and wire header must equal the D295 key
  (`layer=10, group=8, epoch=7`); individual row tags are rechecked by `d295::wire_check`.
- **Ownership/routing**: per-gslot token/k, expert, owning rank, `local_rec`, `z`, `wslot`,
  record/tag checks are rechecked before and after projection; `me14::validate_slots` and
  `me16::validate_operands` run before the tail.
- **Live leases**: persistent arm acquires per-row consumer table/D5 pins in
  `extract_window`; `pins_validate` executes before and after projection; pins are released
  only by `finish_release` after the last consumer succeeds. Active table/D5 leases are
  verified zero; runner/consumer balances and second-release rejections are recorded.
- **Payload binding**: per-slot F32 y-row FNV digests, rank-partial wire FNV, and the final
  `[T][5632] BF16` read FNV are captured from the producer and rehashed at the last consumer
  pre/post projection. A same-stamp payload change is refused; no D304 output is published.
- **5632 producer descriptor**: width=5632, activation row stride=5632, D304 weight row
  stride=5632, BF16 dtype, T match, and eager `linear_input == normed` alias
  (`ProducerParams.normed == linear_input`, equal digest) are required before projection.
  The official non-CUDA `wide_reads` branch returns `(x, x)` for normed/linear_input
  (`official-wide_residual.txt:514-528`); our `read_norm_single` output is the host proxy for
  that producer. Fused `QuantizedActivation` input is refused (see §5).

## 3. Expected vs observed — positive path

| Check | Expected | Observed |
|---|---|---|
| Inputs/manifests | all accessible, 9 manifests pass | `INPUTS OK: 37 assigned hashes + 16 build-only transitive hashes + 9 manifests` |
| Fixture | 10 active whole experts, 3 ranks 171/171/170, 224 groups | `FIXTURE active=10 ranks=171/171/170 N=1536 K=7168 G=224 topk=10 rec=5849216/5849088` |
| D304 unchanged control | D304 witnesses `serial row0 fp 3fbf2de4`, `tiled512 fp 3fbf2de0`, BF16 both `3fbf`, conv0 narrow `3d8d` | `D304_CONTROL ... witness_ok=1` |
| T=1 top-10 plan | 1 window, 10 slots, rows 4/3/3, 10 experts, asc=224/row, non-127 asc present | `CASE name=T1_top10 ... slots=10 ... asc_words=2240 asc_non127=2077 asc_negzero=0`; `rows_r0/r1/r2=4/3/3` |
| T=2 top-10 plan | 1 window, 20 slots, rows 8/6/6, 10 unique experts (10 shared slots), asc=224/row | `CASE name=T2_top10 ... slots=20 ... shared_slots=10 ... asc_words=4480 asc_non127=4174`; `rows_r0/r1/r2=8/6/6` |
| Producer bind T=1 | width/stride 5632, BF16, linear alias, layer/group/epoch 10/8/7 | `PRODUCER T1 ... normed_fnv=1a4916cad41b1a0e linear_fnv=1a4916cad41b1a0e read_fnv=1a4916cad41b1a0e linear_input_alias_normed=1`; guard pass=1, payload_checks=24, lease_checks=40 |
| Producer bind T=2 | same, T=2, 44 payload checks, 80 lease checks | `PRODUCER T2 ... normed_fnv=453928afac2fd7a3 linear_fnv=453928afac2fd7a3 read_fnv=453928afac2fd7a3`; guard pass=1, payload_checks=44, lease_checks=80 |
| T=1 stage FNVs (latent/normed1536/routed/shared/streams/read) | regenerated actual outputs | `00d8aa4e2e027b1b / 458f9ac95fa73477 / 4d1c83667bb0ab62 / 66db30cb01387fdb / 2df7440f68481198 / 1a4916cad41b1a0e` |
| T=2 stage FNVs | regenerated actual outputs | `0b0066b0284d77b1 / 3e52693b3ae33c60 / 76596cd03bd542a6 / bcb1f02eee5a291a / 4aebdb841c581995 / 453928afac2fd7a3` |
| T=1 raw y / partial / dest / state | regenerated, exact | y_digests `394c904029048fe4`, part `263b620e3ef7d716`, dest `87cc42ebb1309dc3`, state `95f14294043178cd`; D262 indep read_diff=0; ME14 join diffs 0 |
| T=2 raw y / partial / dest / state | regenerated, exact | y_digests `11472064a6edb85f`, part `738ac30250c1debb`, dest `93e9582ebe003d90`, state `7245dbbd61b3ba6b`; D262 indep read_diff=0; ME14 join diffs 0 |
| Persistent vs full-copy | outputs/states/counts/projection bit-identical; copy pays bytes, leases pay pins/meta | `COMPARE ... exact_contract=1 outputs_equal=1 states_equal=1 counts_equal=1 projection_equal=1` for T=1 and T=2; T=1 copy extra 117,044,480 B, peak meta lease 4,160 B; T=2 copy extra 234,088,960 B, peak meta lease 6,160 B; active table/D5 leases zero |

Shared persistent arm accounting (`results.txt`):
- T=1: rows=10, meta_fields=220, digest_rows=20 / 116,983,040 B, route_checks=40,
  part_mul=part_add=15,360, wire=18,432 B, latent=6,144 B, read=11,264 B;
  table_acq_rel=40/40, flight=10/10, d5=20/20, pins=20/20, second_rej=40.
- T=2: rows=20, meta_fields=440, digest_rows=40 / 233,966,080 B, route_checks=80,
  part_mul=part_add=30,720, wire=36,864 B, latent=12,288 B, read=22,528 B;
  table_acq_rel=50/50, flight=10/10, d5=40/40, pins=40/40, second_rej=50.
- Copy arms: T=1 copy=117,044,480 B (snap 116,983,040 B, peak_snap same);
  T=2 copy=234,088,960 B (snap 233,966,080 B, peak_snap same); pins=0/0, peak_meta=0.
  `copy = snap + slots*N*4` exact; persistent T1/T2 copy bytes 0.

## 4. D304 scalar vs tiled conditional projection (producer-bound only)

All projection runs below occurred only after `pre` producer validation passed, and the result
was revalidated (`post`) before return. No projection output was published on any refusal.
Scalar = ascending `j=0..5631` ordered FP32 dot + single BF16 RNE cast (`tile=0`); tiled =
per-tile FP32 partials summed in tile order, tiles 16/32/64/128/256/512, BF16 RNE.

Scalar witnesses:
- T=1 token0: head0_x FNV `62de4911f5a300ad`, row0 fp `c217559c`, row0 bf `c217`,
  conv0 `u=c050ce00 silu=bdf66858 narrow=bdf6`.
- T=2 token0: FNV `7e5f1db936220d19`, row0 fp `401549dc`, bf `4015`,
  conv0 `u=3e4e0a00 silu=3de2b2ae narrow=3de3`.
- T=2 token1: FNV `1efa98ab6d92e149`, row0 fp `c0f5e0aa`, bf `c0f6`,
  conv0 `u=3f128a00 silu=3ebb5ef9 narrow=3ebb`.
  Token1 conv0 uses token0's scalar/tiled channel-0 BF16 value as `past[2]` (oldest→current
  taps `3ebc,3f44,3f08,3db1`); token0 past is zero.

| Case | Tile | FP32 diff vs scalar | BF16 diff vs scalar | First FP32 diff | Conv0 narrow vs scalar |
|---|---:|---:|---:|---|---|
| T1 | 16 | 687/704 | 0/704 | t0/r0 `c217559c`/`c217559a` | `bdf6` == `bdf6` |
| T1 | 32 | 672/704 | 0/704 | t0/r0 `c217559c`/`c217559f` | `bdf6` == `bdf6` |
| T1 | 64 | 678/704 | 0/704 | t0/r0 `c217559c`/`c21755a3` | `bdf6` == `bdf6` |
| T1 | 128 | 674/704 | 0/704 | t0/r0 `c217559c`/`c21755a1` | `bdf6` == `bdf6` |
| T1 | 256 | 689/704 | 0/704 | t0/r0 `c217559c`/`c21755a3` | `bdf6` == `bdf6` |
| T1 | 512 | 675/704 | 0/704 | t0/r0 `c217559c`/`c21755a0` | `bdf6` == `bdf6` |
| T2 | 16 | 1365/1408 | 0/1408 | t0/r0 `401549dc`/`40154956` | t0 `3de3`, t1 `3ebb` (both equal scalar) |
| T2 | 32 | 1360/1408 | 0/1408 | t0/r0 `401549dc`/`4015494e` | equal |
| T2 | 64 | 1367/1408 | 0/1408 | t0/r0 `401549dc`/`40154956` | equal |
| T2 | 128 | 1357/1408 | 0/1408 | t0/r0 `401549dc`/`40154970` | equal |
| T2 | 256 | 1351/1408 | 0/1408 | t0/r0 `401549dc`/`40154954` | equal |
| T2 | 512 | 1347/1408 | 0/1408 | t0/r0 `401549dc`/`40154968` | equal |

**BF16/FP32 distinction:** on this regenerated producer fixture, reduction order is visible in
FP32 at row 0 and in 672–689/704 (T1) or 1347–1367/1408 (T2) rows, but **completely hidden at
the BF16 projection output** (0 differing words for every tile) and at the BF16 conv0 narrow
channel. The order is still non-vacuous in FP32 and is reported as an official unknown; no
native tile/serial choice is claimed. All tiled head0 FNVs equal the scalar FNV per token.

## 5. Negative / edge controls and executable refusal (all executed)

All controls report `tail_published=0` and have empty scalar/tile/conv outputs.

| Control | Expected | Observed error |
|---|---|---|
| swapped_route (gslot/tag swap) | refuse | `route_mismatch detail=0x0` |
| swapped_y_same_stamp (valid tags, swapped y rows) | refuse | `payload_mismatch detail=0x0` |
| wrong_width_stride_x_plus1 / minus1 | refuse before projection | `width_stride detail=0x16001601` / `0x160015ff` |
| wrong_width_stride_w_plus1 / minus1 | refuse before projection | `width_stride detail=0x16001600` (both) |
| same_stamp_wrong_payload_y/wire/read5632 | refuse | `payload_mismatch detail=0x0` / `0x10000` / `0x20000` |
| wrong_epoch (wire header) | refuse | `stale_completion detail=0x3` |
| wrong_epoch_tag (per-slot tag) | refuse | `stale_completion detail=0x0` |
| wrong_owner (tag rank changed) | refuse | `wrong_owner detail=0x0` |
| linear_input_not_alias / null | refuse | `linear_alias detail=0x5` |
| lease_invalid_between_consumers (one live pin released before final consumer) | refuse, no publish | `lease_invalid detail=0x0`; cleanup `active_table=0 active_handles=0` |
| unguarded x stride 5633 witness | must differ if guard bypassed | `T=2_token1_bf16_diff=704/704 first=r0` |
| unguarded weight stride 5633 witness | must differ if guard bypassed | `T=1_token0_bf16_diff=702/704 first=r1` |
| D262 independent read | 0 diff | `read_diff=0` on all arms |
| ME14 join reference | 0 diff across latent/normed/routed/shared/streams | all 0 |
| D304 native/fused refusal | exit 2, first unavailable field | both compilers identical, exit 2 |

Executable refusal files:
- `native_refusal.txt`:
  `UNSUPPORTED earliest=gdp_projection_body_absent source=official-model.txt:80,524-528`
  plus detail naming unpinned accumulation/tile/FMA/cast; D262 producer `RMSNorm`/`tl.sum`
  reduction order and eager RMSNorm body; next conv 4-tap orientation and SiLU narrow.
- `fused_refusal.txt`:
  `UNSUPPORTED earliest=gdp_fused_mxfp8_linear_input_consumer_absent source=official-model.txt:80,524-528;official-wide_residual.txt:84-112,529-576`
  plus unpinned fused `wqkv_gate` packing / `QuantizedActivation` cast.

**First unavailable field in the connected native chain:** `gdp_projection_body_absent`
(`MistralGDPAttention` class body absent at `official-model.txt:80,524-528`), after the
source-reachable eager producer alias `linear_input == normed` (`official-wide_residual.txt:514-528`).
The producer itself remains a host proxy: its native arithmetic is blocked earlier by the
unsupplied eager RMSNorm body and unspecified `tl.sum` reduction order (`official-wide_residual`
fused kernel; D262 stop point). Thus the first native edge to refuse in this connection is the
D304 projection body, while producer native parity is also explicitly unclaimed.

## 6. Official unknowns, gaps, and uncertainty

- Native GDP projection accumulation order, tile size, FMA/cast placement, and fused
  `wqkv_gate` weight packing are absent; D245 ordered FP32 dot + single BF16 cast is a host
  proxy only. Conv 4-tap orientation and SiLU/BF16 narrowing are unpinned.
- `wide_reads` non-CUDA eager branch is source-reachable as `(normed, normed)`; the eager
  RMSNorm class body and torch matmul internals are not supplied. D262 `read_norm_single` is a
  host transcription; its sequential variance order is not a native Triton order claim.
- Real ME17/D281 raw `[T][5632]` bytes were not present in the assigned inputs; all bytes here
  are regenerated synthetic data. No checkpoint, payload, device, target, wire dtype, GEMM
  order, or full-model run occurred. No full-model baseline is qualified.
- Fixture uses 10 whole experts shared across both T=2 tokens; T=1 and T=2 are one window each.
  Peak RSS is close to the 650 MiB limit (max observed 645,092 KiB vs 665,600 KiB); cost
  accounting includes both persistent and full-copy arms and all negative/refusal runs.
- Build-only transitive headers required by the pinned D273/D262 adapters were compiled but
  are disclosed separately and not used as new evidence.

## 7. Integration / named next test (Coordinator E owns)

Retain `work/d313/{PLAN.md,REPORT.md,d313.cpp,d313_main.cpp,d304_link.cpp,run.sh,inputs.sha256,buildonly.sha256,results.txt,results_clang.txt,time.txt,native_refusal.txt,fused_refusal.txt,manifest.sha256}`.
No input was edited; no commit, approval, or deployment is claimed.

Named next test: on target gfx1151, run the same T=1/T=2 top-k=10 lease-carried producer →
5632 eager read/RMSNorm → D304 first-projection chain with real M spans/leasable records and
pin the first unavailable native field (GDP projection body / reduction and cast placement, or
conv tap/SiLU). A single device dump of token0/1 head0 `h0.x` first 128 words plus conv
pre-narrow word (`u`, SiLU, BF16) against the scalar/tiled witnesses here decides the native
tile/reduction arm; until then compare only conditional host proxy outputs and refuse
native/fused modes as above.

## 8. Scan dispositions and cleanup

- `ml_redflag_scan.py --files ...`: 3 hits — 2 HIGH `DESTRUCTIVE` on `run.sh` `rm -rf "$lane/.run"`
  (justified: removes only this lane's own `.run` scratch directory, created immediately above);
  1 CHECK SEED on the inherited D262 fixture generator seed (justified: one deterministic
  generated fixture, not a sweep or best-of selection).
- `perf_redflag_scan.py --files ...`: 44 hits — 2 HIGH false positives: `CORRECTNESS_SKIPPED`
  matched the explicit `no_checkpoint=1 host_proxy_only=1` caveat, not a disabled check;
  `DEBUG_BUILD` matched the mandated optimized strict flags (`-O3 -DNDEBUG`); 42 CHECK
  `LOGGING_IN_PATH` false positives on host-only test-driver diagnostics, no GPU/token hot path.
- `find_litter.py work/d313`: 3 candidates (PLAN.md, REPORT.md, results.txt) are required
  assignment deliverables; kept. `.run` binaries/objects/scratch removed by `run.sh` trap; no
  processes, listeners, containers, config changes, or input/tracked edits were created.
