# D281 REPORT — join ME16 rank partials -> affine 5632 -> ME14 write -> D262 read

Lane `work/d281`, core/lock 5, one job, `flock -x <cycle>/limits/5 taskset -c 5`,
`ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`.
Strict `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
Dev CPU only. No HIP/Cargo/network/service/hardware/real weights/approvals/commits/delegation.
Evidence **L1 math/ordering + L3 host**. **Native qualification REFUSED** (see §7).
No speed/TTFT/decode/prefill/model claim is made or may be inferred.

## 1. Disposition

**PASS** — `RESULT: PASS checks=148 failures=0`; g++ 16.2.1 and clang++ 23.1.8 outputs
byte-identical (`results.txt` == `results_clang.txt`, sha `b0d729b4…`). Repeated g++ runs:
`elapsed=4.21–6.10 s`, `maxrss=144,892–144,900 kB` (~142 MiB < 650 MiB), includes ME16
generation, hex parse/replay, all tail variants, checks (`time.txt` holds the last run).
One core, one job. Binaries removed.

**Joined chain (exact order):**

```
D243 W2 rows y[gslot][1536] (actual in-process ME16 fixture, 17 whole experts)
  -> ME16 per-rank partial inverse (plan.inv_rank/inv_weight, slot order inside rank)
  -> me16::reduce_span F32_F32 ascending ((p0+p1)+p2), rank_add NaN priority -> [T][1536]
  -> me14::latent_norm (BF16 [1536] weight, host-double rsqrt)
  -> me14::up_proj_rows (BF16 [5632][1536], row slices 1878/1877/1877)
  -> d199::shared_reduce (3 ranks x S splits, S=1 and S=8) -> BF16 [T][5632]
  -> d199::combine_rank_fused -> d175::wide_write_fused (f32 shared+routed, f32 FMA,
     one BF16 store; streams_in [T][3][5632] -> streams_out [T][3][5632])
  -> d262::read_norm_single (sigmoid factor BF16, fma mix, BF16 mix cast, RMSNorm)
```

`T=1,8`, `topk=10`, `R=3`, `N=1536`, `K=7168`, `G=224`, `H=5632`, `S_res=3`,
`eps=1e-5`, `max_forget=0.1`, `routed_scale=3.16`. Shared branch included at **S=1 and
S=8** ("where supported" by ME14/D199 `reduce_splits` S=1/2/4/8). `T=1,8` recipes and
byte layout are identical to ME16; `y` is D243's body at native geometry (5,849,088 B).

## 2. Single command + executable replay

```
cd work/d281 && ./run.sh
```
Verifies 51 pinned input hashes, 7 lane manifests + `me16/generated.sha256`, builds/runs
g++ and clang++ under lock 5, requires identical output, runs the two hex replays,
writes `manifest.sha256`, removes objects/binaries.

Replay mode (also executed by `run.sh` into `replay_t1.txt` / `replay_t8.txt`):
```
./d281-host --from-hex Q/me16/d262_input_t1-k10.hex
./d281-host --from-hex Q/me16/d262_input_t8-k10.hex
```
`--from-hex` parses the token-major fp32-bit hex (`# case=... T=...`, 8 words/line,
32-bit IEEE bits), runs affine + shared S=1 + write + D262 read, prints stage FNV and
`read_fnv`. Both match the in-process `BASE` `read_fnv` exactly (run.sh asserts it).

## 3. Input contract (per case)

* `y[gslot][N]` FP32: `gslot = token*topk + k`, rows from `d243::oracle_w2_row` with
  `act[j] = (h32(m,k,j,0xac7)%2001-1000)/256`, `asc[g] = E8M0(120 + h32(m,k,g,0xa5c)%15)`;
  padded token row all `+0` (no launch). `part[R][T][N]` FP32: partial starts `+0`, slot
  order `dst=fadd(dst,fmul(w,y))`; ME16 reduce over `p[0],p[1],p[2]` ascending.
* `latent[T][N]` FP32 token-major; `norm_w[N]` BF16 (ME14/D262 seed `0x4d453134`),
  `up[H][N]` BF16 same seed; `shared[R][S*T*H]` FP32 (`gen_shared(T,S,0x51ed+T)`);
  `streams_in[T][3][H]` BF16 same seed; write/retention logits `{0.25,-0.75,1.5}` /
  `{1.25,-0.5,0.125}`; read_logit BF16 `{0xbfe8,0xbff3,0xbff3}`; read norm weight BF16
  seed `0xd2620001`; `shared` branch S=1/S=8; reduce_update=true (false is bit-neutral).
* hex intermediate: 4 `#` header lines (`T=`, `case=`, layout/mode) + `T*N` big-endian
  textual 32-bit words, 8/line, token-major.

## 4. Exact stage bits vs frozen components (all 0 diffs)

| Check | t1-k10 | t8-k10 |
|---|---|---|
| in-process ME16 merged vs frozen `d262_input_*.hex` | 0 / 1536 words | 0 / 12288 words |
| hex FNV (runtime) | `0c5497fbcc12bca8` | `47240179f7be7364` |
| hex replay tail+read vs in-process | 0 latent/normed/routed/streams/read | same 0 |
| real `me14::join` (rank-partial + F32 latent) vs our tail, S=1 | latent/normed/routed/shared/streams 0 | 0 |
| same, S=8 | 0 | 0 |
| `streams_out` vs `d262::fused_write_ref` | 0 | 0 |
| D262 read vs `d262::indep::run` | 0 | 0 |

Stage FNV (runtime, S=1): t1 `latent=0c5497…`, `normed=b7161371daf42378`,
`routed=ff262c8bb2296b83`, `shared=66db30cb01387fdb`, `streams=6a75dd8c5d620b5a`,
`read=5c1aecfa0cb8dd7f`; t8 `latent=472401…`, `normed=4ffb469d43073072`,
`routed=659a06a6204864f3`, `shared=53d50a81180551f5`, `streams=e1ede04c62c6a44f`,
`read=23f1055ebf2f95b2`.

Shared S=1 vs S=8 (supported both, real ME14 exact each): t1 shared diff
5628/5632 @t0/n0 (`c01b/c0b2`), streams 16861/16896 @t0/s0/n0, read 5619/5632 @t0/n0;
t8 45028/45056, streams 134982/135168, read 44956/45056. Dropping shared changes
streams 16849/16896 (t1), 134858/135168 (t8); reduce_update true/false 0 diff (f32 add
commutes on finite). The split-tree S choice is itself observable; S=1 is the base.

## 5. Effects separated (earliest row = token/stream/row of first diff)

**Rank order** (all propagate through full tail+read):

| case | variant | latent | normed | routed | streams | read |
|---|---|---|---|---|---|---|
| t1 | slot (D187) | 964/1536 @t0/n0 `4b1d6571/4b1d6572` | 0 | 0 | 0 | 0 |
| t1 | rotated `((p1+p2)+p0)` | 466 @t0/n1 | 0 | 0 | 0 | 0 |
| t1 | descending `((p2+p1)+p0)` | 466 @t0/n1 | 0 | 0 | 0 | 0 |
| t8 | slot | 5746/12288 @t0/n0 | 0 | 0 | 0 | 0 |
| t8 | rotated | 1813 @t0/n1 | 0 | 0 | 0 | 0 |
| t8 | descending | 1813 @t0/n1 | 0 | 0 | 0 | 0 |

Reproduces ME16's 964/1536 and 5746/12288 exactly. **Finding:** rank order changes the
FP32 latent at 1 ulp, but the BF16 `latent_norm`/BF16 up-proj/write **absorbs every
difference on this fixture** — final read 0 diff. It is a latent-boundary precision fact,
not a final-stream difference here.

**ME14 pinned default competitor** (slot order + BF16 latent): latent 1535/1536 (t1)
and 10751/12288 (t8), normed 394/2662, routed 3147/21521, streams 7381/50230 @t0/s0/n1
(t1) / @t0/s0/n2 (t8), read 2376 @t0/n1 (`bf62/bf60`) / 16040 @t0/n2 (`bedb/bedf`).
Identical downstream to `wire=F32_BF16` (slot order hidden under BF16 latent, as above).

**Wire precision** (fabric 4 modes, rank ascending; baseline F32_F32):

| case | mode | latent | normed | routed | streams | read |
|---|---|---|---|---|---|---|
| t1 | BF16_F32 | 1535 @t0/n0 | 541 @t0/n1 | 3095 @t0/n1 | 7195 @t0/s0/n1 | **2353 @t0/n1 `bf62/bf60`** |
| t1 | F32_BF16 | 1535 @t0/n0 | 394 @t0/n0 | 3147 @t0/n1 | 7381 @t0/s0/n1 | **2376 @t0/n1** |
| t1 | BF16_BF16 | 1535 @t0/n0 | 678 @t0/n0 | 3385 @t0/n0 | 8111 @t0/s0/n0 | **2611 @t0/n0 `be79/be7b`** |
| t8 | BF16_F32 | 10751 @t0/n0 | 3883 @t0/n1 | 21602 @t0/n1 | 50400 @t0/s0/n4 | **16204 @t0/n4 `be9e/be9f`** |
| t8 | F32_BF16 | 10751 @t0/n0 | 2662 @t0/n0 | 21521 @t0/n1 | 50230 @t0/s0/n2 | **16040 @t0/n2** |
| t8 | BF16_BF16 | 10751 @t0/n0 | 4745 @t0/n0 | 23505 @t0/n0 | 56681 @t0/s0/n0 | **18321 @t0/n0 `bea1/bea3`** |

Unlike rank order, wire rounding reaches the final stream and read with distinct earliest
rows; F32_BF16 and BF16_F32 have the same latent diff count but different bits/rows.

**RMS reduction** (D262 `sum_sq_variant` on the joined `streams_out` S=1; mix_diff=0 all):

| case | variant | normed diff | variance first token (bits) |
|---|---|---|---|
| t1 | seq (base) vs tree8192/pairH/warp512 | 0 (all three) | t0 differs `41409a9c/41409ae0` (BF16 output hidden) |
| t8 | seq vs tree8192/pairH/warp512 | **11/45056 @t0/n198 `be15/be16`** | t0 `413bcc8d/413bccc3` |
| t8 | rsqrt_float vs double | 0 | inv differs t6 `3e9a6eac/3e9a6ead` |

RMS reduction is therefore output-visible at T=8 (11 words, earliest t0/n198), zero at
T=1 normed but variance already differs; rsqrt float/double is hidden on this fixture
(D262 synthetic witness `x=8.3125` shows it can differ). These are separate from rank/wire:
mix is bit-identical, only variance→inv→normed changes.

## 6. Negative / edge controls (all executed)

| Control | Observed |
|---|---|
| scale: E8M0 byte `ne.s[0]^=1` on slot 0 expert 0 | y row diff 1 @n0, latent diff 1 @t0/n0 (`4b1d6750/4b1d6572`); `s=255` -> oracle err 12 (`scale|result`, bit 4 set) |
| mask: D187 `build_union_masks` vs independent OR | mismatch 0; live slot bit flip -> union diff 1 @z0/g0; masked oracle all-live == dense 0; drop group 0 -> row diff 1158/1536 @n0 |
| layout: stream-major `[S][T][H]` reinterpretation | T=1 0 (layouts equal); T=8 read diff 44964/45056 @t0/n0 `beb5/bea3` |
| rank order | slot 964/5746, rotated/desc 466/1813 (table §5) |
| shared drop | t1 streams 16849/16896, read 5613/5632; t8 streams 134858/135168, read 44913/45056 |
| shared S=1 vs S=8 | differs (table §4), both exact vs ME14 join |
| reduce_update true vs false | streams 0 diff |
| hex header/word count | T/case/words checked; replay tail+read 0 |
| ME16 self-check | generic Asc F32 == `me16::reduce_span` 0; `validate_operands` Ok |

## 7. Native qualification — REFUSED (unresolved operations, earliest rows)

1. **Wire precision** (fabric exposes 4 modes, all differ): T=8 read earliest
   `BF16_F32 @t0/n4`, `F32_BF16 @t0/n2`, `BF16_BF16 @t0/n0` (§5). No target evidence
   selects one mode, so a device comparison against F32_F32 alone is not a parity test.
2. **RMSNorm variance reduction order** (`tl.sum` over 8192 lanes): T=8 joined output
   earliest read diff `t0/n198` (`be15/be16`); T=1 variance differs at t0 (`41409a9c` vs
   `41409ae0`) though BF16 norm hides it. D262 T=2 witnessed 3/11264. Unpinned.
3. **`routed_expert_up_proj` GEMM accumulation order**: host pins ascending FP32 no-FMA
   per rank slice; device GEMM order not supplied (latent/normed/read edges already show
   BF16 sensitivity, e.g. normed 394–4745 words differ on wire variants).
4. **Device `exp`/`tldevice.rsqrt` and denorm mode**: D262 exhaustive BF16-logit scan
   showed 0 diff for two 0.5–1 ulp exp realizations, but a coarser device exp/rsqrt and
   denorm mode remain unproven; rsqrt float/double inv differs at t8 token 6.
5. **Eager vs fused residual caller** (`wide_reads` non-CUDA branch): fused pinned here
   per ME14/D262; eager branch differs (ME14 5,604/16,896 smallest; D262 eager write
   84,662/168,960 words) and the fused-AR op is absent. Still open for native selection.
6. **Shared split S** (S=1 vs S=8) is itself bit-observable (read 5619/5632 t1,
   44956/45056 t8); whichever S the target launch uses must be fixed before parity.

No device claim is made. Next named test: on three gfx1151 ranks with ME16/ME14 fixtures,
dump `tl.sum` tree/result for the T=8 row `t0/n198` and the four wire modes; compare the
pre-ship joined path (S fixed, mode fixed) bitwise against device at the four boundaries
latent → normed → routed/shared → read.

## 8. Cost / limits / artifacts

Measured run cost (repeated, exact last run in `time.txt`): `elapsed=4.21–6.10 s`,
`maxrss=144,892–144,900 kB`, one core; active 17 whole experts 99,434,496 B
body, per-case fixtures `up` 17.3 MB + streams/norm ~0.3 MB, shared S=8 t8 ~4.3 MB
(peak dominated by experts, fits 650 MiB). No timed-work exclusions; no scratch files left.

Lifetime/eviction is D273's lane and is not redone. Real weights/payloads untouched;
`T=1,8`, `topk=10` only; host arithmetic only.

Artifacts: `PLAN.md`, `REPORT.md`, `d281.cpp`, `d281_main.cpp`, `run.sh`,
`inputs.sha256` (51 pinned hashes incl. build-only transitive headers `d186/d169_bridge`,
`d204/d204_join`, `d207/d207_d5_loader`, `d185/d185_bridge`, `d182/w2_planner`,
`d202/src/d168_mapper` disclosed), `results.txt`/`results_clang.txt`, `replay_t1.txt`,
`replay_t8.txt`, `time.txt`, `manifest.sha256`.
