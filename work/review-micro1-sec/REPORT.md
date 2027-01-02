# Stage 2/3 Pre-Deploy Security, Safety & Benchmark-Integrity Review

[Local workflow details omitted.]
**Scope:** 6 standalone gfx1151 microbench binaries, read-only static + CPU2-pinned checks
**Method:** SHA-256, `ldd`/`readelf` (direct NEEDED + all UND syms), `strings` PII/import scan,
`audit_isa.py` (llvm-readelf metadata + objdump; 1 image/binary), full source read of all `.hip`/`.hpp`,
generator-replicated size estimates (`taskset -c 2 nice -n 19 ionice -c 3 python3`). No target-node/GPU
execution and no `hipcc` was run.

## Verdict Table

| # | Binary | SHA-256 | ISA audit | Flush / parity gate | Peak host+GPU | Verdict |
|---|---|---|---|---|---|---|
| 1 | `df11_bench` | **MATCH** `6881f867…8740832` | PASS wave32, 0 spill/scratch/FP64 | 64 MiB evict+sync; **per-rep** CPU bit-exact | ~0.87 GiB (cap ≤~1.03 GiB) | **APPROVE** (run alone) |
| 2 | `bf12_csr_bench` | **MATCH** `c5444938…4e327ee4` | PASS wave32, 0 spill/scratch/FP64 | 64 MiB memset+sync; raw-vs-packed bit-exact | ~0.89 GiB | **APPROVE** |
| 3 | `relu2_bitmask_w2_bench` | **MATCH** `a40be405…854e71a0` | PASS wave32, 0 spill/scratch/FP64 | 64 MiB kernel; dense-vs-gated bit-exact (use explicit `--flush-mb 64`) | ~0.20 GiB | **APPROVE** (CLI caveat) |
| 4 | `gdp_m4_bench` | **MATCH** `f50da1fe…89e6f847` | PASS wave32, 0 spill/scratch/FP64 | 64 MiB kernel+sync; **CPU bit-exact** out/state/hist | ~0.08 GiB | **APPROVE** |
| 5 | `zeroscan_probe` | **MATCH** `b7a3757a…77a3edde` | PASS wave32, 0 spill/scratch/FP64 | N/A (parity probe only, no timing) | ~0.0005 GiB | **APPROVE** (no hipFree; probe only) |
| 6 | `hmf8_bench` | **MATCH** `68a44751…9e38e34` | PASS wave32, 0 spill/scratch/FP64 | 64 MiB read+sync; **raw & packed vs CPU** bit-exact | ~0.24 GiB | **APPROVE** |

All 6: direct `NEEDED` = `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`
(transitive `hsa-runtime64/drm_amdgpu/elf/drm/numa/z/zstd` are libamdhip64 deps); **zero** network/file/exec/
privilege imports (only stdio `printf/fprintf/fwrite/puts/fflush` + `hip*` + `malloc/free/fmaf/...`);
**zero** PII, `/home/`, usernames, IPs, emails or URLs in any binary or source; **zero**
`hipDeviceReset`/`hipLaunchCooperativeKernel` (grep + UND syms); single embedded image `gfx1151` each.

ISA audit rerun (identical to each `audit.log`):
```
df11_bench              gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3,  'images': 1, 'wmma': 0, 'bpermute': 40,  'bfi': 0}
bf12_csr_bench          gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 6,  'images': 1, 'wmma': 0, 'bpermute': 0,   'bfi': 6}
relu2_bitmask_w2_bench  gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4,  'images': 1, 'wmma': 0, 'bpermute': 70,  'bfi': 0}
gdp_m4_bench            gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 6,  'images': 1, 'wmma': 0, 'bpermute': 196, 'bfi': 0}
zeroscan_probe          gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4,  'images': 1, 'wmma': 0, 'bpermute': 0,   'bfi': 10}
hmf8_bench              gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 7,  'images': 1, 'wmma': 0, 'bpermute': 0,   'bfi': 0}
```
(Relevant max VGPR/LDS from `-v` audit/audit.log: df11 34/4096B; bf12 38/8208B; relu2 43/8192B;
gdp 61/1024B; zeroscan 36/0B; hmf8 87/512B — all sane for 256/128/512-thread launches.)

---

## 1. `df11_bench` — APPROVE

**Paths:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/df11_bench` (+ `audit.log`)
**Sources:** `.../lab/la-dec1-df11-gfx1151/{df11_bench.hip, df11_gfx1151.hip, df11_gfx1151_spec.hpp}` (note actual spec filename has `_gfx1151_`).

**Identity/ISA:** SHA `6881f8677307eda3950c81dcc755a76219ad481831497d55071ef22bb8740832` ✓. 3 kernels (`evict`, `gemv4<true>`, `gemv4<false>`). Arch guard wave32/gfx1151 in `df11_gfx1151.hip:4-9` + runtime gate `df11_bench.hip:155-159`. No fallback.

**Memory (host + GPU):** loop n∈{5632,7168,8192,22528}, k=5632 (`df11_bench.hip:13,83-101,160`).
Per-size allocations (host `w` u16 = n·k·2; `blob` ≈ 10.68 bit/w ≈ raw·0.667 with capacity ≤2× worst;
GPU `raw` u16 + `packed` blob + 64 MiB flush + x 88 KiB + y 4·n·4):

| n | raw MiB | coded MiB | host peak MiB | GPU MiB | simultaneous MiB |
|---|---|---|---|---|---|
| 5632 | 60.50 | ~40.4 | ~101 | ~165 | ~266 |
| 7168 | 77.00 | ~51.4 | ~129 | ~192 | ~321 |
| 8192 | 88.00 | ~58.7 | ~147 | ~211 | ~358 |
| 22528 | 242.00 | ~161.5 | ~404 (≤566 w/ cap) | ~468 | **~872 (≤~1034)** |

Worst-case ~0.85–1.0 GiB + ROCm context. **Run df11 alone**; with 4.62 GiB available → ~3.4–3.7 GiB left > 3.0 GiB floor (tighter than the rest — see ops note).

**Safety:** All loops fixed (`base<k` step128, g<4; `df11_gfx1151.hip:44-66`), tail row clamped `r=min(row,rows-1)` (`:27`), barriers uniform (`:52,65`), Reader lookahead guarded by trailing zero word (`spec:132-153,223`, `validate` bounds `:233-277`), grid covers all rows (`:105`), errors sticky `atomicOr` checked per rep (`bench:131-135`). Zero reset/coop. Cleanup full RAII (`Buffer:21-37` frees after failed copy, `Event:39-45`), exception path unwinds via catch (`:161-163`).

**Integrity:** flush = 64 MiB `evict` (read+write 128 MiB) + `hipDeviceSynchronize` before event (`bench:13,47-50,111-113`); event only wraps gemv; AB/BA balanced across reps (`:106-108`); median of 12 (`:78-81,138-150`); CPU independent reference with exact FMA/32-lane tree (`:59-76`), GPU checked `err==0`, `hash`, `memcmp` **every rep** including warmups (`:133-135`); matched raw BF16 vs coded same 4-token x. No silent fallback (`require(!view.raw)` `:98`). Notes: no CLI; per-rep verify re-downloads y (outside timed window).

**Safe CLI:** `cd .../research128/flash/round-aa-cross/df11 && timeout 180s ./df11_bench` (expect ~10-20 s).

**Non-blocking findings:** (a) ~0.87–1.0 GiB peak (highest with bf12) → sequential-only + MemAvailable check; (b) `blob` vector capacity may hold up to ~2× coded size transiently; (c) no `--flush-mb` control (fixed 64 MiB = 2× MALL, fine).

---

## 2. `bf12_csr_bench` — APPROVE

**Dir:** `.../research128/flash/round-aa-cross/bf12_csr/` (`bf12_csr_bench`, `bf12_csr_spec.hpp`, `bf12_csr_gfx1151.hip`, `bf12_csr_bench.hip`, `audit.log`).
SHA `c5444938e78a10e7c359664b3b37cd38ed84f660714e01a6dbd33feb4e327ee4` ✓. 6 kernels (3× bf12_csr_gemv<1/4> + 3× raw_bf16_gemv<1/4>).

**Memory (max shape 22528×5632; `bench:157-212,395-403`):** host `w` 242.00 MiB + container ~181.66 MiB
(estimate from generator replication: top-15 exp-byte coverage 99.985% → nnz≈19k ≈0.08 MiB CSR; formula
`spec:216-235`; upper bound if outliers grew 10× still +0.7 MiB) + y parity 0.69 MiB ≈ **424 MiB**;
GPU `d_w` 242.00 + `d_c` ~181.66 + `d_flush` 64.00 + tiny = **488 MiB**; simultaneous peak **~912 MiB**
(~0.89 GiB; host buffers freed immediately after upload `:210-212`). Other shapes <~0.5 GiB.

**Safety:** `kt<K` step256 fixed (`gfx1151:260-296`); CSR patch loop strictly advances `csr_i` to clamped
`csr_end` (`:279-287`; row_ptr monotone + sorted cols enforced in `spec:293-322`); sorted cursor breaks on
`col>=tile_end` so per-row bounded by nnz; tail tile load stays inside `k_pad` padded row (`:218,267-268,351`);
barriers uniform (`:289,295`); `bad_launch` checks all dims/alignment (`:215-229`); launch-side validation +
`hipGetLastError` propagate (`:400-449,460-498`). No reset/coop.

**Cleanup/error handling:** manual frees on success `bench:380-387`; early validate-fail before any per-shape
GPU alloc `:166-170`; `hck` exits(4) on HIP error without reaching frees (process teardown reclaims; no reset);
`(void)hipFree` ignores return codes (minor). All syncs/launches/elapsed/errors checked (`:265-278,311,321-329,350-357,368,427-428`).

**Integrity:** 64 MiB `hipMemsetAsync` flush before parity warmups and **every** timed arm, `hipStreamSynchronize` after flush before t0/event (`bench:240-244,263-275,299-311,319-327`); event time excludes flush; AB/BA alternates per rep (`:340-348`); median of 15 (`:84-89,359-368`); matched raw BF16 kernel (same CTA/wave/K-tile schedule, same x) vs BF12+CSR (`gfx1151:303-366`); parity gate compares full `T*N` outputs bit-exact (`diffs_f32_bits`, FNV, sticky err==0; `bench:76-82,262-296`) and sticky err rechecked at end (`:351-357`); BENCH_VERDICT/exit reflect `all_ok` (`:409-428`). **Caveat:** gate is raw-GPU vs packed-GPU (not vs CPU); both share identical FMA order/tree `gfx1151:82-94,149-171` matching spec `reference_matmul_view` (`spec:557-593`, present but unused by bench); exact packed-vs-raw bit parity still proves codec+CSR losslessness.

**Safe CLI:** `cd .../bf12_csr && timeout 180s ./bf12_csr_bench --reps 15 --warmup 5 --flush-mb 64` (~15-30 s; gauss gen dominates).

**Non-blocking findings:** (a) no CPU golden in bench (raw-vs-packed only); (b) `--reps/--warmup/--flush-mb` parsed with no upper cap (`bench:117-146`; e.g. huge `--reps`/`--flush-mb` can DoS/OOM); defaults safe; use explicit flags; (c) hipFree return ignored; error exit skips free (process teardown).

---

## 3. `relu2_bitmask_w2_bench` — APPROVE (with CLI caveat)

**Dir:** `.../research128/flash/round-aa-cross/relu2_w2/`. SHA `a40be405468a29810172ae89630ad895d02a7b88e2d8d5e0c1d0cfa0854e71a0` ✓.
4 kernels: dense, gated, bitmask_build, flush.

**Memory (`bench:145-192,226-270,373-383`; spec sizes `:120-127,262-273`):**
GPU panels 36·96·75·272 = 67.24 MiB + nm_nibbles 63.28 + nm_scales 3.96 + flush 64.00 + misc 0.95 =
**199.42 MiB**; host upload arrays ~5.7 MiB + mid/out/masks ~0.6 → **~206 MiB total**. Very safe.

**Safety:** build kernel 4 waves/CTA, `s_masks[4][256]` (G≤75/256), counts/glists bounded ≤G=75 (`gfx1151:455-590`, `spec:322-339,424-467`); gated loops fixed 32 leaves `jj+b4+b8+b16`, leaf count from validated build ≤G, nibble/scale/mid indices bounded by `(g<<5)+j<K`, `n<N` because `N%32==0` (`spec:324`) and row0 multiple 32 (`gfx1151:274-377`); dense row guard + panels `[eid][tile][g]` (`:166-245`); combine/route/launch validators + `hipGetLastError` checked (`bench:433-438,450-459,541-567`); zero reset/coop; `s_part[4][4][4][32]` strictly wave-private. Bounded all loops → no hang.

**Cleanup:** `DeviceBuffers::release()` frees all 13 buffers + nulls (`bench:194-221`), called on alloc fail, event-create fail, upload fail, all loop error breaks and normal exit (`:354-371,610-615`); event/hipFree return values ignored (minor).

**Integrity:** default flush_mb=64 (`:309,352`), flush kernel grid 1024×256 touches all 64 MiB RMW, same default stream before `ev_start`, event wraps only gemv (`:530-558`); AB/BA alternates per rep (`:526-530`); median/mean printed (`:592-605`); matched identical scales/nibbles/mid/routes packed both ways; parity gate bit-exact across 61,440 floats + err==0 per sweep point, exit 1 if any diff (`:443-487,610-615`); byte accounting from actual device counts/masks (`:489-503`); at s=0 gated_bytes≈dense_bytes (sanity). 12 points = M={4,1}×s={0,.5,.7,.85,.9,.95}. No fallback; all HIP sync/launch/copy errors checked.

**Warnings / non-blocking findings:**
1. **CLI: never pass `--flush-mb 0`** — accepted (`:324`), silently skips flush (`:185-190,530`) → warm-MALL timing. Pass explicit `--reps 10 --warmup 2 --flush-mb 64`.
2. Build-kernel err flag is **masked**: build launch+sync checked `:433-438`, but `db.err` is re-zeroed before parity `:444-446` without ever being read after build. Valid fixed inputs make build clean (and parity would catch bad counts via dense-vs-gated), but a build-side error flag would be swallowed. Also build-timing loop ignores record/launch returns (`:574-589`).
3. Warmup launches are not flushed (timed ones are) `:505-520`; harmless to medians but not "cold warmup".
4. Parity is dense-GPU vs gated-GPU (same scales/nibbles) not CPU golden; spec host refs exist (`spec:747-985`) and `test_san` is adjacent; tree/leaf arithmetic matches spec by inspection. Default `--reps 0` silently becomes 1 `:336`.

**Safe CLI:** `cd .../relu2_w2 && timeout 120s ./relu2_bitmask_w2_bench --reps 10 --warmup 2 --flush-mb 64` (~3-6 s).

---

## 4. `gdp_m4_bench` — APPROVE

**Dir:** `.../flash/round-aa-cross/gdp_m4/`. SHA `f50da1fe6b65072185cdffcf7e635da47b779a6f140c85b7bba243c889e6f847` ✓.
6 kernels: M1, commit, flush, M4<verify/final_state/checkpoints>.

**Memory (`bench:71-83,195-208`; `spec:17,41-45,63-75`):** h≤40: cache rows 160×3088 B=0.47 MiB;
state 1.25; hist 0.32; raw 0.43; out/saves/histories 5.4; norm 0.01; flush 64 → **GPU 72.8 MiB**;
host base/ref/expected/rows ~3-4 MiB + checkouts <1 → **~80 MiB combined**.

**Safety:** shapes fixed h∈{40,14,13}, mode∈{1,2,0} (`:207-208`); `threads=512`, grid=h; kernel `check_shape()`
traps on wrong launch (`gfx1151:19-23`), commit traps only on impossible a∉[0,4] (`:148`); all loops fixed
(Count≤4, R=3, K=128, C=704, history c-bound); no dynamic waits/spins; zero reset/coop; kernel safe on
N/A (only finite synthetic; mode 2 exercises subnormal/denormal path and `checked` host throws nonfinite).
No GPU OOB: `Row` 772 floats=3088 B, raw M·h·C, out M·h·V, saves M·h·V·K, history advances only first 3 taps (`spec:47-53`), `gdp_commit_kernel` reads `cache[t*h+h]` t<a≤4 and history c<h*C (`gfx1151:145-158`).

**Cleanup:** `Buffer` RAII frees in dtor incl. hipFree return checked (`bench:19-29`); Event destroy at end of mode-0 benchmark (`:191-192`); `compare()`/HIP-check `exit(1)` skip RAII on failure (process teardown). On normal/error-detect path fine.

**Integrity (strongest):** CPU oracle `gdp_step_m4`/`gdp_step_m1` (`spec:187-200`) vs GPU for modes 1/2/0
over h=40,14,13, a=0..4, arms serial/last/verify/commit/save/checkpoints: `compare()` does FNV+memcmp
on output/state/history and exits 1 on any bit diff (`bench:39-52,117-152`); verified PASS lines in
`clang.out`/`gcc.out`. Timing only mode 0 (`:154`), 64 MiB `flush_cache` write + `hipDeviceSynchronize`
before `begin`/event (`:162-180`), AB/BA alternates via `side=j^((i+4)%2)` with 4 flushed warmups each,
12 measured pairs, median of middle two (`:63-69,159-187`); arms matched: serial M1×4 vs fused M4 final;
verify vs save4; verify+commit(a) vs save4(a); `commit(a)` enqueued inside timed launch fn so included in replay arm (`:99-115`). No warm-L2, no silent error (`HIP` macro checks launch+async sync; compare exits).

**Safe CLI:** `cd .../gdp_m4 && timeout 60s ./gdp_m4_bench` (~1-2 s; fixed sweep, no args).

**Non-blocking findings:** (a) at a=0 "verify+commit" times a no-op commit launch (conservative bias vs save4, not gaming); (b) `exit(1)` on mismatch leaves buffers (teardown); (c) correctness line output only says `PASS` in adjacent host tests, bench itself prints hashes per compare and exits nonzero on diff.

---

## 5. `zeroscan_probe` — APPROVE (tiny parity probe, not a perf bench)

**Dir:** `.../flash/round-aa-cross/ldaa1/` (`zeroscan_probe`, `zeroscan_mxfp4_spec.hpp`, `zeroscan_mxfp4_gfx1151.hip`, `audit.log`).
SHA `b7a3757a1022d288f207654c2e2a7d99611070543cd4ec0d5fb9b0cc77a3edde` ✓.
4 kernels: compact, w1 (relu2-fused), w2 (slot-major), combine.

**Nature:** source main is `#if ZEROSCAN_BUILD_PROBE` (`gfx1151:400-559`): **no hipEvent/flush/timing at all** — it
is a single-shot handheld geometry (`M=4, top_k=10, E=U=36, K_w1=64, N_w1=96, N_w2=48`, `:449-450`;
32 C=1 + 4 C=2 entries `:471-474`) probe printing one PASS/FAIL. Treat as Stage-2 device-parity gate,
not a speed benchmark.

**Memory:** w1 432·272=0.11 MiB + w2 216·272=0.058 + tiny activations/refs → GPU **0.220 MiB**, host
**0.219 MiB** (`:453-486,499-511`). Negligible.

**Safety:** compact kernel 1 CTA×32, lane0 `compact_route_table_impl` bounded 40×U≤1600 (`:320-341`,
`spec:339-401`); w1/w2 grid=(ceil(N/4),1,U), block 128, rows/N%16 validators (`spec:265-303`);
combine grid=(ceil(N/128),M,1), col<48 guard, slot<10 (`:279-316`); all sync + copy errors checked
(`:437-443,531-542`); no reset/coop; loops fixed. No hipFree anywhere (`:499-557`, grep confirms) —
process-exit teardown only; 0.22 MiB and no persistent state, so safe. No runtime gfx1151/wave32 guard
(binary embeds only `amdgcn-amd-amdhsa--gfx1151`; wrong GPU would fail launch safely).

**Integrity:** host golden `run_layer_host` (compact table + w1 relu2 + w2 + combine, `spec:605-624`)
computed first (`:484-486`); compares full 320 B route table memcmp (incl. 4 sentinels), U=36,
`err_d==0`, `err_h==0`, bit-diff 0 on mid/slot/out **and** FNV64 match; verdict PASS only if all (`:544-557`),
exit 0/1. No baseline needed (no timing).

**Safe CLI:** `cd .../ldaa1 && timeout 30s ./zeroscan_probe` (<1 s; ignores args; no `--help`).

**Non-blocking findings:** (a) zero `hipFree` calls on success/error; (b) no timing/cold-L2 measurement; (c) sentinel/kNoExpert grid.z early-exit path not exercised (U=E=36, grid.z=U); (d) no arch guard.

---

## 6. `hmf8_bench` — APPROVE

**Dir:** `.../research128/b8-hmf8-cross/`. SHA `68a44751d497d34ee1bd8f03f6e349f1bd878423b3029e2cddc3907ef9e38e34` ✓.
7 kernels: flush + 6 gemv (`<M∈{1,4,8}> × <Packed raw|packed>`).

**Memory (largest shape `text_engram_25600x2048` = 50.00 MiB raw; `bench:41-48,300-327`; `spec:327-482`):**

| shape | raw MiB | packed (est 6.855 b/w / max=raw+64B) | scales |
|---|---|---|---|
| 2048×4096 | 8.00 | 6.86 / 8.00 | 8 KiB |
| 3072×4096 | 12.00 | 10.28 / 12.00 | 12 KiB |
| 768×5120 | 3.75 | 3.21 / 3.75 | 3.8 KiB |
| 5120×768 | 3.75 | 3.21 / 3.75 | 3.8 KiB |
| 25600×2048 | 50.00 | 42.84 / 50.04 | 50 KiB |
| 5120×5120 | 25.00 | 21.42 / 25.01 | 25 KiB |

Persistent GPU: flush 64 MiB + sink 0.5 MiB. At largest shape GPU ≈ `d_raw 50 + d_packed ~43 + flush 64.5 + tiny = 158 MiB`;
host during pack ≈ raw 50 + `exp_stream` reserve ≤25 + out 43 + lane_lens 0.8 ≈ 119 MiB; during bench host
raw+packed+x+oracle+dy ≈ 96 MiB → **peak combined ~0.24 GiB** (worst-case raw-tensor fallback adds ~7 MiB).

**Safety:** arch guards `gfx1151`/wave32 (`gfx1151:5-12`); launch validation incl alignment/cols (`:297-304`);
packed LUT init both-sync uniform, fail-closed `lut[0]==0` return after error flag (`:163-179`); no sync after row guard (`:182`); loops fixed per block (`b+=32`, w<4/half<2/j<4 or w<8/j<4, 4 blocks/lane…); bit reader refills 32-bit only when `bits_in<32 && cur<lane_end`, 64-bit buffer max 63 bits, over-read ≤3 B lands in next lane/zero 4-B trailer (`:248-269`, `spec:40,534-536`; validate enforces exact stream end + zero trailer `spec:487-603`); raw-row path `r_start + b*16 + w*4` inside span; sm word offset exact stripe layout (`spec:150-158`); wave tree matches host `sum_wave_exact` (`gfx1151:57-65` vs `spec:689-700`). `reject` sticky CAS error (`:71-73`); zero reset/coop.

**Cleanup:** `DevBuf` RAII frees on scope exit (`bench:77-105`), stream/events destroyed at end (`:352-354`); `die()` exits(1) without unwinding on error (teardown), hipFree return ignored.

**Integrity:** warmup 4 & 12 pairs per (shape,M), 64 MiB read-flush + `hipStreamSynchronize` before t0/ev_start every run, event spans gemv only (`bench:23-24,107-129,213-233`); AB/BA `packed_first=p&1` (`:259-270`); medians (`:137-140,273-276`); **both** raw and packed outputs checked bit-exact (`memcmp`+FNV64) vs CPU `emulate_gemv_raw<M>` on actual GPU output before any timed sample counted (`:204-208,235-257`); sticky err rechecked after pairs (`:271`); NaN rejection gate checks both raw+packed for E4M3 NaN weight and E8M0 255 scale (`:142-188`); matched raw F8_E4M3 vs HMF8 same wave geometry/scales/x (`gfx1151:99-128,187-189`); real rank0 shapes + measured exponent histogram (`:26-48,302-314`), per-row raw escape handled explicitly & reported in packed_bytes (`spec:420-434,439-442`); JSON prints `"correct":true` only after passes; die exit(1) on any failure. Host tests `clang.out/gcc.out` PASS 1498 checks; 2048×4096 pack 7,187,706 B (6.855 bpw).

**Safe CLI:** `cd .../b8-hmf8-cross && timeout 240s ./hmf8_bench` (~10-25 s; CPU oracle/pack dominates; fixed sweep, no args).

**Non-blocking findings:** (a) verify_out only at warmup i==0; later runs covered by sticky err only (deterministic kernel/same inputs → fine); (b) `die()` error paths skip RAII frees; (c) no runtime arch reject (only compile-time/payload; prints arch), harmless on gfx1151; (d) shape labels embed model name strings (public fixture, no PII).

---

## Cross-Binary Findings / Execution Notes

- **Blocking findings: none** → all 6 **APPROVE** with the notes below.
- **Memory floor:** heaviest are `df11_bench` (~0.87–1.03 GiB) and `bf12_csr_bench` (~0.89 GiB); all others ≤0.24 GiB. Run **strictly sequentially**, never df11+bf12 together; check `MemAvailable` before/after (>4.3 GiB start, stop if <3.2 GiB). Process/ROCm context adds ~0.2–0.4 GiB beyond counted allocations → df11/bf12 leave ~3.3–3.5 GiB (above 3.0 GiB floor, margin ~0.3–0.5 GiB). `timeout` each; `relu2` must receive `--flush-mb 64` (never 0); `bf12` explicit `--reps 15 --warmup 5 --flush-mb 64` to avoid unbounded args.
- **GPU-hang/crash posture:** every kernel loop is statically/deterministically bounded; no device spin-wait, no barrier under divergence (df11/bf12/relu2-build/hmf8 barriers uniform; relu2 gated/dense none; gdp trap only on contract violation; zeroscan compact single-lane bounded); no `hipDeviceReset`, no cooperative launch, no CPU-side GPU event busy-wait (all `hipEventSynchronize`/stream sync).
- **Cleanup:** df11/gdp/relu2/hmf8 have RAII/`release()` on all normal+allocation-error paths; bf12 manual frees at end (gas-on-early hck exit); zeroscan has **no** hipFree at all (0.22 MiB probe, process exit). Error-exit `exit()` paths skip free in bf12/gdp/hmf8/zeroscan (process teardown; no reset/leak across runs).
- **Minor audit follow-ups (non-gating):** relu2 build-err masking (`bench:433-446`) + build-timing unchecked returns (`:574-589`); bf12/relu2 rely on raw/dense GPU parity without calling spec CPU reference in-bench; zeroscan is parity-only (no perf numbers) and free-less.
- **Run order suggestion:** `zeroscan_probe` → `gdp_m4_bench` → `relu2_bitmask_w2_bench` → `hmf8_bench` → `bf12_csr_bench` → `df11_bench` (heaviest last, each fresh process). Log stdout+stderr; verify PASS/`correct:true`/`verdict=PASS`/exit 0 for each.
