# D05 blind review — Engram operand specialization

## Pinned revision
- `manifest.sha256` SHA256 `19156dadde299901d835aa68ceede0b1de2edf813b0ae1c71f4340248badf4fe`, `sha256sum -c` clean.
- `candidate.patch` SHA256 `6ab49d04d09f4839f49d3726f57015e44e20f2a8e249944acad71151e30093ed`.
- base/candidate read-only; only `work/d105` written.
- Artifacts: `diff.cpp` sha `455e0dbb5d46d04e8f830a7b2061ac10c5766c971a49289bb9ecf862292d7052`,
  `run.log` sha `c9497b602697e587c07e4e52fe704965d316dd69fdb17ce137f13c59af3bb588`.
- Repro: `g++ -O2 -std=c++20 -I.../candidate/hip diff.cpp -o diff && (ulimit -f 16384; taskset -c 3 ./diff)`.
  Includes production `hip/formats.hpp` + `hip/engram_operand.hpp`; mirrors kernel loops line-for-line.

## What the change does
Producer `k_dequant_engram_operand` (`runtime_ops.hip:767-801`) emits, once per row/group:
32 BF16 codes that are `round_e4m3(expand(v)*inv)` + one exponent byte of `sx`.
Unpadded `launch==cnt` chunks (`forward.cpp:456-485`) use it and five specialized
projections (`linear.hip:730-767`); padded chunks keep stock BF16 producer + `padded_projection`;
allgather path untouched.

## Executable differential result (run.log)
| Check | Result |
|---|---|
| scale byte roundtrip 0..0xffff abs peak | 0 bad; exp 105..247; floor byte 105 `0x34800000` == `activation_scale(max(1e-4,0))` |
| per-element code determinism + FP16 widen, all 65536 matched sx | 0 bad |
| dispatch m=1..256 vs stock `linear/launch_gemm/launch_gemv` (kernel, grid, threads, LDS) | 0 mismatches |
| `ProjectionSlice::launch==cnt` eligibility sweep (orig/offset/rows; 414 cases) | 0 bad; all cnt∈1..256 dispatch same as stock m=cnt |
| gemm64/128 staging: strips/scale/reject/mask per (r,b,z,q), swizzled y | 1,867,776 strip-groups, 0 mismatches (incl. 616,532 rej strips) |
| gemv Group (pairs+scale) 384 groups incl. NaN/Inf | 0 byte mismatches |
| small1/2 staging 36,864 cases | finite 0 mismatch; nonfinite rejected 3,034 scale diffs (finding 1) |
| negative controls | masked-floor 63, scale-index-b 3200, strip-swap 64 → harness discriminates |

Why exact: producer strip max is 8 lanes (`shfl_xor` width 8) then floor+max4 exactly mirrors
gemm `peak<8>`+`maximum<4>`/shfl (`linear.hip:590-596`), gemv `quant_strip` (`linear.hip:181-192`),
and 16+16 halves for small (`linear.hip:405-406`) on finite inputs (max+monotone floor commutes).
GEMV `_Float16(expand(code))` exact for all E4M3-grid codes (min 2^-9, max 448). Codes stored are
exact BF16 for wmma. Masked rows/groups use `operand_floor_byte()` == zero-strip scale, zero codes.

## Findings
1. **Low / rejected-path only — small_gemm (rows 2..32) nonfinite scale differs.**
   `runtime_ops.hip:793-798` floors each 8-strip before max; `linear.hip:405-406` does
   `peak<16>` over 16 then `exchange<16>` max. With one NaN-pattern strip + finite/inf strip,
   stock integer max picks NaN→floor `0x34800000`; operand sees finite/inf peak (e.g. `0x7a800000`).
   Both reject the same group (`HM_NONFINITE`), 0 unrejected diffs, so accepted outputs/error
   identical; only post-reject bytes differ. Fix if byte parity on reject wanted: producer keep
   16-wide peak variant or forbid comparing output after reject.
2. **Nit — stale comment:** `hip/engram_operand.hpp:36,49` cites `host/diff.cpp` proof not in
   patch/tree. Claim itself verified above. Also comment at `runtime_ops.hip:761-764` explains
   per-strip floor correctly.
3. **Tests:** `test_runtime.cpp:5064-5068` adds planes only; `test_engram_pipeline` checks
   pingpong vs serial (both operand), rows 515 → gemm128 + small1. No in-repo gemv/small2/gemm64/
   guard-invalid/cp-capture/padded parity or stock differential. Recommend adding one GPU equality
   test: stock `hm_fp8_ue8m0_gemm/gemv` on eng_embed vs operand projection at rows 1,2,16,17,32,
   33,64,65,100,256; host `diff.cpp` is a ready oracle.
4. **Memory/metadata exposure:** `runtime_internal.hpp:252-259`, `workspace.cpp:110-112` add
   1,064,960 B/lane (1 MiB operand +16 KiB scale), 2,129,920 B when dual (`scratch` dual copy,
   `prefix.cpp:586-590` scrub/uniq updated). Operand 1 MiB equals idle `eng_embed`; could alias,
   but separate avoids padded/graph coupling. Reads/writes +1/64 (+1.5625%) on activation plane;
   scale plane 16 KiB fits L2/L1.

## Performance exposure (analytic, no hardware run)
Per 8 values stock staging ≈115 scalar ops (peak8 ~18, max4 ~4, scale/inv ~5, 8×round_e4m3/expand ~88);
new per8: load + strip store (+1 scale byte/group; expand+cvt in gemv ~20/8 vs 115/8).
Gemm128/64 ratio conversion:wmma instructions ≈23:1 per thread; small_gemm ≈90:1 (B=1);
producer pays ~33 ops/value once vs 115/8 per column tile ×(200/400/1600 tiles) ⇒ amortized
≤0.5% of saved ALU; +1.56% bytes. No new launch/sync/graph node; same grid/block/LDS/kernarg
stock layout (empty pack). Expected win: small (rows 2..32) and clipped/padded gemm rows large,
gemm128 moderate, GEMV rows=1 mostly weight-stream bound (staging instr cut ~3.6x but ~52 MB
weights/token dominate). Needs L5/L6 on gfx1151 for real %.

## Lifecycle / ownership / replay / security
- `forward.cpp:456-485`: same `launch==cnt` predicate feeds producer and projection; padded keeps
  both stock; AG path unchanged. Prefix trim/partial `cnt` >64 works (gemm masked rows guarded
  `row+r<m`/`lane_row<m`); ≤64 clipped goes padded stock.
- CP decode graph shapes 1..16 capture operand producer+projection on same stream/pointers;
  guard-invalid path writes 2048 zeros+64 floor bytes == stock zero row; replay shape fixed.
- Workspace/scrub/dual-lane alias sites updated (`workspace.cpp`, `prefix.cpp`); no other
  `eng_embed` owner exists (grep). No weight/precision change, no cross-request state, bounds
  checked ≤256 rows, indices max 255*2048/255*64; `scale`/`operand` pointers validated
  (16-B operand, y 4-B, w.data 16-B, scales nonnull). Stock kernels compile-time unchanged.
- Rollback: revert 8 files/1 header, no format/wire/weight change; safe.

## Disposition
**No blocking correctness/safety finding on patch 6ab49d04…**. Host-exact for all finite accepted
paths, dispatch/grid/LDS/masking/guard/graph/rollback clean; only rejected-path small_gemm scale
bytes differ (same HM_NONFINITE). Not release approval. Remaining gaps: gfx1151 L5 differential
+ timing (four-dimensional: TTFT/decode/prefill/parity), in-repo GPU parity test, optionally
16-wide small peak if reject-byte parity required.
