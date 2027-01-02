# BF16 Tier-0 lossless codecs + gfx1151 wave32 decode kit

Self-contained CPU audit + C++20 codecs + analytical model for Mistral 5 Flash's
`26.60 GB` dense + `2.95 GB` `lm_head` shared BF16 weights on `3× gfx1151` (`636 GB/s`).
No model weights, no torch, no GPU needed. Peak RSS of the bench is ~40 MiB.

```bash
cd work/bf16-lossless-codec
python3 analyze.py > REPORT_TABLES.md   # rebuilds, runs 0-diff proof + 4M-weight bench
python3 real_probe.py /path/model.safetensors --max-weights 8388608 --json probe.json
```

Files: `codec.hpp` (4 codecs + guarded container), `main.cpp` (exhaustive proof + bench),
`real_probe.py` (real `.safetensors` tensor audit), `results.json` / `results.txt` /
`REPORT_TABLES.md` (reproducible outputs).

---

## TL;DR ranked recommendation for `gfx1151`

All numbers below are from this kit's 4M-weight synthetic bench (Gaussian/Laplace
`std=0.01..0.05`, row-scale mix, 5% ±0 inflation, uniform/uniform-bits negative controls)
and the analytical round model (`T_raw=58 ms`, `29.85 GB` shared at `636 GB/s`).
**GPU tok/s is analytical, not measured.**

| rank | codec | typical bits/w | ratio | decode VALU/8w (M=4 dot2) | divergence | T_round (Amdahl) | tok/s @3–4 accepted | verdict |
|---:|---|---:|---:|---:|---|---:|---:|---|
| **1** | **BF12+CSR** (top-15 LUT + 8b sm + CSR) | **12.02** | 0.751 | 46 (2 LDG) | none (uniform CSR loop) | **46.3 ms** | **64.7–86.3** | safest ship; zero-invariance to ±0/NaN/Inf; `12.018 bpw` proven on real Flash `lm_head` in `spark-nemochonk`; LUT in 4 SGPR |
| 2 | DF11 Huffman exp + raw sm | **10.72–11.0** | 0.67–0.69 | ~56 + 16 LDS | variable loop, per-lane | **42.5–43.4 ms** | **69.2–94.1** | best bytes (-31–33%), but 2–4× LUT/bit-buffer instructions + worst branch; prototype CPU decode ~9× slower |
| 3 | ZIP3/HMZ3 (3 exp planes + 8b escapes) | **11.72–11.90** | 0.73–0.74 | ~84 | rare per-lane escape | **45.5–46.0 ms** | **65.2–88.0** | middle ratio; already in `kernels/hip/packed.hpp`; 1 bit less than BF12 costs ~+38 VALU/8w |
| 4 | ZP12+sparse hi4 (SM120 Zero-Plane ported) | **12.10–12.32** (when `lz≥95%`) | 0.756–0.770 | 60 fast / +32 full | **none** (line=256w=32 lanes) | **46.5–47.2 ms** | **63.6–85.9** | only wins if real `line_zero_frac≥97%`; **fails closed to RAW on ±0/constant blocks** because `mode∈1..15`, `hi4(+0)=0` (see `zero_infl`/`all_zero` tests) |

**Recommendation:** ship **BF12+CSR** first (SIMD-friendly, 24.9% traffic cut, zero
distribution cliff); add **DF11** as a second stream for `lm_head` / large dense
tiles only if the microbench proves D1/LUT overhead stays under the byte win
(target ~42.5–43.5 ms/round = +10–12% over BF12). Keep ZP12 only as an SM120
experiment or after adding a +0 escape; do not spend a kernel slot on ZP12 on
RDNA where there is no L2-ROP zero-line compressor.

Why not more: byte savings are `(16-b)/16`; BF12 caps at 24.9%, DF11 at ~33%,
so the spread from best to worst lossless scheme is only ~4.2 ms/round (~7 tok/s @4).
The remaining 26.5 ms gap to 32 ms rounds is non-weight / fixed work — codecs
cannot touch it.

---

## 1. Primary-source audit (inspected repos, commits, lines)

| scheme / repo @ commit | mechanism (clickable primary source) | bits/w / evidence | Tier-0 verdict |
|---|---|---|---|
| **vLLM-Moet Zero-Plane 12+4** [`kacper-daftcode/vLLM-Moet@75eb79f`](https://github.com/kacper-daftcode/vLLM-Moet/commit/75eb79f745e0491cfe6d646b28720d00f42645ff) (2026-12-26) | [`zplane_bf16_sm120.cu:6-15,32-53,215-260,1791-1793`](https://github.com/kacper-daftcode/vLLM-Moet/blob/75eb79f745e0491cfe6d646b28720d00f42645ff/tools/sm120_zplane/zplane_bf16_sm120.cu#L32-L53): `hi4=(mag+bias<<7)>>11 ^mode` in VMM `COMP_GENERIC`; [`py:35,442-493,717,811`](https://github.com/kacper-daftcode/vLLM-Moet/blob/75eb79f745e0491cfe6d646b28720d00f42645ff/tools/sm120_zplane/zplane_bf16_sm120.py#L442-L493) calibrate `bias0..15,mode1..15`, fallback `0.85`; [`README.md:12-18,55-66`](https://github.com/kacper-daftcode/vLLM-Moet/blob/75eb79f745e0491cfe6d646b28720d00f42645ff/tools/sm120_zplane/README.md#L12-L18); [`docs/nemochonk-sm120.md:38-39`](https://github.com/kacper-daftcode/vLLM-Moet/blob/75eb79f745e0491cfe6d646b28720d00f42645ff/docs/nemochonk-sm120.md#L38-L39) | `z128B=97.5–98.1%` Flash/NemoChonk (`98.12%` DS4.1); 12+4 logical/12.08 eff; 0 bit diffs test `README:37`; `lm_head 385→316µs` | **Tier-0** algebra (our 240×65536 proof). RDNA needs sparse-hi4 bitmap (ZP12). +0 has `hi4=0` ≠ any `mode≥1` → zero-heavy cliff (measured: zero_infl/all_zero → RAW). |
| **BF12+CSR** [`JordiPosthumus/spark-nemochonk@fe74a61`](https://github.com/JordiPosthumus/spark-nemochonk/commit/fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18) + vendored [`b12x-84fa0d61`](https://github.com/local-inference-lab/b12x/commit/84fa0d61) | [`tar::flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py:10-15,98-115,261-337,351-390`](https://github.com/JordiPosthumus/spark-nemochonk/blob/fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18/docker/vendor/b12x-84fa0d61.tar.gz): 16×128 tile 1024 sm_lo+1024 sm_hi+1024 exp_lh; top15 LUT; +0=code15/sm0; rest CSR; [`tar::…/bf12_csr_gemv/_kernel.py:148-178,429-449,472-520`](https://github.com/JordiPosthumus/spark-nemochonk/blob/fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18/docker/vendor/b12x-84fa0d61.tar.gz) decode4/loop/CSR clamp; [`bf12_lossless.py:140-147`](https://github.com/JordiPosthumus/spark-nemochonk/blob/fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18/packages/spark_nemochonk/spark_nemochonk/bf12_lossless.py#L140-L147); [`docs/fundamentals.md:46`](https://github.com/JordiPosthumus/spark-nemochonk/blob/fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18/docs/fundamentals.md#L46); [`aba_012_summary.json:342`](https://github.com/JordiPosthumus/spark-nemochonk/blob/fe74a6141dfe36f7ce5ba33e2228ea19e77d9a18/experiments/2026-12-29-012-sm121-kernels-l2-prefetch-aba/receipts/aba_012_summary.json#L342) | **12.018 bpw** real `lm_head` `87424×5632` (`outliers=101242`=0.020%, Nano card 0.0224%, bit_diff=0/805M); our synthetic **12.02** | **Tier-0** all patterns (±0/subnormal/NaN/Inf); shapes `N%16=0,K%128=0,K≤65535`. |
| **two-sparks 11-bit C11** [`doryspark/nemochonk-two-sparks@44127ba`](https://github.com/doryspark/nemochonk-two-sparks/commit/44127ba2bd9b8cf12d744625aad769118269a31f) | [`r09_c11.hpp:2-12,20-53,55-79`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/r10/src/engine/r09_c11.hpp#L2-L12): 16×64 quad 320w sm+2 mark planes +3-bit extras + patches; [`r09_c11.cuh:7-66`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/r10/src/engine/r09_c11.cuh#L7-L66); [`c12_format.hpp:9-15,94-114`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/r10/src/engine/c12_format.hpp#L9-L15); [`docs/r10.md:129`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/docs/r10.md#L129) | ~**11.0–11.5 bpw** (`c11_verify` rebuilds c12 codes, `c12_verify` matches W bits); our simpler ZIP3 11.7–11.9 | **Tier-0** (variable exp layer over exact 12b codec). Heavy decode: ballot/popc+shuffle+3-bit planes. |
| **two-sparks 128w bit-plane** same commit | [`packing/codec.cu:8-40`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/packing/codec.cu#L8-L40) (side+exponent `lo`+`bits=clz(hi-lo)` planes, 4B header/128w), [`r10/src/shared/codec.hpp:21-73`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/r10/src/shared/codec.hpp#L21-L73) strict inverse, [`tests/codec.cpp:7-21`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/tests/codec.cpp#L7-L21) 65536-pattern test, [`build.py:59-67`](https://github.com/doryspark/nemochonk-two-sparks/blob/44127ba2bd9b8cf12d744625aad769118269a31f/packing/build.py#L59-L67) per-batch roundtrip | `(8+bits+0.25) b/w`, cap `bits≤8`→≤16.25b; e.g. range 8→11.25 | **Tier-0** (all 65536 incl signed zeros; raw segment fallback). |
| **DFloat11** [`LeanModels/DFloat11@4577338`](https://github.com/LeanModels/DFloat11/commit/457733886ce6ebc6d8dda1621fad1ffa2661e028) · [arXiv 2504.11651v3](https://arxiv.org/abs/2504.11651) | [`dfloat11_utils.py:24-34,37-65,68-115,118-170,173-187`](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L24-L34) Huffman exp, maxlen cap, prefix LUT, sm split; [`decode.cu:26-119,180-215`](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L26-L119) thread 8B+12B, 5b gap, 4-level LUT, sm merge; [`dfloat11.py:556-598`](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L556-L598) | paper Table 1: **67.61–69.52% size = 10.82–11.12 b/w**; our **10.72 Gauss / 11.01 Laplace** (H 2.54–2.83) | **Tier-0** (exp only; sm raw; exact LUT). Caveat: LDS/`__ldg` 3–4 level prefix + per-lane bit cursor. |
| **ZipNN** [`zipnn/zipnn@6009704`](https://github.com/zipnn/zipnn/commit/6009704271394f0497dd6352f72aedc6b947bfc0) · [arXiv 2411.05239](https://arxiv.org/abs/2411.05239) | [`data_manipulation_dtype16.c:10-20,64-102,145-155,167-215`](https://github.com/zipnn/zipnn/blob/6009704271394f0497dd6352f72aedc6b947bfc0/csrc/data_manipulation_dtype16.c#L10-L20) bit-reorder + even/odd byte groups; [`zipnn.py:789-812`](https://github.com/zipnn/zipnn/blob/6009704271394f0497dd6352f72aedc6b947bfc0/zipnn/zipnn.py#L789-L812) BF16 `byte_reorder=10`; [`zipnn_core.c:280-375`](https://github.com/zipnn/zipnn/blob/6009704271394f0497dd6352f72aedc6b947bfc0/csrc/zipnn_core.c#L280-L375) HUF per chunk + raw threshold; [`README.md:194-202`](https://github.com/zipnn/zipnn/blob/6009704271394f0497dd6352f72aedc6b947bfc0/README.md#L194-L202) | **66.3% BF16 (≈10.6 b/w)**, 80 GB/s CPU decode; no fused GEMV | **Tier-0** storage/DA (byte-exact); **not** per-warp decode (chunk Huffman streams, expand-on-load). |
| **NeuZip** [`BorealisAI/neuzip@1224c60`](https://github.com/BorealisAI/neuzip/commit/1224c60160dbc23d9b497b982ba01f84e4953815) · [arXiv 2410.20650](https://arxiv.org/abs/2410.20650) | [`kernels.cuh:53-117`](https://github.com/BorealisAI/neuzip/blob/1224c60160dbc23d9b497b982ba01f84e4953815/cuda/kernels.cuh#L53-L117) split `(sign+top f_save)`+carry+WarpReduce, `:119-178` merge; [`high_level.cu:49-65,81-129,149-153,268-298`](https://github.com/BorealisAI/neuzip/blob/1224c60160dbc23d9b497b982ba01f84e4953815/cuda/high_level.cu#L81-L129) nvcomp ANS on exp; [`binding.py:59`](https://github.com/BorealisAI/neuzip/blob/1224c60160dbc23d9b497b982ba01f84e4953815/neuzip/binding.py#L59) default `precision=7`; lossy examples `precision=3,normalizer=512` | lossless 8+ANS(exp2.6)≈**10.6b**; lossy p=3 ≈6.6b | **Tier-0 only `precision=7`+no normalizer**. p<7+carry (+block normalize) is **Tier-2 lossy** (1–3 mant bits, round bias) → reject for target weights. |
| **HaloMesh HMZ3** local base | [`kernels/hip/packed.hpp:88-159`](../../kernels/hip/packed.hpp) `escape_bytes` backwards read + `unzip8_core` rank/perm; [`include/halomesh_kernels.h:86-92`](../../kernels/include/halomesh_kernels.h) `hm_zip3`; [`variants.hpp:29-36`](../../kernels/hip/variants.hpp) | 32w: 32B sm+12B planes+4B prefix+8b escapes; our ZIP3 u16 prefix **11.52 zero / 11.72 Gauss / 11.90 Laplace** | **Tier-0** (7 exps+8b escape covers 256). ZIP3 prototype = standalone HMZ3. |

**Rejected Tier-2 tricks (do not mix into target weights):** NeuZip `precision<7`
(mantissa trunc+RNE), any VMM “logical 16b” claim that silently depends on SM120
ROP ratio (fine on SM120; on gfx1151 must pay sparse-hi4 index, our ZP12),
MXFP8/draft-NVFP4 copies (draft-only in vLLM-Moet), ZipNN lossy/normalize modes.
Our container makes expansion **bounded**: per-4K block raw escape + whole-tensor
RAW64; uniform-random negative control is exactly `16.000 b/w` (+64 B header).

---

## 2. Codec formats implemented (all CPU-verified)

Block = 4096 weights (16×256 lines for ZP; 128×32 chunks for ZIP3; 16×256 for DF11).
Per-codec header + 8/12B block desc; raw 8 KiB block escape; tensor RAW64 fallback.

- **BF12+CSR**: `lut[16]` top-15 exp; `sm=(sign<<7)|mant7`; code15+sm0=+0; every
  non-+0 outside top15 → sorted CSR `(u16 pos,u16 bits)`. Payload `4096 sm +
  2048 nibbles + 4*nnz`.
- **ZP12+sparse**: per-block `(bias,mode)` max 256-line zero-lines (same score/tie
  as vLLM); `lo8[4096]+mid4[2048]+hi4[128B×stored_lines]`; 16-bit `line_mask` marks
  all-zero lines; `raw` if line_zero<85% or stored≥16; exact CUDA fast/full unpack.
- **ZIP3/HMZ3**: tensor `first` best 7-exp window; per 32w `sm[32]+3×u32 planes+
  u16 local escape prefix`; 8b escape stream; matches packed.hpp bit layout exactly.
- **DF11**: canonical Huffman on exp, lengths ≤16 (minimal frequency-floor cut;
  LUT 2^maxlen), tensor `256B lengths`, per-block `sm[4096]+16×u32 bit offsets+
  bitstream`; 0.125b/w offset tax (removable with longer chunks / warp gap table).

---

## 3. `gfx1151` wave32 decode math (per lane × 8 weights = 256 w/warp)

ISA facts ([RDNA3.5 ISA PDF](https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf):
VGPR alloc p17, SGPR/wave32 p15, `V_PERM_B32` §16.12 p443, `GLOBAL_LOAD_B128` §16.20 p632,
`V_DOT2_F32_BF16` §16.10 p379; [ROCm gfx1151 specs](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)):
`gfx1151` 40 CU, wave32, LDS 128 KiB/CU, L2 2 MiB (+32 MiB Infinity
Cache), VGPR max 256/lane, file 1536 VGPRs/SIMD =192 KiB, wave32 allocation block
24 regs (24/48/72/96 → 16 waves/SIMD; ≤96 holds 16 waves), 106 SGPR+16 TTMP;
`v_perm_b32` byte-selector = 8-bit field/byte (0..7 src bytes, 8..11 sign-ext,
12=0); `v_lshl_or_b32`, `v_lop3`, `v_bfe/v_bfi`, `v_dot2_f32_bf16` (2 BF16→FP32
FMA per instr); `global_load_b128/b64/b32`; `ds_read_b32/u16/u8`.

Layout: lane `l` owns 8 consecutive K weights in its row. Raw = 1× `global_load_b128`
(16B, 512B/warp = 4 lines). BF12 = `b64 sm` (256B/warp) + `b32 nib` (128B/warp),
both 128B-aligned; ZP = `b64 lo8 + b32 mid` (+`b32 hi4` only if line non-zero,
warp-uniform); ZIP3 planes 3×u32/32w (DPP quad broadcast as in packed.hpp) + sm
b64 + rare escape `perm`; DF11 = sm b64 + b128 bit buffer + LUT LDS.

Per 8 weights (`M=4`: 4×`v_dot2_f32_bf16` per 2w = 16 dot2):

| codec | fast-path VALU (unpack+ctl) | break-down | LDS | VGPR est | divergence |
|---|---:|---|---:|---:|---|
| BF12+CSR | **46** | 2×decode4: spread nibbles 4 (`lshl_or`+`and` ×2), 2 perm, `(cb&8)+0x78`+mul mask, lop3, sm 2and+2perm, e 2perm+2shl, 2or ≈21/4w | 0 | 48 | none; CSR loop per row uniform (`row_ptr` clamped once/row) |
| ZP12 fast | **60** | 4×`unpack2_fast`: `perm` lo16 + 4 m_sp + 5 s_sp + add/or/or ≈14/pair; full path `+~32 VALU/8w` (hi4 xor/shift/sub/mask) | 0 (optional 256B→1KB mid LUT: 24 VALU+4 LDS) | 44 | branch on 16-bit line bit is warp-uniform |
| ZIP3 | **84** | per 4w: 4×spread + e+first, `bits=spread(mask)`, pick/rank/perm, lo/hi joins 10 ≈40/4w | 0 | 46 | escape hits per lane; `rank=bits*0x01010100` branchless, escape load rare (2.6% w) |
| DF11 | **56** (+16 LDS) | per 8w: 8× LUT (prefix `>=240` 3-level), length LUT+shift, sm merge; variable `while free_bits<32` trip count | 16 | 52 | **worst**: per-lane length variance; 4-level `>=240` branches; decode advances cursor, warp waits slowest lane |

Compute vs bandwidth sanity: 212 GB/s at 12b/w = **141 G weights/s/rank**; BF12
46/8=5.75 VALU/w → **0.81 T lane-ops/s**, ~12% of ~6.7 T VALU/s (40CU×2 SIMD×32×
2.6GHz, single-issue) + 4% dot2; ZIP3 22%, DF11 ~18% VALU+5% LDS. So all four
are DRAM-bound at 16 waves/SIMD if ≤96 VGPR; DF11's risk is LDS bank conflicts
(random LUT index) and `s_waitcnt` latency, not raw VALU.

**Fail-closed bounds without hot-path checks** (validate once at plan/build, then
fixed-size superblock reads):
- header: magic/ver/codec/`n%4096==0`/`payload_bytes==len`/table offsets monotone
  inside payload (our `read_header` + per-block `pos<4096` checks; 4 malformed tests pass).
- ZP: `popcount(line_mask)==#hi4_lines` checked at load → kernel `hi4_ptr += popc`
  never overruns; bitmap bit branch uniform.
- ZIP3: `prefix[i+1]>=prefix[i]`, `prefix[last]+popc(esc)=n_escapes`, escapes read
  from `end-8` backwards (packed.hpp `escape_bytes`) so last partial doesn't OOB.
- BF12: CSR `row_ptr` clamped `min(row_ptr,nnz)` as in b12x `_kernel.py:472-520`;
  `col` masked/predicated at patch (never used as an index for global load).
- Global loads use 32-bit **buffer resource** bounds (`valid 32_UINT`, raw byte
  bounds per `packed.hpp:25-28`): OOB lane returns 0 (ISA Table 46), no VM fault;
  header/table validated on host/load so no per-weight `if`.

---

## 4. Prototype results (all repairable via `python3 analyze.py`)

Full tables in [`REPORT_TABLES.md`](REPORT_TABLES.md). Highlights (4M weights):

- **Exhaustive 65,536-pattern proof:** BF12/ZP12/ZIP3/DF11 auto **and forced
  compressed** = **0 bit diffs**; ZP12 **all 240 (bias,mode)** × 65,536 = **0**;
  malformed header/truncated/bad-codec/payload-mismatch = all rejected.
- **Gaussian 0.03** (entropy 2.544): BF12 **12.020** (555 outliers ≈0.013%),
  ZP **12.095** (`lz=98.61%`), ZIP3 **11.723** (2.59% escapes), DF11 **10.719**.
- **Laplace 0.03**: BF12 12.028, ZP 12.316 (lz 95.98%), ZIP3 11.899, DF11 11.008.
- **rowmix 0.008–0.06**: BF12 12.027, ZP 12.186 (97.07%), ZIP3 11.873, DF11 10.990.
- **zero-infl 5% ±0**: BF12 12.023, ZIP3 12.113, DF11 10.887, **ZP → RAW 16.0**
  (mode cannot be 0; every 256-line has a zero → `lz=0%`, threshold fallback).
- **all_zero**: DF11 **8.141**, ZIP3 11.516, BF12 12.016, **ZP → RAW 16.0**.
- **uniform_finite / uniform_bits (incl NaN/Inf)**: all → **RAW64 16.000**,
  expansion = 64 B / 8 MB = 7.6e-6. Bound holds per 4K block too (`raw_blocks` col).
- **Speed**: C++ decode 4M → BF12 4.8ms, ZP 2.2ms, ZIP3 4.4ms, DF11 45.2ms; encode
  BF12 10ms, ZP 57ms (calibrate), ZIP3 32ms, DF11 41ms. (CPU timings only indicate
  instruction weight; DF11 ~10× slower than ZP, ~9× BF12.)

---

## 5. Analytical `3× gfx1151` round projection (NOT measured GPU)

Shared stream `B=29.85 GB`, `636 GB/s` → raw floor `46.93 ms`; `T_raw=58 ms/round`
→ `other=11.07 ms`. Two bounds: proportional `T=58·r` and Amdahl
`T=11.07+46.93·r`. (`26.60+2.95=29.55`; using 29.55 instead of stated 29.85 shifts
results by only **0.1 ms** — flagged, not silently rounded.)

| codec | dist | bits/w | r | T_ideal ms | T_Amdahl ms | tok/s (3 acc) | tok/s (4 acc) |
|---|---|---:|---:|---:|---:|---:|---:|
| BF12+CSR | gauss .03 | 12.020 | .7512 | 46.33 | 46.33 | 64.8 | 86.3 |
| ZP12 | gauss .03 | 12.095 | .7559 | 46.54 | 46.54 | 64.5 | 85.9 |
| ZIP3 | gauss .03 | 11.723 | .7327 | 45.45 | 45.45 | 66.0 | 88.0 |
| DF11 | gauss .03 | 10.719 | .6699 | 42.51 | 42.51 | 70.6 | 94.1 |
| BF12+CSR | laplace .03 | 12.028 | .7517 | 46.35 | 46.35 | 64.7 | 86.3 |
| ZP12 | laplace .03 | 12.316 | .7697 | 47.19 | 47.19 | 63.6 | 84.8 |
| ZIP3 | laplace .03 | 11.899 | .7437 | 45.97 | 45.97 | 65.3 | 87.0 |
| DF11 | laplace .03 | 11.008 | .6880 | 43.36 | 43.36 | 69.2 | 92.3 |

Baseline `58 ms` → `51.7–69.0 tok/s`. **BF12 → 64.8–86.3 tok/s (+25%)**, DF11 →
70.6–94.1 (+36%). Unexploited gap: ~11 ms fixed + extra ~0.3–0.7ms/index tax;
DF11 entropy floor `8+2.5=10.5b` would reach ~41.9ms/72–96 tok/s if offsets shrink.

---

## 6. Smallest decisive hardware disproof test (real Flash BF16)

1. **CPU 30 s audit (no GPU):** `python3 real_probe.py mistral-flash/<shard>.safetensors
   --tensors <dense qkv/o/mlp>,<lm_head shard> --max-weights 8M --json probe.json`.
   Reads only BF16 slices; outputs exact BF12/ZP/ZIP3/DF11 b/w and block fallbacks.
   **Disproof gate 0:** if BF12 outliers >0.5% or `ZP lz<95%` or `DF11 avg exp>3.2b`,
   scale wrong tensor; expected: BF12 `~12.02`, ZP `~12.05–12.10 (lz 97.5–98.1)`,
   DF11 `~10.7–11.0`. Also check `zero_frac`/all-zero rows (ZP killer).
2. **One-tensor HIP microbench (dev build, 10 min, no cluster push):** extract
   `[7168,5632]` dense (80.7 MB) + `lm_head` `[8192,5632]` slice (92 MB); pack with
   `codec.hpp` layout; kernel: wave32, 32 lanes×8w/lane, `buffer_load_dwordx4` raw
   vs `b64+b32(+hi4)` / `b64+b32` LUT / `b64+b32×3` ZIP3 / `b64+b128`+LDS DF11,
   accumulate `M=4` with `v_dot2_f32_bf16`; flush 64 MB (L2 2 MB, IC 32 MB), 15
   reps median, `audit_isa.py` (0 spill/scratch/FP64, ≤96 VGPR).
   **Decisive pass = packed_time ≤ raw_time·(bits/16)·1.08 AND unpack hash==raw
   AND effective BW ≥ 0.90·212 GB/s.** Any codec failing 1.08× byte-scaling or
   0.90 BW is disproved on gfx1151; if all pass, scale to `29.85 GB/636`:
   BF12 predicted **-0.7 to -1.0 ms/100MB** on these two shapes → ~-8.5 ms/round
   (58→46.3 is -11.7 incl. fixed; measured tensor delta is the honest number).
   Kill criterion: measured `Δround <4 ms` (7%) ⇒ don't add decoder complexity;
   ship BF12 only. Check DF11 M=1→M=4 slope separately (if M=4 improves less than
   BF12+bytes, LDS/branch is eating the 1.3b win).

---

## 7. Ranked ship plan for gfx1151

1. **BF12+CSR** (1024-tile row-major: 8B sm+4B nib/8w, LUT 4 SGPR; CSR patched
   per row with clamped row_ptr; raw 4K fallback). Expected 46.3 ms/round (+25%
   tok/s), 48 VGPR, 16 waves/SIMD, 0 branch divergence, 12.018 proven on real
   Flash `lm_head`. Add `M>4`? same kernel path; prefill unpack-once scratch like
   `bf12_lossless.py:218-225`.
2. **DF11 for `lm_head`/big dense only** (tensor-wide canonical LUT, 8w/lane with
   two-level 4 KiB LDS LUT `entry=(len<<8)|sym`, per-lane 64-bit bitbuf, sm b64;
   chunk offsets 1×u32/256w or warp gap table). Expected 42.5–43.5 ms/round
   (+10% over BF12) if `audit_isa` shows no spills and LDS conflict ≤2-way; drop
   to BL12 if `dec > raw*ratio*1.05` gate fails.
3. **ZIP3** only if keeping HMZ3 `packed.hpp` code (ratio 11.7, 84 VALU/8w, already
   in-tree escape end-load safety); not worth over BF12 unless 0.3b/w = ~1ms
   measured free.
4. **ZP12** don't ship on RDNA unless real probe proves `lz≥98%` AND you add +0
   handling; 60 VALU fast (faster than ZIP3) but 12.10b ≈ BF12 bytes at +14 VALU
   and zero-heavy cliffs.
