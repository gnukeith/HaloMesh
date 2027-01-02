# D45 Track 4 GGUF draft follow-up (host-only, private/untracked)

Corrects `work/d45-gguf/` only. No tracked/global edits, commits, network,
SSH/cluster/deployment, GPU/HIP compiler, payload weights, or speed claim.
`obl_gguf_mxfp4_bench.hip` is byte-identical to the baseline/D43 copy
(`909ff4ec4325825c190afcfd7e603eca6189b6cc21c1af3f990dc1a32b997eb2`).

## What changed

1. **Exact qs loader, funnel removed** (`obl_gguf_mxfp4_spec.hpp`,
   `obl_gguf_mxfp4_gfx1151.hip`):
   - Deleted `gguf_load_qs8_funnel` and `gguf_load_qs8_copy` and all
     `G`/final-half special-casing. `gguf_load_qs8_half(blk_row, b, half)`
     only performs `__builtin_memcpy` of exactly 8 bytes from `qs[0..8)` or
     `qs[8..16)`, inside the typed `GgufMxfp4Block::qs[16]` subarray. No
     `uintptr_t`/`assume_aligned`/pointer-int-pointer math; no pre-block,
     cross-block, or post-tensor read.
   - Updated `load_b_gguf` callers (`w1`, `w2`) to the 3-argument loader.
   - Kept native `(j, j+16)` split-half decode, special-scale handling,
     `SPECIAL_H`, `SPECIAL_Y` guard, zero-tile skip, and `bench.hip`
     unchanged.

2. **Exact layer grammar + routed slab inventory** (`obl_gguf_manifest.hpp`):
   - Canonical `blk.<digits>.` layer tokens only: digits required, no leading
     zero numeric aliases, literal trailing dot required, layer `< 52`.
     Missing trailing dot, `-`/`_` delimiters, malformed tokens, aliases, and
     `>= 52` reject (`ForbiddenMtp`, case-insensitive `blk` prefix).
     Existing ordinary names (including mmproj `v.blk.0..29.*`) remain valid.
   - MXFP4 names must be exactly
     `blk.<layer>.ffn_{up,down}_exps.weight` with a canonical layer digit
     string in the 36 expected trunk MoE layers read from the real headers:
     `3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49`.
     Invalid prefixes/layers and non-MXFP4 routed names reject
     (`BadMxfp4Shape`).
   - Manifest inventory tracks up/down per expected layer, rejects duplicate
     numeric slabs (`DuplicateTensor`) and missing/unpaired slabs
     (`ContractMismatch`); totals still pinned to 36/36 and exact byte sums.
   - Corrected D43 test's faulty positives: `blk.0`, `blk.51`,
     `blk.51_extra.weight`, `blk.51-extra.weight`, `blk.0051.weight` are
     now explicit rejection tests; parser positive tests use ordinary
     `blk.51.attn_q.weight` plus an expected-layer routed slab pair.

3. **Shard metadata + count narrowing** (`obl_gguf_manifest.hpp`):
   - `nemochonk.block_count` and `nemochonk.context_length` are required on
     shard 0 specifically (not satisfied globally from another shard);
     present values are still validated on every shard. Real headers place
     both only on shard 0.
   - `split.no` must equal ordered shard index `0..5` (contiguous/ordered),
     `split.count == 6`, `split.tensors.count == 1348`; strict mode requires
     all split fields on all 6 shards (matching real headers). Relaxed mode
     still validates any present fields and rejects out-of-order `split.no`.
   - `checked_add_u32_count(acc, uint64_t)` range-checks before the uint32
     cast and leaves `acc` unchanged on overflow; used for all text count
     sums and mmproj `total_tensors` narrowing.

4. **repro.sh** (`repro.sh`):
   - Explicit argument loop handles `--verify-headers <dir>` and `--mock-hip`
     in either order, including first argument `--mock-hip`; rejects unknown
     arguments, duplicate `--verify-headers`, missing directory/value, and
     non-directory paths with exit 2.
   - `sha256sum -c SHA256SUMS` verifies the complete overlay; scratch is an
     owner-private `mktemp -d` removed by trap; `ulimit -c 0`, CPU 11 default,
     `nice -n 19`.
   - Runs GCC default + strict, Clang O1 + O2 ASan/UBSan/LSan default +
     strict (`-fdenormal-fp-math=ieee`), optional real-header GCC/Clang
     cross-check, and optional mock-HIP bench under Clang and GCC with
     byte-identical output comparison.

## Real header evidence (read-only metadata only, no payload weights)

Read-only parse of `research128/obl/heads/0..5` and `6` (no payload data):
- Shards 0..5 each declare `split.no` 0..5, `split.count=6`,
  `split.tensors.count=1348`; only shard 0 has
  `nemochonk.block_count=52` and `nemochonk.context_length=1048576`.
- Text shards contain exactly the 36 MoE layer IDs listed above, each with
  one `blk.<layer>.ffn_up_exps.weight` and one
  `blk.<layer>.ffn_down_exps.weight` (72 MXFP4 slabs total; no duplicates or
  non-MoE routed layers).
- Ordinary names include `blk.0..51.*` text tensors and
  `v.blk.0..29.*` mmproj tensors; all satisfy exact
  `blk.<canonical-digits>.` token grammar and no `mtp`/`nextn`/`blk.52`
  tokens exist.
- No assumption conflicted with the real headers; all 7 headers pass the
  updated parser and strict manifest validator.

## Red -> green and verification (CPU 11 pinned, `ulimit -c 0`)

- **Red** (updated tests vs D43 manifest): GCC strict
  `-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`
  exit 1 with 33 `TEST_FAIL`s: moved block_count/context_length accepted,
  invalid routed prefix/alias/non-MoE layer/unpaired inventory accepted,
  and malformed layer positive names (`blk.0`, `blk.51`, `_`/`-` suffixes,
  leading-zero aliases, malformed parser names) missed.
- **Green**:
  - GCC 16.2.1 default (`-O2 -Wall -Wextra -Werror`) and strict: both
    exit 0, empty stderr, byte-identical stdout
    (`HOST_TESTS_PASS failures=0`).
  - Clang 23.1.8 `-O1 -g` default and `-O2 -g` ASan+UBSan+LSan
    (`-fsanitize=address,undefined -fno-sanitize-recover=all`) default and
    strict (`-fdenormal-fp-math=ieee`): all exit 0, empty stderr, no
    sanitizer errors, stdout byte-identical to GCC strict.
  - `ALIGN_LOADER checked=28992 alignments=16 bad=0 verdict=PASS`;
    `ALIGN_ORACLE checked=463872 bad=0 verdict=PASS` (integrated loader ->
    split-half decode -> independent double-precision `ref_bf16_weight`
    oracle across all 16 base alignments, G in
    `{1,2,3,4,5,7,8,48,224}`, both halves, all blocks incl final; allocation
    ends at final block).
  - Real headers (`--verify-headers`), GCC strict and Clang O2 strict ASan:
    both exit 0, empty stderr, identical stdout:
    `REAL_HEADERS_PASS text_tensors=1348 bf16=506 f32=770 mxfp4=72 file_bytes=248580531456 mmproj_tensors=277 mmproj_bytes=3430539264`.
  - Mock-HIP bench (no HIP compiler, host-only): Clang and GCC compile/run
    `--reps 1 --warmup 0 --flush-mb 64`, both exit 1 (expected no-op
    kernels leaving poison), 44 lines (28 RESULT + 16 phase/summary),
    identical stdout, empty stderr,
    `tracked_peak_mib=119.266 tracked_cur_b=0 cap_mib=240.000 leak_ok=1
    sticky_err=0`.
  - Device-branch syntax check (Clang x86 host, mocked amdgcn intrinsics,
    scratch copy with asm constraint `v`->`r`): 0 errors/warnings. Not a real
    HIP compile.
  - Existing exact/special/skip tests remain green: `EXACT` parity,
    `SPECIAL_H` (`sc=0 nib=0x99 slow=0x0000 vs fast 0x4380`),
    `SPECIAL_Y` guard negative control, `Struct75` zero skip bit-exact,
    `sub_ftz_rows_ok`, j,j+16 asymmetric negative control, budget
    `119.391 MiB < 240 MiB`.
- **Mutations killed** (scratch copies):
  - M1 wrong qs copy offset: `ALIGN_LOADER`/`ALIGN_ORACLE` `TEST_FAIL`, rc=1.
  - M2 copy offset +1 past final block: Clang ASan
    `heap-buffer-overflow` at final block, rc=1.
  - M3 remove leading-zero alias check: alias rejection tests fail, rc=1.
  - M4 remove trailing-dot requirement: missing-suffix tests fail, rc=1.
  - M5 require metadata from wrong shard: strict manifest tests fail, rc=1.
  - M6 weaken split.no ordering: duplicate/order tests fail, rc=1.
  - M7 allow count overflow/narrowing: `checked_add_u32_count` tests fail, rc=1.
  - M8 disable paired inventory check: unpaired inventory test fails, rc=1.
  - M9 disable expected MoE layer check: non-MoE routed layer tests fail, rc=1.

## Unresolved gaps

- No `hipcc`/ROCm compile, ISA audit, or GPU/device execution was run
  (forbidden by task containment). No speed, instruction-mix, or device
  memory claim is made; the loader is deliberately only exact 8-byte copies.
- GCC sanitizer runtime libraries are absent on this host:
  `/usr/lib/gcc/x86_64-redhat-linux/16/libasan.so` and `libubsan.so` are
  linker scripts pointing to missing `/usr/lib64/libasan.so.8.0.0` and
  `/usr/lib64/libubsan.so.1.0.0`; GCC ASan/UBSan links fail. Sanitizer runs
  above are Clang O2 ASan+UBSan+LSan; GCC was verified strict and default.
- Only header metadata was read from `research128/obl/heads`; no payload
  weights were touched or rehashed in this task.
- `repro.sh --mock-hip` is host-stub validation only, not cluster/GPU
  verification.

Cleanup: scratch `/tmp/d45-*` directories removed by traps; no processes;
only untracked `work/d45-gguf/` created.
