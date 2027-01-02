# D51 Track 4 GGUF follow-up: resolves J61 review (host-only, private/untracked)

Resolves J61's GGUF findings against the D45 standalone overlay. Scope:
one CPU (`taskset -c 11`, `nice -n 19`), host-only GCC 16.2.1 and Clang
23.1.8, read-only archived header metadata only, no payload weights, no other
[Local workflow details omitted.]
compiler or device execution, no commits or deploy, no approval.
`obl_gguf_mxfp4_spec.hpp`, `obl_gguf_mxfp4_gfx1151.hip`,
`obl_gguf_mxfp4_bench.hip`, and `mock_hip/hip/hip_runtime.h` are
byte-identical to D45: exact D45 loader, native values, and precision are
unchanged.

## Inputs and hashes

- J61 review (read-only, only review evidence used):
  `lab/wave8-evidence/J61-review.md` SHA-256
  `7a79fec59c4916a624c53c072d0daa5d03d796e89d979fbdf2dfe03b9d34504b`
  (verified before work).
- D45 standalone baseline (read-only):
  `work/d45-gguf/SHA256SUMS` SHA-256
  `7637ce0a453e324dacd16ea5c8b91230bb29aabfcb93db79542e5c0e4703dd17`;
  `sha256sum -c SHA256SUMS` passed all 8 entries before copying.
- Archived read-only header metadata `research128/obl/heads/`:
  - `0` `09a61ef68e8a08230fda837475a03774bc8c5b50525da9f572d646a5f5367881`
  - `1` `b89acae76107bc3cc769d6c601a47546c72714b9c1b28c858d5b1dafbb542bf9`
  - `2` `41acd729fcab977808b72f51e691ad89cc10eeb1eda2e91c2ca8078d19cc7a07`
  - `3` `415da2a493a1ddda3118fe6d52a559a45079a1a135ed6b595207fdf998f87aae`
  - `4` `337d6c28653be581d3be3bddd4a0acb85875b2e476bd9d0ba6af1eace2d28667`
  - `5` `3642cdbd0159e1f0b33c7a08ef647a8b2f3b92c5f773e90a5a4c3f7c19a60fb2`
  - `6` `66b892760f818401b9ba14e515e7106511fb1017e2107e869eb81f1a68f9b824`
- D51 overlay file SHA-256 (unchanged D45 files match D45 SHA256SUMS):
  - `obl_gguf_manifest.hpp`
    `b844267afc493efc9286684ccd675823a10facab32412ebf5b2f38f09d3f4698`
  - `obl_gguf_mxfp4_spec.hpp`
    `50d421654e19b8b91918490f7ddb461d387faf25930905afc246e6fa12d88deb`
  - `obl_gguf_mxfp4_gfx1151.hip`
    `3a5f5533fffe76ec9ef706cd62475ecd398f2da7cd05abce6333f8ab98197d90`
  - `obl_gguf_mxfp4_bench.hip`
    `909ff4ec4325825c190afcfd7e603eca6189b6cc21c1af3f990dc1a32b997eb2`
  - `test_obl_gguf_mxfp4.cpp`
    `21d92ece84153e93099fdef228913b2b80f78364222aa81fdd56bbcee698b394`
  - `repro.sh`
    `8d8119f0c264cda6af05b95434d58a1b3be7f3ec1bd3e4bc6eee119fac8584e6`
  - `mock_hip/hip/hip_runtime.h`
    `c5daf7a9595b7884c56c876b75a22e21def63cd0623e551fea5fd332b8cba7e1`
- `SHA256SUMS` covers `REPORT.md` and all seven overlay files above.
  `sha256sum -c SHA256SUMS` verifies all 8 entries.

## Real header facts measured (metadata only, no payload)

All 7 headers lack `general.alignment`, so alignment defaults to 32. Every
tensor relative offset is 32-byte aligned. Parsed header metadata:

| Shard | Tensors | BF16/F32/MXFP4 | data_offset | data_offset % 256 | Split/text metadata |
|---|---:|---|---:|---:|---|
| 0 | 15 | 0/0/15 | 19183840 | 224 | split.no=0; block_count=52, context_length=1048576 |
| 1 | 15 | 0/0/15 | 1248 | 224 | split.no=1, split.count=6, split.tensors.count=1348 |
| 2 | 15 | 0/0/15 | 1216 | 192 | split.no=2, split.count=6, split.tensors.count=1348 |
| 3 | 15 | 0/0/15 | 1248 | 224 | split.no=3, split.count=6, split.tensors.count=1348 |
| 4 | 439 | 165/262/12 | 26496 | 128 | split.no=4, split.count=6, split.tensors.count=1348 |
| 5 | 849 | 341/508/0 | 51584 | 128 | split.no=5, split.count=6, split.tensors.count=1348 |
| 6 | 277 | 212/65/0 | 18432 | 0 | no split.*, no nemochonk.*; clip projector |

Routed MXFP4 layout: 72 slabs (36 up, 36 down), contiguous from data-section
relative offset 0 in canonical up/down order. Shards 0, 1, 2, 3 carry 15
slabs each; shard 4 carries 12; shards 5 and 6 carry none. Slab size is
2,994,733,056 B, so each shard's routed offsets are `k * 2994733056` for
`k = 0..14` (0..11 on shard 4). All 72 routed relative offsets are
256-byte aligned (`slab_size = 2^23 * 51 * 7`). All metadata keys and tensor
names contain no `mtp`/`nextn` tokens; every `blk.` occurrence is at key start
or preceded by `.`.

## Findings resolved

### 1. High: routed tensor offsets are not pinned

- `obl_gguf_manifest.hpp` now separates layers explicitly:
  - `validate_obl_text_manifest_shape` and `parse_and_validate_shard` perform
    structural/shape validation only (names, types, dims, alignment, bounds,
    overlaps, counts, byte sums, inventory).
  - `expected_routed_slab_pin`, `validate_routed_slab_identity_for_shard`, and
    `validate_obl_routed_identity` pin each of the 72 native routed slabs to
    its published shard and data-section-relative offset:
    shards 0..3 x 15 slabs, shard 4 x 12 slabs, offsets `k * 2994733056`.
  - Strict `validate_obl_text_manifest` (default
    `require_exact_routed_identity=true`) runs shape validation then exact
    routed identity. `parse_and_validate_shard` enforces the same identity
    whenever `split.no` is present (default
    `enforce_routed_slab_identity=true`; disabling it gives shape-only
    parsing). Identity mismatches return new `RoutedIdentityMismatch`
    (`routed_identity_mismatch`).
- J61's exact attack is reproduced and rejected both from raw GGUF bytes and
  from parsed manifest summaries: swapping the equal-size offsets of
  `blk.12.ffn_down_exps.weight` (offset 0) and
  `blk.13.ffn_up_exps.weight` (offset 2994733056) in shard 1.
  - Parser: `RoutedIdentityMismatch` naming the offending slab.
  - Strict manifest: `RoutedIdentityMismatch` naming the offending slab.
  - Shape-only manifest and explicit identity opt-out accept the swap, which
    proves the tests distinguish shape validation from exact identity.
  - Real archived header 1 is patched in memory only (8-byte offset swap) and
    both parser and strict manifest reject; no input file is written.
  - All 72 pins match real archived headers via `--verify-headers`
    (`routed_identity=72 real_swap_rejected=1`).
- Limits of claim: identity covers the 72 native routed slabs' shard and
  data-section-relative offset plus shape-checked name/type/dims. It does not
  pin non-routed tensors, `data_offset`/absolute file offsets, complete
  metadata digests, or payload bytes. No payload validation is claimed.

### 2. Medium: projector split metadata is ignored

- `validate_obl_mmproj_shard` now rejects (as `BadShardMetadata`, before count
  checks) any `split.no`, `split.count`, `split.tensors.count`,
  `nemochonk.block_count`, or `nemochonk.context_length` on the standalone
  projector.
- Tests cover each split field alone, the exact J61 synthetic 277-tensor
  projector parsed from GGUF bytes with `split.no=5`, `split.count=6`,
  `split.tensors.count=1348`, and text-model metadata presence. All reject;
  base synthetic mmproj and real archived header 6 pass.

### 3. Medium: layer-token recognition skips punctuation boundaries

- `is_ident_token_char` (ASCII alphanumeric) and `is_ident_separator` (`.`,
  `_`, `-`) now define token boundaries explicitly. A `blk.` preceded by an
  alphanumeric token character stays a longer token (`tblk.52.foo` exception);
  a `blk.` preceded by an allowed separator must parse as exact canonical
  `blk.<digits>.`; any other preceding character (for example `/`, `:`, space,
  `+`, `=`) fails closed.
- Tests cover J61's exact names `x/blk.52.w`, `x:blk.052.w`,
  `x blk.51-.w`, plus valid-layer boundary `x/blk.5.w`, through
  `is_forbidden_mtp_ident`, metadata key parsing, tensor name parsing, and
  manifest validation. `tblk.52.foo` still parses as both metadata key and
  tensor name; allowed `.`, `_`, `-` separators remain valid; all 7 real
  headers still pass.

### 4. Medium, conditional: TP3 alignment only checks relative offsets

- Verified before enforcing: GGUF tensor offsets are relative to the data
  section, and archived text shard `data_offset` values are 32-byte aligned
  but not 256-byte aligned (`% 256` = 224, 224, 192, 224, 128, 128). Therefore
  absolute file offsets for every tensor in shards 0..5 fail 256-byte
  alignment, while all routed slabs satisfy 256-byte alignment relative to
  `data_offset`. Requiring absolute 256-byte alignment would reject all
  native text shards, so the requirement cannot be an absolute file-offset
  check for this contract.
- `ParseOptions::require_tensor_alignment` and `kTp3ShardAlignment` comments
  now state that the check is data-section-relative, never an absolute
  file-offset check. A test constructs `data_offset=64`, `rel_offset=0`,
  verifies `require_tensor_alignment=256` accepts it, and asserts absolute
  offset `64 % 256 != 0` to lock the semantics. Existing 256-relative
  misalignment rejection test remains.
- If future direct file-backed tensor addressing requires 256-byte absolute
  addresses, the loader must copy, pad, or align the mapping base; the native
  headers do not provide that property. Recorded as a limitation.

### 5. Low: two shape tests reject for the wrong reason

- Wrong-dimension W1/W2 fixtures now use expected MoE layer `blk.3` instead of
  non-MoE `blk.0`, and `expect_err` now asserts the error detail substring
  (`W1 slab dims mismatch`, `W2 slab dims mismatch`). The MXFP4 `dim0 % 32`
  test also uses `blk.3` and asserts `dim[0] not divisible by ggml block size`.
  Exits for the intended layer, dimension, or divisibility reason are now
  distinguishable.

### 6. Low: standalone reproduction incomplete

- The D51 overlay is complete: 7 code/script files plus `mock_hip` header,
  `REPORT.md`, and `SHA256SUMS`. `repro.sh` verifies `SHA256SUMS` (all 8
  entries), uses a `d51-gguf-repro` owner-private scratch directory removed by
  trap, pins CPU 11 with low priority, and guards with an explicit exit 2
  message if `SHA256SUMS` is missing.
- Copied the whole overlay to a scratch directory and ran `./repro.sh`: exit
  0, empty stderr, `HOST_TESTS_PASS failures=0`, `REPRO_PASS`. Removing
  `SHA256SUMS` from that copy made `repro.sh` exit 2 with
  `missing SHA256SUMS in ... (incomplete overlay)`.

## Red phase (host, one CPU)

Before editing `obl_gguf_manifest.hpp`, new regression tests were compiled
against unmodified D45 `obl_gguf_manifest.hpp` with GCC strict
(`-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`).
Exit 1, 17 `TEST_FAIL`s:

- strict manifest accepted swapped `blk.12`/`blk.13` offsets (1)
- parser accepted swapped `blk.12`/`blk.13` offsets (1)
- mmproj accepted split metadata and text-model metadata (2)
- four punctuation-boundary names accepted by `is_forbidden_mtp_ident`,
  metadata parser, and tensor parser (4 x 3 = 12)
- manifest accepted a punctuation-boundary `x/blk.52.w` tensor name (1)

## Green verification (host, one CPU)

Commands run after the last code edit:

```
cd work/d51-gguf
CPU=11 ./repro.sh \
  --verify-headers /workspace/HaloMesh-DSpine-study-20261228/research128/obl/heads \
  --mock-hip
```

Result: exit 0, `REPRO_PASS`. Checks enforced by `repro.sh`:
- `sha256sum -c SHA256SUMS`: all 8 entries OK.
- GCC 16.2.1 default and strict: exit 0, empty stderr, byte-identical stdout.
- Clang 23.1.8 `-O1 -g` and `-O2 -g` ASan+UBSan+LSan default and strict
  (`-fdenormal-fp-math=ieee`): exit 0, empty stderr, no sanitizer errors,
  byte-identical stdout to GCC strict.
- Loader/oracle unchanged: `ALIGN_LOADER checked=28992 alignments=16 bad=0
  verdict=PASS`; `ALIGN_ORACLE checked=463872 bad=0 verdict=PASS`.
- Exact/special/skip unchanged: special negative
  `sc99_slow_w=0x8020 fast_w=0x7f807f80 slow_h=0x0000 fast_h=0x4380
  fast_bad_rows=64/64 neg_sc0_bad=0`; budget `gpu_bound_mib=107.410
  host_bound_mib=11.980 total_bound_mib=119.391 cap_mib=240.000`.
- Real headers GCC strict and Clang O2 strict ASan+UBSan+LSan, identical
  stdout, exit 0, empty stderr:
  `REAL_HEADERS_PASS text_tensors=1348 bf16=506 f32=770 mxfp4=72
  file_bytes=248580531456 mmproj_tensors=277 mmproj_bytes=3430539264
  routed_identity=72 real_swap_rejected=1`.
- Mock-HIP bench (no HIP compiler, no-op host stub): Clang and GCC compile and
  run `--reps 1 --warmup 0 --flush-mb 64`; both exit 1 as expected with poison
  left by no-op kernels; 44 stdout lines, identical stdout, empty stderr;
  `tracked_peak_mib=119.266 tracked_cur_b=0 cap_mib=240.000 leak_ok=1
  sticky_err=0`; `BENCH_SUMMARY shapes=4 modes=7 cases=28 parity=FAIL
  speed=FAIL leak=PASS verdict=FAIL`.

Mutation checks on scratch copies (GCC strict, all killed):
- ignore routed offset equality (keep shard check): 5 `TEST_FAIL`s (manifest
  swap, manifest detail, standalone identity, parser swap, parser detail).
- force identity helper to `Ok`: 6 `TEST_FAIL`s.
- disable mmproj metadata rejection: 5 `TEST_FAIL`s.
- revert boundary handling to skip unknown punctuation: 13 `TEST_FAIL`s.
- enforce absolute instead of relative 256 alignment: 1 `TEST_FAIL` (TP3
  relative semantics test).

## Limitations

- Host-only, one CPU. No `hipcc`/ROCm compile, ISA audit, GPU/device
  execution, inference parity, or performance measurement. Mock bench is a
  host stub only.
- Only header metadata was read; no tensor payload bytes were read, hashed,
  or validated. Exact identity is metadata-only for the 72 routed slabs
  (shard and data-relative offset), not for non-routed tensors, absolute file
  offsets, complete header digests, or payload contents.
- Archived headers' `data_offset % 256` is nonzero for shards 0..5, so
  absolute 256-byte direct file-backed tensor alignment does not hold for the
  native shards. Only relative TP3 alignment is enforced.
- GCC ASan/UBSan runtime libraries remain absent on this host (as in D45);
  sanitizer runs are Clang ASan+UBSan+LSan. GCC was verified default and
  strict.
- No source changes outside `work/d51-gguf/`, no commits, no approval.

Cleanup: scratch `/tmp/d51-*` build, mutation, standalone-copy, and log files
removed; `repro.sh` scratch removed by trap; no background processes; only
untracked `work/d51-gguf/` remains.
