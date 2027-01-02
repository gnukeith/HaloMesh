# D43 Track 4 GGUF v2 (loads + manifest hardening)

Host-only follow-up to `track4_obl_gguf_mxfp4` (Stage-2, hash-pinned below).
`work/d43-gguf-v2/` is private/untracked, `obl_gguf_mxfp4_bench.hip` is
byte-identical to baseline (`909ff4ec...`), so poison/parity/timing/memory
harness is unchanged.

## What changed

1. **Manifest exact layer index + delimiter** (`obl_gguf_manifest.hpp:351`):
   a boundary `blk.` token now requires `blk.<digits><delim|end>` with delim
   `.`/`_`/`-`/end. Malformed tokens (`blk.`, `blk.52x`, `blk.51x`, `blk.+52`,
   `blk.foo`) fail closed (`ForbiddenMtp`); overflow and idx>=52 still reject;
   ordinary `blk.0..51`, `blk.0051`, `_`/`-`/`.` tails, `tblk.52` stay valid.
2. **Manifest split.no ordering/presence** (`obl_gguf_manifest.hpp:1015-1037`):
   under `require_shard0_metadata`, all 6 shards must carry `split.no`,
   `split.count=6`, `split.tensors.count=1348`, and `split.no == shard index`
   (unique, in-range, contiguous 0..5, ordered). With
   `require_shard0_metadata=false`, omitted split fields are allowed but any
   present split.no/count is still range/exact/order checked.
3. **Manifest checked u32 sums** (reviewer nit #2): all ShardSummary count
   accumulations (`tensors`, BF16/F32/MXFP4/up/down) use checked adds and
   return `Overflow` instead of wrapping.
4. **Address-space preserving qs8 loaders** (`obl_gguf_mxfp4_spec.hpp:61-100`,
   used at `obl_gguf_mxfp4_gfx1151.hip:147`): one host/device `GgufQs8` helper:
   - `base = p - off` (GEP provenance), 4-byte-aligned `memcpy` words
     (`w0,w1` and guarded `w2` only if `off != 0`), no ptr->int->ptr.
   - all row strides G use funnel (not just G%4==0); final `half=1` unaligned
     block uses exact 8-byte `copy` so no read crosses tensor end.
   - funnel bounds proof: `[p-off, p-off+12)` = at most 3 B before p and 3 B
     after p+7; half=0 stays in block; half=1 non-final stays in row;
     final half=1 off!=0 is copy `[p,p+8)`; off==0 only 2 words `[p,p+8)`.
   - host IR (Clang -O2) of helper: 1 `ptrtoint` (low-2-bits offset), 0
     `inttoptr`, GEP `p - off`, i32 align4 loads, 3rd load after `off!=0` branch.
5. **Regression tests** (`test_obl_gguf_mxfp4.cpp:693,1171`): manifest
   valid-ordinary/malformed/delimiter/overflow/split ordering cases; loader
   byte identity across all 16 base alignments x G in {1,2,3,4,5,7,8,48,224}
   x both halves x every block incl final (28,992 half-blocks; allocation ends
   at final block for ASan overread).

Preserved: split-half `(j,j+16)` 17B layout, `SPECIAL_H sc=0 nib=0x99`
(0x8020/0x0000 vs fast 0x7F807F80/0x4380), `sub_ftz_rows_ok`, output poison
(`bench.hip:584-599,617..878`), `MemTracker` add BEFORE `new`/`hipMalloc`
(`bench.hip:175-176,215-217`, cap 240 MiB `spec:279,311`), scope teardown then
`leak_ok` (`bench.hip:980-1020`), word-rounded mask bytes.

## Red -> green

- **Red** (new tests + baseline manifest, GCC `-O2 -std=c++20 -Wall -Wextra
  -Werror -ffp-contract=off -fno-fast-math`): rc=1, 19 `TEST_FAIL`s
  (`blk.52x/52:/51x/blk./blk.foo` missed, parser malformed key/tensor missed,
  missing split.* / out-of-order split.no missed, uint32 count wrap missed).
- **Green** same command after edits: rc=0, 0 stderr, `HOST_TESTS_PASS
  failures=0`, `ALIGN_LOADER checked=28992 alignments=16 bad=0 verdict=PASS`.

## Verification (CPU 11 pinned, all scratch in private 0700 dir, deleted)

- **GCC 16.2.1** default (`-O2 -Wall -Wextra -Werror`) and strict
  (`-ffp-contract=off -fno-fast-math`): rc=0, 0 stderr. Default==strict stdout.
- **Clang 23.1.8** `-O1 -g` default; `-O2 -g` ASan+UBSan+LSan default;
  `-O2 -g` strict + `-fsanitize=address,undefined -fno-sanitize-recover=all
  -fdenormal-fp-math=ieee` + `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
  UBSAN_OPTIONS=halt_on_error=1`: all rc=0, 0 stderr, 0 sanitizer errors,
  stdout byte-identical across all 5 builds (`cmp` OK).
- **Real read-only headers** (`research128/obl/heads`, GCC strict + Clang O2
  strict ASan): both rc=0, `REAL_HEADERS_PASS text_tensors=1348 bf16=506
  f32=770 mxfp4=72 file_bytes=248580531456 mmproj_tensors=277
  mmproj_bytes=3430539264`, stdout identical.
- **Mock-HIP bench** (Clang `-O2 -Wall -Wextra -Werror -x c++ -Imock_hip`;
  GCC same with `-Wno-comment -Wno-unknown-pragmas`): rc=1 expected (no-op
  launches leave poison), 44 lines deterministic byte-identical GCC==Clang,
  `tracked_peak_mib=119.266 tracked_cur_b=0 cap_mib=240.000 leak_ok=1
  sticky_err=0`, 28 RESULT + 12 phase lines, `--reps 0` rc=2. Device branch
  (`-D__HIP_DEVICE_COMPILE__=1` + mocked WMMA/permlane, Clang syntax-only,
  0 warnings) OK. No hipcc/GPU/ISA/speed claim made here.
- **Mutations killed** (scratch copies):
  - M1 drop final half=1 copy guard: Clang ASan rc=1 heap-buffer-overflow
    READ size 4 at last block.
  - M2 swap funnel x/y words: `ALIGN_LOADER bad=21420 verdict=FAIL`, rc=1.
  - M3 weaken split.no==si to range-only: 4 `TEST_FAIL`s, rc=1.

## Prior docs cited (not re-claimed)

- `flash_prefill_ffn_wmma_v3/REPORT.md`: FTZ/0x99/mask-rounding contracts.
- `track4_obl_gguf_mxfp4/REPORT.md`: native split-half, aligned funnel vs
  byte-combine loader, 119.39 MiB bound.
- `review-micro21-a/REPORT.md` (finding #1, nits #1/#2): Stage-2 uintptr
  cast -> flat_load_b64/b32+vmcnt; require split fields all shards; checked
  count sums. New gfx ISA/instruction mix & speed remain unmeasured here.

## Reproduction

```sh
cd work/d43-gguf-v2
CPU=11 MOCK_HIP=1 ./repro.sh --verify-headers /workspace/HaloMesh-DSpine-study-20261228/research128/obl/heads
```
Last run: `REPRO_PASS` (host tests GCC/Clang cmp OK, real headers OK, mock HIP
44 lines/leak_ok=1, scratch auto-removed).

## Files / hashes

Baseline read-only `SHA256SUMS` 6/6 OK at end; work files:

| File | SHA-256 |
|---|---|
| `obl_gguf_manifest.hpp` | `94b2f8b9a9f78e77430cda4dce3f22f54741c1fdaae002427ea8c341fa8901a9` |
| `obl_gguf_mxfp4_spec.hpp` | `a798f09ccaa01ccfc073b40a2944d596ce15afd041a152e259f7de8b27765382` |
| `obl_gguf_mxfp4_gfx1151.hip` | `5ab994d43932a3d62f246d37026052b21bdc86b1812b70f3ab5016859da7b208` |
| `obl_gguf_mxfp4_bench.hip` | `909ff4ec4325825c190afcfd7e603eca6189b6cc21c1af3f990dc1a32b997eb2` (= baseline) |
| `test_obl_gguf_mxfp4.cpp` | `8e9c56fb5354c895026a82b8388759a97106088a80b688ed02f5d014b3171dc0` |
| `repro.sh` | `39b7b7b6e7109a8aa213743fd717e762a3dce408db57624abc7883f16b37d387` |
| `mock_hip/hip/hip_runtime.h` | `c5daf7a9595b7884c56c876b75a22e21def63cd0623e551fea5fd332b8cba7e1` |

Baseline source hashes: manifest `9855dd96...`, spec `cdba1837...`, gfx
`6f725f5b...`, bench `909ff4ec...`, test `1fd8c056...` (match pinned
`SHA256SUMS`).

Cleanup: scratch `/tmp/halomesh/d43-gguf-v2-red.*` deleted; repro temp dirs
trapped; no processes; only untracked `work/d43-gguf-v2/`.
