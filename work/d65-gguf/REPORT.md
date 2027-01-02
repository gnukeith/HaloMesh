# D65 Track 4 GGUF handoff repair for J78 (host-only, private/untracked)

Repairs J78's two conditional gaps and documents the low exact-total finding
against the D60 GGUF overlay. Scope: one CPU (`taskset -c 10`, `nice -n 19`),
host-only GCC 16.2.1 and Clang 23.1.8, bounded builds, synthetic fixtures
only. No real headers/weights/payloads, no archives or search, no network or
services, no GPU/HIP/accelerator work, no child agents, no global edits,
deployment, compute-node access, commits, merges, PRs, or signoff.

## Inputs and constraints

- Inputs read-only: `review/d60-gguf/` and `review/J78-review.md`.
- D60 `SHA256SUMS` verified before copying and unchanged afterward. The digest
  list digest is
  `7ee84272a5244885e606abfe5dadffe6b00ac11af9719c4330be48770ad4c708`
  (SHA-256 of `SHA256SUMS`).
- Copied privately to `work/d65-gguf/` (directory mode 0700, files mode 0600;
  `repro.sh` 0700). No payload bytes were read or validated.

## Delta and file hashes

| File | SHA-256 |
|---|---|
| `obl_gguf_manifest.hpp` | `233515528cf584de1374d216d33833c3865a66594e2131dfcc4338bf33cba0a6` |
| `test_obl_gguf_mxfp4.cpp` | `78693aeee9b0703ed8d4c49e5a3043bbf627fa93b85de452fba4fc921b67b9b7` |
| `repro.sh` | `6a11b83694b72c7ec7a0c29299f987000d16750d6fd8aae9cc1d4e6181888153` |
| `obl_gguf_mxfp4_spec.hpp` | `50d421654e19b8b91918490f7ddb461d387faf25930905afc246e6fa12d88deb` |
| `obl_gguf_mxfp4_gfx1151.hip` | `3a5f5533fffe76ec9ef706cd62475ecd398f2da7cd05abce6333f8ab98197d90` |
| `obl_gguf_mxfp4_bench.hip` | `909ff4ec4325825c190afcfd7e603eca6189b6cc21c1af3f990dc1a32b997eb2` |
| `mock_hip/hip/hip_runtime.h` | `c5daf7a9595b7884c56c876b75a22e21def63cd0623e551fea5fd332b8cba7e1` |

`DELTA.md` records the file-by-file delta. `SHA256SUMS` covers every D65 kit
file including this report and `DELTA.md`. `obl_gguf_mxfp4_spec.hpp`, both
`.hip` files, and the mock HIP header are byte-identical to D60.

## Repairs

### 1. Parser-owned immutable source facts and fail-closed handoff (J78 finding 1)

`ShardSummary` now contains a private, parser-sealed `ParserSourceFacts`
record. Only a successful `parse_and_validate_shard` fills it; no public
setter, constructor, or aggregate initializer can populate it, so a
caller-built summary cannot claim parser source identity. It records the
declared external file size, header_end/data_offset, metadata kv count, and
captured metadata flags/values/namespaces.

Strict admission (`validate_obl_text_manifest`, `validate_obl_mmproj_shard`)
requires parser provenance and checks summary agreement with every source
fact. Clearing the caller-visible projector namespace, split, or
nemochonk/block/context flags no longer hides parser-captured metadata;
clearing or spoofing architecture values is rejected; and source header/data
offset/file-size drift is rejected when native layout is required. Caller-built
summaries without provenance fail closed in strict admission. The
shape-only validator remains usable for structural synthetic summaries without
claiming source identity.

`revalidate_shard_summary` now validates tensor spans against both the
summary capacity and the immutable parser source capacity. Increasing a
relaxed summary's `file_size` to cover an originally short-file span therefore
still fails with `OutOfBoundsTensor`, and this holds for both shape
revalidation and strict admission.

### 2. Trustworthy sizes (J78 finding 1)

Strict admission uses the immutable parser source size/capacity rather than
trusting mutable `summary.file_size`. It also accepts optional independently
trusted sizes through `std::span<const uint64_t> trusted_file_sizes`:

- `validate_obl_text_manifest`: exactly six sizes, each required to match both
  parser source and summary.
- `validate_obl_mmproj_shard`: zero or one size, with the same agreement
  requirement.

Mismatched trusted sizes, wrong-length lists, and tampered summaries checked
against trusted sizes all fail with `ContractMismatch`. Callers with real
files can supply sizes from independent filesystem metadata; the kit's
synthetic tests pass synthetic trusted sizes only.

### 3. Parser limits and count invariants (J78 finding 2)

`revalidate_shard_summary` now rechecks:

- `metadata_kv_count <= kMaxMetadataKvs` (16,384), including parser source
  count agreement for parser-backed summaries.
- tensor count `<= kMaxTensorsPerShard` (8,192).
- each tensor name length `<= kMaxTensorNameBytes` (256; 256 accepted, 257
  rejected with `CountLimitExceeded`).
- `general.architecture` length/safe-identifier rules when present.
- split/nemochonk flag consistency and a lower bound on `metadata_kv_count`
  derived from captured fields (including namespace-only metadata).

Both strict validators reject 257-byte tensor names, 16,385 metadata entries,
and zero/low metadata counts despite captured fields.

### 4. Strict versus opt-in exact totals (J78 finding 3)

Exact aggregate file totals remain opt-in:
`require_exact_pinned_file_bytes` defaults to `false` in
`validate_obl_text_manifest`, `validate_obl_text_manifest_shape`, and
`validate_obl_mmproj_shard`. This is documented in the header top comment,
function comments, and tests. A parser-consistent source with one extra
trailing byte passes default strict admission and fails only when the exact
flag is true (tested for both text and mmproj).

## Tests (red then green)

Added `test_j78_regressions` and preserved all existing checks/assertions.

- Red on the unmodified D60 manifest with the new regression test (GCC strict,
  CPU 10): 15 `TEST_FAIL` checks, exit 1, specifically:
  - 3 cleared projector namespace cases,
  - 2 inflated relaxed short-file handoff cases (shape and strict),
  - 2 oversized tensor names (text and mmproj),
  - 2 metadata kv counts above cap (text and mmproj),
  - 3 zero metadata count cases (text strict, text shape, mmproj strict),
  - 1 low metadata count case,
  - 2 caller-built summaries without provenance (text and mmproj).
- Green after the repair. Additional green coverage tests trusted external
  sizes, architecture spoofing, 256-byte name acceptance, tensor count cap,
  summary file-size tampering, and default-vs-exact extra trailing bytes.
  All original assertions remain and pass.

## Verification (host, CPU 10)

Final kit command (run after report/delta/checksums were sealed):

```
CPU=10 ./repro.sh --mock-hip
```

Observed result: exit 0, `REPRO_PASS`, all 9 `SHA256SUMS` entries OK, empty
stderr and byte-identical stdout across GCC 16.2.1 default and strict
(`-ffp-contract=off -fno-fast-math`), Clang 23.1.8 `-O1 -g`, and Clang
`-O2 -g` ASan+UBSan+LSan default and strict. Key stdout:

```
ALIGN_LOADER checked=28992 alignments=16 bad=0 verdict=PASS
ALIGN_ORACLE checked=463872 bad=0 verdict=PASS
CAL_SPECIAL_NEG sc99_slow_w=0x8020 fast_w=0x7f807f80 slow_h=0x0000 fast_h=0x4380 fast_bad_rows=64/64 neg_sc0_bad=0
SIZE_BUDGET gpu_bound_mib=107.410 host_bound_mib=11.980 total_bound_mib=119.391 cap_mib=240.000
HOST_TESTS_PASS failures=0
```

Mock-HIP bench ran under Clang and GCC with no-op launches, exit 1 expected
with parity/speed failure and clean leak accounting
(`SIZE_BUDGET ... tracked_cur_b=0 cap_mib=240.000 leak_ok=1 sticky_err=0`),
byte-identical GCC/Clang stdout.

Additional host matrix before sealing:

- GCC 16.2.1 default/strict: PASS, identical stdout.
- Clang 23.1.8 `-O1`: PASS, identical stdout.
- Clang 23.1.8 `-O2 -g` ASan+UBSan+LSan default/strict: PASS, identical
  stdout, empty stderr.
- GCC 16.2.1 ASan+UBSan could not link: system `libasan.so.8.0.0` is absent.
  This is an environment limit, not a skipped assertion; Clang sanitizers ran
  the full suite.

## Limits and unresolved evidence

- Synthetic fixtures only. No real headers, archives, model files, payload
  bytes, or real hashes were read or validated. `--verify-headers` was not
  run; real-header verification of the provenance repair remains unrun here.
- No tensor payload validation, hashing, or authentication. Claims remain
  limited to parsed header metadata and structural contract checks; non-routed
  tensor offsets/names/dims beyond generic structural checks are not pinned.
- Parser provenance records the `declared_file_size` supplied to the parser at
  parse time. Callers needing an independent binding should supply sizes from
  actual filesystem metadata through `trusted_file_sizes`.
- Exact aggregate file totals remain opt-in by design and are documented.
- No HIP/ROCm compile or device execution, no inference parity, and no
  performance measurement. Mock-HIP is a host stub only.
- No GCC sanitizer run was possible (missing `libasan.so.8.0.0`).

Cleanup: all D65 build/red/green/matrix scratch directories used `mktemp` and
were removed by traps; no background processes; D60 inputs unchanged and
digest list still matches
`7ee84272a5244885e606abfe5dadffe6b00ac11af9719c4330be48770ad4c708`; only
`work/d65-gguf/` was created in this worktree; no global changes, deployment,
compute-node access, or git operations were performed.
