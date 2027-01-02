# E04 REPORT — offline GGUF handoff bound to immutable bytes

Lane E04. Host C++ only, CPU 9 (`taskset -c 9 nice -n 19`), one job, no HIP
runtime or devices, no network, no payload bytes, no commits, no approvals.
Inputs read-only: `review/cycle/d65` (kit, SHA256SUMS verified before and
after) and `review/cycle/public/gguf/0..6` (header slices only).

## Problem confirmed

A70's finding reproduces on the unmodified D65 manifest: strict admission
decides from the mutable `ShardSummary` plus a sealed copy of *metadata*
facts only. Tensor names, tensor offsets/geometry and `alignment` were
unsealed and nothing re-read the header bytes, so a relaxed parse could be
repaired after the fact into a passing strict input. Measured on D65 (red run,
5 admitted laundering cases, see below).

## Fix

Strict admission is now a function of the immutable header bytes plus the
declared external size:

1. every shard must carry a `SealedSource` (the consumed header bytes and the
   parse-time declared size), sealed only by a successful parse;
2. the sealed bytes are re-parsed under strict **default** `ParseOptions`, and
   the same admission must hold for that authoritative result;
3. the caller-visible summary must agree with the authoritative parse on the
   physical facts: alignment, tensor geometry, and - when native layout is
   required - header_end, data_offset, file_size; `metadata_kv_count` is
   bound during revalidation;
4. optional `trusted_file_sizes` must match both the sealed size and the
   summary.

Caller-visible state can therefore cause rejection but can never cause
admission. The duplicated `ParserSourceFacts` field set and its ~90-line
comparison validator were deleted rather than extended.

## Evidence

Command (reproduces everything, ~2 min):

```
CPU=9 ./repro_e04.sh --headers <dir with header slices 0..6>
```

Observed: `E04_REPRO_PASS`, exit 0.

### Preserved D65 suite (unchanged test file) against the E04 manifest

GCC 16.2.1 `-O2` default and strict (`-ffp-contract=off -fno-fast-math`),
Clang 23.1.8 `-O1 -g`, Clang `-O2 -g` ASan+UBSan+LSan default and strict:
all pass, empty stderr, and stdout byte-identical to the same suite built
against the untouched D65 manifest (`PRESERVED_SUITE_STDOUT_IDENTICAL`).
Key lines unchanged:

```
SIZE_BUDGET gpu_bound_mib=107.410 host_bound_mib=11.980 total_bound_mib=119.391 cap_mib=240.000
HOST_TESTS_PASS failures=0
```

No test was edited; `kit-e04/test_obl_gguf_mxfp4.cpp` is byte-identical to D65.

### Independent red/green test (`test_e04_handoff.cpp`, own fixtures)

Same source compiled against both manifests.

- RED on D65: exit 1, 5 laundering cases admitted (`admitted=1 want=reject`).
- GREEN on E04: exit 0, all rejected, all controls admitted.

| case | D65 | E04 rejection |
|---|---|---|
| `launder_alignment_flip` (source alignment 64, summary flipped to 32) | admitted | `contract_mismatch`: summary alignment differs from parser source |
| `launder_offset_move` (one tensor offset moved into slack) | admitted | `contract_mismatch`: summary tensor geometry differs from parser source |
| `launder_align_and_offset` | admitted | `contract_mismatch`: summary alignment differs from parser source |
| `launder_real_offset_repair` (real header 1, offsets swapped in bytes, parsed relaxed, offsets repaired in the summary) | admitted | `routed_identity_mismatch` from the authoritative re-parse |
| `launder_real_name_repair` (same source, names re-paired instead) | admitted | `routed_identity_mismatch` from the authoritative re-parse |

Controls that must admit on both: unmutated synthetic projector at alignment 32
and 64, projector parsed from a buffer longer than its header, and the real
head-only headers. Controls that must reject on both: caller-built summary
without provenance, and byte-swapped real header under a strict parse.

### Head-only real metadata

`--verify-headers` on the public header slices, GCC strict and Clang
ASan+UBSan strict, identical stdout:

```
REAL_HEADERS_PASS text_tensors=1348 bf16=506 f32=770 mxfp4=72 file_bytes=248580531456 mmproj_tensors=277 mmproj_bytes=3430539264 routed_identity=72 real_swap_rejected=1 native_layout=7
```

Only header slices were read; no payload bytes.

### Cost

| run | D65 | E04 |
|---|---|---|
| preserved suite, synthetic | 0.09 s, 62,400 kB | 0.11 s, 81,340 kB |
| preserved suite, real headers | 0.10 s, 62,468 kB | 0.12 s, 81,336 kB |

The +18.9 MB is the sealed shard-0 header (19,183,840 B minus padding) held
once and shared; strict admission adds two structural re-parses per shard
(revalidation plus the source stage), which do not scale with header bytes
because filler strings are bounds-checked, not copied.

## File count

- 1 file changed: `kit-e04/obl_gguf_manifest.hpp`.
- 1 new independent test: `test_e04_handoff.cpp`.
- 1 new reproduction script: `repro_e04.sh`.
- 4 records: `PLAN.md`, `REPORT.md`, `DELTA.md`, `SHA256SUMS`.
- `kit-e04/` carries 6 files: the patched manifest plus 5 byte-identical D65
  files (preserved test, spec header, two `.hip` files, mock HIP header).
- `kit-d65/` (10 files) is the untouched input copy used for the A/B runs.

## Strict totals conditionality

Unchanged and still conditional: `require_exact_pinned_file_bytes` defaults
to `false` in `validate_obl_text_manifest`,
`validate_obl_text_manifest_shape` and `validate_obl_mmproj_shard`. Strict
admission validates source-consistent bounds, counts and the sealed bytes, but
does **not** pin the published aggregate totals (248,580,531,456 B text,
3,430,539,264 B mmproj) unless the caller passes `true`. The preserved j78
cases still show a source-consistent extra trailing byte admitting by default
and failing only under the exact flag. E04 does not tighten or loosen this.

## Shared ownership and lifetime

- The seal is `std::shared_ptr<const SealedSource>`: immutable after a
  successful parse, no public setter, no constructor a caller can use.
- Copies of a `ShardSummary` share one buffer; the header is copied once per
  parse, not per summary copy.
- The buffer holds only the consumed header bytes `[0, header_end)`, so a
  caller passing a whole-file buffer does not pay a whole-file copy.
- Lifetime is reference-counted, so a summary may outlive the caller's header
  buffer. This matters: the D65 fixtures parse from local temporaries.
- `source()` returns `const SealedSource*`; a caller-built summary returns
  `nullptr` and fails closed in strict admission.
- Re-parses never seal again, so admission adds no further copies.

## Limitations and unresolved evidence

- Tensor **names** are not compared against the source. D65's own green case
  `name256` requires a renamed tensor to be admitted, so binding names would
  have meant editing a preserved test. Names cannot launder a bad source
  (the authoritative re-parse validates them from bytes), but a caller can
  still present a summary whose names differ from the file. Consumers that
  need names should take them from the sealed source, not from the summary.
  Routed-slab names are effectively bound by the pin table plus geometry
  binding.
- `declared_file_size` is caller-supplied at parse time. The seal binds it to
  the bytes but cannot check it against the filesystem; independent binding
  still requires passing `trusted_file_sizes`.
- A summary parsed with relaxed or non-default `ParseOptions` no longer
  reaches strict admission and no longer passes structural revalidation. This
  is intended, but it narrows the documented shape-only escape.
- Synthetic fixtures plus head-only real metadata only. No payload bytes, no
  tensor data validation, no hashing, no real weights.
- No HIP compile or device run (task forbids HIP runtime/devices). The
  manifest header is not included by either `.hip` file or by the spec
  header, so the change cannot reach the kernel or bench path.
- GCC ASan could not link (system `libasan.so.8.0.0` absent, same as D65);
  Clang ASan+UBSan+LSan ran the full suite and the real-header path.
- No inference parity, throughput or latency claim: nothing on the token path
  was touched, so the four-dimensional performance contract is unchanged and
  unmeasured here.
- Independent review (including independent reviewer) remains required; this report is
  preliminary work, not a signoff.

## Artifacts

- `work/e04/PLAN.md`, `work/e04/REPORT.md`, `work/e04/DELTA.md`
- `work/e04/repro_e04.sh`, `work/e04/test_e04_handoff.cpp`
- `work/e04/kit-e04/obl_gguf_manifest.hpp`
- `work/e04/kit-d65/` (untouched input copy)
- `work/e04/SHA256SUMS`
