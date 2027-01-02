# E04 PLAN — offline GGUF handoff: bind admission to immutable bytes

Lane: E04 (portability/offline handoff). Scope: `work/e04/` only, CPU 9, host
C++ only. Inputs read-only: `review/cycle/d65` (kit) and
`review/cycle/public/gguf/0..6` (header slices, head-only, no payload).

## Current full path / cost

1. `parse_and_validate_shard(bytes, len, declared_file_size, opts)` parses an
   untrusted GGUF v3 header into a mutable `ShardSummary` and seals a private
   `ParserSourceFacts` copy of *some* facts (declared file size, header_end,
   data_offset, metadata kv count, metadata flags/values).
2. `validate_obl_text_manifest` / `validate_obl_mmproj_shard` validate the
   caller-visible summaries (shape, routed identity, native layout), then
   compare a subset of fields against the sealed copy.
3. Cost: two parses' worth of state kept twice (summary + duplicated facts),
   plus ~90 lines of field-by-field comparison.

Gap (A70): the sealed copy does **not** cover tensor names/offsets/dims or
`alignment`, and nothing re-reads the header bytes. A caller can therefore
take a *relaxed* parse (identity/span checks off) and repair the mutable
summary afterwards (re-pin routed offsets, rename tensors, flip alignment
32<->64) so strict admission passes although the bytes say otherwise.

## Work to remove

- Delete `ParserSourceFacts` (~25 duplicated fields) and
  `validate_parser_source_facts` (~90 lines) and the three `friend`
  declarations that exist only to read that copy.
- Delete the parser-source capacity branch inside `revalidate_shard_summary`
  (replaced by a re-parse of the sealed bytes).

## Work to add (no new fact fields, no hashes)

- `SealedSource { bytes, declared_file_size }`, immutable, shared-owned
  (`std::shared_ptr<const SealedSource>`) and sealed only by a successful
  parse. No public setter; copies of a summary share one buffer.
- Strict admission re-parses the sealed bytes with **default strict
  ParseOptions** and requires the same admission to hold for that
  authoritative result, so a relaxed source can never enter strict admission.
- Caller-visible summaries must agree with the authoritative parse on the
  physical facts: alignment, tensor geometry (count/order/type/dims/rel_offset/
  byte_size), and — when native layout is required — header_end, data_offset,
  file_size. Metadata kv count is bound in revalidation (keeps the D65
  zero/low-count rejections). Tensor *names* are deliberately not bound
  (D65's own green case `name256` requires name drift to be admitted);
  names are re-validated from bytes by the authoritative parse instead.
- `trusted_file_sizes` stays optional and is compared against the sealed
  declared size and the summary size.

## Assumptions

- Admission must be a function of the immutable header bytes plus the declared
  external size; caller-visible state may only cause rejection, never
  admission.
- Existing D65 error codes/details on caller-visible mutations must not change
  (the suite asserts specific errors and detail substrings).
- Header buffers handed to the parser may be temporaries (D65 builders use
  locals), so the seal must own a copy; 19 MiB for shard 0, <64 KiB for the
  rest.

## Conditional end-to-end opportunity / counterargument

Opportunity: closes the laundering class completely for the offline handoff
without touching weights, precision, kernels or the admission gates.
Counterargument: the seal copies the header (19 MiB once per parse) and strict
admission now parses each shard two extra times (revalidate + source stage).
Both are O(header structure) for parse cost and O(bytes) for the one copy;
measured below. No inference-path (TTFT/decode/prefill) code is touched, so no
performance claim is made or implied.

## Minimal disproof

Independent test (own file, own fixtures) that must be RED on D65 and GREEN on
E04:
1. real header 1 with two routed offsets swapped in the bytes, parsed relaxed,
   then repaired post-parse by mutating `rel_offset` -> strict admission must
   reject (D65 admits it);
2. same source, repaired by mutating tensor *names* instead -> must reject;
3. synthetic mmproj source declaring `general.alignment=64`; caller flips
   `alignment` to 32 and moves one non-routed tensor offset into a
   32-aligned-only gap -> must reject.

## Exactness

No arithmetic, rounding or kernel behaviour changes. Only admission
plumbing. Every existing assertion stays; no test is edited.

## Independent validation

- Full D65 suite (unchanged test file) against the E04 manifest, GCC strict and
  Clang ASan/UBSan, stdout compared with the D65 baseline.
- Head-only real metadata: `--verify-headers public/gguf` before and after.
- Independent E04 test run against both manifests (red/green).

## Future isolated hardware protocol

None required: no device, kernel or runtime path is touched. On a cluster node
the only new work is one header copy per parse plus two structural re-parses
per admission, both outside the token loop.

## Retention / fallback experiment

Keep D65 kit copy (`kit-d65/`) pristine for A/B; if the E04 manifest fails any
preserved assertion, revert to D65 and report the failing case rather than
editing a test.
