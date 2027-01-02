# E04 delta against the D65 kit

Only `obl_gguf_manifest.hpp` changed. `test_obl_gguf_mxfp4.cpp`,
`obl_gguf_mxfp4_spec.hpp`, both `.hip` files and the mock HIP header are
byte-identical to D65 (verified with `cmp`).

## `obl_gguf_manifest.hpp` (2,166 -> 2,208 lines; 224 deletions, 266 insertions)

Removed (redundant duplicated state):

- `ShardSummary::ParserSourceFacts` (~25 fields that re-stated summary
  fields) and its `parser_source_` member.
- `validate_parser_source_facts` (~90 lines of field-by-field comparison).
- The three `friend` declarations that existed only to read that copy.
- The parser-source capacity branch inside `revalidate_shard_summary`
  (`source_data_capacity`) and the parser-source metadata-count check that
  depended on it.

Added (no new fact fields, no hashes):

- `SealedSource { bytes, declared_file_size }`: the immutable parser input,
  held as `std::shared_ptr<const SealedSource>` in a private `ShardSummary`
  member with a read-only public `source()` accessor. Sealed only by a
  successful parse, and only for the header bytes actually consumed
  (`[0, header_end)`), so a caller that passes a whole-file buffer does not
  pay a whole-file copy.
- `parse_shard_impl(..., bool seal_source)`: `parse_and_validate_shard` is
  now a thin sealing wrapper; re-parses pass `false` and copy nothing.
- `reparse_sealed_source`: re-parses a sealed source under strict **default**
  `ParseOptions`; the authority for what the bytes say.
- `bind_source_facts`: compares the caller-visible summary with the
  authoritative parse on alignment, tensor geometry (count/order/type/dims/
  rel_offset/byte_size) and, when native layout is required, header_end,
  data_offset and file_size.
- `validate_obl_text_manifest_core` and `validate_obl_mmproj_core`: the
  previous admission bodies, so strict admission can run them twice - once for
  the caller-visible summaries, once for the authoritative re-parse.
- `revalidate_shard_summary` now ends with: for a sealed summary, the sealed
  bytes must still parse strictly and must agree on `metadata_kv_count`.

Behaviour changes (all intended, all covered by tests):

- A summary parsed with relaxed or non-default `ParseOptions` can no longer
  reach strict admission, and no longer passes structural revalidation.
- Tensor names are still not compared against the source (D65's own green case
  `name256` requires a renamed tensor to be admitted); the authoritative
  re-parse validates names from the bytes instead.
- Geometry binding is enforced when `require_exact_routed_identity` (text) or
  `require_exact_native_layout` (mmproj) is on; the existing identity/layout
  opt-out tests keep their documented shape-only behaviour.

Unchanged: all public signatures, error codes and detail strings asserted by
the preserved suite, every parser cap, the exact-pinned-totals opt-in, and the
`trusted_file_sizes` contract.
