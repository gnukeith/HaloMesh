# D65 delta against D60 kit

Files changed from `review/d60-gguf/`:

- `obl_gguf_manifest.hpp`
  - Moved `ParseOptions` before `ShardSummary` and forward-declared
    `parse_and_validate_shard` for a successful-parse provenance seal.
  - Added private `ShardSummary::ParserSourceFacts` (`parser_source_`),
    populated only by `parse_and_validate_shard`; it records declared
    external file size, header_end/data_offset, metadata kv count, and all
    captured metadata flags/values. No public setter, constructor, or
    aggregate initializer can set it.
  - `revalidate_shard_summary` now rechecks parser caps (`metadata_kv_count
    <= kMaxMetadataKvs`, tensor count <= `kMaxTensorsPerShard`, tensor name
    bytes <= `kMaxTensorNameBytes`), metadata flag/count invariants, and
    tensor spans against the immutable parser source capacity in addition to
    the summary capacity.
  - Added `validate_parser_source_facts`; strict text and projector admission
    now fail closed on missing provenance, metadata namespace/value/count
    drift, source header/data/file-size drift when native layout is required,
    and projector source split/nemochonk metadata even if caller-visible
    flags were cleared.
  - Added optional `std::span<const uint64_t> trusted_file_sizes` to both
    strict entry points (six text sizes; zero or one mmproj size), required to
    match parser source and summary.
  - Documented strict admission versus opt-in exact pinned file totals
    (`require_exact_pinned_file_bytes` remains false by default).
- `test_obl_gguf_mxfp4.cpp`
  - Added `test_j78_regressions` covering cleared projector namespace flags,
    inflated relaxed short-file handoff, 257-byte names, 16385/0/low metadata
    counts, caller-built summaries without provenance, architecture spoofing,
    parser cap boundary 256, tensor count cap, trusted external sizes,
    summary file-size tampering, and default-vs-exact extra trailing byte
    behavior for text and mmproj.
  - Extended synthetic text/mmproj builders with optional extra trailing bytes
    for the documented exact-total test; existing fixtures and assertions are
    preserved.
- `repro.sh`: D60 naming/scratch prefix changed to D65; checks unchanged.
- `REPORT.md`: D65 report, scope, red/green evidence, limits.
- `SHA256SUMS`: regenerated over all D65 kit files including `DELTA.md`.
- `DELTA.md`: this delta note.

Unchanged from D60 (byte-identical): `obl_gguf_mxfp4_spec.hpp`,
`obl_gguf_mxfp4_gfx1151.hip`, `obl_gguf_mxfp4_bench.hip`,
`mock_hip/hip/hip_runtime.h`.
