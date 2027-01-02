#pragma once
// Track 4 (LH-DEC32): fail-closed GGUF v3 binary header parser and admission
// validator for untouched OBLITERATUS NemoChonk-Flash-422B-A24B GGUF shards.
//
// Zero external dependencies, zero exceptions, overflow-safe bounds checks on
// untrusted header bytes. Never reads or mutates tensor payload data.
//
// Ownership is split between the wire parser and strict admission:
//   - parse_and_validate_shard owns untrusted wire parsing, hard parser caps,
//     and sealing a SealedSource: the exact header bytes plus the external
//     file size declared at parse time, shared-owned and immutable. No public
//     API can set or forge it on a caller-built summary.
//   - Structural validation (revalidate_shard_summary,
//     validate_obl_text_manifest_shape) revalidates tensors, limits, count
//     invariants, and spans. For a sealed summary it additionally requires
//     the sealed bytes to still parse under strict default options and to
//     agree on the metadata kv count, so a relaxed parse cannot be laundered
//     into a structural pass.
//   - Strict admission (validate_obl_text_manifest, validate_obl_mmproj_shard)
//     requires a sealed source, re-parses it under strict default options,
//     requires the same admission to hold for that authoritative result, and
//     requires the caller-visible summary to agree with it on the physical
//     facts that locate data (alignment, tensor geometry, and - when native
//     layout is required - header_end, data_offset, file_size). Optional
//     independently trusted file sizes must match the sealed size and the
//     summary. Caller-built summaries without a sealed source fail closed.
//     Tensor names are not compared against the source; the authoritative
//     re-parse validates them from the immutable bytes instead.
//   - Exact aggregate file totals are opt-in everywhere
//     (require_exact_pinned_file_bytes defaults false); strict admission
//     validates source-consistent bounds and counts without pinning the
//     published total unless the caller passes true.
// None of these layers reads, hashes, or authenticates tensor payload bytes;
// exact claims are limited to parsed header metadata, not full metadata
// identity or payload contents.
//
// Wire constants verified against llama.cpp gguf-py/gguf/constants.py:
//   GGUF_MAGIC = 0x46554747 ("GGUF" LE), GGUF_VERSION = 3, DEFAULT_ALIGN = 32
//   GGMLQuantizationType: F32 = 0 (1, 4), BF16 = 30 (1, 2), MXFP4 = 39 (32, 17)
//
// Exact OBLITERATUS GGUF admission contract (lab/a12, lab/a41, heads/0..6):
//   Text (6 shards, --no-mtp):
//     1,348 tensors (506 BF16, 770 F32, 72 MXFP4)
//     Payload: 248,561,258,828 B (32,500,875,264 BF16 + 439,603,532 F32
//                                 + 215,620,780,032 MXFP4)
//     Pinned file total: 248,580,531,456 B
//     MXFP4 slabs: 36x ffn_up_exps.weight   [1536, 7168, 512]
//                  36x ffn_down_exps.weight [7168, 1536, 512]
//                  (2,994,733,056 B each)
//   mmproj (1 shard):
//     277 tensors (212 BF16, 65 F32, 0 MXFP4)
//     Payload: 3,430,520,832 B (3,358,064,640 BF16 + 72,456,192 F32)
//     Pinned file total: 3,430,539,264 B
//   Zero splicing: strictly reject ANY mtp_*, .mtp, _mtp, -mtp, blk.52*,
//     blk.<>=52>*, or nextn metadata key or tensor name (case-insensitive),
//     and reject nemochonk.block_count != 52.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace halomesh::obl::gguf {

// ---------------------------------------------------------------------------
// Wire constants and hard hostile-input caps.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kGgufMagic = 0x46554747u;
inline constexpr uint32_t kGgufVersion = 3u;
inline constexpr uint32_t kDefaultAlignment = 32u;
// Optional TP=3 alignment for data-section-relative GGUF tensor offsets.
// Native archived headers use general.alignment=32: data_offset is 32-byte
// aligned and not 256-byte aligned, so absolute file offsets do not satisfy
// 256-byte alignment. Enforce this only on relative offsets as documented in
// ParseOptions, never silently as an absolute file-offset check.
inline constexpr uint32_t kTp3ShardAlignment = 256u;
inline constexpr uint32_t kMaxAlignment = 1u << 20;  // 1 MiB cap
inline constexpr uint32_t kMaxDims = 4u;
inline constexpr uint32_t kMaxArrayDepth = 4u;

inline constexpr uint64_t kMaxMetadataKvs = 16384ull;
inline constexpr uint64_t kMaxTensorsPerShard = 8192ull;
inline constexpr uint64_t kMaxKeyBytes = 512ull;
inline constexpr uint64_t kMaxTensorNameBytes = 256ull;
inline constexpr uint64_t kMaxStringBytes = 16ull * 1024ull * 1024ull;
inline constexpr uint64_t kMaxArrayElems = 2ull * 1024ull * 1024ull;
inline constexpr size_t kMinTensorInfoBytes = 8u + 1u + 4u + 8u + 4u + 8u;

inline constexpr uint32_t kExpectedBlockCount = 52u;
inline constexpr uint32_t kExpectedContextLength = 1048576u;
inline constexpr uint32_t kExpectedTextShards = 6u;
inline constexpr uint32_t kExpectedTextTensors = 1348u;
inline constexpr uint32_t kExpectedTextBf16 = 506u;
inline constexpr uint32_t kExpectedTextF32 = 770u;
inline constexpr uint32_t kExpectedTextMxfp4 = 72u;
inline constexpr uint32_t kExpectedMxfp4UpSlabs = 36u;
inline constexpr uint32_t kExpectedMxfp4DownSlabs = 36u;
inline constexpr uint64_t kExpectedTextBf16Bytes = 32500875264ull;
inline constexpr uint64_t kExpectedTextF32Bytes = 439603532ull;
inline constexpr uint64_t kExpectedTextMxfp4Bytes = 215620780032ull;
inline constexpr uint64_t kExpectedTextPayloadBytes = 248561258828ull;
inline constexpr uint64_t kExpectedTextFileBytes = 248580531456ull;
inline constexpr uint64_t kExpectedMxfp4SlabBytes = 2994733056ull;

inline constexpr uint32_t kExpectedMmprojTensors = 277u;
inline constexpr uint32_t kExpectedMmprojBf16 = 212u;
inline constexpr uint32_t kExpectedMmprojF32 = 65u;
inline constexpr uint64_t kExpectedMmprojBf16Bytes = 3358064640ull;
inline constexpr uint64_t kExpectedMmprojF32Bytes = 72456192ull;
inline constexpr uint64_t kExpectedMmprojPayloadBytes = 3430520832ull;
inline constexpr uint64_t kExpectedMmprojFileBytes = 3430539264ull;

// Published data-section starts (D51 archived-header metadata) and
// architecture placement for strict native admission.
inline constexpr std::array<uint64_t, kExpectedTextShards>
    kExpectedTextDataOffsets = {
        19183840ull, 1248ull, 1216ull, 1248ull, 26496ull, 51584ull,
    };
inline constexpr uint64_t kExpectedMmprojDataOffset = 18432ull;
inline constexpr std::string_view kExpectedTextArchitecture = "nemochonk";
inline constexpr std::string_view kExpectedMmprojArchitecture = "clip";

inline constexpr uint64_t kMxfp4BlockElems = 32ull;
inline constexpr uint64_t kMxfp4BlockBytes = 17ull;
inline constexpr uint64_t kRoutedLatent = 1536ull;
inline constexpr uint64_t kRoutedInter = 7168ull;
inline constexpr uint64_t kRoutedExperts = 512ull;

// Exact 36 trunk MoE layer IDs from the published headers (read-only
// research128/obl/heads/0..5): only these layers carry routed MXFP4 slabs.
inline constexpr std::array<uint32_t, kExpectedMxfp4UpSlabs>
    kExpectedMoeLayerIds = {
        3u,  4u,  5u,  7u,  8u,  9u,  11u, 12u, 13u, 15u, 16u, 17u,
        19u, 20u, 21u, 23u, 24u, 25u, 27u, 28u, 29u, 30u, 32u, 33u,
        34u, 36u, 37u, 38u, 40u, 41u, 42u, 44u, 45u, 46u, 48u, 49u,
    };

static_assert(kExpectedTextBf16 + kExpectedTextF32 + kExpectedTextMxfp4 ==
                  kExpectedTextTensors,
              "text tensor count sum");
static_assert(kExpectedTextBf16Bytes + kExpectedTextF32Bytes +
                      kExpectedTextMxfp4Bytes ==
                  kExpectedTextPayloadBytes,
              "text payload byte sum");
static_assert((kRoutedLatent / kMxfp4BlockElems) * kMxfp4BlockBytes *
                      kRoutedInter * kRoutedExperts ==
                  kExpectedMxfp4SlabBytes,
              "W1 slab byte size");
static_assert((kRoutedInter / kMxfp4BlockElems) * kMxfp4BlockBytes *
                      kRoutedLatent * kRoutedExperts ==
                  kExpectedMxfp4SlabBytes,
              "W2 slab byte size");
static_assert(kExpectedTextMxfp4 * kExpectedMxfp4SlabBytes ==
                  kExpectedTextMxfp4Bytes,
              "72 MXFP4 slabs byte sum");
static_assert(kExpectedMmprojBf16 + kExpectedMmprojF32 == kExpectedMmprojTensors,
              "mmproj tensor count sum");
static_assert(kExpectedMmprojBf16Bytes + kExpectedMmprojF32Bytes ==
                  kExpectedMmprojPayloadBytes,
              "mmproj payload byte sum");

enum class GgufValueType : uint32_t {
    Uint8 = 0u,
    Int8 = 1u,
    Uint16 = 2u,
    Int16 = 3u,
    Uint32 = 4u,
    Int32 = 5u,
    Float32 = 6u,
    Bool = 7u,
    String = 8u,
    Array = 9u,
    Uint64 = 10u,
    Int64 = 11u,
    Float64 = 12u,
};

enum class GgmlType : uint32_t {
    F32 = 0u,
    BF16 = 30u,
    MXFP4 = 39u,
};

enum class Error : uint32_t {
    Ok = 0u,
    NullInput,
    Truncated,
    BadMagic,
    BadVersion,
    CountLimitExceeded,
    InvalidValueType,
    InvalidBool,
    InvalidString,
    InvalidArrayDepth,
    DuplicateKey,
    BadAlignment,
    ForbiddenMtp,
    BadBlockCount,
    BadDims,
    UnsupportedType,
    Overflow,
    MisalignedTensor,
    OutOfBoundsTensor,
    OverlappingTensor,
    DuplicateTensor,
    BadMxfp4Shape,
    BadShardMetadata,
    ContractMismatch,
    RoutedIdentityMismatch,
};

inline const char* error_name(Error e) {
    switch (e) {
        case Error::Ok: return "ok";
        case Error::NullInput: return "null_input";
        case Error::Truncated: return "truncated";
        case Error::BadMagic: return "bad_magic";
        case Error::BadVersion: return "bad_version";
        case Error::CountLimitExceeded: return "count_limit_exceeded";
        case Error::InvalidValueType: return "invalid_value_type";
        case Error::InvalidBool: return "invalid_bool";
        case Error::InvalidString: return "invalid_string";
        case Error::InvalidArrayDepth: return "invalid_array_depth";
        case Error::DuplicateKey: return "duplicate_key";
        case Error::BadAlignment: return "bad_alignment";
        case Error::ForbiddenMtp: return "forbidden_mtp";
        case Error::BadBlockCount: return "bad_block_count";
        case Error::BadDims: return "bad_dims";
        case Error::UnsupportedType: return "unsupported_type";
        case Error::Overflow: return "overflow";
        case Error::MisalignedTensor: return "misaligned_tensor";
        case Error::OutOfBoundsTensor: return "out_of_bounds_tensor";
        case Error::OverlappingTensor: return "overlapping_tensor";
        case Error::DuplicateTensor: return "duplicate_tensor";
        case Error::BadMxfp4Shape: return "bad_mxfp4_shape";
        case Error::BadShardMetadata: return "bad_shard_metadata";
        case Error::ContractMismatch: return "contract_mismatch";
        case Error::RoutedIdentityMismatch:
            return "routed_identity_mismatch";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Overflow-safe integer and little-endian cursor helpers.
// ---------------------------------------------------------------------------
inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool is_power_of_two_u64(uint64_t v) {
    return v != 0ull && (v & (v - 1ull)) == 0ull;
}

// Adds an unbounded size/count into a uint32 accumulator without narrowing
// before the overflow check. Leaves acc unchanged on overflow.
inline bool checked_add_u32_count(uint32_t& acc, uint64_t delta) {
    const uint64_t room =
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - acc;
    if (delta > room) return false;
    acc += static_cast<uint32_t>(delta);
    return true;
}

inline bool is_expected_moe_layer(uint32_t layer) {
    return std::binary_search(kExpectedMoeLayerIds.begin(),
                              kExpectedMoeLayerIds.end(), layer);
}

inline bool checked_align_up_u64(uint64_t v, uint64_t align, uint64_t& out) {
    if (!is_power_of_two_u64(align)) return false;
    const uint64_t mask = align - 1ull;
    if (v > std::numeric_limits<uint64_t>::max() - mask) return false;
    out = (v + mask) & ~mask;
    return true;
}

inline bool ggml_type_layout_for_type(GgmlType type, uint64_t& block_elems,
                                      uint64_t& block_bytes) {
    switch (type) {
        case GgmlType::F32:
            block_elems = 1ull;
            block_bytes = 4ull;
            return true;
        case GgmlType::BF16:
            block_elems = 1ull;
            block_bytes = 2ull;
            return true;
        case GgmlType::MXFP4:
            block_elems = kMxfp4BlockElems;
            block_bytes = kMxfp4BlockBytes;
            return true;
    }
    return false;
}

inline bool ggml_type_layout(uint32_t raw_type, GgmlType& out_type,
                             uint64_t& block_elems, uint64_t& block_bytes) {
    switch (raw_type) {
        case static_cast<uint32_t>(GgmlType::F32):
            out_type = GgmlType::F32;
            break;
        case static_cast<uint32_t>(GgmlType::BF16):
            out_type = GgmlType::BF16;
            break;
        case static_cast<uint32_t>(GgmlType::MXFP4):
            out_type = GgmlType::MXFP4;
            break;
        default:
            return false;
    }
    return ggml_type_layout_for_type(out_type, block_elems, block_bytes);
}

struct Cursor {
    const uint8_t* data = nullptr;
    size_t size = 0u;
    size_t pos = 0u;

    bool has(size_t n) const { return pos <= size && n <= size - pos; }

    bool read_bytes(void* dst, size_t n) {
        if (!has(n)) return false;
        if (n > 0u) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    bool read_u8(uint8_t& out) { return read_bytes(&out, 1u); }

    bool read_u16_le(uint16_t& out) {
        uint8_t b[2];
        if (!read_bytes(b, 2u)) return false;
        out = static_cast<uint16_t>(uint16_t(b[0]) | (uint16_t(b[1]) << 8u));
        return true;
    }

    bool read_u32_le(uint32_t& out) {
        uint8_t b[4];
        if (!read_bytes(b, 4u)) return false;
        out = uint32_t(b[0]) | (uint32_t(b[1]) << 8u) |
              (uint32_t(b[2]) << 16u) | (uint32_t(b[3]) << 24u);
        return true;
    }

    bool read_u64_le(uint64_t& out) {
        uint8_t b[8];
        if (!read_bytes(b, 8u)) return false;
        out = uint64_t(b[0]) | (uint64_t(b[1]) << 8u) |
              (uint64_t(b[2]) << 16u) | (uint64_t(b[3]) << 24u) |
              (uint64_t(b[4]) << 32u) | (uint64_t(b[5]) << 40u) |
              (uint64_t(b[6]) << 48u) | (uint64_t(b[7]) << 56u);
        return true;
    }

    bool skip(uint64_t n) {
        if (n > static_cast<uint64_t>(size - pos)) return false;
        pos += static_cast<size_t>(n);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Identifier hygiene and strict --no-mtp / zero-splicing rejection.
// ---------------------------------------------------------------------------
inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool is_safe_ident(std::string_view s) {
    if (s.empty()) return false;
    for (char ch : s) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (u < 0x20u || u == 0x7Fu) return false;
    }
    return true;
}

inline bool contains_ci(std::string_view hay, std::string_view needle) {
    if (needle.empty() || needle.size() > hay.size()) return false;
    const size_t lim = hay.size() - needle.size();
    for (size_t i = 0u; i <= lim; ++i) {
        bool match = true;
        for (size_t j = 0u; j < needle.size(); ++j) {
            if (ascii_lower(hay[i + j]) != needle[j]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

inline bool starts_with_ci(std::string_view s, std::string_view pfx) {
    if (pfx.size() > s.size()) return false;
    for (size_t i = 0u; i < pfx.size(); ++i)
        if (ascii_lower(s[i]) != pfx[i]) return false;
    return true;
}

inline bool ends_with(std::string_view s, std::string_view sfx) {
    return s.size() >= sfx.size() &&
           s.substr(s.size() - sfx.size()) == sfx;
}

// Explicit identifier token grammar around layer tokens: ASCII alphanumerics
// are token characters; '.', '_', and '-' are the only allowed separators.
inline bool is_ident_token_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= '0' && u <= '9') || (u >= 'A' && u <= 'Z') ||
           (u >= 'a' && u <= 'z');
}

inline bool is_ident_separator(char c) {
    return c == '.' || c == '_' || c == '-';
}

// Exact layer token grammar: blk.<canonical digits>. (literal trailing dot,
// no leading-zero aliases, layer in [0,52); case-insensitive blk prefix).
inline bool parse_exact_blk_layer_token(std::string_view s, size_t i) {
    if (i + 4u > s.size()) return false;
    if (ascii_lower(s[i]) != 'b' || ascii_lower(s[i + 1u]) != 'l' ||
        ascii_lower(s[i + 2u]) != 'k' || s[i + 3u] != '.')
        return false;
    size_t j = i + 4u;
    if (j >= s.size() || s[j] < '0' || s[j] > '9') return false;
    const size_t dstart = j;
    uint64_t idx = 0ull;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s[j] - '0');
        if (idx > (std::numeric_limits<uint64_t>::max() - d) / 10ull)
            return false;
        idx = idx * 10ull + d;
        ++j;
    }
    if (j - dstart > 1u && s[dstart] == '0') return false;
    if (j >= s.size() || s[j] != '.') return false;
    if (idx >= kExpectedBlockCount) return false;
    return true;
}

// Routed MXFP4 tensor names must be exactly blk.<layer>.ffn_{up,down}_exps.weight
// with canonical decimal layer digits and an expected MoE layer.
enum class RoutedSlabKind : uint32_t { None = 0u, Up, Down };

struct RoutedSlabName {
    uint32_t layer = 0u;
    RoutedSlabKind kind = RoutedSlabKind::None;
};

inline bool parse_routed_slab_name(std::string_view s, RoutedSlabName& out) {
    if (s.size() < 4u || s.substr(0u, 4u) != "blk.") return false;
    size_t p = 4u;
    if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
    const size_t dstart = p;
    uint32_t layer = 0u;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        const uint32_t d = static_cast<uint32_t>(s[p] - '0');
        if (layer > (kExpectedBlockCount - 1u - d) / 10u) return false;
        layer = layer * 10u + d;
        ++p;
    }
    if (p - dstart > 1u && s[dstart] == '0') return false;
    if (p >= s.size() || s[p] != '.') return false;
    ++p;
    const std::string_view tail = s.substr(p);
    if (tail == "ffn_up_exps.weight") {
        out.layer = layer;
        out.kind = RoutedSlabKind::Up;
        return true;
    }
    if (tail == "ffn_down_exps.weight") {
        out.layer = layer;
        out.kind = RoutedSlabKind::Down;
        return true;
    }
    return false;
}

inline bool has_routed_slab_suffix(std::string_view s) {
    return ends_with(s, ".ffn_up_exps.weight") ||
           ends_with(s, ".ffn_down_exps.weight");
}

inline constexpr uint32_t kExpectedRoutedSlabsPerShard = 15u;
inline constexpr uint32_t kExpectedRoutedSlabShards = 5u;
using RoutedSlabSeen =
    std::array<bool, kExpectedMxfp4UpSlabs + kExpectedMxfp4DownSlabs>;

static_assert(kExpectedMxfp4UpSlabs + kExpectedMxfp4DownSlabs == 72u,
              "72 native routed slabs");
static_assert((kExpectedMxfp4UpSlabs + kExpectedMxfp4DownSlabs +
               kExpectedRoutedSlabsPerShard - 1u) /
                      kExpectedRoutedSlabsPerShard ==
                  kExpectedRoutedSlabShards,
              "routed slabs span exactly shards 0..4");

inline bool routed_slab_ordinal(uint32_t layer, RoutedSlabKind kind,
                                uint32_t& out_ordinal) {
    if (kind != RoutedSlabKind::Up && kind != RoutedSlabKind::Down)
        return false;
    const auto it = std::lower_bound(kExpectedMoeLayerIds.begin(),
                                     kExpectedMoeLayerIds.end(), layer);
    if (it == kExpectedMoeLayerIds.end() || *it != layer) return false;
    const uint32_t layer_ord =
        static_cast<uint32_t>(it - kExpectedMoeLayerIds.begin());
    out_ordinal = layer_ord * 2u + (kind == RoutedSlabKind::Up ? 0u : 1u);
    return true;
}

// Pins each native routed MXFP4 slab to its published shard and
// data-section-relative offset, measured from read-only
// research128/obl/heads/0..4: shards 0..3 carry 15 slabs each, shard 4
// carries 12, contiguous from offset 0 in canonical up/down layer order.
inline bool expected_routed_slab_pin(uint32_t layer, RoutedSlabKind kind,
                                     uint32_t& out_shard,
                                     uint64_t& out_rel_offset) {
    uint32_t ord = 0u;
    if (!routed_slab_ordinal(layer, kind, ord)) return false;
    out_shard = ord / kExpectedRoutedSlabsPerShard;
    const uint32_t in_shard =
        ord - out_shard * kExpectedRoutedSlabsPerShard;
    out_rel_offset =
        static_cast<uint64_t>(in_shard) * kExpectedMxfp4SlabBytes;
    return true;
}

inline uint32_t expected_routed_slabs_in_shard(uint32_t shard_index) {
    constexpr uint32_t total =
        kExpectedMxfp4UpSlabs + kExpectedMxfp4DownSlabs;
    if (shard_index >= kExpectedRoutedSlabShards) return 0u;
    const uint32_t start = shard_index * kExpectedRoutedSlabsPerShard;
    if (start >= total) return 0u;
    const uint32_t remaining = total - start;
    return remaining < kExpectedRoutedSlabsPerShard
               ? remaining
               : kExpectedRoutedSlabsPerShard;
}

// Rejects any mtp_*, .mtp, _mtp, -mtp, leading "mtp", nextn, malformed
// blk.<...> layer tokens, and layer tokens with idx >= 52 (case-insensitive).
// The only accepted blk layer token is exact canonical blk.<digits>. with a
// literal trailing dot; missing suffix, '-', '_', and leading-zero numeric
// aliases all fail closed. Separators before a layer token are explicitly
// limited to start-of-key, '.', '_', and '-'; alphanumeric attachment
// (tblk.52.foo) is a longer identifier token, and any other punctuation or
// whitespace boundary fails closed.
inline bool is_forbidden_mtp_ident(std::string_view s) {
    if (starts_with_ci(s, "mtp") || contains_ci(s, "mtp_") ||
        contains_ci(s, ".mtp") || contains_ci(s, "_mtp") ||
        contains_ci(s, "-mtp") || contains_ci(s, "nextn"))
        return true;

    for (size_t i = 0u; i + 4u <= s.size(); ++i) {
        if (ascii_lower(s[i]) == 'b' && ascii_lower(s[i + 1u]) == 'l' &&
            ascii_lower(s[i + 2u]) == 'k' && s[i + 3u] == '.') {
            if (i > 0u) {
                const char prev = s[i - 1u];
                // Token character before "blk." means a longer identifier
                // (retains the intended tblk.52.foo exception).
                if (is_ident_token_char(prev)) continue;
                // Any boundary that is not an explicit separator (e.g. '/',
                // ':', ' ') fails closed rather than skipping the token.
                if (!is_ident_separator(prev)) return true;
            }
            if (!parse_exact_blk_layer_token(s, i)) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Parsed shard and manifest records.
// ---------------------------------------------------------------------------
struct TensorInfo {
    std::string name;
    GgmlType type = GgmlType::F32;
    uint32_t n_dims = 0u;
    std::array<uint64_t, kMaxDims> dims{{0ull, 0ull, 0ull, 0ull}};
    uint64_t rel_offset = 0ull;
    uint64_t byte_size = 0ull;
};

struct ParseOptions {
    // 0 means use header alignment (general.alignment, default 32).
    // Pass 256 to enforce TP=3 alignment on data-section-relative tensor
    // offsets (GGUF offsets are relative to data_offset). Native headers have
    // data_offset % 256 != 0, so this is explicitly not an absolute
    // file-offset alignment check.
    uint32_t require_tensor_alignment = 0u;
    // Check declared OBLITERATUS MXFP4 slab shapes and suffixes.
    bool enforce_mxfp4_slab_contract = true;
    // Enforce pinned native shard/relative-offset identity for routed MXFP4
    // slabs when split.no is present. Set false only for shape-only checks.
    bool enforce_routed_slab_identity = true;
    // If false, validate header framing without requiring file_size >= end.
    // Strict admission still rechecks spans against the immutable parser
    // source size recorded from declared_file_size, so this relaxation cannot
    // launder a short-file handoff.
    bool require_spans_within_file_size = true;
};

struct ValidationResult;

// Defined after ValidationResult so the result can own a ShardSummary.
inline ValidationResult parse_and_validate_shard(
    const uint8_t* header_buf, size_t header_len, uint64_t declared_file_size,
    const ParseOptions& opts = ParseOptions{});

// Shared parse implementation. seal_source=false re-parses an already sealed
// source without copying the header bytes again.
inline ValidationResult parse_shard_impl(
    const uint8_t* header_buf, size_t header_len, uint64_t declared_file_size,
    const ParseOptions& opts, bool seal_source);

// Immutable parser input sealed by a successful parse: the exact header bytes
// handed to the parser plus the external file size declared at parse time.
// Shared-owned, so summary copies share one buffer, and no public API can
// build or mutate it for a caller-constructed summary.
struct SealedSource {
    std::vector<uint8_t> bytes;
    uint64_t declared_file_size = 0ull;
};

struct ShardSummary {
    uint32_t alignment = kDefaultAlignment;
    uint64_t header_end = 0ull;
    uint64_t data_offset = 0ull;
    uint64_t file_size = 0ull;
    uint64_t metadata_kv_count = 0ull;
    uint64_t payload_bytes = 0ull;

    bool has_block_count = false;
    uint32_t block_count = 0u;
    bool has_context_length = false;
    uint32_t context_length = 0u;
    bool has_split_no = false;
    uint16_t split_no = 0u;
    bool has_split_count = false;
    uint16_t split_count = 0u;
    bool has_split_tensors_count = false;
    uint32_t split_tensors_count = 0u;
    bool has_general_architecture = false;
    std::string general_architecture;
    bool has_split_metadata = false;
    bool has_nemochonk_metadata = false;

    uint32_t count_bf16 = 0u;
    uint32_t count_f32 = 0u;
    uint32_t count_mxfp4 = 0u;
    uint32_t count_mxfp4_up = 0u;
    uint32_t count_mxfp4_down = 0u;
    uint64_t bytes_bf16 = 0ull;
    uint64_t bytes_f32 = 0ull;
    uint64_t bytes_mxfp4 = 0ull;

    std::vector<TensorInfo> tensors;

private:
    std::shared_ptr<const SealedSource> source_{};

    friend ValidationResult parse_shard_impl(
        const uint8_t* header_buf, size_t header_len,
        uint64_t declared_file_size, const ParseOptions& opts,
        bool seal_source);

public:
    // Read-only view of the sealed parser input; nullptr for a caller-built
    // summary. Strict admission fails closed without it.
    const SealedSource* source() const { return source_.get(); }
};

struct ValidationResult {
    Error error = Error::Ok;
    std::string detail;
    ShardSummary shard;

    bool ok() const { return error == Error::Ok; }
};

inline ValidationResult make_err(Error e, std::string msg) {
    ValidationResult r;
    r.error = e;
    r.detail = std::move(msg);
    return r;
}

// Re-parse a sealed source under strict default options. Never seals a new
// source (no second header copy) and never consults the caller-visible
// summary, so it is the authority for what the immutable bytes say.
inline Error reparse_sealed_source(const SealedSource& src,
                                   ShardSummary& out, std::string& detail) {
    const ValidationResult r = parse_shard_impl(
        src.bytes.data(), src.bytes.size(), src.declared_file_size,
        ParseOptions{}, false);
    if (!r.ok()) {
        detail = r.detail;
        return r.error;
    }
    out = r.shard;
    return Error::Ok;
}

inline Error read_gguf_string(Cursor& c, uint64_t max_len, std::string_view& out,
                              std::string& detail) {
    uint64_t slen = 0ull;
    if (!c.read_u64_le(slen)) {
        detail = "truncated string length";
        return Error::Truncated;
    }
    if (slen > max_len) {
        detail = "string length exceeds cap";
        return Error::CountLimitExceeded;
    }
    if (!c.has(static_cast<size_t>(slen))) {
        detail = "truncated string payload";
        return Error::Truncated;
    }
    out = std::string_view(reinterpret_cast<const char*>(c.data + c.pos),
                           static_cast<size_t>(slen));
    c.pos += static_cast<size_t>(slen);
    return Error::Ok;
}

inline bool scalar_type_size(uint32_t raw_vtype, uint64_t& out_size) {
    switch (raw_vtype) {
        case static_cast<uint32_t>(GgufValueType::Uint8):
        case static_cast<uint32_t>(GgufValueType::Int8):
        case static_cast<uint32_t>(GgufValueType::Bool):
            out_size = 1ull;
            return true;
        case static_cast<uint32_t>(GgufValueType::Uint16):
        case static_cast<uint32_t>(GgufValueType::Int16):
            out_size = 2ull;
            return true;
        case static_cast<uint32_t>(GgufValueType::Uint32):
        case static_cast<uint32_t>(GgufValueType::Int32):
        case static_cast<uint32_t>(GgufValueType::Float32):
            out_size = 4ull;
            return true;
        case static_cast<uint32_t>(GgufValueType::Uint64):
        case static_cast<uint32_t>(GgufValueType::Int64):
        case static_cast<uint32_t>(GgufValueType::Float64):
            out_size = 8ull;
            return true;
        default:
            return false;
    }
}

inline Error skip_gguf_value(Cursor& c, uint32_t raw_vtype, uint32_t depth,
                             std::string& detail) {
    if (raw_vtype > static_cast<uint32_t>(GgufValueType::Float64)) {
        detail = "unknown GGUF value type";
        return Error::InvalidValueType;
    }
    if (raw_vtype == static_cast<uint32_t>(GgufValueType::Bool)) {
        uint8_t b = 0u;
        if (!c.read_u8(b)) {
            detail = "truncated bool value";
            return Error::Truncated;
        }
        if (b > 1u) {
            detail = "invalid bool value > 1";
            return Error::InvalidBool;
        }
        return Error::Ok;
    }
    uint64_t sz = 0ull;
    if (scalar_type_size(raw_vtype, sz)) {
        if (!c.skip(sz)) {
            detail = "truncated scalar value";
            return Error::Truncated;
        }
        return Error::Ok;
    }
    if (raw_vtype == static_cast<uint32_t>(GgufValueType::String)) {
        std::string_view sv;
        return read_gguf_string(c, kMaxStringBytes, sv, detail);
    }
    // Array value.
    if (depth >= kMaxArrayDepth) {
        detail = "array nesting depth exceeded";
        return Error::InvalidArrayDepth;
    }
    uint32_t elem_type = 0u;
    uint64_t n_elems = 0ull;
    if (!c.read_u32_le(elem_type) || !c.read_u64_le(n_elems)) {
        detail = "truncated array header";
        return Error::Truncated;
    }
    if (elem_type > static_cast<uint32_t>(GgufValueType::Float64)) {
        detail = "unknown array element type";
        return Error::InvalidValueType;
    }
    if (n_elems > kMaxArrayElems) {
        detail = "array element count exceeds cap";
        return Error::CountLimitExceeded;
    }
    if (elem_type == static_cast<uint32_t>(GgufValueType::Bool)) {
        if (n_elems > static_cast<uint64_t>(c.size - c.pos)) {
            detail = "truncated bool array";
            return Error::Truncated;
        }
        for (uint64_t i = 0ull; i < n_elems; ++i) {
            uint8_t b = 0u;
            if (!c.read_u8(b)) {
                detail = "truncated bool array element";
                return Error::Truncated;
            }
            if (b > 1u) {
                detail = "invalid bool array element > 1";
                return Error::InvalidBool;
            }
        }
        return Error::Ok;
    }
    uint64_t elem_sz = 0ull;
    if (scalar_type_size(elem_type, elem_sz)) {
        uint64_t total = 0ull;
        if (!checked_mul_u64(n_elems, elem_sz, total)) {
            detail = "scalar array byte size overflow";
            return Error::Overflow;
        }
        if (!c.skip(total)) {
            detail = "truncated scalar array";
            return Error::Truncated;
        }
        return Error::Ok;
    }
    for (uint64_t i = 0ull; i < n_elems; ++i) {
        const Error e = skip_gguf_value(c, elem_type, depth + 1u, detail);
        if (e != Error::Ok) return e;
    }
    return Error::Ok;
}

inline Error read_and_capture_metadata(Cursor& c, std::string_view key,
                                       uint32_t raw_vtype,
                                       ShardSummary& shard,
                                       uint32_t& header_alignment,
                                       bool& has_custom_alignment,
                                       std::string& detail) {
    if (starts_with_ci(key, "split.")) shard.has_split_metadata = true;
    if (starts_with_ci(key, "nemochonk."))
        shard.has_nemochonk_metadata = true;
    if (key == "general.architecture") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::String)) {
            detail = "general.architecture must be STRING";
            return Error::BadShardMetadata;
        }
        std::string_view arch;
        const Error e = read_gguf_string(c, kMaxStringBytes, arch, detail);
        if (e != Error::Ok) return e;
        if (!is_safe_ident(arch)) {
            detail = "general.architecture empty or has control bytes";
            return Error::BadShardMetadata;
        }
        shard.has_general_architecture = true;
        shard.general_architecture.assign(arch.data(), arch.size());
        return Error::Ok;
    }
    if (key == "general.alignment") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::Uint32)) {
            detail = "general.alignment must be UINT32";
            return Error::BadAlignment;
        }
        uint32_t al = 0u;
        if (!c.read_u32_le(al)) {
            detail = "truncated general.alignment";
            return Error::Truncated;
        }
        if (al < kDefaultAlignment || al > kMaxAlignment ||
            !is_power_of_two_u64(al)) {
            detail = "general.alignment invalid (need power-of-two in [32,1MiB])";
            return Error::BadAlignment;
        }
        header_alignment = al;
        has_custom_alignment = true;
        return Error::Ok;
    }
    if (key == "nemochonk.block_count") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::Uint32)) {
            detail = "nemochonk.block_count must be UINT32";
            return Error::BadBlockCount;
        }
        uint32_t bc = 0u;
        if (!c.read_u32_le(bc)) {
            detail = "truncated nemochonk.block_count";
            return Error::Truncated;
        }
        if (bc != kExpectedBlockCount) {
            detail = "nemochonk.block_count != 52 (MTP/extra layer forbidden)";
            return Error::BadBlockCount;
        }
        shard.has_block_count = true;
        shard.block_count = bc;
        return Error::Ok;
    }
    if (key == "nemochonk.context_length") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::Uint32)) {
            detail = "nemochonk.context_length must be UINT32";
            return Error::BadShardMetadata;
        }
        uint32_t ctx = 0u;
        if (!c.read_u32_le(ctx)) {
            detail = "truncated nemochonk.context_length";
            return Error::Truncated;
        }
        shard.has_context_length = true;
        shard.context_length = ctx;
        return Error::Ok;
    }
    if (key == "split.no") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::Uint16)) {
            detail = "split.no must be UINT16";
            return Error::BadShardMetadata;
        }
        uint16_t v = 0u;
        if (!c.read_u16_le(v)) {
            detail = "truncated split.no";
            return Error::Truncated;
        }
        shard.has_split_no = true;
        shard.split_no = v;
        return Error::Ok;
    }
    if (key == "split.count") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::Uint16)) {
            detail = "split.count must be UINT16";
            return Error::BadShardMetadata;
        }
        uint16_t v = 0u;
        if (!c.read_u16_le(v)) {
            detail = "truncated split.count";
            return Error::Truncated;
        }
        shard.has_split_count = true;
        shard.split_count = v;
        return Error::Ok;
    }
    if (key == "split.tensors.count") {
        if (raw_vtype != static_cast<uint32_t>(GgufValueType::Int32)) {
            detail = "split.tensors.count must be INT32";
            return Error::BadShardMetadata;
        }
        uint32_t raw = 0u;
        if (!c.read_u32_le(raw)) {
            detail = "truncated split.tensors.count";
            return Error::Truncated;
        }
        const int32_t signed_v = static_cast<int32_t>(raw);
        if (signed_v <= 0) {
            detail = "split.tensors.count must be positive";
            return Error::BadShardMetadata;
        }
        shard.has_split_tensors_count = true;
        shard.split_tensors_count = static_cast<uint32_t>(signed_v);
        return Error::Ok;
    }
    return skip_gguf_value(c, raw_vtype, 0u, detail);
}

inline Error validate_mxfp4_slab_shape(const TensorInfo& t,
                                       RoutedSlabName& slab,
                                       std::string& detail) {
    if (!parse_routed_slab_name(t.name, slab)) {
        detail = "MXFP4 tensor name must be exact blk.<layer>.ffn_{up,down}_exps.weight";
        return Error::BadMxfp4Shape;
    }
    if (!is_expected_moe_layer(slab.layer)) {
        detail = "MXFP4 routed slab layer is not an expected MoE block";
        return Error::BadMxfp4Shape;
    }
    if (t.n_dims != 3u) {
        detail = "MXFP4 tensor must be 3D slab";
        return Error::BadMxfp4Shape;
    }
    if (slab.kind == RoutedSlabKind::Up) {
        if (t.dims[0] != kRoutedLatent || t.dims[1] != kRoutedInter ||
            t.dims[2] != kRoutedExperts) {
            detail = "MXFP4 W1 slab dims mismatch (expected 1536x7168x512)";
            return Error::BadMxfp4Shape;
        }
        return Error::Ok;
    }
    if (t.dims[0] != kRoutedInter || t.dims[1] != kRoutedLatent ||
        t.dims[2] != kRoutedExperts) {
        detail = "MXFP4 W2 slab dims mismatch (expected 7168x1536x512)";
        return Error::BadMxfp4Shape;
    }
    return Error::Ok;
}

inline Error validate_mxfp4_slab(const TensorInfo& t, ShardSummary& shard,
                                 std::string& detail) {
    RoutedSlabName slab;
    const Error shape_error = validate_mxfp4_slab_shape(t, slab, detail);
    if (shape_error != Error::Ok) return shape_error;
    if (slab.kind == RoutedSlabKind::Up) {
        ++shard.count_mxfp4_up;
    } else {
        ++shard.count_mxfp4_down;
    }
    return Error::Ok;
}

// Exact routed-slab identity for one shard (metadata only, never payload).
// Shape validation alone cannot distinguish equal-size swapped slab offsets.
inline Error validate_routed_slab_identity_for_shard(
    const ShardSummary& shard, uint32_t shard_index,
    RoutedSlabSeen* seen_slabs, std::string& detail) {
    uint32_t routed_count = 0u;
    for (const auto& t : shard.tensors) {
        const bool routed_name = has_routed_slab_suffix(t.name);
        if (t.type != GgmlType::MXFP4 && !routed_name) continue;
        RoutedSlabName slab;
        if (!parse_routed_slab_name(t.name, slab) ||
            !is_expected_moe_layer(slab.layer)) {
            detail = "routed slab identity: unexpected MXFP4/routed tensor " +
                     t.name;
            return Error::RoutedIdentityMismatch;
        }
        if (t.type != GgmlType::MXFP4) {
            detail = "routed slab identity: routed tensor is not MXFP4: " +
                     t.name;
            return Error::RoutedIdentityMismatch;
        }
        uint32_t expected_shard = 0u;
        uint64_t expected_offset = 0ull;
        if (!expected_routed_slab_pin(slab.layer, slab.kind, expected_shard,
                                      expected_offset)) {
            detail = "routed slab identity: no pinned native slab for " +
                     t.name;
            return Error::RoutedIdentityMismatch;
        }
        if (expected_shard != shard_index || t.rel_offset != expected_offset) {
            detail = "routed slab identity mismatch: " + t.name +
                     " expected shard " + std::to_string(expected_shard) +
                     " offset " + std::to_string(expected_offset) +
                     " got shard " + std::to_string(shard_index) +
                     " offset " + std::to_string(t.rel_offset);
            return Error::RoutedIdentityMismatch;
        }
        if (seen_slabs != nullptr) {
            uint32_t ord = 0u;
            (void)routed_slab_ordinal(slab.layer, slab.kind, ord);
            if ((*seen_slabs)[ord]) {
                detail = "routed slab identity: duplicate routed slab " +
                         t.name;
                return Error::RoutedIdentityMismatch;
            }
            (*seen_slabs)[ord] = true;
        }
        ++routed_count;
    }
    const uint32_t expected_count =
        expected_routed_slabs_in_shard(shard_index);
    if (routed_count != expected_count) {
        detail = "routed slab identity: shard " +
                 std::to_string(shard_index) + " has " +
                 std::to_string(routed_count) + " routed slabs, expected " +
                 std::to_string(expected_count);
        return Error::RoutedIdentityMismatch;
    }
    return Error::Ok;
}

// Revalidate a parsed or caller-supplied summary without trusting cached
// derived fields. Enforces parser caps and metadata count invariants. For a
// sealed summary it also requires the sealed bytes to still parse under
// strict default options and to agree on the metadata kv count, so neither an
// inflated summary.file_size nor a relaxed parse can launder a short or
// unpinned source into a structural pass. Shape validation stays independent
// of native layout pins and of caller-built summaries without a source.
inline Error revalidate_shard_summary(const ShardSummary& s,
                                      std::string& detail) {
    if (s.metadata_kv_count > kMaxMetadataKvs) {
        detail = "summary metadata kv count exceeds cap";
        return Error::CountLimitExceeded;
    }
    if (s.tensors.size() > kMaxTensorsPerShard) {
        detail = "summary tensor count exceeds cap";
        return Error::CountLimitExceeded;
    }
    {
        const bool has_split_specific =
            s.has_split_no || s.has_split_count ||
            s.has_split_tensors_count;
        const bool has_nemochonk_specific =
            s.has_block_count || s.has_context_length;
        if (has_split_specific && !s.has_split_metadata) {
            detail = "summary split metadata flags inconsistent";
            return Error::BadShardMetadata;
        }
        if (has_nemochonk_specific && !s.has_nemochonk_metadata) {
            detail = "summary nemochonk metadata flags inconsistent";
            return Error::BadShardMetadata;
        }
        uint64_t required_kvs = 0ull;
        if (s.source() == nullptr && s.has_general_architecture)
            ++required_kvs;
        if (s.has_block_count) ++required_kvs;
        if (s.has_context_length) ++required_kvs;
        if (s.has_split_no) ++required_kvs;
        if (s.has_split_count) ++required_kvs;
        if (s.has_split_tensors_count) ++required_kvs;
        if (s.has_split_metadata && !has_split_specific) ++required_kvs;
        if (s.has_nemochonk_metadata && !has_nemochonk_specific)
            ++required_kvs;
        if (s.metadata_kv_count < required_kvs) {
            detail =
                "summary metadata_kv_count below captured metadata fields";
            return Error::BadShardMetadata;
        }
    }
    if (s.has_general_architecture) {
        if (s.general_architecture.size() > kMaxStringBytes) {
            detail = "summary general.architecture exceeds cap";
            return Error::CountLimitExceeded;
        }
        if (!is_safe_ident(s.general_architecture)) {
            detail = "summary general.architecture invalid";
            return Error::BadShardMetadata;
        }
    }
    if (s.alignment < kDefaultAlignment || s.alignment > kMaxAlignment ||
        !is_power_of_two_u64(s.alignment)) {
        detail = "summary alignment invalid";
        return Error::BadAlignment;
    }
    uint64_t expected_data_offset = 0ull;
    if (!checked_align_up_u64(s.header_end, s.alignment,
                              expected_data_offset)) {
        detail = "summary data_offset alignment overflow";
        return Error::Overflow;
    }
    if (s.data_offset != expected_data_offset) {
        detail = "summary data_offset does not match aligned header_end";
        return Error::BadShardMetadata;
    }
    if (s.data_offset > s.file_size) {
        detail = "summary data_offset exceeds file_size";
        return Error::OutOfBoundsTensor;
    }
    const uint64_t data_capacity = s.file_size - s.data_offset;

    uint32_t re_count_bf16 = 0u;
    uint32_t re_count_f32 = 0u;
    uint32_t re_count_mxfp4 = 0u;
    uint32_t re_count_up = 0u;
    uint32_t re_count_down = 0u;
    uint64_t re_bytes_bf16 = 0ull;
    uint64_t re_bytes_f32 = 0ull;
    uint64_t re_bytes_mxfp4 = 0ull;
    uint64_t re_payload = 0ull;

    std::vector<std::string_view> names;
    names.reserve(s.tensors.size());
    struct Span {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Span> spans;
    spans.reserve(s.tensors.size());

    for (const auto& t : s.tensors) {
        if (!is_safe_ident(t.name)) {
            detail = "summary tensor name empty or has control bytes";
            return Error::InvalidString;
        }
        if (t.name.size() > kMaxTensorNameBytes) {
            detail = "summary tensor name exceeds cap";
            return Error::CountLimitExceeded;
        }
        if (t.n_dims == 0u || t.n_dims > kMaxDims) {
            detail = "summary tensor n_dims out of [1,4]: " + t.name;
            return Error::BadDims;
        }
        for (uint32_t d = 0u; d < kMaxDims; ++d) {
            if (d < t.n_dims) {
                if (t.dims[d] == 0ull) {
                    detail = "summary tensor dimension is zero: " + t.name;
                    return Error::BadDims;
                }
            } else if (t.dims[d] != 0ull) {
                detail = "summary unused tensor dimension is non-zero: " +
                         t.name;
                return Error::BadDims;
            }
        }
        uint64_t block_elems = 0ull;
        uint64_t block_bytes = 0ull;
        if (!ggml_type_layout_for_type(t.type, block_elems, block_bytes)) {
            detail = "summary unsupported tensor type: " + t.name;
            return Error::UnsupportedType;
        }
        if ((t.dims[0] % block_elems) != 0ull) {
            detail = "dim[0] not divisible by ggml block size";
            return Error::BadDims;
        }
        RoutedSlabName routed_slab{};
        if (t.type == GgmlType::MXFP4) {
            const Error shape_error =
                validate_mxfp4_slab_shape(t, routed_slab, detail);
            if (shape_error != Error::Ok) return shape_error;
        }
        uint64_t expected_size = 0ull;
        if (!checked_mul_u64(t.dims[0] / block_elems, block_bytes,
                             expected_size)) {
            detail = "summary tensor row byte overflow: " + t.name;
            return Error::Overflow;
        }
        for (uint32_t d = 1u; d < t.n_dims; ++d) {
            if (!checked_mul_u64(expected_size, t.dims[d], expected_size)) {
                detail = "summary tensor byte size overflow: " + t.name;
                return Error::Overflow;
            }
        }
        if (t.byte_size != expected_size) {
            detail = "tensor byte_size does not match dims: " + t.name;
            return Error::ContractMismatch;
        }
        if ((t.rel_offset % s.alignment) != 0ull) {
            detail = "misaligned tensor offset: " + t.name;
            return Error::MisalignedTensor;
        }
        uint64_t end_rel = 0ull;
        if (!checked_add_u64(t.rel_offset, t.byte_size, end_rel)) {
            detail = "summary tensor span overflow: " + t.name;
            return Error::Overflow;
        }
        uint64_t abs_end = 0ull;
        if (!checked_add_u64(s.data_offset, end_rel, abs_end)) {
            detail = "summary tensor absolute end overflow: " + t.name;
            return Error::Overflow;
        }
        if (end_rel > data_capacity) {
            detail = "tensor span exceeds file size: " + t.name;
            return Error::OutOfBoundsTensor;
        }

        if (t.type == GgmlType::MXFP4) {
            ++re_count_mxfp4;
            if (!checked_add_u64(re_bytes_mxfp4, t.byte_size,
                                 re_bytes_mxfp4)) {
                detail = "summary MXFP4 byte sum overflow";
                return Error::Overflow;
            }
            if (routed_slab.kind == RoutedSlabKind::Up) {
                ++re_count_up;
            } else {
                ++re_count_down;
            }
        } else if (t.type == GgmlType::BF16) {
            ++re_count_bf16;
            if (!checked_add_u64(re_bytes_bf16, t.byte_size,
                                 re_bytes_bf16)) {
                detail = "summary BF16 byte sum overflow";
                return Error::Overflow;
            }
        } else {
            ++re_count_f32;
            if (!checked_add_u64(re_bytes_f32, t.byte_size, re_bytes_f32)) {
                detail = "summary F32 byte sum overflow";
                return Error::Overflow;
            }
        }
        if (!checked_add_u64(re_payload, t.byte_size, re_payload)) {
            detail = "summary payload byte sum overflow";
            return Error::Overflow;
        }
        names.push_back(t.name);
        spans.push_back(Span{t.rel_offset, end_rel});
    }

    if (names.size() > 1u) {
        std::sort(names.begin(), names.end());
        for (size_t i = 1u; i < names.size(); ++i) {
            if (names[i] == names[i - 1u]) {
                detail = "duplicate tensor name: " + std::string(names[i]);
                return Error::DuplicateTensor;
            }
        }
    }
    if (spans.size() > 1u) {
        std::sort(spans.begin(), spans.end(),
                  [](const Span& a, const Span& b) {
                      return (a.start != b.start) ? (a.start < b.start)
                                                  : (a.end < b.end);
                  });
        for (size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i - 1u].end > spans[i].start) {
                detail = "overlapping tensor spans detected";
                return Error::OverlappingTensor;
            }
        }
    }
    if (re_count_bf16 != s.count_bf16 || re_count_f32 != s.count_f32 ||
        re_count_mxfp4 != s.count_mxfp4 || re_count_up != s.count_mxfp4_up ||
        re_count_down != s.count_mxfp4_down) {
        detail = "summary tensor counts do not match tensors";
        return Error::ContractMismatch;
    }
    if (re_bytes_bf16 != s.bytes_bf16 || re_bytes_f32 != s.bytes_f32 ||
        re_bytes_mxfp4 != s.bytes_mxfp4 || re_payload != s.payload_bytes) {
        detail = "summary tensor bytes do not match tensors";
        return Error::ContractMismatch;
    }
    if (const SealedSource* src = s.source(); src != nullptr) {
        ShardSummary authoritative;
        const Error source_error =
            reparse_sealed_source(*src, authoritative, detail);
        if (source_error != Error::Ok) return source_error;
        if (s.metadata_kv_count != authoritative.metadata_kv_count) {
            detail = "summary metadata_kv_count differs from parser source";
            return Error::BadShardMetadata;
        }
    }
    return Error::Ok;
}

// Bind a caller-visible summary to the authoritative parse of its sealed
// bytes. Only the physical facts that locate data are compared: alignment and
// tensor geometry, plus header_end/data_offset/file_size when native layout is
// required. Tensor names and metadata values are not compared here; the
// authoritative admission revalidates them from the immutable bytes, so a
// caller can be rejected by its source but can never talk its source into
// admission.
inline Error bind_source_facts(const ShardSummary& summary,
                               const ShardSummary& authoritative,
                               bool require_native_layout,
                               bool require_geometry, std::string& detail) {
    if (summary.alignment != authoritative.alignment) {
        detail = "summary alignment differs from parser source";
        return Error::ContractMismatch;
    }
    if (require_native_layout) {
        if (summary.header_end != authoritative.header_end ||
            summary.data_offset != authoritative.data_offset) {
            detail = "summary header/data offset differs from parser source";
            return Error::ContractMismatch;
        }
        if (summary.file_size != authoritative.file_size) {
            detail = "summary file_size differs from parser source size";
            return Error::ContractMismatch;
        }
    }
    if (require_geometry) {
        if (summary.tensors.size() != authoritative.tensors.size()) {
            detail = "summary tensor count differs from parser source";
            return Error::ContractMismatch;
        }
        for (size_t i = 0u; i < summary.tensors.size(); ++i) {
            const TensorInfo& a = summary.tensors[i];
            const TensorInfo& b = authoritative.tensors[i];
            if (a.type != b.type || a.n_dims != b.n_dims ||
                a.dims != b.dims || a.rel_offset != b.rel_offset ||
                a.byte_size != b.byte_size) {
                detail =
                    "summary tensor geometry differs from parser source: " +
                    a.name;
                return Error::ContractMismatch;
            }
        }
    }
    return Error::Ok;
}

inline ValidationResult parse_shard_impl(
    const uint8_t* header_buf, size_t header_len, uint64_t declared_file_size,
    const ParseOptions& opts, bool seal_source) {
    if (header_buf == nullptr) {
        return make_err(Error::NullInput, "header buffer is null");
    }
    if (opts.require_tensor_alignment != 0u &&
        (opts.require_tensor_alignment < kDefaultAlignment ||
         opts.require_tensor_alignment > kMaxAlignment ||
         !is_power_of_two_u64(opts.require_tensor_alignment))) {
        return make_err(Error::BadAlignment, "invalid required tensor alignment");
    }
    Cursor c{header_buf, header_len, 0u};

    uint32_t magic = 0u;
    uint32_t version = 0u;
    uint64_t tensor_count = 0ull;
    uint64_t kv_count = 0ull;
    if (!c.read_u32_le(magic) || !c.read_u32_le(version) ||
        !c.read_u64_le(tensor_count) || !c.read_u64_le(kv_count)) {
        return make_err(Error::Truncated, "truncated GGUF v3 preamble");
    }
    if (magic != kGgufMagic) {
        return make_err(Error::BadMagic, "magic mismatch (expected GGUF LE)");
    }
    if (version != kGgufVersion) {
        return make_err(Error::BadVersion, "version mismatch (expected 3)");
    }
    if (kv_count > kMaxMetadataKvs) {
        return make_err(Error::CountLimitExceeded, "metadata kv count exceeds cap");
    }
    if (tensor_count > kMaxTensorsPerShard) {
        return make_err(Error::CountLimitExceeded, "tensor count exceeds cap");
    }

    ValidationResult res;
    res.shard.file_size = declared_file_size;
    res.shard.metadata_kv_count = kv_count;

    uint32_t header_alignment = kDefaultAlignment;
    bool has_custom_alignment = false;
    std::vector<std::string_view> seen_keys;
    if (kv_count > 0ull) {
        const size_t max_possible = (c.size - c.pos) / 13u;
        seen_keys.reserve(std::min<size_t>(static_cast<size_t>(kv_count),
                                           max_possible));
    }

    for (uint64_t i = 0ull; i < kv_count; ++i) {
        std::string_view key;
        std::string detail;
        Error e = read_gguf_string(c, kMaxKeyBytes, key, detail);
        if (e != Error::Ok) return make_err(e, std::move(detail));
        if (!is_safe_ident(key)) {
            return make_err(Error::InvalidString,
                            "metadata key empty or has control bytes");
        }
        if (is_forbidden_mtp_ident(key)) {
            return make_err(Error::ForbiddenMtp,
                            "forbidden MTP/nextn/blk.52 metadata key: " +
                                std::string(key));
        }
        uint32_t raw_vtype = 0u;
        if (!c.read_u32_le(raw_vtype)) {
            return make_err(Error::Truncated, "truncated metadata value type");
        }
        seen_keys.push_back(key);
        e = read_and_capture_metadata(c, key, raw_vtype, res.shard,
                                      header_alignment, has_custom_alignment,
                                      detail);
        if (e != Error::Ok) return make_err(e, std::move(detail));
    }

    if (seen_keys.size() > 1u) {
        std::sort(seen_keys.begin(), seen_keys.end());
        for (size_t i = 1u; i < seen_keys.size(); ++i) {
            if (seen_keys[i] == seen_keys[i - 1u]) {
                return make_err(Error::DuplicateKey,
                                "duplicate metadata key: " +
                                    std::string(seen_keys[i]));
            }
        }
    }

    if (has_custom_alignment &&
        static_cast<uint64_t>(header_alignment) > declared_file_size) {
        return make_err(Error::BadAlignment,
                        "general.alignment exceeds declared file size");
    }
    res.shard.alignment = header_alignment;

    const size_t max_possible_tensors = (c.size - c.pos) / kMinTensorInfoBytes;
    res.shard.tensors.reserve(
        std::min<size_t>(static_cast<size_t>(tensor_count), max_possible_tensors));

    for (uint64_t i = 0ull; i < tensor_count; ++i) {
        std::string_view name;
        std::string detail;
        Error e = read_gguf_string(c, kMaxTensorNameBytes, name, detail);
        if (e != Error::Ok) return make_err(e, std::move(detail));
        if (!is_safe_ident(name)) {
            return make_err(Error::InvalidString,
                            "tensor name empty or has control bytes");
        }
        if (is_forbidden_mtp_ident(name)) {
            return make_err(Error::ForbiddenMtp,
                            "forbidden MTP/nextn/blk.52 tensor name: " +
                                std::string(name));
        }
        TensorInfo t;
        t.name.assign(name.data(), name.size());
        if (!c.read_u32_le(t.n_dims)) {
            return make_err(Error::Truncated, "truncated tensor n_dims");
        }
        if (t.n_dims == 0u || t.n_dims > kMaxDims) {
            return make_err(Error::BadDims, "tensor n_dims out of [1,4]");
        }
        for (uint32_t d = 0u; d < t.n_dims; ++d) {
            if (!c.read_u64_le(t.dims[d])) {
                return make_err(Error::Truncated, "truncated tensor dim");
            }
            if (t.dims[d] == 0ull) {
                return make_err(Error::BadDims, "tensor dimension is zero");
            }
        }
        uint32_t raw_type = 0u;
        if (!c.read_u32_le(raw_type) || !c.read_u64_le(t.rel_offset)) {
            return make_err(Error::Truncated, "truncated tensor type or offset");
        }
        uint64_t block_elems = 0ull;
        uint64_t block_bytes = 0ull;
        if (!ggml_type_layout(raw_type, t.type, block_elems, block_bytes)) {
            return make_err(Error::UnsupportedType,
                            "unsupported ggml_type for OBLITERATUS GGUF");
        }
        if ((t.dims[0] % block_elems) != 0ull) {
            return make_err(Error::BadDims,
                            "dim[0] not divisible by ggml block size");
        }
        const uint64_t blocks0 = t.dims[0] / block_elems;
        uint64_t total_bytes = 0ull;
        if (!checked_mul_u64(blocks0, block_bytes, total_bytes)) {
            return make_err(Error::Overflow, "tensor row byte overflow");
        }
        for (uint32_t d = 1u; d < t.n_dims; ++d) {
            if (!checked_mul_u64(total_bytes, t.dims[d], total_bytes)) {
                return make_err(Error::Overflow, "tensor byte size overflow");
            }
        }
        t.byte_size = total_bytes;

        if (t.type == GgmlType::BF16) {
            ++res.shard.count_bf16;
            if (!checked_add_u64(res.shard.bytes_bf16, t.byte_size,
                                 res.shard.bytes_bf16)) {
                return make_err(Error::Overflow, "BF16 byte sum overflow");
            }
        } else if (t.type == GgmlType::F32) {
            ++res.shard.count_f32;
            if (!checked_add_u64(res.shard.bytes_f32, t.byte_size,
                                 res.shard.bytes_f32)) {
                return make_err(Error::Overflow, "F32 byte sum overflow");
            }
        } else {
            ++res.shard.count_mxfp4;
            if (opts.enforce_mxfp4_slab_contract) {
                e = validate_mxfp4_slab(t, res.shard, detail);
                if (e != Error::Ok) return make_err(e, std::move(detail));
            }
            if (!checked_add_u64(res.shard.bytes_mxfp4, t.byte_size,
                                 res.shard.bytes_mxfp4)) {
                return make_err(Error::Overflow, "MXFP4 byte sum overflow");
            }
        }
        if (!checked_add_u64(res.shard.payload_bytes, t.byte_size,
                             res.shard.payload_bytes)) {
            return make_err(Error::Overflow, "shard payload sum overflow");
        }
        res.shard.tensors.push_back(std::move(t));
    }

    res.shard.header_end = static_cast<uint64_t>(c.pos);
    if (!checked_align_up_u64(res.shard.header_end,
                              static_cast<uint64_t>(header_alignment),
                              res.shard.data_offset)) {
        return make_err(Error::Overflow, "data_offset alignment overflow");
    }
    if (opts.require_spans_within_file_size &&
        res.shard.data_offset > declared_file_size) {
        return make_err(Error::OutOfBoundsTensor,
                        "data_offset exceeds declared file size");
    }

    const uint64_t req_align =
        opts.require_tensor_alignment != 0u
            ? static_cast<uint64_t>(opts.require_tensor_alignment)
            : static_cast<uint64_t>(header_alignment);

    // Check duplicates by name.
    if (res.shard.tensors.size() > 1u) {
        std::vector<std::string_view> names;
        names.reserve(res.shard.tensors.size());
        for (const auto& t : res.shard.tensors) names.push_back(t.name);
        std::sort(names.begin(), names.end());
        for (size_t i = 1u; i < names.size(); ++i) {
            if (names[i] == names[i - 1u]) {
                return make_err(Error::DuplicateTensor,
                                "duplicate tensor name: " +
                                    std::string(names[i]));
            }
        }
    }

    // Check alignment, overflow, bounds, and pairwise non-overlap of spans.
    struct Span {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Span> spans;
    spans.reserve(res.shard.tensors.size());
    const uint64_t data_capacity =
        opts.require_spans_within_file_size
            ? (declared_file_size - res.shard.data_offset)
            : std::numeric_limits<uint64_t>::max();
    for (const auto& t : res.shard.tensors) {
        if ((t.rel_offset % static_cast<uint64_t>(header_alignment)) != 0ull ||
            (t.rel_offset % req_align) != 0ull) {
            return make_err(Error::MisalignedTensor,
                            "misaligned tensor offset: " + t.name);
        }
        uint64_t end_rel = 0ull;
        if (!checked_add_u64(t.rel_offset, t.byte_size, end_rel)) {
            return make_err(Error::Overflow,
                            "tensor span overflow: " + t.name);
        }
        uint64_t abs_end = 0ull;
        if (!checked_add_u64(res.shard.data_offset, end_rel, abs_end)) {
            return make_err(Error::Overflow,
                            "tensor absolute end overflow: " + t.name);
        }
        if (end_rel > data_capacity) {
            return make_err(Error::OutOfBoundsTensor,
                            "tensor span exceeds file size: " + t.name);
        }
        spans.push_back(Span{t.rel_offset, end_rel});
    }
    if (spans.size() > 1u) {
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return (a.start != b.start) ? (a.start < b.start) : (a.end < b.end);
        });
        for (size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i - 1u].end > spans[i].start) {
                return make_err(Error::OverlappingTensor,
                                "overlapping tensor spans detected");
            }
        }
    }
    if (opts.enforce_mxfp4_slab_contract && opts.enforce_routed_slab_identity &&
        res.shard.has_split_no) {
        if (res.shard.split_no >= kExpectedTextShards) {
            return make_err(Error::BadShardMetadata,
                            "split.no out of range for routed slab identity");
        }
        std::string identity_detail;
        const Error identity_error = validate_routed_slab_identity_for_shard(
            res.shard, static_cast<uint32_t>(res.shard.split_no), nullptr,
            identity_detail);
        if (identity_error != Error::Ok)
            return make_err(identity_error, std::move(identity_detail));
    }
    // Seal the immutable parser input only on a fully successful parse, and
    // only the header bytes actually consumed: a caller that hands over a
    // whole-file buffer must not pay a whole-file copy. There is no public
    // setter: strict admission re-parses these bytes instead of trusting the
    // mutable summary.
    if (seal_source) {
        auto sealed = std::make_shared<SealedSource>();
        sealed->bytes.assign(header_buf,
                             header_buf + static_cast<size_t>(
                                              res.shard.header_end));
        sealed->declared_file_size = declared_file_size;
        res.shard.source_ = std::move(sealed);
    }
    return res;
}

inline ValidationResult parse_and_validate_shard(
    const uint8_t* header_buf, size_t header_len, uint64_t declared_file_size,
    const ParseOptions& opts) {
    return parse_shard_impl(header_buf, header_len, declared_file_size, opts,
                            true);
}

// ---------------------------------------------------------------------------
// OBLITERATUS GGUF manifest-level admission checks (text 6 shards / mmproj).
// ---------------------------------------------------------------------------
struct ContractResult {
    Error error = Error::Ok;
    std::string detail;
    uint32_t total_tensors = 0u;
    uint32_t total_bf16 = 0u;
    uint32_t total_f32 = 0u;
    uint32_t total_mxfp4 = 0u;
    uint32_t total_mxfp4_up = 0u;
    uint32_t total_mxfp4_down = 0u;
    uint64_t total_payload_bytes = 0ull;
    uint64_t total_bf16_bytes = 0ull;
    uint64_t total_f32_bytes = 0ull;
    uint64_t total_mxfp4_bytes = 0ull;
    uint64_t total_file_bytes = 0ull;

    bool ok() const { return error == Error::Ok; }
};

inline ContractResult make_contract_err(Error e, std::string msg) {
    ContractResult r;
    r.error = e;
    r.detail = std::move(msg);
    return r;
}

// Shape/structural text-manifest contract: names, types, dims, counts, byte
// sums, and up/down inventory. Revalidates parser caps/count invariants and,
// for parser-produced summaries, spans against immutable source capacity.
// Does not require source provenance, pin routed identity/native layout, or
// pin exact aggregate file bytes unless require_exact_pinned_file_bytes=true.
inline ContractResult validate_obl_text_manifest_shape(
    const std::vector<ShardSummary>& shards,
    bool require_exact_pinned_file_bytes = false,
    bool require_shard0_metadata = true) {
    if (shards.size() != kExpectedTextShards) {
        return make_contract_err(Error::ContractMismatch,
                                 "text manifest must have exactly 6 shards");
    }
    ContractResult out;
    std::vector<std::string_view> all_names;
    std::array<bool, kExpectedBlockCount> seen_up{};
    std::array<bool, kExpectedBlockCount> seen_down{};

    for (size_t si = 0u; si < shards.size(); ++si) {
        const auto& s = shards[si];
        if (s.has_split_no) {
            if (static_cast<size_t>(s.split_no) != si)
                return make_contract_err(
                    Error::BadShardMetadata,
                    "split.no must match ordered shard index 0..5");
        } else if (require_shard0_metadata) {
            return make_contract_err(Error::BadShardMetadata,
                                     "missing split.no");
        }
        if (s.has_split_count) {
            if (s.split_count != kExpectedTextShards)
                return make_contract_err(Error::BadShardMetadata,
                                         "split.count != 6");
        } else if (require_shard0_metadata) {
            return make_contract_err(Error::BadShardMetadata,
                                     "missing split.count");
        }
        if (s.has_split_tensors_count) {
            if (s.split_tensors_count != kExpectedTextTensors)
                return make_contract_err(Error::BadShardMetadata,
                                         "split.tensors.count != 1348");
        } else if (require_shard0_metadata) {
            return make_contract_err(Error::BadShardMetadata,
                                     "missing split.tensors.count");
        }
        if (s.has_block_count) {
            if (s.block_count != kExpectedBlockCount) {
                return make_contract_err(Error::BadBlockCount,
                                         "nemochonk.block_count != 52");
            }
        }
        if (s.has_context_length) {
            if (s.context_length != kExpectedContextLength) {
                return make_contract_err(Error::BadShardMetadata,
                                         "nemochonk.context_length != 1048576");
            }
        }
        if (!checked_add_u32_count(out.total_tensors, s.tensors.size()) ||
            !checked_add_u32_count(out.total_bf16, s.count_bf16) ||
            !checked_add_u32_count(out.total_f32, s.count_f32) ||
            !checked_add_u32_count(out.total_mxfp4, s.count_mxfp4) ||
            !checked_add_u32_count(out.total_mxfp4_up, s.count_mxfp4_up) ||
            !checked_add_u32_count(out.total_mxfp4_down, s.count_mxfp4_down)) {
            return make_contract_err(Error::Overflow,
                                     "manifest tensor count overflow");
        }
        if (!checked_add_u64(out.total_payload_bytes, s.payload_bytes,
                             out.total_payload_bytes) ||
            !checked_add_u64(out.total_bf16_bytes, s.bytes_bf16,
                             out.total_bf16_bytes) ||
            !checked_add_u64(out.total_f32_bytes, s.bytes_f32,
                             out.total_f32_bytes) ||
            !checked_add_u64(out.total_mxfp4_bytes, s.bytes_mxfp4,
                             out.total_mxfp4_bytes) ||
            !checked_add_u64(out.total_file_bytes, s.file_size,
                             out.total_file_bytes)) {
            return make_contract_err(Error::Overflow, "manifest byte sum overflow");
        }
        for (const auto& t : s.tensors) {
            if (is_forbidden_mtp_ident(t.name)) {
                return make_contract_err(Error::ForbiddenMtp,
                                         "forbidden MTP tensor in manifest: " +
                                             t.name);
            }
            const bool routed_name = has_routed_slab_suffix(t.name);
            if (t.type == GgmlType::MXFP4 || routed_name) {
                RoutedSlabName slab;
                if (!parse_routed_slab_name(t.name, slab)) {
                    return make_contract_err(
                        Error::BadMxfp4Shape,
                        "MXFP4/routed tensor name must be exact routed slab: " +
                            t.name);
                }
                if (t.type != GgmlType::MXFP4) {
                    return make_contract_err(
                        Error::BadMxfp4Shape,
                        "routed slab tensor must be MXFP4: " + t.name);
                }
                if (!is_expected_moe_layer(slab.layer)) {
                    return make_contract_err(
                        Error::BadMxfp4Shape,
                        "routed slab layer is not an expected MoE block: " +
                            t.name);
                }
                if (slab.kind == RoutedSlabKind::Up) {
                    if (seen_up[slab.layer]) {
                        return make_contract_err(
                            Error::DuplicateTensor,
                            "duplicate routed up slab layer: " + t.name);
                    }
                    seen_up[slab.layer] = true;
                } else {
                    if (seen_down[slab.layer]) {
                        return make_contract_err(
                            Error::DuplicateTensor,
                            "duplicate routed down slab layer: " + t.name);
                    }
                    seen_down[slab.layer] = true;
                }
            }
            all_names.push_back(t.name);
        }
    }

    for (uint32_t layer : kExpectedMoeLayerIds) {
        if (!seen_up[layer] || !seen_down[layer]) {
            return make_contract_err(
                Error::ContractMismatch,
                "routed MXFP4 inventory lacks paired up/down slab for an "
                "expected MoE layer");
        }
    }
    if (require_shard0_metadata &&
        (!shards[0].has_block_count || !shards[0].has_context_length)) {
        return make_contract_err(
            Error::BadShardMetadata,
            "missing shard 0 nemochonk.block_count or context_length metadata");
    }

    std::sort(all_names.begin(), all_names.end());
    for (size_t i = 1u; i < all_names.size(); ++i) {
        if (all_names[i] == all_names[i - 1u]) {
            return make_contract_err(Error::DuplicateTensor,
                                     "cross-shard duplicate tensor: " +
                                         std::string(all_names[i]));
        }
    }

    if (out.total_tensors != kExpectedTextTensors ||
        out.total_bf16 != kExpectedTextBf16 ||
        out.total_f32 != kExpectedTextF32 ||
        out.total_mxfp4 != kExpectedTextMxfp4 ||
        out.total_mxfp4_up != kExpectedMxfp4UpSlabs ||
        out.total_mxfp4_down != kExpectedMxfp4DownSlabs) {
        return make_contract_err(Error::ContractMismatch,
                                 "text tensor counts do not match 1348 (506 BF16, 770 F32, 72 MXFP4)");
    }
    if (out.total_bf16_bytes != kExpectedTextBf16Bytes ||
        out.total_f32_bytes != kExpectedTextF32Bytes ||
        out.total_mxfp4_bytes != kExpectedTextMxfp4Bytes ||
        out.total_payload_bytes != kExpectedTextPayloadBytes) {
        return make_contract_err(Error::ContractMismatch,
                                 "text payload bytes do not match pinned totals");
    }
    if (require_exact_pinned_file_bytes &&
        out.total_file_bytes != kExpectedTextFileBytes) {
        return make_contract_err(Error::ContractMismatch,
                                 "text file bytes != 248,580,531,456");
    }
    for (size_t si = 0u; si < shards.size(); ++si) {
        std::string detail;
        const Error e = revalidate_shard_summary(shards[si], detail);
        if (e != Error::Ok) {
            return make_contract_err(
                e, "shard " + std::to_string(si) + " summary: " + detail);
        }
    }
    return out;
}

// Exact native routed-slab identity across the six ordered text shards:
// metadata only (name/kind/shard/relative offset). Never reads payload bytes.
inline Error validate_obl_routed_identity(
    const std::vector<ShardSummary>& shards, std::string& detail) {
    if (shards.size() != kExpectedTextShards) {
        detail = "routed slab identity requires exactly 6 text shards";
        return Error::ContractMismatch;
    }
    RoutedSlabSeen seen{};
    for (size_t si = 0u; si < shards.size(); ++si) {
        const Error e = validate_routed_slab_identity_for_shard(
            shards[si], static_cast<uint32_t>(si), &seen, detail);
        if (e != Error::Ok) return e;
    }
    for (size_t i = 0u; i < seen.size(); ++i) {
        if (!seen[i]) {
            detail =
                "routed slab identity: missing pinned native routed slab";
            return Error::RoutedIdentityMismatch;
        }
    }
    return Error::Ok;
}

// Explicit strict native-layout identity: pins published data-section starts
// and architecture metadata placement (shard 0=nemochonk, shards 1..5 absent).
// Generic structural checks stay in validate_obl_text_manifest_shape.
inline Error validate_obl_text_native_layout(
    const std::vector<ShardSummary>& shards, std::string& detail) {
    if (shards.size() != kExpectedTextShards) {
        detail = "native layout requires exactly 6 text shards";
        return Error::ContractMismatch;
    }
    for (size_t si = 0u; si < shards.size(); ++si) {
        if (shards[si].data_offset != kExpectedTextDataOffsets[si]) {
            detail = "native layout: shard " + std::to_string(si) +
                     " data_offset " +
                     std::to_string(shards[si].data_offset) + " expected " +
                     std::to_string(kExpectedTextDataOffsets[si]);
            return Error::ContractMismatch;
        }
    }
    if (!shards[0].has_general_architecture ||
        std::string_view(shards[0].general_architecture) !=
            kExpectedTextArchitecture) {
        detail =
            "native layout: shard 0 general.architecture must be nemochonk";
        return Error::BadShardMetadata;
    }
    for (size_t si = 1u; si < shards.size(); ++si) {
        if (shards[si].has_general_architecture) {
            detail = "native layout: shard " + std::to_string(si) +
                     " must not declare general.architecture";
            return Error::BadShardMetadata;
        }
    }
    return Error::Ok;
}

inline Error validate_obl_mmproj_native_layout(const ShardSummary& s,
                                               std::string& detail) {
    if (s.data_offset != kExpectedMmprojDataOffset) {
        detail = "native layout: mmproj data_offset " +
                 std::to_string(s.data_offset) + " expected " +
                 std::to_string(kExpectedMmprojDataOffset);
        return Error::ContractMismatch;
    }
    if (!s.has_general_architecture ||
        std::string_view(s.general_architecture) !=
            kExpectedMmprojArchitecture) {
        detail = "native layout: mmproj general.architecture must be clip";
        return Error::BadShardMetadata;
    }
    return Error::Ok;
}

// Core text admission over one set of summaries: structural revalidation
// (including parser caps and metadata count invariants), exact routed-slab
// identity, and strict native layout (data-section starts + architecture
// placement). Strict admission runs it twice, once for the caller-visible
// summaries and once for the authoritative re-parse of the sealed bytes.
inline ContractResult validate_obl_text_manifest_core(
    const std::vector<ShardSummary>& shards,
    bool require_exact_pinned_file_bytes, bool require_shard0_metadata,
    bool require_exact_routed_identity, bool require_exact_native_layout) {
    ContractResult out = validate_obl_text_manifest_shape(
        shards, require_exact_pinned_file_bytes, require_shard0_metadata);
    if (!out.ok()) return out;
    if (require_exact_routed_identity) {
        std::string detail;
        const Error identity_error =
            validate_obl_routed_identity(shards, detail);
        if (identity_error != Error::Ok) {
            out.error = identity_error;
            out.detail = std::move(detail);
            return out;
        }
    }
    if (require_exact_native_layout) {
        std::string detail;
        const Error layout_error =
            validate_obl_text_native_layout(shards, detail);
        if (layout_error != Error::Ok) {
            out.error = layout_error;
            out.detail = std::move(detail);
            return out;
        }
    }
    return out;
}

// Strict text admission. The caller-visible summaries must pass the core
// admission, and so must the authoritative re-parse of every shard's sealed
// header bytes: a relaxed or caller-repaired summary can be rejected by its
// source but can never talk its source into admission. Caller-built summaries
// without a sealed source fail closed. Optional trusted_file_sizes must be six
// independently trusted sizes matching both the sealed size and the summary.
//
// Exact aggregate file totals are opt-in: require_exact_pinned_file_bytes is
// false by default, so strict admission validates bounds/counts/source
// agreement but does not pin the 248,580,531,456 B sum. Pass true to require
// the published exact total. Use validate_obl_text_manifest_shape for
// structural checks on caller-supplied summaries (no source-identity claim),
// or disable a pin only for a deliberately non-native fixture.
inline ContractResult validate_obl_text_manifest(
    const std::vector<ShardSummary>& shards,
    bool require_exact_pinned_file_bytes = false,
    bool require_shard0_metadata = true,
    bool require_exact_routed_identity = true,
    bool require_exact_native_layout = true,
    std::span<const uint64_t> trusted_file_sizes = {}) {
    if (!trusted_file_sizes.empty() &&
        trusted_file_sizes.size() != kExpectedTextShards) {
        return make_contract_err(
            Error::ContractMismatch,
            "trusted text file sizes must have exactly 6 entries");
    }
    ContractResult out = validate_obl_text_manifest_core(
        shards, require_exact_pinned_file_bytes, require_shard0_metadata,
        require_exact_routed_identity, require_exact_native_layout);
    if (!out.ok()) return out;

    std::vector<ShardSummary> authoritative;
    authoritative.reserve(shards.size());
    for (size_t si = 0u; si < shards.size(); ++si) {
        const std::string prefix =
            "shard " + std::to_string(si) + " parser source: ";
        const SealedSource* src = shards[si].source();
        if (src == nullptr) {
            return make_contract_err(
                Error::BadShardMetadata,
                prefix + "strict admission requires parser provenance");
        }
        if (!trusted_file_sizes.empty() &&
            (trusted_file_sizes[si] != src->declared_file_size ||
             trusted_file_sizes[si] != shards[si].file_size)) {
            return make_contract_err(
                Error::ContractMismatch,
                prefix + "trusted file size does not match parser source size");
        }
        ShardSummary parsed;
        std::string detail;
        const Error reparse_error =
            reparse_sealed_source(*src, parsed, detail);
        if (reparse_error != Error::Ok) {
            return make_contract_err(reparse_error, prefix + detail);
        }
        const Error bind_error = bind_source_facts(
            shards[si], parsed, require_exact_native_layout,
            require_exact_routed_identity, detail);
        if (bind_error != Error::Ok) {
            return make_contract_err(bind_error, prefix + detail);
        }
        authoritative.push_back(std::move(parsed));
    }
    const ContractResult source_result = validate_obl_text_manifest_core(
        authoritative, require_exact_pinned_file_bytes,
        require_shard0_metadata, require_exact_routed_identity,
        require_exact_native_layout);
    if (!source_result.ok()) {
        return make_contract_err(source_result.error,
                                 "parser source: " + source_result.detail);
    }
    return out;
}

// Core projector admission over one summary: no split.*/nemochonk text-model
// metadata, structural revalidation, exact projector counts and payload
// bytes, and native layout when required. Strict admission runs it for the
// caller-visible summary and for the authoritative re-parse of the sealed
// bytes.
inline ContractResult validate_obl_mmproj_core(
    const ShardSummary& s, bool require_exact_pinned_file_bytes,
    bool require_exact_native_layout) {
    // Archived header 6 is a standalone single-file projector with no split.*
    // or nemochonk text-model metadata; any present contradict the contract.
    if (s.has_split_no || s.has_split_count || s.has_split_tensors_count ||
        s.has_split_metadata) {
        return make_contract_err(Error::BadShardMetadata,
                                 "mmproj shard must not declare split metadata");
    }
    if (s.has_block_count || s.has_context_length ||
        s.has_nemochonk_metadata) {
        return make_contract_err(
            Error::BadShardMetadata,
            "mmproj shard must not declare nemochonk text-model metadata");
    }
    std::string revalidation_detail;
    const Error revalidation_error =
        revalidate_shard_summary(s, revalidation_detail);
    if (revalidation_error != Error::Ok) {
        return make_contract_err(
            revalidation_error, "mmproj summary: " + revalidation_detail);
    }
    ContractResult out;
    if (!checked_add_u32_count(out.total_tensors, s.tensors.size())) {
        return make_contract_err(Error::Overflow,
                                 "mmproj tensor count overflow");
    }
    out.total_bf16 = s.count_bf16;
    out.total_f32 = s.count_f32;
    out.total_mxfp4 = s.count_mxfp4;
    out.total_payload_bytes = s.payload_bytes;
    out.total_bf16_bytes = s.bytes_bf16;
    out.total_f32_bytes = s.bytes_f32;
    out.total_mxfp4_bytes = s.bytes_mxfp4;
    out.total_file_bytes = s.file_size;

    for (const auto& t : s.tensors) {
        if (is_forbidden_mtp_ident(t.name)) {
            return make_contract_err(Error::ForbiddenMtp,
                                     "forbidden MTP tensor in mmproj: " +
                                         t.name);
        }
        if (has_routed_slab_suffix(t.name) || t.type == GgmlType::MXFP4) {
            return make_contract_err(
                Error::ContractMismatch,
                "routed text or MXFP4 tensor cannot enter mmproj: " + t.name);
        }
    }
    if (out.total_tensors != kExpectedMmprojTensors ||
        out.total_bf16 != kExpectedMmprojBf16 ||
        out.total_f32 != kExpectedMmprojF32 || out.total_mxfp4 != 0u) {
        return make_contract_err(
            Error::ContractMismatch,
            "mmproj tensor counts do not match 277 (212 BF16, 65 F32, 0 MXFP4)");
    }
    if (s.bytes_bf16 != kExpectedMmprojBf16Bytes ||
        s.bytes_f32 != kExpectedMmprojF32Bytes ||
        s.payload_bytes != kExpectedMmprojPayloadBytes) {
        return make_contract_err(Error::ContractMismatch,
                                 "mmproj payload bytes != 3,430,520,832");
    }
    if (require_exact_pinned_file_bytes &&
        s.file_size != kExpectedMmprojFileBytes) {
        return make_contract_err(Error::ContractMismatch,
                                 "mmproj file bytes != 3,430,539,264");
    }
    if (require_exact_native_layout) {
        std::string detail;
        const Error layout_error =
            validate_obl_mmproj_native_layout(s, detail);
        if (layout_error != Error::Ok) {
            return make_contract_err(layout_error, std::move(detail));
        }
    }
    return out;
}

// Strict projector admission. The caller-visible summary must pass the core
// admission, and so must the authoritative re-parse of its sealed header
// bytes, so cleared namespace flags, spoofed architecture values, relaxed
// parses and caller-repaired offsets cannot enter admission. Caller-built
// summaries without a sealed source fail closed. Exact pinned file bytes
// remain opt-in via require_exact_pinned_file_bytes (default false). Optional
// trusted_file_sizes must contain exactly one independently trusted size
// matching both the sealed size and the summary.
inline ContractResult validate_obl_mmproj_shard(
    const ShardSummary& s, bool require_exact_pinned_file_bytes = false,
    bool require_exact_native_layout = true,
    std::span<const uint64_t> trusted_file_sizes = {}) {
    if (trusted_file_sizes.size() > 1u) {
        return make_contract_err(
            Error::ContractMismatch,
            "trusted mmproj file sizes must be empty or one entry");
    }
    ContractResult out = validate_obl_mmproj_core(
        s, require_exact_pinned_file_bytes, require_exact_native_layout);
    if (!out.ok()) return out;

    const std::string prefix = "mmproj parser source: ";
    const SealedSource* src = s.source();
    if (src == nullptr) {
        return make_contract_err(
            Error::BadShardMetadata,
            prefix + "strict admission requires parser provenance");
    }
    if (!trusted_file_sizes.empty() &&
        (trusted_file_sizes[0] != src->declared_file_size ||
         trusted_file_sizes[0] != s.file_size)) {
        return make_contract_err(
            Error::ContractMismatch,
            prefix + "trusted file size does not match parser source size");
    }
    ShardSummary parsed;
    std::string detail;
    const Error reparse_error = reparse_sealed_source(*src, parsed, detail);
    if (reparse_error != Error::Ok) {
        return make_contract_err(reparse_error, prefix + detail);
    }
    const Error bind_error = bind_source_facts(
        s, parsed, require_exact_native_layout, require_exact_native_layout,
        detail);
    if (bind_error != Error::Ok) {
        return make_contract_err(bind_error, prefix + detail);
    }
    const ContractResult source_result = validate_obl_mmproj_core(
        parsed, require_exact_pinned_file_bytes, require_exact_native_layout);
    if (!source_result.ok()) {
        return make_contract_err(source_result.error,
                                 prefix + source_result.detail);
    }
    return out;
}

}  // namespace halomesh::obl::gguf
