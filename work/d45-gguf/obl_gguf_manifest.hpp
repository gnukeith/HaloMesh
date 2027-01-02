#pragma once
// Track 4 (LH-DEC32): fail-closed GGUF v3 binary header parser and admission
// validator for untouched OBLITERATUS NemoChonk-Flash-422B-A24B GGUF shards.
//
// Zero external dependencies, zero exceptions, overflow-safe bounds checks on
// untrusted header bytes. Never reads or mutates tensor payload data.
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

inline bool ggml_type_layout(uint32_t raw_type, GgmlType& out_type,
                             uint64_t& block_elems, uint64_t& block_bytes) {
    switch (raw_type) {
        case static_cast<uint32_t>(GgmlType::F32):
            out_type = GgmlType::F32;
            block_elems = 1ull;
            block_bytes = 4ull;
            return true;
        case static_cast<uint32_t>(GgmlType::BF16):
            out_type = GgmlType::BF16;
            block_elems = 1ull;
            block_bytes = 2ull;
            return true;
        case static_cast<uint32_t>(GgmlType::MXFP4):
            out_type = GgmlType::MXFP4;
            block_elems = kMxfp4BlockElems;
            block_bytes = kMxfp4BlockBytes;
            return true;
        default:
            return false;
    }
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

// Rejects any mtp_*, .mtp, _mtp, -mtp, leading "mtp", nextn, malformed
// blk.<...> layer tokens, and layer tokens with idx >= 52 (case-insensitive).
// The only accepted blk layer token is exact canonical blk.<digits>. with a
// literal trailing dot; missing suffix, '-', '_', and leading-zero numeric
// aliases all fail closed.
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
                if (prev != '.' && prev != '_' && prev != '-') continue;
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

    uint32_t count_bf16 = 0u;
    uint32_t count_f32 = 0u;
    uint32_t count_mxfp4 = 0u;
    uint32_t count_mxfp4_up = 0u;
    uint32_t count_mxfp4_down = 0u;
    uint64_t bytes_bf16 = 0ull;
    uint64_t bytes_f32 = 0ull;
    uint64_t bytes_mxfp4 = 0ull;

    std::vector<TensorInfo> tensors;
};

struct ParseOptions {
    // 0 means use header alignment (general.alignment, default 32).
    // Pass 256 to enforce strict TP=3 shard alignment on tensor offsets.
    uint32_t require_tensor_alignment = 0u;
    // Check declared OBLITERATUS MXFP4 slab shapes and suffixes.
    bool enforce_mxfp4_slab_contract = true;
    // If false, validate header framing without requiring file_size >= end.
    bool require_spans_within_file_size = true;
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

inline Error validate_mxfp4_slab(const TensorInfo& t, ShardSummary& shard,
                                 std::string& detail) {
    RoutedSlabName slab;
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
        ++shard.count_mxfp4_up;
        return Error::Ok;
    }
    if (t.dims[0] != kRoutedInter || t.dims[1] != kRoutedLatent ||
        t.dims[2] != kRoutedExperts) {
        detail = "MXFP4 W2 slab dims mismatch (expected 7168x1536x512)";
        return Error::BadMxfp4Shape;
    }
    ++shard.count_mxfp4_down;
    return Error::Ok;
}

inline ValidationResult parse_and_validate_shard(
    const uint8_t* header_buf, size_t header_len, uint64_t declared_file_size,
    const ParseOptions& opts = ParseOptions{}) {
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
    return res;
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

inline ContractResult validate_obl_text_manifest(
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
    return out;
}

inline ContractResult validate_obl_mmproj_shard(
    const ShardSummary& s, bool require_exact_pinned_file_bytes = false) {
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
    return out;
}

}  // namespace halomesh::obl::gguf
