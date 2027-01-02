// Track 4 (LH-DEC32) host verification suite (CPU only, no HIP/GPU).
// Covers fail-closed GGUF v3 manifest parsing/validation AND native untouched
// split-half (j, j+16) GGUF MXFP4 WMMA parity, FTZ, 0x99, NaN guard, and
// negative controls (incl. Safetensors (2j, 2j+1) mismatch).

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "obl_gguf_manifest.hpp"
#include "obl_gguf_mxfp4_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace gg = halomesh::obl::gguf;
namespace mx = oblgguf;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "TEST_FAIL: %s\n", what);
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 binary builder for synthetic manifest tests.
// ---------------------------------------------------------------------------
struct GgufBuf {
    std::vector<uint8_t> b;

    void u8(uint8_t v) { b.push_back(v); }
    void u16(uint16_t v) {
        b.push_back(static_cast<uint8_t>(v & 0xFFu));
        b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    }
    void u32(uint32_t v) {
        for (uint32_t s = 0u; s < 32u; s += 8u)
            b.push_back(static_cast<uint8_t>((v >> s) & 0xFFu));
    }
    void u64(uint64_t v) {
        for (uint32_t s = 0u; s < 64u; s += 8u)
            b.push_back(static_cast<uint8_t>((v >> s) & 0xFFu));
    }
    void str(std::string_view s) {
        u64(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void preamble(uint32_t magic, uint32_t ver, uint64_t nt, uint64_t nkv) {
        u32(magic);
        u32(ver);
        u64(nt);
        u64(nkv);
    }
    void kv_u32(std::string_view k, uint32_t v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::Uint32));
        u32(v);
    }
    void kv_u16(std::string_view k, uint16_t v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::Uint16));
        u16(v);
    }
    void kv_i32(std::string_view k, int32_t v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::Int32));
        u32(static_cast<uint32_t>(v));
    }
    void kv_bool(std::string_view k, uint8_t v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::Bool));
        u8(v);
    }
    void kv_str(std::string_view k, std::string_view v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::String));
        str(v);
    }
    void tensor(std::string_view name, const std::vector<uint64_t>& dims,
                uint32_t dtype, uint64_t off) {
        str(name);
        u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) u64(d);
        u32(dtype);
        u64(off);
    }
    void pad_align(uint64_t align) {
        while ((b.size() % align) != 0u) b.push_back(0u);
    }
};

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

// Independent copy of the 36 trunk MoE layer IDs in the published headers.
constexpr uint32_t kExpectedMoeLayersForTest[36] = {
    3u,  4u,  5u,  7u,  8u,  9u,  11u, 12u, 13u, 15u, 16u, 17u,
    19u, 20u, 21u, 23u, 24u, 25u, 27u, 28u, 29u, 30u, 32u, 33u,
    34u, 36u, 37u, 38u, 40u, 41u, 42u, 44u, 45u, 46u, 48u, 49u,
};

// Build a synthetic ShardSummary set matching the exact OBLITERATUS GGUF text
// contract (1348 tensors, 506 BF16, 770 F32, 72 MXFP4, 248,561,258,828 B).
// Shard 5 carries BF16/F32 tensors sized to hit exact dtype totals.
bool build_synthetic_text_manifest(std::vector<gg::ShardSummary>& out_shards,
                                   bool match_pinned_file_bytes) {
    out_shards.clear();
    uint64_t total_file_without_hdr_pad = 0ull;
    // Construct 6 shards: shards 0..3 hold 15 MXFP4 slabs each (60),
    // shard 4 holds 12 MXFP4 slabs, shard 5 holds 506 BF16 + 770 F32.
    static const uint32_t slab_counts[6] = {15u, 15u, 15u, 15u, 12u, 0u};
    uint32_t slab_ord = 0u;

    for (uint32_t si = 0u; si < 6u; ++si) {
        GgufBuf g;
        const uint32_t n_mxfp4 = slab_counts[si];
        const uint32_t n_bf16 = (si == 5u) ? gg::kExpectedTextBf16 : 0u;
        const uint32_t n_f32 = (si == 5u) ? gg::kExpectedTextF32 : 0u;
        const uint64_t nt = n_mxfp4 + n_bf16 + n_f32;
        const uint64_t nkv = (si == 0u) ? 5ull : 3ull;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, nt, nkv);
        g.kv_u16("split.no", static_cast<uint16_t>(si));
        g.kv_u16("split.count", 6u);
        g.kv_i32("split.tensors.count",
                 static_cast<int32_t>(gg::kExpectedTextTensors));
        if (si == 0u) {
            g.kv_u32("nemochonk.block_count", gg::kExpectedBlockCount);
            g.kv_u32("nemochonk.context_length", gg::kExpectedContextLength);
        }

        uint64_t off = 0ull;
        for (uint32_t m = 0u; m < n_mxfp4; ++m) {
            const uint32_t layer =
                kExpectedMoeLayersForTest[slab_ord / 2u];
            const bool is_up = (slab_ord % 2u) == 0u;
            ++slab_ord;
            if (is_up) {
                g.tensor("blk." + std::to_string(layer) +
                             ".ffn_up_exps.weight",
                         {1536ull, 7168ull, 512ull},
                         static_cast<uint32_t>(gg::GgmlType::MXFP4), off);
            } else {
                g.tensor("blk." + std::to_string(layer) +
                             ".ffn_down_exps.weight",
                         {7168ull, 1536ull, 512ull},
                         static_cast<uint32_t>(gg::GgmlType::MXFP4), off);
            }
            off += gg::kExpectedMxfp4SlabBytes;
        }
        if (si == 5u) {
            // Distribute exact BF16 byte sum (32,500,875,264 = 16,250,437,632 elems)
            // across 506 tensors (each multiple of 16 elems -> 32-byte aligned).
            const uint64_t bf16_total_elems = gg::kExpectedTextBf16Bytes / 2ull;
            const uint64_t bf16_base =
                (bf16_total_elems / n_bf16) & ~15ull;
            uint64_t bf16_rem = bf16_total_elems - bf16_base * n_bf16;
            for (uint32_t i = 0u; i < n_bf16; ++i) {
                const uint64_t elems =
                    (i + 1u == n_bf16) ? (bf16_base + bf16_rem) : bf16_base;
                g.tensor("t.bf16." + std::to_string(i), {elems},
                         static_cast<uint32_t>(gg::GgmlType::BF16), off);
                off += elems * 2ull;
            }
            // Distribute exact F32 byte sum (439,603,532 = 109,900,883 elems)
            // across 770 tensors, aligning each offset to 32 bytes.
            const uint64_t f32_total_elems = gg::kExpectedTextF32Bytes / 4ull;
            const uint64_t f32_base = (f32_total_elems / n_f32) & ~7ull;
            const uint64_t f32_rem = f32_total_elems - f32_base * n_f32;
            for (uint32_t i = 0u; i < n_f32; ++i) {
                const uint64_t elems =
                    (i + 1u == n_f32) ? (f32_base + f32_rem) : f32_base;
                g.tensor("t.f32." + std::to_string(i), {elems},
                         static_cast<uint32_t>(gg::GgmlType::F32), off);
                off = align_up(off + elems * 4ull, 32ull);
            }
        }
        g.pad_align(32ull);
        uint64_t file_sz = g.b.size() + off;
        total_file_without_hdr_pad += file_sz;
        if (match_pinned_file_bytes && si == 5u) {
            if (total_file_without_hdr_pad > gg::kExpectedTextFileBytes)
                return false;
            file_sz += gg::kExpectedTextFileBytes - total_file_without_hdr_pad;
        }
        const auto res = gg::parse_and_validate_shard(g.b.data(), g.b.size(),
                                                      file_sz);
        if (!res.ok()) {
            std::fprintf(stderr, "synth shard %u err: %s (%s)\n", si,
                         gg::error_name(res.error), res.detail.c_str());
            return false;
        }
        out_shards.push_back(res.shard);
    }
    return slab_ord == 72u;
}

bool build_synthetic_routed_shard(uint32_t shard_index, bool swap_12_13,
                                  GgufBuf& g) {
    if (shard_index > 4u) return false;
    const uint32_t start = shard_index * 15u;
    const uint32_t total =
        gg::kExpectedMxfp4UpSlabs + gg::kExpectedMxfp4DownSlabs;
    uint32_t count = 0u;
    while (start + count < total && count < 15u) ++count;
    g = GgufBuf{};
    g.preamble(gg::kGgufMagic, gg::kGgufVersion, count, 3ull);
    g.kv_u16("split.no", static_cast<uint16_t>(shard_index));
    g.kv_u16("split.count", static_cast<uint16_t>(gg::kExpectedTextShards));
    g.kv_i32("split.tensors.count",
             static_cast<int32_t>(gg::kExpectedTextTensors));
    for (uint32_t k = 0u; k < count; ++k) {
        const uint32_t ord = start + k;
        const uint32_t layer = kExpectedMoeLayersForTest[ord / 2u];
        const bool up = (ord % 2u) == 0u;
        uint64_t off = static_cast<uint64_t>(k) * gg::kExpectedMxfp4SlabBytes;
        if (swap_12_13 && shard_index == 1u) {
            if (k == 0u)
                off = gg::kExpectedMxfp4SlabBytes;
            else if (k == 1u)
                off = 0ull;
        }
        const std::string name =
            "blk." + std::to_string(layer) +
            (up ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight");
        if (up) {
            g.tensor(name, {1536ull, 7168ull, 512ull},
                     static_cast<uint32_t>(gg::GgmlType::MXFP4), off);
        } else {
            g.tensor(name, {7168ull, 1536ull, 512ull},
                     static_cast<uint32_t>(gg::GgmlType::MXFP4), off);
        }
    }
    return true;
}

bool build_synthetic_mmproj(gg::ShardSummary& out,
                            bool match_pinned_file_bytes,
                            bool add_split_metadata = false,
                            bool add_text_model_metadata = false) {
    GgufBuf g;
    uint64_t nkv = 1ull + (add_split_metadata ? 3ull : 0ull) +
                   (add_text_model_metadata ? 2ull : 0ull);
    g.preamble(gg::kGgufMagic, gg::kGgufVersion, gg::kExpectedMmprojTensors,
               nkv);
    g.kv_str("general.architecture", "clip");
    if (add_split_metadata) {
        g.kv_u16("split.no", 5u);
        g.kv_u16("split.count", 6u);
        g.kv_i32("split.tensors.count",
                 static_cast<int32_t>(gg::kExpectedTextTensors));
    }
    if (add_text_model_metadata) {
        g.kv_u32("nemochonk.block_count", gg::kExpectedBlockCount);
        g.kv_u32("nemochonk.context_length", gg::kExpectedContextLength);
    }
    uint64_t off = 0ull;
    const uint64_t bf16_elems = gg::kExpectedMmprojBf16Bytes / 2ull;
    const uint64_t bf16_base = (bf16_elems / gg::kExpectedMmprojBf16) & ~15ull;
    const uint64_t bf16_rem = bf16_elems - bf16_base * gg::kExpectedMmprojBf16;
    for (uint32_t i = 0u; i < gg::kExpectedMmprojBf16; ++i) {
        const uint64_t e = (i + 1u == gg::kExpectedMmprojBf16)
                               ? (bf16_base + bf16_rem)
                               : bf16_base;
        g.tensor("v.bf16." + std::to_string(i), {e},
                 static_cast<uint32_t>(gg::GgmlType::BF16), off);
        off += e * 2ull;
    }
    const uint64_t f32_elems = gg::kExpectedMmprojF32Bytes / 4ull;
    const uint64_t f32_base = (f32_elems / gg::kExpectedMmprojF32) & ~7ull;
    const uint64_t f32_rem = f32_elems - f32_base * gg::kExpectedMmprojF32;
    for (uint32_t i = 0u; i < gg::kExpectedMmprojF32; ++i) {
        const uint64_t e = (i + 1u == gg::kExpectedMmprojF32)
                               ? (f32_base + f32_rem)
                               : f32_base;
        g.tensor("v.f32." + std::to_string(i), {e},
                 static_cast<uint32_t>(gg::GgmlType::F32), off);
        off = align_up(off + e * 4ull, 32ull);
    }
    g.pad_align(32ull);
    uint64_t file_sz = g.b.size() + off;
    if (match_pinned_file_bytes) {
        if (file_sz > gg::kExpectedMmprojFileBytes) return false;
        file_sz = gg::kExpectedMmprojFileBytes;
    }
    const auto res = gg::parse_and_validate_shard(g.b.data(), g.b.size(),
                                                  file_sz);
    if (!res.ok()) {
        std::fprintf(stderr, "synth mmproj err: %s (%s)\n",
                     gg::error_name(res.error), res.detail.c_str());
        return false;
    }
    out = res.shard;
    return true;
}

void test_gguf_manifest_valid_and_all_types() {
    // Exercise all 13 GGUF value types including bool array, string array,
    // nested array (depth 2).
    GgufBuf g;
    g.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 14ull);
    g.str("k.u8"); g.u32(0u); g.u8(7u);
    g.str("k.i8"); g.u32(1u); g.u8(0xFEu);
    g.str("k.u16"); g.u32(2u); g.u16(513u);
    g.str("k.i16"); g.u32(3u); g.u16(0xFF80u);
    g.str("k.u32"); g.u32(4u); g.u32(42u);
    g.str("k.i32"); g.u32(5u); g.u32(0xFFFFFFFFu);
    g.str("k.f32"); g.u32(6u); g.u32(0x3F800000u);
    g.kv_bool("k.bool", 1u);
    g.kv_str("k.str", "nemochonk");
    g.str("k.u64"); g.u32(10u); g.u64(1234567890123ull);
    g.str("k.i64"); g.u32(11u); g.u64(0xFFFFFFFFFFFFFFFFull);
    g.str("k.f64"); g.u32(12u); g.u64(0x3FF0000000000000ull);
    // Array of bools.
    g.str("k.arr_b"); g.u32(9u); g.u32(7u); g.u64(2ull); g.u8(0u); g.u8(1u);
    // Nested array (depth 1 -> 2) of string arrays.
    g.str("k.arr_nested"); g.u32(9u); g.u32(9u); g.u64(1ull);
    g.u32(8u); g.u64(2ull); g.str("blk.51.ok"); g.str("token_embd");
    g.tensor("blk.51.attn_q.weight", {32ull, 2ull},
             static_cast<uint32_t>(gg::GgmlType::F32), 0ull);
    g.pad_align(32ull);
    const auto all_res = gg::parse_and_validate_shard(
        g.b.data(), g.b.size(), g.b.size() + 256ull);
    check(all_res.ok(), "GGUF all 13 value types valid");

    // Full synthetic text manifest (1348 tensors).
    std::vector<gg::ShardSummary> shards;
    check(build_synthetic_text_manifest(shards, true),
          "build synthetic text manifest");
    const auto mc = gg::validate_obl_text_manifest(shards, true, true);
    check(mc.ok(), "full synthetic text manifest passes strict contract");
    check(mc.total_tensors == 1348u && mc.total_bf16 == 506u &&
              mc.total_f32 == 770u && mc.total_mxfp4 == 72u &&
              mc.total_mxfp4_up == 36u && mc.total_mxfp4_down == 36u &&
              mc.total_payload_bytes == 248561258828ull &&
              mc.total_file_bytes == 248580531456ull,
          "full synthetic text manifest exact counts and bytes");

    // Synthetic mmproj (277 tensors).
    gg::ShardSummary mm;
    check(build_synthetic_mmproj(mm, true), "build synthetic mmproj");
    const auto mmc = gg::validate_obl_mmproj_shard(mm, true);
    check(mmc.ok(), "full synthetic mmproj passes strict contract");

    // Legitimate identifiers must not trip MTP filter.
    check(!gg::is_forbidden_mtp_ident("blk.5.attn_q.weight"),
          "blk.5 allowed");
    check(!gg::is_forbidden_mtp_ident("blk.51.ffn_down_exps.weight"),
          "blk.51 allowed");
    check(!gg::is_forbidden_mtp_ident("token_embd.weight"),
          "token_embd allowed");
    check(gg::is_forbidden_mtp_ident("blk.520.not_52"),
          "blk.520 rejected because block index >= 52");
    check(!gg::is_forbidden_mtp_ident("tblk.52.foo"),
          "tblk.52 not falsely matched as blk.52");
    check(!gg::is_forbidden_mtp_ident("general.architecture"),
          "general.architecture allowed");
}

void test_gguf_manifest_rejections() {
    auto expect_err = [](const GgufBuf& g, uint64_t fsz, gg::Error want,
                         const char* what,
                         gg::ParseOptions opts = gg::ParseOptions{},
                         const char* want_detail = nullptr) {
        const auto r = gg::parse_and_validate_shard(g.b.data(), g.b.size(), fsz,
                                                    opts);
        if (r.error != want) {
            std::fprintf(stderr, "EXPECT %s got %s (%s) for %s\n",
                         gg::error_name(want), gg::error_name(r.error),
                         r.detail.c_str(), what);
            ++g_failures;
        } else if (want_detail != nullptr &&
                   r.detail.find(want_detail) == std::string::npos) {
            std::fprintf(stderr, "DETAIL_MISS want='%s' got='%s' for %s\n",
                         want_detail, r.detail.c_str(), what);
            ++g_failures;
        }
    };

    // Null & truncated.
    check(gg::parse_and_validate_shard(nullptr, 0u, 0u).error ==
              gg::Error::NullInput,
          "null header rejected");
    GgufBuf trunc;
    trunc.b.resize(23u, 0u);
    expect_err(trunc, 23u, gg::Error::Truncated, "23B truncated preamble");

    // Bad magic / versions / caps.
    {
        GgufBuf g; g.preamble(0x46554748u, 3u, 0u, 0u);
        expect_err(g, 64u, gg::Error::BadMagic, "bad magic");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 2u, 0u, 0u);
        expect_err(g, 64u, gg::Error::BadVersion, "version 2 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 4u, 0u, 0u);
        expect_err(g, 64u, gg::Error::BadVersion, "version 4 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, gg::kMaxTensorsPerShard + 1u, 0u);
        expect_err(g, 64u, gg::Error::CountLimitExceeded, "tensor count cap");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, gg::kMaxMetadataKvs + 1u);
        expect_err(g, 64u, gg::Error::CountLimitExceeded, "kv count cap");
    }

    // Hostile value types, bools, strings, arrays, depth, duplicate keys.
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.str("k"); g.u32(13u);
        expect_err(g, 64u, gg::Error::InvalidValueType, "vtype 13 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.kv_bool("k", 2u);
        expect_err(g, 64u, gg::Error::InvalidBool, "bool=2 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.str("k"); g.u32(9u); g.u32(7u); g.u64(2ull); g.u8(0u); g.u8(2u);
        expect_err(g, 64u, gg::Error::InvalidBool, "bool array elem=2 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.u64(std::numeric_limits<uint64_t>::max());
        expect_err(g, 64u, gg::Error::CountLimitExceeded, "str len UINT64_MAX");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        const char nul_key[3] = {'a', 0, 'b'};
        g.str(std::string_view(nul_key, 3u)); g.u32(4u); g.u32(1u);
        expect_err(g, 64u, gg::Error::InvalidString, "NUL in metadata key");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.str("k"); g.u32(9u); g.u32(4u); g.u64(gg::kMaxArrayElems + 1u);
        expect_err(g, 64u, gg::Error::CountLimitExceeded, "array cap no-OOM");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.str("k"); g.u32(9u); g.u32(4u); g.u64(1000u);
        expect_err(g, 64u, gg::Error::Truncated, "truncated scalar array");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.str("k");
        g.u32(9u);
        for (uint32_t d = 0u; d < gg::kMaxArrayDepth + 1u; ++d) {
            g.u32(9u); g.u64(1ull);
        }
        g.u32(4u); g.u64(0ull);
        expect_err(g, 256u, gg::Error::InvalidArrayDepth, "array depth cap");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 2u);
        g.kv_u32("dup", 1u); g.kv_u32("dup", 2u);
        expect_err(g, 64u, gg::Error::DuplicateKey, "duplicate metadata key");
    }

    // Alignment and block count rejections.
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.kv_u32("general.alignment", 16u);
        expect_err(g, 64u, gg::Error::BadAlignment, "alignment < 32");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.kv_u32("general.alignment", 48u);
        expect_err(g, 64u, gg::Error::BadAlignment, "non-power-of-two align");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.kv_u32("general.alignment", 256u);
        expect_err(g, 128u, gg::Error::BadAlignment, "alignment > file_size");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        g.kv_u32("nemochonk.block_count", 53u);
        expect_err(g, 64u, gg::Error::BadBlockCount, "block_count=53 rejected");
    }

    // MTP / zero-splicing injections (tensor names AND metadata keys).
    const char* bad_names[] = {
        "mtp_layers.0.gate.weight", "mtp_norm.weight", "MTP_linear.weight",
        "blk.52.attn_q.weight",     "BLK.52.ffn_up_exps.weight",
        "blk.53.attn_q.weight",     "blk.52.nextn.eh_proj.weight",
        "foo_mtp_bar",              "nemochonk.nextn_predict_layers",
    };
    for (const char* name : bad_names) {
        GgufBuf gk; gk.preamble(gg::kGgufMagic, 3u, 0u, 1u);
        gk.kv_u32(name, 1u);
        expect_err(gk, 256u, gg::Error::ForbiddenMtp, name);

        GgufBuf gt; gt.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        gt.tensor(name, {32ull}, 0u, 0ull);
        expect_err(gt, 512u, gg::Error::ForbiddenMtp, name);
    }

    // Unsupported ggml types, dims, overflow, misalignment, overlap, MXFP4 shape.
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {32ull}, 1u /* F16 */, 0ull);
        expect_err(g, 512u, gg::Error::UnsupportedType, "F16 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {32ull}, 2u /* Q4_0 */, 0ull);
        expect_err(g, 512u, gg::Error::UnsupportedType, "Q4_0 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {32ull}, 40u /* NVFP4 */, 0ull);
        expect_err(g, 512u, gg::Error::UnsupportedType, "NVFP4 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {}, 0u, 0ull);
        expect_err(g, 512u, gg::Error::BadDims, "n_dims=0 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {1, 1, 1, 1, 1}, 0u, 0ull);
        expect_err(g, 512u, gg::Error::BadDims, "n_dims=5 rejected");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("blk.3.ffn_up_exps.weight", {30ull, 7168ull, 512ull}, 39u, 0ull);
        expect_err(g, 1ull << 40, gg::Error::BadDims, "MXFP4 dim0 % 32 != 0",
                   gg::ParseOptions{}, "dim[0] not divisible by ggml block size");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("big", {1ull << 32, 1ull << 32}, 0u, 0ull);
        expect_err(g, 1ull << 40, gg::Error::Overflow, "dim byte overflow");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("o", {32ull}, 0u, std::numeric_limits<uint64_t>::max() - 16u);
        expect_err(g, 512u, gg::Error::MisalignedTensor, "unaligned max offset");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("o", {32ull}, 0u, std::numeric_limits<uint64_t>::max() - 31u);
        expect_err(g, 512u, gg::Error::Overflow, "aligned span overflow");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {32ull}, 0u, 16ull);
        expect_err(g, 512u, gg::Error::MisalignedTensor, "offset not 32B aligned");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {32ull}, 0u, 32ull);
        gg::ParseOptions opts;
        opts.require_tensor_alignment = gg::kTp3ShardAlignment;
        expect_err(g, 512u, gg::Error::MisalignedTensor,
                   "offset not 256B aligned under TP3 mode", opts);
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("t", {32ull}, 0u, 0ull);
        g.pad_align(32ull);
        expect_err(g, g.b.size() + 127ull, gg::Error::OutOfBoundsTensor,
                   "tensor span past EOF by 1 byte");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 2u, 0u);
        g.tensor("a", {32ull}, 0u, 0ull);
        g.tensor("b", {32ull}, 0u, 64ull);
        expect_err(g, 1024u, gg::Error::OverlappingTensor, "overlapping spans");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 2u, 0u);
        g.tensor("dup", {32ull}, 0u, 0ull);
        g.tensor("dup", {32ull}, 0u, 128ull);
        expect_err(g, 1024u, gg::Error::DuplicateTensor, "duplicate tensor");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("blk.3.ffn_up_exps.weight", {1536ull, 7168ull, 256ull}, 39u, 0ull);
        expect_err(g, 1ull << 40, gg::Error::BadMxfp4Shape, "wrong W1 slab dims",
                   gg::ParseOptions{}, "W1 slab dims mismatch");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("blk.3.ffn_down_exps.weight", {1536ull, 7168ull, 512ull}, 39u, 0ull);
        expect_err(g, 1ull << 40, gg::Error::BadMxfp4Shape, "swapped W2 slab dims",
                   gg::ParseOptions{}, "W2 slab dims mismatch");
    }
    {
        GgufBuf g; g.preamble(gg::kGgufMagic, 3u, 1u, 0u);
        g.tensor("blk.0.weird_mxfp4.weight", {1536ull, 7168ull, 512ull}, 39u, 0ull);
        expect_err(g, 1ull << 40, gg::Error::BadMxfp4Shape, "unexpected MXFP4 name");
    }

    // Manifest-level negative checks.
    std::vector<gg::ShardSummary> shards;
    check(build_synthetic_text_manifest(shards, false), "build base manifest");
    check(gg::validate_obl_text_manifest(shards, true, true).error ==
              gg::Error::ContractMismatch,
          "wrong pinned total file bytes rejected");
    auto five = shards;
    five.pop_back();
    check(gg::validate_obl_text_manifest(five, false, true).error ==
              gg::Error::ContractMismatch,
          "5 shards rejected");
    auto dup_split = shards;
    dup_split[1].split_no = 0u;
    check(gg::validate_obl_text_manifest(dup_split, false, true).error ==
              gg::Error::BadShardMetadata,
          "duplicate split.no rejected");
    auto dup_cross = shards;
    dup_cross[1].tensors[0].name = dup_cross[0].tensors[0].name;
    check(gg::validate_obl_text_manifest(dup_cross, false, true).error ==
              gg::Error::DuplicateTensor,
          "cross-shard duplicate tensor rejected");
    auto inj = shards;
    inj[5].tensors[0].name = "mtp_norm.weight";
    check(gg::validate_obl_text_manifest(inj, false, true).error ==
              gg::Error::ForbiddenMtp,
          "manifest-level injected MTP tensor rejected");
    auto bad_bytes = shards;
    bad_bytes[5].bytes_bf16 += 16ull;
    bad_bytes[5].bytes_f32 -= 16ull;
    check(gg::validate_obl_text_manifest(bad_bytes, false, true).error ==
              gg::Error::ContractMismatch,
          "swapped BF16/F32 byte totals rejected");
    auto no_meta = shards;
    no_meta[0].has_block_count = false;
    check(gg::validate_obl_text_manifest(no_meta, false, true).error ==
              gg::Error::BadShardMetadata,
          "missing shard0 block_count rejected");

    // Required metadata is anchored to shard 0, never satisfied globally by a
    // later shard, and shard ordering is part of split.no validation.
    auto moved_block = shards;
    moved_block[0].has_block_count = false;
    moved_block[1].has_block_count = true;
    moved_block[1].block_count = gg::kExpectedBlockCount;
    check(gg::validate_obl_text_manifest(moved_block, false, true).error ==
              gg::Error::BadShardMetadata,
          "block_count moved off shard 0 rejected");
    auto moved_ctx = shards;
    moved_ctx[0].has_context_length = false;
    moved_ctx[2].has_context_length = true;
    moved_ctx[2].context_length = gg::kExpectedContextLength;
    check(gg::validate_obl_text_manifest(moved_ctx, false, true).error ==
              gg::Error::BadShardMetadata,
          "context_length moved off shard 0 rejected");
    auto swapped_shards = shards;
    std::swap(swapped_shards[1], swapped_shards[2]);
    check(gg::validate_obl_text_manifest(swapped_shards, false, true).error ==
              gg::Error::BadShardMetadata,
          "out-of-order shard summaries rejected by split.no");
    auto missing_split_all = shards;
    for (auto& s : missing_split_all) s.has_split_no = false;
    check(gg::validate_obl_text_manifest(missing_split_all, false, true).error ==
              gg::Error::BadShardMetadata,
          "missing split.no on all shards rejected");
    auto missing_split_count_all = shards;
    for (auto& s : missing_split_count_all) s.has_split_count = false;
    check(gg::validate_obl_text_manifest(missing_split_count_all, false,
                                         true).error ==
              gg::Error::BadShardMetadata,
          "missing split.count on all shards rejected");

    // Routed MXFP4 inventory: every expected layer needs exactly one up and
    // one down slab; malformed prefixes / aliases / non-MoE layers reject.
    auto bad_prefix = shards;
    bad_prefix[0].tensors[0].name = "x." + bad_prefix[0].tensors[0].name;
    check(gg::validate_obl_text_manifest(bad_prefix, false, true).error ==
              gg::Error::BadMxfp4Shape,
          "manifest rejects invalid routed slab prefix");
    auto bad_alias = shards;
    bad_alias[0].tensors[0].name = "blk.03.ffn_up_exps.weight";
    check(gg::validate_obl_text_manifest(bad_alias, false, true).error ==
              gg::Error::ForbiddenMtp,
          "manifest rejects numeric layer alias in routed slab");
    auto bad_layer = shards;
    bad_layer[0].tensors[0].name = "blk.51.ffn_up_exps.weight";
    check(gg::validate_obl_text_manifest(bad_layer, false, true).error ==
              gg::Error::BadMxfp4Shape,
          "manifest rejects routed slab on non-MoE layer");
    auto unpaired = shards;
    {
        bool replaced = false;
        for (auto& s : unpaired) {
            for (auto& t : s.tensors) {
                if (t.name == "blk.3.ffn_down_exps.weight") {
                    t.name = "blk.3.ffn_down_shexp.weight";
                    t.type = gg::GgmlType::F32;
                    replaced = true;
                    break;
                }
            }
            if (replaced) break;
        }
        check(replaced, "unpaired inventory fixture located");
    }
    check(gg::validate_obl_text_manifest(unpaired, false, true).error ==
              gg::Error::ContractMismatch,
          "manifest rejects unpaired up/down slab inventory");
    auto duplicate_slab = shards;
    {
        bool replaced = false;
        for (auto& s : duplicate_slab) {
            for (auto& t : s.tensors) {
                if (t.name == "blk.7.ffn_up_exps.weight") {
                    t.name = "blk.3.ffn_up_exps.weight";
                    replaced = true;
                    break;
                }
            }
            if (replaced) break;
        }
        check(replaced, "duplicate slab fixture located");
    }
    check(gg::validate_obl_text_manifest(duplicate_slab, false, true).error ==
              gg::Error::DuplicateTensor,
          "manifest rejects duplicate numeric routed slab");

    gg::ShardSummary mm;
    check(build_synthetic_mmproj(mm, true), "build mmproj");
    mm.tensors[0].name = "mtp_head.weight";
    check(gg::validate_obl_mmproj_shard(mm, false).error ==
              gg::Error::ForbiddenMtp,
          "mmproj injected MTP tensor rejected");
}

// Optional real read-only header verification when --verify-headers <dir> is passed.
bool verify_real_headers_dir(const char* dir) {
    static const uint64_t kTextSizes[6] = {
        44940179680ull, 44920997088ull, 44920997056ull,
        44920997088ull, 44949424480ull, 23927936064ull,
    };
    auto read_file_bytes = [](const std::string& p,
                              std::vector<uint8_t>& out) -> bool {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const std::streamoff sz = f.tellg();
        if (sz <= 0) return false;
        out.resize(static_cast<size_t>(sz));
        f.seekg(0, std::ios::beg);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
    };

    std::vector<gg::ShardSummary> shards;
    for (uint32_t i = 0u; i < 6u; ++i) {
        std::vector<uint8_t> buf;
        const std::string path = std::string(dir) + "/" + std::to_string(i);
        if (!read_file_bytes(path, buf)) {
            std::fprintf(stderr, "REAL_HDR_READ_FAIL %s\n", path.c_str());
            return false;
        }
        const auto r = gg::parse_and_validate_shard(buf.data(), buf.size(),
                                                    kTextSizes[i]);
        if (!r.ok()) {
            std::fprintf(stderr, "REAL_HDR_FAIL shard=%u err=%s (%s)\n", i,
                         gg::error_name(r.error), r.detail.c_str());
            return false;
        }
        shards.push_back(r.shard);
    }
    const auto tc = gg::validate_obl_text_manifest(shards, true, true);
    if (!tc.ok()) {
        std::fprintf(stderr, "REAL_TEXT_CONTRACT_FAIL err=%s (%s)\n",
                     gg::error_name(tc.error), tc.detail.c_str());
        return false;
    }
    std::vector<uint8_t> mmbuf;
    const std::string mmpath = std::string(dir) + "/6";
    if (!read_file_bytes(mmpath, mmbuf)) {
        std::fprintf(stderr, "REAL_HDR_READ_FAIL %s\n", mmpath.c_str());
        return false;
    }
    const auto mmr = gg::parse_and_validate_shard(
        mmbuf.data(), mmbuf.size(), gg::kExpectedMmprojFileBytes);
    if (!mmr.ok()) {
        std::fprintf(stderr, "REAL_MMPROJ_FAIL err=%s (%s)\n",
                     gg::error_name(mmr.error), mmr.detail.c_str());
        return false;
    }
    const auto mmc = gg::validate_obl_mmproj_shard(mmr.shard, true);
    if (!mmc.ok()) {
        std::fprintf(stderr, "REAL_MMPROJ_CONTRACT_FAIL err=%s (%s)\n",
                     gg::error_name(mmc.error), mmc.detail.c_str());
        return false;
    }

    // In-memory reproduction of J61's archived-header-1 offset swap: parser
    // and strict manifest admission must both reject; no file is written.
    std::vector<uint8_t> h1;
    if (!read_file_bytes(std::string(dir) + "/1", h1)) {
        std::fprintf(stderr, "REAL_HDR_READ_FAIL %s/1\n", dir);
        return false;
    }
    auto find_offset_field = [](const std::vector<uint8_t>& buf,
                                const std::string& name,
                                size_t& out_pos) -> bool {
        std::vector<uint8_t> needle;
        needle.reserve(8u + name.size());
        const uint64_t n = name.size();
        for (uint32_t i = 0u; i < 8u; ++i)
            needle.push_back(static_cast<uint8_t>((n >> (8u * i)) & 0xFFu));
        needle.insert(needle.end(), name.begin(), name.end());
        size_t hit = 0u;
        uint32_t hits = 0u;
        for (size_t i = 0u; i + needle.size() <= buf.size(); ++i) {
            if (std::memcmp(buf.data() + i, needle.data(), needle.size()) ==
                0u) {
                hit = i;
                ++hits;
            }
        }
        if (hits != 1u) return false;
        out_pos = hit + needle.size() + 4u + 3u * 8u + 4u;
        return out_pos + 8u <= buf.size();
    };
    auto read_u64_at = [](const std::vector<uint8_t>& buf, size_t pos,
                          uint64_t& out) -> bool {
        if (pos + 8u > buf.size()) return false;
        out = 0ull;
        for (uint32_t i = 0u; i < 8u; ++i)
            out |= static_cast<uint64_t>(buf[pos + i]) << (8u * i);
        return true;
    };
    size_t pos_a = 0u, pos_b = 0u;
    uint64_t off_a = 0ull, off_b = 0ull;
    if (!find_offset_field(h1, "blk.12.ffn_down_exps.weight", pos_a) ||
        !find_offset_field(h1, "blk.13.ffn_up_exps.weight", pos_b) ||
        !read_u64_at(h1, pos_a, off_a) || !read_u64_at(h1, pos_b, off_b) ||
        off_a != 0ull || off_b != gg::kExpectedMxfp4SlabBytes) {
        std::fprintf(stderr, "REAL_HDR_SWAP_FIXTURE_FAIL\n");
        return false;
    }
    std::vector<uint8_t> h1_swapped = h1;
    for (uint32_t i = 0u; i < 8u; ++i)
        std::swap(h1_swapped[pos_a + i], h1_swapped[pos_b + i]);
    const auto h1_swapped_res = gg::parse_and_validate_shard(
        h1_swapped.data(), h1_swapped.size(), kTextSizes[1]);
    if (h1_swapped_res.error != gg::Error::RoutedIdentityMismatch) {
        std::fprintf(stderr, "REAL_HDR_SWAP_PARSER_FAIL err=%s (%s)\n",
                     gg::error_name(h1_swapped_res.error),
                     h1_swapped_res.detail.c_str());
        return false;
    }
    auto swapped_shards = shards;
    bool swapped_pair = false;
    for (size_t i = 0u; i < swapped_shards[1].tensors.size(); ++i) {
        for (size_t j = i + 1u; j < swapped_shards[1].tensors.size(); ++j) {
            auto& ta = swapped_shards[1].tensors[i];
            auto& tb = swapped_shards[1].tensors[j];
            if (ta.name == "blk.12.ffn_down_exps.weight" &&
                tb.name == "blk.13.ffn_up_exps.weight") {
                std::swap(ta.rel_offset, tb.rel_offset);
                swapped_pair = true;
            }
        }
    }
    if (!swapped_pair) {
        std::fprintf(stderr, "REAL_HDR_SWAP_MANIFEST_FIXTURE_FAIL\n");
        return false;
    }
    const auto swapped_manifest =
        gg::validate_obl_text_manifest(swapped_shards, true, true);
    if (swapped_manifest.error != gg::Error::RoutedIdentityMismatch) {
        std::fprintf(stderr, "REAL_HDR_SWAP_MANIFEST_FAIL err=%s (%s)\n",
                     gg::error_name(swapped_manifest.error),
                     swapped_manifest.detail.c_str());
        return false;
    }
    std::printf(
        "REAL_HEADERS_PASS text_tensors=%u bf16=%u f32=%u mxfp4=%u "
        "file_bytes=%llu mmproj_tensors=%u mmproj_bytes=%llu "
        "routed_identity=72 real_swap_rejected=1\n",
        tc.total_tensors, tc.total_bf16, tc.total_f32, tc.total_mxfp4,
        static_cast<unsigned long long>(tc.total_file_bytes),
        mmc.total_tensors, static_cast<unsigned long long>(mmc.total_file_bytes));
    return true;
}

// ---------------------------------------------------------------------------
// Split-half (j, j+16) MXFP4 decode and WMMA simulation tests.
// ---------------------------------------------------------------------------
uint16_t ref_bf16_weight(uint32_t nib, uint32_t sc) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint32_t m = nib & 7u;
    double e = mag[m];
    if (m != 0u && (nib & 8u) != 0u) e = -e;
    if (sc == 255u) return 0x7FC0u;
    const float w =
        static_cast<float>(std::ldexp(e, static_cast<int>(sc) - 127));
    uint32_t u = 0u;
    std::memcpy(&u, &w, 4u);
    return static_cast<uint16_t>(mx::f32_bits_to_bf16_rne(u));
}

// Deliberately wrong Safetensors (2j, 2j+1) interleaved decoder (negative control).
void ref_dequant_safetensors_wrong_bf16(const mx::GgufMxfp4Block* blocks,
                                        uint32_t N, uint32_t K,
                                        uint16_t* w_bf16) {
    const uint32_t G = K / mx::kMxfp4Block;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t b = 0u; b < G; ++b) {
            const mx::GgufMxfp4Block& blk = blocks[size_t(n) * G + b];
            uint16_t* dst = w_bf16 + size_t(n) * K + size_t(b) * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[2u * j] = static_cast<uint16_t>(
                    mx::dequant_weight_bf16_slow(blk.qs[j] & 0xFu, blk.e));
                dst[2u * j + 1u] = static_cast<uint16_t>(
                    mx::dequant_weight_bf16_slow(blk.qs[j] >> 4u, blk.e));
            }
        }
    }
}

void test_manifest_hardening() {
    // Exact canonical blk.<digits>. layer token: valid ordinary names stay
    // allowed, including real mmproj v.blk.<layer>.* names.
    const char* ok_names[] = {
        "blk.0.attn_q.weight",
        "blk.51.ffn_down_exps.weight",
        "blk.51.foo",
        "foo.blk.5.attn_q.weight",
        "foo_blk.5.extra",
        "tblk.52.foo",
        "blk.1.2.weight",
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
        "hc_head_read.weight",
        "mm.patch_merger.weight",
        "v.blk.0.attn_k.weight",
        "v.blk.29.ffn_down.weight",
        "blk.49.ffn_up_exps.weight",
        "blk.3.ffn_down_exps.weight",
        "blk.0.indexer.attn_q_b.weight",
        "blk.3.exp_probs_b.bias",
    };
    for (const char* name : ok_names)
        check(!gg::is_forbidden_mtp_ident(name), name);

    // Formatting forbidden: missing trailing dot, '-'/'_' delimiters,
    // non-canonical numeric aliases, malformed tokens, and layer >= 52.
    const char* bad_names[] = {
        "blk.52.weight",
        "blk.52",
        "blk.052.weight",
        "blk.520.weight",
        "blk.52_extra.weight",
        "blk.52-extra.weight",
        "blk.52x.weight",
        "blk.52:foo",
        "blk.52+f",
        "blk.51x.weight",
        "blk.",
        "blk..foo",
        "blk.+52.weight",
        "blk. 52.weight",
        "blk.foo.weight",
        "foo.blk.51x",
        "blk.999999999999999999999999999999.weight",
        "blk.0",
        "blk.51",
        "blk.51_extra.weight",
        "blk.51-extra.weight",
        "blk.51_.weight",
        "blk.51-.weight",
        "blk.0051.weight",
        "blk.00.weight",
        "blk.000.weight",
        "BLK.0051.weight",
        "blk.01.attn_q.weight",
        "blk.0051",
    };
    for (const char* name : bad_names) {
        if (!gg::is_forbidden_mtp_ident(name))
            std::fprintf(stderr, "MANIFEST_LAYER_MISSED: %s\n", name);
        check(gg::is_forbidden_mtp_ident(name), name);
    }

    // Shard parser rejects malformed layer names in metadata and tensors and
    // still admits ordinary blk.51 and exact routed slab names.
    {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 0ull, 1ull);
        g.kv_u32("blk.52x.note", 1u);
        const auto r =
            gg::parse_and_validate_shard(g.b.data(), g.b.size(), 256ull);
        check(r.error == gg::Error::ForbiddenMtp,
              "parser rejects malformed blk.52x metadata key");
    }
    {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 0ull);
        g.tensor("blk.51x.weight", {32ull},
                 static_cast<uint32_t>(gg::GgmlType::F32), 0ull);
        const auto r =
            gg::parse_and_validate_shard(g.b.data(), g.b.size(), 512ull);
        check(r.error == gg::Error::ForbiddenMtp,
              "parser rejects malformed blk.51x tensor name");
    }
    const char* parser_bad_layer_names[] = {
        "blk.0",
        "blk.51",
        "blk.51_extra.weight",
        "blk.51-extra.weight",
        "blk.0051.weight",
        "blk.00.weight",
    };
    for (const char* name : parser_bad_layer_names) {
        GgufBuf gk;
        gk.preamble(gg::kGgufMagic, gg::kGgufVersion, 0ull, 1ull);
        gk.kv_u32(name, 1u);
        const auto rk = gg::parse_and_validate_shard(
            gk.b.data(), gk.b.size(), 256ull);
        check(rk.error == gg::Error::ForbiddenMtp, name);

        GgufBuf gt;
        gt.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 0ull);
        gt.tensor(name, {32ull}, static_cast<uint32_t>(gg::GgmlType::F32),
                  0ull);
        const auto rt = gg::parse_and_validate_shard(
            gt.b.data(), gt.b.size(), 512ull);
        check(rt.error == gg::Error::ForbiddenMtp, name);
    }
    {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 1ull);
        g.kv_u32("blk.51.valid_meta", 1u);
        g.tensor("blk.51.attn_q.weight", {32ull},
                 static_cast<uint32_t>(gg::GgmlType::F32), 0ull);
        const auto r =
            gg::parse_and_validate_shard(g.b.data(), g.b.size(), 512ull);
        check(r.ok(), "parser admits ordinary blk.51 key and tensor");
    }
    {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 2ull, 0ull);
        g.tensor("blk.3.ffn_up_exps.weight", {1536ull, 7168ull, 512ull},
                 static_cast<uint32_t>(gg::GgmlType::MXFP4), 0ull);
        g.tensor("blk.3.ffn_down_exps.weight", {7168ull, 1536ull, 512ull},
                 static_cast<uint32_t>(gg::GgmlType::MXFP4),
                 gg::kExpectedMxfp4SlabBytes);
        const auto r =
            gg::parse_and_validate_shard(g.b.data(), g.b.size(), 1ull << 40);
        check(r.ok(), "parser admits exact expected-layer routed slabs");
    }
    // Invalid routed prefixes / layers fail closed, even when the layer token
    // itself is structurally ordinary.
    const char* bad_routed_names[] = {
        "blk.51.ffn_up_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "foo.blk.3.ffn_up_exps.weight",
        "v.blk.3.ffn_down_exps.weight",
        "blk.3.ffn_up_exps.extra.weight",
        "blk.3.ffn_down_exps",
    };
    for (const char* name : bad_routed_names) {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 0ull);
        g.tensor(name, {1536ull, 7168ull, 512ull},
                 static_cast<uint32_t>(gg::GgmlType::MXFP4), 0ull);
        const auto r =
            gg::parse_and_validate_shard(g.b.data(), g.b.size(), 1ull << 40);
        check(r.error == gg::Error::BadMxfp4Shape, name);
    }

    // split.no: shard summaries must be unique, in range, contiguous, ordered
    // 0..5, and all split fields present under require_shard0_metadata.
    std::vector<gg::ShardSummary> shards;
    check(build_synthetic_text_manifest(shards, false),
          "hardening base manifest");
    check(gg::validate_obl_text_manifest(shards, false, true).ok(),
          "ordinary 0..5 split manifest passes");

    auto missing_no = shards;
    missing_no[2].has_split_no = false;
    check(gg::validate_obl_text_manifest(missing_no, false, true).error ==
              gg::Error::BadShardMetadata,
          "missing split.no rejected");
    auto missing_count = shards;
    missing_count[3].has_split_count = false;
    check(gg::validate_obl_text_manifest(missing_count, false, true).error ==
              gg::Error::BadShardMetadata,
          "missing split.count rejected");
    auto missing_tensors = shards;
    missing_tensors[4].has_split_tensors_count = false;
    check(gg::validate_obl_text_manifest(missing_tensors, false, true).error ==
              gg::Error::BadShardMetadata,
          "missing split.tensors.count rejected");
    auto swapped_order = shards;
    std::swap(swapped_order[1].split_no, swapped_order[2].split_no);
    check(gg::validate_obl_text_manifest(swapped_order, false, true).error ==
              gg::Error::BadShardMetadata,
          "out-of-order split.no rejected");
    auto gap = shards;
    gap[5].split_no = 6u;
    check(gg::validate_obl_text_manifest(gap, false, true).error ==
              gg::Error::BadShardMetadata,
          "split.no out of range rejected");
    auto dup = shards;
    dup[3].split_no = 2u;
    check(gg::validate_obl_text_manifest(dup, false, true).error ==
              gg::Error::BadShardMetadata,
          "duplicate split.no rejected");
    auto bad_count = shards;
    bad_count[1].split_count = 5u;
    check(gg::validate_obl_text_manifest(bad_count, false, true).error ==
              gg::Error::BadShardMetadata,
          "split.count != 6 rejected");
    auto bad_tensors = shards;
    bad_tensors[2].split_tensors_count = 1347u;
    check(gg::validate_obl_text_manifest(bad_tensors, false, true).error ==
              gg::Error::BadShardMetadata,
          "split.tensors.count != 1348 rejected");
    auto relaxed_missing = shards;
    for (auto& s : relaxed_missing) {
        s.has_split_no = false;
        s.has_split_count = false;
        s.has_split_tensors_count = false;
    }
    check(gg::validate_obl_text_manifest(relaxed_missing, false, false).ok(),
          "relaxed metadata mode admits omitted split fields");
    auto relaxed_order = swapped_order;
    check(gg::validate_obl_text_manifest(relaxed_order, false, false).error ==
              gg::Error::BadShardMetadata,
          "out-of-order split.no still rejected when present");

    auto overflow_counts = shards;
    overflow_counts[4].count_bf16 = std::numeric_limits<uint32_t>::max();
    check(gg::validate_obl_text_manifest(overflow_counts, false, true).error ==
              gg::Error::Overflow,
          "checked count accumulation rejects uint32 wrap");

    uint32_t count_acc = std::numeric_limits<uint32_t>::max();
    check(!gg::checked_add_u32_count(count_acc, 1ull) &&
              count_acc == std::numeric_limits<uint32_t>::max(),
          "checked_add_u32_count rejects +1 and leaves acc unchanged");
    count_acc = std::numeric_limits<uint32_t>::max() - 1u;
    check(gg::checked_add_u32_count(count_acc, 1ull) &&
              count_acc == std::numeric_limits<uint32_t>::max(),
          "checked_add_u32_count accepts exact max");
    check(!gg::checked_add_u32_count(count_acc, uint64_t(1u) << 32u) &&
              count_acc == std::numeric_limits<uint32_t>::max(),
          "checked_add_u32_count rejects narrowing-before-cast overflow");
    uint32_t size_acc = 0u;
    check(!gg::checked_add_u32_count(
              size_acc,
              static_cast<uint64_t>(
                  std::numeric_limits<uint32_t>::max()) + 1ull) &&
              size_acc == 0u,
          "tensor count range checked before uint32 narrowing");
}

void test_j61_regressions() {
    // 1) Routed offset pinning: swap equal-size native slabs blk.12 down and
    // blk.13 up in shard 1 (J61 exploit). Shape/counts stay identical; only
    // exact identity rejects.
    uint32_t pin_shard = 0u;
    uint64_t pin_off = 0ull;
    check(gg::expected_routed_slab_pin(12u, gg::RoutedSlabKind::Down,
                                       pin_shard, pin_off) &&
              pin_shard == 1u && pin_off == 0ull,
          "native pin blk.12 down == shard 1 offset 0");
    check(gg::expected_routed_slab_pin(13u, gg::RoutedSlabKind::Up, pin_shard,
                                       pin_off) &&
              pin_shard == 1u && pin_off == gg::kExpectedMxfp4SlabBytes,
          "native pin blk.13 up == shard 1 offset slab");
    check(gg::expected_routed_slab_pin(49u, gg::RoutedSlabKind::Down,
                                       pin_shard, pin_off) &&
              pin_shard == 4u &&
              pin_off == 11ull * gg::kExpectedMxfp4SlabBytes,
          "native pin blk.49 down == shard 4 last slab");

    std::vector<gg::ShardSummary> shards;
    check(build_synthetic_text_manifest(shards, false), "j61 base manifest");
    auto swapped = shards;
    int ia = -1, ib = -1;
    for (size_t i = 0u; i < swapped[1].tensors.size(); ++i) {
        if (swapped[1].tensors[i].name == "blk.12.ffn_down_exps.weight")
            ia = static_cast<int>(i);
        if (swapped[1].tensors[i].name == "blk.13.ffn_up_exps.weight")
            ib = static_cast<int>(i);
    }
    check(ia >= 0 && ib >= 0, "j61 swap fixture located");
    if (ia >= 0 && ib >= 0) {
        std::swap(swapped[1].tensors[size_t(ia)].rel_offset,
                  swapped[1].tensors[size_t(ib)].rel_offset);
        check(gg::validate_obl_text_manifest_shape(swapped, false, true).ok(),
              "shape-only manifest validation cannot tell swapped offsets");
        check(gg::validate_obl_text_manifest(swapped, false, true, false).ok(),
              "manifest identity opt-out returns shape-only result");
        const auto sw = gg::validate_obl_text_manifest(swapped, false, true);
        check(sw.error == gg::Error::RoutedIdentityMismatch,
              "strict manifest rejects swapped blk.12/blk.13 offsets");
        check(sw.detail.find("blk.12.ffn_down_exps.weight") !=
                      std::string::npos ||
                  sw.detail.find("blk.13.ffn_up_exps.weight") !=
                      std::string::npos,
              "swapped manifest detail names the offending slab");
        std::string identity_detail;
        check(gg::validate_obl_routed_identity(swapped, identity_detail) ==
                  gg::Error::RoutedIdentityMismatch,
              "standalone routed identity rejects swapped offsets");
    }

    GgufBuf shard1;
    check(build_synthetic_routed_shard(1u, false, shard1), "build shard1 bytes");
    const auto r1 = gg::parse_and_validate_shard(shard1.b.data(),
                                                 shard1.b.size(), 1ull << 40);
    check(r1.ok(), "parser admits pinned shard1 layout");
    GgufBuf shard1_swapped;
    check(build_synthetic_routed_shard(1u, true, shard1_swapped),
          "build swapped shard1 bytes");
    gg::ParseOptions shape_only;
    shape_only.enforce_routed_slab_identity = false;
    const auto rs_shape = gg::parse_and_validate_shard(
        shard1_swapped.b.data(), shard1_swapped.b.size(), 1ull << 40,
        shape_only);
    check(rs_shape.ok(),
          "shape-only parser accepts swapped offsets (no identity claim)");
    const auto rs = gg::parse_and_validate_shard(
        shard1_swapped.b.data(), shard1_swapped.b.size(), 1ull << 40);
    check(rs.error == gg::Error::RoutedIdentityMismatch,
          "parser rejects swapped blk.12/blk.13 offsets");
    check(rs.detail.find("blk.12.ffn_down_exps.weight") !=
                  std::string::npos ||
              rs.detail.find("blk.13.ffn_up_exps.weight") !=
                  std::string::npos,
          "swapped parser detail names the offending slab");

    // 2) Projector contradictory metadata.
    gg::ShardSummary mm_base;
    check(build_synthetic_mmproj(mm_base, false), "build base mmproj");
    check(gg::validate_obl_mmproj_shard(mm_base, false).ok(),
          "base synthetic mmproj still passes");
    auto mm_no = mm_base;
    mm_no.has_split_no = true;
    mm_no.split_no = 5u;
    check(gg::validate_obl_mmproj_shard(mm_no, false).error ==
              gg::Error::BadShardMetadata,
          "mmproj rejects lone split.no metadata");
    auto mm_count = mm_base;
    mm_count.has_split_count = true;
    mm_count.split_count = 6u;
    check(gg::validate_obl_mmproj_shard(mm_count, false).error ==
              gg::Error::BadShardMetadata,
          "mmproj rejects lone split.count metadata");
    auto mm_tc = mm_base;
    mm_tc.has_split_tensors_count = true;
    mm_tc.split_tensors_count = gg::kExpectedTextTensors;
    check(gg::validate_obl_mmproj_shard(mm_tc, false).error ==
              gg::Error::BadShardMetadata,
          "mmproj rejects lone split.tensors.count metadata");
    gg::ShardSummary mm_split;
    check(build_synthetic_mmproj(mm_split, false, true),
          "build mmproj with split metadata");
    check(mm_split.has_split_no && mm_split.split_no == 5u &&
              mm_split.has_split_count && mm_split.split_count == 6u &&
              mm_split.has_split_tensors_count &&
              mm_split.split_tensors_count == gg::kExpectedTextTensors,
          "mmproj split fixture parsed from GGUF bytes");
    check(gg::validate_obl_mmproj_shard(mm_split, false).error ==
              gg::Error::BadShardMetadata,
          "mmproj rejects contradictory split metadata");
    gg::ShardSummary mm_text;
    check(build_synthetic_mmproj(mm_text, false, false, true),
          "build mmproj with text-model metadata");
    check(mm_text.has_block_count && mm_text.has_context_length,
          "mmproj text metadata fixture parsed from GGUF bytes");
    check(gg::validate_obl_mmproj_shard(mm_text, false).error ==
              gg::Error::BadShardMetadata,
          "mmproj rejects text-model metadata");

    // 3) Punctuation-boundary layer tokens (J61 exact names), metadata+tensor.
    const char* boundary_bad[] = {
        "x/blk.52.w", "x:blk.052.w", "x blk.51-.w", "x/blk.5.w",
    };
    for (const char* name : boundary_bad) {
        if (!gg::is_forbidden_mtp_ident(name))
            std::fprintf(stderr, "J61_BOUNDARY_MISSED: %s\n", name);
        check(gg::is_forbidden_mtp_ident(name), name);
        GgufBuf gk;
        gk.preamble(gg::kGgufMagic, gg::kGgufVersion, 0ull, 1ull);
        gk.kv_u32(name, 1u);
        const auto rk = gg::parse_and_validate_shard(
            gk.b.data(), gk.b.size(), 256ull);
        check(rk.error == gg::Error::ForbiddenMtp, name);
        GgufBuf gt;
        gt.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 0ull);
        gt.tensor(name, {32ull}, static_cast<uint32_t>(gg::GgmlType::F32),
                  0ull);
        const auto rt = gg::parse_and_validate_shard(
            gt.b.data(), gt.b.size(), 512ull);
        check(rt.error == gg::Error::ForbiddenMtp, name);
    }
    auto bad_manifest_name = shards;
    bad_manifest_name[5].tensors[0].name = "x/blk.52.w";
    check(gg::validate_obl_text_manifest(bad_manifest_name, false, true).error ==
              gg::Error::ForbiddenMtp,
          "manifest rejects punctuation-boundary blk.52 token");

    // tblk.52.foo exception and explicit '.', '_', '-' separators remain
    // accepted in metadata and tensor names.
    const char* allowed_boundary_names[] = {
        "foo.blk.5.weight",
        "foo_blk.5.weight",
        "foo-blk.5.weight",
    };
    for (const char* name : allowed_boundary_names)
        check(!gg::is_forbidden_mtp_ident(name), name);
    {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 1ull);
        g.kv_u32("tblk.52.foo", 1u);
        g.tensor("tblk.52.foo", {32ull},
                 static_cast<uint32_t>(gg::GgmlType::F32), 0ull);
        const auto r =
            gg::parse_and_validate_shard(g.b.data(), g.b.size(), 512ull);
        check(r.ok(), "tblk.52.foo exception retained");
    }

    // 4) TP3 alignment is data-section-relative; data_offset 64 + rel 0 is
    // accepted under require_tensor_alignment=256 even though absolute file
    // offset 64 is not 256-aligned (native headers have data_offset % 256 != 0).
    {
        GgufBuf g;
        g.preamble(gg::kGgufMagic, gg::kGgufVersion, 1ull, 0ull);
        g.tensor("t", {32ull}, static_cast<uint32_t>(gg::GgmlType::F32),
                 0ull);
        gg::ParseOptions opts;
        opts.require_tensor_alignment = gg::kTp3ShardAlignment;
        const auto r = gg::parse_and_validate_shard(g.b.data(), g.b.size(),
                                                    512ull, opts);
        check(r.ok() && r.shard.data_offset == 64ull &&
                  ((r.shard.data_offset +
                    r.shard.tensors[0].rel_offset) % 256ull) != 0ull,
              "TP3 relative alignment accepts data_offset 64 rel_offset 0");
    }
}

void test_decode_and_split_half_negative_control() {
    uint32_t slow_bad = 0u, fast_bad = 0u, fast_special_bad = 0u;
    uint32_t half_pair_bad = 0u;
    for (uint32_t byte = 0u; byte < 256u; ++byte) {
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            const uint32_t want =
                uint32_t(ref_bf16_weight(byte & 0xFu, sc)) |
                (uint32_t(ref_bf16_weight(byte >> 4u, sc)) << 16u);
            const uint32_t got_slow =
                mx::dequant_weight_bf16_slow(byte & 0xFu, sc) |
                (mx::dequant_weight_bf16_slow(byte >> 4u, sc) << 16u);
            if (got_slow != want) ++slow_bad;
            const uint32_t got_fast =
                mx::scale_pair_fast(mx::e2m1_pair_bf16_bits(byte), sc);
            if (mx::scale_is_slow(sc)) {
                if (got_fast != want) ++fast_special_bad;
            } else {
                if (got_fast != want) ++fast_bad;
            }
        }
    }
    check(slow_bad == 0u, "exhaustive slow decode 256x256");
    check(fast_bad == 0u, "exhaustive fast decode scales 2..252");
    check(fast_special_bad > 0u,
          "negative control: fast decode fails on special scales {0,1,253..255}");

    // Verify gguf_lo_pair_lut_idx / gguf_hi_pair_lut_idx on asymmetric bytes.
    uint8_t qs8[8] = {0x92u, 0xA3u, 0xB4u, 0xC5u, 0xD6u, 0xE7u, 0xF1u, 0x80u};
    uint32_t lo_fast[4], hi_fast[4], lo_slow[4], hi_slow[4];
    mx::decode_gguf_qs_half(qs8, 120u, false, false, lo_fast);
    mx::decode_gguf_qs_half(qs8, 120u, true, false, hi_fast);
    mx::decode_gguf_qs_half(qs8, 120u, false, true, lo_slow);
    mx::decode_gguf_qs_half(qs8, 120u, true, true, hi_slow);
    for (uint32_t p = 0u; p < 4u; ++p) {
        if (lo_fast[p] != lo_slow[p] || hi_fast[p] != hi_slow[p])
            ++half_pair_bad;
    }
    check(half_pair_bad == 0u, "split-half LUT idx fast == slow");

    // Explicit negative control: naive Safetensors (2j, 2j+1) decoder MUST FAIL
    // against GGUF (j, j+16) oracle on asymmetric nibbles.
    const uint32_t N = 64u, K = 64u;
    std::vector<mx::GgufMxfp4Block> blk(size_t(N) * (K / 32u));
    for (auto& b : blk) {
        b.e = 127u;
        std::memset(b.qs, 0x92u, 16u);  // lo=0x2 (+1.0), hi=0x9 (-0.5)
    }
    std::vector<uint16_t> w_gguf(size_t(N) * K);
    std::vector<uint16_t> w_wrong(size_t(N) * K);
    mx::ref_dequant_gguf_bf16(blk.data(), N, K, w_gguf.data());
    ref_dequant_safetensors_wrong_bf16(blk.data(), N, K, w_wrong.data());
    check(w_gguf[0] == 0x3F80u && w_gguf[1] == 0x3F80u &&
              w_gguf[16] == 0xBF00u && w_gguf[31] == 0xBF00u,
          "GGUF oracle places low nibbles at 0..15 and high at 16..31");
    uint32_t interleave_diffs = 0u;
    for (size_t i = 0u; i < w_gguf.size(); ++i)
        if (w_gguf[i] != w_wrong[i]) ++interleave_diffs;
    check(interleave_diffs > 0u,
          "negative control: Safetensors (2j, 2j+1) decoder fails vs GGUF (j, j+16)");

    // Also prove full W1 WMMA fails when fed Safetensors-interleaved weights
    // with asymmetric X (k=0..15 = 1.0, k=16..31 = 0.0).
    std::vector<uint16_t> x(size_t(64u) * K, 0u);
    for (uint32_t m = 0u; m < 64u; ++m)
        for (uint32_t k = 0u; k < 16u; ++k) x[size_t(m) * K + k] = 0x3F80u;
    std::vector<uint16_t> h_b(size_t(64u) * N, 0u);
    std::vector<uint32_t> mask(mx::tile_nz_word_bytes(64u, N) / 4u, 0u);
    std::vector<float> y_wrong(size_t(64u) * N, 0.0f);
    check(mx::simulate_gguf_w1_fused_cpu(x.data(), blk.data(), 64u, N, K,
                                         h_b.data(), mask.data(),
                                         mx::tile_nz_word_bytes(64u, N)),
          "sim W1 split-half asymmetric");
    check(mx::simulate_bf16_gemm_cpu(x.data(), w_wrong.data(), 64u, N, K,
                                     y_wrong.data()),
          "sim W1 wrong interleaved");
    check(h_b[0] != 0u && mx::relu2_to_bf16_bits(y_wrong[0]) != h_b[0],
          "negative control: asymmetric WMMA distinguishes GGUF from Safetensors");
}

void test_exact_special_and_skip_pipelines() {
    // 1) EXACT two-layer parity on both G%4==0 (K=128) and G%4!=0 (K=32, M=17).
    for (uint32_t M : {17u, 64u}) {
        for (uint32_t Kin : {32u, 128u}) {
            const uint32_t Nmid = 64u, Nout = 64u;
            std::vector<uint16_t> x(size_t(M) * Kin);
            std::vector<mx::GgufMxfp4Block> w1(size_t(Nmid) * (Kin / 32u));
            std::vector<mx::GgufMxfp4Block> w2(size_t(Nout) * (Nmid / 32u));
            mx::fill_exact_x(x.data(), M, Kin, 0x101ull + M + Kin);
            mx::fill_exact_gguf_w1(w1.data(), Nmid, Kin, 0x202ull + M + Kin);
            mx::fill_exact_gguf_w2(w2.data(), Nout, Nmid, 0x303ull + M + Kin);

            std::vector<uint16_t> w1_bf16(size_t(Nmid) * Kin);
            std::vector<uint16_t> w2_bf16(size_t(Nout) * Nmid);
            mx::ref_dequant_gguf_bf16(w1.data(), Nmid, Kin, w1_bf16.data());
            mx::ref_dequant_gguf_bf16(w2.data(), Nout, Nmid, w2_bf16.data());

            std::vector<float> ya_pre(size_t(M) * Nmid);
            std::vector<uint16_t> ha(size_t(M) * Nmid), hb(size_t(M) * Nmid);
            std::vector<float> ya(size_t(M) * Nout), yb(size_t(M) * Nout);
            const uint32_t mbytes = mx::tile_nz_word_bytes(M, Nmid);
            std::vector<uint32_t> mask_b(mbytes / 4u, 0u);
            std::vector<uint32_t> mask_ref(mbytes / 4u, 0u);

            check(mx::simulate_bf16_gemm_cpu(x.data(), w1_bf16.data(), M, Nmid,
                                             Kin, ya_pre.data()),
                  "Arm A W1");
            for (size_t i = 0u; i < ya_pre.size(); ++i)
                ha[i] = static_cast<uint16_t>(mx::relu2_to_bf16_bits(ya_pre[i]));
            check(mx::simulate_bf16_gemm_cpu(ha.data(), w2_bf16.data(), M, Nout,
                                             Nmid, ya.data()),
                  "Arm A W2");

            check(mx::simulate_gguf_w1_fused_cpu(x.data(), w1.data(), M, Nmid,
                                                 Kin, hb.data(), mask_b.data(),
                                                 mbytes),
                  "Arm B W1");
            mx::ref_mask_from_h(hb.data(), M, Nmid, mask_ref.data(), mbytes);
            mx::SimW2Stats st{};
            check(mx::simulate_gguf_w2_skip_cpu(hb.data(), w2.data(), M, Nout,
                                                Nmid, mask_b.data(), mbytes,
                                                yb.data(), false, &st),
                  "Arm B W2");

            check(ha == hb, "EXACT Arm A == Arm B H_bf16");
            check(mask_b == mask_ref, "EXACT mask == oracle");
            bool y_eq = true;
            for (size_t i = 0u; i < ya.size(); ++i)
                if (mx::f32_to_bits(ya[i]) != mx::f32_to_bits(yb[i]))
                    y_eq = false;
            check(y_eq, "EXACT Arm A == Arm B Y bits");
        }
    }

    // 2) SPECIAL_H: sc=0 nib=0x99 negative control + sc=0/1 0x11/0x77 + NaN.
    {
        const uint32_t M = 64u, Kin = 128u, Nmid = 64u;
        const uint32_t mbytes = mx::tile_nz_word_bytes(M, Nmid);
        std::vector<uint16_t> x(size_t(M) * Kin);
        std::vector<mx::GgufMxfp4Block> w1(size_t(Nmid) * (Kin / 32u));
        mx::fill_special_x(x.data(), M, Kin, 0x2222ull);
        mx::fill_special_gguf_w1_h(w1.data(), Nmid, Kin, 0x2223ull);
        check(mx::gguf_has_nan_scale(w1.data(), w1.size()),
              "SPECIAL_H W1 triggers gguf_has_nan_scale");
        std::vector<uint16_t> h_slow(size_t(M) * Nmid);
        std::vector<uint16_t> h_fast(size_t(M) * Nmid);
        std::vector<uint32_t> mask(mbytes / 4u, 0u);
        check(mx::simulate_gguf_w1_fused_cpu(x.data(), w1.data(), M, Nmid, Kin,
                                             h_slow.data(), mask.data(), mbytes,
                                             false),
              "SPECIAL_H slow");
        check(mx::simulate_gguf_w1_fused_cpu(x.data(), w1.data(), M, Nmid, Kin,
                                             h_fast.data(), mask.data(), mbytes,
                                             true),
              "SPECIAL_H fast-only negative control");

        uint32_t fast_bad_rows = 0u, slow_bad_rows = 0u, nan_bad = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if (h_slow[size_t(m) * Nmid + 7u] != 0x0000u) ++slow_bad_rows;
            if (h_fast[size_t(m) * Nmid + 7u] != 0x0000u) ++fast_bad_rows;
            if (h_slow[size_t(m) * Nmid + 4u] != 0x7FC0u) ++nan_bad;
        }
        check(slow_bad_rows == 0u, "SPECIAL_H sc=0 nib=0x99 slow == 0x0000");
        check(fast_bad_rows == M,
              "CAL_SPECIAL_NEG: fast-only sc=0 nib=0x99 fails 64/64 rows (0x4380)");
        check(nan_bad == 0u, "SPECIAL_H sc=255 -> canonical NaN 0x7FC0");
        check(mx::dequant_weight_bf16_slow(0x9u, 0u) == 0x8020u &&
                  mx::scale_pair_fast(mx::e2m1_pair_bf16_bits(0x99u), 0u) ==
                      0x7F807F80u,
              "sc=0 nib=0x99 slow=0x8020 vs fast=0x7F807F80");
        check(mx::sub_ftz_rows_ok(64u, 0u) && mx::sub_ftz_rows_ok(64u, 64u) &&
                  !mx::sub_ftz_rows_ok(64u, 1u) &&
                  !mx::sub_ftz_rows_ok(64u, 63u),
              "sub_ftz_rows_ok rejects partial mixed rows");
        std::printf(
            "CAL_SPECIAL_NEG sc99_slow_w=0x%04x fast_w=0x%08x slow_h=0x%04x "
            "fast_h=0x%04x fast_bad_rows=%u/%u neg_sc0_bad=%u\n",
            mx::dequant_weight_bf16_slow(0x9u, 0u),
            mx::scale_pair_fast(mx::e2m1_pair_bf16_bits(0x99u), 0u),
            h_slow[7u], h_fast[7u], fast_bad_rows, M, slow_bad_rows);
    }

    // 3) SPECIAL_Y: W2 NaN/Inf guard + ignore-guard negative control.
    {
        const uint32_t M = 64u, Kin = 128u, Nmid = 64u, Nout = 64u;
        const uint32_t mbytes = mx::tile_nz_word_bytes(M, Nmid);
        std::vector<uint16_t> x(size_t(M) * Kin);
        std::vector<mx::GgufMxfp4Block> w1(size_t(Nmid) * (Kin / 32u));
        std::vector<mx::GgufMxfp4Block> w2(size_t(Nout) * (Nmid / 32u));
        mx::fill_special_x(x.data(), M, Kin, 0x3333ull);
        mx::fill_special_gguf_w1_clean(w1.data(), Nmid, Kin, 0x3334ull);
        mx::fill_special_gguf_w2_guard(w2.data(), Nout, Nmid, 0x3335ull);
        check(mx::gguf_has_nan_scale(w2.data(), w2.size()) &&
                  !mx::gguf_scales_all_finite(w2.data(), w2.size()),
              "SPECIAL_Y W2 detects NaN/non-finite scale");

        std::vector<uint16_t> h_bf16(size_t(M) * Nmid);
        std::vector<uint32_t> mask(mbytes / 4u, 0u);
        check(mx::simulate_gguf_w1_fused_cpu(x.data(), w1.data(), M, Nmid, Kin,
                                             h_bf16.data(), mask.data(), mbytes),
              "SPECIAL_Y W1");
        std::vector<float> y_ok(size_t(M) * Nout);
        std::vector<float> y_bug(size_t(M) * Nout);
        mx::SimW2Stats st_ok{}, st_bug{};
        check(mx::simulate_gguf_w2_skip_cpu(h_bf16.data(), w2.data(), M, Nout,
                                            Nmid, mask.data(), mbytes,
                                            y_ok.data(), false, &st_ok),
              "SPECIAL_Y W2 guarded");
        check(mx::simulate_gguf_w2_skip_cpu(h_bf16.data(), w2.data(), M, Nout,
                                            Nmid, mask.data(), mbytes,
                                            y_bug.data(), true, &st_bug),
              "SPECIAL_Y W2 ignore-guard negative control");
        check(st_ok.skipped_zero_blocks == 0u && st_ok.forced_zero_blocks > 0u,
              "SPECIAL_Y disables skip on non-finite W2");
        check(st_bug.skipped_zero_blocks > 0u,
              "SPECIAL_Y negative control actually skips guard block");
        uint32_t guard_nan_ok = 0u, guard_nan_bug = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 16u; n < 64u; ++n) {
                if (mx::is_nan_f32(y_ok[size_t(m) * Nout + n])) ++guard_nan_ok;
                if (mx::is_nan_f32(y_bug[size_t(m) * Nout + n])) ++guard_nan_bug;
            }
        }
        check(guard_nan_ok == M * 48u && guard_nan_bug < M * 48u,
              "SPECIAL_Y guard preserves NaN and ignore-guard drops NaN");
        bool zpair = false;
        check(mx::sc01_y_pair_ok(mx::f32_to_bits(y_ok[0]),
                                mx::f32_to_bits(y_ok[1]), zpair) &&
                  !zpair,
              "SPECIAL_Y normal sc=0/1 ratio exact 2x");
    }

    // 4) Structured skip fixture parity (Arm A == Arm B with skipped blocks > 0).
    {
        const uint32_t M = 64u, Kin = 128u, Nmid = 256u, Nout = 64u;
        const uint32_t mbytes = mx::tile_nz_word_bytes(M, Nmid);
        std::vector<uint16_t> x(size_t(M) * Kin);
        std::vector<mx::GgufMxfp4Block> w1(size_t(Nmid) * (Kin / 32u));
        std::vector<mx::GgufMxfp4Block> w2(size_t(Nout) * (Nmid / 32u));
        mx::fill_timing_x(x.data(), M, Kin, 0x4444ull);
        mx::fill_timing_gguf_w1(w1.data(), Nmid, Kin, mx::SparsityMode::Struct75,
                                0x4445ull);
        mx::fill_timing_gguf_w2(w2.data(), Nout, Nmid, 0x4446ull);
        std::vector<uint16_t> hb(size_t(M) * Nmid), w2_bf16(size_t(Nout) * Nmid);
        std::vector<uint32_t> mask(mbytes / 4u, 0u);
        std::vector<float> ya(size_t(M) * Nout), yb(size_t(M) * Nout);
        mx::ref_dequant_gguf_bf16(w2.data(), Nout, Nmid, w2_bf16.data());
        check(mx::simulate_gguf_w1_fused_cpu(x.data(), w1.data(), M, Nmid, Kin,
                                             hb.data(), mask.data(), mbytes),
              "Struct75 W1");
        check(mx::simulate_bf16_gemm_cpu(hb.data(), w2_bf16.data(), M, Nout,
                                         Nmid, ya.data()),
              "Struct75 Arm A W2");
        mx::SimW2Stats st{};
        check(mx::simulate_gguf_w2_skip_cpu(hb.data(), w2.data(), M, Nout, Nmid,
                                            mask.data(), mbytes, yb.data(),
                                            false, &st),
              "Struct75 Arm B W2");
        check(st.skipped_zero_blocks > 0u, "Struct75 actually skips zero blocks");
        bool eq = true;
        for (size_t i = 0u; i < ya.size(); ++i)
            if (mx::f32_to_bits(ya[i]) != mx::f32_to_bits(yb[i])) eq = false;
        check(eq, "Struct75 skipped W2 bit-exact vs Arm A");

        // Negative control: zeroing a nonzero mask byte breaks parity.
        auto bad_mask = mask;
        std::memset(bad_mask.data(), 0, mbytes);
        std::vector<float> ybad(size_t(M) * Nout);
        check(mx::simulate_gguf_w2_skip_cpu(hb.data(), w2.data(), M, Nout, Nmid,
                                            bad_mask.data(), mbytes, ybad.data(),
                                            false, nullptr),
              "corrupted mask run");
        bool diff = false;
        for (size_t i = 0u; i < ya.size(); ++i)
            if (mx::f32_to_bits(ya[i]) != mx::f32_to_bits(ybad[i])) diff = true;
        check(diff, "negative control: corrupted mask breaks W2 parity");
    }

    // 5) Fragment duplication check + launch validators + CLI + budget.
    {
        float acc[32][8]{};
        uint16_t a[32][16]{}, b[32][16]{};
        a[16][0] = 0x3F80u;  // break wave32 duplication
        check(!mx::wmma_wave_step_ref(acc, a, b),
              "wmma_wave_step_ref rejects unduplicated fragment");

        check(mx::tile_nz_required_bytes(64u, 7232u) == 226u &&
                  mx::tile_nz_word_bytes(64u, 7232u) == 228u,
              "word-rounded mask bytes for Nmid%128==64");
        alignas(16) uint8_t dummy[256]{};
        check(mx::w1_fused_launch_error(dummy, dummy, dummy, dummy, 64u, 7232u,
                                        128u, 226u) == mx::kErrMaskTooSmall,
              "w1 launch rejects unrounded 226B mask");
        check(mx::w1_fused_launch_error(dummy, dummy, dummy, dummy, 64u, 7232u,
                                        128u, 228u) == mx::kOk,
              "w1 launch accepts word-rounded 228B mask");
        check(mx::dequant_launch_error(dummy + 1, dummy, 64u, 128u) ==
                  mx::kErrMisaligned,
              "dequant launch rejects unaligned blocks");
        check(mx::w2_skip_launch_error(nullptr, dummy, dummy, dummy, 64u, 64u,
                                       128u, 256u) == mx::kErrNull,
              "w2 launch rejects null");

        unsigned out = 0u;
        check(mx::parse_u32_strict("10", 1u, 1000u, out) && out == 10u,
              "parse_u32_strict valid");
        check(!mx::parse_u32_strict("0", 1u, 1000u, out), "reject below lo");
        check(!mx::parse_u32_strict("1001", 1u, 1000u, out), "reject above hi");
        check(!mx::parse_u32_strict("9", 1u, 8u, out), "reject hi<9 digit");
        check(!mx::parse_u32_strict("-1", 0u, 10u, out), "reject sign");
        check(!mx::parse_u32_strict("1a", 0u, 10u, out), "reject suffix");
        check(!mx::parse_u32_strict("", 0u, 10u, out), "reject empty");
        check(mx::sat_add_u32(0xFFFFFFFFu, 1u) == 0xFFFFFFFFu,
              "sat_add_u32 saturates");
        check(mx::kTotalBoundBytes < mx::kMemoryCapBytes,
              "total bound < 240 MiB");
        std::printf("SIZE_BUDGET gpu_bound_mib=%.3f host_bound_mib=%.3f "
                    "total_bound_mib=%.3f cap_mib=%.3f\n",
                    double(mx::kGpuBoundBytes) / double(mx::kMiB),
                    double(mx::kHostBoundBytes) / double(mx::kMiB),
                    double(mx::kTotalBoundBytes) / double(mx::kMiB),
                    double(mx::kMemoryCapBytes) / double(mx::kMiB));
    }

    // 6) relu2 strict properties.
    check(mx::relu2_to_bf16_bits(-1.0f) == 0x0000u &&
              mx::relu2_to_bf16_bits(-0.0f) == 0x0000u &&
              mx::relu2_to_bf16_bits(std::numeric_limits<float>::quiet_NaN()) ==
                  0x7FC0u &&
              mx::relu2_to_bf16_bits(1000.0f) == 0x4380u,
          "relu2 negative/zero/NaN/saturation bits");
}

void test_qs8_loader_all_alignments() {
    // Every tensor base alignment 0..15, row stride G in both aligned and
    // unaligned families, both halves, every block including the final one.
    // Allocation ends exactly at the final block so ASan/UBSan catch any
    // pre-block, cross-block, or tensor-end read.
    const uint32_t N = 3u;
    const uint32_t Gs[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 48u, 224u};
    uint32_t align_mask = 0u;
    uint64_t checked = 0u;
    uint32_t bad = 0u;
    uint64_t oracle_checked = 0u;
    uint32_t oracle_bad = 0u;
    for (uint32_t G : Gs) {
        const size_t total = size_t(N) * G * sizeof(mx::GgufMxfp4Block);
        for (uint32_t pad = 0u; pad < 16u; ++pad) {
            std::vector<uint8_t> storage(pad + total);
            const mx::GgufMxfp4Block* blocks =
                reinterpret_cast<const mx::GgufMxfp4Block*>(storage.data() +
                                                            pad);
            align_mask |= 1u << (reinterpret_cast<uintptr_t>(blocks) & 15u);
            uint64_t s = 0xD450000000000000ull + uint64_t(G) * 0x100u + pad;
            for (size_t i = 0u; i < total; ++i)
                storage[pad + i] =
                    static_cast<uint8_t>(mx::splitmix64(s) & 0xFFu);
            for (uint32_t n = 0u; n < N; ++n) {
                const mx::GgufMxfp4Block* row = blocks + size_t(n) * G;
                for (uint32_t b = 0u; b < G; ++b) {
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        const mx::GgufQs8 got =
                            mx::gguf_load_qs8_half(row, b, half);
                        uint8_t gotb[8];
                        std::memcpy(gotb, &got, 8u);
                        if (std::memcmp(gotb, row[b].qs + half * 8u, 8u) !=
                            0u)
                            ++bad;
                        ++checked;
                    }

                    // Integrated loader -> split-half decode -> independent
                    // double-precision oracle for all 32 block elements.
                    const mx::GgufMxfp4Block& blk = row[b];
                    const uint32_t sc = blk.e;
                    const bool use_slow = mx::scale_is_slow(sc);
                    uint16_t got_w[32];
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        const mx::GgufQs8 q =
                            mx::gguf_load_qs8_half(row, b, half);
                        uint8_t qs8[8];
                        std::memcpy(qs8, &q, 8u);
                        for (uint32_t kh = 0u; kh < 2u; ++kh) {
                            uint32_t pairs[4]{};
                            mx::decode_gguf_qs_half(qs8, sc, kh != 0u,
                                                    use_slow, pairs);
                            for (uint32_t p = 0u; p < 4u; ++p) {
                                const uint32_t dst =
                                    (kh ? 16u : 0u) + half * 8u + 2u * p;
                                got_w[dst] =
                                    static_cast<uint16_t>(pairs[p] & 0xFFFFu);
                                got_w[dst + 1u] =
                                    static_cast<uint16_t>(pairs[p] >> 16u);
                            }
                        }
                    }
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint16_t w_lo = ref_bf16_weight(
                            blk.qs[j] & 0x0Fu, sc);
                        const uint16_t w_hi = ref_bf16_weight(
                            blk.qs[j] >> 4u, sc);
                        if (got_w[j] != w_lo || got_w[j + 16u] != w_hi)
                            ++oracle_bad;
                        oracle_checked += 2u;
                    }
                }
            }
        }
    }
    const bool align_ok = align_mask == 0xFFFFu;
    std::printf("ALIGN_LOADER checked=%llu alignments=%u bad=%u verdict=%s\n",
                static_cast<unsigned long long>(checked),
                static_cast<unsigned>(__builtin_popcount(align_mask)), bad,
                (bad == 0u && align_ok) ? "PASS" : "FAIL");
    std::printf("ALIGN_ORACLE checked=%llu bad=%u verdict=%s\n",
                static_cast<unsigned long long>(oracle_checked), oracle_bad,
                (oracle_bad == 0u && align_ok) ? "PASS" : "FAIL");
    check(bad == 0u, "host qs8 byte identity all alignments incl final blocks");
    check(oracle_bad == 0u,
          "integrated loader/decode matches independent oracle all alignments");
    check(align_ok, "all 16 tensor base alignments exercised");
}

}  // namespace

int main(int argc, char** argv) {
    test_gguf_manifest_valid_and_all_types();
    test_gguf_manifest_rejections();
    test_manifest_hardening();
    test_j61_regressions();
    test_qs8_loader_all_alignments();
    test_decode_and_split_half_negative_control();
    test_exact_special_and_skip_pipelines();

    if (argc == 3 && std::strcmp(argv[1], "--verify-headers") == 0) {
        check(verify_real_headers_dir(argv[2]),
              "real read-only GGUF headers validation");
    } else if (argc != 1) {
        std::fprintf(stderr, "Usage: %s [--verify-headers <dir>]\n", argv[0]);
        return 2;
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "HOST_TESTS_FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("HOST_TESTS_PASS failures=0\n");
    return 0;
}
