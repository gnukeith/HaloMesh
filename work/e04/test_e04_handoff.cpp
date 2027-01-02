// E04 independent red/green test for the offline GGUF handoff.
// Host C++ only: synthetic fixtures always, head-only real header slices when
// --headers <dir> is given. Compiles unchanged against the D65 and the E04
// manifest header, so the same binary source is the red and the green run.
//
// Every laundering case must be REJECTED by strict admission. On D65 the
// laundered inputs are admitted (red); on E04 they are rejected (green).
#include "obl_gguf_manifest.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace gg = halomesh::obl::gguf;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "E04_FAIL: %s\n", what);
        ++g_failures;
    }
}

void verdict(const char* name, bool admitted, bool want_reject,
             gg::Error error, const std::string& detail) {
    const bool as_wanted = want_reject ? !admitted : admitted;
    std::printf("E04_CASE %-28s admitted=%d want=%s verdict=%s err=%s detail=%s\n",
                name, admitted ? 1 : 0, want_reject ? "reject" : "admit",
                as_wanted ? "ok" : "MISMATCH", gg::error_name(error),
                detail.c_str());
}

// --------------------------------------------------------------------------
// Minimal GGUF v3 writer, independent of the manifest parser.
// --------------------------------------------------------------------------
struct Buf {
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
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
    void preamble(uint64_t n_tensors, uint64_t n_kvs) {
        u32(gg::kGgufMagic);
        u32(gg::kGgufVersion);
        u64(n_tensors);
        u64(n_kvs);
    }
    void kv_str(std::string_view k, std::string_view v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::String));
        str(v);
    }
    void kv_u32(std::string_view k, uint32_t v) {
        str(k);
        u32(static_cast<uint32_t>(gg::GgufValueType::Uint32));
        u32(v);
    }
    void tensor(std::string_view name, const std::vector<uint64_t>& dims,
                uint32_t dtype, uint64_t off) {
        str(name);
        u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) u64(d);
        u32(dtype);
        u64(off);
    }
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); }

// Synthetic projector header pinned to the published mmproj contract with an
// explicit general.alignment, exactly kExpectedMmprojDataOffset header bytes,
// and trailing slack so one tensor offset can move without leaving the file.
struct MmprojFixture {
    std::vector<uint8_t> bytes;
    uint64_t file_size = 0ull;
    uint64_t last_tensor_offset = 0ull;
};

bool build_mmproj(MmprojFixture& out, uint32_t alignment) {
    Buf meta;
    meta.kv_str("general.architecture", "clip");
    meta.kv_u32("general.alignment", alignment);

    Buf tinfo;
    uint64_t off = 0ull;
    const uint64_t bf16_elems = gg::kExpectedMmprojBf16Bytes / 2ull;
    const uint64_t bf16_base = (bf16_elems / gg::kExpectedMmprojBf16) & ~31ull;
    const uint64_t bf16_rem = bf16_elems - bf16_base * gg::kExpectedMmprojBf16;
    for (uint32_t i = 0u; i < gg::kExpectedMmprojBf16; ++i) {
        const uint64_t e = (i + 1u == gg::kExpectedMmprojBf16)
                               ? (bf16_base + bf16_rem) : bf16_base;
        tinfo.tensor("v.bf16." + std::to_string(i), {e},
                     static_cast<uint32_t>(gg::GgmlType::BF16), off);
        off = align_up(off + e * 2ull, alignment);
    }
    const uint64_t f32_elems = gg::kExpectedMmprojF32Bytes / 4ull;
    const uint64_t f32_base = (f32_elems / gg::kExpectedMmprojF32) & ~31ull;
    const uint64_t f32_rem = f32_elems - f32_base * gg::kExpectedMmprojF32;
    for (uint32_t i = 0u; i < gg::kExpectedMmprojF32; ++i) {
        const uint64_t e =
            (i + 1u == gg::kExpectedMmprojF32) ? (f32_base + f32_rem) : f32_base;
        tinfo.tensor("v.f32." + std::to_string(i), {e},
                     static_cast<uint32_t>(gg::GgmlType::F32), off);
        if (i + 1u == gg::kExpectedMmprojF32) out.last_tensor_offset = off;
        off = align_up(off + e * 4ull, alignment);
    }

    const uint64_t target = gg::kExpectedMmprojDataOffset;
    const uint64_t fixed = 24ull + meta.b.size() + tinfo.b.size();
    const uint64_t filler_overhead = 8ull + 4ull + 4ull + 8ull;
    if (fixed + filler_overhead > target) return false;
    const uint64_t payload = target - fixed - filler_overhead;
    Buf fillers;
    fillers.str("pad0");
    fillers.u32(static_cast<uint32_t>(gg::GgufValueType::String));
    fillers.u64(payload);
    fillers.b.insert(fillers.b.end(), static_cast<size_t>(payload),
                     static_cast<uint8_t>('p'));

    Buf g;
    g.preamble(gg::kExpectedMmprojTensors, 3ull);
    g.b.insert(g.b.end(), meta.b.begin(), meta.b.end());
    g.b.insert(g.b.end(), fillers.b.begin(), fillers.b.end());
    g.b.insert(g.b.end(), tinfo.b.begin(), tinfo.b.end());
    if (g.b.size() != target) return false;
    out.bytes = std::move(g.b);
    out.file_size = target + off + 4096ull;
    return true;
}

gg::ValidationResult parse_mmproj(const MmprojFixture& f) {
    return gg::parse_and_validate_shard(f.bytes.data(), f.bytes.size(),
                                        f.file_size);
}

size_t last_tensor_index(const gg::ShardSummary& s) {
    return s.tensors.empty() ? 0u : s.tensors.size() - 1u;
}

void synthetic_cases() {
    // Control: an unmutated projector admits on both manifests.
    for (uint32_t alignment : {32u, 64u}) {
        MmprojFixture f;
        check(build_mmproj(f, alignment), "build synthetic projector");
        const auto base = parse_mmproj(f);
        check(base.ok(), "synthetic projector parses");
        if (!base.ok()) continue;
        const auto res = gg::validate_obl_mmproj_shard(base.shard, false);
        check(res.ok(), "control: unmutated projector admits");
        verdict(alignment == 32u ? "ctrl_mmproj_align32" : "ctrl_mmproj_align64",
                res.ok(), false, res.error, res.detail);
    }

    // Case 1: alignment 64 -> 32 on the caller-visible summary only.
    {
        MmprojFixture f;
        check(build_mmproj(f, 64u), "build align64 projector");
        auto r = parse_mmproj(f);
        check(r.ok(), "align64 projector parses");
        if (r.ok()) {
            gg::ShardSummary laundered = r.shard;
            laundered.alignment = 32u;
            const auto res = gg::validate_obl_mmproj_shard(laundered, false);
            check(!res.ok(), "alignment 64->32 flip must be rejected");
            verdict("launder_alignment_flip", res.ok(), true, res.error,
                    res.detail);
        }
    }

    // Case 2: move one non-routed tensor offset into the trailing slack.
    {
        MmprojFixture f;
        check(build_mmproj(f, 32u), "build align32 projector");
        auto r = parse_mmproj(f);
        check(r.ok(), "align32 projector parses");
        if (r.ok()) {
            gg::ShardSummary laundered = r.shard;
            const size_t i = last_tensor_index(laundered);
            laundered.tensors[i].rel_offset += 32ull;
            const auto res = gg::validate_obl_mmproj_shard(laundered, false);
            check(!res.ok(), "moved tensor offset must be rejected");
            verdict("launder_offset_move", res.ok(), true, res.error,
                    res.detail);
        }
    }

    // Case 3: alignment flip plus offset move.
    {
        MmprojFixture f;
        check(build_mmproj(f, 64u), "build align64 projector for move");
        auto r = parse_mmproj(f);
        check(r.ok(), "align64 projector parses for move");
        if (r.ok()) {
            gg::ShardSummary laundered = r.shard;
            laundered.alignment = 32u;
            const size_t i = last_tensor_index(laundered);
            laundered.tensors[i].rel_offset += 32ull;
            const auto res = gg::validate_obl_mmproj_shard(laundered, false);
            check(!res.ok(), "alignment flip plus offset move must be rejected");
            verdict("launder_align_and_offset", res.ok(), true, res.error,
                    res.detail);
        }
    }

    // Control: a buffer longer than the header must still admit, so sealing
    // and re-parsing depend only on the consumed header bytes.
    {
        MmprojFixture f;
        check(build_mmproj(f, 32u), "build projector with trailing bytes");
        std::vector<uint8_t> padded = f.bytes;
        padded.insert(padded.end(), 4096u, static_cast<uint8_t>(0xA5u));
        const auto r = gg::parse_and_validate_shard(padded.data(),
                                                    padded.size(),
                                                    f.file_size);
        check(r.ok(), "projector with trailing buffer bytes parses");
        if (r.ok()) {
            const auto res = gg::validate_obl_mmproj_shard(r.shard, false);
            check(res.ok(), "control: trailing buffer bytes still admit");
            verdict("ctrl_trailing_buffer_bytes", res.ok(), false, res.error,
                    res.detail);
        }
    }

    // Case 4: caller-built summary without parser provenance must fail closed.
    {
        MmprojFixture f;
        check(build_mmproj(f, 32u), "build projector for provenance case");
        auto r = parse_mmproj(f);
        check(r.ok(), "projector parses for provenance case");
        if (r.ok()) {
            gg::ShardSummary raw;
            raw.alignment = r.shard.alignment;
            raw.header_end = r.shard.header_end;
            raw.data_offset = r.shard.data_offset;
            raw.file_size = r.shard.file_size;
            raw.metadata_kv_count = r.shard.metadata_kv_count;
            raw.payload_bytes = r.shard.payload_bytes;
            raw.has_general_architecture = r.shard.has_general_architecture;
            raw.general_architecture = r.shard.general_architecture;
            raw.count_bf16 = r.shard.count_bf16;
            raw.count_f32 = r.shard.count_f32;
            raw.count_mxfp4 = r.shard.count_mxfp4;
            raw.bytes_bf16 = r.shard.bytes_bf16;
            raw.bytes_f32 = r.shard.bytes_f32;
            raw.bytes_mxfp4 = r.shard.bytes_mxfp4;
            raw.tensors = r.shard.tensors;
            const auto res = gg::validate_obl_mmproj_shard(raw, false);
            check(res.error == gg::Error::BadShardMetadata,
                  "caller-built summary fails closed");
            verdict("caller_built_summary", res.ok(), true, res.error,
                    res.detail);
        }
    }
}

// --------------------------------------------------------------------------
// Head-only real header slices.
// --------------------------------------------------------------------------
bool read_slice(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(
        f.read(reinterpret_cast<char*>(out.data()), sz));
}

// Byte position of a 3-D tensor's relative-offset field, located from its
// length-prefixed name. Cross-checked against the parser's own rel_offset.
bool find_offset_field(const std::vector<uint8_t>& buf,
                       const std::string& name, size_t& out_pos) {
    std::vector<uint8_t> needle;
    const uint64_t n = name.size();
    for (uint32_t i = 0u; i < 8u; ++i)
        needle.push_back(static_cast<uint8_t>((n >> (8u * i)) & 0xFFu));
    needle.insert(needle.end(), name.begin(), name.end());
    size_t hit = 0u;
    uint32_t hits = 0u;
    for (size_t i = 0u; i + needle.size() <= buf.size(); ++i) {
        if (std::memcmp(buf.data() + i, needle.data(), needle.size()) == 0u) {
            hit = i;
            ++hits;
        }
    }
    if (hits != 1u) return false;
    out_pos = hit + needle.size() + 4u + 3u * 8u + 4u;
    return out_pos + 8u <= buf.size();
}

bool read_u64_at(const std::vector<uint8_t>& buf, size_t pos, uint64_t& out) {
    if (pos + 8u > buf.size()) return false;
    out = 0ull;
    for (uint32_t i = 0u; i < 8u; ++i)
        out |= static_cast<uint64_t>(buf[pos + i]) << (8u * i);
    return true;
}

void real_header_cases(const std::string& dir) {
    static const uint64_t kTextSizes[6] = {
        44940179680ull, 44920997088ull, 44920997056ull,
        44920997088ull, 44949424480ull, 23927936064ull,
    };
    std::vector<std::vector<uint8_t>> raw(6);
    std::vector<gg::ShardSummary> shards;
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (!read_slice(dir + "/" + std::to_string(i), raw[i])) {
            std::fprintf(stderr, "E04_HDR_READ_FAIL %u\n", i);
            ++g_failures;
            return;
        }
        const auto r = gg::parse_and_validate_shard(raw[i].data(),
                                                    raw[i].size(),
                                                    kTextSizes[i]);
        if (!r.ok()) {
            std::fprintf(stderr, "E04_HDR_PARSE_FAIL %u %s\n", i,
                         gg::error_name(r.error));
            ++g_failures;
            return;
        }
        shards.push_back(r.shard);
    }
    const auto base_res = gg::validate_obl_text_manifest(shards, true, true);
    check(base_res.ok(), "control: real head-only headers admit");
    verdict("ctrl_real_headers", base_res.ok(), false, base_res.error,
            base_res.detail);

    // Pick two same-kind routed slabs in shard 1 that sit on their pins.
    size_t ia = 0u, ib = 0u;
    bool found = false;
    for (size_t i = 0u; i < shards[1].tensors.size() && !found; ++i) {
        for (size_t j = i + 1u; j < shards[1].tensors.size() && !found; ++j) {
            const auto& ta = shards[1].tensors[i];
            const auto& tb = shards[1].tensors[j];
            if (!gg::has_routed_slab_suffix(ta.name) ||
                !gg::has_routed_slab_suffix(tb.name)) continue;
            if (ta.type != gg::GgmlType::MXFP4 || tb.type != gg::GgmlType::MXFP4)
                continue;
            if (ta.dims != tb.dims) continue;
            gg::RoutedSlabName sa{}, sb{};
            if (!gg::parse_routed_slab_name(ta.name, sa) ||
                !gg::parse_routed_slab_name(tb.name, sb)) continue;
            if (sa.kind != sb.kind) continue;
            uint32_t shard_a = 0u, shard_b = 0u;
            uint64_t off_a = 0ull, off_b = 0ull;
            if (!gg::expected_routed_slab_pin(sa.layer, sa.kind, shard_a,
                                              off_a) ||
                !gg::expected_routed_slab_pin(sb.layer, sb.kind, shard_b,
                                              off_b)) continue;
            if (shard_a != 1u || shard_b != 1u) continue;
            if (off_a != ta.rel_offset || off_b != tb.rel_offset) continue;
            ia = i;
            ib = j;
            found = true;
        }
    }
    check(found, "real header: two pinned same-kind slabs located");
    if (!found) return;

    const std::string name_a = shards[1].tensors[ia].name;
    const std::string name_b = shards[1].tensors[ib].name;
    size_t pos_a = 0u, pos_b = 0u;
    uint64_t off_a = 0ull, off_b = 0ull;
    check(find_offset_field(raw[1], name_a, pos_a) &&
              find_offset_field(raw[1], name_b, pos_b) &&
              read_u64_at(raw[1], pos_a, off_a) &&
              read_u64_at(raw[1], pos_b, off_b) &&
              off_a == shards[1].tensors[ia].rel_offset &&
              off_b == shards[1].tensors[ib].rel_offset,
          "real header: offset fields located and match the parser");

    std::vector<uint8_t> mutated = raw[1];
    for (uint32_t i = 0u; i < 8u; ++i)
        std::swap(mutated[pos_a + i], mutated[pos_b + i]);

    const auto strict_mutated = gg::parse_and_validate_shard(
        mutated.data(), mutated.size(), kTextSizes[1]);
    check(strict_mutated.error == gg::Error::RoutedIdentityMismatch,
          "control: byte-swapped header fails strict parse");
    verdict("ctrl_byte_swap_strict_parse", strict_mutated.ok(), true,
            strict_mutated.error, strict_mutated.detail);

    gg::ParseOptions relaxed;
    relaxed.enforce_routed_slab_identity = false;
    const auto relaxed_mutated = gg::parse_and_validate_shard(
        mutated.data(), mutated.size(), kTextSizes[1], relaxed);
    check(relaxed_mutated.ok(), "control: relaxed parse accepts byte swap");
    if (!relaxed_mutated.ok()) return;

    size_t ra = 0u, rb = 0u;
    for (size_t i = 0u; i < relaxed_mutated.shard.tensors.size(); ++i) {
        if (relaxed_mutated.shard.tensors[i].name == name_a) ra = i;
        if (relaxed_mutated.shard.tensors[i].name == name_b) rb = i;
    }
    check(relaxed_mutated.shard.tensors[ra].rel_offset == off_b &&
              relaxed_mutated.shard.tensors[rb].rel_offset == off_a,
          "control: relaxed summary carries the swapped offsets");

    // Case 5: repair the relaxed summary by restoring the pinned offsets.
    {
        auto laundered = shards;
        laundered[1] = relaxed_mutated.shard;
        std::swap(laundered[1].tensors[ra].rel_offset,
                  laundered[1].tensors[rb].rel_offset);
        const auto res = gg::validate_obl_text_manifest(laundered, true, true);
        check(!res.ok(), "relaxed source with repaired offsets must reject");
        verdict("launder_real_offset_repair", res.ok(), true, res.error,
                res.detail);
    }

    // Case 6: repair the relaxed summary by re-pairing the names instead.
    {
        auto laundered = shards;
        laundered[1] = relaxed_mutated.shard;
        std::swap(laundered[1].tensors[ra].name,
                  laundered[1].tensors[rb].name);
        const auto res = gg::validate_obl_text_manifest(laundered, true, true);
        check(!res.ok(), "relaxed source with repaired names must reject");
        verdict("launder_real_name_repair", res.ok(), true, res.error,
                res.detail);
    }
}

}  // namespace

int main(int argc, char** argv) {
    synthetic_cases();
    if (argc == 3 && std::strcmp(argv[1], "--headers") == 0) {
        real_header_cases(argv[2]);
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--headers <dir>]\n", argv[0]);
        return 2;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "E04_TESTS_FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("E04_TESTS_PASS failures=0\n");
    return 0;
}
