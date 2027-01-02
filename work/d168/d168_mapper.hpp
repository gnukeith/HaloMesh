// D168: streaming byte-invertible mapper from published routed W2 (linear
// row-major nibbles + linear E8M0 scales) to A139 HMNL v1 panels.
// Host-only C++20; no device code, no external dependencies, no weight payloads.
#ifndef D168_MAPPER_HPP
#define D168_MAPPER_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace hm_d168 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr u32 kMagic = 0x4c4e4d48u;  // LE bytes 'H','M','N','L'
static constexpr u16 kVersion = 1;
static constexpr u16 kHdrBytes = 128;
static constexpr u16 kAlignBytes = 128;
static constexpr u32 kA139GMax = 75;
static constexpr u32 kMaxNA139 = 1000000;
static constexpr u32 kMaxG = 1000000;
static constexpr u32 kMaxRanks = 8;         // M loader accepts 1..8 ranks

struct Geometry {
    u64 scale_stride = 0;
    u64 col_bytes = 0;
    u64 col_stride = 0;
    u64 block_stride = 0;
    u64 body_bytes = 0;
};

inline bool add_ok(u64 a, u64 b, u64 *out = nullptr) {
    if (a > std::numeric_limits<u64>::max() - b) return false;
    if (out) *out = a + b;
    return true;
}

inline bool mul_ok(u64 a, u64 b, u64 *out = nullptr) {
    if (a != 0 && b > std::numeric_limits<u64>::max() / a) return false;
    if (out) *out = a * b;
    return true;
}

inline u64 roundup128(u64 x) {
    return ((x + 127u) / 128u) * 128u;
}

// HMNL v1 geometry. Sections are padded to 128 bytes; 32 nibble columns each
// store pairs of rows (low nibble = even row, high nibble = odd row).
inline bool compute_geometry(u32 N, u32 G, Geometry &q, std::string &err) {
    if (N == 0 || N > kMaxNA139) { err = "bad_N"; return false; }
    if (G == 0 || G > kMaxG) { err = "bad_G"; return false; }
    q.scale_stride = roundup128(u64(N));
    q.col_bytes = (u64(N) + 1u) / 2u;
    q.col_stride = roundup128(q.col_bytes);
    u64 cols_bytes = 0, block = 0, body = 0;
    if (!mul_ok(q.col_stride, 32u, &cols_bytes) ||
        !add_ok(q.scale_stride, cols_bytes, &block) ||
        !mul_ok(u64(G), block, &body)) {
        err = "geometry_overflow";
        return false;
    }
    q.block_stride = block;
    q.body_bytes = body;
    return true;
}

inline bool panel_record_bytes(u32 N, u32 G, u64 &bytes, std::string &err) {
    Geometry q;
    if (!compute_geometry(N, G, q, err)) return false;
    if (!add_ok(128u, q.body_bytes, &bytes)) { err = "record_overflow"; return false; }
    return true;
}

// Published routed W2 and linear scale view for one expert. Sizes must match
// exactly N*G*16 and N*G bytes; all bytes (including scale 0/255 and K-tail
// nibbles) are treated as opaque payload bytes.
struct NativeView {
    const u8 *weight = nullptr;
    const u8 *scale = nullptr;
    u64 weight_bytes = 0;
    u64 scale_bytes = 0;
    u32 N = 0;
    u32 G_total = 0;
};

struct MutableNativeView {
    u8 *weight = nullptr;
    u8 *scale = nullptr;
    u64 weight_bytes = 0;
    u64 scale_bytes = 0;
    u32 N = 0;
    u32 G_total = 0;
};

inline bool native_sizes(u32 N, u32 G_total, u64 &wb, u64 &sb, std::string &err) {
    if (N == 0 || N > kMaxNA139) { err = "bad_N"; return false; }
    if (G_total == 0 || G_total > kMaxG) { err = "bad_G"; return false; }
    if (!mul_ok(u64(N), u64(G_total), &sb)) { err = "native_overflow"; return false; }
    if (!mul_ok(sb, 16u, &wb)) { err = "native_overflow"; return false; }
    return true;
}

// Contiguous group-range shard of one expert's K dimension. Production
// 7168/32=224 groups on 3 ranks splits as 75,75,74 (K_live=2400,2400,2368).
struct ShardSpec {
    u32 rank = 0;
    u32 start_group = 0;
    u32 groups = 0;
    u32 k_live = 0;
};

inline bool split_k_groups(u32 total_k, u32 ranks, u32 g_max,
                           std::vector<ShardSpec> &out, std::string &err) {
    out.clear();
    if (total_k == 0) { err = "bad_total_k"; return false; }
    if (ranks == 0 || ranks > kMaxRanks) { err = "bad_ranks"; return false; }
    if (g_max == 0 || g_max > kMaxG) { err = "bad_g_max"; return false; }
    u64 tg64 = (u64(total_k) + 31u) / 32u;
    if (tg64 == 0 || tg64 > kMaxG) { err = "bad_total_groups"; return false; }
    u32 total_groups = u32(tg64);
    if (total_groups < ranks) { err = "shard_empty"; return false; }
    u32 base = total_groups / ranks;
    u32 rem = total_groups % ranks;
    u32 cursor = 0;
    for (u32 r = 0; r < ranks; ++r) {
        u32 g = base + (r < rem ? 1u : 0u);
        if (g == 0) { err = "shard_empty"; return false; }
        if (g > g_max) { err = "g_max_exceeded"; return false; }
        u64 start32 = u64(cursor) * 32u;
        if (start32 >= total_k) { err = "bad_partition"; return false; }
        u64 full = u64(g) * 32u;
        u64 rem_k = u64(total_k) - start32;
        u64 live = std::min(full, rem_k);
        u64 lo = u64(g - 1u) * 32u;
        if (live <= lo || live > full) { err = "bad_klive"; return false; }
        ShardSpec s{r, cursor, g, u32(live)};
        out.push_back(s);
        cursor += g;
    }
    if (cursor != total_groups) { out.clear(); err = "bad_partition"; return false; }
    return true;
}

// Little-endian field helpers (host x86_64 is little-endian; explicit byte
// order keeps the serialized header independent of host struct layout).
inline void put16(std::vector<u8> &b, size_t o, u16 v) {
    b[o] = u8(v); b[o + 1] = u8(v >> 8);
}
inline void put32(std::vector<u8> &b, size_t o, u32 v) {
    b[o] = u8(v); b[o + 1] = u8(v >> 8);
    b[o + 2] = u8(v >> 16); b[o + 3] = u8(v >> 24);
}
inline void put64(std::vector<u8> &b, size_t o, u64 v) {
    for (int i = 0; i < 8; ++i) b[o + size_t(i)] = u8(v >> (8 * i));
}
inline u16 get16(const u8 *p) {
    return u16(p[0]) | (u16(p[1]) << 8);
}
inline u32 get32(const u8 *p) {
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}
inline u64 get64(const u8 *p) {
    u64 v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | u64(p[i]);
    return v;
}

inline u32 crc32_hdr(const u8 *p, size_t n) {
    u32 c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}

inline u64 fnv64(const u8 *p, size_t n) {
    // Matches D145 HMNL v1 offset basis and prime exactly.
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline void fnv64_update(u64 &h, const u8 *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
}

// Validate an HMNL v1 record. Checks structural fields, CRC32, exact length,
// expected geometry/rank (when >=0), zero padding and, when deep=true, body
// FNV64. Does not interpret payload scales or nibbles.
inline bool validate_panel(const std::vector<u8> &buf, int expect_rank, int expect_N,
                           int expect_G, int expect_Klive, u32 g_max, bool deep,
                           std::string &err) {
    if (buf.size() < 128) { err = "short_header"; return false; }
    if (!(buf[0] == 'H' && buf[1] == 'M' && buf[2] == 'N' && buf[3] == 'L')) {
        err = "bad_magic"; return false;
    }
    const u8 *hdr = buf.data();
    if (get16(hdr + 4) != kVersion) { err = "bad_version"; return false; }
    if (get16(hdr + 6) != kHdrBytes || get16(hdr + 8) != kAlignBytes) {
        err = "bad_hdr_align"; return false;
    }
    if (get16(hdr + 10) != 0) { err = "bad_flags"; return false; }
    u32 rank = get16(hdr + 12);
    if (expect_rank >= 0 && rank != u32(expect_rank)) {
        err = "rank_mismatch"; return false;
    }
    if (get16(hdr + 14) != 0 || get32(hdr + 28) != 0) {
        err = "reserved_nonzero"; return false;
    }
    for (size_t i = 72; i < 120; ++i)
        if (buf[i] != 0) { err = "reserved_nonzero"; return false; }
    if (get32(hdr + 124) != 0) { err = "reserved_nonzero"; return false; }
    if (crc32_hdr(hdr, 120) != get32(hdr + 120)) {
        err = "header_crc"; return false;
    }
    u32 N = get32(hdr + 16), G = get32(hdr + 20), Klive = get32(hdr + 24);
    if (N == 0 || G == 0 || Klive == 0) { err = "bad_dims"; return false; }
    if (N > kMaxNA139 || G > kMaxG) { err = "dims_too_large"; return false; }
    if (u64(Klive) > u64(G) * 32u || u64(Klive) <= u64(G - 1u) * 32u) {
        err = "bad_klive"; return false;
    }
    if (G > g_max) { err = "g_max_exceeded"; return false; }
    Geometry q;
    std::string gerr;
    if (!compute_geometry(N, G, q, gerr)) { err = gerr; return false; }
    if (get64(hdr + 32) != q.body_bytes || get64(hdr + 40) != q.scale_stride ||
        get64(hdr + 48) != q.col_stride || get64(hdr + 56) != q.block_stride) {
        err = "bad_stride_fields"; return false;
    }
    u64 need = 0;
    if (!add_ok(128u, q.body_bytes, &need)) { err = "record_overflow"; return false; }
    if (buf.size() != need) { err = "size_mismatch"; return false; }
    if (expect_N >= 0 && N != u32(expect_N)) { err = "expected_N"; return false; }
    if (expect_G >= 0 && G != u32(expect_G)) { err = "expected_G"; return false; }
    if (expect_Klive >= 0 && Klive != u32(expect_Klive)) {
        err = "expected_klive"; return false;
    }
    const u8 *body = buf.data() + 128;
    for (u32 g = 0; g < G; ++g) {
        const u8 *blk = body + u64(g) * q.block_stride;
        for (u64 i = N; i < q.scale_stride; ++i)
            if (blk[i] != 0) { err = "scale_pad_nonzero"; return false; }
        const u8 *cols = blk + q.scale_stride;
        for (u32 j = 0; j < 32; ++j) {
            const u8 *col = cols + u64(j) * q.col_stride;
            for (u64 i = q.col_bytes; i < q.col_stride; ++i)
                if (col[i] != 0) { err = "col_pad_nonzero"; return false; }
            if ((N & 1u) && ((col[q.col_bytes - 1] >> 4) != 0)) {
                err = "oddN_hi_pad_nonzero"; return false;
            }
        }
    }
    if (deep && fnv64(body, size_t(q.body_bytes)) != get64(hdr + 64)) {
        err = "body_fnv64"; return false;
    }
    return true;
}

// Streaming mapper: builds one HMNL record per shard using exactly one
// block_stride scratch buffer (reused across groups/shard calls). Source reads
// and destination writes are byte-exact; no native mirror or full transposition
// buffer is allocated.
class ShardMapper {
public:
    explicit ShardMapper(u32 g_max = kA139GMax) : g_max_(g_max) {}

    u32 g_max() const { return g_max_; }
    u64 scratch_bytes() const { return u64(scratch_.capacity()); }

    bool map_shard(const NativeView &src, const ShardSpec &spec, u32 total_groups,
                   std::vector<u8> &out, std::string &err) {
        auto fail = [&](const std::string &e) -> bool {
            err = e;
            out.clear();
            for (auto &b : scratch_) b = 0;
            return false;
        };
        err.clear();
        if (src.weight == nullptr || src.scale == nullptr) return fail("null_native");
        u64 wb = 0, sb = 0;
        std::string e;
        if (!native_sizes(src.N, src.G_total, wb, sb, e)) return fail(e);
        if (src.weight_bytes != wb || src.scale_bytes != sb) return fail("native_size_mismatch");
        if (total_groups != src.G_total) return fail("total_groups_mismatch");
        if (spec.groups == 0) return fail("bad_groups");
        if (spec.groups > g_max_) return fail("g_max_exceeded");
        if (spec.rank > 0xffffu) return fail("bad_rank");
        u64 end_group = u64(spec.start_group) + spec.groups;
        if (end_group > total_groups) return fail("groups_out_of_range");
        u64 full = u64(spec.groups) * 32u;
        if (spec.k_live == 0 || u64(spec.k_live) > full ||
            u64(spec.k_live) <= u64(spec.groups - 1u) * 32u) return fail("bad_klive");
        if (end_group < total_groups && u64(spec.k_live) != full) return fail("nonlast_shard_tail");
        Geometry q;
        if (!compute_geometry(src.N, spec.groups, q, e)) return fail(e);
        u64 rec_bytes = 0;
        if (!add_ok(128u, q.body_bytes, &rec_bytes) ||
            rec_bytes > std::numeric_limits<size_t>::max()) return fail("record_overflow");
        if (scratch_.size() != q.block_stride) scratch_.resize(size_t(q.block_stride));
        out.resize(size_t(rec_bytes));
        std::memset(out.data(), 0, 128);
        u64 h = 1469598103934665603ull;
        const u64 wrow = u64(src.G_total) * 16u;
        for (u32 gl = 0; gl < spec.groups; ++gl) {
            std::fill(scratch_.begin(), scratch_.end(), u8(0));
            u32 gg = spec.start_group + gl;
            for (u32 r = 0; r < src.N; ++r)
                scratch_[size_t(r)] = src.scale[size_t(r) * src.G_total + gg];
            u8 *cols = scratch_.data() + size_t(q.scale_stride);
            const u64 group_off = u64(gg) * 16u;
            for (u64 qb = 0; qb < q.col_bytes; ++qb) {
                u64 r0 = 2u * qb;
                u64 r1 = r0 + 1u;
                const u8 *w0 = src.weight + size_t(r0 * wrow + group_off);
                const u8 *w1 = (r1 < src.N) ? src.weight + size_t(r1 * wrow + group_off)
                                            : nullptr;
                for (unsigned b = 0; b < 16; ++b) {
                    u8 a = w0[b];
                    u8 c = w1 ? w1[b] : u8(0);
                    cols[size_t(2u * b) * size_t(q.col_stride) + size_t(qb)] =
                        u8((a & 0x0fu) | ((c & 0x0fu) << 4));
                    cols[size_t(2u * b + 1u) * size_t(q.col_stride) + size_t(qb)] =
                        u8((a >> 4) | ((c >> 4) << 4));
                }
            }
            fnv64_update(h, scratch_.data(), scratch_.size());
            std::memcpy(out.data() + 128 + u64(gl) * q.block_stride,
                        scratch_.data(), size_t(q.block_stride));
        }
        u8 *hdr = out.data();
        put32(out, 0, kMagic);
        put16(out, 4, kVersion);
        put16(out, 6, kHdrBytes);
        put16(out, 8, kAlignBytes);
        put16(out, 10, 0);
        put16(out, 12, u16(spec.rank));
        put16(out, 14, 0);
        put32(out, 16, src.N);
        put32(out, 20, spec.groups);
        put32(out, 24, spec.k_live);
        put32(out, 28, 0);
        put64(out, 32, q.body_bytes);
        put64(out, 40, q.scale_stride);
        put64(out, 48, q.col_stride);
        put64(out, 56, q.block_stride);
        put64(out, 64, h);
        put32(out, 120, crc32_hdr(out.data(), 120));
        (void)hdr;
        return true;
    }

    // Requires deep validation and exact expected geometry before writing dst.
    // On any failure dst is left untouched and caller discards the batch.
    bool unmap_shard(const std::vector<u8> &rec, MutableNativeView &dst,
                     u32 total_groups, const ShardSpec &spec, std::string &err) {
        err.clear();
        if (dst.weight == nullptr || dst.scale == nullptr) { err = "null_dst"; return false; }
        u64 wb = 0, sb = 0;
        std::string e;
        if (!native_sizes(dst.N, dst.G_total, wb, sb, e)) { err = e; return false; }
        if (dst.weight_bytes != wb || dst.scale_bytes != sb) {
            err = "native_size_mismatch"; return false;
        }
        if (total_groups != dst.G_total) { err = "total_groups_mismatch"; return false; }
        if (spec.groups == 0 || spec.groups > g_max_) { err = "g_max_exceeded"; return false; }
        if (spec.rank > 0xffffu) { err = "bad_rank"; return false; }
        u64 end_group = u64(spec.start_group) + spec.groups;
        if (end_group > total_groups) { err = "groups_out_of_range"; return false; }
        u64 full = u64(spec.groups) * 32u;
        if (u64(spec.k_live) == 0 || u64(spec.k_live) > full ||
            u64(spec.k_live) <= u64(spec.groups - 1u) * 32u) {
            err = "bad_klive"; return false;
        }
        if (end_group < total_groups && u64(spec.k_live) != full) {
            err = "nonlast_shard_tail"; return false;
        }
        if (!validate_panel(rec, int(spec.rank), int(dst.N), int(spec.groups),
                            int(spec.k_live), g_max_, true, err)) return false;
        Geometry q;
        if (!compute_geometry(dst.N, spec.groups, q, e)) { err = e; return false; }
        const u64 wrow = u64(dst.G_total) * 16u;
        for (u32 gl = 0; gl < spec.groups; ++gl) {
            u32 gg = spec.start_group + gl;
            const u8 *blk = rec.data() + 128 + u64(gl) * q.block_stride;
            for (u32 r = 0; r < dst.N; ++r)
                dst.scale[size_t(r) * dst.G_total + gg] = blk[r];
            const u8 *cols = blk + q.scale_stride;
            const u64 group_off = u64(gg) * 16u;
            for (u64 qb = 0; qb < q.col_bytes; ++qb) {
                u64 r0 = 2u * qb;
                u64 r1 = r0 + 1u;
                u8 *w0 = dst.weight + size_t(r0 * wrow + group_off);
                u8 *w1 = (r1 < dst.N) ? dst.weight + size_t(r1 * wrow + group_off) : nullptr;
                for (unsigned b = 0; b < 16; ++b) {
                    u8 c0 = cols[size_t(2u * b) * size_t(q.col_stride) + size_t(qb)];
                    u8 c1 = cols[size_t(2u * b + 1u) * size_t(q.col_stride) + size_t(qb)];
                    w0[b] = u8((c0 & 0x0fu) | ((c1 & 0x0fu) << 4));
                    if (w1) w1[b] = u8((c0 >> 4) | ((c1 >> 4) << 4));
                }
            }
        }
        return true;
    }

private:
    u32 g_max_;
    std::vector<u8> scratch_;
};

}  // namespace hm_d168

#endif
