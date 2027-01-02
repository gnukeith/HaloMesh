#include "engram_allgather.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(HM_TEST_REAL_REDUCE3)
#include "reduce3.hpp"
#endif

using namespace hmrt::engram_ag;

namespace {

static int g_checks = 0;

void check_impl(bool ok, const char *expr, int line) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Exact mirror of kernels/transport/src/rdma_fabric.cpp:1839-1848.
uint16_t ref_rdma_f32_to_bf16_rne(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Exact mirror of kernels/transport/src/reduce3.hpp:26-36 (scalar_reduce).
float ref_rank_add(float a, float b) {
    return a != a ? a + a : a + b;
}

uint16_t ref_reduce3_scalar_to_bf16(float a, float b, float c) {
    return ref_rdma_f32_to_bf16_rne(ref_rank_add(ref_rank_add(a, b), c));
}

// Canonicalizing BF16 converter from runtime_ops.hip:20-24 (for negative control).
uint16_t bad_ops_bf16(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Truncating BF16 converter (for negative control).
uint16_t bad_trunc_bf16(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>(u >> 16);
}

uint64_t next_u64(uint64_t &state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

float random_f32(uint64_t &state) {
    const uint64_t r = next_u64(state);
    uint32_t u = static_cast<uint32_t>(r);
    // Bias 15% of draws into special exponents (zero/subnormal/Inf/NaN/overflow).
    const unsigned bucket = static_cast<unsigned>(r >> 56);
    if (bucket < 10u) {
        u = (u & 0x807fffffu); // zero or subnormal
    } else if (bucket < 20u) {
        u = (u & 0x80000000u) | 0x7f800000u; // +/-Inf
    } else if (bucket < 30u) {
        u = (u & 0x807fffffu) | 0x7f800001u; // +/-NaN (sNaN or qNaN)
    } else if (bucket < 40u) {
        // Near BF16 tie-to-even boundary
        u = (u & 0xffff0000u) | 0x00008000u;
    }
    return bits_f32(u);
}

// Mirror of ProjectionSlice::launch(live, true) in runtime_internal.hpp:1848-1859.
uint32_t proj_slice_launch(uint32_t original, uint32_t live, bool fp8) {
    const uint32_t limit = fp8 ? 64u : 16u;
    if (!live || live >= original || live > limit || (!fp8 && original <= limit)) return live;
    return std::min(original, limit + 1u);
}

void test_bf16_rounding_and_nan() {
    const std::vector<uint32_t> specials = {
        0x00000000u, 0x80000000u, // +0.0, -0.0
        0x00000001u, 0x80000001u, // +/-min subnormal
        0x00007fffu, 0x00008000u, 0x00008001u, // subnormal tie (even=0)
        0x00017fffu, 0x00018000u, 0x00018001u, // subnormal tie (odd=1 -> 2)
        0x007fffffu, 0x807fffffu, // +/-max subnormal
        0x00800000u, 0x80800000u, // +/-min normal
        0x3f800000u, 0xbf800000u, // +1.0, -1.0
        0x3f808000u, 0x3f818000u, // 1.0 + tie (even/odd)
        0x7f7f7fffu, 0x7f7f8000u, 0x7f7fffffu, // overflow boundary to +Inf
        0xff7f7fffu, 0xff7f8000u, 0xff7fffffu, // overflow boundary to -Inf
        0x7f800000u, 0xff800000u, // +Inf, -Inf
        0x7f800001u, 0x7fb01234u, 0x7fc00000u, 0x7fc12345u, 0x7fffffffu, // +sNaN/+qNaN
        0xff800001u, 0xffb01234u, 0xffc00000u, 0xfff12345u, 0xffffffffu, // -sNaN/-qNaN
    };
    for (uint32_t u : specials) {
        const float f = bits_f32(u);
        CHECK(f32_to_bf16_rne_rdma(f) == ref_rdma_f32_to_bf16_rne(f));
    }
    // Check tie-to-even across every normal & subnormal exponent (0..254).
    for (uint32_t exp = 0; exp < 255u; ++exp) {
        for (uint32_t sign : {0u, 0x80000000u}) {
            for (uint32_t lsb : {0u, 1u}) {
                const uint32_t u_mid = sign | (exp << 23) | (lsb << 16) | 0x8000u;
                const uint32_t u_lo = u_mid - 1u;
                const uint32_t u_hi = u_mid + 1u;
                for (uint32_t u : {u_lo, u_mid, u_hi}) {
                    CHECK(f32_to_bf16_rne_rdma(bits_f32(u)) ==
                          ref_rdma_f32_to_bf16_rne(bits_f32(u)));
                }
            }
        }
    }
    // Random coverage.
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 200000; ++i) {
        const float f = random_f32(rng);
        CHECK(f32_to_bf16_rne_rdma(f) == ref_rdma_f32_to_bf16_rne(f));
    }
    // Explicit negative controls.
    CHECK(bad_ops_bf16(bits_f32(0xffc00000u)) != ref_rdma_f32_to_bf16_rne(bits_f32(0xffc00000u)));
    CHECK(bad_ops_bf16(bits_f32(0x7fb01234u)) != ref_rdma_f32_to_bf16_rne(bits_f32(0x7fb01234u)));
    CHECK(bad_ops_bf16(bits_f32(0xfff12345u)) != ref_rdma_f32_to_bf16_rne(bits_f32(0xfff12345u)));
    CHECK(bad_trunc_bf16(bits_f32(0x3f818000u)) != ref_rdma_f32_to_bf16_rne(bits_f32(0x3f818000u)));
    CHECK(bad_trunc_bf16(bits_f32(0x00018000u)) != ref_rdma_f32_to_bf16_rne(bits_f32(0x00018000u)));
}

void test_rank_order_sum3() {
    const std::array<uint32_t, 22> vals = {
        0x00000000u, 0x80000000u, // +0, -0
        0x00000001u, 0x80000001u, // +/-min subnormal
        0x007fffffu, 0x807fffffu, // +/-max subnormal
        0x00800000u, 0x80800000u, // +/-min normal
        0x3f800000u, 0xbf800000u, // +1.0, -1.0
        0x7e967699u, 0xfe967699u, // +/-1e38
        0x7f7fffffu, 0xff7fffffu, // +/-max finite
        0x7f800000u, 0xff800000u, // +/-Inf
        0x7f800001u, 0x7fb00000u, // +sNaN(1), +sNaN(0x300000)
        0x7fc12345u,              // +qNaN(0x12345)
        0xffa00000u,              // -sNaN(0x200000)
        0xffc55555u,              // -qNaN(0x55555)
        0xffc00000u,              // x86 indefinite NaN
    };
    std::vector<float> a_vec, b_vec, c_vec;
    a_vec.reserve(vals.size() * vals.size() * vals.size() + 200000);
    b_vec.reserve(a_vec.capacity());
    c_vec.reserve(a_vec.capacity());
    for (uint32_t u0 : vals) {
        for (uint32_t u1 : vals) {
            for (uint32_t u2 : vals) {
                const float y0 = bits_f32(u0), y1 = bits_f32(u1), y2 = bits_f32(u2);
                const float got_f = rank_add_f32(rank_add_f32(y0, y1), y2);
                const float ref_f = ref_rank_add(ref_rank_add(y0, y1), y2);
                CHECK(f32_bits(got_f) == f32_bits(ref_f));
                const uint16_t got_b = sum3_to_bf16(y0, y1, y2);
                const uint16_t ref_b = ref_reduce3_scalar_to_bf16(y0, y1, y2);
                CHECK(got_b == ref_b);
                a_vec.push_back(y0);
                b_vec.push_back(y1);
                c_vec.push_back(y2);
            }
        }
    }
    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (int i = 0; i < 200000; ++i) {
        const float y0 = random_f32(rng);
        const float y1 = random_f32(rng);
        const float y2 = random_f32(rng);
        const float got_f = rank_add_f32(rank_add_f32(y0, y1), y2);
        const float ref_f = ref_rank_add(ref_rank_add(y0, y1), y2);
        CHECK(f32_bits(got_f) == f32_bits(ref_f));
        CHECK(sum3_to_bf16(y0, y1, y2) == ref_reduce3_scalar_to_bf16(y0, y1, y2));
        a_vec.push_back(y0);
        b_vec.push_back(y1);
        c_vec.push_back(y2);
    }

#if defined(HM_TEST_REAL_REDUCE3)
    // Verify bit-for-bit against the real kernels/transport/src/reduce3.hpp (scalar + AVX-512).
    const size_t n = a_vec.size();
    std::vector<float> real_f32(n, 0.f);
    std::vector<uint16_t> real_bf16(n, 0u);
    reduce3(a_vec.data(), b_vec.data(), c_vec.data(), real_f32.data(), n);
    reduce3(a_vec.data(), b_vec.data(), c_vec.data(), real_bf16.data(), n);
    for (size_t i = 0; i < n; ++i) {
        const float got_f = rank_add_f32(rank_add_f32(a_vec[i], b_vec[i]), c_vec[i]);
        const uint16_t got_b = sum3_to_bf16(a_vec[i], b_vec[i], c_vec[i]);
        CHECK(f32_bits(got_f) == f32_bits(real_f32[i]));
        CHECK(got_b == real_bf16[i]);
    }
    std::printf("INFO: verified %zu triples against real reduce3.hpp (AVX-512=%d)\n", n,
                int(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")));
#endif

    // Negative controls: wrong rank order and wrong associativity must differ.
    const float big = 1.0e20f, one = 1.0f, neg_big = -1.0e20f;
    CHECK(sum3_to_bf16(big, neg_big, one) == ref_rdma_f32_to_bf16_rne(1.0f));
    CHECK(sum3_to_bf16(one, neg_big, big) == ref_rdma_f32_to_bf16_rne(0.0f));
    CHECK(sum3_to_bf16(big, neg_big, one) != sum3_to_bf16(one, neg_big, big));
    CHECK(f32_to_bf16_rne_rdma(rank_add_f32(big, rank_add_f32(neg_big, one))) ==
          ref_rdma_f32_to_bf16_rne(0.0f));
    CHECK(sum3_to_bf16(big, neg_big, one) !=
          f32_to_bf16_rne_rdma(rank_add_f32(big, rank_add_f32(neg_big, one))));

    // NaN priority negative control: rank 0 qNaN must beat rank 2 sNaN.
    const float n0 = bits_f32(0x7fc12345u);
    const float n2 = bits_f32(0xffb00001u);
    CHECK(sum3_to_bf16(n0, 1.0f, n2) == 0x7fc1u);
    CHECK(sum3_to_bf16(n2, 1.0f, n0) == 0xfff0u);
    CHECK(sum3_to_bf16(n0, 1.0f, n2) != sum3_to_bf16(n2, 1.0f, n0));
}

void test_wkv_chunk_exchange_planner() {
    constexpr size_t kGatherCap = 4096u * 1280u * 2u; // 10 MiB
    CHECK(kGatherCap == 10485760u);
    CHECK(kWorldSize * kWkvChunkBytes <= kGatherCap);

    // Peer slot <-> peer rank bijection for all 3 ranks.
    for (uint32_t me = 0; me < kWorldSize; ++me) {
        CHECK(peer_slot(me, me) == UINT32_MAX);
        CHECK(peer_slot(me, 3u) == UINT32_MAX);
        CHECK(peer_slot(3u, me) == UINT32_MAX);
        CHECK(peer_rank_from_slot(me, 2u) == UINT32_MAX);
        CHECK(peer_rank_from_slot(3u, 0u) == UINT32_MAX);
        uint32_t seen = 0;
        for (uint32_t p = 0; p < 2u; ++p) {
            const uint32_t r = peer_rank_from_slot(me, p);
            CHECK(r < kWorldSize && r != me);
            CHECK(peer_slot(me, r) == p);
            seen |= 1u << r;
        }
        CHECK(seen == (0x7u ^ (1u << me)));
    }

    auto verify_tensor = [&](size_t total_bytes, uint32_t expected_chunks) {
        const uint32_t n_chunks = wkv_chunk_count(total_bytes, kWkvChunkBytes);
        CHECK(n_chunks == expected_chunks);
        auto byte_at = [](uint32_t rank, size_t off) -> uint8_t {
            return static_cast<uint8_t>((rank * 73u + (off * 131u) + (off >> 13) * 17u) & 0xffu);
        };
        std::vector<uint8_t> src[kWorldSize];
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            src[r].resize(total_bytes);
            for (size_t i = 0; i < total_bytes; ++i) src[r][i] = byte_at(r, i);
        }
        for (uint32_t me = 0; me < kWorldSize; ++me) {
            std::vector<uint8_t> peer_dst[2];
            peer_dst[0].assign(total_bytes, 0xa5u);
            peer_dst[1].assign(total_bytes, 0xa5u);
            std::vector<uint8_t> gather_buf(kGatherCap, 0u);
            size_t covered = 0;
            for (uint32_t c = 0; c < n_chunks; ++c) {
                ChunkSlice sl{};
                CHECK(wkv_chunk_slice(total_bytes, c, kWkvChunkBytes, kGatherCap, sl));
                CHECK(sl.offset == covered);
                CHECK(sl.len > 0u && sl.len * kWorldSize <= kGatherCap);
                for (uint32_t r = 0; r < kWorldSize; ++r) {
                    std::memcpy(gather_buf.data() + size_t(r) * sl.len,
                                src[r].data() + sl.offset, sl.len);
                }
                for (uint32_t p = 0; p < 2u; ++p) {
                    const uint32_t r = peer_rank_from_slot(me, p);
                    std::memcpy(peer_dst[p].data() + sl.offset,
                                gather_buf.data() + size_t(r) * sl.len, sl.len);
                }
                covered += sl.len;
            }
            CHECK(covered == total_bytes);
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t r = peer_rank_from_slot(me, p);
                CHECK(peer_dst[p] == src[r]);
            }
        }
        // Negative control: dropping the last chunk must leave tail bytes unreconstructed.
        if (n_chunks > 1u) {
            std::vector<uint8_t> trunc_dst(total_bytes, 0xa5u);
            std::vector<uint8_t> trunc_gather(kGatherCap, 0u);
            for (uint32_t c = 0; c < n_chunks - 1u; ++c) {
                ChunkSlice sl{};
                CHECK(wkv_chunk_slice(total_bytes, c, kWkvChunkBytes, kGatherCap, sl));
                for (uint32_t r = 0; r < kWorldSize; ++r) {
                    std::memcpy(trunc_gather.data() + size_t(r) * sl.len,
                                src[r].data() + sl.offset, sl.len);
                }
                const uint32_t r = peer_rank_from_slot(0u, 0u);
                std::memcpy(trunc_dst.data() + sl.offset,
                            trunc_gather.data() + size_t(r) * sl.len, sl.len);
            }
            CHECK(trunc_dst != src[peer_rank_from_slot(0u, 0u)]);
        }
        ChunkSlice out{};
        CHECK(!wkv_chunk_slice(total_bytes, n_chunks, kWkvChunkBytes, kGatherCap, out));
    };

    verify_tensor(kWkvWeightBytes, 17u); // 16 * 3 MiB + 2 MiB
    verify_tensor(kWkvScaleBytes, 1u);   // 51,200 B in 1 chunk

    // Error propagation / boundary rejections.
    ChunkSlice sl{};
    CHECK(wkv_chunk_count(0u, kWkvChunkBytes) == 0u);
    CHECK(wkv_chunk_count(kWkvWeightBytes, 0u) == 0u);
    CHECK(!wkv_chunk_slice(0u, 0u, kWkvChunkBytes, kGatherCap, sl));
    CHECK(!wkv_chunk_slice(kWkvWeightBytes, 0u, 0u, kGatherCap, sl));
    CHECK(!wkv_chunk_slice(kWkvWeightBytes, 0u, kGatherCap / 3u + 1u, kGatherCap, sl));
    CHECK(!wkv_chunk_slice(kWkvWeightBytes, 0u, kWkvChunkBytes, 0u, sl));
}

void test_routing_guards_and_embed_plan() {
    constexpr size_t kGatherCap = 4096u * 1280u * 2u;
    // Disabled flag always stays off.
    for (uint32_t rows : {1u, 9u, 63u, 64u, 255u, 256u}) {
        CHECK(!eligible(false, 64u, 3u, 0u, rows, 256u, false));
    }
    // Default min_rows=64 keeps decode (1..9) and short prefill (<=63) off AG path.
    for (uint32_t rows = 0u; rows < 64u; ++rows) {
        CHECK(!eligible(true, 64u, 3u, 0u, rows, 256u, false));
    }
    for (uint32_t rows : {64u, 65u, 128u, 255u, 256u}) {
        CHECK(eligible(true, 64u, 3u, 0u, rows, 256u, false));
        CHECK(eligible(true, 64u, 3u, 1u, rows, 256u, false));
        CHECK(eligible(true, 64u, 3u, 2u, rows, 256u, false));
    }
    // cp_capture always stays off AG path.
    CHECK(!eligible(true, 64u, 3u, 0u, 256u, 256u, true));
    CHECK(!eligible(true, 1u, 3u, 0u, 256u, 256u, true));
    // Invalid world/rank/min_rows/chunk overflow always fail closed.
    CHECK(!eligible(true, 64u, 2u, 0u, 256u, 256u, false));
    CHECK(!eligible(true, 64u, 3u, 3u, 256u, 256u, false));
    CHECK(!eligible(true, 0u, 3u, 0u, 256u, 256u, false));
    CHECK(!eligible(true, 64u, 3u, 0u, 257u, 256u, false));

    // Padded projection path check when min_rows=1.
    CHECK(eligible(true, 1u, 3u, 0u, 17u, 256u, false));
    CHECK(proj_slice_launch(100u, 17u, true) == 65u);
    CHECK(proj_slice_launch(4096u, 256u, true) == 256u);

    // Embed gather plan bounds.
    EmbedGatherPlan plan{};
    for (uint32_t rows : {1u, 17u, 64u, 255u, 256u}) {
        CHECK(build_embed_gather_plan(rows, 256u, kGatherCap, plan));
        CHECK(plan.slice_bytes == size_t(rows) * 4096u);
        CHECK(plan.total_bytes == 3u * plan.slice_bytes);
        CHECK(plan.total_bytes <= kGatherCap);
        CHECK(plan.offsets[0] == 0u);
        CHECK(plan.offsets[1] == plan.slice_bytes);
        CHECK(plan.offsets[2] == 2u * plan.slice_bytes);
        CHECK(plan.bytes[0] == plan.slice_bytes && plan.bytes[1] == plan.slice_bytes &&
              plan.bytes[2] == plan.slice_bytes);
    }
    CHECK(!build_embed_gather_plan(0u, 256u, kGatherCap, plan));
    CHECK(!build_embed_gather_plan(257u, 256u, kGatherCap, plan));
    CHECK(!build_embed_gather_plan(64u, 256u, 3u * 64u * 4096u - 1u, plan));

    // Exact wire-cut & RAM math invariants.
    constexpr uint64_t ar_tx_per_row = 25600ULL * 4ULL;
    constexpr uint64_t ag_tx_per_row = 2ULL * 2048ULL * 2ULL;
    CHECK(ar_tx_per_row == 102400ULL);
    CHECK(ag_tx_per_row == 8192ULL);
    CHECK(ar_tx_per_row * 2ULL == ag_tx_per_row * 25ULL); // exact 12.5x ratio
    constexpr uint64_t cold_tokens = 409647ULL;
    constexpr uint64_t ar_cluster_bytes = cold_tokens * 2ULL * ar_tx_per_row * 3ULL;
    constexpr uint64_t ag_all_bytes = cold_tokens * 2ULL * ag_tx_per_row * 3ULL;
    constexpr uint64_t ag_min64_bytes =
        409600ULL * 2ULL * ag_tx_per_row * 3ULL + 47ULL * 2ULL * ar_tx_per_row * 3ULL;
    CHECK(ar_cluster_bytes == 251687116800ULL);
    CHECK(ag_all_bytes == 20134969344ULL);
    CHECK(ar_cluster_bytes - ag_all_bytes == 231552147456ULL);
    CHECK(ag_min64_bytes == 20161536000ULL);
    CHECK(ar_cluster_bytes - ag_min64_bytes == 231525580800ULL);
    constexpr size_t peer_ram_bytes = 4u * (kWkvWeightBytes + kWkvScaleBytes);
    CHECK(peer_ram_bytes == 209920000u);
    CHECK(kEmbedAllMaxBytes + kPartialF32MaxBytes == 29360128u);
}

} // namespace

int main() {
    test_bf16_rounding_and_nan();
    test_rank_order_sum3();
    test_wkv_chunk_exchange_planner();
    test_routing_guards_and_embed_plan();
    std::printf("PASS: %d checks passed (test_engram_allgather_host)\n", g_checks);
    return 0;
}
