// Independent host C++ verification suite for HMZ3-v2 (version 3, zero-LUT
// 256-weight superblocks): exhaustive BF16 roundtrip, multiply-free unzip8 vs
// legacy hm::unzip8 parity, Wave32 superblock prefix-sum simulation, CPU GEMV
// 0-ULP parity, byte/cost accounting, and strict fail-closed negative tests.
#include "../hip/zip3v2.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using std::vector;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const char *label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label);
    }
}

static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
static uint64_t rd64(const uint8_t *p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// Legacy HMZ3 v2 packer for exact byte-cost & block-base cross-checks.
static vector<uint8_t> pack_v2_ref(const vector<uint16_t> &words, uint8_t first,
                                   vector<uint32_t> &prefix_out) {
    const size_t n = words.size();
    const size_t blocks = (n + 31u) / 32u;
    vector<uint8_t> sm(n);
    vector<uint32_t> planes(blocks * 3u, 0u);
    prefix_out.assign(blocks, 0u);
    vector<uint8_t> exps;
    uint32_t running = 0;
    for (size_t b = 0; b < blocks; ++b) {
        prefix_out[b] = running;
        const size_t base_i = b * 32u;
        const unsigned lim = base_i + 32u <= n ? 32u : unsigned(n - base_i);
        for (unsigned lane = 0; lane < lim; ++lane) {
            const uint16_t u = words[base_i + lane];
            const unsigned e = (u >> 7) & 0xffu;
            sm[base_i + lane] = uint8_t((((u >> 15) & 1u) << 7) | (u & 0x7fu));
            unsigned code = (e >= first && e < unsigned(first) + 7u) ? (e - first) : 7u;
            if (code == 7u) {
                exps.push_back(uint8_t(e));
                ++running;
            }
            for (unsigned k = 0; k < 3u; ++k)
                if ((code >> k) & 1u) planes[b * 3u + k] |= 1u << lane;
        }
    }
    vector<uint8_t> out(40u + n + blocks * 16u + exps.size() + 1u, 0u);
    std::memcpy(out.data(), "HMZ3", 4);
    const uint32_t v2 = 2u;
    const uint64_t n64 = n, b64 = blocks, e64 = exps.size();
    std::memcpy(out.data() + 4, &v2, 4);
    std::memcpy(out.data() + 8, &n64, 8);
    out[16] = first;
    std::memcpy(out.data() + 24, &b64, 8);
    std::memcpy(out.data() + 32, &e64, 8);
    size_t pos = 40u;
    std::memcpy(out.data() + pos, sm.data(), n);
    pos += n;
    std::memcpy(out.data() + pos, planes.data(), blocks * 12u);
    pos += blocks * 12u;
    std::memcpy(out.data() + pos, prefix_out.data(), blocks * 4u);
    pos += blocks * 4u;
    if (!exps.empty()) std::memcpy(out.data() + pos, exps.data(), exps.size());
    return out;
}

// Host simulation of the 3-shuffle Wave32 superblock prefix scan in zip3v2.hpp.
static void sim_wave32_super_bases(uint32_t super_base, const uint32_t block_escapes[8],
                                   uint32_t out_bases[8]) {
    uint32_t total[32], incl[32];
    for (unsigned l = 0; l < 32u; ++l) {
        total[l] = block_escapes[l >> 2];
        incl[l] = block_escapes[l >> 2];
    }
    for (unsigned d : {4u, 8u, 16u}) {
        uint32_t next_t[32], next_i[32];
        for (unsigned l = 0; l < 32u; ++l) {
            const uint32_t adj = total[l ^ d];
            next_i[l] = incl[l] + ((l & d) ? adj : 0u);
            next_t[l] = total[l] + adj;
        }
        std::memcpy(total, next_t, sizeof(total));
        std::memcpy(incl, next_i, sizeof(incl));
    }
    for (unsigned q = 0; q < 8u; ++q) {
        const uint32_t b = super_base + (incl[q * 4u] - block_escapes[q]);
        for (unsigned s = 1u; s < 4u; ++s) {
            const uint32_t b2 = super_base + (incl[q * 4u + s] - block_escapes[q]);
            check(b == b2, "wave32 superblock quad lanes agree");
        }
        out_bases[q] = b;
    }
}

// Exhaustively verify all 65,536 BF16 bit patterns + all 256 escape-mask patterns
// + end < 8 vs end >= 8 boundary against legacy hm::unzip8.
static void test_exhaustive_bf16_and_unzip8() {
    vector<uint16_t> all_bf16(65536u);
    for (size_t i = 0; i < 65536u; ++i) all_bf16[i] = uint16_t(i);
    vector<uint8_t> packed;
    check(hm::zip3v2_encode(all_bf16.data(), all_bf16.size(), packed), "encode all 65536 BF16");
    vector<uint16_t> decoded;
    check(hm::zip3v2_decode_words(packed.data(), packed.size(), decoded) && decoded == all_bf16,
          "decode all 65536 BF16 bit-exact");

    hm::hm_zip3_v2 view{};
    check(hm::zip3v2_view(packed.data(), packed.data(), packed.size(), 65536ull * 2ull, view),
          "zip3v2_view all 65536 BF16");
    vector<uint32_t> v2_prefix;
    auto v2_blob = pack_v2_ref(all_bf16, view.first, v2_prefix);
    hm_zip3 v2_view{v2_blob.data() + 40,
                    reinterpret_cast<const uint32_t *>(v2_blob.data() + 40 + 65536),
                    reinterpret_cast<const uint32_t *>(v2_blob.data() + 40 + 65536 + 2048 * 12),
                    v2_blob.data() + 40 + 65536 + 2048 * 16, view.first};
    bool strip_ok = true;
    for (size_t i = 0; i < 65536u; i += 8u) {
        const auto s3 = hm::unzip8(view, hm::zip_block(view, i >> 5), i);
        const auto s2 = hm::unzip8(v2_view, hm::zip_block(v2_view, i >> 5), i);
        if (std::memcmp(&s3, &s2, sizeof(s3)) != 0) strip_ok = false;
    }
    check(strip_ok, "multiply-free unzip8 matches legacy hm::unzip8 on all 65536 BF16 values");

    // Exhaustive 256 escape-mask combinations x 4 offsets (0,8,16,24) x base 0..10
    // to exercise every branch of zip3v2_escape_words (end < 8 and end >= 8).
    bool mask_ok = true;
    for (unsigned mask8 = 0; mask8 < 256u; ++mask8) {
        for (unsigned strip_idx = 0; strip_idx < 4u; ++strip_idx) {
            for (unsigned pre_esc : {0u, 1u, 3u, 7u, 8u, 15u}) {
                // Build a 64-weight (2-block) tensor where block 0 has `pre_esc` escapes
                // and block 1 strip `strip_idx` has exact escape pattern `mask8`.
                vector<uint16_t> w(64u, uint16_t(120u << 7));
                for (unsigned j = 0; j < pre_esc; ++j)
                    w[j] = uint16_t(((200u + j) << 7) | (j & 0x7fu));
                for (unsigned j = 0; j < 8u; ++j) {
                    const uint32_t idx = 32u + strip_idx * 8u + j;
                    if ((mask8 >> j) & 1u)
                        w[idx] = uint16_t(((10u + j * 7u) << 7) | ((j * 13u) & 0x7fu) |
                                          ((j & 1u) << 15));
                    else
                        w[idx] = uint16_t(((120u + (j % 7u)) << 7) | ((j * 17u) & 0x7fu) |
                                          (((j >> 1) & 1u) << 15));
                }
                vector<uint8_t> p3;
                if (!hm::zip3v2_encode(w.data(), w.size(), p3, 120)) {
                    mask_ok = false;
                    continue;
                }
                hm::hm_zip3_v2 v3{};
                if (!hm::zip3v2_view(p3.data(), p3.data(), p3.size(), 128u, v3)) {
                    mask_ok = false;
                    continue;
                }
                vector<uint32_t> pref2;
                auto p2 = pack_v2_ref(w, 120, pref2);
                hm_zip3 v2{p2.data() + 40,
                           reinterpret_cast<const uint32_t *>(p2.data() + 40 + 64),
                           reinterpret_cast<const uint32_t *>(p2.data() + 40 + 64 + 24),
                           p2.data() + 40 + 64 + 32, 120};
                const size_t i = 32u + strip_idx * 8u;
                const auto s3 = hm::unzip8(v3, hm::zip_block(v3, 1), i);
                const auto s2 = hm::unzip8(v2, hm::zip_block(v2, 1), i);
                if (std::memcmp(&s3, &s2, sizeof(s3)) != 0) mask_ok = false;
                for (unsigned j = 0; j < 8u; ++j)
                    if (s3[j] != w[i + j]) mask_ok = false;
            }
        }
    }
    check(mask_ok, "exhaustive 256 escape masks x 4 offsets x end<8/end>=8 parity");
}

static void test_sizes_boundaries_and_wave32() {
    std::mt19937_64 rng(0x20261225ull);
    bool all_ok = true;
    for (size_t n : {size_t(1), size_t(7), size_t(31), size_t(32), size_t(33), size_t(64),
                     size_t(96), size_t(224), size_t(255), size_t(256), size_t(257), size_t(288),
                     size_t(511), size_t(512), size_t(513), size_t(1024), size_t(4096),
                     size_t(65536)}) {
        vector<uint16_t> w(n);
        for (size_t i = 0; i < n; ++i) {
            // Realistic BF16 exponent distribution (~92% inside 7-exp window, ~8% escapes).
            const unsigned exp = (rng() % 100 < 92) ? (120u + unsigned(rng() % 7u))
                                                    : unsigned(rng() & 0xffu);
            w[i] = uint16_t((exp << 7) | (rng() & 0x7fu) | ((rng() & 1u) << 15));
        }
        vector<uint8_t> packed;
        if (!hm::zip3v2_encode(w.data(), n, packed)) {
            all_ok = false;
            continue;
        }
        const uint64_t blocks = hm::zip3v2_blocks(n);
        const uint64_t supers = hm::zip3v2_supers(blocks);
        const uint64_t esc = rd64(packed.data() + 32);
        const uint8_t first = packed[16];
        if (packed.size() != hm::zip3v2_exact_size(n, esc)) all_ok = false;
        vector<uint16_t> out;
        if (!hm::zip3v2_decode_words(packed.data(), packed.size(), out) || out != w) all_ok = false;

        vector<uint32_t> v2_prefix;
        auto v2 = pack_v2_ref(w, first, v2_prefix);
        const size_t expected_saved = size_t((blocks - supers) * 4ull);
        if (v2.size() - packed.size() != expected_saved) all_ok = false;

        if ((n & 31u) == 0) {
            hm::hm_zip3_v2 view{};
            if (!hm::zip3v2_view(packed.data(), packed.data(), packed.size(), n * 2ull, view)) {
                all_ok = false;
                continue;
            }
            for (size_t b = 0; b < blocks; ++b) {
                if (hm::zip3v2_block_base(view, b) != v2_prefix[b]) all_ok = false;
                if (hm::zip3v2_block_base_u32(view, uint32_t(b)) != v2_prefix[b]) all_ok = false;
            }
            // Check Wave32 superblock prefix scan for every full superblock.
            for (size_t s = 0; s < blocks / 8u; ++s) {
                uint32_t cnts[8], got_bases[8];
                for (unsigned q = 0; q < 8u; ++q) {
                    const uint32_t *pl = view.planes + 3u * (s * 8u + q);
                    cnts[q] = uint32_t(__builtin_popcount(pl[0] & pl[1] & pl[2]));
                }
                sim_wave32_super_bases(view.super_prefix[s], cnts, got_bases);
                for (unsigned q = 0; q < 8u; ++q)
                    if (got_bases[q] != v2_prefix[s * 8u + q]) all_ok = false;
            }
        }
    }
    check(all_ok, "sizes 1..65536 roundtrip, exact byte savings, block base & Wave32 scan");
}

// Verify CPU consumer GEMV 0-ULP bit-exact parity vs raw BF16 and HMZ3 v2 across
// both K % 256 == 0 (fast superblock path) and K % 256 != 0 (e.g., K = 96, 128, 288).
static void test_cpu_consumer_gemv_parity() {
    std::mt19937_64 rng(0x5a5a1234ull);
    bool gemv_ok = true;
    for (auto [m, n, k] : {std::tuple<uint32_t, uint32_t, uint32_t>{1, 16, 256},
                           {4, 17, 512},
                           {2, 9, 96},
                           {3, 13, 128},
                           {2, 11, 288},
                           {1, 8, 1280}}) {
        vector<hm_bf16> x(size_t(m) * k), w_raw(size_t(n) * k);
        for (auto &v : x) v = hm::bf16(float(int(rng() % 201) - 100) * 0.03125f);
        for (auto &v : w_raw) {
            const float f = float(int(rng() % 201) - 100) * 0.015625f;
            v = hm::bf16(f);
        }
        vector<uint8_t> packed;
        if (!hm::zip3v2_encode(w_raw.data(), w_raw.size(), packed)) {
            gemv_ok = false;
            continue;
        }
        hm::hm_zip3_v2 v3{};
        if (!hm::zip3v2_view(packed.data(), packed.data(), packed.size(), w_raw.size() * 2ull, v3)) {
            gemv_ok = false;
            continue;
        }
        vector<float> y_v3(size_t(m) * n, 0.f), y_raw(size_t(m) * n, 0.f);
        if (!hm::zip3v2_cpu_gemv_ref(x.data(), v3, y_v3.data(), m, n, k)) {
            gemv_ok = false;
            continue;
        }
        // Raw BF16 reference with exact 4-chain + descending XOR sum_wave order.
        for (uint32_t row = 0; row < n; ++row) {
            for (uint32_t r = 0; r < m; ++r) {
                float lane_sum[32]{};
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    float acc[4]{};
                    for (uint32_t group = lane; group < k / 8u; group += 32u) {
                        hm::ZipStrip vw, va;
                        std::memcpy(&vw, w_raw.data() + size_t(row) * k + size_t(group) * 8u, 16);
                        std::memcpy(&va, x.data() + size_t(r) * k + size_t(group) * 8u, 16);
                        hm::dense_accumulate(acc, vw, va);
                    }
                    lane_sum[lane] = hm::dense_sum(acc);
                }
                for (unsigned mask = 16u; mask >= 1u; mask >>= 1) {
                    float next[32];
                    for (unsigned l = 0; l < 32u; ++l) next[l] = lane_sum[l] + lane_sum[l ^ mask];
                    std::memcpy(lane_sum, next, sizeof(lane_sum));
                }
                y_raw[size_t(r) * n + row] = lane_sum[0];
            }
        }
        for (size_t i = 0; i < y_raw.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &y_v3[i], 4);
            std::memcpy(&b, &y_raw[i], 4);
            if (a != b) gemv_ok = false;
        }
    }
    check(gemv_ok, "CPU consumer HMZ3-v2 GEMV matches raw BF16 0-ULP bit-for-bit");
}

static void test_fail_closed_negative() {
    vector<uint16_t> words(600u);
    for (size_t i = 0; i < words.size(); ++i)
        words[i] = uint16_t(((i % 9 == 0 ? 210u : 120u + unsigned(i % 7u)) << 7) | (i & 0x7fu));
    vector<uint8_t> good;
    check(hm::zip3v2_encode(words.data(), words.size(), good, 120), "baseline encode for negative");
    if (good.size() < 41u) return;
    auto must_reject = [&](vector<uint8_t> p, const char *label) {
        vector<uint8_t> out;
        hm::hm_zip3_v2 view{};
        const bool dec_ok = hm::zip3v2_decode_bytes(p.data(), p.size(), words.size() * 2ull, out);
        const bool view_ok = hm::zip3v2_view(p.data(), p.data(), p.size(), words.size() * 2ull, view);
        check(!dec_ok && !view_ok, label);
    };
    auto put32 = [](vector<uint8_t> &p, size_t off, uint32_t v) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        for (size_t i = 0; i < 4u; ++i) p.at(off + i) = b[i];
    };
    auto put64 = [](vector<uint8_t> &p, size_t off, uint64_t v) {
        uint8_t b[8];
        std::memcpy(b, &v, 8);
        for (size_t i = 0; i < 8u; ++i) p.at(off + i) = b[i];
    };
    auto get32_at = [](const vector<uint8_t> &p, size_t off) {
        uint8_t b[4];
        for (size_t i = 0; i < 4u; ++i) b[i] = p.at(off + i);
        return rd32(b);
    };
    auto get64_at = [](const vector<uint8_t> &p, size_t off) {
        uint8_t b[8];
        for (size_t i = 0; i < 8u; ++i) b[i] = p.at(off + i);
        return rd64(b);
    };

    must_reject({}, "reject empty");
    must_reject(vector<uint8_t>(good.begin(), good.begin() + 40), "reject 40-byte header only");
    must_reject(vector<uint8_t>(good.begin(), good.end() - 1), "reject truncated");
    { auto p = good; p.push_back(0); must_reject(p, "reject trailing extra byte"); }
    { auto p = good; p.at(0) = 'X'; must_reject(p, "reject bad magic"); }
    { auto p = good; put32(p, 4, 2); must_reject(p, "reject HMZ3 v2 as v3"); }
    { auto p = good; put32(p, 4, 4); must_reject(p, "reject unknown version 4"); }
    { auto p = good; p.at(16) = 250; must_reject(p, "reject first=250"); }
    { auto p = good; p.at(19) = 1; must_reject(p, "reject nonzero header pad"); }
    { auto p = good; p.at(p.size() - 1u) = 1; must_reject(p, "reject nonzero sentinel"); }
    { auto p = good; put64(p, 24, get64_at(p, 24) + 1); must_reject(p, "reject blocks mismatch"); }
    { auto p = good; put64(p, 32, get64_at(p, 32) + 1); must_reject(p, "reject esc mismatch"); }
    {
        auto p = good;
        const size_t blocks = (words.size() + 31u) / 32u;
        const size_t sp_off = 40u + words.size() + blocks * 12u;
        put32(p, sp_off, 1);
        must_reject(p, "reject nonzero super_prefix[0]");
    }
    {
        auto p = good;
        const size_t blocks = (words.size() + 31u) / 32u;
        const size_t sp_off = 40u + words.size() + blocks * 12u;
        put32(p, sp_off + 4u, get32_at(p, sp_off + 4u) + 1u);
        must_reject(p, "reject noncanonical super_prefix[1]");
    }
    {
        auto p = good;
        const size_t blocks = (words.size() + 31u) / 32u;
        const size_t last_pl = 40u + words.size() + (blocks - 1u) * 12u;
        put32(p, last_pl, get32_at(p, last_pl) | (1u << 30));
        must_reject(p, "reject nonzero tail plane padding");
    }
    // Check GPU view rejects non-32-multiple n and unaligned dev pointer.
    {
        hm::hm_zip3_v2 view{};
        check(!hm::zip3v2_view(good.data(), good.data(), good.size(), words.size() * 2ull, view),
              "zip3v2_view rejects n % 32 != 0");
    }
    {
        vector<uint16_t> w64(64u, 0x3f80u);
        vector<uint8_t> p64;
        check(hm::zip3v2_encode(w64.data(), 64u, p64), "encode 64-weight tensor");
        hm::hm_zip3_v2 view{};
        check(hm::zip3v2_view(p64.data(), p64.data(), p64.size(), 128u, view),
              "zip3v2_view accepts aligned 64-weight tensor");
        check(!hm::zip3v2_view(p64.data(), p64.data() + 1, p64.size(), 128u, view),
              "zip3v2_view rejects unaligned dev pointer");
    }
}

int main() {
    test_exhaustive_bf16_and_unzip8();
    test_sizes_boundaries_and_wave32();
    test_cpu_consumer_gemv_parity();
    test_fail_closed_negative();
    std::printf("HMZ3-v2 SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::puts(g_failures ? "{\"correct\": false}" : "{\"correct\": true}");
    return g_failures ? 1 : 0;
}
