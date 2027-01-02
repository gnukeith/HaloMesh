// Independent review suite for the HMZ3-v2 codec (version 3, 256-weight
// superblocks). Written disjoint from test_hmz3v2_neon.cpp and
// test_wave17_hmz3v2.cpp: contains its own reference encoder/decoder, scans
// every BF16 bit pattern and geometry, fuzzes malformed containers, checks
// CPU consumer parity, and simulates the gfx1151 kernel address mappings.
#include "../hip/zip3v2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const std::string &what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static uint32_t rd32(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
static uint64_t rd64(const uint8_t *p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}
static void wr32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8); }

static uint8_t best_first_ref(const std::vector<uint16_t> &w) {
    uint64_t hist[256]{};
    for (uint16_t x : w) ++hist[(x >> 7) & 0xffu];
    uint64_t best = 0;
    uint8_t base = 0;
    for (unsigned b = 0; b <= 249; ++b) {
        uint64_t sum = 0;
        for (unsigned k = 0; k < 7; ++k) sum += hist[b + k];
        if (sum > best) {
            best = sum;
            base = uint8_t(b);
        }
    }
    return base;
}

// Independent encoder/decoder not calling any hm::zip3v2_* helper.
static std::vector<uint8_t> ref_encode(const std::vector<uint16_t> &words, int force_first = -1) {
    const uint64_t n = words.size();
    const uint64_t blocks = (n + 31) / 32;
    const uint64_t supers = (blocks + 7) / 8;
    const uint8_t first = force_first >= 0 ? uint8_t(force_first) : best_first_ref(words);
    std::vector<uint8_t> sm(n);
    std::vector<uint32_t> planes(blocks * 3, 0), sp(supers, 0);
    std::vector<uint8_t> exps;
    uint64_t running = 0;
    for (uint64_t b = 0; b < blocks; ++b) {
        if ((b & 7) == 0) sp[b >> 3] = uint32_t(running);
        const uint64_t base = b * 32;
        const unsigned lim = base + 32 <= n ? 32 : unsigned(n - base);
        uint32_t p0 = 0, p1 = 0, p2 = 0;
        for (unsigned lane = 0; lane < lim; ++lane) {
            const uint16_t u = words[base + lane];
            const unsigned e = (u >> 7) & 0xffu;
            sm[base + lane] = uint8_t(((u >> 15) << 7) | (u & 0x7fu));
            unsigned code = 7;
            if (e >= first && e < unsigned(first) + 7u) code = e - first;
            else {
                exps.push_back(uint8_t(e));
                ++running;
            }
            const uint32_t bit = 1u << lane;
            if (code & 1u) p0 |= bit;
            if (code & 2u) p1 |= bit;
            if (code & 4u) p2 |= bit;
        }
        planes[b * 3 + 0] = p0;
        planes[b * 3 + 1] = p1;
        planes[b * 3 + 2] = p2;
    }
    std::vector<uint8_t> out(40 + n + blocks * 12 + supers * 4 + exps.size() + 1, 0);
    std::memcpy(out.data(), "HMZ3", 4);
    wr32(out.data() + 4, 3);
    wr64(out.data() + 8, n);
    out[16] = first;
    wr64(out.data() + 24, blocks);
    wr64(out.data() + 32, running);
    size_t pos = 40;
    std::memcpy(out.data() + pos, sm.data(), n);
    pos += n;
    for (uint64_t i = 0; i < blocks * 3; ++i) wr32(out.data() + pos + i * 4, planes[i]);
    pos += blocks * 12;
    for (uint64_t i = 0; i < supers; ++i) wr32(out.data() + pos + i * 4, sp[i]);
    pos += supers * 4;
    if (!exps.empty()) std::memcpy(out.data() + pos, exps.data(), exps.size());
    out.back() = 0;
    return out;
}

// Independent structural validation + direct per-lane decoder.
static bool ref_decode(const uint8_t *blob, size_t len, std::vector<uint16_t> &words, bool &tail_ok) {
    tail_ok = true;
    if (!blob || len < 41) return false;
    if (std::memcmp(blob, "HMZ3", 4) != 0) return false;
    if (rd32(blob + 4) != 3) return false;
    const uint64_t n = rd64(blob + 8);
    const uint8_t first = blob[16];
    for (int i = 17; i < 24; ++i)
        if (blob[i] != 0) return false;
    const uint64_t blocks = rd64(blob + 24);
    const uint64_t esc = rd64(blob + 32);
    if (n == 0 || first > 249 || blocks != (n + 31) / 32 || esc > n) return false;
    const uint64_t supers = (blocks + 7) / 8;
    if (len != 40 + n + blocks * 12 + supers * 4 + esc + 1) return false;
    if (blob[len - 1] != 0) return false;
    const uint8_t *sm = blob + 40;
    const uint8_t *planes = sm + n;
    const uint8_t *sp = planes + blocks * 12;
    const uint8_t *exps = sp + supers * 4;
    if ((n & 31u) != 0) {
        const uint32_t mask = (1u << unsigned(n & 31u)) - 1u;
        const uint8_t *last = planes + (blocks - 1) * 12;
        for (unsigned k = 0; k < 3; ++k)
            if (rd32(last + k * 4) & ~mask) tail_ok = false;
        if (!tail_ok) return false;
    }
    uint64_t running = 0;
    std::vector<uint32_t> bases(blocks, 0);
    for (uint64_t b = 0; b < blocks; ++b) {
        if ((b & 7) == 0 && rd32(sp + (b >> 3) * 4) != uint32_t(running)) return false;
        bases[b] = uint32_t(running);
        const uint32_t p0 = rd32(planes + b * 12);
        const uint32_t p1 = rd32(planes + b * 12 + 4);
        const uint32_t p2 = rd32(planes + b * 12 + 8);
        running += uint32_t(__builtin_popcount(p0 & p1 & p2));
        if (running > esc) return false;
    }
    if (running != esc) return false;
    words.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t b = i / 32;
        const unsigned lane = unsigned(i % 32);
        const uint32_t p0 = rd32(planes + b * 12);
        const uint32_t p1 = rd32(planes + b * 12 + 4);
        const uint32_t p2 = rd32(planes + b * 12 + 8);
        const uint32_t mask = p0 & p1 & p2;
        unsigned code = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) |
                        (((p2 >> lane) & 1u) << 2);
        unsigned e = (unsigned(first) + code) & 0xffu;
        if ((mask >> lane) & 1u) {
            const uint64_t at = bases[b] + __builtin_popcount(mask & ((1u << lane) - 1u));
            e = exps[at];
        }
        const uint8_t s = sm[i];
        words[i] = uint16_t((s & 0x7fu) | (e << 7) | ((s & 0x80u) << 8));
    }
    return true;
}

static std::vector<uint16_t> rand_bf16(size_t n, uint64_t seed, int low_exp = -1) {
    std::mt19937_64 rng(seed);
    std::vector<uint16_t> w(n);
    for (size_t i = 0; i < n; ++i) {
        if (low_exp >= 0)
            w[i] = uint16_t(((low_exp + int(rng() % 7)) << 7) | (rng() & 0x7fu) |
                            ((rng() & 1u) << 15));
        else if ((rng() % 100) < 88) {
            unsigned e = 120u + unsigned(rng() % 7u);
            w[i] = uint16_t((e << 7) | (rng() & 0x7fu) | ((rng() & 1u) << 15));
        } else {
            w[i] = uint16_t(rng() & 0xffffu);
        }
    }
    return w;
}

static void test_reference_cross_check() {
    // All 65536 BF16 bit patterns with several `first` choices.
    std::vector<uint16_t> all(65536);
    for (size_t i = 0; i < all.size(); ++i) all[i] = uint16_t(i);
    for (int ff : {-1, 0, 1, 120, 249}) {
        std::vector<uint8_t> blob;
        bool enc = hm::zip3v2_encode(all.data(), all.size(), blob, ff);
        check(enc, "encode all 65536 ff=" + std::to_string(ff));
        auto ref = ref_encode(all, ff);
        check(blob == ref, "encoder byte-exact vs independent ref ff=" + std::to_string(ff));
        std::vector<uint16_t> dec, rdec;
        check(hm::zip3v2_decode_words(blob.data(), blob.size(), dec) && dec == all,
              "decode all 65536 ff=" + std::to_string(ff));
        bool tail = false;
        check(ref_decode(ref.data(), ref.size(), rdec, tail) && rdec == all && tail,
              "independent decoder all 65536 ff=" + std::to_string(ff));
        if (ff != -1 && (ff == 120 || ff == 0 || ff == 249)) {
            hm::hm_zip3_v2 view{};
            check(hm::zip3v2_view(blob.data(), blob.data(), blob.size(), 65536ull * 2, view),
                  "view all 65536 ff=" + std::to_string(ff));
            bool strips = true;
            for (size_t i = 0; i < 65536; i += 8) {
                auto s = hm::unzip8(view, hm::zip_block(view, i >> 5), i);
                uint16_t w[8];
                std::memcpy(w, &s, sizeof(w));
                for (unsigned j = 0; j < 8; ++j)
                    if (w[j] != all[i + j]) strips = false;
                // Scalar unzip in block.
                for (unsigned j = 0; j < 8; ++j)
                    if (hm::unzip(view, i + j) != all[i + j]) strips = false;
            }
            check(strips, "unzip8/strip and scalar unzip all bits ff=" + std::to_string(ff));
        }
    }

    // No-escape and all-escape extremes (all lanes escaped exercises count=8).
    {
        std::vector<uint16_t> noesc(8192);
        for (size_t i = 0; i < noesc.size(); ++i) noesc[i] = uint16_t((120u << 7) | (i & 0x7f));
        std::vector<uint8_t> p;
        check(hm::zip3v2_encode(noesc.data(), noesc.size(), p, 120), "encode no-escape");
        check(rd64(p.data() + 32) == 0 && p.size() == hm::zip3v2_exact_size(noesc.size(), 0),
              "no-escape header/count exact");
        std::vector<uint16_t> d;
        check(hm::zip3v2_decode_words(p.data(), p.size(), d) && d == noesc, "decode no-escape");
        check(p == ref_encode(noesc, 120), "no-escape bytes vs ref");
    }
    {
        std::vector<uint16_t> allesc(4096);
        for (size_t i = 0; i < allesc.size(); ++i)
            allesc[i] = uint16_t((((i & 1) ? 0u : 2u) << 7) | (i & 0x7f));
        std::vector<uint8_t> p;
        check(hm::zip3v2_encode(allesc.data(), allesc.size(), p, 249), "encode all-escape");
        check(rd64(p.data() + 32) == allesc.size(), "all-escape esc_count");
        check(p.size() == hm::zip3v2_exact_size(allesc.size(), allesc.size()),
              "all-escape exact size");
        std::vector<uint16_t> d;
        check(hm::zip3v2_decode_words(p.data(), p.size(), d) && d == allesc, "decode all-escape");
        check(p == ref_encode(allesc, 249), "all-escape bytes vs ref");
    }
}

static void test_geometry_and_bases() {
    std::vector<size_t> lens = {1, 2, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                                255, 256, 257, 511, 512, 513, 1023, 1024, 2047, 2048, 2049,
                                4095, 4096, 8192};
    for (size_t n = 1; n <= 300; ++n) lens.push_back(n);
    std::sort(lens.begin(), lens.end());
    lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
    for (size_t n : lens) {
        auto w = rand_bf16(n, 0x3000u + n);
        for (int ff : {-1, 0, 120, 249}) {
            std::vector<uint8_t> p;
            if (!hm::zip3v2_encode(w.data(), w.size(), p, ff)) {
                check(false, "encode geometry n=" + std::to_string(n));
                continue;
            }
            auto ref = ref_encode(w, ff);
            if (p != ref) check(false, "geometry bytes n=" + std::to_string(n) + " ff=" +
                                           std::to_string(ff));
            const uint64_t blocks = hm::zip3v2_blocks(n);
            const uint64_t supers = hm::zip3v2_supers(blocks);
            const uint64_t esc = rd64(p.data() + 32);
            if (p.size() != 40 + n + blocks * 12 + supers * 4 + esc + 1)
                check(false, "geometry size n=" + std::to_string(n));
            std::vector<uint16_t> d, rd;
            bool tail = false;
            if (!hm::zip3v2_decode_words(p.data(), p.size(), d) || d != w)
                check(false, "geometry decode n=" + std::to_string(n));
            if (!ref_decode(p.data(), p.size(), rd, tail) || rd != w || !tail)
                check(false, "geometry ref decode n=" + std::to_string(n));
            if ((n & 31u) == 0) {
                hm::hm_zip3_v2 v{};
                if (!hm::zip3v2_view(p.data(), p.data(), p.size(), n * 2ull, v)) {
                    check(false, "geometry view n=" + std::to_string(n));
                    continue;
                }
                // Check every block base equals the reference prefix.
                uint32_t running = 0;
                for (uint64_t b = 0; b < blocks; ++b) {
                    if (hm::zip3v2_block_base(v, size_t(b)) != running ||
                        hm::zip3v2_block_base_u32(v, uint32_t(b)) != running)
                        check(false, "geometry block base n=" + std::to_string(n));
                    const uint32_t *pl = v.planes + b * 3;
                    running += uint32_t(__builtin_popcount(pl[0] & pl[1] & pl[2]));
                }
                // Full scalar unzip on smaller cases.
                if (n <= 513) {
                    bool ok = true;
                    for (size_t i = 0; i < n; ++i)
                        if (hm::unzip(v, i) != w[i]) ok = false;
                    if (!ok) check(false, "geometry scalar unzip n=" + std::to_string(n));
                }
            }
        }
    }
    check(true, "geometry finished");
}

static void expect_reject(const std::vector<uint8_t> &blob, const std::string &label) {
    std::vector<uint16_t> w;
    if (hm::zip3v2_decode_words(blob.data(), blob.size(), w)) {
        check(false, "decode accepted malformed: " + label);
        return;
    }
    bool tail = false;
    std::vector<uint16_t> rw;
    if (ref_decode(blob.data(), blob.size(), rw, tail)) {
        check(false, "independent decoder accepted malformed: " + label);
        return;
    }
    check(true, "malformed rejected: " + label);
}

static void test_fail_closed() {
    auto words = rand_bf16(1024, 0xdeadbeefu);
    std::vector<uint8_t> good;
    check(hm::zip3v2_encode(words.data(), words.size(), good, -1), "negative base encode");
    expect_reject({}, "empty");
    expect_reject(std::vector<uint8_t>(40, 0), "40 bytes");
    expect_reject(std::vector<uint8_t>(41, 0), "41 zero bytes");
    const auto base = good;
    auto mut = [&](auto fn) {
        auto b = base;
        fn(b);
        return b;
    };
    expect_reject(mut([](auto &b) { b[0] ^= 1; }), "magic");
    expect_reject(mut([](auto &b) { wr32(b.data() + 4, 2); }), "version 2");
    expect_reject(mut([](auto &b) { wr32(b.data() + 4, 4); }), "version 4");
    expect_reject(mut([](auto &b) { wr32(b.data() + 4, 0xffffffffu); }), "version all ones");
    expect_reject(mut([](auto &b) { wr64(b.data() + 8, 0); }), "n=0");
    expect_reject(mut([](auto &b) { wr64(b.data() + 8, rd64(b.data() + 8) - 1); }), "n-1");
    expect_reject(mut([](auto &b) { wr64(b.data() + 8, rd64(b.data() + 8) + 1); }), "n+1");
    expect_reject(mut([](auto &b) { wr64(b.data() + 8, ~uint64_t(0)); }), "n=all ones");
    expect_reject(mut([](auto &b) { b[16] = 250; }), "first=250");
    expect_reject(mut([](auto &b) { b[16] = 255; }), "first=255");
    for (int i = 17; i < 24; ++i)
        expect_reject(mut([i](auto &b) { b[i] = 1; }), "pad byte " + std::to_string(i));
    expect_reject(mut([](auto &b) { wr64(b.data() + 24, rd64(b.data() + 24) - 1); }), "blocks-1");
    expect_reject(mut([](auto &b) { wr64(b.data() + 24, rd64(b.data() + 24) + 1); }), "blocks+1");
    expect_reject(mut([](auto &b) { wr64(b.data() + 32, rd64(b.data() + 32) + 1); }), "esc+1");
    expect_reject(mut([](auto &b) {
        if (rd64(b.data() + 32) > 0) wr64(b.data() + 32, rd64(b.data() + 32) - 1);
    }), "esc-1");
    expect_reject(mut([](auto &b) { wr64(b.data() + 32, rd64(b.data() + 8) + 1); }), "esc>n");
    expect_reject(mut([](auto &b) { b.pop_back(); }), "truncated");
    expect_reject(mut([](auto &b) { b.back() = 1; }), "nonzero sentinel");
    expect_reject(mut([](auto &b) { b.push_back(0); }), "extra trailing byte");

    // Canonical super_prefix mutations (n=1024 -> 4 superblocks).
    const uint64_t blocks = hm::zip3v2_blocks(words.size());
    const uint64_t supers = hm::zip3v2_supers(blocks);
    const size_t sp_off = 40 + words.size() + blocks * 12;
    check(supers == 4, "negative base has 4 superblocks");
    expect_reject(mut([&](auto &b) { wr32(b.data() + sp_off, 1); }), "super_prefix[0]=1");
    expect_reject(mut([&](auto &b) {
        wr32(b.data() + sp_off + 4, rd32(b.data() + sp_off + 4) + 1);
    }), "super_prefix[1]+1");
    expect_reject(mut([&](auto &b) {
        auto v = rd32(b.data() + sp_off + 4);
        if (v) wr32(b.data() + sp_off + 4, v - 1);
    }), "super_prefix[1]-1");
    expect_reject(mut([&](auto &b) {
        wr32(b.data() + sp_off + 12, rd32(b.data() + sp_off + 12) + 1);
    }), "super_prefix[last]+1");

    // Tail padding bits in each plane for n=33.
    {
        auto w33 = rand_bf16(33, 0x33u);
        std::vector<uint8_t> p33;
        check(hm::zip3v2_encode(w33.data(), w33.size(), p33, -1), "encode n=33");
        const uint64_t blocks33 = hm::zip3v2_blocks(33);
        const size_t last_plane = 40 + 33 + (blocks33 - 1) * 12;
        for (unsigned k = 0; k < 3; ++k) {
            auto bad = p33;
            wr32(bad.data() + last_plane + k * 4, rd32(bad.data() + last_plane + k * 4) | (1u << 1));
            expect_reject(bad, "tail padding plane " + std::to_string(k));
        }
    }

    // zip3v2_view fail-closed conditions.
    hm::hm_zip3_v2 view{};
    check(hm::zip3v2_view(good.data(), good.data(), good.size(), words.size() * 2, view),
          "base view accepts");
    check(!hm::zip3v2_view(good.data(), good.data() + 1, good.size(), words.size() * 2, view),
          "view rejects misaligned dev planes");
    check(!hm::zip3v2_view(good.data(), good.data() + 2, good.size(), words.size() * 2, view),
          "view rejects misaligned dev 2");
    check(!hm::zip3v2_view(good.data(), good.data() + 3, good.size(), words.size() * 2, view),
          "view rejects misaligned dev 3");
    check(!hm::zip3v2_view(good.data(), good.data(), good.size(), words.size() * 2 - 2, view),
          "view rejects logical mismatch");
    check(!hm::zip3v2_view(good.data(), nullptr, good.size(), words.size() * 2, view),
          "view rejects null dev");
    check(!hm::zip3v2_view(nullptr, good.data(), good.size(), words.size() * 2, view),
          "view rejects null host");
    {
        auto w33 = rand_bf16(33, 0x34u);
        std::vector<uint8_t> p33;
        check(hm::zip3v2_encode(w33.data(), w33.size(), p33, -1), "encode n=33 view");
        check(!hm::zip3v2_view(p33.data(), p33.data(), p33.size(), 33ull * 2, view),
              "view rejects n%32!=0");
    }
}

static float bf2f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0;
    std::memcpy(&f, &u, 4);
    return f;
}

static void ref_gemv(const std::vector<uint16_t> &w, const std::vector<uint16_t> &x,
                     std::vector<float> &y, uint32_t m, uint32_t n, uint32_t k) {
    y.assign(size_t(m) * n, 0.f);
    for (uint32_t row = 0; row < n; ++row) {
        for (uint32_t r = 0; r < m; ++r) {
            float lane_sum[32]{};
            for (uint32_t lane = 0; lane < 32; ++lane) {
                float acc[4]{};
                for (uint32_t group = lane; group < k / 8; group += 32) {
                    for (unsigned j = 0; j < 8; ++j) {
                        const size_t wi = size_t(row) * k + size_t(group) * 8 + j;
                        const size_t xi = size_t(r) * k + size_t(group) * 8 + j;
                        acc[j % 4] = fmaf(bf2f(w[wi]), bf2f(x[xi]), acc[j % 4]);
                    }
                }
                lane_sum[lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
            for (unsigned mask = 16; mask >= 1; mask >>= 1) {
                float next[32];
                for (unsigned l = 0; l < 32; ++l) next[l] = lane_sum[l] + lane_sum[l ^ mask];
                std::memcpy(lane_sum, next, sizeof(lane_sum));
            }
            y[size_t(r) * n + row] = lane_sum[0];
        }
    }
}

static void test_cpu_gemv() {
    struct Shape { uint32_t m, n, k; };
    const Shape shapes[] = {{1, 3, 32}, {1, 5, 96}, {2, 4, 128}, {2, 5, 256},
                            {3, 3, 288}, {1, 7, 512}, {2, 3, 1024}, {1, 2, 2048}};
    std::mt19937_64 rng(0x9911u);
    for (const auto &sh : shapes) {
        std::vector<uint16_t> w(size_t(sh.n) * sh.k), x(size_t(sh.m) * sh.k);
        auto to_bf16 = [](float f) {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            return uint16_t(u >> 16);
        };
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = to_bf16(float(int(rng() % 4001) - 2000) * 0.0009765625f);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = to_bf16(float(int(rng() % 4001) - 2000) * 0.0009765625f);
        std::vector<uint8_t> p;
        check(hm::zip3v2_encode(w.data(), w.size(), p, -1),
              "encode cpu gemv m=" + std::to_string(sh.m) + " n=" + std::to_string(sh.n) +
                  " k=" + std::to_string(sh.k));
        hm::hm_zip3_v2 view{};
        check(hm::zip3v2_view(p.data(), p.data(), p.size(), w.size() * 2ull, view),
              "view cpu gemv");
        std::vector<float> got(size_t(sh.m) * sh.n, 0.f), ref;
        check(hm::zip3v2_cpu_gemv_ref(reinterpret_cast<const hm_bf16 *>(x.data()), view,
                                      got.data(), sh.m, sh.n, sh.k),
              "cpu gemv call");
        ref_gemv(w, x, ref, sh.m, sh.n, sh.k);
        bool same = true;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &got[i], 4);
            std::memcpy(&b, &ref[i], 4);
            if (a != b) same = false;
        }
        check(same, "cpu gemv 0-ULP m=" + std::to_string(sh.m) + " n=" + std::to_string(sh.n) +
                        " k=" + std::to_string(sh.k));
    }
}

// Simulate gfx1151 dense_rows_v2 / dense_pair_split_v2 / prefill_v2 address math.
static void test_gpu_index_mapping() {
    std::vector<uint32_t> ks = {32, 64, 96, 128, 256, 288, 512, 768, 1024, 1280, 2048, 5120};
    for (uint32_t k : ks) {
        const uint32_t n = 5;
        auto w = rand_bf16(size_t(n) * k, 0x555u + k);
        std::vector<uint8_t> blob;
        check(hm::zip3v2_encode(w.data(), w.size(), blob, -1),
              "encode mapping k=" + std::to_string(k));
        hm::hm_zip3_v2 view{};
        check(hm::zip3v2_view(blob.data(), blob.data(), blob.size(), w.size() * 2ull, view),
              "view mapping k=" + std::to_string(k));
        bool ok = true;
        for (uint32_t row = 0; row < n; ++row) {
            const size_t row_base = size_t(row) * k;
            if ((k & 255u) == 0) {
                // dense_rows_v2 Aligned256 / dense_pair_split_v2 Aligned256 mapping.
                const uint8_t *row_sm = view.sign_mantissa + row_base;
                const uint32_t *row_planes = view.planes + 3 * (row_base >> 5);
                const uint32_t *row_super = view.super_prefix + (row_base >> 8);
                for (uint32_t col = 0; col < k; col += 256) {
                    for (uint32_t lane = 0; lane < 32; ++lane) {
                        const uint32_t q = lane >> 2, s = lane & 3u;
                        const uint32_t plane_base = (col >> 4) + (col >> 5);
                        const uint32_t plane_idx = plane_base + (lane - (lane >> 2));
                        const uint32_t block_in_row = (col >> 5) + q;
                        const size_t block = size_t(row_base >> 5) + block_in_row;
                        if (s < 3 && (row_planes + plane_idx) != (view.planes + 3 * block + s))
                            ok = false;
                        const size_t elem = row_base + col + (lane << 3);
                        if (row_sm + (col + (lane << 3)) != view.sign_mantissa + elem) ok = false;
                        if (row_super[col >> 8] != view.super_prefix[(row_base + col) >> 8]) ok = false;
                        if (((row_base + col) & 255u) != 0) ok = false;
                        if (size_t((lane & 3u) << 3) != (elem & 31u)) ok = false;
                        if (hm::zip3v2_block_base(view, block) !=
                            view.super_prefix[block >> 3] +
                                [&] {
                                    uint32_t sum = 0;
                                    for (size_t b = (block >> 3) << 3; b < block; ++b)
                                        sum += uint32_t(__builtin_popcount(
                                            view.planes[3 * b] & view.planes[3 * b + 1] &
                                            view.planes[3 * b + 2]));
                                    return sum;
                                }())
                            ok = false;
                    }
                }
            } else {
                // fetch8_v2 general block-aligned mapping (k%32==0, k%256!=0).
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    for (uint32_t j = lane * 8; j < k; j += 256) {
                        const size_t i = row_base + j;
                        const size_t block = i >> 5;
                        const size_t block_off = i & 31u;
                        if ((lane & 3u) * 8u != block_off) ok = false;
                        if (hm::zip3v2_block_base(view, block) !=
                            view.super_prefix[block >> 3] +
                                [&] {
                                    uint32_t sum = 0;
                                    for (size_t b = (block >> 3) << 3; b < block; ++b)
                                        sum += uint32_t(__builtin_popcount(
                                            view.planes[3 * b] & view.planes[3 * b + 1] &
                                            view.planes[3 * b + 2]));
                                    return sum;
                                }())
                            ok = false;
                    }
                }
            }
        }
        if (!ok) check(false, "GPU dense address mapping k=" + std::to_string(k));
    }
    check(true, "GPU dense address mapping checked");

    // prefill_v2 mapping: Rows 64/128, Cols 64, 256 threads, step 64.
    for (unsigned Rows : {64u, 128u}) {
        const unsigned Cols = 64, stride = 32;
        for (uint32_t k : {64u, 96u, 128u, 256u, 512u}) {
            auto w = rand_bf16(size_t(Cols) * k, 0x777u + k + Rows);
            std::vector<uint8_t> blob;
            hm::zip3v2_encode(w.data(), w.size(), blob, -1);
            hm::hm_zip3_v2 view{};
            hm::zip3v2_view(blob.data(), blob.data(), blob.size(), w.size() * 2ull, view);
            bool ok = true;
            for (uint32_t t = 0; t < 256; ++t) {
                const unsigned strip = t & 7u;
                const unsigned first = t >> 3;
                for (size_t z = 0; z < k; z += 64) {
                    const size_t offset = z + size_t(strip) * 8u;
                    if (offset >= k) continue;
                    // Within a quad, strips are {0..3} or {4..7}, and the block index is identical.
                    for (unsigned j = 0; j < Cols / stride; ++j) {
                        const unsigned c = first + j * stride;
                        if (c >= Cols) continue;
                        const size_t i = size_t(c) * k + offset;
                        if ((i & 31u) != (size_t(strip & 3u) << 3)) ok = false;
                    }
                    // Check quad-wide block consistency for the four lanes t&~3..+3.
                    if ((t & 3u) == 0) {
                        const size_t i0 = size_t(first) * k + offset;
                        const size_t b0 = i0 >> 5;
                        for (unsigned s = 1; s < 4; ++s) {
                            const unsigned tt = (t & ~3u) + s;
                            const unsigned st2 = tt & 7u;
                            const size_t off2 = z + size_t(st2) * 8u;
                            if (off2 >= k) continue;
                            const size_t i2 = size_t(first) * k + off2;
                            if ((i2 >> 5) != b0) ok = false;
                        }
                    }
                    // Coverage of x rows and weight rows by strip+first.
                    if (t < 8) {
                        std::vector<int> xcount(Rows, 0), wcount(Cols, 0);
                        for (unsigned th = 0; th < 256; ++th) {
                            if ((th & 7u) != strip) continue;
                            const unsigned f = th >> 3;
                            for (unsigned j = 0; j < Rows / stride; ++j) {
                                const unsigned r = f + j * stride;
                                if (r < Rows) ++xcount[r];
                            }
                            for (unsigned j = 0; j < Cols / stride; ++j) {
                                const unsigned c = f + j * stride;
                                if (c < Cols) ++wcount[c];
                            }
                        }
                        for (int c : xcount) if (c != 1) ok = false;
                        for (int c : wcount) if (c != 1) ok = false;
                    }
                }
            }
            if (!ok) check(false, "GPU prefill address mapping Rows=" + std::to_string(Rows) +
                                     " k=" + std::to_string(k));
        }
    }
    check(true, "GPU prefill address mapping checked");
}

static void test_k_dense_rows_formula() {
    bool ok = true;
    for (uint32_t k : {32u, 64u, 96u, 128u, 288u, 512u, 2048u, 5120u}) {
        for (uint32_t n : {1u, 7u, 129280u}) {
            if (uint64_t(n) * (k >> 5) > UINT32_MAX) continue;
            for (uint32_t row : {0u, 1u, n / 2, n - 1}) {
                const uint64_t row_base_old = uint64_t(row) * k;
                const uint32_t row_block = row * (k >> 5);
                if (uint64_t(row_block) << 5 != row_base_old) ok = false;
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    for (uint32_t j = lane * 8u; j < k; j += 256u) {
                        const uint64_t old_i = row_base_old + j;
                        if ((row_block + (j >> 5)) != (old_i >> 5)) ok = false;
                        if ((j & 31u) != (old_i & 31u)) ok = false;
                        if (((uint64_t(row_block) << 5) + j) != old_i) ok = false;
                    }
                }
            }
        }
    }
    // x strip addressing for Rows=1/8 and first row blocks.
    for (uint32_t k : {32u, 96u, 512u, 5120u}) {
        const uint32_t k8 = k >> 3;
        for (uint32_t first : {0u, 8u, 4096u}) {
            for (unsigned r = 0; r < 8; ++r) {
                for (uint32_t j = 0; j < k; j += 8) {
                    const uint64_t old_strip = (uint64_t(first) * k + uint64_t(r) * k + j) >> 3;
                    const uint64_t new_strip = uint64_t(first) * k8 + r * k8 + (j >> 3);
                    if (old_strip != new_strip) ok = false;
                }
            }
        }
    }
    check(ok, "k_dense_rows_v2 32-bit row/block/strip formula exactness");
}

// Wave32 superblock prefix scan simulation.
static void test_wave_prefix_scan() {
    std::mt19937_64 rng(0x1234u);
    bool ok = true;
    for (int iter = 0; iter < 200; ++iter) {
        uint32_t cnt[8];
        for (auto &c : cnt) c = uint32_t(rng() % 33);
        uint32_t total[32], incl[32];
        for (unsigned l = 0; l < 32; ++l) total[l] = incl[l] = cnt[l >> 2];
        for (unsigned d : {4u, 8u, 16u}) {
            uint32_t nt[32], ni[32];
            for (unsigned l = 0; l < 32; ++l) {
                const uint32_t adj = total[l ^ d];
                ni[l] = incl[l] + ((l & d) ? adj : 0);
                nt[l] = total[l] + adj;
            }
            std::memcpy(total, nt, sizeof(total));
            std::memcpy(incl, ni, sizeof(incl));
        }
        uint32_t super_base = uint32_t(rng() % 1000000);
        uint32_t prefix = 0;
        for (unsigned q = 0; q < 8; ++q) {
            for (unsigned s = 0; s < 4; ++s) {
                const uint32_t got = super_base + (incl[q * 4 + s] - cnt[q]);
                if (got != super_base + prefix) ok = false;
            }
            prefix += cnt[q];
        }
    }
    check(ok, "wave32 superblock prefix scan independent simulation");
}

int main() {
    test_reference_cross_check();
    test_geometry_and_bases();
    test_fail_closed();
    test_cpu_gemv();
    test_gpu_index_mapping();
    test_k_dense_rows_formula();
    test_wave_prefix_scan();
    std::printf("REVIEW ZIP3V2 SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
