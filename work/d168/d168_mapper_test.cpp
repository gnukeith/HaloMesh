// D168 host tests: byte-invertible streaming routed-W2 -> A139 HMNL mapper,
// deep validation/corruption controls, independent dense oracle, A139 kernel
// host replay (source included read-only), exception tags, rank split 75/75/74,
// padding, exact inverse and memory accounting. No HIP, no weights, synthetic
// bytes only. Build with -std=c++20 -ffp-contract=off -fno-fast-math.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#include "d168_mapper.hpp"

// --------------------------- A139 w2.hip host replay -----------------------
static int replay_mode = 3;
static uint32_t bits_of(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}
static float float_of(uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
static float replay_flush(float x) {
    return (bits_of(x) & 0x7fffffffu) < 0x800000u
               ? std::copysign(0.0f, x)
               : x;
}
static float replay_in(float x) { return (replay_mode & 1) ? x : replay_flush(x); }
static float replay_out(float x) { return (replay_mode & 2) ? x : replay_flush(x); }
static float replay_add(float a, float b) {
    return replay_out(replay_in(a) + replay_in(b));
}
static float replay_mul(float a, float b) {
    return replay_out(replay_in(a) * replay_in(b));
}
static float replay_mac(float a, float b, float c) {
    return replay_out(std::fma(replay_in(a), replay_in(b), replay_in(c)));
}

struct Dim {
    unsigned x = 1, y = 1, z = 1;
};
static Dim threadIdx{1, 1, 1}, blockIdx{0, 0, 0}, blockDim{256, 1, 1}, gridDim{1, 1, 1};
static bool replay_staging = false;
static void atomicOr(uint32_t *p, uint32_t x) { *p |= x; }

#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (replay_staging) return; } while (false)
#define __fadd_rn replay_add
#define __fmul_rn replay_mul
#define __fmaf_rn replay_mac
#include "w2.hip"
#undef __device__
#undef __forceinline__
#undef __global__
#undef __shared__
#undef __syncthreads
#undef __fadd_rn
#undef __fmul_rn
#undef __fmaf_rn

static std::vector<float> replay_y;

template <int GMAX>
static uint32_t run_replay(const std::vector<uint8_t> &lay,
                           const std::vector<uint32_t> &masks,
                           const std::vector<float> &act,
                           const std::vector<float> &asc,
                           int N, int G, int K_live, uint32_t U,
                           unsigned threads = 256,
                           unsigned block_y = 1, unsigned block_z = 1,
                           int grid_x_override = -1,
                           int grid_z_override = 1) {
    size_t npos = N > 0 ? size_t(N) : size_t(0);
    replay_y.assign(npos * size_t(U) + 2, float_of(0x7fc00001u));
    uint32_t err = 0;
    blockDim = Dim{threads, block_y, block_z};
    uint32_t gx = N > 0 ? uint32_t((N + 63) / 64) : 1u;
    if (grid_x_override >= 0) gx = uint32_t(grid_x_override);
    gridDim = Dim{gx, U, uint32_t(grid_z_override)};
    const uint8_t *lay_ptr = lay.empty() ? nullptr : lay.data();
    const uint32_t *mask_ptr = masks.empty() ? nullptr : masks.data();
    const float *act_ptr = act.empty() ? nullptr : act.data();
    const float *asc_ptr = asc.empty() ? nullptr : asc.data();
    float *y_ptr = replay_y.empty() ? nullptr : replay_y.data() + 1;
    for (unsigned by = 0; by < U; ++by) {
        for (unsigned bz = 0; bz < uint32_t(grid_z_override); ++bz) {
            for (unsigned bx = 0; bx < gx; ++bx) {
                blockIdx = Dim{bx, by, bz};
                for (bool first : {true, false}) {
                    replay_staging = first;
                    for (unsigned t = 0; t < threads; ++t) {
                        threadIdx = Dim{t, 0, 0};
                        hm_w2_nm_fast8<GMAX>(lay_ptr, mask_ptr, act_ptr, asc_ptr,
                                             y_ptr, N, G, K_live, &err);
                    }
                }
            }
        }
    }
    replay_staging = false;
    return err;
}

// -------------------------- independent oracle -----------------------------
static bool o_is_sub(uint32_t u) {
    return (u & 0x7f800000u) == 0u && (u & 0x007fffffu) != 0u;
}
static float o_flush(float x) {
    uint32_t u = bits_of(x);
    return o_is_sub(u) ? float_of(u & 0x80000000u) : x;
}
static float o_in(float x, int mode) { return (mode & 1) ? x : o_flush(x); }
static float o_out(float x, int mode) { return (mode & 2) ? x : o_flush(x); }
static float o_add(float a, float b, int mode) {
    return o_out(o_in(a, mode) + o_in(b, mode), mode);
}
static float o_mul(float a, float b, int mode) {
    return o_out(o_in(a, mode) * o_in(b, mode), mode);
}
static float o_fma(float a, float b, float c, int mode) {
    return o_out(std::fma(o_in(a, mode), o_in(b, mode), o_in(c, mode)), mode);
}
static float o_e2m1(uint32_t c) {
    uint32_t m = c & 7u;
    uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return float_of(magnitude | ((c & 8u) << 28));
}
static float o_e8m0(uint8_t s) {
    return float_of(s == 0 ? 0x00400000u : (uint32_t(s) << 23));
}

struct OracleOut {
    bool ok = true;
    std::vector<uint32_t> ybits;
};

static OracleOut oracle_shard(const std::vector<hm_d168::NativeView> &srcs,
                              const hm_d168::ShardSpec &spec,
                              const std::vector<uint32_t> &masks,
                              const std::vector<float> &act,
                              const std::vector<float> &asc,
                              uint32_t U, int mode) {
    OracleOut out;
    const uint32_t N = srcs.at(0).N;
    const uint32_t G = spec.groups;
    out.ybits.assign(size_t(N) * U, 0);
    for (uint32_t e = 0; e < U; ++e) {
        const hm_d168::NativeView &src = srcs.at(e);
        if (src.N != N || src.G_total < uint64_t(spec.start_group) + G) {
            out.ok = false;
            return out;
        }
        for (uint32_t n = 0; n < N; ++n) {
            float partial[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t g = 0; g < G; ++g) {
                const size_t a = size_t(e) * G + g;
                const uint32_t mask = masks[a];
                const uint64_t gg = uint64_t(spec.start_group) + g;
                const uint64_t wbase = (uint64_t(n) * src.G_total + gg) * 16u;
                float p[4] = {0, 0, 0, 0};
                bool preserve = false;
                for (uint32_t j = 0; j < 32; ++j) {
                    const float x = act[a * 32u + j];
                    const uint32_t mag = bits_of(x) & 0x7fffffffu;
                    preserve |= mag != 0u && mag < (25u << 23);
                    const bool live = ((mask >> j) & 1u) != 0u;
                    if (!live && !preserve) continue;
                    const uint8_t byte = src.weight[size_t(wbase + (j >> 1))];
                    const uint8_t nib = (j & 1u) ? uint8_t(byte >> 4) : uint8_t(byte & 0x0fu);
                    const float wv = o_e2m1(nib);
                    const uint32_t q = (j / 2u) % 4u;
                    p[q] = o_fma(x, wv, p[q], mode);
                }
                const float v = o_add(o_add(p[0], p[1], mode),
                                      o_add(p[2], p[3], mode), mode);
                const uint8_t sb = src.scale[size_t(uint64_t(n) * src.G_total + gg)];
                const float ws = o_e8m0(sb);
                const float term = o_mul(o_mul(v, asc[a], mode), ws, mode);
                partial[g & 7u] = o_add(partial[g & 7u], term, mode);
            }
            float v[4];
            for (int i = 0; i < 4; ++i) v[i] = o_add(partial[i], partial[i + 4], mode);
            const float z = o_add(o_add(v[0], v[2], mode),
                                  o_add(v[1], v[3], mode), mode);
            if (!std::isfinite(z)) out.ok = false;
            out.ybits[size_t(e) * N + n] = bits_of(z);
        }
    }
    return out;
}

// ------------------------------- helpers -----------------------------------
struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 32);
    }
};

struct Synth {
    uint32_t N = 0;
    uint32_t G_total = 0;
    std::vector<uint8_t> weight;
    std::vector<uint8_t> scale;
};

static Synth make_synth(uint32_t N, uint32_t G_total, uint64_t seed, bool allow255) {
    Synth s;
    s.N = N;
    s.G_total = G_total;
    Rng rng{seed ? seed : 1};
    s.weight.resize(size_t(N) * G_total * 16u);
    s.scale.resize(size_t(N) * G_total);
    for (auto &b : s.weight) b = uint8_t(rng.next());
    for (auto &b : s.scale) {
        uint32_t r = rng.next();
        if (allow255 && (r & 31u) == 0u)
            b = uint8_t((r & 64u) ? 255u : 0u);
        else
            b = uint8_t(104u + (r % 28u));
    }
    return s;
}

static hm_d168::NativeView view_of(const Synth &s) {
    return hm_d168::NativeView{s.weight.data(), s.scale.data(),
                               uint64_t(s.weight.size()), uint64_t(s.scale.size()),
                               s.N, s.G_total};
}
static hm_d168::MutableNativeView mut_view_of(std::vector<uint8_t> &w,
                                              std::vector<uint8_t> &sc,
                                              uint32_t N, uint32_t G) {
    return hm_d168::MutableNativeView{w.data(), sc.data(),
                                      uint64_t(w.size()), uint64_t(sc.size()), N, G};
}

static int g_checks = 0;
static int g_fails = 0;
static void check(bool ok, const std::string &name, const std::string &detail = "") {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s%s%s\n", name.c_str(), detail.empty() ? "" : " : ",
                    detail.c_str());
    }
}
static void section_pass(const char *name, int before, const std::string &detail = "") {
    std::printf("PASS %s checks=%d%s%s\n", name, g_checks - before,
                detail.empty() ? "" : " ", detail.c_str());
}

struct CaseStat {
    int cases = 0;
    uint64_t rows = 0;
};

static void make_acts(uint32_t U, uint32_t G, uint32_t K_live,
                      const std::vector<uint32_t> &masks,
                      const std::vector<float> &asc_in,
                      std::vector<float> &act, std::vector<float> &asc,
                      Rng &rng) {
    act.assign(size_t(U) * G * 32u, 0.0f);
    asc.assign(size_t(U) * G, 1.0f);
    for (uint32_t e = 0; e < U; ++e) {
        for (uint32_t g = 0; g < G; ++g) {
            const size_t a = size_t(e) * G + g;
            const uint32_t used = (g == G - 1) ? (K_live - 32u * (G - 1u)) : 32u;
            uint32_t m = masks[a] & (used == 32u ? 0xffffffffu : ((1u << used) - 1u));
            for (uint32_t j = 0; j < 32; ++j) {
                if ((m >> j) & 1u) {
                    uint32_t r = rng.next();
                    uint32_t exp = 120u + (r % 6u);  // 2^-7 .. 2^-2
                    uint32_t mant = rng.next() & 0x7fffffu;
                    float v = float_of(((r & 1u) ? 0x80000000u : 0u) |
                                       (exp << 23) | mant);
                    if (rng.next() % 17u == 0u) v = 0.0f;
                    act[a * 32u + j] = v;
                } else {
                    act[a * 32u + j] = (rng.next() & 1u) ? -0.0f : 0.0f;
                }
            }
            uint32_t sr = rng.next();
            uint32_t se = 120u + (sr % 7u);  // positive finite binary powers
            asc[a] = asc_in.empty() ? float_of(se << 23) : asc_in[a];
        }
    }
}

static void make_masks(uint32_t U, uint32_t G, uint32_t K_live, int pattern,
                       Rng &rng, std::vector<uint32_t> &masks) {
    masks.assign(size_t(U) * G, 0);
    for (uint32_t e = 0; e < U; ++e) {
        for (uint32_t g = 0; g < G; ++g) {
            const size_t a = size_t(e) * G + g;
            const uint32_t used = (g == G - 1) ? (K_live - 32u * (G - 1u)) : 32u;
            if (pattern == 0) {
                masks[a] = used == 32u ? 0xffffffffu : ((1u << used) - 1u);
            } else if (pattern == 1) {
                masks[a] = 0;
            } else if (pattern == 2) {
                uint32_t m = 0;
                for (uint32_t j = 0; j < used; ++j)
                    if ((rng.next() % 3u) == 0u) m |= 1u << j;
                masks[a] = m;
            } else {
                masks[a] = (g & 1u) ? 0u : (used == 32u ? 0xffffffffu : ((1u << used) - 1u));
            }
        }
    }
}

static void concat_record(std::vector<uint8_t> &lay, const std::vector<uint8_t> &rec) {
    lay.insert(lay.end(), rec.begin(), rec.end());
}

// Map a shard for U slots, run A139 host replay and compare to independent
// oracle on the original native bytes. Returns false on any mismatch.
template <int GMAX>
static bool differential_case(uint32_t N, uint32_t total_k, uint32_t ranks,
                              uint32_t g_max, uint32_t U, int mode, int pattern,
                              uint64_t seed, const std::string &name,
                              CaseStat &stat) {
    std::vector<hm_d168::ShardSpec> specs;
    std::string err;
    if (!hm_d168::split_k_groups(total_k, ranks, g_max, specs, err)) {
        check(false, name + "_split", err);
        return false;
    }
    hm_d168::ShardMapper mapper(g_max);
    bool all_ok = true;
    for (const auto &spec : specs) {
        std::vector<Synth> slots;
        slots.reserve(U);
        for (uint32_t e = 0; e < U; ++e) {
            Synth s = make_synth(N, uint32_t((uint64_t(total_k) + 31u) / 32u),
                                 seed + e * 977u + spec.rank * 31u, false);
            // valid kernel scales: 104..131, no 255
            slots.push_back(std::move(s));
        }
        std::vector<hm_d168::NativeView> views;
        views.reserve(U);
        for (auto &s : slots) views.push_back(view_of(s));
        std::vector<uint8_t> lay;
        for (uint32_t e = 0; e < U; ++e) {
            std::vector<uint8_t> rec;
            if (!mapper.map_shard(views[e], spec, views[e].G_total, rec, err)) {
                check(false, name + "_map", err);
                return false;
            }
            concat_record(lay, rec);
        }
        Rng rng{seed ^ (0x9e3779b97f4a7c15ull + spec.rank * 1234u)};
        std::vector<uint32_t> masks;
        make_masks(U, spec.groups, spec.k_live, pattern, rng, masks);
        std::vector<float> act, asc;
        make_acts(U, spec.groups, spec.k_live, masks, {}, act, asc, rng);
        replay_mode = mode;
        uint32_t kerr = run_replay<GMAX>(lay, masks, act, asc, int(N), int(spec.groups),
                                         int(spec.k_live), U);
        if (kerr != 0u) {
            check(false, name + "_kernel_status", std::to_string(kerr));
            return false;
        }
        if (replay_y.size() < size_t(U) * N + 2 ||
            bits_of(replay_y.front()) != 0x7fc00001u ||
            bits_of(replay_y.back()) != 0x7fc00001u) {
            check(false, name + "_bounds");
            return false;
        }
        OracleOut o = oracle_shard(views, spec, masks, act, asc, U, mode);
        if (!o.ok) {
            check(false, name + "_oracle_nonfinite");
            return false;
        }
        bool eq = true;
        for (uint32_t e = 0; e < U && eq; ++e) {
            for (uint32_t n = 0; n < N; ++n) {
                uint32_t got = bits_of(replay_y[1 + size_t(e) * N + n]);
                uint32_t want = o.ybits[size_t(e) * N + n];
                if (got != want) {
                    check(false, name + "_bit_mismatch",
                          "slot=" + std::to_string(e) + " row=" + std::to_string(n) +
                              " mode=" + std::to_string(mode) +
                              " got=" + std::to_string(got) + " want=" + std::to_string(want));
                    eq = false;
                    break;
                }
            }
        }
        if (!eq) all_ok = false;
        else {
            ++stat.cases;
            stat.rows += uint64_t(U) * N;
        }
    }
    check(all_ok, name + "_differential");
    return all_ok;
}

// Rewrite header CRC after deliberate field mutations so the field check itself
// is exercised rather than the CRC check.
static void fix_header_crc(std::vector<uint8_t> &b) {
    hm_d168::put32(b, 120, hm_d168::crc32_hdr(b.data(), 120));
}

// ------------------------------- tests -------------------------------------
static void test_geometry_and_splits() {
    int before = g_checks;
    std::vector<hm_d168::ShardSpec> specs;
    std::string err;
    bool ok = hm_d168::split_k_groups(7168, 3, hm_d168::kA139GMax, specs, err);
    check(ok, "split_7168_3");
    check(specs.size() == 3, "split_count");
    if (specs.size() == 3) {
        check(specs[0].rank == 0 && specs[1].rank == 1 && specs[2].rank == 2, "split_ranks");
        check(specs[0].start_group == 0 && specs[1].start_group == 75 &&
                  specs[2].start_group == 150, "split_starts_75_75_74");
        check(specs[0].groups == 75 && specs[1].groups == 75 && specs[2].groups == 74,
              "split_groups_75_75_74");
        check(specs[0].k_live == 2400 && specs[1].k_live == 2400 &&
                  specs[2].k_live == 2368, "split_k_live_2400_2400_2368");
        uint32_t total_g = 0;
        uint32_t total_k = 0;
        for (const auto &s : specs) {
            total_g += s.groups;
            total_k += s.k_live;
            check(s.groups <= hm_d168::kA139GMax, "split_each_le_75");
            check(s.k_live > (s.groups - 1u) * 32u && s.k_live <= s.groups * 32u,
                  "split_klive_contract");
        }
        check(total_g == 224, "split_total_groups_224");
        check(total_k == 7168, "split_total_k_7168");
    }
    // Failure controls
    check(!hm_d168::split_k_groups(7168, 0, 75, specs, err) && err == "bad_ranks",
          "split_bad_ranks0");
    check(!hm_d168::split_k_groups(7168, 9, 75, specs, err) && err == "bad_ranks",
          "split_bad_ranks9");
    check(!hm_d168::split_k_groups(0, 3, 75, specs, err) && err == "bad_total_k",
          "split_bad_total_k");
    check(!hm_d168::split_k_groups(64, 3, 75, specs, err) && err == "shard_empty",
          "split_shard_empty");
    check(!hm_d168::split_k_groups(7168, 1, 75, specs, err) && err == "g_max_exceeded",
          "split_gmax_exceeded_r1");
    check(!hm_d168::split_k_groups(7168, 2, 75, specs, err) && err == "g_max_exceeded",
          "split_gmax_exceeded_r2");
    // Tail partition preserves K tail only in final shard.
    ok = hm_d168::split_k_groups(150, 2, 75, specs, err);
    check(ok && specs.size() == 2 && specs[0].groups == 3 && specs[0].k_live == 96 &&
              specs[1].groups == 2 && specs[1].start_group == 3 &&
              specs[1].k_live == 54, "split_tail_150_2");
    // M loader rank facts: 512 whole experts / 3 ranks -> 171,171,170; byte
    // column split of 3584/3 -> 1195,1195,1194, not 16-byte group aligned.
    uint32_t base_e = 512u / 3u, rem_e = 512u % 3u;
    check(base_e == 170u && rem_e == 2u, "loader_expert_512_3");
    uint32_t er[3] = {base_e + 1u, base_e + 1u, base_e};
    check(er[0] == 171 && er[1] == 171 && er[2] == 170, "loader_expert_171_171_170");
    uint32_t base_w = 3584u / 3u, rem_w = 3584u % 3u;
    uint32_t wr[3] = {base_w + 1u, base_w + 1u, base_w};
    check(base_w == 1194u && rem_w == 2u, "loader_weight_col_3584_3");
    check(wr[0] == 1195 && wr[1] == 1195 && wr[2] == 1194, "loader_weight_1195_1195_1194");
    check((wr[0] % 16u) != 0u, "loader_weight_unaligned_16B");
    // A139 kernel template bound check: 224 groups cannot fit <75>.
    check(224 > hm_d168::kA139GMax, "native_224_exceeds_a139_gmax");
    section_pass("geometry_and_splits", before);
}

static void test_roundtrip_dims() {
    int before = g_checks;
    CaseStat stat;
    struct C {
        uint32_t N, total_k, ranks, g_max;
        uint64_t seed;
        const char *name;
    } cases[] = {
        {1536, 7168, 3, 75, 0x1680001ull, "prod_N1536_K7168_R3"},
        {37, 150, 2, 75, 0x1680002ull, "oddN37_tail150_R2"},
        {1, 7, 1, 75, 0x1680003ull, "N1_tail7"},
        {255, 64, 1, 75, 0x1680004ull, "oddN255_G2"},
        {256, 32, 1, 75, 0x1680005ull, "N256_G1"},
        {129, 33, 1, 75, 0x1680006ull, "N129_tail33"},
        {1537, 64, 1, 75, 0x1680007ull, "oddN1537_G2"},
        {64, 96, 1, 75, 0x1680008ull, "N64_G3"},
        {31, 64, 1, 75, 0x1680009ull, "oddN31_G2"},
        {65, 224 * 32, 3, 75, 0x168000aull, "N65_K7168_R3"},
    };
    for (const auto &c : cases) {
        std::vector<hm_d168::ShardSpec> specs;
        std::string err;
        bool ok = hm_d168::split_k_groups(c.total_k, c.ranks, c.g_max, specs, err);
        check(ok, std::string("roundtrip_split_") + c.name, err);
        if (!ok) continue;
        Synth src = make_synth(c.N, uint32_t((uint64_t(c.total_k) + 31u) / 32u),
                               c.seed, true);
        hm_d168::ShardMapper mapper(c.g_max);
        std::vector<std::vector<uint8_t>> recs;
        for (const auto &sp : specs) {
            std::vector<uint8_t> rec;
            ok = mapper.map_shard(view_of(src), sp, src.G_total, rec, err);
            check(ok, std::string("roundtrip_map_") + c.name + "_r" + std::to_string(sp.rank),
                  err);
            if (!ok) continue;
            hm_d168::Geometry q;
            std::string ge;
            hm_d168::compute_geometry(c.N, sp.groups, q, ge);
            uint64_t want_size = 128u + q.body_bytes;
            check(rec.size() == want_size, std::string("roundtrip_size_") + c.name);
            check(mapper.scratch_bytes() == q.block_stride,
                  std::string("roundtrip_scratch_") + c.name,
                  std::to_string(mapper.scratch_bytes()) + " vs " +
                      std::to_string(q.block_stride));
            // Header structural+deep+expected geometry/padding, all 32 columns.
            std::string verr;
            ok = hm_d168::validate_panel(rec, int(sp.rank), int(c.N), int(sp.groups),
                                         int(sp.k_live), c.g_max, true, verr);
            check(ok, std::string("roundtrip_validate_") + c.name + "_r" +
                           std::to_string(sp.rank), verr);
            // Explicit padding spot checks independent of validator.
            const uint8_t *blk = rec.data() + 128;
            bool pads_zero = true;
            for (uint64_t i = c.N; i < q.scale_stride; ++i)
                if (blk[i] != 0) pads_zero = false;
            for (uint32_t j = 0; j < 32; ++j) {
                const uint8_t *col = blk + q.scale_stride + uint64_t(j) * q.col_stride;
                for (uint64_t i = q.col_bytes; i < q.col_stride; ++i)
                    if (col[i] != 0) pads_zero = false;
                if ((c.N & 1u) && ((col[q.col_bytes - 1] >> 4) != 0)) pads_zero = false;
            }
            check(pads_zero, std::string("roundtrip_pads_") + c.name + "_r" +
                                 std::to_string(sp.rank));
            recs.push_back(std::move(rec));
        }
        if (recs.size() != specs.size()) continue;
        std::vector<uint8_t> outw(src.weight.size(), uint8_t(0x5a));
        std::vector<uint8_t> outs(src.scale.size(), uint8_t(0xa5));
        hm_d168::MutableNativeView dst = mut_view_of(outw, outs, c.N, src.G_total);
        // Batch publish simulation: validate every shard before touching dst.
        bool all_valid = true;
        for (size_t r = 0; r < specs.size(); ++r) {
            std::string verr;
            if (!hm_d168::validate_panel(recs[r], int(specs[r].rank), int(c.N),
                                         int(specs[r].groups), int(specs[r].k_live),
                                         c.g_max, true, verr))
                all_valid = false;
        }
        check(all_valid, std::string("roundtrip_batch_prevalidate_") + c.name);
        if (all_valid) {
            for (size_t r = 0; r < specs.size(); ++r) {
                ok = mapper.unmap_shard(recs[r], dst, src.G_total, specs[r], err);
                check(ok, std::string("roundtrip_unmap_") + c.name + "_r" +
                               std::to_string(specs[r].rank), err);
            }
        }
        check(outw == src.weight, std::string("roundtrip_weight_exact_") + c.name);
        check(outs == src.scale, std::string("roundtrip_scale_exact_") + c.name);
        ++stat.cases;
        stat.rows += uint64_t(c.N) * specs.size();
    }
    section_pass("roundtrip_dims", before,
                 "cases=" + std::to_string(stat.cases) +
                     " rows=" + std::to_string(stat.rows));
}

static void test_corruption_and_padding() {
    int before = g_checks;
    const uint32_t N = 17, G = 2, K = 60;
    Synth src = make_synth(N, G, 0x168c0deull, true);
    hm_d168::ShardMapper mapper(75);
    hm_d168::ShardSpec sp{0, 0, G, K};
    std::vector<uint8_t> orig;
    std::string err;
    check(mapper.map_shard(view_of(src), sp, G, orig, err), "corrupt_map", err);
    auto validate = [&](const std::vector<uint8_t> &b, int erank, int eN, int eG,
                        int eK, uint32_t gmax, bool deep, std::string &e) {
        return hm_d168::validate_panel(b, erank, eN, eG, eK, gmax, deep, e);
    };
    std::string e;
    check(validate(orig, 0, N, G, K, 75, true, e), "corrupt_valid_base", e);
    check(!validate(orig, 1, N, G, K, 75, true, e) && e == "rank_mismatch",
          "corrupt_rank_mismatch", e);
    check(!validate(orig, 0, N + 1, G, K, 75, true, e) && e == "expected_N",
          "corrupt_expected_N", e);
    check(!validate(orig, 0, N, G + 1, K, 75, true, e) && e == "expected_G",
          "corrupt_expected_G", e);
    check(!validate(orig, 0, N, G, K + 1, 75, true, e) && e == "expected_klive",
          "corrupt_expected_klive", e);
    check(!validate(orig, 0, N, G, K, 1, true, e) && e == "g_max_exceeded",
          "corrupt_gmax", e);

    std::vector<uint8_t> m;
    auto expect_err = [&](const std::vector<uint8_t> &b, bool deep, const char *want) {
        std::string err2;
        bool ok = validate(b, 0, -1, -1, -1, 75, deep, err2);
        check(!ok && err2 == want, std::string("corrupt_") + want + (deep ? "_deep" : "_shallow"),
              err2);
    };

    m = orig; m.resize(127); expect_err(m, false, "short_header");
    m = orig; m[0] ^= 1; expect_err(m, false, "bad_magic");
    m = orig; m[4] ^= 1; fix_header_crc(m); expect_err(m, false, "bad_version");
    m = orig; m[6] ^= 1; fix_header_crc(m); expect_err(m, false, "bad_hdr_align");
    m = orig; m[8] ^= 1; fix_header_crc(m); expect_err(m, false, "bad_hdr_align");
    m = orig; m[10] = 1; fix_header_crc(m); expect_err(m, false, "bad_flags");
    m = orig; m[14] = 1; fix_header_crc(m); expect_err(m, false, "reserved_nonzero");
    m = orig; m[28] = 1; fix_header_crc(m); expect_err(m, false, "reserved_nonzero");
    m = orig; m[72] = 1; fix_header_crc(m); expect_err(m, false, "reserved_nonzero");
    m = orig; m[124] = 1; fix_header_crc(m); expect_err(m, false, "reserved_nonzero");
    m = orig; m[120] ^= 1; expect_err(m, false, "header_crc");
    m = orig; hm_d168::put32(m, 16, 0); fix_header_crc(m); expect_err(m, false, "bad_dims");
    m = orig; hm_d168::put32(m, 20, 0); fix_header_crc(m); expect_err(m, false, "bad_dims");
    m = orig; hm_d168::put32(m, 24, 0); fix_header_crc(m); expect_err(m, false, "bad_dims");
    m = orig; hm_d168::put32(m, 16, hm_d168::kMaxNA139 + 1); fix_header_crc(m);
    expect_err(m, false, "dims_too_large");
    m = orig; hm_d168::put32(m, 20, hm_d168::kMaxG + 1); fix_header_crc(m);
    expect_err(m, false, "dims_too_large");
    m = orig; hm_d168::put32(m, 20, 0x08000000u); fix_header_crc(m);
    expect_err(m, false, "dims_too_large");  // G bound before G*32 multiply
    m = orig; hm_d168::put32(m, 24, 32); fix_header_crc(m);  // <= (G-1)*32
    expect_err(m, false, "bad_klive");
    m = orig; hm_d168::put32(m, 24, 65); fix_header_crc(m);  // > G*32
    expect_err(m, false, "bad_klive");
    m = orig; hm_d168::put32(m, 16, 130); fix_header_crc(m);  // stride fields stale
    expect_err(m, false, "bad_stride_fields");
    m = orig; hm_d168::put64(m, 32, hm_d168::get64(m.data() + 32) + 1); fix_header_crc(m);
    expect_err(m, false, "bad_stride_fields");
    m = orig; hm_d168::put64(m, 40, hm_d168::get64(m.data() + 40) + 128); fix_header_crc(m);
    expect_err(m, false, "bad_stride_fields");
    m = orig; hm_d168::put64(m, 48, hm_d168::get64(m.data() + 48) + 128); fix_header_crc(m);
    expect_err(m, false, "bad_stride_fields");
    m = orig; hm_d168::put64(m, 56, hm_d168::get64(m.data() + 56) + 128); fix_header_crc(m);
    expect_err(m, false, "bad_stride_fields");

    // padding classes
    hm_d168::Geometry q;
    hm_d168::compute_geometry(N, G, q, e);
    m = orig; m[128 + N] = 1; expect_err(m, false, "scale_pad_nonzero");
    m = orig; m[128 + size_t(q.scale_stride + q.col_bytes)] = 1;
    expect_err(m, false, "col_pad_nonzero");
    m = orig; m[128 + size_t(q.scale_stride + q.col_bytes - 1)] |= 0x10;
    expect_err(m, false, "oddN_hi_pad_nonzero");

    // Size corruption
    m = orig; m.resize(m.size() - 1); expect_err(m, false, "size_mismatch");
    m = orig; m.push_back(0); expect_err(m, false, "size_mismatch");

    // Deep payload flip: shallow accepts, deep rejects, inverse refuses and
    // leaves destination untouched.
    m = orig; m[128] ^= 0x01;
    std::string shallow_e, deep_e;
    bool shallow_ok = validate(m, 0, N, G, K, 75, false, shallow_e);
    bool deep_ok = validate(m, 0, N, G, K, 75, true, deep_e);
    check(shallow_ok, "payload_flip_shallow_negative_control", shallow_e);
    check(!deep_ok && deep_e == "body_fnv64", "payload_flip_deep_rejects", deep_e);
    std::vector<uint8_t> dstw(src.weight.size(), uint8_t(0x5a));
    std::vector<uint8_t> dsts(src.scale.size(), uint8_t(0xa5));
    auto dview = mut_view_of(dstw, dsts, N, G);
    std::string un_err;
    bool un_ok = mapper.unmap_shard(m, dview, G, sp, un_err);
    check(!un_ok && un_err == "body_fnv64", "payload_flip_inverse_refused", un_err);
    bool untouched = true;
    for (auto b : dstw) if (b != 0x5a) untouched = false;
    for (auto b : dsts) if (b != 0xa5) untouched = false;
    check(untouched, "payload_flip_inverse_dst_untouched");

    // Header FNV field rebased with header CRC: shallow passes, deep rejects.
    m = orig; hm_d168::put64(m, 64, hm_d168::get64(m.data() + 64) ^ 1u); fix_header_crc(m);
    shallow_e.clear();
    shallow_ok = validate(m, 0, N, G, K, 75, false, shallow_e);
    deep_e.clear();
    deep_ok = validate(m, 0, N, G, K, 75, true, deep_e);
    check(shallow_ok && !deep_ok && deep_e == "body_fnv64", "fnv_header_corrupt_deep", deep_e);

    // Valid-code payload flip changes kernel result while shallow accepts.
    {
        Synth small = make_synth(64, 1, 0xabc123ull, false);
        for (auto &s : small.scale) s = 127;
        std::vector<uint8_t> rec;
        hm_d168::ShardSpec s1{0, 0, 1, 32};
        check(mapper.map_shard(view_of(small), s1, 1, rec, err), "witness_map", err);
        std::vector<uint32_t> masks{0xffffffffu};
        std::vector<float> act(32, 1.0f), asc{1.0f};
        for (auto &v : act) v = 1.0f;
        replay_mode = 3;
        uint32_t e0 = run_replay<75>(rec, masks, act, asc, 64, 1, 32, 1);
        check(e0 == 0, "witness_baseline_status");
        std::vector<uint32_t> y0;
        for (size_t i = 0; i < 64; ++i) y0.push_back(bits_of(replay_y[1 + i]));
        // Flip low nibble of column 0, row 0 (valid code, no padding change).
        std::vector<uint8_t> bad = rec;
        bad[128 + 128] ^= 0x01;
        std::string se, de;
        check(validate(bad, 0, 64, 1, 32, 75, false, se), "witness_shallow_accept");
        check(!validate(bad, 0, 64, 1, 32, 75, true, de) && de == "body_fnv64",
              "witness_deep_reject", de);
        uint32_t e1 = run_replay<75>(bad, masks, act, asc, 64, 1, 32, 1);
        bool diff = (e0 != e1);
        for (size_t i = 0; i < 64 && !diff; ++i)
            if (bits_of(replay_y[1 + i]) != y0[i]) diff = true;
        check(diff, "witness_valid_code_flip_changes_result");
    }

    // Mapper failure controls: bad geometry/spec/sizes clear staging.
    {
        std::vector<uint8_t> out(123, 0x7f);
        auto nv = view_of(src);
        hm_d168::NativeView bad_null = nv; bad_null.weight = nullptr;
        std::string me;
        check(!mapper.map_shard(bad_null, sp, G, out, me) && me == "null_native" && out.empty(),
              "map_reject_null", me);
        out.assign(123, 0x7f);
        hm_d168::NativeView bad_sz = nv; bad_sz.weight_bytes = nv.weight_bytes - 1;
        check(!mapper.map_shard(bad_sz, sp, G, out, me) && me == "native_size_mismatch" &&
                  out.empty(), "map_reject_size", me);
        out.assign(123, 0x7f);
        check(!mapper.map_shard(nv, sp, G + 1, out, me) && me == "total_groups_mismatch" &&
                  out.empty(), "map_reject_total_groups", me);
        out.assign(123, 0x7f);
        hm_d168::ShardSpec sgbad{0, 0, 76, 76 * 32};
        Synth big = make_synth(1, 76, 0x11ull, false);
        check(!mapper.map_shard(view_of(big), sgbad, 76, out, me) && me == "g_max_exceeded" &&
                  out.empty(), "map_reject_gmax", me);
        out.assign(123, 0x7f);
        hm_d168::ShardSpec srange{0, 2, 2, 64};
        check(!mapper.map_shard(nv, srange, G, out, me) && me == "groups_out_of_range" &&
                  out.empty(), "map_reject_range", me);
        out.assign(123, 0x7f);
        hm_d168::ShardSpec skbad{0, 0, G, 32};
        check(!mapper.map_shard(nv, skbad, G, out, me) && me == "bad_klive" &&
                  out.empty(), "map_reject_klive", me);
        out.assign(123, 0x7f);
        hm_d168::ShardSpec snonlast{0, 0, 1, 31};
        Synth s3 = make_synth(3, 2, 0x12ull, false);
        check(!mapper.map_shard(view_of(s3), snonlast, 2, out, me) &&
                  me == "nonlast_shard_tail" && out.empty(), "map_reject_nonlast_tail", me);
    }
    section_pass("corruption_and_padding", before);
}

static void test_sign_zero_witness() {
    int before = g_checks;
    using namespace hm_d168;
    const uint32_t N = 1, G = 24, K = 768, U = 1;
    Synth s;
    s.N = N;
    s.G_total = G;
    s.weight.assign(size_t(N) * G * 16u, 0u);
    s.scale.assign(size_t(N) * G, 127u);
    std::vector<uint32_t> masks(G, 0u);
    std::vector<float> act(size_t(G) * 32u, 0.0f);
    std::vector<float> asc(G, 1.0f);
    for (uint32_t l = 0; l < 8; ++l) {
        for (uint32_t a : {l, l + 8u}) {
            masks[a] = 1u;
            act[32u * a] = (a < 8u) ? float_of(0xbf800001u) : 1.0f;
            asc[a] = float_of(0x00800000u);
            s.weight[(a) * 16u + 0u] = 2u;  // low E2M1 code 2 = 1.0
        }
        const uint32_t a = l + 16u;
        masks[a] = 0x55u;
        for (uint32_t b = 0; b < 16; ++b) s.weight[a * 16u + b] = 0x88u;
        for (uint32_t q = 0; q < 4u; ++q) {
            act[32u * a + 2u * q] = float_of(0x00800000u);
            s.weight[a * 16u + q] = 0x89u;
        }
    }
    ShardMapper mapper(75);
    ShardSpec sp{0, 0, G, K};
    std::vector<uint8_t> rec;
    std::string err;
    bool ok = mapper.map_shard(view_of(s), sp, G, rec, err);
    check(ok, "sign_zero_map", err);
    if (!ok) return;
    std::vector<NativeView> views{view_of(s)};
    bool all_eq = true;
    uint32_t neg_zero_bits = 0;
    for (int mode = 0; mode < 4; ++mode) {
        replay_mode = mode;
        uint32_t ke = run_replay<75>(rec, masks, act, asc, int(N), int(G), int(K), U);
        OracleOut o = oracle_shard(views, sp, masks, act, asc, U, mode);
        if (ke != 0 || !o.ok) { all_eq = false; continue; }
        uint32_t got = bits_of(replay_y[1]);
        if (got != o.ybits[0]) {
            all_eq = false;
            check(false, "sign_zero_bit_mismatch",
                  "mode=" + std::to_string(mode) + " got=" + std::to_string(got) +
                      " want=" + std::to_string(o.ybits[0]));
        }
        if (mode == 2) neg_zero_bits = got;
    }
    check(all_eq, "sign_zero_replay_vs_oracle_modes0_3");
    check(neg_zero_bits == 0x80000000u, "sign_zero_negative_zero_witness");
    section_pass("sign_zero", before);
}

static void test_kernel_differential() {
    int before = g_checks;
    CaseStat stat;
    // Production 3-rank split 75/75/74: modes 0..3, U=1 per rank, full/sparse.
    for (int mode = 0; mode < 4; ++mode) {
        for (int pattern = 0; pattern < 3; ++pattern) {
            std::string nm = "prod_rank_split_m" + std::to_string(mode) +
                             "_p" + std::to_string(pattern);
            differential_case<75>(1536, 7168, 3, 75, 1, mode, pattern,
                                  0x1680100ull + mode * 17u + pattern, nm, stat);
        }
    }
    // Production-size single shards with U=2 (both shards 75 and 74).
    differential_case<75>(1536, 2400, 1, 75, 2, 0, 2, 0x1680200ull, "prod_G75_U2", stat);
    differential_case<75>(1536, 2368, 1, 75, 1, 2, 2, 0x1680201ull, "prod_G74_U1", stat);
    // Synthetic dimensions, tails, odd N, U slots, 4 FP modes.
    struct C {
        uint32_t N, K, U;
        uint64_t seed;
        const char *name;
    } cases[] = {
        {37, 150, 2, 0x1680301ull, "N37_K150_U2"},
        {1, 7, 1, 0x1680302ull, "N1_K7_U1"},
        {255, 64, 2, 0x1680303ull, "N255_K64_U2"},
        {65, 257, 2, 0x1680304ull, "N65_K257_U2"},
        {129, 33, 1, 0x1680305ull, "N129_K33_U1"},
        {64, 96, 4, 0x1680306ull, "N64_K96_U4"},
        {31, 64, 1, 0x1680307ull, "N31_K64_U1"},
    };
    int ci = 0;
    for (const auto &c : cases) {
        for (int mode = 0; mode < 4; ++mode) {
            for (int pattern = 0; pattern < 3; ++pattern) {
                std::string nm = std::string(c.name) + "_m" + std::to_string(mode) +
                                 "_p" + std::to_string(pattern);
                differential_case<75>(c.N, c.K, 1, 75, c.U, mode, pattern,
                                      c.seed + uint64_t(ci * 101 + mode * 7 + pattern), nm,
                                      stat);
            }
        }
        ++ci;
    }
    // Rank split synthetic (5 groups -> 3,2; only final shard has tail).
    differential_case<75>(65, 150, 2, 75, 2, 0, 2, 0x1680401ull, "rank2_tail150_U2", stat);
    differential_case<75>(65, 150, 2, 75, 1, 3, 0, 0x1680402ull, "rank2_tail150_full_m3", stat);
    section_pass("kernel_differential", before,
                 "cases=" + std::to_string(stat.cases) +
                     " rows=" + std::to_string(stat.rows));
}

// Helper to build a baseline tag-test case with N=65,G=9,K=257,U=1.
struct TagCase {
    uint32_t N = 65, G = 9, K = 257, U = 1;
    Synth src;
    std::vector<uint8_t> rec;
    std::vector<uint32_t> masks;
    std::vector<float> act, asc;
};

static TagCase make_tag_case(uint64_t seed) {
    TagCase t;
    t.src = make_synth(t.N, t.G, seed, false);
    for (auto &s : t.src.scale) s = 127;
    for (auto &b : t.src.weight) b = 0x72;  // deterministic nonzero E2M1 codes
    hm_d168::ShardMapper mapper(75);
    hm_d168::ShardSpec sp{0, 0, t.G, t.K};
    std::string err;
    if (!mapper.map_shard(view_of(t.src), sp, t.G, t.rec, err))
        check(false, "tag_map", err);
    Rng rng{seed ^ 0x55aa55aaull};
    make_masks(t.U, t.G, t.K, 0, rng, t.masks);
    make_acts(t.U, t.G, t.K, t.masks, {}, t.act, t.asc, rng);
    return t;
}

static void test_exception_tags() {
    int before = g_checks;
    using namespace hm_d168;
    TagCase t = make_tag_case(0x168e0001ull);
    const uint32_t sync = 0xffffffffu;
    auto run = [&](const std::vector<uint8_t> &lay, const std::vector<uint32_t> &masks,
                   const std::vector<float> &act, const std::vector<float> &asc,
                   int N, int G, int K, uint32_t U, unsigned threads = 256,
                   unsigned by = 1, unsigned bz = 1, int gx = -1, int gz = 1) {
        replay_mode = 3;
        return run_replay<75>(lay, masks, act, asc, N, G, K, U, threads, by, bz, gx, gz);
    };
    uint32_t e = run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U);
    check(e == 0, "tag_baseline_ok", std::to_string(e));
    // Shape tags
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U, 128) ==
              hm_nm::shape, "tag_shape_threads128");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U, 512) ==
              hm_nm::shape, "tag_shape_threads512");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U, 256, 2, 1) ==
              hm_nm::shape, "tag_shape_block_y");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U, 256, 1, 2) ==
              hm_nm::shape, "tag_shape_block_z");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U, 256, 1, 1,
              1) == hm_nm::shape, "tag_shape_grid_x");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U, 256, 1, 1,
              -1, 2) == hm_nm::shape, "tag_shape_grid_z");
    check(run(t.rec, t.masks, t.act, t.asc, 0, int(t.G), int(t.K), t.U, 256, 1, 1, 1) ==
              hm_nm::shape, "tag_shape_N0");
    check(run(t.rec, t.masks, t.act, t.asc, -1, int(t.G), int(t.K), t.U, 256, 1, 1, 1) ==
              hm_nm::shape, "tag_shape_Nneg");
    check(run(t.rec, t.masks, t.act, t.asc, 1000001, int(t.G), int(t.K), t.U, 256, 1, 1,
              1) == hm_nm::shape, "tag_shape_Ntoo_large");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), 0, int(t.K), t.U) == hm_nm::shape,
          "tag_shape_G0");
    check(run(t.rec, t.masks, t.act, t.asc, int(t.N), 76, int(t.K), t.U) == hm_nm::shape,
          "tag_shape_G76");
    for (int kbad : {-1, 0, 256, 289, 2147483647}) {
        check(run(t.rec, t.masks, t.act, t.asc, int(t.N), int(t.G), kbad, t.U) ==
                  hm_nm::shape, "tag_shape_K" + std::to_string(kbad));
    }

    // Activity tags
    {
        auto masks = t.masks;
        auto act = t.act;
        masks[0] &= ~1u;  // live nonzero act bit cleared
        act[0] = 1.0f;
        check(run(t.rec, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) ==
                  hm_nm::activity, "tag_activity_missing_live_bit");
    }
    {
        auto masks = t.masks;
        auto act = t.act;
        const size_t a = t.G - 1;
        masks[a] = 3u;  // used=1, bit1 is tail
        act[a * 32u + 1] = 0.0f;
        check(run(t.rec, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) ==
                  hm_nm::activity, "tag_activity_tail_mask_bit");
    }
    {
        auto masks = t.masks;
        auto act = t.act;
        const size_t a = t.G - 1;
        masks[a] = 1u;
        act[a * 32u + 1] = 1.0f;  // tail value nonzero with mask bit clear
        check(run(t.rec, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) ==
                  hm_nm::activity, "tag_activity_tail_value");
    }
    for (uint32_t nb : {0x7fc00000u, 0x7f800000u, 0xff800000u}) {
        auto masks = t.masks;
        auto act = t.act;
        masks[2] = 0;
        act[32u * 2 + 3] = float_of(nb);
        act[32u * 2 + 4] = 0.0f;
        check(run(t.rec, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) ==
                  hm_nm::activity, "tag_activity_nonfinite_hidden");
    }
    {
        // Conservative in-range mask with chosen zero activations is valid.
        auto masks = t.masks;
        auto act = t.act;
        masks[0] = sync;
        for (uint32_t j = 0; j < 32; ++j) act[j] = (j & 1u) ? -0.0f : 0.0f;
        check(run(t.rec, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) == 0,
              "tag_activity_conservative_mask");
    }

    // Scale tags
    {
        auto rec = t.rec;
        // row 0 of block 0 -> scale panel byte 0
        rec[128] = 255;
        check((run(rec, t.masks, t.act, t.asc, int(t.N), int(t.G), int(t.K), t.U) &
               hm_nm::scale) != 0, "tag_scale_255_live");
        // dead group 0: zero mask and zero activations; scale 255 still rejected
        auto masks = t.masks;
        auto act = t.act;
        masks[0] = 0;
        for (uint32_t j = 0; j < 32; ++j) act[j] = 0.0f;
        check((run(rec, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) &
               hm_nm::scale) != 0, "tag_scale_255_dead");
        // row 1 high byte of pair row0/row1: set block0 scale byte 1 to 255
        auto rec2 = t.rec;
        rec2[128 + 1] = 255;
        check((run(rec2, masks, act, t.asc, int(t.N), int(t.G), int(t.K), t.U) &
               hm_nm::scale) != 0, "tag_scale_255_dead_row1");
    }
    {
        const uint32_t bad_asc_bits[] = {0x00000000u, 0x80000000u, 0xbf800000u,
                                         0x3fc00000u, 0x40400000u, 0x7fc00000u,
                                         0x7f800000u};
        for (uint32_t b : bad_asc_bits) {
            auto asc = t.asc;
            auto masks = t.masks;
            auto act = t.act;
            masks[3] = 0;
            for (uint32_t j = 0; j < 32; ++j) act[32u * 3 + j] = 0.0f;
            asc[3] = float_of(b);
            check((run(t.rec, masks, act, asc, int(t.N), int(t.G), int(t.K), t.U) &
                   hm_nm::scale) != 0, "tag_scale_bad_asc_" + std::to_string(b));
        }
    }
    {
        auto masks = t.masks;
        auto act = t.act;
        auto asc = t.asc;
        masks[3] = 0;
        for (uint32_t j = 0; j < 32; ++j) act[32u * 3 + j] = 0.0f;
        asc[3] = float_of(0x00000001u);  // smallest positive subnormal power valid
        check(run(t.rec, masks, act, asc, int(t.N), int(t.G), int(t.K), t.U) == 0,
              "tag_scale_valid_subnormal_power");
        // scale 0 and 254 are valid scale bytes (for dead row0 output paths).
        auto rec = t.rec;
        for (uint32_t g = 0; g < t.G; ++g) {
            rec[128 + size_t(g) * (128u + 32u * 128u)] = (g & 1u) ? 254 : 0;
        }
        auto zmasks = t.masks;
        auto zact = t.act;
        for (size_t a = 0; a < zmasks.size(); ++a) {
            zmasks[a] = 0;
            for (uint32_t j = 0; j < 32; ++j) zact[a * 32u + j] = 0.0f;
        }
        check((run(rec, zmasks, zact, t.asc, int(t.N), int(t.G), int(t.K), t.U) &
               hm_nm::scale) == 0, "tag_scale_0_254_valid");
    }

    // Result tag: finite activation, valid scales, overflow in output.
    {
        Synth small = make_synth(64, 1, 0x168e0099ull, false);
        for (auto &s : small.scale) s = 254;  // 2^127
        for (auto &b : small.weight) b = 0x77;  // +6 code
        std::vector<uint8_t> rec;
        ShardMapper mapper(75);
        ShardSpec sp{0, 0, 1, 32};
        std::string err;
        check(mapper.map_shard(view_of(small), sp, 1, rec, err), "tag_result_map", err);
        std::vector<uint32_t> masks{1u};
        std::vector<float> act(32, 0.0f), asc{4.0f};
        act[0] = 1.0f;
        replay_mode = 3;
        uint32_t rerr = run_replay<75>(rec, masks, act, asc, 64, 1, 32, 1);
        check(rerr == hm_nm::result, "tag_result_overflow", std::to_string(rerr));
    }

    // Combined independent tags: missing live bit (activity) + invalid asc -1
    // on a dead group (scale, finite zero term) -> exact OR 2|4=6.
    {
        auto masks = t.masks;
        auto act = t.act;
        auto asc = t.asc;
        masks[0] &= ~1u;
        act[0] = 1.0f;
        masks[4] = 0;
        for (uint32_t j = 0; j < 32; ++j) act[32u * 4 + j] = 0.0f;
        asc[4] = -1.0f;
        replay_mode = 3;
        uint32_t ce = run_replay<75>(t.rec, masks, act, asc, int(t.N), int(t.G),
                                     int(t.K), t.U);
        check(ce == uint32_t(hm_nm::activity | hm_nm::scale), "tag_combined_activity_scale",
              std::to_string(ce));
    }

    // Stale tail mask and payload witness already covered; check shape only
    // invalid geometry returns shape bit alone.
    {
        replay_mode = 3;
        uint32_t s = run_replay<75>(t.rec, t.masks, t.act, t.asc, int(t.N), 76, int(t.K),
                                    t.U);
        check(s == hm_nm::shape, "tag_shape_only_bit", std::to_string(s));
    }
    section_pass("exception_tags", before);
}

static void test_cross_shard_and_conditional() {
    int before = g_checks;
    using namespace hm_d168;

    // A139 explicit <75> rejects full native G=224 with shape.
    {
        std::vector<uint8_t> dummy(1, 0);
        std::vector<uint32_t> m(1, 0);
        std::vector<float> a(1, 0.0f);
        replay_mode = 3;
        uint32_t s = run_replay<75>(dummy, m, a, a, 1536, 224, 7168, 1, 256, 1, 1, 1);
        check(s == hm_nm::shape, "cond_fullG_rejected_by_a139_gmax75",
              std::to_string(s));
    }

    // Cross-shard reduction mismatch witness: 3 shard partials use local
    // g%8, full native fast8 uses global g%8. Compare over seeds (bounded).
    uint32_t mismatch_best = 0, witness_seed = 0, witness_total = 0;
    for (uint32_t attempt = 0; attempt < 16; ++attempt) {
        uint32_t N = 65, Gtotal = 224, K = 7168;
        Synth src = make_synth(N, Gtotal, 0x16850000ull + attempt * 131u, false);
        for (auto &s : src.scale) s = uint8_t(120 + ((s + attempt) % 5u));
        Rng rng{0x16860000ull + attempt * 79u};
        std::vector<uint32_t> masks;
        make_masks(1, Gtotal, K, 2, rng, masks);
        std::vector<float> act, asc;
        make_acts(1, Gtotal, K, masks, {}, act, asc, rng);
        NativeView v = view_of(src);
        std::vector<NativeView> vs{v};
        ShardSpec full{0, 0, Gtotal, K};
        OracleOut ofull = oracle_shard(vs, full, masks, act, asc, 1, 3);
        if (!ofull.ok) continue;
        std::vector<ShardSpec> specs;
        std::string err;
        check(split_k_groups(K, 3, 75, specs, err), "cross_shard_split", err);
        std::vector<std::vector<float>> py;
        for (const auto &sp : specs) {
            std::vector<uint32_t> sm(masks.begin() + sp.start_group,
                                     masks.begin() + sp.start_group + sp.groups);
            std::vector<float> sa(act.begin() + size_t(sp.start_group) * 32u,
                                  act.begin() + size_t(sp.start_group + sp.groups) * 32u);
            std::vector<float> sasc(asc.begin() + sp.start_group,
                                    asc.begin() + sp.start_group + sp.groups);
            OracleOut part = oracle_shard(vs, sp, sm, sa, sasc, 1, 3);
            if (!part.ok) { check(false, "cross_shard_partial_nonfinite"); break; }
            std::vector<float> py1(N);
            for (uint32_t n = 0; n < N; ++n) py1[n] = float_of(part.ybits[n]);
            py.push_back(std::move(py1));
        }
        if (py.size() != 3) continue;
        uint32_t mism_seq = 0, mism_right = 0;
        for (uint32_t n = 0; n < N; ++n) {
            float seq = o_add(o_add(py[0][n], py[1][n], 3), py[2][n], 3);
            float right = o_add(py[0][n], o_add(py[1][n], py[2][n], 3), 3);
            if (bits_of(seq) != ofull.ybits[n]) ++mism_seq;
            if (bits_of(right) != ofull.ybits[n]) ++mism_right;
        }
        if (mism_seq > mismatch_best) {
            mismatch_best = mism_seq;
            witness_seed = 0x16850000ull + attempt * 131u;
            witness_total = mism_right > mism_seq ? mism_right : mism_seq;
        }
        if (mism_seq > 0) break;
    }
    check(mismatch_best > 0, "cross_shard_partials_differ_from_full_fast8",
          "rows=" + std::to_string(mismatch_best) + " seed=" +
              std::to_string(witness_seed) + " alt=" + std::to_string(witness_total));
    std::printf("INFO cross_shard_mismatch: max_rows_differ=%u of 65 seed=%u alt=%u\n",
                mismatch_best, witness_seed, witness_total);

    // Conditional option B: single full-K G=224 record with mapper configured
    // g_max=224 and host replay of template <224> (requires new explicit
    // instantiation/launch contract; not production A139 <75>).
    {
        uint32_t N = 65, Gtotal = 224, K = 7168;
        Synth src = make_synth(N, Gtotal, 0x16877001ull, false);
        ShardMapper mapper(224);
        ShardSpec sp{0, 0, Gtotal, K};
        std::vector<uint8_t> rec;
        std::string err;
        bool ok = mapper.map_shard(view_of(src), sp, Gtotal, rec, err);
        check(ok, "cond_fullG_map224", err);
        if (ok) {
            std::string verr;
            ok = validate_panel(rec, 0, int(N), int(Gtotal), int(K), 224, true, verr);
            check(ok, "cond_fullG_validate224", verr);
            check(!validate_panel(rec, 0, int(N), int(Gtotal), int(K), 75, true, verr) &&
                      verr == "g_max_exceeded", "cond_fullG_gmax75_reject", verr);
            Rng rng{0x16877002ull};
            std::vector<uint32_t> masks;
            make_masks(1, Gtotal, K, 2, rng, masks);
            std::vector<float> act, asc;
            make_acts(1, Gtotal, K, masks, {}, act, asc, rng);
            replay_mode = 3;
            uint32_t ke = run_replay<224>(rec, masks, act, asc, int(N), int(Gtotal), int(K), 1);
            check(ke == 0, "cond_fullG_kernel224_status", std::to_string(ke));
            std::vector<NativeView> vs{view_of(src)};
            OracleOut o = oracle_shard(vs, sp, masks, act, asc, 1, 3);
            bool eq = o.ok && ke == 0;
            if (eq)
                for (uint32_t n = 0; n < N; ++n)
                    if (bits_of(replay_y[1 + n]) != o.ybits[n]) { eq = false; break; }
            check(eq, "cond_fullG_kernel224_vs_oracle");
            // inverse exact for full-G conditional option
            std::vector<uint8_t> w(src.weight.size(), 0x5a), sc(src.scale.size(), 0xa5);
            auto dst = mut_view_of(w, sc, N, Gtotal);
            ok = mapper.unmap_shard(rec, dst, Gtotal, sp, err);
            check(ok && w == src.weight && sc == src.scale, "cond_fullG_inverse", err);
            // compare header overhead conditional vs sharded
            check(rec.size() == 128u + uint64_t(Gtotal) * (128u + 32u * 128u),
                  "cond_fullG_record_size");
        }
    }
    section_pass("cross_shard_and_conditional", before);
}

static void test_memory_accounting() {
    int before = g_checks;
    using namespace hm_d168;
    const u64 GiB = 1073741824ull;
    const u64 N = 1536, K = 7168, experts_per_layer = 512;
    const u64 per_native = N * (K / 2) + N * (K / 32);
    const u64 per_layout_3 = per_native + 3ull * 128ull;
    const u64 main_layers = 36, mtp_layers = 1, all_layers = 37;
    const u64 main_experts = main_layers * experts_per_layer;
    const u64 all_experts = all_layers * experts_per_layer;
    const u64 main_native = main_experts * per_native;
    const u64 main_layout = main_experts * per_layout_3;
    const u64 mtp_native = mtp_layers * experts_per_layer * per_native;
    const u64 mtp_layout = mtp_layers * experts_per_layer * per_layout_3;
    const u64 all_native = all_experts * per_native;
    const u64 all_layout = all_experts * per_layout_3;
    const u64 headers_all = all_experts * 3ull * 128ull;
    const u64 dense_w2 = 4ull * 5632ull * 22528ull * 2ull;
    const u64 shared_w2 = 37ull * 5632ull * 7168ull * 2ull;
    const u64 all_tensors = 258257436246ull;
    const u64 block_stride = 1536u + 32u * 768u;
    check(per_native == 5849088ull, "mem_per_native");
    check(per_layout_3 == 5849472ull, "mem_per_layout");
    check(N * (K / 2) == 5505024ull && N * (K / 32) == 344064ull, "mem_weight_scale_parts");
    check(main_native == 107810390016ull && main_layout == 107817467904ull, "mem_main36");
    check(mtp_native == 2994733056ull && mtp_layout == 2994929664ull, "mem_mtp1");
    check(all_native == 110805123072ull && all_layout == 110812397568ull, "mem_all37");
    check(headers_all == 7274496ull, "mem_all_headers");
    check(main_native + main_layout == 215627857920ull, "mem_main36_double");
    check(all_native + all_layout == 221617520640ull, "mem_all37_double");
    check(all_native + all_layout + block_stride == 221617546752ull,
          "mem_all37_double_plus_scratch");
    check(per_layout_3 - (per_native + 128ull) == 256ull &&
              all_experts * 256ull == 4849664ull, "mem_single_record_header_saving");
    check(dense_w2 == 1015021568ull, "mem_dense_w2");
    check(shared_w2 == 2987393024ull, "mem_shared_w2");
    check(all_native + dense_w2 + shared_w2 == 114807537664ull, "mem_total_w2");
    check(all_tensors == 258257436246ull, "mem_all_tensors");
    check(all_tensors - all_native + all_layout == 258264710742ull,
          "mem_all_model_plus_layout");
    check(all_layout + per_native + block_stride == 110818272768ull,
          "mem_all_layout_plus_one_expert_plus_scratch");
    check(512ull * (per_native + per_layout_3) == 5989662720ull, "mem_layer37_peak");
    check(block_stride == 26112ull, "mem_block_stride");
    // Conditional single-record (G=224) overhead: 128 vs 384 header bytes.
    const u64 all_layout_1rec = all_native + all_experts * 128ull;
    check(all_layout_1rec == 110807547904ull, "mem_all37_single_record");
    check(per_layout_3 - (per_native + 128ull) == 256ull, "mem_single_vs_3shard_overhead");

    std::printf("MEMORY per_expert_native=%llu per_expert_layout_3shard=%llu header_3shard=384 block_scratch=%llu\n",
                (unsigned long long)per_native, (unsigned long long)per_layout_3,
                (unsigned long long)block_stride);
    std::printf("MEMORY main36_native=%llu main36_layout=%llu main36_peak_double=%llu\n",
                (unsigned long long)main_native, (unsigned long long)main_layout,
                (unsigned long long)(main_native + main_layout));
    std::printf("MEMORY mtp1_native=%llu mtp1_layout=%llu\n",
                (unsigned long long)mtp_native, (unsigned long long)mtp_layout);
    std::printf("MEMORY all37_native=%llu all37_layout=%llu all37_peak_double=%llu headers=%llu\n",
                (unsigned long long)all_native, (unsigned long long)all_layout,
                (unsigned long long)(all_native + all_layout),
                (unsigned long long)headers_all);
    std::printf("MEMORY dense_w2_bf16=%llu shared_w2_bf16=%llu routed_plus_dense_shared_w2=%llu all_tensors=%llu\n",
                (unsigned long long)dense_w2, (unsigned long long)shared_w2,
                (unsigned long long)(all_native + dense_w2 + shared_w2),
                (unsigned long long)all_tensors);
    std::printf("MEMORY all_layout_plus_one_native_expert_plus_scratch=%llu layer37_source_plus_layout_peak=%llu\n",
                (unsigned long long)(all_layout + per_native + block_stride),
                (unsigned long long)(512ull * (per_native + per_layout_3)));
    std::printf("MEMORY all37_single_record_layout=%llu all37_single_record_headers=%llu\n",
                (unsigned long long)all_layout_1rec,
                (unsigned long long)(all_experts * 128ull));
    std::printf("INFO all37_native_GiB=%.3f all37_layout_GiB=%.3f all37_double_GiB=%.3f all_tensors_GiB=%.3f\n",
                double(all_native) / double(GiB), double(all_layout) / double(GiB),
                double(all_native + all_layout) / double(GiB),
                double(all_tensors) / double(GiB));
    section_pass("memory_accounting", before);
}

int main() {
    std::printf("D168 host mapper tests: strict FP flags expected -ffp-contract=off -fno-fast-math\n");
    test_geometry_and_splits();
    test_roundtrip_dims();
    test_corruption_and_padding();
    test_sign_zero_witness();
    test_kernel_differential();
    test_exception_tags();
    test_cross_shard_and_conditional();
    test_memory_accounting();
    if (g_fails != 0) {
        std::printf("RESULT: FAIL checks=%d failures=%d\n", g_checks, g_fails);
        return 1;
    }
    std::printf("RESULT: PASS checks=%d failures=0\n", g_checks);
    return 0;
}
