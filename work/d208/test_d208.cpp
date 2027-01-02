// D208 executable: strict host replay of d189/w2_panel_224.hip via scheduler jobs
// (S4/S2 panels + S1 A139 rows) vs independent per-slot replay + token-order
// inverse + assembly price (staging/lists/sectors/lines/LDS). Production
// geometry N=1536 K=7168 G=224, real D187 rank buckets, synthetic finite E4M3
// activations, synthetic HMNL records (16-expert pool).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "d208_sched.hpp"

using namespace d187;
using namespace d208;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t; using i64 = int64_t;

static long g_checks = 0, g_fails = 0;
static void ck(bool ok, const char* what) {
    ++g_checks;
    if (!ok) { ++g_fails; std::printf("FAIL %s\n", what); }
}
static void ckf(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    char b[512]; va_list ap; va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    std::printf("FAIL %s\n", b);
}

// ---------------- HIP source replay env (strict FP wrappers) ---------------
static inline u32 fb(float x) { return std::bit_cast<u32>(x); }
static inline float bf(u32 x) { return std::bit_cast<float>(x); }
static int fp_mode = 3;  // mode 3: no input/output denorm flush (strict IEEE)
static inline float hflush(float x) {
    return (fb(x) & 0x7fffffffu) < 0x800000u ? std::copysign(0.f, x) : x;
}
static inline float hfin(float x) { return (fp_mode & 1) ? x : hflush(x); }
static inline float hfout(float x) { return (fp_mode & 2) ? x : hflush(x); }
static inline float hp_add(float a, float b) { return hfout(hfin(a) + hfin(b)); }
static inline float hp_mul(float a, float b) { return hfout(hfin(a) * hfin(b)); }
static inline float hp_mac(float a, float b, float c) {
    return hfout(std::fma(hfin(a), hfin(b), hfin(c)));
}

static inline void atomicOr(u32* p, u32 x) { *p |= x; }
struct Dim { unsigned x = 1, y = 1, z = 1; };
static Dim threadIdx, blockIdx, blockDim, gridDim;
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do {} while (false)
#define __fadd_rn hp_add
#define __fmul_rn hp_mul
#define __fmaf_rn hp_mac
#include "w2_panel_224.hip"
#undef __device__
#undef __forceinline__
#undef __global__
#undef __shared__
#undef __syncthreads
#undef __fadd_rn
#undef __fmul_rn
#undef __fmaf_rn

// Independent A139 single-token row (D189 control arithmetic, same code table).
static u32 row_stage(float partial[8][64], unsigned t, unsigned tile, int N, int G,
                     int K, const u8* rec, const u32* mask, const float* act,
                     const float* asc) {
    const unsigned wave = t / 32u, lane = t % 32u;
    const unsigned n = tile * 64u + 2u * lane;
    const size_t ss = size_t((N + 127) / 128 * 128);
    const size_t cs = size_t(((N + 255) / 256) * 128);
    const size_t stride = ss + 32u * cs;
    const u8* body = rec + 128u;
    u32 bad = 0;
    float sum[2]{0.f, 0.f};
    for (int g = int(wave); g < G; g += 8) {
        const u8* block = body + size_t(g) * stride;
        const unsigned used = g == G - 1 ? unsigned(K - 32 * g) : 32u;
        u16 sc;
        __builtin_memcpy(&sc, __builtin_assume_aligned(block + n, 2), 2);
        if ((sc & 255u) == 255u || (sc >> 8) == 255u) bad |= hm_panel224::scale;
        const float av = asc[g];
        const u32 ab = fb(av);
        if (ab == 0u || ab >= 0x7f800000u || ((ab & 0x7fffffu) && (ab & (ab - 1u))))
            bad |= hm_panel224::scale;
        const u32 m = mask[g];
        if (m & ~(0xffffffffu >> (32u - used))) bad |= hm_panel224::activity;
        float p[2][4]{};
        bool preserve = false;
        for (unsigned j = 0; j < 32u; ++j) {
            const float x = act[32u * size_t(g) + j];
            const u32 mag = fb(x) & 0x7fffffffu;
            const bool live = ((m >> j) & 1u) != 0u;
            if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= hm_panel224::activity;
            preserve = preserve || (mag != 0u && mag < (25u << 23));
            if (!live && !preserve) continue;
            const u8 b = block[ss + j * cs + n / 2u];
            const unsigned q = (j / 2u) % 4u;
            p[0][q] = hp_mac(x, hm_panel224::code(b), p[0][q]);
            p[1][q] = hp_mac(x, hm_panel224::code(b >> 4), p[1][q]);
        }
        for (unsigned i = 0; i < 2u; ++i) {
            const unsigned sbyte = (sc >> (8u * i)) & 255u;
            const float ws = bf(sbyte ? sbyte << 23 : 0x00400000u);
            const float v = hp_add(hp_add(p[i][0], p[i][1]), hp_add(p[i][2], p[i][3]));
            sum[i] = hp_add(sum[i], hp_mul(hp_mul(v, av), ws));
        }
        partial[wave][lane] = sum[0];
        partial[wave][lane + 32u] = sum[1];
    }
    return bad;
}
static u32 row_finish(float partial[8][64], unsigned t, unsigned tile, int N, float* y) {
    const unsigned n = tile * 64u + t;
    if (t >= 64u || n >= unsigned(N)) return 0;
    const unsigned col = t / 2u + (t % 2u) * 32u;
    float v[4];
    for (unsigned i = 0; i < 4u; ++i) v[i] = hp_add(partial[i][col], partial[i + 4][col]);
    const float z = hp_add(hp_add(v[0], v[2]), hp_add(v[1], v[3]));
    if ((fb(z) & 0x7fffffffu) >= 0x7f800000u) return hm_panel224::result;
    y[n] = z;
    return 0;
}
static u32 run_row(const u8* rec, const u32* mask, const float* act, const float* asc,
                   float* y, int N, int G, int K) {
    static float partial[8][64];
    u32 bad = 0;
    const unsigned gx = unsigned((N + 63) / 64);
    for (unsigned b = 0; b < gx; ++b) {
        for (unsigned t = 0; t < 256u; ++t)
            bad |= row_stage(partial, t, b, N, G, K, rec, mask, act, asc);
        for (unsigned t = 0; t < 64u; ++t)
            bad |= row_finish(partial, t, b, N, y);
    }
    return bad;
}
template <int S>
static u32 run_panel_job(const u8* rec, const u32* masks, const float* act,
                         const float* asc, float* y, int N, int G, int K) {
    static float partial[S * 8 * 64];
    u32 bad = 0;
    const unsigned gx = unsigned((N + 63) / 64);
    for (unsigned b = 0; b < gx; ++b) {
        for (unsigned t = 0; t < 256u; ++t)
            bad |= hm_panel224::stage<S, false>(partial, t, b, 0, rec, masks, act,
                                                asc, N, G, K);
        for (unsigned t = 0; t < 64u; ++t)
            bad |= hm_panel224::finish<S>(partial, t, b, 0, y, unsigned(N));
    }
    return bad;
}

// ---------------- synthetic finite E4M3 + records --------------------------
static float g_e4m3[256];
static void init_e4m3() {
    for (u32 c = 0; c < 256; ++c) {
        const u32 s = (c >> 7) & 1u, e = (c >> 3) & 15u, m = c & 7u;
        float v;
        if (e == 15u && m == 7u) v = NAN;
        else if (e == 0u) v = std::ldexp(float(m), -9);
        else v = std::ldexp(1.f + 0.125f * float(m), int(e) - 7);
        g_e4m3[c] = s ? -v : v;
    }
    ck(fb(g_e4m3[0]) == 0x00000000u && fb(g_e4m3[0x80]) == 0x80000000u,
       "E4M3 +/-0");
    ck(g_e4m3[1] == std::ldexp(1.f, -9) && g_e4m3[0x7e] == 448.f,
       "E4M3 subnormal/min and max");
    ck((fb(g_e4m3[1]) & 0x7fffffffu) >= (25u << 23), "E4M3 min > preserve floor");
    ck(std::isnan(g_e4m3[0x7f]) && std::isnan(g_e4m3[0xff]), "E4M3 NaN codes excluded");
    u32 nfin = 0;
    for (u32 c = 0; c < 256; ++c) nfin += std::isfinite(g_e4m3[c]) ? 1u : 0u;
    ck(nfin == 254, "E4M3 254 finite codes");
}
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 r32() { return u32(next() >> 32); }
    float unif(float lo, float hi) {
        return lo + (hi - lo) * float(next() >> 40) * (1.0f / 16777216.0f);
    }
};
struct Pool {
    W2Geom geom;
    u32 nrec = 16;
    std::vector<u8> data;
};
static Pool build_pool(u32 nrec = 16) {
    Pool p;
    p.geom = whole_w2_geom();
    p.nrec = nrec;
    p.data.assign(size_t(nrec) * p.geom.rec, 0);
    Rng r(0xD2085EEDull);
    for (u32 e = 0; e < nrec; ++e) {
        u8* rec = p.data.data() + size_t(e) * p.geom.rec;
        for (u32 g = 0; g < p.geom.G; ++g) {
            u8* blk = rec + 128 + size_t(g) * p.geom.stride;
            for (u32 n = 0; n < p.geom.N; ++n) blk[n] = u8(116u + (r.r32() % 19u));
            u8* cols = blk + p.geom.ss;
            const size_t nib = size_t(32) * p.geom.cs;
            for (size_t i = 0; i + 4 <= nib; i += 4) {
                u32 v = r.r32();
                std::memcpy(cols + i, &v, 4);
            }
        }
    }
    return p;
}

struct SlotData {
    u32 G = 0, total = 0;
    u64 live_bits = 0, nz_acts = 0, zero_live_acts = 0;
    std::vector<u32> mask;
    std::vector<float> asc, act;
};
static void gen_activations(const Plan& p, u64 seed, SlotData& d) {
    d.G = p.G; d.total = p.total_slots;
    d.live_bits = 0; d.nz_acts = 0; d.zero_live_acts = 0;
    d.mask.assign(size_t(d.total) * d.G, 0u);
    d.asc.assign(size_t(d.total) * d.G, 1.f);
    d.act.assign(size_t(d.total) * d.G * 32u, 0.f);
    Rng r(seed ^ 0xD202E4A3ull);
    for (u32 gs = 0; gs < d.total; ++gs) {
        const u32 m = gs / p.top_k, k = gs % p.top_k;
        const bool valid = p.routes[m].id[k] >= 0;
        u32* mo = d.mask.data() + size_t(gs) * d.G;
        float* ao = d.asc.data() + size_t(gs) * d.G;
        float* xo = d.act.data() + size_t(gs) * d.G * 32u;
        if (!valid) continue;  // empty slot: mask 0, asc 1, act 0
        for (u32 g = 0; g < d.G; ++g) {
            u32 w = (g % 37u == 0u) ? 0u : (r.r32() & r.r32());
            mo[g] = w;
            ao[g] = bf((124u + (r.r32() % 5u)) << 23);  // positive power of two
            for (u32 j = 0; j < 32u; ++j) {
                float v = 0.f;
                if ((w >> j) & 1u) {
                    ++d.live_bits;
                    const u32 rv = r.r32();
                    if ((rv & 15u) == 0u) {
                        v = g_e4m3[(rv & 16u) ? 0x80u : 0x00u];  // live signed zero
                        ++d.zero_live_acts;
                    } else {
                        u32 mag = 1u + (rv % 126u);  // 1..126 finite nonzero
                        u32 code = (rv & 0x80u) ? (mag | 0x80u) : mag;
                        v = g_e4m3[code];
                        ++d.nz_acts;
                    }
                } else {
                    v = g_e4m3[(r.r32() & 4u) ? 0x80u : 0x00u];  // dead +/-0
                }
                xo[g * 32u + j] = v;
            }
        }
    }
}

// ---------------- scenarios ------------------------------------------------
struct Scenario {
    std::string name;
    Plan p;
    PlanCfg cfg;
    SlotData slots;
    u64 act_seed = 0;
    u32 seed = 0;
};
static PlanCfg base_cfg(u32 S, u32 win) {
    PlanCfg c{};
    c.S = S; c.top_k = 10; c.num_experts = 512; c.ranks = 3;
    c.window_tokens = win; c.N = 1536; c.K = 7168;
    return c;
}
static Plan build_random_plan(u32 seed, u32 S, u32 win, PlanCfg& out) {
    out = base_cfg(S, win);
    Rng r(seed);
    std::vector<float> bias(512), logits(size_t(S) * 512);
    for (float& v : bias) v = r.unif(-0.35f, 0.35f);
    for (float& v : logits) v = r.unif(-3.f, 3.f);
    Plan p;
    u32 err = plan_and_route(logits.data(), bias.data(), nullptr, out, p);
    ckf(err == kErrNone, "random plan seed%u S%u win%u err%u", seed, S, win, err);
    return p;
}
static Plan build_ids_plan(const std::vector<std::vector<i32>>& ids, u32 S, u32 win,
                           PlanCfg& out) {
    out = base_cfg(S, win);
    std::vector<float> logits(size_t(S) * 512, -30.f), bias(512, 0.f), dummy;
    bool pad[64] = {};
    for (u32 m = 0; m < S; ++m) {
        pad[m] = ids[m].empty() || ids[m][0] < 0;
        if (!pad[m]) {
            ckf(ids[m].size() == 10, "crafted token %u has 10 ids", m);
            for (size_t k = 0; k < ids[m].size() && k < 10; ++k)
                logits[size_t(m) * 512 + size_t(ids[m][k])] = 10.f - 0.05f * float(k);
        }
    }
    Counters rc{};
    std::vector<TokenRoute> routes;
    route_batch(logits.data(), bias.data(), S, 512, 10, pad, kRoutedScale, routes, rc);
    for (u32 m = 0; m < S; ++m) {
        if (pad[m]) {
            ckf(routes[m].padding, "crafted pad %u", m);
            continue;
        }
        for (u32 k = 0; k < 10; ++k)
            if (ids[m].size() == 10)
                ckf(routes[m].id[k] == ids[m][k], "crafted route order m%u k%u", m, k);
    }
    Plan p;
    u32 err = build_plan(routes, out, p, &rc);
    ckf(err == kErrNone, "crafted plan S%u win%u err%u", S, win, err);
    return p;
}
static void add_scen(std::vector<Scenario>& v, std::string name, Plan p, PlanCfg cfg,
                     u32 seed, u64 act_seed) {
    Scenario s;
    s.name = std::move(name);
    s.p = std::move(p);
    s.cfg = cfg;
    s.seed = seed;
    s.act_seed = act_seed;
    gen_activations(s.p, s.act_seed, s.slots);
    v.push_back(std::move(s));
}
static const std::vector<i32> kSharedIds{12, 45, 78, 111, 144, 177, 210, 243, 276, 309};
static const std::vector<i32> kBoundaryIds{169, 170, 171, 172, 340, 341, 342, 343, 510, 511};

static std::vector<Scenario> build_matrix() {
    std::vector<Scenario> sc;
    for (u32 seed : {1371u, 37u}) {
        for (u32 S : {1u, 2u, 4u, 8u, 16u}) {
            PlanCfg cfg{};
            Plan p = build_random_plan(seed, S, 4, cfg);
            add_scen(sc, "rnd_s" + std::to_string(seed) + "_S" + std::to_string(S) + "_w4",
                     std::move(p), cfg, seed, u64(seed) * 1009u + S);
        }
        for (u32 S : {8u, 16u}) {
            PlanCfg cfg{};
            Plan p = build_random_plan(seed, S, 8, cfg);
            add_scen(sc, "rnd_s" + std::to_string(seed) + "_S" + std::to_string(S) + "_w8",
                     std::move(p), cfg, seed, u64(seed) * 1009u + S);
        }
    }
    for (u32 S : {1u, 2u, 4u, 8u, 16u}) {
        const u32 win = S >= 8 ? 8u : 4u;
        std::vector<std::vector<i32>> ids(S, kSharedIds);
        PlanCfg cfg{};
        add_scen(sc, "shared_S" + std::to_string(S),
                 build_ids_plan(ids, S, win, cfg), cfg, 0, 0x5100 + S);
        std::vector<std::vector<i32>> dis(S);
        for (u32 m = 0; m < S; ++m)
            for (u32 k = 0; k < 10; ++k) dis[m].push_back(i32(m * 10 + k));
        add_scen(sc, "disjoint_S" + std::to_string(S),
                 build_ids_plan(dis, S, win, cfg), cfg, 0, 0xd1500 + S);
    }
    for (u32 S : {4u, 16u}) {
        std::vector<std::vector<i32>> ids(S, kBoundaryIds);
        PlanCfg cfg{};
        add_scen(sc, "boundary_S" + std::to_string(S),
                 build_ids_plan(ids, S, S >= 8 ? 8u : 4u, cfg), cfg, 0, 0xb0dd + S);
    }
    {
        // mixed 16 tokens: 4 empty/pad tokens + 12 valid creating C=12,7,5,3,
        // 1,2,6 shared runs and unique C=1 experts; residues 4+2+1 / 4+1 / 2+1.
        std::vector<std::vector<i32>> ids(16);
        const bool empty[16] = {true, false, false, false, false, true, false, false,
                                false, false, false, true, false, false, false, true};
        int v = 0;
        for (u32 tok = 0; tok < 16; ++tok) {
            if (empty[tok]) continue;
            std::vector<i32> cur;
            cur.push_back(0);
            if (v < 7) cur.push_back(171);
            if (v < 5) cur.push_back(342);
            if (v < 3) cur.push_back(511);
            if (v == 0) cur.push_back(170);
            if (v < 2) cur.push_back(341);
            if (v % 2 == 0) cur.push_back(172);
            for (u32 t = 0; cur.size() < 10; ++t) cur.push_back(i32(200 + v * 10 + int(t)));
            ckf(cur.size() == 10, "mixed token v%d size", v);
            ids[tok] = cur;
            ++v;
        }
        for (u32 win : {4u, 8u}) {
            PlanCfg cfg{};
            add_scen(sc, "mixed_S16_w" + std::to_string(win),
                     build_ids_plan(ids, 16, win, cfg), cfg, 0, 0x9999u);
        }
    }
    return sc;
}

// ---------------- replay + compare + inverse -------------------------------
struct ReplayStats {
    u64 rows = 0, staging_in = 0, staging_y = 0, jobs = 0;
    u32 bad = 0;
};
static void replay_schedule(const Plan& p, const SchedPlan& sp, const SlotData& sd,
                            const Pool& pool, std::vector<float>& y_out,
                            ReplayStats& st, int wrong_job = -1) {
    const u32 N = p.N, G = p.G, K = p.K, total = p.total_slots;
    y_out.assign(size_t(total) * N, bf(0x7fc00001u));
    st = ReplayStats{};
    static u32 pmask[4 * 224];
    static float pasc[4 * 224];
    static float pact[4 * 224 * 32];
    static float py[4 * 1536];
    static float rowy[1536];
    for (size_t ji = 0; ji < sp.jobs.size(); ++ji) {
        const PanelJob& j = sp.jobs[ji];
        const u32 s = j.S;
        const u32 key = (j.expert + (int(ji) == wrong_job ? 1u : 0u)) & (pool.nrec - 1u);
        const u8* rec = pool.data.data() + size_t(key) * pool.geom.rec;
        if (s == 1) {
            const u32 g = j.gslot[0];
            st.bad |= run_row(rec, &sd.mask[size_t(g) * G], &sd.act[size_t(g) * G * 32],
                              &sd.asc[size_t(g) * G], rowy, int(N), int(G), int(K));
            std::memcpy(&y_out[size_t(g) * N], rowy, N * 4u);
            st.jobs++;
        } else {
            for (u32 i = 0; i < s; ++i) {
                const u32 g = j.gslot[i];
                std::memcpy(pmask + i * G, &sd.mask[size_t(g) * G], G * 4u);
                std::memcpy(pasc + i * G, &sd.asc[size_t(g) * G], G * 4u);
                std::memcpy(pact + i * G * 32, &sd.act[size_t(g) * G * 32], G * 32 * 4u);
            }
            st.staging_in += u64(s) * 136u * G;
            st.staging_y += u64(s) * N * 4u;
            const u32 bad = s == 2
                ? run_panel_job<2>(rec, pmask, pact, pasc, py, int(N), int(G), int(K))
                : run_panel_job<4>(rec, pmask, pact, pasc, py, int(N), int(G), int(K));
            st.bad |= bad;
            for (u32 i = 0; i < s; ++i)
                std::memcpy(&y_out[size_t(j.gslot[i]) * N], py + i * N, N * 4u);
            st.jobs++;
        }
    }
    st.rows = p.ctr.route_entries;
}
static void replay_independent(const Plan& p, const SlotData& sd, const Pool& pool,
                               std::vector<float>& y_out) {
    const u32 N = p.N, G = p.G, K = p.K, total = p.total_slots;
    y_out.assign(size_t(total) * N, bf(0x7fc00001u));
    static float rowy[1536];
    for (u32 m = 0; m < p.S; ++m) {
        for (u32 k = 0; k < p.top_k; ++k) {
            const i32 id = p.routes[m].id[k];
            if (id < 0) continue;
            const u32 g = m * p.top_k + k;
            const u8* rec = pool.data.data() + size_t(u32(id) & (pool.nrec - 1u)) * pool.geom.rec;
            const u32 bad = run_row(rec, &sd.mask[size_t(g) * G], &sd.act[size_t(g) * G * 32],
                                    &sd.asc[size_t(g) * G], rowy, int(N), int(G), int(K));
            ckf(bad == 0, "independent row bad=%u gslot=%u", bad, g);
            std::memcpy(&y_out[size_t(g) * N], rowy, N * 4u);
        }
    }
}
static u64 compare_y(const Plan& p, const std::vector<float>& ya,
                     const std::vector<float>& yb, std::string* first = nullptr) {
    const u32 N = p.N;
    u64 mism = 0;
    for (u32 m = 0; m < p.S; ++m)
        for (u32 k = 0; k < p.top_k; ++k) {
            if (p.routes[m].id[k] < 0) continue;
            const size_t base = size_t(m * p.top_k + k) * N;
            for (u32 n = 0; n < N; ++n)
                if (fb(ya[base + n]) != fb(yb[base + n])) {
                    if (mism == 0 && first) {
                        char b[160];
                        std::snprintf(b, sizeof b, "gslot=%u n=%u a=%08x b=%08x",
                                      m * p.top_k + k, n, fb(ya[base + n]), fb(yb[base + n]));
                        *first = b;
                    }
                    ++mism;
                }
        }
    return mism;
}
static u64 inverse_check(const Plan& p, const std::vector<float>& y_slots,
                         std::string& first) {
    const u32 N = p.N, K = p.top_k;
    std::vector<float> out(size_t(p.S) * N, 0.f);
    Counters c{};
    scatter_inverse(p, y_slots.data(), out.data(), c, kSlotOrder);
    u64 mism = 0;
    for (u32 m = 0; m < p.S; ++m) {
        if (p.routes[m].padding) {
            for (u32 n = 0; n < N; ++n)
                if (fb(out[size_t(m) * N + n]) != 0u) {
                    if (!mism) first = "pad token nonzero out";
                    ++mism;
                }
            continue;
        }
        for (u32 n = 0; n < N; ++n) {
            float acc = 0.f;
            for (u32 k = 0; k < K; ++k) {
                const i32 id = p.routes[m].id[k];
                if (id < 0) continue;
                const u32 g = m * K + k;
                acc = fadd(acc, fmul(p.inv_weight[g], y_slots[size_t(g) * N + n]));
            }
            if (fb(acc) != fb(out[size_t(m) * N + n])) {
                if (!mism) {
                    char b[160];
                    std::snprintf(b, sizeof b, "tok=%u n=%u want=%08x got=%08x",
                                  m, n, fb(acc), fb(out[size_t(m) * N + n]));
                    first = b;
                }
                ++mism;
            }
        }
    }
    return mism;
}

// ---------------- unit witnesses / negatives --------------------------------
static void test_split_shapes() {
    const std::vector<std::vector<u32>> want = {{}, {1}, {2}, {2, 1}, {4}, {4, 1},
                                                {4, 2}, {4, 2, 1}, {4, 4}};
    for (u32 C = 1; C <= 8; ++C) {
        PlanCfg cfg = base_cfg(8, 8);
        cfg.top_k = 1;
        std::vector<TokenRoute> routes(8);
        for (u32 m = 0; m < 8; ++m) {
            if (m < C) routes[m] = explicit_route(m, {77}, {1.f});
            else routes[m] = explicit_route(m, {-1}, {0.f}, true);
        }
        Counters base{};
        Plan p;
        u32 err = build_plan(routes, cfg, p, &base);
        ckf(err == kErrNone, "split shape plan C%u err%u", C, err);
        SchedPlan sp;
        build_schedule(p, kWindowLocal, sp);
        ckf(sp.jobs.size() == want[C].size(), "split C%u jobs%zu", C, sp.jobs.size());
        for (size_t i = 0; i < sp.jobs.size() && i < want[C].size(); ++i)
            ckf(sp.jobs[i].S == want[C][i], "split C%u job%zu S%u", C, i, sp.jobs[i].S);
        ck(verify_schedule(p, sp, kWindowLocal) == 0, "split shape audit");
    }
    // merged across 2 windows: 16 routes same expert -> [4,4,4,4]
    PlanCfg cfg = base_cfg(16, 8);
    cfg.top_k = 1;
    std::vector<TokenRoute> routes(16);
    for (u32 m = 0; m < 16; ++m) routes[m] = explicit_route(m, {511}, {1.f});
    Counters base{};
    Plan p;
    ck(build_plan(routes, cfg, p, &base) == kErrNone, "merged shape plan");
    SchedPlan wl, mg;
    build_schedule(p, kWindowLocal, wl);
    build_schedule(p, kPlanMerged, mg);
    ck(wl.jobs.size() == 4 && wl.jobs[0].S == 4 && wl.jobs[1].S == 4 &&
           wl.jobs[0].window == 0 && wl.jobs[2].window == 1, "wl two windows [4,4][4,4]");
    ck(mg.jobs.size() == 4 && mg.jobs[0].S == 4 && mg.jobs[3].S == 4,
       "merged 16x1 -> 4 panels");
    ck(verify_schedule(p, mg, kPlanMerged) == 0, "merged audit");
    // all-empty S=2: no jobs, inverse +0
    PlanCfg ce = base_cfg(2, 4);
    ce.top_k = 10;
    std::vector<TokenRoute> er(2);
    for (u32 m = 0; m < 2; ++m)
        er[m] = explicit_route(m, std::vector<i32>(10, -1), std::vector<float>(10, 0.f), true);
    Plan pe;
    ck(build_plan(er, ce, pe, &base) == kErrNone, "all-empty plan");
    SchedPlan ep;
    build_schedule(pe, kWindowLocal, ep);
    ck(ep.jobs.empty() && verify_schedule(pe, ep, kWindowLocal) == 0, "all-empty sched");
    std::vector<float> y(size_t(pe.S) * pe.N, bf(0x7fc00001u)), out(size_t(pe.S) * pe.N);
    Counters cc{};
    scatter_inverse(pe, y.data(), out.data(), cc, kSlotOrder);
    bool z = true;
    for (float v : out) z = z && fb(v) == 0u;
    ck(z, "all-empty inverse +0");
}

static void test_negative_controls(const Scenario& neg, const Pool& pool_big) {
    SchedPlan wl;
    build_schedule(neg.p, kWindowLocal, wl);
    ck(wl.jobs.size() > 2, "negative scenario has jobs");
    // 1) wrong-route: replace one entry with another expert's covered slot
    {
        SchedPlan bad = wl;
        PanelJob& j = bad.jobs[0];
        const u32 g0 = j.gslot[0];
        const u32 m0 = g0 / neg.p.top_k, k0 = g0 % neg.p.top_k;
        (void)m0; (void)k0;
        bool swapped = false;
        for (size_t i = 1; i < bad.jobs.size() && !swapped; ++i) {
            if (bad.jobs[i].expert == j.expert) continue;
            j.gslot[0] = bad.jobs[i].gslot[0];
            j.rec[0] = bad.jobs[i].rec[0];
            swapped = true;
        }
        ck(swapped, "found different expert slot");
        u32 e = verify_schedule(neg.p, bad, kWindowLocal, false);
        ck(e != 0, "wrong-route schedule rejected");
        ck((e & (kSchedMap | kSchedCover)) != 0, "wrong-route map/cover bit");
    }
    // 2) dropped entry/job
    {
        SchedPlan bad = wl;
        bad.jobs.pop_back();
        u32 e = verify_schedule(neg.p, bad, kWindowLocal, false);
        ck((e & kSchedCover) != 0, "dropped job rejected cover");
    }
    // 3) stage_off/order corrupt
    {
        SchedPlan bad = wl;
        bad.jobs[0].stage_off++;
        ck((verify_schedule(neg.p, bad, kWindowLocal, false) & kSchedOrder) != 0,
           "corrupt stage_off rejected");
    }
    // 4) wrong record replay on a small scenario -> bit mismatch
    {
        PlanCfg bcfg{};
        std::vector<std::vector<i32>> bids(4, kBoundaryIds);
        Plan bp = build_ids_plan(bids, 4, 4, bcfg);
        SlotData bsd;
        gen_activations(bp, 0xb0dd + 4u, bsd);
        SchedPlan sp;
        build_schedule(bp, kWindowLocal, sp);
        std::vector<float> yi, ys, yw;
        replay_independent(bp, bsd, pool_big, yi);
        ReplayStats st{};
        replay_schedule(bp, sp, bsd, pool_big, ys, st);
        ck(st.bad == 0, "negative base replay bad");
        replay_schedule(bp, sp, bsd, pool_big, yw, st, 0);
        std::string first;
        u64 mism = compare_y(bp, yi, yw, &first);
        ck(mism > 0, "wrong-record job mismatch caught");
        std::printf("NEG wrong-record job0: mismatched_rows_bits=%llu first=%s\n",
                    (unsigned long long)mism, first.c_str());
        SchedPlan bsp;
        build_schedule(bp, kWindowLocal, bsp);
        bool swapped = false;
        for (size_t i = 0; i < bsp.jobs.size() && !swapped; ++i)
            for (size_t j = i + 1; j < bsp.jobs.size() && !swapped; ++j)
                if (bsp.jobs[i].S == 4 && bsp.jobs[j].S == 4 &&
                    bsp.jobs[i].expert != bsp.jobs[j].expert) {
                    std::swap(bsp.jobs[i].gslot[0], bsp.jobs[j].gslot[0]);
                    std::swap(bsp.jobs[i].rec[0], bsp.jobs[j].rec[0]);
                    swapped = true;
                }
        ck(swapped, "swapped two S4 panel routes");
        u32 be = verify_schedule(bp, bsp, kWindowLocal, false);
        ck((be & (kSchedMap | kSchedCover)) != 0, "swapped-route audit rejected");
        std::vector<float> yswap;
        ReplayStats st2{};
        replay_schedule(bp, bsp, bsd, pool_big, yswap, st2);
        std::string f2;
        u64 sm = compare_y(bp, yi, yswap, &f2);
        ck(sm > 0, "swapped-route replay mismatch caught");
        std::printf("NEG swapped-route S4: mismatched_rows_bits=%llu first=%s\n",
                    (unsigned long long)sm, f2.c_str());
    }
    // 5) inverse order witness (D187 cancellation) + FMA witness
    {
        std::vector<float> logits(512, -1000.f), bias(512, 0.f);
        logits[170] = 24.f; logits[171] = 23.f; logits[342] = 22.f; logits[341] = 21.f;
        Counters rc{};
        TokenRoute tr;
        route_token(logits.data(), bias.data(), 512, 4, 0, false, kRoutedScale, rc, tr);
        PlanCfg cfg = base_cfg(1, 4);
        cfg.top_k = 4; cfg.N = 4; cfg.K = 64;
        std::vector<TokenRoute> routes{tr};
        Plan p;
        ck(build_plan(routes, cfg, p, &rc) == kErrNone, "witness plan");
        const float A = 134217728.f;
        std::vector<float> y(4 * 4);
        for (u32 k = 0; k < 4; ++k)
            for (u32 n = 0; n < 4; ++n)
                y[k * 4 + n] = ((k == 0) ? A : (k == 2) ? -A : 1.f) * float(n + 1);
        std::vector<float> o0(4), o1(4), o2(4);
        Counters c{};
        scatter_inverse(p, y.data(), o0.data(), c, kSlotOrder);
        scatter_inverse(p, y.data(), o1.data(), c, kExpertOrder);
        scatter_inverse(p, y.data(), o2.data(), c, kRankPartialOrder);
        bool oracle = true, d1 = false, d2 = false;
        for (u32 n = 0; n < 4; ++n) {
            float acc = 0.f;
            for (u32 k = 0; k < 4; ++k) acc = fadd(acc, fmul(tr.w[k], y[k * 4 + n]));
            oracle = oracle && fb(acc) == fb(o0[n]);
            d1 = d1 || fb(o1[n]) != fb(o0[n]);
            d2 = d2 || fb(o2[n]) != fb(o0[n]);
        }
        ck(oracle, "inverse slot-order oracle");
        ck(d1 && d2, "inverse order mutants differ");
        std::printf("NEG inverse order: slot=%08x expert=%08x rank=%08x\n",
                    fb(o0[0]), fb(o1[0]), fb(o2[0]));
        // FMA mutant witness (deterministic search on shared weight)
        PlanCfg c2 = cfg; c2.top_k = 2; c2.N = 1;
        const float w0 = tr.w[0];
        std::vector<TokenRoute> r2{explicit_route(0, {0, 1}, {w0, w0})};
        Plan p2;
        ck(build_plan(r2, c2, p2, &rc) == kErrNone, "fma witness plan");
        u32 st = 0x2468ace1u;
        auto xr = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
        bool found = false;
        float fy0 = 0.f, fy1 = 0.f;
        for (u32 it = 0; it < 20000 && !found; ++it) {
            u32 ex0 = 0x3f000000u + (xr() % 0x10000000u);
            u32 ex1 = 0x3f000000u + (xr() % 0x10000000u);
            float y0 = bf(ex0 | ((xr() & 1u) << 31));
            float y1 = bf(ex1 | ((xr() & 1u) << 31));
            float acc = fmul(w0, y0);
            float a0 = fadd(acc, fmul(w0, y1));
            float a3 = std::fma(w0, y1, acc);
            if (fb(a0) != fb(a3)) { found = true; fy0 = y0; fy1 = y1; break; }
        }
        ck(found, "found FMA witness");
        if (found) {
            std::vector<float> y2{ fy0, fy1 };
            std::vector<float> a0(1), a3(1);
            Counters cc{};
            scatter_inverse(p2, y2.data(), a0.data(), cc, kSlotOrder);
            scatter_inverse(p2, y2.data(), a3.data(), cc, kFmaSlotOrder);
            ck(fb(a0[0]) != fb(a3[0]), "inverse FMA mutant differs");
            std::printf("NEG inverse FMA: y=[%g,%g] slot=%08x fma=%08x\n",
                        fy0, fy1, fb(a0[0]), fb(a3[0]));
        }
    }
}

// ---------------- main -----------------------------------------------------
int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    init_e4m3();
    std::printf("D208 scheduler matrix (N=1536 K=7168 G=224 top10; E4M3 finite acts)\n");
    test_split_shapes();
    std::vector<Scenario> sc = build_matrix();
    std::printf("scenarios=%zu (full replay %s)\n", sc.size(), quick ? "skipped" : "on");
    Pool pool = build_pool(16);
    struct Saved {
        std::string name;
        u32 S, win, seed, windows, runs, jobs, j4, j2, j1, merged_jobs;
        u64 entries, seq_sec, u_sec, i_sec, raw_line, uniq_line, stage_copy, stage_peak,
            list_u, list_i, lds, orops, saved_b, net_b, m_saved_b, m_net_b, m_sec;
        bool fav, m_fav;
    };
    std::vector<Saved> rows;
    u64 total_mism = 0, total_y_rows = 0, total_inv_rows = 0;
    u32 n_fav = 0, n_no = 0;
        Scenario* neg_ptr = nullptr;
    for (Scenario& s : sc) {
        const char* nm = s.name.c_str();
        SchedPlan wl, mg, fr;
        build_schedule(s.p, kWindowLocal, wl);
        build_schedule(s.p, kPlanMerged, mg);
        build_schedule(s.p, kForceRows, fr);
        const u32 ew = verify_schedule(s.p, wl, kWindowLocal);
        const u32 em = verify_schedule(s.p, mg, kPlanMerged);
        const u32 ef = verify_schedule(s.p, fr, kForceRows);
        ckf(ew == 0, "%s wl audit err=%x", nm, ew);
        ckf(em == 0, "%s merged audit err=%x", nm, em);
        ckf(ef == 0, "%s rows audit err=%x", nm, ef);
        const u32* masks = s.slots.mask.data();
        Price pu = price_schedule(s.p, wl, masks);
        Price pi = price_schedule(s.p, fr, masks);
        Price pm = price_schedule(s.p, mg, masks);
        ckf(pu.entries == s.p.ctr.route_entries && pi.entries == pu.entries,
            "%s entries", nm);
        ckf(pu.seq_unique_sectors == pi.seq_unique_sectors &&
                pu.seq_unique_line_bytes == pi.seq_unique_line_bytes,
            "%s seq unique sectors invariant", nm);
        if (!quick) {
            std::vector<float> ys, yi, ym;
            ReplayStats st;
            replay_schedule(s.p, wl, s.slots, pool, ys, st);
            replay_independent(s.p, s.slots, pool, yi);
            ckf(st.bad == 0, "%s replay status bad=%x", nm, st.bad);
            ckf(st.staging_in == pu.staging_in_bytes, "%s actual staging %llu != %llu",
                nm, (unsigned long long)st.staging_in, (unsigned long long)pu.staging_in_bytes);
            ckf(st.staging_y == pu.staging_y_bytes, "%s actual ystage", nm);
            ckf(st.jobs == pu.jobs, "%s replay jobs", nm);
            std::string first;
            u64 mism = compare_y(s.p, ys, yi, &first);
            ckf(mism == 0, "%s union!=independent mism=%llu first=%s", nm,
                (unsigned long long)mism, first.c_str());
            total_mism += mism;
            total_y_rows += u64(pu.entries) * s.p.N;
            std::string inv_first;
            u64 im = inverse_check(s.p, ys, inv_first);
            ckf(im == 0, "%s inverse mism=%llu first=%s", nm, (unsigned long long)im,
                inv_first.c_str());
            total_inv_rows += u64(s.p.S) * s.p.N;
            // merged replay on one cross-window random S16 w4 case
            if (s.name == "rnd_s1371_S16_w4" || s.name == "mixed_S16_w8") {
                ReplayStats sm;
                replay_schedule(s.p, mg, s.slots, pool, ym, sm);
                ckf(sm.bad == 0, "%s merged replay bad", nm);
                u64 mm = compare_y(s.p, ys, ym);
                ckf(mm == 0, "%s merged replay differs=%llu", nm, (unsigned long long)mm);
                ckf(sm.staging_in == pm.staging_in_bytes, "%s merged staging", nm);
                std::string mf;
                ckf(inverse_check(s.p, ym, mf) == 0, "%s merged inverse", nm);
            }
        }
        const u64 saved = pi.total_bytes > pu.total_bytes ? pi.total_bytes - pu.total_bytes : 0;
        const i64 list_delta = i64(pu.list_total_bytes) - i64(pi.list_total_bytes);
        const i64 assembly_delta = i64(pu.staging_copy_bytes) + list_delta;
        const i64 net = i64(saved) - assembly_delta;
        const bool fav = net > 0;
        if (fav) ++n_fav; else ++n_no;
        Saved r{};
        r.name = s.name; r.S = s.p.S; r.win = s.p.window_tokens; r.seed = s.seed;
        r.windows = u32(s.p.windows.size()); r.runs = s.p.ctr.unique_runs;
        r.jobs = u32(wl.jobs.size()); r.j4 = wl.jobs_s[4]; r.j2 = wl.jobs_s[2];
        r.j1 = wl.jobs_s[1]; r.merged_jobs = u32(mg.jobs.size());
        r.entries = pu.entries; r.seq_sec = pu.seq_unique_sectors;
        r.u_sec = pu.total_sectors; r.i_sec = pi.total_sectors;
        r.raw_line = pu.raw_line_bytes; r.uniq_line = pu.uniq_line_bytes;
        r.stage_copy = pu.staging_copy_bytes; r.stage_peak = pu.stage_peak_bytes;
        r.list_u = pu.list_total_bytes; r.list_i = pi.list_total_bytes;
        r.lds = pu.lds_traffic_bytes; r.orops = pu.union_or_ops;
        r.saved_b = saved; r.net_b = net >= 0 ? u64(net) : 0; r.fav = fav;
        const u64 msaved = pi.total_bytes > pm.total_bytes ? pi.total_bytes - pm.total_bytes : 0;
        const i64 mnet = i64(msaved) -
            (i64(pm.staging_copy_bytes) + i64(pm.list_total_bytes) - i64(pi.list_total_bytes));
        r.m_saved_b = msaved;
        r.m_net_b = mnet >= 0 ? u64(mnet) : 0;
        r.m_sec = pm.total_sectors;
        r.m_fav = mnet > 0;
        rows.push_back(r);
        if (s.name == "mixed_S16_w8") neg_ptr = &s;
    }
    {
        u64 lb = 0, nz = 0, zl = 0;
        for (const Scenario& s : sc) {
            lb += s.slots.live_bits; nz += s.slots.nz_acts; zl += s.slots.zero_live_acts;
        }
        std::printf("E4M3 ACT: finite 254-code table, live_bits=%llu nonzero=%llu live_signed_zero=%llu dead=signed_zero\n",
                    (unsigned long long)lb, (unsigned long long)nz, (unsigned long long)zl);
    }
    // Table
    std::printf("\nPRICE TABLE (window-local wl vs independent force-row; sectors 32B; KiB=1024B)\n");
    std::printf("%-22s %2s %3s %5s %4s %3s %2s/%1s/%1s %3s %5s %9s %9s %9s %8s %7s %3s %7s %11s\n",
                "scenario", "S", "win", "seed", "win#", "run", "4", "2", "1", "mrg", "ent",
                "uniqSec", "indepSec", "unionSec", "savedKB", "netKB", "fav", "stageKB",
                "listU/listI-B");
    for (const Saved& r : rows) {
        std::printf("%-22s %2u %3u %5u %4u %3u %2u/%1u/%1u %3u %5llu %9llu %9llu %9llu %8llu %7llu %3s %7llu %5llu/%5llu\n",
                    r.name.c_str(), r.S, r.win, r.seed, r.windows, r.runs,
                    r.j4, r.j2, r.j1, r.merged_jobs, (unsigned long long)r.entries,
                    (unsigned long long)r.seq_sec, (unsigned long long)r.i_sec,
                    (unsigned long long)r.u_sec, (unsigned long long)(r.saved_b / 1024),
                    (unsigned long long)(r.net_b / 1024), r.fav ? "Y" : "N",
                    (unsigned long long)(r.stage_copy / 1024),
                    (unsigned long long)r.list_u, (unsigned long long)r.list_i);
    }
    // merged cross-window rows that change job count
    bool any_m = false;
    for (const Saved& r : rows)
        if (r.merged_jobs != r.jobs) {
            if (!any_m) {
                std::printf("\nMERGED ACROSS WINDOWS (only rows where merged jobs != window-local; \"mrg\" column above)\n");
                std::printf("%-22s %7s %9s %9s %8s %7s %3s\n", "scenario", "jobsWL>MG",
                            "indepSec", "mrgSec", "savedKB", "netKB", "fav");
                any_m = true;
            }
            std::printf("%-22s %3u>%3u %9llu %9llu %8llu %7llu %3s\n", r.name.c_str(),
                        r.jobs, r.merged_jobs, (unsigned long long)r.i_sec,
                        (unsigned long long)r.m_sec,
                        (unsigned long long)(r.m_saved_b / 1024),
                        (unsigned long long)(r.m_net_b / 1024), r.m_fav ? "Y" : "N");
        }
    // Assembly detail for representative full batch
    {
        const Saved* pick = nullptr;
        for (const Saved& r : rows) if (r.name == "mixed_S16_w8") pick = &r;
        if (!pick) pick = &rows.back();
        const Scenario* ss = nullptr;
        for (const Scenario& s : sc) if (s.name == pick->name) ss = &s;
        SchedPlan wl, fr;
        build_schedule(ss->p, kWindowLocal, wl);
        build_schedule(ss->p, kForceRows, fr);
        Price pu = price_schedule(ss->p, wl, ss->slots.mask.data());
        Price pi = price_schedule(ss->p, fr, ss->slots.mask.data());
        std::printf("\nASSEMBLY DETAIL %s (S=%u win=%u windows=%u)\n",
                    ss->name.c_str(), ss->p.S, ss->p.window_tokens, u32(ss->p.windows.size()));
        std::printf("  jobs union=%llu [S4=%llu S2=%llu S1=%llu] entries=%llu vs rows jobs=%llu\n",
                    (unsigned long long)pu.jobs, (unsigned long long)pu.s4,
                    (unsigned long long)pu.s2, (unsigned long long)pu.s1,
                    (unsigned long long)pu.entries, (unsigned long long)pi.jobs);
        std::printf("  per-job list: hdr=%uB + %uB/entry + %uB launch; total desc union=%lluB rows=%lluB launch union=%lluB rows=%lluB\n",
                    kJobHdrBytes, kJobEntryBytes, kLaunchArgBytes,
                    (unsigned long long)pu.list_desc_bytes, (unsigned long long)pi.list_desc_bytes,
                    (unsigned long long)pu.launch_arg_bytes, (unsigned long long)pi.launch_arg_bytes);
        std::printf("  staging: in/token=%uB (mask %u + asc %u + act %u) copy=2x; y/token=%uB; peak panel S4=%lluB (+LDS %lluB); total copy union=%lluB rows=0\n",
                    u32(136 * ss->p.G), u32(4 * ss->p.G), u32(4 * ss->p.G),
                    u32(128 * ss->p.G), ss->p.N * 4u,
                    (unsigned long long)pu.stage_peak_bytes,
                    (unsigned long long)pu.lds_peak_bytes,
                    (unsigned long long)pu.staging_copy_bytes);
        std::printf("  sectors: union sum=%llu uniqSeq=%llu scale=%llu nib=%llu; rows sum=%llu scale=%llu nib=%llu\n",
                    (unsigned long long)pu.total_sectors, (unsigned long long)pu.seq_unique_sectors,
                    (unsigned long long)pu.scale_sectors, (unsigned long long)pu.nib_sectors,
                    (unsigned long long)pi.total_sectors, (unsigned long long)pi.scale_sectors,
                    (unsigned long long)pi.nib_sectors);
        std::printf("  lines: union raw=%.2fMiB uniq=%.2fMiB (4x nib line overfetch); rows raw=%.2fMiB uniq=%.2fMiB\n",
                    double(pu.raw_line_bytes) / 1048576.0,
                    double(pu.uniq_line_bytes) / 1048576.0,
                    double(pi.raw_line_bytes) / 1048576.0,
                    double(pi.uniq_line_bytes) / 1048576.0);
        std::printf("  LDS traffic union=%lluB rows=%lluB; unionOR extra=%lluM lane-ops; sched_ops union=%llu rows=%llu\n",
                    (unsigned long long)pu.lds_traffic_bytes,
                    (unsigned long long)pi.lds_traffic_bytes,
                    (unsigned long long)(pu.union_or_ops / 1000000),
                    (unsigned long long)pu.sched_ops, (unsigned long long)pi.sched_ops);
        std::printf("  read_cols sum(popcount union)=%llu (scale bytes/job=%u nib bytes/read_col=%u)\n",
                    (unsigned long long)pu.read_cols, u32(ss->p.N * ss->p.G),
                    u32(ss->p.N / 2));
    }
    // recurring list overhead detail (mixed S16 w4 vs w8 vs merged)
    {
        const Scenario* ss = nullptr;
        for (const Scenario& s : sc) if (s.name == "mixed_S16_w8") ss = &s;
        if (ss) {
            SchedPlan wl, mg, fr;
            build_schedule(ss->p, kWindowLocal, wl);
            build_schedule(ss->p, kPlanMerged, mg);
            build_schedule(ss->p, kForceRows, fr);
            Price pu = price_schedule(ss->p, wl, ss->slots.mask.data());
            Price pm = price_schedule(ss->p, mg, ss->slots.mask.data());
            Price pi = price_schedule(ss->p, fr, ss->slots.mask.data());
            std::printf("\nRECURRING LIST OVERHEAD mixed_S16_w8: windows=%u wl jobs=%llu desc+launch=%llu+%lluB ops=%llu | merged jobs=%llu desc+launch=%llu+%lluB ops=%llu | rows jobs=%llu list=%llu+%lluB ops=%llu\n",
                        u32(ss->p.windows.size()), (unsigned long long)pu.jobs,
                        (unsigned long long)pu.list_desc_bytes, (unsigned long long)pu.launch_arg_bytes,
                        (unsigned long long)pu.sched_ops, (unsigned long long)pm.jobs,
                        (unsigned long long)pm.list_desc_bytes, (unsigned long long)pm.launch_arg_bytes,
                        (unsigned long long)pm.sched_ops, (unsigned long long)pi.jobs,
                        (unsigned long long)pi.list_desc_bytes, (unsigned long long)pi.launch_arg_bytes,
                        (unsigned long long)pi.sched_ops);
            std::printf("  per-entry list wl=%.2fB rows=%.2fB; per-token stage copy=60928B; per S4 panel saved scale bytes=1032192B + dup nib sectors\n",
                        double(pu.list_total_bytes) / pu.entries,
                        double(pi.list_total_bytes) / pi.entries);
        }
    }
    // per-rank boundary/mixed breakdown
    {
        for (const char* want : {"boundary_S16", "mixed_S16_w8"}) {
            const Scenario* ss = nullptr;
            for (const Scenario& s : sc) if (s.name == want) ss = &s;
            if (!ss) continue;
            SchedPlan wl;
            build_schedule(ss->p, kWindowLocal, wl);
            std::printf("\nRANK BUCKETS %s (spans 0..170 r0, 171..341 r1, 342..511 r2)\n", want);
            for (u32 r = 0; r < 3; ++r) {
                u64 jn = 0, j4 = 0, j2 = 0, j1 = 0, ent = 0;
                for (const PanelJob& j : wl.jobs)
                    if (j.rank == r) {
                        jn++; ent += j.S;
                        if (j.S == 4) j4++; else if (j.S == 2) j2++; else j1++;
                    }
                std::printf("  r%u runs=%llu entries=%llu jobs=%llu [S4=%llu S2=%llu S1=%llu]\n",
                            r, (unsigned long long)ss->p.ctr.runs_rank[r],
                            (unsigned long long)ss->p.ctr.slots_rank[r],
                            (unsigned long long)jn, (unsigned long long)j4,
                            (unsigned long long)j2, (unsigned long long)j1);
                (void)ent;
            }
        }
        ck(expert_rank(170) == 0 && local_rec_of(170) == 170 &&
               expert_rank(171) == 1 && local_rec_of(171) == 0 &&
               expert_rank(341) == 1 && local_rec_of(341) == 170 &&
               expert_rank(342) == 2 && local_rec_of(342) == 0 &&
               expert_rank(511) == 2 && local_rec_of(511) == 169,
           "171/171/170 boundaries");
    }
    if (neg_ptr) {
        test_negative_controls(*neg_ptr, pool);
    } else {
        // quick mode: use first scenario with jobs
        for (const Scenario& s : sc) if (s.p.ctr.route_entries > 0) { test_negative_controls(s, pool); break; }
    }
    std::printf("\nGATE: entries/result mismatches=%llu inv_rows=%llu y_rows=%llu\n",
                (unsigned long long)total_mism,
                (unsigned long long)total_inv_rows,
                (unsigned long long)total_y_rows);
    std::printf("REGIMES: favorable=%u neutral_or_worse=%u (favorable=net assembled bytes > 0)\n",
                n_fav, n_no);
    ck(total_mism == 0, "zero result mismatches");
    ck(n_fav > 0, "at least one favorable assembled regime");
    std::printf("STATUS checks=%ld fails=%ld %s\n", g_checks, g_fails,
                g_fails == 0 && n_fav > 0 ? "PASS" : "FAIL");
    return (g_fails == 0 && n_fav > 0) ? 0 : 1;
}
