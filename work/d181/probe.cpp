// d181 independent blind review probe: exact CPU models of f16 kernels + host formulas.
// Build flags must mirror runtime/CMakeLists.txt: -O2 -fno-fast-math -ffp-contract=off.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static constexpr int kV = 129280;
static constexpr uint32_t kSpecQMaxHeadRows = 43104;
static constexpr uint32_t BS = 256;

struct Shard { int off, n; };
static std::array<Shard, 3> shards() {
    int blocks = kV / 32, base = blocks / 3, rem = blocks % 3;
    std::array<Shard, 3> s{};
    int off = 0;
    for (int r = 0; r < 3; ++r) {
        s[r].n = (base + (r < rem ? 1 : 0)) * 32;
        s[r].off = off;
        off += s[r].n;
    }
    return s;
}

// Exact k_logits_{softmax,verify}_stats / sample_shard / residual order (256 threads, 8 warps).
struct Stats { float m = -INFINITY; float sum = 0.f; };
// terms: (local index c, raw logit). All other entries weight 0 (logit -inf / underflow).
static Stats stats_terms(const std::vector<std::pair<int, float>>& terms, float inv_t, bool fma_sum) {
    float m = -INFINITY;
    bool bad = false;
    for (auto [c, x] : terms) {
        float v = x * inv_t;
        if (std::isnan(v) || (std::isinf(v) && v > 0.f)) bad = true;
        if (v > m) m = v;
    }
    Stats st;
    if (bad) { st.m = NAN; st.sum = 0.f; return st; }
    st.m = m;
    if (!std::isfinite(m)) { st.sum = 0.f; return st; }
    float lane[BS] = {};
    // kernel visits c ascending via c=t+256*k; terms sorted by c
    for (auto [c, x] : terms) {
        float e = fma_sum ? std::fmaf(x, inv_t, -m) : (x * inv_t - m);
        lane[c & 255] += std::expf(e);
    }
    float warp[8];
    for (int w = 0; w < 8; ++w) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = lane[w * 32 + l];
        for (int o = 16; o; o >>= 1)
            for (int l = 0; l < o; ++l) tmp[l] += tmp[l + o];
        warp[w] = tmp[0];
    }
    for (int o = 4; o; o >>= 1)
        for (int w = 0; w < o; ++w) warp[w] += warp[w + o];
    st.sum = warp[0];
    if (bad) { st.m = NAN; st.sum = 0.f; }
    return st;
}

struct Global {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3] = {};
    float lm[3] = {}, ls[3] = {};
};
static bool combine(const Stats in[3], Global& g) {
    float gm = -INFINITY;
    for (int r = 0; r < 3; ++r) {
        if (std::isnan(in[r].m) || (std::isinf(in[r].m) && in[r].m > 0.f)) return false;
        if (!std::isfinite(in[r].sum) || in[r].sum < 0.f) return false;
        g.lm[r] = in[r].m; g.ls[r] = in[r].sum;
        gm = std::max(gm, in[r].m);
    }
    if (!std::isfinite(gm)) return false;
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        double w = (in[r].sum > 0.f && std::isfinite(in[r].m))
                       ? double(in[r].sum) * std::exp(double(in[r].m) - double(gm)) : 0.0;
        g.w[r] = w; total += w;
    }
    if (!(total > 0.0) || !std::isfinite(total)) return false;
    g.max_v = gm; g.sum_v = total;
    return true;
}

static float inv_temp(float t) { return 1.f / std::max(t, 1e-5f); }
static double q_old(float x, float inv, const Global& g) {
    return std::exp(double(x) * double(inv) - double(g.max_v)) / g.sum_v;
}
static double q_new(float x, float inv, const Global& g) {
    return std::exp(double(float(x * inv)) - double(g.max_v)) / g.sum_v;
}
static float kern_weight(float x, float inv, const Global& g) { // expf(v-m)*inv_z float
    return std::expf(x * inv - g.max_v) * float(1.0 / g.sum_v);
}

struct Case {
    std::string name;
    float temp;
    std::vector<std::pair<int, float>> tokens; // global id, logit
    // derived
    Global g;
    Stats st[3];
};

static std::vector<std::pair<int, float>> shard_terms(const Case& c, int r) {
    auto sh = shards();
    std::vector<std::pair<int, float>> v;
    for (auto [id, x] : c.tokens)
        if (id >= sh[r].off && id < sh[r].off + sh[r].n) v.push_back({id - sh[r].off, x});
    std::sort(v.begin(), v.end());
    return v;
}
static bool build(Case& c, bool fma_sum = false) {
    auto sh = shards();
    float inv = inv_temp(c.temp);
    for (int r = 0; r < 3; ++r) c.st[r] = stats_terms(shard_terms(c, r), inv, fma_sum);
    return combine(c.st, c.g);
}

static void show_case(const Case& c, int tok, const char* label) {
    auto sh = shards();
    int r = tok < sh[1].off ? 0 : (tok < sh[2].off ? 1 : 2);
    float x = 0.f;
    for (auto [id, v] : c.tokens) if (id == tok) x = v;
    float inv = inv_temp(c.temp);
    double qo = q_old(x, inv, c.g), qn = q_new(x, inv, c.g);
    double kq = kern_weight(x, inv, c.g);
    std::printf("%-26s tok=%6d t=%.9g L=%.9g inv=%.9g v_old=%.9g v_f32=%.9g max=%.9g "
                "sum=%.17g | q_old=%.12g(%s) q_new=%.12g(%s) kern=%.12g | p_new/q_new err=%.3g\n",
                label, tok, c.temp, x, inv, double(x) * double(inv), double(float(x * inv)),
                c.g.max_v, c.g.sum_v, qo, (qo > 0 && qo <= 1 ? "ok" : "FAIL"), qn,
                (qn > 0 && qn <= 1 ? "ok" : "FAIL"), kq,
                (qo > 0 && qo <= 1 ? std::fabs(qn - kq) / kq : 0.0));
    (void)r;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u01() { return double(next() >> 11) * 0x1.0p-53; }
};

struct SampleResult { uint32_t tok = 0; float logit = 0.f; };
// Dense exact mirror of k_logits_sample_shard (matches test_runtime.cpp sim).
static SampleResult sample_shard_dense(const float* sh, uint32_t n_local, uint32_t col_off,
                                       float inv_t, float local_max, float local_target) {
    float running = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += BS) {
        float w[BS] = {}, scan[BS] = {};
        for (uint32_t t = 0; t < BS && base + t < n_local; ++t) {
            w[t] = std::expf(sh[base + t] * inv_t - local_max);
        }
        for (int warp = 0; warp < 8; ++warp) {
            for (int l = 0; l < 32; ++l) scan[warp * 32 + l] = w[warp * 32 + l];
            for (int o = 1; o < 32; o <<= 1) {
                float old[32];
                for (int l = 0; l < 32; ++l) old[l] = scan[warp * 32 + l];
                for (int l = 0; l < 32; ++l)
                    if (l >= o) scan[warp * 32 + l] = old[l] + old[l - o];
            }
        }
        float ws[8]; int hit[8];
        for (int warp = 0; warp < 8; ++warp) {
            ws[warp] = scan[warp * 32 + 31];
            hit[warp] = 256;
            for (int l = 0; l < 32; ++l)
                if (base + warp * 32 + l < n_local && w[warp * 32 + l] > 0.f)
                    last_pos = base + warp * 32 + l;
        }
        float tile_total = 0.f;
        float inc[BS];
        for (int warp = 0; warp < 8; ++warp) {
            float warp_off = running;
            for (int k = 0; k < 8; ++k) {
                if (k < warp) warp_off += ws[k];
                tile_total += ws[k];
            }
            for (int l = 0; l < 32; ++l) inc[warp * 32 + l] = warp_off + scan[warp * 32 + l];
        }
        if (running + tile_total > local_target) {
            for (int warp = 0; warp < 8; ++warp)
                for (int l = 0; l < 32; ++l) {
                    uint32_t idx = base + warp * 32 + l;
                    if (idx < n_local && w[warp * 32 + l] > 0.f && inc[warp * 32 + l] > local_target) {
                        hit[warp] = warp * 32 + l; break;
                    }
                }
            uint32_t best = 256;
            for (int warp = 0; warp < 8; ++warp)
                if (hit[warp] < 256) { best = uint32_t(hit[warp]); break; }
            if (best < 256) return {col_off + base + best, sh[base + best]};
        }
        running += tile_total;
    }
    uint32_t idx = last_pos < n_local ? last_pos : 0u;
    return {col_off + idx, sh[idx]};
}

static void select_owner(const double w[3], const float ls[3], double u, int& owner, float& ltarget) {
    double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u, 0.0, 1.0) * total;
    owner = -1; int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && ls[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) { owner = r; break; }
        }
        rem -= w[r];
    }
    if (owner < 0) { owner = last_pos; rem = w[owner]; }
    double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    ltarget = float(frac * double(ls[owner]));
}

static void section(const char* s) { std::printf("\n== %s ==\n", s); }

int main(int argc, char** argv) {
    auto sh = shards();
    std::printf("shards: %d %d %d (offsets %d %d %d) max=%u\n",
                sh[0].n, sh[1].n, sh[2].n, sh[0].off, sh[1].off, sh[2].off, kSpecQMaxHeadRows);

    section("A1 dominant finite logits t=.6 L=20 + low tails (draft q + verify p)");
    {
        Case c{"t.6_L20", 0.6f, {}};
        for (int i = 0; i < kV; ++i) if (i != 13) c.tokens.push_back({i, -100.f});
        c.tokens.push_back({13, 20.f});
        build(c);
        show_case(c, 13, "spec q_d / verify p_d");
        std::printf("  rank local_max/sum: [%.9g/%.9g] [%.9g/%.9g] [%.9g/%.9g] w=[%.3g %.3g %.3g]\n",
                    c.st[0].m, c.st[0].sum, c.st[1].m, c.st[1].sum, c.st[2].m, c.st[2].sum,
                    c.g.w[0], c.g.w[1], c.g.w[2]);
    }
    section("A2 t=.01 L=.1 + low tails");
    {
        Case c{"t.01_L.1", 0.01f, {}};
        for (int i = 0; i < kV; ++i) if (i != 4131) c.tokens.push_back({i, -100.f});
        c.tokens.push_back({4131, 0.1f});
        build(c);
        show_case(c, 4131, "spec q_d / verify p_d");
        std::printf("  rank local_max/sum: [%.9g/%.9g] [%.9g/%.9g] [%.9g/%.9g]\n",
                    c.st[0].m, c.st[0].sum, c.st[1].m, c.st[1].sum, c.st[2].m, c.st[2].sum);
    }
    section("A3 negative dominant t=.6 L=-20 (sign)");
    {
        Case c{"t.6_L-20", 0.6f, {}};
        for (int i = 0; i < kV; ++i) if (i != 13) c.tokens.push_back({i, -100.f});
        c.tokens.push_back({13, -20.f});
        build(c);
        show_case(c, 13, "negative max");
    }
    section("A4 multi-rank: dominant rank1, two low-tail ranks, tie max rank0+2");
    {
        Case c{"multi_rank1", 0.6f, {}};
        c.tokens.push_back({13, -100.f});
        c.tokens.push_back({sh[1].off + 777, 20.f});
        c.tokens.push_back({sh[2].off + 40000, -50.f});
        c.tokens.push_back({sh[2].off + 40001, -60.f});
        build(c);
        show_case(c, sh[1].off + 777, "rank1 dominant");
        std::printf("  w=[%.6g %.6g %.6g] max=%.9g sum=%.17g\n",
                    c.g.w[0], c.g.w[1], c.g.w[2], c.g.max_v, c.g.sum_v);
        Case t{"tie_max", 0.6f, {}};
        t.tokens.push_back({13, 20.f});
        t.tokens.push_back({sh[2].off + 40000, 20.f});
        t.tokens.push_back({sh[1].off + 5, -50.f});
        build(t);
        show_case(t, 13, "tie rank0");
        show_case(t, sh[2].off + 40000, "tie rank2");
        std::printf("  tie sum=%.17g w=[%.6g %.6g %.6g]\n", t.g.sum_v, t.g.w[0], t.g.w[1], t.g.w[2]);
    }
    section("A5 ordinary logits t=1.2/0.8 with real peaks (both old/new valid, diff size)");
    {
        Case c{"ordinary", 1.2f, {}};
        std::vector<float> logits(kV);
        Rng gen(0x5eed1234ULL);
        for (int i = 0; i < kV; ++i) logits[i] = float((gen.u01() - 0.5) * 8.0) - 6.0f;
        logits[13] = 9.5f; logits[sh[1].off + 777] = 10.2f; logits[sh[2].off + 40000] = 9.8f;
        for (int i = 0; i < kV; ++i) c.tokens.push_back({i, logits[i]});
        build(c);
        float inv = inv_temp(c.temp);
        double maxrel = 0; int rel_flips = 0;
        for (int id : {13, sh[1].off + 777, sh[2].off + 40000, sh[2].off + 1234, 7}) {
            float x = logits[id];
            double qo = q_old(x, inv, c.g), qn = q_new(x, inv, c.g);
            double rel = qn != 0 ? std::fabs(qo - qn) / qn : 0;
            maxrel = std::max(maxrel, rel);
            std::printf("  tok %6d q_old=%.15g q_new=%.15g rel=%.3g\n", id, qo, qn, rel);
            (void)rel_flips;
        }
        std::printf("  max_rel_old_vs_new=%.3g sum_v=%.17g\n", maxrel, c.g.sum_v);
    }
    section("A6 invalid: NaN/+inf/-inf/tiny/temperature edges");
    {
        // -inf logit token held with finite dominant
        Case c{"minus_inf", 0.6f, {}};
        c.tokens = {{13, 20.f}, {14, -INFINITY}, {sh[1].off + 1, -INFINITY}};
        build(c);
        show_case(c, 13, "finite max");
        std::printf("  -inf token new=%.3g (isfinite guard->0)\n", q_new(-INFINITY, inv_temp(0.6f), c.g));
        // +inf logit -> kernel bad -> exchange rejects
        Case b{"plus_inf", 0.6f, {}};
        b.tokens = {{13, 20.f}, {14, INFINITY}};
        bool ok = build(b);
        std::printf("  +inf logit: combine ok=%d local_max0=%g (nan => exchange E_HIP)\n", ok, b.st[0].m);
        // NaN logit
        Case n{"nan", 0.6f, {}};
        n.tokens = {{13, 20.f}, {14, NAN}};
        ok = build(n);
        std::printf("  NaN logit: combine ok=%d local_max0=%g\n", ok, n.st[0].m);
        // subnormal logit & tiny temp clamp
        Case s{"tiny", 1e-9f, {}};
        s.tokens = {{13, std::numeric_limits<float>::denorm_min()}, {14, 0.f}};
        build(s);
        show_case(s, 13, "temp 1e-9 clamp inv=1e5");
        show_case(s, 14, "temp 1e-9 clamp inv=1e5");
        // +inf temperature -> inv_t=0
        Case it{"temp_inf", INFINITY, {}};
        it.tokens = {{13, 20.f}, {14, -20.f}};
        float inv0 = inv_temp(it.temp);
        bool okc = build(it);
        std::printf("  temp=inf inv=%.3g combine=%d max=%.3g sum=%.3g q_new(13)=%.9g q_new(14)=%.9g\n",
                    inv0, okc, it.g.max_v, it.g.sum_v, q_new(20.f, inv0, it.g),
                    q_new(-20.f, inv0, it.g));
        // product overflow to +inf: finite raw logit, kernel bad
        Case ov{"overflow", 1e-5f, {}};
        ov.tokens = {{13, 1e35f}, {14, 0.f}};
        ok = build(ov);
        std::printf("  raw 1e35 t=1e-5: v_f32=%g local_max_rank=%g combine=%d\n",
                    float(1e35f * inv_temp(1e-5f)), ov.st[0].m, ok);
    }

    section("B scan: old q>1 vs new range on max/sampled-reachable tokens (RN-off actual build)");
    {
        float temps[] = {1e-5f, 1e-4f, 1e-3f, 0.01f, 0.05f, 0.1f, 0.3f, 0.6f, 0.7f, 0.8f, 1.f, 1.2f, 2.f, 3.f};
        int total = 0, old_gt1 = 0, new_bad = 0, new_zero = 0, old_gt1_fixed = 0, elig = 0;
        int old_zero = 0;
        double max_new = 0, min_new = 1e300;
        int examples = 0;
        for (float t : temps) {
            float inv = inv_temp(t);
            for (int li = 0; li < 90; ++li) {
                float L = -30.f + float(li) * (80.f / 89.f);
                for (int tailcase = 0; tailcase < 3; ++tailcase) {
                    float tail = tailcase == 0 ? -100.f : (tailcase == 1 ? -20.f : 0.f);
                    for (int pos : {13, 257, 129279}) {
                        Case c{"scan", t, {}};
                        int p0 = pos, p1 = (pos == 13 ? 257 : 13), p2 = 4131;
                        c.tokens = {{p0, L}, {p1, tail}, {p2, tail - 1.f}, {129279 - (pos == 129279), tail - 2.f}};
                        if (!build(c)) continue;
                        ++total;
                        float vmax = -INFINITY; int maxid = -1;
                        for (auto [id, x] : c.tokens) {
                            float v = x * inv;
                            if (v > vmax) { vmax = v; maxid = id; }
                        }
                        bool ob = false, nb = false;
                        auto evalu = [&](int id, float x, bool bound_ok) {
                            double qo = q_old(x, inv, c.g), qn = q_new(x, inv, c.g);
                            if (qo > 1.0) ob = true;
                            if (qo <= 0.0) ++old_zero;
                            if (bound_ok) {
                                if (!(qn > 0 && qn <= 1)) {
                                    nb = true;
                                    if (examples < 4) {
                                        ++examples;
                                        std::printf("  NEW BAD t=%.9g L=%.9g id=%d qn=%.17g old=%.17g\n",
                                                    t, x, id, qn, qo);
                                    }
                                }
                                if (qn == 0) ++new_zero;
                                if (qn > 0) { max_new = std::max(max_new, qn); min_new = std::min(min_new, qn); }
                            }
                        };
                        evalu(maxid, [&](){ for (auto [id,x]:c.tokens) if (id==maxid) return x; return 0.f; }(), true);
                        for (auto [id, x] : c.tokens) {
                            if (id == maxid) continue;
                            int r = id < sh[1].off ? 0 : (id < sh[2].off ? 1 : 2);
                            float v = x * inv;
                            float lw = c.st[r].sum > 0 ? std::expf(v - c.st[r].m) : 0.f;
                            double wfrac = c.g.sum_v > 0 ? c.g.w[r] / c.g.sum_v : 0.0;
                            // reachable via 53-bit u01 owner selection (rng grid 2^-53) + local w>0
                            bool ok = lw > 0.f && wfrac >= 0x1.0p-54;
                            if (ok) {
                                ++elig;
                                // analytic double-exp bound: global diff > -152 -> q_new>0
                                evalu(id, x, true);
                            } else {
                                evalu(id, x, false);
                            }
                        }
                        if (ob) ++old_gt1;
                        if (nb) ++new_bad;
                        if (ob && !nb) ++old_gt1_fixed;
                    }
                }
            }
        }
        std::printf("  configs=%d elig=%d old_q>1=%d old_fixed_by_new=%d new_bad=%d new_zero=%d old_qzero=%d max_new=%.17g min_new=%.6g\n",
                    total, elig, old_gt1, old_gt1_fixed, new_bad, new_zero, old_zero, max_new, min_new);
        // bound: wfrac>=2^-54 => exp(local_max-global_max)>=2^-54/43104 => diff>=-48.1;
        // local sampled lw>0 => v-local_max > -103.97 => global exp diff > -152.1 (double min ~ -745) => q_new>0.
        std::printf("  bound: min global log-exponent for reachable sampled = -48.1 - 103.97 = -152.1 > -745 (double subnormal)\n");
    }

    section("C FMA sum-loop variant (hypothetical -ffp-contract=fast): range hole");
    {
        int found = 0;
        for (float t : {0.05f, 0.1f, 0.3f, 0.6f, 0.7f, 0.8f, 1.0f, 1.2f, 2.0f}) {
            float inv = inv_temp(t);
            for (int li = 0; li < 200 && found < 4; ++li) {
                float L = -20.f + float(li) * 0.2f;
                Case c{"fma", t, {{13, L}, {14, -100.f}, {sh[1].off + 1, -100.f}}};
                if (!build(c, true)) continue;
                double qn = q_new(L, inv, c.g);
                double qo = q_old(L, inv, c.g);
                if (!(qn > 0 && qn <= 1)) {
                    ++found;
                    std::printf("  FMA hole t=%.9g L=%.9g P=%.9g m=%.9g sum_fma=%.9g q_new=%.12g old=%.12g\n",
                                t, L, double(L) * double(inv), c.g.max_v, c.g.sum_v, qn, qo);
                }
            }
        }
        std::printf("  (actual CMake runtime_ops.hip line 65 has -ffp-contract=off -> FMA holes closed)\n");
    }

    section("D seeded accept flip (base vs cand, both in range; same seed same draft)");
    {
        const int d = 13, e = 14;
        float t = 1e-4f;
        float inv = inv_temp(t);
        // search q logit at d with delta_q = P - RN(P) < 0 (old q<1) large;
        // target logit at d differs (draft vs target row) to make ratio wedge.
        float Lq = 20.f, Lp = 20.f, Le = 20.f;
        double bestw = 0;
        for (int i = -200; i <= 200; ++i) {
            float cand = 20.f + float(i) * 0.0000019f;
            double P = double(cand) * double(inv);
            double dl = P - double(float(cand * inv));
            if (dl < bestw) { bestw = dl; Lq = cand; }
        }
        // target: d logit Lp slightly below Lq? choose Lp with delta>0; e slightly above d
        double bestdp = 0;
        for (int i = -200; i <= 200; ++i) {
            float cand = 20.f + float(i) * 0.0000019f;
            double P = double(cand) * double(inv);
            double dl = P - double(float(cand * inv));
            if (dl > bestdp) { bestdp = dl; Lp = cand; }
        }
        Le = Lp + float(0.65 / double(inv));
        Case qc{"q", t, {{d, Lq}, {e, -100.f}, {sh[1].off + 1, -100.f}}};
        Case pc{"p", t, {{d, Lp}, {e, Le}, {sh[1].off + 1, -100.f}}};
        build(qc); build(pc);
        double qo = q_old(Lq, inv, qc.g), qn = q_new(Lq, inv, qc.g);
        double po = q_old(Lp, inv, pc.g), pn = q_new(Lp, inv, pc.g);
        double pe = q_new(Le, inv, pc.g);
        std::printf("  t=%.9g inv=%.9g Lq=%.9g Lp=%.9g Le=%.9g (dq=%.3g dp=%.3g)\n",
                    t, inv, Lq, Lp, Le, bestw, bestdp);
        std::printf("  q_old=%.15g q_new=%.15g | p_old=%.15g p_new=%.15g p_e=%.15g\n",
                    qo, qn, po, pn, pe);
        std::printf("  accept threshold u_old=%.15g u_new=%.15g wedge=%.3g\n",
                    po / qo, pn / qn, std::fabs(po / qo - pn / qn));
        uint64_t step = 1, seq_id = 1, emitted = 0;
        bool found = false; uint64_t seed_found = 0; double u_found = 0; bool old_acc_f = false;
        for (uint64_t seed = 1; seed < 5000000ULL; ++seed) {
            uint64_t vseed = mix64(seed ^ (step * 0x9e3779b97f4a7c15ULL) ^ (seq_id << 32) ^
                                   emitted ^ 0xD1B54A32D192ED03ULL);
            Rng vr(vseed);
            double u = vr.u01();
            bool old_acc = u * qo < po;
            bool new_acc = u * qn < pn;
            if (old_acc != new_acc) {
                seed_found = seed; u_found = u; old_acc_f = old_acc; found = true; break;
            }
        }
        if (found) {
            uint64_t qseed = mix64(seed_found ^ (step * 0x9e3779b97f4a7c15ULL) ^ (seq_id << 32) ^
                                   (emitted * 131u + 1000u + 0u));
            Rng qr(qseed);
            double uq = qr.u01();
            int owner; float lt;
            select_owner(qc.g.w, qc.g.ls, uq, owner, lt);
            uint32_t nloc = uint32_t(sh[0].n);
            std::vector<float> loc(nloc, -100.f);
            loc[d] = Lq; loc[e] = -100.f;
            auto sr = sample_shard_dense(loc.data(), nloc, 0, inv, qc.g.lm[0], lt);
            uint64_t vseed = mix64(seed_found ^ (step * 0x9e3779b97f4a7c15ULL) ^ (seq_id << 32) ^
                                   emitted ^ 0xD1B54A32D192ED03ULL);
            Rng vr(vseed);
            double u1 = vr.u01();
            double u_res = vr.u01();
            (void)u1;
            float inv_zp = float(1.0 / pc.g.sum_v), inv_zq = float(1.0 / qc.g.sum_v);
            std::vector<float> rw(nloc, 0.f);
            for (int c = 0; c < int(nloc); ++c) {
                float xp = c == d ? Lp : (c == e ? Le : -100.f);
                float xq = c == d ? Lq : -100.f;
                float pcv = std::expf(xp * inv - pc.g.max_v) * inv_zp;
                float qcv = std::expf(xq * inv - qc.g.max_v) * inv_zq;
                rw[c] = std::max(pcv - qcv, 0.f);
            }
            float lane[BS] = {};
            for (int c = 0; c < int(nloc); ++c) lane[c & 255] += rw[c];
            float warp[8];
            for (int w = 0; w < 8; ++w) {
                float tmp[32];
                for (int l = 0; l < 32; ++l) tmp[l] = lane[w * 32 + l];
                for (int o = 16; o; o >>= 1) for (int l = 0; l < o; ++l) tmp[l] += tmp[l + o];
                warp[w] = tmp[0];
            }
            for (int o = 4; o; o >>= 1) for (int w = 0; w < o; ++w) warp[w] += warp[w + o];
            float rsum0 = warp[0];
            double rw3[3] = {double(rsum0), 0.0, 0.0};
            float rls[3] = {rsum0, 0.f, 0.f};
            int ro; float rlt;
            select_owner(rw3, rls, u_res, ro, rlt);
            uint32_t rtok = 0; float running = 0.f;
            for (uint32_t base = 0; base < nloc; base += BS) {
                float acc = 0.f;
                for (uint32_t tt = 0; tt < BS && base + tt < nloc; ++tt) acc += rw[base + tt];
                if (running + acc > rlt) {
                    float a2 = running;
                    for (uint32_t tt = 0; tt < BS && base + tt < nloc; ++tt) {
                        if (rw[base + tt] > 0.f && a2 + rw[base + tt] > rlt) { rtok = base + tt; break; }
                        a2 += rw[base + tt];
                    }
                    break;
                }
                running += acc;
            }
            std::printf("  seed=%llu u_verify=%.15g old_acc=%d new_acc=%d | draft_tok=%u (q owner=%d uq=%.6g)\n",
                        (unsigned long long)seed_found, u_found, int(old_acc_f), int(!old_acc_f),
                        sr.tok, owner, uq);
            std::printf("  u_res=%.15g residual_shard_sum=%.9g (p_e=%.6g) -> base 1st=%d cand 1st=%u\n",
                        u_res, rsum0, pe, d, rtok);
        } else std::printf("  no seed found in 5e6\n");
    }

    section("E sampled law + rejection mass (exact host accept + kernel float residual, V=129280)");
    auto law_report = [&](const char* name, float tq, float tp, const float* lq, const float* lp) {
        float invq = inv_temp(tq), invp = inv_temp(tp);
        std::vector<std::pair<int, float>> tq0, tq1, tq2, tp0, tp1, tp2;
        for (int i = 0; i < sh[0].n; ++i) { tq0.push_back({i, lq[i]}); tp0.push_back({i, lp[i]}); }
        for (int i = 0; i < sh[1].n; ++i) { tq1.push_back({i, lq[sh[1].off + i]}); tp1.push_back({i, lp[sh[1].off + i]}); }
        for (int i = 0; i < sh[2].n; ++i) { tq2.push_back({i, lq[sh[2].off + i]}); tp2.push_back({i, lp[sh[2].off + i]}); }
        Stats sq[3] = {stats_terms(tq0, invq, false), stats_terms(tq1, invq, false), stats_terms(tq2, invq, false)};
        Stats sp[3] = {stats_terms(tp0, invp, false), stats_terms(tp1, invp, false), stats_terms(tp2, invp, false)};
        Global gq, gp; bool okq = combine(sq, gq), okp = combine(sp, gp);
        // double build_distribution reference (both q and p)
        double invq_d = 1.0 / double(std::max(tq, 1e-5f)), invp_d = 1.0 / double(std::max(tp, 1e-5f));
        double mq_d = -1e300, mp_d = -1e300;
        for (int i = 0; i < kV; ++i) {
            mq_d = std::max(mq_d, double(lq[i]) * invq_d);
            mp_d = std::max(mp_d, double(lp[i]) * invp_d);
        }
        std::vector<double> qdbl(kV), pdbl(kV);
        double sumq_d = 0, sump_d = 0;
        for (int i = 0; i < kV; ++i) {
            qdbl[i] = std::exp(double(lq[i]) * invq_d - mq_d); sumq_d += qdbl[i];
            pdbl[i] = std::exp(double(lp[i]) * invp_d - mp_d); sump_d += pdbl[i];
        }
        for (int i = 0; i < kV; ++i) { qdbl[i] /= sumq_d; pdbl[i] /= sump_d; }
        float inv_zp = float(1.0 / gp.sum_v), inv_zq = float(1.0 / gq.sum_v);
        double sum_pc = 0, sum_qc = 0, Z = 0; // Z later per-shard float
        double maxrel_p = 0, maxrel_q = 0;
        std::vector<double> qact(kV), pact(kV), qh(kV), ph(kV), qoh(kV), poh(kV), rw(kV);
        double sum_qact = 0, sum_pact = 0, sum_qh = 0, sum_ph = 0, sum_qoh = 0, sum_poh = 0;
        bool old_range = true;
        for (int i = 0; i < kV; ++i) {
            int r = i < sh[1].off ? 0 : (i < sh[2].off ? 1 : 2);
            float vq = lq[i] * invq, vp = lp[i] * invp;
            float wq_c = (sq[r].sum > 0) ? std::expf(vq - sq[r].m) : 0.f;
            float wp_c = (sp[r].sum > 0) ? std::expf(vp - sp[r].m) : 0.f;
            qact[i] = (gq.w[r] > 0) ? (gq.w[r] / gq.sum_v) * double(wq_c) / double(sq[r].sum) : 0.0;
            pact[i] = (gp.w[r] > 0) ? (gp.w[r] / gp.sum_v) * double(wp_c) / double(sp[r].sum) : 0.0;
            qh[i] = q_new(lq[i], invq, gq); ph[i] = q_new(lp[i], invp, gp);
            qoh[i] = q_old(lq[i], invq, gq); poh[i] = q_old(lp[i], invp, gp);
            if (!(qoh[i] > 0 && qoh[i] <= 1) || !(poh[i] > 0 && poh[i] <= 1)) old_range = false;
            sum_qact += qact[i]; sum_pact += pact[i];
            sum_qh += qh[i]; sum_ph += ph[i]; sum_qoh += qoh[i]; sum_poh += poh[i];
            if (qact[i] > 1e-300) maxrel_q = std::max(maxrel_q, std::fabs(qh[i] - qact[i]) / qact[i]);
            if (pact[i] > 1e-300) maxrel_p = std::max(maxrel_p, std::fabs(ph[i] - pact[i]) / pact[i]);
            float pc = std::expf(vp - gp.max_v) * inv_zp;
            float qc = std::expf(vq - gq.max_v) * inv_zq;
            sum_pc += pc; sum_qc += qc;
            rw[i] = std::max(pc - qc, 0.f);
        }
        // kernel per-shard float residual sums
        double Zsh[3];
        for (int r = 0; r < 3; ++r) {
            float lane[BS] = {};
            for (int li = 0; li < sh[r].n; ++li) {
                int gi = sh[r].off + li;
                lane[li & 255] += float(rw[gi]);
            }
            float warp[8];
            for (int w = 0; w < 8; ++w) {
                float tmp[32];
                for (int l = 0; l < 32; ++l) tmp[l] = lane[w * 32 + l];
                for (int o = 16; o; o >>= 1) for (int l = 0; l < o; ++l) tmp[l] += tmp[l + o];
                warp[w] = tmp[0];
            }
            for (int o = 4; o; o >>= 1) for (int w = 0; w < o; ++w) warp[w] += warp[w + o];
            Zsh[r] = warp[0];
        }
        Z = Zsh[0] + Zsh[1] + Zsh[2];
        auto compose = [&](const std::vector<double>& qd, const std::vector<double>& pd,
                           double& R, double& tv, double& tv_nom, double& max_err) {
            R = 0; double sumA = 0;
            std::vector<double> L(kV);
            for (int i = 0; i < kV; ++i) {
                double alpha = (pd[i] >= qd[i]) ? 1.0 : (qd[i] > 0 ? pd[i] / qd[i] : 0.0);
                alpha = std::clamp(alpha, 0.0, 1.0);
                double A = qact[i] * alpha;
                sumA += A;
                L[i] = A;
            }
            R = 1.0 - sumA;
            if (Z > 0) for (int i = 0; i < kV; ++i) L[i] += R * rw[i] / Z;
            tv = 0; tv_nom = 0; max_err = 0;
            for (int i = 0; i < kV; ++i) {
                tv += std::fabs(L[i] - pdbl[i]);
                tv_nom += std::fabs(L[i] - pact[i]);
                max_err = std::max(max_err, std::fabs(L[i] - pdbl[i]));
            }
            tv *= 0.5; tv_nom *= 0.5;
        };
        double Rn, tvn, tvn_nom, men, Ro, tvo, tvo_nom, meo;
        compose(qh, ph, Rn, tvn, tvn_nom, men);
        if (old_range) compose(qoh, poh, Ro, tvo, tvo_nom, meo);
        std::printf("  %-16s okq=%d okp=%d invq=%.9g invp=%.9g sum_qh=%.12g sum_ph=%.12g\n",
                    name, okq, okp, invq, invp, sum_qh, sum_ph);
        std::printf("    sum(qact)=%.12g sum(pact)=%.12g sum_pc=%.12g sum_qc=%.12g Zsh=[%.9g %.9g %.9g] sum=%.12g\n",
                    sum_qact, sum_pact, sum_pc, sum_qc, Zsh[0], Zsh[1], Zsh[2], Z);
        std::printf("    host-vs-kernel maxrel q=%.3g p=%.3g | CAND R=%.12g (R-Z=%.3g) TV(pdbl)=%.3g TV(pact)=%.3g max=%.3g\n",
                    maxrel_q, maxrel_p, Rn, Rn - Z, tvn, tvn_nom, men);
        std::printf("    old_range=%d %s\n", int(old_range),
                    old_range ? ([&]() { static char b[128]; std::snprintf(b, sizeof b,
                        "OLD R=%.12g (R-Z=%.3g) TV(pdbl)=%.3g TV(pact)=%.3g max=%.3g",
                        Ro, Ro - Z, tvo, tvo_nom, meo); return b; }())
                              : "OLD has q/p>1 -> E_PROTOCOL in this config");
    };
    {
        Rng gen(0x5eed1234ULL);
        std::vector<float> lq(kV), lp(kV);
        for (int i = 0; i < kV; ++i) {
            lq[i] = float((gen.u01() - 0.5) * 8.0) - 6.0f;
            lp[i] = lq[i] + float((gen.u01() - 0.5) * 1.5);
        }
        lq[13] = 9.5f; lq[sh[1].off + 777] = 10.2f; lq[sh[2].off + 40000] = 9.8f;
        lp[13] = 8.9f; lp[sh[1].off + 777] = 10.5f; lp[sh[2].off + 40000] = 10.7f; lp[sh[2].off + 1234] = 9.9f;
        law_report("ordinary_t1.2", 1.2f, 1.2f, lq.data(), lp.data());
        // Different temps
        law_report("ordinary_1.2/.8", 1.2f, 0.8f, lq.data(), lp.data());
        // Peaky small-temp (low tails) q peak d=13 L=20, p has peak e=14 L=20.0009
        std::vector<float> pq(kV, -100.f), pp(kV, -100.f);
        pq[13] = 20.f;
        pp[13] = 20.f; pp[14] = 20.0009f;
        law_report("peaky_t.6", 0.6f, 0.6f, pq.data(), pp.data());
        std::vector<float> lq2(kV, -100.f), lp2(kV, -100.f);
        lq2[4131] = 0.1f; lq2[555] = 0.0999f;
        lp2[4131] = 0.0995f; lp2[555] = 0.1f;
        law_report("tiny_t.01", 0.01f, 0.01f, lq2.data(), lp2.data());
    }
    section("F compiled FMA / rounding spot check");
    {
        float t = 0.6f, inv = inv_temp(t), x = 20.f;
        float v = x * inv;
        double P = double(x) * double(inv);
        std::printf("  t=0.6 L=20: inv=0x%08x v_f32=%.9g (hex %.9a) P_dbl-v=%.3g "
                    "exp(v-m)-1=%.3g exp(P-m)-1=%.3g\n",
                    *(uint32_t*)&inv, v, v, P - double(v), std::expm1(double(v) - double(v)),
                    std::expm1(P - double(v)));
        float t2 = 0.01f, inv2 = inv_temp(t2), x2 = 0.1f;
        float v2 = x2 * inv2; double P2 = double(x2) * double(inv2);
        std::printf("  t=.01 L=.1: inv2=%.9g v2=%.9g P2-v2=%.3g exp(P2-v2)-1=%.3g (cand q on sum=1: 1.0)\n",
                    inv2, v2, P2 - double(v2), std::expm1(P2 - double(v2)));
    }
    return 0;
}
