// d109 independent source-bound witness for d106 floor threshold.
// floor_f32_cand/select_cand/select_base are extracted verbatim from pinned d106.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
#include "halomesh_engine.h"
#include "extracted.inc"

static int g_fail = 0, g_pass = 0;
static int g_sample_totals[6] = {}, g_res_totals[6] = {}, g_stats_kernel_neq = 0;
static int g_sweep_sample[4] = {}, g_sweep_res[4] = {};
#define OK(cond, ...) do { if (cond) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint32_t fbits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float ffrom(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }

struct SM64 {
    uint64_t s;
    explicit SM64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u53() { return double(next() >> 11) * 0x1.0p-53; }
};

// Independent monotone-bit oracle for greatest binary32 <= target.
static bool floor_oracle(double t, float &out) {
    if (!std::isfinite(t) || t < 0.0 || t > double(std::numeric_limits<float>::max())) return false;
    if (t == 0.0) { out = ffrom(0); return true; }
    uint32_t lo = 0, hi = 0x7f7fffffu;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo + 1u) / 2u;
        if (double(ffrom(mid)) <= t) lo = mid; else hi = mid - 1u;
    }
    out = ffrom(lo);
    return true;
}
static bool floor_round_mut(double t, float &out) {
    if (!std::isfinite(t) || t < 0.0 || t > double(std::numeric_limits<float>::max())) return false;
    out = float(t); return true;
}
static bool floor_ceil_mut(double t, float &out) {
    if (!floor_round_mut(t, out)) return false;
    if (double(out) < t && out < std::numeric_limits<float>::max())
        out = std::nextafterf(out, INFINITY);
    return true;
}
static bool floor_down_mut(double t, float &out) {
    if (!floor_f32_cand(t, out)) return false;
    if (out > 0.f) out = std::nextafterf(out, 0.0f);
    return true;
}
static bool floor_up_mut(double t, float &out) {
    if (!floor_f32_cand(t, out)) return false;
    if (out < std::numeric_limits<float>::max()) out = std::nextafterf(out, INFINITY);
    return true;
}

// Exact host mirrors of runtime_ops.hip k_logits_*stats block_sum/block_max.
static float block_sum_gpu(const float in[256]) {
    float warp[8];
    for (int w = 0; w < 8; ++w) {
        float a[32], b[32];
        for (int l = 0; l < 32; ++l) a[l] = in[w * 32 + l];
        for (int o = 16; o; o >>= 1) {
            for (int l = 0; l < 32; ++l) b[l] = a[l] + ((l + o < 32) ? a[l + o] : a[l]);
            for (int l = 0; l < 32; ++l) a[l] = b[l];
        }
        warp[w] = a[0];
    }
    float a[32] = {}, b[32];
    for (int l = 0; l < 8; ++l) a[l] = warp[l];
    for (int o = 16; o; o >>= 1) {
        for (int l = 0; l < 32; ++l) b[l] = a[l] + ((l + o < 32) ? a[l + o] : a[l]);
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}
static float block_max_gpu(const float in[256]) {
    float warp[8];
    for (int w = 0; w < 8; ++w) {
        float a[32], b[32];
        for (int l = 0; l < 32; ++l) a[l] = in[w * 32 + l];
        for (int o = 16; o; o >>= 1) {
            for (int l = 0; l < 32; ++l) {
                float other = (l + o < 32) ? a[l + o] : a[l];
                b[l] = (a[l] < other) ? other : a[l];
            }
            for (int l = 0; l < 32; ++l) a[l] = b[l];
        }
        warp[w] = a[0];
    }
    float a[32], b[32];
    for (int l = 0; l < 32; ++l) a[l] = (l < 8) ? warp[l] : -INFINITY;
    for (int o = 16; o; o >>= 1) {
        for (int l = 0; l < 32; ++l) {
            float other = (l + o < 32) ? a[l + o] : a[l];
            b[l] = (a[l] < other) ? other : a[l];
        }
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}
static void stats_kernel(const float *row, uint32_t n, float inv_t, float &m, float &sum) {
    float tmax[256], lane[256] = {};
    for (int t = 0; t < 256; ++t) {
        float mm = -INFINITY;
        for (uint32_t c = uint32_t(t); c < n; c += 256u) {
            float v = row[c] * inv_t;
            if (v > mm) mm = v;
        }
        tmax[t] = mm;
    }
    m = block_max_gpu(tmax);
    sum = 0.f;
    if (std::isfinite(m)) {
        for (int t = 0; t < 256; ++t) {
            float s = 0.f;
            for (uint32_t c = uint32_t(t); c < n; c += 256u) s += std::exp(row[c] * inv_t - m);
            lane[t] = s;
        }
        sum = block_sum_gpu(lane);
    }
}
static float residual_sum_kernel(const float *p, const float *q, uint32_t n,
                                 float inv_tp, float maxp, float inv_zp,
                                 float inv_tq, float maxq, float inv_zq) {
    float lane[256] = {};
    for (int t = 0; t < 256; ++t) {
        float s = 0.f;
        for (uint32_t c = uint32_t(t); c < n; c += 256u) {
            float pc = std::exp(p[c] * inv_tp - maxp) * inv_zp;
            float qc = std::exp(q[c] * inv_tq - maxq) * inv_zq;
            s += std::fmax(pc - qc, 0.f);
        }
        lane[t] = s;
    }
    return block_sum_gpu(lane);
}

struct Tile { uint32_t base = 0, n = 0; float w[256] = {}, inc[256] = {}, gate = 0.f; };
struct RowKernel { std::vector<Tile> tiles; uint32_t n_local = 0, last_pos = UINT32_MAX; };
static RowKernel build_sample(const float *row, uint32_t n, float inv_t, float local_max) {
    RowKernel rk; rk.n_local = n; float running = 0.f;
    for (uint32_t base = 0; base < n; base += 256u) {
        Tile tile; tile.base = base; tile.n = std::min<uint32_t>(256u, n - base);
        float scan[256] = {};
        for (uint32_t t = 0; t < tile.n; ++t) {
            uint32_t c = base + t;
            tile.w[t] = std::exp(row[c] * inv_t - local_max);
            scan[t] = tile.w[t];
            if (tile.w[t] > 0.f) rk.last_pos = c;
        }
        float warp_sums[8] = {};
        for (uint32_t ww = 0; ww < 8; ++ww) {
            float a[32] = {}, b[32];
            for (int l = 0; l < 32; ++l) {
                uint32_t t = ww * 32u + uint32_t(l);
                a[l] = (t < tile.n) ? scan[t] : 0.f;
            }
            for (int o = 1; o < 32; o <<= 1) {
                for (int l = 0; l < 32; ++l) b[l] = a[l] + ((l >= o) ? a[l - o] : 0.f);
                for (int l = 0; l < 32; ++l) a[l] = b[l];
            }
            warp_sums[ww] = a[31];
            for (int l = 0; l < 32; ++l) {
                uint32_t t = ww * 32u + uint32_t(l);
                if (t < tile.n) scan[t] = a[l];
            }
        }
        float tile_total = 0.f;
        for (int ww = 0; ww < 8; ++ww) tile_total += warp_sums[ww];
        for (uint32_t t = 0; t < tile.n; ++t) {
            float off = running;
            for (uint32_t k = 0; k < (t >> 5); ++k) off += warp_sums[k];
            tile.inc[t] = off + scan[t];
        }
        tile.gate = running + tile_total;
        running += tile_total;
        rk.tiles.push_back(tile);
    }
    return rk;
}
static RowKernel build_residual(const float *p, const float *q, uint32_t n,
                                float inv_tp, float maxp, float inv_zp,
                                float inv_tq, float maxq, float inv_zq) {
    RowKernel rk; rk.n_local = n; float running = 0.f;
    for (uint32_t base = 0; base < n; base += 256u) {
        Tile tile; tile.base = base; tile.n = std::min<uint32_t>(256u, n - base);
        float scan[256] = {};
        for (uint32_t t = 0; t < tile.n; ++t) {
            uint32_t c = base + t;
            float pc = std::exp(p[c] * inv_tp - maxp) * inv_zp;
            float qc = std::exp(q[c] * inv_tq - maxq) * inv_zq;
            tile.w[t] = std::fmax(pc - qc, 0.f);
            scan[t] = tile.w[t];
            if (tile.w[t] > 0.f) rk.last_pos = c;
        }
        float warp_sums[8] = {};
        for (uint32_t ww = 0; ww < 8; ++ww) {
            float a[32] = {}, b[32];
            for (int l = 0; l < 32; ++l) {
                uint32_t t = ww * 32u + uint32_t(l);
                a[l] = (t < tile.n) ? scan[t] : 0.f;
            }
            for (int o = 1; o < 32; o <<= 1) {
                for (int l = 0; l < 32; ++l) b[l] = a[l] + ((l >= o) ? a[l - o] : 0.f);
                for (int l = 0; l < 32; ++l) a[l] = b[l];
            }
            warp_sums[ww] = a[31];
            for (int l = 0; l < 32; ++l) {
                uint32_t t = ww * 32u + uint32_t(l);
                if (t < tile.n) scan[t] = a[l];
            }
        }
        float tile_total = 0.f;
        for (int ww = 0; ww < 8; ++ww) tile_total += warp_sums[ww];
        for (uint32_t t = 0; t < tile.n; ++t) {
            float off = running;
            for (uint32_t k = 0; k < (t >> 5); ++k) off += warp_sums[k];
            tile.inc[t] = off + scan[t];
        }
        tile.gate = running + tile_total;
        running += tile_total;
        rk.tiles.push_back(tile);
    }
    return rk;
}
static uint32_t pick_row(const RowKernel &rk, float target) {
    for (const auto &tile : rk.tiles) {
        if (tile.gate > target) {
            for (uint32_t t = 0; t < tile.n; ++t)
                if (tile.w[t] > 0.f && tile.inc[t] > target) return tile.base + t;
        }
    }
    return (rk.last_pos < rk.n_local) ? rk.last_pos : 0u;
}
static uint32_t pick_row_double(const RowKernel &rk, double target) {
    for (const auto &tile : rk.tiles) {
        if (double(tile.gate) > target) {
            for (uint32_t t = 0; t < tile.n; ++t)
                if (tile.w[t] > 0.f && double(tile.inc[t]) > target) return tile.base + t;
        }
    }
    return (rk.last_pos < rk.n_local) ? rk.last_pos : 0u;
}
// Inject fresh reachable Rng u (53-bit grid) into the rounding-up half-ulp zone just
// below every kernel CDF boundary; old must skip the boundary, new must equal double q.
static void geom_owner_q(const double w[3], const float ls[3], double u, int &owner, double &q);
static void boundary_sweep(const RowKernel rk[3], const float S[3], int out[4]) {
    for (int r = 0; r < 3; ++r) {
        double s = double(S[r]);
        if (!(s > 0.0)) continue;
        double w[3] = {0, 0, 0}; float ls[3] = {0, 0, 0};
        w[r] = s; ls[r] = S[r];
        for (uint32_t c = 0; c < rk[r].n_local; ++c) {
            const Tile &tile = rk[r].tiles[c / 256u];
            uint32_t t = c % 256u;
            if (!(tile.w[t] > 0.f)) continue;
            float inc = tile.inc[t];
            if (!(inc > 0.f)) continue;
            float prev = std::nextafterf(inc, 0.f);
            if (!(prev < inc)) continue;
            double qstar = double(inc) - 0.25 * (double(inc) - double(prev));
            int64_t k0 = (int64_t)std::llround((qstar / s) * 0x1.0p53);
            for (int64_t dk = -256; dk <= 256; ++dk) {
                int64_t kk = k0 + dk;
                if (kk < 0 || kk >= (int64_t(1) << 53)) continue;
                double u = double(kk) * 0x1.0p-53;
                int o = -1, ob = -1, og = -1; float tn = 0, tb = 0; double q = 0;
                if (select_cand(w, ls, u, o, tn) != HM_ENGINE_OK) continue;
                select_base(w, ls, u, ob, tb);
                geom_owner_q(w, ls, u, og, q);
                if (o != r || ob != r || og != r) continue;
                if (fbits(tb) != fbits(inc)) continue;
                if (!(double(tn) < double(inc) && q < double(inc))) continue;
                uint32_t ref = pick_row_double(rk[r], q);
                uint32_t np = pick_row(rk[r], tn);
                uint32_t op = pick_row(rk[r], tb);
                ++out[0];
                if (np != ref) ++out[1];
                if (op != ref) ++out[2];
                ++out[3];
                break;
            }
        }
    }
}

struct Combined { double w[3]; float max_v; double sum_v; float local_sum[3]; float local_max[3]; };
static Combined combine_stats(const float mx[3], const float sm[3]) {
    Combined c{}; float gm = -INFINITY;
    for (int r = 0; r < 3; ++r) { c.local_max[r] = mx[r]; c.local_sum[r] = sm[r]; if (mx[r] > gm) gm = mx[r]; }
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        double wr = (sm[r] > 0.f && std::isfinite(mx[r]))
                        ? double(sm[r]) * std::exp(double(mx[r]) - double(gm)) : 0.0;
        c.w[r] = wr; total += wr;
    }
    c.max_v = gm; c.sum_v = total;
    return c;
}
static void geom_owner_q(const double w[3], const float ls[3], double u, int &owner, double &q) {
    double total = w[0] + w[1] + w[2];
    double rem = u * total;
    int chosen = -1, last = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && ls[r] > 0.f) { last = r; if (chosen < 0 && rem < w[r]) { chosen = r; break; } }
        rem -= w[r];
    }
    if (chosen < 0) { chosen = last; rem = w[chosen]; }
    owner = chosen;
    double frac = std::clamp(rem / w[chosen], 0.0, 1.0);
    q = frac * double(ls[chosen]);
}
static std::vector<double> ref_probs(const float *logits, uint32_t n, double invd = 1.0) {
    std::vector<double> p(n);
    double mx = double(logits[0]) * invd;
    for (uint32_t i = 1; i < n; ++i) if (double(logits[i]) * invd > mx) mx = double(logits[i]) * invd;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        p[i] = std::exp(double(logits[i]) * invd - mx);
        sum += p[i];
    }
    for (uint32_t i = 0; i < n; ++i) p[i] /= sum;
    return p;
}
static uint32_t sample_ref_probs(const std::vector<double> &p, double u) {
    double total = 0.0; for (double x : p) total += x;
    double target = u * total, acc = 0.0; uint32_t last = 0;
    for (uint32_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) last = i;
        acc += p[i];
        if (target < acc) return i;
    }
    return last;
}

static void test_floor_direct() {
    std::vector<double> qv = {0.0, -0.0, 0x1.0p-149, 0x1.0p-150, 0x1.8p-149, 0x1.0p-148,
                              0.5, 1.0, std::nextafter(1.0, 0.0), std::nextafter(1.0, 2.0),
                              1.0 + 0.6 * std::ldexp(1.0, -23), 1.0 - 0.6 * std::ldexp(1.0, -24),
                              double(std::numeric_limits<float>::max()),
                              std::nextafter(double(std::numeric_limits<float>::max()), 0.0),
                              std::nextafter(double(std::numeric_limits<float>::max()), INFINITY)};
    for (int e = -149; e <= 127; ++e) {
        double base = std::ldexp(1.0, e);
        if (base > double(std::numeric_limits<float>::max())) break;
        float fb = float(base);
        double lo = double(fb), hi = double(std::nextafterf(fb, INFINITY));
        for (double frac : {0.0, 0.25, 0.5, 0.5000000001, 0.75, 0.999999999})
            qv.push_back(lo + frac * (hi - lo));
    }
    SM64 rng(0xf100d509ULL);
    for (int i = 0; i < 200000; ++i) {
        uint64_t b = rng.next();
        double t = std::ldexp(double(b >> 11) * 0x1.0p-53, int(b % 255) - 127);
        if (std::isfinite(t) && t >= 0.0 && t <= double(std::numeric_limits<float>::max())) qv.push_back(t);
    }
    int valid = 0, neigh = 0;
    for (double q : qv) {
        float got = 0.f, exp = 0.f;
        bool a = floor_f32_cand(q, got), b = floor_oracle(q, exp);
        OK(a == b, "floor accept q=%.17g got=%d exp=%d", q, a, b);
        if (!a) continue;
        ++valid;
        OK(fbits(got) == fbits(exp), "floor bits q=%.17g got=0x%08x exp=0x%08x", q, fbits(got), fbits(exp));
        if (q == 0.0) OK(fbits(got) == 0, "zero sign got=0x%08x", fbits(got));
        OK(double(got) <= q, "floor > q %.17g %.17g", double(got), q);
        float up = std::nextafterf(got, INFINITY);
        OK(double(up) > q, "successor not > q q=%.17g floor=%.9g up=%.9g", q, double(got), double(up));
        float cs[5] = {std::nextafterf(got, 0.f), got, up, std::nextafterf(up, INFINITY), -0.0f};
        for (float c : cs) {
            OK((double(c) > q) == (double(c) > double(got)),
               "c>q!=c>floor q=%.17g c=%.9g", q, double(c));
            ++neigh;
        }
    }
    double bad[] = {-1.0, -0x1.0p-149,
                    std::nextafter(double(std::numeric_limits<float>::max()), INFINITY),
                    INFINITY, -INFINITY, NAN, -NAN};
    for (double q : bad) {
        float sent = 123.5f, exp = 0.f;
        bool a = floor_f32_cand(q, sent), b = floor_oracle(q, exp);
        OK(!a && !b, "bad accept q=%.17g got=%d exp=%d", q, a, b);
        OK(fbits(sent) == fbits(123.5f), "bad mutated out q=%.17g", q);
    }
    auto run_mut = [&](const char *name, bool (*fn)(double, float &)) {
        int fails = 0; double fq = 0; float ff = 0, fc = 0;
        for (double q : qv) {
            if (!std::isfinite(q) || q < 0 || q > double(std::numeric_limits<float>::max())) continue;
            float f = 0.f; if (!fn(q, f)) continue;
            float cs[4] = {std::nextafterf(f, 0.f), f, std::nextafterf(f, INFINITY),
                           std::nextafterf(std::nextafterf(f, INFINITY), INFINITY)};
            for (float c : cs) {
                if ((double(c) > q) != (double(c) > double(f))) {
                    if (!fails) { fq = q; ff = f; fc = c; }
                    ++fails; break;
                }
            }
        }
        std::printf("MUTANT %-10s pointwise_fail_q=%d first(q=%.17g f=%.9g[0x%08x] c=%.9g)\n",
                    name, fails, fq, double(ff), fbits(ff), double(fc));
        OK(fails > 0, "mutant %s failed to fail", name);
    };
    run_mut("round", floor_round_mut);
    run_mut("ceil", floor_ceil_mut);
    run_mut("down1ulp", floor_down_mut);
    run_mut("up1ulp", floor_up_mut);
    std::printf("FLOOR q=%zu valid=%d neigh=%d pass=%d fail=%d\n", qv.size(), valid, neigh, g_pass, g_fail);
}

static void test_select_edges() {
    auto expect_ok = [&](const double w[3], const float ls[3], double u, int eo, float et, const char *tag) {
        int o = -99; float t = -99.f;
        hm_engine_status_t st = select_cand(w, ls, u, o, t);
        OK(st == HM_ENGINE_OK && o == eo && fbits(t) == fbits(et),
           "%s st=%d o=%d/%d t=0x%08x/0x%08x", tag, int(st), o, eo, fbits(t), fbits(et));
    };
    {
        double w[3] = {1, 0, 0}; float ls[3] = {1, 0, 0}; int o; float t;
        OK(select_cand(w, ls, 0.0, o, t) == HM_ENGINE_OK && o == 0 && fbits(t) == 0, "u0 +0");
        OK(select_cand(w, ls, -0.0, o, t) == HM_ENGINE_OK && o == 0 && fbits(t) == 0, "u-0 +0");
        OK(select_cand(w, ls, 1.0, o, t) == HM_ENGINE_OK && o == 0 && t == 1.f, "u1 rank0");
        double u = 1.0 - 0.25 * std::ldexp(1.0, -24); // just below 1, rounds up to 1
        float fl = 0.f; floor_oracle(u, fl);
        expect_ok(w, ls, u, 0, fl, "mid-up floor");
        int bo; float bt; select_base(w, ls, u, bo, bt);
        OK(fbits(bt) == fbits(float(u)) && fbits(bt) != fbits(fl), "old=roundup differs floor");
        expect_ok(w, ls, 1.0 - 0.75 * std::ldexp(1.0, -24), 0, fl, "mid-down");
    }
    {
        double w[3] = {0, 2, 3}; float ls[3] = {7, 2, 3};
        expect_ok(w, ls, 0.0, 1, 0.0f, "skip zero w rank");
        expect_ok(w, ls, 1.0, 2, 3.0f, "u1 last positive");
        double w2[3] = {2, 0, 3}; float ls2[3] = {2, 9, 3};
        expect_ok(w2, ls2, 0.0, 0, 0.f, "w>0 sum>0 rank0");
    }
    {
        double w[3] = {std::numeric_limits<float>::max(), 0, 0};
        float ls[3] = {std::numeric_limits<float>::max(), 0, 0};
        float fl = 0.f; floor_oracle(double(std::numeric_limits<float>::max()), fl);
        expect_ok(w, ls, 1.0, 0, fl, "FLT_MAX u1");
        double u = std::nextafter(1.0, 0.0);
        floor_oracle(u * double(std::numeric_limits<float>::max()), fl);
        int o; float t;
        OK(select_cand(w, ls, u, o, t) == HM_ENGINE_OK && fbits(t) == fbits(fl), "FLT_MAX near1 floor");
    }
    {
        float sub = ffrom(1);
        double ws[3] = {double(sub), 0, 0}; float lss[3] = {sub, 0, 0};
        float fl = 0.f; floor_oracle(0.5 * double(sub), fl);
        expect_ok(ws, lss, 0.5, 0, fl, "subnormal mid");
        double u = 1.0; float exp = 0.f; floor_oracle(double(sub), exp);
        expect_ok(ws, lss, u, 0, exp, "subnormal u1");
        float sent = 42.f;
        OK(floor_f32_cand(0.5 * double(sub), sent) && fbits(sent) == 0, "subnormal floor0");
    }
    {
        double w[3] = {-0.0, 1, 0}; float ls[3] = {-0.0f, 1, 0}; int o = -1; float t = -1;
        OK(select_cand(w, ls, 0.5, o, t) == HM_ENGINE_OK && o == 1, "-0 weight rank skipped");
    }
    auto expect_bad = [&](const double w[3], const float ls[3], double u, const char *tag) {
        int o = 123; float t = 456.25f;
        hm_engine_status_t st = select_cand(w, ls, u, o, t);
        OK(st == HM_ENGINE_E_INVALID, "%s status=%d", tag, int(st));
        OK(o == 123 && fbits(t) == fbits(456.25f), "%s touched outputs", tag);
    };
    { double w[3]={1,0,0}; float ls[3]={1,0,0};
      expect_bad(w, ls, NAN, "u NaN"); expect_bad(w, ls, INFINITY, "u +inf");
      expect_bad(w, ls, -INFINITY, "u -inf"); expect_bad(w, ls, -1e-300, "u neg");
      expect_bad(w, ls, std::nextafter(1.0, 2.0), "u >1"); }
    { float ls[3]={1,0,0};
      double wn[3]={NAN,0,0}, wi[3]={INFINITY,0,0}, wni[3]={-INFINITY,0,0}, wneg[3]={-1,0,0};
      expect_bad(wn, ls, .5, "w NaN"); expect_bad(wi, ls, .5, "w inf");
      expect_bad(wni, ls, .5, "w -inf"); expect_bad(wneg, ls, .5, "w neg"); }
    { double w[3]={1,0,0};
      float lsn[3]={NAN,0,0}, lsi[3]={INFINITY,0,0}, lsni[3]={-INFINITY,0,0}, lsneg[3]={-1,0,0};
      expect_bad(w, lsn, .5, "sum NaN"); expect_bad(w, lsi, .5, "sum inf");
      expect_bad(w, lsni, .5, "sum -inf"); expect_bad(w, lsneg, .5, "sum neg"); }
    { double w[3]={1,0,0}; float ls[3]={0,1,1}; expect_bad(w, ls, .5, "w>0 sum0"); }
    { double w[3]={0,0,0}; float ls[3]={1,1,1}; expect_bad(w, ls, .5, "w all0"); }
    { double w[3]={0,0,0}; float ls[3]={0,0,0}; expect_bad(w, ls, .5, "total0"); }
    { double w[3]={1e308,1e308,0}; float ls[3]={1,1,0};
      expect_bad(w, ls, .5, "total double overflow"); }
    std::printf("SELECT_EDGES pass=%d fail=%d\n", g_pass, g_fail);
}

static void test_boundary_witnesses() {
    // ---- bonus / draft sample-shard witness, n=2 ----
    std::vector<float> row = {0.f, -0.69314718f};
    float mx[3] = {-INFINITY, -INFINITY, -INFINITY}, sm[3] = {0, 0, 0};
    stats_kernel(row.data(), 2, 1.f, mx[0], sm[0]);
    Combined cb = combine_stats(mx, sm);
    RowKernel rk = build_sample(row.data(), 2, 1.f, cb.max_v);
    double S = double(cb.local_sum[0]);
    double w[3] = {cb.w[0], cb.w[1], cb.w[2]};
    float ls[3] = {cb.local_sum[0], cb.local_sum[1], cb.local_sum[2]};
    bool found = false;
    double found_u = 0; uint64_t found_k = 0; double found_q = 0; float tnew = 0, told = 0;
    uint32_t pnew = 0, pold = 0, pref = 0;
    uint64_t k0 = uint64_t(std::llround((1.0 / S) * 0x1.0p53));
    for (int dk = -200000; dk <= 200000 && !found; ++dk) {
        if (int64_t(k0) + dk < 0) continue;
        uint64_t k = uint64_t(int64_t(k0) + dk);
        if (k >= (uint64_t(1) << 53)) continue;
        double u = double(k) * 0x1.0p-53;
        int o = -1, ob = -1, og = -1; double q = 0;
        float tn = 0, tb = 0;
        if (select_cand(w, ls, u, o, tn) != HM_ENGINE_OK) continue;
        select_base(w, ls, u, ob, tb);
        geom_owner_q(w, ls, u, og, q);
        if (o != 0 || ob != 0 || og != 0) continue;
        if (fbits(tb) != fbits(1.0f)) continue;
        if (!(double(tn) < 1.0 && q < 1.0)) continue;
        uint32_t pn = pick_row(rk, tn), pb = pick_row(rk, tb), pr = pick_row_double(rk, q);
        if (pn == 0 && pb == 1 && pr == 0) {
            found = true; found_u = u; found_k = k; found_q = q; tnew = tn; told = tb;
            pnew = pn; pold = pb; pref = pr;
        }
    }
    OK(found, "sample boundary rounding-up witness found");
    OK(fbits(tnew) == fbits(std::nextafterf(1.0f, 0.f)) && fbits(told) == fbits(1.0f),
       "sample floor=prev1/old=1 bits new=0x%08x old=0x%08x", fbits(tnew), fbits(told));
    std::printf("WITNESS sample/bonus n=2 sum=%.9g u=%.17g k=%llu q=%.17g new=0x%08x old=0x%08x newTok=%u oldTok=%u pointTok=%u\n",
                S, found_u, (unsigned long long)found_k, found_q, fbits(tnew), fbits(told), pnew, pold, pref);
    // pointwise old misses the inc==1 bucket: count how many reachable u in interval.
    int interval_k = 0;
    int64_t lo = 0, hi = 0;
    for (int64_t kk = int64_t(k0) - 200000; kk < int64_t(k0) + 200000; ++kk) {
        if (kk < 0 || kk >= (int64_t(1) << 53)) continue;
        double u = double(kk) * 0x1.0p-53;
        float tn = 0, tb = 0; int o, ob;
        if (select_cand(w, ls, u, o, tn) != HM_ENGINE_OK) continue;
        select_base(w, ls, u, ob, tb);
        bool badold = pick_row(rk, tb) != 0;
        if (badold) { if (!interval_k) lo = kk; hi = kk; ++interval_k; }
    }
    std::printf("WITNESS sample reachable rounding-up draw k-range ~[%lld,%lld] count_in_400k=%d\n",
                (long long)lo, (long long)hi, interval_k);

    // ---- residual witness, n=3 ----
    std::vector<float> p = {0.f, -1.f, -3.f}, qrow = {-1.f, -2.f, -0.5f};
    float pmx[3] = {-INFINITY, -INFINITY, -INFINITY}, psm[3] = {0,0,0};
    float qmx[3] = {-INFINITY, -INFINITY, -INFINITY}, qsm[3] = {0,0,0};
    stats_kernel(p.data(), 3, 1.f, pmx[0], psm[0]);
    stats_kernel(qrow.data(), 3, 1.f, qmx[0], qsm[0]);
    Combined pcb = combine_stats(pmx, psm), qcb = combine_stats(qmx, qsm);
    float inv_zp = float(1.0 / pcb.sum_v), inv_zq = float(1.0 / qcb.sum_v);
    float rsum = residual_sum_kernel(p.data(), qrow.data(), 3, 1.f, pcb.max_v, inv_zp,
                                     1.f, qcb.max_v, inv_zq);
    RowKernel rr = build_residual(p.data(), qrow.data(), 3, 1.f, pcb.max_v, inv_zp,
                                  1.f, qcb.max_v, inv_zq);
    double wres[3] = {double(rsum), 0, 0};
    float lsres[3] = {rsum, 0, 0};
    float c0 = rr.tiles[0].inc[0];
    bool rfound = false;
    double ru = 0, rq = 0; float rtnew = 0, rtold = 0; uint32_t rpn = 0, rpb = 0, rpr = 0;
    uint64_t rk0 = uint64_t(std::llround((double(c0) / double(rsum)) * 0x1.0p53));
    for (int dk = -200000; dk <= 200000 && !rfound; ++dk) {
        int64_t kk = int64_t(rk0) + dk;
        if (kk < 0 || kk >= (int64_t(1) << 53)) continue;
        double u = double(kk) * 0x1.0p-53;
        int o = -1, ob = -1, og = -1; double qq = 0;
        float tn = 0, tb = 0;
        if (select_cand(wres, lsres, u, o, tn) != HM_ENGINE_OK) continue;
        select_base(wres, lsres, u, ob, tb);
        geom_owner_q(wres, lsres, u, og, qq);
        if (o != 0 || ob != 0 || fbits(tb) != fbits(c0) || !(double(tn) < double(c0) && qq < double(c0))) continue;
        uint32_t pn = pick_row(rr, tn), pb = pick_row(rr, tb), pr = pick_row_double(rr, qq);
        if (pn == 0 && pb == 1 && pr == 0) {
            rfound = true; ru = u; rq = qq; rtnew = tn; rtold = tb; rpn = pn; rpb = pb; rpr = pr;
        }
    }
    OK(rfound, "residual boundary witness found");
    std::printf("WITNESS residual n=3 rsum=%.9g inc0=%.9g u=%.17g q=%.17g new=0x%08x old=0x%08x newTok=%u oldTok=%u pointTok=%u\n",
                double(rsum), double(c0), ru, rq, fbits(rtnew), fbits(rtold), rpn, rpb, rpr);
}

struct StressSample {
    int old_ne_new = 0, old_ne_point = 0, new_ne_point = 0, owner_mismatch = 0;
    int old_e2e = 0, new_e2e = 0, total = 0;
    int stats_vs_kernel_neq = 0;
};
static void test_stress() {
    SM64 rng(0x5eedd106ULL);
    const uint32_t lens[3] = {1021, 769, 513};
    for (int cse = 0; cse < 8; ++cse) {
        std::vector<float> rows[3]; std::vector<float> all;
        float offsets[3] = {0.f, -2.f, -4.f};
        for (int r = 0; r < 3; ++r) {
            rows[r].resize(lens[r]);
            uint32_t mxpos = uint32_t(rng.next() % lens[r]);
            for (uint32_t i = 0; i < lens[r]; ++i)
                rows[r][i] = 0.f;
            (void)mxpos;
            float maxv = -100.f;
            for (uint32_t i = 0; i < lens[r]; ++i) {
                float x = float(rng.u53() * 6.0 - 6.0) + offsets[r];
                rows[r][i] = x;
                if (x > maxv) maxv = x;
            }
            // Shift so numeric max is offset [0,-2,-4] (avoids local max all equal).
            int imax = 0; for (uint32_t i = 1; i < lens[r]; ++i) if (rows[r][i] > rows[r][imax]) imax = int(i);
            (void)imax;
            for (uint32_t i = 0; i < lens[r]; ++i) {
                rows[r][i] += (offsets[r] - maxv);
                all.push_back(rows[r][i]);
            }
        }
        float temp = (cse % 3 == 0) ? 1.0f : ((cse % 3 == 1) ? 0.7f : 1.5f);
        float inv = 1.f / std::max(temp, 1e-5f);
        double invd = 1.0 / std::max(double(temp), 1e-5);
        float mx[3], sm[3];
        RowKernel rk[3];
        for (int r = 0; r < 3; ++r) {
            stats_kernel(rows[r].data(), lens[r], inv, mx[r], sm[r]);
            rk[r] = build_sample(rows[r].data(), lens[r], inv, mx[r]);
        }
        Combined cb = combine_stats(mx, sm);
        // Check stats reduction vs sample kernel tile_total for first row.
        float runsum = rk[0].tiles.empty() ? 0.f : rk[0].tiles.back().gate;
        if (fbits(runsum) != fbits(sm[0])) ++g_stats_kernel_neq;
        std::vector<double> rp = ref_probs(all.data(), uint32_t(all.size()), invd);
        StressSample s;
        uint32_t off[3] = {0, lens[0], lens[0] + lens[1]};
        for (int d = 0; d < 400; ++d) {
            double u;
            if (d == 0) u = 0.0;
            else if (d == 1) u = double((uint64_t(1) << 53) - 1) * 0x1.0p-53;
            else if (d == 2) u = 0.5;
            else u = rng.u53();
            int oc = -1, ob = -1, og = -1; float tc = 0, tb = 0; double qq = 0;
            if (select_cand(cb.w, cb.local_sum, u, oc, tc) != HM_ENGINE_OK) { OK(false, "stress select failed"); continue; }
            select_base(cb.w, cb.local_sum, u, ob, tb);
            geom_owner_q(cb.w, cb.local_sum, u, og, qq);
            if (oc != og) ++s.owner_mismatch;
            float fo = 0.f; floor_oracle(qq, fo);
            if (fbits(tc) != fbits(fo)) OK(false, "stress target != floor q");
            uint32_t tn = off[oc] + pick_row(rk[oc], tc);
            uint32_t tp = off[og] + pick_row_double(rk[og], qq);
            uint32_t to = off[ob] + pick_row(rk[ob], tb);
            if (tn != tp) ++s.new_ne_point;
            if (to != tp) ++s.old_ne_point;
            if (to != tn) ++s.old_ne_new;
            uint32_t tref = sample_ref_probs(rp, u);
            if (to != tref) ++s.old_e2e;
            if (tn != tref) ++s.new_e2e;
            ++s.total;
        }
        std::printf("STRESS sample case=%d temp=%.2f total=%d old!=new=%d old!=point=%d new!=point=%d owner_mismatch=%d old!=doubleRef=%d new!=doubleRef=%d\n",
                    cse, double(temp), s.total, s.old_ne_new, s.old_ne_point, s.new_ne_point, s.owner_mismatch,
                    s.old_e2e, s.new_e2e);
        OK(s.new_ne_point == 0, "sample new != pointwise oracle");
        OK(s.owner_mismatch == 0, "sample owner mismatch");
        g_sample_totals[0] += s.old_ne_new; g_sample_totals[1] += s.old_ne_point;
        g_sample_totals[2] += s.new_ne_point; g_sample_totals[3] += s.total;
        g_sample_totals[4] += s.old_e2e; g_sample_totals[5] += s.new_e2e;
        boundary_sweep(rk, sm, g_sweep_sample);
    }

    // Residual stress, 8 cases * 300 draws.
    const uint32_t rlens[3] = {521, 389, 257};
    for (int cse = 0; cse < 8; ++cse) {
        std::vector<float> pr[3], qr[3], pall, qall;
        for (int r = 0; r < 3; ++r) {
            pr[r].resize(rlens[r]); qr[r].resize(rlens[r]);
            for (uint32_t i = 0; i < rlens[r]; ++i) {
                pr[r][i] = float(rng.u53() * 4.0 - 4.0);
                qr[r][i] = float(rng.u53() * 4.0 - 4.0);
            }
            // add different offsets, force maxima distinct
            float pm = -100, qm = -100;
            for (float x : pr[r]) if (x > pm) pm = x;
            for (float x : qr[r]) if (x > qm) qm = x;
            for (uint32_t i = 0; i < rlens[r]; ++i) {
                pr[r][i] += float(r) == 0 ? -pm : (r == 1 ? -pm - 1.f : -pm - 2.f);
                qr[r][i] += float(r) == 0 ? -qm - 2.f : (r == 1 ? -qm - 1.f : -qm);
                pall.push_back(pr[r][i]); qall.push_back(qr[r][i]);
            }
        }
        float pmx[3], psm[3], qmx[3], qsm[3];
        for (int r = 0; r < 3; ++r) {
            stats_kernel(pr[r].data(), rlens[r], 1.f, pmx[r], psm[r]);
            stats_kernel(qr[r].data(), rlens[r], 1.f, qmx[r], qsm[r]);
        }
        Combined pcb = combine_stats(pmx, psm), qcb = combine_stats(qmx, qsm);
        float inv_zp = float(1.0 / pcb.sum_v), inv_zq = float(1.0 / qcb.sum_v);
        float rsums[3]; RowKernel rr[3];
        for (int r = 0; r < 3; ++r) {
            rsums[r] = residual_sum_kernel(pr[r].data(), qr[r].data(), rlens[r], 1.f,
                                           pcb.max_v, inv_zp, 1.f, qcb.max_v, inv_zq);
            rr[r] = build_residual(pr[r].data(), qr[r].data(), rlens[r], 1.f,
                                   pcb.max_v, inv_zp, 1.f, qcb.max_v, inv_zq);
        }
        double wr[3] = {double(rsums[0]), double(rsums[1]), double(rsums[2])};
        std::vector<double> pp = ref_probs(pall.data(), uint32_t(pall.size()));
        std::vector<double> qp = ref_probs(qall.data(), uint32_t(qall.size()));
        std::vector<double> res(pp.size());
        double z = 0.0;
        for (size_t i = 0; i < pp.size(); ++i) { res[i] = std::max(pp[i] - qp[i], 0.0); z += res[i]; }
        uint32_t roff[3] = {0, rlens[0], rlens[0] + rlens[1]};
        StressSample s;
        for (int d = 0; d < 300; ++d) {
            double u = d == 0 ? 0.0 : (d == 1 ? double((uint64_t(1) << 53) - 1) * 0x1.0p-53 :
                                       (d == 2 ? 0.5 : rng.u53()));
            int oc = -1, ob = -1, og = -1; float tc = 0, tb = 0; double qq = 0;
            if (select_cand(wr, rsums, u, oc, tc) != HM_ENGINE_OK) { OK(false, "resid select failed"); continue; }
            select_base(wr, rsums, u, ob, tb);
            geom_owner_q(wr, rsums, u, og, qq);
            if (oc != og) ++s.owner_mismatch;
            float fo = 0.f; floor_oracle(qq, fo);
            if (fbits(tc) != fbits(fo)) OK(false, "resid target != floor q");
            uint32_t tn = roff[oc] + pick_row(rr[oc], tc);
            uint32_t tp = roff[og] + pick_row_double(rr[og], qq);
            uint32_t to = roff[ob] + pick_row(rr[ob], tb);
            if (tn != tp) ++s.new_ne_point;
            if (to != tp) ++s.old_ne_point;
            if (to != tn) ++s.old_ne_new;
            // double ref threshold u*z on res (first acc > u*z; note strict vs sample_distribution u<acc)
            double target = u * z, acc = 0.0; uint32_t tref = 0;
            bool got = false;
            for (uint32_t i = 0; i < res.size(); ++i) {
                if (!got && res[i] > 0.0) tref = i;
                acc += res[i];
                if (!got && target < acc) { tref = i; got = true; }
            }
            if (to != tref) ++s.old_e2e;
            if (tn != tref) ++s.new_e2e;
            ++s.total;
        }
        std::printf("STRESS residual case=%d total=%d old!=new=%d old!=point=%d new!=point=%d owner_mismatch=%d old!=doubleRef=%d new!=doubleRef=%d\n",
                    cse, s.total, s.old_ne_new, s.old_ne_point, s.new_ne_point, s.owner_mismatch,
                    s.old_e2e, s.new_e2e);
        OK(s.new_ne_point == 0, "residual new != pointwise oracle");
        OK(s.owner_mismatch == 0, "residual owner mismatch");
        g_res_totals[0] += s.old_ne_new; g_res_totals[1] += s.old_ne_point;
        g_res_totals[2] += s.new_ne_point; g_res_totals[3] += s.total;
        g_res_totals[4] += s.old_e2e; g_res_totals[5] += s.new_e2e;
        boundary_sweep(rr, rsums, g_sweep_res);
    }
    std::printf("SWEEP sample boundaries=%d old!=point=%d new!=point=%d stats_vs_sample_tile_total=%d | residual boundaries=%d old!=point=%d new!=point=%d\n",
                g_sweep_sample[0], g_sweep_sample[2], g_sweep_sample[1], g_stats_kernel_neq,
                g_sweep_res[0], g_sweep_res[2], g_sweep_res[1]);
    std::printf("TOTALS sample: old!=new %d/%d old!=point %d new!=point %d old!=doubleRef %d new!=doubleRef %d | residual: old!=new %d/%d old!=point %d new!=point %d old!=doubleRef %d new!=doubleRef %d\n",
                g_sample_totals[0], g_sample_totals[3], g_sample_totals[1], g_sample_totals[2],
                g_sample_totals[4], g_sample_totals[5],
                g_res_totals[0], g_res_totals[3], g_res_totals[1], g_res_totals[2],
                g_res_totals[4], g_res_totals[5]);
}

static void test_e2e_divergence() {
    // Sample/bonus single-rank row: local kernel float CDF threshold vs CPU double
    // build_distribution. Both are monotone in u; binary-search first-token switch k.
    std::vector<float> row = {0.f, -0.69314718f};
    float mx[3] = {-INFINITY,-INFINITY,-INFINITY}, sm[3] = {0,0,0};
    stats_kernel(row.data(), 2, 1.f, mx[0], sm[0]);
    Combined cb = combine_stats(mx, sm);
    RowKernel rk = build_sample(row.data(), 2, 1.f, cb.max_v);
    double sw[3] = {cb.w[0], cb.w[1], cb.w[2]}; float sls[3] = {cb.local_sum[0], cb.local_sum[1], cb.local_sum[2]};
    std::vector<double> rp = ref_probs(row.data(), 2);
    auto shard_pick = [&](uint64_t k, uint32_t *tok, bool *pointok) {
        double u = double(k) * 0x1.0p-53;
        int o; float t; if (select_cand(sw, sls, u, o, t) != HM_ENGINE_OK) return;
        uint32_t p = pick_row(rk, t);
        if (tok) *tok = p;
        if (pointok) {
            if (o != 0) { *pointok = false; return; }
            int og; double q; geom_owner_q(sw, sls, u, og, q);
            *pointok = (pick_row_double(rk, q) == p);
        }
    };
    auto ref_pick = [&](uint64_t k) { return sample_ref_probs(rp, double(k) * 0x1.0p-53); };
    uint64_t lo = 0, hi = (uint64_t(1) << 53) - 1; // max k with first token
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo + 1) / 2;
        uint32_t t = 99; shard_pick(mid, &t, nullptr);
        if (t == 0) lo = mid; else hi = mid - 1;
    }
    uint64_t ks = lo;
    uint64_t rlo = 0, rhi = (uint64_t(1) << 53) - 1;
    while (rlo < rhi) {
        uint64_t mid = rlo + (rhi - rlo + 1) / 2;
        if (ref_pick(mid) == 0) rlo = mid; else rhi = mid - 1;
    }
    uint64_t kr = rlo;
    if (ks != kr) {
        uint64_t kw = (ks > kr) ? kr + 1 : ks + 1;
        uint32_t tn = 99; bool pointok = false; shard_pick(kw, &tn, &pointok);
        uint32_t tr = ref_pick(kw);
        float tnf = 0; int oo; double u = double(kw) * 0x1.0p-53;
        float t; select_cand(sw, sls, u, oo, t);
        tnf = t;
        std::printf("E2E_DIVERGE sample u=%.17g k=%llu shardTok=%u doubleRefTok=%u shardKswitch=%llu refKswitch=%llu shardTarget=%.9g pointEq=%.6g\n",
                    u, (unsigned long long)kw, tn, tr,
                    (unsigned long long)ks, (unsigned long long)kr, double(tnf), double(pointok));
        OK(tn != tr && pointok, "sample e2e divergence witness");
    } else std::printf("E2E_DIVERGE sample none ks=kr=%llu\n", (unsigned long long)ks);

    // Residual single-rank witness row.
    std::vector<float> p = {0.f, -1.f, -3.f}, qrow = {-1.f, -2.f, -0.5f};
    float pmx[3] = {-INFINITY,-INFINITY,-INFINITY}, psm[3] = {0,0,0};
    float qmx[3] = {-INFINITY,-INFINITY,-INFINITY}, qsm[3] = {0,0,0};
    stats_kernel(p.data(), 3, 1.f, pmx[0], psm[0]);
    stats_kernel(qrow.data(), 3, 1.f, qmx[0], qsm[0]);
    Combined pcb = combine_stats(pmx, psm), qcb = combine_stats(qmx, qsm);
    float izp = float(1.0 / pcb.sum_v), izq = float(1.0 / qcb.sum_v);
    float rsum = residual_sum_kernel(p.data(), qrow.data(), 3, 1.f, pcb.max_v, izp, 1.f, qcb.max_v, izq);
    RowKernel rr = build_residual(p.data(), qrow.data(), 3, 1.f, pcb.max_v, izp, 1.f, qcb.max_v, izq);
    double rw[3] = {double(rsum), 0, 0}; float rls[3] = {rsum, 0, 0};
    std::vector<double> pp = ref_probs(p.data(), 3), qp = ref_probs(qrow.data(), 3);
    std::vector<double> res(3); double z = 0.0;
    for (int i = 0; i < 3; ++i) { res[size_t(i)] = std::max(pp[size_t(i)] - qp[size_t(i)], 0.0); z += res[size_t(i)]; }
    auto ref_res_pick = [&](uint64_t k) {
        double u = double(k) * 0x1.0p-53, target = u * z, acc = 0.0; uint32_t last = 0; bool got = false;
        for (int i = 0; i < 3; ++i) {
            if (!got && res[size_t(i)] > 0.0) last = uint32_t(i);
            acc += res[size_t(i)];
            if (!got && target < acc) { last = uint32_t(i); got = true; }
        }
        return last;
    };
    auto res_shard = [&](uint64_t k, uint32_t *tok, bool *pointok) {
        double u = double(k) * 0x1.0p-53; int o; float t;
        if (select_cand(rw, rls, u, o, t) != HM_ENGINE_OK) return;
        uint32_t ppk = pick_row(rr, t);
        if (tok) *tok = ppk;
        if (pointok) {
            int og; double q; geom_owner_q(rw, rls, u, og, q);
            *pointok = (og == 0 && pick_row_double(rr, q) == ppk);
        }
    };
    lo = 0; hi = (uint64_t(1) << 53) - 1;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo + 1) / 2; uint32_t t = 99; res_shard(mid, &t, nullptr);
        if (t == 0) lo = mid; else hi = mid - 1;
    }
    ks = lo;
    rlo = 0; rhi = (uint64_t(1) << 53) - 1;
    while (rlo < rhi) {
        uint64_t mid = rlo + (rhi - rlo + 1) / 2;
        if (ref_res_pick(mid) == 0) rlo = mid; else rhi = mid - 1;
    }
    kr = rlo;
    if (ks != kr) {
        uint64_t kw = (ks > kr) ? kr + 1 : ks + 1;
        uint32_t tn = 99; bool pointok = false; res_shard(kw, &tn, &pointok);
        uint32_t tr = ref_res_pick(kw);
        std::printf("E2E_DIVERGE residual u=%.17g k=%llu shardTok=%u doubleRefTok=%u shardKswitch=%llu refKswitch=%llu pointEq=%.6g\n",
                    double(kw) * 0x1.0p-53, (unsigned long long)kw, tn, tr,
                    (unsigned long long)ks, (unsigned long long)kr, double(pointok));
        OK(tn != tr && pointok, "residual e2e divergence witness");
    } else std::printf("E2E_DIVERGE residual none ks=kr=%llu\n", (unsigned long long)ks);
}

static void test_perf() {
    constexpr int N = 1024, LOOP = 4000000;
    std::vector<double> us(N); std::vector<float> lss(N);
    SM64 rng(0xbe9c4ULL);
    for (int i = 0; i < N; ++i) { us[i] = rng.u53() * 0.9; lss[i] = float(0.25 + rng.u53() * 3.0); }
    auto run = [&](bool cand, int rep) -> double {
        (void)rep;
        volatile int osink = 0; volatile float tsink = 0;
        auto t0 = std::chrono::steady_clock::now();
        int acc_i = 0; uint32_t acc_b = 0;
        for (int i = 0; i < LOOP; ++i) {
            int idx = i & (N - 1);
            double u = us[idx]; float ls0 = lss[idx];
            double w[3] = {double(ls0), 0.5 * double(ls0), 0.25 * double(ls0)};
            float ls[3] = {ls0, 0.5f * ls0, 0.25f * ls0};
            int o; float t;
            if (cand) select_cand(w, ls, u, o, t);
            else select_base(w, ls, u, o, t);
            acc_i += o; acc_b ^= fbits(t);
        }
        auto t1 = std::chrono::steady_clock::now();
        osink = acc_i; tsink = ffrom(acc_b);
        (void)osink; (void)tsink;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / double(LOOP);
    };
    std::vector<double> mb, mc;
    for (int r = 0; r < 5; ++r) { mc.push_back(run(true, r)); mb.push_back(run(false, r)); }
    std::sort(mb.begin(), mb.end()); std::sort(mc.begin(), mc.end());
    std::printf("PERF select base median=%.3f ns/call (runs", mb[2]);
    for (double x : mb) std::printf(" %.3f", x);
    std::printf(") cand median=%.3f ns/call (runs", mc[2]);
    for (double x : mc) std::printf(" %.3f", x);
    std::printf(") delta=%+.3f ns (%+.1f%%)\n", mc[2] - mb[2], 100.0 * (mc[2] - mb[2]) / mb[2]);
}

int main() {
    test_floor_direct();
    test_select_edges();
    test_boundary_witnesses();
    test_stress();
    test_e2e_divergence();
    test_perf();
    std::printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
