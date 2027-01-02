// d116 native differential: candidate exact host fns + exact GPU kernel order models
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
#include <chrono>

enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = 1 };
static constexpr int kVocab = 129280;
struct ShardedSoftmaxGlobal {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3] = {0.0, 0.0, 0.0};
    float local_max[3] = {0.f, 0.f, 0.f};
    float local_sum[3] = {0.f, 0.f, 0.f};
    float draft_logit = -INFINITY;
    bool has_draft = false;
};

#include "candidate_fns.inc"
#define select_sharded_owner select_sharded_owner_old
#include "base_fn.inc"
#undef select_sharded_owner

static inline uint32_t fbits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static inline float funbits(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};

static inline float block_reduce_lanes(const float lanes[256]) {
    float warp_sh[8];
    for (int w = 0; w < 8; ++w) {
        float a[32], t[32];
        for (int l = 0; l < 32; ++l) a[l] = lanes[w * 32 + l];
        for (int o = 16; o; o >>= 1) {
            for (int l = 0; l < 32; ++l) t[l] = a[l] + (l + o < 32 ? a[l + o] : a[l]);
            std::memcpy(a, t, sizeof a);
        }
        warp_sh[w] = a[0];
    }
    float a[32], t[32];
    for (int l = 0; l < 32; ++l) a[l] = l < 8 ? warp_sh[l] : 0.f;
    for (int o = 16; o; o >>= 1) {
        for (int l = 0; l < 32; ++l) t[l] = a[l] + (l + o < 32 ? a[l + o] : a[l]);
        std::memcpy(a, t, sizeof a);
    }
    return a[0];
}

// k_logits_softmax_stats / verify_stats order
static void stats_gpu(const float *x, uint32_t n, float inv_t, float &m, float &sum) {
    m = -INFINITY;
    for (uint32_t c = 0; c < n; ++c) {
        float v = x[c] * inv_t;
        if (v > m) m = v;
    }
    sum = 0.f;
    if (!std::isfinite(m)) return;
    float lanes[256] = {};
    for (uint32_t c = 0; c < n; ++c) lanes[c & 255u] += expf(x[c] * inv_t - m);
    sum = block_reduce_lanes(lanes);
}

// k_logits_residual_sum order
static float residual_sum_gpu(const float *p, const float *q, uint32_t n,
                              float inv_tp, float maxp, float inv_zp,
                              float inv_tq, float maxq, float inv_zq) {
    float lanes[256] = {};
    for (uint32_t c = 0; c < n; ++c) {
        float pc = expf(p[c] * inv_tp - maxp) * inv_zp;
        float qc = expf(q[c] * inv_tq - maxq) * inv_zq;
        lanes[c & 255u] += fmaxf(pc - qc, 0.f);
    }
    return block_reduce_lanes(lanes);
}

struct GpuSampleDbg {
    float tile_end_at_hit = 0.f;
    float inc_at_hit = 0.f;
    uint32_t tile_idx = 0;
    bool guard_skipped_inc = false;
    float min_guard_diff = 0.f;
};

// Exact k_logits_sample_shard (Hillis-Steele 32-lane scan, warp_sums, tile_total guard)
static uint32_t sample_shard_gpu(const float *x, uint32_t n, uint32_t col_off, float inv_t,
                                 float mx, float target, float *out_logit = nullptr,
                                 GpuSampleDbg *dbg = nullptr) {
    float running = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n; base += 256u) {
        float w[8][32], scan[8][32];
        float warp_sums[8];
        uint32_t sh_last[8];
        for (int wr = 0; wr < 8; ++wr) {
            uint32_t lm = 0;
            for (int l = 0; l < 32; ++l) {
                uint32_t c = base + uint32_t(wr * 32 + l);
                float ww = 0.f;
                if (c < n) ww = expf(x[c] * inv_t - mx);
                w[wr][l] = ww;
                scan[wr][l] = ww;
                if (c < n && ww > 0.f) lm |= (1u << l);
            }
            for (int o = 1; o < 32; o <<= 1) {
                float t[32];
                for (int l = 0; l < 32; ++l)
                    t[l] = (l >= o) ? scan[wr][l] + scan[wr][l - o] : scan[wr][l];
                std::memcpy(scan[wr], t, sizeof t);
            }
            warp_sums[wr] = scan[wr][31];
            sh_last[wr] = lm ? (base + uint32_t(wr * 32 + 31 - __builtin_clz(lm))) : UINT32_MAX;
        }
        float tile_total = 0.f;
        for (int k = 0; k < 8; ++k) {
            tile_total += warp_sums[k];
            if (sh_last[k] != UINT32_MAX) last_pos = sh_last[k];
        }
        float inc[256];
        for (int wr = 0; wr < 8; ++wr) {
            float warp_off = running;
            for (int k = 0; k < wr; ++k) warp_off += warp_sums[k];
            for (int l = 0; l < 32; ++l) inc[wr * 32 + l] = warp_off + scan[wr][l];
        }
        float tile_end = running + tile_total;
        bool guard = tile_end > target;
        // ideal-ignore-guard consistency probe
        int any_inc = -1;
        for (int i = 0; i < 256; ++i) {
            uint32_t c = base + uint32_t(i);
            if (c < n && w[i >> 5][i & 31] > 0.f && inc[i] > target) { any_inc = i; break; }
        }
        if (!guard && any_inc >= 0 && dbg) {
            dbg->guard_skipped_inc = true;
            dbg->min_guard_diff = std::fabs(tile_end - target);
        }
        if (guard) {
            int best = -1;
            for (int wr = 0; wr < 8 && best < 0; ++wr)
                for (int l = 0; l < 32; ++l) {
                    int i = wr * 32 + l;
                    uint32_t c = base + uint32_t(i);
                    if (c < n && w[wr][l] > 0.f && inc[i] > target) { best = i; break; }
                }
            if (best >= 0) {
                uint32_t idx = base + uint32_t(best);
                if (dbg) { dbg->tile_end_at_hit = tile_end; dbg->inc_at_hit = inc[best];
                           dbg->tile_idx = base / 256u; }
                if (out_logit) *out_logit = x[idx];
                return col_off + idx;
            }
        }
        running += tile_total;
    }
    uint32_t idx = last_pos < n ? last_pos : 0u;
    if (out_logit) *out_logit = x[idx];
    return col_off + idx;
}

// Candidate test_runtime.cpp 6604 serial-tile simulator
static uint32_t sample_shard_serial(const float *shard, uint32_t n, uint32_t col_off, float inv_t,
                                    float local_max, float target) {
    float running = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n; base += 256u) {
        float tile_w[256]{}, tile_inc[256]{};
        float acc = 0.f;
        for (uint32_t t = 0; t < 256u && base + t < n; ++t) {
            float w = expf(shard[base + t] * inv_t - local_max);
            tile_w[t] = w; acc += w; tile_inc[t] = running + acc;
            if (w > 0.f) last_pos = base + t;
        }
        if (running + acc > target) {
            for (uint32_t t = 0; t < 256u && base + t < n; ++t)
                if (tile_w[t] > 0.f && tile_inc[t] > target) return col_off + base + t;
        }
        running += acc;
    }
    return col_off + (last_pos < n ? last_pos : 0u);
}

// Ideal float sequential CDF, no tiles, no guard
static uint32_t sample_shard_ideal(const float *x, uint32_t n, uint32_t col_off, float inv_t,
                                   float mx, float target) {
    float acc = 0.f; uint32_t last = UINT32_MAX;
    for (uint32_t c = 0; c < n; ++c) {
        float w = expf(x[c] * inv_t - mx);
        if (w > 0.f) last = c;
        acc += w;
        if (w > 0.f && acc > target) return col_off + c;
    }
    return col_off + (last < n ? last : 0u);
}

// tile-order CDF total of k_logits_sample_shard (same scan math, no hit check)
static float scan_total_gpu(const float *x, uint32_t n, float inv_t, float mx) {
    float running = 0.f;
    for (uint32_t base = 0; base < n; base += 256u) {
        float warp_sums[8];
        for (int wr = 0; wr < 8; ++wr) {
            float scan[32];
            for (int l = 0; l < 32; ++l) {
                uint32_t c = base + uint32_t(wr * 32 + l);
                scan[l] = (c < n) ? expf(x[c] * inv_t - mx) : 0.f;
            }
            for (int o = 1; o < 32; o <<= 1) {
                float t[32];
                for (int l = 0; l < 32; ++l)
                    t[l] = (l >= o) ? scan[l] + scan[l - o] : scan[l];
                std::memcpy(scan, t, sizeof t);
            }
            warp_sums[wr] = scan[31];
        }
        float tile_total = 0.f;
        for (int k = 0; k < 8; ++k) tile_total += warp_sums[k];
        running += tile_total;
    }
    return running;
}

static uint32_t sample_residual_gpu(const float *p, const float *q, uint32_t n, uint32_t col_off,
                                    float inv_tp, float maxp, float inv_zp,
                                    float inv_tq, float maxq, float inv_zq, float target) {
    float running = 0.f; uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n; base += 256u) {
        float w[8][32], scan[8][32], warp_sums[8]; uint32_t sh_last[8];
        for (int wr = 0; wr < 8; ++wr) {
            uint32_t lm = 0;
            for (int l = 0; l < 32; ++l) {
                uint32_t c = base + uint32_t(wr * 32 + l);
                float ww = 0.f;
                if (c < n) {
                    float pc = expf(p[c] * inv_tp - maxp) * inv_zp;
                    float qc = expf(q[c] * inv_tq - maxq) * inv_zq;
                    ww = fmaxf(pc - qc, 0.f);
                }
                w[wr][l] = ww; scan[wr][l] = ww;
                if (c < n && ww > 0.f) lm |= (1u << l);
            }
            for (int o = 1; o < 32; o <<= 1) {
                float t[32];
                for (int l = 0; l < 32; ++l)
                    t[l] = (l >= o) ? scan[wr][l] + scan[wr][l - o] : scan[wr][l];
                std::memcpy(scan[wr], t, sizeof t);
            }
            warp_sums[wr] = scan[wr][31];
            sh_last[wr] = lm ? (base + uint32_t(wr * 32 + 31 - __builtin_clz(lm))) : UINT32_MAX;
        }
        float tile_total = 0.f;
        for (int k = 0; k < 8; ++k) {
            tile_total += warp_sums[k];
            if (sh_last[k] != UINT32_MAX) last_pos = sh_last[k];
        }
        float inc[256];
        for (int wr = 0; wr < 8; ++wr) {
            float warp_off = running;
            for (int k = 0; k < wr; ++k) warp_off += warp_sums[k];
            for (int l = 0; l < 32; ++l) inc[wr * 32 + l] = warp_off + scan[wr][l];
        }
        if (running + tile_total > target) {
            int best = -1;
            for (int wr = 0; wr < 8 && best < 0; ++wr)
                for (int l = 0; l < 32; ++l) {
                    int i = wr * 32 + l; uint32_t c = base + uint32_t(i);
                    if (c < n && w[wr][l] > 0.f && inc[i] > target) { best = i; break; }
                }
            if (best >= 0) return col_off + base + uint32_t(best);
        }
        running += tile_total;
    }
    return col_off + (last_pos < n ? last_pos : 0u);
}

static void split32(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

static void build_double(const float *logits, int n, float temp, std::vector<double> &pr) {
    pr.assign(n, 0.0);
    double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) { double v = double(logits[i]) * inv_t; if (v > maxv) maxv = v; }
    std::vector<double> e(n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { e[i] = std::exp(double(logits[i]) * inv_t - maxv); sum += e[i]; }
    if (!(sum > 0.0)) { pr[0] = 1.0; return; }
    double inv = 1.0 / sum;
    for (int i = 0; i < n; ++i) pr[i] = e[i] * inv;
}
static uint32_t sample_double(const std::vector<double> &pr, double u) {
    double total = 0.0; for (double p : pr) total += p;
    double t = u * total, acc = 0.0; uint32_t last = 0;
    for (size_t i = 0; i < pr.size(); ++i) {
        if (pr[i] > 0.0) last = uint32_t(i);
        acc += pr[i];
        if (t < acc) return uint32_t(i);
    }
    return last;
}
static uint32_t sample_res_double(const std::vector<double> &pp, const std::vector<double> &qp,
                                  double u) {
    size_t n = pp.size(); std::vector<double> rv(n);
    double z = 0.0; uint32_t last = 0;
    for (size_t i = 0; i < n; ++i) {
        double r = pp[i] > qp[i] ? pp[i] - qp[i] : 0.0;
        rv[i] = r; z += r; if (r > 0.0) last = uint32_t(i);
    }
    double t = u * z, acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += rv[i];
        if (t < acc) return uint32_t(i);
    }
    return last;
}

int main() {
    int fails = 0;
    auto check = [&](bool ok, const char *what) {
        if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
    };

    // ---------- 1. Floor primitive invariant + RNE control ----------
    {
        const float flt_max = std::numeric_limits<float>::max();
        uint64_t floor_bad = 0, rne_bad = 0, probes = 0;
        for (uint32_t eb = 0; eb < 255u; ++eb) {
            for (uint32_t low : {0u, 1u}) {
                uint32_t bits = (eb << 23) | low;
                float lo = funbits(bits), hi = std::nextafterf(lo, INFINITY);
                double mid = (double(lo) + double(hi)) * 0.5;
                double qs[4] = {double(lo), std::nextafter(double(lo), INFINITY), mid,
                                std::nextafter(double(hi), 0.0)};
                for (double q : qs) {
                    ++probes;
                    float out = 0.f; bool ok = sample_target_f32_floor(q, out);
                    if (!ok) { ++floor_bad; continue; }
                    bool inv = (double(out) <= q) &&
                               (out == flt_max || double(std::nextafterf(out, INFINITY)) > q);
                    if (inv) {
                        for (float c : {std::nextafterf(out, 0.f), out,
                                        std::nextafterf(out, INFINITY)}) {
                            if ((c > out) != (double(c) > q)) inv = false;
                        }
                    }
                    if (!inv) ++floor_bad;
                    // control: old static_cast<float>
                    float r = static_cast<float>(q);
                    bool rinv = (double(r) <= q);
                    if (!rinv) ++rne_bad;
                }
            }
        }
        // explicit boundary just below each positive float for subnormal/1
        for (uint32_t u = 1; u < (1u << 24); ++u) {
            float F = funbits(u);
            double q = std::nextafter(double(F), 0.0);
            float out; check(sample_target_f32_floor(q, out) && fbits(out) == u - 1u,
                             "floor just-below-normal");
            float r = static_cast<float>(q);
            check(fbits(r) == u, "rne-control-just-below");
        }
        std::printf("[floor] probes=%llu floor_bad=%llu rne_floor_violations=%llu\n",
                    (unsigned long long)probes, (unsigned long long)floor_bad,
                    (unsigned long long)rne_bad);
        check(floor_bad == 0, "floor invariant");
        check(rne_bad > 300, "rne control should violate");
        // reject & untouched
        float keep = 456.25f;
        for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(), -1.0, -0x1p-149,
                           std::nextafter(double(flt_max), INFINITY),
                           std::numeric_limits<double>::max()}) {
            float out = keep;
            check(!sample_target_f32_floor(bad, out) && fbits(out) == fbits(keep), "floor reject");
        }
        float z = -1.f; check(sample_target_f32_floor(-0.0, z) && fbits(z) == 0u, "floor -0 canonical");
    }

    // ---------- 2. Owner/floor boundary + validation table + untouched outputs ----------
    {
        double w[3] = {1.0, 2.0, 1.0}; float ls[3] = {1.f, 2.f, 1.f};
        int ow; float lt;
        struct Case { double u; int ow; uint32_t bits; };
        Case cs[] = {{0.0,0,0u},{0.25,1,0u},{0.5,1,0x3f800000u},{0.75,2,0u},
                     {1.0,2,0x3f800000u}};
        for (auto &c : cs) {
            check(select_sharded_owner(w, ls, c.u, ow, lt) == HM_ENGINE_OK && ow == c.ow &&
                  fbits(lt) == c.bits, "owner table");
        }
        // Invalid fuzz: compare expected validity over 300k random bit payloads
        Rng r(0xabcdef123ULL);
        uint64_t valid_n = 0, reject_n = 0, ref_bad = 0;
        for (int i = 0; i < 300000; ++i) {
            double ww[3]; float lls[3]; double uu;
            auto rd = [&]() {
                uint64_t b = r.next();
                double x = double(int64_t(b >> 11)) * 0x1.0p-53 * 4.0 - 2.0;
                return x;
            };
            for (int j = 0; j < 3; ++j) {
                ww[j] = rd();
                lls[j] = float(rd());
                uint32_t sel = uint32_t(r.next() % 23u);
                if (sel == 0) ww[j] = std::numeric_limits<double>::quiet_NaN();
                if (sel == 1) ww[j] = INFINITY;
                if (sel == 2) ww[j] = -INFINITY;
                if (sel == 3) ww[j] = -0.0;
                if (sel == 4) ww[j] = 0.0;
                if (sel == 5) ww[j] = 1e300;
                if (sel == 6) lls[j] = std::numeric_limits<float>::quiet_NaN();
                if (sel == 7) lls[j] = INFINITY;
                if (sel == 8) lls[j] = -INFINITY;
                if (sel == 9) lls[j] = -0.0f;
                if (sel == 10) lls[j] = 0.0f;
                if (sel == 11) ww[j] = std::abs(ww[j]);
                if (sel == 12) lls[j] = std::abs(lls[j]);
            }
            uu = rd() * 0.5 + 0.5;
            uint32_t usel = uint32_t(r.next() % 9u);
            if (usel == 0) uu = std::numeric_limits<double>::quiet_NaN();
            if (usel == 1) uu = INFINITY;
            if (usel == 2) uu = -INFINITY;
            if (usel == 3) uu = -0.0;
            if (usel == 4) uu = 1.0;
            if (usel == 5) uu = std::nextafter(1.0, 2.0);
            if (usel == 6) uu = -1e-300;
            bool expect_ok = std::isfinite(uu) && uu >= 0.0 && uu <= 1.0;
            for (int j = 0; j < 3; ++j) {
                if (!std::isfinite(ww[j]) || ww[j] < 0.0) expect_ok = false;
                if (!std::isfinite(lls[j]) || lls[j] < 0.f) expect_ok = false;
                if (ww[j] > 0.0 && !(lls[j] > 0.f)) expect_ok = false;
            }
            double total = ww[0] + ww[1] + ww[2];
            if (!(total > 0.0) || !std::isfinite(total)) expect_ok = false;
            if (expect_ok) {
                // at least one positive pair implied by total>0 and w>0=>ls>0
                bool any = false;
                for (int j = 0; j < 3; ++j) any |= (ww[j] > 0.0 && lls[j] > 0.f);
                if (!any) expect_ok = false;
            }
            int o = 123; float t = 456.25f;
            hm_engine_status_t st = select_sharded_owner(ww, lls, uu, o, t);
            bool ok = (st == HM_ENGINE_OK);
            bool untouched = ok || (o == 123 && fbits(t) == fbits(456.25f));
            if (ok != expect_ok || !untouched) ++ref_bad;
            if (ok) {
                ++valid_n;
                if (!(o >= 0 && o < 3) || !(ww[o] > 0.0) || !(lls[o] > 0.f) ||
                    !std::isfinite(t) || t < 0.f)
                    ++ref_bad;
            } else ++reject_n;
        }
        std::printf("[select-validate] valid=%llu reject=%llu mismatch=%llu\n",
                    (unsigned long long)valid_n, (unsigned long long)reject_n,
                    (unsigned long long)ref_bad);
        check(ref_bad == 0, "validation fuzz");
        // targeted rejects
        const double good_w[3] = {1, 0, 0}; const float good_ls[3] = {1, 0, 0};
        check(select_sharded_owner(good_w, good_ls, -1e-300, ow, lt) == HM_ENGINE_E_INVALID,
              "reject neg u");
        check(select_sharded_owner(good_w, good_ls, std::nextafter(1.0, 2.0), ow, lt) ==
              HM_ENGINE_E_INVALID, "reject u>1");
    }

    // ---------- 3. Threshold witness: floor vs RNE vs double ----------
    {
        double w[3] = {2.0, 0.0, 0.0}; float ls[3] = {2.f, 0.f, 0.f};
        double u = 0.5 - 0x1p-53;
        int ow; float lt;
        check(select_sharded_owner(w, ls, u, ow, lt) == HM_ENGINE_OK, "owner floor");
        check(ow == 0 && fbits(lt) == 0x3f7fffffu, "near-boundary target floor");
        float shard[2] = {0.f, 0.f};
        uint32_t tok_floor = sample_shard_gpu(shard, 2, 0, 1.f, 0.f, lt);
        float rne = float((u * 2.0) * double(ls[0]) / 2.0 * 2.0);
        // old path exact:
        int oo; float oldt; select_sharded_owner_old(w, ls, u, oo, oldt);
        uint32_t tok_old = sample_shard_gpu(shard, 2, 0, 1.f, 0.f, oldt);
        uint32_t tok_dbl = u < 0.5 ? 0u : 1u;
        std::printf("[threshold2] u=%.17g old_target=%08x new_target=%08x k_old=%u k_new=%u k_dbl=%u\n",
                    u, fbits(oldt), fbits(lt), tok_old, tok_floor, tok_dbl);
        check(tok_floor == 0u && tok_old == 1u, "RNE skips bucket at 0.5-2^-53");
        (void)rne;
    }

    // ---------- 4. Real GPU scan vs candidate serial simulator ----------
    {
        // logits [0,-17,-17,0], single shard; local_sum = block_sum = 2.0f; target floor = 1.0f
        float lg[4] = {0.f, -17.f, -17.f, 0.f};
        float m, s; stats_gpu(lg, 4, 1.f, m, s);
        check(m == 0.f && s == 2.f, "witness stats 2.0f");
        // find u intervals as computed earlier
        float target = 1.0f;
        float lg_out;
        uint32_t k_gpu = sample_shard_gpu(lg, 4, 0, 1.f, m, target, &lg_out);
        uint32_t k_ser = sample_shard_serial(lg, 4, 0, 1.f, m, target);
        uint32_t k_idl = sample_shard_ideal(lg, 4, 0, 1.f, m, target);
        std::vector<double> pd; build_double(lg, 4, 1.f, pd);
        uint32_t k_dbl_a = sample_double(pd, 0.5 + 1e-8);   // (0.5, 0.5+w/2): token 2
        uint32_t k_dbl_b = sample_double(pd, 0.5 + 2.5e-8); // (0.5+w/2, 0.5+3e-8): token 3
        std::printf("[scan-witness] n=4 ls=%.9g tgt=%08x gpu=%u serial=%u ideal=%u dbl(0.5+1e-8)=%u "
                    "dbl(0.5+2.5e-8)=%u w=%.9g\n", s, fbits(target), k_gpu, k_ser, k_idl,
                    k_dbl_a, k_dbl_b, double(expf(-17.f)));
        check(k_gpu == 2u && k_ser == 3u && k_dbl_a == 2u && k_dbl_b == 3u, "scan witness");
        // u1 and u2 through full host path
        double ww[3] = {2.0, 0.0, 0.0}; float lls[3] = {2.f, 0.f, 0.f};
        for (double u : {0.5 + 1e-8, 0.5 + 2.5e-8}) {
            int o; float t;
            check(select_sharded_owner(ww, lls, u, o, t) == HM_ENGINE_OK, "owner scan u");
            uint32_t g = sample_shard_gpu(lg, 4, 0, 1.f, m, t);
            uint32_t d = sample_double(pd, u);
            std::printf("[scan-witness-u] u=%.17g tgt=%08x gpu=%u dbl=%u sim_serial=%u\n",
                        u, fbits(t), g, d, sample_shard_serial(lg, 4, 0, 1.f, m, t));
        }
        // Exhaustive small-shard scan vs serial vs ideal differences on random logits
        Rng r(0x9e3779b9ULL);
        uint64_t cases = 0, gpu_serial_diff = 0, gpu_ideal_diff = 0, guard_skip = 0;
        for (int trial = 0; trial < 2000; ++trial) {
            uint32_t n = 3 + uint32_t(r.next() % 20u);
            float x[32];
            for (uint32_t i = 0; i < n; ++i)
                x[i] = float((r.uniform01() - 0.5) * 12.0);
            float mm, ss; stats_gpu(x, n, 1.f, mm, ss);
            // 50 u draws + exact local CDF limited boundaries
            for (int k = 0; k < 50; ++k) {
                double u = r.uniform01();
                int o; float t;
                double w[3] = {double(ss), 0, 0}; float ls[3] = {ss, 0, 0};
                if (select_sharded_owner(w, ls, u, o, t) != HM_ENGINE_OK) continue;
                GpuSampleDbg dbg;
                uint32_t g = sample_shard_gpu(x, n, 0, 1.f, mm, t, nullptr, &dbg);
                uint32_t se = sample_shard_serial(x, n, 0, 1.f, mm, t);
                uint32_t id = sample_shard_ideal(x, n, 0, 1.f, mm, t);
                ++cases;
                if (g != se) ++gpu_serial_diff;
                if (g != id) ++gpu_ideal_diff;
                if (dbg.guard_skipped_inc) ++guard_skip;
            }
        }
        std::printf("[scan-random-small] cases=%llu gpu!=serial=%llu gpu!=ideal=%llu guard_skip=%llu\n",
                    (unsigned long long)cases, (unsigned long long)gpu_serial_diff,
                    (unsigned long long)gpu_ideal_diff, (unsigned long long)guard_skip);
    }

    // ---------- 5. Candidate witness_u grid check & sparse fixture ----------
    {
        const double wu[3] = {0x1.ffffff89ce2e6p-1, 0x1.ffffffeed4dc2p-1,
                              0x1.ffffffde3eb5ep-1};
        for (double u : wu) {
            double g = std::ldexp(u, 53);
            std::printf("[witness-u] %.17g *2^53=%.17g integral=%d\n", u, g,
                        g == std::floor(g));
        }
        // full 3-rank sparse fixture p=[0,-17,-1000...], q=[-1000,-1000,0,...]
        std::vector<float> pl(kVocab, -1000.f), ql(kVocab, -1000.f);
        pl[0] = 0.f; pl[1] = -17.f; ql[2] = 0.f;
        int sz[3]; split32(kVocab, sz);
        uint32_t off[3] = {0u, uint32_t(sz[0]), uint32_t(sz[0] + sz[1])};
        float pm[3], ps[3], rs[3]; double rw[3];
        for (int r = 0; r < 3; ++r) {
            stats_gpu(pl.data() + off[r], sz[r], 1.f, pm[r], ps[r]);
            rs[r] = residual_sum_gpu(pl.data() + off[r], ql.data() + off[r], sz[r],
                                     1.f, 0.f, 1.f, 1.f, 0.f, 1.f);
            rw[r] = double(rs[r]);
        }
        ShardedSoftmaxGlobal g{};
        check(combine_sharded_softmax_stats(pm, ps, g), "sparse combine");
        std::printf("[sparse-stats] ps=%.9g,%.9g,%.9g g.sum=%.17g rs=%.9g,%.9g,%.9g p0_dbl=%.17g\n",
                    ps[0], ps[1], ps[2], g.sum_v, rs[0], rs[1], rs[2],
                    1.0 / (1.0 + std::exp(-17.0)));
        std::vector<double> pp_d; build_double(pl.data(), kVocab, 1.f, pp_d);
        std::vector<double> qp_d; build_double(ql.data(), kVocab, 1.f, qp_d);
        for (int k = 0; k < 3; ++k) {
            const bool res = (k == 2);
            const double *mass = res ? rw : g.w;
            const float *sum = res ? rs : g.local_sum;
            int o; float t;
            check(select_sharded_owner(mass, sum, wu[k], o, t) == HM_ENGINE_OK, "owner spa");
            uint32_t tok;
            if (res) {
                tok = sample_residual_gpu(pl.data() + off[o], ql.data() + off[o], sz[o], off[o],
                                          1.f, g.max_v, float(1.0 / g.sum_v), 1.f,
                                          g.max_v, float(1.0 / g.sum_v), t);
            } else {
                tok = sample_shard_gpu(pl.data() + off[o], sz[o], off[o], 1.f,
                                       g.local_max[o], t);
            }
            uint32_t ref = res ? sample_res_double(pp_d, qp_d, wu[k])
                               : sample_double(pp_d, wu[k]);
            std::printf("[sparse-witness] k=%d owner=%d tgt=%08x tok=%u dblref=%u\n", k, o,
                        fbits(t), tok, ref);
            check(o == 0 && fbits(t) == 0x3f7fffffu && tok == 0u && ref == 1u,
                  "sparse witness");
        }
    }

    // ---------- 6. Dense finite nonuniform 3-rank fixture ----------
    {
        std::vector<float> qf(kVocab), pf(kVocab);
        Rng gen(0x2468ace1ULL);
        for (int i = 0; i < kVocab; ++i) {
            // bounded finite dense logits; mix of tails and peaks, no -inf
            qf[i] = float((gen.uniform01() - 0.5) * 8.0) - 6.0f;
            pf[i] = qf[i] + float((gen.uniform01() - 0.5) * 1.5);
        }
        int sz[3]; split32(kVocab, sz);
        uint32_t off[3] = {0u, uint32_t(sz[0]), uint32_t(sz[0] + sz[1])};
        qf[13] = 9.5f; qf[off[1] + 777] = 10.2f; qf[off[2] + 40000] = 9.8f;
        pf[13] = 8.9f; pf[off[1] + 777] = 10.5f; pf[off[2] + 40000] = 10.7f;
        pf[off[2] + 1234] = 9.9f;
        struct TempCase { float tq, tp; };
        TempCase tcs[] = {{1.f,1.f},{0.7f,0.7f},{1.2f,0.8f}};
        for (auto tc : tcs) {
            float inv_q = 1.f / tc.tq, inv_p = 1.f / tc.tp;
            float mq[3], sq[3], mp[3], sp[3], rsum[3];
            for (int r = 0; r < 3; ++r) {
                stats_gpu(qf.data() + off[r], sz[r], inv_q, mq[r], sq[r]);
                stats_gpu(pf.data() + off[r], sz[r], inv_p, mp[r], sp[r]);
            }
            ShardedSoftmaxGlobal gq{}, gp{};
            check(combine_sharded_softmax_stats(mq, sq, gq), "cq");
            check(combine_sharded_softmax_stats(mp, sp, gp), "cp");
            for (int r = 0; r < 3; ++r) {
                rsum[r] = residual_sum_gpu(pf.data() + off[r], qf.data() + off[r], sz[r],
                                           inv_p, gp.max_v, float(1.0 / gp.sum_v),
                                           inv_q, gq.max_v, float(1.0 / gq.sum_v));
            }
            std::vector<double> qd, pd; build_double(qf.data(), kVocab, tc.tq, qd);
            build_double(pf.data(), kVocab, tc.tp, pd);
            // distribution L1/max error from sharded w
            double max_abs = 0, l1 = 0;
            for (int i = 0; i < kVocab; ++i) {
                double psh = std::exp(double(pf[i]) * double(inv_p) - double(gp.max_v)) /
                             gp.sum_v;
                double d = std::fabs(psh - pd[i]);
                max_abs = std::max(max_abs, d); l1 += d;
            }
            double zref = 0;
            for (int i = 0; i < kVocab; ++i)
                zref += pd[i] > qd[i] ? pd[i] - qd[i] : 0.0;
            double zsh = double(rsum[0]) + double(rsum[1]) + double(rsum[2]);
            float scand[3];
            for (int r = 0; r < 3; ++r)
                scand[r] = scan_total_gpu(pf.data() + off[r], sz[r], inv_p, gp.local_max[r]);
            double wscan[3];
            double gmax = gp.max_v;
            for (int r = 0; r < 3; ++r)
                wscan[r] = double(scand[r]) * std::exp(double(gp.local_max[r]) - double(gmax));
            std::printf("[dense %.2f/%.2f] max_abs=%.3g L1=%.3g zsh=%.9g zref=%.9g "
                        "localsum=%.9g %.9g %.9g scand=%.9g %.9g %.9g rel=%.3g %.3g %.3g\n",
                        tc.tq, tc.tp, max_abs, l1, zsh, zref, sp[0], sp[1], sp[2],
                        scand[0], scand[1], scand[2],
                        (scand[0]-sp[0])/sp[0], (scand[1]-sp[1])/sp[1],
                        (scand[2]-sp[2])/sp[2]);

            // sample 20000 u on true Rng grid; compare GPU/floor, GPU/RNE, serial/floor, double
            uint64_t nS = 20000, bad_new = 0, bad_old = 0, bad_ser = 0, bad_scan = 0;
            uint64_t res_new = 0, res_old = 0;
            uint64_t floor_vs_old = 0, gpu_vs_ser = 0;
            double rw[3] = {double(rsum[0]), double(rsum[1]), double(rsum[2])};
            for (uint64_t i = 0; i < nS; ++i) {
                double u = (double(i) + 0.5) / double(nS); // stratified quantiles
                int o, oo; float t, told;
                select_sharded_owner(gp.w, gp.local_sum, u, o, t);
                select_sharded_owner_old(gp.w, gp.local_sum, u, oo, told);
                uint32_t kn = sample_shard_gpu(pf.data() + off[o], sz[o], off[o], inv_p,
                                               gp.local_max[o], t);
                uint32_t ko = (o == oo) ? sample_shard_gpu(pf.data() + off[o], sz[o], off[o],
                                                           inv_p, gp.local_max[o], told)
                                        : 999999u;
                uint32_t ks = sample_shard_serial(pf.data() + off[o], sz[o], off[o], inv_p,
                                                  gp.local_max[o], t);
                uint32_t kd = sample_double(pd, u);
                int os; float ts;
                select_sharded_owner(wscan, scand, u, os, ts);
                uint32_t ksc = (os == o) ? sample_shard_gpu(pf.data() + off[os], sz[os], off[os],
                                                            inv_p, gp.local_max[os], ts)
                                         : sample_shard_gpu(pf.data() + off[os], sz[os], off[os],
                                                            inv_p, gp.local_max[os], ts);
                if (ksc != kd) ++bad_scan;
                if (kn != kd) {
                    if (bad_new <= 3 && i < nS)
                        std::printf("[dense-miss] u=%.12g o=%d oo=%d tgt=%08x told=%08x "
                                    "kn=%u ko=%u ks=%u kd=%u\n", u, o, oo, fbits(t),
                                    fbits(told), kn, ko, ks, kd);
                }
                if (kn != kd) ++bad_new;
                if (ko != kd) ++bad_old;
                if (ks != kd) ++bad_ser;
                if (kn != ks) ++gpu_vs_ser;
                if (o == oo && kn != ko) ++floor_vs_old;
                // residual
                select_sharded_owner(rw, rsum, u, o, t);
                select_sharded_owner_old(rw, rsum, u, oo, told);
                uint32_t rn = sample_residual_gpu(pf.data() + off[o], qf.data() + off[o],
                                                  sz[o], off[o], inv_p, gp.max_v,
                                                  float(1.0 / gp.sum_v), inv_q, gq.max_v,
                                                  float(1.0 / gq.sum_v), t);
                uint32_t ro = (o == oo) ? sample_residual_gpu(pf.data() + off[o], qf.data() + off[o],
                                                              sz[o], off[o], inv_p, gp.max_v,
                                                              float(1.0 / gp.sum_v), inv_q,
                                                              gq.max_v, float(1.0 / gq.sum_v),
                                                              told)
                                        : 999999u;
                uint32_t rd = sample_res_double(pd, qd, u);
                if (rn != rd) ++res_new;
                if (ro != rd) ++res_old;
            }
            // double-check destination sample equality between sharded model and own dbl quantile
            std::printf("[dense-sample] N=%llu vs_dbl new=%llu old=%llu serial=%llu scan_cons=%llu "
                        "gpu!=ser=%llu floor!=old=%llu | residual vs_dbl new=%llu old=%llu\n",
                        (unsigned long long)nS, (unsigned long long)bad_new,
                        (unsigned long long)bad_old, (unsigned long long)bad_ser,
                        (unsigned long long)bad_scan,
                        (unsigned long long)gpu_vs_ser, (unsigned long long)floor_vs_old,
                        (unsigned long long)res_new, (unsigned long long)res_old);

            // Boundary sweep on real GPU scan CDF: pick every positive-width float
            // bucket B_c=inc[c]; q=nextafter(B_c,0): floor(q)=prevfloat(B_c), RNE(q)=B_c
            uint64_t bnd = 0, old_skip = 0, new_skip = 0, rne_changed = 0, new_guard = 0;
            uint32_t n0 = sz[0];
            std::vector<float> incv(n0), wv(n0);
            {
                float run0 = 0.f;
                for (uint32_t base = 0; base < n0; base += 256u) {
                    float scan[8][32], ws[8];
                    for (int wr = 0; wr < 8; ++wr) {
                        for (int l = 0; l < 32; ++l) {
                            uint32_t c = base + uint32_t(wr * 32 + l);
                            float w = (c < n0) ? expf(pf[off[0] + c] * inv_p - gp.local_max[0])
                                               : 0.f;
                            wv[c < n0 ? c : 0] = (c < n0) ? w : wv[0];
                            scan[wr][l] = w;
                        }
                        for (int o = 1; o < 32; o <<= 1) {
                            float t[32];
                            for (int l = 0; l < 32; ++l)
                                t[l] = (l >= o) ? scan[wr][l] + scan[wr][l - o] : scan[wr][l];
                            std::memcpy(scan[wr], t, sizeof t);
                        }
                        ws[wr] = scan[wr][31];
                    }
                    for (int wr = 0; wr < 8; ++wr) {
                        float woff = run0;
                        for (int k = 0; k < wr; ++k) woff += ws[k];
                        for (int l = 0; l < 32; ++l) {
                            uint32_t c = base + uint32_t(wr * 32 + l);
                            if (c < n0) incv[c] = woff + scan[wr][l];
                        }
                    }
                    float tt = 0.f;
                    for (int k = 0; k < 8; ++k) tt += ws[k];
                    run0 += tt;
                }
            }
            float prev_pos_inc = -1.f;
            for (uint32_t c = 0; c < n0 && bnd < 5000; ++c) {
                float B = incv[c];
                if (wv[c] > 0.f) {
                    bool usable = std::nextafterf(B, 0.f) >= prev_pos_inc;
                    if (usable) {
                        double q = std::nextafter(double(B), 0.0);
                        float tf, tr = float(q);
                        if (sample_target_f32_floor(q, tf)) {
                            GpuSampleDbg dg{};
                            uint32_t kn = sample_shard_gpu(pf.data() + off[0], n0, off[0], inv_p,
                                                           gp.local_max[0], tf, nullptr, &dg);
                            uint32_t ko = sample_shard_gpu(pf.data() + off[0], n0, off[0], inv_p,
                                                           gp.local_max[0], tr);
                            uint32_t want = off[0] + c;
                            ++bnd;
                            if (fbits(tf) != fbits(tr)) ++rne_changed;
                            if (kn != want) { ++new_skip; if (dg.guard_skipped_inc) ++new_guard; }
                            if (ko != want) ++old_skip;
                        }
                    }
                    prev_pos_inc = B;
                }
            }
            std::printf("[boundary-probe] n=%llu floor_miss=%llu (guard=%llu) rne_miss=%llu changed=%llu\n",
                        (unsigned long long)bnd, (unsigned long long)new_skip,
                        (unsigned long long)new_guard,
                        (unsigned long long)old_skip, (unsigned long long)rne_changed);
        }
    }

    // ---------- 7. Guard-vs-inc intrinsic kernel inconsistency search ----------
    {
        Rng r(0x13579bdfULL);
        uint64_t probes = 0, guard_skip = 0, gpu_ideal_diff = 0;
        float first_target = 0.f; int first_n = 0;
        for (int trial = 0; trial < 500; ++trial) {
            uint32_t n = 256 * (1 + uint32_t(r.next() % 3u));
            std::vector<float> x(n);
            for (uint32_t i = 0; i < n; ++i) x[i] = float((r.uniform01() - 0.5) * 6.0);
            float mm, ss; stats_gpu(x.data(), n, 1.f, mm, ss);
            int o; float t;
            for (int k = 0; k < 40; ++k) {
                double u = r.uniform01();
                double w[3] = {double(ss), 0, 0}; float ls[3] = {ss, 0, 0};
                select_sharded_owner(w, ls, u, o, t);
                GpuSampleDbg dbg;
                uint32_t g = sample_shard_gpu(x.data(), n, 0, 1.f, mm, t, nullptr, &dbg);
                uint32_t id = sample_shard_ideal(x.data(), n, 0, 1.f, mm, t);
                ++probes;
                if (dbg.guard_skipped_inc) {
                    ++guard_skip;
                    if (!first_n) { first_n = int(n); first_target = t; }
                }
                if (g != id) ++gpu_ideal_diff;
            }
        }
        std::printf("[guard-probe] probes=%llu guard_skipped_inc=%llu gpu!=ideal=%llu first_n=%d "
                    "first_tgt=%08x\n", (unsigned long long)probes,
                    (unsigned long long)guard_skip, (unsigned long long)gpu_ideal_diff,
                    first_n, first_n ? fbits(first_target) : 0u);
    }

    // ---------- 8. Perf: old vs new select, floor ----------
    {
        const int N = 2000000;
        std::vector<double> u(N);
        Rng r(42);
        for (int i = 0; i < N; ++i) u[i] = r.uniform01();
        double w[3] = {0.37, 0.41, 0.22}; float ls[3] = {3.7f, 4.1f, 2.2f};
        volatile double sink = 0;
        int o; float t;
        auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 5; ++rep)
            for (int i = 0; i < N; ++i) {
                select_sharded_owner_old(w, ls, u[i], o, t);
                sink += o + t;
            }
        auto t1 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 5; ++rep)
            for (int i = 0; i < N; ++i) {
                select_sharded_owner(w, ls, u[i], o, t);
                sink += o + t;
            }
        auto t2 = std::chrono::steady_clock::now();
        double ns_old = std::chrono::duration<double, std::nano>(t1 - t0).count() / (5.0 * N);
        double ns_new = std::chrono::duration<double, std::nano>(t2 - t1).count() / (5.0 * N);
        // floor only vs cast only, 5M
        float ff = 0; double sink2 = 0;
        auto t3 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 5; ++rep)
            for (int i = 0; i < N; ++i) {
                double q = u[i] * 3.7;
                if (!sample_target_f32_floor(q, ff)) ff = 0;
                sink2 += ff;
            }
        auto t4 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 5; ++rep)
            for (int i = 0; i < N; ++i) {
                float f = float(u[i] * 3.7f);
                sink2 += f;
            }
        auto t5 = std::chrono::steady_clock::now();
        double ns_floor = std::chrono::duration<double, std::nano>(t4 - t3).count() / (5.0 * N);
        double ns_cast = std::chrono::duration<double, std::nano>(t5 - t4).count() / (5.0 * N);
        std::printf("[perf] select old=%.1f ns new=%.1f ns delta=%.1f ns | floor=%.1f ns cast=%.1f ns\n",
                    ns_old, ns_new, ns_new - ns_old, ns_floor, ns_cast);
        (void)sink; (void)sink2;
    }

    std::printf("DONE fails=%d\n", fails);
    return fails ? 1 : 0;
}
