// V01 independent production-bound audit probe.
// Host functions are the verbatim extracted production code in prod_extract.hpp.
// The four HIP kernels are re-derived here from runtime_ops.hip with per-line
// citations; nothing is copied from cycle/d86 or cycle/a75.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "prod_extract.hpp"

using namespace std;

static constexpr uint32_t kV = 129280;
static constexpr uint64_t kPhi = 0x9e3779b97f4a7c15ULL;
static constexpr uint64_t kDom = 0xD1B54A32D192ED03ULL;
static constexpr uint32_t kBlock = 256; // runtime_ops.hip:5466-5497 launch geometry

static int g_sizes[3];
static uint32_t g_off[3];

static uint32_t bits32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t bits64(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static string hex32(float f) { char b[16]; snprintf(b, sizeof b, "%08x", bits32(f)); return b; }
static string hex64(double d) { char b[32]; snprintf(b, sizeof b, "%016llx", (unsigned long long)bits64(d)); return b; }
static string hx(double d) { return hex64(d); }
static uint32_t clz32(uint32_t x) { return x ? uint32_t(__builtin_clz(x)) : 32u; }
static uint32_t ctz32(uint32_t x) { return x ? uint32_t(__builtin_ctz(x)) : 32u; }

// ======================= wave32 / block256 emulation =======================
// __shfl_down(v, o, 32): lane i receives lane i+o inside its warp; when i+o >= 32
// HIP returns the calling lane's own value, so new = old[i] OP old[i].
static void shfl_down_step(float *t, int o, bool is_max) {
    float old[kBlock];
    memcpy(old, t, sizeof(old));
    for (uint32_t i = 0; i < kBlock; ++i) {
        uint32_t base = i & ~31u, lane = i & 31u;
        float src = (lane + uint32_t(o) < 32u) ? old[base + lane + uint32_t(o)] : old[i];
        t[i] = is_max ? fmaxf(old[i], src) : (old[i] + src);
    }
}
static float block_sum(const float v[kBlock]) { // runtime_ops.hip:76-88
    float t[kBlock]; memcpy(t, v, sizeof(t));
    for (int o = 16; o; o >>= 1) shfl_down_step(t, o, false);
    float sh[8]; for (uint32_t w = 0; w < 8; ++w) sh[w] = t[w * 32];
    float u[kBlock]; for (uint32_t i = 0; i < kBlock; ++i) u[i] = (i < 8) ? sh[i] : 0.f;
    for (int o = 16; o; o >>= 1) shfl_down_step(u, o, false);
    return u[0];
}
static float block_max(const float v[kBlock]) { // runtime_ops.hip:89-101
    float t[kBlock]; memcpy(t, v, sizeof(t));
    for (int o = 16; o; o >>= 1) shfl_down_step(t, o, true);
    float sh[8]; for (uint32_t w = 0; w < 8; ++w) sh[w] = t[w * 32];
    float u[kBlock]; for (uint32_t i = 0; i < kBlock; ++i) u[i] = (i < 8) ? sh[i] : -INFINITY;
    for (int o = 16; o; o >>= 1) shfl_down_step(u, o, true);
    return u[0];
}
static bool block_any(const bool v[kBlock]) { // runtime_ops.hip:102-110
    uint32_t any = 0;
    for (uint32_t w = 0; w < 8; ++w) {
        uint32_t m = 0;
        for (uint32_t l = 0; l < 32; ++l) if (v[w * 32 + l]) m |= (1u << l);
        any |= m;
    }
    return any != 0u;
}

// runtime_ops.hip:1717-1756 (softmax_stats) / 1758-1799 (verify_stats): shared body.
struct Stats { float mx, sum; bool bad; };
static Stats emulate_stats(const float *row, uint32_t n_local, float inv_t) {
    float m[kBlock]; bool bad[kBlock];
    for (uint32_t t = 0; t < kBlock; ++t) {
        float mm = -INFINITY; bool b = false;
        for (uint32_t c = t; c < n_local; c += kBlock) {
            float v = row[c] * inv_t;
            if (isnan(v) || (isinf(v) && v > 0.f)) b = true;
            if (v > mm) mm = v;
        }
        m[t] = mm; bad[t] = b;
    }
    if (block_any(bad)) return {numeric_limits<float>::quiet_NaN(), 0.f, true};
    float gmax = block_max(m);
    float sum = 0.f;
    if (isfinite(gmax)) {
        float lane[kBlock];
        for (uint32_t t = 0; t < kBlock; ++t) {
            float s = 0.f;
            for (uint32_t c = t; c < n_local; c += kBlock) s += expf(row[c] * inv_t - gmax);
            lane[t] = s;
        }
        sum = block_sum(lane);
    }
    return {gmax, sum, false};
}

// runtime_ops.hip:1874-1892 k_logits_residual_sum
static float emulate_residual_sum(const float *prow, const float *qrow, uint32_t n_local,
                                  float inv_t_p, float max_p, float inv_z_p,
                                  float inv_t_q, float max_q, float inv_z_q) {
    float lane[kBlock];
    for (uint32_t t = 0; t < kBlock; ++t) {
        float s = 0.f;
        for (uint32_t c = t; c < n_local; c += kBlock) {
            float pc = expf(prow[c] * inv_t_p - max_p) * inv_z_p;
            float qc = expf(qrow[c] * inv_t_q - max_q) * inv_z_q;
            s += fmaxf(pc - qc, 0.f);
        }
        lane[t] = s;
    }
    return block_sum(lane);
}

// ---- direct thread-level emulation (reference path, validates Precomp) ----
static uint32_t emulate_sample(const float *w, uint32_t n_local, uint32_t col_off,
                               float local_target) {
    float running_sum = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += 256u) {
        float scan[kBlock];
        for (uint32_t t = 0; t < kBlock; ++t) {
            uint32_t c = base + t;
            scan[t] = (c < n_local) ? w[c] : 0.f;
        }
        float warp_sums[8]; uint32_t sh_last[8];
        for (uint32_t warp = 0; warp < 8; ++warp) {
            for (int o = 1; o < 32; o <<= 1) {
                float old[32];
                for (uint32_t l = 0; l < 32; ++l) old[l] = scan[warp * 32 + l];
                for (uint32_t l = 0; l < 32; ++l)
                    scan[warp * 32 + l] = (int(l) >= o) ? (old[l] + old[l - uint32_t(o)]) : old[l];
            }
            uint32_t mask = 0;
            for (uint32_t l = 0; l < 32; ++l) {
                uint32_t c = base + warp * 32u + l;
                if (c < n_local && w[c] > 0.f) mask |= (1u << l);
            }
            warp_sums[warp] = scan[warp * 32 + 31];
            sh_last[warp] = mask ? (base + warp * 32u + (31u - clz32(mask))) : UINT32_MAX;
        }
        float inc[kBlock]; float tile_total = 0.f;
        for (uint32_t warp = 0; warp < 8; ++warp) {
            float warp_off = running_sum, tt = 0.f;
            for (uint32_t k = 0; k < 8; ++k) {
                float ws = warp_sums[k];
                if (k < warp) warp_off += ws;
                tt += ws;
                uint32_t lp = sh_last[k];
                if (lp != UINT32_MAX) last_pos = lp;
            }
            tile_total = tt;
            for (uint32_t l = 0; l < 32; ++l) inc[warp * 32 + l] = warp_off + scan[warp * 32 + l];
        }
        if (running_sum + tile_total > local_target) {
            uint32_t sh_hit[8];
            for (uint32_t warp = 0; warp < 8; ++warp) {
                uint32_t hit = 0;
                for (uint32_t l = 0; l < 32; ++l) {
                    uint32_t t = warp * 32u + l, c = base + t;
                    if (c < n_local && w[c] > 0.f && inc[t] > local_target) hit |= (1u << l);
                }
                sh_hit[warp] = hit ? (warp * 32u + ctz32(hit)) : 256u;
            }
            uint32_t best = 256u;
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t h = sh_hit[k];
                if (best == 256u && h < 256u) best = h;
            }
            if (best < 256u) return col_off + base + best;
        }
        running_sum += tile_total;
    }
    uint32_t idx = (last_pos < n_local) ? last_pos : 0u;
    return col_off + idx;
}

// ---- per-tile precomputation of the same float quantities (speed only) ----
struct TilePre { float warp_sums[8]; float tile_total; float inc[kBlock]; float w[kBlock]; bool pos[kBlock]; };
struct Precomp {
    uint32_t n_local = 0, col_off = 0, last_pos = UINT32_MAX;
    vector<TilePre> tiles;
};
static Precomp make_precomp(const float *w, uint32_t n_local, uint32_t col_off) {
    Precomp P; P.n_local = n_local; P.col_off = col_off;
    float running_sum = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t base = 0; base < n_local; base += 256u) {
        TilePre T{};
        float scan[kBlock];
        for (uint32_t t = 0; t < kBlock; ++t) {
            uint32_t c = base + t;
            scan[t] = (c < n_local) ? w[c] : 0.f;
            T.w[t] = scan[t];
            T.pos[t] = (c < n_local) && w[c] > 0.f;
        }
        uint32_t sh_last[8];
        for (uint32_t warp = 0; warp < 8; ++warp) {
            for (int o = 1; o < 32; o <<= 1) {
                float old[32];
                for (uint32_t l = 0; l < 32; ++l) old[l] = scan[warp * 32 + l];
                for (uint32_t l = 0; l < 32; ++l)
                    scan[warp * 32 + l] = (int(l) >= o) ? (old[l] + old[l - uint32_t(o)]) : old[l];
            }
            uint32_t mask = 0;
            for (uint32_t l = 0; l < 32; ++l) if (T.pos[warp * 32 + l]) mask |= (1u << l);
            T.warp_sums[warp] = scan[warp * 32 + 31];
            sh_last[warp] = mask ? (base + warp * 32u + (31u - clz32(mask))) : UINT32_MAX;
        }
        float tile_total = 0.f;
        for (uint32_t warp = 0; warp < 8; ++warp) {
            float warp_off = running_sum, tt = 0.f;
            for (uint32_t k = 0; k < 8; ++k) {
                float ws = T.warp_sums[k];
                if (k < warp) warp_off += ws;
                tt += ws;
                uint32_t lp = sh_last[k];
                if (lp != UINT32_MAX) last_pos = lp;
            }
            tile_total = tt;
            for (uint32_t l = 0; l < 32; ++l) T.inc[warp * 32 + l] = warp_off + scan[warp * 32 + l];
        }
        T.tile_total = tile_total;
        P.tiles.push_back(T);
        running_sum += tile_total;
    }
    P.last_pos = last_pos;
    return P;
}
static uint32_t sample_precomp(const Precomp &P, float local_target) {
    float running = 0.f;
    for (size_t ti = 0; ti < P.tiles.size(); ++ti) {
        const TilePre &T = P.tiles[ti];
        if (running + T.tile_total > local_target) {
            for (uint32_t t = 0; t < kBlock; ++t)
                if (T.pos[t] && T.inc[t] > local_target)
                    return P.col_off + uint32_t(ti) * 256u + t;
        }
        running += T.tile_total;
    }
    uint32_t idx = (P.last_pos < P.n_local) ? P.last_pos : 0u;
    return P.col_off + idx;
}
// Same float prefix structure, target kept in double: what the kernel would do if
// local_target were never rounded. Isolates the cast exactly.
static uint32_t sample_precomp_exact(const Precomp &P, double exact_target) {
    float running = 0.f;
    for (size_t ti = 0; ti < P.tiles.size(); ++ti) {
        const TilePre &T = P.tiles[ti];
        if (double(running + T.tile_total) > exact_target) {
            for (uint32_t t = 0; t < kBlock; ++t)
                if (T.pos[t] && double(T.inc[t]) > exact_target)
                    return P.col_off + uint32_t(ti) * 256u + t;
        }
        running += T.tile_total;
    }
    uint32_t idx = (P.last_pos < P.n_local) ? P.last_pos : 0u;
    return P.col_off + idx;
}

// ======================= production host glue =======================
struct RowPrep {
    float inv_t = 1.f;
    hmrt::ShardedSoftmaxGlobal g;
    vector<vector<float>> w;
    vector<Precomp> pre;
};
static RowPrep prep_row(const float *row, float temperature) {
    RowPrep P;
    P.inv_t = hmrt::spec_inv_temp(temperature);
    float lm[3], ls[3];
    for (int r = 0; r < 3; ++r) {
        Stats s = emulate_stats(row + g_off[r], uint32_t(g_sizes[r]), P.inv_t);
        lm[r] = s.mx; ls[r] = s.sum;
    }
    bool ok = hmrt::combine_sharded_softmax_stats(lm, ls, P.g);
    assert(ok);
    P.w.resize(3); P.pre.resize(3);
    for (int r = 0; r < 3; ++r) {
        P.w[r].resize(g_sizes[r]);
        for (int c = 0; c < g_sizes[r]; ++c)
            P.w[r][c] = expf(row[g_off[r] + uint32_t(c)] * P.inv_t - P.g.local_max[r]);
        P.pre[r] = make_precomp(P.w[r].data(), uint32_t(g_sizes[r]), g_off[r]);
    }
    return P;
}

enum RoundMode { RN = 0, FLOOR = 1, CEIL = 2, EPS = 3 };
static float apply_round(double x, RoundMode m) {
    float f = float(x);
    if (m == RN) return f;
    if (m == FLOOR) { if (double(f) > x) f = nextafterf(f, 0.f); return f; }
    if (m == CEIL) { if (double(f) < x) f = nextafterf(f, INFINITY); return f; }
    return nextafterf(f, INFINITY); // EPS: a deliberately wrong "epsilon" fix
}
static void select_owner_variant(const double w[3], const float local_sum[3], double u_unit,
                                 int &owner, float &local_target, RoundMode m) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1; int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) { owner = r; break; }
        }
        rem -= w[r];
    }
    if (owner < 0) { owner = last_pos; rem = w[owner]; }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = apply_round(frac * double(local_sum[owner]), m);
}
static double select_owner_exact(const double w[3], const float local_sum[3], double u_unit,
                                 int &owner) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1; int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) { owner = r; break; }
        }
        rem -= w[r];
    }
    if (owner < 0) { owner = last_pos; rem = w[owner]; }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    return frac * double(local_sum[owner]);
}

struct DrawResult { uint32_t tok; double u; int owner; float lt; double exact_lt; double qd; };
static DrawResult draw_draft(const RowPrep &P, const float *row, uint64_t seed, uint64_t step_id,
                             uint32_t seq_id, uint32_t emitted, uint32_t depth, RoundMode m,
                             bool want_exact) {
    hmrt::Rng rng(hmrt::spec::mix64(seed ^ (step_id * kPhi) ^ (uint64_t(seq_id) << 32) ^
                                    (uint64_t(emitted) * 131u + 1000u + depth)));
    double u = rng.uniform01();
    int owner = 0; float lt = 0.f;
    select_owner_variant(P.g.w, P.g.local_sum, u, owner, lt, m);
    int o2 = 0;
    double ex = select_owner_exact(P.g.w, P.g.local_sum, u, o2);
    assert(o2 == owner);
    uint32_t tok = want_exact ? sample_precomp_exact(P.pre[owner], ex) : sample_precomp(P.pre[owner], lt);
    float logit = row[tok];
    double qd = isfinite(logit) ? exp(double(logit) * double(P.inv_t) - double(P.g.max_v)) / P.g.sum_v : 0.0;
    return {tok, u, owner, lt, ex, qd};
}
static DrawResult draw_bonus(const RowPrep &P, uint64_t seed, uint64_t step_id, uint32_t seq_id,
                             uint32_t emitted, uint32_t r, RoundMode m, bool want_exact) {
    hmrt::Rng vrng(hmrt::mix64(seed ^ (step_id * kPhi) ^ (uint64_t(seq_id) << 32) ^
                               uint64_t(emitted + r) ^ kDom));
    double u = vrng.uniform01();
    int owner = 0; float lt = 0.f;
    select_owner_variant(P.g.w, P.g.local_sum, u, owner, lt, m);
    int o2 = 0;
    double ex = select_owner_exact(P.g.w, P.g.local_sum, u, o2);
    assert(o2 == owner);
    uint32_t tok = want_exact ? sample_precomp_exact(P.pre[owner], ex) : sample_precomp(P.pre[owner], lt);
    return {tok, u, owner, lt, ex, 0.0};
}
static uint32_t dense_draw(const vector<double> &probs, uint64_t seed, uint64_t step_id,
                           uint32_t seq_id, uint32_t emitted, uint32_t r, bool is_draft,
                           uint32_t depth, double *u_out) {
    uint64_t s = is_draft
                    ? hmrt::spec::mix64(seed ^ (step_id * kPhi) ^ (uint64_t(seq_id) << 32) ^
                                        (uint64_t(emitted) * 131u + 1000u + depth))
                    : hmrt::mix64(seed ^ (step_id * kPhi) ^ (uint64_t(seq_id) << 32) ^
                                  uint64_t(emitted + r) ^ kDom);
    // sample_distribution draws internally, so give it its own Rng seeded identically:
    // its first draw is then bit-identical to the draw production consumes.
    hmrt::Rng rng_u(s);
    double u = rng_u.uniform01();
    if (u_out) *u_out = u;
    hmrt::Rng rng_s(s);
    return hmrt::sample_distribution(probs, rng_s);
}

// Exact reachability of a float prefix bucket. Token t is selectable iff
// inc[t] > inc[prev_pos(t)] within its tile (or > running_sum if none). The shard's
// last positive token is always reachable through the last_pos fallback.
struct Unreach { uint32_t nbad = 0, npos = 0; double lost = 0.0; };
static Unreach unreachable_mass(const Precomp &P) {
    Unreach U;
    float running = 0.f;
    for (size_t ti = 0; ti < P.tiles.size(); ++ti) {
        const TilePre &T = P.tiles[ti];
        float prev = running; bool have_prev = false;
        for (uint32_t t = 0; t < kBlock; ++t) {
            if (!T.pos[t]) continue;
            ++U.npos;
            float bound = have_prev ? prev : running;
            if (!(T.inc[t] > bound)) { ++U.nbad; U.lost += double(T.w[t]); }
            prev = T.inc[t]; have_prev = true;
        }
        running += T.tile_total;
    }
    return U;
}


// Exact-arithmetic reference over the SAME float weights the kernel uses: the token
// whose double-precision global prefix bucket contains rem = u * total. This removes
// expf-vs-exp and sum_v differences, leaving only the sampler's own FP32 prefix and
// target arithmetic.
static uint32_t exact_bucket_token(const RowPrep &P, double u) {
    double scale[3];
    for (int r = 0; r < 3; ++r)
        scale[r] = exp(double(P.g.local_max[r]) - double(P.g.max_v));
    const double total = P.g.w[0] + P.g.w[1] + P.g.w[2];
    const double rem = std::clamp(u, 0.0, 1.0) * total;
    double before = 0.0;
    uint32_t last = 0;
    for (int r = 0; r < 3; ++r) {
        double prefix = 0.0;
        for (int c = 0; c < g_sizes[r]; ++c) {
            double wgt = double(P.w[r][c]) * scale[r];
            if (wgt > 0.0) last = g_off[r] + uint32_t(c);
            double prev = before + prefix;
            prefix += wgt;
            double curr = before + prefix;
            if (prev <= rem && rem < curr) return g_off[r] + uint32_t(c);
        }
        before += prefix;
    }
    return last;
}

int main() {
    cout << setprecision(17);
    hmrt::split32_extents(int(kV), g_sizes);
    g_off[0] = 0; g_off[1] = uint32_t(g_sizes[0]); g_off[2] = uint32_t(g_sizes[0] + g_sizes[1]);
    cout << "V=" << kV << " shards=" << g_sizes[0] << "," << g_sizes[1] << "," << g_sizes[2]
         << " off=" << g_off[0] << "," << g_off[1] << "," << g_off[2] << " blockDim=" << kBlock << "\n";

    // ================= T0: extraction and emulator self-checks =================
    {
        vector<float> row(kV);
        for (uint32_t i = 0; i < kV; ++i) row[i] = float(int(i % 4099) - 2049) / 128.f;
        vector<double> a(kV), b(kV);
        double inv_t = 1.0 / 0.7, maxv = -1e300;
        for (uint32_t i = 0; i < kV; ++i) maxv = max(maxv, double(row[i]) * inv_t);
        hmrt::exact_exp_into(row.data(), a.data(), int(kV), inv_t, maxv);
        for (uint32_t i = 0; i < kV; ++i) b[i] = std::exp(double(row[i]) * inv_t - maxv);
        bool same = memcmp(a.data(), b.data(), size_t(kV) * sizeof(double)) == 0;
        cout << "T0 exact_exp_into_serial_equals_formula=" << same << "\n";
        assert(same);
        uint64_t bad = 0;
        for (uint64_t s = 0; s < 50000; ++s) {
            double w[3]; float ls[3];
            for (int r = 0; r < 3; ++r) {
                w[r] = (s * 31 + uint64_t(r) * 7) % 13 == 0 ? 0.0 : double((s * 131 + uint64_t(r) * 17) % 65536) * 0.001;
                ls[r] = float((s * 71 + uint64_t(r) * 13) % 4096) * 0.25f;
                if (w[r] == 0.0) ls[r] = 0.f;
            }
            double u = double((s * 2654435761ULL) >> 11) * 0x1.0p-53;
            int o1 = 0, o2 = 0; float lt1 = 0.f, lt2 = 0.f;
            hmrt::select_sharded_owner(w, ls, u, o1, lt1);
            select_owner_variant(w, ls, u, o2, lt2, RN);
            if (o1 != o2 || bits32(lt1) != bits32(lt2)) ++bad;
        }
        cout << "T0 variant_RN_equals_production mismatches=" << bad << "/50000\n";
        assert(bad == 0);
        {
            vector<float> w(g_sizes[0]);
            uint64_t st = 12345;
            for (int i = 0; i < g_sizes[0]; ++i) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                w[i] = float(double((st >> 40) % 1000) * 0x1p-10) + (i % 7 == 0 ? 1.f : 0.f);
            }
            Precomp P = make_precomp(w.data(), uint32_t(g_sizes[0]), 0u);
            uint64_t bad2 = 0;
            for (uint32_t k = 0; k < 500; ++k) {
                float lt = float(double(k) * 0.77);
                if (emulate_sample(w.data(), uint32_t(g_sizes[0]), 0u, lt) != sample_precomp(P, lt)) ++bad2;
            }
            for (uint32_t k = 0; k < 200; ++k) {
                float lt = float(double(k) * 0.5) + 0.25f;
                if (emulate_sample(w.data(), uint32_t(g_sizes[0]), 0u, lt) != sample_precomp(P, lt)) ++bad2;
            }
            cout << "T0 emulate_vs_precomp mismatches=" << bad2 << "/700\n";
            assert(bad2 == 0);
        }
        {
            vector<float> w(g_sizes[0], 1.f);
            Precomp P = make_precomp(w.data(), uint32_t(g_sizes[0]), 0u);
            uint64_t bad3 = 0;
            for (uint32_t k = 0; k < 5000; ++k) {
                if (sample_precomp(P, float(k) + 0.5f) != k) ++bad3;
                if (sample_precomp(P, float(k)) != k) ++bad3;
            }
            cout << "T0 integer_prefix_floor_property mismatches=" << bad3 << "/10000\n";
            assert(bad3 == 0);
        }
    }

    // ================= T1/T2: draft draw, arithmetic-only row =================
    {
        vector<float> row(kV, 0.f);
        vector<double> dense;
        hmrt::build_distribution(row.data(), int(kV), 1.f, 0u, 1.f, dense);
        RowPrep P = prep_row(row.data(), 1.f);
        cout << "T1 flat max_v=" << hex32(P.g.max_v) << " sum_v=" << hx(P.g.sum_v)
             << " w=[" << hx(P.g.w[0]) << "," << hx(P.g.w[1]) << "," << hx(P.g.w[2]) << "]\n";
        const uint64_t step_id = 1, seq_id = 1, emitted = 1, depth = 0;
        int shown = 0;
        for (uint64_t seed = 0; seed < 400000 && shown < 3; ++seed) {
            double u = 0.0;
            uint32_t dtok = dense_draw(dense, seed, step_id, uint32_t(seq_id), uint32_t(emitted), 0,
                                       true, uint32_t(depth), &u);
            DrawResult pr = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                       uint32_t(emitted), uint32_t(depth), RN, false);
            if (dtok != pr.tok) {
                DrawResult pe = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                           uint32_t(emitted), uint32_t(depth), RN, true);
                cout << "T1 DRAFT_WITNESS seed=" << seed << " u=" << hx(u) << " owner=" << pr.owner
                     << " exact_target=" << hx(pr.exact_lt) << " lt_rn=" << hex32(pr.lt)
                     << " lt_floor=" << hex32(apply_round(pr.exact_lt, FLOOR))
                     << " dense=" << dtok << " prod_rn=" << pr.tok << " prod_nocast=" << pe.tok << "\n";
                ++shown;
            }
        }
        assert(shown > 0);
        const uint64_t N = 400000;
        uint64_t b_rn = 0, b_floor = 0, b_ceil = 0, b_eps = 0, b_nocast = 0;
        for (uint64_t seed = 0; seed < N; ++seed) {
            uint32_t dtok = dense_draw(dense, seed, step_id, uint32_t(seq_id), uint32_t(emitted), 0,
                                       true, uint32_t(depth), nullptr);
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), RN, false).tok != dtok) ++b_rn;
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), FLOOR, false).tok != dtok) ++b_floor;
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), CEIL, false).tok != dtok) ++b_ceil;
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), EPS, false).tok != dtok) ++b_eps;
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), RN, true).tok != dtok) ++b_nocast;
        }
        cout << "T2 FLAT_DRAFT disagree/" << N << " rn=" << b_rn << " floor=" << b_floor
             << " ceil=" << b_ceil << " eps=" << b_eps << " nocast=" << b_nocast << "\n";
        cout << "T2 rates rn=" << double(b_rn) / double(N) << " floor=" << double(b_floor) / double(N)
             << " ceil=" << double(b_ceil) / double(N) << " eps=" << double(b_eps) / double(N)
             << " nocast=" << double(b_nocast) / double(N) << "\n";
    }

    // ================= T3: bonus draw =================
    {
        vector<float> row(kV, 0.f);
        vector<double> dense;
        hmrt::build_distribution(row.data(), int(kV), 1.f, 0u, 1.f, dense);
        RowPrep P = prep_row(row.data(), 1.f);
        const uint64_t step_id = 2, seq_id = 1, emitted = 1, r = 3;
        uint64_t b_rn = 0, b_floor = 0, b_nocast = 0;
        int shown = 0;
        for (uint64_t seed = 0; seed < 400000; ++seed) {
            double u = 0.0;
            uint32_t dtok = dense_draw(dense, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                       uint32_t(r), false, 0, &u);
            DrawResult pr = draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                       uint32_t(r), RN, false);
            if (pr.tok != dtok) {
                ++b_rn;
                if (shown < 2) {
                    DrawResult pe = draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                               uint32_t(r), RN, true);
                    cout << "T3 BONUS_WITNESS seed=" << seed << " u=" << hx(u) << " owner=" << pr.owner
                         << " exact_target=" << hx(pr.exact_lt) << " lt_rn=" << hex32(pr.lt)
                         << " dense=" << dtok << " prod_rn=" << pr.tok << " prod_nocast=" << pe.tok << "\n";
                    ++shown;
                }
            }
            if (draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted), uint32_t(r), FLOOR, false).tok != dtok) ++b_floor;
            if (draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted), uint32_t(r), RN, true).tok != dtok) ++b_nocast;
        }
        cout << "T3 FLAT_BONUS disagree/400000 rn=" << b_rn << " floor=" << b_floor
             << " nocast=" << b_nocast << "\n";
    }

    // ================= T4: residual draw, exact power-of-two weights =================
    {
        vector<float> p(kV, -1000.f), q(kV, -1000.f);
        for (uint32_t i = 0; i < 8192; ++i) { p[i * 15u] = 0.f; q[i * 15u + 7u] = 0.f; }
        vector<double> pd, qd;
        hmrt::build_distribution(p.data(), int(kV), 1.f, 0u, 1.f, pd);
        hmrt::build_distribution(q.data(), int(kV), 1.f, 0u, 1.f, qd);
        vector<double> res(kV, 0.0);
        double z = 0.0;
        for (uint32_t t = 0; t < kV; ++t) {
            double rv = pd[t] > qd[t] ? pd[t] - qd[t] : 0.0;
            res[t] = rv; z += rv;
        }
        RowPrep gp = prep_row(p.data(), 1.f), gq = prep_row(q.data(), 1.f);
        float inv_z_p = float(1.0 / gp.g.sum_v), inv_z_q = float(1.0 / gq.g.sum_v);
        float rs[3];
        for (int r = 0; r < 3; ++r)
            rs[r] = emulate_residual_sum(p.data() + g_off[r], q.data() + g_off[r], uint32_t(g_sizes[r]),
                                        1.f, gp.g.max_v, inv_z_p, 1.f, gq.g.max_v, inv_z_q);
        double rw[3] = {double(rs[0]), double(rs[1]), double(rs[2])};
        cout << "T4 z_dense=" << hx(z) << " r_sums=[" << hex32(rs[0]) << "," << hex32(rs[1])
             << "," << hex32(rs[2]) << "] total=" << hx(rw[0] + rw[1] + rw[2]) << "\n";
        assert(z == 1.0);
        assert(rw[0] + rw[1] + rw[2] == 1.0);
        vector<vector<float>> wr(3);
        vector<Precomp> pre(3);
        uint64_t wbad = 0;
        for (int r = 0; r < 3; ++r) {
            wr[r].resize(g_sizes[r]);
            for (int c = 0; c < g_sizes[r]; ++c) {
                uint32_t t = g_off[r] + uint32_t(c);
                float pc = expf(p[t] - gp.g.max_v) * inv_z_p;
                float qc = expf(q[t] - gq.g.max_v) * inv_z_q;
                wr[r][c] = fmaxf(pc - qc, 0.f);
                bool inA = (p[t] == 0.f);
                if (inA ? (bits32(wr[r][c]) != bits32(0x1p-13f)) : (bits32(wr[r][c]) != 0u)) ++wbad;
            }
            pre[r] = make_precomp(wr[r].data(), uint32_t(g_sizes[r]), g_off[r]);
        }
        cout << "T4 residual_weights_exact_2^-13 violations=" << wbad << "\n";
        assert(wbad == 0);
        const uint64_t step_id = 2, seq_id = 1, emitted = 1;
        uint64_t b_rn = 0, b_floor = 0, b_nocast = 0;
        int shown = 0;
        for (uint64_t seed = 0; seed < 400000; ++seed) {
            uint64_t s = hmrt::mix64(seed ^ (step_id * kPhi) ^ (uint64_t(seq_id) << 32) ^
                                     uint64_t(emitted + 0) ^ kDom);
            hmrt::Rng vr(s); (void)vr.uniform01();
            double u_res = vr.uniform01();
            hmrt::Rng dr(s); (void)dr.uniform01();
            uint32_t dtok = hmrt::sample_distribution(res, dr);
            int owner = 0; float lt = 0.f;
            select_owner_variant(rw, rs, u_res, owner, lt, RN);
            uint32_t ptok = sample_precomp(pre[owner], lt);
            if (ptok != dtok) {
                ++b_rn;
                if (shown < 2) {
                    int o2 = 0;
                    double ex = select_owner_exact(rw, rs, u_res, o2);
                    cout << "T4 RESIDUAL_WITNESS seed=" << seed << " u_res=" << hx(u_res)
                         << " owner=" << owner << " exact_target=" << hx(ex) << " lt_rn=" << hex32(lt)
                         << " dense=" << dtok << " prod_rn=" << ptok
                         << " prod_nocast=" << sample_precomp_exact(pre[o2], ex) << "\n";
                    ++shown;
                }
            }
            int o3 = 0; float lt3 = 0.f;
            select_owner_variant(rw, rs, u_res, o3, lt3, FLOOR);
            if (sample_precomp(pre[o3], lt3) != dtok) ++b_floor;
            int o4 = 0;
            double ex4 = select_owner_exact(rw, rs, u_res, o4);
            if (sample_precomp_exact(pre[o4], ex4) != dtok) ++b_nocast;
        }
        cout << "T4 FLAT_RESIDUAL disagree/400000 rn=" << b_rn << " floor=" << b_floor
             << " nocast=" << b_nocast << "\n";
    }

    // ================= T5: FP32 prefix absorption (distribution bias) =================
    {
        {
            vector<float> row(kV, 0.f);
            RowPrep P = prep_row(row.data(), 1.f);
            Unreach U = unreachable_mass(P.pre[0]);
            cout << "T5 flat shard0 pos=" << U.npos << " unreachable=" << U.nbad << "\n";
            assert(U.nbad == 0);
        }
        {
            vector<float> row(kV, 0.f);
            for (uint32_t i = 256; i < kV; ++i) row[i] = -17.32868f;
            RowPrep P = prep_row(row.data(), 1.f);
            for (int r = 0; r < 3; ++r) {
                Unreach U = unreachable_mass(P.pre[r]);
                cout << "T5 hostile shard" << r << " pos=" << U.npos << " unreachable=" << U.nbad
                     << " lost_w=" << hx(U.lost) << " shard_w=" << hx(P.g.w[r]) << "\n";
            }
            double true_sum = 0.0;
            for (uint32_t i = 0; i < kV; ++i) true_sum += exp(double(row[i]));
            cout << "T5 hostile sum_v=" << hx(P.g.sum_v) << " true_double_sum=" << hx(true_sum)
                 << " rel_loss=" << (true_sum - P.g.sum_v) / true_sum << "\n";
        }
        {
            vector<float> row(kV);
            for (uint32_t i = 0; i < kV; ++i) row[i] = float(-double(i) * 30.0 / double(kV));
            RowPrep P = prep_row(row.data(), 0.7f);
            for (int r = 0; r < 3; ++r) {
                Unreach U = unreachable_mass(P.pre[r]);
                cout << "T5 realistic shard" << r << " pos=" << U.npos << " unreachable=" << U.nbad
                     << " lost_w=" << hx(U.lost) << " shard_w=" << hx(P.g.w[r]) << "\n";
            }
        }
    }

    // ================= T6: acceptance path (distinct root cause) =================
    {
        vector<float> qrow(kV, 0.f), prow(kV, 0.f);
        for (uint32_t i = 256; i < kV; ++i) { qrow[i] = -18.021827f; prow[i] = -17.32868f; }
        vector<double> qd, pd;
        hmrt::build_distribution(qrow.data(), int(kV), 1.f, 0u, 1.f, qd);
        hmrt::build_distribution(prow.data(), int(kV), 1.f, 0u, 1.f, pd);
        RowPrep gq = prep_row(qrow.data(), 1.f), gp = prep_row(prow.data(), 1.f);
        double q_true = 0.0, p_true = 0.0;
        for (uint32_t i = 0; i < kV; ++i) {
            q_true += exp(double(qrow[i]) - double(gq.g.max_v));
            p_true += exp(double(prow[i]) - double(gp.g.max_v));
        }
        cout << "T6 q_sum_v=" << hx(gq.g.sum_v) << " q_true=" << hx(q_true)
             << " rel=" << (gq.g.sum_v - q_true) / q_true << "\n";
        cout << "T6 p_sum_v=" << hx(gp.g.sum_v) << " p_true=" << hx(p_true)
             << " rel=" << (gp.g.sum_v - p_true) / p_true << "\n";
        double dense_ratio = pd[0] / qd[0];
        double prod_ratio = (1.0 / gp.g.sum_v) / (1.0 / gq.g.sum_v);
        cout << "T6 dense_ratio=" << hx(dense_ratio) << " prod_ratio=" << hx(prod_ratio)
             << " ratio_err=" << (prod_ratio - dense_ratio)
             << " flip_window=" << fabs(prod_ratio - dense_ratio) << "\n";
        uint64_t flips = 0, hits = 0;
        const uint64_t d_step = 1, v_step = 2, seq_id = 1, emitted = 1, depth = 0, r = 0;
        for (uint64_t seed = 0; seed < 4000000; ++seed) {
            DrawResult d = draw_draft(gq, qrow.data(), seed, d_step, uint32_t(seq_id),
                                      uint32_t(emitted), uint32_t(depth), RN, false);
            if (d.tok >= 256) continue;
            ++hits;
            double q_dense = qd[d.tok], p_dense = pd[d.tok];
            double q_prod = 1.0 / gq.g.sum_v, p_prod = 1.0 / gp.g.sum_v;
            hmrt::Rng vr(hmrt::mix64(seed ^ (v_step * kPhi) ^ (uint64_t(seq_id) << 32) ^
                                     uint64_t(emitted + r) ^ kDom));
            double uv = vr.uniform01();
            if ((uv * q_dense < p_dense) != (uv * q_prod < p_prod)) {
                ++flips;
                if (flips <= 2)
                    cout << "T6 ACCEPT_FLIP seed=" << seed << " tok=" << d.tok << " u=" << hx(uv)
                         << " dense_accept=" << (uv * q_dense < p_dense)
                         << " prod_accept=" << (uv * q_prod < p_prod) << "\n";
            }
        }
        cout << "T6 accept_flips=" << flips << "/" << hits << " rate=" << double(flips) / double(hits) << "\n";
    }

    // ================= T7: sharded-route guards =================
    {
        hmrt::SampleParams sp;
        sp.temperature = 1.0f; sp.top_k = 0; sp.top_p = 1.0f;
        cout << "T7 unfiltered(T=1,k=0,p=1)=" << hmrt::spec_unfiltered(sp) << "\n";
        sp.top_k = 40; cout << "T7 unfiltered(k=40)=" << hmrt::spec_unfiltered(sp) << "\n";
        sp.top_k = 0; sp.top_p = 0.95f; cout << "T7 unfiltered(p=0.95)=" << hmrt::spec_unfiltered(sp) << "\n";
        sp.top_p = 1.0f; sp.temperature = 0.f; cout << "T7 unfiltered(T=0)=" << hmrt::spec_unfiltered(sp) << "\n";
        sp.temperature = 1e-8f;
        cout << "T7 inv_temp(T=1e-8)=" << hex32(hmrt::spec_inv_temp(sp.temperature)) << "\n";
        assert(hmrt::spec_inv_temp(sp.temperature) == 1.f / 1e-5f);
    }


    // ================= T8: non-flat arithmetic-exact draft row =================
    // 8192 tokens at logit 0 on a stride-15 lattice, every other logit -1000, so every
    // kernel weight is exactly 1.0 or 0.0 and every FP32 tile prefix is an exact
    // integer. Non-uniform, non-flat, and still free of any transcendental dependence.
    {
        vector<float> row(kV, -1000.f);
        for (uint32_t i = 0; i < 8192; ++i) row[i * 15u] = 0.f;
        vector<double> dense;
        hmrt::build_distribution(row.data(), int(kV), 1.f, 0u, 1.f, dense);
        RowPrep P = prep_row(row.data(), 1.f);
        uint64_t wbad = 0;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < g_sizes[r]; ++c) {
                float expect = (row[g_off[r] + uint32_t(c)] == 0.f) ? 1.f : 0.f;
                if (bits32(P.w[r][c]) != bits32(expect)) ++wbad;
            }
        cout << "T8 weight_exactness_violations=" << wbad << " sum_v=" << hx(P.g.sum_v) << "\n";
        assert(wbad == 0);
        const uint64_t step_id = 1, seq_id = 1, emitted = 1, depth = 0, N = 400000;
        uint64_t b_rn = 0, b_floor = 0, b_ceil = 0, b_nocast = 0, b_exactw = 0, b_exactw_floor = 0;
        int shown = 0;
        for (uint64_t seed = 0; seed < N; ++seed) {
            double u = 0.0;
            uint32_t dtok = dense_draw(dense, seed, step_id, uint32_t(seq_id), uint32_t(emitted), 0,
                                       true, uint32_t(depth), &u);
            uint32_t etok = exact_bucket_token(P, u);
            DrawResult pr = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                       uint32_t(emitted), uint32_t(depth), RN, false);
            if (pr.tok != dtok) {
                ++b_rn;
                if (shown < 2) {
                    DrawResult pf = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                               uint32_t(emitted), uint32_t(depth), FLOOR, false);
                    cout << "T8 NONFLAT_DRAFT_WITNESS seed=" << seed << " u=" << hx(u) << " owner=" << pr.owner
                         << " exact_target=" << hx(pr.exact_lt) << " lt_rn=" << hex32(pr.lt)
                         << " lt_floor=" << hex32(apply_round(pr.exact_lt, FLOOR))
                         << " dense=" << dtok << " prod_rn=" << pr.tok << " prod_floor=" << pf.tok << "\n";
                    ++shown;
                }
            }
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), FLOOR, false).tok != dtok) ++b_floor;
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), CEIL, false).tok != dtok) ++b_ceil;
            if (draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                           uint32_t(depth), RN, true).tok != dtok) ++b_nocast;
            if (pr.tok != etok) ++b_exactw;
            DrawResult pf2 = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                        uint32_t(emitted), uint32_t(depth), FLOOR, false);
            if (pf2.tok != etok) ++b_exactw_floor;
        }
        cout << "T8 NONFLAT_DRAFT vs_dense/" << N << " rn=" << b_rn << " floor=" << b_floor
             << " ceil=" << b_ceil << " nocast=" << b_nocast << "\n";
        cout << "T8 NONFLAT_DRAFT vs_same_weights_exact/" << N << " rn=" << b_exactw
             << " floor=" << b_exactw_floor << "\n";
    }

    // ================= T9: realistic-shaped row, decomposition =================
    {
        vector<float> row(kV);
        for (uint32_t i = 0; i < kV; ++i) row[i] = float(-double(i) * 30.0 / double(kV));
        vector<double> dense;
        hmrt::build_distribution(row.data(), int(kV), 0.7f, 0u, 1.f, dense);
        RowPrep P = prep_row(row.data(), 0.7f);
        const uint64_t step_id = 1, seq_id = 1, emitted = 1, depth = 0, N = 200000;
        uint64_t b_rn = 0, b_floor = 0, b_nocast = 0, b_exactw_rn = 0, b_exactw_floor = 0;
        for (uint64_t seed = 0; seed < N; ++seed) {
            double u = 0.0;
            uint32_t dtok = dense_draw(dense, seed, step_id, uint32_t(seq_id), uint32_t(emitted), 0,
                                       true, uint32_t(depth), &u);
            uint32_t etok = exact_bucket_token(P, u);
            DrawResult pr = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                       uint32_t(emitted), uint32_t(depth), RN, false);
            DrawResult pf = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                       uint32_t(emitted), uint32_t(depth), FLOOR, false);
            DrawResult pn = draw_draft(P, row.data(), seed, step_id, uint32_t(seq_id),
                                       uint32_t(emitted), uint32_t(depth), RN, true);
            if (pr.tok != dtok) ++b_rn;
            if (pf.tok != dtok) ++b_floor;
            if (pn.tok != dtok) ++b_nocast;
            if (pr.tok != etok) ++b_exactw_rn;
            if (pf.tok != etok) ++b_exactw_floor;
        }
        cout << "T9 REALISTIC vs_dense/" << N << " rn=" << b_rn << " floor=" << b_floor
             << " nocast=" << b_nocast << "\n";
        cout << "T9 REALISTIC vs_same_weights_exact/" << N << " rn=" << b_exactw_rn
             << " floor=" << b_exactw_floor << "\n";
        cout << "T9 REALISTIC rates vs_dense rn=" << double(b_rn) / double(N)
             << " floor=" << double(b_floor) / double(N)
             << " vs_same_weights rn=" << double(b_exactw_rn) / double(N)
             << " floor=" << double(b_exactw_floor) / double(N) << "\n";
    }

    // ================= T10: distinguishing controls on the correction =================
    {
        // (a) floor32 and RN must agree whenever the exact target is float-representable.
        uint64_t agree = 0, differ = 0, worse = 0;
        for (uint64_t k = 0; k < 2000000; ++k) {
            double x = double((k * 2654435761ULL) >> 11) * 0x1.0p-53 * 43104.0;
            float rn = apply_round(x, RN), fl = apply_round(x, FLOOR);
            if (bits32(rn) == bits32(fl)) ++agree; else ++differ;
            if (double(rn) > x) ++worse;  // RN rounds up: the direction that can mis-pick
        }
        cout << "T10 rn_equals_floor=" << agree << " differ=" << differ
             << " rn_rounded_up=" << worse << "/2000000\n";
        // (b) floor32 must never exceed the exact target, RN may.
        uint64_t fl_above = 0;
        for (uint64_t k = 0; k < 2000000; ++k) {
            double x = double((k * 2654435761ULL) >> 11) * 0x1.0p-53 * 43104.0;
            if (double(apply_round(x, FLOOR)) > x) ++fl_above;
        }
        cout << "T10 floor_above_exact=" << fl_above << "/2000000 (must be 0)\n";
        assert(fl_above == 0);
        // (c) the floor lemma: for every float b, b > floor32(y) iff b > y.
        uint64_t lemma_bad = 0;
        for (uint64_t k = 0; k < 400000; ++k) {
            double y = double((k * 2246822519ULL) >> 11) * 0x1.0p-53 * 1024.0;
            float fl = apply_round(y, FLOOR);
            for (int d = -4; d <= 4; ++d) {
                float b = fl;
                if (d > 0) for (int i = 0; i < d; ++i) b = nextafterf(b, INFINITY);
                if (d < 0) for (int i = 0; i < -d; ++i) b = nextafterf(b, 0.f);
                if ((b > fl) != (double(b) > y)) ++lemma_bad;
            }
        }
        cout << "T10 floor_lemma_violations=" << lemma_bad << "\n";
    }

    // ================= T11: discriminating control for root cause 2 =================
    // Same hostile FP32-reduction row as T5/T6. If the round-to-nearest cast were the
    // cause, FLOOR and NOCAST would remove the disagreement. They do not: the cause is
    // the FP32 per-thread sum losing shard 0's tail, which shrinks sum_v and therefore
    // shifts every shard-0 boundary. This separates RC1 (cast) from RC2 (sum_v).
    {
        vector<float> row(kV, 0.f);
        for (uint32_t i = 256; i < kV; ++i) row[i] = -17.32868f;
        vector<double> dense;
        hmrt::build_distribution(row.data(), int(kV), 1.f, 0u, 1.f, dense);
        RowPrep P = prep_row(row.data(), 1.f);
        double true_sum = 0.0;
        for (uint32_t i = 0; i < kV; ++i) true_sum += exp(double(row[i]));
        cout << "T11 sum_v=" << hx(P.g.sum_v) << " true=" << hx(true_sum)
             << " rel=" << (P.g.sum_v - true_sum) / true_sum << "\n";
        const uint64_t step_id = 2, seq_id = 1, emitted = 1, r = 3, N = 400000;
        uint64_t b_rn = 0, b_floor = 0, b_ceil = 0, b_nocast = 0;
        int shown = 0;
        for (uint64_t seed = 0; seed < N; ++seed) {
            double u = 0.0;
            uint32_t dtok = dense_draw(dense, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                       uint32_t(r), false, 0, &u);
            DrawResult pr = draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                       uint32_t(r), RN, false);
            if (pr.tok != dtok) {
                ++b_rn;
                if (shown < 3) {
                    DrawResult pf = draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                               uint32_t(r), FLOOR, false);
                    DrawResult pn = draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted),
                                               uint32_t(r), RN, true);
                    cout << "T11 REDUCTION_WITNESS seed=" << seed << " u=" << hx(u) << " owner=" << pr.owner
                         << " exact_target=" << hx(pr.exact_lt) << " lt_rn=" << hex32(pr.lt)
                         << " dense=" << dtok << " prod_rn=" << pr.tok << " prod_floor=" << pf.tok
                         << " prod_nocast=" << pn.tok << "\n";
                    ++shown;
                }
            }
            if (draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted), uint32_t(r), FLOOR, false).tok != dtok) ++b_floor;
            if (draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted), uint32_t(r), CEIL, false).tok != dtok) ++b_ceil;
            if (draw_bonus(P, seed, step_id, uint32_t(seq_id), uint32_t(emitted), uint32_t(r), RN, true).tok != dtok) ++b_nocast;
        }
        cout << "T11 REDUCTION_HOSTILE vs_dense/" << N << " rn=" << b_rn << " floor=" << b_floor
             << " ceil=" << b_ceil << " nocast=" << b_nocast << "\n";
        cout << "T11 control: floor and nocast must NOT drop to zero here (RC2, not RC1)\n";
    }
    cout << "V01_PROBE_DONE\n";
    return 0;
}
