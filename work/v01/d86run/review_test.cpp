// D86 independent hostile review test. Read-only inputs only.
// Uses production scalar functions extracted directly from reference-v8
// (ref_indep.hpp) and a source-faithful CPU simulation of the production
// sharded GPU kernels (runtime_ops.hip / collectives.cpp / forward.cpp / spec.cpp).
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "ref_indep.hpp"

using namespace std;
constexpr int V = 129280;
constexpr uint64_t PHI = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t DOM = 0xD1B54A32D192ED03ULL;
using Row = vector<float>;
using Prob = vector<double>;

static int g_sizes[3];
static uint32_t g_off[3];

static uint64_t mix64_add(uint64_t x) { return mix64(x); } // forward.cpp 496-501

// ---------- production GPU kernel CPU simulation (source-order faithful) ----------
static float warp_sum_shfl(const float in[32]) {
    float v[32];
    memcpy(v, in, sizeof(v));
    for (int o = 16; o; o >>= 1) {
        float old[32];
        memcpy(old, v, sizeof(old));
        for (int i = 0; i < 32; ++i) {
            float src = (i + o < 32) ? old[i + o] : old[i];
            v[i] = old[i] + src;
        }
    }
    return v[0];
}
static float warp_max_shfl(const float in[32]) {
    float v[32];
    memcpy(v, in, sizeof(v));
    for (int o = 16; o; o >>= 1) {
        float old[32];
        memcpy(old, v, sizeof(old));
        for (int i = 0; i < 32; ++i) {
            float src = (i + o < 32) ? old[i + o] : old[i];
            v[i] = fmaxf(old[i], src);
        }
    }
    return v[0];
}
static float block_sum256(const float lane[256]) {
    float sh[8];
    for (int w = 0; w < 8; ++w) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = lane[w * 32 + l];
        sh[w] = warp_sum_shfl(t);
    }
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = i < 8 ? sh[i] : 0.f;
    return warp_sum_shfl(t);
}
static float block_max256(const float lane[256]) {
    float sh[8];
    for (int w = 0; w < 8; ++w) {
        float t[32];
        for (int l = 0; l < 32; ++l) t[l] = lane[w * 32 + l];
        sh[w] = warp_max_shfl(t);
    }
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = i < 8 ? sh[i] : -INFINITY;
    return warp_max_shfl(t);
}
struct Stats {
    float mx, sum;
};
// k_logits_softmax_stats / k_logits_verify_stats (runtime_ops.hip 1717-1799)
static Stats stats_kernel(const float *row, int n, float inv_t) {
    float mlane[256];
    for (int tid = 0; tid < 256; ++tid) {
        float lm = -INFINITY;
        for (int c = tid; c < n; c += 256) {
            float v = row[c] * inv_t;
            if (v > lm) lm = v;
        }
        mlane[tid] = lm;
    }
    float m = block_max256(mlane);
    float sum = 0.f;
    if (isfinite(m)) {
        float lane[256]{};
        for (int tid = 0; tid < 256; ++tid) {
            float s = 0.f;
            for (int c = tid; c < n; c += 256) s += expf(row[c] * inv_t - m);
            lane[tid] = s;
        }
        sum = block_sum256(lane);
    }
    return {m, sum};
}
struct Globals {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3] = {0, 0, 0};
    float local_max[3] = {0, 0, 0};
    float local_sum[3] = {0, 0, 0};
};
// collectives.cpp 928-954
static bool combine_stats(const float lm[3], const float ls[3], Globals &g) {
    float gmax = -INFINITY;
    for (int r = 0; r < 3; ++r) {
        if (isnan(lm[r]) || (isinf(lm[r]) && lm[r] > 0.f)) return false;
        if (!isfinite(ls[r]) || ls[r] < 0.f) return false;
        g.local_max[r] = lm[r];
        g.local_sum[r] = ls[r];
        if (lm[r] > gmax) gmax = lm[r];
    }
    if (!isfinite(gmax)) return false;
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        double wr = (ls[r] > 0.f && isfinite(lm[r]))
                        ? double(ls[r]) * exp(double(lm[r]) - double(gmax))
                        : 0.0;
        g.w[r] = wr;
        total += wr;
    }
    if (!(total > 0.0) || !isfinite(total)) return false;
    g.max_v = gmax;
    g.sum_v = total;
    return true;
}
static Globals stats_global(const Row &row, float inv_t) {
    float lm[3], ls[3];
    for (int r = 0; r < 3; ++r) {
        Stats s = stats_kernel(row.data() + g_off[r], g_sizes[r], inv_t);
        lm[r] = s.mx;
        ls[r] = s.sum;
    }
    Globals g;
    bool ok = combine_stats(lm, ls, g);
    assert(ok);
    return g;
}
// collectives.cpp 956-978
static void select_owner(const double w[3], const float local_sum[3], double u_unit,
                         int &owner, float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) {
                owner = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        rem = w[owner];
    }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = float(frac * double(local_sum[owner]));
}
// Generic exact replay of k_logits_sample_shard / k_logits_sample_residual
// given fixed positive weights on one shard (precomputed exactly as kernel
// computes them). Matches runtime_ops.hip 1800-1873 / 1893-1975.
struct PrecompSampler {
    struct Tile {
        float warp_sums[8];
        float tile_total;
        float inc[256];
        bool pos[256];
    };
    int n;
    uint32_t col_off;
    vector<Tile> tiles;
    uint32_t last_pos_all = UINT32_MAX;
    PrecompSampler(const float *weights, int n_, uint32_t off) : n(n_), col_off(off) {
        float running_sum = 0.f;
        for (uint32_t base = 0; base < uint32_t(n); base += 256) {
            Tile tl{};
            float w[256], scan[256];
            for (uint32_t t = 0; t < 256; ++t) {
                uint32_t c = base + t;
                w[t] = (c < uint32_t(n)) ? weights[c] : 0.f;
                tl.pos[t] = (c < uint32_t(n) && w[t] > 0.f);
            }
            for (int warp = 0; warp < 8; ++warp) {
                float s[32];
                for (int l = 0; l < 32; ++l) s[l] = w[warp * 32 + l];
                for (int o = 1; o < 32; o <<= 1) {
                    float old[32];
                    memcpy(old, s, sizeof(old));
                    for (int l = 0; l < 32; ++l)
                        s[l] = (l >= o) ? (old[l] + old[l - o]) : old[l];
                }
                for (int l = 0; l < 32; ++l) scan[warp * 32 + l] = s[l];
            }
            for (int k = 0; k < 8; ++k) {
                tl.warp_sums[k] = scan[k * 32 + 31];
                uint32_t lp = UINT32_MAX;
                for (int l = 0; l < 32; ++l) {
                    uint32_t c = base + uint32_t(k * 32 + l);
                    if (c < uint32_t(n) && w[k * 32 + l] > 0.f) lp = c;
                }
                if (lp != UINT32_MAX) last_pos_all = lp;
            }
            float tile_total = 0.f;
            for (int k = 0; k < 8; ++k) tile_total += tl.warp_sums[k];
            tl.tile_total = tile_total;
            for (int k = 0; k < 8; ++k) {
                float warp_off = running_sum;
                for (int j = 0; j < k; ++j) warp_off += tl.warp_sums[j];
                for (int l = 0; l < 32; ++l) {
                    uint32_t t = uint32_t(k * 32 + l);
                    tl.inc[t] = warp_off + scan[t];
                }
            }
            tiles.push_back(tl);
            running_sum += tile_total;
        }
    }
    uint32_t sample(float local_target) const {
        float running = 0.f;
        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const Tile &tl = tiles[ti];
            if (running + tl.tile_total > local_target) {
                for (int k = 0; k < 8; ++k)
                    for (int l = 0; l < 32; ++l) {
                        uint32_t t = uint32_t(k * 32 + l);
                        if (tl.pos[t] && tl.inc[t] > local_target)
                            return col_off + uint32_t(ti) * 256u + t;
                    }
            }
            running += tl.tile_total;
        }
        uint32_t idx = last_pos_all < uint32_t(n) ? last_pos_all : 0u;
        return col_off + idx;
    }
};
// k_logits_sample_shard direct kernel replay (runtime_ops.hip 1800-1873)
static uint32_t sample_shard_kernel(const float *row, int n, uint32_t col_off, float inv_t,
                                    float local_max, float local_target, float *out_logit = nullptr) {
    vector<float> w(n);
    for (int c = 0; c < n; ++c) w[c] = expf(row[c] * inv_t - local_max);
    PrecompSampler ps(w.data(), n, col_off);
    uint32_t tok = ps.sample(local_target);
    if (out_logit) {
        uint32_t li = tok - col_off;
        *out_logit = row[li < uint32_t(n) ? li : 0u];
    }
    return tok;
}
// k_logits_residual_sum (runtime_ops.hip 1874-1892)
static float residual_weight_kernel(const float *prow, const float *qrow, float inv_t_p,
                                    float max_p, float inv_z_p, float inv_t_q, float max_q,
                                    float inv_z_q, int c) {
    float pc = expf(prow[c] * inv_t_p - max_p) * inv_z_p;
    float qc = expf(qrow[c] * inv_t_q - max_q) * inv_z_q;
    return fmaxf(pc - qc, 0.f);
}
static float residual_sum_kernel(const float *prow, const float *qrow, int n, float inv_t_p,
                                 float max_p, float inv_z_p, float inv_t_q, float max_q,
                                 float inv_z_q) {
    float lane[256]{};
    for (int tid = 0; tid < 256; ++tid) {
        float sum = 0.f;
        for (int c = tid; c < n; c += 256)
            sum += residual_weight_kernel(prow, qrow, inv_t_p, max_p, inv_z_p, inv_t_q, max_q,
                                          inv_z_q, c);
        lane[tid] = sum;
    }
    return block_sum256(lane);
}
static uint32_t sample_residual_kernel_direct(const Row &p, const Row &q, int r, float inv_t_p,
                                              float max_p, float inv_z_p, float inv_t_q,
                                              float max_q, float inv_z_q, float local_target) {
    int n = g_sizes[r];
    vector<float> w(n);
    for (int c = 0; c < n; ++c)
        w[c] = residual_weight_kernel(p.data() + g_off[r], q.data() + g_off[r], inv_t_p, max_p,
                                      inv_z_p, inv_t_q, max_q, inv_z_q, c);
    PrecompSampler ps(w.data(), n, g_off[r]);
    return ps.sample(local_target);
}

// Production draft_sample_sharded_depth for one stream/depth (spec.cpp 68-186).
struct DraftProdResult {
    uint32_t token;
    double u;
    int owner;
    float local_target;
    double qd;
};
static DraftProdResult prod_draft(const Row &row, float temperature, uint64_t seed,
                                  uint64_t step_id, uint32_t seq_id, uint32_t emitted,
                                  uint32_t depth) {
    float inv_t = 1.f / std::max(temperature, 1e-5f); // spec_inv_temp
    Globals g = stats_global(row, inv_t);
    uint64_t seed_in = seed ^ (step_id * PHI) ^ (uint64_t(seq_id) << 32) ^
                       (uint64_t(emitted) * 131u + 1000u + depth);
    Rng rng(draft::mix64(seed_in));
    double u = rng.uniform01();
    int owner = 0;
    float local_target = 0.f;
    select_owner(g.w, g.local_sum, u, owner, local_target);
    float out_logit = 0.f;
    uint32_t tok = sample_shard_kernel(row.data() + g_off[owner], g_sizes[owner],
                                       g_off[owner], inv_t, g.local_max[owner], local_target,
                                       &out_logit);
    double qd = isfinite(out_logit)
                    ? exp(double(out_logit) * double(inv_t) - double(g.max_v)) / g.sum_v
                    : 0.0;
    return {tok, u, owner, local_target, qd};
}
// Production verify_sharded_unfiltered_batch bonus row (forward.cpp 2493-2536,2679-2725).
struct BonusProdResult {
    uint32_t token;
    double u;
    int owner;
    float local_target;
};
static BonusProdResult prod_bonus(const Row &row, float temperature, uint64_t seed,
                                  uint64_t step_id, uint32_t seq_id, uint32_t emitted,
                                  uint32_t r) {
    float inv_t_p = 1.f / std::max(temperature, 1e-5f);
    Globals g = stats_global(row, inv_t_p);
    Rng vrng(mix64_add(seed ^ (step_id * PHI) ^ (uint64_t(seq_id) << 32) ^
                       uint64_t(emitted + r) ^ DOM));
    double u = vrng.uniform01();
    int owner = 0;
    float local_target = 0.f;
    select_owner(g.w, g.local_sum, u, owner, local_target);
    uint32_t tok = sample_shard_kernel(row.data() + g_off[owner], g_sizes[owner], g_off[owner],
                                       inv_t_p, g.local_max[owner], local_target);
    return {tok, u, owner, local_target};
}

// Independent scalar build_distribution full branch (production math.cpp 428-465).
static void scalar_full_build(const Row &row, float temperature, Prob &probs) {
    int n = int(row.size());
    probs.assign(size_t(n), 0.0);
    double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(row[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        double v = double(row[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double w = std::exp(double(row[i]) * inv_t - maxv);
        probs[size_t(i)] = w;
        sum += w;
    }
    if (!(sum > 0.0)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (double(row[i]) * inv_t > double(row[best]) * inv_t) best = i;
        probs.assign(size_t(n), 0.0);
        probs[size_t(best)] = 1.0;
        return;
    }
    double inv_sum = 1.0 / sum;
    for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
}
static double prob_total(const Prob &probs) {
    double total = 0.0;
    for (double p : probs) total += p;
    return total;
}
static uint32_t sample_from_u(const Prob &probs, double total, double u_unit) {
    if (!(total > 0.0)) return 0;
    double u = u_unit * total, acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

// Candidate Shards ideal binary64 model (a77/test.cpp) for hostile audit.
struct CShards {
    array<Prob, 3> local;
    explicit CShards() {
        for (int r = 0; r < 3; ++r) local[r].resize(g_sizes[r]);
    }
    double fold(array<double, 3> &starts) const {
        double state = 0;
        for (int r = 0; r < 3; ++r) {
            starts[r] = state;
            for (double x : local[r]) state += x;
        }
        return state;
    }
    int ordered(double u, const array<double, 3> &starts, double total) const {
        double cut = u * total;
        int id = 0, hit = -1, last = -1;
        for (int r = 0; r < 3; ++r) {
            double prefix = starts[r];
            for (double x : local[r]) {
                if (x > 0) last = id;
                double prev = prefix;
                prefix += x;
                if (prev <= cut && cut < prefix) {
                    assert(hit < 0);
                    hit = id;
                }
                ++id;
            }
        }
        return hit >= 0 ? hit : last;
    }
    int cert_at(double u, double &max_boundary_err) const {
        array<double, 3> before;
        double sum = 0;
        for (int r = 0; r < 3; ++r) {
            before[r] = sum;
            sum += accumulate(local[r].begin(), local[r].end(), 0.);
        }
        // sequential boundaries for error report
        double seq = 0.0;
        for (int r = 0; r < 3; ++r) {
            double gpref = 0.0;
            for (double x : local[r]) {
                seq += x;
                gpref += x;
                double d = fabs((before[r] + gpref) - seq);
                if (d > max_boundary_err) max_boundary_err = d;
            }
        }
        if (!(sum > 0 && isfinite(sum))) return -2;
        if (sum > 2) return -1;
        const double cut = u * sum, guard = 0x1p-29;
        int id = 0, hit = -1;
        for (int r = 0; r < 3; ++r) {
            double prefix = 0;
            for (double x : local[r]) {
                double prev = before[r] + prefix;
                prefix += x;
                double curr = before[r] + prefix;
                if (x > 0 && prev + guard <= cut && curr - guard > cut) {
                    assert(hit < 0);
                    hit = id;
                }
                ++id;
            }
        }
        return hit;
    }
};

int main() {
    cout << setprecision(17);
    split32_extents(V, g_sizes);
    g_off[0] = 0;
    g_off[1] = uint32_t(g_sizes[0]);
    g_off[2] = uint32_t(g_sizes[0] + g_sizes[1]);
    cout << "shards=" << g_sizes[0] << "," << g_sizes[1] << "," << g_sizes[2]
         << " offsets=" << g_off[0] << "," << g_off[1] << "," << g_off[2] << "\n";

    // 1. Extracted reference vs independent scalar full-support build on full-size rows.
    {
        Row r1(V, 0.f);
        for (int i = 0; i < V; ++i) r1[i] = float((i % 4099) - 2049) / 128.f;
        Row r2(V, -1000.f);
        r2[13] = 9.5f;
        r2[g_off[1] + 777] = 10.2f;
        r2[g_off[2] + 40000] = 9.8f;
        r2[17] = 14.2f;
        for (auto *row : {&r1, &r2}) {
            for (float t : {1.0f, 0.7f, 1e-8f}) {
                Prob a, b;
                build_distribution(row->data(), V, t, 0u, 1.f, a);
                scalar_full_build(*row, t, b);
                bool same = a.size() == b.size() &&
                            memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
                cout << "ref_vs_scalar_full t=" << t << " equal=" << same << "\n";
                assert(same);
            }
        }
        auto brute = [](const Row &row, float t, uint32_t tk, float tp) {
            int n = int(row.size());
            double inv_t = 1.0 / double(std::max(t, 1e-5f));
            vector<int> ord(n);
            iota(ord.begin(), ord.end(), 0);
            sort(ord.begin(), ord.end(), [&](int x, int y) {
                double kx = double(row[x]) * inv_t, ky = double(row[y]) * inv_t;
                return kx != ky ? kx > ky : x < y;
            });
            int keep = (tk > 0 && int(tk) < n) ? int(tk) : n;
            double maxv = double(row[ord[0]]) * inv_t;
            if (tp > 0.f && tp < 1.f) {
                double s = 0.0;
                vector<double> e(keep);
                for (int i = 0; i < keep; ++i)
                    s += (e[i] = exp(double(row[ord[i]]) * inv_t - maxv));
                double cum = 0.0, need = double(tp) * s;
                for (int i = 0; i < keep; ++i) {
                    cum += e[i];
                    if (cum >= need) { keep = i + 1; break; }
                }
            }
            vector<double> out(n, 0.0);
            double s = 0.0;
            for (int i = 0; i < keep; ++i) {
                double w = exp(double(row[ord[i]]) * inv_t - maxv);
                out[ord[i]] = w;
                s += w;
            }
            for (double &p : out) p /= s;
            return out;
        };
        for (auto cfg : {array<double, 3>{1.0, 0.0, 1.0}, array<double, 3>{0.6, 40.0, 0.95},
                         array<double, 3>{1.0, 40.0, 1.0}}) {
            Prob a, b;
            build_distribution(r2.data(), V, float(cfg[0]), uint32_t(cfg[1]), float(cfg[2]), a);
            b = brute(r2, float(cfg[0]), uint32_t(cfg[1]), float(cfg[2]));
            double md = 0.0;
            for (int i = 0; i < V; ++i) md = max(md, fabs(a[i] - b[i]));
            cout << "ref_hotset_vs_brute t=" << cfg[0] << " k=" << cfg[1] << " p=" << cfg[2]
                 << " maxdiff=" << md << "\n";
            assert(md < 1e-12);
        }
    }

    // 2. Flat full-support draft draw: production float sharded vs scalar.
    {
        Row flat(V, 0.f);
        Prob dense;
        build_distribution(flat.data(), V, 1.f, 0u, 1.f, dense);
        double dense_total = prob_total(dense);
        Globals g = stats_global(flat, 1.f);
        vector<PrecompSampler> pre;
        for (int r = 0; r < 3; ++r) {
            vector<float> w(g_sizes[r]);
            for (int i = 0; i < g_sizes[r]; ++i) w[i] = 1.f; // expf(0)
            pre.push_back(PrecompSampler(w.data(), g_sizes[r], g_off[r]));
        }
        bool found = false;
        for (uint64_t seed = 0; seed < 200000 && !found; ++seed) {
            Rng sr(draft::mix64(seed ^ PHI ^ (uint64_t(1) << 32) ^ (131u + 1000u)));
            double u = sr.uniform01();
            uint32_t dtok = sample_from_u(dense, dense_total, u);
            int owner = 0;
            float lt = 0.f;
            select_owner(g.w, g.local_sum, u, owner, lt);
            uint32_t ptok = pre[owner].sample(lt);
            if (dtok != ptok) {
                Rng sr2(draft::mix64(seed ^ PHI ^ (uint64_t(1) << 32) ^ (131u + 1000u)));
                uint32_t dcheck = sample_distribution(dense, sr2);
                DraftProdResult pr = prod_draft(flat, 1.f, seed, 1, 1, 1, 0);
                if (dcheck != pr.token) {
                    cout << "FLAT_DRAFT_MISMATCH seed=" << seed << " u=" << hexfloat << u
                         << " dense_tok=" << dcheck << " prod_tok=" << pr.token
                         << " owner=" << pr.owner << " local_target=" << pr.local_target
                         << defaultfloat << " qd=" << pr.qd << "\n";
                    found = true;
                }
            }
        }
        assert(found);
    }

    // 3. Bonus draw (verify row 3) flat full-support mismatch.
    {
        Row flat(V, 0.f);
        Prob dense;
        build_distribution(flat.data(), V, 1.f, 0u, 1.f, dense);
        double dense_total = prob_total(dense);
        Globals g = stats_global(flat, 1.f);
        vector<PrecompSampler> pre;
        for (int r = 0; r < 3; ++r) {
            vector<float> w(g_sizes[r], 1.f);
            pre.push_back(PrecompSampler(w.data(), g_sizes[r], g_off[r]));
        }
        bool found = false;
        const uint64_t step_id = 2, seq_id = 1, emitted = 1, r = 3;
        for (uint64_t seed = 0; seed < 200000 && !found; ++seed) {
            Rng sr(mix64_add(seed ^ (step_id * PHI) ^ (uint64_t(seq_id) << 32) ^
                             uint64_t(emitted + r) ^ DOM));
            double u = sr.uniform01();
            uint32_t dtok = sample_from_u(dense, dense_total, u);
            int owner = 0;
            float lt = 0.f;
            select_owner(g.w, g.local_sum, u, owner, lt);
            uint32_t ptok = pre[owner].sample(lt);
            if (dtok != ptok) {
                Rng sr2(mix64_add(seed ^ (step_id * PHI) ^ (uint64_t(seq_id) << 32) ^
                                  uint64_t(emitted + r) ^ DOM));
                uint32_t dcheck = sample_distribution(dense, sr2);
                BonusProdResult pr = prod_bonus(flat, 1.f, seed, step_id, seq_id, emitted, r);
                if (dcheck != pr.token) {
                    cout << "FLAT_BONUS_MISMATCH seed=" << seed << " u=" << hexfloat << u
                         << " dense_tok=" << dcheck << " prod_tok=" << pr.token
                         << " owner=" << pr.owner << " local_target=" << pr.local_target
                         << defaultfloat << "\n";
                    found = true;
                }
            }
        }
        assert(found);
    }

    // 4. Full-size 256-thread float reduction hostile row: 256 big tokens
    //    (one per thread's first element) + tiny mass ~2^-25 lost in float
    //    per-thread sums. expf(0)=1; tiny < half-ulp(1) robust to expf ULP.
    {
        Row row(V, 0.f);
        const float L = 17.32868f;
        for (int i = 0; i < V; ++i) row[i] = (i < 256) ? 0.f : -L;
        float tiny = expf(-L);
        cout << "host_expf_tiny=" << tiny << " half_ulp_1=" << 0x1p-24 << "\n";
        assert(tiny > 0.f && tiny < 0x1p-24);
        Prob dense;
        build_distribution(row.data(), V, 1.f, 0u, 1.f, dense);
        double dense_total = prob_total(dense);
        Globals g = stats_global(row, 1.f);
        double true_sum = 0.0;
        for (int i = 0; i < V; ++i) true_sum += exp(double(row[i]));
        cout << "hostile_reduction local_sum=[" << g.local_sum[0] << "," << g.local_sum[1]
             << "," << g.local_sum[2] << "] sum_v=" << g.sum_v
             << " true_double_sum=" << true_sum
             << " rel_err=" << (true_sum - g.sum_v) / true_sum << "\n";
        assert(g.local_sum[0] == 256.f);
        vector<PrecompSampler> pre;
        for (int r = 0; r < 3; ++r) {
            vector<float> w(g_sizes[r]);
            for (int i = 0; i < g_sizes[r]; ++i) {
                int c = int(g_off[r]) + i;
                w[i] = expf(row[c] * 1.f - g.local_max[r]);
            }
            pre.push_back(PrecompSampler(w.data(), g_sizes[r], g_off[r]));
        }
        bool found = false;
        const uint64_t step_id = 2, seq_id = 1, emitted = 1, r = 3;
        for (uint64_t seed = 0; seed < 200000 && !found; ++seed) {
            Rng sr(mix64_add(seed ^ (step_id * PHI) ^ (uint64_t(seq_id) << 32) ^
                             uint64_t(emitted + r) ^ DOM));
            double u = sr.uniform01();
            uint32_t dtok = sample_from_u(dense, dense_total, u);
            int owner = 0;
            float lt = 0.f;
            select_owner(g.w, g.local_sum, u, owner, lt);
            uint32_t ptok = pre[owner].sample(lt);
            if (dtok != ptok) {
                Rng sr2(mix64_add(seed ^ (step_id * PHI) ^ (uint64_t(seq_id) << 32) ^
                                  uint64_t(emitted + r) ^ DOM));
                uint32_t dcheck = sample_distribution(dense, sr2);
                BonusProdResult pr = prod_bonus(row, 1.f, seed, step_id, seq_id, emitted, r);
                if (dcheck != pr.token) {
                    cout << "REDUCTION_HOSTILE_MISMATCH seed=" << seed << " u=" << hexfloat << u
                         << " dense_tok=" << dcheck << " prod_tok=" << pr.token
                         << " owner=" << pr.owner << " local_target=" << pr.local_target
                         << defaultfloat << "\n";
                    found = true;
                }
            }
        }
        assert(found);
    }

    // 5. Residual correction: p uniform on A, q uniform on disjoint B
    //    (|A|=|B|=8192; weights 2^-13 exact; expf(0)=1, expf(-1000)=0).
    {
        Row p(V, -1000.f), q(V, -1000.f);
        vector<uint32_t> A, B;
        for (int i = 0; i < 8192; ++i) {
            uint32_t a = uint32_t(i) * 15u;
            uint32_t b = a + 7u;
            A.push_back(a);
            B.push_back(b);
            p[a] = 0.f;
            q[b] = 0.f;
        }
        Prob p_dense, q_dense;
        build_distribution(p.data(), V, 1.f, 0u, 1.f, p_dense);
        build_distribution(q.data(), V, 1.f, 0u, 1.f, q_dense);
        Prob residual(V);
        double z = 0.0;
        for (int t = 0; t < V; ++t) {
            double rv = p_dense[t] > q_dense[t] ? p_dense[t] - q_dense[t] : 0.0;
            residual[t] = rv;
            z += rv;
        }
        double res_total = prob_total(residual);
        cout << "residual_AB z=" << z << " res_total=" << res_total
             << " p_A0=" << hexfloat << p_dense[A[0]] << defaultfloat << "\n";
        assert(z == 1.0);
        Globals gp = stats_global(p, 1.f), gq = stats_global(q, 1.f);
        float inv_z_p = float(1.0 / gp.sum_v), inv_z_q = float(1.0 / gq.sum_v);
        float r_sums[3];
        for (int r = 0; r < 3; ++r)
            r_sums[r] = residual_sum_kernel(p.data() + g_off[r], q.data() + g_off[r], g_sizes[r],
                                            1.f, gp.max_v, inv_z_p, 1.f, gq.max_v, inv_z_q);
        double rw[3] = {double(r_sums[0]), double(r_sums[1]), double(r_sums[2])};
        cout << "residual_AB r_sums=[" << r_sums[0] << "," << r_sums[1] << "," << r_sums[2]
             << "] total=" << (rw[0] + rw[1] + rw[2]) << "\n";
        assert(rw[0] + rw[1] + rw[2] > 0.0);
        // Exact per-shard residual weights as kernel computes them.
        vector<PrecompSampler> pre;
        for (int r = 0; r < 3; ++r) {
            vector<float> w(g_sizes[r]);
            for (int c = 0; c < g_sizes[r]; ++c)
                w[c] = residual_weight_kernel(p.data() + g_off[r], q.data() + g_off[r],
                                              1.f, gp.max_v, inv_z_p, 1.f,
                                              gq.max_v, inv_z_q, c);
            pre.push_back(PrecompSampler(w.data(), g_sizes[r], g_off[r]));
        }
        bool found = false;
        for (uint64_t seed = 0; seed < 500000 && !found; ++seed) {
            Rng rng(seed);
            (void)rng.uniform01(); // acceptance draw
            double u_res = rng.uniform01();
            uint32_t dtok = sample_from_u(residual, res_total, u_res);
            int owner = 0;
            float lt = 0.f;
            select_owner(rw, r_sums, u_res, owner, lt);
            uint32_t ptok = pre[owner].sample(lt);
            if (dtok != ptok) {
                Rng dr(seed);
                (void)dr.uniform01();
                uint32_t dcheck = sample_distribution(residual, dr);
                Rng prrng(seed);
                (void)prrng.uniform01();
                double u2 = prrng.uniform01();
                int ow2 = 0;
                float lt2 = 0.f;
                select_owner(rw, r_sums, u2, ow2, lt2);
                uint32_t pcheck = sample_residual_kernel_direct(p, q, ow2, 1.f, gp.max_v, inv_z_p,
                                                                1.f, gq.max_v, inv_z_q, lt2);
                if (dcheck != pcheck) {
                    cout << "RESIDUAL_AB_MISMATCH seed=" << seed << " u_res=" << hexfloat << u2
                         << " dense_tok=" << dcheck << " prod_tok=" << pcheck
                         << " owner=" << ow2 << " local_target=" << lt2 << defaultfloat << "\n";
                    found = true;
                }
            }
        }
        assert(found);
    }

    // 5b. Speculative acceptance flip: production p_d/q_d use float sharded
    //     normalization (sum_v lost shard-0 tiny mass) while dense scalar uses
    //     double build_distribution. Two hostile rows L25/L26 give ~5e-6 ratio
    //     shift; same seed, draft token equal, accept decision flips.
    {
        Row qrow(V, 0.f), prow(V, 0.f);
        const float L25 = 17.32868f, L26 = 18.021827f;
        for (int i = 0; i < V; ++i) {
            if (i >= 256) {
                qrow[i] = -L26;
                prow[i] = -L25;
            }
        }
        float tq = expf(-L26);
        cout << "accept_host_expf_L26=" << tq << " half_ulp_1=" << 0x1p-24 << "\n";
        assert(tq > 0.f && tq < 0x1p-24);
        Prob qdense, pdense;
        build_distribution(qrow.data(), V, 1.f, 0u, 1.f, qdense);
        build_distribution(prow.data(), V, 1.f, 0u, 1.f, pdense);
        double qtotal = prob_total(qdense);
        Globals gq = stats_global(qrow, 1.f), gp = stats_global(prow, 1.f);
        cout << "accept_stats q_sum_v=" << gq.sum_v << " p_sum_v=" << gp.sum_v
             << " q_sum_true=" << (1.0 / qdense[0]) << " p_sum_true=" << (1.0 / pdense[0]) << "\n";
        vector<PrecompSampler> preq, prep;
        for (int r = 0; r < 3; ++r) {
            vector<float> wq(g_sizes[r]), wp(g_sizes[r]);
            for (int i = 0; i < g_sizes[r]; ++i) {
                int c = int(g_off[r]) + i;
                wq[i] = expf(qrow[c] * 1.f - gq.local_max[r]);
                wp[i] = expf(prow[c] * 1.f - gp.local_max[r]);
            }
            preq.push_back(PrecompSampler(wq.data(), g_sizes[r], g_off[r]));
            prep.push_back(PrecompSampler(wp.data(), g_sizes[r], g_off[r]));
        }
        bool found = false;
        for (uint64_t seed = 0; seed < 2000000 && !found; ++seed) {
            const uint64_t d_step = 1, v_step = 2, seq_id = 1, emitted = 1, depth = 0, r = 0;
            Rng dr(draft::mix64(seed ^ (d_step * PHI) ^ (uint64_t(seq_id) << 32) ^
                                (uint64_t(emitted) * 131u + 1000u + depth)));
            double ud = dr.uniform01();
            uint32_t d_dense = sample_from_u(qdense, qtotal, ud);
            int own_q = 0;
            float lt_q = 0.f;
            select_owner(gq.w, gq.local_sum, ud, own_q, lt_q);
            uint32_t d_prod = preq[own_q].sample(lt_q);
            if (d_dense != d_prod || d_dense >= 256) continue;
            uint32_t d = d_dense;
            double qd_scalar = qdense[d];
            double qd_prod = 1.0 / gq.sum_v;
            double pd_scalar = pdense[d];
            double pd_prod = 1.0 / gp.sum_v;
            Rng vr(mix64_add(seed ^ (v_step * PHI) ^ (uint64_t(seq_id) << 32) ^
                             uint64_t(emitted + r) ^ DOM));
            double uv = vr.uniform01();
            bool acc_dense = uv * qd_scalar < pd_scalar;
            bool acc_prod = uv * qd_prod < pd_prod;
            if (acc_dense != acc_prod) {
                cout << "ACCEPT_FLIP seed=" << seed << " token=" << d << " u=" << hexfloat << uv
                     << " dense_accept=" << acc_dense << " prod_accept=" << acc_prod
                     << " dense_ratio=" << (pd_scalar / qd_scalar)
                     << " prod_ratio=" << (pd_prod / qd_prod) << defaultfloat << "\n";
                found = true;
            }
        }
        assert(found);
    }

    // 6. Underflow residual: scalar residual is tiny positive double mass
    //    exp(-120)=7.67e-53; production float residual sum is exactly 0 ->
    //    CPU dense fallback (all-gather) at forward.cpp 2584-2609/2639-2674.
    {
        Row p(V, -1000.f), q(V, -1000.f);
        const int T = 43210;
        p[0] = 0.f;
        q[0] = 0.f;
        p[T] = -120.f;
        q[T] = -1000.f;
        Prob p_dense, q_dense;
        build_distribution(p.data(), V, 1.f, 0u, 1.f, p_dense);
        build_distribution(q.data(), V, 1.f, 0u, 1.f, q_dense);
        double z = 0.0, rvT = 0.0;
        Prob residual(V, 0.0);
        for (int t = 0; t < V; ++t) {
            double rv = p_dense[t] > q_dense[t] ? p_dense[t] - q_dense[t] : 0.0;
            residual[t] = rv;
            z += rv;
            if (t == T) rvT = rv;
        }
        Globals gp = stats_global(p, 1.f), gq = stats_global(q, 1.f);
        float inv_z_p = float(1.0 / gp.sum_v), inv_z_q = float(1.0 / gq.sum_v);
        float r_sums[3];
        for (int r = 0; r < 3; ++r)
            r_sums[r] = residual_sum_kernel(p.data() + g_off[r], q.data() + g_off[r], g_sizes[r],
                                            1.f, gp.max_v, inv_z_p, 1.f, gq.max_v, inv_z_q);
        double total = double(r_sums[0]) + double(r_sums[1]) + double(r_sums[2]);
        cout << "UNDERFLOW_RESIDUAL scalar_z=" << z << " scalar_residual_T=" << rvT
             << " prod_r_sums=[" << r_sums[0] << "," << r_sums[1] << "," << r_sums[2]
             << "] total=" << total << " => " << (total > 0 ? "GPU" : "CPU_FALLBACK_GATHER")
             << "\n";
        assert(z > 0.0 && total == 0.0);
        Rng rng(99);
        uint32_t tok = sample_distribution(residual, rng);
        cout << "UNDERFLOW_RESIDUAL scalar_token=" << tok << " (T=" << T << ")\n";
        assert(tok == uint32_t(T));
    }

    // 7. Candidate ideal binary64 certificate guard audit on hostile vectors.
    {
        mt19937_64 gen(0x5eed);
        double max_err = 0.0;
        long hits = 0, checks = 0;
        for (int trial = 0; trial < 60; ++trial) {
            CShards cs;
            vector<double> pool(V);
            if (trial == 0) fill(pool.begin(), pool.end(), 2.0 / V);
            else if (trial == 1) {
                for (int i = 0; i < V; ++i) pool[i] = (i & 1) ? 0x1p-60 : 0x1p-53;
            } else if (trial == 2) {
                for (int i = 0; i < V; ++i) pool[i] = (i < 256) ? 1.0 / 256.0 : 0x1p-60;
            } else if (trial < 12) {
                for (int i = 0; i < V; ++i) {
                    int e = int(gen() % 80) - 60;
                    pool[i] = ldexp(1.0 + double(gen() % 1024) / 1024.0, e);
                }
                double s = accumulate(pool.begin(), pool.end(), 0.0);
                double scale = 1.9 / s;
                for (double &x : pool) x *= scale;
            } else if (trial < 20) {
                // subnormal-heavy mixture
                for (int i = 0; i < V; ++i) pool[i] = double(gen() % 1000) * 0x1p-1074;
            } else {
                for (int i = 0; i < V; ++i) {
                    double r = double(gen() % 1000000) / 1000000.0;
                    pool[i] = (r < 0.999) ? r * 1e-6 : r;
                }
                double s = accumulate(pool.begin(), pool.end(), 0.0);
                double scale = ((trial & 1) ? 1.9 : 1.0) / s;
                for (double &x : pool) x *= scale;
            }
            for (int r = 0; r < 3; ++r)
                copy(pool.begin() + g_off[r], pool.begin() + g_off[r] + g_sizes[r],
                     cs.local[r].begin());
            array<double, 3> starts;
            double total = cs.fold(starts);
            for (int k = 0; k < 40; ++k) {
                double u = (double(gen() % 1000000) + 0.5) / 1000000.0;
                int ord = cs.ordered(u, starts, total);
                int hit = cs.cert_at(u, max_err);
                ++checks;
                if (hit >= 0) {
                    ++hits;
                    assert(hit == ord);
                }
            }
            // fixed edge u values
            for (double u : {0.0, nextafter(1.0, 0.0), 0.5, 0.25}) {
                int ord = cs.ordered(u, starts, total);
                int hit = cs.cert_at(u, max_err);
                ++checks;
                if (hit >= 0) {
                    ++hits;
                    assert(hit == ord);
                }
            }
        }
        cout << "CERT_GUARD max_grouped_vs_seq_boundary_err=" << max_err
             << " guard=" << 0x1p-29 << " ratio=" << (max_err / 0x1p-29)
             << " checks=" << checks << " hits=" << hits << "\n";
        assert(max_err < 0x1p-29);
    }

    cout << "REVIEW_TEST_OK\n";
    return 0;
}
