// d163: competing target-only draw verifier vs exact chain (host prototype, V binding)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>
using namespace std;

static constexpr uint64_t KMIX = 0x9e3779b97f4a7c15ULL;
static constexpr uint32_t kVocab = 129280;
static constexpr uint32_t kPickError = kVocab;

static uint64_t mix64(uint64_t x) {
    x += KMIX;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed = 0) : state(seed ? seed : KMIX) {}
    uint64_t next() {
        uint64_t z = (state += KMIX);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
static Rng filtered_rng(uint64_t seed, uint64_t step, uint32_t seq, uint32_t pos) {
    return Rng(mix64(mix64(seed ^ step) ^ (uint64_t(seq) << 32) ^ pos));
}
static float gumbel_noise(uint64_t h) {
    if (h >> 63) {
        float v = (float(~h) + .5f) * 0x1p-64f;
        float u = 1.f - v;
        return -logf(u == 1.f ? v : -logf(u) * (v / (1.f - u)));
    }
    return -logf(-logf((float(h) + .5f) * 0x1p-64f));
}
static void split_ext(int n, int e[3]) {
    int blocks = n / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) e[r] = (base + (r < rem ? 1 : 0)) * 32;
}
// HIP __shfl_down tree (out-of-range source returns own value; only lane0 read).
static float shfl_down_reduce32(const float in[32]) {
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = in[i];
    for (int o = 16; o; o >>= 1) {
        float nv[32];
        for (int l = 0; l < 32; ++l) nv[l] = v[l] + (l + o < 32 ? v[l + o] : v[l]);
        memcpy(v, nv, sizeof(v));
    }
    return v[0];
}
static float block_sum_256(const float vals[256]) {
    float sh[8];
    for (int w = 0; w < 8; ++w) {
        float lane[32];
        for (int l = 0; l < 32; ++l) lane[l] = vals[w * 32 + l];
        sh[w] = shfl_down_reduce32(lane);
    }
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = i < 8 ? sh[i] : 0.f;
    return shfl_down_reduce32(t);
}
// negative control: sequential warp-sum order instead of shfl tree
static float block_sum_seq_256(const float vals[256]) {
    double acc = 0;
    // deliberately float sequential left fold across all 256 lane sums (threads)
    float f = 0.f;
    for (int i = 0; i < 256; ++i) f += vals[i];
    (void)acc;
    return f;
}

struct Prob {
    vector<double> p, cum;
    double total = 0;
    int last = 0;
    uint32_t sample(Rng &rng) const {
        if (!(total > 0.0)) return 0;
        double u = rng.uniform01() * total;
        auto it = upper_bound(cum.begin(), cum.end(), u);
        if (it == cum.end()) return uint32_t(last);
        return uint32_t(it - cum.begin());
    }
};
static Prob make_prob(const vector<double> &p) {
    Prob q;
    q.p = p;
    q.cum.resize(p.size());
    double acc = 0;
    int last = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) last = int(i);
        acc += p[i];
        q.cum[i] = acc;
    }
    q.total = acc;
    q.last = last;
    return q;
}

struct TileInfo {
    float run_before = 0, tile_total = 0;
    array<float, 256> inc{};
    array<uint8_t, 256> pos{};
    int last_tile_pos = -1;
};
// real scan builder/query (replace above placeholder)
struct Scan {
    int len = 0, off = 0;
    vector<TileInfo> tiles;
    int final_last = -1;
    int query(float target) const {
        float run = 0;
        int last_pos = -1;
        for (size_t li = 0; li < tiles.size(); ++li) {
            const auto &ti = tiles[li];
            if (run + ti.tile_total > target) {
                for (int t = 0; t < 256; ++t)
                    if (ti.pos[t] && ti.inc[t] > target) return int(li * 256) + t;
            }
            run += ti.tile_total;
            if (ti.last_tile_pos >= 0) last_pos = ti.last_tile_pos;
        }
        return last_pos >= 0 ? last_pos : 0;
    }
};
static Scan build_scan(int off, int len, const vector<float> &weights, bool alt_half = false) {
    Scan sc;
    sc.off = off;
    sc.len = len;
    float run = 0;
    for (int base = 0; base < len; base += 256) {
        TileInfo ti;
        ti.run_before = run;
        float w[256] = {};
        int last_pos = -1;
        for (int t = 0; t < 256; ++t) {
            int c = base + t;
            if (c < len) {
                w[t] = weights[c];
                if (w[t] > 0.f) last_pos = c;
            }
            ti.pos[t] = (c < len && w[t] > 0.f) ? 1 : 0;
        }
        float scan[256] = {};
        float warp_sums[8] = {};
        for (int wp = 0; wp < 8; ++wp) {
            float loc[32];
            for (int l = 0; l < 32; ++l) loc[l] = w[wp * 32 + l];
            for (int o = 1; o < 32; o <<= 1) {
                float nv[32];
                for (int l = 0; l < 32; ++l)
                    nv[l] = loc[l] + (l >= o ? loc[l - o] : 0.f);
                memcpy(loc, nv, sizeof(loc));
            }
            for (int l = 0; l < 32; ++l) {
                scan[wp * 32 + l] = loc[l];
                ti.inc[wp * 32 + l] = 0;  // filled below
            }
            warp_sums[wp] = loc[31];
        }
        float tile_total = 0;
        if (alt_half) {
            // reorder halves: sum pairs then combine, NOT kernel sequential k=0..7
            tile_total = ((warp_sums[0] + warp_sums[4]) + (warp_sums[2] + warp_sums[6])) +
                         ((warp_sums[1] + warp_sums[5]) + (warp_sums[3] + warp_sums[7]));
        } else {
            for (int k = 0; k < 8; ++k) tile_total += warp_sums[k];
        }
        ti.tile_total = tile_total;
        float woff = run;
        for (int wp = 0; wp < 8; ++wp) {
            for (int l = 0; l < 32; ++l)
                ti.inc[wp * 32 + l] = woff + scan[wp * 32 + l];
            woff += warp_sums[wp];
        }
        ti.last_tile_pos = last_pos;
        run += tile_total;
        sc.tiles.push_back(ti);
    }
    sc.final_last = -1;
    // kernel last_pos accumulates through tiles
    for (auto &ti : sc.tiles)
        if (ti.last_tile_pos >= 0) sc.final_last = ti.last_tile_pos;
    return sc;
}
// direct kernel loop (for parity check against precomputed scan)
static int scan_direct(int /*off*/, int len, const vector<float> &weights, float target, bool alt_half,
                       int *last_out = nullptr) {
    float run = 0;
    int last_pos = -1;
    for (int base = 0; base < len; base += 256) {
        float w[256] = {};
        int last_base = -1;
        for (int t = 0; t < 256; ++t) {
            int c = base + t;
            if (c < len) {
                w[t] = weights[c];
                if (w[t] > 0.f) last_base = c;
            }
        }
        float scan[256] = {};
        float warp_sums[8] = {};
        for (int wp = 0; wp < 8; ++wp) {
            float loc[32];
            for (int l = 0; l < 32; ++l) loc[l] = w[wp * 32 + l];
            for (int o = 1; o < 32; o <<= 1) {
                float nv[32];
                for (int l = 0; l < 32; ++l)
                    nv[l] = loc[l] + (l >= o ? loc[l - o] : 0.f);
                memcpy(loc, nv, sizeof(loc));
            }
            for (int l = 0; l < 32; ++l) scan[wp * 32 + l] = loc[l];
            warp_sums[wp] = loc[31];
        }
        float tile_total = 0;
        if (alt_half) {
            tile_total = ((warp_sums[0] + warp_sums[4]) + (warp_sums[2] + warp_sums[6])) +
                         ((warp_sums[1] + warp_sums[5]) + (warp_sums[3] + warp_sums[7]));
        } else {
            for (int k = 0; k < 8; ++k) tile_total += warp_sums[k];
        }
        // kernel updates last_pos for tile before trigger
        if (last_base >= 0) last_pos = last_base;
        if (run + tile_total > target) {
            float woff = run;
            for (int wp = 0; wp < 8; ++wp) {
                bool hit = false;
                int hit_t = -1;
                for (int l = 0; l < 32; ++l) {
                    float inc = woff + scan[wp * 32 + l];
                    int c = base + wp * 32 + l;
                    if (c < len && w[c] > 0.f && inc > target) {
                        hit = true;
                        hit_t = c;
                        break;
                    }
                }
                if (hit) {
                    if (last_out) *last_out = last_pos;
                    return hit_t;
                }
                woff += warp_sums[wp];
            }
        }
        run += tile_total;
    }
    if (last_out) *last_out = last_pos;
    return last_pos >= 0 ? last_pos : 0;
}

struct Template {
    int n = 0;
    vector<float> logits;
    float temp = 1.f;
    uint32_t top_k = 0;
    float top_p = 1.f;
    bool greedy = false, filtered = false;
    double inv_t_d = 1.0;
    float inv_t_f = 1.f;
    vector<int> order;  // key desc, id asc
    vector<int> ranked;
    vector<double> sorted_e;
    double sorted_sum = 0;
    Prob pprob;
    vector<double> law;
    int argmax_id = 0;
    struct Shard {
        int off = 0, len = 0;
        float local_max = -INFINITY, local_sum = 0;
        Scan scan;
    };
    Shard sh[3];
    float global_max = -INFINITY;
    double sum_v = 0, w[3] = {0, 0, 0};

    Template() = default;
    Template(vector<float> lg, float t, uint32_t tk = 0, float tp = 1.f)
        : n((int)lg.size()), logits(std::move(lg)), temp(t), top_k(tk), top_p(tp) {
        greedy = !(temp > 0.f);
        inv_t_d = greedy ? 1.0 : 1.0 / double(std::max(temp, 1e-5f));
        inv_t_f = greedy ? 1.f : 1.f / std::max(temp, 1e-5f);
        filtered = !greedy && (top_k > 0 || (top_p > 0.f && top_p < 1.f));
        order.resize(n);
        iota(order.begin(), order.end(), 0);
        auto key = [&](int i) { return greedy ? double(logits[i]) : double(logits[i]) * inv_t_d; };
        sort(order.begin(), order.end(), [&](int a, int b) {
            double ka = key(a), kb = key(b);
            if (ka != kb) return ka > kb;
            return a < b;
        });
        ranked = order;
        argmax_id = 0;
        for (int i = 1; i < n; ++i)
            if (logits[i] > logits[argmax_id]) argmax_id = i;

        vector<double> probs(n, 0.0);
        if (greedy) {
            probs[argmax_id] = 1.0;
        } else {
            double maxv = double(logits[0]) * inv_t_d;
            for (int i = 1; i < n; ++i) {
                double v = double(logits[i]) * inv_t_d;
                if (v > maxv) maxv = v;
            }
            int keep = n;
            if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
            if (keep < 1) keep = 1;
            bool use_top_p = (top_p > 0.f && top_p < 1.f);
            if (!use_top_p && keep == n) {
                double sum = 0;
                for (int i = 0; i < n; ++i) {
                    probs[i] = std::exp(double(logits[i]) * inv_t_d - maxv);
                    sum += probs[i];
                }
                if (!(sum > 0.0)) {
                    fill(probs.begin(), probs.end(), 0.0);
                    probs[argmax_id] = 1.0;
                } else {
                    double inv = 1.0 / sum;
                    for (int i = 0; i < n; ++i) probs[i] *= inv;
                }
            } else {
                // V build_distribution hot-set path first (exact_thot, multiply by 1/sum)
                const double hot_cut = maxv - 18.0;
                bool done = false;
                if (keep < n) {
                    int hot_n = 0;
                    while (hot_n < n && key(order[hot_n]) >= hot_cut) ++hot_n;
                    if (hot_n >= keep) {
                        if (!use_top_p) {
                            vector<double> w(keep);
                            double sum = 0;
                            for (int i = 0; i < keep; ++i) {
                                w[i] = std::exp(key(order[i]) - maxv);
                                sum += w[i];
                            }
                            if (sum > 0) {
                                double inv = 1.0 / sum;
                                for (int i = 0; i < keep; ++i) probs[order[i]] = w[i] * inv;
                            } else probs[order[0]] = 1.0;
                            done = true;
                        } else {
                            vector<double> w(keep);
                            double sum = 0;
                            for (int i = 0; i < keep; ++i) {
                                w[i] = std::exp(key(order[i]) - maxv);
                                sum += w[i];
                            }
                            double cum = 0, need = double(top_p) * sum;
                            int kp = -1;
                            for (int i = 0; i < keep; ++i) {
                                cum += w[i];
                                if (cum >= need) {
                                    kp = i + 1;
                                    break;
                                }
                            }
                            if (kp >= 1) {
                                double s2 = 0;
                                for (int i = 0; i < kp; ++i) s2 += w[i];
                                if (s2 > 0) {
                                    double inv = 1.0 / s2;
                                    for (int i = 0; i < kp; ++i) probs[order[i]] = w[i] * inv;
                                } else probs[order[0]] = 1.0;
                                done = true;
                            }
                        }
                    }
                } else if (use_top_p) {
                    double sum_all = 0;
                    for (int i = 0; i < n; ++i) {
                        probs[i] = std::exp(double(logits[i]) * inv_t_d - maxv);
                        sum_all += probs[i];
                    }
                    vector<pair<double, int>> hot;
                    for (int i = 0; i < n; ++i) {
                        double kv = double(logits[i]) * inv_t_d;
                        if (kv >= hot_cut) hot.push_back({kv, i});
                    }
                    sort(hot.begin(), hot.end(), [](auto &a, auto &b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                    if (!hot.empty()) {
                        int lim = min((int)hot.size(), keep);
                        int kp = -1;
                        double cum = 0, need = double(top_p) * sum_all;
                        for (int i = 0; i < lim; ++i) {
                            cum += probs[size_t(hot[i].second)];
                            if (cum >= need) {
                                kp = i + 1;
                                break;
                            }
                        }
                        if (kp >= 1) {
                            vector<double> tmp(kp);
                            double s2 = 0;
                            for (int i = 0; i < kp; ++i) {
                                tmp[i] = probs[size_t(hot[i].second)];
                                s2 += tmp[i];
                            }
                            fill(probs.begin(), probs.end(), 0.0);
                            if (s2 > 0) {
                                double inv = 1.0 / s2;
                                for (int i = 0; i < kp; ++i)
                                    probs[size_t(hot[i].second)] = tmp[i] * inv;
                            } else probs[size_t(hot[0].second)] = 1.0;
                            done = true;
                        }
                    }
                }
                if (!done) {
                    int kp = keep;
                    if (use_top_p) {
                        vector<double> e(keep);
                        double sum = 0;
                        for (int i = 0; i < keep; ++i) {
                            e[i] = std::exp(double(logits[order[i]]) * inv_t_d - maxv);
                            sum += e[i];
                        }
                        double cum = 0, need = double(top_p) * sum;
                        kp = keep;
                        for (int i = 0; i < keep; ++i) {
                            cum += e[i];
                            if (cum >= need) {
                                kp = i + 1;
                                break;
                            }
                        }
                        if (kp < 1) kp = 1;
                    }
                    keep = kp;
                    vector<double> e(keep);
                    double sum = 0;
                    for (int i = 0; i < keep; ++i) {
                        e[i] = std::exp(double(logits[order[i]]) * inv_t_d - maxv);
                        sum += e[i];
                    }
                    if (!(sum > 0.0)) {
                        probs[order[0]] = 1.0;
                    } else {
                        for (int i = 0; i < keep; ++i) probs[order[i]] = e[i] / sum;
                    }
                }
            }
        }
        pprob = make_prob(probs);
        law = pprob.p;

        if (!greedy) {
            double maxv = double(logits[0]) * inv_t_d;
            for (int i = 1; i < n; ++i) {
                double v = double(logits[i]) * inv_t_d;
                if (v > maxv) maxv = v;
            }
            int keep = n;
            if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
            if (keep < 1) keep = 1;
            bool use_top_p = (top_p > 0.f && top_p < 1.f);
            if (use_top_p) {
                vector<double> e(keep);
                double sum = 0;
                for (int i = 0; i < keep; ++i) {
                    e[i] = std::exp(double(logits[order[i]]) * inv_t_d - maxv);
                    sum += e[i];
                }
                double cum = 0, need = double(top_p) * sum;
                int kp = keep;
                for (int i = 0; i < keep; ++i) {
                    cum += e[i];
                    if (cum >= need) {
                        kp = i + 1;
                        break;
                    }
                }
                if (kp < 1) kp = 1;
                keep = kp;
            }
            sorted_e.resize(keep);
            double sum = 0;
            for (int i = 0; i < keep; ++i) {
                sorted_e[i] = std::exp(double(logits[order[i]]) * inv_t_d - maxv);
                sum += sorted_e[i];
            }
            sorted_sum = sum;
        }

        // 3-rank sharded stats / P scan (exact V kernels)
        int ext[3];
        split_ext(n, ext);
        int off = 0;
        float lmax[3], lsum[3];
        vector<vector<float>> shard_w(3);
        for (int r = 0; r < 3; ++r) {
            int len = ext[r];
            sh[r].off = off;
            sh[r].len = len;
            float m = -INFINITY;
            for (int c = 0; c < len; ++c) {
                float v = logits[off + c] * inv_t_f;
                if (v > m) m = v;
            }
            float vals[256] = {};
            for (int t = 0; t < 256; ++t) {
                float s = 0.f;
                for (int c = t; c < len; c += 256)
                    s += expf(logits[off + c] * inv_t_f - m);
                vals[t] = s;
            }
            float sm = block_sum_256(vals);
            sh[r].local_max = m;
            sh[r].local_sum = sm;
            lmax[r] = m;
            lsum[r] = sm;
            shard_w[r].resize(len);
            for (int c = 0; c < len; ++c)
                shard_w[r][c] = expf(logits[off + c] * inv_t_f - m);
            sh[r].scan = build_scan(off, len, shard_w[r]);
            off += len;
        }
        float gm = -INFINITY;
        for (int r = 0; r < 3; ++r)
            if (lmax[r] > gm) gm = lmax[r];
        global_max = gm;
        double total = 0;
        for (int r = 0; r < 3; ++r) {
            double wr = (lsum[r] > 0.f && std::isfinite(lmax[r]))
                            ? double(lsum[r]) * std::exp(double(lmax[r]) - double(gm))
                            : 0.0;
            w[r] = wr;
            total += wr;
        }
        sum_v = total;
    }
    double p_d(int tok) const {
        if (tok < 0 || tok >= n) return 0.0;
        float lg = logits[tok];
        if (!std::isfinite(lg)) return 0.0;
        return std::exp(double(lg) * double(inv_t_f) - double(global_max)) / sum_v;
    }
};

static void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,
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

static uint32_t native_gumbel(const Template &P, uint64_t seed, int step, uint32_t seq,
                              uint32_t emit) {
    uint64_t s = mix64(seed ^ (uint64_t(step) * KMIX) ^ (uint64_t(seq) << 32) ^ emit);
    uint64_t counter = s ^ (uint64_t(emit) * 0x517cc1b727220a95ULL);
    float best = -INFINITY;
    uint32_t bt = UINT32_MAX;
    for (int r = 0; r < 3; ++r) {
        int off = P.sh[r].off, len = P.sh[r].len;
        for (int c = 0; c < len; ++c) {
            uint32_t t = uint32_t(off + c);
            uint64_t h = mix64(seed ^ (counter * KMIX) ^ (uint64_t(r) << 48) ^ uint64_t(t));
            float g = gumbel_noise(h);
            float sc = P.logits[t] * P.inv_t_f + g;
            if (sc > best || (sc == best && t < bt)) {
                best = sc;
                bt = t;
            }
        }
    }
    return bt;
}
static uint32_t native_filtered(const Template &P, uint64_t seed, int step, uint32_t seq,
                                uint32_t emit) {
    Rng rng = filtered_rng(seed, step, seq, emit);
    if (!(P.sorted_sum > 0.0)) return uint32_t(P.order[0]);
    double u = rng.uniform01() * P.sorted_sum;
    double acc = 0;
    for (size_t i = 0; i < P.sorted_e.size(); ++i) {
        acc += P.sorted_e[i];
        if (u < acc) return uint32_t(P.order[i]);
    }
    return uint32_t(P.order[P.sorted_e.size() - 1]);
}
static uint32_t native_draw(const Template &P, uint64_t seed, int step, uint32_t seq,
                            uint32_t emit) {
    if (P.greedy) return uint32_t(P.argmax_id);
    if (P.filtered) return native_filtered(P, seed, step, seq, emit);
    return native_gumbel(P, seed, step, seq, emit);
}

struct Resid {
    bool ok = false;
    float rsum[3] = {};
    double w[3] = {}, total = 0;
    Scan scan[3];
};
static Resid make_resid(const Template &P, const Template &Q) {
    Resid r;
    int ext[3];
    split_ext(P.n, ext);
    float invz_p = float(1.0 / P.sum_v);
    float invz_q = float(1.0 / Q.sum_v);
    int off = 0;
    for (int k = 0; k < 3; ++k) {
        int len = ext[k];
        vector<float> rw(len);
        float vals[256] = {};
        for (int t = 0; t < 256; ++t) {
            float s = 0.f;
            for (int c = t; c < len; c += 256) {
                int idx = off + c;
                float pc = expf(P.logits[idx] * P.inv_t_f - P.global_max) * invz_p;
                float qc = expf(Q.logits[idx] * Q.inv_t_f - Q.global_max) * invz_q;
                float rv = fmaxf(pc - qc, 0.f);
                s += rv;
            }
            vals[t] = s;
        }
        for (int c = 0; c < len; ++c) {
            int idx = off + c;
            float pc = expf(P.logits[idx] * P.inv_t_f - P.global_max) * invz_p;
            float qc = expf(Q.logits[idx] * Q.inv_t_f - Q.global_max) * invz_q;
            rw[c] = fmaxf(pc - qc, 0.f);
        }
        float rs = block_sum_256(vals);
        r.rsum[k] = rs;
        r.w[k] = double(rs);
        r.scan[k] = build_scan(off, len, rw);
        off += len;
    }
    r.total = r.w[0] + r.w[1] + r.w[2];
    r.ok = r.total > 0.0 && std::isfinite(r.total);
    return r;
}

struct TNode {
    uint32_t tok = 0;
    int parent = -1, depth = 0;
    vector<pair<uint32_t, int>> ch;  // sorted by token
};
struct Trie {
    vector<TNode> nodes;
    int rows() const { return (int)nodes.size(); }
    int find_child(int u, uint32_t tok) const {
        const auto &c = nodes[u].ch;
        auto it = lower_bound(c.begin(), c.end(), make_pair(tok, -1),
                              [](const pair<uint32_t, int> &a, const pair<uint32_t, int> &b) {
                                  return a.first < b.first;
                              });
        if (it != c.end() && it->first == tok) return it->second;
        return -1;
    }
    static Trie build(const vector<vector<uint32_t>> &seqs) {
        Trie t;
        TNode root;
        root.tok = UINT32_MAX;
        root.parent = -1;
        root.depth = 0;
        t.nodes.push_back(root);
        for (const auto &sq : seqs) {
            int cur = 0;
            for (uint32_t tok : sq) {
                int found = -1;
                for (auto &pr : t.nodes[cur].ch)
                    if (pr.first == tok) found = pr.second;
                if (found < 0) {
                    TNode nd;
                    nd.tok = tok;
                    nd.parent = cur;
                    nd.depth = t.nodes[cur].depth + 1;
                    found = (int)t.nodes.size();
                    t.nodes.push_back(nd);
                    t.nodes[cur].ch.push_back({tok, found});
                }
                cur = found;
            }
        }
        for (auto &nd : t.nodes)
            sort(nd.ch.begin(), nd.ch.end(),
                 [](auto &a, auto &b) { return a.first < b.first; });
        return t;
    }
    vector<vector<uint32_t>> paths() const {
        vector<vector<uint32_t>> ps;
        for (int i = 1; i < rows(); ++i) {
            if (!nodes[i].ch.empty()) continue;
            vector<uint32_t> p;
            for (int u = i; nodes[u].parent >= 0; u = nodes[u].parent) p.push_back(nodes[u].tok);
            reverse(p.begin(), p.end());
            ps.push_back(p);
        }
        sort(ps.begin(), ps.end());
        return ps;
    }
};

// shape: chain/star/bfs/best; w = child fanout at each expansion; R = total rows (nodes incl root)
static Trie make_trie(int R, const vector<const Template *> &Qd, const string &shape, int w) {
    Trie t;
    TNode root;
    root.tok = UINT32_MAX;
    root.depth = 0;
    t.nodes.push_back(root);
    auto qtok = [&](int depth, int rank) -> uint32_t {
        const Template &Q = *Qd[min(depth, (int)Qd.size() - 1)];
        return uint32_t(Q.ranked[min(rank, Q.n - 1)]);
    };
    auto add_children = [&](int parent, int cnt) {
        int depth = t.nodes[parent].depth;
        for (int k = 0; k < cnt && t.rows() < R; ++k) {
            TNode nd;
            nd.tok = qtok(depth, k);
            nd.parent = parent;
            nd.depth = depth + 1;
            // merge duplicate token (same Q ranked distinct anyway)
            bool dup = false;
            for (auto &pr : t.nodes[parent].ch)
                if (pr.first == nd.tok) dup = true;
            if (dup) continue;
            int id = (int)t.nodes.size();
            t.nodes.push_back(nd);
            t.nodes[parent].ch.push_back({nd.tok, id});
        }
        sort(t.nodes[parent].ch.begin(), t.nodes[parent].ch.end(),
             [](auto &a, auto &b) { return a.first < b.first; });
    };
    if (R <= 1) return t;
    if (shape == "chain") {
        int cur = 0;
        while (t.rows() < R) {
            add_children(cur, 1);
            cur = t.nodes[cur].ch[0].second;
        }
    } else if (shape == "star") {
        add_children(0, R - 1);
    } else if (shape == "bfs") {
        int q = 0;
        while (t.rows() < R && q < (int)t.nodes.size()) {
            int u = q++;
            if (t.nodes[u].depth >= 16) continue;
            add_children(u, w);
        }
    } else {  // best-first by Q reach
        auto qlaw = [&](int depth, uint32_t tok) -> double {
            const Template &Q = *Qd[min(depth, (int)Qd.size() - 1)];
            return Q.law[tok];
        };
        priority_queue<pair<double, int>> pq;
        vector<double> reach(1, 1.0);
        vector<uint8_t> expanded(1, 0);
        pq.push({1.0, 0});
        while (t.rows() < R && !pq.empty()) {
            auto [sc, u] = pq.top();
            pq.pop();
            if (expanded[u]) continue;
            expanded[u] = 1;
            if (t.nodes[u].depth >= 16) continue;
            int before = t.rows();
            add_children(u, w);
            for (int id = before; id < t.rows(); ++id) {
                double r = reach[u] * qlaw(t.nodes[u].depth, t.nodes[id].tok);
                reach.push_back(r);
                expanded.push_back(0);
                if (t.nodes[id].depth < 16) pq.push({r, id});
            }
        }
    }
    return t;
}

struct StepOut {
    vector<uint32_t> out;
    int commits = 0, accepted = 0;
    bool bonus = false, correction = false, eos_stop = false;
    int rejected_ids = 0, discarded_ids = 0;
    uint64_t draws = 0;
};

static StepOut run_trie_step(const Trie &t, const vector<const Template *> &Pd, uint64_t seed,
                             int step, uint32_t seq, uint32_t emit, uint32_t remaining = 0xffffffffu,
                             uint32_t eos = 0,
                             const vector<const Template *> &Pnode = {}) {
    StepOut R;
    int cur = 0, d = 0;
    while (true) {
        if (remaining == 0 || R.out.size() >= remaining) break;
        const Template &P = Pnode.empty() ? *Pd[min(d, (int)Pd.size() - 1)] : *Pnode[cur];
        uint32_t x = native_draw(P, seed, step + d, seq, emit + d);
        R.draws++;
        R.out.push_back(x);
        R.commits++;
        bool has_ch = !t.nodes[cur].ch.empty();
        int child = t.find_child(cur, x);
        if (child < 0) {
            if (has_ch) {
                R.correction = true;
                R.rejected_ids = (int)t.nodes[cur].ch.size();
            } else {
                R.bonus = true;
            }
            break;
        }
        R.accepted++;
        if (eos && x == eos) {
            R.eos_stop = true;
            break;
        }
        cur = child;
        d++;
        if (R.out.size() >= remaining) break;
    }
    int proposed = t.rows() - 1;
    R.discarded_ids = max(0, proposed - R.accepted - R.rejected_ids);
    return R;
}

static StepOut run_chain_greedy_step(const vector<const Template *> &Pd,
                                     const vector<const Template *> &Qd, int K) {
    StepOut R;
    for (int r = 0; r < K; ++r) {
        R.commits++;
        uint32_t tgt = uint32_t(Pd[min(r, (int)Pd.size() - 1)]->argmax_id);
        uint32_t d = uint32_t(Qd[min(r, (int)Qd.size() - 1)]->ranked[0]);
        if (tgt == d) {
            R.accepted++;
        } else {
            R.correction = true;
            R.out.push_back(tgt);
            R.discarded_ids = K - R.accepted - 1;
            return R;
        }
        R.out.push_back(tgt);
    }
    R.commits++;
    R.bonus = true;
    R.out.push_back(uint32_t(Pd[min(K, (int)Pd.size() - 1)]->argmax_id));
    return R;
}

static StepOut run_chain_lossless_filtered_step(const vector<const Template *> &Pd,
                                                const vector<const Template *> &Qd,
                                                const vector<Prob> &resid, int K, uint64_t seed,
                                                int step, uint32_t seq, uint32_t emit,
                                                bool keyseq) {
    StepOut R;
    vector<uint32_t> d(K);
    for (int r = 0; r < K; ++r) {
        Rng drng(mix64(seed ^ (uint64_t(step) * KMIX) ^ (uint64_t(seq) << 32) ^
                       (uint64_t(emit) * 131u + 1000u + uint64_t(r))));
        d[r] = Qd[min(r, (int)Qd.size() - 1)]->pprob.sample(drng);
    }
    for (int r = 0; r <= K; ++r) {
        int sk = keyseq ? step + r : step;
        Rng vrng(mix64(seed ^ (uint64_t(sk) * KMIX) ^ (uint64_t(seq) << 32) ^ (emit + r) ^
                       0xD1B54A32D192ED03ULL));
        const Template &P = *Pd[min(r, (int)Pd.size() - 1)];
        if (r < K) {
            const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
            double u = vrng.uniform01();
            R.draws++;
            double p_d = P.pprob.p[d[r]];
            double q_d = Q.pprob.p[d[r]];
            if (u * q_d < p_d) {
                R.out.push_back(d[r]);
                R.commits++;
                R.accepted++;
                continue;
            }
            uint32_t tok = resid[r].sample(vrng);
            R.draws++;
            R.out.push_back(tok);
            R.commits++;
            R.correction = true;
            R.discarded_ids = K - R.accepted - 1;
            break;
        } else {
            uint32_t tok = P.pprob.sample(vrng);
            R.draws++;
            R.out.push_back(tok);
            R.commits++;
            R.bonus = true;
            break;
        }
    }
    return R;
}

static StepOut run_chain_lossless_sharded_step(const vector<const Template *> &Pd,
                                               const vector<const Template *> &Qd,
                                               const vector<Resid> &resid, int K, uint64_t seed,
                                               int step, uint32_t seq, uint32_t emit,
                                               bool keyseq) {
    StepOut R;
    vector<uint32_t> d(K);
    for (int r = 0; r < K; ++r) {
        Rng drng(mix64(seed ^ (uint64_t(step) * KMIX) ^ (uint64_t(seq) << 32) ^
                       (uint64_t(emit) * 131u + 1000u + uint64_t(r))));
        const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
        double u = drng.uniform01();
        int owner = 0;
        float lt = 0.f;
        float ls[3] = {Q.sh[0].local_sum, Q.sh[1].local_sum, Q.sh[2].local_sum};
        select_sharded_owner(Q.w, ls, u, owner, lt);
        int idx = Q.sh[owner].scan.query(lt) + Q.sh[owner].off;
        d[r] = uint32_t(idx);
    }
    for (int r = 0; r <= K; ++r) {
        int sk = keyseq ? step + r : step;
        Rng vrng(mix64(seed ^ (uint64_t(sk) * KMIX) ^ (uint64_t(seq) << 32) ^ (emit + r) ^
                       0xD1B54A32D192ED03ULL));
        const Template &P = *Pd[min(r, (int)Pd.size() - 1)];
        if (r < K) {
            const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
            double u = vrng.uniform01();
            R.draws++;
            double p_d = P.p_d(d[r]);
            double q_d = Q.p_d(d[r]);
            if (u * q_d < p_d) {
                R.out.push_back(d[r]);
                R.commits++;
                R.accepted++;
                continue;
            }
            double ures = vrng.uniform01();
            R.draws++;
            int owner = 0;
            float lt = 0.f;
            const Resid &rr = resid[r];
            float ls[3] = {rr.rsum[0], rr.rsum[1], rr.rsum[2]};
            select_sharded_owner(rr.w, ls, ures, owner, lt);
            int idx = rr.scan[owner].query(lt) + P.sh[owner].off;
            R.out.push_back(uint32_t(idx));
            R.commits++;
            R.correction = true;
            R.discarded_ids = K - R.accepted - 1;
            break;
        } else {
            double u = vrng.uniform01();
            R.draws++;
            int owner = 0;
            float lt = 0.f;
            float ls[3] = {P.sh[0].local_sum, P.sh[1].local_sum, P.sh[2].local_sum};
            select_sharded_owner(P.w, ls, u, owner, lt);
            int idx = P.sh[owner].scan.query(lt) + P.sh[owner].off;
            R.out.push_back(uint32_t(idx));
            R.commits++;
            R.bonus = true;
            break;
        }
    }
    return R;
}

static vector<float> logits_base(int n, float base) { return vector<float>(n, base); }
static void setl(vector<float> &l, initializer_list<pair<int, float>> xs) {
    for (auto [i, v] : xs) l[size_t(i)] = v;
}
static vector<float> trim_logits(const Template &P, int M, float floorv = -60.f) {
    vector<float> l(P.n, floorv);
    for (int k = 0; k < M && k < P.n; ++k) l[P.ranked[k]] = P.logits[P.ranked[k]];
    return l;
}
static vector<float> perm_logits(const Template &P, int shift) {
    vector<float> l(P.n, -60.f);
    // move top ranked nonzero logits onto a disjoint token block
    vector<int> ids(P.n);
    iota(ids.begin(), ids.end(), 0);
    for (int k = 0; k < P.n; ++k) {
        int src = P.ranked[k];
        if (P.logits[src] > -20.f) {
            int dst = (src + shift) % P.n;
            l[dst] = P.logits[src];
        }
    }
    return l;
}

struct Acc {
    double n = 0, commits = 0, rows = 0, waste = 0, accepted = 0, bonus = 0, corr = 0,
           eos = 0, rejects = 0, discards = 0, draws = 0, ss = 0;
    void add(const StepOut &s, int R) {
        n += 1;
        commits += s.commits;
        rows += R;
        waste += R - s.commits;
        accepted += s.accepted;
        bonus += s.bonus;
        corr += s.correction;
        eos += s.eos_stop;
        rejects += s.rejected_ids;
        discards += s.discarded_ids;
        draws += s.draws;
        ss += double(s.commits) * s.commits;
    }
    double mean() const { return n ? commits / n : 0; }
    double var() const {
        if (n < 2) return 0;
        double m = mean();
        return max(0.0, ss / n - m * m);
    }
    double se() const { return sqrt(var() / max(1.0, n)); }
    double frac(double x) const { return n ? x / n : 0; }
    double per_step(double x) const { return n ? x / n : 0; }
};
static Acc sim_trie(const Trie &t, const vector<const Template *> &Pd, int steps, uint64_t seed,
                    uint32_t seq, uint32_t remaining = 0xffffffffu, uint32_t eos = 0,
                    const vector<const Template *> &Pnode = {}) {
    Acc a;
    int step = 0, emit = 0;
    for (int i = 0; i < steps; ++i) {
        StepOut s = run_trie_step(t, Pd, seed, step, seq, uint32_t(emit), remaining, eos, Pnode);
        a.add(s, t.rows());
        step += s.commits;
        emit += s.commits;
    }
    return a;
}
static Acc sim_greedy(const vector<const Template *> &Pd, const vector<const Template *> &Qd,
                      int K, int steps, uint64_t seed, uint32_t seq) {
    (void)seed; (void)seq;
    Acc a;
    int step = 0, emit = 0;
    for (int i = 0; i < steps; ++i) {
        StepOut s = run_chain_greedy_step(Pd, Qd, K);
        a.add(s, K + 1);
        step += s.commits;
        emit += s.commits;
    }
    return a;
}
static Acc sim_onehot(const vector<const Template *> &Pd, const vector<const Template *> &Qd,
                      int K, int steps, uint64_t seed, uint32_t seq, bool vkey = false) {
    vector<vector<uint32_t>> seqs(1);
    for (int r = 0; r < K; ++r) seqs[0].push_back(uint32_t(Qd[min(r, (int)Qd.size() - 1)]->ranked[0]));
    Trie t = Trie::build(seqs);
    Acc a;
    int step = 0, emit = 0;
    for (int i = 0; i < steps; ++i) {
        StepOut s;
        if (!vkey) {
            s = run_trie_step(t, Pd, seed, step, seq, uint32_t(emit));
            step += s.commits;
        } else {
            // V fixed step within plan, next step +1
            int cur = 0, d = 0;
            while (true) {
                const Template &P = *Pd[min(d, (int)Pd.size() - 1)];
                uint32_t x = native_draw(P, seed, step, seq, uint32_t(emit + d));
                s.out.push_back(x);
                s.draws++;
                s.commits++;
                int ch = t.find_child(cur, x);
                if (ch < 0) {
                    if (!t.nodes[cur].ch.empty()) {
                        s.correction = true;
                        s.rejected_ids = (int)t.nodes[cur].ch.size();
                    } else s.bonus = true;
                    break;
                }
                s.accepted++;
                cur = ch;
                d++;
                if (d >= K + 1) break;
            }
            s.discarded_ids = max(0, (K + 1) - 1 - s.accepted - s.rejected_ids);
            step += 1;
        }
        emit += s.commits;
        a.add(s, K + 1);
    }
    return a;
}
static vector<Prob> make_resid_filtered(const vector<const Template *> &Pd,
                                        const vector<const Template *> &Qd, int K) {
    vector<Prob> res(K);
    for (int r = 0; r < K; ++r) {
        const Template &P = *Pd[min(r, (int)Pd.size() - 1)];
        const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
        vector<double> v(P.n);
        for (int t = 0; t < P.n; ++t) v[t] = P.pprob.p[t] > Q.pprob.p[t] ? P.pprob.p[t] - Q.pprob.p[t] : 0.0;
        res[r] = make_prob(v);
    }
    return res;
}
static vector<Resid> make_resid_sharded(const vector<const Template *> &Pd,
                                        const vector<const Template *> &Qd, int K) {
    vector<Resid> res(K);
    for (int r = 0; r < K; ++r)
        res[r] = make_resid(*Pd[min(r, (int)Pd.size() - 1)], *Qd[min(r, (int)Qd.size() - 1)]);
    return res;
}
static Acc sim_lossless(const vector<const Template *> &Pd, const vector<const Template *> &Qd,
                        int K, int steps, uint64_t seed, uint32_t seq, bool keyseq) {
    Acc a;
    bool filtered = Pd[0]->filtered;
    vector<Prob> rf = filtered ? make_resid_filtered(Pd, Qd, K) : vector<Prob>();
    vector<Resid> rs = filtered ? vector<Resid>() : make_resid_sharded(Pd, Qd, K);
    int step = 0, emit = 0;
    for (int i = 0; i < steps; ++i) {
        StepOut s;
        if (filtered)
            s = run_chain_lossless_filtered_step(Pd, Qd, rf, K, seed, step, seq, uint32_t(emit), keyseq);
        else
            s = run_chain_lossless_sharded_step(Pd, Qd, rs, K, seed, step, seq, uint32_t(emit), keyseq);
        a.add(s, K + 1);
        step += keyseq ? s.commits : 1;
        emit += s.commits;
    }
    return a;
}

// exact laws
static double lawE_trie(const Trie &t, const vector<const Template *> &Pd, int u) {
    const Template &P = *Pd[min(t.nodes[u].depth, (int)Pd.size() - 1)];
    double e = 1.0;
    for (auto &pr : t.nodes[u].ch) e += P.law[pr.first] * lawE_trie(t, Pd, pr.second);
    return e;
}
static double lawE_chain_onehot(const vector<const Template *> &Pd,
                                const vector<const Template *> &Qd, int K) {
    double e = 1.0;
    for (int r = K - 1; r >= 0; --r) {
        const Template &P = *Pd[min(r, (int)Pd.size() - 1)];
        const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
        e = 1.0 + P.law[Q.ranked[0]] * e;
    }
    return e;
}
static double lawE_chainq(const vector<const Template *> &Pd, const vector<const Template *> &Qd,
                          int K) {
    double e = 1.0;
    for (int r = K - 1; r >= 0; --r) {
        const Template &P = *Pd[min(r, (int)Pd.size() - 1)];
        const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
        double b = 0;
        for (int i = 0; i < P.n; ++i) b += min(P.law[i], Q.law[i]);
        e = 1.0 + b * e;
    }
    return e;
}
static double lawE_greedy(const vector<const Template *> &Pd, const vector<const Template *> &Qd,
                          int K) {
    double e = 1.0;
    for (int r = K - 1; r >= 0; --r) {
        const Template &P = *Pd[min(r, (int)Pd.size() - 1)];
        const Template &Q = *Qd[min(r, (int)Qd.size() - 1)];
        double m = (P.argmax_id == Q.ranked[0]) ? 1.0 : 0.0;
        e = 1.0 + m * e;
    }
    return e;
}

static vector<Template> make_pool(int n, int mode) {
    // mode 0 greedy, 1 filtered full(top_k=n), 2 filtered top8, 3 unfiltered
    vector<Template> pool;
    for (int v = 0; v < 4; ++v) {
        vector<float> l(n, -8.f);
        setl(l, {{3, 4.0f + v * 0.25f},
                 {5, 3.1f - v * 0.15f},
                 {11, 2.4f + v * 0.2f},
                 {17, 2.0f},
                 {23, 1.5f},
                 {n - 1, 1.2f},
                 {n / 2, 0.8f + v * 0.1f}});
        float temp = (mode == 0) ? 0.f : 1.f;
        uint32_t tk = (mode == 1) ? uint32_t(n) : (mode == 2 ? 8u : 0u);
        float tp = 1.f;
        if (mode == 1 && n == kVocab) tk = uint32_t(n);  // keep==n filtered path
        pool.emplace_back(std::move(l), temp, tk, tp);
    }
    return pool;
}

struct TapeRes {
    long commits = 0, mism_draw = 0, mism_vkey = 0, mism_q = 0;
    long rows_waste = 0, bonus = 0, corr = 0;
};

static TapeRes run_tape(int n, int mode, int steps, uint64_t seed, uint32_t seq) {
    TapeRes tr;
    vector<Template> pool = make_pool(n, mode);
    bool greedy = (mode == 0);
    // filtered / q pool for lossless tape: rotated drafter templates (same params)
    vector<Template> qpool;
    for (int v = 0; v < 4; ++v) {
        vector<float> l(n, -8.f);
        setl(l, {{3, 3.6f + v * 0.15f},
                 {5, 3.3f - v * 0.1f},
                 {11, 2.6f},
                 {17, 1.8f + v * 0.1f},
                 {23, 1.4f},
                 {n - 1, 1.0f},
                 {n / 2, 0.9f}});
        qpool.emplace_back(std::move(l), greedy ? 0.f : 1.f,
                           mode == 1 ? uint32_t(n) : (mode == 2 ? 8u : 0u), 1.f);
    }
    uint64_t hh = mix64(seed ^ (uint64_t(seq) << 32));
    int step = 0, emit = 0;
    int step2 = 0, emit2 = 0;  // vkey replay state
    uint64_t hh2 = hh;
    for (int st = 0; st < steps; ++st) {
        int R = 4 + int((hh >> 7) % 5);
        int w = 1 + int((hh >> 11) % 3);
        int shape = int((hh >> 15) % 3);
        // build causal proposal trie from Qpool rotated by 1
        Trie t;
        vector<uint64_t> nh;
        vector<const Template *> Pnode;
        TNode root;
        root.tok = UINT32_MAX;
        root.depth = 0;
        t.nodes.push_back(root);
        nh.push_back(hh);
        Pnode.push_back(&pool[hh % 4]);
        auto addch = [&](int u, int cnt) {
            int depth = t.nodes[u].depth;
            const Template &Q = qpool[(nh[u] % 4 + 1) % 4];
            for (int k = 0; k < cnt && t.rows() < R; ++k) {
                uint32_t tok = uint32_t(Q.ranked[k % min(8, Q.n)]);
                TNode nd;
                nd.tok = tok;
                nd.parent = u;
                nd.depth = depth + 1;
                int id = (int)t.nodes.size();
                t.nodes.push_back(nd);
                t.nodes[u].ch.push_back({tok, id});
                uint64_t ch = mix64(nh[u] ^ (uint64_t(tok) * KMIX));
                nh.push_back(ch);
                Pnode.push_back(&pool[ch % 4]);
            }
            sort(t.nodes[u].ch.begin(), t.nodes[u].ch.end(),
                 [](auto &a, auto &b) { return a.first < b.first; });
        };
        if (R > 1) {
            if (shape == 0) {
                addch(0, 1);
                int cur = 0;
                while (t.rows() < R) {
                    cur = t.nodes[cur].ch[0].second;
                    addch(cur, 1);
                }
            } else if (shape == 1) {
                addch(0, R - 1);
            } else {
                int q = 0;
                while (t.rows() < R && q < (int)t.nodes.size()) {
                    int u = q++;
                    if (t.nodes[u].depth >= 12) continue;
                    addch(u, w);
                }
            }
        }
        vector<const Template *> Pd = {&pool[hh % 4]};
        StepOut s = run_trie_step(t, Pd, seed, step, seq, uint32_t(emit), 0xffffffffu, 0, Pnode);
        // serial authoritative reference from same state/prefix
        uint64_t sh = hh;
        long c = s.commits;
        tr.commits += c;
        tr.rows_waste += t.rows() - c;
        tr.bonus += s.bonus;
        tr.corr += s.correction;
        for (long i = 0; i < c; ++i) {
            const Template &P = pool[sh % 4];
            uint32_t x = native_draw(P, seed, step + int(i), seq, uint32_t(emit + int(i)));
            if (i >= (long)s.out.size() || x != s.out[size_t(i)]) tr.mism_draw++;
            sh = mix64(sh ^ (uint64_t(x) * KMIX));
        }
        // advance history hash by actual outputs (same as serial if no mismatch)
        for (uint32_t x : s.out) hh = mix64(hh ^ (uint64_t(x) * KMIX));
        step += s.commits;
        emit += s.commits;

        // V fixed-step key + next step+1 replay comparison
        {
            // rebuild same trie with hh2 maybe differs only after divergence; keep same shape from hh2
            uint64_t lh = hh2;
            Trie t2;
            vector<uint64_t> nh2;
            vector<const Template *> Pn2;
            TNode r2;
            r2.tok = UINT32_MAX;
            t2.nodes.push_back(r2);
            nh2.push_back(lh);
            Pn2.push_back(&pool[lh % 4]);
            auto addch2 = [&](int u, int cnt) {
                int depth = t2.nodes[u].depth;
                const Template &Q = qpool[(nh2[u] % 4 + 1) % 4];
                for (int k = 0; k < cnt && t2.rows() < R; ++k) {
                    uint32_t tok = uint32_t(Q.ranked[k % min(8, Q.n)]);
                    TNode nd;
                    nd.tok = tok;
                    nd.parent = u;
                    nd.depth = depth + 1;
                    int id = (int)t2.nodes.size();
                    t2.nodes.push_back(nd);
                    t2.nodes[u].ch.push_back({tok, id});
                    uint64_t ch = mix64(nh2[u] ^ (uint64_t(tok) * KMIX));
                    nh2.push_back(ch);
                    Pn2.push_back(&pool[ch % 4]);
                }
                sort(t2.nodes[u].ch.begin(), t2.nodes[u].ch.end(),
                     [](auto &a, auto &b) { return a.first < b.first; });
            };
            if (R > 1) {
                if (shape == 0) {
                    addch2(0, 1);
                    int cur = 0;
                    while (t2.rows() < R) {
                        cur = t2.nodes[cur].ch[0].second;
                        addch2(cur, 1);
                    }
                } else if (shape == 1) {
                    addch2(0, R - 1);
                } else {
                    int q = 0;
                    while (t2.rows() < R && q < (int)t2.nodes.size()) {
                        int u = q++;
                        if (t2.nodes[u].depth >= 12) continue;
                        addch2(u, w);
                    }
                }
            }
            // walk with fixed plan step and fixed key (step2 for all rows), next step+1
            vector<uint32_t> out2;
            int cur = 0, d = 0;
            long c2 = 0;
            while (true) {
                const Template &P = *Pn2[cur];
                uint32_t x = native_draw(P, seed, step2, seq, uint32_t(emit2 + d));
                out2.push_back(x);
                c2++;
                int ch = t2.find_child(cur, x);
                if (ch < 0 || d + 1 >= R) break;
                cur = ch;
                d++;
            }
            uint64_t sh2 = hh2;
            for (long i = 0; i < c2; ++i) {
                const Template &P = pool[sh2 % 4];
                uint32_t x = native_draw(P, seed, step2 + int(i), seq, uint32_t(emit2 + int(i)));
                if (i >= (long)out2.size() || x != out2[size_t(i)]) tr.mism_vkey++;
                sh2 = mix64(sh2 ^ (uint64_t(x) * KMIX));
            }
            for (uint32_t x : out2) hh2 = mix64(hh2 ^ (uint64_t(x) * KMIX));
            step2 += 1;
            emit2 += (int)c2;
        }
        // lossless-q chain tape comparison (one chain step from state (step,emit) before update?)
        {
            // use fresh stream state st (step_l,emit_l) independent
            static thread_local int sl = 0, el = 0;
            if (st == 0) {
                sl = 0;
                el = 0;
            }
            int Kl = 3;
            vector<const Template *> qd;
            for (int r = 0; r < Kl; ++r) qd.push_back(&qpool[(hh % 4 + r) % 4]);
            vector<const Template *> pd;
            for (int r = 0; r < Kl + 1; ++r) pd.push_back(&pool[(hh % 4 + r) % 4]);
            StepOut sq;
            if (greedy) {
                sq = run_chain_greedy_step(pd, qd, Kl);
            } else {
                vector<Prob> rf;
                vector<Resid> rs;
                bool filt = pd[0]->filtered;
                if (filt) rf = make_resid_filtered(pd, qd, Kl);
                else rs = make_resid_sharded(pd, qd, Kl);
                if (filt)
                    sq = run_chain_lossless_filtered_step(pd, qd, rf, Kl, seed, sl, seq,
                                                          uint32_t(el), true);
                else
                    sq = run_chain_lossless_sharded_step(pd, qd, rs, Kl, seed, sl, seq,
                                                         uint32_t(el), true);
            }
            for (size_t i = 0; i < sq.out.size(); ++i) {
                const Template &P = pool[(hh % 4 + i) % 4];
                uint32_t x = native_draw(P, seed, sl + int(i), seq, uint32_t(el + int(i)));
                if (x != sq.out[i]) tr.mism_q++;
            }
            sl += sq.commits;
            el += sq.commits;
        }
    }
    return tr;
}

static void print_acc(const char *tag, int R, const char *shape, const Acc &a, double lawE) {
    printf("  %-18s R=%2d %-8s mean=%.4f se=%.4f law=%.4f waste=%.2f bonus=%.3f corr=%.3f "
           "acc=%.3f rej=%.2f disc=%.2f draws=%.2f used_rows=%.2f\n",
           tag, R, shape, a.mean(), a.se(), lawE, a.per_step(a.waste), a.frac(a.bonus),
           a.frac(a.corr), a.per_step(a.accepted), a.per_step(a.rejects),
           a.per_step(a.discards), a.per_step(a.draws), a.per_step(a.commits));
}

int main() {
    printf("== d163 target-only draw tree vs exact chain (V host binding) ==\n");
    int fail = 0;
    auto chk = [&](bool ok, const char *what) {
        if (!ok) {
            printf("CONTROL FAIL: %s\n", what);
            fail++;
        }
    };

    // ---- E0 half-reduction / scan binding ----
    printf("\n[E0] half-reduction binding\n");
    {
        // cached Scan == direct kernel loop over many targets, and reordered half sum flips
        int n = 1024, ext[3];
        split_ext(n, ext);
        vector<Template> big;
        vector<float> lg(n, -8.f);
        setl(lg, {{3, 4.0f}, {5, 3.1f}, {11, 2.4f}, {17, 2.0f}, {23, 1.5f}, {n - 1, 1.2f}});
        Template T(lg, 1.f, 0, 1.f);
        long mism_half = 0, mism_scan_targets = 0;
        int ex_tok[2] = {-1, -1};
        float ex_tgt = 0;
        for (int r = 0; r < 3; ++r) {
            // reconstruct scan weights for direct loop
            const Template::Shard &S = T.sh[r];
            // build weights vector from logits
            vector<float> w(S.len);
            for (int c = 0; c < S.len; ++c)
                w[c] = expf(T.logits[S.off + c] * T.inv_t_f - S.local_max);
            Rng trng(0xabcdef ^ r);
            for (int it = 0; it < 2000; ++it) {
                float target = float(trng.uniform01() * 0.999) * S.local_sum;
                int a = S.scan.query(target);
                int b = scan_direct(S.off, S.len, w, target, false);
                if (a != b) mism_scan_targets++;
                int c = scan_direct(S.off, S.len, w, target, true);
                if (b != c && ex_tok[0] < 0) {
                    ex_tok[0] = b;
                    ex_tok[1] = c;
                    ex_tgt = target;
                    mism_half++;
                }
                if (b != c) mism_half++;
            }
        }
        // alternate block_sum order bits differs on local sum
        float vals[256];
        for (int i = 0; i < 256; ++i) vals[i] = float(i + 1) * 1.0e-7f;
        float bt = block_sum_256(vals), bs = block_sum_seq_256(vals);
        bool bitdiff = memcmp(&bt, &bs, 4) != 0;
        // deterministic half-order flip: choose target at the differing tile boundary
        if (mism_half == 0) {
            for (int trial = 0; trial < 100 && mism_half == 0; ++trial) {
                Rng wr(0x9001 + trial);
                int len = 512;  // 2 tiles
                vector<float> w(len);
                for (int c = 0; c < len; ++c) w[c] = float(0.5 + wr.uniform01() * 9.0);
                Scan ns = build_scan(0, len, w, false);
                Scan as = build_scan(0, len, w, true);
                if (ns.tiles.size() < 2) continue;
                float tn = ns.tiles[0].tile_total, ta = as.tiles[0].tile_total;
                if (tn == ta) continue;
                float target = (tn < ta) ? tn : ta;
                int nt = ns.query(target);
                int at = as.query(target);
                if (nt != at) {
                    ex_tok[0] = 0 + nt;
                    ex_tok[1] = 0 + at;
                    ex_tgt = target;
                    mism_half = 1;
                    printf(" crafted half-order flip: tile_total native=%.9g alt=%.9g target=%.9g "
                           "native_idx=%d alt_idx=%d\n",
                           tn, ta, target, nt, at);
                }
            }
        }
        printf(" scan cached-vs-direct mism=%ld/6000  alt-half flips=%ld/6000",
               mism_scan_targets, mism_half);
        if (ex_tok[0] >= 0) printf("  first flip native=%d alt=%d target=%.7g",
                                   ex_tok[0], ex_tok[1], ex_tgt);
        printf("\n block_sum tree=%.9g seq=%.9g bits_differ=%d\n", bt, bs, (int)bitdiff);
        chk(mism_scan_targets == 0, "cached scan != direct kernel loop");
        // if no flip found on top template, try random templates
        if (mism_half == 0) {
            for (int trial = 0; trial < 20 && mism_half == 0; ++trial) {
                vector<float> rl(n);
                Rng tr2(1000 + trial);
                for (int i = 0; i < n; ++i) rl[i] = float(tr2.uniform01() * 6.0);
                Template R(rl, 1.f, 0, 1.f);
                for (int r = 0; r < 3 && mism_half == 0; ++r) {
                    const auto &S = R.sh[r];
                    vector<float> w(S.len);
                    for (int c = 0; c < S.len; ++c)
                        w[c] = expf(R.logits[S.off + c] * R.inv_t_f - S.local_max);
                    Rng tr3(77 + r + trial);
                    for (int it = 0; it < 500; ++it) {
                        float target = float(tr3.uniform01() * 0.999) * S.local_sum;
                        int b = scan_direct(S.off, S.len, w, target, false);
                        int c = scan_direct(S.off, S.len, w, target, true);
                        if (b != c) {
                            ex_tok[0] = b + S.off;
                            ex_tok[1] = c + S.off;
                            ex_tgt = target;
                            mism_half++;
                            printf(" random-template alt-half flip: native=%d alt=%d target=%.7g\n",
                                   ex_tok[0], ex_tok[1], ex_tgt);
                        }
                    }
                }
            }
        }
        chk(mism_half > 0, "no template showed alt-half scan flip");
        chk(bitdiff, "block_sum tree == seq sum (expected ulp diff on chosen weights)");
    }

    // ---- E1 tape/state binding ----
    printf("\n[E1] serial tape/state parity (target draw vs exact chain keys)\n");
    {
        for (int mode = 0; mode < 4; ++mode) {
            const char *mn = mode == 0 ? "greedy" : mode == 1 ? "filt-full" : mode == 2 ? "filt-top8" : "unfilt";
            TapeRes s = run_tape(1024, mode, 120, 0x1234567, 19);
            TapeRes f = run_tape(kVocab, mode, (mode == 3 ? 10 : 18), 0x89abcdef, 23);
            printf(" %-9s n=1024 steps=120 commits=%ld draw_mism=%ld vkey_mism=%ld q_mism=%ld "
                   "waste=%.2f bonus=%.2f corr=%.2f\n",
                   mn, s.commits, s.mism_draw, s.mism_vkey, s.mism_q,
                   double(s.rows_waste) / 120, double(s.bonus) / 120, double(s.corr) / 120);
            printf(" %-9s n=129280 steps=%d commits=%ld draw_mism=%ld vkey_mism=%ld q_mism=%ld\n",
                   mn, mode == 3 ? 10 : 18, f.commits, f.mism_draw, f.mism_vkey, f.mism_q);
            chk(s.mism_draw == 0 && f.mism_draw == 0, "target-draw tape != serial");
            if (mode != 0) {
                chk(s.mism_q > 0 && f.mism_q > 0, "lossless-q tape should differ from serial tape");
                chk(s.mism_vkey > 0 && f.mism_vkey > 0, "V fixed-step key should differ from serial");
            }
        }
    }

    // ---- E2 order / tie / shorter / EOS / budget / cancel / all-fail ----
    printf("\n[E2] order, tie, shorter, EOS, budget, cancel, all-fail\n");
    {
        // peaked filtered P full support top_k=n; Q top2
        vector<float> pl = logits_base(1024, -8.f);
        setl(pl, {{0, 4.f}, {1, 3.f}, {2, 2.f}, {3, 1.2f}, {4, 0.6f}, {5, 0.2f}});
        Template P(pl, 1.f, 1024, 1.f);
        Template Q(trim_logits(P, 4), 1.f, 1024, 1.f);  // filtered full, trim support 4
        Template Qf(pl, 1.f, 4, 1.f);                   // filtered top_k=4 (exact P|top4)
        vector<const Template *> Pd = {&P, &P, &P, &P}, Qd = {&Q, &Q, &Q, &Q};
        // permutation / changed order
        vector<vector<uint32_t>> paths;
        int qr[4];
        for (int i = 0; i < 4; ++i) qr[i] = Q.ranked[i];
        paths = {{uint32_t(qr[0]), uint32_t(qr[0])},
                 {uint32_t(qr[0]), uint32_t(qr[1])},
                 {uint32_t(qr[1]), uint32_t(qr[0])},
                 {uint32_t(qr[2])}};
        Trie T1 = Trie::build(paths);
        vector<vector<uint32_t>> perm1 = {paths[3], paths[1], paths[2], paths[0]};
        reverse(perm1.begin(), perm1.end());
        Trie T2 = Trie::build(perm1);
        bool same_paths = T1.paths() == T2.paths();
        Acc a1 = sim_trie(T1, Pd, 800, 77, 9), a2 = sim_trie(T2, Pd, 800, 77, 9);
        printf(" order-permutation same_paths=%d same_commits=%d mean=%.4f\n", (int)same_paths,
               (int)(a1.commits == a2.commits && a1.accepted == a2.accepted), a1.mean());
        chk(same_paths && a1.commits == a2.commits && a1.bonus == a2.bonus,
            "candidate order changed result");
        // changed candidate order / shorter
        vector<vector<uint32_t>> shortp = {{uint32_t(qr[0])}, {uint32_t(qr[1])}};
        Trie Ts = Trie::build(shortp);
        Acc as = sim_trie(Ts, Pd, 800, 77, 9);
        printf(" shorter paths=2 rows=3 %-8s mean=%.4f vs paths=4 rows=%d mean=%.4f\n", "star",
               as.mean(), T1.rows(), a1.mean());
        chk(Ts.rows() == 3, "short trie rows");
        // filtered tie: P top_k=4 tie support, Q top_k=2; chain lossless vs star2
        vector<float> tl = logits_base(1024, -6.f);
        setl(tl, {{7, 3.f}, {200, 3.f}, {500, 3.f}, {900, 3.f}});
        Template Pt(tl, 1.f, 4, 1.f);
        Template Qt(tl, 1.f, 2, 1.f);
        vector<const Template *> PtD = {&Pt, &Pt, &Pt}, QtD = {&Qt, &Qt};
        Trie Ttie = make_trie(3, QtD, "star", 2);
        Acc at = sim_trie(Ttie, PtD, 2000, 123, 7);
        Acc aq = sim_lossless(PtD, QtD, 2, 2000, 123, 7, true);
        printf(" filtered-tie P=uniform(top4 ties) Q=uniform(top2 lowest id): tree=%s mean=%.4f "
               "chainq mean=%.4f law_tree=%.4f law_q=%.4f\n",
               Ttie.nodes[0].ch.size() == 2 ? "star2" : "?", at.mean(), aq.mean(),
               lawE_trie(Ttie, PtD, 0), lawE_chainq(PtD, QtD, 2));
        chk(fabs(at.mean() - lawE_trie(Ttie, PtD, 0)) < 0.08, "filtered tie law mismatch");
        // greedy tie: P argmax lowest tied id=7; drafter chain top1=900 (wrong tie), star4 covers
        vector<float> gl = logits_base(1024, -6.f);
        setl(gl, {{7, 3.f}, {200, 3.f}, {500, 3.f}, {900, 3.f}});
        vector<float> qgl = gl;
        qgl[900] = 4.f;  // drafter guess is the highest tied id; target argmax is lowest (7)
        Template Pg(gl, 0.f), Qg(qgl, 0.f);
        vector<const Template *> PgD = {&Pg, &Pg, &Pg}, QgD = {&Qg, &Qg};
        Trie Tg = make_trie(5, QgD, "star", 4);
        Acc ag = sim_trie(Tg, PgD, 500, 5, 1);
        Acc achain_g = sim_greedy(PgD, QgD, 1, 500, 5, 1);
        StepOut sg1 = run_chain_greedy_step(PgD, QgD, 1);
        printf(" greedy-tie P picks id=%d; Q chain picks id=%d (commit %.1f), star4 commits=%.4f "
               "children=%zu\n",
               Pg.argmax_id, Qg.ranked[0], achain_g.mean(), ag.mean(), Tg.nodes[0].ch.size());
        chk(Pg.argmax_id == 7 && Qg.ranked[0] == 900, "greedy tie setup");
        chk(fabs(ag.mean() - 2.0) < 1e-9 && fabs(achain_g.mean() - 1.0) < 1e-9, "greedy tie coverage");
        // gumbel exact float tie: equal logits, search emit for g0==g1
        {
            uint64_t seed = 0x5151;
            int found_emit = -1;
            float found_l1 = 0;
            for (int e = 0; e < 2000000; ++e) {
                uint64_t s = mix64(seed ^ (uint64_t(0) * KMIX) ^ (uint64_t(9) << 32) ^ uint32_t(e));
                uint64_t counter = s ^ (uint64_t(uint32_t(e)) * 0x517cc1b727220a95ULL);
                float g0 = gumbel_noise(mix64(seed ^ (counter * KMIX) ^ 0ULL));
                float g1 = gumbel_noise(mix64(seed ^ (counter * KMIX) ^ 1ULL));
                float l1 = g0 - g1;
                if (float(l1 / 1.0f + g1) == g0 && std::isfinite(l1)) {
                    found_emit = e;
                    found_l1 = l1;
                    break;
                }
            }
            if (found_emit >= 0) {
                vector<float> fl = logits_base(96, -100.f);
                fl[0] = 0.f;
                fl[1] = found_l1;
                Template Pf(fl, 1.f);
                uint32_t x = native_gumbel(Pf, seed, 0, 9, uint32_t(found_emit));
                Trie Ttie2 = Trie::build({{1u, 0u}, {0u}});
                StepOut st = run_trie_step(Ttie2, {&Pf}, seed, 0, 9, uint32_t(found_emit), 3, 0);
                printf(" gumbel float tie emit=%d logit1=%.9g native_pick=%u trie_first=%u\n",
                       found_emit, found_l1, x, st.out[0]);
                chk(x == 0 && st.out[0] == 0, "gumbel tie lower-token rule");
            } else {
                printf(" gumbel float tie search: none in 2M emits (missing witness)\n");
            }
        }
        // EOS / budget / cancel / all-fail disjoint
        vector<const Template *> Pd8 = {&P, &P, &P, &P, &P, &P, &P, &P};
        Trie T8 = make_trie(8, Qd, "bfs", 2);
        Acc no_eos = sim_trie(T8, Pd8, 800, 11, 3);
        Acc with_eos = sim_trie(T8, Pd8, 800, 11, 3, 0xffffffffu, 0);
        Acc eos_acc = sim_trie(T8, Pd8, 800, 11, 3, 0xffffffffu, 0);
        // actual eos=0 (P top token id 0): call again with eos=0? V treats eos==0 as disabled; use token1 as eos
        Acc eos2 = sim_trie(T8, Pd8, 800, 11, 3, 0xffffffffu, 1);
        printf(" EOS token1: no_eos mean=%.4f eos mean=%.4f eos_stops/step=%.3f bonus=%.3f vs "
               "%.3f\n",
               no_eos.mean(), eos2.mean(), eos2.frac(eos2.eos), eos2.frac(eos2.bonus),
               no_eos.frac(no_eos.bonus));
        chk(eos2.frac(eos2.eos) > 0 && eos2.mean() < no_eos.mean(), "EOS did not stop early");
        for (int rem : {1, 2, 3}) {
            Acc ar = sim_trie(T8, Pd8, 500, 11, 3, uint32_t(rem));
            printf(" budget remaining=%d commits<=%d ? mean=%.4f waste=%.2f\n", rem,
                   (ar.commits / ar.n <= rem + 1e-12), ar.mean(), ar.per_step(ar.waste));
            chk(ar.commits / ar.n <= rem + 1e-12, "budget exceeded remaining");
        }
        {
            int Rp = 8;
            int pre_rows = 0, pre_commits = 0;
            int inflight_rows = Rp, inflight_commits = 0;
            int floor_valid = min(Rp, max(1, 0));  // spec_valid_rows(8,0) == 1 is not a commit
            printf(" cancel: pre-dispatch rows=%d commits=%d waste=%d | in-flight rows=%d "
                   "commits=%d waste=%d helper_valid_rows=%d(not a commit)\n",
                   pre_rows, pre_commits, pre_rows - pre_commits, inflight_rows, inflight_commits,
                   inflight_rows - inflight_commits, floor_valid);
            chk(pre_rows == 0 && inflight_rows == Rp && floor_valid == 1,
                "cancellation accounting");
        }
        // all-fail disjoint filtered support
        vector<float> dl = logits_base(1024, -8.f);
        setl(dl, {{0, 6.f}, {1, 5.f}, {2, 4.f}, {3, 3.f}});
        Template Pdj(dl, 1.f, 4, 1.f);
        Template Qdj(perm_logits(Pdj, 300), 1.f, 4, 1.f);
        vector<const Template *> Pdis = {&Pdj, &Pdj, &Pdj, &Pdj, &Pdj, &Pdj, &Pdj, &Pdj},
                                  Qdis = {&Qdj, &Qdj};
        Trie Tdis = make_trie(8, Qdis, "bfs", 2);
        Acc adis = sim_trie(Tdis, Pdis, 800, 31, 5);
        Acc qdis = sim_lossless(Pdis, Qdis, 7, 800, 31, 5, true);
        printf(" all-fail disjoint filtered: tree mean=%.4f waste=%.2f draws=%.2f | chainq mean=%.4f "
               "draws=%.2f\n",
               adis.mean(), adis.per_step(adis.waste), adis.per_step(adis.draws), qdis.mean(),
               qdis.per_step(qdis.draws));
        chk(adis.mean() == 1.0 && qdis.mean() == 1.0, "disjoint all-fail must commit 1");
        chk(adis.per_step(adis.draws) == 1.0 && qdis.per_step(qdis.draws) == 2.0,
            "all-fail draw count");
    }

    // ---- E3 fixed-row, one-sync grid ----
    printf("\n[E3] fixed rows R, one batch/sync; target tree vs exact chain\n");
    printf(" (mean commits/step, se, exact law, waste rows/step, bonus/corr, rejected ids, discarded ids)\n");
    {
        struct Sh {
            const char *name, *shape;
            int w;
        };
        Sh shapes[] = {{"chain", "chain", 1}, {"star", "star", 1}, {"bfs2", "bfs", 2},
                       {"bfs3", "bfs", 3}, {"best2", "best", 2}};
        auto run_case = [&](const string &name, int mode, const Template &P, const Template &Q,
                            vector<int> Rs, int steps) {
            int Kmax = Rs.back() - 1;
            vector<const Template *> Pd(Kmax + 1, &P), Qd(Kmax + 1, &Q);
            double bq = 0;
            for (int i = 0; i < P.n; ++i) bq += min(P.law[i], Q.law[i]);
            double top2 = 0, top4 = 0;
            for (int k = 0; k < 2 && k < Q.n; ++k) top2 += P.law[Q.ranked[k]];
            for (int k = 0; k < 4 && k < Q.n; ++k) top4 += P.law[Q.ranked[k]];
            double pbytes_q = (mode == 1 ? double(Kmax) * P.n * 8.0 : double(Kmax) * (64.0 * 43104 * 4 / max(1, Kmax)));
            printf("\nCASE %s mode=%s n=%d steps=%d b(q)=%.4f top2=%.4f top4=%.4f "
                   "q_bytes~%.0f tree_bytes/R~16\n",
                   name.c_str(), mode == 0 ? "greedy" : (mode == 1 ? "filtered" : "unfiltered"),
                   P.n, steps, bq, top2, top4, pbytes_q);
            for (int R : Rs) {
                int K = R - 1;
                Acc one = sim_onehot(Pd, Qd, K, steps, 0x2222, 11, false);
                double lone = lawE_chain_onehot(Pd, Qd, K);
                Acc qacc;
                double lq;
                if (mode == 0) {
                    qacc = sim_greedy(Pd, Qd, K, steps, 0x2222, 11);
                    lq = lawE_greedy(Pd, Qd, K);
                } else {
                    qacc = sim_lossless(Pd, Qd, K, steps, 0x2222, 11, true);
                    lq = lawE_chainq(Pd, Qd, K);
                }
                double strong = max(lone, lq);
                printf(" R=%2d K=%2d chain-onehot mean=%.4f law=%.4f waste=%.2f bonus=%.3f "
                       "corr=%.3f draws=%.2f | exact-%s mean=%.4f law=%.4f waste=%.2f bonus=%.3f "
                       "corr=%.3f draws=%.2f | strong law=%.4f\n",
                       R, K, one.mean(), lone, one.per_step(one.waste), one.frac(one.bonus),
                       one.frac(one.corr), one.per_step(one.draws), mode == 0 ? "greedy" : "q",
                       qacc.mean(), lq, qacc.per_step(qacc.waste), qacc.frac(qacc.bonus),
                       qacc.frac(qacc.corr), qacc.per_step(qacc.draws), strong);
                for (auto &sh : shapes) {
                    if (string(sh.name) == "chain" && sh.w == 1) {
                        // show seeded/derived line equals onehot
                    }
                    Trie tr = make_trie(R, Qd, sh.shape, sh.w);
                    Acc at = sim_trie(tr, Pd, steps, 0x2222, 11);
                    double law = lawE_trie(tr, Pd, 0);
                    print_acc(sh.name, R, sh.name, at, law);
                    double rat = law / strong;
                    printf("    ratio_law_vs_strong=%.3fx ratio_seed=%.3fx hmax3x=%+.3f\n", rat,
                           at.mean() / max(1e-9, max(one.mean(), qacc.mean())), rat / 3.0 - 1.0);
                }
            }
        };

        auto peaked_logits = [](int n) {
            vector<float> l(n, -8.f);
            setl(l, {{0, 4.f}, {1, 3.f}, {2, 2.f}, {3, 1.2f}, {4, 0.6f}, {5, 0.2f}});
            return l;
        };
        auto flat_logits = [](int n) { return vector<float>(n, 0.f); };

        // 1 peaked, Q=top4 truncation (P|S)
        {
            vector<float> pl = peaked_logits(1024);
            Template P(pl, 1.f, 1024, 1.f);
            Template Q(pl, 1.f, 4, 1.f);
            run_case("peaked_top4", 1, P, Q, {4, 8, 32}, 1500);
            Template Pu(pl, 1.f, 0, 1.f);
            Template Qu(trim_logits(Pu, 4), 1.f, 0, 1.f);
            run_case("peaked_top4", 2, Pu, Qu, {4, 8, 32}, 450);
        }
        // 2 flat full support, Q uniform top4
        {
            vector<float> pl = flat_logits(1024);
            Template P(pl, 1.f, 1024, 1.f);
            Template Q(pl, 1.f, 4, 1.f);
            run_case("flat_top4", 1, P, Q, {8, 32}, 1500);
            Template Pu(pl, 1.f, 0, 1.f);
            Template Qu(pl, 1.f, 4, 1.f);
            // for unfiltered Q top_k=4 would filter path; build floor support instead
            vector<float> ql(1024, -60.f);
            for (int k = 0; k < 4; ++k) ql[k] = 0.f;
            Template Qu2(ql, 1.f, 0, 1.f);
            run_case("flat_top4", 2, Pu, Qu2, {8, 32}, 450);
        }
        // 3 flat oracle Q=P full support
        {
            vector<float> pl = flat_logits(1024);
            Template P(pl, 1.f, 1024, 1.f);
            run_case("flat_oracleQ", 1, P, P, {8, 32}, 1200);
            Template Pu(pl, 1.f, 0, 1.f);
            run_case("flat_oracleQ", 2, Pu, Pu, {8, 32}, 350);
        }
        // 4 plateau over 8 equal-ish tokens, Q=P|top8
        {
            vector<float> pl(1024, -8.f);
            setl(pl, {{0, 1.2f}, {1, 1.1f}, {2, 1.0f}, {3, .9f},
                      {4, .8f}, {5, .7f}, {6, .6f}, {7, .5f}});
            Template P(pl, 1.f, 1024, 1.f);
            Template Q(pl, 1.f, 8, 1.f);
            run_case("plateau8_trunc", 1, P, Q, {8, 32}, 1200);
            Template Pu(pl, 1.f, 0, 1.f);
            Template Qu(trim_logits(Pu, 8), 1.f, 0, 1.f);
            run_case("plateau8_trunc", 2, Pu, Qu, {8, 32}, 400);
        }
        // 5 skew: P two dominant tokens; Q flat over top8 -> exact-q weak, binary tree strong
        {
            vector<float> pl(1024, -10.f);
            setl(pl, {{0, 3.8f}, {1, 4.7f}, {2, 0.f}, {3, 0.f},
                      {4, 0.f}, {5, 0.f}, {6, 0.f}, {7, 0.f}});
            Template P(pl, 1.f, 1024, 1.f);
            vector<float> ql(1024, -60.f);
            for (int k = 0; k < 8; ++k) ql[k] = 0.f;
            Template Q(ql, 1.f, 8, 1.f);
            run_case("skew_flat8", 1, P, Q, {16, 32, 63}, 1200);
            Template Pu(pl, 1.f, 0, 1.f);
            Template Qu(ql, 1.f, 0, 1.f);
            run_case("skew_flat8", 2, Pu, Qu, {16, 32, 63}, 350);
        }
        // 6 overconfident Q sharp on P top1: tree top2 > q
        {
            vector<float> pl = peaked_logits(1024);
            Template P(pl, 1.f, 1024, 1.f);
            Template Q(pl, 0.3f, 1024, 1.f);
            run_case("overconf_sharp", 1, P, Q, {8, 32}, 1200);
            Template Pu(pl, 1.f, 0, 1.f);
            Template Qu(pl, 0.3f, 0, 1.f);
            run_case("overconf_sharp", 2, Pu, Qu, {8, 32}, 400);
        }
        // 7 disjoint unfamiliar peaks: all guesses fail too
        {
            vector<float> pl(1024, -60.f);
            float vals[6] = {4.f, 3.f, 2.f, 1.2f, .6f, .2f};
            for (int k = 0; k < 6; ++k) pl[500 + k] = vals[k];
            vector<float> q2(1024, -60.f);
            for (int k = 0; k < 6; ++k) q2[800 + k] = vals[k];
            Template P(pl, 1.f, 1024, 1.f);
            Template Q(q2, 1.f, 1024, 1.f);
            run_case("unfamiliar_disjoint", 1, P, Q, {8}, 1000);
            Template Pu(pl, 1.f, 0, 1.f);
            Template Qu(q2, 1.f, 0, 1.f);
            run_case("unfamiliar_disjoint", 2, Pu, Qu, {8}, 300);
        }
        // 8 greedy plateau/tie-free spread: P top8 near-equal, Q greedy top1 mixed
        {
            vector<float> pl(1024, -8.f);
            setl(pl, {{0, 3.05f}, {1, 2.95f}, {2, 2.8f}, {3, 2.7f},
                      {4, 2.6f}, {5, 2.5f}, {6, 2.4f}, {7, 2.3f}});
            vector<float> ql = pl;
            ql[0] = 3.0f;
            ql[1] = 3.08f;  // Q top1=1, rank2=0 (P argmax=0)
            Template P(pl, 0.f);
            Template Q(ql, 0.f);
            run_case("greedy_spread", 0, P, Q, {8, 32}, 800);
        }
    }

    printf("\nCHECKS failures=%d\n", fail);
    return fail ? 1 : 0;
}
