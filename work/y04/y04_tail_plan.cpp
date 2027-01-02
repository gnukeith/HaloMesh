// y04_tail_plan.cpp -- Y04 parallel DSpine2 tail plan: host planner + adoption loop,
// deterministic native shim, exact wire schedule, negative controls.
//
// Inputs (read-only): reference-v8/kernels, cycle/y03/y03_predtable.cpp.
// No HIP, no network, no weights, no external agents. Development CPU only.
//
// build: g++ -O2 -std=c++20 -o y04_tail_plan y04_tail_plan.cpp
// run:   taskset -c 10 ./y04_tail_plan [--shim=exact|wmma|blind|wrongowner]
//        exact       : the plan as designed (all checks must pass)
//        wmma        : negative control, emulate the >16-row tile order
//        blind       : negative control, adopt a guessed row without the hit check
//        wrongowner  : negative control, sample on a rank that does not own the depth
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

// ---------------------------------------------------------------- constants
namespace real {  // reference-v8/kernels, values used for COST accounting only
constexpr int kHidden = 5120;           // runtime_internal.hpp:36
constexpr uint32_t kPass1TopK = 1024;   // runtime_internal.hpp:83
constexpr uint32_t kInlineMax = 96;     // halomesh_transport.h:73
constexpr uint64_t kModeBytes = 65536;  // collectives.cpp:16, runtime_internal.hpp:144
constexpr uint32_t kMaxRowDotM = 16;    // hip/dense.hip:690 (m<=16 -> row-dot path)
}  // namespace real

namespace shim {  // reduced geometry; structure preserved, absolute values are not
constexpr int H = 64;        // kHidden
constexpr int INTER = 96;    // local_inter; 3 shards of 32 (dense.hip:251 needs k%32==0)
constexpr int SHARD = 32;
constexpr int KCAND = 8;     // kDspine2Pass1TopK
constexpr int VOCAB = 96;    // 3 head shards of 32
constexpr int BLOCK = 8;     // kDspine2Block
constexpr int SLOTS = 16;    // kDspine2Slots
}  // namespace shim

// ---------------------------------------------------------------- bf16 / rng
inline uint16_t to_bf16(float v) {  // hm_rdma_f32_to_bf16_rne, rdma_fabric.cpp:1835
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu))
        return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
inline float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline uint64_t mix64(uint64_t x) {  // dspine2_mix64, dspine2.cpp:23
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
struct Rng {  // math.cpp:191-199
    uint64_t state;
    explicit Rng(uint64_t s) : state(s) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
struct RngGen {  // bounded deterministic model builder (unsigned wrap only)
    uint64_t s;
    explicit RngGen(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return double(next() >> 11) * 0x1.0p-53; }
    double normal() {
        double u = 0.0;
        for (int i = 0; i < 4; ++i) u += uniform();
        return (u - 2.0) * 1.7320508075688772;
    }
};

// ---------------------------------------------------------------- reductions
// One row of hip/dense.hip dense_rows<M> / dspine2_cand_dot: 4 accumulators indexed
// by j%4, K loop step=lane..k/8 step 32, lane sum (a0+a1)+(a2+a3), then the
// descending XOR butterfly (wave.hpp:52-61 == the __shfl_xor 16,8,4,2,1 branch).
// Row bits are independent of M as long as M stays on the row-dot path.
float wave_dot(const float *x, const float *w, int k, bool perturb) {
    const int groups = k / 8;
    float lane[32];
    for (int L = 0; L < 32; ++L) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int step = L; step < groups; step += 32)
            for (int j = 0; j < 8; ++j)
                acc[j & 3] = std::fma(w[step * 8 + j], x[step * 8 + j], acc[j & 3]);
        lane[L] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    if (perturb) {  // stand-in for the >16-row persistent_prefill/WMMA tile order
        float s = 0.f;
        for (int L = 0; L < 32; ++L) s += lane[L];
        return s;
    }
    float v[32];
    std::memcpy(v, lane, sizeof(v));
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float t[32];
        std::memcpy(t, v, sizeof(t));
        for (int L = 0; L < 32; ++L) v[L] = t[L] + t[L ^ mask];
    }
    return v[0];
}
// transport reduce3.hpp: rank_add(rank_add(p0,p1),p2) in rank order, NaN-priority.
inline float rank_add(float a, float b) { return a != a ? a + a : a + b; }
inline float reduce3(float p0, float p1, float p2) { return rank_add(rank_add(p0, p1), p2); }

// ---------------------------------------------------------------- model
struct Model {
    std::vector<uint16_t> gh, uh;      // [SLOTS*(BLOCK-1)][INTER] hoisted GU_h
    std::vector<uint16_t> gue;         // [VOCAB][2*INTER] GU_e cache
    std::vector<float> wdown[3];       // [H][SHARD] per rank
    std::vector<uint16_t> head[3];     // [VOCAB/3][H] per rank
    std::vector<uint16_t> xnorm;       // [SLOTS*BLOCK][H]
    std::vector<float> rms_all;        // [SLOTS*(BLOCK-1)]
    float tail_scale1 = 0.37f;
};

Model make_model(uint64_t seed) {
    RngGen g(seed);
    Model M;
    const size_t gh_n = size_t(shim::SLOTS) * (shim::BLOCK - 1) * shim::INTER;
    M.gh.resize(gh_n);
    M.uh.resize(gh_n);
    for (auto &v : M.gh) v = to_bf16(float(0.5 * g.normal()));
    for (auto &v : M.uh) v = to_bf16(float(0.5 * g.normal()));
    M.gue.resize(size_t(shim::VOCAB) * 2 * shim::INTER);
    for (auto &v : M.gue) v = to_bf16(float(0.5 * g.normal()));
    for (int r = 0; r < 3; ++r) {
        M.wdown[r].resize(size_t(shim::H) * shim::SHARD);
        for (auto &v : M.wdown[r]) v = float(g.normal() / std::sqrt(double(shim::SHARD)));
        M.head[r].resize(size_t(shim::VOCAB / 3) * shim::H);
        for (auto &v : M.head[r]) v = to_bf16(float(g.normal() / std::sqrt(double(shim::H))));
    }
    M.xnorm.resize(size_t(shim::SLOTS) * shim::BLOCK * shim::H);
    for (auto &v : M.xnorm) v = to_bf16(float(g.normal()));
    M.rms_all.resize(size_t(shim::SLOTS) * (shim::BLOCK - 1));
    for (auto &v : M.rms_all) v = float(0.6 + 0.3 * g.uniform());
    return M;
}

struct Slot { uint32_t count = 0; uint32_t anchor = 0; };
struct Batch { std::vector<Slot> slots; uint32_t size() const { return uint32_t(slots.size()); } };
struct SampleParams { float temperature = 1.0f; uint32_t top_k = 0; float top_p = 0.f; uint64_t seed = 7; uint32_t seq_id = 3; uint32_t emitted = 0; };

// pass-1 merged shortlist, per rank (each rank merges locally, dspine2.cpp:1161)
struct Pass1 { std::vector<uint32_t> ids; std::vector<float> vals; };  // [bs*BLOCK][KCAND]

// ---------------------------------------------------------------- row compute
struct RowPartials {
    std::vector<float> down[3];   // [H]
    std::vector<float> score[3];  // [KCAND]
};
struct Row {
    std::vector<uint16_t> hcorr;  // [H]
    std::vector<float> scores;    // [KCAND]
};

void act_row(const Model &M, uint32_t b, uint32_t j, uint32_t tok, std::vector<float> &act) {
    act.resize(shim::INTER);
    const size_t hoff = (size_t(b) * (shim::BLOCK - 1) + (j - 1)) * shim::INTER;
    const uint16_t *ge = &M.gue[size_t(tok) * 2 * shim::INTER];
    const uint16_t *ue = ge + shim::INTER;
    for (int c = 0; c < shim::INTER; ++c) {
        const float g = from_bf16(to_bf16(from_bf16(M.gh[hoff + c]) + from_bf16(ge[c])));
        const float u = from_bf16(to_bf16(from_bf16(M.uh[hoff + c]) + from_bf16(ue[c])));
        act[c] = from_bf16(to_bf16((g / (1.f + std::exp(-g))) * u));  // k_dspine2_tail_step_act
    }
}

void down_partial(const Model &M, int rank, const std::vector<float> &act, std::vector<float> &out,
                  bool perturb) {
    out.resize(shim::H);
    for (int h = 0; h < shim::H; ++h)
        out[h] = wave_dot(act.data(), &M.wdown[rank][size_t(h) * shim::SHARD], shim::SHARD, perturb);
}

// k_dspine2_tail_rms_align: 256-thread block, 8 wave partials, fixed tree.
void rms_align(const Model &M, uint32_t b, uint32_t j, const std::vector<uint16_t> &down,
               std::vector<uint16_t> &hcorr) {
    hcorr.resize(shim::H);
    const uint16_t *hb = &M.xnorm[(size_t(b) * shim::BLOCK + j) * shim::H];
    float ss[256];
    for (int t = 0; t < 256; ++t) {
        float acc = 0.f;
        for (int d = t; d < shim::H; d += 256) {
            const uint16_t m = to_bf16(from_bf16(hb[d]) + M.tail_scale1 * from_bf16(down[d]));
            hcorr[d] = m;
            const float mf = from_bf16(m);
            acc = std::fma(mf, mf, acc);
        }
        ss[t] = acc;
    }
    float wave[8];
    for (int w = 0; w < 8; ++w) {
        float v[32];
        for (int L = 0; L < 32; ++L) v[L] = ss[w * 32 + L];
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float t[32];
            std::memcpy(t, v, sizeof(t));
            for (int L = 0; L < 32; ++L) v[L] = t[L] + t[L ^ mask];
        }
        wave[w] = v[0];
    }
    const float block = ((wave[0] + wave[1]) + (wave[2] + wave[3])) +
                        ((wave[4] + wave[5]) + (wave[6] + wave[7]));
    const float rms_corr = std::sqrt(std::fmax(block / float(shim::H), 1e-8f));
    const float scale = M.rms_all[size_t(b) * (shim::BLOCK - 1) + (j - 1)] / rms_corr;
    for (int d = 0; d < shim::H; ++d) hcorr[d] = to_bf16(from_bf16(hcorr[d]) * scale);
}

void score_partial(const Model &M, int rank, const std::vector<uint16_t> &hcorr,
                   const uint32_t *cand, std::vector<float> &out, bool perturb) {
    out.assign(shim::KCAND, 0.f);
    std::vector<float> x(shim::H);
    for (int d = 0; d < shim::H; ++d) x[d] = from_bf16(hcorr[d]);
    const int off = rank * (shim::VOCAB / 3), rows = shim::VOCAB / 3;
    for (int c = 0; c < shim::KCAND; ++c) {
        const uint32_t gid = cand[c];
        if (gid >= uint32_t(shim::VOCAB)) { out[c] = -INFINITY; continue; }
        if (gid < uint32_t(off) || gid >= uint32_t(off + rows)) { out[c] = 0.f; continue; }
        std::vector<float> w(shim::H);
        for (int d = 0; d < shim::H; ++d) w[d] = from_bf16(M.head[rank][size_t(gid - off) * shim::H + d]);
        out[c] = wave_dot(x.data(), w.data(), shim::H, perturb);
    }
}

// ---------------------------------------------------------------- cost model
struct Cost {
    uint32_t rounds = 0;      // allreduce phases + inline exchanges
    uint32_t exchanges = 0;
    uint64_t wire = 0;        // bytes a single rank puts on the wire
    uint32_t launches = 0;
    void add(const Cost &o) { rounds += o.rounds; exchanges += o.exchanges; wire += o.wire; launches += o.launches; }
};

struct Fabric {
    Cost cost;
    std::vector<std::string> seq[3];
    bool perturb = false;   // negative control: emulate the >16-row tile order
    bool modesplit = false; // control: force sub/super-threshold split

    void note(int rank, const char *kind, uint64_t len) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s:%llu", kind, (unsigned long long)len);
        seq[rank].push_back(buf);
    }
    // OutputReduction fp32->bf16, real geometry (collectives.cpp:404-468)
    void down(int groups, uint32_t rows) {
        const uint64_t payload = uint64_t(rows) * real::kHidden * 4u;
        const bool two = payload >= real::kModeBytes;
        for (int r = 0; r < 3; ++r) note(r, "down", payload);
        cost.rounds += two ? 2u : 1u;
        cost.wire += two ? payload : 2u * payload;
        cost.launches += (rows + real::kMaxRowDotM - 1u) / real::kMaxRowDotM;
        (void)groups;
    }
    // F32HostReduction fp32->fp32 (collectives.cpp:504-532)
    void score(int groups, uint32_t rows) {
        const uint64_t n = uint64_t(rows) * real::kPass1TopK;
        const uint64_t pad = (n + 31u) & ~uint64_t(31);
        const bool two = n * 4u >= real::kModeBytes;
        for (int r = 0; r < 3; ++r) note(r, "score", pad * 4u);
        cost.rounds += two ? 2u : 1u;
        cost.wire += two ? pad * 4u : 2u * pad * 4u;
        cost.launches += uint32_t(groups);
    }
    void act_rms(int groups) { cost.launches += 2u * uint32_t(groups); }
    void agree(uint32_t len) {
        for (int r = 0; r < 3; ++r) note(r, "agree", len);
        cost.rounds += 1u;
        cost.exchanges += 1u;
        cost.wire += 2ull * len;
    }
    bool order_ok() const {
        return seq[0] == seq[1] && seq[1] == seq[2];
    }
};

// ---------------------------------------------------------------- selection
struct Sel {
    int status = 0;
    uint32_t tok = 0;
    double prob = 0.0;
    uint32_t sq_count = 0;
    std::vector<uint32_t> sq_ids;
    std::vector<double> sq_probs;
};

inline double exp_skew(double v, int rank, int ulps) {
    double e = std::exp(v);
    for (int i = 0; i < ulps * rank; ++i) e = std::nextafter(e, e > 0 ? 1e300 : -1e300);
    return e;
}

// build_distribution (math.cpp:428) -- documented semantics, hot-set fast path not modelled.
void build_dist(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                std::vector<double> &probs, int rank, int ulps) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (logits[i] > logits[best]) best = i;
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) maxv = std::max(maxv, double(logits[i]) * inv_t);
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (!use_top_p && keep == n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            probs[size_t(i)] = exp_skew(double(logits[i]) * inv_t - maxv, rank, ulps);
            sum += probs[size_t(i)];
        }
        if (!(sum > 0.0)) { probs.assign(size_t(n), 0.0); probs[0] = 1.0; return; }
        const double inv = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv;
        return;
    }
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[size_t(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const double ka = double(logits[a]) * inv_t, kb = double(logits[b]) * inv_t;
        if (ka != kb) return ka > kb;
        return a < b;  // equal keys keep ascending candidate index
    });
    int cut = keep;
    if (use_top_p) {
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += exp_skew(double(logits[order[size_t(i)]]) * inv_t - maxv, rank, ulps);
            if (cum >= double(top_p)) { cut = i + 1; break; }
        }
    }
    std::vector<double> e(static_cast<size_t>(cut));
    double sum = 0.0;
    for (int i = 0; i < cut; ++i) {
        e[size_t(i)] = exp_skew(double(logits[order[size_t(i)]]) * inv_t - maxv, rank, ulps);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) { probs[size_t(order[0])] = 1.0; return; }
    for (int i = 0; i < cut; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

uint32_t sample_dist(const std::vector<double> &probs, Rng &rng) {  // math.cpp:674
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    const double u = rng.uniform01() * total;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

// dspine2_select_token, dspine2.cpp:304
Sel select_token(const uint32_t *ids, const float *scores, uint32_t k, bool greedy,
                 const SampleParams &sp, uint64_t step_id, uint32_t depth, int rank, int ulps) {
    Sel s;
    if (!k) { s.status = 1; return s; }
    if (greedy) {
        uint32_t best_id = UINT32_MAX;
        float best_v = -INFINITY;
        for (uint32_t i = 0; i < k; ++i) {
            if (ids[i] >= uint32_t(shim::VOCAB) || !std::isfinite(scores[i])) continue;
            if (best_id == UINT32_MAX || scores[i] > best_v ||
                (scores[i] == best_v && ids[i] < best_id)) {
                best_v = scores[i];
                best_id = ids[i];
            }
        }
        if (best_id >= uint32_t(shim::VOCAB)) { s.status = 2; return s; }
        double denom = 0.0;
        for (uint32_t i = 0; i < k; ++i) {
            if (ids[i] >= uint32_t(shim::VOCAB) || !std::isfinite(scores[i])) continue;
            denom += std::exp(double(scores[i]) - double(best_v));
        }
        s.prob = (denom >= 1.0 && std::isfinite(denom)) ? 1.0 / denom : 0.0;
        s.tok = best_id;
        return s;
    }
    std::vector<uint32_t> vids;
    std::vector<float> vsc;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= uint32_t(shim::VOCAB) || !std::isfinite(scores[i])) continue;
        vids.push_back(ids[i]);
        vsc.push_back(scores[i]);
    }
    if (vids.empty()) { s.status = 2; return s; }
    std::vector<double> probs;
    build_dist(vsc.data(), int(vsc.size()), sp.temperature, sp.top_k, sp.top_p, probs, rank, ulps);
    if (probs.size() != vids.size()) { s.status = 2; return s; }
    s.sq_count = uint32_t(vids.size());
    s.sq_ids = vids;
    s.sq_probs = probs;
    Rng rng(mix64(sp.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(sp.seq_id) << 32) ^
                   (uint64_t(sp.emitted) * 131u + 1000u + depth)));
    const uint32_t idx = sample_dist(probs, rng);
    if (idx >= vids.size() || !(probs[idx] > 0.0)) { s.status = 2; return s; }
    s.prob = probs[idx];
    s.tok = vids[idx];
    return s;
}

// ---------------------------------------------------------------- plan
struct Plan {
    uint32_t P = 0;
    std::vector<std::vector<uint32_t>> guess;  // [bs*BLOCK] predecessor guesses, j>=2
    bool operator==(const Plan &o) const { return P == o.P && guess == o.guess; }
};

enum class GuessMode { Best, Worst, First };

Plan build_plan(const Pass1 &p1, const Batch &B, const std::vector<uint8_t> &target_k,
                uint32_t P, GuessMode mode) {
    Plan p;
    p.P = P;
    p.guess.assign(size_t(B.size()) * shim::BLOCK, {});
    for (uint32_t b = 0; b < B.size(); ++b) {
        for (uint32_t j = 2; j < shim::BLOCK; ++j) {
            if (j >= target_k[b]) continue;
            const size_t off = (size_t(b) * shim::BLOCK + (j - 1)) * shim::KCAND;
            std::vector<uint32_t> idx;
            for (uint32_t c = 0; c < shim::KCAND; ++c) {
                const uint32_t id = p1.ids[off + c];
                if (id >= uint32_t(shim::VOCAB) || !std::isfinite(p1.vals[off + c])) continue;
                idx.push_back(c);
            }
            std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t c) {
                const float va = p1.vals[off + a], vc = p1.vals[off + c];
                if (va != vc) return mode == GuessMode::Worst ? va < vc : va > vc;
                return p1.ids[off + a] < p1.ids[off + c];
            });
            if (mode == GuessMode::First) {  // adversarial: keep pass-1 wire order
                idx.clear();
                for (uint32_t c = 0; c < shim::KCAND; ++c)
                    if (p1.ids[off + c] < uint32_t(shim::VOCAB)) idx.push_back(c);
            }
            auto &g = p.guess[size_t(b) * shim::BLOCK + j];
            for (uint32_t i = 0; i < idx.size() && g.size() < P; ++i) g.push_back(p1.ids[off + idx[i]]);
        }
    }
    return p;
}

// ---------------------------------------------------------------- walks
struct WalkOut {
    int status = 0;
    std::vector<uint32_t> tok;    // [bs*BLOCK]
    std::vector<uint8_t> have;    // [bs*BLOCK]
    std::vector<int> owner;        // [bs*BLOCK] rank whose selection was adopted
    std::vector<std::vector<uint16_t>> hcorr;
    std::vector<std::vector<float>> scores;
    std::vector<std::vector<uint32_t>> sq_ids;   // per (b,j) sparse-Q ids, rank 0 view
    std::vector<std::vector<double>> sq_probs;
    Cost cost;
    uint32_t hits = 0, misses = 0;
    std::vector<std::string> seq[3];
    bool order_ok = true;
};

struct Ctx {
    const Model &M;
    const Batch &B;
    std::vector<Pass1> p1;             // per rank
    std::vector<uint8_t> target_k;     // agreed per slot
    bool greedy = true;
    SampleParams sp;
    uint64_t step_id = 11;
    int ulps = 0;                      // per-rank libm skew for sampled mode
    bool blind = false;                // negative control: adopt without the hit check
    bool wrong_owner = false;          // negative control: sample on the wrong rank
    Fabric fab;
    Ctx(const Model &m, const Batch &b) : M(m), B(b) {}
};

// One concatenated FP32 payload per rank, ONE elementwise rank-ordered reduce3 pass,
// BF16 out for the down projection and FP32 out for the scores. This is exactly the
// batched-collective semantics: per-element association is independent of the payload
// size, so a row's bits do not depend on how many rows share the collective.
void reduce_rows(Ctx &c, const std::vector<std::pair<uint32_t, uint32_t>> &rows,
                 const std::vector<uint32_t> &toks, std::vector<Row> &out, bool log, int groups) {
    out.assign(rows.size(), Row());
    if (rows.empty()) return;
    const size_t R = rows.size();
    std::vector<std::vector<float>> part(3, std::vector<float>(R * shim::H));
    std::vector<std::vector<float>> acts(R);
    for (size_t i = 0; i < R; ++i) {
        act_row(c.M, rows[i].first, rows[i].second, toks[i], acts[i]);
        std::vector<float> p;
        for (int r = 0; r < 3; ++r) {
            down_partial(c.M, r, acts[i], p, c.fab.perturb);
            std::memcpy(&part[r][i * shim::H], p.data(), shim::H * sizeof(float));
        }
    }
    std::vector<uint16_t> down(R * shim::H);
    for (size_t i = 0; i < R * shim::H; ++i)
        down[i] = to_bf16(reduce3(part[0][i], part[1][i], part[2][i]));
    if (log) c.fab.down(groups, uint32_t(R));
    for (size_t i = 0; i < R; ++i) {
        std::vector<uint16_t> d(down.begin() + long(i * shim::H),
                                down.begin() + long((i + 1) * shim::H));
        rms_align(c.M, rows[i].first, rows[i].second, d, out[i].hcorr);
    }
    std::vector<std::vector<float>> spart(3, std::vector<float>(R * shim::KCAND));
    for (size_t i = 0; i < R; ++i) {
        const size_t off = (size_t(rows[i].first) * shim::BLOCK + rows[i].second) * shim::KCAND;
        std::vector<float> p;
        for (int r = 0; r < 3; ++r) {
            score_partial(c.M, r, out[i].hcorr, &c.p1[0].ids[off], p, c.fab.perturb);
            std::memcpy(&spart[r][i * shim::KCAND], p.data(), shim::KCAND * sizeof(float));
        }
    }
    std::vector<float> all(R * shim::KCAND);
    for (size_t i = 0; i < R * shim::KCAND; ++i)
        all[i] = reduce3(spart[0][i], spart[1][i], spart[2][i]);
    if (log) c.fab.score(groups, uint32_t(R));
    for (size_t i = 0; i < R; ++i)
        out[i].scores.assign(all.begin() + long(i * shim::KCAND),
                             all.begin() + long((i + 1) * shim::KCAND));
}

// The original per-depth walk (dspine2.cpp:1907-2075), faithful control flow.
WalkOut baseline_walk(Ctx &c) {
    WalkOut w;
    const uint32_t bs = c.B.size();
    w.tok.assign(size_t(bs) * shim::BLOCK, 0);
    w.have.assign(size_t(bs) * shim::BLOCK, 0);
    w.owner.assign(size_t(bs) * shim::BLOCK, -1);
    w.hcorr.assign(size_t(bs) * shim::BLOCK, {});
    w.scores.assign(size_t(bs) * shim::BLOCK, {});
    w.sq_ids.assign(size_t(bs) * shim::BLOCK, {});
    w.sq_probs.assign(size_t(bs) * shim::BLOCK, {});
    uint32_t eff_max = 0;
    for (uint32_t b = 0; b < bs; ++b) eff_max = std::max(eff_max, uint32_t(c.target_k[b]));
    // slot-0 selection + agreement
    std::vector<Sel> s0(3);
    for (int r = 0; r < 3; ++r) {
        const size_t off = size_t(0) * shim::BLOCK * shim::KCAND;
        (void)off;
    }
    for (uint32_t b = 0; b < bs; ++b) {
        const size_t off = size_t(b) * shim::BLOCK * shim::KCAND;
        std::vector<Sel> loc(3);
        for (int r = 0; r < 3; ++r)
            loc[r] = select_token(&c.p1[r].ids[off], &c.p1[r].vals[off], shim::KCAND, c.greedy, c.sp,
                                  c.step_id, 0, r, c.ulps);
        int codes[3] = {loc[0].status, loc[1].status, loc[2].status};
        std::sort(codes, codes + 3);
        for (int cd : codes)
            if (cd) { w.status = cd; }
        if (w.status) break;
        const int owner = 0;
        w.owner[size_t(b) * shim::BLOCK] = owner;
        w.tok[size_t(b) * shim::BLOCK] = loc[owner].tok;
        w.have[size_t(b) * shim::BLOCK] = 1;
        w.sq_ids[size_t(b) * shim::BLOCK] = loc[owner].sq_ids;
        w.sq_probs[size_t(b) * shim::BLOCK] = loc[owner].sq_probs;
    }
    c.fab.agree(4u + 4u * bs);
    if (w.status) { w.cost = c.fab.cost; for (int r = 0; r < 3; ++r) w.seq[r] = c.fab.seq[r]; w.order_ok = c.fab.order_ok(); return w; }
    for (uint32_t j = 1; j < eff_max; ++j) {
        std::vector<std::pair<uint32_t, uint32_t>> rows;
        std::vector<uint32_t> toks;
        for (uint32_t b = 0; b < bs; ++b) {
            rows.push_back({b, j});
            toks.push_back(w.tok[size_t(b) * shim::BLOCK + j - 1]);
        }
        c.fab.act_rms(int(bs));
        std::vector<Row> red;
        reduce_rows(c, rows, toks, red, true, int(bs));
        for (uint32_t b = 0; b < bs; ++b) {
            const size_t slot = size_t(b) * shim::BLOCK + j;
            w.hcorr[slot] = red[b].hcorr;
            w.scores[slot] = red[b].scores;
        }
        std::vector<Sel> pick(3);
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= c.target_k[b]) continue;
            const size_t slot = size_t(b) * shim::BLOCK + j;
            const size_t off = size_t(b) * shim::BLOCK * shim::KCAND + size_t(j) * shim::KCAND;
            std::vector<Sel> loc(3);
            for (int r = 0; r < 3; ++r)
                loc[r] = select_token(&c.p1[r].ids[off], w.scores[slot].data(), shim::KCAND,
                                      c.greedy, c.sp, c.step_id, j, r, c.ulps);
            int codes[3] = {loc[0].status, loc[1].status, loc[2].status};
            std::sort(codes, codes + 3);
            for (int cd : codes)
                if (cd && !w.status) w.status = cd;
            if (w.status) break;
            const int owner = c.wrong_owner ? 1 : (c.greedy ? 0 : int(j % 3));
            w.owner[slot] = owner;
            w.tok[slot] = loc[owner].tok;
            w.have[slot] = 1;
            w.sq_ids[slot] = loc[owner].sq_ids;
            w.sq_probs[slot] = loc[owner].sq_probs;
        }
        c.fab.agree(4u + 4u * bs + 4u);
        if (w.status) break;
    }
    c.fab.agree(8u);  // hybrid suffix-extension exchange (finish_hybrid)
    w.cost = c.fab.cost;
    for (int r = 0; r < 3; ++r) w.seq[r] = c.fab.seq[r];
    w.order_ok = c.fab.order_ok();
    return w;
}

// The parallel plan: one batched down + one batched score for all depths, then adoption.
WalkOut plan_walk(Ctx &c, const std::vector<Plan> &plans) {
    WalkOut w;
    const uint32_t bs = c.B.size();
    w.tok.assign(size_t(bs) * shim::BLOCK, 0);
    w.have.assign(size_t(bs) * shim::BLOCK, 0);
    w.owner.assign(size_t(bs) * shim::BLOCK, -1);
    w.hcorr.assign(size_t(bs) * shim::BLOCK, {});
    w.scores.assign(size_t(bs) * shim::BLOCK, {});
    w.sq_ids.assign(size_t(bs) * shim::BLOCK, {});
    w.sq_probs.assign(size_t(bs) * shim::BLOCK, {});
    for (int r = 1; r < 3; ++r)
        if (!(plans[r] == plans[0])) { w.status = 99; w.order_ok = false; return w; }
    const Plan &plan = plans[0];
    uint32_t eff_max = 0;
    for (uint32_t b = 0; b < bs; ++b) eff_max = std::max(eff_max, uint32_t(c.target_k[b]));
    // ---- slot 0, identical to the original
    for (uint32_t b = 0; b < bs; ++b) {
        const size_t off = size_t(b) * shim::BLOCK * shim::KCAND;
        std::vector<Sel> loc(3);
        for (int r = 0; r < 3; ++r)
            loc[r] = select_token(&c.p1[r].ids[off], &c.p1[r].vals[off], shim::KCAND, c.greedy, c.sp,
                                  c.step_id, 0, r, c.ulps);
        int codes[3] = {loc[0].status, loc[1].status, loc[2].status};
        std::sort(codes, codes + 3);
        for (int cd : codes)
            if (cd) w.status = cd;
        if (w.status) break;
        w.owner[size_t(b) * shim::BLOCK] = 0;
        w.tok[size_t(b) * shim::BLOCK] = loc[0].tok;
        w.have[size_t(b) * shim::BLOCK] = 1;
        w.sq_ids[size_t(b) * shim::BLOCK] = loc[0].sq_ids;
        w.sq_probs[size_t(b) * shim::BLOCK] = loc[0].sq_probs;
    }
    c.fab.agree(4u + 4u * bs);
    if (w.status) { w.cost = c.fab.cost; for (int r = 0; r < 3; ++r) w.seq[r] = c.fab.seq[r]; w.order_ok = c.fab.order_ok(); return w; }

    // ---- frozen up-front row set: depth 1 exact + P guesses per depth >= 2
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, size_t> index;
    std::vector<std::pair<uint32_t, uint32_t>> rows;
    std::vector<uint32_t> toks;
    for (uint32_t b = 0; b < bs; ++b) {
        if (1u < c.target_k[b]) {
            index[{b, 1u, w.tok[size_t(b) * shim::BLOCK]}] = rows.size();
            rows.push_back({b, 1u});
            toks.push_back(w.tok[size_t(b) * shim::BLOCK]);
        }
        for (uint32_t j = 2; j < shim::BLOCK && j < c.target_k[b]; ++j)
            for (uint32_t g : plan.guess[size_t(b) * shim::BLOCK + j]) {
                if (index.count({b, j, g})) continue;
                index[{b, j, g}] = rows.size();
                rows.push_back({b, j});
                toks.push_back(g);
            }
    }
    const int groups = int(rows.size());
    c.fab.act_rms(groups);
    std::vector<Row> pre;
    reduce_rows(c, rows, toks, pre, true, groups);

    // ---- adoption chain
    for (uint32_t j = 1; j < eff_max; ++j) {
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= c.target_k[b]) continue;
            const size_t slot = size_t(b) * shim::BLOCK + j;
            const uint32_t prev = w.tok[slot - 1];
            auto it = index.find({b, j, prev});
            if ((it != index.end() || c.blind) && !index.empty()) {
                const size_t i = it != index.end() ? it->second
                                                   : index.begin()->second;  // blind: wrong row
                w.hcorr[slot] = pre[i].hcorr;
                w.scores[slot] = pre[i].scores;
                ++w.hits;
            } else {
                // exact original single-predecessor path for this depth
                std::vector<std::pair<uint32_t, uint32_t>> one{{b, j}};
                std::vector<uint32_t> one_tok{prev};
                c.fab.act_rms(1);
                std::vector<Row> r1;
                reduce_rows(c, one, one_tok, r1, true, 1);
                w.hcorr[slot] = r1[0].hcorr;
                w.scores[slot] = r1[0].scores;
                ++w.misses;
            }
            const size_t off = size_t(b) * shim::BLOCK * shim::KCAND + size_t(j) * shim::KCAND;
            std::vector<Sel> loc(3);
            for (int r = 0; r < 3; ++r)
                loc[r] = select_token(&c.p1[r].ids[off], w.scores[slot].data(), shim::KCAND,
                                      c.greedy, c.sp, c.step_id, j, r, c.ulps);
            int codes[3] = {loc[0].status, loc[1].status, loc[2].status};
            std::sort(codes, codes + 3);
            for (int cd : codes)
                if (cd && !w.status) w.status = cd;
            if (w.status) break;
            const int owner = c.wrong_owner ? 1 : (c.greedy ? 0 : int(j % 3));
            w.owner[slot] = owner;
            w.tok[slot] = loc[owner].tok;
            w.have[slot] = 1;
            w.sq_ids[slot] = loc[owner].sq_ids;
            w.sq_probs[slot] = loc[owner].sq_probs;
        }
        if (w.status) break;
        if (c.greedy) continue;  // greedy agreements are batched below
        c.fab.agree(4u + 4u * bs + 4u);
    }
    if (c.greedy) {
        const uint32_t payload = 4u + 4u * bs * (eff_max ? eff_max - 1u : 0u);
        const uint32_t n = (payload + real::kInlineMax - 1u) / real::kInlineMax;
        for (uint32_t i = 0; i < n; ++i) c.fab.agree(std::min(payload - i * real::kInlineMax, real::kInlineMax));
    }
    c.fab.agree(8u);
    w.cost = c.fab.cost;
    for (int r = 0; r < 3; ++r) w.seq[r] = c.fab.seq[r];
    w.order_ok = c.fab.order_ok();
    return w;
}

// ---------------------------------------------------------------- comparison
int failures = 0;
void check(bool ok, const char *what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

bool same_bits(const WalkOut &a, const WalkOut &b, std::string *why) {
    if (a.status != b.status) { *why = "status differs"; return false; }
    if (a.tok != b.tok) { *why = "adopted draft tokens differ"; return false; }
    if (a.have != b.have) { *why = "adoption mask differs"; return false; }
    if (a.owner != b.owner) { *why = "adoption owner rank differs"; return false; }
    for (size_t i = 0; i < a.hcorr.size(); ++i) {
        if (!a.have[i]) continue;  // inactive slots: the plan skips rows the original computes
        if (a.hcorr[i] != b.hcorr[i]) { *why = "h_corr bits differ at slot " + std::to_string(i); return false; }
        if (a.scores[i].size() != b.scores[i].size()) { *why = "score width differs"; return false; }
        for (size_t k = 0; k < a.scores[i].size(); ++k)
            if (std::memcmp(&a.scores[i][k], &b.scores[i][k], sizeof(float)) != 0) {
                *why = "score bits differ at slot " + std::to_string(i);
                return false;
            }
        if (a.sq_ids[i] != b.sq_ids[i] || a.sq_probs[i] != b.sq_probs[i]) {
            *why = "sparse Q differs at slot " + std::to_string(i);
            return false;
        }
    }
    return true;
}

void print_cost(const char *tag, const WalkOut &w) {
    std::printf("    %-9s rounds=%-3u exchanges=%-3u wire/rank=%-9llu launches=%-4u hits=%-3u misses=%-3u order_ok=%d\n",
                tag, w.cost.rounds, w.cost.exchanges, (unsigned long long)w.cost.wire, w.cost.launches,
                w.hits, w.misses, int(w.order_ok));
}

Batch make_batch(uint32_t bs, const std::vector<uint32_t> &counts) {
    Batch B;
    for (uint32_t b = 0; b < bs; ++b) B.slots.push_back(Slot{counts[b], b});
    return B;
}

void make_pass1(const Model &M, const Batch &B, std::vector<Pass1> &out, uint64_t seed, int ulps,
                bool inject_invalid, bool inject_tie) {
    RngGen g(seed);
    out.assign(3, Pass1());
    for (int r = 0; r < 3; ++r) {
        out[r].ids.resize(size_t(B.size()) * shim::BLOCK * shim::KCAND);
        out[r].vals.resize(size_t(B.size()) * shim::BLOCK * shim::KCAND);
    }
    // one shared candidate universe, three rank shards of head rows
    for (uint32_t b = 0; b < B.size(); ++b)
        for (uint32_t j = 0; j < shim::BLOCK; ++j)
            for (uint32_t c = 0; c < shim::KCAND; ++c) {
                const size_t off = (size_t(b) * shim::BLOCK + j) * shim::KCAND + c;
                const uint32_t id = uint32_t(g.next() % shim::VOCAB);
                float v = float(g.normal());
                if (inject_tie && c >= 2 && c <= 3) v = 0.25f;  // exact tie pair
                for (int r = 0; r < 3; ++r) {
                    out[r].ids[off] = id;
                    out[r].vals[off] = v;
                }
            }
    if (ulps) {  // synthetic divergence of a rank's locally merged pass-1 scores
        for (uint32_t b = 0; b < B.size(); ++b)
            for (uint32_t j = 0; j < shim::BLOCK; ++j) {
                const size_t off = (size_t(b) * shim::BLOCK + j) * shim::KCAND;
                for (int r = 1; r < 3; ++r) std::swap(out[r].vals[off], out[r].vals[off + 1]);
            }
    }
    if (inject_invalid) {
        const size_t off = (size_t(0) * shim::BLOCK + 1) * shim::KCAND + 3;
        for (int r = 0; r < 3; ++r) { out[r].ids[off] = UINT32_MAX; out[r].vals[off] = -INFINITY; }
    }
    (void)M;
}

}  // namespace

int main(int argc, char **argv) {
    std::string mode = "exact";
    for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], "--shim=", 7) == 0) mode = argv[i] + 7;
    const bool blind = mode == "blind";
    const bool wmma = mode == "wmma";
    const bool wrong_owner = mode == "wrongowner";

    std::printf("== Y04 parallel DSpine2 tail plan: planner + adoption + wire schedule ==\n");
    std::printf("shim=%s  (reduced geometry H=%d INTER=%d KCAND=%d VOCAB=%d; costs use real 5120/1024)\n\n",
                mode.c_str(), shim::H, shim::INTER, shim::KCAND, shim::VOCAB);

    const Model M = make_model(0x51DE5EEDULL);

    // ---------------------------------------------------------------- T1
    std::printf("T1 greedy, bs=1 and bs=8, ragged depths: plan == original, bit for bit\n");
    for (uint32_t bs : {1u, 8u}) {
        std::vector<uint32_t> counts;
        for (uint32_t b = 0; b < bs; ++b) counts.push_back(2u + (b * 3u) % 7u);
        Batch B = make_batch(bs, counts);
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xA11CEULL + bs, 0, false, false);
        std::vector<uint8_t> tk;
        for (uint32_t b = 0; b < bs; ++b) tk.push_back(uint8_t(counts[b]));
        std::vector<Plan> plans(3);
        for (int r = 0; r < 3; ++r) plans[r] = build_plan(p1[r], B, tk, 3, GuessMode::Best);
        Ctx cb(M, B); cb.p1 = p1; cb.target_k = tk; cb.greedy = true;
        WalkOut base = baseline_walk(cb);
        Ctx cp(M, B); cp.p1 = p1; cp.target_k = tk; cp.greedy = true;
        cp.blind = blind; cp.fab.perturb = wmma; cp.wrong_owner = wrong_owner;
        WalkOut plan = plan_walk(cp, plans);
        std::string why;
        const bool same = same_bits(base, plan, &why);
        std::printf("  bs=%u eff depths=%u\n", bs, unsigned(*std::max_element(tk.begin(), tk.end())));
        print_cost("original", base);
        print_cost("plan", plan);
        if (!same) std::printf("    first difference: %s\n", why.c_str());
        check(same, "plan reproduces the original tail exactly (h_corr, scores, sparse Q, tokens)");
        check(base.order_ok && plan.order_ok, "all three ranks issued the identical collective sequence");
        check(plan.hits + plan.misses > 0, "adoption chain executed");
    }

    // ---------------------------------------------------------------- T2
    std::printf("\nT2 sampled with per-rank libm skew: ownership preserved\n");
    for (uint32_t bs : {1u, 8u}) {
        std::vector<uint32_t> counts;
        for (uint32_t b = 0; b < bs; ++b) counts.push_back(2u + (b * 5u) % 7u);
        Batch B = make_batch(bs, counts);
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xB0BULL + bs, 0, false, false);
        std::vector<uint8_t> tk;
        for (uint32_t b = 0; b < bs; ++b) tk.push_back(uint8_t(counts[b]));
        std::vector<Plan> plans(3);
        for (int r = 0; r < 3; ++r) plans[r] = build_plan(p1[r], B, tk, 3, GuessMode::Best);
        Ctx cb(M, B); cb.p1 = p1; cb.target_k = tk; cb.greedy = false; cb.ulps = 2;
        cb.sp.temperature = 0.8f; cb.sp.top_k = 4; cb.sp.top_p = 0.95f;
        WalkOut base = baseline_walk(cb);
        Ctx cp(M, B); cp.p1 = p1; cp.target_k = tk; cp.greedy = false; cp.ulps = 2;
        cp.sp = cb.sp; cp.blind = blind; cp.fab.perturb = wmma; cp.wrong_owner = wrong_owner;
        WalkOut plan = plan_walk(cp, plans);
        std::string why;
        const bool same = same_bits(base, plan, &why);
        std::printf("  bs=%u\n", bs);
        print_cost("original", base);
        print_cost("plan", plan);
        if (!same) std::printf("    first difference: %s\n", why.c_str());
        check(same, "sampled plan reproduces the original (owner-of-depth adoption intact)");
        bool owner_pattern = true;
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 1; j < shim::BLOCK; ++j) {
                const size_t slot = size_t(b) * shim::BLOCK + j;
                if (j < tk[b] && plan.owner[slot] != int(j % 3)) owner_pattern = false;
            }
        check(owner_pattern, "sampled adoption takes depth j's token from rank (j mod 3)");
        check(base.order_ok && plan.order_ok, "identical collective sequence across ranks");
    }

    // ---------------------------------------------------------------- T3
    std::printf("\nT3 adversarial guesses: lowest pass-1 scores chosen, so most depths miss\n");
    {
        const uint32_t bs = 1;
        Batch B = make_batch(bs, {8});
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xC0FFEEULL, 0, false, false);
        std::vector<uint8_t> tk{8};
        std::vector<Plan> plans(3);
        for (int r = 0; r < 3; ++r) plans[r] = build_plan(p1[r], B, tk, 3, GuessMode::Worst);
        Ctx cb(M, B); cb.p1 = p1; cb.target_k = tk; cb.greedy = true;
        WalkOut base = baseline_walk(cb);
        Ctx cp(M, B); cp.p1 = p1; cp.target_k = tk; cp.greedy = true;
        WalkOut plan = plan_walk(cp, plans);
        std::string why;
        print_cost("original", base);
        print_cost("plan", plan);
        check(same_bits(base, plan, &why), "all-miss plan still reproduces the original exactly");
        std::printf("    misses=%u -> the plan pays the batch plus the original path per missed depth\n", plan.misses);
    }

    // ---------------------------------------------------------------- T4
    std::printf("\nT4 invalid ids in the shortlist, exact score ties, wire-order guesses\n");
    {
        const uint32_t bs = 2;
        Batch B = make_batch(bs, {8, 5});
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xD15EA5EULL, 0, true, true);
        std::vector<uint8_t> tk{8, 5};
        std::vector<Plan> plans(3);
        for (int r = 0; r < 3; ++r) plans[r] = build_plan(p1[r], B, tk, 3, GuessMode::First);
        Ctx cb(M, B); cb.p1 = p1; cb.target_k = tk; cb.greedy = true;
        WalkOut base = baseline_walk(cb);
        Ctx cp(M, B); cp.p1 = p1; cp.target_k = tk; cp.greedy = true;
        WalkOut plan = plan_walk(cp, plans);
        std::string why;
        print_cost("original", base);
        print_cost("plan", plan);
        check(same_bits(base, plan, &why), "invalid ids and exact score ties handled identically");
        check(plan.order_ok, "collective order intact with invalid ids present");
    }

    // ---------------------------------------------------------------- T4b
    std::printf("\nT4b sticky error: a whole candidate row is invalid at depth 2\n");
    {
        const uint32_t bs = 1;
        Batch B = make_batch(bs, {8});
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xBADBADULL, 0, false, false);
        for (int r = 0; r < 3; ++r)
            for (uint32_t c = 0; c < shim::KCAND; ++c) {
                const size_t off = (size_t(0) * shim::BLOCK + 2) * shim::KCAND + c;
                p1[r].ids[off] = UINT32_MAX;
                p1[r].vals[off] = -INFINITY;
            }
        std::vector<uint8_t> tk{8};
        std::vector<Plan> plans(3);
        for (int r = 0; r < 3; ++r) plans[r] = build_plan(p1[r], B, tk, 3, GuessMode::Best);
        Ctx cb(M, B); cb.p1 = p1; cb.target_k = tk; cb.greedy = true;
        WalkOut base = baseline_walk(cb);
        Ctx cp(M, B); cp.p1 = p1; cp.target_k = tk; cp.greedy = true;
        WalkOut plan = plan_walk(cp, plans);
        std::string why;
        print_cost("original", base);
        print_cost("plan", plan);
        std::printf("    original status=%d plan status=%d adopted=%zu/%zu\n", base.status, plan.status,
                    size_t(std::count(plan.have.begin(), plan.have.end(), uint8_t(1))), plan.have.size());
        check(base.status != 0, "the original aborts on an all-invalid candidate row");
        check(same_bits(base, plan, &why),
              "the plan returns the same sticky status and adopts the same prefix");
        check(base.order_ok && plan.order_ok, "no rank is left waiting after the abort");
    }

    // ---------------------------------------------------------------- T5
    std::printf("\nT5 plan divergence across ranks must be refused\n");
    {
        const uint32_t bs = 2;
        Batch B = make_batch(bs, {8, 8});
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xE1E1ULL, 1, false, false);  // per-rank value skew
        std::vector<uint8_t> tk{8, 8};
        std::vector<Plan> plans(3);
        for (int r = 0; r < 3; ++r) plans[r] = build_plan(p1[r], B, tk, 3, GuessMode::Best);
        Ctx cp(M, B); cp.p1 = p1; cp.target_k = tk; cp.greedy = true;
        WalkOut plan = plan_walk(cp, plans);
        const bool diverged = !(plans[0] == plans[1] && plans[1] == plans[2]);
        // order invariance: rotating each pass-1 row must not change the plan
        std::vector<Pass1> rot = p1;
        for (int r = 0; r < 3; ++r) {
            const size_t nrows = rot[r].ids.size() / shim::KCAND;
            for (size_t row = 0; row < nrows; ++row) {
                std::rotate(rot[r].ids.begin() + long(row * shim::KCAND),
                            rot[r].ids.begin() + long(row * shim::KCAND + 1),
                            rot[r].ids.begin() + long((row + 1) * shim::KCAND));
                std::rotate(rot[r].vals.begin() + long(row * shim::KCAND),
                            rot[r].vals.begin() + long(row * shim::KCAND + 1),
                            rot[r].vals.begin() + long((row + 1) * shim::KCAND));
            }
        }
        std::vector<Plan> plans_rot(3);
        for (int r = 0; r < 3; ++r) plans_rot[r] = build_plan(rot[r], B, tk, 3, GuessMode::Best);
        check(plans_rot[0] == plans[0], "the plan is invariant to the pass-1 candidate wire order");
        std::printf("    plans identical across ranks: %s\n", diverged ? "no" : "yes");
        check(diverged && plan.status == 99 && !plan.order_ok,
              "rank-divergent guess sets are refused before any collective is issued");
    }

    // ---------------------------------------------------------------- T6
    std::printf("\nT6 mode-crossing control: same rows, sub- and super-65536 B collectives\n");
    {
        const uint32_t bs = 1;
        Batch B = make_batch(bs, {8});
        std::vector<Pass1> p1;
        make_pass1(M, B, p1, 0xF00DULL, 0, false, false);
        std::vector<uint8_t> tk{8};
        Ctx c1(M, B); c1.p1 = p1; c1.target_k = tk; c1.greedy = true;
        std::vector<std::pair<uint32_t, uint32_t>> rows{{0, 1}, {0, 2}, {0, 3}, {0, 4}};
        std::vector<uint32_t> toks{1, 2, 3, 4};
        std::vector<Row> batched, singles;
        reduce_rows(c1, rows, toks, batched, true, 4);
        for (size_t i = 0; i < rows.size(); ++i) {
            std::vector<std::pair<uint32_t, uint32_t>> one{rows[i]};
            std::vector<uint32_t> one_tok{toks[i]};
            std::vector<Row> r1;
            reduce_rows(c1, one, one_tok, r1, true, 1);
            singles.push_back(r1[0]);
        }
        bool same = true;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (batched[i].hcorr != singles[i].hcorr) same = false;
            for (int k = 0; k < shim::KCAND; ++k)
                if (std::memcmp(&batched[i].scores[k], &singles[i].scores[k], sizeof(float)) != 0) same = false;
        }
        std::printf("    one 4-row collective vs four 1-row collectives: h_corr+scores identical=%d\n", int(same));
        check(same, "per-element bits do not depend on the collective's row count or mode");
    }

    // ---------------------------------------------------------------- T7 cost sweep
    std::printf("\nT7 cost sweep, real geometry (counts only, no speed claim)\n");
    std::printf("    plan columns assume a hit rate h; a miss costs exactly the original path for that depth.\n");
    std::printf("    depth 1 cannot miss (its predecessor is the agreed slot-0 token).\n");
    std::printf("    %-3s %-3s %-3s | %-7s %-10s %-8s | %-8s %-8s %-8s | %-11s %-8s\n",
                "bs", "J", "P", "rounds", "wire/rank", "launches", "r(h=1)", "r(h=.8)", "r(h=.5)",
                "p_wire(h=1)", "p_launch");
    for (uint32_t bs : {1u, 8u})
        for (uint32_t J : {4u, 8u})
            for (uint32_t P : {1u, 2u, 3u, 4u, 8u}) {
                Fabric f1;  // one original depth
                f1.act_rms(int(bs));
                f1.down(int(bs), bs);
                f1.score(int(bs), bs);
                f1.agree(4u + 4u * bs + 4u);
                const Cost depth_cost = f1.cost;
                Fabric fx;  // slot-0 agreement + hybrid suffix exchange, both walks
                fx.agree(4u + 4u * bs);
                fx.agree(8u);
                Cost o;
                for (uint32_t j = 1; j < J; ++j) o.add(depth_cost);
                o.add(fx.cost);
                const uint32_t rows = bs * (1u + (J >= 2 ? (J - 2u) * P : 0u));
                Fabric fp;
                fp.act_rms(int(rows));
                fp.down(int(rows), rows);
                fp.score(int(rows), rows);
                const uint32_t payload = 4u + 4u * bs * (J ? J - 1u : 0u);
                const uint32_t nx = (payload + real::kInlineMax - 1u) / real::kInlineMax;
                for (uint32_t i = 0; i < nx; ++i)
                    fp.agree(std::min(payload - i * real::kInlineMax, real::kInlineMax));
                Cost p = fp.cost;
                p.add(fx.cost);
                const uint32_t missable = (J >= 2 ? J - 2u : 0u);
                auto rounds_at = [&](double h) {
                    return p.rounds + uint32_t(std::ceil(double(missable) * (1.0 - h) *
                                                        double(depth_cost.rounds)));
                };
                std::printf("    %-3u %-3u %-3u | %-7u %-10llu %-8u | %-8u %-8u %-8u | %-11llu %-8u\n",
                            bs, J, P, o.rounds, (unsigned long long)o.wire, o.launches, rounds_at(1.0),
                            rounds_at(0.8), rounds_at(0.5), (unsigned long long)p.wire, p.launches);
            }
    std::printf("    sampled mode adds (J-2) agreements to every plan column: see REPORT.\n");

    std::printf("\n== %s (%d failing checks) ==\n", failures ? "FAILURES" : "ALL CHECKS PASSED", failures);
    return failures ? 1 : 0;
}
