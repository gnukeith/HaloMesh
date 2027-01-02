// A03 — exact target selections without projecting or exchanging every verification row.
//
// Lane A03, CPU 2, development machine only. Reads nothing at run time; every constant
// below was taken from ../reference-v8/kernels/runtime/src/runtime_internal.hpp and
// math.cpp and is cited in REPORT.md. No engine target is built, no device is touched.
//
// What this program does
//   T1  reduction-tree identity   : is sum_wave bit-identical to the M>8 shfl_xor tree?
//   T2  tile-row invariance       : is a row's head logit independent of the tile row count
//                                   for m in 1..16 (the dense_rows family)?
//   T3  kernel-family sensitivity : how much does a k-accumulation reorder move a logit, and
//                                   how often does that flip a selection at a given top-2 gap?
//   T4  sampler self-validation   : does the transliterated build_distribution agree with an
//                                   independent brute-force reference and with its own
//                                   full-sort fallback?
//   T5  gate matrix               : ordinary vs deferred/chunked vs greedy vs device-float32
//                                   vs a proposal-only shortcut, over ties, top-k/p, rejection
//                                   positions, EOS, max_tokens and invalidated successors.
//   T6  cost model + measured host per-row cost at the real kVocab.
//
// Build: g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -o a03 a03_target_head.cpp
// Run  : taskset -c 2 ./a03

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------
// Constants, from reference-v8
// ---------------------------------------------------------------------------------------
constexpr int kVocab = 129280;         // runtime_internal.hpp:37
constexpr int kHidden = 5120;          // runtime_internal.hpp:36
constexpr int kWorld = 3;              // HM_ENGINE_WORLD_SIZE
constexpr int kHeadRows = 43104;       // kSpecQMaxHeadRows, = ceil(kVocab/3)
constexpr uint32_t kMaxDraftBlock = 8; // runtime_internal.hpp:102
constexpr uint32_t kSpecMaxRows = 513; // runtime_internal.hpp:124
constexpr uint32_t kMaxBatchLogitsRows = 20; // kGatherBytes/(kVocab*4)
constexpr uint32_t kHeadChunkRows = 256;     // runtime_internal.hpp:269
constexpr uint32_t kSparseQCap = 1024;       // kDspine2Pass1TopK
constexpr uint32_t kPickBytes = 6;           // sizeof(float)+sizeof(uint16_t)
constexpr double kHotCut = 18.0;             // math.cpp hot_cut

// ---------------------------------------------------------------------------------------
// Rng — math.cpp:193
// ---------------------------------------------------------------------------------------
struct Rng {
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

static inline uint64_t mix64(uint64_t x) { // spec.cpp:12
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// ---------------------------------------------------------------------------------------
// bf16 helpers. expand(bf16) is exact, so only the inputs need to be bf16-representable.
// ---------------------------------------------------------------------------------------
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16); // truncation, matching a plain bf16 store
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------------------
// build_distribution — transliteration of math.cpp:428 (host double path)
// ---------------------------------------------------------------------------------------
struct Cand {
    double k;
    double w;
    int id;
};

static inline bool cmp_cand(const Cand &a, const Cand &b) {
    if (a.k != b.k) return a.k > b.k;
    return a.id < b.id;
}

static void sort_hot(std::vector<Cand> &h) {
    const size_t m = h.size();
    if (m < 64) {
        std::sort(h.begin(), h.end(), cmp_cand);
        return;
    }
    std::vector<uint64_t> code(m);
    std::vector<uint32_t> order(m), tmp(m), count(256);
    for (size_t i = 0; i < m; ++i) {
        const double k = h[i].k;
        if (!std::isfinite(k)) {
            std::sort(h.begin(), h.end(), cmp_cand);
            return;
        }
        uint64_t u;
        std::memcpy(&u, &k, sizeof(u));
        if (k == 0.0) u = 0;
        const uint64_t ordered = (u >> 63) ? ~u : (u | 0x8000000000000000ULL);
        code[i] = ~ordered;
        order[i] = uint32_t(i);
    }
    for (int shift = 0; shift < 64; shift += 8) {
        std::fill(count.begin(), count.end(), 0u);
        for (size_t i = 0; i < m; ++i) ++count[(code[order[i]] >> shift) & 0xffu];
        uint32_t sum = 0;
        for (size_t b = 0; b < 256; ++b) {
            const uint32_t c = count[b];
            count[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < m; ++i) {
            const uint32_t idx = order[i];
            tmp[count[(code[idx] >> shift) & 0xffu]++] = idx;
        }
        order.swap(tmp);
    }
    std::vector<Cand> sorted(m);
    for (size_t i = 0; i < m; ++i) sorted[i] = h[order[i]];
    for (size_t i = 0; i < m;) {
        size_t j = i + 1;
        while (j < m && sorted[j].k == sorted[i].k) ++j;
        if (j - i > 1)
            std::sort(sorted.begin() + long(i), sorted.begin() + long(j),
                      [](const Cand &a, const Cand &b) { return a.id < b.id; });
        i = j;
    }
    h.swap(sorted);
}

void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                        float top_p, std::vector<double> &probs) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        const double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (!use_top_p && keep == n) {
        for (int i = 0; i < n; ++i) probs[size_t(i)] = std::exp(double(logits[i]) * inv_t - maxv);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += probs[size_t(i)];
        if (!(sum > 0.0)) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (double(logits[i]) * inv_t > double(logits[best]) * inv_t) best = i;
            probs.assign(size_t(n), 0.0);
            probs[size_t(best)] = 1.0;
            return;
        }
        const double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
        return;
    }
    std::vector<Cand> hot;
    hot.reserve(512);
    const double hot_cut = maxv - kHotCut;
    if (keep < n) {
        for (int i = 0; i < n; ++i) {
            const double kv = double(logits[i]) * inv_t;
            if (kv >= hot_cut) hot.push_back({kv, 0.0, i});
        }
        if (int(hot.size()) >= keep) {
            bool exact_hot = false;
            if (!use_top_p) {
                std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
                std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
                hot.resize(size_t(keep));
                for (auto &c : hot) c.w = std::exp(c.k - maxv);
                exact_hot = true;
            } else {
                const int lim = std::min(int(hot.size()), keep);
                std::partial_sort(hot.begin(), hot.begin() + lim, hot.end(), cmp_cand);
                double total_for_p = 0.0;
                for (int i = 0; i < lim; ++i) {
                    hot[size_t(i)].w = std::exp(hot[size_t(i)].k - maxv);
                    total_for_p += hot[size_t(i)].w;
                }
                double cum = 0.0;
                const double need = double(top_p) * total_for_p;
                int kp = -1;
                for (int i = 0; i < lim; ++i) {
                    cum += hot[size_t(i)].w;
                    if (cum >= need) { kp = i + 1; break; }
                }
                if (kp >= 1) { hot.resize(size_t(kp)); exact_hot = true; }
            }
            if (exact_hot) {
                double sum = 0.0;
                for (const auto &c : hot) sum += c.w;
                if (!(sum > 0.0)) { probs[size_t(hot[0].id)] = 1.0; return; }
                const double inv_sum = 1.0 / sum;
                for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
                return;
            }
        }
    } else {
        for (int i = 0; i < n; ++i)
            probs[size_t(i)] = std::exp(double(logits[i]) * inv_t - maxv);
        double sum_all = 0.0;
        for (int i = 0; i < n; ++i) {
            const double w = probs[size_t(i)];
            sum_all += w;
            const double kv = double(logits[i]) * inv_t;
            if (kv >= hot_cut) hot.push_back({kv, w, i});
        }
        if (!hot.empty()) {
            const int lim = std::min(int(hot.size()), keep);
            const double need = double(top_p) * sum_all;
            int kp = -1;
            size_t best = 0;
            for (size_t i = 1; i < hot.size(); ++i)
                if (cmp_cand(hot[i], hot[best])) best = i;
            if (hot[best].w >= need) { hot[0] = hot[best]; kp = 1; }
            else {
                const int probe = std::min(lim, 64);
                if (lim > probe) {
                    std::partial_sort(hot.begin(), hot.begin() + probe, hot.end(), cmp_cand);
                    double cum = 0.0;
                    for (int i = 0; i < probe; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) { kp = i + 1; break; }
                    }
                }
                if (kp < 1) {
                    sort_hot(hot);
                    double cum = 0.0;
                    for (int i = 0; i < lim; ++i) {
                        cum += hot[size_t(i)].w;
                        if (cum >= need) { kp = i + 1; break; }
                    }
                }
                if (kp >= 1) hot.resize(size_t(kp));
            }
            if (kp >= 1) {
                hot.resize(size_t(kp));
                std::fill(probs.begin(), probs.end(), 0.0);
                double sum = 0.0;
                for (const auto &c : hot) sum += c.w;
                if (!(sum > 0.0)) { probs[size_t(hot[0].id)] = 1.0; return; }
                const double inv_sum = 1.0 / sum;
                for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
                return;
            }
        }
        std::fill(probs.begin(), probs.end(), 0.0);
    }
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(logits[i]) * inv_t; };
    auto cmp_order = [&](int a, int b) {
        const double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    };
    if (keep < n) std::partial_sort(order.begin(), order.begin() + keep, order.end(), cmp_order);
    else std::sort(order.begin(), order.end(), cmp_order);
    if (use_top_p) {
        double sum = 0.0;
        std::vector<double> e(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
            sum += e[size_t(i)];
        }
        double cum = 0.0;
        const double need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)];
            if (cum >= need) { kp = i + 1; break; }
        }
        if (kp < 1) kp = 1;
        keep = kp;
    }
    double sum = 0.0;
    std::vector<double> e(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) { probs[size_t(order[0])] = 1.0; return; }
    for (int i = 0; i < keep; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

// Independent brute-force reference: full sort, no hot set, no probe, no early exits.
// Used only to validate the transliteration above.
void build_distribution_ref(const float *logits, int n, float temperature, uint32_t top_k,
                            float top_p, std::vector<double> &probs) {
    probs.assign(size_t(n), 0.0);
    if (!(temperature > 0.f)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (logits[i] > logits[best]) best = i;
        probs[size_t(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = -INFINITY;
    for (int i = 0; i < n; ++i) maxv = std::max(maxv, double(logits[i]) * inv_t);
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const double ka = double(logits[a]) * inv_t, kb = double(logits[b]) * inv_t;
        if (ka != kb) return ka > kb;
        return a < b;
    });
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    std::vector<double> w(static_cast<size_t>(keep));
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        w[size_t(i)] = std::exp(double(logits[order[size_t(i)]]) * inv_t - maxv);
        sum += w[size_t(i)];
    }
    if (use_top_p) {
        double cum = 0.0;
        const double need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += w[size_t(i)];
            if (cum >= need) { kp = i + 1; break; }
        }
        if (kp < 1) kp = 1;
        keep = kp;
        sum = 0.0;
        for (int i = 0; i < keep; ++i) sum += w[size_t(i)];
    }
    if (!(sum > 0.0)) { probs[size_t(order[0])] = 1.0; return; }
    for (int i = 0; i < keep; ++i) probs[size_t(order[size_t(i)])] = w[size_t(i)] / sum;
}

uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) { // math.cpp:674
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
}// ---------------------------------------------------------------------------------------
// Head GEMM arithmetic model — dense.hip dense_rows<M>, one output column, 32 lanes.
//
// Source facts this model encodes (dense.hip:89-217):
//   groups = k/8; shift = (row*8) % groups when k>=2048 && k%1024==0 && !Cached;
//   lane L visits steps L, L+32, ...; group = (step+shift) % groups;
//   acc[r][j%4] = fmaf(w[j], x[r][j], acc[r][j%4]) for j=0..7 (four FMA chains per row);
//   sum = (acc0+acc1)+(acc2+acc3); then a 32-lane butterfly reduction.
//   The reduction is sum_wave for M<=8 (raw bf16) and a shfl_xor loop for M>8.
// The head is k=5120 and n=head_rows=43104, so `shift` is live and cached_k (=256) is not.
// ---------------------------------------------------------------------------------------

static inline unsigned gidx(unsigned step, unsigned shift, unsigned groups) {
    const unsigned g = step + shift;
    return g >= groups ? g - groups : g;
}

// sum_wave<32>: XOR 16, 8, 4 via permlanex16/ds_swizzle, then DPP quad_perm [2,3,0,1] and
// [1,0,3,2], which are XOR 2 and XOR 1. Every level is one IEEE add.
static void reduce_sum_wave(float *v) {
    for (unsigned mask : {16u, 8u, 4u, 2u, 1u}) {
        float t[32];
        for (unsigned i = 0; i < 32; ++i) t[i] = v[i] + v[i ^ mask];
        std::memcpy(v, t, sizeof(t));
    }
}
// dense.hip:213-216, the M>8 branch: for (mask=16; mask; mask>>=1) sum += __shfl_xor(sum,mask,32).
static void reduce_shfl_xor(float *v) {
    for (int mask = 16; mask; mask >>= 1) {
        float t[32];
        for (unsigned i = 0; i < 32; ++i) t[i] = v[i] + v[unsigned(i ^ mask)];
        std::memcpy(v, t, sizeof(t));
    }
}

// One output column (weight row index `row`), M batch rows. Per-row float32 logits.
static void head_column(const uint16_t *wrow, const uint16_t *x, unsigned M, unsigned k,
                        unsigned row, bool shfl_tree, float *out) {
    const unsigned groups = k / 8;
    const unsigned shift = (k >= 2048 && !(k % 1024)) ? ((row * 8u) % groups) : 0u;
    float lane_sum[16][32];
    for (unsigned r = 0; r < M; ++r)
        for (unsigned l = 0; l < 32; ++l) lane_sum[r][l] = 0.f;
    for (unsigned lane = 0; lane < 32; ++lane) {
        float a[16][4];
        for (unsigned r = 0; r < M; ++r)
            for (int j = 0; j < 4; ++j) a[r][j] = 0.f;
        for (unsigned step = lane; step < groups; step += 32) {
            const unsigned group = gidx(step, shift, groups);
            const uint16_t *wv = wrow + size_t(group) * 8;
            float wf[8];
            for (unsigned j = 0; j < 8; ++j) wf[j] = bf16_to_f32(wv[j]);
            for (unsigned r = 0; r < M; ++r) {
                const uint16_t *xv = x + size_t(r) * k + size_t(group) * 8;
                for (unsigned j = 0; j < 8; ++j)
                    a[r][j % 4] = std::fmaf(wf[j], bf16_to_f32(xv[j]), a[r][j % 4]);
            }
        }
        for (unsigned r = 0; r < M; ++r)
            lane_sum[r][lane] = (a[r][0] + a[r][1]) + (a[r][2] + a[r][3]);
    }
    for (unsigned r = 0; r < M; ++r) {
        float v[32];
        std::memcpy(v, lane_sum[r], sizeof(v));
        if (shfl_tree) reduce_shfl_xor(v); else reduce_sum_wave(v);
        out[r] = v[0];
    }
}

// A deliberately different k association, standing in for the m>=17 WMMA tile family
// (dense.hip prefill_tile / dense_tile). MODEL ONLY: it is not the shipped kernel. It
// exists to measure how far a k-reorder moves a logit, not to predict the kernel's bits.
static float head_column_wmma_model(const uint16_t *wrow, const uint16_t *x, unsigned k) {
    float total = 0.f;
    for (unsigned base = 0; base < k; base += 16) {
        float p[16];
        for (unsigned j = 0; j < 16; ++j)
            p[j] = bf16_to_f32(wrow[base + j]) * bf16_to_f32(x[base + j]);
        for (unsigned width = 8; width; width >>= 1)
            for (unsigned i = 0; i < width; ++i) p[i] = p[i] + p[i + width];
        total = total + p[0];
    }
    return total;
}

static double head_column_double(const uint16_t *wrow, const uint16_t *x, unsigned k) {
    double s = 0.0;
    for (unsigned i = 0; i < k; ++i)
        s += double(bf16_to_f32(wrow[i])) * double(bf16_to_f32(x[i]));
    return s;
}

// ---------------------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------------------
static uint64_t g_state = 0x243f6a8885a308d3ULL;
static uint64_t next_u64() {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return g_state;
}
static double next_uniform() { return double(next_u64() >> 11) * 0x1.0p-53; }
static double next_normal() {
    double u = next_uniform();
    if (u <= 0.0) u = 0x1.0p-53;
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * next_uniform());
}
static void seed(uint64_t s) {
    g_state = s * 0x9e3779b97f4a7c15ULL + 0x1234567ULL;
    next_u64();
}
static bool bits_equal(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
static uint32_t bits_of(float a) {
    uint32_t x;
    std::memcpy(&x, &a, 4);
    return x;
}
static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}// ---------------------------------------------------------------------------------------
// Verification scenarios and strategies
// ---------------------------------------------------------------------------------------
struct SparseQ {
    std::vector<uint32_t> ids;
    std::vector<double> probs;
};

struct Scenario {
    int n = 0;                      // vocabulary used by this scenario
    uint32_t V = 0;                 // verify rows, drafts = V-1
    std::vector<uint32_t> drafts;   // V-1
    std::vector<float> prows;       // V * n target logits, row major
    std::vector<float> qrows;       // V-1 * n proposal logits (unfiltered q), row major
    std::vector<double> qdense;     // V-1 * n proposal probabilities, or empty
    std::vector<SparseQ> qsparse;   // V-1 sparse proposal rows, or empty
    float temperature = 1.f;
    uint32_t top_k = 0;
    float top_p = 1.f;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos = 1;
    uint32_t emitted = 0;
    uint64_t step_id = 1;
    uint32_t seq_id = 7;
};

struct Counters {
    uint64_t rows_projected = 0;   // head rows fed to the GEMM
    uint64_t tiles = 0;            // head GEMM launches (weight touches)
    uint64_t rows_gathered = 0;    // full rows moved to the host
    uint64_t rows_processed = 0;   // rows that reached a selection
    uint64_t host_elem_ops = 0;    // host work measured in vocabulary elements
    uint64_t syncs = 0;            // collective round trips
    uint64_t pick_bytes = 0;       // small messages
    void add(const Counters &o) {
        rows_projected += o.rows_projected;
        tiles += o.tiles;
        rows_gathered += o.rows_gathered;
        rows_processed += o.rows_processed;
        host_elem_ops += o.host_elem_ops;
        syncs += o.syncs;
        pick_bytes += o.pick_bytes;
    }
};

// RNG seeding, forward.cpp:3139. Position indexed: the draw for row r depends only on
// (seed, step_id, seq_id, emitted + r). Nothing about earlier rows enters.
static inline uint64_t verify_seed(const Scenario &s, uint32_t r) {
    return mix64(s.seed ^ (s.step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(s.seq_id) << 32) ^
                 uint64_t(s.emitted + r) ^ 0xD1B54A32D192ED03ULL);
}

enum class RngMode { PositionIndexed, Sequential };

// forward.cpp:3118-3238, the host lossless loop. `chunk` is the gather batch size g.
// The ordinary path uses g = min(want-r0, avail, kMaxBatchLogitsRows).
static bool run_lossless(const Scenario &s, uint32_t chunk, RngMode mode,
                         std::vector<uint32_t> &out, Counters &c, bool *protocol_error) {
    out.clear();
    *protocol_error = false;
    const uint32_t count = s.V;
    const uint32_t remaining =
        s.max_tokens == 0 ? UINT32_MAX : (s.emitted < s.max_tokens ? s.max_tokens - s.emitted : 0u);
    const uint32_t want = std::min<uint32_t>(count, remaining);
    std::vector<double> p_probs, residual;
    residual.assign(size_t(s.n), 0.0);
    Rng seq_rng(verify_seed(s, 0));
    uint32_t r0 = 0;
    bool stop = false;
    while (r0 < want && !stop) {
        const uint32_t avail = count - r0; // single head tile in this model
        const uint32_t g = std::min<uint32_t>({want - r0, avail, chunk});
        // One head tile per gather chunk: the head weight is read once per tile
        // regardless of how many rows the tile carries.
        c.tiles += 1;
        c.rows_projected += g;
        c.rows_gathered += g;
        c.syncs += 1;
        for (uint32_t j = 0; j < g; ++j) {
            const uint32_t r = r0 + j;
            if (out.size() >= remaining) { stop = true; break; }
            const float *p_raw = s.prows.data() + size_t(r) * s.n;
            build_distribution(p_raw, s.n, s.temperature, s.top_k, s.top_p, p_probs);
            c.host_elem_ops += uint64_t(s.n);
            c.rows_processed += 1;
            Rng vrng(mode == RngMode::PositionIndexed ? verify_seed(s, r) : seq_rng.next());
            uint32_t tok = 0;
            bool acc = false;
            if (r + 1 < count) {
                const uint32_t d = s.drafts[r];
                if (d >= uint32_t(s.n)) { *protocol_error = true; return false; }
                double qd = 0.0;
                if (!s.qsparse.empty()) {
                    if (r >= s.qsparse.size()) { *protocol_error = true; return false; }
                    const SparseQ &sq = s.qsparse[r];
                    for (size_t ci = 0; ci < sq.ids.size(); ++ci)
                        if (sq.ids[ci] == d) { qd = sq.probs[ci]; break; }
                } else {
                    if (s.qdense.size() < size_t(r + 1) * s.n) { *protocol_error = true; return false; }
                    qd = s.qdense[size_t(r) * s.n + d];
                }
                if (!(qd > 0.0 && qd <= 1.0)) { *protocol_error = true; return false; }
                const double u = vrng.uniform01();
                if (u * qd < p_probs[d]) { tok = d; acc = true; }
                else {
                    std::copy(p_probs.begin(), p_probs.end(), residual.begin());
                    if (!s.qsparse.empty()) {
                        const SparseQ &sq = s.qsparse[r];
                        for (size_t ci = 0; ci < sq.ids.size(); ++ci) {
                            const uint32_t tid = sq.ids[ci];
                            if (tid < uint32_t(s.n)) {
                                const double rv = residual[tid] - sq.probs[ci];
                                residual[tid] = rv > 0.0 ? rv : 0.0;
                            }
                        }
                    } else {
                        const double *qp = &s.qdense[size_t(r) * s.n];
                        for (int t = 0; t < s.n; ++t) {
                            const double rv = p_probs[size_t(t)] > qp[t] ? p_probs[size_t(t)] - qp[t] : 0.0;
                            residual[size_t(t)] = rv;
                        }
                    }
                    c.host_elem_ops += uint64_t(s.n);
                    double z = 0.0;
                    for (int t = 0; t < s.n; ++t) z += residual[size_t(t)];
                    if (!(z > 0.0) || !std::isfinite(z)) { *protocol_error = true; return false; }
                    tok = sample_distribution(residual, vrng);
                    acc = false;
                }
            } else {
                tok = sample_distribution(p_probs, vrng); // bonus row, pure target
                acc = false;
            }
            out.push_back(tok);
            if (r + 1 < count) {
                if (acc) {
                    if (s.eos != 0 && tok == s.eos) { stop = true; break; }
                    continue;
                }
                stop = true;
                break;
            }
        }
        r0 += g;
    }
    return true;
}

// runtime_internal.hpp:1664
static uint32_t greedy_commit_count(const uint32_t *target, const uint32_t *drafts, uint32_t rows,
                                    uint32_t remaining, uint32_t eos) {
    const auto limit = std::min(rows, remaining);
    for (uint32_t r = 0; r < limit; ++r)
        if ((eos && target[r] == eos) || (r + 1 < rows && target[r] != drafts[r])) return r + 1;
    return limit;
}

// k_logits_argmax + inline_pick_batch: strictly greater wins, equal score breaks to the
// lower global token id. That matches the host argmax over ascending ids.
static uint32_t target_argmax(const float *row, int n) {
    int best = 0;
    float bv = row[0];
    for (int i = 1; i < n; ++i)
        if (row[i] > bv) { bv = row[i]; best = i; }
    return uint32_t(best);
}

// Ordinary greedy: every row's pick is computed and exchanged, then commit_count decides.
static void run_greedy_ordinary(const Scenario &s, std::vector<uint32_t> &out, Counters &c) {
    out.clear();
    const uint32_t remaining =
        s.max_tokens == 0 ? UINT32_MAX : (s.emitted < s.max_tokens ? s.max_tokens - s.emitted : 0u);
    std::vector<uint32_t> picks(s.V);
    for (uint32_t r = 0; r < s.V; ++r) picks[r] = target_argmax(s.prows.data() + size_t(r) * s.n, s.n);
    c.rows_projected += s.V;
    c.tiles += 1;
    c.rows_processed += s.V;
    c.pick_bytes += uint64_t(s.V) * kPickBytes;
    c.syncs += (s.V + 15) / 16; // kInlinePicks = 16 per inline exchange
    const uint32_t n = greedy_commit_count(picks.data(), s.drafts.data(), s.V, remaining, s.eos);
    out.assign(picks.begin(), picks.begin() + n);
}

// Deferred greedy: pick rows one at a time and stop at the first mismatch.
static void run_greedy_deferred(const Scenario &s, std::vector<uint32_t> &out, Counters &c) {
    out.clear();
    const uint32_t remaining =
        s.max_tokens == 0 ? UINT32_MAX : (s.emitted < s.max_tokens ? s.max_tokens - s.emitted : 0u);
    const uint32_t limit = std::min(s.V, remaining);
    for (uint32_t r = 0; r < limit; ++r) {
        const uint32_t t = target_argmax(s.prows.data() + size_t(r) * s.n, s.n);
        // a deferred pick needs its own head tile: one weight touch per row
        c.tiles += 1;
        c.rows_projected += 1;
        c.rows_processed += 1;
        c.pick_bytes += kPickBytes;
        out.push_back(t);
        if ((s.eos && t == s.eos) || (r + 1 < s.V && t != s.drafts[r])) break;
    }
    c.syncs += (out.size() + 15) / 16;
}

// Proposal-only shortcut. This is NOT target-head elimination: it decides acceptance from
// the proposal alone and never consults the target distribution for that row. It is here
// so it can be rejected with evidence.
static void run_proposal_shortcut(const Scenario &s, double tau, std::vector<uint32_t> &out,
                                  Counters &c) {
    out.clear();
    const uint32_t remaining =
        s.max_tokens == 0 ? UINT32_MAX : (s.emitted < s.max_tokens ? s.max_tokens - s.emitted : 0u);
    const uint32_t limit = std::min(s.V, remaining);
    std::vector<double> p_probs;
    for (uint32_t r = 0; r < limit; ++r) {
        const uint32_t d = r + 1 < s.V ? s.drafts[r] : 0;
        if (r + 1 < s.V) {
            double qd = 0.0;
            if (!s.qsparse.empty()) {
                for (size_t ci = 0; ci < s.qsparse[r].ids.size(); ++ci)
                    if (s.qsparse[r].ids[ci] == d) { qd = s.qsparse[r].probs[ci]; break; }
            } else if (!s.qdense.empty()) {
                qd = s.qdense[size_t(r) * s.n + d];
            }
            if (qd >= tau) { // accept without projecting or reading the target row
                out.push_back(d);
                c.rows_processed += 1;
                if (s.eos != 0 && d == s.eos) break;
                continue;
            }
        }
        const float *p_raw = s.prows.data() + size_t(r) * s.n;
        build_distribution(p_raw, s.n, s.temperature, s.top_k, s.top_p, p_probs);
        c.rows_projected += 1;
        c.rows_processed += 1;
        c.host_elem_ops += uint64_t(s.n);
        Rng vrng(verify_seed(s, r));
        const uint32_t tok = sample_distribution(p_probs, vrng);
        out.push_back(tok);
        if (s.eos != 0 && tok == s.eos) break;
        if (r + 1 < s.V && tok != d) break;
    }
    c.tiles += 1;
}

// ---------------------------------------------------------------------------------------
// Device-float32 model of the sharded unfiltered path
// (runtime_ops.hip k_logits_verify_stats / k_logits_residual_sum / k_logits_sample_residual
//  plus collectives.cpp select_sharded_owner). It keeps the row on the device and moves
// only scalars. Its arithmetic is float32, so it is a different contract from the host
// double path — that is the point of measuring it.
// ---------------------------------------------------------------------------------------
struct ShardStats {
    float local_max[3];
    float local_sum[3];
    float global_max;
    double sum_v;
};

static void sharded_stats(const float *row, int n, float inv_t, ShardStats &out) {
    int sizes[3];
    const int base = n / 3;
    sizes[0] = base;
    sizes[1] = base;
    sizes[2] = n - 2 * base;
    int off = 0;
    for (int r = 0; r < 3; ++r) {
        float m = -INFINITY;
        for (int c = 0; c < sizes[r]; ++c) {
            const float v = row[off + c] * inv_t;
            if (v > m) m = v;
        }
        float sum = 0.f;
        if (std::isfinite(m))
            for (int c = 0; c < sizes[r]; ++c) sum += std::exp(row[off + c] * inv_t - m);
        out.local_max[r] = m;
        out.local_sum[r] = sum;
        off += sizes[r];
    }
    out.global_max = std::max({out.local_max[0], out.local_max[1], out.local_max[2]});
    out.sum_v = double(out.local_sum[0]) + double(out.local_sum[1]) + double(out.local_sum[2]);
}

// collectives.cpp:956
static void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,
                                 int &owner, float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) { owner = r; break; }
        }
        rem -= w[r];
    }
    if (owner < 0) { owner = last_pos; rem = w[owner]; }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = float(frac * double(local_sum[owner]));
}

static bool run_device_float32(const Scenario &s, std::vector<uint32_t> &out, Counters &c) {
    out.clear();
    const uint32_t count = s.V;
    const uint32_t remaining =
        s.max_tokens == 0 ? UINT32_MAX : (s.emitted < s.max_tokens ? s.max_tokens - s.emitted : 0u);
    const uint32_t want = std::min<uint32_t>(count, remaining);
    const float inv_t_p = 1.f / std::max(s.temperature, 1e-5f);
    const float inv_t_q = inv_t_p; // this model uses one temperature for q and p
    c.tiles += 1;
    c.rows_projected += count;
    for (uint32_t r = 0; r < want; ++r) {
        const float *prow = s.prows.data() + size_t(r) * s.n;
        ShardStats ps{};
        sharded_stats(prow, s.n, inv_t_p, ps);
        c.syncs += 1; // exchange_softmax_stats
        Rng vrng(verify_seed(s, r));
        if (r + 1 < count) {
            const uint32_t d = s.drafts[r];
            const float *qrow = s.qrows.data() + size_t(r) * s.n;
            ShardStats qs{};
            sharded_stats(qrow, s.n, inv_t_q, qs);
            const float dl = prow[d];
            const double p_d =
                std::isfinite(dl)
                    ? std::exp(double(dl) * double(inv_t_p) - double(ps.global_max)) / ps.sum_v
                    : 0.0;
            const double q_d =
                std::exp(double(qrow[d]) * double(inv_t_q) - double(qs.global_max)) / qs.sum_v;
            const double u = vrng.uniform01();
            if (u * q_d < p_d) {
                out.push_back(d);
                c.rows_processed += 1;
                if (s.eos != 0 && d == s.eos) break;
                continue;
            }
            const double u_res = vrng.uniform01();
            const float inv_z_p = float(1.0 / ps.sum_v);
            const float inv_z_q = float(1.0 / qs.sum_v);
            float r_sums[3] = {0.f, 0.f, 0.f};
            int sizes[3];
            const int base = s.n / 3;
            sizes[0] = base; sizes[1] = base; sizes[2] = s.n - 2 * base;
            int off = 0;
            for (int sh = 0; sh < 3; ++sh) {
                float sum = 0.f;
                for (int cc = 0; cc < sizes[sh]; ++cc) {
                    const float pc = std::exp(prow[off + cc] * inv_t_p - ps.global_max) * inv_z_p;
                    const float qc = std::exp(qrow[off + cc] * inv_t_q - qs.global_max) * inv_z_q;
                    sum += std::fmax(pc - qc, 0.f);
                }
                r_sums[sh] = sum;
                off += sizes[sh];
            }
            c.syncs += 1; // exchange_residual_sums
            const double w[3] = {double(r_sums[0]), double(r_sums[1]), double(r_sums[2])};
            const double total = w[0] + w[1] + w[2];
            if (!(total > 0.0) || !std::isfinite(total)) return false;
            int owner = 0;
            float local_target = 0.f;
            select_sharded_owner(w, r_sums, u_res, owner, local_target);
            int start = 0;
            for (int sh = 0; sh < owner; ++sh) start += sizes[sh];
            float running = 0.f;
            uint32_t last = 0;
            uint32_t picked = UINT32_MAX;
            for (int cc = 0; cc < sizes[owner]; ++cc) {
                const float pc = std::exp(prow[start + cc] * inv_t_p - ps.global_max) * inv_z_p;
                const float qc = std::exp(qrow[start + cc] * inv_t_q - qs.global_max) * inv_z_q;
                const float wv = std::fmax(pc - qc, 0.f);
                running += wv;
                if (wv > 0.f) last = uint32_t(start + cc);
                if (picked == UINT32_MAX && running > local_target) picked = uint32_t(start + cc);
            }
            const uint32_t tok = picked != UINT32_MAX ? picked : last;
            out.push_back(tok);
            c.rows_processed += 1;
            c.syncs += 1; // exchange_sharded_samples
            break;        // a rejection ends the chain
        }
        // bonus row: pure target sample on device
        const double u = vrng.uniform01();
        int owner = 0;
        float local_target = 0.f;
        const double w[3] = {double(ps.local_sum[0]), double(ps.local_sum[1]),
                             double(ps.local_sum[2])};
        select_sharded_owner(w, ps.local_sum, u, owner, local_target);
        int sizes[3];
        const int base = s.n / 3;
        sizes[0] = base; sizes[1] = base; sizes[2] = s.n - 2 * base;
        int start = 0;
        for (int sh = 0; sh < owner; ++sh) start += sizes[sh];
        float running = 0.f;
        uint32_t last = 0, picked = UINT32_MAX;
        for (int cc = 0; cc < sizes[owner]; ++cc) {
            const float wv = std::exp(prow[start + cc] * inv_t_p - ps.local_max[owner]);
            running += wv;
            if (wv > 0.f) last = uint32_t(start + cc);
            if (picked == UINT32_MAX && running > local_target) picked = uint32_t(start + cc);
        }
        out.push_back(picked != UINT32_MAX ? picked : last);
        c.rows_processed += 1;
        c.syncs += 1;
        break;
    }
    return true;
}// ---------------------------------------------------------------------------------------
// Scenario generation
// ---------------------------------------------------------------------------------------
struct GenConfig {
    int n = 4096;
    uint32_t V = 5;
    float temperature = 1.f;
    uint32_t top_k = 0;
    float top_p = 1.f;
    uint32_t max_tokens = 0;
    uint32_t eos = 0;
    bool hard_tie = false;
    bool near_tie = false;
    bool eos_in_drafts = false;
    bool sparse_q = false;
    double q_noise = 0.35;   // larger = lower acceptance
    double spike = 6.0;      // top-token logit boost
};

static Scenario make_scenario(const GenConfig &g, uint64_t s) {
    seed(s);
    Scenario sc;
    sc.n = g.n;
    sc.V = g.V;
    sc.temperature = g.temperature;
    sc.top_k = g.top_k;
    sc.top_p = g.top_p;
    sc.max_tokens = g.max_tokens;
    sc.eos = g.eos;
    sc.emitted = 0;
    sc.step_id = 1 + (s % 97);
    sc.seq_id = 7 + (s % 13);
    sc.seed = 0xabcdefULL + s;
    const uint32_t drafts = g.V ? g.V - 1 : 0;
    sc.prows.assign(size_t(g.V) * g.n, 0.f);
    sc.qrows.assign(size_t(drafts) * g.n, 0.f);
    for (uint32_t r = 0; r < g.V; ++r) {
        float *p = sc.prows.data() + size_t(r) * g.n;
        for (int i = 0; i < g.n; ++i) p[i] = float(4.0 * next_normal());
        const int top = int(next_u64() % uint64_t(g.n));
        p[top] += float(g.spike);
        if (g.hard_tie) {
            const int second = (top + 1 + int(next_u64() % uint64_t(g.n - 1))) % g.n;
            p[second] = p[top]; // exact logit tie
        }
        if (g.near_tie) {
            const int second = (top + 1 + int(next_u64() % uint64_t(g.n - 1))) % g.n;
            p[second] = std::nextafter(p[top], -INFINITY); // one ulp below
        }
    }
    sc.drafts.resize(drafts);
    std::vector<double> qd(size_t(drafts) * g.n);
    for (uint32_t r = 0; r < drafts; ++r) {
        const float *p = sc.prows.data() + size_t(r) * g.n;
        float *q = sc.qrows.data() + size_t(r) * g.n;
        for (int i = 0; i < g.n; ++i) q[i] = p[i] + float(g.q_noise * next_normal());
        // The draft token is the proposal model's own pick.
        int best = 0;
        for (int i = 1; i < g.n; ++i)
            if (q[i] > q[best]) best = i;
        sc.drafts[r] = uint32_t(best);
        if (g.eos_in_drafts && r + 2 == drafts) sc.drafts[r] = g.eos;
        std::vector<double> probs;
        build_distribution(q, g.n, sc.temperature, 0u, 1.f, probs);
        for (int i = 0; i < g.n; ++i) qd[size_t(r) * g.n + i] = probs[size_t(i)];
    }
    if (g.sparse_q) {
        sc.qsparse.resize(drafts);
        for (uint32_t r = 0; r < drafts; ++r) {
            // keep the 64 largest proposal probabilities, renormalised, exactly as a
            // truncated proposal would be handed over
            std::vector<int> idx(size_t(g.n));
            std::iota(idx.begin(), idx.end(), 0);
            const double *qp = qd.data() + size_t(r) * g.n;
            std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                              [&](int a, int b) {
                                  if (qp[a] != qp[b]) return qp[a] > qp[b];
                                  return a < b;
                              });
            double z = 0.0;
            for (int i = 0; i < 64; ++i) z += qp[idx[size_t(i)]];
            for (int i = 0; i < 64; ++i) {
                sc.qsparse[r].ids.push_back(uint32_t(idx[size_t(i)]));
                sc.qsparse[r].probs.push_back(qp[idx[size_t(i)]] / z);
            }
        }
    } else {
        sc.qdense = qd;
    }
    return sc;
}

// ---------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------
struct Totals {
    uint64_t trials = 0;
    uint64_t mismatches = 0;
    uint64_t protocol_diff = 0;
};

static void t1_reduction_identity() {
    std::printf("\n== T1  reduction-tree identity (sum_wave vs the M>8 shfl_xor loop) ==\n");
    seed(1);
    uint64_t diff = 0, trials = 200000;
    for (uint64_t t = 0; t < trials; ++t) {
        float a[32], b[32];
        for (int i = 0; i < 32; ++i) {
            // wide dynamic range so rounding differences would show
            const double mag = std::exp(20.0 * (next_uniform() - 0.5));
            a[i] = float((next_uniform() < 0.5 ? -1.0 : 1.0) * mag * next_uniform());
        }
        std::memcpy(b, a, sizeof(a));
        reduce_sum_wave(a);
        reduce_shfl_xor(b);
        if (!bits_equal(a[0], b[0])) ++diff;
    }
    std::printf("  trials=%llu  bitwise-different=%llu\n", (unsigned long long)trials,
                (unsigned long long)diff);
    std::printf("  verdict: %s\n", diff ? "DIFFERENT -> m<=8 vs m>=9 changes logits"
                                        : "identical -> the M>8 branch is value preserving");
}

static void t2_tile_row_invariance() {
    std::printf("\n== T2  head per-row logits vs tile row count, m = 1..16 (dense_rows family) ==\n");
    seed(2);
    const unsigned k = kHidden;
    std::vector<uint16_t> wrow(k);
    std::vector<uint16_t> x(size_t(16) * k);
    uint64_t diff = 0, trials = 0;
    for (unsigned trial = 0; trial < 24; ++trial) {
        for (unsigned i = 0; i < k; ++i) wrow[i] = f32_to_bf16(float(0.05 * next_normal()));
        for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(float(next_normal()));
        const unsigned row = unsigned(next_u64() % 4096);
        float ref[16];
        head_column(wrow.data(), x.data(), 1, k, row, false, ref);
        for (unsigned M = 2; M <= 16; ++M) {
            float out[16];
            head_column(wrow.data(), x.data(), M, k, row, M > 8, out);
            ++trials;
            if (!bits_equal(out[0], ref[0])) ++diff;
        }
    }
    std::printf("  k=%u  output-column samples=%llu  comparisons=%llu  bitwise-different=%llu\n", k,
                (unsigned long long)24, (unsigned long long)trials, (unsigned long long)diff);
    std::printf("  verdict: %s\n",
                diff ? "row count changes the row's logits -> deferral unsafe for m<=16"
                     : "row count does not change the row's logits -> deferral exact for m<=16");
}

static void t3_family_sensitivity() {
    std::printf("\n== T3  k-association sensitivity (model of the m>=17 WMMA family) ==\n");
    seed(3);
    const unsigned k = kHidden;
    std::vector<uint16_t> w0(k), w1(k), x(k);
    double max_a_ref = 0, max_c_ref = 0, max_a_c = 0;
    const int trials = 2000;
    struct Row {
        double gap, flip;
    };
    std::vector<Row> rows;
    for (int t = 0; t < trials; ++t) {
        for (unsigned i = 0; i < k; ++i) {
            w0[i] = f32_to_bf16(float(0.05 * next_normal()));
            x[i] = f32_to_bf16(float(next_normal()));
        }
        // near-duplicate column: the realistic shape of a near tie
        const double eps = std::exp(-22.0 + 21.0 * next_uniform());
        for (unsigned i = 0; i < k; ++i)
            w1[i] = f32_to_bf16(bf16_to_f32(w0[i]) + float(eps * 0.05 * next_normal()));
        const unsigned row0 = unsigned(next_u64() % 4096), row1 = row0 + 80; // congruent mod 80
        float a0, a1;
        head_column(w0.data(), x.data(), 1, k, row0, false, &a0);
        head_column(w1.data(), x.data(), 1, k, row1, false, &a1);
        const float c0 = head_column_wmma_model(w0.data(), x.data(), k);
        const float c1 = head_column_wmma_model(w1.data(), x.data(), k);
        const double d0 = head_column_double(w0.data(), x.data(), k);
        const double d1 = head_column_double(w1.data(), x.data(), k);
        max_a_ref = std::max(max_a_ref, std::fabs(double(a0) - d0));
        max_c_ref = std::max(max_c_ref, std::fabs(double(c0) - d0));
        max_a_c = std::max(max_a_c, std::fabs(double(a0) - double(c0)));
        const double gap = std::fabs(d1 - d0);
        const bool flip_a = (a1 > a0) != (d1 > d0);
        const bool flip_c = (c1 > c0) != (d1 > d0);
        rows.push_back({gap, double(flip_a || flip_c)});
    }
    std::printf("  max |dense_rows - double| = %.3e\n", max_a_ref);
    std::printf("  max |wmma_model - double| = %.3e\n", max_c_ref);
    std::printf("  max |dense_rows - wmma_model| = %.3e\n", max_a_c);
    std::printf("  argmax flips on near-duplicate column pairs, by double-precision top-2 gap:\n");
    const double edges[] = {0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e9};
    for (int b = 0; b < 7; ++b) {
        uint64_t cnt = 0, flips = 0;
        for (const auto &rw : rows)
            if (rw.gap >= edges[b] && rw.gap < edges[b + 1]) { ++cnt; flips += uint64_t(rw.flip); }
        if (cnt)
            std::printf("    gap in [%g, %g): %llu pairs, %llu argmax flips (%.1f%%)\n", edges[b],
                        edges[b + 1], (unsigned long long)cnt, (unsigned long long)flips,
                        100.0 * double(flips) / double(cnt));
    }
}

static void t4_sampler_validation() {
    std::printf("\n== T4  build_distribution transliteration vs an independent brute-force reference ==\n");
    seed(4);
    const int n = 4096;
    std::vector<float> logits(static_cast<size_t>(n), 0.f);
    std::vector<double> a, b;
    uint64_t diff = 0, trials = 0;
    struct Cfg { float t; uint32_t k; float p; };
    const Cfg cfgs[] = {{1.f, 0, 1.f}, {0.7f, 0, 1.f}, {1.f, 8, 1.f}, {1.f, 0, 0.9f},
                        {1.f, 32, 0.95f}, {1.3f, 4, 0.8f}, {0.f, 0, 1.f}};
    for (int t = 0; t < 200; ++t) {
        for (int i = 0; i < n; ++i) logits[size_t(i)] = float(3.0 * next_normal());
        const int top = int(next_u64() % uint64_t(n));
        logits[size_t(top)] += 8.f;
        if (t % 3 == 0) logits[size_t((top + 1) % n)] = logits[size_t(top)]; // exact tie
        for (const auto &c : cfgs) {
            build_distribution(logits.data(), n, c.t, c.k, c.p, a);
            build_distribution_ref(logits.data(), n, c.t, c.k, c.p, b);
            ++trials;
            bool same = a.size() == b.size();
            for (size_t i = 0; same && i < a.size(); ++i)
                if (std::fabs(a[i] - b[i]) > 1e-12) same = false;
            if (!same) ++diff;
        }
    }
    std::printf("  n=%d  comparisons=%llu  disagreements=%llu\n", n, (unsigned long long)trials,
                (unsigned long long)diff);
    std::printf("  verdict: %s\n", diff ? "transliteration differs from the reference"
                                        : "transliteration matches the independent reference");
}

struct GateResult {
    uint64_t scenarios = 0;
    uint64_t deferred_mismatch = 0;
    uint64_t deferred_protocol_diff = 0;
    uint64_t greedy_mismatch = 0;
    uint64_t device_mismatch = 0;
    uint64_t shortcut_mismatch = 0;
    uint64_t seqrng_mismatch = 0;
    Counters ordinary, deferred1, deferred2, deferred3, greedy_ord, greedy_def, device, shortcut;
    uint64_t accepted_sum = 0, rows_sum = 0;
};

static void run_gates(const char *label, const GenConfig &base, uint64_t n_scen, GateResult &gr) {
    Totals t;
    for (uint64_t s = 0; s < n_scen; ++s) {
        GenConfig g = base;
        g.V = 2 + uint32_t(s % 8); // 2..9 rows
        const Scenario sc = make_scenario(g, 1000 + s);
        std::vector<uint32_t> ref, out;
        Counters c0, c1, c2, c3;
        bool pe0 = false, pe1 = false;
        run_lossless(sc, sc.V, RngMode::PositionIndexed, ref, c0, &pe0);
        gr.ordinary.add(c0);
        for (uint32_t chunk = 1; chunk <= 3; ++chunk) {
            Counters cc;
            run_lossless(sc, chunk, RngMode::PositionIndexed, out, cc, &pe1);
            (chunk == 1 ? gr.deferred1 : chunk == 2 ? gr.deferred2 : gr.deferred3).add(cc);
            if (out != ref) ++gr.deferred_mismatch;
            if (pe0 != pe1) ++gr.deferred_protocol_diff;
        }
        Counters cs;
        run_lossless(sc, sc.V, RngMode::Sequential, out, cs, &pe1);
        if (out != ref) ++gr.seqrng_mismatch;
        Counters cg, cgd;
        std::vector<uint32_t> gord, gdef;
        run_greedy_ordinary(sc, gord, cg);
        run_greedy_deferred(sc, gdef, cgd);
        gr.greedy_ord.add(cg);
        gr.greedy_def.add(cgd);
        if (gord != gdef) ++gr.greedy_mismatch;
        Counters cd;
        std::vector<uint32_t> dout;
        if (run_device_float32(sc, dout, cd)) {
            gr.device.add(cd);
            if (dout != ref) ++gr.device_mismatch;
        }
        Counters csh;
        std::vector<uint32_t> sout;
        run_proposal_shortcut(sc, 0.5, sout, csh);
        gr.shortcut.add(csh);
        if (sout != ref) ++gr.shortcut_mismatch;
        ++gr.scenarios;
        gr.rows_sum += sc.V;
        gr.accepted_sum += uint64_t(ref.size());
    }
    std::printf("  %-28s scenarios=%-5llu deferred-mismatch=%-4llu greedy-mismatch=%-4llu "
                "device-f32-mismatch=%-4llu shortcut-mismatch=%-4llu seq-rng-mismatch=%-4llu "
                "protocol-diff=%llu\n",
                label, (unsigned long long)gr.scenarios, (unsigned long long)gr.deferred_mismatch,
                (unsigned long long)gr.greedy_mismatch, (unsigned long long)gr.device_mismatch,
                (unsigned long long)gr.shortcut_mismatch, (unsigned long long)gr.seqrng_mismatch,
                (unsigned long long)gr.deferred_protocol_diff);
}

static void print_counters(const char *name, const Counters &c, double scenarios) {
    std::printf("  %-22s rows_projected/step=%6.2f tiles/step=%5.2f rows_gathered/step=%6.2f "
                "rows_processed/step=%6.2f host_vocab_elems/step=%9.0f syncs/step=%5.2f\n",
                name, double(c.rows_projected) / scenarios, double(c.tiles) / scenarios,
                double(c.rows_gathered) / scenarios, double(c.rows_processed) / scenarios,
                double(c.host_elem_ops) / scenarios, double(c.syncs) / scenarios);
}

static void t5_gates() {
    std::printf("\n== T5  gate matrix (emitted token sequences, bitwise) ==\n");
    struct Case { const char *name; GenConfig g; };
    std::vector<Case> cases;
    cases.push_back({"unfiltered T=1.0", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 0, false, false, false, false, 0.35, 6.0}});
    cases.push_back({"unfiltered T=0.7", GenConfig{4096, 5, 0.7f, 0, 1.f, 0, 0, false, false, false, false, 0.35, 6.0}});
    cases.push_back({"top_k=8", GenConfig{4096, 5, 1.f, 8, 1.f, 0, 0, false, false, false, false, 0.35, 6.0}});
    cases.push_back({"top_p=0.9", GenConfig{4096, 5, 1.f, 0, 0.9f, 0, 0, false, false, false, false, 0.35, 6.0}});
    cases.push_back({"top_k=32 top_p=0.95", GenConfig{4096, 5, 1.f, 32, 0.95f, 0, 0, false, false, false, false, 0.35, 6.0}});
    cases.push_back({"exact logit tie", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 0, true, false, false, false, 0.35, 6.0}});
    cases.push_back({"one-ulp near tie", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 0, false, true, false, false, 0.35, 6.0}});
    cases.push_back({"eos inside drafts", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 1, false, false, true, false, 0.35, 6.0}});
    cases.push_back({"max_tokens=2", GenConfig{4096, 5, 1.f, 0, 1.f, 2, 0, false, false, false, false, 0.35, 6.0}});
    cases.push_back({"sparse proposal q", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 0, false, false, false, true, 0.35, 6.0}});
    cases.push_back({"low acceptance", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 0, false, false, false, false, 3.0, 6.0}});
    cases.push_back({"high acceptance", GenConfig{4096, 5, 1.f, 0, 1.f, 0, 0, false, false, false, false, 0.05, 6.0}});
    GateResult total;
    for (const auto &c : cases) {
        GateResult gr;
        run_gates(c.name, c.g, 60, gr);
        total.scenarios += gr.scenarios;
        total.deferred_mismatch += gr.deferred_mismatch;
        total.deferred_protocol_diff += gr.deferred_protocol_diff;
        total.greedy_mismatch += gr.greedy_mismatch;
        total.device_mismatch += gr.device_mismatch;
        total.shortcut_mismatch += gr.shortcut_mismatch;
        total.seqrng_mismatch += gr.seqrng_mismatch;
        total.ordinary.add(gr.ordinary);
        total.deferred1.add(gr.deferred1);
        total.deferred2.add(gr.deferred2);
        total.deferred3.add(gr.deferred3);
        total.greedy_ord.add(gr.greedy_ord);
        total.greedy_def.add(gr.greedy_def);
        total.device.add(gr.device);
        total.shortcut.add(gr.shortcut);
        total.accepted_sum += gr.accepted_sum;
        total.rows_sum += gr.rows_sum;
    }
    std::printf("\n  totals: scenarios=%llu  mean emitted/step=%.2f  mean rows/step=%.2f\n",
                (unsigned long long)total.scenarios,
                double(total.accepted_sum) / double(total.scenarios),
                double(total.rows_sum) / double(total.scenarios));
    std::printf("  deferred/chunked mismatches vs ordinary : %llu\n",
                (unsigned long long)total.deferred_mismatch);
    std::printf("  deferred protocol-error-detection diffs : %llu\n",
                (unsigned long long)total.deferred_protocol_diff);
    std::printf("  greedy deferred vs ordinary mismatches  : %llu\n",
                (unsigned long long)total.greedy_mismatch);
    std::printf("  device float32 vs host double mismatches: %llu  (pre-existing contract fork)\n",
                (unsigned long long)total.device_mismatch);
    std::printf("  proposal-only shortcut mismatches       : %llu  (must stay rejected)\n",
                (unsigned long long)total.shortcut_mismatch);
    std::printf("  sequential-RNG counterfactual mismatches: %llu  (shows what position indexing buys)\n",
                (unsigned long long)total.seqrng_mismatch);
    std::printf("\n  per-step work (mean over the gate matrix):\n");
    print_counters("ordinary (v8 host)", total.ordinary, double(total.scenarios));
    print_counters("deferred chunk=1", total.deferred1, double(total.scenarios));
    print_counters("deferred chunk=2", total.deferred2, double(total.scenarios));
    print_counters("deferred chunk=3", total.deferred3, double(total.scenarios));
    print_counters("greedy ordinary", total.greedy_ord, double(total.scenarios));
    print_counters("greedy deferred", total.greedy_def, double(total.scenarios));
    print_counters("device float32", total.device, double(total.scenarios));
    print_counters("proposal shortcut", total.shortcut, double(total.scenarios));
}

static void t6_cost() {
    std::printf("\n== T6  cost model and measured host per-row cost at the real kVocab ==\n");
    const double head_params = double(kHeadRows) * double(kHidden);
    const double row_bytes = double(kVocab) * 4.0;
    std::printf("  head weight per rank = %d x %d = %.1f M params\n", kHeadRows, kHidden,
                head_params / 1e6);
    std::printf("    bf16 storage : %.1f MiB per tile\n", head_params * 2.0 / 1048576.0);
    std::printf("    zip3 storage : %.1f MiB per tile (3.25 bit/weight assumed)\n",
                head_params * 3.25 / 8.0 / 1048576.0);
    std::printf("  one gathered full row = %d x 4 B = %.1f KiB\n", kVocab, row_bytes / 1024.0);
    std::printf("  => one head tile read is worth %.0f gathered rows (bf16) / %.0f (zip3)\n",
                head_params * 2.0 / row_bytes, head_params * 3.25 / 8.0 / row_bytes);
    std::printf("  => a verify step moves at most %u rows (kMaxDraftBlock+1), i.e. %.2f%% of one "
                "bf16 tile\n",
                kMaxDraftBlock + 1, 100.0 * double(kMaxDraftBlock + 1) * row_bytes / (head_params * 2.0));

    // measured host cost of the per-row work at the real vocabulary
    const int n = kVocab;
    std::vector<float> logits(static_cast<size_t>(n), 0.f);
    seed(6);
    for (int i = 0; i < n; ++i) logits[size_t(i)] = float(4.0 * next_normal());
    logits[12345] += 10.f;
    std::vector<double> p, q, res(static_cast<size_t>(n), 0.0);
    build_distribution(logits.data(), n, 1.f, 0, 1.f, q);
    const int reps = 20;
    double t0 = now_ms();
    for (int i = 0; i < reps; ++i) build_distribution(logits.data(), n, 1.f, 0, 1.f, p);
    const double build_ms = (now_ms() - t0) / reps;
    t0 = now_ms();
    for (int i = 0; i < reps; ++i) {
        double z = 0.0;
        for (int t = 0; t < n; ++t) {
            const double rv = p[size_t(t)] > q[size_t(t)] ? p[size_t(t)] - q[size_t(t)] : 0.0;
            res[size_t(t)] = rv;
            z += rv;
        }
        Rng r(12345 + uint64_t(i));
        volatile uint32_t tok = sample_distribution(res, r);
        (void)tok;
        (void)z;
    }
    const double resid_ms = (now_ms() - t0) / reps;
    t0 = now_ms();
    for (int i = 0; i < reps; ++i) {
        build_distribution(logits.data(), n, 1.f, 32, 0.95f, p);
    }
    const double filtered_ms = (now_ms() - t0) / reps;
    std::printf("  measured on this dev CPU (NOT the cluster), n=%d:\n", n);
    std::printf("    build_distribution unfiltered : %.3f ms/row\n", build_ms);
    std::printf("    residual + sample_distribution: %.3f ms/row\n", resid_ms);
    std::printf("    build_distribution top_k+top_p: %.3f ms/row\n", filtered_ms);
    std::printf("    => host work for a 9-row verify step, unfiltered: %.2f ms\n",
                9.0 * (build_ms + resid_ms));
}


static void t7_family_dispatch() {
    std::printf("\n== T7  which head kernel family a tile lands in (dense.hip dispatch) ==\n");
    std::printf("  launch_prefill: m <= 16 -> launch_rows (dense_rows); m >= 17 -> WMMA tiles\n");
    struct W { const char *name; unsigned rows; };
    const W ws[] = {
        {"solo decode, 1 emitting row", 1},
        {"solo verify, 9 rows (kMaxDraftBlock+1)", 9},
        {"2 sessions x 9 rows", 18},
        {"4 sessions x 9 rows", 36},
        {"8 sessions x 9 rows", 72},
        {"8 sessions x 17 rows (hybrid cap)", 136},
        {"head chunk cap", kHeadChunkRows},
    };
    for (const auto &w : ws) {
        const unsigned cap = kHeadChunkRows;
        const unsigned chunks = (w.rows + cap - 1) / cap;
        const unsigned tile = (w.rows + chunks - 1) / chunks;
        std::printf("  %-38s rows=%4u  tiles=%u  tile_rows=%4u  family=%s\n", w.name, w.rows,
                    chunks, tile,
                    tile <= 16 ? "dense_rows (per-row m-invariant)" : "WMMA tile (m-dependent)");
    }
    std::printf("  => deferral is exact only while both tiles stay at tile_rows <= 16.\n");
}

} // namespace

int main() {
    std::printf("A03 target-head / verification-row study — development CPU only\n");
    std::printf("kVocab=%d kHidden=%d head_rows=%d world=%d\n", kVocab, kHidden, kHeadRows, kWorld);
    t1_reduction_identity();
    t2_tile_row_invariance();
    t3_family_sensitivity();
    t4_sampler_validation();
    t5_gates();
    t6_cost();
    t7_family_dispatch();
    return 0;
}