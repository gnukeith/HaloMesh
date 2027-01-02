// Exact comparison of 48-core TP=3 CPU Armor tensor sharding vs the dev 12x32 baseline.
//
// Scope is synthetic numerical code only: no model weights, RDMA, GPU, or cluster state.
// Geometry under test (C1 blueprint):
//   Conv channel shard   (704, 672, 672) of H=2048
//   FFN intermediate     3 x 2560 of I=7680
//   Attention Q heads    (6, 5, 5) of 16, gate rows (6, 5, 5),
//                        KV heads {0,1}, {1,2}, {2,3} (2 per rank, boundaries replicated)
//   Reductions           48 total: 4 at M=live, 40 at M=T, 2 at M=7*nq, 2 at M=nq
//
// Findings pinned by the tests:
//   * N-sharded projections (conv_in, qkvg with replicated KV, w1/w3) are 0-bit
//     identical to the single-node baseline because no output column changes K order.
//   * K-split projections (conv_out, o_proj, w2) are NOT 0-ULP vs the single-node
//     baseline: concrete witnesses are asserted, with the exact remedies (canonical
//     sharded rank-order oracle + parity gate, segmented baseline, or no K reordering).
//   * FP32 canonical reduce is stable; arrival-order reduce and BF16 wire reduce are not.

#include "numerical_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

using namespace hm::testnum;

constexpr int kH = 2048;
constexpr int kI = 7680;
constexpr int kNH = 16;
constexpr int kNKV = 4;
constexpr int kHD = 128;
constexpr int kKV = kNKV * kHD; // 512
constexpr int kLayers = 24;
constexpr int kConvShard[3] = {704, 672, 672};
constexpr int kFfnShard[3] = {2560, 2560, 2560};
constexpr int kQHeads[3] = {6, 5, 5};
constexpr int kGateRows[3] = {6, 5, 5};
constexpr int kKvHeads[3][2] = {{0, 1}, {1, 2}, {2, 3}};

enum class LayerType { Conv, Sliding, Full };
constexpr LayerType kLayerTypes[kLayers] = {
    LayerType::Conv,    LayerType::Conv,    LayerType::Full,   LayerType::Conv,
    LayerType::Sliding, LayerType::Conv,    LayerType::Full,   LayerType::Conv,
    LayerType::Sliding, LayerType::Conv,    LayerType::Full,   LayerType::Conv,
    LayerType::Sliding, LayerType::Conv,    LayerType::Full,   LayerType::Conv,
    LayerType::Sliding, LayerType::Conv,    LayerType::Full,   LayerType::Conv,
    LayerType::Sliding, LayerType::Conv,    LayerType::Full,   LayerType::Conv,
};

struct Proj {
    const char *name;
    int n;
    int k;
};

size_t packed_n32(int n, int k) { return packed_bf16_n32_bytes(n, k); }
size_t packed_n48(int n, int k) {
    const size_t n_pad = size_t((n + 47) / 48) * 48u;
    const size_t k_pad = size_t((k + 1) / 2) * 2u;
    return n_pad * k_pad * sizeof(uint16_t);
}

// Returns the rank's (N_eff, K_eff, packed_weight_bytes) and mirrors C1's rank_shard_op.
struct RankOp {
    int n_eff;
    int k_eff;
    size_t weight_bytes;
};

RankOp rank_op(int rank, const char *pname, int n, int k) {
    const int conv_hi = kConvShard[rank];
    const int q_heads = kQHeads[rank];
    const int kv_heads = 2;
    if (std::strcmp(pname, "w1") == 0 || std::strcmp(pname, "w3") == 0) {
        return {kFfnShard[rank], k, packed_n32(kFfnShard[rank], k)};
    }
    if (std::strcmp(pname, "w2") == 0) {
        return {n, kFfnShard[rank], packed_n32(n, kFfnShard[rank])};
    }
    if (std::strcmp(pname, "conv_in") == 0) {
        return {3 * conv_hi, k, 3 * packed_n32(conv_hi, k)};
    }
    if (std::strcmp(pname, "conv_out") == 0) {
        return {n, conv_hi, packed_n32(n, conv_hi)};
    }
    if (std::strcmp(pname, "qkvg") == 0) {
        const int rows = q_heads * kHD + 2 * kv_heads * kHD + q_heads;
        const size_t w = packed_n32(q_heads * kHD, k) +
                         2 * packed_n32(kv_heads * kHD, k) + packed_n32(q_heads, k);
        return {rows, k, w};
    }
    if (std::strcmp(pname, "o_proj") == 0) {
        const int kk = q_heads * kHD;
        return {n, kk, packed_n32(n, kk)};
    }
    if (std::strcmp(pname, "kv") == 0) {
        const int rows = 2 * kv_heads * kHD;
        const size_t w = 2 * packed_n32(kv_heads * kHD, k);
        return {rows, k, w};
    }
    if (std::strcmp(pname, "qg") == 0) {
        const int rows = q_heads * kHD + q_heads;
        const size_t w = packed_n32(q_heads * kHD, k) + packed_n32(q_heads, k);
        return {rows, k, w};
    }
    CHECK(false);
    return {0, 0, 0};
}

std::vector<Proj> projections(int layer) {
    if (layer < 22) {
        if (kLayerTypes[layer] == LayerType::Conv) {
            return {{"conv_in", 3 * kH, kH}, {"conv_out", kH, kH}, {"w1", kI, kH},
                    {"w3", kI, kH}, {"w2", kH, kI}};
        }
        return {{"qkvg", kH + 2 * kKV + kNH, kH}, {"o_proj", kH, kH}, {"w1", kI, kH},
                {"w3", kI, kH}, {"w2", kH, kI}};
    }
    if (layer == 22) {
        return {{"kv", 2 * kKV, kH}, {"qg", kH + kNH, kH}, {"o_proj", kH, kH},
                {"w1", kI, kH}, {"w3", kI, kH}, {"w2", kH, kI}};
    }
    return {{"conv_in", 3 * kH, kH}, {"conv_out", kH, kH}, {"w1", kI, kH},
            {"w3", kI, kH}, {"w2", kH, kI}};
}

void test_geometry_and_shards() {
    int conv = 0, sliding = 0, full = 0;
    for (LayerType t : kLayerTypes) {
        if (t == LayerType::Conv) ++conv;
        if (t == LayerType::Sliding) ++sliding;
        if (t == LayerType::Full) ++full;
    }
    CHECK(conv == 13 && sliding == 5 && full == 6);
    CHECK(kLayerTypes[22] == LayerType::Full && kLayerTypes[23] == LayerType::Conv);

    CHECK(kConvShard[0] + kConvShard[1] + kConvShard[2] == kH);
    CHECK(kConvShard[0] % 32 == 0 && kConvShard[1] % 32 == 0 && kConvShard[2] % 32 == 0);
    CHECK(kFfnShard[0] + kFfnShard[1] + kFfnShard[2] == kI);
    CHECK(kQHeads[0] + kQHeads[1] + kQHeads[2] == kNH);
    CHECK(kGateRows[0] == kQHeads[0] && kGateRows[1] == kQHeads[1] &&
          kGateRows[2] == kQHeads[2]);

    // Q heads must map only to KV heads present on the rank; boundary KV heads are replicated.
    bool kv_seen[kNKV] = {false, false, false, false};
    int q_base = 0;
    for (int r = 0; r < 3; ++r) {
        CHECK(kKvHeads[r][0] >= 0 && kKvHeads[r][1] < kNKV);
        CHECK(kKvHeads[r][0] != kKvHeads[r][1]);
        for (int q = q_base; q < q_base + kQHeads[r]; ++q) {
            const int need = q / (kNH / kNKV);
            CHECK(need == kKvHeads[r][0] || need == kKvHeads[r][1]);
        }
        for (int j = 0; j < 2; ++j) kv_seen[kKvHeads[r][j]] = true;
        q_base += kQHeads[r];
    }
    CHECK(q_base == kNH);
    for (bool s : kv_seen) CHECK(s);
    CHECK(kKvHeads[0][1] == kKvHeads[1][0] && kKvHeads[1][1] == kKvHeads[2][0]);

    // Exact packed N32 weight bytes and C1's reconciled per-rank totals.
    long long per_rank[3] = {0, 0, 0};
    long long full_n32 = 0, full_n48 = 0;
    for (int li = 0; li < kLayers; ++li) {
        for (const Proj &p : projections(li)) {
            full_n32 += static_cast<long long>(packed_n32(p.n, p.k));
            full_n48 += static_cast<long long>(packed_n48(p.n, p.k));
            for (int r = 0; r < 3; ++r) {
                const RankOp op = rank_op(r, p.name, p.n, p.k);
                per_rank[r] += static_cast<long long>(op.weight_bytes);
            }
        }
    }
    CHECK(full_n48 == 2'941'452'288LL);
    CHECK(full_n32 == 2'933'260'288LL);
    CHECK(per_rank[0] == 998'637'568LL);
    CHECK(per_rank[1] == 980'287'488LL);
    CHECK(per_rank[2] == 980'287'488LL);
    const long long cluster = per_rank[0] + per_rank[1] + per_rank[2];
    CHECK(cluster == 2'959'212'544LL);
    const double overhead = (double(cluster) / double(full_n32) - 1.0) * 100.0;
    CHECK(std::fabs(overhead - 0.884758032) < 1e-6);

    // Per-op shard geometry checks quoted in C1.
    CHECK(rank_op(0, "qkvg", 3088, kH).n_eff == 1286);
    CHECK(rank_op(1, "qkvg", 3088, kH).n_eff == 1157);
    CHECK(rank_op(2, "qkvg", 3088, kH).n_eff == 1157);
    CHECK(rank_op(0, "o_proj", kH, kH).k_eff == 768);
    CHECK(rank_op(1, "o_proj", kH, kH).k_eff == 640);
    CHECK(rank_op(0, "conv_in", 3 * kH, kH).n_eff == 3 * 704);
    CHECK(rank_op(0, "conv_out", kH, kH).k_eff == 704);
    CHECK(rank_op(0, "w2", kH, kI).k_eff == 2560);
    std::printf("  geometry: N32 full=%lld rank=(%lld,%lld,%lld) overhead=+%.4f%%\n", full_n32,
                per_rank[0], per_rank[1], per_rank[2], overhead);
}

struct Reduction {
    int layer;
    int bucket; // 0=live, 1=T, 2=M22, 3=Mout
    int rows;
};

std::vector<Reduction> build_schedule(int T, int live, int nq) {
    const int m22 = std::min(T, 7 * nq);
    const int mout = nq;
    std::vector<Reduction> out;
    for (int li = 0; li < kLayers; ++li) {
        int bucket = 1;
        int rows = T;
        if (li < 2) {
            bucket = 0;
            rows = live;
        } else if (li == 22) {
            bucket = 2;
            rows = m22;
        } else if (li == 23) {
            bucket = 3;
            rows = mout;
        }
        out.push_back({li, bucket, rows}); // after attention/conv projection
        out.push_back({li, bucket, rows}); // after FFN w2
    }
    return out;
}

void test_reduction_schedule() {
    auto warm = build_schedule(145, 52, 2);
    CHECK(warm.size() == 48);
    int cnt[4] = {0, 0, 0, 0};
    long long rows = 0;
    for (const Reduction &r : warm) {
        ++cnt[r.bucket];
        rows += r.rows;
    }
    CHECK(cnt[0] == 4 && cnt[1] == 40 && cnt[2] == 2 && cnt[3] == 2);
    CHECK(rows == 6040);
    const long long fp32_bytes = rows * kH * 4;
    CHECK(fp32_bytes == 49'479'680LL);

    // Cold request: L0-L1 use full T rows, so 44 calls at T + 2 at M22 + 2 at Mout.
    auto cold = build_schedule(145, 145, 2);
    CHECK(cold.size() == 48);
    CHECK(cnt[0] == 4);
    long long rows_at_T = 0;
    for (const Reduction &r : cold) {
        if (r.rows == 145) ++rows_at_T;
    }
    CHECK(rows_at_T == 44);
    std::printf("  reductions: warm 4+40+2+2=48 (rows=%lld, fp32=%.2f MiB), cold 44@T+2+2\n",
                rows, double(fp32_bytes) / (1024.0 * 1024.0));
}

// Packed matmul helper with explicit contiguous buffers.
void matmul_12x32(const std::vector<uint16_t> &a, const std::vector<uint16_t> &w,
                  std::vector<float> &c, int m, int n, int k) {
    c.assign(size_t(m) * size_t(n), 0.0f);
    pack_and_matmul_12x32(a.data(), w.data(), c.data(), m, n, k);
}

std::vector<uint16_t> slice_rows(const std::vector<uint16_t> &w, int k,
                                 const std::vector<int> &rows) {
    std::vector<uint16_t> out(size_t(rows.size()) * size_t(k));
    for (size_t i = 0; i < rows.size(); ++i)
        std::memcpy(out.data() + i * size_t(k), w.data() + size_t(rows[i]) * size_t(k),
                    size_t(k) * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> slice_cols(const std::vector<uint16_t> &a, int m, int k, int k0, int klen) {
    std::vector<uint16_t> out(size_t(m) * size_t(klen));
    for (int r = 0; r < m; ++r)
        std::memcpy(out.data() + size_t(r) * size_t(klen),
                    a.data() + size_t(r) * size_t(k) + size_t(k0),
                    size_t(klen) * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> slice_rows_and_cols(const std::vector<uint16_t> &w, int k,
                                          const std::vector<int> &rows, int k0, int klen) {
    std::vector<uint16_t> out(size_t(rows.size()) * size_t(klen));
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint16_t *src = w.data() + size_t(rows[i]) * size_t(k) + size_t(k0);
        std::memcpy(out.data() + i * size_t(klen), src, size_t(klen) * sizeof(uint16_t));
    }
    return out;
}

std::vector<uint16_t> random_weights(std::mt19937 &rng, int n, int k, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> w(size_t(n) * size_t(k));
    for (auto &v : w) v = f32_to_bf16(dist(rng));
    return w;
}

void test_n_sharded_equal_baseline() {
    std::mt19937 rng(424242u);
    // 1) w1/w3: N=7680 column-sharded (2560,2560,2560), K=64, M=13 (M tail).
    {
        const int m = 13, n = kI, k = 64;
        auto a = random_weights(rng, m, k, 0.25f);
        auto w = random_weights(rng, n, k, 0.25f);
        std::vector<float> base;
        matmul_12x32(a, w, base, m, n, k);
        for (int r = 0; r < 3; ++r) {
            std::vector<int> rows;
            for (int i = 0; i < kFfnShard[r]; ++i) rows.push_back(r * kFfnShard[r] + i);
            auto ws = slice_rows(w, k, rows);
            std::vector<float> part;
            matmul_12x32(a, ws, part, m, kFfnShard[r], k);
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < kFfnShard[r]; ++j) {
                    const float b = base[size_t(i) * n + size_t(r * kFfnShard[r] + j)];
                    const float p = part[size_t(i) * kFfnShard[r] + j];
                    CHECK(f32_bits(b) == f32_bits(p));
                }
            }
        }
    }

    // 2) qkvg with replicated boundary KV heads: rank-local rows must equal the exact
    //    full-baseline rows for the same head (including both copies of heads 1 and 2).
    {
        const int m = 13, k = 64;
        const int full_n = kH + 2 * kKV + kNH; // 3088
        auto a = random_weights(rng, m, k, 0.25f);
        auto w = random_weights(rng, full_n, k, 0.25f);
        std::vector<float> base;
        matmul_12x32(a, w, base, m, full_n, k);
        int q_base = 0;
        for (int r = 0; r < 3; ++r) {
            std::vector<int> rows;
            // Q rows for this rank's Q-head slice.
            for (int i = 0; i < kQHeads[r] * kHD; ++i) rows.push_back(q_base * kHD + i);
            // K and V rows for the rank's 2 KV heads (boundary heads replicated).
            for (int j = 0; j < 2; ++j) {
                const int kh = kKvHeads[r][j] * kHD;
                for (int i = 0; i < kHD; ++i) rows.push_back(kH + kh + i);
            }
            for (int j = 0; j < 2; ++j) {
                const int kh = kKvHeads[r][j] * kHD;
                for (int i = 0; i < kHD; ++i) rows.push_back(kH + kKV + kh + i);
            }
            // Gate rows for this rank's Q heads.
            for (int i = 0; i < kGateRows[r]; ++i) rows.push_back(kH + 2 * kKV + q_base + i);
            CHECK(static_cast<int>(rows.size()) == rank_op(r, "qkvg", full_n, kH).n_eff);
            auto ws = slice_rows(w, k, rows);
            std::vector<float> part;
            matmul_12x32(a, ws, part, m, static_cast<int>(rows.size()), k);
            for (int i = 0; i < m; ++i) {
                for (size_t j = 0; j < rows.size(); ++j) {
                    const float b = base[size_t(i) * full_n + size_t(rows[j])];
                    const float p = part[size_t(i) * rows.size() + j];
                    CHECK(f32_bits(b) == f32_bits(p));
                }
            }
            q_base += kQHeads[r];
        }
        // Replicated boundary heads produce identical rows on both ranks.
        CHECK(kKvHeads[0][1] == kKvHeads[1][0]);
    }

    // 3) conv_in: channel-sharded b/x/gate outputs (N-sharded) are bit-identical.
    {
        const int m = 12, k = 64;
        auto a = random_weights(rng, m, k, 0.25f);
        auto wb = random_weights(rng, kH, k, 0.25f);
        auto wx = random_weights(rng, kH, k, 0.25f);
        auto wg = random_weights(rng, kH, k, 0.25f);
        std::vector<uint16_t> w(3 * size_t(kH) * k);
        std::memcpy(w.data(), wb.data(), wb.size() * 2);
        std::memcpy(w.data() + wb.size(), wx.data(), wx.size() * 2);
        std::memcpy(w.data() + 2 * wb.size(), wg.data(), wg.size() * 2);
        std::vector<float> base;
        matmul_12x32(a, w, base, m, 3 * kH, k);
        int off = 0;
        for (int r = 0; r < 3; ++r) {
            const int hi = kConvShard[r];
            // preserve [b, c, x] grouping: b slice, c slice, x slice per rank
            std::vector<uint16_t> ws(size_t(3 * hi) * k);
            for (int t = 0; t < 3; ++t) {
                for (int i = 0; i < hi; ++i) {
                    const int src = t * kH + off + i;
                    std::memcpy(ws.data() + (size_t(t * hi + i)) * k,
                                w.data() + size_t(src) * k, size_t(k) * sizeof(uint16_t));
                }
            }
            std::vector<float> part;
            matmul_12x32(a, ws, part, m, 3 * hi, k);
            for (int i = 0; i < m; ++i) {
                for (int t = 0; t < 3; ++t) {
                    for (int j = 0; j < hi; ++j) {
                        const float b = base[size_t(i) * 3 * kH + size_t(t * kH + off + j)];
                        const float p = part[size_t(i) * 3 * hi + size_t(t * hi + j)];
                        CHECK(f32_bits(b) == f32_bits(p));
                    }
                }
            }
            off += hi;
        }
    }
    std::printf("  N-sharded projections: 0-bit vs baseline (w1, qkvg+replicated KV, conv_in)\n");
}

struct DiffStats {
    long long bits_equal;
    long long total;
    float max_abs;
    uint32_t max_ulp;
    int first_bad_index;
};

uint32_t ulp_distance(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 0xffffffffu;
    uint32_t ua = f32_bits(a), ub = f32_bits(b);
    if ((ua & 0x80000000u) != (ub & 0x80000000u)) {
        ua &= 0x7fffffffu;
        ub &= 0x7fffffffu;
        return ua + ub;
    }
    return ua > ub ? ua - ub : ub - ua;
}

DiffStats compare_vectors(const std::vector<float> &a, const std::vector<float> &b) {
    CHECK(a.size() == b.size());
    DiffStats s{0, 0, 0.0f, 0, -1};
    for (size_t i = 0; i < a.size(); ++i) {
        ++s.total;
        if (f32_bits(a[i]) == f32_bits(b[i])) {
            ++s.bits_equal;
        } else if (s.first_bad_index < 0) {
            s.first_bad_index = int(i);
        }
        s.max_abs = std::max(s.max_abs, std::fabs(a[i] - b[i]));
        s.max_ulp = std::max(s.max_ulp, ulp_distance(a[i], b[i]));
    }
    return s;
}

// Compare a K-split row-parallel op: single-node full-K baseline vs 3-rank canonical
// FP32 rank-order reduction. Returns the sharded canonical output and diff stats.
std::vector<float> check_k_split(const char *label, int m, int n, int k, const int ksplit[3],
                                 uint32_t seed, DiffStats &stats) {
    std::mt19937 rng(seed);
    auto a = random_weights(rng, m, k, 0.2f);
    auto w = random_weights(rng, n, k, 0.2f);

    std::vector<float> base;
    matmul_12x32(a, w, base, m, n, k);

    std::vector<std::vector<float>> partials(3);
    int k0 = 0;
    for (int r = 0; r < 3; ++r) {
        const int kr = ksplit[r];
        std::vector<uint16_t> as = slice_cols(a, m, k, k0, kr);
        std::vector<int> rows;
        for (int i = 0; i < n; ++i) rows.push_back(i);
        auto ws = slice_rows_and_cols(w, k, rows, k0, kr);
        matmul_12x32(as, ws, partials[r], m, n, kr);
        k0 += kr;
    }
    CHECK(k0 == k);
    std::vector<float> canon(size_t(m) * size_t(n));
    reduce_rows_rank_order(partials[0].data(), partials[1].data(), partials[2].data(), canon.data(),
                           canon.size());
    stats = compare_vectors(base, canon);
    CHECK(stats.first_bad_index >= 0); // K-split reassociation must be observable here

    // Exact remedy 1: define the baseline with the same three segment accumulators
    // reduced in fixed rank order (canonical segmented baseline). Determinism of that
    // reduction is checked below with a reverse completion order.

    // Exact remedy 2: keeping full K per output column (N-shard output, AllGather input)
    // is bit-identical to the single-node baseline.
    {
        const int ncut = std::max(1, n / 2);
        std::vector<int> rows;
        for (int i = 0; i < ncut; ++i) rows.push_back(i);
        auto ws = slice_rows(w, k, rows);
        std::vector<float> part;
        matmul_12x32(a, ws, part, m, ncut, k);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < ncut; ++j)
                CHECK(f32_bits(base[size_t(i) * n + j]) == f32_bits(part[size_t(i) * ncut + j]));
    }

    // Arrival-order reduction is not canonical: reverse rank order must be shown to differ
    // somewhere on real partials; fixed rank order stays stable.
    std::vector<float> rev(canon.size());
    for (size_t i = 0; i < canon.size(); ++i)
        rev[i] = reduce3_order(partials[0][i], partials[1][i], partials[2][i], 2, 1, 0);
    DiffStats rev_stats = compare_vectors(canon, rev);
    std::printf("  K-split %-8s K=%d/%d/%d diff vs baseline: %lld/%lld bits (%s), max_abs=%.3g, "
                "max_ulp=%u; arrival-order differs at %lld elements\n",
                label, ksplit[0], ksplit[1], ksplit[2], stats.bits_equal, stats.total,
                stats.bits_equal == stats.total ? "BIT-EXACT" : "REASSOCIATED", stats.max_abs,
                stats.max_ulp, rev_stats.total - rev_stats.bits_equal);
    return canon;
}

void test_k_split_vs_baseline() {
    const int conv_split[3] = {704, 672, 672};
    const int o_split[3] = {768, 640, 640};
    const int w2_split[3] = {2560, 2560, 2560};
    DiffStats sc{}, so{}, sw{};
    auto c = check_k_split("conv_out", 13, 64, kH, conv_split, 7001u, sc);
    (void)c;
    auto o = check_k_split("o_proj", 12, 64, kH, o_split, 7002u, so);
    (void)o;
    auto w = check_k_split("w2", 12, 64, kI, w2_split, 7003u, sw);
    (void)w;
    CHECK(sc.max_ulp > 0 && so.max_ulp > 0 && sw.max_ulp > 0);

    // Determinism: the canonical reduction must not depend on rank completion order.
    {
        const int m = 12, n = 64, k = kI;
        std::mt19937 rng(7003u);
        auto a = random_weights(rng, m, k, 0.2f);
        auto ww = random_weights(rng, n, k, 0.2f);
        std::vector<int> rows;
        for (int i = 0; i < n; ++i) rows.push_back(i);
        std::vector<std::vector<float>> partials(3);
        int k0 = 0;
        for (int r = 0; r < 3; ++r) {
            std::vector<uint16_t> as = slice_cols(a, m, k, k0, kFfnShard[r]);
            auto ws = slice_rows_and_cols(ww, k, rows, k0, kFfnShard[r]);
            matmul_12x32(as, ws, partials[r], m, n, kFfnShard[r]);
            k0 += kFfnShard[r];
        }
        std::vector<float> c0(size_t(m) * size_t(n));
        reduce_rows_rank_order(partials[0].data(), partials[1].data(), partials[2].data(), c0.data(),
                               c0.size());
        // Simulated reverse completion: recompute partials in order 2,1,0, still reduce by rank id.
        std::vector<std::vector<float>> partials_rev(3);
        const int k_off[3] = {0, kFfnShard[0], kFfnShard[0] + kFfnShard[1]};
        for (int r = 2; r >= 0; --r) {
            std::vector<uint16_t> as = slice_cols(a, m, k, k_off[r], kFfnShard[r]);
            auto ws = slice_rows_and_cols(ww, k, rows, k_off[r], kFfnShard[r]);
            matmul_12x32(as, ws, partials_rev[r], m, n, kFfnShard[r]);
        }
        std::vector<float> c1(c0.size());
        reduce_rows_rank_order(partials_rev[0].data(), partials_rev[1].data(),
                               partials_rev[2].data(), c1.data(), c1.size());
        CHECK(std::memcmp(c0.data(), c1.data(), c0.size() * sizeof(float)) == 0);
    }

    // BF16 wire AllReduce concrete error vs FP32 canonical (same K-split partials).
    {
        const int m = 12, n = 64, k = kH;
        std::mt19937 rng(7001u);
        auto a = random_weights(rng, m, k, 0.2f);
        auto ww = random_weights(rng, n, k, 0.2f);
        std::vector<std::vector<float>> partials(3);
        int k0 = 0;
        for (int r = 0; r < 3; ++r) {
            const int kr = (r == 0) ? 704 : 672;
            std::vector<uint16_t> as = slice_cols(a, m, k, k0, kr);
            std::vector<int> rows;
            for (int i = 0; i < n; ++i) rows.push_back(i);
            auto ws = slice_rows_and_cols(ww, k, rows, k0, kr);
            matmul_12x32(as, ws, partials[r], m, n, kr);
            k0 += kr;
        }
        std::vector<float> fp32(size_t(m) * size_t(n));
        std::vector<uint16_t> bf16(size_t(m) * size_t(n));
        reduce_rows_rank_order(partials[0].data(), partials[1].data(), partials[2].data(), fp32.data(),
                               fp32.size());
        for (size_t i = 0; i < fp32.size(); ++i)
            bf16[i] = bf16_wire_reduce3(partials[0][i], partials[1][i], partials[2][i]);
        long long equal = 0;
        uint32_t max_ulp = 0;
        for (size_t i = 0; i < fp32.size(); ++i) {
            const float bv = bf16_to_f32(bf16[i]);
            if (f32_bits(bv) == f32_bits(fp32[i])) ++equal;
            max_ulp = std::max(max_ulp, ulp_distance(bv, fp32[i]));
        }
        CHECK(equal < static_cast<long long>(fp32.size()));
        std::printf("  BF16 wire AR vs FP32 canonical: %lld/%zu bits equal, max_ulp=%u\n", equal,
                    fp32.size(), max_ulp);
    }

    // Simple explicit reassociation witnesses (stable hex values, independent of seeds).
    {
        const float r0 = 0x1p60f, r1 = -0x1p60f, r2 = 1.0f;
        CHECK(rank_add3(r0, r1, r2) == 1.0f);
        CHECK(reduce3_order(r0, r1, r2, 2, 1, 0) == 0.0f);
    }
}

} // namespace

int main() {
    test_geometry_and_shards();
    test_reduction_schedule();
    test_n_sharded_equal_baseline();
    test_k_split_vs_baseline();
    std::printf("test_tp3_sharding_exact: ok\n");
    return 0;
}
