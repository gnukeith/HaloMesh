#pragma once

// Exact sharded sampling and speculative verification for 3-rank vocabulary shards.
//
// Preserves every floating-point addition order, tie-break rule, underflow path,
// normalization choice (hot reciprocal multiply vs fallback division), RNG state,
// and full-vocabulary fallback of kernels/runtime/src/math.cpp without gathering
// full 129,280-float logit rows on the hot path, and eliminates redundant
// K * 129,280 * 8 B `pending_q_probs` storage whenever provably possible.
//
// Fail-closed contract:
//   * Never approximates top_p or top_k cutoffs; if a certified interval does not
//     prove the cutoff, runs an exact 2-hop 8-byte ID-order sum_all chain, and
//     if the cutoff lies outside the hot set, falls back explicitly to full gather.
//   * Rejects invalid draft IDs, missing q, q[d] <= 0 / q[d] > 1 / NaN before
//     consuming RNG; rejects Z <= 0 / non-finite residual after the acceptance draw
//     and before any residual draw.

#include "halomesh_engine.h"
#include "halomesh_transport.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace hmrt {

// Forward declarations matching runtime_internal.hpp (zero circular dependency).
struct Rng;
void split32_extents(int dim, int out[3]);
uint32_t sample_logits(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                       Rng &rng, uint32_t *tie_token);
void build_distribution(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                        std::vector<double> &probs);
uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng);

struct ShardWireStats {
    uint64_t inline_rounds = 0;
    uint64_t inline_bytes = 0;         // single-peer payload sum (per-rank)
    uint64_t inline_egress_bytes = 0;  // 2-peer triangle egress sum (2 * len per round)
    uint64_t allgather_rounds = 0;
    uint64_t allgather_bytes = 0;      // local-slice payload sum (per-rank)
    uint64_t allgather_egress_bytes = 0; // 2-peer triangle egress (2 * own_len or 2 * 64 B credit)
    uint64_t exact_sum_chains = 0;
    uint64_t full_gather_fallbacks = 0;
};

struct ShardTransport {
    uint32_t rank = 0;
    ShardWireStats *stats = nullptr;
    virtual ~ShardTransport() = default;

    // Symmetric inline exchange (1..96 bytes). Fills `all_ranks[r]` indexed by global
    // rank r in {0, 1, 2}, including `all_ranks[rank] = local`.
    virtual hm_engine_status_t exchange_inline_by_rank(
        const uint8_t *local, uint32_t len,
        uint8_t all_ranks[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) = 0;

    // Disjoint variable-size allgather across ranks 0..2.
    virtual hm_engine_status_t allgather_bytes(const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
                                               const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
                                               const void *local_src, void *full_dst) = 0;
};

struct ShardLayout {
    int total = 0;
    uint32_t sizes[3]{};
    uint32_t offsets[3]{};

    static bool build(int vocab, ShardLayout &out) {
        if (vocab <= 0 || (vocab % 32) != 0) return false;
        int ext[3]{};
        split32_extents(vocab, ext);
        if (ext[0] <= 0 || ext[1] <= 0 || ext[2] <= 0) return false;
        if (ext[0] > 65535 || ext[1] > 65535 || ext[2] > 65535) return false;
        out.total = vocab;
        out.sizes[0] = uint32_t(ext[0]);
        out.sizes[1] = uint32_t(ext[1]);
        out.sizes[2] = uint32_t(ext[2]);
        out.offsets[0] = 0u;
        out.offsets[1] = out.sizes[0];
        out.offsets[2] = out.sizes[0] + out.sizes[1];
        return int(out.offsets[2] + out.sizes[2]) == vocab;
    }

    uint32_t owner_of(uint32_t token) const {
        if (token < offsets[1]) return 0u;
        if (token < offsets[2]) return 1u;
        if (token < uint32_t(total)) return 2u;
        return UINT32_MAX;
    }
};

// Compact, bit-exact sharded representation of a probability distribution over
// the full vocabulary. Replaces replicated K * 129,280 * 8 B `pending_q_probs`:
//   * Sparse:      ascending-ID-sorted nonzero (id, prob) entries (~16 * |supp| B).
//   * LocalLogits: local FP32 shard + (gmax, inv_t, inv_sum) (172,416 B vs 1,034,240 B, 6x cut).
//   * LocalProbs:  local normalized binary64 shard (344,832 B vs 1,034,240 B, 3x cut).
struct ShardedDist {
    enum class Kind : uint8_t { Empty = 0, Sparse = 1, LocalLogits = 2, LocalProbs = 3 };
    struct Entry {
        uint32_t id;
        double prob;
    };

    Kind kind = Kind::Empty;
    uint32_t vocab = 0;
    uint32_t shard_off = 0;
    uint32_t shard_len = 0;
    double gmax = 0.0;
    double inv_t = 0.0;
    double inv_sum = 0.0;
    std::vector<Entry> sparse;       // Kind::Sparse: strictly ascending global id, prob > 0
    std::vector<float> local_logits; // Kind::LocalLogits: [shard_len]
    std::vector<double> local_probs; // Kind::LocalProbs:  [shard_len]

    size_t memory_bytes() const {
        return sparse.size() * sizeof(Entry) + local_logits.size() * sizeof(float) +
               local_probs.size() * sizeof(double);
    }

    // Exact binary64 probability at global token id `tok`. For LocalLogits /
    // LocalProbs, caller must be the owning rank of `tok`.
    double prob_at_local(uint32_t tok) const {
        if (kind == Kind::Sparse) {
            auto it = std::lower_bound(sparse.begin(), sparse.end(), tok,
                                       [](const Entry &e, uint32_t t) { return e.id < t; });
            return (it != sparse.end() && it->id == tok) ? it->prob : 0.0;
        }
        if (tok < shard_off || tok >= shard_off + shard_len) return 0.0;
        const uint32_t j = tok - shard_off;
        if (kind == Kind::LocalLogits)
            return std::exp(double(local_logits[j]) * inv_t - gmax) * inv_sum;
        if (kind == Kind::LocalProbs) return local_probs[j];
        return 0.0;
    }

    // Materialize this rank's local shard [shard_off .. shard_off + shard_len) as binary64.
    void materialize_local(uint32_t off, uint32_t len, std::vector<double> &out) const {
        out.assign(len, 0.0);
        if (kind == Kind::Sparse) {
            for (const auto &e : sparse)
                if (e.id >= off && e.id < off + len) out[e.id - off] = e.prob;
        } else if (kind == Kind::LocalLogits) {
            for (uint32_t j = 0; j < len; ++j)
                out[j] = std::exp(double(local_logits[j]) * inv_t - gmax) * inv_sum;
        } else if (kind == Kind::LocalProbs) {
            for (uint32_t j = 0; j < len; ++j) out[j] = local_probs[j];
        }
    }
};

struct ShardedPendingQ {
    std::vector<ShardedDist> dists;

    void clear() { dists.clear(); }
    bool empty() const { return dists.empty(); }
    size_t rows() const { return dists.size(); }
    size_t memory_bytes() const {
        size_t total = 0;
        for (const auto &d : dists) total += d.memory_bytes();
        return total;
    }
};

enum class SpecAcceptRule : uint8_t {
    // Exact rational comparison of binary64 u * q < p using 128-bit significands
    // (opt-in for diagnostics/tests only; never production default).
    ExactRational = 0,
    // Legacy IEEE-754 double expression `u * q < p` (frozen production default;
    // matches unmodified pre17 forward.cpp acceptance at every boundary).
    LegacyDouble = 1
};

namespace detail {

inline constexpr uint32_t kCandWireBytes = 6u;
inline constexpr uint32_t kMaxInlineCands = HM_RDMA_INLINE_MAX_BYTES / kCandWireBytes; // 16
inline constexpr uint32_t kMaxExchangeCands = 4096u; // 24 KiB cap vs 517 KiB full gather

struct CandRec {
    double k;
    double w;
    float logit;
    uint32_t id;
};

inline bool cand_cmp(const CandRec &a, const CandRec &b) {
    if (a.k != b.k) return a.k > b.k;
    return a.id < b.id;
}

inline int clz128(__uint128_t x) {
    const uint64_t hi = uint64_t(x >> 64);
    if (hi != 0) return __builtin_clzll(hi);
    const uint64_t lo = uint64_t(x);
    return 64 + __builtin_clzll(lo);
}

inline void decompose_pos_f64(double x, uint64_t &mant, int &exp2) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, 8);
    const int raw_exp = int((bits >> 52) & 0x7ffu);
    const uint64_t frac = bits & ((uint64_t(1) << 52) - 1u);
    if (raw_exp == 0) {
        mant = frac;
        exp2 = -1074;
    } else {
        mant = (uint64_t(1) << 52) | frac;
        exp2 = raw_exp - 1075;
    }
}

inline hm_engine_status_t xchg_inline(ShardTransport &tr, const void *local, uint32_t len,
                                      uint8_t out[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) {
    if (!len || len > HM_RDMA_INLINE_MAX_BYTES || tr.rank >= HM_RDMA_WORLD_SIZE)
        return HM_ENGINE_E_PROTOCOL;
    if (tr.stats) {
        ++tr.stats->inline_rounds;
        tr.stats->inline_bytes += len;
        tr.stats->inline_egress_bytes += uint64_t(len) * HM_RDMA_LINKS;
    }
    return tr.exchange_inline_by_rank(static_cast<const uint8_t *>(local), len, out);
}

inline hm_engine_status_t xchg_allgather(ShardTransport &tr, const size_t offsets[3],
                                         const size_t bytes[3], const void *src, void *dst) {
    if (tr.rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    if (tr.stats) {
        ++tr.stats->allgather_rounds;
        tr.stats->allgather_bytes += bytes[tr.rank];
        const uint64_t total = uint64_t(bytes[0]) + uint64_t(bytes[1]) + uint64_t(bytes[2]);
        if (total > 0u) {
            const uint64_t per_peer = bytes[tr.rank] > 0u ? uint64_t(bytes[tr.rank]) : 64u;
            tr.stats->allgather_egress_bytes += per_peer * HM_RDMA_LINKS;
        }
    }
    return tr.allgather_bytes(offsets, bytes, src, dst);
}

// 2-hop exact ID-order binary64 sum chain across ranks 0 -> 1 -> 2, then broadcast.
// Reproduces `double acc = 0.0; for (int i = 0; i < n; ++i) acc += fn(i);` bit-for-bit,
// returning the exact post-rank-0 (`t0`), post-rank-1 (`t1`), and post-rank-2 (`total`)
// accumulators plus the highest global index with positive value (`last_nz`).
template <class AddShard>
inline hm_engine_status_t exact_id_order_chain(ShardTransport &tr, AddShard add_shard,
                                               uint32_t local_last_nz, double &t0, double &t1,
                                               double &total, uint32_t &global_last_nz) {
    if (tr.stats) ++tr.stats->exact_sum_chains;
    uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};

    // Hop 1: Rank 0 computes t0 from 0.0 and exchanges (t0, local_last_nz).
    double acc0 = 0.0;
    if (tr.rank == 0u) acc0 = add_shard(0.0);
    std::memcpy(msg, &acc0, 8);
    std::memcpy(msg + 8, &local_last_nz, 4);
    auto st = xchg_inline(tr, msg, 12u, all);
    if (st != HM_ENGINE_OK) return st;
    std::memcpy(&t0, all[0], 8);
    uint32_t nz[3]{};
    for (unsigned r = 0; r < 3u; ++r) std::memcpy(&nz[r], all[r] + 8, 4);
    global_last_nz = 0u;
    for (int r = 2; r >= 0; --r) {
        if (nz[r] != UINT32_MAX) {
            global_last_nz = nz[r];
            break;
        }
    }

    // Hop 2: Rank 1 accumulates starting from exact t0 -> t1.
    double acc1 = 0.0;
    if (tr.rank == 1u) acc1 = add_shard(t0);
    std::memcpy(msg, &acc1, 8);
    st = xchg_inline(tr, msg, 8u, all);
    if (st != HM_ENGINE_OK) return st;
    std::memcpy(&t1, all[1], 8);

    // Hop 3: Rank 2 accumulates starting from exact t1 -> total.
    double acc2 = 0.0;
    if (tr.rank == 2u) acc2 = add_shard(t1);
    std::memcpy(msg, &acc2, 8);
    st = xchg_inline(tr, msg, 8u, all);
    if (st != HM_ENGINE_OK) return st;
    std::memcpy(&total, all[2], 8);
    return HM_ENGINE_OK;
}

inline hm_engine_status_t exchange_candidates(ShardTransport &tr, const ShardLayout &layout,
                                              const std::vector<CandRec> &local_cands,
                                              const uint32_t counts[3], double inv_t, double gmax,
                                              std::vector<CandRec> &merged) {
    const uint32_t max_c = std::max({counts[0], counts[1], counts[2]});
    const uint32_t sum_c = counts[0] + counts[1] + counts[2];
    if (counts[tr.rank] != local_cands.size()) return HM_ENGINE_E_PROTOCOL;
    merged.clear();
    merged.reserve(sum_c);
    if (sum_c == 0u) return HM_ENGINE_OK;

    auto pack_rec = [](uint8_t *dst, const CandRec &c, uint32_t shard_off) {
        const uint32_t local_id = c.id - shard_off;
        std::memcpy(dst, &c.logit, 4);
        dst[4] = uint8_t(local_id & 0xffu);
        dst[5] = uint8_t((local_id >> 8) & 0xffu);
    };
    auto unpack_rec = [&](const uint8_t *src, uint32_t r, CandRec &out) -> bool {
        float logit = 0.f;
        std::memcpy(&logit, src, 4);
        const uint32_t local_id = uint32_t(src[4]) | (uint32_t(src[5]) << 8);
        if (local_id >= layout.sizes[r]) return false;
        const double kv = double(logit) * inv_t;
        out = {kv, std::exp(kv - gmax), logit, layout.offsets[r] + local_id};
        return true;
    };

    if (max_c <= kMaxInlineCands) {
        uint8_t tx[HM_RDMA_INLINE_MAX_BYTES]{};
        uint8_t rx[3][HM_RDMA_INLINE_MAX_BYTES]{};
        for (uint32_t i = 0; i < counts[tr.rank]; ++i)
            pack_rec(tx + i * kCandWireBytes, local_cands[i], layout.offsets[tr.rank]);
        auto st = xchg_inline(tr, tx, max_c * kCandWireBytes, rx);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t r = 0; r < 3u; ++r) {
            for (uint32_t i = 0; i < counts[r]; ++i) {
                CandRec rec{};
                if (!unpack_rec(rx[r] + i * kCandWireBytes, r, rec)) return HM_ENGINE_E_PROTOCOL;
                merged.push_back(rec);
            }
        }
        return HM_ENGINE_OK;
    }

    size_t rank_bytes[3]{size_t(counts[0]) * kCandWireBytes, size_t(counts[1]) * kCandWireBytes,
                         size_t(counts[2]) * kCandWireBytes};
    size_t rank_offsets[3]{0u, rank_bytes[0], rank_bytes[0] + rank_bytes[1]};
    std::vector<uint8_t> full(rank_offsets[2] + rank_bytes[2], 0u);
    for (uint32_t i = 0; i < counts[tr.rank]; ++i)
        pack_rec(full.data() + rank_offsets[tr.rank] + i * kCandWireBytes, local_cands[i],
                 layout.offsets[tr.rank]);
    auto st = xchg_allgather(tr, rank_offsets, rank_bytes,
                             full.data() + rank_offsets[tr.rank], full.data());
    if (st != HM_ENGINE_OK) return st;
    for (uint32_t r = 0; r < 3u; ++r) {
        const uint8_t *base = full.data() + rank_offsets[r];
        for (uint32_t i = 0; i < counts[r]; ++i) {
            CandRec rec{};
            if (!unpack_rec(base + i * kCandWireBytes, r, rec)) return HM_ENGINE_E_PROTOCOL;
            merged.push_back(rec);
        }
    }
    return HM_ENGINE_OK;
}

inline hm_engine_status_t gather_full_via_transport(ShardTransport &tr, const ShardLayout &layout,
                                                    const float *local_logits,
                                                    std::vector<float> &full_out) {
    if (tr.stats) ++tr.stats->full_gather_fallbacks;
    full_out.resize(size_t(layout.total));
    const size_t offsets[3]{size_t(layout.offsets[0]) * sizeof(float),
                            size_t(layout.offsets[1]) * sizeof(float),
                            size_t(layout.offsets[2]) * sizeof(float)};
    const size_t bytes[3]{size_t(layout.sizes[0]) * sizeof(float),
                          size_t(layout.sizes[1]) * sizeof(float),
                          size_t(layout.sizes[2]) * sizeof(float)};
    std::memcpy(full_out.data() + layout.offsets[tr.rank], local_logits, bytes[tr.rank]);
    return xchg_allgather(tr, offsets, bytes, local_logits, full_out.data());
}

} // namespace detail

// Exact rational binary64 acceptance predicate: returns true iff exact real u * qd < pd.
// Handles every normal and subnormal binary64 value (including p=2^-1074, q=3*2^-1074)
// with zero rounding error and zero underflow bias.
inline bool spec_accept_exact(double u, double qd, double pd) {
    if (!(qd > 0.0 && qd <= 1.0) || !std::isfinite(u) || !std::isfinite(pd)) return false;
    if (u < 0.0 || pd <= 0.0) return false;
    if (u == 0.0) return pd > 0.0;
    if (u < 1.0 && pd >= qd) return true;
    uint64_t mu = 0, mq = 0, mp = 0;
    int eu = 0, eq = 0, ep = 0;
    detail::decompose_pos_f64(u, mu, eu);
    detail::decompose_pos_f64(qd, mq, eq);
    detail::decompose_pos_f64(pd, mp, ep);
    const __uint128_t prod = __uint128_t(mu) * __uint128_t(mq);
    const int bl_p = 127 - detail::clz128(prod);
    const int bl_m = 63 - __builtin_clzll(mp);
    const int lhs_msb = eu + eq + bl_p;
    const int rhs_msb = ep + bl_m;
    if (lhs_msb != rhs_msb) return lhs_msb < rhs_msb;
    const __uint128_t lhs_norm = prod << (127 - bl_p);
    const __uint128_t rhs_norm = __uint128_t(mp) << (127 - bl_m);
    return lhs_norm < rhs_norm;
}

inline bool spec_accept_predicate(double u, double qd, double pd, SpecAcceptRule rule) {
    return rule == SpecAcceptRule::ExactRational ? spec_accept_exact(u, qd, pd) : (u * qd < pd);
}

// Bit-exact sharded equivalent of hmrt::sample_logits() for a vocabulary sharded
// across 3 ranks with split32_extents(). Preserves every floating addition order,
// tie rule (score desc, lower global ID), crossing item (cum >= need), underflow,
// and exact Rng state.
inline hm_engine_status_t sharded_sample_logits(ShardTransport &tr, const float *local_logits,
                                                int vocab, float temperature, uint32_t top_k,
                                                float top_p, Rng &rng, uint32_t *token_out,
                                                uint32_t *tie_token = nullptr) {
    if (!token_out || !local_logits || tr.rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    if (vocab <= 0) {
        *token_out = 0u;
        return HM_ENGINE_OK;
    }
    ShardLayout layout{};
    if (!ShardLayout::build(vocab, layout)) return HM_ENGINE_E_PROTOCOL;
    const uint32_t off = layout.offsets[tr.rank];
    const uint32_t len = layout.sizes[tr.rank];

    // Greedy path: exact FP32 argmax, lower global ID wins ties, 0 RNG draws.
    if (!(temperature > 0.f)) {
        uint32_t best_j = 0u;
        float best_v = local_logits[0];
        bool any_nan = std::isnan(best_v);
        for (uint32_t j = 1u; j < len; ++j) {
            const float v = local_logits[j];
            if (std::isnan(v)) any_nan = true;
            if (v > best_v) {
                best_v = v;
                best_j = j;
            }
        }
        uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
        uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};
        uint32_t flags = (any_nan ? 1u : 0u) | (std::isnan(local_logits[0]) ? 2u : 0u);
        std::memcpy(msg, &best_v, 4);
        std::memcpy(msg + 4, &best_j, 4);
        std::memcpy(msg + 8, &flags, 4);
        auto st = detail::xchg_inline(tr, msg, 12u, all);
        if (st != HM_ENGINE_OK) return st;
        uint32_t f0 = 0, f1 = 0, f2 = 0;
        std::memcpy(&f0, all[0] + 8, 4);
        std::memcpy(&f1, all[1] + 8, 4);
        std::memcpy(&f2, all[2] + 8, 4);
        if ((f0 | f1 | f2) & 3u) {
            std::vector<float> full;
            st = detail::gather_full_via_transport(tr, layout, local_logits, full);
            if (st != HM_ENGINE_OK) return st;
            *token_out = sample_logits(full.data(), vocab, temperature, top_k, top_p, rng, tie_token);
            return HM_ENGINE_OK;
        }
        float gb = 0.f;
        uint32_t gtok = 0u;
        for (uint32_t r = 0; r < 3u; ++r) {
            float bv = 0.f;
            uint32_t bj = 0u;
            std::memcpy(&bv, all[r], 4);
            std::memcpy(&bj, all[r] + 4, 4);
            if (bj >= layout.sizes[r]) return HM_ENGINE_E_PROTOCOL;
            const uint32_t tok = layout.offsets[r] + bj;
            if (r == 0u || bv > gb || (bv == gb && tok < gtok)) {
                gb = bv;
                gtok = tok;
            }
        }
        if (tie_token) *tie_token = gtok;
        *token_out = gtok;
        return HM_ENGINE_OK;
    }

    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double local_max = -std::numeric_limits<double>::infinity();
    bool have_non_nan = false;
    bool has_nan = false;
    bool has_pos_inf = false;
    for (uint32_t j = 0; j < len; ++j) {
        const double kv = double(local_logits[j]) * inv_t;
        if (std::isnan(kv)) {
            has_nan = true;
            continue;
        }
        if (std::isinf(kv) && kv > 0.0) has_pos_inf = true;
        if (!have_non_nan || kv > local_max) {
            local_max = kv;
            have_non_nan = true;
        }
    }

    // Round 1: global max and non-finite detection (12 B inline).
    uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t r1_flags = (has_nan ? 1u : 0u) | (has_pos_inf ? 2u : 0u) |
                        (have_non_nan ? 0u : 4u);
    std::memcpy(msg, &local_max, 8);
    std::memcpy(msg + 8, &r1_flags, 4);
    auto st = detail::xchg_inline(tr, msg, 12u, all);
    if (st != HM_ENGINE_OK) return st;

    uint32_t any_r1_flags = 0u;
    double gmax = -std::numeric_limits<double>::infinity();
    for (uint32_t r = 0; r < 3u; ++r) {
        double m = 0.0;
        uint32_t f = 0u;
        std::memcpy(&m, all[r], 8);
        std::memcpy(&f, all[r] + 8, 4);
        any_r1_flags |= f;
        if (r == 0u || m > gmax) gmax = m;
    }
    // Fail-safe full gather for NaN / +Inf / all -Inf so exact math.cpp semantics hold.
    if (any_r1_flags || !std::isfinite(gmax)) {
        std::vector<float> full;
        st = detail::gather_full_via_transport(tr, layout, local_logits, full);
        if (st != HM_ENGINE_OK) return st;
        *token_out = sample_logits(full.data(), vocab, temperature, top_k, top_p, rng, tie_token);
        return HM_ENGINE_OK;
    }

    int keep = vocab;
    if (top_k > 0u && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);
    const double hot_cut = gmax - 18.0;

    std::vector<detail::CandRec> local_hot;
    local_hot.reserve(256);
    double local_sum = 0.0;
    bool local_tail_nz = false;
    for (uint32_t j = 0; j < len; ++j) {
        const double kv = double(local_logits[j]) * inv_t;
        const double w = std::exp(kv - gmax);
        local_sum += w;
        if (kv >= hot_cut)
            local_hot.push_back({kv, w, local_logits[j], off + j});
        else if (w != 0.0)
            local_tail_nz = true;
    }

    // Round 2: exchange local_sum, local_hot_count, tail_nonzero (16 B inline).
    const uint32_t local_hot_n = uint32_t(local_hot.size());
    const uint32_t local_tail_flag = local_tail_nz ? 1u : 0u;
    std::memcpy(msg, &local_sum, 8);
    std::memcpy(msg + 8, &local_hot_n, 4);
    std::memcpy(msg + 12, &local_tail_flag, 4);
    st = detail::xchg_inline(tr, msg, 16u, all);
    if (st != HM_ENGINE_OK) return st;

    double shard_sums[3]{};
    uint32_t hot_counts[3]{};
    uint32_t any_tail_nz = 0u;
    for (uint32_t r = 0; r < 3u; ++r) {
        uint32_t tf = 0u;
        std::memcpy(&shard_sums[r], all[r], 8);
        std::memcpy(&hot_counts[r], all[r] + 8, 4);
        std::memcpy(&tf, all[r] + 12, 4);
        any_tail_nz |= tf;
    }
    const uint64_t global_hot_n = uint64_t(hot_counts[0]) + hot_counts[1] + hot_counts[2];

    auto sample_from_sorted = [&](const std::vector<detail::CandRec> &supp) {
        double sum = 0.0;
        for (const auto &c : supp) sum += c.w;
        if (!(sum > 0.0)) {
            if (tie_token) *tie_token = supp[0].id;
            *token_out = supp[0].id;
            return;
        }
        const double u = rng.uniform01() * sum;
        double acc = 0.0;
        for (const auto &c : supp) {
            acc += c.w;
            if (u < acc) {
                if (tie_token) *tie_token = c.id;
                *token_out = c.id;
                return;
            }
        }
        if (tie_token) *tie_token = supp.back().id;
        *token_out = supp.back().id;
    };

    // Case A: top_k > 0 (keep < vocab), pure top_k or joint top_k + top_p.
    // Neither branch in math.cpp uses sum_all when keep < vocab!
    if (keep < vocab && uint32_t(keep) <= detail::kMaxExchangeCands) {
        std::vector<detail::CandRec> send_cands;
        uint32_t send_counts[3]{};
        if (global_hot_n >= uint64_t(keep)) {
            // Exact global top-k is guaranteed inside the union of local hot sets.
            if (int(local_hot.size()) > keep) {
                std::nth_element(local_hot.begin(), local_hot.begin() + keep, local_hot.end(),
                                 detail::cand_cmp);
                local_hot.resize(size_t(keep));
            }
            send_cands = std::move(local_hot);
            for (uint32_t r = 0; r < 3u; ++r)
                send_counts[r] = std::min<uint32_t>(hot_counts[r], uint32_t(keep));
        } else {
            // Hot set smaller than keep: each rank takes its exact local top-min(keep, len).
            std::vector<detail::CandRec> local_all;
            local_all.reserve(len);
            for (uint32_t j = 0; j < len; ++j) {
                const double kv = double(local_logits[j]) * inv_t;
                local_all.push_back({kv, std::exp(kv - gmax), local_logits[j], off + j});
            }
            const uint32_t take = std::min<uint32_t>(uint32_t(keep), len);
            if (take < len) {
                std::nth_element(local_all.begin(), local_all.begin() + take, local_all.end(),
                                 detail::cand_cmp);
                local_all.resize(take);
            }
            send_cands = std::move(local_all);
            for (uint32_t r = 0; r < 3u; ++r)
                send_counts[r] = std::min<uint32_t>(uint32_t(keep), layout.sizes[r]);
        }
        std::vector<detail::CandRec> merged;
        st = detail::exchange_candidates(tr, layout, send_cands, send_counts, inv_t, gmax, merged);
        if (st != HM_ENGINE_OK) return st;
        std::sort(merged.begin(), merged.end(), detail::cand_cmp);
        if (int(merged.size()) > keep) merged.resize(size_t(keep));
        if (use_top_p) {
            double total_for_p = 0.0;
            for (const auto &c : merged) total_for_p += c.w;
            const double need = double(top_p) * total_for_p;
            double cum = 0.0;
            int kp = int(merged.size());
            for (int i = 0; i < int(merged.size()); ++i) {
                cum += merged[size_t(i)].w;
                if (cum >= need) {
                    kp = i + 1;
                    break;
                }
            }
            if (kp < 1) kp = 1;
            merged.resize(size_t(kp));
        }
        sample_from_sorted(merged);
        return HM_ENGINE_OK;
    }

    // Case B: top_k == 0 (keep == vocab) AND use_top_p.
    // Hot set can prove exact top_p cutoff without gathering full logits.
    if (keep == vocab && use_top_p && global_hot_n >= 1u &&
        global_hot_n <= detail::kMaxExchangeCands) {
        std::vector<detail::CandRec> merged;
        st = detail::exchange_candidates(tr, layout, local_hot, hot_counts, inv_t, gmax, merged);
        if (st != HM_ENGINE_OK) return st;
        std::sort(merged.begin(), merged.end(), detail::cand_cmp);

        auto find_kp = [&](double need) -> int {
            double cum = 0.0;
            for (int i = 0; i < int(merged.size()); ++i) {
                cum += merged[size_t(i)].w;
                if (cum >= need) return i + 1;
            }
            return -1;
        };

        int kp = -1;
        if (!any_tail_nz) {
            // Zero tail: ID-order sum of hot items equals exact ID-order sum_all.
            std::vector<detail::CandRec> by_id = merged;
            std::sort(by_id.begin(), by_id.end(),
                      [](const detail::CandRec &a, const detail::CandRec &b) {
                          return a.id < b.id;
                      });
            double sum_all = 0.0;
            for (const auto &c : by_id) sum_all += c.w;
            kp = find_kp(double(top_p) * sum_all);
        } else {
            // Certified Higham nonnegative-sum interval: prove cutoff invariance in 0 extra hops.
            const double s_approx = (shard_sums[0] + shard_sums[1]) + shard_sums[2];
            const double margin = 4.0 * double(vocab) * 0x1.0p-53;
            bool certified = false;
            if (std::isfinite(s_approx) && s_approx > 0.0 && margin < 0.25) {
                const double sum_lo = std::nextafter(s_approx * (1.0 - margin), 0.0);
                const double sum_hi = std::nextafter(s_approx * (1.0 + margin),
                                                     std::numeric_limits<double>::infinity());
                const double need_lo = std::nextafter(double(top_p) * sum_lo, 0.0);
                const double need_hi = std::nextafter(double(top_p) * sum_hi,
                                                      std::numeric_limits<double>::infinity());
                const int kp_lo = find_kp(need_lo);
                const int kp_hi = find_kp(need_hi);
                if (kp_lo >= 1 && kp_lo == kp_hi) {
                    kp = kp_lo;
                    certified = true;
                }
            }
            if (!certified) {
                // Razor boundary: run 2-hop exact 8-byte ID-order sum_all chain (24 B wire).
                double t0 = 0.0, t1 = 0.0, exact_sum_all = 0.0;
                uint32_t gnz = 0u;
                auto add_shard = [&](double init) {
                    double acc = init;
                    for (uint32_t j = 0; j < len; ++j)
                        acc += std::exp(double(local_logits[j]) * inv_t - gmax);
                    return acc;
                };
                st = detail::exact_id_order_chain(tr, add_shard, UINT32_MAX, t0, t1, exact_sum_all,
                                                  gnz);
                if (st != HM_ENGINE_OK) return st;
                kp = find_kp(double(top_p) * exact_sum_all);
            }
        }
        if (kp >= 1) {
            merged.resize(size_t(kp));
            sample_from_sorted(merged);
            return HM_ENGINE_OK;
        }
    }

    // Fail-safe full-vocabulary fallback (e.g. dense flat top_p crossing outside hot set,
    // or top_k > kMaxExchangeCands, or unfiltered sample_logits). Guarantees 0-bit parity.
    std::vector<float> full;
    st = detail::gather_full_via_transport(tr, layout, local_logits, full);
    if (st != HM_ENGINE_OK) return st;
    *token_out = sample_logits(full.data(), vocab, temperature, top_k, top_p, rng, tie_token);
    return HM_ENGINE_OK;
}

// Bit-exact sharded equivalent of hmrt::build_distribution().
// Produces compact ShardedDist::Sparse (filtered / zero-tail) or ShardedDist::LocalLogits
// (unfiltered full-vocab, 6x smaller than pending_q_probs, 0-bit identical) or
// ShardedDist::LocalProbs (dense fallback, 3x smaller than pending_q_probs).
inline hm_engine_status_t sharded_build_distribution(ShardTransport &tr, const float *local_logits,
                                                     int vocab, float temperature, uint32_t top_k,
                                                     float top_p, ShardedDist &dist_out) {
    dist_out = {};
    if (!local_logits || tr.rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    if (vocab <= 0) return HM_ENGINE_OK;
    ShardLayout layout{};
    if (!ShardLayout::build(vocab, layout)) return HM_ENGINE_E_PROTOCOL;
    const uint32_t off = layout.offsets[tr.rank];
    const uint32_t len = layout.sizes[tr.rank];
    dist_out.vocab = uint32_t(vocab);
    dist_out.shard_off = off;
    dist_out.shard_len = len;

    auto fallback_full = [&]() -> hm_engine_status_t {
        std::vector<float> full;
        auto st = detail::gather_full_via_transport(tr, layout, local_logits, full);
        if (st != HM_ENGINE_OK) return st;
        std::vector<double> full_probs;
        build_distribution(full.data(), vocab, temperature, top_k, top_p, full_probs);
        size_t nz = 0;
        for (double v : full_probs)
            if (v > 0.0) ++nz;
        if (nz <= detail::kMaxExchangeCands) {
            dist_out.kind = ShardedDist::Kind::Sparse;
            dist_out.sparse.reserve(nz);
            for (int i = 0; i < vocab; ++i)
                if (full_probs[size_t(i)] > 0.0)
                    dist_out.sparse.push_back({uint32_t(i), full_probs[size_t(i)]});
        } else {
            dist_out.kind = ShardedDist::Kind::LocalProbs;
            dist_out.local_probs.assign(full_probs.begin() + off, full_probs.begin() + off + len);
        }
        return HM_ENGINE_OK;
    };

    if (!(temperature > 0.f)) {
        uint32_t tok = 0u;
        Rng dummy(1u);
        auto st = sharded_sample_logits(tr, local_logits, vocab, temperature, 0u, 1.f, dummy, &tok);
        if (st != HM_ENGINE_OK) return st;
        dist_out.kind = ShardedDist::Kind::Sparse;
        dist_out.sparse = {{tok, 1.0}};
        return HM_ENGINE_OK;
    }

    const double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double local_max = -std::numeric_limits<double>::infinity();
    bool have_non_nan = false, has_nan = false, has_pos_inf = false;
    for (uint32_t j = 0; j < len; ++j) {
        const double kv = double(local_logits[j]) * inv_t;
        if (std::isnan(kv)) {
            has_nan = true;
            continue;
        }
        if (std::isinf(kv) && kv > 0.0) has_pos_inf = true;
        if (!have_non_nan || kv > local_max) {
            local_max = kv;
            have_non_nan = true;
        }
    }

    uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t r1_flags = (has_nan ? 1u : 0u) | (has_pos_inf ? 2u : 0u) |
                        (have_non_nan ? 0u : 4u);
    std::memcpy(msg, &local_max, 8);
    std::memcpy(msg + 8, &r1_flags, 4);
    auto st = detail::xchg_inline(tr, msg, 12u, all);
    if (st != HM_ENGINE_OK) return st;

    uint32_t any_r1_flags = 0u;
    double gmax = -std::numeric_limits<double>::infinity();
    for (uint32_t r = 0; r < 3u; ++r) {
        double m = 0.0;
        uint32_t f = 0u;
        std::memcpy(&m, all[r], 8);
        std::memcpy(&f, all[r] + 8, 4);
        any_r1_flags |= f;
        if (r == 0u || m > gmax) gmax = m;
    }
    if (any_r1_flags || !std::isfinite(gmax)) return fallback_full();

    int keep = vocab;
    if (top_k > 0u && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    const bool use_top_p = (top_p > 0.f && top_p < 1.f);

    // Unfiltered full-vocab build_distribution (math.cpp:355-374):
    // Exact ID-order sum_all via 2-hop 8-byte chain -> LocalLogits (6x RAM reduction, 0-bit exact).
    if (!use_top_p && keep == vocab) {
        double t0 = 0.0, t1 = 0.0, sum_all = 0.0;
        uint32_t gnz = 0u;
        auto add_shard = [&](double init) {
            double acc = init;
            for (uint32_t j = 0; j < len; ++j)
                acc += std::exp(double(local_logits[j]) * inv_t - gmax);
            return acc;
        };
        st = detail::exact_id_order_chain(tr, add_shard, UINT32_MAX, t0, t1, sum_all, gnz);
        if (st != HM_ENGINE_OK) return st;
        if (!(sum_all > 0.0)) return fallback_full();
        dist_out.kind = ShardedDist::Kind::LocalLogits;
        dist_out.gmax = gmax;
        dist_out.inv_t = inv_t;
        dist_out.inv_sum = 1.0 / sum_all;
        dist_out.local_logits.assign(local_logits, local_logits + len);
        return HM_ENGINE_OK;
    }

    const double hot_cut = gmax - 18.0;
    std::vector<detail::CandRec> local_hot;
    local_hot.reserve(256);
    double local_sum = 0.0;
    bool local_tail_nz = false;
    for (uint32_t j = 0; j < len; ++j) {
        const double kv = double(local_logits[j]) * inv_t;
        const double w = std::exp(kv - gmax);
        local_sum += w;
        if (kv >= hot_cut)
            local_hot.push_back({kv, w, local_logits[j], off + j});
        else if (w != 0.0)
            local_tail_nz = true;
    }

    const uint32_t local_hot_n = uint32_t(local_hot.size());
    const uint32_t local_tail_flag = local_tail_nz ? 1u : 0u;
    std::memcpy(msg, &local_sum, 8);
    std::memcpy(msg + 8, &local_hot_n, 4);
    std::memcpy(msg + 12, &local_tail_flag, 4);
    st = detail::xchg_inline(tr, msg, 16u, all);
    if (st != HM_ENGINE_OK) return st;

    double shard_sums[3]{};
    uint32_t hot_counts[3]{};
    uint32_t any_tail_nz = 0u;
    for (uint32_t r = 0; r < 3u; ++r) {
        uint32_t tf = 0u;
        std::memcpy(&shard_sums[r], all[r], 8);
        std::memcpy(&hot_counts[r], all[r] + 8, 4);
        std::memcpy(&tf, all[r] + 12, 4);
        any_tail_nz |= tf;
    }
    const uint64_t global_hot_n = uint64_t(hot_counts[0]) + hot_counts[1] + hot_counts[2];

    auto emit_sparse = [&](const std::vector<detail::CandRec> &supp, bool reciprocal_mul) {
        double sum = 0.0;
        for (const auto &c : supp) sum += c.w;
        dist_out.kind = ShardedDist::Kind::Sparse;
        dist_out.sparse.clear();
        if (!(sum > 0.0)) {
            dist_out.sparse.push_back({supp[0].id, 1.0});
            return;
        }
        dist_out.sparse.reserve(supp.size());
        if (reciprocal_mul) {
            const double inv_sum = 1.0 / sum;
            for (const auto &c : supp) {
                const double p = c.w * inv_sum;
                if (p > 0.0) dist_out.sparse.push_back({c.id, p});
            }
        } else {
            for (const auto &c : supp) {
                const double p = c.w / sum;
                if (p > 0.0) dist_out.sparse.push_back({c.id, p});
            }
        }
        std::sort(dist_out.sparse.begin(), dist_out.sparse.end(),
                  [](const ShardedDist::Entry &a, const ShardedDist::Entry &b) {
                      return a.id < b.id;
                  });
    };

    // Filtered top_k > 0 (pure top_k or joint top_k + top_p).
    if (keep < vocab && uint32_t(keep) <= detail::kMaxExchangeCands) {
        const bool exact_hot = global_hot_n >= uint64_t(keep);
        std::vector<detail::CandRec> send_cands;
        uint32_t send_counts[3]{};
        if (exact_hot) {
            if (int(local_hot.size()) > keep) {
                std::nth_element(local_hot.begin(), local_hot.begin() + keep, local_hot.end(),
                                 detail::cand_cmp);
                local_hot.resize(size_t(keep));
            }
            send_cands = std::move(local_hot);
            for (uint32_t r = 0; r < 3u; ++r)
                send_counts[r] = std::min<uint32_t>(hot_counts[r], uint32_t(keep));
        } else {
            std::vector<detail::CandRec> local_all;
            local_all.reserve(len);
            for (uint32_t j = 0; j < len; ++j) {
                const double kv = double(local_logits[j]) * inv_t;
                local_all.push_back({kv, std::exp(kv - gmax), local_logits[j], off + j});
            }
            const uint32_t take = std::min<uint32_t>(uint32_t(keep), len);
            if (take < len) {
                std::nth_element(local_all.begin(), local_all.begin() + take, local_all.end(),
                                 detail::cand_cmp);
                local_all.resize(take);
            }
            send_cands = std::move(local_all);
            for (uint32_t r = 0; r < 3u; ++r)
                send_counts[r] = std::min<uint32_t>(uint32_t(keep), layout.sizes[r]);
        }
        std::vector<detail::CandRec> merged;
        st = detail::exchange_candidates(tr, layout, send_cands, send_counts, inv_t, gmax, merged);
        if (st != HM_ENGINE_OK) return st;
        std::sort(merged.begin(), merged.end(), detail::cand_cmp);
        if (int(merged.size()) > keep) merged.resize(size_t(keep));
        if (use_top_p) {
            double total_for_p = 0.0;
            for (const auto &c : merged) total_for_p += c.w;
            const double need = double(top_p) * total_for_p;
            double cum = 0.0;
            int kp = int(merged.size());
            for (int i = 0; i < int(merged.size()); ++i) {
                cum += merged[size_t(i)].w;
                if (cum >= need) {
                    kp = i + 1;
                    break;
                }
            }
            if (kp < 1) kp = 1;
            merged.resize(size_t(kp));
        }
        // Preserve math.cpp:424 (exact_hot -> reciprocal multiply) vs :464 (fallback -> divide).
        emit_sparse(merged, exact_hot);
        return HM_ENGINE_OK;
    }

    // Pure top_p (keep == vocab && use_top_p).
    if (keep == vocab && use_top_p && global_hot_n >= 1u &&
        global_hot_n <= detail::kMaxExchangeCands) {
        std::vector<detail::CandRec> merged;
        st = detail::exchange_candidates(tr, layout, local_hot, hot_counts, inv_t, gmax, merged);
        if (st != HM_ENGINE_OK) return st;
        std::sort(merged.begin(), merged.end(), detail::cand_cmp);
        auto find_kp = [&](double need) -> int {
            double cum = 0.0;
            for (int i = 0; i < int(merged.size()); ++i) {
                cum += merged[size_t(i)].w;
                if (cum >= need) return i + 1;
            }
            return -1;
        };
        int kp = -1;
        if (!any_tail_nz) {
            std::vector<detail::CandRec> by_id = merged;
            std::sort(by_id.begin(), by_id.end(),
                      [](const detail::CandRec &a, const detail::CandRec &b) {
                          return a.id < b.id;
                      });
            double sum_all = 0.0;
            for (const auto &c : by_id) sum_all += c.w;
            kp = find_kp(double(top_p) * sum_all);
        } else {
            const double s_approx = (shard_sums[0] + shard_sums[1]) + shard_sums[2];
            const double margin = 4.0 * double(vocab) * 0x1.0p-53;
            bool certified = false;
            if (std::isfinite(s_approx) && s_approx > 0.0 && margin < 0.25) {
                const double sum_lo = std::nextafter(s_approx * (1.0 - margin), 0.0);
                const double sum_hi = std::nextafter(s_approx * (1.0 + margin),
                                                     std::numeric_limits<double>::infinity());
                const double need_lo = std::nextafter(double(top_p) * sum_lo, 0.0);
                const double need_hi = std::nextafter(double(top_p) * sum_hi,
                                                      std::numeric_limits<double>::infinity());
                const int kp_lo = find_kp(need_lo);
                const int kp_hi = find_kp(need_hi);
                if (kp_lo >= 1 && kp_lo == kp_hi) {
                    kp = kp_lo;
                    certified = true;
                }
            }
            if (!certified) {
                double t0 = 0.0, t1 = 0.0, exact_sum_all = 0.0;
                uint32_t gnz = 0u;
                auto add_shard = [&](double init) {
                    double acc = init;
                    for (uint32_t j = 0; j < len; ++j)
                        acc += std::exp(double(local_logits[j]) * inv_t - gmax);
                    return acc;
                };
                st = detail::exact_id_order_chain(tr, add_shard, UINT32_MAX, t0, t1, exact_sum_all,
                                                  gnz);
                if (st != HM_ENGINE_OK) return st;
                kp = find_kp(double(top_p) * exact_sum_all);
            }
        }
        if (kp >= 1) {
            merged.resize(size_t(kp));
            emit_sparse(merged, /*reciprocal_mul=*/true);
            return HM_ENGINE_OK;
        }
    }

    return fallback_full();
}

// Bit-exact sharded equivalent of hmrt::sample_distribution(probs, rng).
// Preserves exact ascending token-ID addition order for `total` and `acc`, exact
// `u = rng.uniform01() * total` draw, and exact `last` fallback.
inline hm_engine_status_t sharded_sample_distribution(ShardTransport &tr, const ShardedDist &dist,
                                                      Rng &rng, uint32_t *token_out) {
    if (!token_out || tr.rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    if (dist.kind == ShardedDist::Kind::Empty) {
        *token_out = 0u;
        return HM_ENGINE_OK;
    }
    if (dist.kind == ShardedDist::Kind::Sparse) {
        double total = 0.0;
        for (const auto &e : dist.sparse) total += e.prob;
        if (!(total > 0.0)) {
            *token_out = 0u;
            return HM_ENGINE_OK;
        }
        const double u = rng.uniform01() * total;
        double acc = 0.0;
        uint32_t last = 0u;
        for (const auto &e : dist.sparse) {
            if (e.prob > 0.0) last = e.id;
            acc += e.prob;
            if (u < acc) {
                *token_out = e.id;
                return HM_ENGINE_OK;
            }
        }
        *token_out = last;
        return HM_ENGINE_OK;
    }

    // LocalLogits or LocalProbs: exact 2-hop ID-order prefix sum chain -> owning rank scans.
    uint32_t local_last_nz = UINT32_MAX;
    for (uint32_t j = 0; j < dist.shard_len; ++j) {
        const double pv = dist.prob_at_local(dist.shard_off + j);
        if (pv > 0.0) local_last_nz = dist.shard_off + j;
    }
    double t0 = 0.0, t1 = 0.0, total = 0.0;
    uint32_t global_last_nz = 0u;
    auto add_shard = [&](double init) {
        double acc = init;
        for (uint32_t j = 0; j < dist.shard_len; ++j)
            acc += dist.prob_at_local(dist.shard_off + j);
        return acc;
    };
    auto st = detail::exact_id_order_chain(tr, add_shard, local_last_nz, t0, t1, total,
                                           global_last_nz);
    if (st != HM_ENGINE_OK) return st;
    if (!(total > 0.0)) {
        *token_out = 0u;
        return HM_ENGINE_OK;
    }
    const double u = rng.uniform01() * total;
    uint32_t owner = 3u;
    double start_acc = 0.0;
    if (u < t0) {
        owner = 0u;
        start_acc = 0.0;
    } else if (u < t1) {
        owner = 1u;
        start_acc = t0;
    } else if (u < total) {
        owner = 2u;
        start_acc = t1;
    } else {
        *token_out = global_last_nz;
        return HM_ENGINE_OK;
    }
    uint32_t picked = global_last_nz;
    if (tr.rank == owner) {
        double acc = start_acc;
        for (uint32_t j = 0; j < dist.shard_len; ++j) {
            acc += dist.prob_at_local(dist.shard_off + j);
            if (u < acc) {
                picked = dist.shard_off + j;
                break;
            }
        }
    }
    uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};
    std::memcpy(msg, &picked, 4);
    st = detail::xchg_inline(tr, msg, 4u, all);
    if (st != HM_ENGINE_OK) return st;
    uint32_t tok = 0u;
    std::memcpy(&tok, all[owner], 4);
    if (tok >= dist.vocab) return HM_ENGINE_E_PROTOCOL;
    *token_out = tok;
    return HM_ENGINE_OK;
}

struct ShardedSpecOutcome {
    enum class Kind : uint8_t { Error = 0, Accept = 1, Residual = 2, Bonus = 3 };
    Kind kind = Kind::Error;
    uint32_t token = UINT32_MAX;
};

// Bit-exact sharded speculative accept / reject / residual / bonus verification for one row.
// Preserves:
//   * Fail-closed checks (d >= vocab, missing q, !(qd > 0 && qd <= 1)) BEFORE drawing RNG.
//   * Frozen production default acceptance rule: LegacyDouble (`u * q < p`).
//   * 1st RNG draw for acceptance (`u = vrng.uniform01()`).
//   * Exact ascending ID-order residual accumulation `z = sum max(p[t] - q[t], 0)`.
//   * Fail-closed check `!(z > 0.0) || !isfinite(z)` AFTER 1st draw, BEFORE 2nd draw.
//   * 2nd RNG draw for residual sampling in exact ascending ID order.
inline hm_engine_status_t sharded_spec_verify_row(
    ShardTransport &tr, const ShardedDist &p_dist, const ShardedDist *q_dist, bool is_draft_row,
    uint32_t draft_token, Rng &vrng, ShardedSpecOutcome &out,
    SpecAcceptRule accept_rule = SpecAcceptRule::LegacyDouble) {
    out = {};
    if (tr.rank >= HM_RDMA_WORLD_SIZE || p_dist.kind == ShardedDist::Kind::Empty)
        return HM_ENGINE_E_PROTOCOL;

    if (!is_draft_row) {
        uint32_t bonus = 0u;
        auto st = sharded_sample_distribution(tr, p_dist, vrng, &bonus);
        if (st != HM_ENGINE_OK) return st;
        out.kind = ShardedSpecOutcome::Kind::Bonus;
        out.token = bonus;
        return HM_ENGINE_OK;
    }

    if (!q_dist || q_dist->kind == ShardedDist::Kind::Empty || draft_token >= p_dist.vocab ||
        q_dist->vocab != p_dist.vocab)
        return HM_ENGINE_E_PROTOCOL;

    ShardLayout layout{};
    if (!ShardLayout::build(int(p_dist.vocab), layout)) return HM_ENGINE_E_PROTOCOL;
    const uint32_t owner = layout.owner_of(draft_token);
    if (owner >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;

    double pd = 0.0, qd = 0.0;
    if (p_dist.kind == ShardedDist::Kind::Sparse && q_dist->kind == ShardedDist::Kind::Sparse) {
        pd = p_dist.prob_at_local(draft_token);
        qd = q_dist->prob_at_local(draft_token);
    } else {
        uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
        uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};
        if (tr.rank == owner) {
            pd = p_dist.prob_at_local(draft_token);
            qd = q_dist->prob_at_local(draft_token);
        }
        std::memcpy(msg, &pd, 8);
        std::memcpy(msg + 8, &qd, 8);
        auto st = detail::xchg_inline(tr, msg, 16u, all);
        if (st != HM_ENGINE_OK) return st;
        std::memcpy(&pd, all[owner], 8);
        std::memcpy(&qd, all[owner] + 8, 8);
    }

    if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;
    const double u = vrng.uniform01();
    if (spec_accept_predicate(u, qd, pd, accept_rule)) {
        out.kind = ShardedSpecOutcome::Kind::Accept;
        out.token = draft_token;
        return HM_ENGINE_OK;
    }

    // Fast 0-wire sparse residual merge when both p and q are sparse.
    if (p_dist.kind == ShardedDist::Kind::Sparse && q_dist->kind == ShardedDist::Kind::Sparse) {
        std::vector<ShardedDist::Entry> res;
        res.reserve(p_dist.sparse.size());
        double z = 0.0;
        size_t qi = 0;
        for (const auto &pe : p_dist.sparse) {
            while (qi < q_dist->sparse.size() && q_dist->sparse[qi].id < pe.id) ++qi;
            const double qv = (qi < q_dist->sparse.size() && q_dist->sparse[qi].id == pe.id)
                                  ? q_dist->sparse[qi].prob
                                  : 0.0;
            const double rv = pe.prob > qv ? pe.prob - qv : 0.0;
            if (rv > 0.0) {
                res.push_back({pe.id, rv});
                z += rv;
            }
        }
        if (!(z > 0.0) || !std::isfinite(z)) return HM_ENGINE_E_PROTOCOL;
        const double u2 = vrng.uniform01() * z;
        double acc = 0.0;
        uint32_t last = res.back().id;
        for (const auto &re : res) {
            acc += re.prob;
            if (u2 < acc) {
                out.kind = ShardedSpecOutcome::Kind::Residual;
                out.token = re.id;
                return HM_ENGINE_OK;
            }
        }
        out.kind = ShardedSpecOutcome::Kind::Residual;
        out.token = last;
        return HM_ENGINE_OK;
    }

    // General sharded residual (handles LocalLogits / LocalProbs / mixed Sparse+Local):
    // Materialize only this rank's local shard (43,104 entries), run 2-hop exact
    // ID-order z chain, check z > 0 & finite BEFORE 2nd draw, then sample owning shard.
    const uint32_t off = layout.offsets[tr.rank];
    const uint32_t len = layout.sizes[tr.rank];
    std::vector<double> pl, ql, rl(len, 0.0);
    p_dist.materialize_local(off, len, pl);
    q_dist->materialize_local(off, len, ql);
    uint32_t local_last_nz = UINT32_MAX;
    for (uint32_t j = 0; j < len; ++j) {
        const double rv = pl[j] > ql[j] ? pl[j] - ql[j] : 0.0;
        rl[j] = rv;
        if (rv > 0.0) local_last_nz = off + j;
    }
    double z0 = 0.0, z1 = 0.0, z = 0.0;
    uint32_t global_last_nz = 0u;
    auto add_shard = [&](double init) {
        double acc = init;
        for (uint32_t j = 0; j < len; ++j) acc += rl[j];
        return acc;
    };
    auto st = detail::exact_id_order_chain(tr, add_shard, local_last_nz, z0, z1, z, global_last_nz);
    if (st != HM_ENGINE_OK) return st;
    if (!(z > 0.0) || !std::isfinite(z)) return HM_ENGINE_E_PROTOCOL;

    const double u2 = vrng.uniform01() * z;
    uint32_t res_owner = 3u;
    double start_acc = 0.0;
    if (u2 < z0) {
        res_owner = 0u;
        start_acc = 0.0;
    } else if (u2 < z1) {
        res_owner = 1u;
        start_acc = z0;
    } else if (u2 < z) {
        res_owner = 2u;
        start_acc = z1;
    } else {
        out.kind = ShardedSpecOutcome::Kind::Residual;
        out.token = global_last_nz;
        return HM_ENGINE_OK;
    }
    uint32_t picked = global_last_nz;
    if (tr.rank == res_owner) {
        double acc = start_acc;
        for (uint32_t j = 0; j < len; ++j) {
            acc += rl[j];
            if (u2 < acc) {
                picked = off + j;
                break;
            }
        }
    }
    uint8_t msg[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]{};
    std::memcpy(msg, &picked, 4);
    st = detail::xchg_inline(tr, msg, 4u, all);
    if (st != HM_ENGINE_OK) return st;
    uint32_t tok = 0u;
    std::memcpy(&tok, all[res_owner], 4);
    if (tok >= p_dist.vocab) return HM_ENGINE_E_PROTOCOL;
    out.kind = ShardedSpecOutcome::Kind::Residual;
    out.token = tok;
    return HM_ENGINE_OK;
}

} // namespace hmrt
