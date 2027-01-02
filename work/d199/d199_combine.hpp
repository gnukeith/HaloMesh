#pragma once
// D199: cross-branch routed(MXFP4-D187)->BF16 + shared(BF16-d175) combine at the
// rank ownership boundary.  Pinned to Q/e224 d175_layout.hpp ordering:
//   split tree S=1,2,4,8 -> ascending rank FP32 sum -> one BF16 cast -> one
//   f32 add (primary+extra) -> f32 FMA wide-residual write -> one BF16 store.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "d175_layout.hpp"

namespace d199 {

using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

enum Err : u32 {
    kOk = 0u,
    kShape = 1u << 0,
    kRank = 1u << 1,
    kExpertOwn = 1u << 2,
    kRowOwn = 1u << 3,
    kShard = 1u << 4,
    kMisplacedShared = 1u << 5,
    kToken = 1u << 6,
    kOrder = 1u << 7,
    kNonfinite = 1u << 8,
    kCoexist = 1u << 9,
};

inline u32 full_mask(u32 ranks) {
    return ranks >= 32u ? 0xFFFFFFFFu : ((1u << ranks) - 1u);
}

// Same contiguous unit rule as hm_ml5_loader.cpp shard_ranks:
// base = units/ranks, rem = units%ranks, rank r gets base+(r<rem).
struct Partition {
    u32 total = 0, ranks = 0;
    std::vector<u32> begin, count;
};

inline Partition even_partition(u32 total, u32 ranks) {
    Partition p;
    p.total = total;
    p.ranks = ranks;
    p.begin.resize(ranks, 0u);
    p.count.resize(ranks, 0u);
    if (ranks == 0u) return p;
    const u32 base = total / ranks, rem = total % ranks;
    u32 cur = 0u;
    for (u32 r = 0u; r < ranks; ++r) {
        const u32 n = base + (r < rem ? 1u : 0u);
        p.begin[r] = cur;
        p.count[r] = n;
        cur += n;
    }
    return p;
}

inline u32 owner_of(const Partition& p, u32 unit) {
    for (u32 r = 0u; r < p.ranks; ++r)
        if (unit >= p.begin[r] && unit < p.begin[r] + p.count[r]) return r;
    return 0xFFFFFFFFu;
}

struct Ownership {
    u32 ranks = 3, experts = 512, hidden = 5632, shared_kg = 7168;
    Partition expert_own;  // whole MXFP4 routed experts per rank (171/171/170)
    Partition row_own;     // routed up_proj BF16 hidden rows per rank (1878/1877/1877)
    std::vector<u32> shared_k0, shared_klen;  // d175 BF16 shared W2 K shards
    std::vector<u32> shared_g0, shared_glen;  // 32-block groups per shard (76/76/72)

    static Ownership from_shards(u32 experts_, u32 hidden_,
                                 const std::vector<u32>& lens, u32 kg) {
        if (lens.empty() || lens.size() > 32u) throw std::invalid_argument("d199 lens");
        Ownership o;
        o.ranks = u32(lens.size());
        o.experts = experts_;
        o.hidden = hidden_;
        o.shared_kg = kg;
        o.expert_own = even_partition(experts_, o.ranks);
        o.row_own = even_partition(hidden_, o.ranks);
        u32 off = 0u;
        for (u32 len : lens) {
            if (len == 0u || (len % d175::kBlockNeurons) != 0u)
                throw std::invalid_argument("d199 shard not 32-aligned");
            o.shared_k0.push_back(off);
            o.shared_klen.push_back(len);
            o.shared_g0.push_back(off / d175::kBlockNeurons);
            o.shared_glen.push_back(len / d175::kBlockNeurons);
            off += len;
        }
        if (off != kg) throw std::invalid_argument("d199 shard sum != kg");
        return o;
    }

    static Ownership production() {
        return from_shards(512u, d175::kD,
                           {d175::kSharedShardK[0], d175::kSharedShardK[1],
                            d175::kSharedShardK[2]},
                           d175::kSharedK);
    }

    u32 expert_owner(u32 eid) const { return owner_of(expert_own, eid); }
    u32 shared_blocks(u32 rank) const { return shared_klen[rank] / d175::kBlockNeurons; }
    u64 shared_groups_total() const {
        u64 s = 0u;
        for (u32 g : shared_glen) s += g;
        return s;
    }
};

enum BranchKind : uint8_t { kSharedBranch = 0, kRoutedBranch = 1 };

// Shared: full hidden rows N replicated after ascending-rank BF16 reduce.
// Routed: rank r's row slice of up_proj BF16 output.
struct BranchView {
    BranchKind kind = kSharedBranch;
    const u16* data = nullptr;
    u32 tokens = 0, rows = 0, row_offset = 0, token_stride = 0;
    u32 rank = 0;
    bool reduced = true;
    u32 rank_mask = 0;
};

inline u32 validate_shared_view(const Ownership& o, const BranchView& v,
                                u32 T, u32 N) {
    u32 e = kOk;
    if (v.kind != kSharedBranch) e |= kMisplacedShared;
    if (v.data == nullptr) e |= kShape | kMisplacedShared;
    if (v.tokens != T || v.token_stride != N) e |= kToken;
    if (v.rows != N || v.row_offset != 0u) e |= kRowOwn | kMisplacedShared;
    if (v.rank >= o.ranks) e |= kRank;
    if (!v.reduced || v.rank_mask != full_mask(o.ranks))
        e |= kShard | kMisplacedShared;
    if (N != o.hidden) e |= kShape;
    return e;
}

inline u32 validate_routed_view(const Ownership& o, u32 rank,
                                const BranchView& v, u32 T) {
    u32 e = kOk;
    if (rank >= o.ranks) return kRank;
    if (v.kind != kRoutedBranch) e |= kMisplacedShared;
    if (v.data == nullptr) e |= kShape;
    const u32 nrows = o.row_own.count[rank];
    if (v.tokens != T) e |= kToken;
    if (v.rank != rank) e |= kRank;
    if (v.rows != nrows) e |= kRowOwn;
    if (v.row_offset != o.row_own.begin[rank]) e |= kRowOwn | kMisplacedShared;
    if (v.token_stride != nrows) e |= kToken;
    return e;
}

inline u32 validate_pair_placement(const Ownership& o, u32 rank, u32 T, u32 N,
                                   const BranchView& shared,
                                   const BranchView& routed) {
    u32 e = validate_shared_view(o, shared, T, N);
    e |= validate_routed_view(o, rank, routed, T);
    if (shared.kind == routed.kind) e |= kMisplacedShared;
    // Shared must not alias any part of the routed slice (or vice versa).
    if (shared.data != nullptr && routed.data != nullptr) {
        const uintptr_t su = reinterpret_cast<uintptr_t>(shared.data);
        const uintptr_t ru = reinterpret_cast<uintptr_t>(routed.data);
        const uintptr_t se = su + uintptr_t(shared.tokens) * shared.token_stride * 2u;
        const uintptr_t re = ru + uintptr_t(routed.tokens) * routed.token_stride * 2u;
        if (su < re && ru < se) e |= kMisplacedShared;
    }
    return e;
}

// Pinned shared order: per-rank split tree (S=1/2/4/8) then ascending rank
// f32 sum then one BF16 RNE cast (d175 reduce_splits + reduce_ranks).
struct SharedCost {
    u64 split_partial_write_bytes = 0;  // S>1: S*T*N*4 per rank
    u64 split_partial_read_bytes = 0;   // S>1: S*T*N*4 per rank
    u64 rank_partial_read_bytes = 0;    // R*T*N*4
    u64 shared_out_write_bytes = 0;     // T*N*2
};

inline u32 shared_reduce(const Ownership& o, u32 T, u32 N, u32 S,
                         const std::vector<std::vector<float>>& rank_partials,
                         u16* shared_out, SharedCost* cost = nullptr) {
    if (shared_out == nullptr || rank_partials.size() != o.ranks) return kShape;
    if (T == 0u || N != o.hidden || !d175::is_pow2(S) || S > d175::kMaxSplits)
        return kShape;
    const u32 R = o.ranks;
    const size_t count = size_t(T) * N;
    std::vector<std::vector<float>> rank_p(R);
    std::vector<const float*> ptrs(R, nullptr);
    for (u32 r = 0u; r < R; ++r) {
        if (rank_partials[r].size() != size_t(S) * count) return kShape;
        if (S > 1u) {
            rank_p[r].assign(count, 0.0f);
            d175::reduce_splits(rank_partials[r].data(), T, N, S,
                                rank_p[r].data(), 0u);
            ptrs[r] = rank_p[r].data();
        } else {
            ptrs[r] = rank_partials[r].data();
        }
    }
    const u32 e = d175::reduce_ranks(ptrs, T, N, shared_out, 0u);
    if (e != d175::kErrNone) return kShape;
    if (cost != nullptr) {
        cost->split_partial_write_bytes = S > 1u ? u64(R) * S * count * 4u : 0u;
        cost->split_partial_read_bytes = S > 1u ? u64(R) * S * count * 4u : 0u;
        cost->rank_partial_read_bytes = u64(R) * count * 4u;
        cost->shared_out_write_bytes = count * 2u;
    }
    return kOk;
}

struct CombineCost {
    u64 updates = 0;                 // T*nrows f32 adds on this rank
    u64 branch_load_bytes = 0;       // two BF16 branch inputs (shared+routed) local rows
    u64 shared_load_bytes = 0;       // shared slice portion
    u64 routed_load_bytes = 0;       // routed slice portion
    u64 stream_read_bytes = 0;       // wide-residual x read local rows
    u64 stream_write_bytes = 0;      // wide-residual y write local rows
    u64 fma_ops = 0;                 // updates * streams
    u32 extra_launches = 0;          // 0: folded into wide write
};

// Folded cross-branch combine + wide-residual write for rank r's owned rows.
// reduce_update=true : primary=shared, extra=routed  (official-model 665)
// reduce_update=false: primary=routed, extra=shared  (official-model 667)
inline u32 combine_rank_fused(const Ownership& o, u32 rank, u32 T, u32 streams,
                              const u16* streams_glob, const BranchView& shared,
                              const BranchView& routed, bool reduce_update,
                              const float* write_logit,
                              const float* retention_logit, float max_forget,
                              u16* out_streams_local, CombineCost* cost = nullptr) {
    const u32 pe = validate_pair_placement(o, rank, T, o.hidden, shared, routed);
    if (pe != kOk) return pe;
    if (rank >= o.ranks || streams == 0u || out_streams_local == nullptr ||
        streams_glob == nullptr || write_logit == nullptr ||
        retention_logit == nullptr)
        return kShape;
    const u32 N = o.hidden;
    const u32 nrows = o.row_own.count[rank];
    const u32 r0 = o.row_own.begin[rank];
    const size_t loc = size_t(T) * nrows;
    std::vector<u16> shared_local(loc), routed_local(loc);
    std::vector<u16> primary(loc), extra(loc);
    std::vector<u16> streams_local(size_t(T) * streams * nrows);
    for (u32 t = 0u; t < T; ++t) {
        for (u32 i = 0u; i < nrows; ++i) {
            const size_t li = size_t(t) * nrows + i;
            shared_local[li] = shared.data[size_t(t) * shared.token_stride + r0 + i];
            routed_local[li] = routed.data[size_t(t) * routed.token_stride + i];
            if (reduce_update) {
                primary[li] = shared_local[li];
                extra[li] = routed_local[li];
            } else {
                primary[li] = routed_local[li];
                extra[li] = shared_local[li];
            }
            for (u32 s = 0u; s < streams; ++s)
                streams_local[(size_t(t) * streams + s) * nrows + i] =
                    streams_glob[(size_t(t) * streams + s) * N + r0 + i];
        }
    }
    d175::wide_write_fused(streams_local.data(), primary.data(), extra.data(),
                           write_logit, retention_logit, T, nrows, streams,
                           max_forget, out_streams_local);
    if (cost != nullptr) {
        cost->updates = u64(T) * nrows;
        cost->shared_load_bytes = u64(T) * nrows * 2u;
        cost->routed_load_bytes = u64(T) * nrows * 2u;
        cost->branch_load_bytes = cost->shared_load_bytes + cost->routed_load_bytes;
        cost->stream_read_bytes = u64(T) * streams * nrows * 2u;
        cost->stream_write_bytes = u64(T) * streams * nrows * 2u;
        cost->fma_ops = u64(T) * streams * nrows;
        cost->extra_launches = 0u;
    }
    return kOk;
}

inline BranchView make_shared_view(const Ownership& o, const u16* shared_out,
                                   u32 T) {
    return BranchView{kSharedBranch, shared_out, T, o.hidden, 0u,
                      o.hidden, 0u, true, full_mask(o.ranks)};
}
inline BranchView make_routed_view(const Ownership& o, u32 rank,
                                   const u16* routed_slice, u32 T) {
    return BranchView{kRoutedBranch, routed_slice, T, o.row_own.count[rank],
                      o.row_own.begin[rank], o.row_own.count[rank], rank, true,
                      0u};
}

// Exact pinned sum of the two BF16 branches in f32 (before wide FMA).
inline float combine_update_f32(const Ownership& o, u32 rank, u32 t, u32 n_global,
                                const u16* shared_out, const u16* routed_slice,
                                bool reduce_update) {
    const u32 r0 = o.row_own.begin[rank];
    const u32 i = n_global - r0;
    const u32 nrows = o.row_own.count[rank];
    const float sh = d175::expand_bf16(shared_out[size_t(t) * o.hidden + n_global]);
    const float ro = d175::expand_bf16(routed_slice[size_t(t) * nrows + i]);
    return reduce_update ? d175::f32_add(sh, ro) : d175::f32_add(ro, sh);
}

// Coexistence: shared BF16 rank shards are orthogonal to routed MXFP4 expert
// skips.  Every token/row/stream keeps all 224 shared group sums (76+76+72);
// skipped routed groups only remove routed MXFP4 weight terms.
struct Skip224 {
    u64 w[4] = {0, 0, 0, 0};  // bits 0..223 = skipped K-groups of that expert
    void set(u32 g) { if (g < 224u) w[g >> 6u] |= 1ull << (g & 63u); }
    u32 popcount() const {
        u32 c = 0u;
        for (int i = 0; i < 4; ++i) c += u32(__builtin_popcountll(w[i]));
        return c;
    }
};

struct CoexistPlan {
    u32 T = 0, topk = 10, groups = 224;
    std::vector<u32> ids;        // [T*topk], 0xFFFFFFFF = padding route
    std::vector<Skip224> skips;  // [T*topk]
};

struct CoexistCounts {
    u64 routed_selected = 0, routed_padding = 0;
    u64 routed_groups_total = 0, routed_groups_skipped = 0;
    u64 shared_partials_required = 0;    // R*T*N rank partial vectors
    u64 shared_group_row_terms = 0;      // T*N*224 (all survive any routed skip)
    u64 shared_stream_updates = 0;       // T*N*streams (all rows, all streams)
    u64 zero_routed_token_rows = 0;      // owned (t,row) with no local routed expert
    std::vector<u64> zero_routed_tokens; // per rank
};

inline CoexistCounts coexist_counts(const Ownership& o, const CoexistPlan& p,
                                    u32 streams = 3u) {
    CoexistCounts c;
    if (p.ids.size() != size_t(p.T) * p.topk ||
        p.skips.size() != size_t(p.T) * p.topk)
        return c;
    c.zero_routed_tokens.assign(o.ranks, 0u);
    const u32 N = o.hidden;
    for (u32 t = 0u; t < p.T; ++t) {
        std::vector<uint8_t> rank_has(o.ranks, 0u);
        for (u32 k = 0u; k < p.topk; ++k) {
            const size_t z = size_t(t) * p.topk + k;
            if (p.ids[z] == 0xFFFFFFFFu) {
                c.routed_padding++;
                continue;
            }
            c.routed_selected++;
            c.routed_groups_total += p.groups;
            c.routed_groups_skipped += p.skips[z].popcount();
            const u32 r = o.expert_owner(p.ids[z]);
            if (r < o.ranks) rank_has[r] = 1u;
        }
        for (u32 r = 0u; r < o.ranks; ++r) {
            if (!rank_has[r]) {
                c.zero_routed_tokens[r]++;
                c.zero_routed_token_rows += o.row_own.count[r];
            }
        }
    }
    c.shared_partials_required = u64(o.ranks) * p.T * N;
    c.shared_group_row_terms = u64(p.T) * N * o.shared_groups_total();
    c.shared_stream_updates = u64(p.T) * N * streams;
    return c;
}

// Exact recurring layer traffic/counts (combine folded into wide write).
struct LayerCost {
    u64 shared_split_partial_write_bytes = 0;
    u64 shared_split_partial_read_bytes = 0;
    u64 shared_mask_build_read_bytes = 0;   // sparse shared union build
    u64 shared_mask_build_write_bytes = 0;
    u64 shared_mask_compute_read_bytes = 0;
    u64 shared_rank_partial_read_bytes = 0;
    u64 shared_out_write_bytes = 0;
    u64 combine_branch_load_bytes = 0;      // 2 BF16 loads (shared slice + routed slice)
    u64 combine_f32_adds = 0;
    u64 stream_read_bytes = 0;
    u64 stream_write_bytes = 0;
    u64 combine_fmas = 0;
    u32 shared_split_launches = 0;
    u32 rank_reduce_launches = 1;
    u32 combine_extra_launches = 0;         // folded into wide write
    u64 separate_combine_extra_bytes = 0;   // +write/read upd if unfused
};

inline LayerCost layer_cost(const Ownership& o, u32 T, u32 S, bool shared_sparse,
                            u32 streams = 3u) {
    LayerCost c;
    const u32 N = o.hidden;
    const u64 count = u64(T) * N;
    if (S > 1u) {
        c.shared_split_partial_write_bytes = u64(o.ranks) * S * count * 4u;
        c.shared_split_partial_read_bytes = u64(o.ranks) * S * count * 4u;
        c.shared_split_launches = o.ranks;  // one split_reduce launch per rank
    }
    if (shared_sparse) {
        for (u32 r = 0u; r < o.ranks; ++r) {
            const u32 K = o.shared_klen[r];
            const u32 W = o.shared_blocks(r);
            c.shared_mask_build_read_bytes += u64(T) * K * 2u + 4u * W;
            c.shared_mask_build_write_bytes += 4u * W;
            c.shared_mask_compute_read_bytes += 4u * W;
        }
    }
    c.shared_rank_partial_read_bytes = u64(o.ranks) * count * 4u;
    c.shared_out_write_bytes = count * 2u;
    c.combine_branch_load_bytes = count * 2u * 2u;  // shared + routed BF16 sums to N
    c.combine_f32_adds = count;
    c.stream_read_bytes = count * streams * 2u;
    c.stream_write_bytes = count * streams * 2u;
    c.combine_fmas = count * streams;
    // Unfused combine: writes upd BF16 then wide read it again -> +2+2 bytes/row.
    c.separate_combine_extra_bytes = count * 4u;
    return c;
}

}  // namespace d199
