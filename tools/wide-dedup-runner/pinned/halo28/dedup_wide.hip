// HALO-28 standalone prototype: generalized wide-dedup MoE kernel for gfx1151
// wave32. Not integrated into any production runtime file.
//
// Design (HALO-19 wide-dedup-design.md, matched):
//   - schedule: order[M], counts[385] offsets, jobs[6M] live jobs, slabs[] with
//     ceil(c_e / kDedupChunkJobs) records of <= 64 jobs per expert.
//   - routed project: one CTA per (column block, slab); the slab's expert weight
//     group is decoded once into registers per z/lane and reused across all live
//     jobs of the slab streamed in 16-job LDS sub-slabs (dedup_long pattern).
//   - strict live-row mask only: jobs_total = 6*M, zero dummy/padded rows.
//   - shared expert: ceil(M/64) CTAs, 64 rows each, same lane/dot order.
//   - reduce: installed dedup_reduce order, ascending expert ID + shared last,
//     independent of slab/list order.
#include "dedup_wide.h"
#include "wide_dedup_helpers.hpp"

namespace halo28 {
using namespace hm;

constexpr unsigned kWideMaxRows = 576;
constexpr unsigned kWideMaxExperts = 384;
constexpr unsigned kWideMaxTopK = 6;
constexpr unsigned kDedupChunkJobs = 64;
constexpr unsigned kWideMaxJobs = kWideMaxRows * kWideMaxTopK; // 3456
constexpr unsigned kWideMaxSlabs =
    kWideMaxExperts + (kWideMaxJobs + kDedupChunkJobs - 1) / kDedupChunkJobs; // 438

struct WideSlab {
    uint32_t id;
    uint16_t begin;
    uint16_t count;
};
static_assert(sizeof(WideSlab) == 8);

struct alignas(16) WideSchedule {
    unsigned count;      // slab count; 0 on invalid input
    unsigned jobs_total; // 6 * M live jobs
    unsigned long_count; // reserved (ABI parity with DecodeSchedule)
    unsigned reserved;
    unsigned order[kWideMaxRows];
    unsigned counts[kWideMaxExperts + 1]; // exclusive offsets; counts[experts] = 6*M
    unsigned jobs[kWideMaxJobs];
    WideSlab slabs[kWideMaxSlabs];
};
static_assert(sizeof(WideSchedule) == 21200);

struct WideScratch {
    WideSchedule *schedule;
    hm_bf16 *partial;
    Group *mid, *input;

    __host__ __device__ explicit WideScratch(hm_moe_dedup p) {
        unsigned jobs = p.m * (p.topk + 1);
        schedule = static_cast<WideSchedule *>(p.scratch);
        partial = reinterpret_cast<hm_bf16 *>(schedule + 1);
        mid = reinterpret_cast<Group *>(partial + jobs * p.k);
        input = mid + jobs * (p.hidden / 32);
    }
};

inline unsigned wide_slab_capacity(unsigned m, unsigned experts) {
    unsigned jobs = m * kWideMaxTopK;
    return (jobs < experts ? jobs : experts) + (jobs + kDedupChunkJobs - 1) / kDedupChunkJobs;
}

// One 512-thread block builds the wide schedule; the remaining blocks quantize
// the live input rows exactly as dedup_quant / dedup_schedule_and_quant.
template <class P>
__global__ void dedup_wide_schedule_and_quant(P p, unsigned *err) {
    if (blockIdx.x) {
        WideScratch s(p);
        unsigned waves = blockDim.x / 32;
        unsigned i = (blockIdx.x - 1) * waves + threadIdx.x / 32;
        if (i < p.m * (p.k / 32))
            quant_group(expand(p.x[i * 32 + threadIdx.x % 32]), s.input[i], err);
        return;
    }
    WideScratch s(p);
    __shared__ unsigned ids[kWideMaxJobs];
    __shared__ unsigned offsets[kWideMaxExperts + 1];
    __shared__ unsigned bad, slab_count;
    unsigned t = threadIdx.x, slots = p.m * kWideMaxTopK;
    if (t == 0) {
        bad = 0;
        slab_count = 0;
    }
    if (t <= p.experts) offsets[t] = 0;
    for (unsigned j = t; j < slots; j += blockDim.x) ids[j] = p.ids[j];
    sync_lds();
    for (unsigned r = t; r < p.m; r += blockDim.x) {
        unsigned order = expert_order(ids + r * kWideMaxTopK, p.experts, kWideMaxTopK);
        if (order == UINT32_MAX) atomicOr(&bad, 1u);
        s.schedule->order[r] = order;
    }
    for (unsigned j = t; j < slots; j += blockDim.x) {
        if (!isfinite(p.routes[j])) atomicOr(&bad, 2u);
        unsigned e = ids[j];
        if (e < p.experts)
            atomicAdd(&offsets[e], 1u);
        else
            atomicOr(&bad, 1u);
    }
    sync_lds();
    if (t == 0) {
        unsigned run = 0;
        for (unsigned e = 0; e < p.experts; ++e) {
            unsigned c = offsets[e];
            offsets[e] = run;
            s.schedule->counts[e] = run;
            run += c;
        }
        offsets[p.experts] = run;
        s.schedule->counts[p.experts] = run;
    }
    sync_lds();
    if (t < p.experts) {
        unsigned pos = offsets[t], end = offsets[t + 1];
        for (unsigned j = 0; j < slots; ++j)
            if (ids[j] == t) s.schedule->jobs[pos++] = j;
        if (end > offsets[t] && !valid_expert(expert(p, t))) atomicOr(&bad, 1u);
    } else if (t == p.experts) {
        if (!p.shared_w1_bf16 && !valid_expert(p.expert[p.experts])) atomicOr(&bad, 1u);
    }
    if (t == blockDim.x - 1) {
        unsigned n = 0;
        for (unsigned e = 0; e < p.experts; ++e) {
            unsigned begin = offsets[e], c = offsets[e + 1] - begin;
            for (unsigned k = 0; k < c; k += kDedupChunkJobs) {
                unsigned cnt = min(kDedupChunkJobs, c - k);
                s.schedule->slabs[n++] = {e, uint16_t(begin + k), uint16_t(cnt)};
            }
        }
        slab_count = n;
    }
    sync_lds();
    if (t == 0) {
        bool ok = !bad;
        s.schedule->count = ok ? slab_count : 0;
        s.schedule->jobs_total = ok ? slots : 0;
        s.schedule->long_count = 0;
        if (!ok) reject(err, (bad & 1u) ? HM_INVALID_ARGUMENT : HM_NONFINITE);
    }
}

// dedup_long pattern generalized to an explicit live-row job slab.
// jobs == nullptr selects the shared expert, whose jobs are rows
// [row_base, row_base + rows). Routed jobs are flat indices row*topk + slot.
template <bool First, bool Shared, unsigned Limit = 64, unsigned Full = 0>
__device__ __forceinline__ void dedup_wide_slab(const auto &p, WideScratch s, unsigned slab_index,
                                                unsigned row_base, unsigned rows, Group *cache,
                                                float (*gate)[32], unsigned *err) {
    constexpr unsigned lanes = First ? 32 : 8, slab = 16, words = sizeof(Group) / 4;
    static_assert(Full <= Limit && Full % slab == 0);
    WideSlab sl{};
    if constexpr (!Shared) sl = s.schedule->slabs[slab_index];
    const auto &w = expert<Shared>(p, Shared ? p.experts : sl.id);
    unsigned t = threadIdx.x, lane = t % lanes, col = blockIdx.x * 32 + t / lanes;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    auto job = [&](unsigned r) { return Shared ? row_base + r : s.schedule->jobs[sl.begin + r]; };
    auto slot = [&](unsigned r) {
        return Shared ? row_base + r : p.m + s.schedule->jobs[sl.begin + r];
    };
    for (unsigned q = 0; q < (First ? 2 : 1); ++q) {
        auto matrix = First ? (q ? w.w3 : w.w1) : w.w2;
        float sums[Limit]{};
        for (unsigned z = 0; z < blocks; z += lanes) {
            Group weight{};
            if (z + lane < blocks) weight = decode_group<Shared>(matrix, col, blocks, z + lane, err);
            auto consume = [&]<unsigned base>() {
                if (base >= Full && base >= rows) return;
                sync_lds();
                for (unsigned i = t; i < slab * lanes * words; i += lanes * 32) {
                    unsigned r = base + i / (words * lanes), b = i / words % lanes;
                    if ((base >= Full && r >= rows) || z + b >= blocks) continue;
                    unsigned src = First ? (Shared ? row_base + r
                                                    : s.schedule->jobs[sl.begin + r] / kWideMaxTopK)
                                         : slot(r);
                    auto *a = (First ? s.input : s.mid) + src * blocks + z + b;
                    unsigned offset = i % words * 4;
                    auto *dst = cache + b * (slab + 1) + (r - base);
                    __builtin_memcpy(reinterpret_cast<char *>(dst) + offset,
                                     reinterpret_cast<const char *>(a) + offset, 4);
                }
                sync_lds();
                if (z + lane < blocks) {
#pragma unroll
                    for (unsigned j = 0; j < slab; ++j) {
                        __builtin_amdgcn_sched_barrier(0);
                        if (base < Full || base + j < rows)
                            sums[base + j] += group_product(cache[lane * (slab + 1) + j], weight);
                    }
                }
            };
            consume.template operator()<0>();
            consume.template operator()<16>();
            consume.template operator()<32>();
            consume.template operator()<48>();
            if constexpr (Limit == 128) {
                consume.template operator()<64>();
                consume.template operator()<80>();
                consume.template operator()<96>();
                consume.template operator()<112>();
            }
        }
#pragma unroll
        for (unsigned r = 0; r < Limit; ++r) {
            if (r >= Full && r >= rows) continue;
            __builtin_amdgcn_sched_barrier(0);
            float sum = sum_wave<lanes>(sums[r]);
            if (lane) continue;
            if constexpr (First) {
                auto &v = gate[r][t / lanes];
                v = q ? finish_hidden(v, sum, Shared ? 1.f : p.routes[job(r)], err) : sum;
            } else
                store(s.partial, HM_BF16, slot(r) * p.k + col, sum, err);
        }
    }
    if constexpr (First) {
        sync_lds();
        for (unsigned r = t / 32; r < rows; r += 32)
            quant_group(gate[r][lane], s.mid[slot(r) * (p.hidden / 32) + blockIdx.x], err);
    }
}

template <bool First, bool Shared, unsigned Limit>
__global__ void dedup_wide_project(auto p, unsigned *err) {
    WideScratch s(p);
    constexpr unsigned lanes = First ? 32 : 8, slab = 16;
    __shared__ Group cache[lanes * (slab + 1)];
    __shared__ float tile[First ? Limit : 1][32];
    if constexpr (Shared) {
        if (!s.schedule->count) return;
        unsigned row_base = blockIdx.y * Limit;
        if (row_base >= p.m) return;
        unsigned rows = min(Limit, p.m - row_base);
        dedup_wide_slab<First, true, Limit, 0>(p, s, 0, row_base, rows, cache, tile, err);
    } else {
        if (blockIdx.y >= s.schedule->count) return;
        dedup_wide_slab<First, false, Limit, 0>(p, s, blockIdx.y, 0,
                                                s.schedule->slabs[blockIdx.y].count, cache, tile,
                                                err);
    }
}

__global__ void dedup_wide_reduce(hm_moe_dedup p, unsigned *err) {
    WideScratch s(p);
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (!s.schedule->count || i >= p.m * p.k) return;
    unsigned r = i / p.k, col = i % p.k, order = s.schedule->order[r];
    float sum = 0;
    for (unsigned j = 0; j < p.topk; ++j, order >>= 3)
        sum += expand(s.partial[(p.m + r * p.topk + (order & 7)) * p.k + col]);
    store(p.y, HM_FP32, i, sum + expand(s.partial[i]), err);
}

template <bench::Load Policy, unsigned Limit>
static hm_status_t launch_dedup_wide(hm_context c, auto p) {
    size_t bytes = hm_moe_decode_dedup_wide_scratch_bytes(p.m, p.k, p.hidden, p.experts, p.topk);
    bool native = p.shared_w1_bf16 || p.shared_w3_bf16 || p.shared_w2_bf16;
    if (!bytes || native || !valid(c) || !aligned(p.scratch) || p.scratch_bytes < bytes ||
        !aligned(p.x) || !aligned(p.expert, alignof(hm_expert)) || !aligned(p.ids, 4) ||
        !aligned(p.routes, 4) || !aligned(p.y, 4))
        return HM_INVALID_ARGUMENT;
    unsigned quant_blocks = (p.m * (p.k / 32) + 15) / 16;
    dedup_wide_schedule_and_quant<<<1 + quant_blocks, 512, 0, stream(c)>>>(p, c.device_error);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    auto project = [&]<bool First, bool Shared>() {
        unsigned n = First ? p.hidden : p.k;
        constexpr unsigned threads = 32 * (First ? 32 : 8);
        dim3 grid(n / 32, Shared ? (p.m + 63) / 64 : wide_slab_capacity(p.m, p.experts));
        if constexpr (Shared)
            dedup_wide_project<First, true, 64>
                <<<grid, threads, 0, stream(c)>>>(static_cast<hm_moe_dedup>(p), c.device_error);
        else
            dedup_wide_project<First, false, Limit>
                <<<grid, threads, 0, stream(c)>>>(p, c.device_error);
        return launched();
    };
    if (project.template operator()<true, false>() != HM_OK ||
        project.template operator()<true, true>() != HM_OK ||
        project.template operator()<false, false>() != HM_OK ||
        project.template operator()<false, true>() != HM_OK)
        return HM_HIP_ERROR;
    dedup_wide_reduce<<<(p.m * p.k + 255) / 256, 256, 0, stream(c)>>>(
        static_cast<hm_moe_dedup>(p), c.device_error);
    return launched();
}

} // namespace halo28

extern "C" __attribute__((visibility("default"))) size_t
hm_moe_decode_dedup_wide_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts,
                                       unsigned topk) {
    if (m < 2 || m > halo28::kWideMaxRows || topk != halo28::kWideMaxTopK || experts < topk ||
        experts > halo28::kWideMaxExperts || !k || k % 32 || k > 65536 || !h || h % 32 ||
        h > 65536)
        return 0;
    size_t jobs = size_t(m) * (topk + 1);
    return sizeof(halo28::WideSchedule) + jobs * k * sizeof(hm_bf16) +
           (jobs * h + size_t(m) * k) / 32 * sizeof(halo28::Group);
}

extern "C" __attribute__((visibility("default"))) hm_status_t
hm_moe_decode_dedup_wide(hm_context c, hm_moe_dedup p) {
    return halo28::launch_dedup_wide<hm::bench::Load::nt, 64>(c, p);
}

extern "C" __attribute__((visibility("default"))) hm_status_t
hm_moe_decode_dedup_wide_u2(hm_context c, hm_moe_dedup_u2 p) {
    if (!hm::aligned(p.routed, alignof(hm_expert_u2))) return HM_INVALID_ARGUMENT;
    return halo28::launch_dedup_wide<hm::bench::Load::nt, 64>(
        c, halo28::U2<hm_moe_dedup>{p.base, p.routed});
}

#ifdef HM_WIDE_ENABLE_LIMIT128
extern "C" __attribute__((visibility("default"))) hm_status_t
hm_moe_decode_dedup_wide_l128(hm_context c, hm_moe_dedup p) {
    return halo28::launch_dedup_wide<hm::bench::Load::nt, 128>(c, p);
}
#endif
