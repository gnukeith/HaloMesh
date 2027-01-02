#pragma once
// Included inside kernels/hip/linear.hip's anonymous namespace.
// Independent 0-ULP grouped MoE prefill path (schedule == HM_MOE_GROUPED_BUCKETED):
//   - Zero weight LDS: double-buffered BF16 activations (17,408 B LDS -> <=14 w/SIMD cap),
//     in-register MXFP4->BF16 decode reused across 4 row tiles (rm=4, rn=1).
//   - Explicit address_space(1) global loads (zero flat_load / lgkmcnt stalls) and
//     wave-uniform scalar matrix descriptors (kept in SGPRs, zero VGPR bloat).
//   - Hoisted HMU2 2-bit scale code & 32-scale exception directory caching.
//   - Single-kernel LPT-ordered 64-row persistent work-stealing schedule (4 kernels total,
//     zero inter-bucket GPU drains, scalar early-skip of empty 16-row sub-tiles).
//   - Exact canonical 0-ULP K32 WMMA + mx_group_sum (v_rndne_f32) + ascending expert sum.

template <class T> using V3GlobalPtr = const T __attribute__((address_space(1))) *;

template <class T>
__device__ __forceinline__ T v3_gload(const void *base, size_t byte_offset = 0) {
    auto addr = reinterpret_cast<uintptr_t>(base) + byte_offset;
    if constexpr (sizeof(T) == 16) {
        auto v = *reinterpret_cast<V3GlobalPtr<Words4>>(addr);
        return __builtin_bit_cast(T, v);
    } else if constexpr (sizeof(T) == 8) {
        auto v = *reinterpret_cast<V3GlobalPtr<uint64_t>>(addr);
        return __builtin_bit_cast(T, v);
    } else if constexpr (sizeof(T) == 4) {
        auto v = *reinterpret_cast<V3GlobalPtr<uint32_t>>(addr);
        return __builtin_bit_cast(T, v);
    } else if constexpr (sizeof(T) == 2) {
        auto v = *reinterpret_cast<V3GlobalPtr<uint16_t>>(addr);
        return __builtin_bit_cast(T, v);
    } else {
        static_assert(sizeof(T) == 1);
        auto v = *reinterpret_cast<V3GlobalPtr<uint8_t>>(addr);
        return __builtin_bit_cast(T, v);
    }
}

template <class T> __device__ __forceinline__ T v3_gload_elem(const T *base, size_t idx) {
    return v3_gload<T>(base, idx * sizeof(T));
}

template <class P> __device__ __forceinline__ P *v3_uniform_ptr(P *p) {
    uint64_t u = reinterpret_cast<uintptr_t>(p);
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return reinterpret_cast<P *>((uint64_t(hi) << 32) | lo);
}

__device__ __forceinline__ hm_weights v3_uniform_mat(hm_weights w) {
    return {v3_uniform_ptr(w.data), v3_uniform_ptr(w.scales)};
}

__device__ __forceinline__ hm_weights_u2 v3_uniform_mat(hm_weights_u2 w) {
    hm_scales2 s{v3_uniform_ptr(w.scales.codes),
                 static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(w.scales.lut)),
                 v3_uniform_ptr(w.scales.pages),
                 v3_uniform_ptr(w.scales.exceptions),
                 v3_uniform_ptr(w.scales.values)};
    return {v3_uniform_ptr(w.data), s};
}

// Recompute lane indices cheaply so LLVM LICM does not hoard LDS offsets in VGPRs.
__device__ __forceinline__ unsigned v3_tid(unsigned t) {
    asm volatile("" : "+v"(t));
    return t;
}

// Hoisted scale reader for a fixed output column advancing by +2 K32 blocks per step.
// Raw U8 loads one byte; HMU2 caches the 16-scale code word and 32-scale exception entry
// across K steps (zero extra index VGPRs via exact boundary predicate (z == 0 || (i & M) < 2)).
template <class W> struct V3ScaleReader {
    __device__ __forceinline__ float read(const W &w, unsigned, size_t i, unsigned *err) {
        uint8_t code = v3_gload_elem(w.scales, i);
        if (code == 255) reject(err);
        return scale(code);
    }
};

template <> struct V3ScaleReader<hm_weights_u2> {
    unsigned code_word = 0;
    hm_exceptions exc{0, 0};

    __device__ __forceinline__ float read(const hm_weights_u2 &w, unsigned z, size_t i,
                                          unsigned *err) {
        const hm_scales2 s = w.scales;
        const unsigned lo = static_cast<unsigned>(i);
        if (z == 0u || (lo & 15u) < 2u) code_word = v3_gload_elem(s.codes, i >> 4);
        unsigned idx = (code_word >> (2u * (lo & 15u))) & 3u;
        uint8_t raw = static_cast<uint8_t>(s.lut >> (idx * 8u));
        if (s.pages) {
            if (z == 0u || (lo & 31u) < 2u) {
                unsigned page = v3_gload_elem(s.pages, i >> 10);
                exc = v3_gload_elem(s.exceptions, size_t(page) + ((lo >> 5) & 31u));
            }
            unsigned bit = 1u << (lo & 31u);
            if (exc.mask & bit) {
                size_t pos = size_t(exc.base) + __builtin_popcount(exc.mask & (bit - 1u));
                raw = v3_gload_elem(s.values, pos);
            }
        }
        if (raw == 255) reject(err);
        return scale(raw);
    }
};

// Exact LPT single-list CSR validator and 64-row tile scheduler.
// Emits full 64-row tiles first (keeping multi-tile hot experts contiguous for MALL reuse),
// followed by 33..63, 17..32, and 1..16 remainder tiles. Zero extra scratch bytes.
__global__ __launch_bounds__(512) void grouped_schedule_v3(auto p, unsigned *err) {
    GroupedScratch s(p);
    unsigned t = threadIdx.x;
    __shared__ unsigned bad, wave_count[4][16];
    if (!t) bad = 0;
    for (unsigned j = t; j < 6 * p.m; j += 512) s.ids[j] = UINT32_MAX;
    __syncthreads();
    for (unsigned e = t; e <= p.experts; e += 512) {
        bool valid = e == p.experts ? valid_expert(p.expert[e]) : valid_expert(expert(p, e));
        if (!valid ||
            (e < p.experts && !valid_span(e, p.offsets[e], p.offsets[e + 1], p.m, p.experts)))
            atomicOr(&bad, 1u);
    }
    sync_lds();
    bool active = !bad && t < p.experts;
    unsigned begin = active ? v3_gload_elem(p.offsets, t) : 0u;
    unsigned end = active ? v3_gload_elem(p.offsets, t + 1) : 0u;
    unsigned len = end - begin;
    unsigned cnt[4], incl[4];
#pragma unroll
    for (unsigned b = 0; b < 4; ++b) {
        cnt[b] = grouped_lpt_tiles(len, b);
        incl[b] = scan_wave<false>(cnt[b], t % 32);
        if (t % 32 == 31) wave_count[b][t / 32] = incl[b];
    }
    sync_lds();
    unsigned off[4], total[4];
#pragma unroll
    for (unsigned b = 0; b < 4; ++b) {
        unsigned before = 0, sum = 0;
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) {
            if (w < t / 32) before += wave_count[b][w];
            sum += wave_count[b][w];
        }
        off[b] = before + (incl[b] - cnt[b]);
        total[b] = sum;
    }
    unsigned base[4] = {0, total[0], total[0] + total[1], total[0] + total[1] + total[2]};
    if (len) {
        unsigned pos = begin;
        while (pos + 64 <= end) {
            s.tiles[base[0] + off[0]++] = {t, pos, 64};
            pos += 64;
        }
        unsigned rem = end - pos;
        if (rem >= 33)
            s.tiles[base[1] + off[1]++] = {t, pos, rem};
        else if (rem >= 17)
            s.tiles[base[2] + off[2]++] = {t, pos, rem};
        else if (rem)
            s.tiles[base[3] + off[3]++] = {t, pos, rem};
    }
    for (unsigned pos = begin; pos < end; ++pos) {
        unsigned j = v3_gload_elem(p.jobs, pos);
        if (j < p.m * 6) atomicExch(s.ids + j, t);
    }
    __syncthreads();
    for (unsigned r = t; r < p.m; r += 512) {
        unsigned order = expert_order(s.ids + r * 6, p.experts);
        if (order == UINT32_MAX) atomicOr(&bad, 1u);
        s.order[r] = order;
    }
    __syncthreads();
    if (t == 511) {
        *s.cursor(true) = *s.cursor(false) = 0;
        *s.count = bad ? 0 : base[3] + total[3];
        if (bad) reject(err, HM_INVALID_ARGUMENT);
    }
}

// Routed MXFP4 (U8 or U2) zero-weight-LDS in-register kernel:
//   First=true  (Gate+Up): 256 threads, Rows=64, BN=64  (2 row-waves x 4 col-waves, rm=2, rn=1),
//     32 accumulator VGPRs -> <=120 VGPRs (12 waves/SIMD!), 0 spills, 17,408 B LDS.
//   First=false (Down):    256 threads, Rows=64, BN=128 (1 row-wave  x 8 col-waves, rm=4, rn=1),
//     32 accumulator VGPRs -> <=120 VGPRs (12 waves/SIMD!), 0 spills, 17,408 B LDS.
// Both waves sharing a column on First=true hit the same WGP L0 cache (0 extra DRAM traffic).
template <bool First>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12)))
void grouped_v3_routed(auto p, unsigned *err) {
    GroupedScratch s(p);
    unsigned count = v3_gload_elem(s.count, 0);
    if (!count) return;

    constexpr unsigned BN = First ? 64 : 128;
    constexpr unsigned col_waves = BN / 16;
    constexpr unsigned rm = First ? 2 : 4;
    constexpr unsigned projections = First ? 2 : 1;

    union SharedMem {
        CompactTile<64> a[2][2]; // 2 ping-pong slots x 2 K32 blocks = 17,408 B
        float peaks[8][64];      // Reused only during First=true epilogue (2,048 B)
    };
    __shared__ SharedMem smem;
    __shared__ unsigned a_rows[64]; // Row token indices for First=true (256 B)
    __shared__ unsigned next_task;

    unsigned n = First ? p.hidden : p.k;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    unsigned cols = (n + BN - 1) / BN;
    unsigned total_tasks = count * cols;
    const auto *input = First ? s.out : s.mid;
    const auto *scales =
        First ? reinterpret_cast<const float *>(s.out + size_t(p.m) * p.k) : s.mid_scale;

    for (unsigned task = blockIdx.x; task < total_tasks; task = next_task) {
        auto item = grouped_task(task, cols);
        const auto *tp = s.tiles + item.row;
        unsigned tile_id = __builtin_amdgcn_readfirstlane(v3_gload<unsigned>(tp, 0));
        unsigned tile_begin = __builtin_amdgcn_readfirstlane(v3_gload<unsigned>(tp, 4));
        unsigned tile_rows = __builtin_amdgcn_readfirstlane(v3_gload<unsigned>(tp, 8));
        unsigned start = BN * item.col;
        const auto &exp_ref = expert<false>(p, tile_id);
        auto m0 = v3_uniform_mat(First ? exp_ref.w1 : exp_ref.w2);
        using WMat = std::remove_cvref_t<decltype(m0)>;
        WMat m1{};
        if constexpr (First) m1 = v3_uniform_mat(exp_ref.w3);

        unsigned t0 = v3_tid(threadIdx.x);
        if constexpr (First) {
            if (t0 < 64u) {
                unsigned rc = t0 < tile_rows ? t0 : 0u;
                a_rows[t0] = v3_gload_elem(p.jobs, tile_begin + rc) / 6u;
            }
            sync_lds();
        }
        unsigned wave = __builtin_amdgcn_readfirstlane(t0 / 32);
        unsigned r_wave = First ? (wave / col_waves) : 0u;
        unsigned c_wave = First ? (wave % col_waves) : wave;
        unsigned row_base = r_wave * (rm * 16u);
        unsigned col_base = start + c_wave * 16u;
        bool wave_col_ok = col_base < n;
        bool wave_row_ok = row_base < tile_rows;
        bool wave_active = wave_col_ok && wave_row_ok;

        Acc result[projections][rm]{};

        V3ScaleReader<WMat> sr0;
        V3ScaleReader<WMat> sr1;

        // Branchless global activation loads (clamped row_a + z1 stay strictly in-bounds
        // and L2-hot, avoiding exec-mask splits that force vmcnt(0)).
        auto fetch_a = [&](unsigned z, Eight (&ax)[2]) {
            unsigned lt = v3_tid(threadIdx.x);
            unsigned r = lt / 4, st = lt % 4;
            unsigned a_src = First ? a_rows[r] : (tile_begin + (r < tile_rows ? r : 0u));
            size_t base_b = size_t(a_src) * blocks;
            size_t idx0 = base_b + z;
            unsigned z1 = (z + 1u < blocks) ? (z + 1u) : z;
            size_t idx1 = base_b + z1;
            ax[0] = v3_gload<Eight>(input, (idx0 * 32 + 8 * st) * sizeof(hm_bf16));
            ax[1] = v3_gload<Eight>(input, (idx1 * 32 + 8 * st) * sizeof(hm_bf16));
        };

        auto stage_a = [&](unsigned slot, unsigned z, const Eight (&ax)[2]) {
            unsigned lt = v3_tid(threadIdx.x);
            unsigned r = lt / 4, st = lt % 4;
            smem.a[slot][0].data.put_strip(r, st, ax[0]);
            smem.a[slot][1].data.put_strip(r, st, ax[1]);
            if (!st) {
                unsigned a_src = First ? a_rows[r] : (tile_begin + (r < tile_rows ? r : 0u));
                size_t base_b = size_t(a_src) * blocks;
                unsigned z1 = (z + 1u < blocks) ? (z + 1u) : z;
                smem.a[slot][0].scale[r] = v3_gload_elem(scales, base_b + z);
                smem.a[slot][1].scale[r] = v3_gload_elem(scales, base_b + z1);
            }
        };

        // Always validate weight scales for all in-bounds columns (even when row_wave 1 is idle,
        // row_wave 0 still covers the exact same columns).
        auto read_scale = [&](auto &sr, const auto &mat, unsigned z) -> float {
            unsigned lt = v3_tid(threadIdx.x);
            unsigned l = lt % 16, h = (lt / 16) % 2;
            unsigned b = z + h;
            if (!wave_active || b >= blocks) return 0.f;
            return sr.read(mat, z, size_t(col_base + l) * blocks + b, err);
        };

        auto fetch_w = [&](const auto &mat, unsigned z) -> uint4 {
            if (!wave_active) return uint4{};
            unsigned lt = v3_tid(threadIdx.x);
            unsigned l = lt % 16, h = (lt / 16) % 2;
            unsigned b = z + h;
            if (b >= blocks) b = blocks - 1u;
            return v3_gload<uint4>(mat.data, (size_t(col_base + l) * blocks + b) * 16);
        };

        auto consume_k32 = [&](unsigned slot, unsigned b_idx, uint4 wb, float sw,
                               Acc (&res)[rm]) {
            unsigned lt = v3_tid(threadIdx.x);
            unsigned l = lt % 16, h = (lt / 16) % 2;
            Fragment blo = decode_weight<false, true>({wb.x, wb.y}, err);
            Fragment bhi = decode_weight<false, true>({wb.z, wb.w}, err);
            const auto &at = smem.a[slot][b_idx];
#pragma unroll
            for (unsigned r = 0; r < rm; ++r) {
                unsigned base = row_base + r * 16u;
                if (base >= tile_rows) break;
                Fragment af = at.data.get(base + l, 0);
                Acc part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, blo, Acc{});
                asm volatile("" : "+v"(part) : : "memory");
                af = at.data.get(base + l, 1);
                part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bhi, part);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    float sx = at.scale[base + 2u * i + h];
                    res[r][i] += mx_group_sum(part[i], sx) * sw;
                }
                asm volatile("" : "+v"(res[r]) : : "memory");
            }
        };

        auto extract_k32 = [&](bool second, uint4 w_cur, float sw_cur, uint4 &wb, float &swb) {
            unsigned h = (v3_tid(threadIdx.x) / 16) % 2;
            if (!second) {
                wb = {h ? exchange<16>(w_cur.x) : w_cur.x,
                      h ? exchange<16>(w_cur.y) : w_cur.y,
                      h ? exchange<16>(w_cur.z) : w_cur.z,
                      h ? exchange<16>(w_cur.w) : w_cur.w};
                swb = h ? exchange<16>(sw_cur) : sw_cur;
            } else {
                wb = {h ? w_cur.x : exchange<16>(w_cur.x),
                      h ? w_cur.y : exchange<16>(w_cur.y),
                      h ? w_cur.z : exchange<16>(w_cur.z),
                      h ? w_cur.w : exchange<16>(w_cur.w)};
                swb = h ? sw_cur : exchange<16>(sw_cur);
            }
        };

        auto consume_k64 = [&](unsigned slot, unsigned z, uint4 w_cur, float sw_cur,
                               Acc (&res)[rm]) {
            if (!wave_active) return;
            uint4 wb;
            float swb;
            extract_k32(false, w_cur, sw_cur, wb, swb);
            consume_k32(slot, 0, wb, swb, res);
            if (z + 1 < blocks) {
                extract_k32(true, w_cur, sw_cur, wb, swb);
                consume_k32(slot, 1, wb, swb, res);
            }
        };

        Eight ax[2];
        float sw0 = read_scale(sr0, m0, 0);
        float sw1 = 0.f;
        if constexpr (First) sw1 = read_scale(sr1, m1, 0);
        fetch_a(0, ax);
        uint4 w0_data = fetch_w(m0, 0);
        uint4 w1_data{};
        if constexpr (First) w1_data = fetch_w(m1, 0);
        stage_a(0, 0, ax);
        sync_lds();

        unsigned slot = 0;
        for (unsigned z = 0; z < blocks; z += 2, slot ^= 1) {
            bool has_next = z + 2 < blocks;
            if constexpr (First) {
                // Consume w0 first (ax not live yet -> saves 8 VGPRs).
                consume_k64(slot, z, w0_data, sw0, result[0]);
                if (wave_active) {
                    uint4 wb0, wb1{};
                    float swb0, swb1 = 0.f;
                    extract_k32(false, w1_data, sw1, wb0, swb0);
                    consume_k32(slot, 0, wb0, swb0, result[1]);
                    if (z + 1 < blocks) extract_k32(true, w1_data, sw1, wb1, swb1);
                    // Both w0_data and w1_data are consumed: read next scales and prefetch
                    // A + w0 now; defer w1_data fetch until after stage_a (frees 4 VGPRs at
                    // peak while still overlapping w1_data with sync_lds + all of next w0).
                    if (has_next) {
                        sw0 = read_scale(sr0, m0, z + 2);
                        sw1 = read_scale(sr1, m1, z + 2);
                        fetch_a(z + 2, ax);
                        w0_data = fetch_w(m0, z + 2);
                    }
                    if (z + 1 < blocks) consume_k32(slot, 1, wb1, swb1, result[1]);
                } else if (has_next) {
                    fetch_a(z + 2, ax);
                }
            } else {
                if (wave_active) {
                    uint4 wb0, wb1{};
                    float swb0, swb1 = 0.f;
                    extract_k32(false, w0_data, sw0, wb0, swb0);
                    consume_k32(slot, 0, wb0, swb0, result[0]);
                    if (z + 1 < blocks) extract_k32(true, w0_data, sw0, wb1, swb1);
                    // w0_data is now dead -> read scales + prefetch next A and W in-place
                    // (zero extra nw/nsw VGPRs, full overlap with 8 WMMAs of K32 #1!).
                    if (has_next) {
                        sw0 = read_scale(sr0, m0, z + 2);
                        fetch_a(z + 2, ax);
                        w0_data = fetch_w(m0, z + 2);
                    }
                    if (z + 1 < blocks) consume_k32(slot, 1, wb1, swb1, result[0]);
                } else if (has_next) {
                    fetch_a(z + 2, ax);
                }
            }
            if (has_next) {
                stage_a(slot ^ 1, z + 2, ax);
                if constexpr (First) w1_data = fetch_w(m1, z + 2);
                sync_lds();
            }
        }

        if constexpr (First) {
            sync_lds();
            unsigned lt = v3_tid(threadIdx.x);
            unsigned l = lt % 16, h = (lt / 16) % 2;
#pragma unroll
            for (unsigned r = 0; r < rm; ++r) {
                unsigned base = row_base + r * 16u;
                if (base >= tile_rows) break;
#pragma unroll
                for (unsigned d = 0; d < 8; ++d) {
                    __builtin_amdgcn_sched_barrier(0);
                    unsigned rr = base + 2u * d + h;
                    if (rr >= tile_rows || !wave_col_ok) continue;
                    unsigned pos = tile_begin + rr;
                    float route = v3_gload_elem(p.routes, v3_gload_elem(p.jobs, pos));
                    float v = finish_hidden(result[0][r][d], result[1][r][d], route, err);
                    if (!isfinite(v)) reject(err);
                    result[0][r][d] = v;
                    float high = maximum<16>(fabsf(v));
                    if (!l) smem.peaks[wave][rr] = high;
                }
            }
            sync_lds();
            if (wave_active) {
#pragma unroll
                for (unsigned r = 0; r < rm; ++r) {
                    unsigned base = row_base + r * 16u;
                    if (base >= tile_rows) break;
#pragma unroll
                    for (unsigned d = 0; d < 8; ++d) {
                        __builtin_amdgcn_sched_barrier(0);
                        unsigned rr = base + 2u * d + h;
                        if (rr >= tile_rows) continue;
                        float peak = fmaxf(smem.peaks[wave][rr], smem.peaks[wave ^ 1u][rr]);
                        float sc = activation_scale(fmaxf(peak, 1.e-4f));
                        size_t i = size_t(tile_begin + rr) * p.hidden + start + c_wave * 16u;
                        if (!(c_wave & 1u) && !l) s.mid_scale[i / 32] = mx_group_scale(sc);
                        s.mid[i + l] = round_e4m3(result[0][r][d] * inverse_activation_scale(sc));
                    }
                }
            }
        } else if (wave_active) {
            unsigned lt = v3_tid(threadIdx.x);
            unsigned l = lt % 16, h = (lt / 16) % 2;
#pragma unroll
            for (unsigned r = 0; r < rm; ++r) {
                unsigned base = row_base + r * 16u;
                if (base >= tile_rows) break;
#pragma unroll
                for (unsigned d = 0; d < 8; ++d) {
                    __builtin_amdgcn_sched_barrier(0);
                    unsigned rr = base + 2u * d + h;
                    if (rr >= tile_rows) continue;
                    unsigned job = v3_gload_elem(p.jobs, tile_begin + rr);
                    size_t out_i = size_t(job) * p.k + start + c_wave * 16u + l;
                    store(s.out, HM_BF16, out_i, result[0][r][d], err);
                }
            }
        }

        if (!threadIdx.x) next_task = gridDim.x + atomicAdd(s.cursor(First), 1u);
        sync_lds();
    }
}

// Shared FP8 zero-weight-LDS in-register kernel (Rows=64):
//   First=true:  256 threads, BN=64  (2 row-waves x 4 col-waves, rm=2, rn=1), 12 w/SIMD, 8,704 B LDS.
//   First=false: 256 threads, BN=128 (1 row-wave  x 8 col-waves, rm=4, rn=1), 12 w/SIMD, 8,704 B LDS.
template <bool First>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12)))
void grouped_v3_shared(hm_moe_grouped p, unsigned *err) {
    GroupedScratch s(p);
    if (!v3_gload_elem(s.count, 0)) return;
    constexpr unsigned BN = First ? 64 : 128;
    constexpr unsigned col_waves = BN / 16;
    constexpr unsigned rm = First ? 2 : 4;
    constexpr unsigned projections = First ? 2 : 1;

    unsigned tile_begin = 64u * blockIdx.y;
    unsigned tile_rows = min(64u, p.m - tile_begin);
    unsigned start = BN * blockIdx.x;
    unsigned n = First ? p.hidden : p.k;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    const auto &exp_ref = p.expert[p.experts];
    hm_weights m0 = v3_uniform_mat(First ? exp_ref.w1 : exp_ref.w2);
    hm_weights m1{};
    if constexpr (First) m1 = v3_uniform_mat(exp_ref.w3);

    const auto *input = First ? s.out : s.mid;
    const auto *scales =
        First ? reinterpret_cast<const float *>(s.out + size_t(p.m) * p.k) + size_t(p.m) * p.k / 32
              : s.mid_scale;

    union SharedMem {
        CompactTile<64> a[2]; // Double-buffered K32 BF16 activations (8,704 B)
        float peaks[8][64];   // Reused only during First=true epilogue (2,048 B)
    };
    __shared__ SharedMem smem;

    unsigned t0 = v3_tid(threadIdx.x);
    unsigned wave = __builtin_amdgcn_readfirstlane(t0 / 32);
    unsigned r_wave = First ? (wave / col_waves) : 0u;
    unsigned c_wave = First ? (wave % col_waves) : wave;
    unsigned row_base = r_wave * (rm * 16u);
    unsigned lane = t0 % 16;
    unsigned half = (t0 / 16) % 2;
    unsigned col = start + c_wave * 16 + lane;
    bool wave_col_ok = start + c_wave * 16 < n;
    bool wave_active = wave_col_ok && row_base < tile_rows;
    unsigned scale_row = (start + c_wave * 16) / 32;

    Acc result[projections][rm]{};

    auto fetch_a = [&](unsigned z, Eight &ax, float &as) {
        unsigned lt = v3_tid(threadIdx.x);
        unsigned r = lt / 4, st = lt % 4;
        unsigned r_clamped = r < tile_rows ? r : 0u;
        size_t row_idx = size_t(tile_begin + r_clamped) + (First ? 0u : 6u * p.m);
        size_t idx = row_idx * blocks + z;
        ax = v3_gload<Eight>(input, (idx * 32 + 8 * st) * sizeof(hm_bf16));
        as = v3_gload_elem(scales, idx);
    };

    auto stage_a = [&](unsigned slot, Eight ax, float as) {
        unsigned lt = v3_tid(threadIdx.x);
        unsigned r = lt / 4, st = lt % 4;
        smem.a[slot].data.put_strip(r, st, ax);
        if (!st) smem.a[slot].scale[r] = as;
    };

    auto fetch_w = [&](hm_weights mat, unsigned z) -> WeightLoad {
        if (!wave_active) return {};
        size_t data_off = ((size_t(col) * blocks + z) * 2u + half) * 16u;
        uint8_t sc = v3_gload_elem(mat.scales, size_t(scale_row) * blocks + z);
        return {v3_gload<uint4>(mat.data, data_off), sc};
    };

    auto run_decoded = [&](unsigned slot, Fragment f_mine, Fragment f_peer, float sw,
                           Acc (&res)[rm]) {
        unsigned lt = v3_tid(threadIdx.x);
        unsigned l = lt % 16, h = (lt / 16) % 2;
        const auto &at = smem.a[slot];
#pragma unroll
        for (unsigned r = 0; r < rm; ++r) {
            unsigned base = row_base + r * 16u;
            if (base >= tile_rows) break;
            Fragment af = at.data.get(base + l, 0);
            Acc part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                af, h ? f_peer : f_mine, Acc{});
            asm volatile("" : "+v"(part) : : "memory");
            af = at.data.get(base + l, 1);
            part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                af, h ? f_mine : f_peer, part);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                float sx = at.scale[base + 2u * i + h];
                res[r][i] += (part[i] * sx) * sw;
            }
            asm volatile("" : "+v"(res[r]) : : "memory");
        }
    };

    Eight ax;
    float as;
    fetch_a(0, ax, as);
    WeightLoad w0 = fetch_w(m0, 0);
    WeightLoad w1{};
    if constexpr (First) w1 = fetch_w(m1, 0);
    stage_a(0, ax, as);
    sync_lds();

    unsigned slot = 0;
    for (unsigned z = 0; z < blocks; ++z, slot ^= 1) {
        bool has_next = z + 1 < blocks;
        if constexpr (First) {
            if (wave_active) {
                if (w0.code == 255) reject(err);
                float sw0 = scale(static_cast<uint8_t>(w0.code));
                Fragment f0 = decode_weight<true>(w0.data, err);
                run_decoded(slot, f0, other_half(f0), sw0, result[0]);

                if (w1.code == 255) reject(err);
                float sw1 = scale(static_cast<uint8_t>(w1.code));
                Fragment f1 = decode_weight<true>(w1.data, err);
                Fragment f1_peer = other_half(f1);
                // Both w0 and w1 are now consumed -> issue next-iter prefetches
                // cleanly overlapped with w1's WMMA loop and stage_a!
                if (has_next) {
                    fetch_a(z + 1, ax, as);
                    w0 = fetch_w(m0, z + 1);
                    w1 = fetch_w(m1, z + 1);
                }
                run_decoded(slot, f1, f1_peer, sw1, result[1]);
            } else if (has_next) {
                fetch_a(z + 1, ax, as);
            }
        } else {
            if (wave_active) {
                if (w0.code == 255) reject(err);
                float sw0 = scale(static_cast<uint8_t>(w0.code));
                Fragment f0 = decode_weight<true>(w0.data, err);
                Fragment f0_peer = other_half(f0);
                if (has_next) {
                    fetch_a(z + 1, ax, as);
                    w0 = fetch_w(m0, z + 1);
                }
                run_decoded(slot, f0, f0_peer, sw0, result[0]);
            } else if (has_next) {
                fetch_a(z + 1, ax, as);
            }
        }
        if (has_next) {
            stage_a(slot ^ 1, ax, as);
            sync_lds();
        }
    }

    if constexpr (First) {
        sync_lds();
        unsigned lt = v3_tid(threadIdx.x);
        unsigned l = lt % 16, h = (lt / 16) % 2;
#pragma unroll
        for (unsigned r = 0; r < rm; ++r) {
            unsigned base = row_base + r * 16u;
            if (base >= tile_rows) break;
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                __builtin_amdgcn_sched_barrier(0);
                unsigned rr = base + 2u * d + h;
                if (rr >= tile_rows || !wave_col_ok) continue;
                float v = finish_hidden(result[0][r][d], result[1][r][d], 1.f, err);
                if (!isfinite(v)) reject(err);
                result[0][r][d] = v;
                float high = maximum<16>(fabsf(v));
                if (!l) smem.peaks[wave][rr] = high;
            }
        }
        sync_lds();
        if (wave_active) {
#pragma unroll
            for (unsigned r = 0; r < rm; ++r) {
                unsigned base = row_base + r * 16u;
                if (base >= tile_rows) break;
#pragma unroll
                for (unsigned d = 0; d < 8; ++d) {
                    __builtin_amdgcn_sched_barrier(0);
                    unsigned rr = base + 2u * d + h;
                    if (rr >= tile_rows) continue;
                    float peak = fmaxf(smem.peaks[wave][rr], smem.peaks[wave ^ 1u][rr]);
                    float sc = activation_scale(fmaxf(peak, 1.e-4f));
                    size_t i = size_t(tile_begin + rr + 6u * p.m) * p.hidden + start + c_wave * 16u;
                    if (!(c_wave & 1u) && !l) s.mid_scale[i / 32] = sc;
                    s.mid[i + l] = round_e4m3(result[0][r][d] * inverse_activation_scale(sc));
                }
            }
        }
    } else if (wave_active) {
        unsigned lt = v3_tid(threadIdx.x);
        unsigned l = lt % 16, h = (lt / 16) % 2;
#pragma unroll
        for (unsigned r = 0; r < rm; ++r) {
            unsigned base = row_base + r * 16u;
            if (base >= tile_rows) break;
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                __builtin_amdgcn_sched_barrier(0);
                unsigned rr = base + 2u * d + h;
                if (rr >= tile_rows) continue;
                unsigned pos = tile_begin + rr;
                unsigned order = v3_gload_elem(s.order, pos);
                unsigned col_out = start + c_wave * 16u + l;
                float sum = 0.f;
#pragma unroll
                for (unsigned e = 0; e < 6; ++e) {
                    size_t src_i = size_t(6 * pos + ((order >> (3 * e)) & 7)) * p.k + col_out;
                    sum += expand(v3_gload_elem(s.out, src_i));
                }
                float v = expand(bf16(result[0][r][d]));
                if (!isfinite(v)) reject(err);
                store(p.y, HM_FP32, size_t(pos) * p.k + col_out, sum + v, err);
            }
        }
    }
}
