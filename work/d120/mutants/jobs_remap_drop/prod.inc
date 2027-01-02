// AUTO-EXTRACTED from hip/linear.hip -- edit extract.py, not this file
size_t hm_moe_grouped_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts) {
    if (!m || m > 65535 || !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536 ||
        experts < 6 || experts > 512)
        return 0;
    return size_t(m) * (2 * (6 * k + 7 * h) + 4 * (7 * (h / 32) + 7)) + sizeof(unsigned) +
           hm::tile_capacity(m, experts) * sizeof(hm::ExpertTile);
}

template <unsigned Rows, unsigned Lanes = 4> struct Tile {
    static constexpr unsigned lanes = Lanes;
    __device__ static unsigned scale_row(unsigned c, unsigned) { return c; }
    BfTile<Rows> data;
    float scale[Rows];
    // Stagger scale blocks across the 32 banks when several lanes
    // stage the same weight row at once.
    unsigned padding[32 / Lanes];
};

// Grouped projections can drop every pad. Stagger the weight scale
// banks by K slot instead. Activation scales retain their row indices.
template <unsigned Rows, unsigned Lanes = 4> struct CompactTile {
    static constexpr unsigned lanes = Lanes;
    __device__ static unsigned scale_row(unsigned c, unsigned slot) {
        return weight_scale_row<Lanes>(c, slot);
    }
    BfTile<Rows> data;
    float scale[Rows];
};
static_assert(sizeof(CompactTile<64>) == 64 * 68);

// Keep the next 16 bytes per lane packed in VGPRs while WMMA consumes
// the current decoded panel in LDS.
struct WeightLoad {
    uint4 data;
    unsigned code; // U2 keeps the packed word until the panel is staged.
};

template <bool EightBit, unsigned Lanes = 4>
__device__ WeightLoad fetch_weight(const auto &w, unsigned c, unsigned n, unsigned blocks,
                                    unsigned z) {
    WeightPanel<EightBit, Lanes> pos(threadIdx.x);
    unsigned b = z + pos.block;
    if (c >= n || b >= blocks) return {};
    size_t i = (size_t(c) * blocks + b) * (EightBit ? 2 : 1) + pos.half;
    ++g_fetches;
    if constexpr (requires { w.scales.codes; }) {
        static_assert(!EightBit);
        return {load<uint4>(w.data + 16 * i), w.scales.codes[i / 16]};
    } else
        return {load<uint4>(w.data + 16 * i),
                w.scales[size_t(EightBit ? c / 32 : c) * blocks + b]};
}

template <bool EightBit, bool IntegerDot = false, class Panel>
__device__ void stage_weight(Panel *panel, unsigned c, WeightLoad v, unsigned *err,
                             unsigned phase_base = 0,
                             unsigned stages = WeightPanel<EightBit, Panel::lanes>::depth) {
    WeightPanel<EightBit, Panel::lanes> pos(threadIdx.x);
    unsigned slot = pos.block - phase_base;
    if (pos.block < phase_base || slot >= stages) return;
    auto &tile = panel[slot];
    if (v.code == 255) reject(err);
    if (!pos.half) tile.scale[Panel::scale_row(c, slot)] = scale(v.code);
    if constexpr (EightBit) {
        tile.data.put(c, pos.half, decode_weight<true>(v.data, err));
    } else {
        tile.data.put(c, 0, decode_weight<false, IntegerDot>({v.data.x, v.data.y}, err));
        tile.data.put(c, 1, decode_weight<false, IntegerDot>({v.data.z, v.data.w}, err));
    }
}


constexpr unsigned grouped_chain = 2;
// One block validates the CSR before following any indirect pointer. A
// duplicate slot necessarily leaves a missing slot, caught by expert_order.
template <unsigned Chain>
__global__ void grouped_schedule(auto p, unsigned *err) {
    GroupedScratch s(p);
    unsigned t = threadIdx.x;
    __shared__ unsigned bad, wave_count[16];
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
    // Prefix the tile counts in expert order. An invalid span must never
    // participate in the scan or reach an indirect load.
    bool active = !bad && t < p.experts;
    unsigned begin = active ? p.offsets[t] : 0, end = active ? p.offsets[t + 1] : 0;
    unsigned rows = expert_rows(p.m, p.experts);
    unsigned number = (end - begin + rows - 1) / rows;
    unsigned incl = scan_wave<false>(number, t % 32);
    if (t % 32 == 31) wave_count[t / 32] = incl;
    sync_lds();
    unsigned at = incl - number;
    for (unsigned w = 0; w < t / 32; ++w) at += wave_count[w];
    unsigned first = at;
    for (unsigned offset = 0, pos = begin; pos < end; pos += rows, ++offset) {
        ExpertTile tile = expert_tile(t, pos, end, rows);
        tile.head = chain_head(first, offset, Chain);
        s.tiles[at++] = tile;
    }
    for (unsigned pos = begin; pos < end; ++pos) {
        unsigned j = p.jobs[pos];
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
        *s.count = bad ? 0 : at;
        if (bad) reject(err, HM_INVALID_ARGUMENT);
    }
}


using bench::Panel;

// Reuse both halves and the eight row scales for every W1/W3 column
// owned by the wave. Keep the K32 and FP32 accumulation order fixed.
template <bool Shared, class W>
__device__ __forceinline__ void grouped_dot(Acc &total, Fragment lo, Fragment hi, Acc sx,
                                             const W &w, unsigned c, unsigned slot) {
    Acc part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, w.data.get(c, 0), Acc{});
    part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, w.data.get(c, 1), part);
    float sw = w.scale[W::scale_row(c, slot)];
    if constexpr (!Shared) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) part[i] = __builtin_rintf(part[i]);
    }
    Acc scaled;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) scaled[i] = part[i] * sx[i];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) total[i] = fmaf(scaled[i], sw, total[i]);
}

// Keep the K32 rounding and scale order explicit for one 32-row column pair.
template <bool Shared, class W>
__device__ __forceinline__ void grouped_columns2(Acc &r0, Acc &r1, Fragment lo, Fragment hi,
                                                 const Acc &sx, const W &w, unsigned c0,
                                                 unsigned c1, unsigned slot) {
    Acc p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, w.data.get(c0, 0), Acc{});
    p0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, w.data.get(c0, 1), p0);
    Acc p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, w.data.get(c1, 0), Acc{});
    p1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, w.data.get(c1, 1), p1);
    float sw0 = w.scale[W::scale_row(c0, slot)];
    float sw1 = w.scale[W::scale_row(c1, slot)];
    if constexpr (!Shared) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            p0[i] = __builtin_rintf(p0[i]);
            p1[i] = __builtin_rintf(p1[i]);
        }
    }
    Acc s0, s1;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        s0[i] = p0[i] * sx[i];
        s1[i] = p1[i] * sx[i];
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        r0[i] = fmaf(s0[i], sw0, r0[i]);
        r1[i] = fmaf(s1[i], sw1, r1[i]);
    }
}

template <unsigned Rows, Panel Layout>
constexpr unsigned grouped_threads = Rows <= 32 && Layout != Panel::padded ? 128 : 256;

template <bool First, bool Shared, unsigned Rows, Panel Layout>
constexpr unsigned grouped_bn = !First && Layout == Panel::padded && Rows <= 32 ? 128 : 64;

// Visit the first `length` chain entries through compile-time indices. A
// runtime offset cannot be folded, so the tile records and accumulators it
// addresses would stay in private scratch for the whole K loop.
template <unsigned At, unsigned Chain, class Body, class... Args>
__device__ __forceinline__ void chain_visit(unsigned length, Body &body, Args... args) {
    if constexpr (At < Chain) {
        if (At < length) body.template operator()<At>(args...);
        chain_visit<At + 1, Chain>(length, body, args...);
    }
}

template <bool First, bool Shared, unsigned Rows, Panel Layout, unsigned Chain = 1>
__device__ __forceinline__ void grouped_tile(const auto &p, unsigned *err, unsigned index,
                                             unsigned start, unsigned total) {
    GroupedScratch s(p);
    // One weight staging serves every tile of a chain. The panel fetch stays
    // in the K loop, so a chain costs one fetch per K step instead of one per
    // (tile, K step).
    unsigned length =
        Shared ? min(Chain, total - index) : chain_length(s.tiles, total, index, Chain);
    ExpertTile chain[Chain];
    auto stage_chain = [&]<unsigned C>() {
        unsigned at = index + C;
        chain[C] = Shared ? ExpertTile{p.experts, Rows * at, ((p.m - Rows * at < Rows) ? p.m - Rows * at : Rows), index}
                          : s.tiles[at];
    };
    chain_visit<0, Chain>(length, stage_chain);
    auto w = expert<Shared>(p, chain[0].id);
    unsigned t = threadIdx.x;
    // Recompute lane addresses per tile so they do not stay live for
    // the entire queue. This is a compiler constraint, no ISA is issued.
    if constexpr (!Shared && Layout != Panel::padded) (void)t;
    unsigned lane = t % 16, half = t / 16 % 2, wave = t / 32;
    constexpr unsigned bn = grouped_bn<First, Shared, Rows, Layout>;
    constexpr bool wide_n = bn == 128;
    constexpr bool narrow = Rows == 16 && Layout != Panel::padded;
    constexpr bool split_first = First && !Shared && Layout == Panel::padded && Rows <= 32;
    constexpr unsigned columns =
        wide_n ? (Rows / 16) : ((narrow || split_first) ? 1 : 2);
    unsigned row = t / 4, strip = t % 4;
    const bool active_wave = !(split_first && Rows == 16 && wave >= 4);
    unsigned base = narrow ? 0
                  : split_first ? (Rows == 16 ? 0 : (wave / 4) * 16)
                  : wide_n ? (Rows == 16 ? 0 : Rows == 32 ? (wave / 4) * 16 : (wave / 2) * 16)
                  : (wave / 2) * 16;
    unsigned bc = narrow ? wave * 16
                : split_first ? (Rows == 16 ? wave * 16 : (wave % 4) * 16)
                : wide_n ? (Rows == 16 ? wave * 16 : Rows == 32 ? (wave % 4) * 32 : (wave % 2) * 64)
                : (wave % 2) * 32;
    unsigned col = start + bc;
    unsigned n = First ? p.hidden : p.k;
    unsigned blocks = (First ? p.k : p.hidden) / 32;
    const auto *input = First ? s.out : s.mid;
    const auto *scales = First ? reinterpret_cast<float *>(s.out + size_t(p.m) * p.k) : s.mid_scale;
    if constexpr (First && Shared) scales += size_t(p.m) * p.k / 32;
    // The activation row source depends on the tile; load_activations
    // resolves it for one chain entry.
    constexpr unsigned projections = First ? 2 : 1;
    constexpr unsigned loaders = !Shared && Layout == Panel::compact_bk64 ? 2 : 4;
    constexpr unsigned depth = WeightPanel<Shared, loaders>::depth;
    constexpr unsigned workers = grouped_threads<Rows, Layout>;
    constexpr unsigned loads = (bn * loaders + workers - 1) / workers;
    unsigned weight_row = t / loaders;
    struct ActTile {
        BfTile<Rows> data;
        float scale[2][Rows / 2];
        unsigned padding[Layout == Panel::padded ? 8 : 1];
    };
    using A = ActTile;
    using W = std::conditional_t<Layout == Panel::padded, Tile<bn>, CompactTile<bn, loaders>>;
    // Routed BM64 cannot hold two depth-4 weight planes in three resident
    // groups (128 KiB WGP LDS). Reuse one panel for W1 then W3 behind
    // barriers that retire every read before the next write.
    constexpr bool phased_weights = First && !Shared && Layout == Panel::padded && Rows == 64;
    static_assert(!phased_weights || (columns == 2 && depth == 4 && projections == 2));
    constexpr unsigned planes = phased_weights ? 1 : projections;
    __shared__ A a[depth];
    __shared__ W weights[planes][depth];
    Acc result[Chain][projections][columns]{};
    WeightLoad next_w[projections][loads];
    auto fetch_plane = [&](unsigned q, unsigned z) {
        if constexpr (workers > bn * loaders)
            if (t >= bn * loaders) return;
        auto matrix = q ? w.w3 : (First ? w.w1 : w.w2);
#pragma unroll
        for (unsigned i = 0; i < loads; ++i)
            next_w[q][i] = fetch_weight<Shared, loaders>(
                matrix, start + weight_row + i * (workers / loaders), n, blocks, z);
    };
    auto fetch_panel = [&](unsigned z) {
#pragma unroll
        for (unsigned q = 0; q < projections; ++q) fetch_plane(q, z);
    };
    auto stage_plane = [&](unsigned q, unsigned plane, unsigned z) {
        if (workers <= bn * loaders || t < bn * loaders) {
#pragma unroll
            for (unsigned i = 0; i < loads; ++i) {
                unsigned c = weight_row + i * (workers / loaders);
                auto v = next_w[q][i];
                if constexpr (requires { w.w1.scales.codes; }) {
                    auto &matrix = q ? w.w3 : (First ? w.w1 : w.w2);
                    unsigned b = z + WeightPanel<false, loaders>(t).block;
                    size_t index = size_t(start + c) * blocks + b;
                    if (start + c < n && b < blocks)
                        v.code = unpack_scale2(matrix.scales, index, v.code);
                }
                stage_weight<Shared, !Shared>(weights[plane], c, v, err);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto stage_activations = [&](const Eight *next_x, const float *next_scale) {
        if (row < Rows) {
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                a[b].data.put_strip(row, strip, next_x[b]);
                if (!strip) a[b].scale[row & 1][row >> 1] = next_scale[b];
            }
        }
    };
    auto load_activations = [&](const ExpertTile &tile, unsigned z, Eight *next_x,
                                float *next_scale) {
        size_t src = tile.begin + row;
        if constexpr (First && !Shared) {
            if (row < tile.rows) src = (tile.begin + row) / 6;
        } else if constexpr (!First && Shared)
            src += 6 * p.m;
#pragma unroll
        for (unsigned b = 0; b < depth; ++b) {
            bool valid = row < tile.rows && z + b < blocks;
            size_t i = src * blocks + z + b;
            next_x[b] = valid ? load<Eight>(input + i * 32 + 8 * strip) : Eight{};
            next_scale[b] = valid ? scales[i] : 0.f;
        }
    };
    // One body per (K step, tile). The next panel is fetched on the last tile
    // of the chain, after every earlier tile has staged this step's weights.
    auto tile_body = [&]<unsigned C>(unsigned z) {
        // Issue activation loads while finishing the previous tile, then
        // decode the prefetched weights before consuming the activations.
        Eight next_x[depth];
        float next_scale[depth];
        load_activations(chain[C], z, next_x, next_scale);
        if (z || C) sync_lds();
        if constexpr (phased_weights) {
            auto phase = [&]<unsigned Q>() {
                stage_plane(Q, 0, z);
                if constexpr (!Q) stage_activations(next_x, next_scale);
                sync_lds();
                if (C + 1 == length && z + depth < blocks) fetch_plane(Q, z + depth);
                if (active_wave && base < chain[C].rows && col < n) {
#pragma unroll
                    for (unsigned b = 0; b < depth; ++b) {
                        if (z + b >= blocks) break;
                        auto lo = a[b].data.get(base + lane, 0);
                        auto hi = a[b].data.get(base + lane, 1);
                        const float *sp = &a[b].scale[half][base >> 1];
                        float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
                        Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
                        grouped_columns2<Shared>(result[C][Q][0], result[C][Q][1], lo, hi, sx,
                                                 weights[0][b], bc + lane, bc + 16 + lane, b);
                    }
                }
            };
            phase.template operator()<0>();
            sync_lds(); // retire every W1 read before W3 reuses the panel
            phase.template operator()<1>();
        } else {
#pragma unroll
            for (unsigned q = 0; q < projections; ++q) stage_plane(q, q, z);
            stage_activations(next_x, next_scale);
            sync_lds();
            if (C + 1 == length && z + depth < blocks) fetch_panel(z + depth);
            if (!active_wave || base >= chain[C].rows || col >= n) return;
#pragma unroll
            for (unsigned b = 0; b < depth; ++b) {
                if (z + b >= blocks) break;
                auto lo = a[b].data.get(base + lane, 0);
                auto hi = a[b].data.get(base + lane, 1);
                const float *sp = &a[b].scale[half][base >> 1];
                float4 s_lo = load<float4>(sp), s_hi = load<float4>(sp + 4);
                Acc sx{s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
                if constexpr (columns == 2) {
#pragma unroll
                    for (unsigned q = 0; q < projections; ++q)
                        grouped_columns2<Shared>(result[C][q][0], result[C][q][1], lo, hi, sx,
                                                 weights[q][b], bc + lane, bc + 16 + lane, b);
                } else {
#pragma unroll
                    for (unsigned q = 0; q < projections; ++q)
#pragma unroll
                        for (unsigned j = 0; j < columns; ++j) {
                            if constexpr (wide_n && columns == 4)
                                if (j == 2) __builtin_amdgcn_sched_barrier(0);
                            grouped_dot<Shared>(result[C][q][j], lo, hi, sx, weights[q][b],
                                                bc + 16 * j + lane, b);
                        }
                }
            }
        }
    };
    fetch_panel(0);
    for (unsigned z = 0; z < blocks; z += depth) chain_visit<0, Chain>(length, tile_body, z);
    if constexpr (narrow || split_first) {
        // Adjacent waves own 16 columns each and agree on one activation
        // scale per 32 columns, even on a short final tile.
        __shared__ float peaks[workers / 32][16];
        auto narrow_epilogue = [&]<unsigned C>() {
        // A chained tile reuses the peak buffer behind a barrier.
        if (C) sync_lds();
        const ExpertTile &tile = chain[C];
        Acc mid{};
        if (active_wave) {
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                unsigned r_local = 2 * d + half;
                unsigned r = base + r_local;
                if (r >= tile.rows || col >= n) continue;
                unsigned job = p.jobs[tile.begin + r];
                if constexpr (First) {
                    mid[d] = finish_hidden(result[C][0][0][d], result[C][1][0][d], p.routes[job], err);
                    if (!isfinite(mid[d])) reject(err);
                    float high = maximum<16>(fabsf(mid[d]));
                    if (!lane) peaks[wave][r_local] = high;
                } else
                    store(s.out, HM_BF16, size_t(job) * n + col + lane, result[C][0][0][d], err);
            }
        }
        if constexpr (First) {
            sync_lds();
            if (active_wave) {
#pragma unroll
                for (unsigned d = 0; d < 8; ++d) {
                    unsigned r_local = 2 * d + half;
                    unsigned r = base + r_local;
                    if (r >= tile.rows || col >= n) continue;
                    float peak = fmaxf(peaks[wave][r_local], peaks[wave ^ 1][r_local]);
                    float sc = activation_scale(fmaxf(peak, 1.e-4f));
                    size_t i = size_t(tile.begin + r) * n + col;
                    if (!(wave % 2) && !lane) (trace_mid_scale(i / 32), s.mid_scale[i / 32]) = mx_group_scale(sc);
                    (trace_mid(i + lane), s.mid[i + lane]) = round_e4m3(mid[d] * inverse_activation_scale(sc));
                }
            }
        }
        };
        chain_visit<0, Chain>(length, narrow_epilogue);
    } else {
        if (col >= n) return;
        auto epilogue = [&]<unsigned C>() {
        const ExpertTile &tile = chain[C];
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) {
            unsigned r = base + 2 * d + half;
            __builtin_amdgcn_sched_barrier(0);
            if (r >= tile.rows) continue;
            unsigned pos = tile.begin + r;
            if constexpr (First) {
                float route = Shared ? 1.f : p.routes[p.jobs[pos]];
                float lo = finish_hidden(result[C][0][0][d], result[C][1][0][d], route, err);
                float hi = finish_hidden(result[C][0][1][d], result[C][1][1][d], route, err);
                if (!isfinite(lo) || !isfinite(hi)) reject(err);
                float peak = maximum<16>(fmaxf(fabsf(lo), fabsf(hi)));
                float sc = activation_scale(fmaxf(peak, 1.e-4f));
                size_t i = size_t(pos + (Shared ? 6 * p.m : 0)) * p.hidden + col;
                if (!lane) (trace_mid_scale(i / 32), s.mid_scale[i / 32]) = Shared ? sc : mx_group_scale(sc);
                (trace_mid(i + lane), s.mid[i + lane]) = round_e4m3(lo * inverse_activation_scale(sc));
                (trace_mid(i + lane + 16), s.mid[i + lane + 16]) = round_e4m3(hi * inverse_activation_scale(sc));
            } else if constexpr (Shared) {
                size_t i = size_t(pos) * p.k + col + lane;
                unsigned order = s.order[pos];
#pragma unroll
                for (unsigned j = 0; j < columns; ++j) {
                    if (col + 16 * j + lane >= n) continue;
                    float sum = 0;
#pragma unroll
                    for (unsigned e = 0; e < 6; ++e) {
                        size_t src_i =
                            size_t(6 * pos + ((order >> (3 * e)) & 7)) * p.k + col + 16 * j + lane;
                        sum += expand(s.out[src_i]);
                    }
                    float v = expand(bf16(result[C][0][j][d]));
                    if (!isfinite(v)) reject(err);
                    store(p.y, HM_FP32, i + 16 * j, sum + v, err);
                }
            } else {
                size_t row_base = size_t(p.jobs[pos]) * p.k + col + lane;
#pragma unroll
                for (unsigned j = 0; j < columns; ++j)
                    if (col + 16 * j + lane < n)
                        store(s.out, HM_BF16, row_base + 16 * j, result[C][0][j][d], err);
            }
        }
        };
        chain_visit<0, Chain>(length, epilogue);
    }
}
template <bool First, bool Shared, unsigned Rows, Panel Layout, unsigned Chain = 1>
__global__ __launch_bounds__((grouped_threads<Rows, Layout>))
void grouped_project(auto p, unsigned *err) {
    GroupedScratch s(p);
    unsigned count = *s.count;
    if (!count) return;
    constexpr unsigned bn = grouped_bn<First, Shared, Rows, Layout>;
    if constexpr (Shared || Layout == Panel::padded) {
        if constexpr (Shared) {
            unsigned total = (p.m + Rows - 1) / Rows;
            if (blockIdx.y * Chain < total)
                grouped_tile<First, true, Rows, Layout, Chain>(p, err, blockIdx.y * Chain,
                                                              bn * blockIdx.x, total);
        } else {
            // Only a chain head claims its expert's tiles; the rest retire.
            if (blockIdx.y < count && s.tiles[blockIdx.y].head == blockIdx.y)
                grouped_tile<First, false, Rows, Layout, Chain>(p, err, blockIdx.y,
                                                               bn * blockIdx.x, count);
        }
    } else {
        // One reservation per whole CTA, including the column index.
        // Publishing the reservation also protects reuse of the LDS panel.
        __shared__ unsigned next;
        unsigned cols = ((First ? p.hidden : p.k) + bn - 1) / bn;
        for (unsigned task = blockIdx.x; task < count * cols; task = next) {
            auto item = grouped_task(task, cols);
            grouped_tile<First, false, Rows, Layout>(p, err, item.row, bn * item.col, count);
            if (!threadIdx.x) next = gridDim.x + atomicAdd(s.cursor(First), 1u);
            sync_lds();
        }
    }
}

