#pragma once
#include "attention_tile.hpp"

namespace {
using namespace hm;

// Recompute phase-local addresses. Keeping every LDS offset live across
// the full key loop competes with the two complete sets of Q fragments.
__device__ __forceinline__ unsigned phase_thread() {
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}

// Four waves split the channel depth of each 16-key group. At prefill
// sizes, both sets of queries reuse the key registers and value transpose.
// Eight waves per SIMD cap register use at 192 per lane on gfx1151.
// V2 improvements (strictly 0-ULP bit-exact):
//   - Scalar-uniform shared/tile/head descriptors via readfirstlane (frees VGPRs).
//   - Direct part-0 value staging during QK (eliminates transpose(0) and shrinks first_k by 4 KiB).
//   - Pre-materialized kv[1] peer before fetch(2) (eliminates vmcnt(0) stall on fetch(2)).
//   - Batched QK LDS reduction and PV ds_load_b32 bursts (removes serial lgkmcnt(0) stalls).
template <bool Direct>
__global__ __launch_bounds__(512, 8) void attention_prefill(hm_attention p, unsigned *err) {
    using Acc = float __attribute__((ext_vector_type(8)));
    constexpr unsigned Packs = 2, Keys = 16, heads = 16 * Packs;
    unsigned r = blockIdx.y, first = heads * blockIdx.x, t = threadIdx.x;
    unsigned wave = t / 32, lane = t % 32, l = t % 16, half = lane / 16;
    // Both blocks of a row pair must make the same decision. A shared
    // cache alone says nothing about the order of the selected keys.
    __shared__ int equal[16];
    int same = __all(same_attention_keys(p, r, t, 512));
    if (!lane) equal[wave] = same;
    sync_lds();
    bool shared = __builtin_amdgcn_readfirstlane(__all(equal[l])) != 0;

    // Rotate Q in these two slots before reuse. The first then holds
    // both score planes while the other accepts the first 16 values directly during QK.
    union Tile {
        float partial[2][heads][65];
        hm_bf16 values[Keys][520];
    };
    static_assert(sizeof(Tile::values) == sizeof(Tile::partial));
    __shared__ Tile buffer[2];
    // Waves 0..3 (key < 16) write kv[0..3] straight into buffer[1].values during QK,
    // so only waves 4..15 (384 threads) spill kv[0] into first_k (saves 4,096 B LDS).
    using Strips = BfTile<16>::Halves;
    __shared__ BfTile<16>::Strip first_k[2][384];
    __shared__ float last[heads][65];
    __shared__ float rescale[heads], denom[heads], peak[heads];
    __shared__ __align__(16) hm_bf16 prob[heads][64];
    __shared__ TilePosition saved_tile[Packs];
    const auto *cache = p.kv ? p.kv : p.gather + size_t(r) * p.width * 512;
    TilePosition tile[Packs];
    float sine, cosine;
#pragma unroll
    for (unsigned g = 0; g < Packs; ++g) {
        tile[g] = attention_group(r, first, g, shared);
        if (!t) saved_tile[g] = tile[g];
        if (p.positions[tile[g].row] >= HM_CONTEXT_MAX) {
            if (!t) reject(err, HM_INVALID_ARGUMENT);
            return;
        }
        size_t head = size_t(tile[g].row) * p.heads + tile[g].col;
        BfFragment data{};
        if (tile[g].col + wave < p.heads)
            __builtin_memcpy(&data, p.q + (head + wave) * 512 + 16 * lane, sizeof(data));
        __builtin_memcpy(&buffer[g].values[wave][16 * lane], &data, sizeof(data));
    }
    sync_lds();
#pragma unroll
    for (unsigned g = 0; g < Packs; ++g) {
        unsigned qh = 16 * g + wave, d = 448 + lane * 2;
        sincosf(float(p.positions[tile[g].row]) * frequency(p.layer, lane), &sine, &cosine);
        auto *q = buffer[g].values[wave];
        float2 pair = rotate({expand(q[d]), expand(q[d + 1])}, sine, cosine);
        q[d] = bf16(pair.x);
        q[d + 1] = bf16(pair.y);
        if (!lane) {
            peak[qh] = -INFINITY;
            denom[qh] = 0;
        }
    }
    sync_lds();
    BfFragment query[Packs][4];
#pragma unroll
    for (unsigned g = 0; g < Packs; ++g)
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            __builtin_memcpy(&query[g][i], &buffer[g].values[l][attention_slice(wave, half, i)],
                             sizeof(BfFragment));
    sync_lds();
    Acc acc[Packs][2]{};
    for (unsigned start = 0; start < p.width; start += 64) {
        unsigned t = phase_thread(), wave = t / 32, half = t / 16 % 2;
        unsigned key = (wave / 4) * 16 + t % 16, channel = (wave % 4) * 128;
        unsigned i = start + key;
        int id = i < p.width ? visible(p, r, i, err) : -1;
        int k = !p.kv && id >= 0 ? int(i) : id;
        BfFragment kv[4]{};
        auto fetch = [&](unsigned first_frag) {
            if (k < 0) return;
#pragma unroll
            for (unsigned j = first_frag; j < first_frag + 2; ++j) {
                unsigned c = channel + 32 * j + 16 * half;
                if constexpr (Direct) {
                    if (k >= HM_DIRECT_GROUP) {
                        decode_latent_into(kv[j], direct_latent(p, k), c, err);
                        continue;
                    }
                }
                __builtin_memcpy(&kv[j], cache + size_t(k) * 512 + c, sizeof(BfFragment));
            }
        };
        fetch(0);
        Acc dot[Packs]{};
        auto product = [&](unsigned idx) {
            BfFragment other = other_half(kv[idx]);
#pragma unroll
            for (unsigned g = 0; g < Packs; ++g) {
                BfFragment q = query[g][idx], peer = other_half(q);
                dot[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    half ? peer : q, half ? other : kv[idx], dot[g]);
                asm volatile("" : "+v"(dot[g]) : : "memory");
                dot[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    half ? q : peer, half ? kv[idx] : other, dot[g]);
                asm volatile("" : "+v"(dot[g]) : : "memory");
            }
        };
        auto store_part0 = [&](unsigned idx) {
            unsigned pt = phase_thread(), pw = pt / 32;
            if (pw < 4) {
                unsigned pk = pt % 16, pc = pw * 128, ph = (pt / 16) % 2;
                __builtin_memcpy(buffer[1].values[pk] + pc + 32 * idx + 16 * ph,
                                 &kv[idx], sizeof(BfFragment));
            }
        };
        // Add the rotated channels last. Summing them into a small partial
        // before the other 448 channels can flip the rounded probability.
        product(0);
        {
            unsigned pt = phase_thread();
            if (pt < 128) {
                unsigned pk = pt % 16, pc = (pt / 32) * 128, ph = (pt / 16) % 2;
                __builtin_memcpy(buffer[1].values[pk] + pc + 16 * ph, &kv[0], sizeof(BfFragment));
            } else {
                // Retire the first K fragment for waves 4..15 before loading kv[2..3].
                auto first_pair = __builtin_bit_cast(Strips, kv[0]);
                first_k[0][pt - 128] = first_pair.lo;
                first_k[1][pt - 128] = first_pair.hi;
            }
        }
        // Resolve kv[1]'s vmcnt BEFORE conditional fetch(2) (0 extra VGPRs) so
        // fetch(2) overlaps cleanly with product(1) instead of stalling on vmcnt(0).
        asm volatile("" : "+v"(kv[1]) : : "memory");
        fetch(2);
        product(1);
        store_part0(1);
        if (wave % 4 != 3) {
            product(2);
            store_part0(2);
            product(3);
            store_part0(3);
#pragma unroll
            for (unsigned j = 0; j < 8 * Packs; ++j)
                (wave % 4 == 2 ? last : buffer[0].partial[wave % 4])[2 * j + half][key] =
                    dot[j / 8][j % 8];
        }
        sync_lds();
        if (wave % 4 == 3) {
#pragma unroll
            for (unsigned blk = 0; blk < 8; ++blk) {
                float p0[2], p1[2], p2[2];
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    unsigned h = 2u * (2u * blk + j) + half;
                    p0[j] = buffer[0].partial[0][h][key];
                    p1[j] = buffer[0].partial[1][h][key];
                    p2[j] = last[h][key];
                }
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    unsigned idx = 2u * blk + j;
                    float sum = p0[j] + p1[j];
                    dot[idx / 8][idx % 8] += sum + p2[j];
                }
            }
            product(2);
            store_part0(2);
            product(3);
            store_part0(3);
            bool invalid = false;
#pragma unroll
            for (unsigned j = 0; j < 8 * Packs; ++j) {
                float v = dot[j / 8][j % 8];
                invalid |= !isfinite(v);
                buffer[0].partial[0][2 * j + half][key] = k < 0 ? -INFINITY : v;
            }
            if (k >= 0 && invalid) reject(err);
        }
        sync_lds();
        unsigned st = phase_thread(), lane = st % 32;
#pragma unroll
        for (unsigned g = 0; g < Packs; ++g) {
            unsigned h = 16 * g + st / 32;
            auto score = [&](unsigned j) { return buffer[0].partial[0][h][j] / sqrtf(512.f); };
            float a = score(lane), b = score(lane + 32), old = peak[h];
            float high = fmaxf(old, maximum<32>(fmaxf(a, b)));
            bool empty = high == -INFINITY;
            float change = empty ? 1.f : expf(old - high);
            a = empty ? 0.f : expf(a - high);
            b = empty ? 0.f : expf(b - high);
            prob[h][attention_probability(h, lane)] = bf16(a);
            prob[h][attention_probability(h, lane + 32)] = bf16(b);
            last[h][lane] = a;
            last[h][lane + 32] = b;
            if (!lane) {
                peak[h] = high;
                rescale[h] = change;
            }
        }
        if (st >= 128) kv[0] = __builtin_bit_cast(BfFragment, (Strips{first_k[0][st - 128], first_k[1][st - 128]}));
        auto transpose = [&](unsigned part) {
            if (key / Keys != part) return;
            auto *v = buffer[(part + 1) % 2].values[key % Keys];
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                __builtin_memcpy(v + channel + 32 * j + 16 * half, &kv[j], sizeof(BfFragment));
        };
        // Part 0 is already published in buffer[1].values before the QK barrier.
        sync_lds();
        // Use one lane per head for the reference's ordered FP32 sum.
        // The other waves can start preparing the value fragments.
        if (st < heads) denom[st] = attention_denom(denom[st], rescale[st], last[st]);
#pragma unroll
        for (unsigned j = 0; j < 8 * Packs; ++j) {
            float factor = rescale[2 * j + half];
            acc[j / 8][0][j % 8] *= factor;
            acc[j / 8][1][j % 8] *= factor;
        }
#pragma unroll 2
        for (unsigned part = 0; part < 64 / Keys; ++part) {
            // Concurrent readers and writers always use different slots.
            if (part + 1 < 64 / Keys) transpose(part + 1);
            auto &values = buffer[(part + 1) % 2].values;
            unsigned vt = phase_thread(), l = vt % 16;
            // Issue all 16 ds_load_b32 together before permuting channels in-place.
            unsigned even[8], odd[8];
            unsigned col = 32 * (vt / 32) + 2 * l;
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                __builtin_memcpy(&even[d], &values[2 * d][col], sizeof(unsigned));
                __builtin_memcpy(&odd[d], &values[2 * d + 1][col], sizeof(unsigned));
            }
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                auto channels = attention_channels(even[d], odd[d]);
                even[d] = channels.lo;
                odd[d] = channels.hi;
            }
            // Stream one probability pack at a time (saves 8 VGPRs vs holding both live).
#pragma unroll
            for (unsigned g = 0; g < Packs; ++g) {
                unsigned h = 16 * g + l;
                BfTile<16>::Halves strips;
                __builtin_memcpy(&strips.lo, &prob[h][attention_probability(h, Keys * part)], 16);
                __builtin_memcpy(&strips.hi, &prob[h][attention_probability(h, Keys * part + 8)], 16);
                BfFragment weight = __builtin_bit_cast(BfFragment, strips);
                acc[g][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    weight, __builtin_bit_cast(BfFragment, even), acc[g][0]);
                acc[g][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    weight, __builtin_bit_cast(BfFragment, odd), acc[g][1]);
                asm volatile("" : "+v"(acc[g][0]), "+v"(acc[g][1]) : : "memory");
            }
            sync_lds();
        }
    }
    // Each half-wave holds all 32 channels of one output scale group.
    t = phase_thread();
    wave = t / 32;
    l = t % 16;
    half = t / 16 % 2;
#pragma unroll
    for (unsigned g = 0; g < Packs; ++g) {
        TilePosition tg = saved_tile[g];
        if (wave >= 14)
            sincosf(float(p.positions[tg.row]) * frequency(p.layer, (wave - 14) * 16 + l),
                    &sine, &cosine);
        for (unsigned i = 0; i < 8; ++i) {
            unsigned local = 2 * i + half, h = 16 * g + local;
            if (tg.col + local >= p.heads) continue;
            float sink = p.sink[tg.col + local];
            if (!isfinite(sink)) reject(err);
            float x = 0, y = 0;
            if (denom[h] != 0) {
                float delta = sink - peak[h];
                bool dominant = delta > 80.f;
                float s = dominant ? expf(-.5f * delta) : 1.f;
                float div = dominant ? fmaf(denom[h] * s, s, 1.f) : denom[h] + expf(delta);
                x = expand(bf16((acc[g][0][i] * s) * s / div));
                y = expand(bf16((acc[g][1][i] * s) * s / div));
            }
            float2 out{x, y};
            if (wave >= 14) out = rotate(out, -sine, cosine);
            if (!isfinite(out.x) || !isfinite(out.y)) reject(err);
            auto *dst = p.output + (size_t(tg.row) * p.heads + tg.col + local) * HM_WINDOW_BYTES;
            float high = maximum<16>(fmaxf(fabsf(out.x), fabsf(out.y)));
            uint8_t code = ceil_scale(fmaxf(high, 1.e-4f) / 448.f);
            if (!l) dst[512 + wave] = code;
            dst[32 * wave + 2 * l] = encode8(out.x / scale(code));
            dst[32 * wave + 2 * l + 1] = encode8(out.y / scale(code));
        }
    }
}

} // namespace
