// fixture.hpp - shared deterministic fixtures for tests.cpp and cost_main.cpp.
#pragma once

#include "tail.hpp"

#include <vector>

namespace osgt {

// Small enough to run fast, large enough to exercise every code path.
inline Geometry small_geometry() {
    Geometry g;
    g.hidden = 640;
    g.vocab = 12288;
    g.tail_inter = 192;
    g.block = 8;
    g.slots = 4;
    g.k_cand = 256;
    return g;
}

// Real kHidden and k_cand so the transport mode flips are exercised, with a
// small vocabulary so the run stays cheap.
inline Geometry modeflip_geometry() {
    Geometry g;
    g.hidden = 5120;
    g.vocab = 12288;
    g.tail_inter = 192;
    g.block = 8;
    g.slots = 4;
    g.k_cand = 1024;
    return g;
}

inline Geometry production_geometry() {
    Geometry g;  // kHidden 5120, kVocab 129280, kDspine2TailInter 5120, block 8,
                 // kDspine2Slots 16, kDspine2Pass1TopK 1024
    return g;
}

inline TailState make_state(const Geometry &g, uint32_t bs, const std::vector<uint8_t> &tk,
                            uint64_t seed, double min_cum) {
    TailState s;
    s.g = g;
    s.bs = bs;
    s.owner_rank = 0;
    s.model_version = 1;
    s.epoch = 1;
    s.tail_scale1 = 0.1f;
    s.min_cum_prob = min_cum;
    s.target_k = tk;
    s.cand_ids.assign(size_t(bs) * g.block * g.k_cand, 0u);
    for (size_t row = 0; row < size_t(bs) * g.block; ++row) {
        for (uint32_t c = 0; c < g.k_cand; ++c) {
            uint64_t x = seed ^ (uint64_t(row) << 32) ^ uint64_t(c);
            x ^= x >> 29;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 32;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 29;
            s.cand_ids[row * g.k_cand + c] = uint32_t(x % g.vocab);
        }
        // sentinel ids, exactly as dspine2_merge_topk fills unused slots
        if (row % 3u == 0u) {
            s.cand_ids[row * g.k_cand + g.k_cand - 1u] = 0xffffffffu;
            s.cand_ids[row * g.k_cand + g.k_cand - 2u] = g.vocab;
        }
    }
    s.prev_tok.assign(bs, 0u);
    for (uint32_t b = 0; b < bs; ++b) s.prev_tok[b] = uint32_t((seed + b * 7919u) % g.vocab);
    s.h_base.assign(size_t(bs) * g.block * g.hidden, 0u);
    for (size_t i = 0; i < s.h_base.size(); ++i)
        s.h_base[i] = f32_to_bf16_rne(model_w(7, seed, uint32_t(i % g.hidden)), Mut{});
    s.tail_rms.assign(size_t(bs) * (g.block - 1u), 0.f);
    for (size_t i = 0; i < s.tail_rms.size(); ++i)
        s.tail_rms[i] = 0.5f + 0.25f * float((i * 37u) % 11u) / 11.f;
    return s;
}

inline std::vector<Replica> make_replicas(const TailState &s, uint32_t epoch, uint64_t version) {
    std::vector<Replica> r(3);
    uint32_t rows[3], off[3];
    split32_extents(s.g.vocab, rows);
    for (uint32_t i = 0; i < 3; ++i) {
        off[i] = split32_offset(s.g.vocab, i);
        r[i].rank = i;
        r[i].epoch = epoch;
        r[i].digest = shard_digest(i, rows[i], off[i], s.g.hidden, version);
    }
    return r;
}

inline bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_bits(a[i]) != f32_bits(b[i])) return false;
    return true;
}

// transport/tests/test_transport.cpp:809-817 - the source's own reference.
inline float ordered_add(float a, float b) {
    if ((f32_bits(a) & 0x7fffffffu) > 0x7f800000u) return bits_f32(f32_bits(a) | 0x00400000u);
    return a + b;
}

}  // namespace osgt
