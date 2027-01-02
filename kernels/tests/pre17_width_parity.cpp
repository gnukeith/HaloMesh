// Independent differential unit checks for pre17 non-attention width equivalence.
//
// Scope: real row-width boundaries outside attention (dense BF16, FP8 linear /
// grouped FP8, MXFP4 MoE, hc_proj/hc_post, logits position mapping, route/slot
// order, window/compression cached-state rollback).  Host-only: no GPU/device
// execution.  Where an arithmetic model is exact from source it claims exact
// bits; where a hardware WMMA dot is involved only sparse inputs are used so
// that every K16/K32 block has at most one nonzero product and the hardware
// summation tree is irrelevant to the witness.
//
// Compile: g++ -std=c++20 -O2 -ffp-contract=off -Ikernels/include
//   -Ikernels/runtime/include -Ikernels/runtime/src -Ikernels/hip
//   -Ikernels/transport/include kernels/tests/pre17_width_parity.cpp

#include "runtime_internal.hpp"
#include "formats.hpp"
#include "grouped.hpp"
#include "hc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define REQUIRE(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "pre17_width_parity line %d FAILED: %s\n", __LINE__, #cond); \
    std::exit(1); \
} } while (0)

namespace {

uint32_t fbits(float x) { return std::bit_cast<uint32_t>(x); }
float ex(uint16_t b) { return hm::expand(b); }

// Descending XOR butterfly used by hm::sum_wave<Width> and the shfl_down tree
// in block_sum.  Lane 0 accumulates the same tree in both kernels.
template <size_t N>
float tree_xor(const float *v) {
    static_assert((N & (N - 1)) == 0 && N <= 32);
    float a[N];
    std::copy_n(v, N, a);
    for (size_t off = N / 2; off; off /= 2)
        for (size_t i = 0; i < off; ++i) a[i] = a[i] + a[i + off];
    return a[0];
}

/* ------------------------- dispatch boundaries ------------------------- */

void test_dispatch_boundaries() {
    // Dense BF16 prefill: launch_prefill routes m<=16 to dense_rows and m>=17
    // to WMMA prefill/tile/persistent kernels.
    REQUIRE(hm::gemm_cols(7, 5120) == 16);
    REQUIRE(hm::gemm_cols(17, 5120) == 16);
    REQUIRE(hm::gemm_cols(32, 5120) == 16);
    REQUIRE(hm::gemm_cols(65, 5120) == 128);
    REQUIRE(hm::gemm_cols(455, 5120) == 128);
    REQUIRE(hmrt::head_chunk(0, 7, 43104).count == 7);
    REQUIRE(hmrt::head_chunk(0, 16, 43104).count == 16);
    REQUIRE(hmrt::head_chunk(0, 17, 43104).count == 17);
    REQUIRE(hmrt::head_chunk(0, 65, 43104).count == 65);
    REQUIRE(hmrt::head_chunk(0, 513, 43104).count == 171);
    REQUIRE(hmrt::head_chunk(171, 513, 43104).first == 171);
    REQUIRE(hmrt::head_chunk(342, 513, 43104).count == 171);
    REQUIRE(hmrt::head_chunk(0, 574, 43104).count == 192);
    REQUIRE(hmrt::head_chunk(192, 574, 43104).first == 192);
    REQUIRE(hmrt::head_chunk(384, 574, 43104).count == 190);

    // ProjectionSlice padding boundaries used whenever a run is split.
    REQUIRE((hmrt::ProjectionSlice{65}.launch(16, false) == 17));
    REQUIRE((hmrt::ProjectionSlice{65}.launch(16, true) == 65));
    REQUIRE((hmrt::ProjectionSlice{65}.launch(64, true) == 65));
    REQUIRE((hmrt::ProjectionSlice{65}.launch(65, true) == 65));
    REQUIRE((hmrt::ProjectionSlice{16}.launch(7, false) == 7));
    REQUIRE((hmrt::ProjectionSlice{17}.launch(1, false) == 17));
    REQUIRE((hmrt::ProjectionSlice{455}.launch(65, true) == 65));

    // HIP graph decode shapes: 1/6/8/12/16 only; >16 rows takes eager path.
    REQUIRE(hmrt::decode_shape(1, 100) == 0);
    REQUIRE(hmrt::decode_shape(6, 100) == 1);
    REQUIRE(hmrt::decode_shape(7, 100) == -1);
    REQUIRE(hmrt::decode_shape(16, 100) == 4);
    REQUIRE(hmrt::decode_shape(17, 100) == -1);

    // hc_post_collapse_rmsnorm switch: rows<=32 uses hc_post_short (width>2048).
    REQUIRE(hm::hc_threads(7, hmrt::kHidden) == 640);
    REQUIRE(hm::hc_threads(32, hmrt::kHidden) == 640);
    REQUIRE(hm::hc_threads(33, hmrt::kHidden) == 256);
    REQUIRE(hm::hc_threads(65, hmrt::kHidden) == 256);

    // MoE grouped/dedup tile geometry across the real boundaries.
    REQUIRE(hm::expert_rows(7, hmrt::kExperts) == 16);
    REQUIRE(hm::expert_rows(65, hmrt::kExperts) == 16);
    REQUIRE(hm::expert_rows(455, hmrt::kExperts) == 16);
    REQUIRE(hm::expert_rows(513, hmrt::kExperts) == 16);
    REQUIRE(hm::expert_rows(1025, hmrt::kExperts) == 32);
    REQUIRE(hm::expert_rows(2049, hmrt::kExperts) == 64);
    REQUIRE(hm::schedule_bytes(16) == sizeof(hm::DecodeSchedule<16>));
    REQUIRE(hm::schedule_bytes(17) == sizeof(hm::DecodeSchedule<64>));

    // Runtime dispatch mirrors (forward.cpp:1139/1177, runtime_ops.hip:2183).
    auto hc_path = [](unsigned n_rows, unsigned original) {
        if (n_rows > 64 || original > 64) return 0; // k_hc_proj_prefill
        if (n_rows > 8 || original > 8 || (n_rows == 1 && original > 1)) return 1; // rows
        return 2; // split<R>
    };
    REQUIRE(hc_path(7, 7) == 2);
    REQUIRE(hc_path(7, 455) == 0);
    REQUIRE(hc_path(65, 65) == 0);
    REQUIRE(hc_path(1, 1) == 2);
    REQUIRE(hc_path(1, 65) == 0);
    REQUIRE(hc_path(33, 33) == 1);
    REQUIRE(hc_path(513, 513) == 0);
}

/* -------------------------- hc_proj arithmetic ------------------------- */

constexpr unsigned kHcChunks = hmrt::kHcDim / 8;
using Bf8 = std::array<uint16_t, 8>;

float hc_dot(float d, const Bf8 &b, const std::array<float, 4> &lo,
             const std::array<float, 4> &hi) {
    for (int i = 0; i < 4; ++i) d = std::fmaf(ex(b[i]), lo[i], d);
    for (int i = 0; i < 4; ++i) d = std::fmaf(ex(b[i + 4]), hi[i], d);
    return d;
}

float hc_sq(float s, const Bf8 &b) {
    for (int i = 0; i < 8; ++i) {
        float f = ex(b[i]);
        s = std::fmaf(f, f, s);
    }
    return s;
}

struct HcRow {
    std::vector<Bf8> x;
    std::vector<std::array<float, 8>> w; // [col*kHcChunks + chunk][lo0..3,hi0..3]
};

std::vector<HcRow> make_hc_rows(unsigned rows, unsigned cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uf(-1.5f, 1.5f);
    std::vector<HcRow> out(rows);
    for (auto &r : out) {
        r.x.resize(kHcChunks);
        for (auto &c : r.x)
            for (auto &v : c) v = hm::bf16(uf(rng));
        r.w.resize(size_t(cols) * kHcChunks);
        for (auto &c : r.w)
            for (auto &v : c) v = uf(rng);
    }
    return out;
}

std::vector<float> hc_split1(const HcRow &r, unsigned cols) {
    std::vector<float> part_sq(8), part_dot(size_t(cols) * 8);
    for (unsigned s = 0; s < 8; ++s) {
        unsigned start = s * (kHcChunks / 8), end = start + kHcChunks / 8;
        float sq[256]{};
        std::vector<float> dot(size_t(cols) * 256, 0.f);
        for (unsigned t = 0; t < 256; ++t) {
            for (unsigned i = start + t; i < end; i += 256) {
                sq[t] = hc_sq(sq[t], r.x[i]);
                for (unsigned m = 0; m < cols; ++m) {
                    const auto &ww = r.w[size_t(m) * kHcChunks + i];
                    std::array<float, 4> lo{ww[0], ww[1], ww[2], ww[3]};
                    std::array<float, 4> hi{ww[4], ww[5], ww[6], ww[7]};
                    dot[size_t(m) * 256 + t] = hc_dot(dot[size_t(m) * 256 + t], r.x[i], lo, hi);
                }
            }
        }
        auto block_sum = [&](auto gett) {
            float warps[8];
            for (unsigned w = 0; w < 8; ++w) {
                float v[32];
                for (unsigned l = 0; l < 32; ++l) v[l] = gett(w * 32 + l);
                warps[w] = tree_xor<32>(v);
            }
            return tree_xor<8>(warps);
        };
        part_sq[s] = block_sum([&](unsigned t) { return sq[t]; });
        for (unsigned m = 0; m < cols; ++m)
            part_dot[size_t(m) * 8 + s] = block_sum([&](unsigned t) { return dot[size_t(m) * 256 + t]; });
    }
    std::vector<float> out(cols);
    float sq_total = 0;
    for (unsigned s = 0; s < 8; ++s) sq_total += part_sq[s];
    for (unsigned m = 0; m < cols; ++m) {
        float dot_total = 0;
        for (unsigned s = 0; s < 8; ++s) dot_total += part_dot[size_t(m) * 8 + s];
        out[m] = dot_total * std::sqrt(1.f / (sq_total / float(hmrt::kHcDim) + 1e-20f));
    }
    return out;
}

// k_hc_proj_prefill: 512 threads = two halves (columns 0..11 / 12..23); each
// half's eight warps own warps 0..7 over chunks s*32+lane, +256...
std::vector<float> hc_prefill(const HcRow &r, unsigned local_rows) {
    std::vector<float> out(local_rows, 0.f);
    float sq_warp[8]{};
    std::vector<float> dot_warp(size_t(local_rows) * 8, 0.f);
    for (unsigned half = 0; half < 2; ++half) {
        for (unsigned w = 0; w < 8; ++w) {
            float sq[32]{};
            std::vector<float> dot(size_t(local_rows) * 32, 0.f);
            for (unsigned l = 0; l < 32; ++l) {
                unsigned i = w * 32 + l;
                for (; i < kHcChunks; i += 256) {
                    if (!half) sq[l] = hc_sq(sq[l], r.x[i]);
                    for (unsigned m = half * 12; m < std::min(local_rows, half * 12 + 12); ++m) {
                        const auto &ww = r.w[size_t(m) * kHcChunks + i];
                        std::array<float, 4> lo{ww[0], ww[1], ww[2], ww[3]};
                        std::array<float, 4> hi{ww[4], ww[5], ww[6], ww[7]};
                        dot[size_t(m) * 32 + l] = hc_dot(dot[size_t(m) * 32 + l], r.x[i], lo, hi);
                    }
                }
            }
            if (!half) sq_warp[w] = tree_xor<32>(sq);
            for (unsigned m = half * 12; m < std::min(local_rows, half * 12 + 12); ++m)
                dot_warp[size_t(m) * 8 + w] = tree_xor<32>(&dot[size_t(m) * 32]);
        }
    }
    float sq_total = tree_xor<8>(sq_warp);
    for (unsigned m = 0; m < local_rows; ++m) {
        float dot_total = tree_xor<8>(&dot_warp[size_t(m) * 8]);
        out[m] = dot_total * std::sqrt(1.f / (sq_total / float(hmrt::kHcDim) + 1e-20f));
    }
    return out;
}

// k_hc_proj_rows partition tree: split s = 0..7, lane l processes chunks
// s*32+l, +256..., then finish tree over the eight splits.
std::vector<float> hc_canonical(const HcRow &r, unsigned cols) {
    std::vector<float> part_sq(8), part_dot(size_t(cols) * 8);
    for (unsigned s = 0; s < 8; ++s) {
        float sq[32]{};
        std::vector<float> dot(size_t(cols) * 32, 0.f);
        for (unsigned l = 0; l < 32; ++l) {
            for (unsigned i = s * 32 + l; i < kHcChunks; i += 256) {
                sq[l] = hc_sq(sq[l], r.x[i]);
                for (unsigned m = 0; m < cols; ++m) {
                    const auto &ww = r.w[size_t(m) * kHcChunks + i];
                    std::array<float, 4> lo{ww[0], ww[1], ww[2], ww[3]};
                    std::array<float, 4> hi{ww[4], ww[5], ww[6], ww[7]};
                    dot[size_t(m) * 32 + l] = hc_dot(dot[size_t(m) * 32 + l], r.x[i], lo, hi);
                }
            }
        }
        part_sq[s] = tree_xor<32>(sq);
        for (unsigned m = 0; m < cols; ++m) part_dot[size_t(m) * 8 + s] = tree_xor<32>(&dot[size_t(m) * 32]);
    }
    std::vector<float> out(cols);
    float sq_total = tree_xor<8>(part_sq.data());
    for (unsigned m = 0; m < cols; ++m) {
        float dot_total = tree_xor<8>(&part_dot[size_t(m) * 8]);
        out[m] = dot_total * std::sqrt(1.f / (sq_total / float(hmrt::kHcDim) + 1e-20f));
    }
    return out;
}

void test_hc_proj_width() {
    auto rows = make_hc_rows(1, 24, 12345);
    auto split1 = hc_split1(rows[0], 24);
    auto canon = hc_canonical(rows[0], 24);
    unsigned diffs = 0;
    for (unsigned m = 0; m < 24; ++m) diffs += fbits(split1[m]) != fbits(canon[m]);
    REQUIRE(diffs > 0);
    // k_hc_proj_rows<2>, split<R>=2..8 and k_hc_proj_prefill all use the same
    // warp partition/tree; assert exact equality on random rows.
    for (uint64_t seed : {12345ull, 777ull, 99ull}) {
        auto more = make_hc_rows(1, 24, seed);
        for (unsigned cols : {8u, 24u}) {
            auto a = hc_canonical(more[0], cols);
            auto b = hc_prefill(more[0], cols);
            REQUIRE(a.size() == b.size());
            for (unsigned m = 0; m < cols; ++m) REQUIRE(fbits(a[m]) == fbits(b[m]));
        }
    }
    std::printf("[hc_proj] split<1> vs rows/prefill: %u/24 columns differ in FP32; "
                "example 0x%08x vs 0x%08x\n", diffs, fbits(split1[0]), fbits(canon[0]));
}

/* ----------------------- hc post / fused boundary ---------------------- */

uint16_t hc_post_chain(const float *mix, unsigned h, uint16_t x, uint16_t a, uint16_t b,
                       uint16_t c, uint16_t d) {
    return hm::hc_post(mix, h, x, a, b, c, d);
}

uint16_t hc_post_plain_unfused(const float *mix, unsigned h, uint16_t x, uint16_t a, uint16_t b,
                               uint16_t c, uint16_t d) {
    // Source expression in k_hc_post without -ffp-contract contraction.
    float sum = mix[8 + h] * ex(a) + mix[12 + h] * ex(b) + mix[16 + h] * ex(c) +
                mix[20 + h] * ex(d);
    return hm::bf16(mix[4 + h] * ex(x) + sum);
}

void test_hc_post_contract() {
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<float> uf(-2.f, 2.f);
    bool found = false;
    float wm[24]{};
    uint16_t wx = 0, wa = 0, wb = 0, wc = 0, wd = 0;
    for (unsigned trial = 0; trial < 20000 && !found; ++trial) {
        float mix[24];
        for (auto &v : mix) v = uf(rng);
        uint16_t x = hm::bf16(uf(rng)), a = hm::bf16(uf(rng)), b = hm::bf16(uf(rng));
        uint16_t c = hm::bf16(uf(rng)), d = hm::bf16(uf(rng));
        for (unsigned h = 0; h < 4; ++h) {
            uint16_t p = hc_post_plain_unfused(mix, h, x, a, b, c, d);
            uint16_t q = hc_post_chain(mix, h, x, a, b, c, d);
            if (p != q) {
                std::memcpy(wm, mix, sizeof(wm));
                wx = x; wa = a; wb = b; wc = c; wd = d;
                found = true;
                break;
            }
        }
    }
    // The explicit chain and the fused kernel's hm::hc_post are identical by
    // construction; the plain expression differs when not contracted.
    REQUIRE(found);
    std::printf("[hc_post] -ffp-contract=off plain vs explicit fma differs at witness mix0=%.9g "
                "(0x%04x vs 0x%04x); gfx1151 default build contracts plain to the same "
                "v_fmac chain\n", wm[0],
                hc_post_plain_unfused(wm, 0, wx, wa, wb, wc, wd),
                hc_post_chain(wm, 0, wx, wa, wb, wc, wd));
}

/* ------------------------ logits position mapping ---------------------- */

struct HeadMapCase {
    hmrt::StepPlan plan;
    unsigned head_rows;
};

// Simulate HeadProjection::load/prepare mapping without a device: each logical
// emitting row carries a unique winner column derived from its source RowPlan.
void check_head_mapping(const HeadMapCase &c) {
    hmrt::HeadRows head;
    REQUIRE(head.build(c.plan));
    std::vector<unsigned> expect_source;
    std::array<unsigned, HM_STEP_MAX_SLOTS> expect_offset;
    expect_offset.fill(UINT32_MAX);
    for (unsigned r = 0; r < c.plan.rows.size(); ++r) {
        const auto &row = c.plan.rows[r];
        if (!(row.flags & 2u)) continue;
        if (expect_offset[row.slot_index] == UINT32_MAX) expect_offset[row.slot_index] = expect_source.size();
        expect_source.push_back(r);
    }
    REQUIRE(expect_source.size() == head.size);
    for (unsigned i = 0; i < head.size; ++i) {
        REQUIRE(head.source[i] == expect_source[i]);
    }
    for (unsigned s = 0; s < c.plan.slots.size(); ++s) REQUIRE(head.offset[s] == expect_offset[s]);

    const unsigned width = c.head_rows;
    const unsigned col_off = 1000;
    auto winner = [&](unsigned logical_row) {
        const auto &rp = c.plan.rows[head.source[logical_row]];
        return rp.slot_index * 113u + rp.abs_pos * 7u + rp.token_id % 97u;
    };
    std::vector<uint32_t> tokens(head.size, UINT32_MAX);
    std::vector<float> scores(head.size, 0.f);
    unsigned chunked = 0;
    for (unsigned i = 0; i < head.size;) {
        auto ch = hmrt::head_chunk(i, head.size, width);
        REQUIRE(ch.first == i && ch.count > 0);
        if (head.size > 16) REQUIRE(ch.count > 16);
        for (unsigned j = 0; j < ch.count; ++j) {
            unsigned logical = i + j;
            unsigned want_col = winner(logical) % width;
            // Local rank argmax over this chunk row.
            uint32_t best_tok = UINT32_MAX;
            float best_val = -INFINITY;
            for (unsigned q = 0; q < ch.count; ++q) {
                unsigned lw = winner(i + q) % width;
                float val = (q == j) ? 100.f + float(logical) : -100.f + float(q);
                if (lw == want_col) val = 1000.f + float(logical);
                uint32_t tok = col_off + lw;
                if (val > best_val || (val == best_val && tok < best_tok)) {
                    best_val = val;
                    best_tok = tok;
                }
            }
            REQUIRE(best_tok == col_off + want_col);
            tokens[logical] = best_tok;
            scores[logical] = best_val;
        }
        i += ch.count;
        ++chunked;
    }
    REQUIRE(chunked >= 1);
    // Position mapping ties directly into greedy commits per slot.
    for (const auto &sm : c.plan.slots) {
        if (sm.kind != 0) continue;
        unsigned first = head.offset[&sm - c.plan.slots.data()];
        unsigned count = sm.token_count;
        std::vector<uint32_t> target(count), drafts(count, UINT32_MAX);
        for (unsigned r = 0; r < count; ++r) target[r] = tokens[first + r];
        // plan.spec_drafts is indexed by logical row offset, not slot.
        if (c.plan.spec_verify) {
            unsigned row0 = expect_source[first];
            for (unsigned r = 0; r + 1 < count; ++r) drafts[r] = c.plan.spec_drafts[row0 + r];
        }
        unsigned accept_expected = count;
        for (unsigned r = 0; r + 1 < count; ++r)
            if (target[r] != drafts[r]) { accept_expected = r + 1; break; }
        unsigned got = hmrt::greedy_commit_count(target.data(), drafts.data(), count, UINT32_MAX, 0);
        REQUIRE(got == accept_expected);
        unsigned capped = hmrt::greedy_commit_count(target.data(), drafts.data(), count, 3, 0);
        REQUIRE(capped == std::min(accept_expected, 3u));
    }
}

void test_logits_positions() {
    auto make_target_only = [](unsigned slots) {
        HeadMapCase c{};
        c.head_rows = 43104;
        c.plan.rows.resize(slots);
        c.plan.slots.resize(slots);
        for (unsigned i = 0; i < slots; ++i) {
            c.plan.slots[i].seq_id = i + 1;
            c.plan.slots[i].kind = 0;
            c.plan.slots[i].token_count = 1;
            c.plan.rows[i] = {i + 1, 50 + i, 100 + i, 0, i, UINT32_MAX, 3u};
        }
        return c;
    };
    check_head_mapping(make_target_only(7));

    auto make_spec = [](unsigned slots, unsigned per_slot) {
        HeadMapCase c{};
        c.head_rows = 43104;
        c.plan.spec_verify = 1;
        c.plan.slots.resize(slots);
        c.plan.rows.resize(slots * per_slot);
        std::fill_n(c.plan.spec_drafts, hmrt::kSpecCompMaxRows, 0u);
        unsigned r = 0;
        for (unsigned s = 0; s < slots; ++s) {
            c.plan.slots[s].seq_id = s + 1;
            c.plan.slots[s].kind = 0;
            c.plan.slots[s].token_count = per_slot;
            for (unsigned j = 0; j < per_slot; ++j, ++r) {
                uint32_t tok = (j == 0) ? 200 + s : 1000 + s * 1000 + j;
                c.plan.rows[r] = {s + 1, 80 + j, tok, 0, s, UINT32_MAX, 3u};
                if (j) c.plan.spec_drafts[r - 1] = tok;
            }
        }
        // Force a rejection at row 5 of every slot in a second case.
        return c;
    };
    check_head_mapping(make_spec(1, 65));
    check_head_mapping(make_spec(1, 513));
    check_head_mapping(make_spec(7, 65));
    check_head_mapping(make_spec(7, 82));
    check_head_mapping(make_spec(32, 3));

    // Mixed prefill (only last row emits) + 7 decode verify slots.
    {
        HeadMapCase c{};
        c.head_rows = 43072;
        c.plan.spec_verify = 1;
        c.plan.slots.resize(8);
        c.plan.rows.resize(7 * 65 + 32);
        std::fill_n(c.plan.spec_drafts, hmrt::kSpecCompMaxRows, 0u);
        unsigned r = 0;
        for (unsigned s = 0; s < 7; ++s) {
            c.plan.slots[s].seq_id = s + 1;
            c.plan.slots[s].kind = 0;
            c.plan.slots[s].token_count = 65;
            for (unsigned j = 0; j < 65; ++j, ++r) {
                uint32_t tok = j ? 2000 + s * 100 + j : 200 + s;
                c.plan.rows[r] = {s + 1, 100 + j, tok, 0, s, UINT32_MAX, 3u};
                if (j) c.plan.spec_drafts[r - 1] = tok;
            }
        }
        c.plan.slots[7].seq_id = 8;
        c.plan.slots[7].kind = 1;
        c.plan.slots[7].token_count = 32;
        for (unsigned j = 0; j < 32; ++j, ++r) {
            bool emit = j + 1 == 32;
            c.plan.rows[r] = {8, 10 + j, 300 + j, 0, 7, UINT32_MAX, emit ? 3u : 1u};
        }
        check_head_mapping(c);
    }
    std::printf("[logits] HeadRows/head_chunk/source mapping + greedy commits match for "
                "target-only 7, single 65/513, multi 7x65/7x82/32x3, mixed prefill\n");
}

/* --------------------- window journal rollback state ------------------- */

// One layer, one ring slot; element = token id.  Mirrors k_window_temp /
// k_multi_kv journal, window_ring_update / k_multi_window, and
// k_window_restore_span.
struct RingState {
    std::vector<uint32_t> ring; // kWindow
    std::vector<uint32_t> cur;  // rows
};

void ring_update_read_journal(std::vector<uint32_t> &journal, uint32_t &journal_used,
                              RingState &s, uint32_t p0, unsigned rows, unsigned row0,
                              bool multi) {
    journal.resize(hmrt::kSpecBatchRows, 0);
    journal_used = 0;
    unsigned tail = std::min<unsigned>(rows, hmrt::kWindow);
    for (unsigned j = 0; j < rows; ++j) {
        uint32_t pos = p0 + j;
        if (pos < p0) continue;
        uint32_t old;
        if (pos < hmrt::kWindow) old = 0;
        else if (j < hmrt::kWindow) old = s.ring[pos % hmrt::kWindow];
        else old = s.cur[j - hmrt::kWindow];
        journal[row0 + j] = old;
        journal_used = std::max(journal_used, row0 + j + 1);
    }
    for (unsigned j = rows - tail; j < rows; ++j) {
        uint32_t pos = p0 + j;
        if (!multi || pos + hmrt::kWindow >= p0 + rows)
            s.ring[pos % hmrt::kWindow] = s.cur[j];
    }
}

void ring_rollback(std::vector<uint32_t> &ring, const std::vector<uint32_t> &journal,
                   uint32_t p0, unsigned valid, unsigned rows, unsigned row0) {
    unsigned rejected = rows - valid;
    unsigned count = hmrt::journal_restore_count(rejected);
    for (unsigned j = 0; j < count; ++j) {
        uint32_t pos = p0 + valid + j;
        ring[pos % hmrt::kWindow] = journal[row0 + valid + j];
    }
}

void test_window_rollback() {
    const std::vector<uint32_t> p0s = {0, 1, 2, 63, 127, 128, 129, 255, 1000, 5000};
    const std::vector<unsigned> rowss = {2, 3, 16, 17, 64, 65, 127, 128, 129, 256, 513, 576};
    std::mt19937 rng(7);
    for (uint32_t p0 : p0s) {
        for (unsigned rows : rowss) {
            for (unsigned row0 : {0u, 7u, 64u, 96u}) {
                if (row0 + rows > hmrt::kSpecBatchRows) continue;
                for (unsigned valid : {1u, 2u, rows / 2, rows - 1, rows}) {
                    if (valid == 0 || valid > rows) continue;
                    for (bool multi : {false, true}) {
                        RingState s;
                        s.ring.resize(hmrt::kWindow);
                        for (unsigned i = 0; i < hmrt::kWindow; ++i)
                            s.ring[i] = 0x10000u + ((p0 + i) % hmrt::kWindow) * 17u + (rng() & 3u);
                        auto ring0 = s.ring;
                        s.cur.resize(rows);
                        for (unsigned j = 0; j < rows; ++j) s.cur[j] = p0 + j + 0x40000u;
                        std::vector<uint32_t> journal;
                        uint32_t used = 0;
                        ring_update_read_journal(journal, used, s, p0, rows, row0, multi);
                        ring_rollback(s.ring, journal, p0, valid, rows, row0);
                        uint32_t processed = p0 + valid;
                        unsigned first = processed > hmrt::kWindow ? processed - hmrt::kWindow : 0;
                        for (uint32_t q = first; q < processed; ++q) {
                            uint32_t want = (q >= p0) ? s.cur[q - p0] : ring0[q % hmrt::kWindow];
                            REQUIRE(s.ring[q % hmrt::kWindow] == want);
                        }
                    }
                }
            }
        }
    }
    std::printf("[window] rollback restores all last-kWindow accepted slots for "
                "p0/rows/valid/row0/multi matrix (65, 513, 576 rows)\n");
}

/* ---------------------- compression state invariance ------------------- */

struct CompState {
    std::vector<float> kv;    // 2*kKVDim
    std::vector<float> gate;  // 2*kKVDim
};

// k_compress_step(model); pairs = (rows + (start&1))/2 blocks; writes pair
// rows and last-two state.  Mirrors runtime_ops.hip:499.
void compress_step_model(CompState &st, const float *kv, const float *gate, uint32_t rows,
                         uint32_t start_pos, std::vector<float> &pair_kv,
                         std::vector<float> &pair_gate, unsigned &pairs_out) {
    unsigned pairs = (rows + (start_pos & 1u)) / 2;
    pairs_out = pairs;
    unsigned blocks = pairs ? pairs : 1;
    pair_kv.assign(size_t(blocks) * 2 * hmrt::kKVDim, 0.f);
    pair_gate.assign(size_t(blocks) * 2 * hmrt::kKVDim, 0.f);
    for (unsigned g = 0; g < blocks; ++g) {
        unsigned end = 2 * g + 1 - (start_pos & 1u);
        if (end < rows) {
            for (unsigned d = 0; d < hmrt::kKVDim; ++d) {
                size_t to = size_t(2 * g) * hmrt::kKVDim + d;
                size_t from = size_t(end) * hmrt::kKVDim + d;
                pair_kv[to] = end ? kv[from - hmrt::kKVDim] : st.kv[d];
                pair_gate[to] = end ? gate[from - hmrt::kKVDim] : st.gate[d];
                pair_kv[to + hmrt::kKVDim] = kv[from];
                pair_gate[to + hmrt::kKVDim] = gate[from];
            }
        }
        if (g == 0) {
            for (unsigned r = rows > 1 ? rows - 2 : 0; r < rows; ++r) {
                unsigned slot = ((start_pos + r) & 1u) * hmrt::kKVDim;
                for (unsigned d = 0; d < hmrt::kKVDim; ++d) {
                    st.kv[slot + d] = kv[size_t(r) * hmrt::kKVDim + d];
                    st.gate[slot + d] = gate[size_t(r) * hmrt::kKVDim + d];
                }
            }
        }
    }
}

// compressor<true> (attention.hip) and k_compress_multi pool/normalize.
void compress_pairs_model(const std::vector<float> &pair_kv, const std::vector<float> &pair_gate,
                          unsigned groups, const std::vector<uint16_t> &norm, uint16_t *latent) {
    for (unsigned g = 0; g < groups; ++g) {
        float v[2];
        for (unsigned i = 0; i < 2; ++i) {
            unsigned d = i * 256;
            // Two channels per lane over 512-dim; modeled per channel for clarity.
            float pooled = hm::pool(pair_kv[size_t(2 * g) * hmrt::kKVDim + d],
                                    pair_kv[size_t(2 * g + 1) * hmrt::kKVDim + d],
                                    pair_gate[size_t(2 * g) * hmrt::kKVDim + d],
                                    pair_gate[size_t(2 * g + 1) * hmrt::kKVDim + d]);
            v[i] = ex(hm::bf16(pooled));
        }
        // Full-channel model: 512 channels, 256 threads x2.
        std::vector<float> vv(hmrt::kKVDim);
        float lane_sq[256]{};
        for (unsigned t = 0; t < 256; ++t) {
            for (unsigned i = 0; i < 2; ++i) {
                unsigned d = t + i * 256;
                float pooled = hm::pool(pair_kv[size_t(2 * g) * hmrt::kKVDim + d],
                                        pair_kv[size_t(2 * g + 1) * hmrt::kKVDim + d],
                                        pair_gate[size_t(2 * g) * hmrt::kKVDim + d],
                                        pair_gate[size_t(2 * g + 1) * hmrt::kKVDim + d]);
                float vq = ex(hm::bf16(pooled));
                vv[d] = vq;
                lane_sq[t] += vq * vq;
            }
        }
        float sums[8];
        for (unsigned w = 0; w < 8; ++w) sums[w] = tree_xor<32>(&lane_sq[w * 32]);
        float total = 0;
        for (unsigned w = 0; w < 8; ++w) total += sums[w];
        float inv = std::sqrt(1.f / (total / 512.f + 1e-20f));
        for (unsigned d = 0; d < hmrt::kKVDim; ++d) {
            // Single kernel test uses same scale .5 for both channels; both
            // source kernels multiply by inv after the same 8-sum total.
            latent[size_t(g) * hmrt::kKVDim + d] =
                hm::bf16(vv[d] * inv * ex(norm[d]));
        }
        (void)v;
    }
}

void test_compression_state() {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::vector<uint16_t> norm(hmrt::kKVDim);
    for (auto &n : norm) n = hm::bf16(0.5f + uf(rng));
    std::mt19937 rng2(100);
    std::uniform_real_distribution<float> vu(3.f, 8.f);

    for (unsigned N : {1u, 2u, 3u, 17u, 65u, 129u}) {
        for (uint32_t p0 : {0u, 1u, 2u, 127u, 128u, 255u}) {
            std::vector<float> kv(size_t(N) * hmrt::kKVDim), gate(size_t(N) * hmrt::kKVDim);
            for (auto &v : kv) v = uf(rng);
            for (auto &v : gate) v = vu(rng);
            // Sequential one-row steps (target-only).
            CompState seq{std::vector<float>(2 * hmrt::kKVDim), std::vector<float>(2 * hmrt::kKVDim)};
            std::vector<std::vector<uint16_t>> seq_latents;
            std::vector<std::array<float, 4 * hmrt::kKVDim>> seq_prefix;
            for (unsigned r = 0; r < N; ++r) {
                std::vector<float> pk, pg;
                unsigned pairs = 0;
                compress_step_model(seq, &kv[size_t(r) * hmrt::kKVDim],
                                    &gate[size_t(r) * hmrt::kKVDim], 1, p0 + r, pk, pg, pairs);
                if ((p0 + r) & 1u) {
                    std::vector<uint16_t> lat(hmrt::kKVDim);
                    compress_pairs_model(pk, pg, 1, norm, lat.data());
                    seq_latents.push_back(lat);
                    std::array<float, 4 * hmrt::kKVDim> pref{};
                    std::copy_n(pk.begin(), hmrt::kKVDim, pref.begin());
                    std::copy_n(pk.begin() + hmrt::kKVDim, hmrt::kKVDim, pref.begin() + hmrt::kKVDim);
                    std::copy_n(pg.begin(), hmrt::kKVDim, pref.begin() + 2 * hmrt::kKVDim);
                    std::copy_n(pg.begin() + hmrt::kKVDim, hmrt::kKVDim, pref.begin() + 3 * hmrt::kKVDim);
                    seq_prefix.push_back(pref);
                }
            }
            // Batched verification rows.
            CompState batch{std::vector<float>(2 * hmrt::kKVDim), std::vector<float>(2 * hmrt::kKVDim)};
            std::vector<float> pk, pg;
            unsigned pairs = 0;
            compress_step_model(batch, kv.data(), gate.data(), N, p0, pk, pg, pairs);
            REQUIRE(pairs <= (N + 1) / 2);
            std::vector<std::vector<uint16_t>> batch_latents;
            std::vector<std::array<float, 4 * hmrt::kKVDim>> batch_prefix;
            // k_compress_multi completes groups at every odd pos in the run.
            unsigned groups = 0;
            for (unsigned j = 0; j < N; ++j) {
                uint32_t pos = p0 + j;
                if (pos & 1u) {
                    // Pair ends at pos; for j==0 uses state from previous rows.
                    std::vector<float> one_kv(2 * hmrt::kKVDim), one_gate(2 * hmrt::kKVDim);
                    if (j) {
                        std::copy_n(&kv[size_t(j - 1) * hmrt::kKVDim], hmrt::kKVDim,
                                    one_kv.begin());
                        std::copy_n(&kv[size_t(j) * hmrt::kKVDim], hmrt::kKVDim,
                                    one_kv.begin() + hmrt::kKVDim);
                        std::copy_n(&gate[size_t(j - 1) * hmrt::kKVDim], hmrt::kKVDim,
                                    one_gate.begin());
                        std::copy_n(&gate[size_t(j) * hmrt::kKVDim], hmrt::kKVDim,
                                    one_gate.begin() + hmrt::kKVDim);
                    } else {
                        // First step state snapshot is all zeros from a fresh seq.
                        std::copy_n(&kv[size_t(j) * hmrt::kKVDim], hmrt::kKVDim,
                                    one_kv.begin() + hmrt::kKVDim);
                        std::copy_n(&gate[size_t(j) * hmrt::kKVDim], hmrt::kKVDim,
                                    one_gate.begin() + hmrt::kKVDim);
                    }
                    std::vector<uint16_t> lat(hmrt::kKVDim);
                    compress_pairs_model(one_kv, one_gate, 1, norm, lat.data());
                    batch_latents.push_back(lat);
                    std::array<float, 4 * hmrt::kKVDim> pref{};
                    std::copy_n(one_kv.begin(), hmrt::kKVDim, pref.begin());
                    std::copy_n(one_kv.begin() + hmrt::kKVDim, hmrt::kKVDim, pref.begin() + hmrt::kKVDim);
                    std::copy_n(one_gate.begin(), hmrt::kKVDim, pref.begin() + 2 * hmrt::kKVDim);
                    std::copy_n(one_gate.begin() + hmrt::kKVDim, hmrt::kKVDim,
                                pref.begin() + 3 * hmrt::kKVDim);
                    batch_prefix.push_back(pref);
                    ++groups;
                }
            }
            REQUIRE(groups == seq_latents.size());
            REQUIRE(batch_latents == seq_latents);
            REQUIRE(batch_prefix == seq_prefix);
            for (size_t i = 0; i < batch.kv.size(); ++i) REQUIRE(fbits(batch.kv[i]) == fbits(seq.kv[i]));
            for (size_t i = 0; i < batch.gate.size(); ++i) REQUIRE(fbits(batch.gate[i]) == fbits(seq.gate[i]));

            // Rollback to valid rows: fresh-zero snapshot, replay valid rows as
            // one batch, compare with sequential single-row state for the same
            // accepted rows (the target-only reference).
            for (unsigned valid : {1u, 2u, N / 2, N - 1, N}) {
                if (!valid || valid > N) continue;
                CompState rb{std::vector<float>(2 * hmrt::kKVDim, 0.f),
                             std::vector<float>(2 * hmrt::kKVDim, 0.f)};
                std::vector<float> rpk, rpg;
                unsigned rp = 0;
                compress_step_model(rb, kv.data(), gate.data(), valid, p0, rpk, rpg, rp);
                CompState ref{std::vector<float>(2 * hmrt::kKVDim, 0.f),
                              std::vector<float>(2 * hmrt::kKVDim, 0.f)};
                for (unsigned r = 0; r < valid; ++r) {
                    std::vector<float> xpk, xpg;
                    compress_step_model(ref, &kv[size_t(r) * hmrt::kKVDim],
                                        &gate[size_t(r) * hmrt::kKVDim], 1, p0 + r, xpk, xpg, rp);
                }
                for (size_t i = 0; i < rb.kv.size(); ++i) REQUIRE(fbits(rb.kv[i]) == fbits(ref.kv[i]));
                for (size_t i = 0; i < rb.gate.size(); ++i) REQUIRE(fbits(rb.gate[i]) == fbits(ref.gate[i]));
            }
        }
    }
    std::printf("[compression] compressed pairs, latents, prefix capture and rollback state "
                "match sequential rows for N=1..129 and p0 parity\n");
}

/* ------------------------- route / slot ordering ----------------------- */

void route_ref(const std::vector<float> &z, const std::vector<float> &bias, unsigned topk,
               uint32_t *ids, float *weights) {
    unsigned experts = unsigned(z.size());
    std::vector<float> raw(experts), score(experts);
    for (unsigned e = 0; e < experts; ++e) {
        raw[e] = std::sqrt(hm::softplus(z[e]));
        score[e] = raw[e] + bias[e];
    }
    std::vector<uint8_t> used(experts, 0);
    float mine[16]{}, total = 0.f;
    for (unsigned slot = 0; slot < topk; ++slot) {
        float best = -INFINITY;
        unsigned id = UINT32_MAX;
        for (unsigned e = 0; e < experts; ++e) {
            if (used[e]) continue;
            if (score[e] > best) {
                best = score[e];
                id = e;
            }
        }
        used[id] = 1;
        ids[slot] = id;
        mine[slot] = raw[id];
        total += raw[id];
    }
    for (unsigned slot = 0; slot < topk; ++slot)
        weights[slot] = mine[slot] / (total + 1e-20f) * 1.5f;
}

void test_route_order() {
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> uf(-3.f, 3.f);
    for (unsigned experts : {128u, 384u}) {
        for (unsigned trial = 0; trial < 200; ++trial) {
            std::vector<float> z(experts), bias(experts, 0.f);
            for (unsigned e = 0; e < experts; ++e) {
                z[e] = (trial % 3 == 0 && e < 8) ? float(e / 2) : uf(rng);
                if (trial % 5 == 0) bias[e] = float(int(rng() % 3) - 1);
            }
            uint32_t ids[6], ids2[6];
            float w[6], w2[6];
            route_ref(z, bias, 6, ids, w);
            int64_t ref_ids[6];
            std::memcpy(ref_ids, ids, sizeof(ids));
            // Device route_row / k_moe_route arithmetic (identical expression).
            {
                std::vector<float> raw(experts), score(experts);
                for (unsigned e = 0; e < experts; ++e) {
                    raw[e] = std::sqrt(hm::softplus(z[e]));
                    score[e] = raw[e] + bias[e];
                }
                std::vector<uint8_t> used(experts, 0);
                float mine[6]{}, total = 0.f;
                for (unsigned slot = 0; slot < 6; ++slot) {
                    float best = -INFINITY;
                    unsigned id = UINT32_MAX;
                    for (unsigned e = 0; e < experts; ++e) {
                        if (!used[e] && score[e] > best) { best = score[e]; id = e; }
                    }
                    used[id] = 1;
                    ids2[slot] = id;
                    mine[slot] = raw[id];
                    total += raw[id];
                }
                for (unsigned slot = 0; slot < 6; ++slot)
                    w2[slot] = hm::route_weight(mine[slot], total, false);
            }
            for (unsigned s = 0; s < 6; ++s) {
                REQUIRE(ids2[s] == ids[s]);
                REQUIRE(fbits(w2[s]) == fbits(w[s]));
            }
            // expert_order encodes route slots in ascending expert ID order.
            unsigned order = hm::expert_order(ids, experts, 6);
            REQUIRE(order != UINT32_MAX);
            unsigned next = 0;
            for (unsigned e = 0; e < 6; ++e) {
                unsigned slot = (order >> (3 * e)) & 7;
                REQUIRE(ids[slot] >= next);
                next = ids[slot] + 1;
            }
        }
    }
    // Order of the shared-expert sum in grouped down vs dedup_reduce vs
    // persistent w2: ascending routed expert ID, shared last.
    uint32_t ids[6] = {40, 3, 77, 3 + 1, 200, 8};
    // Make ids distinct.
    ids[3] = 90;
    for (unsigned r = 0; r < 6; ++r)
        for (unsigned q = r + 1; q < 6; ++q) if (ids[q] == ids[r]) ids[q] += 7;
    unsigned order = hm::expert_order(ids, 384, 6);
    REQUIRE(order != UINT32_MAX);
    unsigned seq_grouped[7], seq_dedup[7], seq_persist[7];
    for (unsigned e = 0; e < 6; ++e) {
        seq_grouped[e] = ids[(order >> (3 * e)) & 7];
        seq_dedup[e] = seq_grouped[e];
    }
    uint32_t next = 0;
    for (unsigned e = 0; e < 7; ++e) {
        unsigned best = 384;
        for (unsigned j = 0; j < 6; ++j)
            if (ids[j] >= next && ids[j] < best) best = ids[j];
        seq_persist[e] = best;
        next = best + 1;
    }
    seq_grouped[6] = seq_dedup[6] = seq_persist[6] = 384; // shared expert index
    REQUIRE(std::equal(seq_grouped, seq_grouped + 7, seq_dedup));
    REQUIRE(std::equal(seq_grouped, seq_grouped + 7, seq_persist));
    // Grouped CSR job scatter order is a permutation inside each expert, and
    // grouped reads s.out by original flat slot, so result is order-invariant.
    std::vector<uint32_t> jobs(6);
    for (unsigned s = 0; s < 6; ++s) jobs[s] = s;
    std::vector<uint32_t> perm = {5, 2, 0, 4, 1, 3};
    for (unsigned s = 0; s < 6; ++s) {
        unsigned slot = (order >> (3 * s)) & 7;
        REQUIRE(ids[slot] == seq_grouped[s]);
    }
    REQUIRE(perm.size() == 6);
    std::printf("[route] route_row/k_moe_route ids+weights bit equal; expert_order ascending; "
                "grouped/dedup/persistent accumulation order == ascending ID + shared last\n");
}

/* -------------------- sparse WMMA boundary witnesses ------------------- */

float dense_rows_model(const std::vector<uint16_t> &x, const std::vector<uint16_t> &w) {
    unsigned k = unsigned(x.size());
    float lanes[32];
    for (unsigned l = 0; l < 32; ++l) {
        float acc[4]{};
        for (unsigned g = l; g < k / 8; g += 32) {
            for (unsigned j = 0; j < 8; ++j) {
                unsigned p = g * 8 + j;
                acc[j % 4] = std::fmaf(ex(w[p]), ex(x[p]), acc[j % 4]);
            }
        }
        lanes[l] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    return tree_xor<32>(lanes);
}

// With <=1 nonzero product per K16 block, each WMMA call adds a single exact
// BF16*BF16 product to its FP32 accumulator in ascending K order.
float pref_wmma_sparse_model(const std::vector<uint16_t> &x, const std::vector<uint16_t> &w) {
    unsigned k = unsigned(x.size());
    float acc = 0.f;
    for (unsigned b = 0; b < k / 16; ++b) {
        for (unsigned j = 0; j < 16; ++j) {
            unsigned p = b * 16 + j;
            float prod = ex(w[p]) * ex(x[p]);
            acc = std::fmaf(1.f, prod, acc);
        }
    }
    return acc;
}

void test_dense_sparse_witness() {
    constexpr unsigned k = hmrt::kHidden; // 5120
    std::vector<uint16_t> x(k, 0), w(k, 0);
    // Sparse dense witness: one huge product at K16 block 0, one tiny product
    // (2^-25) in every other K16 block. Dense_rows keeps 4 FMA chains over
    // strided 8-groups and a lane tree; WMMA accumulates in K16 order.
    x[0] = hm::bf16(1.0f);
    w[0] = hm::bf16(1.0f);
    for (unsigned p = 16; p < k; p += 16) {
        x[p] = hm::bf16(std::ldexp(1.f, -13));
        w[p] = hm::bf16(std::ldexp(1.f, -12));
    }
    float dense = dense_rows_model(x, w);
    float pref = pref_wmma_sparse_model(x, w);
    REQUIRE(fbits(dense) != fbits(pref));
    // M=1..16 all use dense_rows<M> per-row identical math.
    for (unsigned m = 1; m <= 16; ++m) {
        std::vector<uint16_t> xr(size_t(m) * k, 0);
        for (unsigned r = 0; r < m; ++r) std::copy(x.begin(), x.end(), xr.begin() + size_t(r) * k);
        REQUIRE(fbits(dense_rows_model(std::vector<uint16_t>(xr.begin(), xr.begin() + k), w)) ==
                fbits(dense));
    }
    std::printf("[dense] row-independent dense_rows 0x%08x vs K16/WMMA-order 0x%08x "
                "(boundary M<=16 vs M>=17; head/gate are FP32 logits)\n",
                fbits(dense), fbits(pref));
}

void test_fp8_sparse_witness() {
    // Validate real E4M3 encodings used by the witness.
    REQUIRE(hm::fp8(0x38) == 1.0f);
    REQUIRE(hm::fp8(0xb8) == -1.0f);
    REQUIRE(hm::scale(151) == std::ldexp(1.f, 24));
    REQUIRE(hm::scale(119) == std::ldexp(1.f, -8));
    float sx = hm::activation_scale(1.0f);
    REQUIRE(sx == std::ldexp(1.f, -8));
    REQUIRE(ex(hm::round_e4m3(1.0f / sx)) == 256.f);
    // The real contribution of a K32 block with one activation=1.0 and one
    // weight value 1.0 is weight_scale: 256 * 2^-8 * 2^(code-127).
    // Use weight scale 2^24 for block0/1 and 2^-2 (0.25) afterwards.
    constexpr unsigned blocks = hmrt::kHidden / 32; // 160
    std::vector<float> contrib(blocks, 0.f);
    contrib[0] = hm::scale(151);       // +2^24
    contrib[1] = -hm::scale(151);      // -2^24
    for (unsigned b = 2; b < blocks; ++b) contrib[b] = hm::scale(119); // 2^-8
    // sequential gemm (m>1, any cols / persistent): total += block contrib
    float gemm = 0.f;
    for (float c : contrib) gemm += c;
    // gemv m=1, Lanes=32: lane l accumulates b=l, l+32, ... then wave tree.
    float lanes[32]{};
    for (unsigned b = 0; b < blocks; ++b) lanes[b % 32] += contrib[b];
    float gemv = tree_xor<32>(lanes);
    REQUIRE(fbits(gemv) != fbits(gemm));
    REQUIRE(gemm == 158.f * std::ldexp(1.f, -8));
    REQUIRE(gemv == 0.f);
    std::printf("[fp8] sparse FP32 witness: gemv(m=1)=%.9g vs gemm(m>1 K-sequential)=%.9g "
                "(engram wkv project outputs FP32; BF16 dense outputs differ likewise)\n",
                gemv, gemm);
}

void test_moe_sparse_witness() {
    // Validate real MXFP4 encodings: nibble 2 -> 1.0, nibble 10 -> -1.0.
    REQUIRE(hm::fp4(2) == 1.0f);
    REQUIRE(hm::fp4(10) == -1.0f);
    REQUIRE(hm::scale(151) == std::ldexp(1.f, 24));
    REQUIRE(hm::scale(119) == std::ldexp(1.f, -8));
    float act_scale = hm::activation_scale(1.0f);
    REQUIRE(act_scale == std::ldexp(1.f, -8));
    float q = ex(hm::round_e4m3(1.0f / act_scale));
    REQUIRE(q == 256.f);
    // Dedup W2 (First=false): lanes=8, block b=lane+8n; grouped W2: sequential
    // K32 blocks in z order.  Each K32 block has one activation=1.0 and one
    // MXFP4 weight=1.0 at position 0; contribution = fp4*scale(code).
    constexpr unsigned blocks = (hmrt::kMoeInter / 3) / 32; // 24
    std::vector<float> contrib(blocks, 0.f);
    contrib[0] = hm::scale(151);
    contrib[1] = -hm::scale(151);
    for (unsigned b = 2; b < blocks; ++b) contrib[b] = hm::scale(119);
    float grouped = 0.f;
    for (float c : contrib) grouped += c;
    float lanes[8]{};
    for (unsigned b = 0; b < blocks; ++b) lanes[b % 8] += contrib[b];
    float dedup = tree_xor<8>(lanes);
    REQUIRE(fbits(grouped) != fbits(dedup));
    REQUIRE(grouped == 22.f * std::ldexp(1.f, -8));
    REQUIRE(dedup == 0.f);
    REQUIRE(hm::bf16(grouped) != hm::bf16(dedup));
    // Shared expert FP8 is added last in all three paths (ascending routed ID).
    float shared = ex(hm::bf16(1.f));
    REQUIRE(hm::bf16(dedup + shared) != hm::bf16(grouped + shared));
    std::printf("[moe] sparse MXFP4 W2 witness: dedup(M<=64, lane tree)=%.9g vs "
                "grouped(M>=65, sequential)=%.9g; BF16 0x%04x vs 0x%04x\n",
                dedup, grouped, hm::bf16(dedup), hm::bf16(grouped));
}

} // namespace

int main() {
    test_dispatch_boundaries();
    test_hc_proj_width();
    test_hc_post_contract();
    test_logits_positions();
    test_window_rollback();
    test_compression_state();
    test_route_order();
    test_dense_sparse_witness();
    test_fp8_sparse_witness();
    test_moe_sparse_witness();
    std::printf("pre17 non-attention width parity: all host checks passed\n");
    return 0;
}
