#include "bench_check.hpp"
#include "../hip/wave.hpp"
#include "../hip/packed.hpp"
#include "../hip/variants.hpp"
#include "../hip/hc.hpp"
#include "v9_routes.hpp"
#include <array>
#include <numeric>
#include <random>
#include <sstream>
#include "../hip/pages.hpp"
#include "../hip/selection.hpp"
// The kernels test target uses the host compiler, so select the HIP platform
// before the host API header is read.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>
#include <cstring>

// Decode ISA control fields independently of the shuffle being replaced.
static unsigned peer(unsigned lane, unsigned mask) {
    if (mask == 16) {
        unsigned map = lane & 8 ? hm::perm_hi : hm::perm_lo;
        return ((map >> (4 * (lane % 8))) & 15) + (lane < 16 ? 16 : 0);
    }
    if (mask >= 4) {
        unsigned bits = hm::swizzle_xor(mask);
        return ((lane & (bits & 31)) | ((bits >> 5) & 31)) ^ (bits >> 10);
    }
    return (lane & ~3u) + ((hm::quad_xor(mask) >> (2 * (lane % 4))) & 3);
}

static void wave_order() {
    std::mt19937 rng(1151);
    for (unsigned trial = 0; trial < 256; ++trial) {
        std::array<unsigned, 32> input;
        for (unsigned &x : input) x = rng() % 32769;
        auto prefix = input, suffix = input, total = input;
        for (unsigned d = 1; d < 32; d *= 2) {
            auto before = total;
            for (unsigned l = 0; l < 32; ++l) {
                unsigned other = before[peer(l, d)];
                total[l] += other;
                (l & d ? prefix : suffix)[l] += other;
            }
        }
        for (unsigned l = 0; l < 32; ++l)
            if (prefix[l] != std::accumulate(input.begin(), input.begin() + l + 1, 0u) ||
                suffix[l] != std::accumulate(input.begin() + l, input.end(), 0u))
                fail("inclusive wave count scan");
    }
    for (unsigned l = 0; l < 32; ++l)
        for (unsigned i = 0; i < 8; ++i) {
            unsigned column = (hm::even_column(i) >> (4 * (l % 8))) & 15;
            if ((l < 16 ? column : peer(column, 1)) != 2 * i + l / 16)
                fail("incorrect WMMA row scale");
        }
    for (unsigned width : {4, 8, 16, 32}) {
        for (unsigned trial = 0; trial < 256; ++trial) {
            std::array<float, 32> v, ref;
            for (float &f : v) f = std::ldexp(float(int(rng() % 127) - 63), int(rng() % 60) - 30);
            ref = v;
            for (unsigned d = width / 2; d; d /= 2) {
                auto before = v, original = ref;
                for (unsigned l = 0; l < 32; ++l) {
                    unsigned p = peer(l, d);
                    if (p != (l ^ d)) fail("wrong wave lane");
                    v[l] += before[p];
                    ref[l] += original[l ^ d];
                }
            }
            if (v != ref) fail("wave reduction order");
        }
    }
}

template <unsigned Lanes, bool Shared = false> static void bank_map() {
    for (unsigned first = 0; first < 64 * Lanes; first += 32) {
        unsigned seen = 0;
        for (unsigned t = first; t < first + 32; ++t) {
            hm::WeightPanel<Shared, Lanes> pos(t);
            if (pos.half) continue;
            unsigned row = t / Lanes;
            unsigned at = hm::weight_scale_row<Lanes>(row, pos.block);
            if (at >= 64 || hm::weight_scale_row<Lanes>(at, pos.block) != row)
                fail("weight scale outside its panel");
            unsigned bank = 1u << (at % 32);
            if (seen & bank) fail("weight scale bank collision");
            seen |= bank;
        }
        if (!Shared && seen != UINT32_MAX) fail("missing scale bank");
    }
}

static void route_trace() {
    unsigned m = v9::tail_rows;
    v9::Routes csr(v9::tail_ids(384), 384);
    vector<float> weights(6 * m, .25f);
    auto capture = [&] {
        std::string bytes(reinterpret_cast<const char *>(&m), sizeof(m));
        auto add = [&](auto &v) { bytes.append(reinterpret_cast<const char *>(v.data()),
                                               v.size() * sizeof(v[0])); };
        add(csr.offsets);
        add(csr.jobs);
        add(weights);
        return bytes;
    };
    v9::RouteTrace trace;
    auto valid = [&](const std::string &bytes) {
        std::istringstream in(bytes);
        return trace.read(in);
    };
    auto bytes = capture();
    if (!valid(bytes) || trace.rows != m || csr.offsets != trace.offsets ||
        weights != trace.routes || csr.jobs != trace.jobs)
        fail("route trace did not round-trip");
    if (valid("") || valid(bytes + 'x') || valid(bytes.substr(0, bytes.size() - 1)))
        fail("malformed route trace size");
    weights.back() = NAN;
    if (valid(capture())) fail("nonfinite route trace");
    weights.back() = .25f;
    csr.jobs[1] = csr.jobs[0];
    if (valid(capture())) fail("duplicate route trace job");
    csr = v9::Routes(v9::tail_ids(384), 384);
    csr.offsets[2] = UINT32_MAX;
    if (valid(capture())) fail("invalid route trace offset");
}

static void shared_split_order() {
    std::mt19937 rng(1151);
    for (unsigned blocks : {1, 3, 31, 32, 33, 64, 95, 160, 2048}) {
        vector<float> a(blocks);
        for (auto &v : a) v = std::ldexp(float(int(rng() % 63) - 31), int(rng() % 64) - 32);
        float original[32]{}, partial[2][16]{};
        for (unsigned i = 0; i < blocks; ++i) original[i % 32] += a[i];
        for (unsigned part = 0; part < 2; ++part)
            for (unsigned lane = 0; lane < 16; ++lane)
                for (unsigned i = hm::shared_k_block(lane, part); i < blocks; i += 32)
                    partial[part][lane] += a[i];
        auto tree = [](float *x, unsigned n) {
            for (unsigned d = n / 2; d; d /= 2)
                for (unsigned i = 0; i < d; ++i) x[i] += x[i + d];
            return x[0];
        };
        float result = tree(partial[0], 16) + tree(partial[1], 16);
        if (hm::bits(result) != hm::bits(tree(original, 32))) fail("split-K changed the FP32 tree");
    }
    if (!hm::shared_split_fits(5120, 768, 6, 20) || hm::shared_split_fits(2048, 768, 1, 20) ||
        hm::shared_split_fits(512, 128, 6, 20) || hm::shared_split_fits(5120, 2048, 6, 20))
        fail("split-K workspace or dispatch");
}

static void grouped_rounding() {
    // Every finite E4M3 value is an integer multiple of 2^-9. Every
    // E2M1 value is a multiple of 1/2, including the signed zeros.
    for (unsigned b = 0; b < 16; ++b) {
        unsigned packed = b * 0x11111111u;
        auto pairs = hm::fp4_bf16<false, true>(packed);
        float w = ref::expand(pairs.lo & 65535);
        if (hm::bits(w) != hm::bits(ref::e2(b) * 1024)) fail("incorrect MXFP4 integer scale");
        for (unsigned a = 0; a < 256; ++a) {
            if ((a & 127) == 127) continue;
            float product = ref::e4(a) * w;
            if (std::trunc(product) != product ||
                hm::mx_group_sum(product) != ref::e4(a) * ref::e2(b))
                fail("inexact E4M3 times E2M1 product");
        }
    }
    // gfx1151, seed 1151, M=63, row 59, expert 4, gate channel 3.
    // Recover the observed unscaled group sums from the three FP32
    // prefixes. Two lost bits at a BF16 midpoint changed E4M3 176 to 160.
    constexpr unsigned prefix[] = {0, 0x3d0d0000, 0x3d707ffe, 0x3db97ffe};
    constexpr float scale[] = {0x1p-16f, 0x1p-15f, 0x1p-16f};
    constexpr float exact[] = {2256, 796, 2088};
    float gate = 0;
    for (unsigned b = 0; b < 3; ++b) {
        float part = (hm::real(prefix[b + 1]) - hm::real(prefix[b])) / scale[b];
        float dot = hm::mx_group_sum(part * 1024);
        if (dot != exact[b]) fail("WMMA drift before BF16 midpoint");
        float scaled = hm::mx_group_sum(part * 1024, hm::mx_group_scale(scale[b]));
        if (scaled != exact[b] * scale[b]) fail("incorrect staged MXFP4 scale");
        gate += scaled;
    }
    auto channel = [](float g) {
        auto mid = hm::bf16(.25f * hm::projected_swiglu(g, hm::real(0x3ddd8b00)));
        return hm::expand(hm::round_e4m3(hm::expand(mid) * 0x1p17f));
    };
    if (hm::bits(gate) != 0x3db98000 || hm::bf16(gate) != 0x3dba ||
        channel(hm::real(prefix[3])) != 160 || channel(gate) != 176)
        fail("grouped gate midpoint regression");
}

static void grouped_queue() {
    for (unsigned experts : {15, 16, 512}) {
        auto ids = v9::tail_ids(experts);
        for (unsigned r = 0; r < v9::tail_rows; ++r)
            if (hm::expert_order(ids.data() + 6 * r, experts) == UINT32_MAX) fail("invalid tail fixture");
        v9::Routes csr(ids, experts);
        for (unsigned i = 0; i < std::size(v9::tail_counts); ++i) {
            unsigned e = experts - 1 - i;
            if (csr.offsets[e + 1] - csr.offsets[e] != v9::tail_counts[i]) fail("incorrect expert tail");
        }
    }
    // Force one expert to a specified live length, five hot experts,
    // and a sixth replacement outside that length. Vary the tile height.
    for (unsigned m : {1, 15, 32, 48, 64, 65, 128, 512, 2048, 4096}) {
        for (unsigned experts : {7, 13, 25, 384}) {
            unsigned rows = hm::expert_rows(m, experts);
            for (unsigned len : {0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65}) {
                vector<unsigned> ids(6 * m);
                for (unsigned j = 0; j < ids.size(); ++j)
                    ids[j] = j % 6 ? j % 6 : (j / 6 < len ? 0 : experts - 1);
                v9::Routes csr(ids, experts);
                vector<hm::ExpertTile> tiles;
                for (unsigned e = 0; e < experts; ++e) {
                    unsigned begin = csr.offsets[e], end = csr.offsets[e + 1];
                    for (unsigned pos = begin; pos < end; pos += rows)
                        tiles.push_back(hm::expert_tile(e, pos, end, rows));
                }
                if (tiles.size() > hm::tile_capacity(m, experts))
                    fail("empty workgroup or expert queue overflow");
                vector<unsigned> seen(ids.size());
                for (auto t : tiles) {
                    if (!t.rows || t.rows > rows) fail("empty expert tile");
                    for (unsigned r = 0; r < t.rows; ++r) {
                        unsigned job = csr.jobs.at(t.begin + r);
                        if (seen.at(job)++ || ids.at(job) != t.id) fail("overlapping tails");
                    }
                }
                if (std::find(seen.begin(), seen.end(), 0) != seen.end()) fail("missed routed job");
                for (unsigned cols : {1, 2, 12, 80}) {
                    unsigned grid = hm::grouped_blocks(m, rows, cols, 120);
                    unsigned tasks = tiles.size() * cols;
                    if (!grid || grid > tasks || grid > 120) fail("empty initial CTA");
                    vector<unsigned char> written(tasks);
                    unsigned cursor = 0;
                    // Reverse the first completions to exercise interleaved workers.
                    for (unsigned worker = grid; worker--;) {
                        for (unsigned work = worker; work < tasks; work = grid + cursor++) {
                            auto item = hm::grouped_task(work, cols);
                            if (item.row >= tiles.size() || item.col >= cols ||
                                written.at(item.row * cols + item.col)++)
                                fail("duplicate grouped work");
                        }
                    }
                    if (cursor != tasks || std::find(written.begin(), written.end(), 0) != written.end())
                        fail("skipped grouped work");
                }
            }
        }
    }
    if (hm::grouped_blocks(2048, 32, 12, 120) != 120) fail("unbounded grouped launch");
}

static void persistent_tiles() {
    for (unsigned nx : {1, 3, 7, 8, 9, 10, 16, 23, 40, 80, 129})
        for (unsigned ny : {1, 3, 7, 8, 9, 16, 17, 32, 65}) {
            vector<unsigned> seen(nx * ny);
            for (unsigned b = 0; b < 80; ++b)
                for (unsigned job = b; job < seen.size(); job += 80) {
                    auto p = hm::persistent_tile(job, nx, ny);
                    if (p.row >= ny || p.col >= nx || seen.at(p.row * nx + p.col)++)
                        fail("persistent tile overlaps or exceeds the output");
                    unsigned stripe = job / (8 * nx);
                    unsigned height = std::min(8u, ny - 8 * stripe);
                    if (p.row / 8 != stripe || p.col / 8 != job % (8 * nx) / (8 * height))
                        fail("persistent tile escaped its 8x8 group");
                }
            if (std::find(seen.begin(), seen.end(), 0) != seen.end()) fail("missing dense tile");
        }
    for (unsigned m = 1; m < 128; ++m)
        if (hm::persistent_cols(m, 5120, 5120, 20)) fail("short dense dispatch changed");
    if (hm::persistent_cols(128, 5120, 2048, 20) != 64 ||
        hm::persistent_cols(512, 12288, 5120, 20) != 128 ||
        hm::persistent_cols(2048, 5120, 5120, 20) != 128 ||
        hm::persistent_cols(2048, 384, 5120, 20) != 64 ||
        hm::persistent_cols(512, 1280, 1280, 20) != 0)
        fail("persistent dense tile choice");
}

// Separate materialized BF16 dots use four independent FMA chains per
// lane, then a descending wave reduction. Compare all HMZ3 escapes too.
static void paired_dots() {
    std::mt19937 rng(1151);
    for (unsigned k : {32, 96, 256, 288, 5120}) {
        vector<hm_bf16> x(k), a(k), b(k);
        for (auto v : {&x, &a, &b}) {
            for (auto &f : *v) f = ref::bf(float(int(rng() % 8193) - 4096) / 128.f);
            v->front() = 0x8000;
            v->back() = 1;
        }
        ref::Zip za(a), zb(b);
        auto packed = [](ref::Zip &v) {
            return hm_zip3{v.sm.data(), v.planes.data(), v.prefix.data(), v.escape.data(), 120};
        };
        float got[2][32]{}, expected[2][32]{};
        for (unsigned l = 0; l < 32; ++l) {
            float pair[2][4]{}, single[2][4]{};
            for (unsigned i = l * 8; i < k; i += 256) {
                hm::ZipStrip input;
                for (unsigned j = 0; j < 8; ++j) input[j] = x[i + j];
                for (unsigned q = 0; q < 2; ++q) {
                    auto w = packed(q ? zb : za);
                    auto strip = hm::unzip8(w, hm::zip_block(w, i / 32), i);
                    hm::dense_accumulate(pair[q], strip, input);
                    for (unsigned j = 0; j < 8; ++j) {
                        auto &v = single[q][j % 4];
                        v = std::fma(ref::expand((q ? b : a)[i + j]), ref::expand(x[i + j]), v);
                    }
                }
            }
            for (unsigned q = 0; q < 2; ++q) {
                got[q][l] = hm::dense_sum(pair[q]);
                auto &s = single[q];
                expected[q][l] = (s[0] + s[1]) + (s[2] + s[3]);
            }
        }
        for (unsigned q = 0; q < 2; ++q) {
            for (unsigned d = 16; d; d /= 2)
                for (unsigned l = 0; l < d; ++l) {
                    got[q][l] += got[q][peer(l, d)];
                    expected[q][l] += expected[q][l + d];
                }
            if (hm::bits(got[q][0]) != hm::bits(expected[q][0]) ||
                hm::bf16(got[q][0]) != ref::bf(expected[q][0])) fail("paired FMA tree");
        }
    }
}

static void paired_arguments() {
    alignas(16) hm_bf16 x[128]{}, a[128]{}, b[128]{}, ya[16]{}, yb[16]{};
    alignas(16) unsigned data[32]{};
    unsigned err = 0;
    hm_context c{nullptr, &err};
    auto *bytes = reinterpret_cast<uint8_t *>(data);
    hm_zip3 z{bytes, data, data, bytes, 120};
    auto invalid = [&](hm_status_t s) {
        if (s != HM_INVALID_ARGUMENT || err) fail("invalid paired or load arguments queued");
    };
    for (unsigned m : {0, 17}) {
        invalid(hm_bf16_gemm_pair_bf16(c, x, a, b, ya, yb, m, 1, 1, 32));
        invalid(hm_zip3_gemm_pair_bf16(c, x, z, z, ya, yb, m, 1, 1, 32));
    }
    invalid(hm_bf16_gemm_pair_bf16(c, x, a + 1, b, ya, yb, 1, 1, 1, 32));
    invalid(hm_bf16_gemm_pair_bf16(c, x, a, b, ya, ya, 1, 1, 1, 32));
    invalid(hm_bf16_gemm_pair_bf16(c, x, a, b, ya, yb, 1, 0, 1, 32));
    invalid(hm_zip3_gemm_pair_bf16(c, x, z, {}, ya, yb, 1, 1, 1, 32));
    invalid(hm_zip3_gemm_pair_bf16(c, x, z, z, ya, yb, 1, 1, 1, 48));
    invalid(hm_zip3_gemm_pair_bf16(c, x, z, z, ya, nullptr, 1, 1, 1, 32));
    for (auto load : {hm::bench::Load::slc, hm::bench::Load::slc_dlc}) {
        invalid(hm::bench::dense(c, x, a, ya, 1, 32768, 65536, load));
        invalid(hm::bench::dense(c, x, z, ya, 1, 65536, 65536, load));
    }
    z.sign_mantissa = bytes + 1;
    for (auto load : {hm::bench::Load::sm_nt, hm::bench::Load::meta_nt}) {
        invalid(hm::bench::dense(c, x, a, ya, 1, 1, 32, load));
        invalid(hm::bench::dense(c, x, z, ya, 1, 1, 32, load));
    }
}

static void routing() {
    // Equal logits isolate the bias-only ordering and normalization.
    for (unsigned m = 2; m <= 8; ++m) {
        for (unsigned n : {6, 7, 31, 32, 33, 384, 512}) {
            vector<unsigned> ids(m * 6);
            for (unsigned r = 0; r < m; ++r) {
                float z = r ? float(int(r) - 3) : -1000.f;
                vector<float> logits(n, z), bias(n);
                for (unsigned i = 0; i < n; ++i) bias[i] = float((i + r) % 3);
                float weights[6];
                ref::route(logits.data(), bias.data(), n, ids.data() + 6 * r, weights);
                float raw = std::sqrt(hm::softplus(z)), total = 0;
                for (unsigned s = 0; s < 6; ++s) total += raw;
                for (unsigned s = 0; s < 6; ++s) {
                    unsigned id = ids[6 * r + s];
                    if (s && bias[id] == bias[ids[6 * r + s - 1]] && id <= ids[6 * r + s - 1])
                        fail("router ID tie order");
                    float value = hm::route_weight(raw, total, false);
                    if (std::abs(weights[s] - value) > 1.e-6f ||
                        hm::route_weight(raw, total, true) != ref::expand(ref::bf(value)))
                        fail("router normalization or rounding");
                }
                if (hm::expert_order(ids.data() + r * 6, n) == UINT32_MAX) fail("invalid route IDs");
            }
            vector<unsigned> covered(ids.size());
            for (unsigned j = 0; j < ids.size(); ++j)
                if (hm::first_job(ids.data(), j)) {
                    hm::ExpertJobs<16> jobs;
                    hm::collect_jobs(jobs, ids.data(), ids.size(), j);
                    if (!jobs.count || jobs.count > m) fail("fused schedule length");
                    for (unsigned i = 0; i < jobs.count; ++i)
                        if (covered.at(jobs.jobs[i])++ || ids.at(jobs.jobs[i]) != jobs.id)
                            fail("incorrect fused expert jobs");
                }
            if (std::find(covered.begin(), covered.end(), 0) != covered.end()) fail("route loss");
        }
    }
    unsigned error = 0;
    hm_context c{nullptr, &error};
    alignas(16) hm_bf16 x[64]{}, y[64]{};
    alignas(16) uint8_t data[16]{};
    float logits[16]{}, bias[6]{}, routes[12]{}, out[64]{};
    unsigned ids[12]{};
    hm_expert weights[7]{};
    vector<uint8_t> scratch(hm_moe_decode_dedup_scratch_bytes(2, 32, 32, 6, 6));
    hm_moe_dedup p{x, weights, nullptr, nullptr, nullptr, nullptr, nullptr, scratch.data(),
                   scratch.size(), out, 2, 32, 32, 6, 6};
    auto invalid = [&](hm_status_t s) {
        if (s != HM_INVALID_ARGUMENT || error) fail("invalid decode arguments queued");
    };
    invalid(hm_topk6_dedup_schedule(c, nullptr, bias, ids, routes, p, 0));
    invalid(hm_topk6_dedup_schedule(c, logits, bias, ids, routes, p, 2));
    for (unsigned m : {1, 17}) {
        p.m = m;
        invalid(hm_topk6_dedup_schedule(c, logits, bias, ids, routes, p, 0));
    }
    p.m = 2;
    p.topk = 3;
    invalid(hm_topk6_dedup_schedule(c, logits, bias, ids, routes, p, 0));
    p.topk = 6;
    p.scratch_bytes--;
    invalid(hm_topk6_dedup_schedule(c, logits, bias, ids, routes, p, 0));
    for (auto policy : {hm::bench::Load::normal, hm::bench::Load::slc,
                        hm::bench::Load::slc_dlc, hm::bench::Load::nt}) {
        invalid(hm::bench::dedup(c, p, policy));
        invalid(hm::bench::fp8(c, x, {data, data}, y, 7, 1, 1, 32, policy, true));
        invalid(hm::bench::fp8(c, x, {data, data}, y, 1, 1, 65536, 65536, policy, false));
    }
}

template <unsigned Lanes, unsigned Columns> static void fp8_layout() {
    using Shape = hm::bench::Fp8Shape<Lanes, Columns>;
    for (unsigned n : {1, 15, 16, 17, 33, 35, 1024, 3072}) {
        vector<unsigned> stores(n), activations(6 * 32 * 4);
        for (unsigned t = 0; t < Shape::threads; ++t) {
            for (unsigned i = t; i < activations.size(); i += Shape::threads) ++activations[i];
            if (t % Lanes) continue;
            for (unsigned x = 0; x * Shape::cols < n; ++x)
                for (unsigned j = 0; j < Columns; ++j) {
                    unsigned c = Shape::column(x, t) + j;
                    if (c < n) ++stores[c];
                }
        }
        for (auto &v : {stores, activations})
            for (auto count : v)
                if (count != 1) fail("missing or duplicate FP8 element");
    }
}

static void maxima() {
    std::mt19937 rng(1151);
    for (unsigned n : {1, 7, 8, 9, 63, 64, 65, 512, 16385, 69650, 131073, 1048576}) {
        vector<float> logits(n);
        for (auto &x : logits) x = float(int(rng() % 33) - 16);
        for (unsigned len : {0u, 1u, n / 2, n - 1, n}) {
            for (unsigned j = 0; j < n; j += 8) {
                unsigned key[8]{};
                for (unsigned i = j; i < std::min(j + 8, len); ++i) key[i - j] = hm::score_key(logits[i]);
                for (unsigned d = 4; d; d /= 2)
                    for (unsigned i = 0; i < d; ++i) key[i] = std::max(key[i], key[peer(i, d)]);
                if (hm::emitted_key(key[0], j / 8, len) != hm::block_key(logits.data(), j / 8, len))
                    fail("precomputed block maximum");
            }
        }
    }
    unsigned err = 0, len = 1;
    hm_context c{nullptr, &err};
    alignas(16) uint8_t bytes[68]{};
    alignas(16) float weights[32]{}, logits[65]{};
    unsigned keys[9]{};
    hm_index index{bytes, bytes, weights, &len, nullptr, logits, 1, 65, {}, nullptr};
    vector<unsigned> scratch(hm_select_scratch_bytes(1, 65, 0) / 4), ids(HM_TOP_BLOCKS);
    vector<int> positions(HM_TOP_TOKENS);
    hm_selection p{logits, &len, nullptr, positions.data(), nullptr, ids.data(), 1, 65,
                   scratch.data(), scratch.size() * 4};
    auto invalid = [&](hm_status_t s) {
        if (s != HM_INVALID_ARGUMENT || err) fail("unsafe maxima request queued");
    };
    invalid(hm_index_iu8_with_maxima(c, index, nullptr));
    invalid(hm_index_iu8_with_maxima(c, index, reinterpret_cast<unsigned *>(logits) + 1));
    index.candidate_ids = ids.data();
    invalid(hm_index_iu8_with_maxima(c, index, keys));
    invalid(hm_select_tiled_with_maxima(c, p, nullptr));
    invalid(hm_select_tiled_with_maxima(c, p, scratch.data() + 2));
    invalid(hm_select_tiled_with_maxima(c, p, ids.data()));
    p.candidate_ids = ids.data();
    invalid(hm_select_tiled_with_maxima(c, p, keys));
}

static void hc_fusion() {
    std::mt19937 rng(1151);
    auto input = [&] { return float(int(rng() % 65537) - 32768) / 8192.f; };
    bool observed_rounding = false;
    for (unsigned width = 8; width <= 6144; width += 8)
        for (unsigned m : {1, 9, 32, 33, 512, 2048}) {
            unsigned threads = hm::hc_threads(m, width);
            if (m > 32 || width <= 2048) {
                if (threads != 256) fail("HC throughput path changed");
            } else if (threads % 32 || threads > 768 || 8 * threads < width ||
                       8 * (threads - 32) >= width)
                fail("HC single strip coverage");
        }
    for (unsigned width : {8, 128, 2040, 2048, 2056, 4096, 4104, 5120, 6144}) {
        float mix[24];
        std::generate_n(mix, 24, input);
        vector<hm_bf16> state(4 * width), x(width), want(4 * width), collapsed(width), fused(width);
        for (auto &v : state) v = ref::bf(input());
        for (auto &v : x) v = ref::bf(input());
        x[0] = state[0] = 0x8000;
        // Materialize the old post stores independently, stream first.
        for (unsigned h = 0; h < 4; ++h)
            for (unsigned i = 0; i < width; ++i) {
                float sum = mix[12 + h] * ref::expand(state[width + i]);
                for (unsigned s : {0, 2, 3})
                    sum = std::fma(mix[8 + 4 * s + h], ref::expand(state[s * width + i]), sum);
                float out = std::fma(mix[4 + h], ref::expand(x[i]), sum);
                want[h * width + i] = ref::bf(out);
                observed_rounding |= ref::expand(want[h * width + i]) != out;
            }
        for (unsigned i = 0; i < width; ++i) {
            float value = mix[1] * ref::expand(want[width + i]);
            for (unsigned h : {0, 2, 3})
                value = std::fma(mix[h], ref::expand(want[width * h + i]), value);
            collapsed[i] = ref::bf(value);
        }
        float sums[256]{}, ref_sums[256]{};
        for (unsigned t = 0; t < hm::hc_threads(3, width); ++t)
            for (unsigned i = 8 * t; i < width && i < 8 * t + 8; ++i) {
                hm_bf16 out[4];
                for (unsigned h = 0; h < 4; ++h) {
                    out[h] = hm::hc_post(mix, h, x[i], state[i], state[width + i],
                                         state[2 * width + i], state[3 * width + i]);
                    if (out[h] != want[h * width + i]) fail("HC post rounding order");
                }
                fused[i] = hm::hc_collapse(mix, out[0], out[1], out[2], out[3]);
            }
        if (fused != collapsed) fail("HC collapse consumed unrounded values");
        for (unsigned t = 0; t < 256; ++t)
            for (unsigned base = 8 * t; base < width; base += 2048)
                for (unsigned i = base; i < base + 8; ++i) {
                    float v = hm::expand(fused[i]);
                    sums[t] = std::fma(v, v, sums[t]);
                }
        for (unsigned i = 0; i < width; ++i) {
            float v = ref::expand(collapsed[i]);
            auto &dest = ref_sums[(i / 8) % 256];
            dest = std::fma(v, v, dest);
        }
        auto reduce = [](float *v, unsigned n) {
            for (unsigned d = n / 2; d; d /= 2)
                for (unsigned i = 0; i < d; ++i) v[i] += v[i + d];
            return v[0];
        };
        for (unsigned w = 0; w < 8; ++w) {
            sums[w] = reduce(sums + 32 * w, 32);
            ref_sums[w] = reduce(ref_sums + 32 * w, 32);
        }
        std::fill(sums + 8, sums + 32, 0.f);
        if (hm::bits(reduce(sums, 32)) != hm::bits(reduce(ref_sums, 8))) fail("HC square tree");
    }
    if (!observed_rounding) fail("HC fixture missed BF16 rounding");
    unsigned err = 0;
    alignas(16) hm_bf16 x[16]{}, state[64]{}, out[64]{}, weight[16]{}, y[16]{};
    float mix[24]{};
    auto invalid = [&](unsigned width, float eps, const hm_bf16 *a, hm_bf16 *dest) {
        if (hm_hc_post_collapse_rmsnorm_bf16({nullptr, &err}, a, state, mix, weight, out, dest,
                                             1, width, eps) != HM_INVALID_ARGUMENT || err)
            fail("invalid fused HC request queued");
    };
    for (unsigned width : {0, 7, 6145, 6152}) invalid(width, 1.e-20f, x, y);
    for (float eps : {0.f, -1.f, INFINITY, NAN}) invalid(16, eps, x, y);
    invalid(16, 1.e-20f, x + 1, y);
    invalid(16, 1.e-20f, x, out + 8);
    invalid(16, 1.e-20f, x, nullptr);
}

static void f5_route_quant_abi() {
    alignas(16) hm_bf16 x[8 * 32]{};
    alignas(16) hm_expert ex[7]{};
    alignas(16) hm_expert_u2 u2[6]{};
    alignas(16) float logits[8 * 6]{}, bias[6]{}, routes[8 * 6]{}, y[8 * 32]{};
    alignas(16) uint32_t ids[8 * 6]{};
    alignas(16) uint8_t scratch[65536]{};
    alignas(4) uint32_t err = 0;
    hm_context ctx{nullptr, &err};

    hm_moe_dedup d{x, ex, nullptr, nullptr, nullptr, ids, routes, scratch, sizeof(scratch), y,
                   2, 32, 32, 6, 6};
    hm_moe_dedup_u2 du{d, u2};
    du.base.m = 1;
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 0) != HM_INVALID_ARGUMENT)
        fail("u2 schedule accepted m=1");
    du.base.m = 17;
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 0) != HM_INVALID_ARGUMENT)
        fail("u2 schedule accepted m=17");
    du.base.m = 2;
    du.base.topk = 5;
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 0) != HM_INVALID_ARGUMENT)
        fail("u2 schedule accepted topk=5");
    du.base.topk = 6;
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 2) != HM_INVALID_ARGUMENT)
        fail("u2 schedule accepted round_bf16=2");
    du.routed = nullptr;
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 0) != HM_INVALID_ARGUMENT)
        fail("u2 schedule accepted null routed");
    du.routed = u2;
    du.base.scratch_bytes = 0;
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 0) != HM_INVALID_ARGUMENT)
        fail("u2 schedule accepted zero scratch");

    hm_moe m{x, ex, ids, routes, scratch, y, 1, 32, 32, 6, 1000};
    if (hm_moe_persistent_fast_route(ctx, nullptr, bias, ids, routes, m, 160, 0) != HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast_route(ctx, logits, nullptr, ids, routes, m, 160, 0) != HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast_route(ctx, logits, bias, ids, routes, m, 160, 2) != HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast_route(ctx, logits, bias, ids, routes, m, 0, 0) != HM_INVALID_ARGUMENT)
        fail("persistent_fast_route failed to reject invalid args");
    m.m = 9;
    if (hm_moe_persistent_fast_route(ctx, logits, bias, ids, routes, m, 160, 0) != HM_INVALID_ARGUMENT)
        fail("persistent_fast_route accepted m=9");
    m.m = 1;
    if (hm_moe_persistent_fast_route_u2(ctx, logits, bias, ids, routes, {m, nullptr}, 160, 0) !=
            HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast_route_u2(ctx, logits, bias, ids, routes, {m, u2}, 0, 0) !=
            HM_INVALID_ARGUMENT)
        fail("persistent_fast_route_u2 failed to reject invalid args");
#if !HM_TIER1_EAGER_FUSIONS
    // Public default build must fail closed even on valid arguments.
    du.base.scratch_bytes = sizeof(scratch);
    if (hm_topk6_dedup_schedule_u2(ctx, logits, bias, ids, routes, du, 0) != HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast_route(ctx, logits, bias, ids, routes, m, 160, 0) != HM_INVALID_ARGUMENT ||
        hm_moe_persistent_fast_route_u2(ctx, logits, bias, ids, routes, {m, u2}, 160, 0) !=
            HM_INVALID_ARGUMENT)
        fail("public default build did not fail closed on opt-in F5 APIs");
#endif
    if (err) fail("invalid F5 calls touched device_error");
}

// >>> shared index coverage (work/c11/check extracts this block verbatim)
namespace shared_index {

// One descriptor and every observable of the entries that consume it. The
// device build runs the real kernels; the check build runs a CPU model whose
// row policy and host-side validation are taken from the pinned kernel source.
struct Inputs {
    unsigned m = 0, n = 0, source = HM_SOURCE_2, stride = 0, page_count = 0;
    std::vector<uint8_t> q, pool, keys, candidates;
    std::vector<float> weights;
    std::vector<unsigned> lengths, table, candidate_ids;
    enum class Alias { none, logits, lengths, q, weights, pool, table_row0, table_row1 };
    Alias alias = Alias::none;
    bool misaligned = false;
};

struct Outputs {
    hm_status_t status = HM_OK, select_status = HM_OK;
    unsigned error = 0;
    bool launched = false;
    std::vector<float> scores;    // (m + 1) * n, one poisoned guard row past the batch
    std::vector<unsigned> peaks;  // (m + 1) * width
    std::vector<int> tokens;      // m * HM_TOP_TOKENS
    std::vector<uint8_t> mask;    // m * width
    std::vector<unsigned> blocks; // m * HM_TOP_BLOCKS
};

constexpr float kPoisonScore = -1234.5f;
constexpr unsigned kPoisonWord = 0x5a5a5a5au;
constexpr int kPoisonToken = -2;
constexpr uint8_t kPoisonMask = 0x5a;

// The backend reports a missing device instead of quietly skipping coverage.
void require_device();
Outputs run(const Inputs &in, bool shared);

constexpr unsigned kN = 641, kStride = 12, kPages = 17, kDefect = 2;

enum class Row0 { clean, absent, out_of_range };
enum class Rest { pages, absent };
enum class Keys { spread, tied };

struct Fixture {
    Inputs in;
    unsigned width = 0;
    std::vector<float> scores;    // m * n
    std::vector<unsigned> peaks;  // m * width
    std::vector<int> tokens;      // m * HM_TOP_TOKENS
    std::vector<uint8_t> mask;    // m * width
    std::vector<unsigned> blocks; // m * HM_TOP_BLOCKS
};

// Independent keys are filled from (page, slot, channel); the tied variant
// repeats one byte so every reachable score of every row is identical and the
// selector has to break ties by position and pad the rest.
Fixture make(unsigned m, unsigned source, Row0 row0, Rest rest, Keys keys = Keys::spread) {
    Fixture f;
    Inputs &in = f.in;
    const unsigned rows = source == HM_SOURCE_20 ? 128 : 64;
    in.m = m;
    in.n = kN;
    in.source = source;
    in.stride = kStride;
    in.page_count = kPages;
    in.pool.assign(size_t(kPages) * HM_KV_PAGE_BYTES, 255);
    in.q.assign(size_t(m) * 32 * HM_KEY_BYTES, 0);
    in.weights.assign(size_t(m) * 32, 0.f);
    in.lengths.assign(m, 0);
    in.table.assign(size_t(m) * kStride, UINT32_MAX);
    for (unsigned page = 0; page < kPages; ++page)
        for (unsigned i = 0; i < rows; ++i) {
            auto *v = in.pool.data() + size_t(page) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
                      (64 * source + i) * HM_KEY_BYTES;
            for (unsigned j = 0; j < 64; ++j)
                v[j] = keys == Keys::tied ? 3 : uint8_t(5 * page + 7 * i + 11 * j);
            std::fill_n(v + 64, 4, 127);
        }
    std::vector<unsigned> map(kStride, UINT32_MAX);
    for (unsigned logical = 0; logical + 1 < kStride; ++logical)
        map[logical] = (logical * 7 + 3) % kPages;
    if (row0 == Row0::absent) map[kDefect] = UINT32_MAX;
    if (row0 == Row0::out_of_range) map[kDefect] = kPages + 5;
    // Row 0 is the only row the shared entry may read. Every later row is
    // poisoned so a per-row read cannot reproduce the row 0 answer.
    for (unsigned r = 0; r < m; ++r)
        for (unsigned logical = 0; logical < kStride; ++logical) {
            unsigned page = map[logical] < kPages ? map[logical] : 0;
            in.table[size_t(r) * kStride + logical] =
                !r ? map[logical] : rest == Rest::absent ? UINT32_MAX : (page + r) % kPages;
        }
    const unsigned edge[] = {kN, 0, 1, 7, 8, 9, 127, 128, 129, 511, 512, 513, kN - 1};
    for (unsigned r = 0; r < m; ++r) {
        in.lengths[r] = r < std::size(edge) ? edge[r] : kN - r;
        unsigned head = r % 32, channel = (7 * r) % 64;
        for (unsigned h = 0; h < 32; ++h)
            std::fill_n(in.q.data() + (size_t(r) * 32 + h) * HM_KEY_BYTES + 64, 4, 127);
        in.q[(size_t(r) * 32 + head) * HM_KEY_BYTES + channel] = 2;
        in.weights[r * 32 + head] = 0x1p-5f;
    }
    f.width = (kN + 7) / 8;
    hm_kv_pages pages{in.pool.data(), in.table.data(), kStride, kPages, source};
    f.scores.assign(size_t(m) * kN, -INFINITY);
    f.peaks.assign(size_t(m) * f.width, 0);
    f.tokens.assign(size_t(m) * HM_TOP_TOKENS, -1);
    f.mask.assign(size_t(m) * f.width, 0);
    f.blocks.assign(size_t(m) * HM_TOP_BLOCKS, UINT32_MAX);
    for (unsigned r = 0; r < m; ++r) {
        unsigned len = std::min(in.lengths[r], kN);
        std::vector<float> row(kN, -INFINITY);
        // A 64-key slice never crosses a page, so one locate per slice is the
        // device's reachability rule for the whole slice.
        for (unsigned start = 0; start < len; start += 64) {
            hm::PageRow slice;
            if (!hm::locate(pages, 0, start, slice)) continue;
            for (unsigned i = start; i < std::min(len, start + 64); ++i) {
                hm::PageRow at;
                if (!hm::locate(pages, 0, i, at)) continue;
                row[i] = ref::index(in.q.data() + size_t(r) * 32 * HM_KEY_BYTES,
                                    in.pool.data() + at.key, in.weights.data() + r * 32);
            }
        }
        std::copy(row.begin(), row.end(), f.scores.begin() + size_t(r) * kN);
        for (unsigned i = 0; i < f.width; ++i)
            f.peaks[size_t(r) * f.width + i] = hm::block_key(row.data(), i, len);
        auto best = ref::best(row, HM_TOP_TOKENS);
        std::copy(best.begin(), best.end(), f.tokens.begin() + size_t(r) * HM_TOP_TOKENS);
        auto selected = ref::blocks(row, len);
        std::copy(selected.begin(), selected.end(), f.mask.begin() + size_t(r) * f.width);
        unsigned cursor = r * HM_TOP_BLOCKS;
        for (unsigned i = 0; i < f.width; ++i)
            if (selected[i]) f.blocks[cursor++] = i;
    }
    return f;
}

// The comparator: row 0 replicated into every row, scored by the real
// per-row entry. Same keys, same queries, same lengths, same dispatch.
Inputs replicated(Inputs in) {
    for (unsigned r = 1; r < in.m; ++r)
        std::copy_n(in.table.begin(), in.stride, in.table.begin() + size_t(r) * in.stride);
    return in;
}

template <class T>
void same(const std::vector<T> &got, const std::vector<T> &want, const char *what) {
    if (got.size() != want.size() ||
        std::memcmp(got.data(), want.data(), got.size() * sizeof(T)))
        fail(what);
}

void equivalence(unsigned m, unsigned source, Rest rest, Keys keys) {
    Fixture f = make(m, source, Row0::clean, rest, keys);
    Outputs got = run(f.in, true), want = run(replicated(f.in), false);
    if (got.status != HM_OK || got.select_status != HM_OK || got.error || !got.launched)
        fail("shared entry rejected a valid row0-only batch");
    if (want.status != HM_OK || want.select_status != HM_OK || want.error || !want.launched)
        fail("baseline entry rejected the replicated comparator");
    same(got.scores, want.scores, "shared scores differ from the replicated baseline");
    same(got.peaks, want.peaks, "shared maxima differ from the replicated baseline");
    same(got.tokens, want.tokens, "shared token IDs differ from the replicated baseline");
    same(got.mask, want.mask, "shared block mask differs from the replicated baseline");
    same(got.blocks, want.blocks, "shared block IDs differ from the replicated baseline");
    if (got.scores.size() != f.scores.size() + kN || got.peaks.size() != f.peaks.size() + f.width)
        fail("coverage buffers lost their guard row");
    same(std::vector<float>(got.scores.begin(), got.scores.end() - kN), f.scores,
         "shared scores disagree with the CPU oracle");
    same(std::vector<unsigned>(got.peaks.begin(), got.peaks.end() - f.width), f.peaks,
         "shared maxima disagree with the CPU oracle");
    same(got.tokens, f.tokens, "shared token IDs disagree with the CPU oracle");
    same(got.mask, f.mask, "shared block mask disagrees with the CPU oracle");
    same(got.blocks, f.blocks, "shared block IDs disagree with the CPU oracle");
    for (unsigned i = 0; i < kN; ++i)
        if (got.scores[size_t(m) * kN + i] != kPoisonScore)
            fail("a score row past the batch was written");
    for (unsigned i = 0; i < f.width; ++i)
        if (got.peaks[size_t(m) * f.width + i] != kPoisonWord)
            fail("a maxima row past the batch was written");
}

void rejected(unsigned m, unsigned source, Row0 defect) {
    Fixture f = make(m, source, defect, Rest::pages);
    Outputs got = run(f.in, true), want = run(replicated(f.in), false);
    if (got.status != HM_OK || want.status != HM_OK)
        fail("an invalid page entry changed the launch status");
    if (got.error != HM_INVALID_ARGUMENT || want.error != HM_INVALID_ARGUMENT)
        fail("an invalid page entry did not set HM_INVALID_ARGUMENT");
    same(got.scores, want.scores, "invalid page scores differ from the replicated baseline");
}

void long_row() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    f.in.lengths[2] = kN + 1;
    Outputs got = run(f.in, true), want = run(replicated(f.in), false);
    if (got.status != HM_OK || want.status != HM_OK)
        fail("a length past the context changed the launch status");
    if (got.error != HM_INVALID_ARGUMENT || want.error != HM_INVALID_ARGUMENT)
        fail("a length past the context was not rejected");
    same(got.scores, want.scores, "long row scores differ from the replicated baseline");
}

void wrapper() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    {
        Inputs in = f.in;
        in.keys.assign(size_t(kN) * HM_KEY_BYTES, 0);
        Outputs got = run(in, true);
        if (got.status != HM_INVALID_ARGUMENT || got.launched || got.error)
            fail("shared entry accepted flat keys");
        if (run(in, false).status != HM_OK) fail("baseline entry refused flat keys");
    }
    for (int mode = 0; mode < 2; ++mode) {
        Inputs in = f.in;
        if (mode)
            in.candidates.assign(size_t(in.m) * f.width, 1);
        else
            in.candidate_ids.assign(size_t(in.m) * HM_TOP_BLOCKS, UINT32_MAX);
        Outputs got = run(in, true);
        if (got.status != HM_INVALID_ARGUMENT || got.launched || got.error)
            fail("shared entry accepted a candidate filter");
        if (run(in, false).status != HM_INVALID_ARGUMENT)
            fail("baseline entry accepted a candidate filter next to maxima");
    }
}

void aliases() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    for (auto alias : {Inputs::Alias::logits, Inputs::Alias::lengths, Inputs::Alias::q,
                       Inputs::Alias::weights, Inputs::Alias::pool, Inputs::Alias::table_row0}) {
        Inputs in = f.in;
        in.alias = alias;
        if (run(in, true).status != HM_INVALID_ARGUMENT)
            fail("shared entry accepted a maxima buffer inside an input");
        if (run(replicated(in), false).status != HM_INVALID_ARGUMENT)
            fail("baseline entry accepted a maxima buffer inside an input");
    }
    {
        Inputs in = f.in;
        in.misaligned = true;
        if (run(in, true).status != HM_INVALID_ARGUMENT ||
            run(replicated(in), false).status != HM_INVALID_ARGUMENT)
            fail("an unaligned maxima buffer was accepted");
    }
    {
        // Only row 0 is read, so a maxima buffer inside row >= 1 is safe for
        // the shared entry and unsafe for the per-row entry.
        Inputs in = f.in;
        in.alias = Inputs::Alias::table_row1;
        Outputs got = run(in, true);
        if (got.status != HM_OK || got.select_status != HM_OK || got.error || !got.launched)
            fail("shared entry refused a maxima buffer outside table row 0");
        same(std::vector<float>(got.scores.begin(), got.scores.end() - kN), f.scores,
             "row0-only scores changed with a row >= 1 maxima alias");
        if (run(replicated(in), false).status != HM_INVALID_ARGUMENT)
            fail("per-row entry accepted a maxima buffer inside table row 1");
    }
}

void coverage() {
    require_device();
    // Tile heights 4, 8 and 16 with a single row, partial tiles, full tiles,
    // a zero-length row and a guard row past the batch.
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 33u})
            for (Rest rest : {Rest::pages, Rest::absent})
                equivalence(m, source, rest, Keys::spread);
    // Every reachable score equal: tie IDs and both paddings.
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {2u, 5u, 17u}) equivalence(m, source, Rest::pages, Keys::tied);
    // Invalid entries in the one row the shared entry may read.
    for (Row0 defect : {Row0::absent, Row0::out_of_range})
        for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
            for (unsigned m : {1u, 5u, 17u}) rejected(m, source, defect);
    long_row();
    wrapper();
    aliases();
}

} // namespace shared_index
// <<< shared index coverage

namespace shared_index {
namespace {

void hip_check(hipError_t status, const char *what) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    fail("shared index coverage could not run on this device");
}

struct Buffer {
    void *p = nullptr;
    explicit Buffer(size_t bytes) {
        hip_check(hipMalloc(&p, bytes ? bytes : 1), "hipMalloc");
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { static_cast<void>(hipFree(p)); }

    template <class T> void put(const std::vector<T> &v) {
        if (v.empty()) return;
        hip_check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
                  "hipMemcpy to device");
    }
    template <class T> void fill(T value, size_t count) { put(std::vector<T>(count, value)); }
    template <class T> std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        if (count)
            hip_check(hipMemcpy(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost),
                      "hipMemcpy to host");
        return v;
    }
};

} // namespace

void require_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1)
        fail("shared index coverage needs a HIP device built for TARGET_GPU_ARCH");
}

Outputs run(const Inputs &in, bool shared) {
    Outputs out;
    const unsigned width = (in.n + 7) / 8;
    const size_t score_count = size_t(in.m + 1) * in.n, peak_count = size_t(in.m + 1) * width;
    const size_t table_words = size_t(in.m) * in.stride + peak_count;
    const size_t scratch_bytes = hm_select_scratch_bytes(in.m, in.n, 0);
    Buffer q(in.q.size()), pool(in.pool.size()), keys(in.keys.size()),
        candidates(in.candidates.size()), ids(in.candidate_ids.size()),
        weights(in.weights.size() * sizeof(float)),
        lengths(in.lengths.size() * sizeof(unsigned)),
        table(table_words * sizeof(unsigned)), logits(score_count * sizeof(float)),
        maxima(peak_count * sizeof(unsigned) + 2 * sizeof(unsigned)), error(sizeof(unsigned)),
        scratch(scratch_bytes), positions(size_t(in.m) * HM_TOP_TOKENS * sizeof(int)),
        mask(size_t(in.m) * width), blocks(size_t(in.m) * HM_TOP_BLOCKS * sizeof(unsigned));

    std::vector<unsigned> host_table(table_words, 0);
    std::copy(in.table.begin(), in.table.end(), host_table.begin());
    q.put(in.q);
    pool.put(in.pool);
    keys.put(in.keys);
    candidates.put(in.candidates);
    ids.put(in.candidate_ids);
    weights.put(in.weights);
    lengths.put(in.lengths);
    table.put(host_table);
    logits.fill(kPoisonScore, score_count);
    maxima.fill(kPoisonWord, peak_count + 2);
    positions.fill(kPoisonToken, size_t(in.m) * HM_TOP_TOKENS);
    mask.fill(kPoisonMask, size_t(in.m) * width);
    blocks.fill(kPoisonWord, size_t(in.m) * HM_TOP_BLOCKS);
    scratch.fill(0u, scratch_bytes / sizeof(unsigned));
    error.fill(0u, 1);

    // The alias cases place the maxima buffer inside another caller buffer so
    // the host-side overlap rules decide the outcome before anything launches.
    unsigned *maxima_p = static_cast<unsigned *>(maxima.p);
    switch (in.alias) {
    case Inputs::Alias::none: break;
    case Inputs::Alias::logits: maxima_p = static_cast<unsigned *>(logits.p) + 1; break;
    case Inputs::Alias::lengths: maxima_p = static_cast<unsigned *>(lengths.p); break;
    case Inputs::Alias::q:
        maxima_p = reinterpret_cast<unsigned *>(static_cast<uint8_t *>(q.p) + 4);
        break;
    case Inputs::Alias::weights: maxima_p = reinterpret_cast<unsigned *>(weights.p); break;
    case Inputs::Alias::pool: maxima_p = reinterpret_cast<unsigned *>(pool.p); break;
    case Inputs::Alias::table_row0: maxima_p = static_cast<unsigned *>(table.p); break;
    case Inputs::Alias::table_row1: maxima_p = static_cast<unsigned *>(table.p) + in.stride; break;
    }
    if (in.misaligned)
        maxima_p = reinterpret_cast<unsigned *>(static_cast<uint8_t *>(maxima.p) + 1);

    hm_kv_pages pages =
        in.keys.empty() ? hm_kv_pages{static_cast<uint8_t *>(pool.p),
                                      static_cast<const unsigned *>(table.p), in.stride,
                                      in.page_count, in.source}
                        : hm_kv_pages{};
    hm_index index{static_cast<const uint8_t *>(q.p),
                   in.keys.empty() ? nullptr : static_cast<const uint8_t *>(keys.p),
                   static_cast<const float *>(weights.p),
                   static_cast<const unsigned *>(lengths.p),
                   in.candidates.empty() ? nullptr : static_cast<const uint8_t *>(candidates.p),
                   static_cast<float *>(logits.p), in.m, in.n, pages,
                   in.candidate_ids.empty() ? nullptr : static_cast<const unsigned *>(ids.p)};
    hm_context ctx{nullptr, static_cast<unsigned *>(error.p)};

    out.status = shared ? hm_index_iu8_shared_with_maxima(ctx, index, maxima_p)
                        : hm_index_iu8_with_maxima(ctx, index, maxima_p);
    if (out.status != HM_OK && out.status != HM_INVALID_ARGUMENT) {
        std::fprintf(stderr, "index launch: %s\n", hipGetErrorString(hipGetLastError()));
        fail("shared index coverage could not launch on this device");
    }
    out.launched = out.status == HM_OK;
    if (out.launched) {
        hm_selection selection{static_cast<const float *>(logits.p),
                               static_cast<const unsigned *>(lengths.p), nullptr,
                               static_cast<int *>(positions.p), static_cast<uint8_t *>(mask.p),
                               static_cast<unsigned *>(blocks.p), in.m, in.n,
                               static_cast<unsigned *>(scratch.p), scratch_bytes};
        out.select_status = hm_select_tiled_with_maxima(ctx, selection, maxima_p);
        if (out.select_status != HM_OK && out.select_status != HM_INVALID_ARGUMENT) {
            std::fprintf(stderr, "select launch: %s\n", hipGetErrorString(hipGetLastError()));
            fail("shared index coverage could not launch the selector on this device");
        }
    }
    hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
    out.error = error.get<unsigned>(1)[0];
    out.scores = logits.get<float>(score_count);
    out.tokens = positions.get<int>(size_t(in.m) * HM_TOP_TOKENS);
    out.mask = mask.get<uint8_t>(size_t(in.m) * width);
    out.blocks = blocks.get<unsigned>(size_t(in.m) * HM_TOP_BLOCKS);
    if (in.alias == Inputs::Alias::none && !in.misaligned)
        out.peaks = std::vector<unsigned>(maxima_p, maxima_p + peak_count);
    else
        out.peaks.assign(peak_count, kPoisonWord);
    return out;
}

} // namespace shared_index

int main() {
    wave_order();
    bank_map<2>();
    bank_map<4>();
    bank_map<4, true>();
    route_trace();
    shared_split_order();
    grouped_rounding();
    grouped_queue();
    persistent_tiles();
    paired_dots();
    paired_arguments();
    routing();
    fp8_layout<8, 1>();
    fp8_layout<8, 2>();
    fp8_layout<32, 1>();
    fp8_layout<32, 2>();
    maxima();
    hc_fusion();
    f5_route_quant_abi();
    shared_index::coverage();
}
