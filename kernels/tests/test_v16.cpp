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
            float prescaled = hm::expand(hm::mx_prescale(ref::bf(ref::e4(a))));
            if (hm::bits(prescaled * ref::e2(b)) != hm::bits(product))
                fail("prescaled K32 product changed");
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
    if (hm::expert_rows(2048, 384, true) != 32) fail("exactly full BM32 expanded to BM64");
    if (hm::tile_limit(2048, 384, true) != 756 ||
        hm::tile_limit(2048, 384, true) > hm::tile_capacity(2048, 384))
        fail("BM32 tile limit does not fit scratch");
    if (hm::stripe_width(4096, 5120) != 512 || hm::stripe_width(8192, 5120) != 256)
        fail("routed stripe exceeds cache budget");
    for (unsigned m : {1, 6, 12, 16, 32, 1920, 1970, 2048, 3890, 4096, 8192}) {
        for (unsigned k : {32, 160, 5120, 5152}) {
            unsigned stride = hm::stripe_width(m, k);
            if (!stride || stride > k || (stride < k && stride % 128))
                fail("invalid routed output stride");
            vector<float> stripe(6 * stride);
            for (unsigned start = 0; start < k; start += stride) {
                auto sample = [](unsigned job, unsigned c) {
                    constexpr float values[] = {0x1p25f, 1, -0x1p25f, 3, -1, 2};
                    return values[job] + float(c % 11);
                };
                unsigned ids[] = {3, 5, 0, 2, 4, 1};
                unsigned order = hm::expert_order(ids, 6);
                for (unsigned c = start; c < std::min(start + stride, k); ++c) {
                    for (unsigned j = 0; j < 6; ++j)
                        stripe.at(hm::stripe_index(j, stride, c - start)) = sample(j, c);
                    float sum = 0, want = 0;
                    for (unsigned e = 0; e < 6; ++e) {
                        sum += stripe.at(((order >> (3 * e)) & 7) * stride + c - start);
                        want += sample(std::find(ids, ids + 6, e) - ids, c);
                    }
                    if (hm::bits(sum) != hm::bits(want)) fail("striped reduction changed order");
                }
            }
        }
    }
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
    for (unsigned m : {1, 6, 12, 15, 16, 32, 48, 64, 65, 128, 512, 1920, 1970, 2048, 3890, 4096}) {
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
                if (tiles.size() > hm::tile_limit(m, experts) ||
                    tiles.size() > hm::tile_capacity(m, experts))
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
}
