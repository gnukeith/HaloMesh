#include "v14_pairs.hpp"
#include <array>
#include "v9_routes.hpp"
#include "../hip/packed.hpp"

static void decode_bits() {
    // Every escape mask in every eight-value strip, including the first
    // few escapes of the stream and groups crossing a 32-bit boundary.
    for (unsigned offset = 0; offset < 32; offset += 8)
        for (unsigned mask = 0; mask < 256; ++mask) {
            vector<hm_bf16> values(32, 120u << 7);
            for (unsigned j = 0; j < 8; ++j) {
                unsigned e = mask & (1u << j) ? 15 + j : 120 + j % 7;
                values[offset + j] = (j % 2 << 15) | (e << 7) | (j * 13);
            }
            ref::Zip z(values);
            hm_zip3 w{z.sm.data(), z.planes.data(), z.prefix.data(), z.escape.data(), 120};
            auto decoded = hm::unzip8(w, hm::zip_block(w, 0), offset);
            for (unsigned j = 0; j < 8; ++j)
                if (decoded[j] != values[offset + j]) fail("HMZ3 escape permutation");
        }
    vector<hm_bf16> raw(65536);
    std::iota(raw.begin(), raw.end(), 0);
    std::mt19937 rng(1151);
    std::shuffle(raw.begin(), raw.end(), rng);
    ref::Zip z(raw);
    hm_zip3 w{z.sm.data(), z.planes.data(), z.prefix.data(), z.escape.data(), 120};
    for (unsigned i = 0; i < raw.size(); i += 8) {
        auto v = hm::unzip8(w, hm::zip_block(w, i / 32), i);
        for (unsigned j = 0; j < 8; ++j)
            if (v[j] != raw[i + j]) fail("HMZ3 failed BF16 bit round trip");
    }
    // 249 + the escape code would carry into the adjacent byte.
    unsigned planes[] = {0x55555555, UINT32_MAX, UINT32_MAX}, prefix = 0;
    uint8_t sm[32]{}, escapes[16]{};
    hm_zip3 high{sm, planes, &prefix, escapes, 249};
    for (unsigned i = 0; i < 32; i += 8) {
        auto v = hm::unzip8(high, hm::zip_block(high, 0), i);
        for (unsigned j = 0; j < 8; ++j)
            if (v[j] != (j % 2 ? 0x7f80 : 0)) fail("carry across packed exponents");
    }
}

static void routes(unsigned m, unsigned topk, unsigned unique) {
    vector<unsigned> ids(m * topk), seen(ids.size());
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = unique - 1 - i % unique;
    for (unsigned r = 0; r < m; ++r) {
        auto *row = ids.data() + r * topk;
        unsigned order = hm::expert_order(row, unique, topk);
        if (order == UINT32_MAX) fail("valid routes rejected");
        for (unsigned i = 1; i < topk; ++i)
            if (row[(order >> (3 * i)) & 7] <= row[(order >> (3 * (i - 1))) & 7])
                fail("expert reduction order");
    }
    unsigned count = 0;
    for (unsigned i = 0; i < ids.size(); ++i) {
        hm::ExpertJobs<64> active;
        if (!hm::first_job(ids.data(), i)) continue;
        hm::collect_jobs(active, ids.data(), ids.size(), i);
        ++count;
        for (unsigned j = 0; j < active.count; ++j) {
            auto job = active.jobs[j];
            if (job >= ids.size() || ids[job] != active.id || seen[job]++)
                fail("route assigned incorrectly");
        }
    }
    if (count != unique || std::count(seen.begin(), seen.end(), 1u) != int(ids.size()))
        fail("missing deduplicated job");
    for (unsigned bad : {unique, UINT32_MAX, ids[0]}) {
        if (topk == 1 && bad < unique) continue;
        ids[topk - 1] = bad;
        if (hm::expert_order(ids.data(), unique, topk) != UINT32_MAX)
            fail("invalid ID accepted");
    }
}

static float dot(const hm_bf16 *x, const hm_bf16 *w, unsigned k, bool split) {
    float a[32][4]{}, sums[32];
    if (split) {
        for (unsigned t = 0; t < 128; ++t) {
            auto &v = a[t / 4][t % 4];
            for (unsigned j = t / 4 * 8 + t % 4; j < k; j += 256) {
                v = std::fma(hm::expand(w[j]), hm::expand(x[j]), v);
                v = std::fma(hm::expand(w[j + 4]), hm::expand(x[j + 4]), v);
            }
        }
    } else {
        for (unsigned i = 0; i < k; i += 8)
            hm::dense_accumulate(a[i / 8 % 32], w + i, x + i);
    }
    for (unsigned l = 0; l < 32; ++l)
        sums[l] = (a[l][0] + a[l][1]) + (a[l][2] + a[l][3]);
    for (unsigned d = 16; d; d /= 2)
        for (unsigned i = 0; i < d; ++i) sums[i] += sums[i + d];
    return sums[0];
}

static void dense(unsigned k) {
    constexpr unsigned n = 7;
    std::mt19937 rng(1151);
    vector<hm_bf16> x(64 * k), w(n * k), decoded(n * k);
    for (auto *v : {&x, &w})
        for (auto &a : *v) a = ref::bf((int(rng() % 8193) - 4096) / 1024.f);
    ref::Zip z(w);
    hm_zip3 zip{z.sm.data(), z.planes.data(), z.prefix.data(), z.escape.data(), 120};
    for (unsigned i = 0; i < w.size(); i += 32) {
        auto p = hm::zip_block(zip, i / 32);
        for (unsigned j = i; j < i + 32; j += 8) {
            auto strip = hm::unzip8(zip, p, j);
            for (unsigned d = 0; d < 8; ++d) decoded[j + d] = strip[d];
        }
    }
    if (w != decoded) fail("decoded matrix differs");
    for (unsigned m = 1; m <= 16; ++m) {
        for (unsigned r = 0; r < m; ++r) {
            auto *a = x.data() + r * k;
            for (unsigned c = 0; c < n; ++c) {
                float raw = dot(a, w.data() + c * k, k, false);
                float split = dot(a, w.data() + c * k, k, true);
                float packed = dot(a, decoded.data() + c * k, k, false);
                if (hm::bits(raw) != hm::bits(split) || hm::bits(raw) != hm::bits(packed) ||
                    hm::bf16(split) != ref::bf(raw))
                    fail("dense split or HMZ3 accumulation changed");
            }
        }
    }
    Errors{}.exact(ref::dense(x, decoded, k), ref::dense(x, w, k));
    unsigned ids[] = {6u, 0u, 3u, 3u, 4u, n, UINT32_MAX};
    for (unsigned j = 0; j < std::size(ids); ++j) {
        unsigned i = hm::indexed_row(ids, j, n);
        if (i != (ids[j] < n ? ids[j] : UINT32_MAX)) fail("indexed GEMV bounds");
        if (i < n)
            Errors{}.compare(dot(x.data(), decoded.data() + i * k, k, false),
                             dot(x.data(), w.data() + i * k, k, true));
    }
}

template <bool EightBit, unsigned Lanes> static void weight_panels() {
    using Panel = hm::WeightPanel<EightBit, Lanes>;
    constexpr unsigned bytes = EightBit ? 32 : 16;
    static_assert(Panel::depth * bytes == Lanes * 16);
    for (unsigned blocks : {1, 2, 3, 4, 5, 24, 160, 161}) {
        for (unsigned z = 0; z < blocks; z += Panel::depth) {
            unsigned valid = std::min(Panel::depth, blocks - z);
            for (unsigned t = 0; t < 256; ++t) {
                Panel p(t);
                unsigned offset = p.block * bytes + p.half * 16;
                if (offset != (t % Lanes) * 16 || (p.block < valid) != (offset < valid * bytes))
                    fail("weight load crossed a row or selected the wrong scale");
            }
        }
    }
}

static void panels() {
    for (unsigned m : {64, 512, 2048}) {
        if (hm::wide_prefill(false, m, 1280, 5120) || hm::wide_prefill(false, m, 2047, 5120) ||
            hm::wide_prefill(false, m, 5120, 1280) || !hm::wide_prefill(false, m, 2048, 2048) ||
            !hm::wide_prefill(false, m, 5120, 5120) || !hm::wide_prefill(true, m, 1280, 5120))
            fail("dense prefill tile selection");
    }
    // All 256 byte codes, including negative zero. Any lane can receive
    // any byte, so its bank must be independent of both nibbles.
    unsigned lut[64 * 32];
    for (unsigned i = 0; i < std::size(lut); ++i)
        lut[i] = v14::fp4_pair_magnitude(i / 32);
    for (unsigned byte = 0; byte < 256; ++byte)
        for (unsigned lane = 0; lane < 32; ++lane) {
            auto address = v14::fp4_pair_index(byte, lane);
            if (address >= std::size(lut) || address % 32 != lane)
                fail("FP4 pair LUT bank conflict");
            if (v14::fp4_lookup(lut, byte, lane) != hm::fp4_bf16(byte).lo)
                fail("FP4 pair LUT changed BF16 bits");
        }
    for (unsigned first = 0; first < 512; first += 8) {
        unsigned banks = 0;
        for (unsigned lane = first; lane < first + 8; ++lane) {
            auto r = hm::prefill_row(lane / 16, lane % 16);
            banks |= 1u << (r % 8);
        }
        if (banks != 255) fail("long-K panel bank conflict");
    }
    for (unsigned code = 0; code < 65536; ++code) {
        unsigned word = code | ((code ^ 0xa55a) << 16);
        auto pair = hm::fp8_bf16x4(word);
        if (pair.lo != hm::fp8_bf16_pair(code) || pair.hi != hm::fp8_bf16_pair(word >> 16))
            fail("packed E4M3 expansion");
    }
    weight_panels<false, 1>();
    weight_panels<false, 2>();
    weight_panels<false, 4>();
    weight_panels<true, 4>();
    for (unsigned m : {33, 48, 63, 64}) {
        if (hm::gemm_cols(m, 768) != 16 || hm::gemm_cols(m, 5120) > 64)
            fail("underfilled small GEMM grid");
    }
    if (hm::gemm_cols(65, 768) != 64) fail("underfilled two-row GEMM grid");
    if (hm::gemm_cols(512, 768) != 128 || hm::gemm_cols(2048, 1024) != 128)
        fail("large GEMM tile lost");

    // Each 16-byte store uses four banks. A group of eight lanes must
    // cover all 32 banks, both on the producer and the WMMA reader side.
    for (unsigned t = 0; t < 256; t += 8) {
        unsigned stores = 0, loads[4]{};
        for (unsigned i = t; i < t + 8; ++i) {
            auto r = hm::strip_row(i / 4, i % 4);
            if (r >= 64) fail("strip outside LDS panel");
            stores |= 1u << (r % 8);
            for (unsigned j = 0; j < 4; ++j)
                loads[j] |= 1u << (hm::strip_row(i, j) % 8);
        }
        if (stores != 255 || std::count(loads, loads + 4, 255u) != 4)
            fail("conflicting LDS strips");
    }

    for (unsigned experts : {6, 17, 384, 512}) {
        size_t previous = 0;
        for (unsigned m = 1; m <= 65535; ++m) {
            unsigned rows = hm::expert_rows(m, experts);
            unsigned active = std::min(6 * m, experts);
            unsigned bound = active + (6 * m - active) / rows;
            if (bound > hm::tile_limit(m, experts) ||
                hm::tile_limit(m, experts) > hm::tile_capacity(m, experts))
                fail("expert tile overflow");
            auto bytes = hm_moe_grouped_scratch_bytes(m, 32, 32, experts);
            if (bytes < previous) fail("scratch cannot hold a smaller batch");
            previous = bytes;
            if (6 * m <= 16 * experts && rows > 16) fail("oversized sparse expert tile");
        }
    }
}

static void tiles() {
    for (bool deep : {false, true})
        for (unsigned nx : {1, 3, 4, 8, 10, 40, 96})
            for (unsigned ny = 1; ny <= 33; ++ny) {
                vector<unsigned> seen(nx * ny);
                for (unsigned y = 0; y < ny; ++y)
                    for (unsigned x = 0; x < nx; ++x) {
                        auto t = hm::swizzle(x, y, nx, ny, deep);
                        if (t.row >= ny || t.col >= nx || seen[t.row * nx + t.col]++)
                            fail("tile swizzle is not a permutation");
                        if (!deep || nx % 4 || ny % 4) continue;
                        unsigned size = nx % 8 || ny % 8 ? 4 : 8;
                        unsigned group = (y * nx + x) / (size * size);
                        if ((t.row / size) * (nx / size) + t.col / size != group)
                            fail("workgroup escaped its reuse region");
                    }
            }
}

// Use more mantissa bits than E4M3 can hold. Keep the scaled products
// on a small binary grid so reduction order cannot hide a rounding error.
static void grouped_fp8(unsigned m, unsigned k = 96) {
    constexpr unsigned groups = 3, n = 35;
    unsigned stride = ((n + 31) / 32) * (k / 32);
    vector<hm_bf16> x(m * groups * k), got(m * groups * n), want(got.size());
    vector<uint8_t> data(groups * n * k), scales(groups * stride);
    std::mt19937 rng(1151);
    for (auto &a : x) a = ref::bf((int(rng() % 513) - 256) / 256.f);
    for (auto &a : data) a = (rng() & 0x80) | (48 + rng() % 16);
    for (auto &a : scales) a = 125 + rng() % 4;
    for (unsigned g = 0; g < groups; ++g) {
        vector<hm_bf16> packed(m * k);
        for (unsigned r = 0; r < m; ++r)
            std::copy_n(x.begin() + (r * groups + g) * k, k, packed.begin() + r * k);
        auto w = data.begin() + g * n * k, s = scales.begin() + g * stride;
        auto out = ref::project(packed, {w, w + n * k}, {s, s + stride}, n, k, true);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned c = 0; c < n; ++c) want[(r * groups + g) * n + c] = ref::bf(out[r * n + c]);
    }
    vector<float> activation(x.size());
    for (size_t i = 0; i < x.size(); i += 32) {
        float peak = 1.e-4f;
        for (unsigned j = 0; j < 32; ++j)
            peak = std::max(peak, std::abs(hm::expand(x[i + j])));
        float scale = hm::activation_scale(peak);
        for (unsigned j = 0; j < 32; ++j) {
            float a = hm::expand(x[i + j]) * hm::inverse_activation_scale(scale);
            activation[i + j] = hm::expand(hm::round_e4m3(a)) * scale;
        }
    }
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned c = 0; c < n; ++c) {
            vector<float> sums(m);
            for (unsigned j = 0; j < k; ++j) {
                auto v = hm::fp8(data[(g * n + c) * k + j]) *
                         hm::scale(scales[g * stride + (c / 32) * (k / 32) + j / 32]);
                for (unsigned r = 0; r < m; ++r)
                    sums[r] += v * activation[(r * groups + g) * k + j];
            }
            for (unsigned r = 0; r < m; ++r) got[(r * groups + g) * n + c] = hm::bf16(sums[r]);
        }
    Errors{}.exact(got, want);
}

static void moe(unsigned m, unsigned topk, unsigned experts, bool native) {
    constexpr unsigned k = 64, h = 96;
    std::mt19937 rng(1151);
    vector<hm_bf16> x(m * k), bf[3];
    for (auto &a : x) a = ref::bf((int(rng() % 17) - 8) / 8.f);
    for (auto &w : bf) {
        w.resize(k * h);
        for (auto &v : w) v = ref::bf((int(rng() % 9) - 4) / 2.f);
    }
    vector<std::array<v6::Matrix, 3>> w(experts + 1);
    for (unsigned id = 0; id <= experts; ++id)
        for (auto &a : w[id]) {
            bool shared = id == experts;
            a.data.resize(k * h / (shared ? 1 : 2));
            a.scales.resize(k * h / (shared ? 1024 : 32));
            for (auto &v : a.data) v = shared ? 48 + rng() % 16 : rng();
            for (auto &v : a.scales) v = 120 + rng() % 6;
        }
    vector<unsigned> ids(m * topk);
    vector<float> route(ids.size());
    for (unsigned j = 0; j < ids.size(); ++j) {
        ids[j] = experts - 1 - j % experts;
        route[j] = (1 + rng() % 15) / 16.f;
    }
    vector<float> want(m * k), partial((m + ids.size()) * k);
    auto compute = [&](unsigned id, unsigned row, unsigned slot, bool scheduled) {
        vector<hm_bf16> a(x.begin() + row * k, x.begin() + (row + 1) * k);
        bool shared = id == experts, raw = shared && native;
        float weight = shared ? 1.f : route[slot];
        if (!scheduled && !raw) {
            vector<float> out(k);
            ref::expert(a, w[id][0], w[id][1], w[id][2], h, shared, weight, out);
            for (unsigned j = 0; j < k; ++j) want[row * k + j] += out[j];
            return;
        }
        auto project = [&](unsigned q, const vector<hm_bf16> &input, unsigned n) {
            if (raw) return ref::dense(input, bf[q], input.size());
            return ref::project(input, w[id][q].data, w[id][q].scales, n, input.size(), shared);
        };
        auto gate = project(0, a, h), up = project(1, a, h);
        vector<hm_bf16> mid(h);
        for (unsigned j = 0; j < h; ++j)
            mid[j] = scheduled ? hm::bf16(hm::projected_swiglu(gate[j], up[j]) * weight)
                               : ref::bf(ref::swiglu(ref::expand(ref::bf(gate[j])),
                                                     ref::expand(ref::bf(up[j]))) * weight);
        auto down = project(2, mid, k);
        for (unsigned j = 0; j < k; ++j) {
            if (scheduled)
                partial[(shared ? row : m + slot) * k + j] = hm::expand(hm::bf16(down[j]));
            else
                want[row * k + j] += ref::expand(ref::bf(down[j]));
        }
    };
    for (unsigned r = 0; r < m; ++r) {
        for (unsigned id = 0; id < experts; ++id)
            for (unsigned j = r * topk; j < (r + 1) * topk; ++j)
                if (ids[j] == id) compute(id, r, j, false);
        compute(experts, r, 0, false);
        compute(experts, r, 0, true);
    }
    if (m <= 64) {
        for (unsigned i = 0; i < ids.size(); ++i) {
            hm::ExpertJobs<64> a;
            if (!hm::first_job(ids.data(), i)) continue;
            hm::collect_jobs(a, ids.data(), ids.size(), i);
            for (unsigned j = 0; j < a.count; ++j)
                compute(a.id, a.jobs[j] / topk, a.jobs[j], true);
        }
    } else {
        v9::Routes csr(ids, experts);
        unsigned rows = hm::expert_rows(m, experts);
        for (unsigned e = 0; e < experts; ++e)
            for (unsigned start = csr.offsets[e]; start < csr.offsets[e + 1]; start += rows) {
                unsigned end = std::min(start + rows, csr.offsets[e + 1]);
                for (unsigned base = start; base < end; base += 16)
                    for (unsigned j = base; j < std::min(base + 16, end); ++j)
                        compute(e, csr.jobs[j] / topk, csr.jobs[j], true);
            }
    }
    for (unsigned r = 0; r < m; ++r) {
        unsigned order = hm::expert_order(ids.data() + r * topk, experts, topk);
        for (unsigned c = 0; c < k; ++c) {
            float sum = 0;
            for (unsigned j = 0; j < topk; ++j)
                sum += partial[(m + r * topk + ((order >> (3 * j)) & 7)) * k + c];
            Errors{}.compare(sum + partial[r * k + c], want[r * k + c]);
        }
    }
}

static void arguments() {
    auto bytes = hm_moe_decode_dedup_scratch_bytes;
    if (!bytes(16, 65536, 65536, 512, 8) || !bytes(17, 32, 32, 8, 8) ||
        !bytes(64, 65536, 65536, 512, 8) || bytes(65, 32, 32, 8, 8) ||
        bytes(0, 32, 32, 6, 6) || bytes(1, 32, 32, 3, 4) || bytes(1, 32, 32, 513, 3) ||
        bytes(1, 32, 32, 9, 9) || bytes(1, 32, 32, 6, 0) || bytes(1, 33, 32, 3, 3) ||
        bytes(1, 32, 31, 3, 3))
        fail("invalid dedup dimensions");
    unsigned error = 0, ids[3]{};
    hm_context c{nullptr, &error};
    alignas(16) hm_bf16 x[32]{};
    float y[32]{}, routes[3]{};
    hm_expert experts[4]{};
    vector<uint8_t> scratch(bytes(1, 32, 32, 3, 3));
    hm_moe_dedup p{x, experts, x, nullptr, x, ids, routes, scratch.data(), scratch.size(),
                   y, 1, 32, 32, 3, 3};
    auto invalid = [&](hm_status_t status) {
        if (status != HM_INVALID_ARGUMENT || error) fail("invalid arguments queued");
    };
    invalid(hm_moe_decode_dedup(c, p));
    for (unsigned m : {17, 49, 64}) {
        auto large = p;
        large.m = m;
        large.shared_w3_bf16 = x;
        large.scratch_bytes = bytes(m, 32, 32, 3, 3) - 1;
        invalid(hm_moe_decode_dedup(c, large));
    }
    p.shared_w3_bf16 = x;
    --p.scratch_bytes;
    invalid(hm_moe_decode_dedup(c, p));
    invalid(hm_fp8_ue8m0_grouped_gemm_bf16(c, x, {}, x, 1, 1, 1, 32));
    invalid(hm_fp8_ue8m0_grouped_gemm_bf16(c, x, {}, x, 6, 0, 1, 32));
    invalid(hm_bf16_gemv_indexed(c, x, x, nullptr, y, 3, 1, 32));
    invalid(hm_zip3_gemv_indexed(c, x, {}, ids, y, 3, 0, 32));
    invalid(hm_zip3_gemm(c, x, {}, y, 1, 1, 32));
    invalid(hm_zip3_gemm_bf16(c, x, {}, x, 1, 1, 32));
    invalid(hm_zip3_gemv_bf16(c, x, {}, x, 1, 32));
    size_t grouped = hm_moe_grouped_scratch_bytes(2048, 5120, 768, 384);
    if (!grouped || grouped > (160u << 20)) fail("grouped scratch budget");
    std::printf("scratch bytes grouped=%zu dedup M6=%zu M12=%zu\n", grouped,
                bytes(6, 5120, 768, 384, 6), bytes(12, 5120, 768, 384, 6));
}

int main() {
    arguments();
    for (unsigned m = 1; m <= 16; ++m)
        for (unsigned topk = 1; topk <= 8; ++topk)
            for (unsigned u = topk; u <= m * topk; ++u) routes(m, topk, u);
    for (unsigned m = 17; m <= 64; ++m)
        for (unsigned topk = 1; topk <= 8; ++topk)
            for (unsigned u : {topk, topk + 1, m * topk / 2, m * topk}) routes(m, topk, u);
    decode_bits();
    panels();
    tiles();
    for (unsigned k : {96, 2048, 2080, 5120}) dense(k);
    for (unsigned m : {1, 2, 3, 4, 5, 6, 7, 8, 16, 64}) grouped_fp8(m);
    grouped_fp8(6, 4096);
    moe(1, 6, 6, false);
    moe(6, 6, 18, false);
    moe(12, 6, 26, false);
    moe(16, 3, 3, true);
    moe(6, 3, 18, true);
    moe(48, 6, 384, false);
    moe(49, 6, 19, false);
    moe(64, 6, 384, false);
    moe(64, 8, 8, true);
    moe(128, 6, 384, false);
    moe(128, 6, 200, false);
    moe(67, 6, 6, false);
    moe(512, 6, 384, false);
    moe(512, 6, 96, false);
}
