#include "v9_routes.hpp"
#include "../hip/pages.hpp"
#include <array>

static void arguments() {
    size_t bytes = hm_moe_grouped_scratch_bytes(2048, 5120, 768, 384);
    std::printf("grouped scratch %zu bytes\n", bytes);
    if (!bytes || bytes > (160u << 20) || hm_moe_grouped_scratch_bytes(0, 32, 32, 6) ||
        hm_moe_grouped_scratch_bytes(1, 31, 32, 6) || hm_moe_grouped_scratch_bytes(1, 32, 33, 6) ||
        hm_moe_grouped_scratch_bytes(1, 32, 32, 5) ||
        hm_moe_grouped_scratch_bytes(1, 32, 32, 513) ||
        hm_moe_grouped_scratch_bytes(UINT32_MAX, 32, 32, 6))
        fail("bad scratch bounds");
    alignas(16) hm_bf16 x[32]{};
    hm_expert experts[7]{};
    unsigned error = 0, offsets[7]{}, jobs[6]{};
    float routes[6]{}, y[32]{};
    vector<uint8_t> scratch(hm_moe_grouped_scratch_bytes(1, 32, 32, 6));
    hm_moe_grouped p{x, experts, offsets, jobs, routes, scratch.data(), scratch.size(),
                     y, 1,       32,      32,   6};
    auto invalid = [&](hm_moe_grouped a) {
        if (hm_moe_grouped_prefill({nullptr, &error}, a) != HM_INVALID_ARGUMENT || error)
            fail("invalid grouped arguments queued");
    };
    hm::GroupedScratch layout(p);
    auto *end = reinterpret_cast<uint8_t *>(layout.tiles + hm::tile_capacity(p.m, p.experts));
    if (end != scratch.data() + scratch.size()) fail("scratch size disagrees with layout");
    for (float value : {INFINITY, -INFINITY, NAN})
        if (hm::valid_grouped_input(value, .5f) || hm::valid_grouped_input(1.f, value))
            fail("nonfinite grouped input accepted");
    auto q = p;
    q.scratch_bytes--;
    invalid(q);
    q = p;
    q.scratch = scratch.data() + 1;
    invalid(q);
    q = p;
    q.x++;
    invalid(q);
    q = p;
    q.jobs = nullptr;
    invalid(q);
    q = p;
    q.expert = nullptr;
    invalid(q);
    q = p;
    q.routes = nullptr;
    invalid(q);
    q = p;
    q.offsets = nullptr;
    invalid(q);
    q = p;
    q.y = nullptr;
    invalid(q);
}

// Simulate the four depth partitions and the 64-key online softmax on CPU.
// This checks the reduction layout, not the instruction's internal rounding.
static float attention_math(hm_attention p) {
    auto expected = ref::attention(p);
    vector<uint8_t> got(expected.size());
    auto rotate = [&](hm_bf16 *v, int pos) {
        for (unsigned i = 0; i < 32; ++i) {
            float phase = pos * hm::frequency(p.layer, i);
            unsigned d = 448 + 2 * i;
            float x = hm::expand(v[d]), y = hm::expand(v[d + 1]);
            v[d] = hm::bf16(x * std::cos(phase) - y * std::sin(phase));
            v[d + 1] = hm::bf16(y * std::cos(phase) + x * std::sin(phase));
        }
    };
    auto check = [&](unsigned row, unsigned h, unsigned r) {
        size_t head = size_t(r) * p.heads + h;
        unsigned pos = p.positions[r];
        hm_bf16 query[512];
        std::copy_n(p.q + head * 512, 512, query);
        rotate(query, pos);
        float high = -INFINITY, denom = 0, acc[512]{};
        for (unsigned first = 0; first < p.width; first += 64) {
            float old = high, score[64];
            for (unsigned j = 0; j < 64; ++j) {
                unsigned index = first + j;
                score[j] = -INFINITY;
                int key = index < p.width ? hm::attention_index(p, row, index) : -1;
                if (key < 0) continue;
                float split[4]{};
                for (unsigned d = 0; d < 448; ++d)
                    split[d / 128] += hm::expand(query[d]) * hm::expand(p.kv[key * 512 + d]);
                float dot = ((split[0] + split[1]) + split[2]) + split[3];
                for (unsigned d = 448; d < 512; ++d)
                    dot += hm::expand(query[d]) * hm::expand(p.kv[key * 512 + d]);
                score[j] = dot / std::sqrt(512.f);
                high = std::max(score[j], high);
            }
            if (high == -INFINITY) continue;
            float factor = std::exp(old - high);
            denom *= factor;
            for (float &a : acc) a *= factor;
            for (unsigned j = 0; j < 64 && first + j < p.width; ++j) {
                int key = hm::attention_index(p, row, first + j);
                if (key < 0) continue;
                float prob = std::exp(score[j] - high);
                denom += prob;
                for (unsigned d = 0; d < 512; ++d)
                    acc[d] += hm::expand(hm::bf16(prob)) * hm::expand(p.kv[key * 512 + d]);
            }
        }
        hm_bf16 out[512]{};
        if (denom) {
            float delta = p.sink[h] - high;
            float s = delta > 80 ? std::exp(-.5f * delta) : 1.f;
            float div = delta > 80 ? 1.f + (denom * s) * s : denom + std::exp(delta);
            for (unsigned i = 0; i < 512; ++i) out[i] = hm::bf16((acc[i] * s) * s / div);
        }
        rotate(out, -int(pos));
        for (unsigned i = 0; i < 512; i += 32) {
            float peak = 1.e-4f;
            for (unsigned j = 0; j < 32; ++j)
                peak = std::max(peak, std::abs(hm::expand(out[i + j])));
            auto *dst = got.data() + head * HM_WINDOW_BYTES;
            auto code = dst[512 + i / 32] = hm::ceil_scale(peak / 448.f);
            for (unsigned j = 0; j < 32; ++j)
                dst[i + j] = hm::encode8(hm::expand(out[i + j]) / hm::scale(code));
        }
    };
    for (unsigned row = 0; row < p.m; ++row) {
        bool shared = p.m > 16 && hm::same_attention_keys(p, row, 0, 1);
        for (unsigned first_head = 0; first_head < p.heads; first_head += 32)
            for (unsigned pack = 0; pack < 2; ++pack) {
                auto tile = hm::attention_group(row, first_head, pack, shared);
                if (shared && tile.row != (row & ~1u) + pack) fail("shared query row lost");
                for (unsigned j = 0; j < 16 && tile.col + j < p.heads; ++j)
                    check(row, tile.col + j, tile.row);
            }
    }
    Errors e;
    e.exact(got, expected);
    return e.abs;
}

static float attention(std::mt19937 &rng, unsigned width, unsigned heads, bool masked) {
    auto input = [&] { return ref::bf((int(rng() % 17) - 8) / 8.f); };
    vector<hm_bf16> q(heads * 512), kv(width * 512);
    std::generate(q.begin(), q.end(), input);
    std::generate(kv.begin(), kv.end(), input);
    vector<int> ids(width);
    std::iota(ids.begin(), ids.end(), 0);
    if (masked) std::fill_n(ids.begin(), 64, -1);
    unsigned pos = 112;
    uint16_t tree = 0x5055;
    vector<float> sink(heads, .5f);
    sink[0] = 95;
    hm_attention p{q.data(),   kv.data(), ids.data(), &pos,  sink.data(), masked ? &tree : nullptr,
                   nullptr,    1,         heads,      width, width,       2,
                   width - 16, {},        nullptr,    0};
    return attention_math(p);
}

static void paired_attention(unsigned m, unsigned heads, unsigned width) {
    constexpr unsigned n = 701;
    std::mt19937 rng(1151);
    vector<hm_bf16> q(m * heads * 512), kv(n * 512);
    for (auto *v : {&q, &kv})
        for (auto &x : *v) x = ref::bf((int(rng() % 17) - 8) / 8.f);
    vector<unsigned> pos(m);
    vector<float> sink(heads, .5f);
    vector<int> ids(m * width);
    for (unsigned r = 0; r < m; ++r) {
        pos[r] = HM_CONTEXT_MAX - m + r;
        for (unsigned j = 0; j < width; ++j) {
            unsigned base = r % 4 < 2 ? (r & ~1u) : r;
            ids[r * width + j] = base == 2 || j % 13 == 0 ? -1 : int((base * 37 + j * 17) % n);
        }
    }
    // A mismatch beyond the first wave and an empty leading softmax tile.
    ids[width * 6 - 1] = -1;
    std::fill_n(ids.begin() + width * 7, 64, -1);
    hm_attention p{q.data(), kv.data(), ids.data(), pos.data(), sink.data(), nullptr,
                   nullptr, m, heads, n, width, 2, 0, {}, nullptr, 0};
    for (unsigned r = 0; r < m; ++r) {
        bool shared = true;
        for (unsigned t = 0; t < 512; ++t) shared &= hm::same_attention_keys(p, r, t, 512);
        auto first = ids.begin() + r * width;
        bool expected = (r ^ 1) < m &&
                        std::equal(first, first + width, ids.begin() + (r ^ 1) * width);
        if (shared != expected) fail("wrong shared key list");
    }
    std::printf("paired attention M=%u H=%u W=%u packed max_abs=%.9g\n",
                m, heads, width, attention_math(p));
}

static void attention_rounding() {
    // This synthetic softmax step straddles a BF16 midpoint. Rounding the
    // product before adding the first probability changes the E4M3 byte.
    constexpr float previous = 0x1.9baecap+5f, change = 0x1.563dcep-1f;
    constexpr float numerator = 0x1.c7e47cp+0f;
    float probabilities[64]{0x1.f6edap-1f, 1.f};
    auto packed = [&](float sum) {
        return hm::encode8(hm::expand(hm::bf16(numerator / sum)) * 1024.f);
    };
    float split = previous * change;
    for (float value : probabilities) split += value;
    float sum = hm::attention_denom(previous, change, probabilities);
    if (hm::bits(split) != 0x42118594 || packed(split) != 101 ||
        hm::bits(sum) != 0x42118595 || packed(sum) != 100)
        fail("attention denominator lost the first FMA");
}

static void attention_layout() {
    unsigned prob[32][64]{};
    for (unsigned h = 0; h < 32; ++h)
        for (unsigned i = 0; i < 64; ++i) {
            unsigned j = hm::attention_probability(h, i);
            if (j >= 64 || (j ^ i) % 8 || hm::attention_probability(h, j) != i)
                fail("invalid probability strip");
            prob[h][j] = 64 * h + i;
        }
    for (unsigned first = 0; first < 32; first += 8)
        for (unsigned i = 0; i < 64; i += 8) {
            unsigned banks = 0;
            for (unsigned h = first; h < first + 8; ++h) {
                unsigned j = hm::attention_probability(h, i);
                banks |= 1u << (j / 8);
                for (unsigned a = 0; a < 8; ++a)
                    if (prob[h][j + a] != 64 * h + i + a) fail("probability order");
            }
            if (banks != 255) fail("probability strip bank collision");
        }
    for (unsigned wave = 0; wave < 16; ++wave)
        for (unsigned half = 0; half < 2; ++half)
            for (unsigned i = 0; i < 4; ++i) {
                unsigned q[2]{hm::attention_slice(wave, half, i), hm::attention_slice(wave, half ^ 1, i)};
                for (unsigned h = 0; h < 2; ++h)
                    if (q[h ^ half] != 128 * (wave % 4) + 32 * i + 16 * h)
                        fail("half-wave Q order");
            }

    // Verify attention_prefill v2 direct part-0 value staging & 384-thread first_k split
    // are exact bijections matching the original transpose(0) and first_k(512) maps.
    unsigned part0_hits[16][512]{};
    unsigned first_k_hits[384]{};
    for (unsigned t = 0; t < 512; ++t) {
        unsigned wave = t / 32, half = (t / 16) % 2;
        unsigned key = (wave / 4) * 16 + t % 16, channel = (wave % 4) * 128;
        if (t < 128) {
            unsigned pk = t % 16, pc = (t / 32) * 128, ph = (t / 16) % 2;
            if (pk != key || pc != channel || ph != half || key / 16 != 0)
                fail("attention_prefill v2 part-0 mapping mismatch");
            for (unsigned idx = 0; idx < 4; ++idx)
                for (unsigned c = 0; c < 16; ++c)
                    if (part0_hits[pk][pc + 32 * idx + 16 * ph + c]++)
                        fail("attention_prefill v2 part-0 duplicate write");
        } else {
            if (key / 16 == 0 || first_k_hits[t - 128]++)
                fail("attention_prefill v2 first_k_384 index mismatch");
        }
    }
    for (unsigned k = 0; k < 16; ++k)
        for (unsigned c = 0; c < 512; ++c)
            if (part0_hits[k][c] != 1) fail("attention_prefill v2 part-0 missed element");
    for (unsigned i = 0; i < 384; ++i)
        if (first_k_hits[i] != 1) fail("attention_prefill v2 first_k_384 missed thread");
}

static void shared_prefill() {
    constexpr unsigned m = 2048, heads = 24, width = 640, n = 3072;
    vector<int> ids(m * width);
    vector<hm_bf16> kv(n * 512), q(m * heads * 512), gathered(width * 512);
    vector<unsigned> pos(m);
    vector<float> sink(heads, .5f);
    std::mt19937 rng(1151);
    for (auto *v : {&kv, &q})
        for (auto &x : *v) x = ref::bf((int(rng() % 17) - 8) / 8.f);
    hm_attention p{q.data(), kv.data(), ids.data(), pos.data(), sink.data(), nullptr,
                   nullptr, m, heads, n, width, 2, 0, {}, nullptr, 0};
    if (hm::attention_keys(p.m, p.heads) != 16 || hm::attention_keys(1, 24) != 32 ||
        hm::attention_keys(m, 15) != 0)
        fail("shared prefill dispatch");
    for (unsigned i = 0; i < 65536; ++i) {
        unsigned lo = i | ((65535 - i) << 16), hi = rng();
        auto v = hm::attention_channels(lo, hi);
        if (v.lo != (i | (hi << 16)) || v.hi != ((lo >> 16) | (hi & 0xffff0000u)))
            fail("transposed BF16 channels");
    }
    for (unsigned r = 0; r < m; ++r) {
        pos[r] = n - m + r;
        for (unsigned j = 0; j < width; ++j) ids[r * width + j] = (r * 37 + j * 17) % n;
    }
    vector<int> direct(width);
    std::iota(direct.begin(), direct.end(), 0);
    for (unsigned r = 0; r < m; ++r) {
        bool check = r == 0 || r == m / 2 || r == m - 1;
        for (unsigned j = 0; j < width; ++j) {
            int k = hm::attention_index(p, r, j);
            if (k != ids[r * width + j]) fail("shared KV row stride");
            if (check) std::copy_n(kv.data() + k * 512, 512, gathered.data() + j * 512);
        }
        if (!check) continue;
        auto row = p;
        row.m = 1;
        row.q += r * heads * 512;
        row.positions += r;
        row.indices += r * width;
        auto expected = ref::attention(row);
        row.indices = direct.data();
        row.kv = gathered.data();
        row.n = width;
        Errors{}.exact(ref::attention(row), expected);
    }
    for (int k : {-2, -1, int(n - 1), int(n)}) {
        ids.back() = k;
        if (hm::attention_index(p, m - 1, width - 1) != (k == int(n) ? -2 : k))
            fail("shared KV index bound");
    }
}

// Check every output for a partial tile. For large shapes exercise every
// tile and sample its corners so the scalar oracle stays practical in CTest.
static void dense(unsigned m, unsigned n, unsigned k) {
    std::mt19937 rng(1151);
    auto input = [&] { return ref::bf((int(rng() % 65) - 32) / 32.f); };
    vector<hm_bf16> x(m * k), w(n * k);
    std::generate(x.begin(), x.end(), input);
    std::generate(w.begin(), w.end(), input);
    unsigned rows = m <= 64 ? 64 : 128;
    Errors e;
    vector<uint8_t> seen(m * n);
    auto check = [&](unsigned r, unsigned c) {
        if (r >= m || c >= n) return;
        if (seen[r * n + c]++) fail("duplicate dense output");
        if (k >= 1280 && ((r % rows && r % rows != rows - 1) || (c % 128 && c % 128 != 127)))
            return;
        float got = 0, want = 0;
        for (unsigned z = 0; z < k; z += 16) {
            float part = 0;
            for (unsigned a = z; a < z + 16; ++a) {
                float u = ref::expand(x[r * k + a]), v = ref::expand(w[c * k + a]);
                want = std::fma(u, v, want);
                part += u * v;
            }
            got += part;
        }
        e.compare(got, want, 2.e-5f);
        if (hm::bf16(got) != ref::bf(want)) fail("dense BF16 cast");
    };
    for (unsigned row = 0; row < m; row += rows)
        for (unsigned col = 0; col < n; col += 128)
            for (unsigned t = 0; t < rows * 2; ++t) {
                unsigned r = row + t / 64 * 32 + t / 16 % 2;
                unsigned c = col + t / 32 % 2 * 64 + t % 16;
                for (unsigned i = 0; i < 32; i += 2)
                    for (unsigned j = 0; j < 64; j += 16) check(r + i, c + j);
            }
    if (std::find(seen.begin(), seen.end(), 0) != seen.end()) fail("missing dense output");
    std::printf("dense M=%u N=%u K=%u max_abs=%.9g\n", m, n, k, e.abs);
}

static bool schedule(const v9::Routes &csr, unsigned m, vector<unsigned> &order) {
    unsigned experts = csr.offsets.size() - 1;
    vector<unsigned> ids(6 * m, UINT32_MAX);
    unsigned tiles = 0;
    for (unsigned e = 0; e < experts; ++e) {
        unsigned begin = csr.offsets[e], end = csr.offsets[e + 1];
        if (!hm::valid_span(e, begin, end, m, experts)) return false;
        unsigned rows = hm::expert_rows(m, experts);
        tiles += (end - begin + rows - 1) / rows;
        for (unsigned j = begin; j < end; ++j)
            if (csr.jobs[j] < ids.size()) ids[csr.jobs[j]] = e;
    }
    if (tiles > hm::tile_capacity(m, experts)) fail("tile schedule overflow");
    for (unsigned r = 0; r < m; ++r) {
        order[r] = hm::expert_order(ids.data() + 6 * r, experts);
        if (order[r] == UINT32_MAX) return false;
    }
    return true;
}

static void moe() {
    v6::Moe f(35, 64, 96);
    vector<unsigned> order(f.m);
    for (unsigned pass = 0; pass < 2; ++pass) {
        v9::Routes csr(f.ids, 6);
        if (!schedule(csr, f.m, order)) fail("valid schedule rejected");
        vector<float> output(f.k * f.m);
        for (unsigned r = 0; r < f.m; ++r) {
            vector<hm_bf16> x(f.x.begin() + r * f.k, f.x.begin() + (r + 1) * f.k);
            vector<float> row(f.k);
            for (unsigned i = 0; i < 7; ++i) {
                unsigned j = r * 6 + ((order[r] >> (3 * i)) & 7);
                unsigned id = i == 6 ? 6 : f.ids[j];
                if (id != i) fail("wrong expert order");
                auto &w = f.w[id];
                auto g = ref::project(x, w[0].data, w[0].scales, f.h, f.k, id == 6);
                auto u = ref::project(x, w[1].data, w[1].scales, f.h, f.k, id == 6);
                vector<hm_bf16> mid(f.h);
                for (unsigned d = 0; d < f.h; ++d)
                    mid[d] =
                        hm::bf16(hm::projected_swiglu(g[d], u[d]) * (i == 6 ? 1.f : f.routes[j]));
                auto y = ref::project(mid, w[2].data, w[2].scales, f.k, f.h, id == 6);
                for (unsigned d = 0; d < f.k; ++d) row[d] += hm::expand(hm::bf16(y[d]));
            }
            std::copy(row.begin(), row.end(), output.begin() + r * f.k);
        }
        Errors{}.exact(output, f.expected);
        v9::reverse(f.ids, f.routes);
    }
    v9::Routes csr(f.ids, 6);
    auto bad = [&](v9::Routes a) {
        if (schedule(a, f.m, order)) fail("malformed expert schedule accepted");
    };
    for (unsigned v : {1u, 6 * f.m + 1, UINT32_MAX}) {
        auto a = csr;
        a.offsets[0] = v;
        bad(a);
        a = csr;
        a.offsets[2] = v;
        bad(a);
    }
    csr.jobs.back() = csr.jobs[0];
    bad(csr);
    csr.jobs.back() = 6 * f.m;
    bad(csr);
}

static void attention_boundaries() {
    // Dispatch helper boundaries: heads<16 plain, m<=15 ->32 keys, m>=16 ->16.
    for (unsigned heads : {15u, 16u, 17u, 24u}) {
        for (unsigned m : {1u, 15u, 16u, 17u}) {
            unsigned want = heads < 16 ? 0 : (m >= 16 ? 16 : 32);
            if (hm::attention_keys(m, heads) != want) fail("attention key dispatch boundary");
        }
    }
    // Exact packed-reference parity around the m>16, heads>16, width>=256
    // cross-shape dispatch boundary (verify rows must match decode rows).
    for (auto [m, heads, width] :
         {std::array{17u, 17u, 255u}, std::array{17u, 17u, 256u}, std::array{17u, 17u, 257u},
          std::array{16u, 17u, 256u}, std::array{17u, 16u, 256u}, std::array{15u, 17u, 256u}}) {
        paired_attention(m, heads, width);
    }
    // Single-row reference parity across context widths crossing 128 and 256.
    std::mt19937 rng(1151);
    for (unsigned width : {127u, 128u, 129u, 239u, 240u, 255u, 256u, 257u}) {
        attention(rng, width, 24, false);
        attention(rng, width, 17, true);
    }
    std::printf("attention boundaries: exact reference parity ok\n");
}

int main() {
    dense(33, 97, 48);
    dense(129, 131, 80);
    for (unsigned m : {512, 2048})
        for (unsigned n : {1280, 5120})
            for (unsigned k : {1280, 5120}) dense(m, n, k);
    moe();
    attention_layout();
    attention_rounding();
    shared_prefill();
    paired_attention(17, 17, 81);
    paired_attention(33, 24, 640);
    paired_attention(64, 37, 129);
    paired_attention(64, 24, 640);
    std::mt19937 rng(1151);
    float max_abs = 0;
    for (unsigned i = 0; i < 128; ++i) max_abs = std::max(max_abs, attention(rng, 640, 24, false));
    std::printf("attention 128 trials H=24 width=640 packed max_abs=%.9g\n", max_abs);
    attention(rng, 128, 16, false);
    attention(rng, 81, 17, true);
    attention_boundaries();
    arguments();
}
