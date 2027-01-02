// Host bit-exact parity suite for the opt-in direct-feed MLA path.
//
// Baseline: k_attn_kv_build_batch stages every private selected latent row
// as BF16 in the bank; attention_prefill/attention_heads read that bank row.
// Direct-feed: the index pass tags selected entries with (page, row-in-page)
// and the ordered 64-key tile decodes the compressed latent row in place.
//
// This test models both paths on the host with independent oracles and
// compares every decoded BF16 bit, the full 64x512 tile fragment mapping,
// the online-softmax trace (scores, BF16 probabilities, denominator, peak,
// rescale, accumulator, sink branch, rotated output and FP8 packing).
#include "oracle.hpp"
#include "../hip/pages.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using std::vector;
using hm::HM_DIRECT_GROUP;
using hm::HM_DIRECT_ROW_MASK;

uint64_t checks = 0;
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        ++checks;                                                                                  \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

// Independent tables from reference.hpp.
bool oracle_latent_row(const uint8_t *row, hm_bf16 *dst) {
    bool valid = true;
    for (unsigned g = 0; g < 32; ++g) {
        unsigned code = row[256 + g];
        bool ok = code > 0 && code < 127;
        if (!ok) valid = false;
        for (unsigned i = 0; i < 16; ++i) {
            unsigned d = 16 * g + i;
            if (!ok) {
                dst[d] = 0x7fc0;
                continue;
            }
            uint8_t byte = row[d / 2];
            unsigned nib = (d & 1) ? (byte >> 4) : (byte & 15);
            dst[d] = ref::bf(ref::e2(nib) * ref::e4(code));
        }
    }
    return valid;
}

// Mirrors runtime_ops.hip unpack_latent_row.
bool unpack_latent_row_host(const uint8_t *lat, hm_bf16 *d) {
    bool valid = true;
    for (unsigned t = 0; t < 256; ++t) {
        uint8_t byte = lat[t];
        unsigned code = lat[256 + t / 8];
        if (!hm::valid_latent_scale(code)) {
            valid = false;
            d[2 * t] = d[2 * t + 1] = 0x7fc0;
            continue;
        }
        float sc = hm::fp8(code);
        d[2 * t] = hm::bf16(hm::fp4(byte & 15u) * sc);
        d[2 * t + 1] = hm::bf16(hm::fp4(byte >> 4) * sc);
    }
    return valid;
}

// Mirrors runtime_ops.hip unpack_window_row.
bool unpack_window_row_host(const uint8_t *s, hm_bf16 *d) {
    bool valid = true;
    for (unsigned t = 0; t < 256; ++t) {
        uint16_t two;
        std::memcpy(&two, s + 2u * t, sizeof(two));
        float sc = hm::scale(s[512u + t / 16u]);
        float x = hm::fp8(two & 0xffu) * sc, y = hm::fp8(two >> 8) * sc;
        if (!std::isfinite(x) || !std::isfinite(y)) valid = false;
        d[2 * t] = hm::bf16(x);
        d[2 * t + 1] = hm::bf16(y);
    }
    return valid;
}

void decode_parity() {
    vector<uint8_t> row(288);
    hm_bf16 oracle[512], baseline[512];
    // Every nibble byte against every scale code, including invalid scales.
    for (unsigned code = 0; code < 256; ++code) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            std::fill(row.begin(), row.end(), uint8_t(byte));
            std::fill(row.begin() + 256, row.end(), uint8_t(code));
            bool expect_valid = code > 0 && code < 127;
            CHECK(hm::valid_latent_scale(code) == expect_valid);
            CHECK(oracle_latent_row(row.data(), oracle) == expect_valid);
            CHECK(unpack_latent_row_host(row.data(), baseline) == expect_valid);
            unsigned g = (code + byte) % 32;
            hm::LatentFragment f;
            CHECK(hm::decode_latent_fragment(row.data(), 16 * g, f) == expect_valid);
            for (unsigned i = 0; i < 16; ++i) {
                unsigned d = 16 * g + i;
                CHECK(f.v[i] == oracle[d]);
                CHECK(f.v[i] == baseline[d]);
                CHECK(hm::latent_value(row.data(), d) == oracle[d]);
            }
        }
    }
    // Random and extreme rows across all 32 scale groups.
    std::mt19937 rng(49);
    const uint8_t patterns[] = {0x00, 0x11, 0x77, 0x88, 0x0f, 0xf0, 0x78, 0x87, 0xff, 0x21, 0x12};
    for (unsigned trial = 0; trial < 256; ++trial) {
        for (unsigned i = 0; i < 256; ++i) row[i] = uint8_t(rng());
        for (unsigned g = 0; g < 32; ++g) {
            unsigned mode = trial % 4;
            unsigned code = mode == 0 ? 1 + rng() % 126 : mode == 1 ? (g & 1 ? 1 : 126)
                            : mode == 2 ? 64 + (g % 60)
                                        : (g % 7 == 0 ? 0 : g % 11 == 0 ? 127 : g % 13 == 0 ? 255
                                                                                     : 1 + rng() % 126);
            row[256 + g] = uint8_t(code);
            if (trial % 8 == 0)
                for (unsigned i = 0; i < 8; ++i) row[8 * g + i] = patterns[(g + i) % 11];
        }
        CHECK(oracle_latent_row(row.data(), oracle) == unpack_latent_row_host(row.data(), baseline));
        for (unsigned d = 0; d < 512; ++d) CHECK(oracle[d] == baseline[d]);
        for (unsigned g = 0; g < 32; ++g) {
            hm::LatentFragment f;
            bool valid = hm::decode_latent_fragment(row.data(), 16 * g, f);
            CHECK(valid == hm::valid_latent_scale(row[256 + g]));
            for (unsigned i = 0; i < 16; ++i) CHECK(f.v[i] == oracle[16 * g + i]);
        }
    }
}

// Attention tile fragment map shared by attention_prefill and attention_heads.
void fragment_mapping() {
    constexpr unsigned keys = 64, channels = 512;
    vector<uint8_t> hits(keys * channels);
    vector<uint8_t> row(288);
    std::mt19937 rng(1151);
    for (unsigned i = 0; i < 256; ++i) row[i] = uint8_t(rng());
    for (unsigned g = 0; g < 32; ++g) row[256 + g] = uint8_t(1 + (g * 3 + 5) % 126);
    hm_bf16 baseline[512];
    CHECK(unpack_latent_row_host(row.data(), baseline));
    for (unsigned t = 0; t < 512; ++t) {
        unsigned wave = t / 32, half = (t / 16) % 2, l = t % 16;
        unsigned key = (wave / 4) * 16 + l, channel = (wave % 4) * 128;
        for (unsigned j = 0; j < 4; ++j) {
            unsigned c = channel + 32 * j + 16 * half;
            hm::LatentFragment f;
            CHECK(hm::decode_latent_fragment(row.data(), c, f));
            for (unsigned i = 0; i < 16; ++i) {
                CHECK(f.v[i] == baseline[c + i]);
                CHECK(hits[key * channels + c + i] == 0);
                hits[key * channels + c + i] = 1;
            }
        }
    }
    for (unsigned i = 0; i < hits.size(); ++i) CHECK(hits[i] == 1);
}

// LongKvBatch mirror of runtime_internal.hpp:174-207 with anchor checks.
inline uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    uint32_t rows = std::min(remaining, 64u);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(uint32_t(128), cr * 512u))) return 32;
    return rows;
}
struct LongKvBatch {
    uint32_t pos, cr, rows, window_start, span, max_picks, stride;
    LongKvBatch(uint32_t first, uint32_t remaining, uint32_t ratio)
        : pos(first), cr(ratio), rows(long_attention_rows(first, remaining, ratio)),
          window_start(first + 1 - std::min<uint32_t>(first + 1, 128)),
          span(first + rows - window_start),
          max_picks(ratio ? std::min<uint32_t>((first + rows) / ratio, 512) : 0),
          stride(std::min<uint32_t>(first + rows, 128) + max_picks) {}
    uint32_t slots() const { return span + rows * max_picks; }
    struct Row {
        uint32_t window, windows, selected, picks;
    };
    Row row(uint32_t i) const {
        uint32_t end = pos + i + 1;
        uint32_t groups = cr == 2 ? end / 2 : (cr ? end : 0);
        uint32_t windows = end < 128 ? end : 128;
        return {end - windows - window_start, windows, span + i * max_picks,
                groups < 512 ? groups : 512};
    }
};

struct Store {
    vector<uint8_t> pages;
    vector<uint32_t> table;
    uint32_t page_count = 0, source = 0, ratio = 2, rows_per_page = 64;
};

Store make_store(uint32_t page_count, uint32_t source, unsigned mode, unsigned seed) {
    Store s;
    s.page_count = page_count;
    s.source = source;
    s.ratio = source == HM_SOURCE_20 ? 1u : 2u;
    s.rows_per_page = 128 / s.ratio;
    s.pages.assign(size_t(page_count) * HM_KV_PAGE_BYTES, 0);
    s.table.assign(8192, UINT32_MAX);
    std::mt19937 rng(seed);
    for (uint32_t l = 0; l < 8192; ++l) {
        uint32_t page = (l * 5 + 1) % page_count;
        if (mode == 4 && l % 9 == 4) page = UINT32_MAX;
        else if (mode == 4 && l % 11 == 5) page = page_count + 3;
        s.table[l] = page;
    }
    for (uint32_t p = 0; p < page_count; ++p) {
        for (uint32_t rp = 0; rp < 320; ++rp) {
            uint8_t *row = s.pages.data() + size_t(p) * HM_KV_PAGE_BYTES + size_t(rp) * 288;
            for (unsigned i = 0; i < 256; ++i) {
                unsigned r = rng();
                if (mode == 1) {
                    const uint8_t pat[] = {0x77, 0x88, 0x00, 0x0f, 0xf0, 0x78, 0x87, 0x21, 0x12};
                    row[i] = pat[(i + rp + p) % 9];
                } else if (mode == 2) {
                    row[i] = uint8_t((i * 37 + p * 7) & 0xff);
                } else {
                    row[i] = uint8_t(r);
                }
            }
            for (unsigned g = 0; g < 32; ++g) {
                unsigned code;
                if (mode == 1) code = (g & 1) ? 1 : 126;
                else if (mode == 2) code = 120;
                else if (mode == 3 && (rp % 13 == 0) && (g % 5 == 2))
                    code = (g % 2) ? 0 : (g % 3 ? 127 : 255);
                else if (mode == 4) code = 1 + (rng() % 126);
                else code = 64 + (g % 60);
                row[256 + g] = uint8_t(code);
            }
        }
    }
    return s;
}

vector<uint8_t> make_window(const LongKvBatch &b, unsigned seed) {
    vector<uint8_t> win(size_t(b.span) * 528);
    std::mt19937 rng(seed);
    for (size_t r = 0; r < b.span; ++r) {
        uint8_t *w = win.data() + r * 528;
        for (unsigned i = 0; i < 512; ++i) {
            // Valid E4M3 finite bytes (exclude 127 and 255).
            unsigned v = 1 + rng() % 125;
            if (rng() & 1) v |= 128;
            w[i] = uint8_t(v);
        }
        for (unsigned i = 0; i < 16; ++i) w[512 + i] = uint8_t(110 + (rng() % 17));
    }
    return win;
}

struct Bank {
    vector<hm_bf16> kv;
    vector<int32_t> idx;
    bool err = false;
};

void build_bank(const uint8_t *win, const LongKvBatch &b, const Store &s,
                const vector<int32_t> &topk, bool direct, bool reuse, Bank &out) {
    if (!reuse) {
        out.kv.assign(size_t(b.slots()) * 512, hm_bf16(0xdead));
        out.idx.assign(size_t(b.rows) * b.stride, 0x7f7f7f7f);
        out.err = false;
    }
    uint32_t windows = (b.span + b.rows - 1) / b.rows;
    for (uint32_t bx = 0; bx < windows; ++bx) {
        uint32_t t = bx + (reuse ? b.max_picks : b.max_picks);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            uint32_t slot = (t - b.max_picks) * b.rows + bi;
            if (slot >= b.span) continue;
            if (!unpack_window_row_host(win + size_t(slot) * 528,
                                        out.kv.data() + size_t(slot) * 512))
                out.err = true;
            if (t == b.max_picks) {
                auto row = b.row(bi);
                int32_t *indices = out.idx.data() + size_t(bi) * b.stride;
                for (uint32_t col = 0; col < 256; ++col) {
                    if (col < row.windows) indices[col] = int32_t(row.window + col);
                    else if (col + b.max_picks < b.stride) indices[col + b.max_picks] = -1;
                }
            }
        }
    }
    if (reuse) return;
    for (uint32_t t = 0; t < b.max_picks; ++t) {
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto row = b.row(bi);
            int32_t *indices = out.idx.data() + size_t(bi) * b.stride;
            int32_t *out_idx = indices + row.windows + t;
            uint32_t slot = row.selected + t;
            auto mask = [&] {
                *out_idx = -1;
                if (!direct)
                    std::fill_n(out.kv.data() + size_t(slot) * 512, 512, hm_bf16(0));
            };
            if (t >= row.picks) {
                mask();
                continue;
            }
            int32_t group = topk[size_t(bi) * 512 + t];
            if (group < 0) {
                mask();
                continue;
            }
            uint32_t logical = uint32_t(group) / s.rows_per_page;
            uint32_t page = logical < 8192 ? s.table[logical] : UINT32_MAX;
            if (page >= s.page_count) {
                mask();
                continue;
            }
            uint32_t rp = 64 * s.source + uint32_t(group) % s.rows_per_page;
            if (direct) {
                *out_idx = hm::direct_latent_index(page, rp);
            } else {
                const uint8_t *lat = s.pages.data() + size_t(page) * HM_KV_PAGE_BYTES +
                                     size_t(rp) * 288;
                if (!unpack_latent_row_host(lat, out.kv.data() + size_t(slot) * 512))
                    out.err = true;
                *out_idx = int32_t(slot);
            }
        }
    }
}

vector<int32_t> make_topk(const LongKvBatch &b, unsigned pattern, unsigned seed) {
    vector<int32_t> topk(size_t(b.rows) * 512, -1);
    std::mt19937 rng(seed);
    for (uint32_t bi = 0; bi < b.rows; ++bi) {
        uint32_t end = b.pos + bi + 1;
        uint32_t available = b.cr == 2 ? end / 2 : (b.cr ? end : 0);
        uint32_t picks = std::min<uint32_t>(available, 512);
        for (uint32_t t = 0; t < picks; ++t) {
            int32_t g;
            if (pattern == 0) g = int32_t(t);
            else if (pattern == 1) g = int32_t(available - 1 - t);
            else if (pattern == 2) g = int32_t(rng() % available);
            else if (pattern == 3) g = int32_t((t * 7 + bi * 13) % available);
            else if (pattern == 4) g = int32_t((t % 3 == 0) ? (available / 2) : rng() % available);
            else g = int32_t((bi * 5 + t * 11) % available);
            if (pattern == 5 && t % 17 == 3) g = -1;
            topk[size_t(bi) * 512 + t] = g;
        }
        // Padded entries must stay masked.
        for (uint32_t t = picks; t < 512; ++t) topk[size_t(bi) * 512 + t] = -1;
    }
    return topk;
}

// Trace hash over every kernel-order softmax quantity.
struct Trace {
    uint64_t hash = 1469598103934665603ull;
    uint64_t count = 0;
    bool nonfinite = false;
    bool invalid = false;
    vector<uint8_t> out;
    void add(uint32_t bits) {
        hash ^= bits;
        hash *= 1099511628211ull;
        ++count;
    }
    void addf(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        add(u);
    }
};

void rotate_host(hm_bf16 *v, unsigned layer, int pos, bool kernel_freq) {
    for (unsigned i = 0; i < 32; ++i) {
        float phase = pos * (kernel_freq ? hm::frequency(layer, i) : ref::frequency(layer, i));
        unsigned d = 448 + 2 * i;
        float x = ref::expand(v[d]), y = ref::expand(v[d + 1]);
        v[d] = ref::bf(x * std::cos(phase) - y * std::sin(phase));
        v[d + 1] = ref::bf(y * std::cos(phase) + x * std::sin(phase));
    }
}

// Ordered 64-key online softmax. `kernel_order` uses the kernel's FMA-first
// denominator, sink branch and output packing; otherwise it matches
// ref::attention so the result can be checked against that independent oracle.
Trace resolve_attention(hm_attention p, bool direct, bool kernel_order) {
    Trace tr;
    tr.out.resize(size_t(p.m) * p.heads * HM_WINDOW_BYTES);
    vector<hm_bf16> rowbuf(64 * 512);
    vector<hm_bf16> out(512), decoded(512);
    for (unsigned r = 0; r < p.m; ++r)
        for (unsigned h = 0; h < p.heads; ++h) {
            unsigned head = r * p.heads + h;
            hm_bf16 q[512];
            std::copy_n(p.q + size_t(head) * 512, 512, q);
            rotate_host(q, p.layer, int(p.positions[r]), kernel_order);
            float high = -INFINITY, sum = 0, acc[512]{};
            for (unsigned j = 0; j < p.width; j += 64) {
                float prev = high, score[64], probs[64]{};
                const hm_bf16 *keys[64]{};
                for (unsigned i = 0; i < 64; ++i) {
                    score[i] = -INFINITY;
                    if (j + i >= p.width) continue;
                    int idx = hm::attention_index(p, r, j + i);
                    if (idx < -1) {
                        tr.invalid = true;
                        continue;
                    }
                    if (idx < 0) continue;
                    if (direct && idx >= HM_DIRECT_GROUP) {
                        unsigned page = unsigned(idx & ~HM_DIRECT_GROUP) >> 9;
                        unsigned rp = unsigned(idx) & HM_DIRECT_ROW_MASK;
                        const uint8_t *lat = p.pages.data + size_t(page) * HM_KV_PAGE_BYTES +
                                             size_t(rp) * HM_LATENT_BYTES;
                        hm_bf16 *dst = rowbuf.data() + i * 512;
                        for (unsigned g = 0; g < 32; ++g) {
                            hm::LatentFragment f;
                            if (!hm::decode_latent_fragment(lat, 16 * g, f)) tr.nonfinite = true;
                            std::memcpy(dst + 16 * g, f.v, sizeof(f.v));
                        }
                        keys[i] = dst;
                    } else {
                        keys[i] = p.kv + size_t(idx) * 512;
                    }
                    float dot = 0;
                    for (unsigned d = 0; d < 512; ++d)
                        dot += ref::expand(q[d]) * ref::expand(keys[i][d]);
                    score[i] = dot / std::sqrt(512.f);
                    if (!std::isfinite(score[i])) tr.nonfinite = true;
                    high = std::max(high, score[i]);
                    tr.addf(score[i]);
                }
                if (high == -INFINITY) continue;
                float factor = std::exp(prev - high);
                for (unsigned i = 0; i < 64; ++i)
                    probs[i] = keys[i] ? std::exp(score[i] - high) : 0.f;
                if (kernel_order) {
                    sum = hm::attention_denom(sum, factor, probs);
                } else {
                    sum *= factor;
                    for (unsigned i = 0; i < 64; ++i) sum += probs[i];
                }
                for (float &v : acc) v *= factor;
                for (unsigned i = 0; i < 64; ++i) {
                    if (!keys[i]) continue;
                    hm_bf16 bp = ref::bf(probs[i]);
                    tr.add(uint32_t(bp));
                    for (unsigned d = 0; d < 512; ++d)
                        acc[d] += ref::expand(bp) * ref::expand(keys[i][d]);
                }
                tr.addf(sum);
                tr.addf(high);
                tr.addf(factor);
                for (unsigned d = 0; d < 512; ++d) tr.addf(acc[d]);
            }
            if (kernel_order) {
                float delta = sum ? p.sink[h] - high : 0.f;
                bool dominant = delta > 80.f;
                float s = dominant ? std::exp(-0.5f * delta) : 1.f;
                float div = dominant ? std::fma(sum * s, s, 1.f) : sum + std::exp(delta);
                for (unsigned d = 0; d < 512; ++d)
                    out[d] = sum ? ref::bf((acc[d] * s) * s / div) : hm_bf16(0);
            } else {
                float delta = sum ? p.sink[h] - high : 0.f;
                float factor = std::exp(-std::max(delta - 80.f, 0.f));
                float denom = sum * factor + std::exp(std::min(delta, 80.f));
                for (unsigned d = 0; d < 512; ++d)
                    out[d] = sum ? ref::bf(acc[d] * factor / denom) : hm_bf16(0);
            }
            rotate_host(out.data(), p.layer, -int(p.positions[r]), kernel_order);
            ref::window(out.data(), tr.out.data() + size_t(head) * HM_WINDOW_BYTES, decoded.data());
        }
    return tr;
}

void check_tile_parity(hm_attention base, hm_attention direct) {
    vector<uint8_t> hits(64 * 512);
    vector<hm_bf16> want(16), got(16);
    for (unsigned r = 0; r < base.m; ++r) {
        for (unsigned start = 0; start < base.width; start += 64) {
            std::fill(hits.begin(), hits.end(), 0);
            for (unsigned t = 0; t < 512; ++t) {
                unsigned wave = t / 32, half = (t / 16) % 2, l = t % 16;
                unsigned key = (wave / 4) * 16 + l, channel = (wave % 4) * 128;
                unsigned i = start + key;
                int kb = i < base.width ? hm::attention_index(base, r, i) : -1;
                int kd = i < direct.width ? hm::attention_index(direct, r, i) : -1;
                CHECK((kb < 0) == (kd < 0));
                for (unsigned j = 0; j < 4; ++j) {
                    unsigned c = channel + 32 * j + 16 * half;
                    if (kb < 0) {
                        std::fill(want.begin(), want.end(), hm_bf16(0));
                        std::fill(got.begin(), got.end(), hm_bf16(0));
                    } else {
                        std::memcpy(want.data(), base.kv + size_t(kb) * 512 + c, 32);
                        if (kd >= HM_DIRECT_GROUP) {
                            hm::LatentFragment f;
                            bool valid = hm::decode_latent_fragment(
                                hm::direct_latent(direct, kd), c, f);
                            bool bad_scale = !hm::valid_latent_scale(
                                hm::direct_latent(direct, kd)[256 + (c >> 4)]);
                            CHECK(valid == !bad_scale);
                            std::memcpy(got.data(), f.v, 32);
                        } else {
                            CHECK(kd == kb);
                            std::memcpy(got.data(), direct.kv + size_t(kd) * 512 + c, 32);
                        }
                    }
                    for (unsigned e = 0; e < 16; ++e) {
                        CHECK(want[e] == got[e]);
                        if (kb >= 0) {
                            CHECK(hits[key * 512 + c + e] == 0);
                            hits[key * 512 + c + e] = 1;
                        }
                    }
                }
            }
            for (unsigned key = 0; key < 64; ++key) {
                unsigned i = start + key;
                int kb = i < base.width ? hm::attention_index(base, r, i) : -1;
                for (unsigned c = 0; c < 512; ++c)
                    CHECK(hits[key * 512 + c] == (kb >= 0 ? 1 : 0));
            }
        }
    }
}

void run_batch_fixture(const char *name, uint32_t pos, uint32_t rows, uint32_t source, unsigned mode,
                       unsigned pattern, uint32_t heads, uint32_t layer, vector<float> sink,
                       bool compare_oracle, unsigned seed) {
    uint32_t cr = source == HM_SOURCE_20 ? 1 : 2;
    Store store = make_store(8, source, mode, seed + 1);
    LongKvBatch batch(pos, rows, cr);
    CHECK(batch.rows == rows);
    vector<uint8_t> win = make_window(batch, seed + 2);
    vector<int32_t> topk = make_topk(batch, pattern, seed + 3);
    Bank base, direct;
    build_bank(win.data(), batch, store, topk, false, false, base);
    build_bank(win.data(), batch, store, topk, true, false, direct);
    // Reuse path must reproduce the same map and bank.
    Bank base_reuse = base, direct_reuse = direct;
    build_bank(win.data(), batch, store, topk, false, true, base_reuse);
    build_bank(win.data(), batch, store, topk, true, true, direct_reuse);
    CHECK(base_reuse.idx == base.idx);
    CHECK(direct_reuse.idx == direct.idx);
    CHECK(base_reuse.err == base.err);
    CHECK(direct_reuse.err == direct.err);
    // Index map: every entry written, window entries identical, masked entries identical.
    for (uint32_t bi = 0; bi < batch.rows; ++bi) {
        auto row = batch.row(bi);
        for (uint32_t col = 0; col < batch.stride; ++col) {
            int32_t bi_idx = base.idx[size_t(bi) * batch.stride + col];
            int32_t di_idx = direct.idx[size_t(bi) * batch.stride + col];
            CHECK(bi_idx != 0x7f7f7f7f && di_idx != 0x7f7f7f7f);
            if (col < row.windows) {
                CHECK(bi_idx == di_idx);
            } else if (bi_idx == -1) {
                CHECK(di_idx == -1);
            } else {
                CHECK(di_idx >= HM_DIRECT_GROUP);
                CHECK(bi_idx == int32_t(row.selected + (col - row.windows)));
                // Direct tag decodes to the exact baseline bank row bits.
                const uint8_t *lat = store.pages.data() + 0;
                unsigned page = unsigned(di_idx & ~HM_DIRECT_GROUP) >> 9;
                unsigned rp = unsigned(di_idx) & HM_DIRECT_ROW_MASK;
                CHECK(page < store.page_count && rp < 320);
                lat = store.pages.data() + size_t(page) * HM_KV_PAGE_BYTES + size_t(rp) * 288;
                for (unsigned g = 0; g < 32; ++g) {
                    hm::LatentFragment f;
                    bool valid = hm::decode_latent_fragment(lat, 16 * g, f);
                    CHECK(valid == hm::valid_latent_scale(lat[256 + g]));
                    for (unsigned e = 0; e < 16; ++e)
                        CHECK(f.v[e] == base.kv[size_t(bi_idx) * 512 + 16 * g + e]);
                }
            }
        }
    }
    // Attention fixtures.
    vector<hm_bf16> q(size_t(batch.rows) * heads * 512);
    std::mt19937 rng(seed + 4);
    for (auto &x : q) {
        int v = int(rng() % 17) - 8;
        if (rng() % 53 == 0) v *= 16;
        x = ref::bf(v / 8.f);
    }
    // Populate the rotated channels with distinct values.
    for (uint32_t r = 0; r < batch.rows; ++r)
        for (uint32_t h = 0; h < heads; ++h)
            for (unsigned d = 448; d < 512; ++d)
                q[(size_t(r) * heads + h) * 512 + d] = ref::bf((int(rng() % 33) - 16) / 16.f);
    vector<uint32_t> positions(batch.rows);
    for (uint32_t r = 0; r < batch.rows; ++r) positions[r] = pos + r;
    hm_attention pb{q.data(),
                    base.kv.data(),
                    base.idx.data(),
                    positions.data(),
                    sink.data(),
                    nullptr,
                    nullptr,
                    batch.rows,
                    heads,
                    batch.slots(),
                    batch.stride,
                    layer,
                    0,
                    {},
                    nullptr,
                    0};
    hm_attention pd = pb;
    pd.kv = direct.kv.data();
    pd.indices = direct.idx.data();
    pd.pages = hm_kv_pages{store.pages.data(), store.table.data(), 8192, store.page_count,
                           store.source};
    CHECK(hm::attention_direct(pd));
    CHECK(!hm::attention_direct(pb));
    check_tile_parity(pb, pd);
    Trace tb = resolve_attention(pb, false, true);
    Trace td = resolve_attention(pd, true, true);
    CHECK(tb.hash == td.hash);
    CHECK(tb.count == td.count);
    CHECK(tb.nonfinite == td.nonfinite);
    CHECK(tb.nonfinite == base.err);
    CHECK(tb.invalid == td.invalid);
    CHECK(tb.out == td.out);
    // Independent oracle comparison for the baseline path.
    if (compare_oracle) {
        auto expect = ref::attention(pb);
        Trace tr = resolve_attention(pb, false, false);
        CHECK(tr.out == expect);
        Trace trd = resolve_attention(pd, true, false);
        CHECK(trd.hash == tr.hash);
        CHECK(trd.count == tr.count);
        CHECK(trd.out == tr.out);
    }
    std::printf("fixture %-28s m=%2u heads=%2u width=%3u slots=%5u err=%d checks=%llu\n", name,
                batch.rows, heads, batch.stride, batch.slots(), int(base.err),
                (unsigned long long)checks);
}

void synthetic_edges() {
    // All-masked tile, empty denominator, partial tail, single key, extreme sinks.
    constexpr unsigned m = 3, heads = 17, width = 129;
    vector<hm_bf16> q(size_t(m) * heads * 512), kv(4 * 512);
    std::mt19937 rng(7);
    for (auto &x : q) x = ref::bf((int(rng() % 9) - 4) / 4.f);
    for (auto &x : kv) x = ref::bf((int(rng() % 9) - 4) / 4.f);
    vector<uint32_t> positions{m - 1, 127, 409599};
    vector<int32_t> ids(size_t(m) * width, -1);
    // Row 0: all masked. Row 1: one visible key at the last column.
    // Row 2: two identical keys (tie) and a masked gap.
    ids[size_t(1) * width + width - 1] = 3;
    ids[size_t(2) * width + 0] = 1;
    ids[size_t(2) * width + 1] = 1;
    ids[size_t(2) * width + 64] = 2;
    for (vector<float> sink : {vector<float>(heads, 0.5f),
                               vector<float>(heads, 1.e10f),
                               vector<float>(heads, -1.e10f)}) {
        hm_attention p{q.data(),   kv.data(), ids.data(), positions.data(), sink.data(),
                       nullptr,     nullptr,   m,             heads,          width,
                       width,       39,        0,             {},             nullptr,
                       0};
        Trace tb = resolve_attention(p, false, true);
        Trace tk = resolve_attention(p, false, false);
        if (sink[0] == 0.5f) CHECK(tk.out == ref::attention(p));
        // Direct mode with only untagged bank indices must equal baseline.
        vector<uint8_t> pages(HM_KV_PAGE_BYTES, 0);
        vector<uint32_t> table{0};
        hm_attention pd = p;
        pd.pages = hm_kv_pages{pages.data(), table.data(), 1, 1, HM_SOURCE_20};
        Trace td = resolve_attention(pd, true, true);
        CHECK(td.hash == tb.hash);
        CHECK(td.out == tb.out);
    }
}

void index_helper_checks() {
    for (unsigned heads : {0u, 15u, 16u, 17u, 24u})
        for (unsigned m : {1u, 15u, 16u, 17u})
            CHECK(hm::attention_keys(m, heads) == (heads < 16 ? 0u : (m >= 16 ? 16u : 32u)));
    // Tag encoding round trip and bounds.
    for (unsigned page : {0u, 1u, 7u, (1u << 21) - 1}) {
        for (unsigned rp : {0u, 1u, 191u, 192u, 319u, 511u}) {
            int32_t tag = hm::direct_latent_index(page, rp);
            CHECK(tag >= int32_t(HM_DIRECT_GROUP));
            CHECK((unsigned(tag & ~HM_DIRECT_GROUP) >> 9) == page);
            CHECK((unsigned(tag) & HM_DIRECT_ROW_MASK) == rp);
        }
    }
    vector<uint8_t> pages(HM_KV_PAGE_BYTES, 0);
    vector<uint32_t> table{0};
    vector<int32_t> ids(4);
    vector<hm_bf16> kv(16 * 512);
    uint32_t pos = 0;
    float sink = 0;
    hm_attention p{kv.data(), kv.data(), ids.data(), &pos, &sink, nullptr, nullptr, 1,
                   24,        16,        16,        2,     0,      {},
                   nullptr,   0};
    CHECK(!hm::attention_direct(p));
    // Default mode: bounds and invalid behavior unchanged.
    ids = {-1, 0, 15, 16};
    CHECK(hm::attention_index(p, 0, 0) == -1);
    CHECK(hm::attention_index(p, 0, 1) == 0);
    CHECK(hm::attention_index(p, 0, 2) == 15);
    CHECK(hm::attention_index(p, 0, 3) == -2);
    ids = {-2, 0, 15, 16};
    CHECK(hm::attention_index(p, 0, 0) == -2);
    // Direct mode: window slots, tagged entries, invalid tag page, and mask.
    p.pages = hm_kv_pages{pages.data(), table.data(), 1, 2, HM_SOURCE_20};
    CHECK(hm::attention_direct(p));
    ids = {-1, 0, 15, hm::direct_latent_index(0, 319)};
    CHECK(hm::attention_index(p, 0, 0) == -1);
    CHECK(hm::attention_index(p, 0, 1) == 0);
    CHECK(hm::attention_index(p, 0, 2) == 15);
    CHECK(hm::attention_index(p, 0, 3) == hm::direct_latent_index(0, 319));
    ids = {-2, 16, hm::direct_latent_index(1, 0), hm::direct_latent_index(2, 0)};
    CHECK(hm::attention_index(p, 0, 0) == -2);
    CHECK(hm::attention_index(p, 0, 1) == -2);
    CHECK(hm::attention_index(p, 0, 2) == hm::direct_latent_index(1, 0));
    CHECK(hm::attention_index(p, 0, 3) == -2);
    ids = {hm::direct_latent_index(0, 320), hm::direct_latent_index(0, 511),
           hm::direct_latent_index(1, 320), hm::direct_latent_index(1, 319)};
    CHECK(hm::attention_index(p, 0, 0) == -2);
    CHECK(hm::attention_index(p, 0, 1) == -2);
    CHECK(hm::attention_index(p, 0, 2) == -2);
    CHECK(hm::attention_index(p, 0, 3) == hm::direct_latent_index(1, 319));
    // Direct latent pointer arithmetic.
    int32_t tag = hm::direct_latent_index(1, 300);
    CHECK(hm::direct_latent(p, tag) == pages.data() + HM_KV_PAGE_BYTES + 300 * 288);
}

} // namespace

int main() {
    decode_parity();
    fragment_mapping();
    index_helper_checks();
    // Anchor against test_runtime.cpp's LongKvBatch reference.
    LongKvBatch full(1046528, 2048, 1);
    CHECK(full.rows == 64 && full.span == 191 && full.slots() == 32959);

    vector<float> sink24(24, 0.5f), sink16(16, 0.5f), sink17(17, 0.5f);
    vector<float> sink48(48, 0.5f);
    for (unsigned i = 0; i < 24; ++i) sink24[i] = (i % 7 == 0) ? -3.f : (i % 5 == 0 ? 4.f : 0.5f);
    for (unsigned i = 0; i < 16; ++i) sink16[i] = (i % 3 == 0) ? 2.f : 0.25f;
    // Early edge tiles: tiny width (<64), partial tiles, identity/reverse picks.
    run_batch_fixture("early_m32_pos0_cr2", 0, 32, HM_SOURCE_2, 0, 0, 24, 2, sink24, true, 100);
    run_batch_fixture("early_m15_cr2", 0, 15, HM_SOURCE_2, 0, 0, 24, 2, sink24, true, 110);
    run_batch_fixture("early_m16_cr2", 1, 16, HM_SOURCE_8, 0, 1, 16, 8, sink16, true, 120);
    run_batch_fixture("early_m32_cr2", 127, 32, HM_SOURCE_8, 0, 2, 24, 8, sink24, true, 130);
    // Mid/long context with full 640-key width, random/reverse/duplicate picks.
    run_batch_fixture("long_m64_cr2", 300000, 64, HM_SOURCE_14, 0, 2, 24, 14, sink24, true, 140);
    run_batch_fixture("long_m64_cr2_rev", 300000, 64, HM_SOURCE_14, 0, 1, 24, 14, sink24, false, 150);
    run_batch_fixture("long_m64_cr1_ties", 409536, 64, HM_SOURCE_20, 2, 3, 24, 39, sink24, true, 160);
    run_batch_fixture("long_m64_cr1_dup", 409536, 64, HM_SOURCE_20, 0, 4, 24, 20, sink24, true, 170);
    run_batch_fixture("long_m32_cr1", 409600 - 32, 32, HM_SOURCE_20, 0, 2, 24, 20, sink24, true, 180);
    run_batch_fixture("long_m17_cr1", 409600 - 17, 17, HM_SOURCE_20, 0, 5, 24, 20, sink24, true, 190);
    run_batch_fixture("anchor_m64_cr1", 1046528, 64, HM_SOURCE_20, 0, 5, 24, 20, sink24, false, 200);
    // Extreme scales, ties and invalid scales.
    run_batch_fixture("extreme_m64_cr2", 200000, 64, HM_SOURCE_14, 1, 2, 24, 14, sink24, true, 210);
    run_batch_fixture("extreme_m64_cr1", 400000, 64, HM_SOURCE_20, 1, 3, 16, 20, sink16, true, 220);
    run_batch_fixture("invalid_m64_cr2", 200000, 64, HM_SOURCE_14, 3, 2, 24, 14, sink24, false, 230);
    run_batch_fixture("missing_m64_cr1", 400000, 64, HM_SOURCE_20, 4, 2, 24, 20, sink24, false, 240);
    // Heads: 16 (attention_heads<16>), 17 partial, 32, 48 (multi-block).
    run_batch_fixture("heads16_m64", 300000, 64, HM_SOURCE_14, 0, 2, 16, 14, sink16, true, 250);
    run_batch_fixture("heads17_m64", 300000, 64, HM_SOURCE_14, 0, 2, 17, 14, sink17, true, 260);
    run_batch_fixture("heads32_m64", 300000, 64, HM_SOURCE_14, 0, 2, 32, 14, sink24, false, 270);
    run_batch_fixture("heads48_m32", 300000, 32, HM_SOURCE_14, 0, 2, 48, 14, sink48, false, 280);
    // Small table stride: logical pages beyond 8192 are masked in both paths.
    run_batch_fixture("bigpos_m64_cr1", 1048000, 64, HM_SOURCE_20, 0, 2, 24, 20, sink24, false, 290);
    synthetic_edges();
    std::printf("test_mla_direct: all checks passed (%llu checks)\n", (unsigned long long)checks);
    return 0;
}
