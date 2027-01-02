#include "index_2049_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace idx2049;
using Pair = std::pair<uint32_t, uint32_t>; // key, id

int g_cases = 0;
int g_fails = 0;

void fail(const std::string &label, const std::string &why) {
    ++g_fails;
    std::printf("FAIL %s: %s\n", label.c_str(), why.c_str());
}

void expect_true(bool ok, const std::string &label, const std::string &why) {
    ++g_cases;
    if (!ok) fail(label, why);
}

// Host mirror of the device CTA radix cutoff + wave32 ballot scatter.
template <class KeyAt, class Emit>
uint32_t host_wave_select(uint32_t width, uint32_t limit, KeyAt key_at, Emit emit) {
    const uint32_t items = (width + 255u) / 256u;
    uint32_t prefix = 0;
    uint32_t rank = width > limit ? limit : 0u;
    for (int sh_i = 24; sh_i >= 0 && rank; sh_i -= 8) {
        const uint32_t shift = static_cast<uint32_t>(sh_i);
        uint32_t bins[8][256] = {};
        for (uint32_t w = 0; w < 8; ++w) {
            for (uint32_t j = 0; j < items; ++j) {
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const uint32_t i = w * items * 32u + j * 32u + lane;
                    if (i >= width) continue;
                    const uint32_t k = key_at(i);
                    if (matches(k, prefix, shift)) {
                        const uint32_t b = (k >> shift) & 255u;
                        bins[w][b] = sat_add_u32(bins[w][b], 1u);
                    }
                }
            }
        }
        uint32_t own[256];
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t s = 0;
            for (uint32_t w = 0; w < 8; ++w) s = sat_add_u32(s, bins[w][b]);
            own[b] = s;
        }
        uint32_t acc = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = own[b];
            if (sat_add_u32(acc, c) >= rank) {
                const Cutoff next =
                    select_bin(prefix | (static_cast<uint32_t>(b) << shift), rank - acc, c);
                prefix = next.key;
                rank = next.rank;
                found = true;
                break;
            }
            acc = sat_add_u32(acc, c);
        }
        if (!found) {
            prefix = 0;
            rank = 0;
        }
    }

    uint32_t above[8] = {};
    uint32_t ties[8] = {};
    for (uint32_t w = 0; w < 8; ++w) {
        uint32_t a = 0, t = 0;
        for (uint32_t j = 0; j < items; ++j) {
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t i = w * items * 32u + j * 32u + lane;
                const uint32_t k = i < width ? key_at(i) : 0u;
                if (k > prefix) a = sat_add_u32(a, 1u);
                if (k && k == prefix) t = sat_add_u32(t, 1u);
            }
        }
        above[w] = a;
        ties[w] = t;
    }
    uint32_t total_above = 0, total_ties = 0;
    for (uint32_t w = 0; w < 8; ++w) {
        total_above = sat_add_u32(total_above, above[w]);
        total_ties = sat_add_u32(total_ties, ties[w]);
    }
    const uint32_t total = sat_add_u32(total_above, total_ties < rank ? total_ties : rank);

    for (uint32_t w = 0; w < 8; ++w) {
        uint32_t prior_above = 0, prior_ties = 0;
        for (uint32_t p = 0; p < w; ++p) {
            prior_above = sat_add_u32(prior_above, above[p]);
            prior_ties = sat_add_u32(prior_ties, ties[p]);
        }
        uint32_t dst = sat_add_u32(prior_above, prior_ties < rank ? prior_ties : rank);
        uint32_t seen = prior_ties;
        for (uint32_t j = 0; j < items; ++j) {
            uint32_t keys[32] = {};
            bool tied[32] = {};
            uint32_t tie_mask = 0;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t i = w * items * 32u + j * 32u + lane;
                keys[lane] = i < width ? key_at(i) : 0u;
                tied[lane] = keys[lane] && keys[lane] == prefix;
                if (tied[lane]) tie_mask |= 1u << lane;
            }
            bool keep[32] = {};
            uint32_t picks = 0;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t lower = (1u << lane) - 1u;
                const uint32_t count_before = static_cast<uint32_t>(
                    __builtin_popcount(tie_mask & lower));
                keep[lane] =
                    keys[lane] > prefix ||
                    (tied[lane] && sat_add_u32(seen, count_before) < rank);
                if (keep[lane]) picks |= 1u << lane;
            }
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t i = w * items * 32u + j * 32u + lane;
                if (!(keep[lane] && i < width)) continue;
                const uint32_t lower = (1u << lane) - 1u;
                const uint32_t slot = sat_add_u32(
                    dst, static_cast<uint32_t>(__builtin_popcount(picks & lower)));
                emit(slot, i, keys[lane]);
            }
            seen = sat_add_u32(seen, static_cast<uint32_t>(__builtin_popcount(tie_mask)));
            dst = sat_add_u32(dst, static_cast<uint32_t>(__builtin_popcount(picks)));
        }
    }
    return total;
}

void host_bitonic_sort(std::vector<Pair> &a) {
    const uint32_t n = static_cast<uint32_t>(a.size());
    if (n != kTopK) return;
    for (uint32_t k = 2; k <= n; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0; j >>= 1u) {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t ixj = i ^ j;
                if (ixj <= i) continue;
                const bool swap_it =
                    (i & k) == 0u
                        ? better_pair(a[ixj].first, a[ixj].second, a[i].first, a[i].second)
                        : better_pair(a[i].first, a[i].second, a[ixj].first, a[ixj].second);
                if (swap_it) std::swap(a[i], a[ixj]);
            }
        }
    }
}

void host_finish_pairs(RowResult &r, std::vector<Pair> &pairs, const float *scores) {
    host_bitonic_sort(pairs);
    r.scores_bits.assign(kTopK, kNegInfBits);
    r.indices.assign(kTopK, kPad);
    for (unsigned slot = 0; slot < kTopK; ++slot) {
        const uint32_t key = pairs[slot].first;
        const uint32_t id = pairs[slot].second;
        r.indices[slot] = id;
        if (!key) {
            r.scores_bits[slot] = kNegInfBits;
        } else if (key == kZeroKey) {
            r.scores_bits[slot] = bits(scores[id]);
        } else {
            r.scores_bits[slot] = raw_bits_from_key(key);
        }
    }
}

RowResult host_wave_full(const float *scores, unsigned n, unsigned len) {
    const unsigned eff = len < n ? len : n;
    RowResult r = padding_result(len > n ? kInvalidArgument : kOk);
    bool nonfinite = false;
    std::vector<Pair> pairs(kTopK, {0u, kPad});
    bool overflow = false;
    auto key_at = [&](uint32_t i) -> uint32_t {
        const uint32_t key = score_key(scores[i]);
        if (key == kPad) {
            nonfinite = true;
            return 0u;
        }
        return key;
    };
    (void)host_wave_select(eff, kTopK, key_at, [&](uint32_t slot, uint32_t i, uint32_t key) {
        if (slot < kTopK) pairs[slot] = {key, i};
        else overflow = true;
    });
    if (overflow) fail("host_wave_full", "slot overflow");
    host_finish_pairs(r, pairs, scores);
    r.error = len > n ? kInvalidArgument : (nonfinite ? kNonfinite : kOk);
    r.score_reads = eff;
    r.used_full_scan = true;
    return r;
}

RowResult host_wave_shortlist(const float *scores, unsigned n, unsigned len,
                              const uint32_t *block_max) {
    const unsigned eff = len < n ? len : n;
    if (!eff) {
        RowResult r = padding_result(len > n ? kInvalidArgument : kOk);
        r.score_reads = 0;
        r.selected_blocks = 0;
        r.used_full_scan = false;
        return r;
    }
    const unsigned n_blocks = block_count(n);
    const unsigned pin = (eff - 1u) / kBlockSize;
    bool bad = false;
    bool overflow = false;
    std::vector<Pair> bsel(kShortlistBlocks, {0u, kPad});
    uint32_t min_peak = UINT32_MAX;
    auto peak_at = [&](uint32_t i) -> uint32_t {
        if (i == pin) return kPad;
        const uint32_t key = block_max[i];
        if (key == kPad) bad = true;
        return key;
    };
    const uint32_t sel_count =
        host_wave_select(n_blocks, kShortlistBlocks, peak_at,
                         [&](uint32_t slot, uint32_t i, uint32_t key) {
                             if (slot < kShortlistBlocks) {
                                 bsel[slot] = {key, i};
                                 if (i != pin && key < min_peak) min_peak = key;
                             } else {
                                 overflow = true;
                             }
                         });
    if (bad || overflow || sel_count == 0u || sel_count > kShortlistBlocks ||
        bsel[sel_count - 1u].second != pin) {
        RowResult r = host_wave_full(scores, n, len);
        r.used_full_scan = true;
        return r;
    }

    const uint32_t full_blocks = sel_count - 1u;
    const uint32_t full_span = full_blocks * kBlockSize;
    const uint32_t tail_span = eff - pin * kBlockSize;
    const uint32_t cand_count = full_span + tail_span;
    const uint32_t tau = sel_count == kShortlistBlocks ? min_peak : 0u;
    auto cand_token = [&](uint32_t ci) -> uint32_t {
        if (ci < full_span) {
            const uint32_t bslot = ci >> 3u;
            return (bsel[bslot].second << 3u) | (ci & (kBlockSize - 1u));
        }
        return (pin << 3u) + (ci - full_span);
    };

    bool nonfinite = false;
    std::vector<Pair> pairs(kTopK, {0u, kPad});
    auto token_at = [&](uint32_t ci) -> uint32_t {
        if (ci >= cand_count) return 0u;
        const uint32_t tok = cand_token(ci);
        const uint32_t key = score_key(scores[tok]);
        if (key == kPad) {
            nonfinite = true;
            return 0u;
        }
        if (tau && key < tau) return 0u;
        return key;
    };
    (void)host_wave_select(cand_count, kTopK, token_at,
                           [&](uint32_t slot, uint32_t ci, uint32_t key) {
                               if (slot < kTopK) pairs[slot] = {key, cand_token(ci)};
                               else overflow = true;
                           });
    if (bad || nonfinite || overflow) {
        RowResult r = host_wave_full(scores, n, len);
        r.used_full_scan = true;
        return r;
    }
    RowResult r = padding_result(len > n ? kInvalidArgument : kOk);
    host_finish_pairs(r, pairs, scores);
    r.error = len > n ? kInvalidArgument : kOk;
    r.score_reads = cand_count;
    r.selected_blocks = sel_count;
    r.used_full_scan = false;
    return r;
}

// Host mirror of the production-matched streaming baseline kernels: radix
// cutoff over all n positions, per-tile counts, tile offsets, wave scatter,
// and the final bitonic rank sort.
RowResult host_streaming_full(const float *scores, unsigned n, unsigned len) {
    const unsigned eff = len < n ? len : n;
    bool nonfinite = false;
    auto token_key = [&](unsigned i) -> uint32_t {
        if (i >= eff) return 0u;
        const uint32_t key = score_key(scores[i]);
        if (key == kPad) {
            nonfinite = true;
            return 0u;
        }
        return key;
    };

    uint32_t prefix = 0;
    uint32_t rank = kTopK;
    for (int sh_i = 24; sh_i >= 0 && rank; sh_i -= 8) {
        const uint32_t shift = static_cast<uint32_t>(sh_i);
        uint32_t bins[256] = {};
        for (unsigned i = 0; i < n; ++i) {
            const uint32_t key = token_key(i);
            if (matches(key, prefix, shift)) {
                const uint32_t b = (key >> shift) & 255u;
                bins[b] = sat_add_u32(bins[b], 1u);
            }
        }
        uint32_t acc = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = bins[b];
            if (sat_add_u32(acc, c) >= rank) {
                const Cutoff next =
                    select_bin(prefix | (static_cast<uint32_t>(b) << shift), rank - acc, c);
                prefix = next.key;
                rank = next.rank;
                found = true;
                break;
            }
            acc = sat_add_u32(acc, c);
        }
        if (!found) {
            prefix = 0;
            rank = 0;
        }
    }

    const unsigned tiles = (n + 1023u) / 1024u;
    std::vector<uint32_t> above(tiles, 0), equal(tiles, 0);
    for (unsigned i = 0; i < n; ++i) {
        const uint32_t key = token_key(i);
        if (key > prefix) above[i / 1024u] = sat_add_u32(above[i / 1024u], 1u);
        if (key && key == prefix)
            equal[i / 1024u] = sat_add_u32(equal[i / 1024u], 1u);
    }
    std::vector<uint32_t> written(tiles, 0), seen(tiles, 0);
    uint32_t prior = 0, ties = 0;
    for (unsigned t = 0; t < tiles; ++t) {
        seen[t] = ties;
        written[t] = sat_add_u32(prior, ties < rank ? ties : rank);
        prior = sat_add_u32(prior, above[t]);
        ties = sat_add_u32(ties, equal[t]);
    }
    std::vector<uint32_t> out(kTopK, kPad);
    for (unsigned t = 0; t < tiles; ++t) {
        uint32_t w = written[t];
        uint32_t seen_local = seen[t];
        const unsigned stop = std::min((t + 1u) * 1024u, n);
        for (unsigned i = t * 1024u; i < stop; ++i) {
            const uint32_t key = token_key(i);
            const bool tied = key && key == prefix;
            const bool keep = key > prefix || (tied && seen_local < rank);
            if (keep && i < eff) out[w++] = i;
            if (tied) seen_local = sat_add_u32(seen_local, 1u);
        }
    }
    std::vector<Pair> pairs(kTopK, {0u, kPad});
    for (unsigned slot = 0; slot < kTopK; ++slot) {
        const uint32_t id = out[slot];
        if (id != kPad) {
            const uint32_t key = score_key(scores[id]);
            pairs[slot] = {key == kPad ? 0u : key, id};
        }
    }
    RowResult r =
        padding_result(len > n ? kInvalidArgument : (nonfinite ? kNonfinite : kOk));
    host_finish_pairs(r, pairs, scores);
    r.error = len > n ? kInvalidArgument : (nonfinite ? kNonfinite : kOk);
    r.score_reads = eff;
    r.used_full_scan = true;
    return r;
}

struct Stats {
    size_t reads = 0;
    size_t blocks = 0;
    uint32_t error = kOk;
    bool fallback = false;
};

Stats run_case(const std::string &label, const float *scores, unsigned n, unsigned len,
               bool run_wave_emulation = true) {
    ++g_cases;
    const RowResult full = select_2048_full(scores, n, len);
    const std::vector<uint32_t> bm = emitted_block_max(scores, n, len);
    const RowResult short_res = select_2048_shortlist(scores, n, len, bm.data());
    std::string why;
    if (!exact_equal(full, short_res, &why))
        fail(label, "shortlist vs full: " + why);
    if (!verify_format(full, scores, n, len, &why)) fail(label, "full format: " + why);
    if (!verify_format(short_res, scores, n, len, &why))
        fail(label, "shortlist format: " + why);
    if (!short_res.used_full_scan && short_res.score_reads > kShortlistKeys)
        fail(label, "shortlist read bound: " + std::to_string(short_res.score_reads));
    if (short_res.used_full_scan) {
        if (full.error == kOk)
            fail(label, "full fallback without error");
    }
    if (run_wave_emulation) {
        const RowResult wave_short = host_wave_shortlist(scores, n, len, bm.data());
        if (!exact_equal(full, wave_short, &why))
            fail(label, "wave shortlist vs full: " + why);
        const RowResult wave_full = host_wave_full(scores, n, len);
        if (!exact_equal(full, wave_full, &why))
            fail(label, "wave full vs reference: " + why);
    }
    return {short_res.score_reads, short_res.selected_blocks, full.error,
            short_res.used_full_scan};
}

void test_sat_and_key() {
    expect_true(sat_add_u32(0, 0) == 0, "sat_add", "0+0");
    expect_true(sat_add_u32(7, 9) == 16, "sat_add", "7+9");
    expect_true(sat_add_u32(UINT32_MAX, 0) == UINT32_MAX, "sat_add", "sentinel+0");
    expect_true(sat_add_u32(0, UINT32_MAX) == UINT32_MAX, "sat_add", "0+sentinel");
    expect_true(sat_add_u32(UINT32_MAX, 1) == UINT32_MAX, "sat_add", "sentinel+1");
    expect_true(sat_add_u32(UINT32_MAX - 2u, 5u) == UINT32_MAX, "sat_add", "overflow");
    expect_true(sat_add_u32(UINT32_MAX - 1u, 1u) == UINT32_MAX, "sat_add", "max sum");

    expect_true(score_key(-INFINITY) == 0u, "score_key", "-inf key");
    expect_true(score_key(0.0f) == kZeroKey && score_key(-0.0f) == kZeroKey, "score_key",
                "zero key equality");
    expect_true(score_key(INFINITY) == kPad, "score_key", "+inf key");
    for (uint32_t pat : {kQuietNaN, kSignalingNaN, kNegQuietNaN, kNegSignalingNaN, kAllOnesNaN}) {
        expect_true(score_key(real(pat)) == kPad, "score_key", "NaN key " + std::to_string(pat));
        expect_true(real(pat) != real(pat), "score_key", "NaN fixture not NaN");
    }
    const float neg_max = real(0xff7fffffu);
    expect_true(score_key(neg_max) > 0 && score_key(neg_max) < score_key(-1.0f), "score_key",
                "negative order");
    expect_true(score_key(-1.0f) < score_key(-0.0f) && score_key(0.0f) < score_key(1.0f),
                "score_key", "zero barrier order");
    expect_true(score_key(1.0f) < score_key(real(0x7f7fffffu)), "score_key", "positive order");

    for (uint32_t u = 1; u < 5000; ++u) {
        const float v = real(u);
        const uint32_t key = score_key(v);
        if ((u & 0x7f800000u) == 0x7f800000u) continue;
        expect_true(key != 0 && key != kPad, "score_key", "finite key bounds");
        if ((u & 0x7fffffffu) == 0) {
            expect_true(key == kZeroKey, "raw_bits", "zero key");
            expect_true(raw_bits_from_key(key, u) == u, "raw_bits", "zero roundtrip");
        } else {
            expect_true(raw_bits_from_key(key) == u, "raw_bits", "nonzero roundtrip");
        }
    }
    for (uint32_t t = 0; t < 20000; ++t) {
        const uint64_t h = splitmix64(0x1234ull + t);
        uint32_t u = static_cast<uint32_t>(h);
        if ((u & 0x7f800000u) == 0x7f800000u) u ^= 0x00800000u;
        const uint32_t key = score_key(real(u));
        if ((u & 0x7fffffffu) == 0) {
            expect_true(raw_bits_from_key(key, u) == u, "raw_bits", "random zero roundtrip");
        } else {
            expect_true(raw_bits_from_key(key) == u, "raw_bits", "random roundtrip");
        }
    }
    expect_true(raw_bits_from_key(0) == kNegInfBits, "raw_bits", "zero key padding");
}

void test_block_max_contract() {
    {
        const unsigned n = 409647;
        const unsigned blocks = block_count(n);
        std::vector<float> x(n);
        fill_mixed_finite(x, 0x77u);
        const std::vector<uint32_t> bm = emitted_block_max(x.data(), n, n);
        expect_true(bm.size() == blocks, "block_max", "size tail");
        const unsigned pin = (n - 1) / kBlockSize;
        expect_true(pin == 51205u && blocks == 51206u, "block_max", "expected tail geometry");
        expect_true(bm[pin] == kPad, "block_max", "pin sentinel");
        expect_true((n - 1) % kBlockSize == 6u, "block_max", "tail remainder");
        const unsigned len = 409303u;
        const unsigned short_pin = (len - 1) / kBlockSize;
        std::vector<uint32_t> bm_short = emitted_block_max(x.data(), n, len);
        expect_true(bm_short.size() == blocks, "block_max", "short size");
        expect_true(bm_short[short_pin] == kPad, "block_max", "short pin sentinel");
        for (unsigned b = block_count(len); b < blocks; ++b)
            expect_true(bm_short[b] == 0u, "block_max", "unreachable block nonzero");
    }
    {
        std::vector<float> x(9, 1.0f);
        const auto bm = emitted_block_max(x.data(), 9, 9);
        expect_true(bm.size() == 2u && bm[0] != kPad && bm[1] == kPad, "block_max",
                    "n=9 pin block");
        x[0] = real(kQuietNaN);
        const auto bm_nan = emitted_block_max(x.data(), 9, 9);
        expect_true(bm_nan[0] == kPad, "block_max", "nonfinite block sentinel");
        const auto bm_zero_len = emitted_block_max(x.data(), 9, 0);
        expect_true(bm_zero_len[0] == 0u && bm_zero_len[1] == 0u, "block_max",
                    "zero length no pin");
        std::vector<float> ni(9, -INFINITY);
        const auto bm_ni = emitted_block_max(ni.data(), 9, 9);
        expect_true(bm_ni[0] == 0u && bm_ni[1] == kPad, "block_max", "-inf blocks");
    }
}

void test_wave_layout() {
    const unsigned widths[] = {0u, 1u, 7u, 8u, 31u, 32u, 33u, 255u, 256u, 257u,
                               1024u, 2048u, 2049u, 4096u, 16392u, 65536u};
    const unsigned limits[] = {3u, 17u, 2048u, 2049u};
    for (unsigned width : widths) {
        for (unsigned mode = 0; mode < 5; ++mode) {
            std::vector<uint32_t> keys(width);
            for (unsigned i = 0; i < width; ++i) {
                const uint64_t h = splitmix64(0x5eedull ^ (uint64_t(width) << 24) ^ i ^
                                              (uint64_t(mode) << 40));
                if (mode == 0) keys[i] = 0u;
                else if (mode == 1) keys[i] = kZeroKey;
                else if (mode == 2) keys[i] = (i % 7u == 0u) ? 0u : kPad;
                else if (mode == 3)
                    keys[i] = (i % 7u == 0u) ? 0u : (0x90000000u + (i % 5u));
                else
                    keys[i] = (h & 3u) ? static_cast<uint32_t>(h) : ((h & 4u) ? 0u : kPad);
            }
            for (unsigned limit : limits) {
                std::vector<Pair> out(limit, {0u, kPad});
                bool overflow = false;
                const uint32_t total =
                    host_wave_select(width, limit, [&](uint32_t i) { return keys[i]; },
                                     [&](uint32_t slot, uint32_t i, uint32_t key) {
                                         if (slot < limit) out[slot] = {key, i};
                                         else overflow = true;
                                     });
                std::vector<Pair> expected;
                for (unsigned i = 0; i < width; ++i)
                    if (keys[i]) expected.push_back({keys[i], i});
                std::sort(expected.begin(), expected.end(), [](const Pair &a, const Pair &b) {
                    return better_pair(a.first, a.second, b.first, b.second);
                });
                if (expected.size() > limit) expected.resize(limit);
                std::sort(expected.begin(), expected.end(),
                          [](const Pair &a, const Pair &b) { return a.second < b.second; });
                std::string why;
                bool ok = !overflow && total == expected.size();
                if (ok) {
                    for (size_t i = 0; i < expected.size(); ++i) {
                        if (out[i] != expected[i]) {
                            why = "slot " + std::to_string(i);
                            ok = false;
                            break;
                        }
                    }
                }
                const std::string label = "wave_w" + std::to_string(width) + "_mode" +
                                          std::to_string(mode) + "_l" + std::to_string(limit);
                ++g_cases;
                if (!ok) fail(label, why.empty() ? "total/overflow" : why);
            }
        }
    }
}

void check_streaming(const std::string &label, const float *scores, unsigned n, unsigned len) {
    ++g_cases;
    const RowResult full = select_2048_full(scores, n, len);
    const RowResult stream = host_streaming_full(scores, n, len);
    std::string why;
    if (!exact_equal(full, stream, &why)) fail(label, "streaming emulation: " + why);
    if (!verify_format(stream, scores, n, len, &why))
        fail(label, "streaming format: " + why);
}

void test_streaming_baseline() {
    for (unsigned n : {2048u, 2049u, 4097u, 16385u, 65536u, 409600u, 409647u}) {
        std::vector<float> x(n);
        fill_mixed_finite(x, 0x5555ull + n);
        check_streaming("stream_mixed_n" + std::to_string(n), x.data(), n, n);
    }
    const unsigned n = 409647u;
    std::vector<float> x(n);
    fill_threshold_tie(x);
    check_streaming("stream_threshold_tie", x.data(), n, n);
    fill_neg_inf(x);
    check_streaming("stream_neg_inf", x.data(), n, n);
    fill_zero_signs(x);
    check_streaming("stream_zero_signs", x.data(), n, n);
    fill_skewed(x);
    check_streaming("stream_skewed", x.data(), n, n);
    fill_high_distinct_blocks(x);
    check_streaming("stream_high_distinct", x.data(), n, n);
    fill_mixed_finite(x, 0x6666u);
    set_special(x, 12345u, kQuietNaN);
    check_streaming("stream_quiet_nan", x.data(), n, n);
    fill_mixed_finite(x, 0x6667u);
    const unsigned short_len = 409303u;
    set_special(x, short_len - 1, kNegSignalingNaN);
    check_streaming("stream_short_nonfinite", x.data(), n, short_len);
    fill_mixed_finite(x, 0x6668u);
    check_streaming("stream_len_gt_n", x.data(), n, n + 5);
}

void test_checker_self_check() {
    std::vector<float> x(4097);
    fill_mixed_finite(x, 0x88u);
    const RowResult base = select_2048_full(x.data(), 4097, 4097);
    RowResult flipped = base;
    flipped.indices[10] = flipped.indices[10] == 4096 ? 4095 : flipped.indices[10] + 1;
    std::string why;
    expect_true(!exact_equal(base, flipped, &why), "self_check", "index mutation not caught");
    flipped = base;
    flipped.scores_bits[5] ^= 1u;
    expect_true(!exact_equal(base, flipped, &why), "self_check", "score mutation not caught");
    flipped = base;
    flipped.error = kNonfinite;
    expect_true(!exact_equal(base, flipped, &why), "self_check", "error mutation not caught");
    RowResult swapped = base;
    std::swap(swapped.indices[0], swapped.indices[1]);
    std::swap(swapped.scores_bits[0], swapped.scores_bits[1]);
    expect_true(!verify_format(swapped, x.data(), 4097, 4097, &why), "self_check",
                "rank order swap not caught");
    RowResult padded_mid = base;
    padded_mid.indices[100] = kPad;
    padded_mid.scores_bits[100] = kNegInfBits;
    expect_true(!verify_format(padded_mid, x.data(), 4097, 4097, &why), "self_check",
                "padding mid not caught");
    RowResult bad_bits = base;
    bad_bits.scores_bits[3] ^= 1u;
    expect_true(!verify_format(bad_bits, x.data(), 4097, 4097, &why), "self_check",
                "source score mismatch not caught");
    RowResult out_of_range = base;
    out_of_range.indices[0] = 4097;
    expect_true(!verify_format(out_of_range, x.data(), 4097, 4097, &why), "self_check",
                "out of range not caught");
}

void test_small_boundaries() {
    const unsigned ns[] = {1u,   7u,    8u,    9u,    31u,   32u,   33u,   255u,  256u,
                           257u, 2047u, 2048u, 2049u, 4096u, 4097u, 16384u, 16385u};
    for (unsigned n : ns) {
        std::vector<float> x(n);
        const unsigned lens[] = {0u, 1u, n / 2u, n};
        for (unsigned len : lens) {
            if (len > n) continue;
            fill_zero_signs(x);
            run_case("small_zero_n" + std::to_string(n) + "_l" + std::to_string(len), x.data(), n,
                     len);
            fill_ties(x, 0x51u + n);
            run_case("small_ties_n" + std::to_string(n) + "_l" + std::to_string(len), x.data(), n,
                     len);
            fill_mixed_finite(x, 0x77u + n);
            run_case("small_mixed_n" + std::to_string(n) + "_l" + std::to_string(len), x.data(), n,
                     len);
            fill_neg_inf(x);
            run_case("small_neginf_n" + std::to_string(n) + "_l" + std::to_string(len), x.data(),
                     n, len);
        }
    }
}

void test_required_shapes() {
    const unsigned lens[] = {2048u, 2049u, 4097u, 65536u, 131072u, 262144u, 409600u, 409647u};
    const unsigned ms[] = {1u, 4u, 9u};
    for (unsigned n : lens) {
        for (unsigned m : ms) {
            for (unsigned r = 0; r < m; ++r) {
                std::vector<float> x(n);
                const uint64_t seed =
                    0x2049ull ^ (uint64_t(n) << 32) ^ (uint64_t(m) << 20) ^ (0x9e37u + r);
                fill_mixed_finite(x, seed);
                const std::string label = "mixed_n" + std::to_string(n) + "_m" +
                                          std::to_string(m) + "_r" + std::to_string(r);
                const Stats st = run_case(label, x.data(), n, n, (r < 2));
                if (st.error != kOk) fail(label, "unexpected error");
                if (st.fallback) fail(label, "unexpected fallback");
                if (st.reads > kShortlistKeys) fail(label, "read bound");
                if (n >= 65536u) {
                    const unsigned pin = (n - 1u) / kBlockSize;
                    const unsigned tail_span = n - pin * kBlockSize;
                    const size_t expect_reads = size_t(kTopK) * kBlockSize + tail_span;
                    if (st.blocks != kShortlistBlocks || st.reads != expect_reads)
                        fail(label, "expected full 2049-block candidates reads=" +
                                        std::to_string(st.reads) + " blocks=" +
                                        std::to_string(st.blocks));
                }
            }
        }
    }
}

void test_adversarial_distributions() {
    struct Named {
        const char *name;
        void (*fill)(std::vector<float> &);
    };
    const Named simple[] = {
        {"zero_signs", [](std::vector<float> &x) { fill_zero_signs(x); }},
        {"neg_inf", [](std::vector<float> &x) { fill_neg_inf(x); }},
        {"all_equal", [](std::vector<float> &x) { fill_all_equal(x, 1.25f); }},
        {"ties", [](std::vector<float> &x) { fill_ties(x, 0x2222u); }},
        {"high_distinct", [](std::vector<float> &x) { fill_high_distinct_blocks(x); }},
        {"block_peak_ties", [](std::vector<float> &x) { fill_block_peak_ties(x); }},
        {"threshold_tie", [](std::vector<float> &x) { fill_threshold_tie(x); }},
        {"threshold_tie_partial", [](std::vector<float> &x) { fill_threshold_tie_partial(x); }},
        {"single_spike_per_block", [](std::vector<float> &x) { fill_single_spike_per_block(x); }},
        {"reverse_sorted", [](std::vector<float> &x) { fill_reverse_sorted(x); }},
        {"random_finite", [](std::vector<float> &x) { fill_random_finite(x, 0x7777u); }},
        {"skewed", [](std::vector<float> &x) { fill_skewed(x); }},
    };

    const unsigned simple_lens[] = {2048u,  2049u,  4097u,   65536u,
                                    131072u, 262144u, 409600u, 409647u};
    for (unsigned n : simple_lens) {
        std::vector<float> x(n);
        for (const auto &c : simple) {
            c.fill(x);
            run_case(std::string(c.name) + "_n" + std::to_string(n), x.data(), n, n);
        }
    }

    const unsigned n = 409647u;
    std::vector<float> x(n);
    fill_zero_signs(x);
    const RowResult z = select_2048_full(x.data(), n, n);
    bool zok = z.error == kOk;
    for (unsigned i = 0; i < kTopK; ++i) {
        zok &= z.indices[i] == i;
        zok &= z.scores_bits[i] == ((i & 1u) ? 0x80000000u : 0u);
    }
    expect_true(zok, "adv_zero_signs", "tie/index/bit preservation");

    fill_neg_inf(x);
    const RowResult ni = select_2048_full(x.data(), n, n);
    const Stats nis = run_case("adv_neg_inf_check", x.data(), n, n);
    bool niok = ni.error == kOk && nis.reads == 7u && nis.blocks == 1u;
    for (unsigned i = 0; i < kTopK; ++i)
        niok &= ni.indices[i] == kPad && ni.scores_bits[i] == kNegInfBits;
    expect_true(niok, "adv_neg_inf", "padding or pin-only reads");

    fill_threshold_tie(x);
    const Stats ttst = run_case("adv_threshold_tie_check", x.data(), n, n);
    const RowResult tt = select_2048_full(x.data(), n, n);
    bool ttok = ttst.error == kOk;
    for (unsigned i = 0; i < kTopK; ++i) {
        ttok &= tt.indices[i] == i * kBlockSize;
        ttok &= tt.scores_bits[i] == bits(1.0f);
    }
    expect_true(ttok, "adv_threshold_tie", "2048-way tie boundary");

    fill_threshold_tie_partial(x);
    const RowResult tp = select_2048_full(x.data(), n, n);
    run_case("adv_threshold_tie_partial_check", x.data(), n, n);
    bool tpok = tp.error == kOk;
    for (unsigned i = 0; i < 100; ++i) {
        tpok &= tp.indices[i] == i * kBlockSize;
        tpok &= tp.scores_bits[i] == bits(2.0f);
    }
    for (unsigned i = 100; i < kTopK; ++i) {
        tpok &= tp.indices[i] == i * kBlockSize;
        tpok &= tp.scores_bits[i] == bits(1.0f);
    }
    expect_true(tpok, "adv_threshold_tie_partial", "partial tie rank");

    fill_block_peak_ties(x);
    const Stats bp = run_case("adv_block_peak_ties_check", x.data(), n, n);
    const RowResult bpr = select_2048_full(x.data(), n, n);
    bool bpok = bp.error == kOk;
    for (unsigned i = 0; i < kTopK; ++i) {
        bpok &= bpr.indices[i] == i * kBlockSize + (kBlockSize - 1u);
        bpok &= bpr.scores_bits[i] == bits(2.0f);
    }
    expect_true(bpok, "adv_block_peak_ties", "one winner per block");

    fill_high_distinct_blocks(x);
    const Stats hd = run_case("adv_high_distinct_check", x.data(), n, n);
    const RowResult hdr = select_2048_full(x.data(), n, n);
    bool hdok = hd.error == kOk && hd.blocks == kShortlistBlocks;
    for (unsigned i = 0; i < kTopK; ++i) {
        hdok &= hdr.indices[i] == i * kBlockSize;
        hdok &= hdr.scores_bits[i] == bits(1.0f);
    }
    expect_true(hdok, "adv_high_distinct", "2048 distinct blocks");

    fill_reverse_sorted(x);
    const Stats rs = run_case("adv_reverse_check", x.data(), n, n);
    const RowResult rsr = select_2048_full(x.data(), n, n);
    bool rsok = rs.error == kOk;
    for (unsigned i = 0; i < kTopK; ++i) rsok &= rsr.indices[i] == i;
    expect_true(rsok, "adv_reverse", "descending rank");

    fill_skewed(x);
    const Stats sk = run_case("adv_skewed_check", x.data(), n, n);
    expect_true(sk.error == kOk && sk.blocks == kShortlistBlocks && sk.reads <= kShortlistKeys,
                "adv_skewed", "skewed summary");

    fill_single_spike_per_block(x);
    const Stats sp = run_case("adv_single_spike_check", x.data(), n, n);
    expect_true(sp.error == kOk && sp.blocks == kShortlistBlocks && sp.reads <= kShortlistKeys,
                "adv_single_spike", "single spike summary");

    fill_neg_inf(x);
    x[n - 3] = 5.0f;
    x[n - 2] = 6.0f;
    x[n - 1] = 7.0f;
    const Stats tail = run_case("adv_pin_tail_high", x.data(), n, n);
    const RowResult tailr = select_2048_full(x.data(), n, n);
    bool tailok = tail.error == kOk && tailr.indices[0] == n - 1 && tailr.indices[1] == n - 2 &&
                  tailr.indices[2] == n - 3;
    for (unsigned i = 3; i < kTopK; ++i) tailok &= tailr.indices[i] == kPad;
    expect_true(tailok, "adv_pin_tail", "partial pin tail");
}

void test_error_paths() {
    const unsigned n = 409647u;
    std::vector<float> x(n);
    const uint32_t patterns[] = {kPosInf, kQuietNaN, kSignalingNaN, kNegQuietNaN,
                                 kNegSignalingNaN, kAllOnesNaN};
    for (uint32_t pat : patterns) {
        fill_mixed_finite(x, 0x333au + pat);
        set_special(x, 12345u, pat);
        const RowResult full = select_2048_full(x.data(), n, n);
        const auto bm = emitted_block_max(x.data(), n, n);
        const RowResult shr = select_2048_shortlist(x.data(), n, n, bm.data());
        const RowResult wave = host_wave_shortlist(x.data(), n, n, bm.data());
        std::string why;
        bool ok = full.error == kNonfinite && shr.error == kNonfinite && shr.used_full_scan &&
                  wave.used_full_scan && exact_equal(full, shr, &why) &&
                  exact_equal(full, wave, &why);
        for (unsigned i = 0; i < kTopK && ok; ++i) ok &= full.indices[i] != 12345u;
        if (ok) ok = verify_format(full, x.data(), n, n, &why);
        ++g_cases;
        if (!ok) fail("error_pat_" + std::to_string(pat), "nonfinite handling: " + why);
    }
    {
        fill_mixed_finite(x, 0x4444u);
        set_special(x, 0, kQuietNaN);
        const RowResult full = select_2048_full(x.data(), n, n);
        const auto bm = emitted_block_max(x.data(), n, n);
        const RowResult shr = select_2048_shortlist(x.data(), n, n, bm.data());
        expect_true(full.error == kNonfinite && shr.error == kNonfinite && shr.used_full_scan,
                    "error_first_nan", "first token nonfinite");
    }
    {
        fill_mixed_finite(x, 0x4445u);
        set_special(x, n - 2, kSignalingNaN);
        const RowResult full = select_2048_full(x.data(), n, n);
        const auto bm = emitted_block_max(x.data(), n, n);
        const RowResult shr = select_2048_shortlist(x.data(), n, n, bm.data());
        const RowResult wave = host_wave_shortlist(x.data(), n, n, bm.data());
        std::string why;
        expect_true(full.error == kNonfinite && shr.used_full_scan && wave.used_full_scan &&
                        exact_equal(full, shr, &why) && exact_equal(full, wave, &why),
                    "error_pin_nan", "pin nonfinite fallback");
    }
    {
        fill_mixed_finite(x, 0x4446u);
        const unsigned len = 409303u;
        set_special(x, len + 11, kQuietNaN);
        set_special(x, n - 1, kPosInf);
        const RowResult full = select_2048_full(x.data(), n, len);
        const auto bm = emitted_block_max(x.data(), n, len);
        const RowResult shr = select_2048_shortlist(x.data(), n, len, bm.data());
        const RowResult wave = host_wave_shortlist(x.data(), n, len, bm.data());
        std::string why;
        bool ok = full.error == kOk && !shr.used_full_scan &&
                  exact_equal(full, shr, &why) && exact_equal(full, wave, &why) &&
                  verify_format(full, x.data(), n, len, &why);
        for (unsigned i = 0; i < kTopK && ok; ++i) ok &= full.indices[i] < len;
        ++g_cases;
        if (!ok) fail("error_nan_beyond_len", "unreachable nonfinite: " + why);
    }
    {
        fill_mixed_finite(x, 0x4447u);
        const unsigned len = 409303u;
        set_special(x, len - 1, kNegSignalingNaN);
        const RowResult full = select_2048_full(x.data(), n, len);
        const auto bm = emitted_block_max(x.data(), n, len);
        const RowResult shr = select_2048_shortlist(x.data(), n, len, bm.data());
        expect_true(full.error == kNonfinite && shr.used_full_scan &&
                        exact_equal(full, shr),
                    "error_neg_snan_inside", "negative signaling NaN");
    }
    {
        fill_mixed_finite(x, 0x4448u);
        const RowResult full = select_2048_full(x.data(), n, n + 5);
        const auto bm = emitted_block_max(x.data(), n, n + 5);
        const RowResult shr = select_2048_shortlist(x.data(), n, n + 5, bm.data());
        expect_true(full.error == kInvalidArgument && shr.error == kInvalidArgument &&
                        !shr.used_full_scan && exact_equal(full, shr),
                    "error_len_gt_n", "length greater than width");
    }
    {
        fill_mixed_finite(x, 0x4449u);
        set_special(x, 0, kPosInf);
        const RowResult full = select_2048_full(x.data(), n, n + 5);
        const auto bm = emitted_block_max(x.data(), n, n + 5);
        const RowResult shr = select_2048_shortlist(x.data(), n, n + 5, bm.data());
        expect_true(full.error == kInvalidArgument && shr.error == kInvalidArgument &&
                        exact_equal(full, shr),
                    "error_invalid_priority", "invalid beats nonfinite");
    }
    {
        fill_mixed_finite(x, 0x444au);
        set_special(x, 0, kQuietNaN);
        const RowResult full = select_2048_full(x.data(), n, 0);
        const auto bm = emitted_block_max(x.data(), n, 0);
        const RowResult shr = select_2048_shortlist(x.data(), n, 0, bm.data());
        const RowResult wave = host_wave_shortlist(x.data(), n, 0, bm.data());
        bool ok = full.error == kOk && shr.error == kOk && exact_equal(full, shr) &&
                  exact_equal(full, wave);
        for (unsigned i = 0; i < kTopK && ok; ++i)
            ok &= full.indices[i] == kPad && full.scores_bits[i] == kNegInfBits;
        expect_true(ok, "error_zero_len_nan", "len=0 ignores all scores");
    }
}

void test_negative_controls() {
    {
        const unsigned n = 409647u;
        std::vector<float> x(n);
        fill_threshold_tie(x);
        const RowResult full = select_2048_full(x.data(), n, n);
        std::vector<uint32_t> bm = emitted_block_max(x.data(), n, n);
        bm[0] = 0u; // false drop of a winning block
        const RowResult corrupted = select_2048_shortlist(x.data(), n, n, bm.data());
        std::string why;
        const bool equal = exact_equal(full, corrupted, &why);
        expect_true(!equal, "negative_false_drop", "corrupted peak did not change output");
        expect_true(verify_format(corrupted, x.data(), n, n, &why), "negative_false_drop",
                    "corrupted result format");
    }
    {
        const unsigned n = 409647u;
        std::vector<float> x(n);
        fill_mixed_finite(x, 0x9999u);
        std::vector<uint32_t> bm = emitted_block_max(x.data(), n, n);
        bm[100] = kPad; // forces full-scan fallback, no error should be invented
        const RowResult full = select_2048_full(x.data(), n, n);
        const RowResult shr = select_2048_shortlist(x.data(), n, n, bm.data());
        std::string why;
        expect_true(shr.used_full_scan && shr.error == kOk && exact_equal(full, shr, &why),
                    "negative_sentinel_fallback", "sentinel fallback");
    }
    {
        const unsigned n = 409647u;
        const unsigned len = 409303u;
        std::vector<float> x(n);
        fill_mixed_finite(x, 0x999au);
        std::vector<uint32_t> bm = emitted_block_max(x.data(), n, len);
        const unsigned pin = (len - 1u) / kBlockSize;
        bm[pin + 5u] = 0xff7fffffu; // highest finite key; makes pin not last -> fallback
        const RowResult full = select_2048_full(x.data(), n, len);
        const RowResult shr = select_2048_shortlist(x.data(), n, len, bm.data());
        std::string why;
        expect_true(shr.used_full_scan && exact_equal(full, shr, &why),
                    "negative_pin_not_last", "corrupted tail block order fallback");
    }
}

} // namespace

int main() {
    test_sat_and_key();
    test_block_max_contract();
    test_wave_layout();
    test_streaming_baseline();
    test_checker_self_check();
    test_small_boundaries();
    test_required_shapes();
    test_adversarial_distributions();
    test_error_paths();
    test_negative_controls();
    std::printf("SUMMARY cases=%d fails=%d\n", g_cases, g_fails);
    return g_fails == 0 ? 0 : 1;
}
