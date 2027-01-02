#pragma once
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace idx513 {

constexpr uint32_t kPad = UINT32_MAX;
constexpr unsigned kTopTokens = 512;
constexpr unsigned kTopBlocks = 2048;
constexpr unsigned kBlockKeys = 8;
constexpr unsigned kShortlistBlocks = kTopTokens + 1; // 513
constexpr unsigned kShortlistKeys = kShortlistBlocks * kBlockKeys; // 4104
constexpr unsigned kContextMax = 1u << 20;

constexpr uint32_t kOk = 0;
constexpr uint32_t kInvalidArgument = 1;
constexpr uint32_t kNonfinite = 3;

constexpr uint32_t kPosInf = 0x7f800000u;
constexpr uint32_t kNegInf = 0xff800000u;
constexpr uint32_t kQuietNaN = 0x7fc00000u;
constexpr uint32_t kSignalingNaN = 0x7f800001u;
constexpr uint32_t kNegQuietNaN = 0xffc0ab01u;
constexpr uint32_t kNegSignalingNaN = 0xff800001u;
constexpr uint32_t kAllOnesNaN = 0x7fffffffu;

inline uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float real(uint32_t u) { return std::bit_cast<float>(u); }

// Exact host mirror of selection.hpp score_key.
inline uint32_t score_key(float x) {
    uint32_t u = bits(x);
    uint32_t mag = u & 0x7fffffffu;
    if (u == 0xff800000u) return 0;
    if (mag >= 0x7f800000u) return UINT32_MAX;
    if (!mag) return 0x80000000u;
    return u >> 31 ? ~u : u ^ 0x80000000u;
}

inline bool matches(uint32_t key, uint32_t prefix, unsigned shift) {
    return key && (key & (0xffffff00u << shift)) == prefix;
}

struct Cutoff {
    uint32_t key, rank;
};

// Complete bin accepts every key at or above its lower bound. Zero excludes padding.
inline Cutoff select_bin(uint32_t low, uint32_t need, uint32_t count) {
    if (need == count) return {low ? low - 1 : 0, 0};
    return {low, need};
}

inline uint32_t winner_count(uint32_t key, uint32_t cutoff) {
    return key > cutoff ? 1u : (key && key == cutoff ? 1u << 16 : 0u);
}

inline uint32_t wave_winners(uint32_t above, uint32_t tied, uint32_t rank) {
    return above | ((tied < rank ? tied : rank) << 16);
}

inline uint32_t kept_before(uint32_t count, uint32_t rank) {
    const uint32_t ties = count >> 16;
    return (count & 65535u) + (ties < rank ? ties : rank);
}

inline uint32_t block_key(const float *x, unsigned i, unsigned len) {
    if (len && i == (len - 1) / 8) return UINT32_MAX;
    uint32_t high = 0;
    const unsigned first = i * 8;
    for (unsigned j = first; j < first + 8 && j < len; ++j) {
        uint32_t key = score_key(x[j]);
        if (high < key) high = key;
    }
    return high;
}

inline std::vector<uint32_t> emitted_peaks(const float *scores, unsigned n, unsigned len) {
    if (!n || n > kContextMax) throw std::invalid_argument("emitted_peaks width");
    const unsigned eff = len < n ? len : n;
    const unsigned blocks = (n + 7) / 8;
    std::vector<uint32_t> peaks(blocks);
    for (unsigned b = 0; b < blocks; ++b) peaks[b] = block_key(scores, b, eff);
    return peaks;
}

// Production radix order: decreasing key, then increasing position.
inline std::vector<uint32_t> radix_select_ids(const std::vector<uint32_t> &keys, unsigned limit) {
    uint32_t prefix = 0;
    uint32_t rank = keys.size() > limit ? limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        uint32_t bins[256] = {};
        for (uint32_t v : keys)
            if (matches(v, prefix, static_cast<unsigned>(shift)))
                ++bins[(v >> shift) & 255u];
        int b = 255;
        while (b >= 0 && bins[b] < rank) {
            rank -= bins[b];
            --b;
        }
        if (b < 0) {
            prefix = 0;
            rank = 0;
            break;
        }
        Cutoff next = select_bin(prefix | (uint32_t(b) << shift), rank, bins[b]);
        prefix = next.key;
        rank = next.rank;
    }
    std::vector<uint32_t> ids;
    ids.reserve(limit);
    for (uint32_t i = 0; i < keys.size(); ++i) {
        uint32_t v = keys[i];
        if (v > prefix) ids.push_back(i);
        else if (v && v == prefix && rank) {
            ids.push_back(i);
            --rank;
        }
    }
    assert(ids.size() <= limit);
    ids.resize(limit, UINT32_MAX);
    return ids;
}

struct Result {
    std::vector<int32_t> positions;
    std::vector<uint32_t> block_ids;
    uint32_t error = kOk;
    bool operator==(const Result &) const = default;
};

struct Hit {
    uint32_t value, id;
};

inline bool better(Hit a, Hit b) {
    return a.value != b.value ? a.value > b.value : a.id < b.id;
}

// Exact dense hm_select_tiled_with_maxima reference for one row.
inline Result production_reference_dense(const float *scores, unsigned n, unsigned len) {
    if (!n || n > kContextMax) throw std::invalid_argument("dense width");
    const unsigned blocks = (n + 7) / 8;
    const unsigned eff = len < n ? len : n;
    std::vector<uint32_t> peaks(blocks);
    for (unsigned b = 0; b < blocks; ++b) peaks[b] = block_key(scores, b, eff);

    std::vector<uint32_t> keys(n, 0);
    bool nonfinite = false;
    for (unsigned i = 0; i < eff; ++i) {
        uint32_t k = score_key(scores[i]);
        if (k == UINT32_MAX) nonfinite = true;
        else keys[i] = k;
    }
    Result result;
    result.block_ids = radix_select_ids(peaks, kTopBlocks);
    auto token_ids = radix_select_ids(keys, kTopTokens);
    result.positions.resize(kTopTokens);
    for (unsigned i = 0; i < kTopTokens; ++i)
        result.positions[i] = token_ids[i] == UINT32_MAX ? -1 : static_cast<int32_t>(token_ids[i]);
    result.error = len > n ? kInvalidArgument : (nonfinite ? kNonfinite : kOk);
    return result;
}

struct SortedResult {
    std::vector<int32_t> positions;
    std::vector<uint32_t> block_ids;
    bool error = false;
    bool operator==(const SortedResult &) const = default;
};

// Port of study/a09 index_400k_spec.hpp select_dense with the production block cap.
inline SortedResult a09_sorted_reference_dense(const float *x, unsigned n, unsigned len) {
    if (len > n || n > kContextMax) throw std::invalid_argument("selection shape");
    std::vector<Hit> peaks, tokens;
    bool error = false;
    for (unsigned i = 0; i < len; i += 8) {
        uint32_t high = 0;
        const unsigned stop = std::min(i + 8, len);
        for (unsigned j = i; j < stop; ++j) {
            uint32_t v = score_key(x[j]);
            error |= v == kPad;
            high = std::max(high, v);
        }
        if (i + 8 >= len) high = kPad;
        if (high) peaks.push_back({high, i / 8});
    }
    const size_t limit = error ? peaks.size()
                               : std::min<size_t>(peaks.size(), std::max(kShortlistBlocks, kTopBlocks));
    std::partial_sort(peaks.begin(), peaks.begin() + static_cast<std::ptrdiff_t>(limit), peaks.end(), better);
    peaks.resize(limit);

    SortedResult result;
    for (size_t i = 0; i < std::min<size_t>(peaks.size(), kTopBlocks); ++i)
        result.block_ids.push_back(peaks[i].id);
    std::sort(result.block_ids.begin(), result.block_ids.end());
    result.block_ids.resize(kTopBlocks, kPad);

    if (!error && peaks.size() > kShortlistBlocks) peaks.resize(kShortlistBlocks);
    for (auto b : peaks) {
        const unsigned first = b.id * 8;
        const unsigned stop = std::min(first + 8, len);
        for (unsigned i = first; i < stop; ++i) {
            uint32_t v = score_key(x[i]);
            if (v && v != kPad) tokens.push_back({v, i});
        }
    }
    std::partial_sort(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(tokens.size(), kTopTokens)),
                      tokens.end(), better);
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < std::min<size_t>(tokens.size(), kTopTokens); ++i) ids.push_back(tokens[i].id);
    std::sort(ids.begin(), ids.end());
    ids.resize(kTopTokens, kPad);
    result.positions.resize(kTopTokens);
    for (unsigned i = 0; i < kTopTokens; ++i)
        result.positions[i] = ids[i] == kPad ? -1 : static_cast<int32_t>(ids[i]);
    result.error = error;
    return result;
}

struct ModelResult {
    Result result;
    size_t score_reads = 0;
    bool used_full_scan = false;
};

// Sparse model of index_513_gfx1151 shortlist phases: top-2048 block radix,
// top-513 block radix over the selected 2048, candidate gather, local top-512.
// Invalid rows fall back to a full reachable score scan for exact diagnostics.
inline ModelResult shortlist_model_dense(const float *scores, unsigned n, unsigned len) {
    if (!n || n > kContextMax) throw std::invalid_argument("dense width");
    const unsigned blocks = (n + 7) / 8;
    const unsigned eff = len < n ? len : n;
    const unsigned pin = eff ? (eff - 1) / 8 : UINT32_MAX;

    std::vector<uint32_t> peaks(blocks);
    for (unsigned b = 0; b < blocks; ++b) peaks[b] = block_key(scores, b, eff);

    Result result;
    result.block_ids = radix_select_ids(peaks, kTopBlocks);
    result.positions.assign(kTopTokens, -1);

    std::vector<uint32_t> sel_ids;
    sel_ids.reserve(kTopBlocks);
    for (uint32_t id : result.block_ids)
        if (id != kPad) sel_ids.push_back(id);

    bool bad_peak = false;
    std::vector<uint32_t> sel_keys;
    sel_keys.reserve(sel_ids.size());
    for (uint32_t id : sel_ids) {
        uint32_t k = peaks[id];
        if (k == UINT32_MAX && id != pin) bad_peak = true;
        sel_keys.push_back(k);
    }

    size_t reads = 0;
    bool fallback = bad_peak;
    if (!fallback && eff > 0) {
        auto idx513 = radix_select_ids(sel_keys, kShortlistBlocks);
        std::vector<uint32_t> short_blocks;
        for (uint32_t idx : idx513)
            if (idx != kPad) short_blocks.push_back(sel_ids[idx]);

        bool nonfinite = false;
        if (!short_blocks.empty() && short_blocks.back() == pin) {
            const unsigned full_blocks = static_cast<unsigned>(short_blocks.size() - 1);
            const unsigned last_span = eff - pin * 8;
            std::vector<uint32_t> cand_keys;
            cand_keys.reserve(full_blocks * 8 + last_span);
            for (unsigned s = 0; s < short_blocks.size(); ++s) {
                const uint32_t b = short_blocks[s];
                const unsigned count = s + 1 == short_blocks.size() ? last_span : 8;
                for (unsigned j = 0; j < count; ++j) {
                    const unsigned token_id = b * 8 + j;
                    uint32_t k = score_key(scores[token_id]);
                    ++reads;
                    if (k == UINT32_MAX) {
                        nonfinite = true;
                        k = 0;
                    }
                    cand_keys.push_back(k);
                }
            }
            if (!nonfinite) {
                auto local_ids = radix_select_ids(cand_keys, kTopTokens);
                for (unsigned s = 0; s < kTopTokens; ++s) {
                    if (local_ids[s] == kPad) continue;
                    const unsigned ci = local_ids[s];
                    const unsigned bslot = ci < full_blocks * 8 ? ci / 8 : full_blocks;
                    const unsigned j = ci - bslot * 8;
                    result.positions[s] = static_cast<int32_t>(short_blocks[bslot] * 8 + j);
                }
                result.error = len > n ? kInvalidArgument : kOk;
                return {std::move(result), reads, false};
            }
            fallback = true;
        } else if (!short_blocks.empty()) {
            throw std::logic_error("emitted peaks did not place the pin last");
        } else {
            fallback = true;
        }
    }

    bool nonfinite_full = false;
    if (fallback) {
        std::vector<uint32_t> keys(n, 0);
        for (unsigned i = 0; i < eff; ++i) {
            uint32_t k = score_key(scores[i]);
            ++reads;
            if (k == UINT32_MAX) nonfinite_full = true;
            else keys[i] = k;
        }
        auto token_ids = radix_select_ids(keys, kTopTokens);
        for (unsigned s = 0; s < kTopTokens; ++s)
            result.positions[s] = token_ids[s] == kPad ? -1 : static_cast<int32_t>(token_ids[s]);
    }

    result.error = len > n ? kInvalidArgument
                           : ((bad_peak || nonfinite_full) ? kNonfinite : kOk);
    return {std::move(result), reads, fallback};
}

inline bool exact_equal(const Result &a, const Result &b, std::string *why = nullptr) {
    auto fail = [&](const std::string &msg) {
        if (why) *why = msg;
        return false;
    };
    if (a.error != b.error) return fail("error mismatch");
    if (a.positions.size() != kTopTokens || b.positions.size() != kTopTokens)
        return fail("positions size");
    if (a.block_ids.size() != kTopBlocks || b.block_ids.size() != kTopBlocks)
        return fail("block_ids size");
    for (unsigned i = 0; i < kTopTokens; ++i)
        if (a.positions[i] != b.positions[i])
            return fail("positions differ at " + std::to_string(i));
    for (unsigned i = 0; i < kTopBlocks; ++i)
        if (a.block_ids[i] != b.block_ids[i])
            return fail("block_ids differ at " + std::to_string(i));
    return true;
}

inline bool exact_equal(const Result &a, const SortedResult &b, std::string *why = nullptr) {
    Result rb;
    rb.positions = b.positions;
    rb.block_ids = b.block_ids;
    rb.error = b.error ? kNonfinite : kOk;
    return exact_equal(a, rb, why);
}

inline bool verify_format(const Result &r, unsigned n, std::string *why = nullptr) {
    auto fail = [&](const std::string &msg) {
        if (why) *why = msg;
        return false;
    };
    if (r.positions.size() != kTopTokens) return fail("positions size");
    if (r.block_ids.size() != kTopBlocks) return fail("block_ids size");
    bool padding = false;
    int32_t prev = -1;
    for (int32_t p : r.positions) {
        if (p == -1) {
            padding = true;
            continue;
        }
        if (padding) return fail("token after padding");
        if (p < 0 || unsigned(p) >= n) return fail("token out of range");
        if (p <= prev) return fail("tokens not strictly ascending");
        prev = p;
    }
    padding = false;
    uint32_t prev_block = 0;
    const unsigned blocks = (n + 7) / 8;
    bool have_block = false;
    for (uint32_t b : r.block_ids) {
        if (b == kPad) {
            padding = true;
            continue;
        }
        if (padding) return fail("block after padding");
        if (b >= blocks) return fail("block out of range");
        if (have_block && b <= prev_block) return fail("blocks not strictly ascending");
        prev_block = b;
        have_block = true;
    }
    return true;
}

inline std::string describe_result(const Result &r) {
    return "error=" + std::to_string(r.error) + " first_token=" + std::to_string(r.positions[0]) +
           " first_block=" + std::to_string(r.block_ids[0]);
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline float finite_float_from_bits(uint32_t u) {
    if ((u & 0x7f800000u) == 0x7f800000u) u ^= 0x00800000u;
    return real(u);
}

inline void fill_zero_signs(std::vector<float> &x) {
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i & 1) ? -0.0f : 0.0f;
}

inline void fill_neg_inf(std::vector<float> &x) {
    for (auto &v : x) v = -INFINITY;
}

inline void fill_ties(std::vector<float> &x, uint64_t seed) {
    for (size_t i = 0; i < x.size(); ++i) {
        uint64_t h = splitmix64(static_cast<uint64_t>(i) ^ seed);
        x[i] = static_cast<float>(static_cast<int>(h % 17) - 8);
    }
}

inline void fill_mixed_finite_row(float *x, unsigned n, uint64_t seed) {
    for (unsigned i = 0; i < n; ++i) {
        uint64_t h = splitmix64(static_cast<uint64_t>(i) ^ seed);
        uint32_t sel = static_cast<uint32_t>(h >> 56);
        uint32_t low = static_cast<uint32_t>(h);
        if (sel < 8) x[i] = (low & 1) ? -0.0f : 0.0f;
        else if (sel < 16) x[i] = -INFINITY;
        else if (sel < 96) x[i] = static_cast<float>(static_cast<int>((low >> 8) % 33) - 16);
        else x[i] = finite_float_from_bits(low);
    }
}

inline void fill_mixed_finite(std::vector<float> &x, uint64_t seed) {
    fill_mixed_finite_row(x.data(), static_cast<unsigned>(x.size()), seed);
}

inline void fill_high_distinct_blocks(std::vector<float> &x) {
    for (auto &v : x) v = -INFINITY;
    for (unsigned b = 0; b < kTopTokens; ++b) {
        size_t pos = static_cast<size_t>(b) * 8;
        if (pos < x.size()) x[pos] = 1.0f;
    }
}

inline void fill_block_ties(std::vector<float> &x) {
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (i % 8 == 7) ? 2.0f : -INFINITY;
}

inline void set_special(std::vector<float> &x, size_t index, uint32_t raw_bits) {
    x[index] = real(raw_bits);
}

} // namespace idx513
