#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace idx2049 {

// Mistral 5 Flash dense top-2048 selection with the A37 eight-token shortlist.
// A37 fixes block(i) = i / 8; the bound is <= 2049 candidate blocks (pin plus
// the top 2048 non-pinned blocks by (peak desc, block id asc)).
constexpr uint32_t kPad = UINT32_MAX;
constexpr unsigned kTopK = 2048;
constexpr unsigned kBlockSize = 8;
constexpr unsigned kShortlistBlocks = kTopK + 1; // 2049
constexpr unsigned kShortlistKeys = kShortlistBlocks * kBlockSize; // 16392
constexpr unsigned kContextMax = 524288; // A37 flash512K
constexpr unsigned kNumBlocksMax = (kContextMax + kBlockSize - 1) / kBlockSize;

constexpr uint32_t kOk = 0;
constexpr uint32_t kInvalidArgument = 1;
constexpr uint32_t kNonfinite = 3;

constexpr uint32_t kPosInf = 0x7f800000u;
constexpr uint32_t kNegInfBits = 0xff800000u;
constexpr uint32_t kZeroKey = 0x80000000u;
constexpr uint32_t kQuietNaN = 0x7fc00000u;
constexpr uint32_t kSignalingNaN = 0x7f800001u;
constexpr uint32_t kNegQuietNaN = 0xffc0ab01u;
constexpr uint32_t kNegSignalingNaN = 0xff800001u;
constexpr uint32_t kAllOnesNaN = 0x7fffffffu;

constexpr unsigned kBaselineTile = 1024;
constexpr unsigned kBaselineLocalMax = 16384;

inline uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float real(uint32_t u) { return std::bit_cast<float>(u); }

// Saturating add: 0xFFFFFFFF is a sentinel, never a count, so it must absorb
// every arithmetic combination instead of wrapping.
constexpr uint32_t sat_add_u32(uint32_t a, uint32_t b) {
    if (a == UINT32_MAX || b == UINT32_MAX) return UINT32_MAX;
    const uint32_t sum = a + b;
    return sum < a ? UINT32_MAX : sum;
}

// Exact host and device score order. -inf is the masked/bottom key (0) and is
// never selected. Other nonfinite inputs (NaN, +inf) map to kPad and set
// kNonfinite; finite values keep a strict total order with +0.0 == -0.0.
inline uint32_t score_key(float x) {
    const uint32_t u = bits(x);
    const uint32_t mag = u & 0x7fffffffu;
    if (u == kNegInfBits) return 0;
    if (mag >= 0x7f800000u) return kPad;
    if (!mag) return kZeroKey;
    return (u >> 31) ? ~u : (u ^ kZeroKey);
}

// Inverse of score_key for finite nonzero values. +0.0 and -0.0 share
// kZeroKey, so zero_bits supplies the original sign bit pattern.
inline uint32_t raw_bits_from_key(uint32_t key, uint32_t zero_bits = 0) {
    if (key == 0) return kNegInfBits;
    if (key == kZeroKey) return zero_bits;
    return key > kZeroKey ? (key ^ kZeroKey) : ~key;
}

// Key matches the already-fixed high bits for the radix pass at `shift`.
inline bool matches(uint32_t key, uint32_t prefix, unsigned shift) {
    return key && (key & (0xffffff00u << shift)) == prefix;
}

struct Cutoff {
    uint32_t key, rank;
};

inline Cutoff select_bin(uint32_t low, uint32_t need, uint32_t count) {
    if (need == count) return {low ? low - 1u : 0u, 0u};
    return {low, need};
}

struct Hit {
    uint32_t key, id, bits;
};
static_assert(sizeof(Hit) == 12, "Hit layout");

inline bool better(const Hit &a, const Hit &b) {
    return a.key != b.key ? a.key > b.key : a.id < b.id;
}

inline bool better_pair(uint32_t ka, uint32_t ia, uint32_t kb, uint32_t ib) {
    return ka != kb ? ka > kb : ia < ib;
}

struct RowResult {
    // Raw IEEE-754 score bits in rank order (descending key, ascending id).
    // Padding slots use kNegInfBits and index kPad.
    std::vector<uint32_t> scores_bits;
    std::vector<uint32_t> indices;
    uint32_t error = kOk;
    size_t score_reads = 0;
    size_t selected_blocks = 0;
    bool used_full_scan = false;
};

constexpr unsigned block_count(unsigned n) {
    return (n + kBlockSize - 1) / kBlockSize;
}

constexpr unsigned baseline_tile_count(unsigned n) {
    return (n + kBaselineTile - 1) / kBaselineTile;
}

constexpr size_t baseline_scratch_words(unsigned n) {
    return 2 + size_t(baseline_tile_count(n)) * 256;
}

constexpr size_t baseline_scratch_bytes(unsigned m, unsigned n) {
    return size_t(m) * baseline_scratch_words(n) * sizeof(uint32_t);
}

// Conservative host scratch for one reference row (including a fallback full
// scan while the shortlist buffers are still live).
constexpr size_t reference_scratch_bytes(unsigned n) {
    const size_t nb = block_count(n);
    return size_t(n) * sizeof(Hit) * 2
         + nb * (sizeof(Hit) + sizeof(uint32_t))
         + size_t(kShortlistKeys) * sizeof(Hit)
         + size_t(kTopK) * (2 * sizeof(uint32_t) + sizeof(float));
}

constexpr size_t kMemoryCapBytes = size_t(240) * 1024 * 1024;
constexpr unsigned kBudgetRows = 9;
constexpr unsigned kBudgetContext = kContextMax;
constexpr unsigned kBudgetFlushMiB = 64;
constexpr size_t kBudgetFlushBytes = size_t(kBudgetFlushMiB) * 1024 * 1024;

constexpr size_t kBudgetPayloadBytes =
    size_t(kBudgetRows) * kBudgetContext * sizeof(float)
    + size_t(kBudgetRows) * block_count(kBudgetContext) * sizeof(uint32_t)
    + size_t(kBudgetRows) * kTopK * sizeof(float)
    + size_t(kBudgetRows) * kTopK * sizeof(uint32_t)
    + size_t(kBudgetRows) * sizeof(uint32_t) + sizeof(uint32_t);

constexpr size_t kBudgetGpuBytes =
    kBudgetPayloadBytes + baseline_scratch_bytes(kBudgetRows, kBudgetContext) + sizeof(uint32_t);
// Parity keeps full, shortlist-precomputed, and end-to-end host outputs live.
constexpr size_t kBudgetHostBytes =
    kBudgetPayloadBytes +
    2u * size_t(kBudgetRows) * kTopK * (sizeof(float) + sizeof(uint32_t));
constexpr size_t kBudgetReferenceBytes = reference_scratch_bytes(kBudgetContext);
constexpr size_t kBudgetTotalBytes =
    kBudgetGpuBytes + kBudgetHostBytes + kBudgetFlushBytes + kBudgetReferenceBytes;

static_assert(kMemoryCapBytes == size_t(240) * 1024 * 1024, "memory cap must be 240 MiB");
static_assert(kBudgetTotalBytes < kMemoryCapBytes,
              "M=9, L=524288, flush=64 MiB budget must stay below 240 MiB");
static_assert(kShortlistBlocks * kBlockSize == kShortlistKeys, "shortlist key capacity");

inline void validate_context(unsigned n) {
    if (!n || n > kContextMax) throw std::invalid_argument("context width");
}

inline RowResult padding_result(uint32_t error) {
    RowResult r;
    r.scores_bits.assign(kTopK, kNegInfBits);
    r.indices.assign(kTopK, kPad);
    r.error = error;
    return r;
}

// Emitted block maxima contract: every block is max(score_key) over reachable
// positions, except the pinned newest reachable block, which is forced to
// kPad so shortlist selection always includes it. Nonfinite values therefore
// leave kPad in their non-pinned block and signal a full-scan fallback.
inline std::vector<uint32_t> emitted_block_max(const float *scores, unsigned n, unsigned len) {
    validate_context(n);
    if (!scores) throw std::invalid_argument("scores");
    const unsigned eff = len < n ? len : n;
    const unsigned blocks = block_count(n);
    const unsigned pin = eff ? (eff - 1) / kBlockSize : kPad;
    std::vector<uint32_t> out(blocks, 0u);
    for (unsigned b = 0; b < blocks; ++b) {
        if (eff && b == pin) {
            out[b] = kPad;
            continue;
        }
        uint32_t high = 0;
        const unsigned first = b * kBlockSize;
        const unsigned stop = std::min(first + kBlockSize, eff);
        for (unsigned j = first; j < stop; ++j) {
            const uint32_t key = score_key(scores[j]);
            if (key > high) high = key;
        }
        out[b] = high;
    }
    return out;
}

// Exact production-order dense reference. Eligible scores are ordered by
// descending score_key then ascending token index. -inf is masked; NaN/+inf
// set kNonfinite and are excluded; len > n sets kInvalidArgument using n.
inline RowResult select_2048_full(const float *scores, unsigned n, unsigned len) {
    validate_context(n);
    if (!scores) throw std::invalid_argument("scores");
    const unsigned eff = len < n ? len : n;
    std::vector<Hit> hits;
    hits.reserve(eff);
    bool nonfinite = false;
    for (unsigned i = 0; i < eff; ++i) {
        const uint32_t key = score_key(scores[i]);
        if (key == kPad) {
            nonfinite = true;
            continue;
        }
        if (!key) continue;
        hits.push_back({key, i, bits(scores[i])});
    }
    const size_t keep = std::min<size_t>(hits.size(), kTopK);
    std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(keep), hits.end(),
                      better);
    RowResult r = padding_result(len > n ? kInvalidArgument : (nonfinite ? kNonfinite : kOk));
    for (size_t i = 0; i < keep; ++i) {
        r.scores_bits[i] = hits[i].bits;
        r.indices[i] = hits[i].id;
    }
    r.score_reads = eff;
    r.used_full_scan = true;
    return r;
}

// Exact A37 shortlist reference: select pin + top-2048 non-pinned blocks by
// emitted peak, rerank only their reachable tokens, and apply the exact tau
// lower bound when the shortlist is full (2049 selected blocks). Any nonfinite
// token or non-pinned kPad peak falls back to the full reference.
inline RowResult select_2048_shortlist(const float *scores, unsigned n, unsigned len,
                                       const uint32_t *block_max) {
    validate_context(n);
    if (!scores || !block_max) throw std::invalid_argument("scores/block_max");
    const unsigned eff = len < n ? len : n;
    if (!eff) return padding_result(len > n ? kInvalidArgument : kOk);
    const unsigned blocks_total = block_count(n);
    const unsigned pin = (eff - 1) / kBlockSize;

    bool bad_peak = false;
    for (unsigned b = 0; b < blocks_total; ++b) {
        if (b != pin && block_max[b] == kPad) {
            bad_peak = true;
            break;
        }
    }
    if (bad_peak) {
        RowResult r = select_2048_full(scores, n, len);
        r.used_full_scan = true;
        return r;
    }

    std::vector<Hit> blocks;
    blocks.reserve(blocks_total);
    for (unsigned b = 0; b < blocks_total; ++b) {
        const uint32_t key = (b == pin) ? kPad : block_max[b];
        if (!key) continue;
        blocks.push_back({key, b, 0u});
    }
    const size_t bkeep = std::min<size_t>(blocks.size(), kShortlistBlocks);
    std::partial_sort(blocks.begin(), blocks.begin() + static_cast<std::ptrdiff_t>(bkeep),
                      blocks.end(), better);
    blocks.resize(bkeep);
    std::sort(blocks.begin(), blocks.end(),
              [](const Hit &a, const Hit &b) { return a.id < b.id; });
    if (blocks.empty() || blocks.back().id != pin) {
        RowResult r = select_2048_full(scores, n, len);
        r.used_full_scan = true;
        return r;
    }

    const unsigned full_blocks = static_cast<unsigned>(blocks.size() - 1);
    const unsigned tail_span = eff - pin * kBlockSize;
    const unsigned cand_count = full_blocks * kBlockSize + tail_span;
    uint32_t tau = 0;
    if (blocks.size() == kShortlistBlocks) {
        tau = kPad;
        for (size_t s = 0; s < blocks.size(); ++s) {
            const unsigned b = blocks[s].id;
            if (b == pin) continue;
            const uint32_t peak = block_max[b];
            if (peak < tau) tau = peak;
        }
        if (tau == kPad) tau = 0;
    }

    std::vector<Hit> hits;
    hits.reserve(cand_count);
    bool nonfinite = false;
    for (size_t s = 0; s < blocks.size() && !nonfinite; ++s) {
        const unsigned b = blocks[s].id;
        const unsigned count = (b == pin) ? tail_span : kBlockSize;
        for (unsigned j = 0; j < count; ++j) {
            const unsigned tok = b * kBlockSize + j;
            const uint32_t key = score_key(scores[tok]);
            if (key == kPad) {
                nonfinite = true;
                break;
            }
            if (!key) continue;
            // Safe: 2048 distinct non-pinned block peaks are >= tau.
            if (tau && key < tau) continue;
            hits.push_back({key, tok, bits(scores[tok])});
        }
    }
    if (nonfinite) {
        RowResult r = select_2048_full(scores, n, len);
        r.used_full_scan = true;
        return r;
    }

    const size_t keep = std::min<size_t>(hits.size(), kTopK);
    std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(keep), hits.end(),
                      better);
    RowResult r = padding_result(len > n ? kInvalidArgument : kOk);
    for (size_t i = 0; i < keep; ++i) {
        r.scores_bits[i] = hits[i].bits;
        r.indices[i] = hits[i].id;
    }
    r.score_reads = cand_count;
    r.selected_blocks = blocks.size();
    r.used_full_scan = false;
    return r;
}

inline bool exact_equal(const RowResult &a, const RowResult &b, std::string *why = nullptr) {
    auto fail = [&](const std::string &msg) {
        if (why) *why = msg;
        return false;
    };
    if (a.error != b.error) return fail("error mismatch");
    if (a.scores_bits.size() != b.scores_bits.size()) return fail("score count mismatch");
    if (a.indices.size() != b.indices.size()) return fail("index count mismatch");
    for (size_t i = 0; i < a.indices.size(); ++i) {
        if (a.indices[i] != b.indices[i])
            return fail("index differs at " + std::to_string(i));
        if (a.scores_bits[i] != b.scores_bits[i])
            return fail("score bits differ at " + std::to_string(i));
    }
    return true;
}

inline bool verify_format(const RowResult &r, const float *scores, unsigned n, unsigned len,
                          std::string *why = nullptr) {
    auto fail = [&](const std::string &msg) {
        if (why) *why = msg;
        return false;
    };
    if (!scores) return fail("null scores");
    if (r.scores_bits.size() != kTopK || r.indices.size() != kTopK) return fail("output size");
    const unsigned eff = len < n ? len : n;
    bool have_prev = false, padding_seen = false;
    uint32_t prev_key = 0, prev_id = 0;
    for (unsigned i = 0; i < kTopK; ++i) {
        const uint32_t id = r.indices[i];
        if (id == kPad) {
            padding_seen = true;
            if (r.scores_bits[i] != kNegInfBits) return fail("bad padding score bits");
            continue;
        }
        if (padding_seen) return fail("valid token after padding");
        if (id >= eff) return fail("index out of reachable range");
        if (bits(scores[id]) != r.scores_bits[i]) return fail("score bits do not match source");
        const uint32_t key = score_key(scores[id]);
        if (!key || key == kPad) return fail("ineligible or nonfinite token selected");
        if (have_prev) {
            if (key > prev_key) return fail("score order not descending");
            if (key == prev_key && id <= prev_id) return fail("tie index order not ascending");
        }
        have_prev = true;
        prev_key = key;
        prev_id = id;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Deterministic adversarial fixture generators.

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

inline void fill_mixed_finite_row(float *x, unsigned n, uint64_t seed) {
    for (unsigned i = 0; i < n; ++i) {
        const uint64_t h = splitmix64(static_cast<uint64_t>(i) ^ seed);
        const uint32_t sel = static_cast<uint32_t>(h >> 56);
        const uint32_t low = static_cast<uint32_t>(h);
        if (sel < 8) x[i] = (low & 1u) ? -0.0f : 0.0f;
        else if (sel < 16) x[i] = -INFINITY;
        else if (sel < 96) x[i] = static_cast<float>(static_cast<int>((low >> 8) % 33) - 16);
        else x[i] = finite_float_from_bits(low);
    }
}

inline void fill_mixed_finite(std::vector<float> &x, uint64_t seed) {
    fill_mixed_finite_row(x.data(), static_cast<unsigned>(x.size()), seed);
}

inline void fill_zero_signs(std::vector<float> &x) {
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i & 1u) ? -0.0f : 0.0f;
}

inline void fill_neg_inf(std::vector<float> &x) {
    for (auto &v : x) v = -INFINITY;
}

inline void fill_all_equal(std::vector<float> &x, float value = 1.25f) {
    for (auto &v : x) v = value;
}

inline void fill_ties(std::vector<float> &x, uint64_t seed) {
    for (size_t i = 0; i < x.size(); ++i) {
        const uint64_t h = splitmix64(static_cast<uint64_t>(i) ^ seed);
        x[i] = static_cast<float>(static_cast<int>(h % 17) - 8);
    }
}

inline void fill_high_distinct_blocks(std::vector<float> &x) {
    // Exactly 2048 winners in 2048 distinct blocks, one spike per block.
    fill_neg_inf(x);
    for (unsigned b = 0; b < kTopK; ++b) {
        const size_t pos = size_t(b) * kBlockSize;
        if (pos < x.size()) x[pos] = 1.0f;
    }
}

inline void fill_block_peak_ties(std::vector<float> &x) {
    // Every block has the same peak at its last token; stresses block ties and
    // the pinned tail block.
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (i % kBlockSize == kBlockSize - 1) ? 2.0f : -INFINITY;
}

inline void fill_threshold_tie(std::vector<float> &x) {
    // First token of every block is 1.0; top-2048 block ties select blocks
    // 0..2047, giving exactly 2048 token ties at threshold plus one excess
    // pinned-block tie and thousands of later block ties.
    fill_neg_inf(x);
    for (size_t i = 0; i < x.size(); i += kBlockSize) x[i] = 1.0f;
}

inline void fill_threshold_tie_partial(std::vector<float> &x) {
    // 100 blocks peak at 2.0 and all other blocks peak at 1.0, so the final
    // token cutoff splits the 1.0 tie class with rank < count.
    fill_neg_inf(x);
    for (size_t b = 0; b < x.size() / kBlockSize; ++b) x[b * kBlockSize] = 1.0f;
    for (size_t b = 0; b < 100 && b * kBlockSize < x.size(); ++b) x[b * kBlockSize] = 2.0f;
}

inline void fill_single_spike_per_block(std::vector<float> &x) {
    // Distinct-per-block peak values with a long tie pattern.
    fill_neg_inf(x);
    const size_t blocks = x.size() / kBlockSize;
    for (size_t b = 0; b < blocks; ++b) {
        const float v = static_cast<float>(1 + static_cast<int>(b % 257)) / 300.0f;
        x[b * kBlockSize + (kBlockSize - 1)] = v;
    }
}

inline void fill_reverse_sorted(std::vector<float> &x) {
    const unsigned n = static_cast<unsigned>(x.size());
    for (unsigned i = 0; i < n; ++i) x[i] = static_cast<float>(n - i);
}

inline void fill_random_finite(std::vector<float> &x, uint64_t seed) {
    for (size_t i = 0; i < x.size(); ++i) {
        const uint64_t h = splitmix64(static_cast<uint64_t>(i) ^ seed);
        x[i] = finite_float_from_bits(static_cast<uint32_t>(h));
    }
}

inline void fill_skewed(std::vector<float> &x) {
    // First 100 blocks have all 8 tokens at 2.0; every block has one 1.0 spike
    // and one 0.5 token below tau. Tests multi-winner blocks and tau filtering.
    fill_neg_inf(x);
    for (size_t b = 0; b < x.size() / kBlockSize; ++b) {
        x[b * kBlockSize] = 1.0f;
        if (b * kBlockSize + 1 < x.size()) x[b * kBlockSize + 1] = 0.5f;
    }
    for (size_t b = 0; b < 100; ++b) {
        for (unsigned j = 0; j < kBlockSize; ++j) {
            const size_t pos = b * kBlockSize + j;
            if (pos < x.size()) x[pos] = 2.0f;
        }
    }
}

inline void set_special(std::vector<float> &x, size_t index, uint32_t raw_bits) {
    x[index] = real(raw_bits);
}

} // namespace idx2049
