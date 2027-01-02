#include "../hip/selection.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using std::vector;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr unsigned kModes = 3;
struct OutputMode {
    const char *name;
    bool block_ids;
    bool mask;
};
constexpr OutputMode kModesTable[kModes] = {
    {"both", true, true},
    {"block_ids", true, false},
    {"blocks", false, true},
};

[[noreturn]] void fail(const std::string &why) {
    std::fprintf(stderr, "test_index_513: %s\n", why.c_str());
    std::exit(1);
}

u32 splitmix32(u64 seed) {
    seed += 0x9e3779b97f4a7c15ull;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
    return static_cast<u32>((seed ^ (seed >> 31)) >> 32);
}

float finite_from_bits(u32 u) {
    if ((u & 0x7f800000u) == 0x7f800000u) u ^= 0x00800000u;
    return __builtin_bit_cast(float, u);
}

vector<u32> select_ids(const vector<u32> &keys, unsigned limit) {
    u32 prefix = 0, rank = keys.size() > limit ? limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        u32 bins[256] = {};
        for (u32 key : keys)
            if (hm::matches(key, prefix, static_cast<unsigned>(shift)))
                ++bins[(key >> shift) & 255u];
        u32 above = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
            if (above + bins[b] >= rank) {
                auto next = hm::select_bin(prefix | (static_cast<u32>(b) << shift),
                                           rank - above, bins[b]);
                prefix = next.key;
                rank = next.rank;
                found = true;
                break;
            }
            above += bins[b];
        }
        if (!found) prefix = rank = 0;
    }
    vector<u32> ids;
    ids.reserve(limit);
    u32 ties = 0;
    for (u32 i = 0; i < keys.size(); ++i) {
        const u32 key = keys[i];
        if (key > prefix || (key && key == prefix && ties++ < rank)) ids.push_back(i);
    }
    if (ids.size() > limit) fail("radix selection exceeded limit");
    ids.resize(limit, UINT32_MAX);
    return ids;
}

struct Result {
    vector<int32_t> positions;
    vector<u32> block_ids;
    vector<uint8_t> mask;
    u32 error = HM_OK;
};

Result reference_dense(const float *scores, u32 n, u32 len) {
    const u32 width = (n + 7) / 8;
    const u32 eff = len < n ? len : n;
    vector<u32> peaks(width);
    for (u32 b = 0; b < width; ++b) peaks[b] = hm::block_key(scores, b, eff);
    vector<u32> token_keys(n, 0);
    bool nonfinite = false;
    for (u32 i = 0; i < eff; ++i) {
        const u32 key = hm::score_key(scores[i]);
        if (key == UINT32_MAX) nonfinite = true;
        else token_keys[i] = key;
    }
    Result result;
    auto token_ids = select_ids(token_keys, HM_TOP_TOKENS);
    result.positions.resize(HM_TOP_TOKENS);
    for (unsigned i = 0; i < HM_TOP_TOKENS; ++i)
        result.positions[i] =
            token_ids[i] == UINT32_MAX ? -1 : static_cast<int32_t>(token_ids[i]);
    auto block_ids = select_ids(peaks, HM_TOP_BLOCKS);
    result.block_ids = block_ids;
    result.mask.assign(width, 0);
    for (u32 id : block_ids) {
        if (id == UINT32_MAX) continue;
        if (id >= width) fail("reference block id out of range");
        result.mask[id] = 1;
    }
    result.error = len > n ? HM_INVALID_ARGUMENT : (nonfinite ? HM_NONFINITE : HM_OK);
    return result;
}

struct OutputView {
    int32_t *positions = nullptr;
    u32 *block_ids = nullptr;
    uint8_t *mask = nullptr;
};

// Host mirror of index_513_shortlist_kernel, including optional outputs and
// the invalid-peak/nonfinite full-scan fallback.
u32 shortlist_model(const float *scores, u32 n, u32 len, const u32 *peaks_in, OutputView out) {
    const u32 width = (n + 7) / 8;
    const u32 eff = len < n ? len : n;
    const u32 pin = eff ? (eff - 1) / 8 : UINT32_MAX;
    u32 error = len > n ? HM_INVALID_ARGUMENT : HM_OK;
    vector<u32> peaks(peaks_in, peaks_in + width);
    auto block_ids = select_ids(peaks, HM_TOP_BLOCKS);

    vector<u32> sel_ids;
    bool bad = false;
    for (u32 id : block_ids) {
        if (id == UINT32_MAX) continue;
        sel_ids.push_back(id);
        if (peaks[id] == UINT32_MAX && id != pin) bad = true;
    }
    if (out.block_ids) {
        for (size_t i = 0; i < sel_ids.size(); ++i) out.block_ids[i] = sel_ids[i];
        for (unsigned i = static_cast<unsigned>(sel_ids.size()); i < HM_TOP_BLOCKS; ++i)
            out.block_ids[i] = UINT32_MAX;
    }
    if (out.mask) {
        std::memset(out.mask, 0, width);
        for (u32 id : sel_ids) out.mask[id] = 1;
    }

    bool done = false;
    if (!bad) {
        vector<u32> sel_keys;
        sel_keys.reserve(sel_ids.size());
        for (u32 id : sel_ids) sel_keys.push_back(peaks[id]);
        auto short_idx = select_ids(sel_keys, HM_TOP_TOKENS + 1);
        vector<u32> short_blocks;
        for (u32 idx : short_idx)
            if (idx != UINT32_MAX) short_blocks.push_back(sel_ids[idx]);
        if (eff > 0 && !short_blocks.empty()) {
            if (short_blocks.back() == pin) {
                const unsigned full_blocks = static_cast<unsigned>(short_blocks.size() - 1);
                const unsigned last_span = eff - pin * 8;
                const unsigned cand_count = full_blocks * 8 + last_span;
                vector<u32> cand(cand_count);
                for (unsigned idx = 0; idx < cand_count; ++idx) {
                    const unsigned slot = idx < full_blocks * 8 ? idx >> 3 : full_blocks;
                    const unsigned j = idx - slot * 8;
                    const unsigned token = short_blocks[slot] * 8 + j;
                    u32 key = hm::score_key(scores[token]);
                    if (key == UINT32_MAX) {
                        bad = true;
                        key = 0;
                    }
                    cand[idx] = key;
                }
                if (!bad) {
                    auto picked = select_ids(cand, HM_TOP_TOKENS);
                    for (unsigned i = 0; i < HM_TOP_TOKENS; ++i) {
                        const u32 ci = picked[i];
                        if (ci == UINT32_MAX) {
                            out.positions[i] = -1;
                        } else {
                            const unsigned bslot = ci < full_blocks * 8 ? ci >> 3 : full_blocks;
                            const unsigned j = ci - bslot * 8;
                            out.positions[i] =
                                static_cast<int32_t>(short_blocks[bslot] * 8 + j);
                        }
                    }
                    done = true;
                }
            }
        } else {
            for (unsigned i = 0; i < HM_TOP_TOKENS; ++i) out.positions[i] = -1;
            done = true;
        }
    }
    if (done) return error;

    if (error == HM_OK) error = HM_NONFINITE;
    vector<u32> keys(n, 0);
    for (u32 i = 0; i < eff; ++i) {
        u32 key = hm::score_key(scores[i]);
        if (key == UINT32_MAX) {
            if (error == HM_OK) error = HM_NONFINITE;
            key = 0;
        }
        keys[i] = key;
    }
    auto ids = select_ids(keys, HM_TOP_TOKENS);
    for (unsigned i = 0; i < HM_TOP_TOKENS; ++i)
        out.positions[i] = ids[i] == UINT32_MAX ? -1 : static_cast<int32_t>(ids[i]);
    return error;
}

void fill_mixed(vector<float> &scores, u64 seed) {
    for (size_t i = 0; i < scores.size(); ++i) {
        const u32 h = splitmix32(seed ^ static_cast<u64>(i) * 0x9e3779b97f4a7c15ull);
        switch (h >> 28) {
        case 0: scores[i] = (h & 1) ? -0.f : 0.f; break;
        case 1: scores[i] = -INFINITY; break;
        case 2: scores[i] = static_cast<float>(int((h >> 8) % 33) - 16); break;
        default: scores[i] = finite_from_bits(h); break;
        }
    }
}

void fill_zero_signs(vector<float> &scores) {
    for (size_t i = 0; i < scores.size(); ++i) scores[i] = (i & 1) ? -0.f : 0.f;
}

void fill_ties(vector<float> &scores, u64 seed) {
    for (size_t i = 0; i < scores.size(); ++i)
        scores[i] = static_cast<float>(int(splitmix32(seed + i) % 17) - 8);
}

void fill_high_blocks(vector<float> &scores) {
    std::fill(scores.begin(), scores.end(), -INFINITY);
    for (unsigned b = 0; b < HM_TOP_TOKENS; ++b) {
        const size_t pos = size_t(b) * 8;
        if (pos < scores.size()) scores[pos] = 1.f;
    }
}

struct Stats {
    unsigned combos = 0;
    unsigned shortlist_combos = 0;
    unsigned baseline_combos = 0;
    size_t rows = 0;
    size_t mode_checks = 0;
    size_t nonfinite_cases = 0;
    size_t invalid_cases = 0;
};

bool expected_shortlist(u32 m, u32 n) {
    return n > 131072u || (n > 40960u && m >= 2u);
}

void check_row(const vector<float> &scores, u32 n, u32 len, bool shortlist, Stats &stats,
               const std::string &label) {
    const u32 width = (n + 7) / 8;
    vector<u32> peaks(width);
    const u32 eff = len < n ? len : n;
    for (u32 b = 0; b < width; ++b) peaks[b] = hm::block_key(scores.data(), b, eff);
    const Result ref = reference_dense(scores.data(), n, len);
    ++stats.rows;
    if (ref.error == HM_NONFINITE) ++stats.nonfinite_cases;
    if (ref.error == HM_INVALID_ARGUMENT) ++stats.invalid_cases;

    for (unsigned mode = 0; mode < kModes; ++mode) {
        const OutputMode &m = kModesTable[mode];
        vector<int32_t> positions(HM_TOP_TOKENS, INT32_MIN);
        vector<u32> block_ids(HM_TOP_BLOCKS, 0xdeadbeefu);
        vector<uint8_t> mask(width, 0xa5);
        u32 error = HM_OK;
        if (shortlist) {
            OutputView out{positions.data(), m.block_ids ? block_ids.data() : nullptr,
                           m.mask ? mask.data() : nullptr};
            error = shortlist_model(scores.data(), n, len, peaks.data(), out);
        } else {
            positions = ref.positions;
            if (m.block_ids) block_ids = ref.block_ids;
            if (m.mask) mask = ref.mask;
            error = ref.error;
        }
        if (positions != ref.positions) fail(label + " " + m.name + " token positions differ");
        if (m.block_ids) {
            if (block_ids != ref.block_ids) fail(label + " " + m.name + " block IDs differ");
        } else {
            for (u32 v : block_ids)
                if (v != 0xdeadbeefu) fail(label + " " + m.name + " wrote unrequested block IDs");
        }
        if (m.mask) {
            if (mask != ref.mask) fail(label + " " + m.name + " blocks mask differs");
            for (uint8_t v : mask)
                if (v > 1) fail(label + " " + m.name + " mask is not 0/1");
        } else {
            for (uint8_t v : mask)
                if (v != 0xa5) fail(label + " " + m.name + " wrote unrequested blocks mask");
        }
        if (error != ref.error) fail(label + " " + m.name + " error flag differs");
        ++stats.mode_checks;
    }
}

} // namespace

int main() {
    constexpr u32 ns[] = {40960, 131072, 409600, 409603, 524288};
    constexpr u32 ms[] = {1, 2, 8, 9, 16, 64};
    Stats stats;

    constexpr u32 boundary_n[] = {1, 40960, 40961, 131072, 131073, HM_CONTEXT_MAX};
    for (u32 n : boundary_n)
        for (u32 m : {1u, 2u, 10u, 64u})
            if (hm::shortlist_selection(m, n) != expected_shortlist(m, n))
                fail("dispatch boundary mismatch at N=" + std::to_string(n) +
                     " M=" + std::to_string(m));

    for (u32 n : ns) {
        vector<float> scores(n);
        for (u32 m : ms) {
            ++stats.combos;
            const bool shortlist = hm::shortlist_selection(m, n);
            if (shortlist != expected_shortlist(m, n))
                fail("dispatch table mismatch at N=" + std::to_string(n) + " M=" +
                     std::to_string(m));
            if (shortlist) ++stats.shortlist_combos;
            else ++stats.baseline_combos;

            for (u32 r = 0; r < m; ++r) {
                fill_mixed(scores, (u64(n) << 32) ^ (u64(m) << 16) ^ r ^ 0x513ull);
                check_row(scores, n, n, shortlist, stats,
                          "N" + std::to_string(n) + "_M" + std::to_string(m) + "_row" +
                              std::to_string(r));
            }

            const std::string tag = "N" + std::to_string(n) + "_M" + std::to_string(m);
            fill_zero_signs(scores);
            check_row(scores, n, n, shortlist, stats, tag + "_zero_signs");
            std::fill(scores.begin(), scores.end(), -INFINITY);
            check_row(scores, n, n, shortlist, stats, tag + "_neg_inf");
            fill_ties(scores, 0x1111ull + n + m);
            check_row(scores, n, n, shortlist, stats, tag + "_ties");
            fill_high_blocks(scores);
            check_row(scores, n, n, shortlist, stats, tag + "_high_blocks");

            fill_mixed(scores, 0x2222ull + n + m);
            scores[n / 3] = __builtin_bit_cast(float, 0x7fc00000u);
            check_row(scores, n, n, shortlist, stats, tag + "_quiet_nan");

            fill_mixed(scores, 0x3333ull + n + m);
            scores[n - 2] = __builtin_bit_cast(float, 0x7f800001u);
            check_row(scores, n, n, shortlist, stats, tag + "_pin_nan");

            fill_mixed(scores, 0x4444ull + n + m);
            check_row(scores, n, n + 5, shortlist, stats, tag + "_len_gt_n");

            fill_mixed(scores, 0x5555ull + n + m);
            const u32 partial = n / 2 + 3;
            scores[partial] = INFINITY;
            scores[n - 1] = __builtin_bit_cast(float, 0x7fc00000u);
            check_row(scores, n, partial, shortlist, stats, tag + "_partial");

            fill_mixed(scores, 0x6666ull + n + m);
            check_row(scores, n, 0, shortlist, stats, tag + "_len0");
        }
    }

    std::printf(
        "SUMMARY combos=%u shortlist_combos=%u baseline_combos=%u rows=%zu mode_checks=%zu "
        "nonfinite_cases=%zu invalid_cases=%zu\n",
        stats.combos, stats.shortlist_combos, stats.baseline_combos, stats.rows, stats.mode_checks,
        stats.nonfinite_cases, stats.invalid_cases);
    return 0;
}
