// Independent per-node placement and budget checks for flat HMF8-Engram.
// Uses the exact Engram column row counts exposed by kernels/transport/src/
// engram_io.cpp (kPrimes / kLayerRows) and the byte model from A5 sections
// 3.3-3.4. No weights, devices, locks, or production source edits.
//
// Standalone:
//   g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
//       -ffp-contract=off kernels/transport/tests/hmf8_placement_test.cpp
//       -o /tmp/hmf8_placement_test

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
bool require(bool cond, const std::string &what) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL: " << what << "\n";
        return false;
    }
    return true;
}

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMeanPayloadBytes = 216.565; // A5 sampled 2-gram mean
constexpr double kOffsetPer8Bytes = 0.5;      // 4 B per 8 rows
constexpr double kOffsetPerRowBytes = 4.0;
constexpr uint32_t kCols = 24;
constexpr uint32_t kHeads = 8;
constexpr uint32_t kWorld = 3;
constexpr uint32_t kRuntimeRotation = 2; // engram_io.cpp kEngramOwnerRotation

// Exact column row counts from engram_io.cpp kPrimes (layer 1 / layer 14).
constexpr uint64_t kPrimes[2][kCols] = {
    {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463},
    {16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889},
};
constexpr uint64_t kLayerRows[2] = {384006168ULL, 384016682ULL};

uint32_t owner(uint32_t col, uint32_t rotation) {
    uint32_t ngram = col / kHeads;
    uint32_t head = col % kHeads;
    return (head + ngram + rotation) % kWorld;
}

std::array<uint64_t, 3> family_rows(uint32_t layer, uint32_t ngram,
                                    uint32_t rotation) {
    std::array<uint64_t, 3> rows{};
    for (uint32_t col = 0; col < kCols; ++col) {
        if (col / kHeads != ngram) continue;
        rows[owner(col, rotation)] += kPrimes[layer][col];
    }
    return rows;
}

std::array<double, 3> gib(const std::array<uint64_t, 3> &rows, double bpr) {
    return {double(rows[0]) * bpr / kGiB, double(rows[1]) * bpr / kGiB,
            double(rows[2]) * bpr / kGiB};
}

bool close(double a, double b, double tol = 1e-6) {
    return (a > b ? a - b : b - a) <= tol;
}

} // namespace

int main() {
    bool ok = true;

    // Exact column sums must equal the runtime layer row counts.
    for (uint32_t layer = 0; layer < 2; ++layer) {
        uint64_t total = 0;
        for (uint32_t col = 0; col < kCols; ++col) total += kPrimes[layer][col];
        ok &= require(total == kLayerRows[layer],
                      "layer " + std::to_string(layer) +
                          " column sums match kLayerRows");
    }

    // A5 table exact L1 2-gram per-rank rows under live-manifest rotation 0.
    const auto l1_2g_rot0 = family_rows(0, 0, 0);
    ok &= require(l1_2g_rot0[0] == 48000287ULL && l1_2g_rot0[1] == 48000383ULL &&
                      l1_2g_rot0[2] == 32000210ULL,
                  "A5 L1 2g rot0 counts 48,000,287 / 48,000,383 / 32,000,210");
    ok &= require(l1_2g_rot0[0] + l1_2g_rot0[1] + l1_2g_rot0[2] == 128000880ULL,
                  "A5 L1 2g total 128,000,880 rows");

    // Runtime rotation 2 swaps which worker rank carries 2 vs 3 columns.
    const auto l1_2g_rot2 = family_rows(0, 0, kRuntimeRotation);
    ok &= require(l1_2g_rot2[0] == l1_2g_rot0[1] && l1_2g_rot2[1] == l1_2g_rot0[2] &&
                      l1_2g_rot2[2] == l1_2g_rot0[0],
                  "runtime rotation 2 cyclically rotates ownership [rank1,rank2,rank0] for L1 2g");

    // Layer 1 2-gram footprint: 25.88 GiB total, fits every node's 13-16/16-19 GiB.
    const auto l1_bytes_per8 = gib(l1_2g_rot0, kMeanPayloadBytes + kOffsetPer8Bytes);
    const double l1_total_gib = double(128000880ULL) * (kMeanPayloadBytes + 0.5) / kGiB;
    std::printf("L1 2g total %.3f GiB; rank0/1/2 %.3f / %.3f / %.3f GiB (rot0)\n",
                l1_total_gib, l1_bytes_per8[0], l1_bytes_per8[1], l1_bytes_per8[2]);
    ok &= require(close(l1_total_gib, 25.88, 0.01), "L1 2g total ~25.88 GiB");
    ok &= require(close(l1_bytes_per8[0], 9.70, 0.01) &&
                      close(l1_bytes_per8[1], 9.70, 0.01) &&
                      close(l1_bytes_per8[2], 6.47, 0.01),
                  "L1 2g per-rank ~9.70/9.70/6.47 GiB");
    for (uint32_t r = 0; r < 3; ++r) {
        ok &= require(l1_bytes_per8[r] <= 13.0, "L1 2g fits node-0 minimum 13 GiB");
        ok &= require(l1_bytes_per8[r] <= 16.0, "L1 2g fits node-1/2 minimum 16 GiB");
    }

    // Both layers 2-gram = 51.75 GiB and fails current node-0 budget 13-16 GiB.
    std::array<uint64_t, 3> both2g_rot0{};
    for (uint32_t layer = 0; layer < 2; ++layer) {
        auto r = family_rows(layer, 0, 0);
        for (uint32_t i = 0; i < 3; ++i) both2g_rot0[i] += r[i];
    }
    ok &= require(both2g_rot0[0] == 96001880ULL && both2g_rot0[1] == 96002008ULL &&
                      both2g_rot0[2] == 64001282ULL,
                  "A5 both-layer 2g rot0 counts 96,001,880 / 96,002,008 / 64,001,282");
    const auto both_per8 = gib(both2g_rot0, kMeanPayloadBytes + kOffsetPer8Bytes);
    const double both_total_gib =
        double(256005170ULL) * (kMeanPayloadBytes + 0.5) / kGiB;
    std::printf("Both-layer 2g total %.3f GiB; rank0/1/2 %.3f / %.3f / %.3f GiB (rot0)\n",
                both_total_gib, both_per8[0], both_per8[1], both_per8[2]);
    ok &= require(close(both_total_gib, 51.75, 0.01), "both-layer 2g total ~51.75 GiB");
    ok &= require(close(both_per8[0], 19.41, 0.01) &&
                      close(both_per8[1], 19.41, 0.01) &&
                      close(both_per8[2], 12.94, 0.01),
                  "both-layer 2g per-rank ~19.41/19.41/12.94 GiB");
    ok &= require(both_per8[0] > 16.0,
                  "both-layer 2g FAILS node-0 API budget 13-16 GiB as-is");
    ok &= require(both_per8[1] > 19.0,
                  "both-layer 2g exceeds node-1 budget top 19 GiB as-is");
    // Per-row offsets are worse.
    const auto both_per_row = gib(both2g_rot0, kMeanPayloadBytes + kOffsetPerRowBytes);
    ok &= require(both_per_row[0] > both_per8[0] + 0.3,
                  "per-row offset directory adds >0.3 GiB on rank0");

    // Runtime rotation 2 swaps rank1/rank2 ownership; node-1 becomes 12.94 and
    // node-2 becomes 19.41, so rank2 now exceeds its 16-19 GiB base budget too.
    std::array<uint64_t, 3> both2g_rot2{};
    for (uint32_t layer = 0; layer < 2; ++layer) {
        auto r = family_rows(layer, 0, kRuntimeRotation);
        for (uint32_t i = 0; i < 3; ++i) both2g_rot2[i] += r[i];
    }
    const auto both_rot2 = gib(both2g_rot2, kMeanPayloadBytes + kOffsetPer8Bytes);
    ok &= require(close(both_rot2[1], 12.94, 0.01) && close(both_rot2[2], 19.41, 0.01),
                  "runtime rotation 2 moves 19.41 GiB footprint to rank2");

    // Balanced 5/5/6 column rebalance over the 16 2-gram columns.
    std::vector<uint64_t> cols16;
    for (uint32_t layer = 0; layer < 2; ++layer)
        for (uint32_t col = 0; col < 8; ++col) cols16.push_back(kPrimes[layer][col]);
    std::vector<uint64_t> mask_sum(size_t(1) << 16, 0);
    for (size_t mask = 1; mask < mask_sum.size(); ++mask) {
        size_t bit = size_t(__builtin_ctzll(mask));
        mask_sum[mask] = mask_sum[mask & (mask - 1)] + cols16[bit];
    }
    const size_t full = (size_t(1) << 16) - 1;
    uint64_t best_max = UINT64_MAX;
    uint64_t best_min = 0;
    uint32_t best_a = 0, best_b = 0;
    for (size_t a = 0; a < mask_sum.size(); ++a) {
        if (__builtin_popcountll(a) != 5) continue;
        size_t rem = full ^ a;
        for (size_t b = rem; b; b = (b - 1) & rem) {
            if (__builtin_popcountll(b) != 5) continue;
            size_t c = rem ^ b;
            if (__builtin_popcountll(c) != 6) continue;
            uint64_t ra = mask_sum[a], rb = mask_sum[b], rc = mask_sum[c];
            uint64_t mx = std::max(ra, std::max(rb, rc));
            uint64_t mn = std::min(ra, std::min(rb, rc));
            if (mx < best_max) {
                best_max = mx;
                best_min = mn;
                best_a = uint32_t(ra);
                best_b = uint32_t(rb);
            }
        }
    }
    const double rebal_bpr = kMeanPayloadBytes + kOffsetPer8Bytes;
    const double rebal_max_gib = double(best_max) * rebal_bpr / kGiB;
    const double rebal_min_gib = double(best_min) * rebal_bpr / kGiB;
    std::printf("Best 5/5/6 rebalance rows %u / %u / %u -> max %.3f GiB, min %.3f GiB\n",
                best_a, best_b,
                uint32_t(256005170ULL - best_a - best_b), rebal_max_gib, rebal_min_gib);
    ok &= require(close(rebal_max_gib, 19.41, 0.02),
                  "5/5/6 leaves a 6-column rank at ~19.41 GiB (not 17.25 GiB/rank)");
    ok &= require(close(rebal_min_gib, 16.17, 0.02),
                  "5/5/6 5-column ranks are ~16.17 GiB");

    // The 19.41 GiB 6-column rank only fits node-1/2 post-compression ceiling
    // (16.75-16.9 node-0 / 19.75-19.9 nodes 1-2) if the 6 columns are placed on
    // a worker node; it cannot fit node-0, and 5-column rank0 16.17 GiB has
    // under 0.75 GiB margin against the post-compression top of 16.9 GiB.
    ok &= require(rebal_max_gib > 19.0,
                  "6-column rank cannot fit node-0 even post-compression");
    ok &= require(16.9 - rebal_min_gib < 0.8,
                  "5-column rank0 margin <0.8 GiB post-compression");

    // Current runtime policy pinning claim: engine.cpp still prefers {1,2,0}
    // and accounts 384 B/row with budget/2, so A5 {0,1,2} full-budget policy is
    // not implemented in the read-only overlay. State this as an explicit check
    // of the claimed budget arithmetic rather than source modification.
    const double tier1_384 = 384.0;
    ok &= require(tier1_384 > 217.065 * 1.7,
                  "current 384 B/row accounting overstates flat HME8 ~217 B/row");

    if (!ok) {
        std::cerr << "HMF8 placement tests FAILED\n";
        return 1;
    }
    std::cout << "HMF8 placement tests PASS (" << g_checks << " checks)\n";
    return 0;
}
