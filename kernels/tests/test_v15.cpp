#include "bench_check.hpp"
#include "oracle.hpp"
#include "../hip/grouped.hpp"
#include <random>

// Replay the per-wave counts and scatter on the host. The independent
// oracle sorts scores stably, including ties that straddle wave boundaries.
static vector<int> local(const vector<unsigned> &keys, unsigned limit) {
    unsigned prefix = 0, rank = limit;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        unsigned bins[256]{};
        for (auto key : keys)
            if (hm::matches(key, prefix, shift)) ++bins[(key >> shift) & 255];
        unsigned above = 0;
        for (int b = 255; b >= 0; --b) {
            if (above + bins[b] >= rank) {
                prefix |= unsigned(b) << shift;
                rank -= above;
                break;
            }
            above += bins[b];
            if (!b) rank = prefix = 0;
        }
    }
    vector<int> out(limit, -1);
    unsigned prior = 0, span = keys.size() <= 4096 ? 512 : 1024;
    for (unsigned start = 0; start < keys.size(); start += span) {
        unsigned dst = hm::kept_before(prior, rank);
        for (unsigned i = start; i < std::min<unsigned>(keys.size(), start + span); ++i) {
            unsigned count = hm::winner_count(keys[i], prefix);
            if (count == 1 || (count && (prior >> 16) < rank)) out.at(dst++) = i;
            prior += count;
        }
    }
    return out;
}

template <unsigned Rows>
static void partition() {
    static_assert(sizeof(hm::DecodeSchedule<Rows>) ==
                  ((1 + Rows) * 4 + 8 * Rows * sizeof(hm::ExpertJobs<Rows>) + 15) / 16 * 16);
    std::mt19937 rng(1151);
    for (unsigned m = 2; m <= std::min(32u, Rows); ++m)
        for (unsigned k = 1; k <= 8; ++k)
            for (unsigned experts : {k, k + 1, 32u, 384u}) {
                vector<unsigned> ids(m * k), pool(experts);
                std::iota(pool.begin(), pool.end(), 0);
                for (unsigned r = 0; r < m; ++r) {
                    std::shuffle(pool.begin(), pool.end(), rng);
                    std::copy_n(pool.begin(), k, &ids[r * k]);
                }
                unsigned small = 0, large = 0;
                vector<bool> occupied(8 * Rows);
                for (unsigned t = 0; t < ids.size(); ++t) {
                    if (!hm::first_job(ids.data(), t)) continue;
                    bool heavy = hm::long_list(ids.data(), ids.size(), t);
                    unsigned slot = heavy ? 8 * Rows - 1 - large++ : small++;
                    if (occupied.at(slot)) fail("overlapping expert queues");
                    occupied[slot] = true;
                    hm::ExpertJobs<Rows> list;
                    hm::collect_jobs(list, ids.data(), ids.size(), t);
                    if (heavy != (list.count > 3)) fail("wrong expert queue");
                }
                if (large > ids.size() / 4 || large + small > experts) fail("expert grid bound");
            }
}

int main() {
    partition<16>();
    partition<64>();
    std::mt19937 rng(1151);
    for (unsigned n : {1, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 16383, 16384, 65539, 131072}) {
        for (unsigned len : {0u, n / 3, n}) {
            for (unsigned mode = 0; mode < 3; ++mode) {
                vector<float> x(n, -INFINITY);
                for (unsigned i = 0; i < len; ++i)
                    if (!mode || rng() % 5)
                        x[i] = mode ? float(int(rng() % (mode == 1 ? 5 : 65536)) - 2)
                                    : (i % 2 ? -0.f : 0.f);
                if (len) x[len - 1] = -INFINITY;
                if (n <= HM_CANDIDATE_KEYS) {
                    vector<unsigned> keys(n);
                    std::transform(x.begin(), x.end(), keys.begin(), hm::score_key);
                    auto want = ref::best(x, HM_TOP_TOKENS);
                    want.resize(HM_TOP_TOKENS, -1);
                    if (local(keys, HM_TOP_TOKENS) != want) fail("local token scatter");
                }
                vector<unsigned> peaks((n + 7) / 8);
                for (unsigned i = 0; i < peaks.size(); ++i)
                    peaks[i] = hm::block_key(x.data(), i, len);
                auto mask = ref::blocks(x, len);
                vector<int> want;
                for (unsigned i = 0; i < mask.size(); ++i)
                    if (mask[i]) want.push_back(i);
                want.resize(HM_TOP_BLOCKS, -1);
                if (local(peaks, HM_TOP_BLOCKS) != want) fail("local block scatter");
            }
        }
    }
}
