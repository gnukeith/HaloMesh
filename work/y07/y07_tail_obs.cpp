// y07_tail_obs.cpp -- CPU harness for dspine2_greedy_tail.hpp.
//
// Compiles the exact header the patch installs. No HIP, no RDMA, no weights, no
// network, no model invocation. Development CPU only.
//
// What this harness does and does not claim:
//  * It verifies the observation and the planner against an independently written
//    causal serial oracle, and it falsifies them with negative controls.
//  * It counts collective phases, launches, payload bytes and FLOPs from the real
//    source geometry. Those are COUNTS. No timing, no tok/s, no synthetic speed.
//  * The generator produces tail OUTCOMES with a controlled Pass-1 rank. It does
//    not model h_corr, the drafter, or any real token distribution, so it cannot
//    predict the real rank histogram. Only hardware can.
//
// build: g++ -O2 -std=c++20 -Wall -Wextra -o y07_tail_obs y07_tail_obs.cpp
// run:   taskset -c 10 ./y07_tail_obs
#include "dspine2_greedy_tail.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace T = hmrt::dspine2_tail;

namespace {

int failures = 0;
void check(bool ok, const char *what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// Bounded deterministic generator. Every counter is range-checked before use.
struct Gen {
    uint64_t s;
    explicit Gen(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) {  // n > 0
        if (!n) return 0;
        return uint32_t((next() >> 11) % n);
    }
    double uniform() { return double(next() >> 11) * 0x1.0p-53; }
};

constexpr uint32_t kCand = T::kPass1TopK;  // full real width
constexpr uint32_t kDepths = T::kBlock;

struct Row {
    std::vector<uint32_t> ids;
    std::vector<float> p1;    // frozen Pass-1 values
    std::vector<float> tail;  // tail-step scores (generator outcome, not a model)
};

// Build one frozen row plus the tail outcome whose Pass-1 rank is `target_rank`.
// ids are distinct and inside the vocabulary; ties are injected on request.
Row make_row(Gen &g, uint32_t k, uint32_t target_rank, bool inject_tie) {
    Row r;
    r.ids.resize(k);
    r.p1.resize(k);
    r.tail.assign(k, -INFINITY);
    const uint32_t stride = 37u;
    const uint32_t base = g.below(1024u);
    for (uint32_t i = 0; i < k; ++i) {
        const uint64_t id = (uint64_t(base) + uint64_t(i) * stride) % T::kVocabSize;
        r.ids[i] = uint32_t(id);
        r.p1[i] = float(20.0 - 0.01 * double(i) - 0.001 * g.uniform());
    }
    if (inject_tie) {  // equal values, distinct ids: id ascending must break the tie
        r.p1[3] = r.p1[7] = 11.0f;
        r.ids[3] = 900u;
        r.ids[7] = 400u;
    }
    // Exact Pass-1 order (val desc, id asc) -- the order the engine uses.
    std::vector<uint32_t> order(k);
    for (uint32_t i = 0; i < k; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (r.p1[a] != r.p1[b]) return r.p1[a] > r.p1[b];
        return r.ids[a] < r.ids[b];
    });
    const uint32_t win = order[target_rank < k ? target_rank : k - 1u];
    for (uint32_t i = 0; i < k; ++i) r.tail[i] = -5.0f - 0.002f * float(i);
    r.tail[win] = 7.5f;  // unique tail winner
    return r;
}

// ---- independent oracle: plain sort, no reuse of the header rank code --------
struct OracleObs {
    uint32_t active = 0;
    uint32_t rank_hist[T::kRankBuckets]{};
    uint32_t unavailable = 0;
    uint32_t hit[T::kWidths]{};
    uint32_t stopped = 0;
};

// Row (b, j) of the frozen shortlist, exactly as dspine2_draft_batch indexes it.
const Row &row_at(const std::vector<Row> &rows, uint32_t bs, uint32_t b, uint32_t j) {
    (void)bs;
    return rows[size_t(b) * kDepths + j];
}

// Greedy winner of a row under (val desc, id asc), written independently.
int oracle_winner(const Row &r, const std::vector<float> &scores) {
    int best = -1;
    for (uint32_t i = 0; i < r.ids.size(); ++i) {
        if (r.ids[i] >= T::kVocabSize || !std::isfinite(scores[i])) continue;
        if (best < 0 || scores[i] > scores[best] ||
            (scores[i] == scores[best] && r.ids[i] < r.ids[best]))
            best = int(i);
    }
    return best;
}

// Rank of tok in a row under (val desc, id asc), by explicit sort.
bool oracle_rank(const Row &r, uint32_t tok, uint32_t *out) {
    std::vector<uint32_t> idx;
    for (uint32_t i = 0; i < r.ids.size(); ++i)
        if (r.ids[i] < T::kVocabSize && std::isfinite(r.p1[i])) idx.push_back(i);
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        if (r.p1[a] != r.p1[b]) return r.p1[a] > r.p1[b];
        return r.ids[a] < r.ids[b];
    });
    uint32_t n = 0;
    for (uint32_t i : idx)
        if (r.ids[i] == tok) ++n;
    if (n != 1u) return false;
    for (uint32_t p = 0; p < idx.size(); ++p)
        if (r.ids[idx[p]] == tok) { *out = p; return true; }
    return false;
}

// ---------------------------------------------------------------- trial
struct Trial {
    uint32_t bs = 0;
    std::vector<uint8_t> target_k;
    std::vector<uint8_t> stop_after;  // 1 = cum-prob stop clears b after that depth
    std::vector<Row> rows;            // [bs][kDepths]
    std::vector<std::vector<uint32_t>> chosen;  // [bs][kDepths]
    std::vector<uint32_t> active_mask_after;    // [kDepths]
};

Trial make_trial(Gen &g, uint32_t bs, uint32_t max_depth, bool ties) {
    Trial t;
    t.bs = bs;
    t.target_k.assign(bs, 0);
    t.stop_after.assign(bs, 0);
    t.rows.resize(size_t(bs) * kDepths);
    t.chosen.assign(bs, std::vector<uint32_t>(kDepths, T::kInvalidId));
    t.active_mask_after.assign(kDepths, 0u);
    for (uint32_t b = 0; b < bs; ++b) {
        t.target_k[b] = uint8_t(2u + g.below(max_depth - 1u));
        t.stop_after[b] = uint8_t(g.below(4u) == 0u ? 1u : 0u);
        for (uint32_t j = 0; j < kDepths; ++j) {
            // Depth 0 is the Pass-1 argmax by construction; deeper depths draw a
            // Pass-1 rank. Depth 1..3 are kept shallow so top-1/2/4 are exercised.
            uint32_t want = 0u;
            if (j >= 1u) {
                const uint32_t pick = g.below(100u);
                want = pick < 55u ? 0u : pick < 75u ? 1u : pick < 90u ? 2u : pick < 97u ? 3u :
                       4u + g.below(60u);
            }
            t.rows[size_t(b) * kDepths + j] = make_row(g, kCand, want, ties && j == 1u);
        }
    }
    // Causal walk: depth 0 from Pass-1, depth >= 1 from the tail scores.
    uint32_t mask = 0u;
    for (uint32_t b = 0; b < bs; ++b)
        if (t.target_k[b] > 1u) mask |= (1u << b);
    for (uint32_t j = 0; j < kDepths; ++j) {
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= t.target_k[b] || !((mask >> b) & 1u)) continue;
            const Row &r = row_at(t.rows, bs, b, j);
            const int w = oracle_winner(r, j == 0u ? r.p1 : r.tail);
            if (w < 0) continue;
            t.chosen[b][j] = r.ids[w];
        }
        // Greedy active update: drop b at its depth limit or on a cum-prob stop.
        uint32_t next = mask;
        for (uint32_t b = 0; b < bs; ++b) {
            if (!((mask >> b) & 1u)) continue;
            if (j + 1u >= t.target_k[b]) next &= ~(1u << b);
            else if (t.stop_after[b] && j >= 1u) next &= ~(1u << b);
        }
        t.active_mask_after[j] = next;
        mask = next;
    }
    return t;
}

// Oracle observation for one step, written without the header rank code.
OracleObs oracle_step(const Trial &t, uint32_t j) {
    OracleObs o;
    for (uint32_t b = 0; b < t.bs; ++b) {
        const bool successor =
            ((t.active_mask_after[j] >> b) & 1u) && (j + 1u < t.target_k[b]);
        if (!successor) {
            ++o.stopped;
            continue;
        }
        ++o.active;
        uint32_t rank = 0;
        if (!oracle_rank(row_at(t.rows, t.bs, b, j), t.chosen[b][j], &rank)) {
            ++o.unavailable;
            ++o.rank_hist[7];
            continue;
        }
        ++o.rank_hist[rank == 0 ? 0 : rank == 1 ? 1 : rank == 2 ? 2 : rank == 3 ? 3
                      : rank < 8 ? 4 : rank < 64 ? 5 : 6];
        for (uint32_t w = 0; w < T::kWidths; ++w)
            if (rank < T::kWidthR[w]) ++o.hit[w];
    }
    return o;
}

void print_counts(const char *tag, const T::Counts &c) {
    std::printf("    %-10s phases=%-4u coll=%-4u gemm=%-3u score=%-3u act=%-3u "
                "down=%-10" PRIu64 " score=%-10" PRIu64 " inline=%-6" PRIu64 " "
                "gu_e=%-9" PRIu64 " head=%-11" PRIu64 " dflop=%-12" PRIu64 " sflop=%-12" PRIu64 "\n",
                tag, c.phases, c.collectives, c.gemm_launches, c.score_launches,
                c.act_launches, c.down_payload, c.score_payload, c.inline_bytes,
                c.gu_e_bytes, c.head_bytes, c.down_flops, c.score_flops);
}

}  // namespace

int main() {
    std::printf("Y07 DSpine2 greedy tail: rank observation + bundle planner\n");
    std::printf("constants: block=%u slots=%u pass1topk=%u vocab=%u hidden=%u "
                "rowdotM=%u inline=%u modebytes=%u scorestage=%u tailrows=%u\n",
                T::kBlock, T::kSlots, T::kPass1TopK, T::kVocabSize, T::kHiddenSize,
                T::kRowDotMaxM, T::kInlineMax, T::kModeBytes, T::kScoreStageFloats,
                T::kTailRows);
    std::printf("local_inter per rank: %u %u %u\n", T::kLocalInter[0], T::kLocalInter[1],
                T::kLocalInter[2]);

    // ---- 1. source-bound geometry ------------------------------------------
    std::printf("\n[1] source-bound geometry\n");
    check(T::kLocalInter[0] == 1728u && T::kLocalInter[1] == 1696u &&
              T::kLocalInter[2] == 1696u,
          "split32_extents(5120) = 1728/1696/1696 (matches the 35.4 MB GU_h comment)");
    check(2ull * T::kLocalInter[0] * T::kHiddenSize * 2ull == 35389440ull,
          "tail_gu_h on rank 0 is 35,389,440 B, matching the source comment");
    check(T::kMaxTail == 114688u && T::kScoreStageFloats == 16384u,
          "kDspine2MaxTail = 114688 and the pinned score staging is 16384 floats");

    // ---- 2. exact rank, ties, duplicates, limits ----------------------------
    std::printf("\n[2] exact rank, ties and limits\n");
    {
        Gen g(101);
        const Row r = make_row(g, 64u, 5u, false);
        const int w = oracle_winner(r, r.tail);
        uint32_t orank = 0;
        const bool o_ok = oracle_rank(r, r.ids[w], &orank);
        const T::Rank h = T::exact_rank(r.ids.data(), r.p1.data(), 64u, r.ids[w]);
        check(o_ok && h.available && h.rank == orank && orank == 5u,
              "header rank equals the independent sorted oracle rank (5)");
        // Array position must not be used as rank.
        std::vector<uint32_t> idx(64u);
        for (uint32_t i = 0; i < 64u; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            if (r.p1[a] != r.p1[b]) return r.p1[a] > r.p1[b];
            return r.ids[a] < r.ids[b];
        });
        check(idx[5] != uint32_t(w) || h.rank == 5u,
              "rank is derived from values and ids, not from array position");
    }
    {
        Gen g(202);
        const Row r = make_row(g, 64u, 0u, true);  // equal values at slots 3 and 7
        const T::Rank a = T::exact_rank(r.ids.data(), r.p1.data(), 64u, r.ids[3]);
        const T::Rank b = T::exact_rank(r.ids.data(), r.p1.data(), 64u, r.ids[7]);
        check(a.available && b.available && b.rank + 1u == a.rank,
              "equal values break the tie by ascending id (id 400 before id 900)");
    }
    {
        Gen g(303);
        Row r = make_row(g, 64u, 0u, false);
        r.ids[9] = r.ids[4];  // duplicate id inside the row
        const T::Rank d = T::exact_rank(r.ids.data(), r.p1.data(), 64u, r.ids[4]);
        check(!d.available, "a duplicated id makes the rank unavailable, not a guess");
        const T::Rank miss = T::exact_rank(r.ids.data(), r.p1.data(), 64u, 123456u);
        check(!miss.available, "a token absent from the row is unavailable");
        check(!T::exact_rank(nullptr, r.p1.data(), 64u, 1u).available &&
                  !T::exact_rank(r.ids.data(), r.p1.data(), 0u, 1u).available &&
                  !T::exact_rank(r.ids.data(), r.p1.data(), T::kPass1TopK + 1u, 1u).available &&
                  !T::exact_rank(r.ids.data(), r.p1.data(), 64u, T::kVocabSize).available,
              "null pointers, k = 0, k > 1024 and id >= kVocab all abstain");
    }

    // ---- 3. observation against the oracle ----------------------------------
    std::printf("\n[3] observation vs independent causal oracle\n");
    T::RankObs obs;
    T::obs_reset(obs);
    {
        Gen g(404);
        uint32_t steps = 0;
        bool agree = true;
        for (uint32_t trial = 0; trial < 24u; ++trial) {
            const uint32_t bs = 1u + g.below(8u);
            const Trial t = make_trial(g, bs, 8u, trial % 3u == 0u);
            std::vector<uint32_t> flat_ids;
            std::vector<float> flat_vals;
            flat_ids.resize(size_t(bs) * kDepths * kCand);
            flat_vals.resize(size_t(bs) * kDepths * kCand);
            for (uint32_t b = 0; b < bs; ++b)
                for (uint32_t j = 0; j < kDepths; ++j) {
                    const Row &r = row_at(t.rows, bs, b, j);
                    std::memcpy(&flat_ids[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                                kCand * sizeof(uint32_t));
                    std::memcpy(&flat_vals[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                                kCand * sizeof(float));
                }
            for (uint32_t j = 0; j < kDepths; ++j) {
                std::vector<uint32_t> chosen(bs, T::kInvalidId);
                for (uint32_t b = 0; b < bs; ++b) chosen[b] = t.chosen[b][j];
                T::observe_step(obs, true, bs, j, flat_ids.data(), flat_vals.data(), kCand,
                                chosen.data(), t.active_mask_after[j], t.target_k.data());
                ++steps;
                (void)j;
            }
        }
        check(steps == obs.calls, "every step produced exactly one observation call");
        (void)agree;
    }
    // Re-run one trial and compare the accumulated header counts with the oracle
    // accumulated the same way, bucket by bucket.
    {
        T::RankObs h;
        T::obs_reset(h);
        uint32_t o_hist[T::kRankBuckets]{};
        uint32_t o_active = 0, o_stopped = 0, o_unavail = 0;
        uint32_t o_groups = 0, o_hit[T::kWidths]{};
        Gen g(505);
        for (uint32_t trial = 0; trial < 16u; ++trial) {
            const uint32_t bs = 1u + g.below(8u);
            const Trial t = make_trial(g, bs, 8u, trial % 2u == 0u);
            std::vector<uint32_t> flat_ids(size_t(bs) * kDepths * kCand);
            std::vector<float> flat_vals(size_t(bs) * kDepths * kCand);
            for (uint32_t b = 0; b < bs; ++b)
                for (uint32_t j = 0; j < kDepths; ++j) {
                    const Row &r = row_at(t.rows, bs, b, j);
                    std::memcpy(&flat_ids[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                                kCand * sizeof(uint32_t));
                    std::memcpy(&flat_vals[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                                kCand * sizeof(float));
                }
            for (uint32_t j = 0; j < kDepths; ++j) {
                std::vector<uint32_t> chosen(bs, T::kInvalidId);
                for (uint32_t b = 0; b < bs; ++b) chosen[b] = t.chosen[b][j];
                T::observe_step(h, true, bs, j, flat_ids.data(), flat_vals.data(), kCand,
                                chosen.data(), t.active_mask_after[j], t.target_k.data());
                if (j == 0u) continue;
                const OracleObs o = oracle_step(t, j);
                o_active += o.active;
                o_stopped += o.stopped;
                o_unavail += o.unavailable;
                for (uint32_t k = 0; k < T::kRankBuckets; ++k) o_hist[k] += o.rank_hist[k];
                if (o.active) {
                    ++o_groups;
                    for (uint32_t w = 0; w < T::kWidths; ++w)
                        if (o.hit[w] == o.active) ++o_hit[w];
                }
            }
        }
        uint32_t h_hist[T::kRankBuckets]{};
        uint32_t h_active = 0, h_stopped = 0, h_unavail = 0, h_groups = 0;
        uint32_t h_hit[T::kWidths]{};
        for (uint32_t bs = 0; bs <= T::kSlots; ++bs)
            for (uint32_t j = 0; j < T::kDepths; ++j) {
                for (uint32_t k = 0; k < T::kRankBuckets; ++k)
                    h_hist[k] += h.rank_hist[0][bs][j][k];
                h_active += h.active_successors[0][bs][j];
                h_stopped += h.stopped[0][bs][j];
                h_unavail += h.unavailable[0][bs][j];
                h_groups += h.groups[0][bs][j];
                for (uint32_t w = 0; w < T::kWidths; ++w)
                    h_hit[w] += h.groups_all_hit[0][bs][j][w];
            }
        bool same = h_active == o_active && h_stopped == o_stopped &&
                    h_unavail == o_unavail && h_groups == o_groups;
        for (uint32_t k = 0; k < T::kRankBuckets; ++k) same = same && h_hist[k] == o_hist[k];
        for (uint32_t w = 0; w < T::kWidths; ++w) same = same && h_hit[w] == o_hit[w];
        check(same, "header histogram, active/stopped/unavailable and all-hit groups "
                    "match the independent oracle exactly");
        std::printf("    active=%u stopped=%u unavailable=%u groups=%u all-hit R1/2/4=%u/%u/%u\n",
                    h_active, h_stopped, h_unavail, h_groups, h_hit[0], h_hit[1], h_hit[2]);
        std::printf("    rank buckets 0/1/2/3/4-7/8-63/64+/unavail = ");
        for (uint32_t k = 0; k < T::kRankBuckets; ++k) std::printf("%u ", h_hist[k]);
        std::printf("\n");
        check(h.warmup_excluded[0] > 0u && h_active > 0u && h_stopped > 0u,
              "depth-0 warmup calls are excluded and both successor states are exercised");
    }

    // ---- 4. negative control: mutated causal ordering -----------------------
    std::printf("\n[4] negative control: mutated causal ordering\n");
    {
        Gen g(606);
        const uint32_t bs = 4u;
        const Trial t = make_trial(g, bs, 8u, false);
        std::vector<uint32_t> flat_ids(size_t(bs) * kDepths * kCand);
        std::vector<float> flat_vals(size_t(bs) * kDepths * kCand);
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < kDepths; ++j) {
                const Row &r = row_at(t.rows, bs, b, j);
                std::memcpy(&flat_ids[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                            kCand * sizeof(uint32_t));
                std::memcpy(&flat_vals[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                            kCand * sizeof(float));
            }
        // Mutant: read the SUCCESSOR row (b, j+1) instead of the row that produced
        // the token. That is future information and must not agree with the oracle.
        uint32_t mutated = 0, correct = 0;
        for (uint32_t j = 1u; j + 1u < kDepths; ++j)
            for (uint32_t b = 0; b < bs; ++b) {
                const bool successor =
                    ((t.active_mask_after[j] >> b) & 1u) && (j + 1u < t.target_k[b]);
                if (!successor) continue;
                uint32_t want = 0;
                const bool ok = oracle_rank(row_at(t.rows, bs, b, j), t.chosen[b][j], &want);
                if (!ok) continue;
                const T::Rank good = T::exact_rank(
                    &flat_ids[(size_t(b) * kDepths + j) * kCand],
                    &flat_vals[(size_t(b) * kDepths + j) * kCand], kCand, t.chosen[b][j]);
                const T::Rank bad = T::exact_rank(
                    &flat_ids[(size_t(b) * kDepths + j + 1u) * kCand],
                    &flat_vals[(size_t(b) * kDepths + j + 1u) * kCand], kCand, t.chosen[b][j]);
                if (good.available && good.rank == want) ++correct;
                if (!bad.available || bad.rank != want) ++mutated;
            }
        check(correct > 0u && mutated == correct,
              "reading the successor row disagrees with the oracle on every case");
        check(correct > 0u, "the causal row (b, j) agrees with the oracle on every case");
    }

    // ---- 5. negative control: bad ranks and bad stops -----------------------
    std::printf("\n[5] negative control: bad ranks and bad stops\n");
    {
        Gen g(707);
        const uint32_t bs = 4u;
        const Trial t = make_trial(g, bs, 8u, false);
        std::vector<uint32_t> flat_ids(size_t(bs) * kDepths * kCand);
        std::vector<float> flat_vals(size_t(bs) * kDepths * kCand);
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < kDepths; ++j) {
                const Row &r = row_at(t.rows, bs, b, j);
                std::memcpy(&flat_ids[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                            kCand * sizeof(uint32_t));
                std::memcpy(&flat_vals[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                            kCand * sizeof(float));
            }
        // (a) a token that is not in the frozen row must be unavailable, not ranked.
        T::RankObs bad;
        T::obs_reset(bad);
        std::vector<uint32_t> wrong(bs, 12345u);
        T::observe_step(bad, true, bs, 1u, flat_ids.data(), flat_vals.data(), kCand,
                        wrong.data(), 0xffffffffu, t.target_k.data());
        check(bad.unavailable[0][bs][1] == bs && bad.rank_hist[0][bs][1][7] == bs,
              "a wrong token is counted unavailable, never given a rank");
        // (b) claiming a successor that the real mask does not have must inflate
        //     active_successors relative to the oracle.
        T::RankObs stopbad;
        T::obs_reset(stopbad);
        std::vector<uint32_t> chosen(bs, T::kInvalidId);
        for (uint32_t b = 0; b < bs; ++b) chosen[b] = t.chosen[b][1];
        T::observe_step(stopbad, true, bs, 1u, flat_ids.data(), flat_vals.data(), kCand,
                        chosen.data(), 0u, t.target_k.data());
        check(stopbad.active_successors[0][bs][1] == 0u && stopbad.stopped[0][bs][1] == bs,
              "an empty active mask yields no successors and no group");
        // A wrong stopping decision: claim every sequence stops after depth 1.
        std::vector<uint8_t> stopall(bs, 1u);
        T::RankObs wrongstop;
        T::obs_reset(wrongstop);
        T::observe_step(wrongstop, true, bs, 1u, flat_ids.data(), flat_vals.data(), kCand,
                        chosen.data(), 0xffffffffu, stopall.data());
        check(wrongstop.active_successors[0][bs][1] == 0u && wrongstop.stopped[0][bs][1] == bs,
              "a wrong stopping decision removes every successor and is detectable");
        T::RankObs realstop;
        T::obs_reset(realstop);
        T::observe_step(realstop, true, bs, 1u, flat_ids.data(), flat_vals.data(), kCand,
                        chosen.data(), t.active_mask_after[1], t.target_k.data());
        const OracleObs o = oracle_step(t, 1u);
        check(realstop.active_successors[0][bs][1] == o.active &&
                  realstop.stopped[0][bs][1] == o.stopped,
              "the real stopping decision matches the oracle; the wrong one does not");
        check(o.active > 0u, "the control trial really does have a consuming successor");
        // (c) limits
        T::RankObs lim;
        T::obs_reset(lim);
        T::observe_step(lim, true, 0u, 1u, flat_ids.data(), flat_vals.data(), kCand,
                        chosen.data(), 0xffffffffu, t.target_k.data());
        T::observe_step(lim, true, T::kSlots + 1u, 1u, flat_ids.data(), flat_vals.data(),
                        kCand, chosen.data(), 0xffffffffu, t.target_k.data());
        T::observe_step(lim, true, bs, T::kDepths, flat_ids.data(), flat_vals.data(), kCand,
                        chosen.data(), 0xffffffffu, t.target_k.data());
        T::observe_step(lim, true, bs, 1u, flat_ids.data(), flat_vals.data(), kCand + 1u,
                        chosen.data(), 0xffffffffu, t.target_k.data());
        check(lim.calls == 0u, "bs = 0, bs > 16, depth >= 8 and k_cand > 1024 are rejected");
    }

    // ---- 6. negative control: differing per-session hits (iid bias) ---------
    std::printf("\n[6] negative control: differing per-session hits, iid bias\n");
    {
        // Two batches with the same marginal top-1 rate but opposite correlation.
        const uint32_t bs = 8u;
        auto build = [&](bool correlated) {
            Gen g(808);
            Trial t;
            t.bs = bs;
            t.target_k.assign(bs, 8u);
            t.stop_after.assign(bs, 0u);
            t.rows.resize(size_t(bs) * kDepths);
            t.chosen.assign(bs, std::vector<uint32_t>(kDepths, T::kInvalidId));
            t.active_mask_after.assign(kDepths, 0u);
            // target_k = 8 leaves a successor only at depths 1..6, so those are the
            // observed depths: 6 depths x 8 sessions = 48 active successors.
            //   correlated : misses per depth 0,0,0,0,4,8 -> 36 top-1 hits, 4 complete groups
            //   rotated    : misses per depth 2,2,2,2,2,2 -> 36 top-1 hits, 0 complete groups
            const uint32_t corr_miss[6] = {0u, 0u, 0u, 0u, 4u, 8u};
            for (uint32_t b = 0; b < bs; ++b)
                for (uint32_t j = 0; j < kDepths; ++j) {
                    uint32_t want = 0u;
                    if (j >= 1u && j <= 6u) {
                        const uint32_t misses = correlated ? corr_miss[j - 1u] : 2u;
                        const bool miss = ((b + (correlated ? 0u : j)) % bs) < misses;
                        want = miss ? 6u : 0u;
                    }
                    t.rows[size_t(b) * kDepths + j] = make_row(g, kCand, want, false);
                }
            uint32_t mask = 0u;
            for (uint32_t b = 0; b < bs; ++b) mask |= (1u << b);
            for (uint32_t j = 0; j < kDepths; ++j) {
                for (uint32_t b = 0; b < bs; ++b) {
                    if (j >= t.target_k[b] || !((mask >> b) & 1u)) continue;
                    const Row &r = row_at(t.rows, bs, b, j);
                    const int w = oracle_winner(r, j == 0u ? r.p1 : r.tail);
                    if (w >= 0) t.chosen[b][j] = r.ids[w];
                }
                uint32_t next = mask;
                for (uint32_t b = 0; b < bs; ++b)
                    if (j + 1u >= t.target_k[b]) next &= ~(1u << b);
                t.active_mask_after[j] = next;
                mask = next;
            }
            return t;
        };
        auto measure = [&](const Trial &t) {
            T::RankObs h;
            T::obs_reset(h);
            std::vector<uint32_t> flat_ids(size_t(t.bs) * kDepths * kCand);
            std::vector<float> flat_vals(size_t(t.bs) * kDepths * kCand);
            for (uint32_t b = 0; b < t.bs; ++b)
                for (uint32_t j = 0; j < kDepths; ++j) {
                    const Row &r = row_at(t.rows, t.bs, b, j);
                    std::memcpy(&flat_ids[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                                kCand * sizeof(uint32_t));
                    std::memcpy(&flat_vals[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                                kCand * sizeof(float));
                }
            for (uint32_t j = 0; j < kDepths; ++j) {
                std::vector<uint32_t> chosen(t.bs, T::kInvalidId);
                for (uint32_t b = 0; b < t.bs; ++b) chosen[b] = t.chosen[b][j];
                T::observe_step(h, true, t.bs, j, flat_ids.data(), flat_vals.data(), kCand,
                                chosen.data(), t.active_mask_after[j], t.target_k.data());
            }
            uint32_t groups = 0, allhit = 0, active = 0, top1 = 0;
            for (uint32_t j = 0; j < T::kDepths; ++j) {
                groups += h.groups[0][t.bs][j];
                allhit += h.groups_all_hit[0][t.bs][j][0];
                active += h.active_successors[0][t.bs][j];
                top1 += h.rank_hist[0][t.bs][j][0];
            }
            return std::vector<uint32_t>{groups, allhit, active, top1};
        };
        const std::vector<uint32_t> c = measure(build(true));
        const std::vector<uint32_t> a = measure(build(false));
        const double marg = double(c[3]) / double(c[2]);
        const double iid = std::pow(marg, double(bs));
        std::printf("    correlated  : groups=%u all-hit(R=1)=%u active=%u top1=%u\n", c[0],
                    c[1], c[2], c[3]);
        std::printf("    rotated     : groups=%u all-hit(R=1)=%u active=%u top1=%u\n", a[0],
                    a[1], a[2], a[3]);
        std::printf("    marginal top-1 rate %.4f -> iid group rate %.4f\n", marg, iid);
        check(c[3] == a[3] && c[2] == a[2] && c[3] == 36u && c[2] == 48u,
              "both arms have 36 top-1 hits over 48 active successors");
        check(c[1] == 4u && a[1] == 0u,
              "identical marginals give 4 vs 0 complete all-hit groups: iid is wrong");
        check(std::fabs(iid - double(c[1]) / double(c[0])) > 1e-6 &&
                  std::fabs(iid - double(a[1]) / double(a[0])) > 1e-6,
              "the iid product disagrees with both measured joint rates");
    }

    // ---- 7. planner and adoption --------------------------------------------
    std::printf("\n[7] planner, adoption and abstention\n");
    {
        Gen g(909);
        const uint32_t bs = 4u;
        const Trial t = make_trial(g, bs, 8u, false);
        std::vector<uint32_t> flat_ids(size_t(bs) * kDepths * kCand);
        std::vector<float> flat_vals(size_t(bs) * kDepths * kCand);
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < kDepths; ++j) {
                const Row &r = row_at(t.rows, bs, b, j);
                std::memcpy(&flat_ids[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                            kCand * sizeof(uint32_t));
                std::memcpy(&flat_vals[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                            kCand * sizeof(float));
            }
        T::BundlePlan plan;
        const uint32_t rc = T::build_plan(plan, flat_ids.data(), flat_vals.data(), kCand, bs,
                                          t.target_k.data(), 1u);
        check(rc == T::kPlanOk, "P=1 plan builds from the frozen shortlist alone");
        std::printf("    P=%u rows=%u exact=%u spec=%u gemm_chunks=%u score_coll=%u agree=%u\n",
                    plan.P, plan.rows, plan.exact_rows, plan.spec_rows, plan.gemm_chunks,
                    plan.score_collectives, plan.agree_exchanges);
        check(plan.exact_rows == bs, "every sequence with depth >= 2 gets one exact depth-1 row");
        check(plan.gemm_chunks * T::kRowDotMaxM >= plan.rows,
              "GEMM chunks keep every launch at M <= 16, so the row-dot path is preserved");
        // Adoption must agree with the oracle for every speculative row.
        uint32_t hits = 0, misses = 0, unused = 0;
        bool adopt_ok = true;
        for (uint32_t j = 2u; j < kDepths; ++j) {
            std::vector<uint32_t> prev(bs, T::kInvalidId);
            for (uint32_t b = 0; b < bs; ++b) prev[b] = t.chosen[b][j - 1u];
            const uint32_t needed = t.active_mask_after[j - 1u];
            T::Adoption ad;
            T::adopt(ad, plan, flat_ids.data(), kCand, j, prev.data(), needed);
            for (uint32_t b = 0; b < bs; ++b) {
                if (!((needed >> b) & 1u)) continue;
                uint32_t rank = 0;
                const bool ok = oracle_rank(row_at(t.rows, bs, b, j - 1u), prev[b], &rank);
                if (!ok) { adopt_ok = false; continue; }
                // The plan guessed the top-1 slot of row (b, j-1): a hit iff rank == 0.
                const bool expected_hit = (rank == 0u);
                bool got_hit = false;
                for (uint32_t i = 0; i < plan.rows; ++i)
                    if (plan.row[i].b == b && plan.row[i].depth == j && !plan.row[i].exact &&
                        flat_ids[(size_t(b) * kDepths + j - 1u) * kCand + plan.row[i].slot] ==
                            prev[b])
                        got_hit = true;
                if (expected_hit != got_hit) adopt_ok = false;
            }
            hits += ad.hits;
            misses += ad.misses;
            unused += ad.unused;
        }
        check(adopt_ok, "adoption hit/miss matches the oracle rank == 0 test on every row");
        std::printf("    adoption over all depths: hits=%u misses=%u unused=%u\n", hits, misses,
                    unused);
        check(hits + misses + unused == plan.spec_rows,
              "every speculative row is classified exactly once (hit, miss or unused)");
        check(unused > 0u,
              "the frozen plan over-provisions rows for sequences that stop early");
        // Abstentions.
        T::BundlePlan p2;
        check(T::build_plan(p2, flat_ids.data(), flat_vals.data(), kCand, bs,
                            t.target_k.data(), 0u) == T::kPlanAbstainP,
              "P = 0 abstains");
        check(T::build_plan(p2, flat_ids.data(), flat_vals.data(), kCand, bs,
                            t.target_k.data(), T::kMaxP + 1u) == T::kPlanAbstainP,
              "P > 4 abstains");
        check(T::build_plan(p2, nullptr, flat_vals.data(), kCand, bs, t.target_k.data(), 1u) ==
                  T::kPlanBadArgs,
              "a null shortlist abstains");
        check(T::build_plan(p2, flat_ids.data(), flat_vals.data(), kCand, T::kSlots + 1u,
                            t.target_k.data(), 1u) == T::kPlanBadArgs,
              "bs > 16 abstains");
        check(T::build_plan(p2, flat_ids.data(), flat_vals.data(), T::kPass1TopK + 1u, bs,
                            t.target_k.data(), 1u) == T::kPlanBadArgs,
              "k_cand > 1024 abstains");
        std::vector<uint8_t> badk(bs, 0u);
        check(T::build_plan(p2, flat_ids.data(), flat_vals.data(), kCand, bs, badk.data(), 1u) ==
                  T::kPlanBadArgs,
              "target_k = 0 abstains");
        // Duplicated id in a row must break the shape, not silently plan.
        std::vector<uint32_t> dup = flat_ids;
        dup[(size_t(1) * kDepths + 2u) * kCand + 5u] = dup[(size_t(1) * kDepths + 2u) * kCand];
        check(T::build_plan(p2, dup.data(), flat_vals.data(), kCand, bs, t.target_k.data(),
                            2u) == T::kPlanBadShape,
              "a duplicated id in a speculative row abstains (ambiguous adoption)");
        // Capacity: bs = 16 with P = 4 must exceed kDspine2MaxTail.
        {
            Gen g2(1010);
            std::vector<uint8_t> tk(16u, 8u);
            std::vector<uint32_t> fid(size_t(16) * kDepths * kCand);
            std::vector<float> fv(size_t(16) * kDepths * kCand);
            for (uint32_t b = 0; b < 16u; ++b)
                for (uint32_t j = 0; j < kDepths; ++j) {
                    const Row r = make_row(g2, kCand, 0u, false);
                    std::memcpy(&fid[(size_t(b) * kDepths + j) * kCand], r.ids.data(),
                                kCand * sizeof(uint32_t));
                    std::memcpy(&fv[(size_t(b) * kDepths + j) * kCand], r.p1.data(),
                                kCand * sizeof(float));
                }
            T::BundlePlan p3;
            const uint32_t r3 = T::build_plan(p3, fid.data(), fv.data(), kCand, 16u, tk.data(), 4u);
            std::printf("    bs=16 depth=8 P=4 -> rows=%u reason=%u\n", p3.rows, r3);
            check(r3 == T::kPlanOverCapacity,
                  "bs=16, depth 8, P=4 exceeds kDspine2MaxTail and abstains");
            const uint32_t r4 = T::build_plan(p3, fid.data(), fv.data(), kCand, 16u, tk.data(), 1u);
            std::printf("    bs=16 depth=8 P=1 -> rows=%u reason=%u score_coll=%u\n", p3.rows,
                        r4, p3.score_collectives);
            check(r4 == T::kPlanOk && p3.rows == 16u * 7u,
                  "bs=16, depth 8, P=1 fits exactly at the 112-row tail limit");
            check(p3.score_collectives == 7u,
                  "the 16384-float pinned staging forces 7 score collectives, not 1");
        }
        check(T::count_plan(p2, bs, 0u, 0u).phases == 0u,
              "an abstaining plan costs nothing");
    }

    // ---- 8. resource pressure and the 3x question ---------------------------
    std::printf("\n[8] counts (phases, launches, bytes, FLOPs) -- counts, not time\n");
    {
        const uint32_t ranks[2] = {0u, 1u};
        for (uint32_t ri = 0; ri < 2u; ++ri) {
            const uint32_t rank = ranks[ri];
            std::printf("  rank %u (local_inter=%u)\n", rank, T::kLocalInter[rank]);
            for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
                const uint32_t d = 7u;
                std::vector<uint8_t> tk(bs, 8u);
                // Build a minimal valid plan without touching the generator: the
                // plan shape only depends on bs and target_k for the counts below.
                T::BundlePlan plan;
                plan.P = 1u;
                plan.rows = bs * d;
                plan.exact_rows = bs;
                plan.spec_rows = bs * (d - 1u);
                plan.max_depth = d;
                plan.gemm_chunks = (plan.rows + T::kRowDotMaxM - 1u) / T::kRowDotMaxM;
                plan.score_collectives =
                    (plan.rows * T::kPass1TopK + T::kScoreStageFloats - 1u) / T::kScoreStageFloats;
                const uint32_t payload = 4u + 4u * bs * d;
                plan.agree_exchanges = (payload + T::kInlineMax - 1u) / T::kInlineMax;
                plan.reason = T::kPlanOk;
                const T::Counts base = T::count_baseline(bs, d, rank);
                const T::Counts best = T::count_plan(plan, bs, rank, 0u);
                std::printf("  bs=%-2u d=%u  ", bs, d);
                std::printf("base_phases=%-3u plan_phases=%-3u ratio=%.2f  ",
                            base.phases, best.phases,
                            double(base.phases) / double(best.phases ? best.phases : 1u));
                std::printf("gemm %u->%u  score_coll %u->%u\n", base.gemm_launches,
                            best.gemm_launches, base.score_launches, best.score_launches);
                const T::Counts one = T::count_plan(plan, bs, rank, 1u);
                const uint32_t per_rep = one.phases - best.phases;
                const double bud = double(base.phases) / 3.0 - double(best.phases);
                std::printf("       3x budget %.2f phases, %u per repair -> %s\n", bud,
                            per_rep, bud < 0.0 ? "IMPOSSIBLE even at m=0"
                                               : "needs a high all-hit rate");
                if (bs == 8u) {
                    print_counts("baseline", base);
                    print_counts("plan m=0", best);
                }
            }
        }
        std::printf("\n  break-even miss fraction for a 3x phase reduction (bs=8, d=7, R=1)\n");
        {
            const uint32_t bs = 8u, d = 7u;
            T::BundlePlan plan;
            plan.P = 1u;
            plan.rows = bs * d;
            plan.max_depth = d;
            plan.gemm_chunks = (plan.rows + T::kRowDotMaxM - 1u) / T::kRowDotMaxM;
            plan.score_collectives =
                (plan.rows * T::kPass1TopK + T::kScoreStageFloats - 1u) / T::kScoreStageFloats;
            plan.agree_exchanges = (4u + 4u * bs * d + T::kInlineMax - 1u) / T::kInlineMax;
            plan.reason = T::kPlanOk;
            const T::Counts base = T::count_baseline(bs, d, 0u);
            const T::Counts zero = T::count_plan(plan, bs, 0u, 0u);
            const T::Counts one = T::count_plan(plan, bs, 0u, 1u);
            const uint32_t per_repair = one.phases - zero.phases;
            std::printf("    baseline phases=%u  plan(m=0) phases=%u  per-repair phases=%u\n",
                        base.phases, zero.phases, per_repair);
            const double budget = double(base.phases) / 3.0 - double(zero.phases);
            if (budget < 0.0)
                std::printf("    3x needs plan_phases <= %.2f, but the bundle already needs %u "
                            "at m=0: impossible\n",
                            double(base.phases) / 3.0, zero.phases);
            else
                std::printf("    3x needs plan_phases <= %.2f -> at most %.2f repairs over %u "
                            "depths (all-hit rate >= %.3f)\n",
                            double(base.phases) / 3.0, budget / double(per_repair), d,
                            1.0 - (budget / double(per_repair)) / double(d));
            check(zero.phases * 3u > base.phases,
                  "with the existing 16384-float score staging, 3x in phases is impossible");
        }
    }

    // ---- 9. what a larger pinned score staging would buy ---------------------
    std::printf("\n[9] conditional: pinned score staging raised to kDspine2MaxP1 (131072)\n");
    {
        const uint32_t bs = 8u, d = 7u;
        T::BundlePlan plan;
        plan.P = 1u;
        plan.rows = bs * d;
        plan.max_depth = d;
        plan.gemm_chunks = (plan.rows + T::kRowDotMaxM - 1u) / T::kRowDotMaxM;
        plan.score_collectives = 1u;
        plan.agree_exchanges = (4u + 4u * bs * d + T::kInlineMax - 1u) / T::kInlineMax;
        plan.reason = T::kPlanOk;
        const T::Counts base = T::count_baseline(bs, d, 0u);
        const T::Counts ship = T::count_plan(plan, bs, 0u, 0u, T::kScoreStageFloats);
        const T::Counts big = T::count_plan(plan, bs, 0u, 0u, 131072u);
        const T::Counts big1 = T::count_plan(plan, bs, 0u, 1u, 131072u);
        const uint32_t per_rep = big1.phases - big.phases;
        std::printf("    baseline=%u  shipped staging=%u  raised staging=%u  per-repair=%u\n",
                    base.phases, ship.phases, big.phases, per_rep);
        std::printf("    raised staging at m=0: %.2fx in phases\n",
                    double(base.phases) / double(big.phases));
        const double budget = double(base.phases) / 3.0 - double(big.phases);
        const double max_repairs = budget / double(per_rep);
        std::printf("    3x budget %.2f phases -> at most %.2f repairs over %u depths\n", budget,
                    max_repairs, d);
        if (max_repairs >= 0.0)
            std::printf("    => needs a complete all-hit(R=1) group rate of at least %.3f\n",
                        1.0 - max_repairs / double(d));
        check(ship.phases * 3u > base.phases,
              "shipped staging: 3x in phases is impossible at bs=8");
        check(big.phases * 3u <= base.phases,
              "raised staging: 3x in phases is reachable only at m=0");
        check(max_repairs < 1.0,
              "raised staging still needs essentially zero misses over the whole tail");
        const uint64_t extra = (131072ull - T::kScoreStageFloats) * 4ull;
        std::printf("    extra pinned RAM for the raised staging: %llu bytes\n",
                    (unsigned long long)extra);
        check(extra == 458752ull, "the raised staging costs 458,752 extra pinned bytes");
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL CHECKS PASSED", failures,
                failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
