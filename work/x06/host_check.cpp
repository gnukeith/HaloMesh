/* host_check.cpp - CPU-only check of the A81 reject-lane shadow.
 *
 * Build:  g++ -std=c++20 -O2 -Wall -Wextra -o host_check host_check.cpp
 * Needs:  reject_lane.hpp only. No HIP, no v8 tree, no model, no network.
 *
 * Every control is written so it fails if its guard is removed. run.sh rebuilds
 * this file with HM_A81_MUTANT bits set and requires the matching control to fail.
 */
#include "reject_lane.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hm_a81;

static int g_fail = 0;
static void report(const char *name, bool ok, const std::string &detail = "") {
    std::printf("CONTROL %-32s %-4s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) ++g_fail;
}

/* ------------------------------------------------------------------ S1 ---- */
/* Independent restatement of v8 greedy_commit_count (runtime_internal.hpp:1664). */
static uint32_t ref_commit(const uint32_t *t, const uint32_t *d, uint32_t rows,
                           uint32_t rem, uint32_t eos) {
    const uint32_t n = rows < rem ? rows : rem;
    uint32_t fm = rows, fe = rows;
    for (uint32_t i = 0; i + 1 < rows; ++i)
        if (t[i] != d[i]) { fm = i; break; }
    if (eos)
        for (uint32_t i = 0; i < n; ++i)
            if (t[i] == eos) { fe = i; break; }
    const uint32_t stop = fm < fe ? fm : fe;
    return stop >= n ? n : stop + 1u;
}

static void s1_commit_count() {
    const uint32_t alpha[4] = {0u, 1u, 2u, 5u};
    uint64_t checked = 0, bad = 0;
    for (uint32_t rows = 1; rows <= 4; ++rows) {
        uint32_t total = 1;
        for (uint32_t i = 0; i < rows; ++i) total *= 4u;
        for (uint32_t ti = 0; ti < total; ++ti) {
            uint32_t t[4];
            for (uint32_t i = 0; i < rows; ++i) t[i] = alpha[(ti >> (2 * i)) & 3u];
            for (uint32_t di = 0; di < total; ++di) {
                uint32_t d[4];
                for (uint32_t i = 0; i < rows; ++i) d[i] = alpha[(di >> (2 * i)) & 3u];
                for (uint32_t rem = 0; rem <= 5; ++rem)
                    for (uint32_t eos : {0u, 5u}) {
                        ++checked;
                        if (greedy_commit_count(t, d, rows, rem, eos) !=
                            ref_commit(t, d, rows, rem, eos)) ++bad;
                    }
            }
        }
    }
    /* Randomised larger shapes, including rows above one inline-pick chunk. */
    uint32_t x = 0x1234567u;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
    for (int it = 0; it < 200000; ++it) {
        const uint32_t rows = 1u + rnd() % 70u;
        const uint32_t rem = rnd() % 80u;
        const uint32_t eos = (rnd() & 1u) ? 1u + rnd() % 8u : 0u;
        uint32_t t[80], d[80];
        for (uint32_t i = 0; i < rows; ++i) { t[i] = rnd() % 8u; d[i] = rnd() % 8u; }
        ++checked;
        if (greedy_commit_count(t, d, rows, rem, eos) != ref_commit(t, d, rows, rem, eos)) ++bad;
    }
    report("s1_commit_count_exact", bad == 0,
           "checked=" + std::to_string(checked) + " mismatches=" + std::to_string(bad));
}

/* ------------------------------------------------------------------ S2 ---- */
static void s2_exchanged_rows() {
    struct Row { bool multi; uint32_t rows, limit, accepted, want; };
    const Row table[] = {
        {true, 6, 6, 1, 6},     /* multi exchanges every head row */
        {true, 24, 24, 10, 24},
        {false, 6, 6, 1, 6},    /* V<=16: one chunk, all exchanged */
        {false, 24, 24, 10, 16},/* stop in chunk 0 -> chunk 0 only */
        {false, 24, 24, 17, 24},/* stop in chunk 1 -> chunks 0 and 1 */
        {false, 40, 40, 4, 16},
        {false, 40, 40, 20, 32},
        {false, 40, 40, 40, 40},/* no stop: everything up to limit */
        {false, 40, 12, 12, 12},/* remaining truncation caps the loop */
        {false, 40, 12, 5, 12},
    };
    uint32_t bad = 0;
    for (const auto &r : table)
        if (exchanged_rows(r.multi, r.rows, r.limit, r.accepted) != r.want) ++bad;
    report("s2_exchanged_rows_rule", bad == 0, "rows=" + std::to_string(bad) + " wrong");
}

/* ------------------------------------------------------------------ S3 ---- */
static void s3_zero_opportunity() {
    uint32_t bad = 0;
    Lane lane;
    Offer off;
    /* all drafts accepted */
    {
        const uint32_t t[6] = {10, 11, 12, 13, 14, 15};
        const uint32_t d[5] = {11, 12, 13, 14, 15};
        if (gather(true, true, true, t, d, 6, 6, 6, nullptr, 0, 0, 0, 0, lane) !=
            GatherStatus::NoDiscard) ++bad;
        if (lane.count || lane.total) ++bad;
        if (freeze(Policy::Chain, lane, 1, 0, 1, 6, 15, off)) ++bad;
    }
    /* V == 1, no drafts at all */
    {
        const uint32_t t[1] = {9};
        const uint32_t d0[1] = {0};
        if (gather(true, true, false, t, d0, 1, 1, 1, nullptr, 0, 0, 0, 0, lane) !=
            GatherStatus::NoDiscard) ++bad;
    }
    /* remaining truncation: every discarded row is past the exchanged limit */
    {
        const uint32_t t[6] = {10, 11, 12, 13, 14, 15};
        const uint32_t d[5] = {11, 12, 13, 14, 15};
        const auto st = gather(true, true, false, t, d, 6, 2, 2, nullptr, 0, 0, 0, 0, lane);
        if (st != GatherStatus::Ok) ++bad;
        if (lane.total != 4u) ++bad;
        for (uint32_t i = 0; i < lane.count; ++i)
            if (lane.avail[i]) ++bad;             /* nothing was exchanged */
        if (freeze(Policy::Chain, lane, 1, 0, 1, 2, 11, off)) ++bad;
        if (freeze(Policy::Aligned, lane, 1, 0, 1, 2, 11, off)) ++bad;
    }
    /* sampled and non-speculative steps are refused, never degraded */
    {
        const uint32_t t[6] = {10, 11, 12, 13, 14, 15};
        const uint32_t d[5] = {99, 12, 13, 14, 15};
        if (gather(false, true, true, t, d, 6, 6, 1, nullptr, 0, 0, 0, 0, lane) !=
            GatherStatus::UnsupportedMode) ++bad;
        if (gather(true, false, true, t, d, 6, 6, 1, nullptr, 0, 0, 0, 0, lane) !=
            GatherStatus::UnsupportedMode) ++bad;
    }
    report("s3_zero_opportunity", bad == 0, "violations=" + std::to_string(bad));
}

/* ------------------------------------------------------------------ S4 ---- */
static void s4_occluded_outputs() {
    /* V=24, stop at row 9 -> accepted=10, exchanged=16 in single-slot mode.
     * Recorded lane rows 10..17: rows 10..15 exchanged, rows 16..17 occluded. */
    uint32_t t[24], d[23];
    for (uint32_t i = 0; i < 24; ++i) t[i] = 100u + i;
    for (uint32_t i = 0; i < 23; ++i) d[i] = t[i] == 109u ? 999u : t[i];  /* mismatch at row 9 */
    d[12] = t[9];                                    /* let chain start from the anchor */
    Lane lane;
    Offer off;
    uint32_t bad = 0;
    if (gather(true, true, false, t, d, 24, 24, 10, nullptr, 0, 0, 0, 0, lane) !=
        GatherStatus::Ok) { report("s4_occluded_outputs", false, "gather refused"); return; }
    if (lane.count != 8u || lane.total != 14u || !lane.truncated) ++bad;
    for (uint32_t i = 0; i < 6; ++i) if (!lane.avail[i]) ++bad;
    for (uint32_t i = 6; i < 8; ++i) if (lane.avail[i]) ++bad;

    if (!freeze(Policy::Aligned, lane, 1, 0, 1, 10, t[9], off)) ++bad;
    if (off.width != 6u) ++bad;                       /* stops at the first occluded row */
    for (uint32_t i = 0; i < off.width; ++i)
        if (off.tokens[i] != lane.pick[i]) ++bad;
    if (off.width >= 7u && off.tokens[6] == lane.pick[6]) ++bad; /* occluded pick leaked */

    if (!freeze(Policy::Chain, lane, 1, 0, 1, 10, t[9], off)) ++bad;
    for (uint32_t i = 0; i < off.width; ++i) {
        bool from_avail = false;
        for (uint32_t j = 0; j < lane.count; ++j)
            if (lane.avail[j] && lane.pick[j] == off.tokens[i]) from_avail = true;
        if (!from_avail) ++bad;
    }
    report("s4_occluded_outputs", bad == 0,
           "aligned_width=" + std::to_string(off.width) + " violations=" + std::to_string(bad));
}

/* ------------------------------------------------------------------ S5 ---- */
static void s5_stale_and_recycling() {
    uint32_t t[6] = {10, 11, 12, 13, 14, 15};
    uint32_t d[5] = {99, 12, 13, 14, 15};
    Lane lane;
    Offer off;
    uint32_t bad = 0;
    if (gather(true, true, true, t, d, 6, 6, 1, nullptr, 0, 0, 0, 0, lane) != GatherStatus::Ok) {
        report("s5_stale_and_recycling", false, "gather refused");
        return;
    }
    if (!freeze(Policy::Aligned, lane, 7u, 2, 100u, 512u, t[0], off)) ++bad;
    const Offer frozen = off;
    /* lane mutated after the freeze: the offer must be an independent copy */
    lane.pick[0] = 4242u;
    if (off.tokens[0] != frozen.tokens[0]) ++bad;

    Score s;
    /* position moved (rewind / rollback / extra commit) */
    if (score(frozen, true, true, 7u, 2, 513u, t[0], t, d, 6, 6, 0, s) != ScoreStatus::Stale) ++bad;
    /* different request: no cross-request disclosure */
    if (score(frozen, true, true, 8u, 2, 512u, t[0], t, d, 6, 6, 0, s) != ScoreStatus::Stale) ++bad;
    /* slot recycled onto another sequence */
    if (score(frozen, true, true, 7u, 3, 512u, t[0], t, d, 6, 6, 0, s) != ScoreStatus::Stale) ++bad;
    /* anchor moved */
    if (score(frozen, true, true, 7u, 2, 512u, 77u, t, d, 6, 6, 0, s) != ScoreStatus::Stale) ++bad;
    /* mode changed under the offer */
    if (score(frozen, false, true, 7u, 2, 512u, t[0], t, d, 6, 6, 0, s) !=
        ScoreStatus::UnsupportedMode) ++bad;
    /* the matching generation scores */
    if (score(frozen, true, true, 7u, 2, 512u, t[0], t, d, 6, 6, 0, s) != ScoreStatus::Ok) ++bad;
    if (!s.scored) ++bad;

    /* row recycling in a reused picks buffer: head rows must belong to this slot */
    uint32_t src[6] = {40, 41, 42, 43, 44, 45};   /* a different slot's rows */
    if (gather(true, true, true, t, d, 6, 6, 1, src, 6, 0, 0, 0, lane) !=
        GatherStatus::BadGeometry) ++bad;
    uint32_t good[6] = {0, 1, 2, 3, 4, 5};
    if (gather(true, true, true, t, d, 6, 6, 1, good, 6, 0, 0, 0, lane) !=
        GatherStatus::Ok) ++bad;
    report("s5_stale_and_recycling", bad == 0, "violations=" + std::to_string(bad));
}

/* ------------------------------------------------------------------ S6 ---- */
/* Twins: identical observations at correction, different hidden continuations. */
static void s6_prefix_sensitivity() {
    uint32_t t[6] = {10, 11, 12, 13, 14, 15};
    uint32_t d[5] = {99, 12, 13, 14, 15};
    Lane lane;
    Offer a, b;
    uint32_t bad = 0;
    if (gather(true, true, true, t, d, 6, 6, 1, nullptr, 0, 0, 0, 0, lane) != GatherStatus::Ok) {
        report("s6_prefix_sensitivity", false, "gather refused");
        return;
    }
    /* Same lane, same anchor, same position: the offer cannot differ. */
    freeze(Policy::Aligned, lane, 1, 0, 1, 1, t[0], a);
    freeze(Policy::Aligned, lane, 1, 0, 1, 1, t[0], b);
    if (a.width != b.width || std::memcmp(a.tokens, b.tokens, sizeof(a.tokens))) ++bad;

    /* World A continues along the rejected branch; world B does not. Row 0 of the
     * next step is conditioned on the anchor alone, so it is exact for the shadow
     * and is where the two futures first differ. */
    uint32_t ta[6] = {11, 12, 13, 14, 15, 16};
    uint32_t da[5] = {12, 13, 14, 15, 16};
    uint32_t tb[6] = {51, 52, 53, 54, 55, 56};
    uint32_t db[5] = {12, 13, 14, 15, 16};
    Score sa, sb;
    if (score(a, true, true, 1, 0, 1, t[0], ta, da, 6, 6, 0, sa) != ScoreStatus::Ok) ++bad;
    if (score(a, true, true, 1, 0, 1, t[0], tb, db, 6, 6, 0, sb) != ScoreStatus::Ok) ++bad;
    /* identical offers, different outcomes: the freeze carries no future information */
    if (sa.matched == sb.matched && sa.missed == sb.missed) ++bad;
    if (sb.missed == 0u) ++bad;
    /* the Aligned policy must be marked as a wrong-context measurement */
    if (!a.wrong_context) ++bad;
    report("s6_prefix_sensitivity", bad == 0,
           "A(matched=" + std::to_string(sa.matched) + ",missed=" + std::to_string(sa.missed) +
           ") B(matched=" + std::to_string(sb.matched) + ",missed=" + std::to_string(sb.missed) + ")");
}

/* ------------------------------------------------------------------ S7 ---- */
struct Model {
    uint32_t V = 64;
    int mode = 0;
    static uint32_t mix(uint32_t v) {
        v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
        return v;
    }
    static uint32_t succ(uint32_t t, uint32_t n) { return (7u * t + 1u) % n; }
    static uint32_t pred(uint32_t t, uint32_t n) { return (((t + n - 1u) % n) * 55u) % n; }
    uint32_t next(const std::vector<uint32_t> &c) const {
        const uint32_t last = c.back();
        const size_t n = c.size();
        switch (mode) {
        case 0: return mix(last ^ uint32_t(n * 2654435761u)) % V;      /* unstructured */
        case 1: return succ(last, V);                                  /* orbit, repetitive */
        case 2: {                                                      /* hidden prefix mode */
            const uint32_t bit = n >= 8 ? ((c[0] ^ c[n / 2]) & 1u) : 0u;
            return (succ(last, V) + bit) % V;
        }
        case 3: return (n % 4) == 0 ? mix(last) % 4u : last;          /* structured fields */
        default: return (n % 2) ? succ(last, V) : pred(last, V);       /* alternating poison */
        }
    }
};

/* Learned 2-gram drafter: the v8 suffix proposer in miniature. Sees committed
 * history only, never the target. */
struct Drafter {
    std::unordered_map<uint64_t, uint32_t> gram;
    uint32_t fallback = 7u;
    static uint64_t key(uint32_t a, uint32_t b) { return (uint64_t(a) << 32) | b; }
    void learn(const std::vector<uint32_t> &c) {
        for (size_t i = 2; i < c.size(); ++i) gram[key(c[i - 2], c[i - 1])] = c[i];
    }
    uint32_t propose(const std::vector<uint32_t> &branch) const {
        if (branch.size() >= 2) {
            auto it = gram.find(key(branch[branch.size() - 2], branch[branch.size() - 1]));
            if (it != gram.end()) return it->second;
        }
        return fallback;
    }
};

struct SimResult {
    std::vector<uint32_t> stream;
    Counters c;
    uint64_t steps = 0, traversals_avoided = 0;
    uint64_t committed = 0;
    uint32_t max_would = 0;
    uint32_t max_rows = 0;
};

static SimResult run_sim(int mode, uint32_t K, uint32_t max_tokens, Policy policy,
                         bool promote, bool multi, uint32_t seed) {
    Model M;
    M.mode = mode;
    Drafter D;
    SimResult R;
    std::vector<uint32_t> committed;
    for (uint32_t i = 0; i < 4; ++i) committed.push_back(Model::mix(seed + i) % M.V);
    D.learn(committed);
    uint32_t processed = uint32_t(committed.size());
    uint64_t step = 0;
    Offer pending;
    bool have = false;
    std::vector<uint32_t> branch, target, drafts;
    while (R.stream.size() < max_tokens) {
        ++step;
        const uint32_t remaining = max_tokens - uint32_t(R.stream.size());
        const uint32_t V = std::min(K + 1u, remaining);
        if (!V) break;
        const uint32_t anchor = committed.back();
        const uint32_t block = V - 1u;

        drafts.assign(block, 0u);
        branch = committed;
        /* Promotion replaces the drafter only when the frozen offer covers the whole
         * block; a partial offer would still pay the drafter traversal, so it is not
         * a saving and is not used. */
        const bool cover = promote && have && block && pending.width >= block;
        const uint32_t shadow_w = cover ? block : 0u;
        for (uint32_t i = 0; i < block; ++i) {
            const uint32_t tok = i < shadow_w ? pending.tokens[i] : D.propose(branch);
            branch.push_back(tok);
            drafts[i] = tok;
        }
        if (cover) ++R.traversals_avoided;

        target.assign(V, 0u);
        branch = committed;
        for (uint32_t r = 0; r < V; ++r) {
            target[r] = M.next(branch);
            if (r + 1u < V) branch.push_back(drafts[r]);
        }
        const uint32_t accepted = greedy_commit_count(target.data(), drafts.data(), V, remaining, 0u);

        if (have && !promote) {
            Score s;
            const auto st = score(pending, true, true, 1u, 0, processed, anchor,
                                  target.data(), drafts.data(), V, remaining, 0u, s);
            if (st == ScoreStatus::Ok) {
                R.c.add(s);
                if (s.would_commit > R.max_would) R.max_would = s.would_commit;
                if (V > R.max_rows) R.max_rows = V;
            } else {
                ++R.c.stale_drops;
            }
        }

        Lane lane;
        uint32_t src[64];
        for (uint32_t j = 0; j < V && j < 64u; ++j) src[j] = j;
        const auto gs = gather(true, true, multi, target.data(), drafts.data(), V, remaining,
                               accepted, V <= 64u ? src : nullptr, V, 0u, 0u, 0u, lane);
        switch (gs) {
        case GatherStatus::Ok: R.c.add(lane); break;
        case GatherStatus::UnsupportedMode: ++R.c.unsupported; break;
        case GatherStatus::BadGeometry: ++R.c.bad_geometry; break;
        case GatherStatus::NoDiscard: ++R.c.no_discard; break;
        case GatherStatus::BadToken: ++R.c.bad_token; break;
        }
        clear(pending);
        have = false;
        if (gs == GatherStatus::Ok) {
            if (freeze(policy, lane, 1u, 0, step, processed + accepted, target[accepted - 1u], pending)) {
                have = true;
                ++R.c.offers;
                if (policy == Policy::Chain) ++R.c.chain_offers; else ++R.c.aligned_offers;
            }
        }
        for (uint32_t i = 0; i < accepted; ++i) {
            committed.push_back(target[i]);
            R.stream.push_back(target[i]);
        }
        processed += accepted;
        D.learn(committed);
        R.committed += accepted;
        ++R.steps;
    }
    return R;
}

static void s7_parity_and_no_promotion() {
    uint32_t bad = 0;
    const int modes[] = {0, 1, 2, 3, 4};
    const uint32_t ks[] = {1u, 3u, 5u, 8u, 20u};
    for (int mode : modes)
        for (uint32_t K : ks)
            for (bool multi : {false, true}) {
                const auto base = run_sim(mode, K, 512u, Policy::None, false, multi, 11u);
                const auto shadow = run_sim(mode, K, 512u, Policy::Aligned, false, multi, 11u);
                const auto chain = run_sim(mode, K, 512u, Policy::Chain, false, multi, 11u);
                if (base.stream != shadow.stream) ++bad;
                if (base.stream != chain.stream) ++bad;
                if (base.committed != shadow.committed) ++bad;
            }
    report("s7_parity_and_no_promotion", bad == 0,
           "shadowed streams differ from baseline in " + std::to_string(bad) + " cases");
}

static void s8_no_shadow_token_is_committed() {
    /* Every committed token must come from a target row the target evaluated. */
    uint32_t bad = 0;
    for (int mode : {0, 1, 2, 3, 4}) {
        const auto base = run_sim(mode, 5u, 256u, Policy::None, false, false, 3u);
        const auto sh = run_sim(mode, 5u, 256u, Policy::Aligned, false, false, 3u);
        if (base.stream != sh.stream) ++bad;
        if (sh.stream.size() != 256u) ++bad;
    }
    report("s8_no_shadow_token_is_committed", bad == 0, "violations=" + std::to_string(bad));
}

/* ------------------------------------------------------------------ S9 ---- */
static void s9_opportunity() {
    static const char *names[5] = {"unstructured", "orbit_repetitive", "hidden_prefix_mode",
                                   "structured_fields", "alternating_poison"};
    const uint32_t N = 2048u;
    std::printf("\n== S9a shadow accounting, per scored step (Aligned, multi-slot, V<=16 all exchanged)\n");
    std::printf("%-20s %3s %7s %7s %8s %8s %8s %8s %8s %8s %7s\n", "stream", "K", "steps",
                "scored", "edges/st", "avail/st", "matched", "missed", "base/st", "would/st",
                "w/b");
    for (int mode = 0; mode < 5; ++mode)
        for (uint32_t K : {3u, 5u, 8u}) {
            const auto r = run_sim(mode, K, N, Policy::Aligned, false, true, 5u);
            const double sc = r.c.scored ? double(r.c.scored) : 1.0;
            const double w = r.c.scored ? double(r.c.would_commit) / sc : 0.0;
            const double b = r.c.scored ? double(r.c.baseline_commit) / sc : 0.0;
            std::printf("%-20s %3u %7llu %7llu %8.2f %8.2f %8llu %8llu %8.2f %8.2f %7.3f\n",
                        names[mode], K, (unsigned long long)r.steps,
                        (unsigned long long)r.c.scored,
                        double(r.c.lane_edges) / double(r.steps ? r.steps : 1),
                        double(r.c.lane_available) / double(r.steps ? r.steps : 1),
                        (unsigned long long)r.c.matched, (unsigned long long)r.c.missed, b, w,
                        b > 0 ? w / b : 0.0);
        }

    std::printf("\n== S9b Chain: offers need the anchor to appear among discarded inputs\n");
    std::printf("%-20s %3s %7s %9s %12s %12s\n", "stream", "K", "offers", "steps",
                "offers/step", "at V=129280");
    for (int mode = 0; mode < 5; ++mode)
        for (uint32_t K : {3u, 5u, 8u}) {
            const auto r = run_sim(mode, K, N, Policy::Chain, false, true, 5u);
            const double per = double(r.c.chain_offers) / double(r.steps ? r.steps : 1);
            std::printf("%-20s %3u %7llu %9llu %12.5f %12.3g\n", names[mode], K,
                        (unsigned long long)r.c.chain_offers, (unsigned long long)r.steps, per,
                        per * 64.0 / 129280.0);
        }
    std::printf("   (column 'at V=129280' rescales the simulated V=64 key-collision rate by 64/129280;\n"
                "    it is a key-space argument, not a measurement of live acceptance)\n");

    std::printf("\n== S9c promotion only when the offer covers the whole block\n");
    std::printf("%-20s %3s %8s %8s %10s %10s %10s %12s %12s\n", "stream", "K", "base_st",
                "promo_st", "base_tok/st", "promo_tok/st", "avoided", "D/T breakeven",
                "D/T for 3x");
    for (int mode = 0; mode < 5; ++mode)
        for (uint32_t K : {3u, 5u, 8u}) {
            const auto base = run_sim(mode, K, N, Policy::None, false, true, 5u);
            const auto promo = run_sim(mode, K, N, Policy::Aligned, true, true, 5u);
            const double ad = double(N) / double(base.steps ? base.steps : 1);
            const double al = double(N) / double(promo.steps ? promo.steps : 1);
            const double ratio = ad > 0 ? al / ad : 0.0;
            /* speedup = ratio * (1 + D/T); break-even at ratio*(1+D/T) = 1 */
            const double be = ratio > 0 ? 1.0 / ratio - 1.0 : 0.0;
            const double x3 = ratio > 0 ? 3.0 / ratio - 1.0 : 0.0;
            std::printf("%-20s %3u %8llu %8llu %10.3f %10.3f %10llu %12.3f %12.3f\n",
                        names[mode], K, (unsigned long long)base.steps,
                        (unsigned long long)promo.steps, ad, al,
                        (unsigned long long)promo.traversals_avoided, be, x3);
        }
    std::printf("   speedup = (a_lane/a_draft) * (1 + D/T); D = one drafter traversal, T = one target verify.\n"
                "   D/T is not measured here. Values above are the D/T each row would need.\n");
}

int main() {
    std::printf("MUTANT=%d\n", HM_A81_MUTANT);
    s1_commit_count();
    s2_exchanged_rows();
    s3_zero_opportunity();
    s4_occluded_outputs();
    s5_stale_and_recycling();
    s6_prefix_sensitivity();
    s7_parity_and_no_promotion();
    s8_no_shadow_token_is_committed();
    if (HM_A81_MUTANT == 0) s9_opportunity();
    std::printf("\nRESULT: %s (%d failing controls)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}