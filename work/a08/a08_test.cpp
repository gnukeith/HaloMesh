#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

// Native host sampling helpers, compiled unmodified from the pinned tree.
#include "math.cpp"
using namespace hmrt;

#include "a08_compact.hpp"
#include "mixers.inc"  // native target mixer (forward.cpp) + draft mixer (spec.cpp)

namespace {

using Row = std::vector<float>;
using Prob = std::vector<double>;
using Tokens = std::vector<uint32_t>;

void check(bool ok, const char *what);

struct Stats {
    long rows = 0, compact = 0, ineligible = 0, exception = 0, invalid_q = 0;
    long cycles = 0, rejected[8] = {0}, bonus = 0;
    uint64_t bytes = 0, baseline = 0;
} st;

struct SparseQ {
    uint32_t count = 0;
    Tokens ids;
    Prob probs;
};
struct Seq {
    uint32_t seq_id = 3, emitted = 9;
    Prob pending_q_probs;
    std::vector<SparseQ> pending_q_sparse;
};
struct Plan {
    uint64_t step_id = 17;
};

a08::RowParams rp_of(const SampleParams &sp) { return {sp.temperature, sp.top_k, sp.top_p}; }

// ---------------------------------------------------------------------------
// Row level: native full-row reference against the compact candidate.
// ---------------------------------------------------------------------------
struct RowOut {
    Prob probs;
    uint32_t direct = 0;
    uint64_t state = 0;
    bool compact = false;
    uint16_t flags = 0;
};

void row_native(const Row &row, const a08::RowParams &rp, uint64_t seed, RowOut &o) {
    Rng rng(filtered_rng(seed, 17, 3, 9));
    build_distribution(row.data(), int(row.size()), rp.temperature, rp.top_k, rp.top_p, o.probs);
    o.direct = sample_logits(row.data(), int(row.size()), rp.temperature, rp.top_k, rp.top_p, rng);
    o.state = rng.state;
    o.compact = false;
}

// Simulates the three shards an owner would receive as compact records. The
// full row exists only because this harness materialises it; the real
// integration hands each rank its own shard pointer.
bool compact_union(const float *full, int n, const a08::RowParams &rp, a08::Row &out) {
    const a08::Geometry g = a08::geometry(n, n < 32 || n % 32);
    if (!a08::eligible(rp, g)) return false;
    const size_t stride = a08::stride_bytes(rp, g);
    std::vector<uint8_t> wire[3];
    const uint32_t tag = a08::row_tag(17, 0);
    for (int r = 0; r < 3; ++r) {
        uint16_t flags = 0;
        a08::pack_local(full + g.off[r], g.width[r], rp, stride, wire[r], &flags);
        std::memcpy(&wire[r][4], &tag, 4);
        if (n == 129280) {
            st.bytes += 2ull * stride;  // every sender writes both peers
            st.baseline += 2ull * 4ull * uint64_t(g.width[r]);
        }
    }
    if (!a08::assemble(wire, g, rp, tag, out)) {
        std::printf("FAILED: malformed compact packet\n");
        std::abort();
    }
    return true;
}

// The single integration point of the candidate: where the native code calls
// build_distribution over a gathered row, run the compact exchange and fall
// back to the unchanged native path whenever the row is not eligible.
void a08_build(const float *raw, int n, const SampleParams &sp, Prob &probs) {
    const a08::RowParams rp = rp_of(sp);
    a08::Row row;
    if (!compact_union(raw, n, rp, row)) {
        ++st.ineligible;
        build_distribution(raw, n, sp.temperature, sp.top_k, sp.top_p, probs);
        return;
    }
    if (row.mode != a08::Mode::Compact) {
        ++st.exception;  // collective exception: the original path runs
        build_distribution(raw, n, sp.temperature, sp.top_k, sp.top_p, probs);
        return;
    }
    ++st.compact;
    a08::build_compact(rp, row, n, probs);
}

void row_compact(const Row &full, const a08::RowParams &rp, uint64_t seed, RowOut &o) {
    Rng rng(filtered_rng(seed, 17, 3, 9));
    a08::Row row;
    if (!compact_union(full.data(), int(full.size()), rp, row)) {
        ++st.ineligible;
        row_native(full, rp, seed, o);
        return;
    }
    if (row.mode != a08::Mode::Compact) {
        ++st.exception;
        o.flags = row.flags;
        row_native(full, rp, seed, o);
        return;
    }
    ++st.compact;
    o.compact = true;
    a08::build_compact(rp, row, int(full.size()), o.probs);
    o.direct = a08::sample_compact(rp, row, rng, nullptr);
    o.state = rng.state;
}

bool same(const RowOut &a, const RowOut &b, size_t n) {
    return a.direct == b.direct && a.state == b.state && a.probs.size() == b.probs.size() &&
           !std::memcmp(a.probs.data(), b.probs.data(), n * sizeof(double));
}

long row_checks = 0;
void compare_row(const Row &row, const a08::RowParams &rp, uint64_t seed = 0) {
    RowOut a, b;
    row_native(row, rp, seed, a);
    row_compact(row, rp, seed, b);
    ++st.rows;
    ++row_checks;
    if (same(a, b, row.size())) return;
    std::printf("ROW MISMATCH n=%zu T=%g k=%u p=%g seed=%llu direct %u/%u compact=%d\n",
                row.size(), double(rp.temperature), rp.top_k, double(rp.top_p),
                (unsigned long long)seed, a.direct, b.direct, int(b.compact));
    for (size_t i = 0; i < row.size(); ++i)
        if (std::memcmp(&a.probs[i], &b.probs[i], 8)) {
            std::printf("  first differing id=%zu native=%a compact=%a\n", i, a.probs[i], b.probs[i]);
            break;
        }
    std::fflush(stdout);
    std::abort();
}

// ---------------------------------------------------------------------------
// Full cycle: verbatim native verification lambda and commit loop.
// ---------------------------------------------------------------------------
hm_engine_status_t cycle_native(const Row &batch, const Tokens &drafts, Seq *s,
                                const SampleParams &sp, uint32_t remaining, int vocab,
                                Tokens &out_tokens) {
    Plan plan;
    const uint32_t count = uint32_t(drafts.size()) + 1u, r0 = 0, g = count;
    const int kVocab = vocab;  // shadow for the small harness vocabularies
    Prob p_probs;
    Prob residual(static_cast<size_t>(vocab));
    Tokens emitted_tokens;
    bool stop = false;
    hm_engine_status_t st = HM_ENGINE_OK;
    (void)stop;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "verify.inc"
#include "commit.inc"
#pragma GCC diagnostic pop
    out_tokens = emitted_tokens;
    return HM_ENGINE_OK;
}

hm_engine_status_t cycle_compact(const Row &batch, const Tokens &drafts, Seq *s,
                                 const SampleParams &sp, uint32_t remaining, int vocab,
                                 Tokens &out_tokens) {
    Plan plan;
    const uint32_t count = uint32_t(drafts.size()) + 1u, r0 = 0, g = count;
    const int kVocab = vocab;
    Prob p_probs;
    Prob residual(static_cast<size_t>(vocab));
    Tokens emitted_tokens;
    bool stop = false;
    hm_engine_status_t st = HM_ENGINE_OK;
    (void)stop;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "verify_compact.inc"
#include "commit.inc"
#pragma GCC diagnostic pop
    out_tokens = emitted_tokens;
    return HM_ENGINE_OK;
}

}  // namespace

// Verbatim native draft draw (spec.cpp:645-649), bound to one row.
namespace propose {
using namespace hmrt;
uint32_t draft_native(const float *raw, int n, const SampleParams &dp, uint64_t step_id,
                      uint32_t depth, Seq &seq, uint64_t *state) {
    const int kVocab = n;
    const uint32_t i = 0, base = 0;
    Tokens picks(1);
    Prob prob;
#include "draft.inc"
    *state = rng.state;
    return picks[0];
}
uint32_t draft_compact(const float *raw, int n, const SampleParams &dp, uint64_t step_id,
                       uint32_t depth, Seq &seq, uint64_t *state) {
    const int kVocab = n;
    const uint32_t i = 0, base = 0;
    Tokens picks(1);
    Prob prob;
#include "draft_compact.inc"
    *state = rng.state;
    return picks[0];
}
}  // namespace propose

namespace {

void check(bool ok, const char *what) {
    if (ok) return;
    std::printf("FAILED: %s\n", what);
    std::fflush(stdout);
    std::abort();
}

std::vector<Row> words(int n, const Row &alphabet) {
    std::vector<Row> rows(1);
    for (int i = 0; i < n; ++i) {
        std::vector<Row> next;
        for (const Row &row : rows)
            for (float v : alphabet) {
                Row z = row;
                z.push_back(v);
                next.push_back(z);
            }
        rows.swap(next);
    }
    return rows;
}

// Exhaustive small rows. The row-split geometry is a harness layout: the engine
// cannot shard a vocabulary below 32 columns.
void suite_small() {
    for (const Row &x : words(6, {-1000.f, -19.f, -1.f, 0.f}))
        for (float T : {1e-8f, 1.f, 2.f})
            for (uint32_t k : {1u, 2u, 3u, 5u})
                for (float p : {0.f, 0.5f, 0.95f, std::nextafter(1.f, 0.f)})
                    for (uint64_t seed : {0ull, 13ull}) compare_row(x, {T, k, p}, seed);
}

// Signed zero and duplicate logits, including tie groups that straddle a shard
// boundary and a tie group larger than k inside one shard.
void suite_zeros() {
    for (const Row &x : words(6, {-0.0f, 0.0f, -1.f, -19.f}))
        for (uint32_t k : {1u, 2u, 3u, 5u})
            for (float p : {0.f, 0.95f}) compare_row(x, {1.f, k, p}, 7);
    for (int n : {9, 12, 96, 128, 192}) {
        Row x(size_t(n), -30.f);
        x[0] = -0.0f;
        x[1] = 0.0f;
        x[2] = -0.0f;
        if (n > 40) x[33] = 0.0f;    // second shard
        if (n > 70) x[70] = -0.0f;   // third shard
        for (uint32_t k : {1u, 2u, 3u, 4u, 7u})
            for (float p : {0.f, 0.5f, 0.95f}) compare_row(x, {1.f, k, p}, 3);
    }
}

// Real vocabulary, real Block32 split 43104/43104/43072.
void suite_real() {
    const int V = 129280;
    struct Case {
        const char *name;
        Row row;
    };
    std::vector<Case> cases;
    {
        Row r(size_t(V), -1024.f);
        for (int i = 0; i < 80; ++i) r[size_t(i)] = 0.f;
        r[0] = -0.0f;
        cases.push_back({"80 tied winners on shard 0 with -0.0", r});
    }
    {
        Row r(size_t(V), -1024.f);
        for (int i = 0; i < 80; ++i) r[size_t(43070 + i)] = 0.f;
        cases.push_back({"tie group across the 0/1 boundary", r});
    }
    {
        Row r(size_t(V), -1024.f);
        for (int i = 0; i < 80; ++i) r[size_t(86206 + i)] = 0.f;
        cases.push_back({"tie group across the 1/2 boundary", r});
    }
    cases.push_back({"flat row", Row(size_t(V), 0.f)});
    {
        Row r(size_t(V), -1024.f);
        for (int i = 0; i < 40; ++i) r[size_t(1000 + 7 * i)] = -0.0f;
        cases.push_back({"sparse zeros", r});
    }
    {
        Row r(size_t(V), -std::numeric_limits<float>::infinity());
        r[5] = 0.f;
        r[43110] = -0.0f;
        r[90000] = -18.f;
        cases.push_back({"-inf tail", r});
    }
    cases.push_back({"all -inf", Row(size_t(V), -std::numeric_limits<float>::infinity())});
    {
        Row r(size_t(V), -18.f);
        r[0] = 0.f;
        cases.push_back({"everything exactly at the hot cut", r});
    }
    {
        Row r(size_t(V), -1024.f);
        for (int i = 0; i < 200; ++i) r[size_t(i)] = -float(i) * 0.25f;
        cases.push_back({"descending ramp", r});
    }
    for (const Case &c : cases)
        for (float T : {1e-5f, 0.7f, 1.f, 2.f})
            for (uint32_t k : {1u, 2u, 37u, 64u, 512u, 4096u})
                for (float p : {0.f, 0.5f, 0.95f, std::nextafter(1.f, 0.f)})
                    compare_row(c.row, {T, k, p}, 13);
    std::printf("real-vocab cases=%zu\n", cases.size());
}

// Non-finite rows and malformed packets must never reach the compact sampler.
void suite_invalid() {
    const int V = 129280;
    const a08::RowParams rp{1.f, 64u, 1.f};
    for (int bad : {0, 1, 43104, 86208, V - 1}) {
        for (int kind = 0; kind < 2; ++kind) {
            Row r(size_t(V), -1024.f);
            r[size_t(bad)] = kind ? std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::quiet_NaN();
            a08::Row row;
            check(compact_union(r.data(), V, rp, row), "invalid row must still assemble");
            check(row.mode == a08::Mode::Fallback, "NaN/+inf must raise the collective exception");
            check(row.flags & a08::kFlagInvalid, "the flag must be visible to every rank");
            check(row.ids.empty(), "no prefix may be selected on an exception");
        }
    }
    const a08::RowParams rp8{1.f, 8u, 1.f};
    const a08::Geometry g = a08::geometry(V, false);
    const size_t stride = a08::stride_bytes(rp8, g);
    auto clean = [&](std::vector<uint8_t> wire[3]) {
        Row r(size_t(V), -1.f);
        for (int k = 0; k < 3; ++k) {
            uint16_t flags = 0;
            a08::pack_local(r.data() + g.off[k], g.width[k], rp8, stride, wire[k], &flags);
            const uint32_t tag = a08::row_tag(17, 0);
            std::memcpy(&wire[k][4], &tag, 4);
        }
    };
    std::vector<uint8_t> wire[3];
    clean(wire);
    a08::Row row;
    check(a08::assemble(wire, g, rp8, a08::row_tag(17, 0), row), "a clean packet must assemble");
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        const uint16_t bad_local = uint16_t(g.width[1]);
        std::memcpy(&broken[1][a08::kHeaderBytes], &bad_local, 2);
        check(!a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "out-of-range offset");
    }
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        broken[2][a08::kHeaderBytes] ^= 1;
        check(!a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "duplicate offset");
    }
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        const uint32_t wrong_tag = a08::row_tag(18, 0);
        std::memcpy(&broken[0][4], &wrong_tag, 4);
        check(!a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "wrong plan binding");
    }
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        const uint32_t wrong_k = 9u;
        std::memcpy(&broken[0][8], &wrong_k, 4);
        check(!a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "divergent top_k");
    }
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(&broken[0][a08::kHeaderBytes + 2], &nan, 4);
        check(!a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "NaN payload");
    }
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        const uint16_t zero = 0;
        for (int k = 0; k < 3; ++k) std::memcpy(&broken[k][0], &zero, 2);
        check(!a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "union below k");
    }
    {
        std::vector<uint8_t> broken[3] = {wire[0], wire[1], wire[2]};
        const uint16_t inactive = a08::kFlagInactive, none = 0;
        std::memcpy(&broken[1][2], &inactive, 2);
        std::memcpy(&broken[1][0], &none, 2);
        check(a08::assemble(broken, g, rp8, a08::row_tag(17, 0), row), "inactive row must assemble");
        check(row.mode == a08::Mode::Fallback, "an inactive row must not be sampled");
        check(row.ids.empty(), "an inactive row must contribute nothing");
    }
    // The same exception end to end. A +inf row keeps the native comparator a
    // valid strict weak ordering, so the original path stays well defined and
    // the candidate must reproduce it by declining.
    {
        Row r(size_t(V), -1024.f);
        r[43104] = std::numeric_limits<float>::infinity();
        for (uint32_t k : {1u, 8u, 64u}) compare_row(r, {1.f, k, 1.f}, 3);
    }
}

// Full generation cycles: several proposals, verification, commit, fallbacks.
void cycle_case(const Row &x, const Row &y, const SampleParams &sp, uint32_t remaining,
                int drafts, uint64_t seed) {
    const int n = int(x.size());
    SampleParams dp = sp;
    dp.seed = seed;
    Tokens draft_tokens;
    Seq sa, sb;
    for (int d = 0; d < drafts; ++d) {
        Row row = y;
        std::rotate(row.begin(), row.begin() + (d % n), row.end());
        uint64_t sn = 0, sc = 0;
        const uint32_t tn = propose::draft_native(row.data(), n, dp, 17, uint32_t(d), sa, &sn);
        const uint32_t tc = propose::draft_compact(row.data(), n, dp, 17, uint32_t(d), sb, &sc);
        check(tn == tc, "draft token differs");
        check(sn == sc, "draft RNG state differs");
        draft_tokens.push_back(tn);
    }
    check(sa.pending_q_probs.size() == sb.pending_q_probs.size() &&
              !std::memcmp(sa.pending_q_probs.data(), sb.pending_q_probs.data(),
                           sa.pending_q_probs.size() * sizeof(double)),
          "draft distribution bytes differ");
    Row batch;
    for (int r = 0; r <= drafts; ++r) {
        Row row = x;
        std::rotate(row.begin(), row.begin() + ((n - r) % n), row.end());
        batch.insert(batch.end(), row.begin(), row.end());
    }
    Tokens want, got;
    const hm_engine_status_t e1 = cycle_native(batch, draft_tokens, &sa, sp, remaining, n, want);
    const hm_engine_status_t e2 = cycle_compact(batch, draft_tokens, &sb, sp, remaining, n, got);
    check(e1 == e2, "cycle status differs");
    check(want == got, "committed tokens differ");
    const uint32_t count = uint32_t(drafts) + 1u;
    for (size_t i = 0; i < got.size(); ++i) {
        if (i + 1 < count) {
            if (got[i] != draft_tokens[i]) {
                ++st.rejected[i < 8 ? i : 7];
                break;
            }
            if (sp.eos_token_id && got[i] == sp.eos_token_id) break;
        } else {
            ++st.bonus;
        }
    }
    ++st.cycles;
}

void suite_cycle() {
    for (const Row &x : words(4, {-1000.f, -1.f, 0.f}))
        for (const Row &y : words(4, {-1000.f, -1.f, 0.f}))
            for (uint32_t k : {0u, 2u, 3u})
                for (uint64_t seed : {0ull, 1ull, 17ull}) {
                    SampleParams sp;
                    sp.temperature = 1.f;
                    sp.top_k = k;
                    sp.top_p = 0.95f;
                    sp.seed = seed;
                    cycle_case(x, y, sp, 4, 3, seed);
                    sp.eos_token_id = 2;
                    cycle_case(x, y, sp, 2, 3, seed);
                }
    {
        const int V = 129280;
        Row x(size_t(V), -1024.f), y(size_t(V), -1024.f);
        for (int i = 0; i < 120; ++i) {
            x[size_t(43100 + i)] = -float(i) * 0.1f;
            y[size_t(86000 + i)] = -float(i) * 0.07f;
        }
        SampleParams sp;
        sp.temperature = 0.8f;
        sp.top_k = 64u;
        sp.top_p = 0.95f;
        sp.seed = 5;
        cycle_case(x, y, sp, 6, 5, 5);
        sp.top_k = 0u;  // the row must fall back to the original path
        cycle_case(x, y, sp, 6, 5, 5);
    }
    {
        Row x{-1.f, 0.f, -60.f, -60.f};
        SampleParams sp;
        sp.temperature = 1.f;
        sp.top_k = 2u;
        sp.top_p = 1.f;
        Tokens drafts{0, 1};
        Row batch;
        for (int r = 0; r < 3; ++r) batch.insert(batch.end(), x.begin(), x.end());
        Seq s;
        s.pending_q_probs = {0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0};
        s.pending_q_probs[0] = 0.0;  // q_d must be > 0
        Tokens out;
        check(cycle_native(batch, drafts, &s, sp, 3, 4, out) == HM_ENGINE_E_PROTOCOL,
              "an invalid proposal must error");
        Seq s2 = s;
        check(cycle_compact(batch, drafts, &s2, sp, 3, 4, out) == HM_ENGINE_E_PROTOCOL,
              "the candidate must preserve the error path");
        ++st.invalid_q;
    }
}

// ---------------------------------------------------------------------------
// Control mutations. Each must disagree with the native reference somewhere,
// otherwise the differential above proves nothing.
// ---------------------------------------------------------------------------
bool mutant_row(const Row &full, const a08::RowParams &rp, int which, Prob &probs) {
    const int n = int(full.size());
    const a08::Geometry g = a08::geometry(n, n < 32 || n % 32);
    const double inv_t = 1.0 / double(std::max(rp.temperature, 1e-5f));
    std::vector<int> ids;
    std::vector<float> lg;
    for (int r = 0; r < 3; ++r) {
        std::vector<a08::Cand> all;
        for (int i = 0; i < g.width[r]; ++i) {
            const float v = full[size_t(g.off[r] + i)];
            double k = double(v) * inv_t;
            if (which == 2 && k == 0.0) {
                uint64_t u;
                std::memcpy(&u, &k, 8);
                k = (u >> 63) ? -1.0 : 1.0;  // defect: -0.0 ordered below +0.0
            }
            all.push_back({k, i});
        }
        std::sort(all.begin(), all.end(), [&](const a08::Cand &a, const a08::Cand &b) {
            if (which == 3) return a.k != b.k ? a.k > b.k : a.id > b.id;  // defect: id descending
            return a08::better(a, b);
        });
        int m = int(std::min<size_t>(rp.top_k, size_t(g.width[r])));
        if (which == 6) m = std::max(0, m - 1);  // defect: short record count
        for (int i = 0; i < m; ++i) {
            ids.push_back(g.off[r] + all[size_t(i)].id);
            lg.push_back(full[size_t(g.off[r] + all[size_t(i)].id)]);
        }
    }
    if (int(ids.size()) < int(rp.top_k)) return false;
    std::vector<int> ord(ids.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(),
              [&](int a, int b) { return ids[size_t(a)] < ids[size_t(b)]; });
    std::vector<int> sid;
    std::vector<float> slg;
    for (int i : ord) {
        sid.push_back(ids[size_t(i)]);
        slg.push_back(lg[size_t(i)]);
    }
    if (which == 1) {
        // defect: keep only the k winners, still in id order, and call the
        // ordinary sampler with n == k. The winners are then summed in id
        // order by the full-vocabulary branch instead of in sorted order.
        std::vector<int> o2(sid.size());
        std::iota(o2.begin(), o2.end(), 0);
        std::sort(o2.begin(), o2.end(), [&](int a, int b) {
            const double ka = double(slg[size_t(a)]) * inv_t, kb = double(slg[size_t(b)]) * inv_t;
            return ka != kb ? ka > kb : sid[size_t(a)] < sid[size_t(b)];
        });
        std::vector<char> keep(sid.size(), 0);
        for (size_t i = 0; i < o2.size() && i < rp.top_k; ++i) keep[size_t(o2[i])] = 1;
        std::vector<int> tid;
        std::vector<float> tlg;
        for (size_t i = 0; i < sid.size(); ++i)
            if (keep[i]) {
                tid.push_back(sid[i]);
                tlg.push_back(slg[i]);
            }
        sid.swap(tid);
        slg.swap(tlg);
    }
    std::vector<double> small(slg.size());
    build_distribution(slg.data(), int(slg.size()), rp.temperature, rp.top_k, rp.top_p, small);
    probs.assign(size_t(n), 0.0);
    for (size_t i = 0; i < sid.size(); ++i) probs[size_t(sid[i])] = small[i];
    return true;
}

void suite_mutations() {
    struct M {
        const char *name;
        int which;
        bool caught = false;
    };
    M muts[] = {{"reduce the union to exactly k (n == k)", 1},
                {"order signed zeros by raw bits", 2},
                {"descending id on ties", 3},
                {"short record count", 6}};
    std::vector<Row> rows;
    rows.push_back({-1.f, -3.f, 0.f, -91.f, -92.f});
    {
        Row r(9, -30.f);
        r[0] = -0.0f;
        r[1] = 0.0f;
        r[2] = -0.0f;
        rows.push_back(r);
    }
    {
        Row r(9, -1.f);
        r[0] = 0.f;
        r[1] = 0.f;
        r[2] = 0.f;
        r[3] = 0.f;
        rows.push_back(r);
    }
    {
        Row r(12, -5.f);
        for (int i = 0; i < 12; ++i) r[size_t(i)] = -float(i);
        rows.push_back(r);
    }
    for (const Row &r : rows)
        for (uint32_t k : {1u, 2u, 3u, 5u}) {
            const int n = int(r.size());
            if (int(k) >= n) continue;
            const a08::RowParams rp{1.f, k, 1.f};
            if (!a08::eligible(rp, a08::geometry(n, n < 32 || n % 32))) continue;
            RowOut ref;
            row_native(r, rp, 0, ref);
            for (M &m : muts) {
                Prob p;
                if (!mutant_row(r, rp, m.which, p)) {
                    m.caught = true;
                    continue;
                }
                if (p.size() != ref.probs.size() ||
                    std::memcmp(p.data(), ref.probs.data(), p.size() * sizeof(double)))
                    m.caught = true;
            }
        }
    for (const M &m : muts) check(m.caught, m.name);
    std::printf("control mutations caught=%zu\n", sizeof(muts) / sizeof(muts[0]));

    // The padding guard: a union of exactly k entries must not be handed over
    // with n == k, or the native routine takes its full-vocabulary branch.
    {
        Row r{-1.f, -3.f, 0.f, -91.f, -92.f};
        const a08::RowParams rp{1.f, 3u, 1.f};
        RowOut ref;
        row_native(r, rp, 0, ref);
        std::vector<float> top{-1.f, -3.f, 0.f};  // the first three, in id order
        std::vector<double> bad, good;
        build_distribution(top.data(), 3, 1.f, 3u, 1.f, bad);
        std::vector<float> padded = top;
        padded.push_back(-std::numeric_limits<float>::infinity());
        build_distribution(padded.data(), 4, 1.f, 3u, 1.f, good);
        check(std::memcmp(bad.data(), good.data(), 3 * sizeof(double)) != 0,
              "the n == k shortcut must change the answer");
        check(good[0] == ref.probs[0] && good[1] == ref.probs[1] && good[2] == ref.probs[2],
              "the padded union must reproduce the native probabilities");
    }

    // A target row must use the live sampler, not the proposal's.
    {
        Row r{-1.f, -3.f, 0.f, -91.f, -92.f};
        Prob live, offer;
        build_distribution(r.data(), 5, 1.f, 3u, 1.f, live);
        build_distribution(r.data(), 5, 1.f, 1u, 1.f, offer);
        check(std::memcmp(live.data(), offer.data(), 5 * sizeof(double)) != 0,
              "row parameters must matter");
    }

    // The proposal and bonus draws must run in token order. Drawing from the union
    // in ascending id order is exact, because every entry a full row adds
    // outside the support is +0.0 and cannot change an ordered sum. Drawing in
    // sorted key order is a real defect and must be observable.
    {
        Row r{-1.f, 0.f, -60.f, -60.f};
        const a08::RowParams rp{1.f, 2u, 1.f};
        RowOut ref;
        row_native(r, rp, 0, ref);
        a08::Row row;
        check(compact_union(r.data(), 4, rp, row) && row.mode == a08::Mode::Compact, "compact row");
        Prob compact(row.ids.size());
        build_distribution(row.logits.data(), int(row.logits.size()), rp.temperature, rp.top_k,
                           rp.top_p, compact);
        const double inv_t = 1.0 / double(std::max(rp.temperature, 1e-5f));
        std::vector<int> ord(row.ids.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            const double ka = double(row.logits[size_t(a)]) * inv_t;
            const double kb = double(row.logits[size_t(b)]) * inv_t;
            return ka != kb ? ka > kb : row.ids[size_t(a)] < row.ids[size_t(b)];
        });
        Prob sorted(compact.size());
        for (size_t i = 0; i < ord.size(); ++i) sorted[i] = compact[size_t(ord[i])];
        bool exact = true, sorted_differs = false;
        for (uint64_t seed = 0; seed < 64; ++seed) {
            Rng a(filtered_rng(seed, 17, 3, 9)), b(filtered_rng(seed, 17, 3, 9)),
                c(filtered_rng(seed, 17, 3, 9));
            const uint32_t via_full = sample_distribution(ref.probs, a);
            const uint32_t via_union = uint32_t(row.ids[sample_distribution(compact, b)]);
            const uint32_t via_sorted = uint32_t(row.ids[ord[sample_distribution(sorted, c)]]);
            if (via_full != via_union) exact = false;
            if (via_full != via_sorted) sorted_differs = true;
        }
        check(exact, "drawing from the union in id order must be exact");
        check(sorted_differs, "drawing in sorted key order must be observable");
    }
}

// ---------------------------------------------------------------------------
// Byte model for the shapes the engine actually runs.
// ---------------------------------------------------------------------------
void print_bytes() {
    const int V = 129280;
    const a08::Geometry g = a08::geometry(V, false);
    struct Shape {
        const char *name;
        int streams, q_rows, p_rows, phases;
        bool speculative;  // cyclic verify decisions instead of agree_token
        int group;         // rows per cyclic verify group
    };
    // Shapes follow the shipped defaults: adaptive on, spec_max_active 3,
    // spec_multi_k 2, dspark_k 5, suffix_limit 128.
    const Shape shapes[] = {
        {"solo, dspark_k=5", 1, 5, 6, 7, true, 6},
        {"2 streams, adaptive cap 2", 2, 4, 6, 6, true, 3},
        {"3 streams, adaptive cap 2", 3, 6, 9, 8, true, 3},
        {"8 streams, no trained draft", 8, 0, 8, 16, false, 1},
        {"8 streams, ngram n=4", 8, 0, 40, 80, false, 1},
    };
    std::printf("\n== application bytes per decode step, summed over 6 directed links ==\n");
    std::printf("%-28s %5s %7s %12s", "shape", "rows", "phases", "baseline");
    for (uint32_t k : {8u, 64u, 512u, 4096u})
        std::printf(" %11s", ("k=" + std::to_string(k)).c_str());
    std::printf("   ratio@64\n");
    for (const Shape &s : shapes) {
        const int rows = s.q_rows + s.p_rows;
        const uint64_t base = uint64_t(rows) * 8ull * uint64_t(V);
        uint64_t decisions = 0;
        if (s.speculative) {
            for (int i = 0; i < s.streams; ++i) {
                const uint32_t owned = (uint32_t(s.group) + 2u) / 3u;
                decisions += 3ull * 2ull * owned * 8ull;
            }
        } else {
            decisions = uint64_t(s.p_rows) * 3ull * 2ull * 4ull;  // one agree_token per row
        }
        std::printf("%-28s %5d %7d %12llu", s.name, rows, s.phases,
                    (unsigned long long)(base + decisions));
        uint64_t at64 = 0;
        for (uint32_t k : {8u, 64u, 512u, 4096u}) {
            const a08::RowParams rp{1.f, k, 1.f};
            const uint64_t c = uint64_t(rows) * 6ull * a08::stride_bytes(rp, g) + decisions;
            if (k == 64u) at64 = c;
            std::printf(" %11llu", (unsigned long long)c);
        }
        std::printf("   %8.1fx\n", double(base + decisions) / double(at64));
    }
    const uint64_t per_row_base = 8ull * uint64_t(V);
    const uint64_t header = a08::kHeaderBytes;
    std::printf("break-even k where 6*(%llu+6k) == 8V: %.0f\n", (unsigned long long)header,
                double(per_row_base - 6ull * header) / 36.0);
    std::printf("staging per rank, 20-row gather: baseline %zu B, compact(k=64) %zu B\n",
                size_t(20) * size_t(V) * 4,
                size_t(20) * a08::kRanks * a08::stride_bytes({1.f, 64u, 1.f}, g));
    std::printf("measured on the real-vocab rows of this run: candidate %llu B vs baseline %llu B\n",
                (unsigned long long)st.bytes, (unsigned long long)st.baseline);
}

}  // namespace

int main() {
    suite_small();
    suite_zeros();
    suite_real();
    suite_invalid();
    suite_cycle();
    suite_mutations();
    print_bytes();
    std::printf("\nexact row checks=%ld compact=%ld ineligible=%ld exception=%ld cycles=%ld "
                "invalid_q=%ld\n",
                row_checks, st.compact, st.ineligible, st.exception, st.cycles, st.invalid_q);
    std::printf("rejections by row:");
    for (long c : st.rejected) std::printf(" %ld", c);
    std::printf("  bonus=%ld\n", st.bonus);
    return 0;
}
