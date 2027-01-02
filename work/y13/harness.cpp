// y13 harness: differential + negative controls + paired timing for dspine2_merge_topk.
// Pure CPU, no HIP, no network, no threads. Pinned extraction vs candidate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace pinned {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "extracted/merge_topk_pinned.inc"
} // namespace pinned

namespace cand {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "candidate_unordered_fast.inc"
} // namespace cand

namespace cand2 {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "candidate2_unordered_fast.inc"
} // namespace cand2

namespace cand3 {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "candidate3_unordered_fast.inc"
} // namespace cand3

namespace cand4 {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "candidate4_unordered_fast.inc"
} // namespace cand4

namespace cand5 {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "candidate5_unordered_fast.inc"
} // namespace cand5

namespace mutA {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "mutant_threshold.inc"
} // namespace mutA

namespace mutB {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "mutant_interleave.inc"
} // namespace mutB

// Exactly the gate the proposed patch installs.
static void merge_patched(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                          uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u &&
        cand::dspine2_merge_topk_unordered_fast(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}

static void merge_patched2(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                           uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u &&
        cand2::dspine2_merge_topk_unordered_fast2(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}

static void merge_patched3(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                           uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u &&
        cand3::dspine2_merge_topk_unordered_fast3(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}

static void merge_patched4(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                           uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u &&
        cand4::dspine2_merge_topk_unordered_fast4(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}

static void merge_patched5(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                           uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u &&
        cand5::dspine2_merge_topk_unordered_fast5(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}

static void merge_mutA(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                       uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u && mutA::dspine2_merge_topk_unordered_fast(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}
static void merge_mutB(const uint32_t *ri, const float *rv, uint32_t rows, uint32_t kpr,
                       uint32_t ko, uint32_t *oi, float *ov, bool ordered) {
    if (!ordered && ko > 64u && mutB::dspine2_merge_topk_unordered_fast(ri, rv, rows, kpr, ko, oi, ov))
        return;
    pinned::dspine2_merge_topk(ri, rv, rows, kpr, ko, oi, ov, ordered);
}

struct Case {
    std::string name;
    uint32_t rows = 1, kpr = 1024, kout = 1024;
    bool ordered = false;
    std::vector<uint32_t> ids;
    std::vector<float> vals;
};

static uint64_t splitmix(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Three native disjoint ID ranges (rank-major layout used by the runtime).
static const uint32_t kRangeLo[3] = {0u, 50645u, 101290u};
static const uint32_t kRangeLen = 50645u;

static void fill_random_finite(Case &c, uint64_t seed) {
    uint64_t s = seed;
    const size_t n = size_t(c.rows) * c.kpr;
    c.ids.assign(3 * n, 0u);
    c.vals.assign(3 * n, 0.f);
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i) {
            c.ids[size_t(rank) * n + i] = kRangeLo[rank] + uint32_t(splitmix(s) % kRangeLen);
            c.vals[size_t(rank) * n + i] = float(int32_t(splitmix(s) % 20001u) - 10000) / 1000.f;
        }
}

static void fill_concentrated(Case &c, uint64_t seed) {
    uint64_t s = seed;
    const size_t n = size_t(c.rows) * c.kpr;
    c.ids.assign(3 * n, 0u);
    c.vals.assign(3 * n, 0.f);
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i) {
            c.ids[size_t(rank) * n + i] = kRangeLo[rank] + uint32_t(splitmix(s) % kRangeLen);
            // 512 distinct values -> heavy bucket collisions in the top-11-bit histogram
            c.vals[size_t(rank) * n + i] = 1.0f + float(splitmix(s) % 512u) * 1e-4f;
        }
}

static void fill_adversarial_ties(Case &c, uint64_t seed) {
    uint64_t s = seed;
    const size_t n = size_t(c.rows) * c.kpr;
    c.ids.assign(3 * n, 0u);
    c.vals.assign(3 * n, 0.f);
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i) {
            c.ids[size_t(rank) * n + i] = kRangeLo[rank] + uint32_t(splitmix(s) % kRangeLen);
            c.vals[size_t(rank) * n + i] = 0.5f; // every key lands in one bucket
        }
}

static void fill_sorted_groups(Case &c, uint64_t seed) {
    uint64_t s = seed;
    const size_t n = size_t(c.rows) * c.kpr;
    c.ids.assign(3 * n, 0u);
    c.vals.assign(3 * n, 0.f);
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (uint32_t r = 0; r < c.rows; ++r)
            for (uint32_t i = 0; i < c.kpr; ++i) {
                const size_t o = size_t(rank) * n + size_t(r) * c.kpr + i;
                c.ids[o] = kRangeLo[rank] + i;             // ascending ids inside a rank
                c.vals[o] = 100.f - float(i) * 0.01f;      // descending scores, like a real top-k
                (void)s;
            }
}

static void fill_invalids(Case &c, uint64_t seed) {
    fill_random_finite(c, seed);
    uint64_t s = seed ^ 0x1234ULL;
    const size_t n = size_t(c.rows) * c.kpr;
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i) {
            const uint64_t z = splitmix(s) % 100u;
            float &v = c.vals[size_t(rank) * n + i];
            uint32_t &id = c.ids[size_t(rank) * n + i];
            if (z < 8u) id = UINT32_MAX;
            else if (z < 12u) v = NAN;
            else if (z < 16u) v = INFINITY;
            else if (z < 20u) v = -INFINITY;
            else if (z < 30u) v = -0.0f;
            else if (z < 40u) v = 0.0f;
        }
}

static void fill_high_id(Case &c, uint64_t seed) {
    fill_random_finite(c, seed);
    uint64_t s = seed ^ 0x777ULL;
    const size_t n = size_t(c.rows) * c.kpr;
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i)
            if (splitmix(s) % 500u == 0u) c.ids[size_t(rank) * n + i] = 0x80000000u + uint32_t(i);
}

static void fill_sparse(Case &c, uint64_t seed, uint32_t keep_frac) {
    fill_random_finite(c, seed);
    uint64_t s = seed ^ 0x99ULL;
    const size_t n = size_t(c.rows) * c.kpr;
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i)
            if (splitmix(s) % 100u >= keep_frac) {
                c.ids[size_t(rank) * n + i] = UINT32_MAX;
                c.vals[size_t(rank) * n + i] = -INFINITY;
            }
}

static void fill_sparse50(Case &c, uint64_t seed) { fill_sparse(c, seed, 50u); }
static void fill_sparse20(Case &c, uint64_t seed) { fill_sparse(c, seed, 20u); }

// Deliberately violates the disjoint-range property: same ids and equal values across
// ranks, which is the only way to get more than one key with the same masked value.
static void fill_overlap(Case &c, uint64_t seed) {
    uint64_t s = seed;
    const size_t n = size_t(c.rows) * c.kpr;
    c.ids.assign(3 * n, 0u);
    c.vals.assign(3 * n, 0.f);
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i) {
            c.ids[size_t(rank) * n + i] = uint32_t(i % 400u); // shared across all 3 ranks
            c.vals[size_t(rank) * n + i] = float(splitmix(s) % 4u); // 4 distinct values
        }
    for (size_t i = 0; i < n; ++i) c.vals[i] = -0.0f; // force -0.0 vs +0.0 ties on rank 0
}

struct Stats {
    size_t n_valid = 0, keep = 0, acc = 0, need_bnd = 0;
    uint32_t cut_b = 0, m = 0;
    bool high_id = false;  // fast path took the >= 2^31 fallback
    bool selects = false;  // fast path actually ran the histogram selection
};

// Independent description of the pinned selection, used only for coverage reporting.
static Stats describe(const Case &c) {
    Stats st;
    const size_t stride = size_t(c.rows) * c.kpr;
    std::vector<uint64_t> keys;
    auto pack = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = nz ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
    };
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (uint32_t i = 0; i < c.kpr; ++i) {
            const size_t o = size_t(rank) * stride + i;
            if (c.ids[o] == UINT32_MAX || !std::isfinite(c.vals[o])) continue;
            if (c.ids[o] >= 0x80000000u) {
                st.high_id = true;
                return st;
            }
            keys.push_back(pack(c.vals[o], c.ids[o]));
        }
    st.n_valid = keys.size();
    st.keep = std::min<size_t>(c.kout, st.n_valid);
    if (st.keep == st.n_valid) return st;
    st.selects = true;
    uint32_t hist[2048] = {0};
    for (uint64_t k : keys) ++hist[k >> 53];
    size_t acc = 0;
    uint32_t cut_b = 0;
    for (; cut_b < 2048u; ++cut_b) {
        if (acc + hist[cut_b] >= st.keep) break;
        acc += hist[cut_b];
    }
    st.cut_b = cut_b;
    st.m = hist[cut_b];
    st.acc = acc;
    st.need_bnd = st.keep - acc;
    return st;
}

static bool same_bits(const std::vector<uint32_t> &a, const std::vector<float> &av,
                      const std::vector<uint32_t> &b, const std::vector<float> &bv,
                      std::string &why) {
    if (a.size() != b.size() || av.size() != bv.size()) {
        why = "size mismatch";
        return false;
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i]) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "ids differ at %zu: pinned=%u cand=%u", i, a[i], b[i]);
                why = buf;
                return false;
            }
    }
    if (std::memcmp(av.data(), bv.data(), av.size() * sizeof(float)) != 0) {
        for (size_t i = 0; i < av.size(); ++i) {
            uint32_t x = 0, y = 0;
            std::memcpy(&x, &av[i], 4);
            std::memcpy(&y, &bv[i], 4);
            if (x != y) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "vals differ at %zu: pinned=0x%08x cand=0x%08x", i, x, y);
                why = buf;
                return false;
            }
        }
    }
    return true;
}

typedef void (*MergeFn)(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t, uint32_t *,
                        float *, bool);

static int run_case(const Case &c, MergeFn fn, std::vector<uint32_t> &oi, std::vector<float> &ov) {
    const size_t n = size_t(c.rows) * c.kout;
    oi.assign(n, 0xdeadbeefu);
    ov.assign(n, 0.f);
    fn(c.ids.data(), c.vals.data(), c.rows, c.kpr, c.kout, oi.data(), ov.data(), c.ordered);
    return 0;
}

static std::vector<Case> make_cases() {
    std::vector<Case> v;
    auto add = [&](const char *name, void (*f)(Case &, uint64_t), uint32_t rows, uint32_t kpr,
                   uint32_t kout, bool ordered, uint64_t seed) {
        Case c;
        c.name = name;
        c.rows = rows;
        c.kpr = kpr;
        c.kout = kout;
        c.ordered = ordered;
        f(c, seed);
        v.push_back(std::move(c));
    };
    for (uint32_t rows : {1u, 8u}) {
        add("random_finite", fill_random_finite, rows, 1024, 1024, false, 11 + rows);
        add("concentrated", fill_concentrated, rows, 1024, 1024, false, 22 + rows);
        add("adversarial_ties", fill_adversarial_ties, rows, 1024, 1024, false, 33 + rows);
        add("sorted_groups", fill_sorted_groups, rows, 1024, 1024, false, 44 + rows);
        add("invalids", fill_invalids, rows, 1024, 1024, false, 55 + rows);
        add("high_id", fill_high_id, rows, 1024, 1024, false, 66 + rows);
        add("overlap_ties", fill_overlap, rows, 1024, 1024, false, 77 + rows);
        add("sparse50", fill_sparse50, rows, 1024, 1024, false, 88 + rows);
        add("sparse20", fill_sparse20, rows, 1024, 1024, false, 99 + rows);
        // other call sites must stay untouched
        add("ordered_random", fill_random_finite, rows, 1024, 1024, true, 101 + rows);
        add("ordered_ties", fill_adversarial_ties, rows, 1024, 1024, true, 102 + rows);
        add("topm_unordered", fill_random_finite, rows, 16, 16, false, 103 + rows);
        add("topm_ordered", fill_random_finite, rows, 16, 16, true, 104 + rows);
        add("small_kout", fill_random_finite, rows, 1024, 32, false, 105 + rows);
    }
    return v;
}

static int cmd_selftest() {
    auto cases = make_cases();
    int fails = 0;
    for (const Case &c : cases) {
        std::vector<uint32_t> pi, ci;
        std::vector<float> pv, cv;
        run_case(c, pinned::dspine2_merge_topk, pi, pv);
        run_case(c, merge_patched, ci, cv);
        std::vector<uint32_t> c2i;
        std::vector<float> c2v;
        run_case(c, merge_patched2, c2i, c2v);
        std::vector<uint32_t> c3i;
        std::vector<float> c3v;
        run_case(c, merge_patched3, c3i, c3v);
        std::vector<uint32_t> c4i;
        std::vector<float> c4v;
        run_case(c, merge_patched4, c4i, c4v);
        std::vector<uint32_t> c5i;
        std::vector<float> c5v;
        run_case(c, merge_patched5, c5i, c5v);
        std::string why;
        bool ok = same_bits(pi, pv, ci, cv, why);
        if (ok) ok = same_bits(pi, pv, c2i, c2v, why);
        if (ok) ok = same_bits(pi, pv, c3i, c3v, why);
        if (ok) ok = same_bits(pi, pv, c4i, c4v, why);
        if (ok) ok = same_bits(pi, pv, c5i, c5v, why);
        const Stats st = describe(c);
        std::printf("%-18s rows=%u kpr=%-4u kout=%-4u ord=%d n_valid=%-5zu keep=%-5zu "
                    "cut_b=%-4u m=%-5u need=%-5zu %s %s\n",
                    c.name.c_str(), c.rows, c.kpr, c.kout, int(c.ordered), st.n_valid, st.keep,
                    st.cut_b, st.m, st.need_bnd, ok ? "IDENTICAL" : "MISMATCH", why.c_str());
        if (!ok) ++fails;
    }
    std::printf("selftest: %zu cases, %d mismatches\n", cases.size(), fails);
    return fails ? 1 : 0;
}

static int cmd_negctl() {
    auto cases = make_cases();
    int bad = 0, checked = 0;
    for (const Case &c : cases) {
        if (c.ordered || c.kout <= 64u) continue;
        const Stats st = describe(c);
        // The two mutants only differ inside the histogram selection, so they are only
        // expected to be detectable when that branch actually runs.
        const bool must_detect = st.selects && !st.high_id;
        std::vector<uint32_t> pi, ai, bi, si;
        std::vector<float> pv, av, bv, sv;
        run_case(c, pinned::dspine2_merge_topk, pi, pv);
        run_case(c, merge_mutA, ai, av);
        run_case(c, merge_mutB, bi, bv);
        std::string why;
        // control 1: the comparator must see a reordered sequence
        si = pi;
        sv = pv;
        std::reverse(si.begin(), si.end());
        std::reverse(sv.begin(), sv.end());
        const bool rev_detected = !same_bits(pi, pv, si, sv, why);
        // control 2: the comparator must see "same set, sorted order"
        std::vector<std::pair<uint64_t, uint32_t>> tmp(pi.size());
        for (size_t i = 0; i < pi.size(); ++i) {
            uint32_t r = 0;
            std::memcpy(&r, &pv[i], 4);
            tmp[i] = {uint64_t(r), pi[i]};
        }
        std::sort(tmp.begin(), tmp.end());
        std::vector<uint32_t> sids(pi.size());
        std::vector<float> svals(pi.size());
        for (size_t i = 0; i < pi.size(); ++i) {
            sids[i] = tmp[i].second;
            std::memcpy(&svals[i], &tmp[i].first, 4);
        }
        const bool sort_detected = !same_bits(pi, pv, sids, svals, why);
        const bool a_detected = !same_bits(pi, pv, ai, av, why);
        const bool b_detected = !same_bits(pi, pv, bi, bv, why);
        ++checked;
        const bool ok = rev_detected && sort_detected &&
                        (!must_detect || (a_detected && b_detected));
        if (!ok) ++bad;
        std::printf("%-18s rows=%u selection=%s reverse=%s sorted=%s mutant_thresh=%s "
                    "mutant_interleave=%s\n",
                    c.name.c_str(), c.rows, must_detect ? "reached" : "not-reached",
                    rev_detected ? "detected" : "MISSED", sort_detected ? "detected" : "MISSED",
                    must_detect ? (a_detected ? "detected" : "MISSED") : "n/a",
                    must_detect ? (b_detected ? "detected" : "MISSED") : "n/a");
    }
    std::printf("negctl: %d cases checked, %d controls failed to detect\n", checked, bad);
    return bad ? 1 : 0;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n ? (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0.0;
}

static int cmd_bench(uint32_t iters, uint32_t reps) {
    struct Shape {
        const char *name;
        void (*f)(Case &, uint64_t);
        uint64_t seed;
    };
    const Shape shapes[] = {
        {"random_finite", fill_random_finite, 11},
        {"concentrated", fill_concentrated, 22},
        {"adversarial_ties", fill_adversarial_ties, 33},
        {"sorted_groups", fill_sorted_groups, 44},
    };
    std::printf("shape,rows,iters,reps,pinned_median_ns,cand_median_ns,ratio,pinned_min_ns,"
                "cand_min_ns\n");
    for (const Shape &sh : shapes) {
        for (uint32_t rows : {1u, 8u}) {
            Case c;
            c.name = sh.name;
            c.rows = rows;
            c.kpr = 1024;
            c.kout = 1024;
            c.ordered = false;
            sh.f(c, sh.seed + rows);
            std::vector<uint32_t> pi, ci;
            std::vector<float> pv, cv;
            run_case(c, pinned::dspine2_merge_topk, pi, pv);
            run_case(c, merge_patched, ci, cv);
            std::string why;
            if (!same_bits(pi, pv, ci, cv, why)) {
                std::printf("ABORT: %s rows=%u not identical (%s)\n", sh.name, rows, why.c_str());
                return 1;
            }
            std::vector<double> pm, cm, pmin, cmin;
            for (uint32_t rep = 0; rep < reps; ++rep) {
                const bool pin_first = (rep % 2u) == 0u;
                double pt = 0, ct = 0, pminv = 1e30, cminv = 1e30;
                for (uint32_t it = 0; it < iters; ++it) {
                    for (int side = 0; side < 2; ++side) {
                        const bool do_pin = (side == 0) == pin_first;
                        const auto t0 = std::chrono::steady_clock::now();
                        if (do_pin)
                            pinned::dspine2_merge_topk(c.ids.data(), c.vals.data(), c.rows, c.kpr,
                                                       c.kout, pi.data(), pv.data(), false);
                        else
                            merge_patched(c.ids.data(), c.vals.data(), c.rows, c.kpr, c.kout,
                                          ci.data(), cv.data(), false);
                        const auto t1 = std::chrono::steady_clock::now();
                        const double ns =
                            std::chrono::duration<double, std::nano>(t1 - t0).count();
                        if (do_pin) {
                            pt += ns;
                            pminv = std::min(pminv, ns);
                        } else {
                            ct += ns;
                            cminv = std::min(cminv, ns);
                        }
                    }
                }
                pm.push_back(pt / iters);
                cm.push_back(ct / iters);
                pmin.push_back(pminv);
                cmin.push_back(cminv);
            }
            uint64_t sink = 0;
            for (uint32_t v : ci) sink += v;
            for (float v : cv) sink += uint32_t(std::memcmp(&v, &v, 4) == 0);
            const double pmed = median(pm), cmed = median(cm);
            std::printf("%s,%u,%u,%u,%.1f,%.1f,%.3f,%.1f,%.1f\n", sh.name, rows, iters, reps,
                        pmed, cmed, pmed / cmed, median(pmin), median(cmin));
            std::fflush(stdout);
            if (sink == 0x1234567ULL) std::printf("# sink\n");
        }
    }
    return 0;
}

// Three-way paired timing with optional input rotation, so the input is not L1/L2-hot.
static int cmd_bench3(uint32_t iters, uint32_t reps, uint32_t nbuf) {
    struct Shape {
        const char *name;
        void (*f)(Case &, uint64_t);
        uint64_t seed;
    };
    const Shape shapes[] = {
        {"random_finite", fill_random_finite, 11},
        {"concentrated", fill_concentrated, 22},
        {"adversarial_ties", fill_adversarial_ties, 33},
        {"sorted_groups", fill_sorted_groups, 44},
    };
    std::printf("shape,rows,nbuf,iters,reps,pinned_ns,cand_ns,cand2_ns,ratio_cand,ratio_cand2\n");
    for (const Shape &sh : shapes) {
        for (uint32_t rows : {1u, 8u}) {
            Case c;
            c.name = sh.name;
            c.rows = rows;
            c.kpr = 1024;
            c.kout = 1024;
            c.ordered = false;
            sh.f(c, sh.seed + rows);
            std::vector<std::vector<uint32_t>> idb(nbuf, c.ids);
            std::vector<std::vector<float>> vb(nbuf, c.vals);
            const size_t on = size_t(rows) * 1024;
            std::vector<uint32_t> pi(on), ci(on), c2i(on);
            std::vector<float> pv(on), cv(on), c2v(on);
            pinned::dspine2_merge_topk(idb[0].data(), vb[0].data(), rows, 1024, 1024, pi.data(),
                                       pv.data(), false);
            merge_patched(idb[0].data(), vb[0].data(), rows, 1024, 1024, ci.data(), cv.data(),
                          false);
            merge_patched2(idb[0].data(), vb[0].data(), rows, 1024, 1024, c2i.data(), c2v.data(),
                           false);
            std::string why;
            if (!same_bits(pi, pv, ci, cv, why) || !same_bits(pi, pv, c2i, c2v, why)) {
                std::printf("ABORT %s rows=%u: %s\n", sh.name, rows, why.c_str());
                return 1;
            }
            std::vector<double> pm, cm, c2m;
            for (uint32_t rep = 0; rep < reps; ++rep) {
                double pt = 0, ct = 0, c2t = 0;
                const unsigned rot = rep % 3u;
                for (uint32_t it = 0; it < iters; ++it) {
                    const size_t bi = nbuf > 1u ? size_t(it % nbuf) : 0u;
                    const uint32_t *ids = idb[bi].data();
                    const float *vals = vb[bi].data();
                    for (unsigned s = 0; s < 3u; ++s) {
                        const unsigned which = (s + rot) % 3u;
                        const auto t0 = std::chrono::steady_clock::now();
                        if (which == 0u)
                            pinned::dspine2_merge_topk(ids, vals, rows, 1024, 1024, pi.data(),
                                                       pv.data(), false);
                        else if (which == 1u)
                            merge_patched(ids, vals, rows, 1024, 1024, ci.data(), cv.data(),
                                          false);
                        else
                            merge_patched2(ids, vals, rows, 1024, 1024, c2i.data(), c2v.data(),
                                           false);
                        const auto t1 = std::chrono::steady_clock::now();
                        const double ns =
                            std::chrono::duration<double, std::nano>(t1 - t0).count();
                        if (which == 0u) pt += ns;
                        else if (which == 1u) ct += ns;
                        else c2t += ns;
                    }
                }
                pm.push_back(pt / iters);
                cm.push_back(ct / iters);
                c2m.push_back(c2t / iters);
            }
            uint64_t sink = 0;
            for (uint32_t v : ci) sink += v;
            for (uint32_t v : c2i) sink += v;
            const double pmed = median(pm), cmed = median(cm), c2med = median(c2m);
            std::printf("%s,%u,%u,%u,%u,%.1f,%.1f,%.1f,%.3f,%.3f\n", sh.name, rows, nbuf, iters,
                        reps, pmed, cmed, c2med, pmed / cmed, pmed / c2med);
            std::fflush(stdout);
            if (sink == 0x1234567ULL) std::printf("# sink\n");
        }
    }
    return 0;
}

// Clean two-way paired timing: pinned vs one candidate, interleaved, optional input
// rotation so the input is not sitting in L1/L2.
static int cmd_bench2(MergeFn cand_fn, const char *cand_name, uint32_t iters, uint32_t reps,
                      uint32_t nbuf) {
    struct Shape {
        const char *name;
        void (*f)(Case &, uint64_t);
        uint64_t seed;
    };
    const Shape shapes[] = {
        {"random_finite", fill_random_finite, 11},
        {"concentrated", fill_concentrated, 22},
        {"adversarial_ties", fill_adversarial_ties, 33},
        {"sorted_groups", fill_sorted_groups, 44},
    };
    std::printf("cand,shape,rows,nbuf,iters,reps,pinned_med_ns,cand_med_ns,ratio,"
                "pinned_min_ns,cand_min_ns\n");
    for (const Shape &sh : shapes) {
        for (uint32_t rows : {1u, 8u}) {
            Case c;
            c.name = sh.name;
            c.rows = rows;
            c.kpr = 1024;
            c.kout = 1024;
            c.ordered = false;
            sh.f(c, sh.seed + rows);
            std::vector<std::vector<uint32_t>> idb(nbuf, c.ids);
            std::vector<std::vector<float>> vb(nbuf, c.vals);
            const size_t on = size_t(rows) * 1024;
            std::vector<uint32_t> pi(on), ci(on);
            std::vector<float> pv(on), cv(on);
            pinned::dspine2_merge_topk(idb[0].data(), vb[0].data(), rows, 1024, 1024, pi.data(),
                                       pv.data(), false);
            cand_fn(idb[0].data(), vb[0].data(), rows, 1024, 1024, ci.data(), cv.data(), false);
            std::string why;
            if (!same_bits(pi, pv, ci, cv, why)) {
                std::printf("ABORT %s rows=%u: %s\n", sh.name, rows, why.c_str());
                return 1;
            }
            std::vector<double> pm, cm, pmin, cmin;
            for (uint32_t rep = 0; rep < reps; ++rep) {
                const bool pin_first = (rep % 2u) == 0u;
                double pt = 0, ct = 0, pminv = 1e30, cminv = 1e30;
                for (uint32_t it = 0; it < iters; ++it) {
                    const size_t bi = nbuf > 1u ? size_t(it % nbuf) : 0u;
                    const uint32_t *ids = idb[bi].data();
                    const float *vals = vb[bi].data();
                    for (int side = 0; side < 2; ++side) {
                        const bool do_pin = (side == 0) == pin_first;
                        const auto t0 = std::chrono::steady_clock::now();
                        if (do_pin)
                            pinned::dspine2_merge_topk(ids, vals, rows, 1024, 1024, pi.data(),
                                                       pv.data(), false);
                        else
                            cand_fn(ids, vals, rows, 1024, 1024, ci.data(), cv.data(), false);
                        const auto t1 = std::chrono::steady_clock::now();
                        const double ns =
                            std::chrono::duration<double, std::nano>(t1 - t0).count();
                        if (do_pin) {
                            pt += ns;
                            pminv = std::min(pminv, ns);
                        } else {
                            ct += ns;
                            cminv = std::min(cminv, ns);
                        }
                    }
                }
                pm.push_back(pt / iters);
                cm.push_back(ct / iters);
                pmin.push_back(pminv);
                cmin.push_back(cminv);
            }
            uint64_t sink = 0;
            for (uint32_t v : ci) sink += v;
            const double pmed = median(pm), cmed = median(cm);
            std::printf("%s,%s,%u,%u,%u,%u,%.1f,%.1f,%.3f,%.1f,%.1f\n", cand_name, sh.name, rows,
                        nbuf, iters, reps, pmed, cmed, pmed / cmed, median(pmin), median(cmin));
            std::fflush(stdout);
            if (sink == 0x1234567ULL) std::printf("# sink\n");
        }
    }
    return 0;
}

// Per-row cost scaling: rows 1..8, pinned vs one candidate, one shape.
static int cmd_rowsweep(const char *shape_name, uint32_t iters) {
    struct Shape {
        const char *name;
        void (*f)(Case &, uint64_t);
        uint64_t seed;
    };
    const Shape shapes[] = {
        {"random_finite", fill_random_finite, 11},
        {"concentrated", fill_concentrated, 22},
        {"adversarial_ties", fill_adversarial_ties, 33},
        {"sorted_groups", fill_sorted_groups, 44},
    };
    const Shape *sh = &shapes[0];
    for (const Shape &s : shapes)
        if (std::strcmp(s.name, shape_name) == 0) sh = &s;
    std::printf("shape,rows,pinned_ns,cand4_ns,ratio,pinned_per_row_ns,cand4_per_row_ns\n");
    for (uint32_t rows = 1; rows <= 8u; ++rows) {
        Case c;
        c.rows = rows;
        c.kpr = 1024;
        c.kout = 1024;
        c.ordered = false;
        sh->f(c, sh->seed + rows);
        const size_t on = size_t(rows) * 1024;
        std::vector<uint32_t> pi(on), ci(on);
        std::vector<float> pv(on), cv(on);
        pinned::dspine2_merge_topk(c.ids.data(), c.vals.data(), rows, 1024, 1024, pi.data(),
                                   pv.data(), false);
        merge_patched4(c.ids.data(), c.vals.data(), rows, 1024, 1024, ci.data(), cv.data(), false);
        std::string why;
        if (!same_bits(pi, pv, ci, cv, why)) {
            std::printf("ABORT rows=%u: %s\n", rows, why.c_str());
            return 1;
        }
        double pt = 0, ct = 0;
        for (uint32_t it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            pinned::dspine2_merge_topk(c.ids.data(), c.vals.data(), rows, 1024, 1024, pi.data(),
                                       pv.data(), false);
            const auto t1 = std::chrono::steady_clock::now();
            merge_patched4(c.ids.data(), c.vals.data(), rows, 1024, 1024, ci.data(), cv.data(),
                           false);
            const auto t2 = std::chrono::steady_clock::now();
            pt += std::chrono::duration<double, std::nano>(t1 - t0).count();
            ct += std::chrono::duration<double, std::nano>(t2 - t1).count();
        }
        pt /= iters;
        ct /= iters;
        std::printf("%s,%u,%.1f,%.1f,%.3f,%.1f,%.1f\n", sh->name, rows, pt, ct, pt / ct,
                    pt / rows, ct / rows);
        std::fflush(stdout);
    }
    return 0;
}

// Per-row selection shape, to explain cost scaling.
static int cmd_stats(const char *shape_name, uint32_t rows) {
    struct Shape {
        const char *name;
        void (*f)(Case &, uint64_t);
        uint64_t seed;
    };
    const Shape shapes[] = {
        {"random_finite", fill_random_finite, 11},
        {"concentrated", fill_concentrated, 22},
        {"adversarial_ties", fill_adversarial_ties, 33},
        {"sorted_groups", fill_sorted_groups, 44},
    };
    const Shape *sh = &shapes[0];
    for (const Shape &s : shapes)
        if (std::strcmp(s.name, shape_name) == 0) sh = &s;
    Case full;
    full.rows = rows;
    full.kpr = 1024;
    full.kout = 1024;
    sh->f(full, sh->seed + rows);
    const size_t stride = size_t(rows) * 1024;
    std::printf("shape=%s rows=%u\n", sh->name, rows);
    for (uint32_t r = 0; r < rows; ++r) {
        Case c;
        c.rows = 1;
        c.kpr = 1024;
        c.kout = 1024;
        c.ids.resize(3 * 1024);
        c.vals.resize(3 * 1024);
        for (unsigned rank = 0; rank < 3u; ++rank)
            for (uint32_t i = 0; i < 1024u; ++i) {
                c.ids[size_t(rank) * 1024 + i] = full.ids[size_t(rank) * stride + size_t(r) * 1024 + i];
                c.vals[size_t(rank) * 1024 + i] = full.vals[size_t(rank) * stride + size_t(r) * 1024 + i];
            }
        const Stats st = describe(c);
        std::printf("  row=%u n_valid=%zu keep=%zu cut_b=%u m=%u need_bnd=%zu selects=%d\n", r,
                    st.n_valid, st.keep, st.cut_b, st.m, st.need_bnd, int(st.selects));
    }
    return 0;
}

// Randomized differential fuzz over configurations, not just the fixed shapes.
static int cmd_fuzz(uint32_t cases, uint64_t seed) {
    uint64_t s = seed;
    uint32_t mismatches = 0;
    uint32_t fast_path_taken = 0;
    for (uint32_t idx = 0; idx < cases; ++idx) {
        Case c;
        c.rows = 1u + uint32_t(splitmix(s) % 8u);
        const uint32_t kpr_pick = uint32_t(splitmix(s) % 6u);
        c.kpr = kpr_pick == 0 ? 1u + uint32_t(splitmix(s) % 8u)
                              : (kpr_pick == 1 ? 16u : (kpr_pick == 2 ? 64u : (kpr_pick == 3 ? 1024u : (kpr_pick == 4 ? 2048u : 1u + uint32_t(splitmix(s) % 2048u)))));
        const uint32_t ko_pick = uint32_t(splitmix(s) % 5u);
        c.kout = ko_pick == 0 ? c.kpr
                              : (ko_pick == 1 ? 1024u : (ko_pick == 2 ? 65u : (ko_pick == 3 ? 64u : 1u + uint32_t(splitmix(s) % 2048u))));
        c.ordered = (splitmix(s) % 2u) == 0u;
        const size_t n = size_t(c.rows) * c.kpr;
        c.ids.assign(3 * n, 0u);
        c.vals.assign(3 * n, 0.f);
        const uint32_t mode = uint32_t(splitmix(s) % 6u);
        const uint32_t idmode = uint32_t(splitmix(s) % 4u);
        const uint32_t bad = uint32_t(splitmix(s) % 40u);
        for (unsigned rank = 0; rank < 3u; ++rank)
            for (size_t i = 0; i < n; ++i) {
                uint32_t id;
                if (idmode == 0) id = kRangeLo[rank] + uint32_t(splitmix(s) % kRangeLen);
                else if (idmode == 1) id = uint32_t(splitmix(s) % 4096u);          // overlapping ids
                else if (idmode == 2) id = uint32_t(i % 512u);                     // heavy duplicates
                else id = uint32_t(splitmix(s) % 0x7fffffffu);                     // full 31-bit range
                float v;
                switch (mode) {
                case 0: v = float(int32_t(splitmix(s) % 20001u) - 10000) / 1000.f; break;
                case 1: v = 0.5f; break;
                case 2: v = 1.0f + float(splitmix(s) % 512u) * 1e-4f; break;
                case 3: v = float(splitmix(s) % 4u); break;
                case 4: v = -0.0f; break;
                default: v = 100.f - float(splitmix(s) % 100000u) * 1e-5f; break;
                }
                const uint64_t z = splitmix(s) % 1000u;
                if (z < bad) id = UINT32_MAX;
                else if (z < bad + 10u) v = NAN;
                else if (z < bad + 20u) v = INFINITY;
                else if (z < bad + 30u) v = -INFINITY;
                else if (z < bad + 35u) v = 0.0f;
                else if (z < bad + 38u) id = 0x80000000u + uint32_t(splitmix(s) % 1024u);
                c.ids[size_t(rank) * n + i] = id;
                c.vals[size_t(rank) * n + i] = v;
            }
        std::vector<uint32_t> pi, ci;
        std::vector<float> pv, cv;
        run_case(c, pinned::dspine2_merge_topk, pi, pv);
        run_case(c, merge_patched4, ci, cv);
        std::string why;
        if (!same_bits(pi, pv, ci, cv, why)) {
            if (mismatches < 8u)
                std::printf("MISMATCH case=%u rows=%u kpr=%u kout=%u ordered=%d mode=%u idmode=%u "
                            "bad=%u: %s\n",
                            idx, c.rows, c.kpr, c.kout, int(c.ordered), mode, idmode, bad,
                            why.c_str());
            ++mismatches;
        }
        if (!c.ordered && c.kout > 64u) ++fast_path_taken;
    }
    std::printf("fuzz: %u cases, %u mismatches, %u cases with the fast-path gate open\n", cases,
                mismatches, fast_path_taken);
    return mismatches ? 1 : 0;
}

// Cold first call in a fresh process, so the one-off buffer allocation is charged.
static int cmd_cold(const char *which, uint32_t rows) {
    Case c;
    c.rows = rows;
    c.kpr = 1024;
    c.kout = 1024;
    c.ordered = false;
    fill_random_finite(c, 11 + rows);
    std::vector<uint32_t> oi(size_t(rows) * 1024, 0u);
    std::vector<float> ov(size_t(rows) * 1024, 0.f);
    const auto t0 = std::chrono::steady_clock::now();
    const MergeFn fn = std::strcmp(which, "pinned") == 0
                          ? pinned::dspine2_merge_topk
                          : (std::strcmp(which, "cand1") == 0
                                 ? merge_patched
                                 : (std::strcmp(which, "cand2") == 0
                                        ? merge_patched2
                                        : (std::strcmp(which, "cand3") == 0
                                               ? merge_patched3
                                               : (std::strcmp(which, "cand4") == 0
                                                      ? merge_patched4
                                                      : merge_patched5))));
    fn(c.ids.data(), c.vals.data(), rows, 1024, 1024, oi.data(), ov.data(), false);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("%s rows=%u first_call_ns=%.1f\n", which, rows,
                std::chrono::duration<double, std::nano>(t1 - t0).count());
    return 0;
}

int main(int argc, char **argv) {
    const std::string cmd = argc > 1 ? argv[1] : "selftest";
    if (cmd == "selftest") return cmd_selftest();
    if (cmd == "negctl") return cmd_negctl();
    if (cmd == "bench")
        return cmd_bench(argc > 2 ? uint32_t(std::atoi(argv[2])) : 2000u,
                         argc > 3 ? uint32_t(std::atoi(argv[3])) : 5u);
    if (cmd == "bench3")
        return cmd_bench3(argc > 2 ? uint32_t(std::atoi(argv[2])) : 2000u,
                          argc > 3 ? uint32_t(std::atoi(argv[3])) : 5u,
                          argc > 4 ? uint32_t(std::atoi(argv[4])) : 1u);
    if (cmd == "bench2") {
        const int which = argc > 2 ? std::atoi(argv[2]) : 5;
        const MergeFn fn = which == 1   ? merge_patched
                           : which == 2 ? merge_patched2
                           : which == 3 ? merge_patched3
                           : which == 4 ? merge_patched4
                                        : merge_patched5;
        const char *nm = which == 1   ? "cand1"
                         : which == 2 ? "cand2"
                         : which == 3 ? "cand3"
                         : which == 4 ? "cand4"
                                      : "cand5";
        return cmd_bench2(fn, nm,
                          argc > 3 ? uint32_t(std::atoi(argv[3])) : 2000u,
                          argc > 4 ? uint32_t(std::atoi(argv[4])) : 5u,
                          argc > 5 ? uint32_t(std::atoi(argv[5])) : 1u);
    }
    if (cmd == "rowsweep")
        return cmd_rowsweep(argc > 2 ? argv[2] : "random_finite",
                            argc > 3 ? uint32_t(std::atoi(argv[3])) : 500u);
    if (cmd == "stats")
        return cmd_stats(argc > 2 ? argv[2] : "concentrated",
                         argc > 3 ? uint32_t(std::atoi(argv[3])) : 8u);
    if (cmd == "fuzz")
        return cmd_fuzz(argc > 2 ? uint32_t(std::atoi(argv[2])) : 20000u,
                        argc > 3 ? uint64_t(std::strtoull(argv[3], nullptr, 10)) : 20251230ULL);
    if (cmd == "cold") return cmd_cold(argc > 2 ? argv[2] : "pinned", argc > 3 ? uint32_t(std::atoi(argv[3])) : 1u);
    std::printf("usage: selftest | negctl | bench [iters] [reps] | cold [pinned|cand] [rows]\n");
    return 2;
}
