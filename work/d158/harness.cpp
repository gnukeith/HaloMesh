// Independent CPU differential + oracle + mutation controls for y16 merge_topk.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "funcs.inc"

static uint32_t fbits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static float bitsf(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }

// Exact key matching the base generic representation (also fast desc bijection).
static uint64_t key_of(float v, uint32_t id) {
    uint32_t raw = fbits(v);
    uint32_t nz = raw == 0x80000000u;
    uint32_t cmp = nz ? 0u : raw;
    uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
    uint32_t desc = ~asc;
    return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
}
static void unpack_key(uint64_t key, uint32_t &id, float &val) {
    id = uint32_t((key >> 1) & 0x7fffffffu);
    uint32_t desc = uint32_t(key >> 32);
    uint32_t asc = ~desc;
    uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
    uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
    val = bitsf(raw);
}

struct Row {
    std::vector<std::pair<uint64_t, uint32_t>> keys; // key, input index
};

// Independent oracle of documented contract: exact top min(k_out,n_valid) by key,
// except unordered boundary tie class ignores key bit0 (+0/-0) and takes input order.
static void oracle(const std::vector<uint32_t> &ids, const std::vector<float> &vals,
                   uint32_t rows, uint32_t kpr, uint32_t kout, bool ordered,
                   std::vector<uint32_t> &oid, std::vector<float> &oval) {
    oid.assign(size_t(rows) * kout, UINT32_MAX);
    oval.assign(size_t(rows) * kout, -INFINITY);
    const size_t stride = size_t(rows) * kpr;
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<std::pair<uint64_t, uint32_t>> ent; // key, input order
        for (unsigned rk = 0; rk < 3; ++rk)
            for (uint32_t i = 0; i < kpr; ++i) {
                size_t ix = size_t(rk) * stride + size_t(r) * kpr + i;
                uint32_t id = ids[ix]; float v = vals[ix];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                ent.push_back({key_of(v, id), uint32_t(ent.size())});
            }
        size_t keep = std::min<size_t>(kout, ent.size());
        std::vector<std::pair<uint64_t, uint32_t>> out;
        if (ordered) {
            std::sort(ent.begin(), ent.end(),
                      [](auto &a, auto &b) { return a.first < b.first; });
            out.assign(ent.begin(), ent.begin() + keep);
        } else {
            std::vector<std::pair<uint64_t, uint32_t>> s = ent;
            std::sort(s.begin(), s.end());
            if (keep == 0) {
            } else if (keep == ent.size()) {
                out = ent;
            } else {
                uint64_t th = s[keep - 1].first & ~1ULL;
                uint32_t cut = uint32_t(s[keep - 1].first >> 53);
                std::vector<std::pair<uint64_t, uint32_t>> bnd, mid, eq;
                for (auto &e : ent) {
                    uint32_t b = uint32_t(e.first >> 53);
                    if (b < cut) out.push_back(e);
                    else if (b == cut) {
                        bnd.push_back(e);
                        if ((e.first & ~1ULL) < th) mid.push_back(e);
                        else if ((e.first & ~1ULL) == th) eq.push_back(e);
                    }
                }
                if (out.size() + bnd.size() == keep) {
                    out.insert(out.end(), bnd.begin(), bnd.end());
                } else {
                    out.insert(out.end(), mid.begin(), mid.end());
                    for (size_t j = 0; j < eq.size() && out.size() < keep; ++j) out.push_back(eq[j]);
                }
            }
        }
        for (size_t i = 0; i < out.size(); ++i) {
            uint32_t id; float v; unpack_key(out[i].first, id, v);
            oid[size_t(r) * kout + i] = id;
            oval[size_t(r) * kout + i] = v;
        }
    }
}

using Fn = void (*)(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t,
                    uint32_t *, float *, bool);

static long long g_cases = 0, g_fail_base = 0, g_fail_oracle = 0;
static std::map<std::string,long long> g_fail_tag;
static std::string g_first_fail;

static bool cmp_bits(const std::vector<uint32_t> &a_id, const std::vector<float> &a_v,
                     const std::vector<uint32_t> &b_id, const std::vector<float> &b_v) {
    if (a_id != b_id) return false;
    for (size_t i = 0; i < a_v.size(); ++i)
        if (fbits(a_v[i]) != fbits(b_v[i])) return false;
    return true;
}

static void run_case(const char *tag, const std::vector<uint32_t> &rid,
                     const std::vector<float> &rv, uint32_t rows, uint32_t kpr, uint32_t kout,
                     bool ordered, Fn fn = &cand::dspine2_merge_topk,
                     bool check_oracle = true, bool check_base = true) {
    std::vector<uint32_t> oi(size_t(rows) * kout), oib(size_t(rows) * kout), oo(size_t(rows) * kout);
    std::vector<float> ov(size_t(rows) * kout), ovb(size_t(rows) * kout), ovo(size_t(rows) * kout);
    fn(rid.data(), rv.data(), rows, kpr, kout, oi.data(), ov.data(), ordered);
    ++g_cases;
    if (check_base) {
        base_ref::dspine2_merge_topk(rid.data(), rv.data(), rows, kpr, kout, oib.data(), ovb.data(), ordered);
        if (!cmp_bits(oi, ov, oib, ovb)) {
            ++g_fail_base;
            if (g_first_fail.empty()) {
                char b[256];
                std::snprintf(b, sizeof(b), "DIFF vs base tag=%s rows=%u kpr=%u kout=%u ord=%d",
                              tag, rows, kpr, kout, int(ordered));
                g_first_fail = b;
            }
        }
    }
    if (check_oracle) {
        oracle(rid, rv, rows, kpr, kout, ordered, oo, ovo);
        bool bad = false;
        if (!ordered) {
            for (uint32_t r = 0; r < rows && !bad; ++r) {
                bool high = false;
                for (unsigned rk = 0; rk < 3; ++rk)
                    for (uint32_t i = 0; i < kpr; ++i) {
                        size_t ix = size_t(rk) * rows * kpr + size_t(r) * kpr + i;
                        if (rid[ix] >= 0x80000000u) high = true;
                    }
                if (high) continue; // generic high-ID fallback: cand==base verified; comparator ties arbitrary
                for (uint32_t i = 0; i < kout; ++i) {
                    size_t ix = size_t(r) * kout + i;
                    if (oi[ix] != oo[ix] || fbits(ov[ix]) != fbits(ovo[ix])) { bad = true; break; }
                }
            }
        } else {
            // Exact top-k multiset; radix path (keep>64 and all ids<2^18) sorts on key&~1
            // stably/non-decreasingly and may keep ±0 relative order from selection.
            // Short/std::sort path is fully sorted by key including nz bit.
            bool std_sort_path = (kout <= 64u) || (kpr * 3u > kout && kout <= 1u);
            // compute or_id & selected exact multiset
            for (uint32_t r = 0; r < rows && !bad; ++r) {
                bool high = false;
                for (unsigned rk = 0; rk < 3; ++rk)
                    for (uint32_t i = 0; i < kpr; ++i) {
                        size_t ix = size_t(rk) * rows * kpr + size_t(r) * kpr + i;
                        if (rid[ix] >= 0x80000000u) high = true;
                    }
                if (high) continue;
                std::vector<uint64_t> got, exp;
                for (uint32_t i = 0; i < kout; ++i) {
                    uint32_t gid = oi[size_t(r) * kout + i];
                    float gv = ov[size_t(r) * kout + i];
                    uint64_t gk = (gid == UINT32_MAX && !std::isfinite(gv)) ? UINT64_MAX
                                                                            : key_of(gv, gid);
                    got.push_back(gk);
                    uint32_t eid = oo[size_t(r) * kout + i];
                    float ev = ovo[size_t(r) * kout + i];
                    uint64_t ek = (eid == UINT32_MAX && !std::isfinite(ev)) ? UINT64_MAX
                                                                             : key_of(ev, eid);
                    exp.push_back(ek);
                }
                std::vector<uint64_t> gs = got, es = exp;
                std::sort(gs.begin(), gs.end());
                std::sort(es.begin(), es.end());
                if (gs != es) { bad = true; break; }
                // non-sentinel keys must be non-decreasing by masked key in ordered mode
                bool saw_sent = false; uint64_t prev = 0; bool have = false;
                for (uint64_t k : got) {
                    if (k == UINT64_MAX) { saw_sent = true; continue; }
                    if (saw_sent) { bad = true; break; }
                    uint64_t mk = k & ~1ULL;
                    if (have && mk < prev) { bad = true; break; }
                    prev = mk; have = true;
                }
                if (bad) break;
                // If all keys fit std::sort path (or_id>=2^18 or keep<=64), require exact order.
                uint32_t or_id = 0;
                for (unsigned rk = 0; rk < 3; ++rk)
                    for (uint32_t i = 0; i < kpr; ++i) {
                        size_t ix = size_t(rk) * rows * kpr + size_t(r) * kpr + i;
                        if (rid[ix] != UINT32_MAX && std::isfinite(rv[ix])) or_id |= rid[ix];
                    }
                (void)std_sort_path;
                if (kout <= 64u || or_id >= (1u << 18)) {
                    if (!cmp_bits(oi, ov, oo, ovo)) {
                        // compare this row only
                        for (uint32_t i = 0; i < kout; ++i) {
                            uint32_t gid = oi[size_t(r) * kout + i];
                            float gv = ov[size_t(r) * kout + i];
                            uint32_t eid = oo[size_t(r) * kout + i];
                            float ev = ovo[size_t(r) * kout + i];
                            if (gid != eid || fbits(gv) != fbits(ev)) { bad = true; break; }
                        }
                    }
                }
            }
        }
        if (bad) {
            ++g_fail_oracle;
            g_fail_tag[tag]++;
            if (g_first_fail.empty()) {
                char b[256];
                std::snprintf(b, sizeof(b), "DIFF vs oracle tag=%s rows=%u kpr=%u kout=%u ord=%d",
                              tag, rows, kpr, kout, int(ordered));
                g_first_fail = b;
            }
        }
    }
}

static uint32_t splitmix32(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return uint32_t((z ^ (z >> 31)) >> 16);
}
static float rand_finite_score(uint64_t &s, int mode) {
    uint32_t m = splitmix32(s);
    switch (mode) {
    case 0: { // normal-ish float, wide exponent
        uint32_t exp = (m % 254u) + 1u;
        uint32_t mant = splitmix32(s) & 0x7fffffu;
        uint32_t sign = (splitmix32(s) & 1u) << 31;
        return bitsf(sign | (exp << 23) | mant);
    }
    case 1: { // quantized ties incl signed zeros
        static const float pool[] = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 0.5f,
                                     1e-45f, -1e-45f, 3.4028235e38f, -3.4028235e38f,
                                     1.17549435e-38f, -1.17549435e-38f};
        return pool[m % (sizeof(pool) / sizeof(pool[0]))];
    }
    case 2: { // very tight cluster: same exponent & top mantissa bits
        uint32_t lo = m & 0xffu;
        return bitsf((0x3f800000u) + lo);
    }
    case 3: { // subnormals only +/- zero
        uint32_t mant = m & 0x7fffffu;
        return bitsf(((m >> 24) & 1u ? 0x80000000u : 0u) | (mant == 0 ? 0 : mant));
    }
    default: { // all equal +0/-0 mix
        return (m & 1u) ? -0.0f : 0.0f;
    }
    }
}

int main(int argc, char **argv) {
    uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 0x123456789ULL;
    // ---- Targeted edge cases ----
    {
        // Signed-zero boundary tie class with duplicated ids and ±0 interleaved.
        const uint32_t k = 128;
        for (int variant = 0; variant < 6; ++variant) {
            std::vector<uint32_t> ids(3 * k), ids_r(3 * k);
            std::vector<float> vals(3 * k), vals_r(3 * k);
            for (uint32_t i = 0; i < 3 * k; ++i) {
                ids[i] = (variant == 0) ? 7u : (variant == 1 ? 300u : (i % 5u));
                vals[i] = ((i + variant) & 1u) ? -0.0f : 0.0f;
            }
            // variant 2: distinct ids but equal scores; variant 3: all -0 with distinct ids
            if (variant == 2) for (uint32_t i = 0; i < 3 * k; ++i) { ids[i] = i % 11u; vals[i] = 1.5f; }
            if (variant == 3) for (uint32_t i = 0; i < 3 * k; ++i) { ids[i] = i; vals[i] = -0.0f; }
            if (variant == 4) for (uint32_t i = 0; i < 3 * k; ++i) { ids[i] = i; vals[i] = (i & 1u) ? 0.0f : -0.0f; }
            if (variant == 5) for (uint32_t i = 0; i < 3 * k; ++i) { ids[i] = (i / 3u); vals[i] = (i & 1u) ? 0.0f : -0.0f; }
            for (uint32_t kout : {65u, 96u, 127u, 128u}) {
                run_case("signedzero", ids, vals, 1, k, kout, false);
                run_case("signedzero_ord", ids, vals, 1, k, kout, true);
            }
            // multi-row identical case
            run_case("signedzero_rows", ids, vals, 1, k, k, false);
        }
    }
    {
        // Exceptional floats / ids at row positions incl first/mid/last, mixed with fast rows.
        const uint32_t rows = 8, k = 128;
        for (uint32_t bad_row : {0u, 3u, 7u}) {
            std::vector<uint32_t> ids(3 * rows * k);
            std::vector<float> vals(3 * rows * k);
            uint64_t s = 0xabc000 + bad_row;
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = splitmix32(s) % 50000u;
                vals[i] = rand_finite_score(s, 1);
            }
            size_t off = size_t(bad_row) * k;
            for (int kind = 0; kind < 6; ++kind) {
                auto ri = ids;
                auto rv = vals;
                if (kind == 0) rv[off + 5] = std::numeric_limits<float>::quiet_NaN();
                if (kind == 1) rv[size_t(rows) * k + off + 9] = INFINITY;
                if (kind == 2) rv[2 * size_t(rows) * k + off + 11] = -INFINITY;
                if (kind == 3) ri[off + 1] = UINT32_MAX;
                if (kind == 4) ri[size_t(rows) * k + off + 2] = 0x80000000u;
                if (kind == 5) { ri[2 * size_t(rows) * k + off + 3] = 0x80000001u; rv[2 * size_t(rows) * k + off + 3] = 42.0f; }
                run_case("exceptional", ri, rv, rows, k, k, false);
                run_case("exceptional_ord", ri, rv, rows, k, k, true);
            }
        }
    }
    {
        // Single-rank concentration, duplicate keys at boundary, and all-equal scores.
        const uint32_t k = 257;
        std::vector<uint32_t> ids(3 * k); std::vector<float> vals(3 * k);
        for (uint32_t r = 0; r < 3; ++r)
            for (uint32_t i = 0; i < k; ++i) {
                ids[r * k + i] = (r == 2) ? 1000u + i : 10u + i;
                vals[r * k + i] = (r == 2) ? 1.25f : (1.0f + float(i % 17) * 0.001f);
            }
        for (uint32_t kout : {65u, 100u, 256u, 257u, 400u, 771u})
            run_case("concentrated", ids, vals, 1, k, kout, false);
        for (uint32_t i = 0; i < 3 * k; ++i) { ids[i] = 5u + (i % 13u); vals[i] = 4.0f; }
        for (uint32_t kout : {65u, 300u, 600u, 770u})
            run_case("alldup", ids, vals, 1, k, kout, false);
    }
    {
        // kpr/kout bounds: fast threshold, fallback > cap, kout>=n_valid, kout<=64.
        for (uint32_t kpr : {65u, 66u, 100u, 128u, 255u, 256u, 257u, 513u, 1024u}) {
            uint64_t s = 0x777100u + kpr;
            std::vector<uint32_t> ids(3 * kpr); std::vector<float> vals(3 * kpr);
            for (uint32_t i = 0; i < 3 * kpr; ++i) {
                ids[i] = splitmix32(s) % 100000u;
                vals[i] = rand_finite_score(s, int(s % 5));
            }
            std::vector<uint32_t> kouts = {65u, std::min(257u, kpr), kpr};
            if (3 * kpr > 130) kouts.push_back(3 * kpr - 1);
            if (3 * kpr > 65) kouts.push_back(3 * kpr);
            if (kpr >= 300) kouts.push_back(kpr + 100u);
            for (uint32_t kout : kouts)
                if (kout > 0 && kout <= 2000) run_case("bounds", ids, vals, 1, kpr, kout, false);
            run_case("bounds_ord", ids, vals, 1, kpr, std::min(kpr, 1024u), true);
        }
        // kpr > cap and kout > cap generic; rows=0; empty/sentinel-only row.
        uint32_t kpr = 1025;
        std::vector<uint32_t> ids(3 * kpr, 1u); std::vector<float> vals(3 * kpr, 2.0f);
        run_case("overcap_kpr", ids, vals, 1, kpr, 1024, false);
        run_case("kout_overcap", ids, vals, 1, 100, 1025, false);
        run_case("rows0", ids, vals, 0, 1024, 1024, false);
        std::vector<uint32_t> empty_ids(3 * 100, UINT32_MAX);
        std::vector<float> empty_vals(3 * 100, -INFINITY);
        run_case("empty_row", empty_ids, empty_vals, 1, 100, 100, false);
    }
    // ---- Randomized differential sweep ----
    for (int mode = 0; mode < 5; ++mode) {
        for (uint32_t kpr : {65u, 96u, 128u, 193u, 256u, 400u, 513u, 700u, 1024u}) {
            for (uint32_t rows : {1u, 2u, 3u, 7u, 16u}) {
                uint64_t s = seed ^ (uint64_t(mode) << 40) ^ (uint64_t(kpr) << 8) ^ (rows * 131u);
                std::vector<uint32_t> ids(3 * rows * kpr);
                std::vector<float> vals(3 * rows * kpr);
                const uint32_t id_mod = (mode == 1 || mode == 4) ? 19u : 0x7ffffffeu;
                for (size_t i = 0; i < ids.size(); ++i) {
                    ids[i] = id_mod == 0x7ffffffeu ? (splitmix32(s) & 0x7ffffffeu) % 2000000u
                                                   : splitmix32(s) % id_mod;
                    vals[i] = rand_finite_score(s, mode);
                }
                uint32_t kouts[3] = {kpr, std::max(65u, kpr / 2u), std::min(1024u, (2u * kpr) / 3u + 65u)};
                for (uint32_t kout : kouts) {
                    if (kout <= 64u || kout >= 3u * kpr) continue;
                    run_case("rand", ids, vals, rows, kpr, kout, false);
                }
                run_case("rand_ord", ids, vals, rows, kpr, kpr, true);
            }
        }
    }
    std::printf("cases=%lld diff_base=%lld diff_oracle=%lld first=%s\n",
                g_cases, g_fail_base, g_fail_oracle,
                g_first_fail.empty() ? "-" : g_first_fail.c_str());
    for (auto &kv : g_fail_tag) std::printf("oracle_fail_tag %s=%lld\n", kv.first.c_str(), kv.second);

    // ---- Mutation controls: each mutant must be caught by the same case sweep ----
    struct Mut { const char *name; Fn fn; };
    Mut muts[] = {
        {"thresh_nomask", &mut_thresh_nomask::dspine2_merge_topk},
        {"keep_off1", &mut_keep_off1::dspine2_merge_topk},
        {"no_highid", &mut_no_highid::dspine2_merge_topk},
        {"narrow_shift", &mut_narrow_shift::dspine2_merge_topk},
        {"compact_le", &mut_compact_le::dspine2_merge_topk},
        {"narrow_rank", &mut_narrow_rank::dspine2_merge_topk},
        {"boundary_rev", &mut_boundary_rev::dspine2_merge_topk},
        {"nth_off", &mut_nth_off::dspine2_merge_topk},
    };
    for (auto &m : muts) {
        long long caught = 0;
        // targeted exceptional / high-ID controls first, then random corpus
        for (int ek = 0; ek < 5 && caught == 0; ++ek) {
            const uint32_t kpr = 128, rows = 2;
            std::vector<uint32_t> ids(3 * rows * kpr);
            std::vector<float> vals(3 * rows * kpr);
            uint64_t s = 0x9090ULL + ek;
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = splitmix32(s) % 500u;
                vals[i] = rand_finite_score(s, 1);
            }
            size_t bad = size_t(rows) * kpr;
            if (ek == 0) ids[bad + 7] = 0x80000000u;
            if (ek == 1) ids[bad + 8] = 0x80000001u;
            if (ek == 2) vals[bad + 9] = NAN;
            if (ek == 3) vals[2 * size_t(rows) * kpr + 4] = INFINITY;
            if (ek == 4) { ids[bad + 10] = UINT32_MAX; vals[bad + 10] = 3.0f; }
            for (uint32_t kout : {kpr, 100u}) {
                std::vector<uint32_t> oi(size_t(rows) * kout), bi(size_t(rows) * kout);
                std::vector<float> ov(size_t(rows) * kout), bv(size_t(rows) * kout);
                m.fn(ids.data(), vals.data(), rows, kpr, kout, oi.data(), ov.data(), false);
                base_ref::dspine2_merge_topk(ids.data(), vals.data(), rows, kpr, kout,
                                             bi.data(), bv.data(), false);
                if (!cmp_bits(oi, ov, bi, bv)) { ++caught; break; }
            }
        }
        if (!caught) {
        for (int mode = 0; mode < 5 && caught == 0; ++mode) {
            for (uint32_t kpr : {65u, 128u, 257u, 513u, 1024u}) {
                for (uint32_t rows : {1u, 4u}) {
                    uint64_t s = 0x5151ULL ^ (uint64_t(mode) << 32) ^ kpr ^ (rows << 20);
                    std::vector<uint32_t> ids(3 * rows * kpr);
                    std::vector<float> vals(3 * rows * kpr);
                    for (size_t i = 0; i < ids.size(); ++i) {
                        ids[i] = splitmix32(s) % 97u;
                        vals[i] = rand_finite_score(s, mode);
                    }
                    uint32_t kouts[2] = {kpr, std::min(1024u, 65u + kpr / 2u)};
                    for (uint32_t kout : kouts) {
                        if (kout <= 64u || kout >= 3u * kpr) continue;
                        std::vector<uint32_t> oi(size_t(rows) * kout), bi(size_t(rows) * kout);
                        std::vector<float> ov(size_t(rows) * kout), bv(size_t(rows) * kout);
                        m.fn(ids.data(), vals.data(), rows, kpr, kout, oi.data(), ov.data(), false);
                        base_ref::dspine2_merge_topk(ids.data(), vals.data(), rows, kpr, kout,
                                                     bi.data(), bv.data(), false);
                        if (!cmp_bits(oi, ov, bi, bv)) { ++caught; break; }
                    }
                    if (caught) break;
                }
                if (caught) break;
            }
        }
        }
        std::printf("mutant=%-16s caught=%lld\n", m.name, caught);
    }

    // ---- Host timing of actual caller shapes (unordered k=1024; bs=1/8/16 => rows 8/64/128) ----
    for (uint32_t brows : {8u, 64u, 128u}) {
        const uint32_t k = 1024;
        uint64_t s = 0xfeedbeefULL + brows;
        std::vector<uint32_t> ids(3 * brows * k);
        std::vector<float> vals(3 * brows * k);
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = splitmix32(s) & 0x7fffff;
            vals[i] = rand_finite_score(s, 0);
        }
        std::vector<uint32_t> oi(size_t(brows) * k), bi(size_t(brows) * k);
        std::vector<float> ov(size_t(brows) * k), bv(size_t(brows) * k);
        auto bench = [&](Fn fn, const char *name) {
            for (int w = 0; w < 4; ++w)
                fn(ids.data(), vals.data(), brows, k, k, oi.data(), ov.data(), false);
            auto t0 = std::chrono::steady_clock::now();
            const int reps = brows <= 16 ? 600 : (brows <= 64 ? 300 : 150);
            for (int i = 0; i < reps; ++i)
                fn(ids.data(), vals.data(), brows, k, k, oi.data(), ov.data(), false);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
            std::printf("bench %-4s rows=%u k=%u host_ms=%.4f\n", name, brows, k, ms);
        };
        bench(&cand::dspine2_merge_topk, "cand");
        bench(&base_ref::dspine2_merge_topk, "base");
    }
    return (g_fail_base || g_fail_oracle) ? 1 : 0;
}
