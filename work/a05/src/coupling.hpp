#pragma once
// A05: overlap couplings against the exact discrete law of the reference-v8 verify row.
//
// Every law here is an exact integer count over a finite draw lattice. The
// unmodified draft row consumes two lattice draws (accept, then residual), so its
// emitted law has atoms that are multiples of L^-2; a one-draw scheme can only
// realise multiples of L^-1. That divisibility gap is the exactness obstruction.

#include "rows.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace a05 {

using u128 = unsigned __int128;

// Unmodified two-draw law over the composite lattice of size L^2:
//   emit = draft token d if k1 < A, else residual_token(k2).
struct TwoDrawLaw {
    uint64_t L = 0;
    uint64_t A = 0;              // accepting lattice points
    std::vector<uint64_t> B;     // residual counts per token over the L lattice
    uint32_t d = 0;

    u128 count(uint32_t i) const {
        return u128(A) * u128(L) * (i == d ? 1 : 0) + u128(L - A) * u128(B[i]);
    }
    u128 total() const { return u128(L) * u128(L); }
    std::vector<u128> counts() const {
        std::vector<u128> c(B.size());
        for (size_t i = 0; i < c.size(); ++i) c[i] = count(uint32_t(i));
        return c;
    }
};

// Materialised fused CDF over the composite lattice: one prefix array, one binary
// search, no accept/reject branch. Arrangement: the whole draft-token atom first
// (the maximal overlap block), then the remaining tokens in index order.
struct FusedCoupled {
    std::vector<uint32_t> order;   // token order in the fused CDF
    std::vector<u128> prefix;      // prefix[k] = composite points below order[k]
    u128 total = 0;

    void build(const TwoDrawLaw &law) {
        order.clear();
        order.push_back(law.d);
        for (uint32_t i = 0; i < uint32_t(law.B.size()); ++i)
            if (i != law.d) order.push_back(i);
        prefix.assign(order.size() + 1, 0);
        u128 acc = 0;
        for (size_t k = 0; k < order.size(); ++k) {
            acc += law.count(order[k]);
            prefix[k + 1] = acc;
        }
        total = acc;
    }

    uint32_t emit(u128 K) const {
        size_t lo = 0, hi = order.size();
        while (lo + 1 < hi) {
            const size_t m = lo + (hi - lo) / 2;
            if (prefix[m] <= K) lo = m;
            else hi = m;
        }
        return order[lo];
    }
};

// Exact total variation between two laws given as counts over one common denominator.
inline double tv_from_counts(const std::vector<u128> &a, const std::vector<u128> &b, u128 denom) {
    u128 diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const u128 x = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
        diff += x;
    }
    return double(diff) / double(denom) / 2.0;
}

// Lower bound on the total variation of ANY one-draw scheme against a two-draw law:
// every atom must sit on the 1/L grid, so the per-atom error is at least the distance
// from N_i/L^2 to the nearest multiple of 1/L. No one-draw construction can beat this.
inline double one_draw_lower_bound_tv(const TwoDrawLaw &law) {
    u128 sum = 0;
    for (size_t i = 0; i < law.B.size(); ++i) {
        const u128 N = law.count(uint32_t(i));
        const uint64_t r = uint64_t(N % u128(law.L));
        const uint64_t dist = r <= law.L - r ? r : law.L - r;
        sum += u128(dist);
    }
    return double(sum) / double(law.total()) / 2.0;
}

inline std::string u128_str(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v) {
        s.push_back(char('0' + int(v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

} // namespace a05
