// v02 shared machinery: accounting, packet fabric, rigorous intervals, and the
// translated ordered-fold packets used only on the exact repair path.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

using namespace std;
using U = uint64_t;

constexpr int V = 129280, RANKS = 3, BLOCK = 256;
constexpr U phi = 0x9e3779b97f4a7c15ULL, domain = 0xD1B54A32D192ED03ULL;
constexpr double UNIT = 0x1.0p-53;   // binary64 round-to-nearest unit roundoff
constexpr int INLINE_MAX = 96;       // HM_RDMA_INLINE_MAX_BYTES

// ------------------------------------------------------------------ accounting
struct Acct {
    long rounds = 0, inline_x = 0, allgather = 0;
    long bytes_rank = 0;   // sum over rounds of one rank's field length
    long copies = 0;       // host staging bytes (device to host)
    long visits = 0;       // vocabulary element visits, aggregate over ranks
    long exps = 0;         // exp() evaluations, aggregate over ranks
    long syncs = 0;        // producer waits
    long rows = 0, draws = 0;
    long cert_hit = 0, cert_miss = 0, repairs = 0, packet_miss = 0;
    long dec_hit = 0, dec_miss = 0;
    long fallback_rows = 0, terminal = 0;
    void round(int len) {
        ++rounds;
        if (len <= INLINE_MAX) ++inline_x; else ++allgather;
        bytes_rank += len;
    }
    void print(const char *label) const {
        cout << label << " rounds=" << rounds << " inline=" << inline_x << " allgather=" << allgather
             << " bytes_rank=" << bytes_rank << " bytes_agg=" << 6 * bytes_rank
             << " copies=" << copies << " visits=" << visits << " exps=" << exps
             << " syncs=" << syncs << " rows=" << rows << " draws=" << draws
             << " cert_hit=" << cert_hit << " cert_miss=" << cert_miss
             << " dec_hit=" << dec_hit << " dec_miss=" << dec_miss
             << " repairs=" << repairs << " packet_miss=" << packet_miss
             << " fallback_rows=" << fallback_rows << " terminal=" << terminal << "\n";
    }
};

// ---------------------------------------------------------------------- fabric
// One synchronous collective. Every rank posts a fixed-length field and then
// reads both peers' fields. 6x field length is the aggregate payload, matching
// the three-rank triangle (each rank sends its field to two peers).
struct Fabric {
    Acct &a;
    array<vector<uint8_t>, 3> post{};
    array<array<vector<uint8_t>, 3>, 3> seen{};   // seen[me][from]
    bool failed = false;                          // injected transport failure
    explicit Fabric(Acct &acct) : a(acct) {}
    void round(const array<vector<uint8_t>, 3> &msg) {
        assert(msg[0].size() == msg[1].size() && msg[1].size() == msg[2].size());
        if (failed) return;
        a.round(int(msg[0].size()));
        for (int r = 0; r < RANKS; ++r) post[r] = msg[r];
        for (int me = 0; me < RANKS; ++me)
            for (int f = 0; f < RANKS; ++f) seen[me][f] = (f == me) ? msg[me] : msg[f];
    }
};

// ------------------------------------------------------------- rigorous boxes
struct Box {
    double lo, hi;
};
inline double dn(double x) { return nextafter(x, -INFINITY); }
inline double up(double x) { return nextafter(x, INFINITY); }
// Every quantity below is a sum of nonnegative terms, so clamping lo at zero is
// sound and keeps subnormal-scale boxes from underflowing below the truth.
inline Box mk(double lo, double hi) { return {lo > 0 ? lo : 0.0, hi}; }
inline Box scale(Box b, double f) { return {mk(dn(b.lo * f), up(b.hi * f))}; }
// gamma_n for n round-to-nearest additions of nonnegative binary64 terms.
// Negative controls, all switched by -DMUTANT=<n>:
//   1 collapsed certificate box (gamma = 0): the interval stops covering the
//     ordered sum's rounding, so a certified token can be wrong;
//   2 the grouped total is treated as exact (no uncertainty for T in either the
//     interval for s or the interval for the rescaled total). Dropping only one
//     of the two is masked: the other still turns the error into a miss;
//   3 relaxed exact scan (cut <= acc): the boundary case picks the earlier token;
//   4 relaxed certificate search (cut_hi <= prefix_lo). Proved equivalent in
//     REPORT.md: the box widening keeps prefix_lo strictly below the reference
//     value, so the relaxation can only ever certify the reference's own token;
//   5 wrong carry-in for rank 2 (drops the middle shard's subtotal). Survives:
//     it only ever produces a miss or a second certifier, and both are caught by
//     the single-certifier rule and the exact repair.
#if defined(MUTANT) && MUTANT == 1
#define V02_GAM_ZERO 1
#else
#define V02_GAM_ZERO 0
#endif
#if defined(MUTANT) && MUTANT == 2
#define V02_TOTAL_EXACT 1
#else
#define V02_TOTAL_EXACT 0
#endif
#if defined(MUTANT) && MUTANT == 5
#define V02_BAD_CARRY 1
#else
#define V02_BAD_CARRY 0
#endif
#if defined(MUTANT) && MUTANT == 3
#define SCAN_LT <=
#else
#define SCAN_LT <
#endif
#if defined(MUTANT) && MUTANT == 4
#define CERT_LT <=
#else
#define CERT_LT <
#endif
// 0 emulates the collapsed box at run time, so the gap control can show that
// the witness row really does separate the two behaviours in one build.
inline double g_gam_scale = 1.0;
inline double gam(long n) {
    double x = double(n) * UNIT;
    double g = x / (1.0 - x);
    return (V02_GAM_ZERO || g_gam_scale == 0.0) ? 0.0 : g;
}

// --------------------------------------------- translated ordered-fold packets
// A shard's ordered fold is a translation of the carry-in inside one binade:
// even starts move by D grid units, odd starts by D plus a gap in {0,1,2}. One
// literal covers a single binade crossing. Rebuilt from the same arithmetic the
// reference uses; see REPORT.md for the argument and the negative controls.
constexpr U W52 = 1ULL << 52, MASK = W52 - 1, MISS = ~0ULL;
inline U bits(double x) { return bit_cast<U>(x); }
inline double fpd(U i) { return bit_cast<double>(i); }
inline U base_of(double x) { return bits(x) & ~MASK; }

inline U pack(U b, double even, double odd) {
    if (base_of(even) != b || base_of(odd) != b) return MISS;
    assert(bits(odd) >= bits(even) && bits(odd) - bits(even) <= 2);
    return (bits(even) - b) | ((bits(odd) - bits(even)) << 52);
}
inline bool advance_run(U b, U code, double &x) {
    if (code == MISS || base_of(x) != b) return false;
    U p = bits(x) & 1;
    U end = (bits(x) - p) + (code & MASK) + p * (code >> 52);
    if (end >= b + W52) return false;
    x = fpd(end);
    return true;
}
inline U compose(U b, U left, U right) {
    double x = fpd(b), y = fpd(b + 1);
    if (!advance_run(b, left, x) || !advance_run(b, left, y) ||
        !advance_run(b, right, x) || !advance_run(b, right, y)) return MISS;
    return pack(b, x, y);
}
struct Packet {
    U a = W52;        // identity code
    double literal = 0;
    U b = W52;
    bool apply(double guess, double &x) const {
        if (!advance_run(base_of(guess), a, x) || !advance_run(base_of(guess), a, guess)) return false;
        x += literal;
        return advance_run(base_of(guess + literal), b, x);
    }
};
static_assert(sizeof(Packet) == 24);
// Summarize span<const double> w folded from a guessed carry-in.
inline Packet summarize(span<const double> w, double guess, long &crossings_out) {
    Packet packet;
    int crossings = 0, i = 0, n = int(w.size());
    while (i < n) {
        U b = base_of(guess);
        double even = fpd(b), odd = fpd(b + 1);
        int lo = i;
        while (i < n && i - lo < BLOCK) {
            double y = guess + w[size_t(i)];
            if (base_of(y) != b) break;
            guess = y;
            even += w[size_t(i)];
            odd += w[size_t(i)];
            ++i;
        }
        if (lo < i) {
            U code = pack(b, even, odd);
            if (crossings < 2) {
                U &cur = crossings ? packet.b : packet.a;
                cur = compose(b, cur, code);
            }
        }
        if (i < n && i - lo < BLOCK) {
            if (++crossings == 1) packet.literal = w[size_t(i)];
            else packet.a = MISS;
            guess += w[size_t(i++)];
        }
    }
    crossings_out = crossings;
    return packet;
}
