// y08_cert.hpp - DSpine2 greedy-default decision certificate (host only, no HIP).
//
// Purpose: decide the greedy early-stop predicate
//     cum_prob[b] * step_prob[b] < min_cum_prob
// bit-identically to reference-v8's dspine2_select_token + dspine2_update_greedy_active,
// WITHOUT the per-depth bs*k_cand FP32 score allreduce.
//
// What is NOT assumed: that std::exp is correctly rounded, monotone, or accurate to any
// bound.  Every std::exp value the certificate uses is evaluated by the rank that owns the
// candidate, with the identical expression the baseline uses, so only determinism of the
// same call on the same machine is relied on.  Everything else is IEEE-754 double
// + - * / and comparison (correctly rounded, monotone) with explicit outward rounding.
//
// What IS required (new precondition, checkable): the three ranks' std::exp must be
// bit-identical.  The baseline's semantics are "rank 0's denom" (the agree exchange adopts
// the owner's decision); the certificate sums three per-rank partial sums, so a divergence
// would silently change the decision.  y08::exp_parity_digest() is the probe.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace y08 {

// ---------------------------------------------------------------------------------
// Rigorous outward rounding.  For a single correctly rounded IEEE operation,
// nextafter(result, -inf) <= exact <= nextafter(result, +inf).
// ---------------------------------------------------------------------------------
constexpr double kUlp = 0x1.0p-53;
constexpr double kInf = std::numeric_limits<double>::infinity();

inline double dn(double x) { return std::nextafter(x, -kInf); }
inline double up(double x) { return std::nextafter(x, kInf); }

// <= (1-u)^k and >= (1+u)^k for k*u < 1, using Bernoulli / geometric bounds.
inline double fp_lo_factor(uint32_t k) {
    const double ku = double(k) * kUlp;
    if (!(ku < 0.5)) return 0.0;
    return dn(1.0 - ku);
}
inline double fp_hi_factor(uint32_t k) {
    const double ku = double(k) * kUlp;
    if (!(ku < 0.5)) return kInf;
    return up(1.0 / (1.0 - ku));
}

// float32 transport enclosure: S >= 0 and f = float(S) implies S in [prevf(f), nextf(f)].
struct F32Box {
    double lo, hi;
    bool ok;
};
inline F32Box f32_box(double s) {
    F32Box b{0.0, 0.0, false};
    if (!(s >= 0.0) || !std::isfinite(s)) return b;
    if (s > double(std::numeric_limits<float>::max())) return b;
    const float f = float(s);
    // NOTE: both arguments must be float.  std::nextafter(float, double) silently resolves
    // to the double overload, which returns the next DOUBLE and makes the box far too
    // narrow at the top.  This was a real defect, caught by the soundness differential.
    const float lo = std::nextafter(f, 0.0f);
    const float hi = std::nextafter(f, std::numeric_limits<float>::infinity());
    b.lo = (lo > 0.0f) ? double(lo) : 0.0;  // S >= 0 clamps the -denorm lower edge
    b.hi = double(hi);
    b.ok = std::isfinite(b.hi);
    return b;
}

// ---------------------------------------------------------------------------------
// Payloads.  Tier 0/phase 1 reuses the existing 92-byte compact winner payload layout
// byte for byte, so no new encoder is needed on the wire.
// ---------------------------------------------------------------------------------
constexpr uint32_t kVocab = 129280u;
constexpr uint32_t kMaxSlots = 16u;
constexpr uint32_t kMaxCand = 1024u;
constexpr size_t kInlineCap = 92u;  // HM_RDMA_INLINE_MAX_BYTES (96) minus the 4-byte status

constexpr size_t kP1Bytes = 92u;
constexpr size_t kP1ScoreOff = 4u;
constexpr size_t kP1SlotOff = 68u;
constexpr size_t kP1ActiveOff = 88u;
constexpr size_t kP1ValidOff = 90u;

constexpr size_t kP2Bytes = 72u;  // status + 16 float32 partial sums + sum_mask + pad
constexpr size_t kP2SumOff = 4u;
constexpr size_t kP2MaskOff = 68u;

constexpr size_t kT2Bytes = 92u;  // status + up to 11 doubles
constexpr size_t kT2MaxSeqs = 11u;

struct CandRecord {
    float score = 0.0f;
    uint16_t slot = 0;
    bool valid = false;
    bool active = false;
};
struct CandPayload {
    uint32_t status = 0;
    std::array<CandRecord, kMaxSlots> rec{};
};

inline void put_le16(uint8_t *p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}
inline uint16_t get_le16(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline void put_le32(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}
inline uint32_t get_le32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}
inline uint32_t fbits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
inline float bits_f32(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline std::array<uint8_t, kP1Bytes> encode_p1(const CandPayload &p) {
    std::array<uint8_t, kP1Bytes> out{};
    put_le32(out.data(), p.status);
    uint16_t active_mask = 0, valid_mask = 0;
    size_t bit = 0;
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        const CandRecord &r = p.rec[i];
        put_le32(out.data() + kP1ScoreOff + 4u * i, fbits(r.score));
        const uint16_t slot = uint16_t(r.slot & 0x3ffu);
        for (size_t b = 0; b < 10u; ++b, ++bit)
            if ((slot >> b) & 1u) out[kP1SlotOff + (bit >> 3)] |= uint8_t(1u << (bit & 7u));
        if (r.active) active_mask |= uint16_t(1u << i);
        if (r.valid) valid_mask |= uint16_t(1u << i);
    }
    put_le16(out.data() + kP1ActiveOff, active_mask);
    put_le16(out.data() + kP1ValidOff, valid_mask);
    return out;
}

inline bool decode_p1(const uint8_t *d, size_t len, CandPayload &p) {
    if (len != kP1Bytes) return false;
    p = CandPayload{};
    p.status = get_le32(d);
    const uint16_t active_mask = get_le16(d + kP1ActiveOff);
    const uint16_t valid_mask = get_le16(d + kP1ValidOff);
    size_t bit = 0;
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        CandRecord &r = p.rec[i];
        r.score = bits_f32(get_le32(d + kP1ScoreOff + 4u * i));
        uint16_t slot = 0;
        for (size_t b = 0; b < 10u; ++b, ++bit)
            if ((d[kP1SlotOff + (bit >> 3)] >> (bit & 7u)) & 1u) slot |= uint16_t(1u << b);
        r.slot = slot;
        r.valid = ((valid_mask >> i) & 1u) != 0;
        r.active = ((active_mask >> i) & 1u) != 0;
    }
    return true;
}

// ---------------------------------------------------------------------------------
// Geometry: which rank owns a candidate id (split32 over kVocab, from the v8 source).
// ---------------------------------------------------------------------------------
struct Vocab {
    int size[3];
    int off[3];
};
inline Vocab make_vocab(int vocab = 129280) {
    Vocab v{};
    int blocks = vocab / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) v.size[r] = (base + (r < rem ? 1 : 0)) * 32;
    v.off[0] = 0;
    v.off[1] = v.size[0];
    v.off[2] = v.size[0] + v.size[1];
    return v;
}
inline int owner_of(uint32_t id, const Vocab &v) {
    if (id >= uint32_t(v.size[0] + v.size[1] + v.size[2])) return -1;
    if (int(id) < v.size[0]) return 0;
    if (int(id) < v.size[0] + v.size[1]) return 1;
    return 2;
}

// The baseline's merged score is (p0 + p1) + p2 with p_r = local score on rank r and 0.0f
// elsewhere.  Reproduced exactly, including the -0.0f -> +0.0f normalisation.
inline float merged_score(int rank, float local) {
    const float p0 = (rank == 0) ? local : 0.0f;
    const float p1 = (rank == 1) ? local : 0.0f;
    const float p2 = (rank == 2) ? local : 0.0f;
    const float a = p0 + p1;
    return a + p2;
}

// ---------------------------------------------------------------------------------
// Shared inputs for one depth step.
// ---------------------------------------------------------------------------------
struct StepInputs {
    uint32_t bs = 0;
    uint32_t k_cand = 0;
    uint32_t depth = 0;         // j
    uint32_t ran_mask = 0;      // sequences that ran at this depth
    const uint32_t *ids = nullptr;      // bs*k_cand, replicated on every rank
    const float *dots = nullptr;        // bs*k_cand, THIS rank's local score array
    const uint32_t *counts = nullptr;   // batch.slots[b].count
    const uint32_t *target_k = nullptr; // per-sequence target depth
};

// ---------------------------------------------------------------------------------
// Tier 0 / phase 1: per-rank local best over owned, valid candidates.
// ---------------------------------------------------------------------------------
inline bool build_p1(const StepInputs &in, const Vocab &v, uint32_t rank, CandPayload &p) {
    p = CandPayload{};
    p.status = 0;
    for (uint32_t b = 0; b < in.bs && b < kMaxSlots; ++b) {
        const bool proc = (in.depth < in.target_k[b]) && ((in.ran_mask >> b) & 1u);
        p.rec[b].active = proc && (in.depth + 1u < in.target_k[b]);
        if (!proc) continue;
        bool found = false;
        float best_v = 0.0f;
        uint32_t best_id = 0;
        uint16_t best_slot = 0;
        for (uint32_t c = 0; c < in.k_cand; ++c) {
            const size_t idx = size_t(b) * in.k_cand + c;
            const uint32_t id = in.ids[idx];
            if (id >= kVocab) continue;
            if (owner_of(id, v) != int(rank)) continue;
            const float s = merged_score(int(rank), in.dots[idx]);
            if (!std::isfinite(s)) continue;
            if (!found || s > best_v || (s == best_v && id < best_id)) {
                found = true;
                best_v = s;
                best_id = id;
                best_slot = uint16_t(c);
            }
        }
        if (found) {
            p.rec[b].valid = true;
            p.rec[b].score = best_v;
            p.rec[b].slot = best_slot;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------
// Tier 0 combine: exact token, exact best_v, and a rigorous LOWER bound on denom.
// Identical on every rank: the only std::exp calls use arguments every rank holds.
// ---------------------------------------------------------------------------------
struct Tier0 {
    uint32_t status = 0;
    uint32_t active_before = 0;   // replicated: ran && depth+1 < target_k
    std::array<uint32_t, kMaxSlots> tokens{};
    std::array<bool, kMaxSlots> processed{};
    std::array<bool, kMaxSlots> have{};
    std::array<float, kMaxSlots> best_v{};      // exact baseline best_v (== max score)
    std::array<double, kMaxSlots> denom_lo{};   // rigorous lower bound on the baseline denom
    std::array<double, kMaxSlots> e_max{};      // the argmax term, computed exactly
};

inline uint32_t min_nonzero_status(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t v[3] = {a, b, c};
    std::sort(v, v + 3);
    for (uint32_t x : v)
        if (x != 0u) return x;
    return 0u;
}

inline Tier0 combine_p1(const StepInputs &in, const Vocab &v,
                        const std::array<CandPayload, 3> &by_rank) {
    Tier0 t{};
    t.status = min_nonzero_status(by_rank[0].status, by_rank[1].status, by_rank[2].status);
    if (t.status != 0u) return t;
    const uint32_t owner_rank = 0u;  // greedy: step_owner == 0 (dspine2.cpp:2060)
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t b = 0; b < in.bs; ++b) {
            const CandRecord &rec = by_rank[r].rec[b];
            if (rec.active != by_rank[owner_rank].rec[b].active) {
                t.status = 9u;  // E_PROTOCOL
                return t;
            }
            if (!rec.valid) continue;
            if (rec.slot >= in.k_cand) {
                t.status = 9u;
                return t;
            }
            const uint32_t id = in.ids[size_t(b) * in.k_cand + rec.slot];
            if (id >= kVocab || owner_of(id, v) != int(r) || !std::isfinite(rec.score)) {
                t.status = 9u;
                return t;
            }
        }
    }
    uint32_t allowed = 0;
    for (uint32_t b = 0; b < in.bs; ++b)
        if ((in.ran_mask & (1u << b)) && in.depth + 1u < in.target_k[b]) allowed |= (1u << b);
    for (uint32_t b = 0; b < in.bs; ++b)
        if (by_rank[owner_rank].rec[b].active) t.active_before |= (1u << b);
    if (t.active_before & ~allowed) {
        t.status = 9u;
        return t;
    }
    for (uint32_t b = 0; b < in.bs; ++b) {
        const bool proc = (in.depth < in.target_k[b]) && ((in.ran_mask >> b) & 1u);
        if (!proc) continue;
        t.processed[b] = true;
        bool found = false;
        float bs_v = 0.0f;
        uint32_t best_id = 0;
        for (uint32_t r = 0; r < 3u; ++r) {
            const CandRecord &rec = by_rank[r].rec[b];
            if (!rec.valid) continue;
            const uint32_t id = in.ids[size_t(b) * in.k_cand + rec.slot];
            if (!found || rec.score > bs_v || (rec.score == bs_v && id < best_id)) {
                found = true;
                bs_v = rec.score;
                best_id = id;
            }
        }
        if (!found) {
            t.status = 2u;  // E_HIP: no valid candidate anywhere, as in the baseline
            return t;
        }
        t.have[b] = true;
        t.tokens[b] = best_id;
        t.best_v[b] = bs_v;
        // Tier 0 lower bound: the three per-rank best terms are exact baseline terms.
        double e_max = std::exp(double(bs_v) - double(bs_v));
        double s = 0.0;
        for (uint32_t r = 0; r < 3u; ++r) {
            const CandRecord &rec = by_rank[r].rec[b];
            if (!rec.valid) continue;
            s += std::exp(double(rec.score) - double(bs_v));
        }
        // s >= (exact 3-term sum) * (1-u)^2, so the exact sum >= s / (1+u)^2.
        const double s_lo = dn(s / fp_hi_factor(2u));
        const double d_lo = dn(fp_lo_factor(in.k_cand - 1u) * s_lo);
        t.e_max[b] = e_max;
        t.denom_lo[b] = (e_max > d_lo) ? e_max : d_lo;
    }
    return t;
}

// ---------------------------------------------------------------------------------
// Tier 1 / phase 2: per-rank partial sum of the SAME exp terms, with the exact best_v.
// ---------------------------------------------------------------------------------
inline double local_partial_sum(const StepInputs &in, const Vocab &v, uint32_t rank,
                                uint32_t b, float best_v) {
    double s = 0.0;
    for (uint32_t c = 0; c < in.k_cand; ++c) {
        const size_t idx = size_t(b) * in.k_cand + c;
        const uint32_t id = in.ids[idx];
        if (id >= kVocab) continue;
        if (owner_of(id, v) != int(rank)) continue;
        const float sc = merged_score(int(rank), in.dots[idx]);
        if (!std::isfinite(sc)) continue;
        s += std::exp(double(sc) - double(best_v));
    }
    return s;
}

struct P2Payload {
    uint32_t status = 0;
    std::array<float, kMaxSlots> sums{};
    uint16_t sum_mask = 0;
};
inline std::array<uint8_t, kP2Bytes> encode_p2(const P2Payload &p) {
    std::array<uint8_t, kP2Bytes> out{};
    put_le32(out.data(), p.status);
    for (uint32_t i = 0; i < kMaxSlots; ++i)
        put_le32(out.data() + kP2SumOff + 4u * i, fbits(p.sums[i]));
    put_le16(out.data() + kP2MaskOff, p.sum_mask);
    return out;
}
inline bool decode_p2(const uint8_t *d, size_t len, P2Payload &p) {
    if (len != kP2Bytes) return false;
    p = P2Payload{};
    p.status = get_le32(d);
    for (uint32_t i = 0; i < kMaxSlots; ++i) p.sums[i] = bits_f32(get_le32(d + kP2SumOff + 4u * i));
    p.sum_mask = get_le16(d + kP2MaskOff);
    return true;
}

// Tier 2 payload: raw doubles for an ordered ambiguous set (all ranks know the set).
struct T2Payload {
    uint32_t status = 0;
    uint32_t count = 0;
    std::array<double, kT2MaxSeqs> sums{};
};
inline std::array<uint8_t, kT2Bytes> encode_t2(const T2Payload &p) {
    std::array<uint8_t, kT2Bytes> out{};
    put_le32(out.data(), p.status);
    for (uint32_t i = 0; i < p.count && i < kT2MaxSeqs; ++i) {
        uint64_t u;
        std::memcpy(&u, &p.sums[i], sizeof(u));
        for (int k = 0; k < 8; ++k) out[kP2SumOff + 8u * i + size_t(k)] = uint8_t(u >> (8 * k));
    }
    return out;
}
inline bool decode_t2(const uint8_t *d, size_t len, T2Payload &p) {
    if (len != kT2Bytes) return false;
    p = T2Payload{};
    p.status = get_le32(d);
    p.count = kT2MaxSeqs;
    for (uint32_t i = 0; i < kT2MaxSeqs; ++i) {
        uint64_t u = 0;
        for (int k = 0; k < 8; ++k) u |= uint64_t(d[kP2SumOff + 8u * i + size_t(k)]) << (8 * k);
        std::memcpy(&p.sums[i], &u, sizeof(u));
    }
    return true;
}

// ---------------------------------------------------------------------------------
// Interval decision machinery.
// ---------------------------------------------------------------------------------
struct DenomBox {
    double lo = 0.0, hi = kInf;
    bool ok = false;  // false => the box is unusable, treat as ambiguous
};

// Combine three per-rank partial-sum boxes into a box for the baseline's denom.
// exact_sums=true means the values are raw doubles (Tier 2); false means float32 boxes.
inline DenomBox denom_box(const std::array<double, 3> &lo, const std::array<double, 3> &hi,
                          bool all_ok, uint32_t k_cand, double e_max) {
    DenomBox d{};
    if (!all_ok) return d;
    double t_lo = 0.0, t_hi = 0.0;
    for (int r = 0; r < 3; ++r) {
        t_lo = dn(t_lo + lo[size_t(r)]);
        t_hi = up(t_hi + hi[size_t(r)]);
    }
    // The two FP additions can themselves round: the real sum of the three bounds is
    // >= t_lo/(1+u)^2 and <= t_hi/(1-u)^2.
    t_lo = dn(t_lo / fp_hi_factor(2u));
    t_hi = up(t_hi / fp_lo_factor(2u));
    const double d_lo = dn(fp_lo_factor(k_cand - 1u) * t_lo);
    const double d_hi = up(fp_hi_factor(k_cand - 1u) * t_hi);
    d.lo = (e_max > d_lo) ? e_max : d_lo;
    d.hi = d_hi;
    d.ok = std::isfinite(d_hi) && d.hi > 0.0;
    return d;
}

inline void f32_boxes(const std::array<float, 3> &sums, uint32_t k_cand,
                      std::array<double, 3> &lo, std::array<double, 3> &hi, bool &ok) {
    ok = true;
    for (int r = 0; r < 3; ++r) {
        const F32Box bx = f32_box(double(sums[size_t(r)]));
        if (!bx.ok) {
            ok = false;
            return;
        }
        lo[size_t(r)] = dn(bx.lo / fp_hi_factor(k_cand - 1u));
        hi[size_t(r)] = up(bx.hi / fp_lo_factor(k_cand - 1u));
        if (!std::isfinite(hi[size_t(r)])) {
            ok = false;
            return;
        }
    }
}

inline void f64_boxes(const std::array<double, 3> &sums, uint32_t k_cand,
                      std::array<double, 3> &lo, std::array<double, 3> &hi, bool &ok) {
    ok = true;
    for (int r = 0; r < 3; ++r) {
        const double s = sums[size_t(r)];
        if (!(s >= 0.0) || !std::isfinite(s)) {
            ok = false;
            return;
        }
        lo[size_t(r)] = dn(s / fp_hi_factor(k_cand - 1u));
        hi[size_t(r)] = up(s / fp_lo_factor(k_cand - 1u));
    }
}

enum class Verdict { Deactivate, Stay, Ambiguous };

struct CumBox {
    double lo = 1.0, hi = 1.0;
    bool exact = true;
};

// Decide the baseline predicate for one sequence at one depth, given a denom box.
// Returns the verdict and the new cum box (only meaningful when not Ambiguous).
inline Verdict decide(const DenomBox &d, const CumBox &cum, double theta, bool last_depth,
                      CumBox &out) {
    out = cum;
    if (!(theta > 0.0)) {
        // With min_cum_prob <= 0 the baseline never touches cum_prob: the mask is purely
        // structural, so the carried box must stay untouched too.
        return last_depth ? Verdict::Deactivate : Verdict::Stay;
    }
    if (!d.ok) return Verdict::Ambiguous;
    double p_lo, p_hi;
    if (d.lo >= 1.0) {  // guard denom >= 1.0 certified (e_max == exp(0.0) == 1.0)
        p_lo = dn(1.0 / d.hi);
        p_hi = up(1.0 / d.lo);
    } else if (d.hi < 1.0) {  // guard fails: baseline sets prob = 0.0 exactly
        p_lo = 0.0;
        p_hi = 0.0;
    } else {
        return Verdict::Ambiguous;  // the guard itself is undecided
    }
    if (!std::isfinite(p_lo) || !std::isfinite(p_hi)) return Verdict::Ambiguous;
    out.lo = dn(cum.lo * p_lo);
    out.hi = up(cum.hi * p_hi);
    out.exact = cum.exact && (p_lo == p_hi) && (out.lo == out.hi);
    if (last_depth) return Verdict::Deactivate;  // baseline drops on j+1 >= count
    if (out.hi < theta) return Verdict::Deactivate;
    if (out.lo >= theta) return Verdict::Stay;
    return Verdict::Ambiguous;
}

// Tier 0 only: a denom LOWER bound can certify Deactivate, never Stay.  The box is still
// advanced (the baseline multiplies cum_prob even on the depth it drops the sequence).
inline Verdict decide_lower_only(double denom_lo, const CumBox &cum, double theta,
                                 bool last_depth, CumBox &out) {
    out = cum;
    if (!(theta > 0.0)) return last_depth ? Verdict::Deactivate : Verdict::Stay;
    if (!(denom_lo >= 1.0)) return Verdict::Ambiguous;
    const double p_hi = up(1.0 / denom_lo);
    if (!std::isfinite(p_hi)) return Verdict::Ambiguous;
    out.lo = 0.0;
    out.hi = up(cum.hi * p_hi);
    out.exact = false;
    if (last_depth) return Verdict::Deactivate;
    if (out.hi < theta) return Verdict::Deactivate;
    return Verdict::Ambiguous;
}

// ---------------------------------------------------------------------------------
// Precondition probe: bit-identical std::exp across ranks.
// ---------------------------------------------------------------------------------
inline uint64_t exp_parity_digest() {
    uint64_t h = 0x243f6a8885a308d3ULL;
    for (int i = 0; i < 256; ++i) {
        const double x = -double(i) * 0.3718281828459045 - 1e-3 * double(i * i % 97);
        const double y = std::exp(x);
        uint64_t u;
        std::memcpy(&u, &y, sizeof(u));
        h = (h ^ u) * 0x100000001b3ULL;
        h ^= h >> 29;
    }
    const double z = std::exp(0.0);
    uint64_t uz;
    std::memcpy(&uz, &z, sizeof(uz));
    h = (h ^ uz) * 0x100000001b3ULL;
    return h;
}
inline bool exp_zero_is_one() { return std::exp(0.0) == 1.0; }

}  // namespace y08
