#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace halomesh::track4 {

// Matches kernels/include/halomesh_engine.h error codes.
enum class EngineStatus : uint32_t {
    Ok = 0,
    Invalid = 1,
    Capacity = 7,
    Protocol = 9,
    NonFinite = 10,
};

inline EngineStatus normalize_engine_status(uint32_t raw) noexcept {
    switch (static_cast<EngineStatus>(raw)) {
        case EngineStatus::Ok:
        case EngineStatus::Invalid:
        case EngineStatus::Capacity:
        case EngineStatus::Protocol:
        case EngineStatus::NonFinite:
            return static_cast<EngineStatus>(raw);
        default:
            return EngineStatus::Protocol;
    }
}

inline constexpr uint32_t kMaxStreamsDefault = 8u;
inline constexpr uint32_t kMaxDraftDepth = 3u;
inline constexpr uint32_t kProposalSlots24 = kMaxStreamsDefault * kMaxDraftDepth;
inline constexpr uint32_t kInvalidTokenId = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kMaxRejectPayloadVocab = 1u << 22;
inline constexpr size_t kDefaultMaxCommittedTokensPerStream = 4096u;

// Pre-allocated fixed-capacity token buffer so Phase-2 commit_validated cannot allocate or throw.
class FixedTokenBuffer {
public:
    FixedTokenBuffer() noexcept = default;
    explicit FixedTokenBuffer(size_t cap) { reset_capacity(cap); }

    FixedTokenBuffer(const FixedTokenBuffer &other)
        : storage_(other.cap_ ? std::make_unique<uint32_t[]>(other.cap_) : nullptr),
          cap_(other.cap_),
          len_(other.len_) {
        if (len_ > 0 && storage_ && other.storage_) {
            std::memcpy(storage_.get(), other.storage_.get(), len_ * sizeof(uint32_t));
        }
    }

    FixedTokenBuffer &operator=(const FixedTokenBuffer &other) {
        if (this == &other) return *this;
        std::unique_ptr<uint32_t[]> next =
            other.cap_ ? std::make_unique<uint32_t[]>(other.cap_) : nullptr;
        if (other.len_ > 0 && next && other.storage_) {
            std::memcpy(next.get(), other.storage_.get(), other.len_ * sizeof(uint32_t));
        }
        storage_ = std::move(next);
        cap_ = other.cap_;
        len_ = other.len_;
        return *this;
    }

    FixedTokenBuffer(FixedTokenBuffer &&other) noexcept
        : storage_(std::move(other.storage_)), cap_(other.cap_), len_(other.len_) {
        other.cap_ = 0;
        other.len_ = 0;
    }

    FixedTokenBuffer &operator=(FixedTokenBuffer &&other) noexcept {
        if (this == &other) return *this;
        storage_ = std::move(other.storage_);
        cap_ = other.cap_;
        len_ = other.len_;
        other.cap_ = 0;
        other.len_ = 0;
        return *this;
    }

    void reset_capacity(size_t cap) {
        if (cap > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
            throw std::bad_alloc();
        }
        storage_ = cap ? std::make_unique<uint32_t[]>(cap) : nullptr;
        cap_ = cap;
        len_ = 0;
    }

    bool append_noexcept(uint32_t tok) noexcept {
        if (!storage_ || len_ >= cap_) return false;
        storage_[len_++] = tok;
        return true;
    }

    bool empty() const noexcept { return len_ == 0; }
    size_t size() const noexcept { return len_; }
    size_t capacity() const noexcept { return cap_; }
    size_t remaining() const noexcept { return cap_ - len_; }
    const uint32_t *data() const noexcept { return storage_.get(); }
    const uint32_t *begin() const noexcept { return storage_.get(); }
    const uint32_t *end() const noexcept { return storage_.get() + len_; }
    uint32_t operator[](size_t i) const noexcept { return storage_[i]; }

    bool operator==(const FixedTokenBuffer &other) const noexcept {
        if (len_ != other.len_) return false;
        if (len_ == 0) return true;
        return std::memcmp(storage_.get(), other.storage_.get(), len_ * sizeof(uint32_t)) == 0;
    }

    bool operator==(const std::vector<uint32_t> &vec) const noexcept {
        if (len_ != vec.size()) return false;
        if (len_ == 0) return true;
        return std::memcmp(storage_.get(), vec.data(), len_ * sizeof(uint32_t)) == 0;
    }

private:
    std::unique_ptr<uint32_t[]> storage_{};
    size_t cap_ = 0;
    size_t len_ = 0;
};

// Structure-of-Arrays proposal payload for S=8, k=3 (24 draws).
// Avoids C struct padding (AoS {uint32_t, double} is 16 B -> 384 B).
struct alignas(8) SoaProposal24 {
    uint32_t ids[kProposalSlots24];
    double qs[kProposalSlots24];
};
static_assert(sizeof(SoaProposal24) == 288, "SoA proposal payload must be exactly 288 B");
static_assert(offsetof(SoaProposal24, ids) == 0, "ids offset must be 0");
static_assert(offsetof(SoaProposal24, qs) == 96, "qs offset must be 96 (8-byte aligned)");
static_assert(alignof(SoaProposal24) == 8, "SoA alignment must be 8");

struct alignas(8) ProposalFrame24 {
    uint32_t status = static_cast<uint32_t>(EngineStatus::Ok);
    uint32_t valid_count = 0;
    uint32_t stream_count = 0;
    uint32_t draft_depth = 0;
    SoaProposal24 payload{};
};
static_assert(sizeof(ProposalFrame24) == 304, "16 B header + 288 B SoA payload");
static_assert(offsetof(ProposalFrame24, payload) == 16, "payload offset must be 16");

// Little-endian explicit byte codec helpers (zero unaligned casts or UB).
inline void put_u32_le(uint8_t *dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t get_u32_le(const uint8_t *src) noexcept {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) | (static_cast<uint32_t>(src[3]) << 24);
}

inline void put_u64_le(uint8_t *dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

inline uint64_t get_u64_le(const uint8_t *src) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(src[i]) << (8 * i);
    return v;
}

inline void put_f64_le(uint8_t *dst, double v) noexcept {
    put_u64_le(dst, std::bit_cast<uint64_t>(v));
}

inline double get_f64_le(const uint8_t *src) noexcept {
    return std::bit_cast<double>(get_u64_le(src));
}

inline void init_empty_proposal_frame(ProposalFrame24 &f, EngineStatus st = EngineStatus::Ok) noexcept {
    f.status = static_cast<uint32_t>(st);
    f.valid_count = 0;
    f.stream_count = 0;
    f.draft_depth = 0;
    for (uint32_t i = 0; i < kProposalSlots24; ++i) {
        f.payload.ids[i] = kInvalidTokenId;
        f.payload.qs[i] = 0.0;
    }
}

inline EngineStatus encode_proposal_frame24(const ProposalFrame24 &frame, uint32_t vocab_size,
                                            std::array<uint8_t, sizeof(ProposalFrame24)> &out) {
    out.fill(0u);
    if (frame.status != static_cast<uint32_t>(EngineStatus::Ok)) {
        // Preserve explicit failure status header for fail-closed propagation.
        put_u32_le(out.data() + 0, frame.status);
        put_u32_le(out.data() + 4, 0u);
        put_u32_le(out.data() + 8, 0u);
        put_u32_le(out.data() + 12, 0u);
        for (uint32_t i = 0; i < kProposalSlots24; ++i) {
            put_u32_le(out.data() + 16 + size_t(i) * 4, kInvalidTokenId);
            put_f64_le(out.data() + 112 + size_t(i) * 8, 0.0);
        }
        return EngineStatus::Ok;
    }
    if (vocab_size == 0 || frame.valid_count > kProposalSlots24) return EngineStatus::Protocol;
    if (frame.valid_count == 0) {
        if (frame.stream_count != 0 || frame.draft_depth != 0) return EngineStatus::Protocol;
    } else if (frame.stream_count == 0 || frame.draft_depth == 0 ||
               frame.stream_count > kMaxStreamsDefault || frame.draft_depth > kMaxDraftDepth ||
               frame.stream_count * frame.draft_depth != frame.valid_count) {
        return EngineStatus::Protocol;
    }

    for (uint32_t i = 0; i < frame.valid_count; ++i) {
        const uint32_t id = frame.payload.ids[i];
        const double q = frame.payload.qs[i];
        if (id >= vocab_size || !std::isfinite(q) || !(q > 0.0 && q <= 1.0)) {
            return EngineStatus::Protocol;
        }
    }
    for (uint32_t i = frame.valid_count; i < kProposalSlots24; ++i) {
        if (frame.payload.ids[i] != kInvalidTokenId ||
            std::bit_cast<uint64_t>(frame.payload.qs[i]) != 0u) {
            return EngineStatus::Protocol;
        }
    }

    put_u32_le(out.data() + 0, frame.status);
    put_u32_le(out.data() + 4, frame.valid_count);
    put_u32_le(out.data() + 8, frame.stream_count);
    put_u32_le(out.data() + 12, frame.draft_depth);
    for (uint32_t i = 0; i < kProposalSlots24; ++i) {
        put_u32_le(out.data() + 16 + size_t(i) * 4, frame.payload.ids[i]);
        put_f64_le(out.data() + 112 + size_t(i) * 8, frame.payload.qs[i]);
    }
    return EngineStatus::Ok;
}

inline EngineStatus decode_proposal_frame24(const uint8_t *data, size_t len, uint32_t vocab_size,
                                            ProposalFrame24 &out) {
    init_empty_proposal_frame(out, EngineStatus::Protocol);
    if (!data || len != sizeof(ProposalFrame24) || vocab_size == 0) return EngineStatus::Protocol;

    const uint32_t raw_status = get_u32_le(data + 0);
    if (raw_status != static_cast<uint32_t>(EngineStatus::Ok)) {
        const EngineStatus st = normalize_engine_status(raw_status);
        out.status = static_cast<uint32_t>(st);
        return st;
    }

    const uint32_t valid_count = get_u32_le(data + 4);
    const uint32_t stream_count = get_u32_le(data + 8);
    const uint32_t draft_depth = get_u32_le(data + 12);
    if (valid_count > kProposalSlots24) return EngineStatus::Protocol;
    if (valid_count == 0) {
        if (stream_count != 0 || draft_depth != 0) return EngineStatus::Protocol;
    } else if (stream_count == 0 || draft_depth == 0 || stream_count > kMaxStreamsDefault ||
               draft_depth > kMaxDraftDepth || stream_count * draft_depth != valid_count) {
        return EngineStatus::Protocol;
    }

    out.status = raw_status;
    out.valid_count = valid_count;
    out.stream_count = stream_count;
    out.draft_depth = draft_depth;
    for (uint32_t i = 0; i < kProposalSlots24; ++i) {
        out.payload.ids[i] = get_u32_le(data + 16 + size_t(i) * 4);
        out.payload.qs[i] = get_f64_le(data + 112 + size_t(i) * 8);
    }
    for (uint32_t i = 0; i < valid_count; ++i) {
        if (out.payload.ids[i] >= vocab_size || !std::isfinite(out.payload.qs[i]) ||
            !(out.payload.qs[i] > 0.0 && out.payload.qs[i] <= 1.0)) {
            init_empty_proposal_frame(out, EngineStatus::Protocol);
            return EngineStatus::Protocol;
        }
    }
    for (uint32_t i = valid_count; i < kProposalSlots24; ++i) {
        if (out.payload.ids[i] != kInvalidTokenId ||
            std::bit_cast<uint64_t>(out.payload.qs[i]) != 0u) {
            init_empty_proposal_frame(out, EngineStatus::Protocol);
            return EngineStatus::Protocol;
        }
    }
    return EngineStatus::Ok;
}

// Mirrors Spellbreak A30b (runtime_internal.hpp): multiply logit * inv_t in float32
// BEFORE double promotion so sharp peaks never overshoot 1.0.
inline double sharded_softmax_prob(float logit, float inv_t, float max_v, double sum_v) noexcept {
    if (!std::isfinite(logit) || !std::isfinite(inv_t) || !std::isfinite(max_v) ||
        !(inv_t > 0.0f) || !(sum_v > 0.0) || !std::isfinite(sum_v)) {
        return 0.0;
    }
    const float scaled = logit * inv_t;
    if (!std::isfinite(scaled)) return 0.0;
    return std::exp(double(scaled) - double(max_v)) / sum_v;
}

inline float spec_inv_temp(float temperature) noexcept {
    return 1.0f / std::max(temperature, 1e-5f);
}

// Full-vocab softmax matching Spellbreak A30b: float32 scale -> double max-sub -> exp -> double sum.
inline EngineStatus compute_softmax_row(const std::vector<float> &logits, float inv_t,
                                        std::vector<double> &out_probs, double &out_total) {
    out_probs.clear();
    out_total = 0.0;
    if (logits.empty() || !std::isfinite(inv_t) || !(inv_t > 0.0f)) {
        return EngineStatus::Invalid;
    }

    float max_v = -std::numeric_limits<float>::infinity();
    for (float x : logits) {
        if (!std::isfinite(x)) return EngineStatus::NonFinite;
        const float scaled = x * inv_t;
        if (!std::isfinite(scaled)) return EngineStatus::NonFinite;
        if (scaled > max_v) max_v = scaled;
    }

    double sum_v = 0.0;
    for (float x : logits) {
        const float scaled = x * inv_t;
        const double e = std::exp(double(scaled) - double(max_v));
        if (!std::isfinite(e)) return EngineStatus::NonFinite;
        sum_v += e;
    }
    if (!std::isfinite(sum_v) || !(sum_v > 0.0)) return EngineStatus::Protocol;

    out_probs.resize(logits.size());
    double prob_total = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double p = sharded_softmax_prob(logits[i], inv_t, max_v, sum_v);
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            out_probs.clear();
            return EngineStatus::Protocol;
        }
        out_probs[i] = p;
        prob_total += p;
    }
    if (!std::isfinite(prob_total) || !(prob_total > 0.0)) {
        out_probs.clear();
        return EngineStatus::Protocol;
    }
    out_total = prob_total;
    return EngineStatus::Ok;
}

// Greedy argmax with canonical ascending token-ID tie break.
inline EngineStatus compute_greedy_argmax(const std::vector<float> &logits, uint32_t &out_id) {
    out_id = kInvalidTokenId;
    if (logits.empty()) return EngineStatus::Invalid;
    float best = -std::numeric_limits<float>::infinity();
    uint32_t best_id = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) return EngineStatus::NonFinite;
        if (i == 0 || logits[i] > best) {
            best = logits[i];
            best_id = static_cast<uint32_t>(i);
        }
    }
    out_id = best_id;
    return EngineStatus::Ok;
}

// Validate finite non-negative probability weights in [0, 1] and positive finite sum.
inline EngineStatus validate_prob_row(const std::vector<double> &row, double &out_total) noexcept {
    out_total = 0.0;
    if (row.empty()) return EngineStatus::Protocol;
    double total = 0.0;
    for (double v : row) {
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) return EngineStatus::Protocol;
        total += v;
    }
    if (!std::isfinite(total) || !(total > 0.0)) return EngineStatus::Protocol;
    out_total = total;
    return EngineStatus::Ok;
}

// Acceptance rule with exact p >= q short-circuit (LN-AUD-A41 Caveat #1):
// avoids subnormal false rejection when p == q == 2^-1074 and u == nextafter(1.0, 0.0).
inline EngineStatus accept_token(double p_x, double q_x, double u_accept,
                                 bool &out_accepted) noexcept {
    out_accepted = false;
    if (!std::isfinite(p_x) || !std::isfinite(q_x) || !std::isfinite(u_accept) ||
        p_x < 0.0 || p_x > 1.0 || !(q_x > 0.0 && q_x <= 1.0) ||
        !(u_accept >= 0.0 && u_accept < 1.0)) {
        return EngineStatus::Protocol;
    }
    if (p_x >= q_x || u_accept * q_x < p_x) {
        out_accepted = true;
    } else {
        out_accepted = false;
    }
    return EngineStatus::Ok;
}

// Draw from unnormalized non-negative double weights using u * total and last_positive_idx guard
// (LN-AUD-A41 Caveat #2: never falls back to token 0 on a 1-ULP CDF boundary).
inline EngineStatus sample_unnormalized_cdf(const std::vector<double> &weights, double total,
                                            double u, uint32_t &out_id) noexcept {
    out_id = kInvalidTokenId;
    if (weights.empty() || !std::isfinite(total) || !(total > 0.0) ||
        !std::isfinite(u) || !(u >= 0.0 && u < 1.0)) {
        return EngineStatus::Protocol;
    }
    uint32_t last_positive_idx = kInvalidTokenId;
    for (size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0.0) return EngineStatus::Protocol;
        if (weights[i] > 0.0) last_positive_idx = static_cast<uint32_t>(i);
    }
    if (last_positive_idx == kInvalidTokenId) return EngineStatus::Protocol;

    const double target = u * total;
    double cdf = 0.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        cdf += weights[i];
        if (target < cdf) {
            out_id = static_cast<uint32_t>(i);
            return EngineStatus::Ok;
        }
    }
    out_id = last_positive_idx;
    return EngineStatus::Ok;
}

// Compute residual r[i] = max(p[i] - q[i], 0.0) on Rank 1 and sample correction token.
// Fails closed with EngineStatus::Protocol if residual_mass <= 0.0 or nonfinite.
inline EngineStatus compute_correction_token(const std::vector<double> &p_row,
                                             const std::vector<double> &q_row, double u_corr,
                                             uint32_t &out_correction_id,
                                             double *out_residual_mass = nullptr) {
    out_correction_id = kInvalidTokenId;
    if (out_residual_mass) *out_residual_mass = 0.0;
    if (p_row.empty() || p_row.size() != q_row.size() || !std::isfinite(u_corr) ||
        !(u_corr >= 0.0 && u_corr < 1.0)) {
        return EngineStatus::Protocol;
    }
    double p_total = 0.0;
    double q_total = 0.0;
    if (validate_prob_row(p_row, p_total) != EngineStatus::Ok ||
        validate_prob_row(q_row, q_total) != EngineStatus::Ok) {
        return EngineStatus::Protocol;
    }

    std::vector<double> residual(p_row.size(), 0.0);
    double residual_mass = 0.0;
    for (size_t i = 0; i < p_row.size(); ++i) {
        const double diff = std::max(p_row[i] - q_row[i], 0.0);
        residual[i] = diff;
        residual_mass += diff;
    }
    if (!std::isfinite(residual_mass) || !(residual_mass > 0.0)) {
        return EngineStatus::Protocol;
    }
    if (out_residual_mass) *out_residual_mass = residual_mass;
    return sample_unnormalized_cdf(residual, residual_mass, u_corr, out_correction_id);
}

// Non-circular correction handshake wire messages (LN-AUD-A41 Caveat #2):
// Rank 0 -> Rank 1 before commit broadcast, keeping 100% of authoritative RNG on Rank 0.
struct RejectionRequest {
    uint32_t stream_id = 0;
    uint32_t step_j = 0;
    uint32_t rejected_draft_id = kInvalidTokenId;
    double u_corr = 0.0;
    std::vector<double> p_row;
};

struct CorrectionReply {
    uint32_t status = static_cast<uint32_t>(EngineStatus::Ok);
    uint32_t stream_id = 0;
    uint32_t step_j = 0;
    uint32_t correction_id = kInvalidTokenId;
};
static_assert(sizeof(CorrectionReply) == 16, "CorrectionReply must be 16 B with zero padding");

inline EngineStatus encode_rejection_request(const RejectionRequest &req, uint32_t vocab_size,
                                             std::vector<uint8_t> &out) {
    out.clear();
    if (vocab_size == 0 || vocab_size > kMaxRejectPayloadVocab || req.p_row.size() != vocab_size ||
        req.rejected_draft_id >= vocab_size ||
        !std::isfinite(req.u_corr) || !(req.u_corr >= 0.0 && req.u_corr < 1.0)) {
        return EngineStatus::Protocol;
    }
    out.resize(24 + size_t(vocab_size) * 8);
    put_u32_le(out.data() + 0, req.stream_id);
    put_u32_le(out.data() + 4, req.step_j);
    put_u32_le(out.data() + 8, vocab_size);
    put_u32_le(out.data() + 12, req.rejected_draft_id);
    put_f64_le(out.data() + 16, req.u_corr);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        put_f64_le(out.data() + 24 + size_t(i) * 8, req.p_row[i]);
    }
    return EngineStatus::Ok;
}

inline EngineStatus decode_rejection_request(const uint8_t *data, size_t len, uint32_t vocab_size,
                                             RejectionRequest &out) {
    out = {};
    if (!data || len < 24 || vocab_size == 0 || vocab_size > kMaxRejectPayloadVocab) {
        return EngineStatus::Protocol;
    }
    const uint32_t stream_id = get_u32_le(data + 0);
    const uint32_t step_j = get_u32_le(data + 4);
    const uint32_t wire_v = get_u32_le(data + 8);
    const uint32_t rejected_draft_id = get_u32_le(data + 12);
    const double u_corr = get_f64_le(data + 16);
    if (wire_v != vocab_size || rejected_draft_id >= vocab_size ||
        len != 24 + size_t(vocab_size) * 8 ||
        !std::isfinite(u_corr) || !(u_corr >= 0.0 && u_corr < 1.0)) {
        return EngineStatus::Protocol;
    }
    out.stream_id = stream_id;
    out.step_j = step_j;
    out.rejected_draft_id = rejected_draft_id;
    out.u_corr = u_corr;
    out.p_row.resize(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        out.p_row[i] = get_f64_le(data + 24 + size_t(i) * 8);
    }
    return EngineStatus::Ok;
}

inline void encode_correction_reply(const CorrectionReply &r, std::array<uint8_t, 16> &out) noexcept {
    put_u32_le(out.data() + 0, r.status);
    put_u32_le(out.data() + 4, r.stream_id);
    put_u32_le(out.data() + 8, r.step_j);
    put_u32_le(out.data() + 12, r.correction_id);
}

inline CorrectionReply decode_correction_reply(const uint8_t *data, size_t len) noexcept {
    if (!data || len != 16) {
        return CorrectionReply{static_cast<uint32_t>(EngineStatus::Protocol), 0u, 0u,
                               kInvalidTokenId};
    }
    return CorrectionReply{get_u32_le(data + 0), get_u32_le(data + 4), get_u32_le(data + 8),
                           get_u32_le(data + 12)};
}

struct CommitStreamPlan {
    uint32_t stream_id = 0;
    uint32_t accepted_count = 0;
    std::array<uint32_t, kMaxDraftDepth> accepted_ids{
        kInvalidTokenId, kInvalidTokenId, kInvalidTokenId};
    uint32_t has_emitted = 0;
    uint32_t emitted_token = kInvalidTokenId;
    uint32_t rollback_len = 0;
};

struct CommitBroadcast {
    uint32_t status = static_cast<uint32_t>(EngineStatus::Ok);
    std::vector<CommitStreamPlan> streams;
};

// Exact P KV catch-up pair matching nemochonk.cpp / A41: h_t paired with token_{t+1}.
struct CatchupPair {
    uint32_t kv_pos = 0;
    uint64_t hidden_tag = 0;
    uint32_t next_token = 0;
    bool operator==(const CatchupPair &) const = default;
};

inline EngineStatus build_p_catchup_pairs(uint32_t anchor_pos,
                                          const std::vector<uint64_t> &hidden_tags,
                                          const std::vector<uint32_t> &next_tokens,
                                          std::vector<CatchupPair> &out_pairs,
                                          uint64_t &out_boundary_hidden_tag) {
    out_pairs.clear();
    out_boundary_hidden_tag = 0;
    if (next_tokens.empty() || hidden_tags.size() != next_tokens.size() + 1 ||
        next_tokens.size() > std::numeric_limits<uint32_t>::max() - anchor_pos) {
        return EngineStatus::Invalid;
    }
    out_pairs.reserve(next_tokens.size());
    for (size_t i = 0; i < next_tokens.size(); ++i) {
        out_pairs.push_back(CatchupPair{anchor_pos + static_cast<uint32_t>(i), hidden_tags[i],
                                        next_tokens[i]});
    }
    out_boundary_hidden_tag = hidden_tags.back();
    return EngineStatus::Ok;
}

// Per-stream deterministic random inputs owned strictly by Rank 0.
struct StreamVerifyCoins {
    std::vector<double> u_accept; // length k
    double u_corr = 0.0;
    double u_bonus = 0.0;
    uint32_t output_limit = kMaxDraftDepth + 1u;
    uint32_t eos_token = kInvalidTokenId;
};

struct StreamVerifyInputs {
    std::vector<std::vector<double>> target_p_rows; // length k (steps 0..k-1)
    std::vector<double> bonus_p_row;                // step k if all k accepted
    StreamVerifyCoins coins;
};

struct Rank1StreamDraft {
    uint32_t stream_id = 0;
    std::vector<uint32_t> draft_ids;
    std::vector<std::vector<double>> dense_q; // [k][V] retained strictly on Rank 1
};

struct Rank1ProposerHost {
    uint32_t vocab_size = 0;
    std::vector<Rank1StreamDraft> tentative;
    std::vector<FixedTokenBuffer> committed_tokens;

    void init(uint32_t v, uint32_t streams,
              size_t max_committed_per_stream = kDefaultMaxCommittedTokensPerStream) {
        vocab_size = v;
        tentative.clear();
        committed_tokens.resize(streams);
        for (FixedTokenBuffer &buf : committed_tokens) {
            buf.reset_capacity(max_committed_per_stream);
        }
    }

    EngineStatus stage_and_encode(const std::vector<Rank1StreamDraft> &drafts,
                                  ProposalFrame24 &out_frame,
                                  std::array<uint8_t, sizeof(ProposalFrame24)> &out_wire) {
        init_empty_proposal_frame(out_frame, EngineStatus::Ok);
        if (drafts.empty() || drafts.size() > kMaxStreamsDefault ||
            drafts.size() > committed_tokens.size()) {
            init_empty_proposal_frame(out_frame, EngineStatus::Protocol);
            (void)encode_proposal_frame24(out_frame, vocab_size, out_wire);
            return EngineStatus::Protocol;
        }
        const uint32_t s_cnt = static_cast<uint32_t>(drafts.size());
        const uint32_t k = static_cast<uint32_t>(drafts[0].draft_ids.size());
        if (k == 0 || k > kMaxDraftDepth || size_t(s_cnt) * k > kProposalSlots24) {
            init_empty_proposal_frame(out_frame, EngineStatus::Protocol);
            (void)encode_proposal_frame24(out_frame, vocab_size, out_wire);
            return EngineStatus::Protocol;
        }

        tentative = drafts;
        out_frame.stream_count = s_cnt;
        out_frame.draft_depth = k;
        out_frame.valid_count = s_cnt * k;
        for (uint32_t s = 0; s < s_cnt; ++s) {
            if (drafts[s].draft_ids.size() != k || drafts[s].dense_q.size() != k ||
                drafts[s].stream_id != s) {
                tentative.clear();
                init_empty_proposal_frame(out_frame, EngineStatus::Protocol);
                (void)encode_proposal_frame24(out_frame, vocab_size, out_wire);
                return EngineStatus::Protocol;
            }
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t id = drafts[s].draft_ids[j];
                if (id >= vocab_size || drafts[s].dense_q[j].size() != vocab_size) {
                    tentative.clear();
                    init_empty_proposal_frame(out_frame, EngineStatus::Protocol);
                    (void)encode_proposal_frame24(out_frame, vocab_size, out_wire);
                    return EngineStatus::Protocol;
                }
                const uint32_t slot = s * k + j;
                out_frame.payload.ids[slot] = id;
                out_frame.payload.qs[slot] = drafts[s].dense_q[j][id];
            }
        }
        const EngineStatus st = encode_proposal_frame24(out_frame, vocab_size, out_wire);
        if (st != EngineStatus::Ok) {
            tentative.clear();
            init_empty_proposal_frame(out_frame, st);
            (void)encode_proposal_frame24(out_frame, vocab_size, out_wire);
        }
        return st;
    }

    CorrectionReply handle_rejection(const RejectionRequest &req) const {
        CorrectionReply reply{static_cast<uint32_t>(EngineStatus::Protocol), req.stream_id,
                              req.step_j, kInvalidTokenId};
        if (req.stream_id >= tentative.size()) return reply;
        const Rank1StreamDraft &d = tentative[req.stream_id];
        if (req.step_j >= d.dense_q.size() || req.step_j >= d.draft_ids.size() ||
            req.rejected_draft_id >= vocab_size ||
            req.rejected_draft_id != d.draft_ids[req.step_j] ||
            req.p_row.size() != vocab_size) {
            return reply;
        }
        uint32_t corr_id = kInvalidTokenId;
        const EngineStatus st = compute_correction_token(req.p_row, d.dense_q[req.step_j],
                                                         req.u_corr, corr_id);
        reply.status = static_cast<uint32_t>(st);
        if (st == EngineStatus::Ok) reply.correction_id = corr_id;
        return reply;
    }

    EngineStatus validate_commit(const CommitBroadcast &commit) const noexcept {
        if (vocab_size == 0 || commit.status != static_cast<uint32_t>(EngineStatus::Ok) ||
            commit.streams.size() > committed_tokens.size() ||
            commit.streams.size() > kMaxStreamsDefault ||
            commit.streams.size() != tentative.size()) {
            return EngineStatus::Protocol;
        }
        std::array<bool, kMaxStreamsDefault> seen{};
        for (const CommitStreamPlan &plan : commit.streams) {
            if (plan.stream_id >= committed_tokens.size() || plan.stream_id >= tentative.size() ||
                plan.stream_id >= kMaxStreamsDefault || seen[plan.stream_id]) {
                return EngineStatus::Protocol;
            }
            seen[plan.stream_id] = true;
            const Rank1StreamDraft &draft = tentative[plan.stream_id];
            if (draft.stream_id != plan.stream_id || plan.accepted_count > kMaxDraftDepth ||
                plan.accepted_count > draft.draft_ids.size() ||
                plan.rollback_len != draft.draft_ids.size() - plan.accepted_count) {
                return EngineStatus::Protocol;
            }
            for (uint32_t j = 0; j < plan.accepted_count; ++j) {
                if (plan.accepted_ids[j] >= vocab_size ||
                    plan.accepted_ids[j] != draft.draft_ids[j]) {
                    return EngineStatus::Protocol;
                }
            }
            for (uint32_t j = plan.accepted_count; j < kMaxDraftDepth; ++j) {
                if (plan.accepted_ids[j] != kInvalidTokenId) return EngineStatus::Protocol;
            }
            if (plan.has_emitted == 1u) {
                if (plan.emitted_token >= vocab_size) return EngineStatus::Protocol;
            } else if (plan.has_emitted == 0u) {
                if (plan.emitted_token != kInvalidTokenId) return EngineStatus::Protocol;
            } else {
                return EngineStatus::Protocol;
            }
            const size_t needed = size_t(plan.accepted_count) + size_t(plan.has_emitted);
            if (committed_tokens[plan.stream_id].remaining() < needed) {
                return EngineStatus::Capacity;
            }
        }
        return EngineStatus::Ok;
    }

    void commit_validated(const CommitBroadcast &commit) noexcept {
        for (const CommitStreamPlan &plan : commit.streams) {
            FixedTokenBuffer &dst = committed_tokens[plan.stream_id];
            for (uint32_t j = 0; j < plan.accepted_count; ++j) {
                (void)dst.append_noexcept(plan.accepted_ids[j]);
            }
            if (plan.has_emitted == 1u) {
                (void)dst.append_noexcept(plan.emitted_token);
            }
        }
        tentative.clear();
    }

    void abort_tentative() noexcept { tentative.clear(); }

    EngineStatus apply_commit(const CommitBroadcast &commit) {
        if (commit.status != static_cast<uint32_t>(EngineStatus::Ok)) {
            abort_tentative();
            return normalize_engine_status(commit.status);
        }
        const EngineStatus st = validate_commit(commit);
        if (st != EngineStatus::Ok) {
            abort_tentative();
            return st;
        }
        commit_validated(commit);
        return EngineStatus::Ok;
    }
};

struct Rank2ProposerPeer {
    uint32_t vocab_size = 0;
    std::vector<FixedTokenBuffer> committed_tokens;
    std::vector<std::vector<uint32_t>> tentative_ids;
    std::vector<uint8_t> has_staged;

    void init(uint32_t v, uint32_t streams,
              size_t max_committed_per_stream = kDefaultMaxCommittedTokensPerStream) {
        vocab_size = v;
        committed_tokens.resize(streams);
        for (FixedTokenBuffer &buf : committed_tokens) {
            buf.reset_capacity(max_committed_per_stream);
        }
        tentative_ids.assign(streams, {});
        has_staged.assign(streams, 0u);
    }

    EngineStatus stage_draft_ids(uint32_t stream_id, const std::vector<uint32_t> &ids) {
        if (vocab_size == 0 || stream_id >= tentative_ids.size() ||
            stream_id >= kMaxStreamsDefault || ids.empty() || ids.size() > kMaxDraftDepth) {
            return EngineStatus::Protocol;
        }
        for (uint32_t id : ids) {
            if (id >= vocab_size) return EngineStatus::Protocol;
        }
        tentative_ids[stream_id] = ids;
        has_staged[stream_id] = 1u;
        return EngineStatus::Ok;
    }

    EngineStatus validate_commit(const CommitBroadcast &commit) const noexcept {
        if (vocab_size == 0 || commit.status != static_cast<uint32_t>(EngineStatus::Ok) ||
            tentative_ids.size() != committed_tokens.size() ||
            has_staged.size() != committed_tokens.size() ||
            commit.streams.size() > committed_tokens.size() ||
            commit.streams.size() > kMaxStreamsDefault) {
            return EngineStatus::Protocol;
        }
        size_t staged_count = 0;
        for (uint8_t flag : has_staged) {
            if (flag != 0u) staged_count++;
        }
        if (commit.streams.size() != staged_count) return EngineStatus::Protocol;

        std::array<bool, kMaxStreamsDefault> seen{};
        for (const CommitStreamPlan &plan : commit.streams) {
            if (plan.stream_id >= committed_tokens.size() || plan.stream_id >= kMaxStreamsDefault ||
                seen[plan.stream_id] || has_staged[plan.stream_id] == 0u) {
                return EngineStatus::Protocol;
            }
            seen[plan.stream_id] = true;
            const auto &draft_ids = tentative_ids[plan.stream_id];
            if (plan.accepted_count > kMaxDraftDepth || plan.accepted_count > draft_ids.size() ||
                plan.rollback_len != draft_ids.size() - plan.accepted_count) {
                return EngineStatus::Protocol;
            }
            for (uint32_t j = 0; j < plan.accepted_count; ++j) {
                if (plan.accepted_ids[j] >= vocab_size || plan.accepted_ids[j] != draft_ids[j]) {
                    return EngineStatus::Protocol;
                }
            }
            for (uint32_t j = plan.accepted_count; j < kMaxDraftDepth; ++j) {
                if (plan.accepted_ids[j] != kInvalidTokenId) return EngineStatus::Protocol;
            }
            if (plan.has_emitted == 1u) {
                if (plan.emitted_token >= vocab_size) return EngineStatus::Protocol;
            } else if (plan.has_emitted == 0u) {
                if (plan.emitted_token != kInvalidTokenId) return EngineStatus::Protocol;
            } else {
                return EngineStatus::Protocol;
            }
            const size_t needed = size_t(plan.accepted_count) + size_t(plan.has_emitted);
            if (committed_tokens[plan.stream_id].remaining() < needed) {
                return EngineStatus::Capacity;
            }
        }
        return EngineStatus::Ok;
    }

    void commit_validated(const CommitBroadcast &commit) noexcept {
        for (const CommitStreamPlan &plan : commit.streams) {
            FixedTokenBuffer &dst = committed_tokens[plan.stream_id];
            for (uint32_t j = 0; j < plan.accepted_count; ++j) {
                (void)dst.append_noexcept(plan.accepted_ids[j]);
            }
            if (plan.has_emitted == 1u) {
                (void)dst.append_noexcept(plan.emitted_token);
            }
        }
        abort_tentative();
    }

    void abort_tentative() noexcept {
        for (auto &t : tentative_ids) t.clear();
        for (uint8_t &flag : has_staged) flag = 0u;
    }

    EngineStatus apply_commit(const CommitBroadcast &commit) {
        if (commit.status != static_cast<uint32_t>(EngineStatus::Ok)) {
            abort_tentative();
            return normalize_engine_status(commit.status);
        }
        const EngineStatus st = validate_commit(commit);
        if (st != EngineStatus::Ok) {
            abort_tentative();
            return st;
        }
        commit_validated(commit);
        return EngineStatus::Ok;
    }
};

// Rank 0 holds strictly ZERO P weights, ZERO P KV cache, and ZERO dense q arrays.
struct Rank0Verifier {
    static constexpr size_t kPWeightsBytes = 0;
    static constexpr size_t kPKvBytes = 0;
    static constexpr size_t kDenseQBytes = 0;

    uint32_t vocab_size = 0;
    std::vector<FixedTokenBuffer> committed_tokens;

    void init(uint32_t v, uint32_t streams,
              size_t max_committed_per_stream = kDefaultMaxCommittedTokensPerStream) {
        vocab_size = v;
        committed_tokens.resize(streams);
        for (FixedTokenBuffer &buf : committed_tokens) {
            buf.reset_capacity(max_committed_per_stream);
        }
    }

    EngineStatus validate_commit(const CommitBroadcast &commit,
                                 const ProposalFrame24 &frame) const noexcept {
        if (vocab_size == 0 || commit.status != static_cast<uint32_t>(EngineStatus::Ok) ||
            frame.stream_count > committed_tokens.size() ||
            frame.stream_count > kMaxStreamsDefault ||
            frame.draft_depth == 0 || frame.draft_depth > kMaxDraftDepth ||
            commit.streams.size() != frame.stream_count) {
            return EngineStatus::Protocol;
        }
        std::array<bool, kMaxStreamsDefault> seen{};
        for (const CommitStreamPlan &plan : commit.streams) {
            if (plan.stream_id >= frame.stream_count || seen[plan.stream_id]) {
                return EngineStatus::Protocol;
            }
            seen[plan.stream_id] = true;
            if (plan.accepted_count > frame.draft_depth ||
                plan.rollback_len != frame.draft_depth - plan.accepted_count) {
                return EngineStatus::Protocol;
            }
            for (uint32_t j = 0; j < plan.accepted_count; ++j) {
                const uint32_t expected_id = frame.payload.ids[plan.stream_id * frame.draft_depth + j];
                if (plan.accepted_ids[j] >= vocab_size || plan.accepted_ids[j] != expected_id) {
                    return EngineStatus::Protocol;
                }
            }
            for (uint32_t j = plan.accepted_count; j < kMaxDraftDepth; ++j) {
                if (plan.accepted_ids[j] != kInvalidTokenId) return EngineStatus::Protocol;
            }
            if (plan.has_emitted == 1u) {
                if (plan.emitted_token >= vocab_size) return EngineStatus::Protocol;
            } else if (plan.has_emitted == 0u) {
                if (plan.emitted_token != kInvalidTokenId) return EngineStatus::Protocol;
            } else {
                return EngineStatus::Protocol;
            }
            const size_t needed = size_t(plan.accepted_count) + size_t(plan.has_emitted);
            if (committed_tokens[plan.stream_id].remaining() < needed) {
                return EngineStatus::Capacity;
            }
        }
        return EngineStatus::Ok;
    }

    void commit_validated(const CommitBroadcast &commit) noexcept {
        for (const CommitStreamPlan &plan : commit.streams) {
            FixedTokenBuffer &dst = committed_tokens[plan.stream_id];
            for (uint32_t j = 0; j < plan.accepted_count; ++j) {
                (void)dst.append_noexcept(plan.accepted_ids[j]);
            }
            if (plan.has_emitted == 1u) {
                (void)dst.append_noexcept(plan.emitted_token);
            }
        }
    }

    // Run full non-circular TP2 verification + correction handshake across all 3 ranks.
    // Returns final CommitBroadcast (abort status on ANY error across ANY rank).
    EngineStatus verify_round(const uint8_t *proposal_wire, size_t proposal_wire_len,
                              const std::vector<StreamVerifyInputs> &stream_inputs,
                              Rank1ProposerHost &rank1, Rank2ProposerPeer &rank2,
                              CommitBroadcast &out_commit,
                              std::vector<RejectionRequest> *out_sent_requests = nullptr,
                              std::vector<CorrectionReply> *out_received_replies = nullptr) {
        out_commit = CommitBroadcast{static_cast<uint32_t>(EngineStatus::Protocol), {}};
        if (out_sent_requests) out_sent_requests->clear();
        if (out_received_replies) out_received_replies->clear();

        auto abort_all = [&](EngineStatus st) {
            out_commit = CommitBroadcast{static_cast<uint32_t>(st), {}};
            rank1.abort_tentative();
            rank2.abort_tentative();
            return st;
        };

        ProposalFrame24 frame{};
        const EngineStatus dec_st =
            decode_proposal_frame24(proposal_wire, proposal_wire_len, vocab_size, frame);
        if (dec_st != EngineStatus::Ok) return abort_all(dec_st);
        if (frame.stream_count != stream_inputs.size() ||
            frame.stream_count > committed_tokens.size()) {
            return abort_all(EngineStatus::Protocol);
        }

        const uint32_t s_cnt = frame.stream_count;
        const uint32_t k = frame.draft_depth;
        out_commit.status = static_cast<uint32_t>(EngineStatus::Ok);
        out_commit.streams.resize(s_cnt);

        std::vector<RejectionRequest> pending_reqs;
        for (uint32_t s = 0; s < s_cnt; ++s) {
            const StreamVerifyInputs &inp = stream_inputs[s];
            if (inp.target_p_rows.size() != k || inp.coins.u_accept.size() != k) {
                return abort_all(EngineStatus::Protocol);
            }
            CommitStreamPlan plan{};
            plan.stream_id = s;
            uint32_t emitted_this_round = 0;
            bool rejected = false;
            bool stopped_early = false;

            for (uint32_t j = 0; j < k; ++j) {
                if (emitted_this_round >= inp.coins.output_limit) {
                    stopped_early = true;
                    break;
                }
                const uint32_t slot = s * k + j;
                const uint32_t draft_id = frame.payload.ids[slot];
                const double q_x = frame.payload.qs[slot];
                double p_total = 0.0;
                if (inp.target_p_rows[j].size() != vocab_size ||
                    validate_prob_row(inp.target_p_rows[j], p_total) != EngineStatus::Ok) {
                    return abort_all(EngineStatus::Protocol);
                }
                bool accepted = false;
                const EngineStatus acc_st =
                    accept_token(inp.target_p_rows[j][draft_id], q_x, inp.coins.u_accept[j],
                                 accepted);
                if (acc_st != EngineStatus::Ok) return abort_all(acc_st);

                if (!accepted) {
                    rejected = true;
                    plan.accepted_count = j;
                    plan.rollback_len = k - j;
                    // Queue (stream_id, step_j, draft_id, u_corr, p[V]) for Rank 1 BEFORE commit broadcast.
                    pending_reqs.push_back(RejectionRequest{s, j, draft_id, inp.coins.u_corr,
                                                            inp.target_p_rows[j]});
                    break;
                }
                plan.accepted_ids[j] = draft_id;
                plan.accepted_count = j + 1;
                emitted_this_round++;
                if (draft_id == inp.coins.eos_token) {
                    stopped_early = true;
                    plan.rollback_len = k - (j + 1);
                    break;
                }
            }

            if (!rejected && !stopped_early && emitted_this_round < inp.coins.output_limit) {
                double bonus_total = 0.0;
                if (inp.bonus_p_row.size() != vocab_size ||
                    validate_prob_row(inp.bonus_p_row, bonus_total) != EngineStatus::Ok) {
                    return abort_all(EngineStatus::Protocol);
                }
                uint32_t bonus_id = kInvalidTokenId;
                const EngineStatus bst = sample_unnormalized_cdf(inp.bonus_p_row, bonus_total,
                                                                 inp.coins.u_bonus, bonus_id);
                if (bst != EngineStatus::Ok || bonus_id >= vocab_size) {
                    return abort_all(EngineStatus::Protocol);
                }
                plan.has_emitted = 1u;
                plan.emitted_token = bonus_id;
                plan.rollback_len = 0u;
            } else if (!rejected) {
                plan.rollback_len = k - plan.accepted_count;
            }
            out_commit.streams[s] = plan;
        }

        // Roundtrip with Rank 1 using explicit wire codecs BEFORE broadcasting commit.
        for (const RejectionRequest &req : pending_reqs) {
            std::vector<uint8_t> req_wire;
            if (encode_rejection_request(req, vocab_size, req_wire) != EngineStatus::Ok) {
                return abort_all(EngineStatus::Protocol);
            }
            RejectionRequest decoded_req{};
            if (decode_rejection_request(req_wire.data(), req_wire.size(), vocab_size,
                                         decoded_req) != EngineStatus::Ok) {
                return abort_all(EngineStatus::Protocol);
            }
            if (out_sent_requests) out_sent_requests->push_back(decoded_req);

            const CorrectionReply raw_reply = rank1.handle_rejection(decoded_req);
            std::array<uint8_t, 16> reply_wire{};
            encode_correction_reply(raw_reply, reply_wire);
            const CorrectionReply reply = decode_correction_reply(reply_wire.data(), reply_wire.size());
            if (out_received_replies) out_received_replies->push_back(reply);

            if (reply.status != static_cast<uint32_t>(EngineStatus::Ok) ||
                reply.stream_id != req.stream_id || reply.step_j != req.step_j ||
                reply.correction_id >= vocab_size) {
                return abort_all(EngineStatus::Protocol);
            }
            out_commit.streams[req.stream_id].has_emitted = 1u;
            out_commit.streams[req.stream_id].emitted_token = reply.correction_id;
        }

        // Phase 1: pure read-only validation across ALL 3 ranks BEFORE mutating any state.
        const EngineStatus v0 = validate_commit(out_commit, frame);
        if (v0 != EngineStatus::Ok) return abort_all(v0);
        const EngineStatus v1 = rank1.validate_commit(out_commit);
        if (v1 != EngineStatus::Ok) return abort_all(v1);
        const EngineStatus v2 = rank2.validate_commit(out_commit);
        if (v2 != EngineStatus::Ok) return abort_all(v2);
        // Phase 2: infallible commit across all 3 ranks (zero allocation, zero throw).
        rank1.commit_validated(out_commit);
        rank2.commit_validated(out_commit);
        commit_validated(out_commit);
        return EngineStatus::Ok;
    }
};

} // namespace halomesh::track4
