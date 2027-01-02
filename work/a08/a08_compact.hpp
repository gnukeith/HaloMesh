// A08 candidate: bounded positive top-k compact vocabulary exchange.
//
// The including translation unit must already have compiled the native
// runtime/src/math.cpp (Rng, sample_logits, build_distribution, sample_distribution,
// split32_extents). Nothing here re-implements a sampler: the compact union is
// handed to the unmodified native routines.
//
// Wire format, one block per (plan row, sender rank), padded to a symmetric stride
// so the existing all-gather primitive can carry it unchanged:
//   0  u16 count   records that follow; 0 whenever flags != 0
//   2  u16 flags   bit0 local shard holds NaN or +inf, bit1 row inactive
//   4  u32 tag     uint32(step) ^ (uint32(row) * 0x9e3779b1)
//   8  u32 kcap    the row's top_k; every rank must agree
//   12 count * { u16 local_offset; f32 logit_bits }
#ifndef A08_COMPACT_HPP
#define A08_COMPACT_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace a08 {

constexpr int kRanks = 3;
constexpr size_t kHeaderBytes = 12;
constexpr size_t kRecordBytes = 6;
constexpr uint16_t kFlagInvalid = 1u;
constexpr uint16_t kFlagInactive = 2u;

struct RowParams {
    float temperature;
    uint32_t top_k;
    float top_p;
};

struct Geometry {
    int vocab = 0;
    int width[3] = {0, 0, 0};
    int off[4] = {0, 0, 0, 0};
    int wmax = 0;
};

// Native Block32 layout for the real vocabulary; a row-style split is used only
// by the harness for vocabularies the engine cannot shard (< 32 or not a
// multiple of 32). Nothing in the candidate depends on which one was used.
inline Geometry geometry(int vocab, bool force_row_split = false) {
    Geometry g;
    g.vocab = vocab;
    if (!force_row_split && vocab >= 32 && vocab % 32 == 0) {
        int e[3];
        hmrt::split32_extents(vocab, e);
        for (int r = 0; r < kRanks; ++r) g.width[r] = e[r];
    } else {
        const int base = vocab / kRanks, rem = vocab % kRanks;
        for (int r = 0; r < kRanks; ++r) g.width[r] = base + (r < rem ? 1 : 0);
    }
    g.off[0] = 0;
    for (int r = 0; r < kRanks; ++r) g.off[r + 1] = g.off[r] + g.width[r];
    g.wmax = std::max({g.width[0], g.width[1], g.width[2]});
    return g;
}

inline uint32_t row_tag(uint64_t step, uint32_t row) {
    return uint32_t(step) ^ (row * 0x9e3779b1u);
}

// Compact exchange applies only to a strict positive cap on a sampled row.
inline bool eligible(const RowParams &rp, const Geometry &g) {
    if (!(rp.temperature > 0.f) || !std::isfinite(rp.temperature)) return false;
    if (rp.top_k == 0u || rp.top_k >= uint32_t(g.vocab)) return false;
    if (g.wmax <= 0 || g.wmax >= 65536) return false;  // u16 local offset must be exact
    return true;
}

inline size_t stride_bytes(const RowParams &rp, const Geometry &g) {
    return kHeaderBytes + kRecordBytes * size_t(std::min<size_t>(rp.top_k, size_t(g.wmax)));
}

struct Cand {
    double k;
    int id;
};
// The native total order: math.cpp cmp_cand / cmp_order.
inline bool better(const Cand &a, const Cand &b) { return a.k != b.k ? a.k > b.k : a.id < b.id; }
// std::push_heap with `better` keeps the worst element at the root, which is
// the one a bounded top-k must evict. (Using the reversed comparator puts the
// best element at the root and silently keeps the first entries instead.)

// Select the local first min(k, width) entries and pack them. The whole shard is
// scanned before any prefix is chosen, so a NaN or +inf anywhere raises the
// collective exception instead of being silently dropped from the union.
inline uint16_t pack_local(const float *shard, int width, const RowParams &rp, size_t stride,
                           std::vector<uint8_t> &out, uint16_t *flags_out) {
    const double inv_t = 1.0 / double(std::max(rp.temperature, 1e-5f));
    const int m = int(std::min<size_t>(rp.top_k, size_t(width)));
    uint16_t flags = 0;
    std::vector<Cand> heap;
    heap.reserve(size_t(m) + 1);
    for (int i = 0; i < width; ++i) {
        const float v = shard[i];
        if (std::isnan(v) || (std::isinf(v) && v > 0.f)) flags |= kFlagInvalid;
        const Cand c{double(v) * inv_t, i};
        if (int(heap.size()) < m) {
            heap.push_back(c);
            std::push_heap(heap.begin(), heap.end(), better);
        } else if (m > 0 && better(c, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.back() = c;
            std::push_heap(heap.begin(), heap.end(), better);
        }
    }
    out.assign(stride, 0);
    uint16_t count = 0;
    if (!flags) {
        std::sort(heap.begin(), heap.end(), better);
        count = uint16_t(heap.size());
        for (size_t i = 0; i < heap.size(); ++i) {
            const uint16_t local = uint16_t(heap[i].id);
            std::memcpy(&out[kHeaderBytes + i * kRecordBytes], &local, 2);
            std::memcpy(&out[kHeaderBytes + i * kRecordBytes + 2], &shard[heap[i].id], 4);
        }
    }
    const uint32_t tag = 0;  // filled by the caller
    std::memcpy(&out[0], &count, 2);
    std::memcpy(&out[2], &flags, 2);
    std::memcpy(&out[4], &tag, 4);
    const uint32_t kcap = rp.top_k;
    std::memcpy(&out[8], &kcap, 4);
    *flags_out = flags;
    return count;
}

enum class Mode { Compact, Fallback, Invalid };

struct Row {
    Mode mode = Mode::Invalid;
    uint16_t flags = 0;
    std::vector<int> ids;      // ascending global id
    std::vector<float> logits; // parallel to ids
};

// Validate three received blocks and rebuild the union in ascending global id.
// Returns false only for a malformed packet (the step must abort, never diverge).
inline bool assemble(const std::vector<uint8_t> *wire, const Geometry &g, const RowParams &rp,
                     uint32_t tag, Row &out) {
    out = Row{};
    const size_t stride = stride_bytes(rp, g);
    uint16_t any_flags = 0;
    std::vector<int> ids;
    std::vector<float> logits;
    for (int r = 0; r < kRanks; ++r) {
        if (wire[r].size() != stride) return false;
        uint16_t count, flags;
        uint32_t got_tag, kcap;
        std::memcpy(&count, &wire[r][0], 2);
        std::memcpy(&flags, &wire[r][2], 2);
        std::memcpy(&got_tag, &wire[r][4], 4);
        std::memcpy(&kcap, &wire[r][8], 4);
        if (got_tag != tag || kcap != rp.top_k) return false;
        if (flags & ~uint16_t(kFlagInvalid | kFlagInactive)) return false;
        if (flags && count) return false;  // no prefix may be selected on an exception
        if (count > uint16_t(std::min<size_t>(rp.top_k, size_t(g.width[r])))) return false;
        any_flags |= flags;
        std::vector<uint8_t> seen(size_t(g.width[r]), 0);
        for (uint16_t i = 0; i < count; ++i) {
            uint16_t local;
            float v;
            std::memcpy(&local, &wire[r][kHeaderBytes + size_t(i) * kRecordBytes], 2);
            std::memcpy(&v, &wire[r][kHeaderBytes + size_t(i) * kRecordBytes + 2], 4);
            if (local >= g.width[r] || seen[local]) return false;
            if (std::isnan(v) || (std::isinf(v) && v > 0.f)) return false;
            seen[local] = 1;
            ids.push_back(g.off[r] + int(local));
            logits.push_back(v);
        }
    }
    if (any_flags) {
        // Collective exception: no prefix is assembled at all, so every rank
        // runs the original path and no rank can diverge.
        out.mode = Mode::Fallback;
        out.flags = any_flags;
        return true;
    }
    if (int(ids.size()) < int(rp.top_k)) return false;  // cannot reconstruct
    std::vector<int> order(ids.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return ids[size_t(a)] < ids[size_t(b)]; });
    out.mode = Mode::Compact;
    for (int i : order) {
        out.ids.push_back(ids[size_t(i)]);
        out.logits.push_back(logits[size_t(i)]);
    }
    // keep < n must hold or the native routine takes its full-vocabulary branch.
    while (int(out.ids.size()) <= int(rp.top_k)) {
        out.ids.push_back(std::numeric_limits<int>::max());
        out.logits.push_back(-std::numeric_limits<float>::infinity());
    }
    return true;
}

// Native build_distribution over the union, scattered to global ids.
inline void build_compact(const RowParams &rp, const Row &row, int vocab, std::vector<double> &probs) {
    std::vector<double> small(row.ids.size());
    hmrt::build_distribution(row.logits.data(), int(row.logits.size()), rp.temperature, rp.top_k,
                             rp.top_p, small);
    probs.assign(size_t(vocab), 0.0);
    for (size_t i = 0; i < row.ids.size(); ++i)
        if (row.ids[i] < vocab) probs[size_t(row.ids[i])] = small[i];
}

// Native sample_logits over the union, mapped back to a global id.
inline uint32_t sample_compact(const RowParams &rp, const Row &row, hmrt::Rng &rng, uint32_t *tie) {
    const uint32_t idx =
        hmrt::sample_logits(row.logits.data(), int(row.logits.size()), rp.temperature, rp.top_k,
                            rp.top_p, rng, tie);
    return uint32_t(row.ids[idx]);
}

}  // namespace a08
#endif
