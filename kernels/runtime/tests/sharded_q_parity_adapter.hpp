#pragma once

// Test-only adapter for parent silicon parity harnesses (such as frozen
// fabric_parity.cpp::compare_drafts) that expect dense K * kVocab binary64
// proposal distributions (`pending_q_probs`) when testing the switchable
// `HALOMESH_SHARDED_SAMPLING=1` candidate.
//
// Strictly test-only: never linked into libhalomesh_runtime.so, never edits
// frozen harnesses, and never alters production runtime memory or wire traffic.

#include "runtime_internal.hpp"

#include <cstring>
#include <vector>

namespace hmrt::test_adapter {

// Reconstruct a single dense `kVocab` binary64 probability vector from a compact
// `ShardedDist` across all 3 ranks using the engine's real RDMA fabric when
// distributed shards (`LocalLogits` / `LocalProbs`) are present.
// For `Kind::Sparse`, all 3 ranks already hold the exact sorted support locally,
// so reconstruction requires zero RDMA traffic.
inline hm_engine_status_t reconstruct_dense_q_row(Engine &e, const ShardedDist &dist,
                                                  std::vector<double> &full_out) {
    full_out.assign(size_t(kVocab), 0.0);
    if (dist.kind == ShardedDist::Kind::Empty) return HM_ENGINE_E_PROTOCOL;
    if (dist.vocab != uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
    if (dist.kind == ShardedDist::Kind::Sparse) {
        for (const auto &entry : dist.sparse) {
            if (entry.id >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
            full_out[entry.id] = entry.prob;
        }
        return HM_ENGINE_OK;
    }

    const uint32_t rank = e.cfg.rank;
    if (rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;

    ShardLayout layout{};
    if (!ShardLayout::build(kVocab, layout)) return HM_ENGINE_E_PROTOCOL;
    if (dist.shard_off != layout.offsets[rank] || dist.shard_len != layout.sizes[rank])
        return HM_ENGINE_E_PROTOCOL;

    std::vector<double> local;
    dist.materialize_local(dist.shard_off, dist.shard_len, local);
    if (local.size() != dist.shard_len) return HM_ENGINE_E_PROTOCOL;

    const size_t offsets[HM_RDMA_WORLD_SIZE]{
        size_t(layout.offsets[0]) * sizeof(double),
        size_t(layout.offsets[1]) * sizeof(double),
        size_t(layout.offsets[2]) * sizeof(double),
    };
    const size_t bytes[HM_RDMA_WORLD_SIZE]{
        size_t(layout.sizes[0]) * sizeof(double),
        size_t(layout.sizes[1]) * sizeof(double),
        size_t(layout.sizes[2]) * sizeof(double),
    };
    std::memcpy(full_out.data() + layout.offsets[rank], local.data(), bytes[rank]);
    const hm_transport_status_t rc =
        hm_rdma_allgather_bytes(e.fabric.rdma, 0, offsets, bytes, local.data(), full_out.data());
    if (rc != HM_TRANSPORT_OK) {
        if (rc == HM_TRANSPORT_E_CAPACITY) return HM_ENGINE_E_CAPACITY;
        if (rc == HM_TRANSPORT_E_INVALID) return HM_ENGINE_E_PROTOCOL;
        return HM_ENGINE_E_RDMA;
    }
    return HM_ENGINE_OK;
}

// Reconstruct dense `K * kVocab` binary64 pending proposal distributions for one
// sequence. In legacy mode (`!e.sharded_sampling`), returns a copy of
// `seq.pending_q_probs`. In sharded mode (`e.sharded_sampling`), reconstructs
// dense rows from `seq.pending_q_sharded` while verifying `seq.pending_q_probs`
// remained empty (zero redundant dense Q allocation).
inline hm_engine_status_t reconstruct_dense_pending_q(Engine &e, const SeqState &seq,
                                                      std::vector<double> &dense_out) {
    dense_out.clear();
    if (!e.sharded_sampling) {
        dense_out = seq.pending_q_probs;
        return HM_ENGINE_OK;
    }
    if (!seq.pending_q_probs.empty()) return HM_ENGINE_E_PROTOCOL;
    const size_t rows = seq.pending_q_sharded.rows();
    dense_out.reserve(rows * size_t(kVocab));
    std::vector<double> row;
    for (size_t r = 0; r < rows; ++r) {
        auto st = reconstruct_dense_q_row(e, seq.pending_q_sharded.dists[r], row);
        if (st != HM_ENGINE_OK) return st;
        dense_out.insert(dense_out.end(), row.begin(), row.end());
    }
    return HM_ENGINE_OK;
}

struct DenseQDiff {
    bool exact = true;
    size_t row = 0;
    uint32_t token = 0;
    uint64_t expected_bits = 0;
    uint64_t actual_bits = 0;
};

// Bit-exact binary64 comparison between two flat `rows * kVocab` probability arrays.
inline DenseQDiff compare_reconstructed_q_bitexact(const std::vector<double> &expected,
                                                   const std::vector<double> &actual) {
    DenseQDiff diff{};
    if (expected.size() != actual.size() || (expected.size() % size_t(kVocab)) != 0u) {
        diff.exact = false;
        return diff;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        uint64_t eb = 0, ab = 0;
        std::memcpy(&eb, &expected[i], 8);
        std::memcpy(&ab, &actual[i], 8);
        if (eb != ab) {
            diff.exact = false;
            diff.row = i / size_t(kVocab);
            diff.token = uint32_t(i % size_t(kVocab));
            diff.expected_bits = eb;
            diff.actual_bits = ab;
            return diff;
        }
    }
    return diff;
}

} // namespace hmrt::test_adapter
