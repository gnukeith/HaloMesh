#include "tp3_transport.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace hm::tp3 {

namespace {

bool validate_disjoint_spans(const size_t rank_offsets[kWorldSize],
                             const size_t rank_bytes[kWorldSize], uint64_t max_payload_bytes,
                             size_t &total_out, std::string &err) {
    struct Span {
        size_t off;
        size_t len;
    };
    Span spans[kWorldSize];
    size_t sum = 0;
    size_t max_end = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (rank_bytes[r] > max_payload_bytes || rank_offsets[r] > max_payload_bytes ||
            rank_offsets[r] + rank_bytes[r] > max_payload_bytes) {
            err = "allgather span exceeds max_payload_bytes";
            return false;
        }
        if (sum > SIZE_MAX - rank_bytes[r]) {
            err = "allgather span size overflow";
            return false;
        }
        sum += rank_bytes[r];
        max_end = std::max(max_end, rank_offsets[r] + rank_bytes[r]);
        spans[r] = {rank_offsets[r], rank_bytes[r]};
    }
    if (sum > max_payload_bytes || max_end > max_payload_bytes) {
        err = "allgather total payload exceeds max_payload_bytes";
        return false;
    }
    std::sort(spans, spans + kWorldSize,
              [](const Span &a, const Span &b) { return a.off < b.off; });
    for (uint32_t i = 1; i < kWorldSize; ++i) {
        if (spans[i - 1].len > 0 && spans[i].len > 0 &&
            spans[i - 1].off + spans[i - 1].len > spans[i].off) {
            err = "allgather rank spans overlap";
            return false;
        }
    }
    total_out = max_end;
    return true;
}

uint64_t remaining_ns_clamped(std::chrono::steady_clock::time_point deadline) {
    if (deadline == std::chrono::steady_clock::time_point::max()) return 0u;
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 1u;
    const auto diff = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
    return diff > 0 ? uint64_t(diff) : 1u;
}

inline float rank_add_scalar(float a, float b) { return a != a ? a + a : a + b; }

} // namespace

const char *tp3_status_name(Tp3Status st) {
    switch (st) {
    case Tp3Status::Ok: return "Ok";
    case Tp3Status::InvalidArgument: return "InvalidArgument";
    case Tp3Status::InvalidGeometry: return "InvalidGeometry";
    case Tp3Status::ImpossibleSplitKZeroUlp: return "ImpossibleSplitKZeroUlp";
    case Tp3Status::LossyWireRejected: return "LossyWireRejected";
    case Tp3Status::ForbiddenTcpFallback: return "ForbiddenTcpFallback";
    case Tp3Status::MissingTransport: return "MissingTransport";
    case Tp3Status::PeerLost: return "PeerLost";
    case Tp3Status::Timeout: return "Timeout";
    case Tp3Status::Cancelled: return "Cancelled";
    case Tp3Status::NonFinite: return "NonFinite";
    case Tp3Status::SequenceMismatch: return "SequenceMismatch";
    case Tp3Status::BatchCapExceeded: return "BatchCapExceeded";
    case Tp3Status::TransportError: return "TransportError";
    case Tp3Status::IoError: return "IoError";
    }
    return "Unknown";
}

Tp3Status Tp3Transport::allgather_bf16_rows(uint32_t rank, const Tp3CollectiveTag &tag,
                                            const uint16_t *local_rows, uint16_t *full_rows,
                                            std::vector<uint8_t> &scratch,
                                            std::chrono::steady_clock::time_point deadline,
                                            std::string &err) {
    if (rank >= kWorldSize || !local_rows || !full_rows || tag.rows == 0u) {
        err = "invalid allgather_bf16_rows arguments";
        return Tp3Status::InvalidArgument;
    }
    if (tag.wire_dtype != Tp3WireDtype::Bf16) {
        err = "allgather_bf16_rows requires native BF16 wire dtype";
        return Tp3Status::InvalidArgument;
    }
    size_t rank_offsets[kWorldSize] = {0, 0, 0};
    size_t rank_bytes[kWorldSize] = {0, 0, 0};
    size_t total_cols = 0;
    size_t byte_off = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (tag.rank_cols[r] == 0u) {
            err = "allgather_bf16_rows rank_cols must be positive";
            return Tp3Status::InvalidGeometry;
        }
        rank_offsets[r] = byte_off;
        rank_bytes[r] = size_t(tag.rows) * size_t(tag.rank_cols[r]) * sizeof(uint16_t);
        byte_off += rank_bytes[r];
        total_cols += size_t(tag.rank_cols[r]);
    }
    scratch.resize(byte_off);
    Tp3Status st = allgather_bytes(rank, tag, rank_offsets, rank_bytes, local_rows, scratch.data(),
                                   deadline, err);
    if (st != Tp3Status::Ok) return st;

    // Unpack rank-major contiguous slices [r][row][col_r] into row-major [row][total_cols].
    size_t col_base[kWorldSize] = {0, size_t(tag.rank_cols[0]),
                                   size_t(tag.rank_cols[0]) + size_t(tag.rank_cols[1])};
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const uint16_t *src_r = reinterpret_cast<const uint16_t *>(scratch.data() + rank_offsets[r]);
        const size_t rc = size_t(tag.rank_cols[r]);
        for (uint32_t row = 0; row < tag.rows; ++row) {
            std::memcpy(full_rows + size_t(row) * total_cols + col_base[r],
                        src_r + size_t(row) * rc, rc * sizeof(uint16_t));
        }
    }
    return Tp3Status::Ok;
}

Tp3Status Tp3Transport::allgather_fp32_rows(uint32_t rank, const Tp3CollectiveTag &tag,
                                            const float *local_rows, float *full_rows,
                                            std::vector<uint8_t> &scratch,
                                            std::chrono::steady_clock::time_point deadline,
                                            std::string &err) {
    if (rank >= kWorldSize || !local_rows || !full_rows || tag.rows == 0u) {
        err = "invalid allgather_fp32_rows arguments";
        return Tp3Status::InvalidArgument;
    }
    if (tag.wire_dtype != Tp3WireDtype::Fp32) {
        err = "FP32 output exchange rejects non-FP32 wire dtype (no lossy BF16 truncation)";
        return Tp3Status::LossyWireRejected;
    }
    const size_t local_elems = size_t(tag.rows) * size_t(tag.rank_cols[rank]);
    for (size_t i = 0; i < local_elems; ++i) {
        if (!std::isfinite(local_rows[i])) {
            err = "non-finite local FP32 output before allgather";
            return Tp3Status::NonFinite;
        }
    }
    size_t rank_offsets[kWorldSize] = {0, 0, 0};
    size_t rank_bytes[kWorldSize] = {0, 0, 0};
    size_t total_cols = 0;
    size_t byte_off = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (tag.rank_cols[r] == 0u) {
            err = "allgather_fp32_rows rank_cols must be positive";
            return Tp3Status::InvalidGeometry;
        }
        rank_offsets[r] = byte_off;
        rank_bytes[r] = size_t(tag.rows) * size_t(tag.rank_cols[r]) * sizeof(float);
        byte_off += rank_bytes[r];
        total_cols += size_t(tag.rank_cols[r]);
    }
    scratch.resize(byte_off);
    Tp3Status st = allgather_bytes(rank, tag, rank_offsets, rank_bytes, local_rows, scratch.data(),
                                   deadline, err);
    if (st != Tp3Status::Ok) return st;

    // Validate all received FP32 elements are finite BEFORE committing into full_rows.
    const float *gathered = reinterpret_cast<const float *>(scratch.data());
    const size_t total_elems = size_t(tag.rows) * total_cols;
    for (size_t i = 0; i < total_elems; ++i) {
        if (!std::isfinite(gathered[i])) {
            err = "non-finite FP32 output received from peer during allgather";
            return Tp3Status::NonFinite;
        }
    }

    size_t col_base[kWorldSize] = {0, size_t(tag.rank_cols[0]),
                                   size_t(tag.rank_cols[0]) + size_t(tag.rank_cols[1])};
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const float *src_r = reinterpret_cast<const float *>(scratch.data() + rank_offsets[r]);
        const size_t rc = size_t(tag.rank_cols[r]);
        for (uint32_t row = 0; row < tag.rows; ++row) {
            std::memcpy(full_rows + size_t(row) * total_cols + col_base[r],
                        src_r + size_t(row) * rc, rc * sizeof(float));
        }
    }
    return Tp3Status::Ok;
}

namespace {

Tp3Status map_stock_status(hm_transport_status_t st) {
    switch (st) {
    case HM_TRANSPORT_OK:
        return Tp3Status::Ok;
    case HM_TRANSPORT_E_RDMA_TIMEOUT:
    case HM_TRANSPORT_E_TIMEOUT:
    case HM_TRANSPORT_E_CREDIT_TIMEOUT:
        return Tp3Status::Timeout;
    case HM_TRANSPORT_E_CANCELLED:
        return Tp3Status::Cancelled;
    case HM_TRANSPORT_E_RDMA_INIT:
    case HM_TRANSPORT_E_RDMA_PORT_DOWN:
    case HM_TRANSPORT_E_RDMA_QP:
    case HM_TRANSPORT_E_GID_MISMATCH:
    case HM_TRANSPORT_E_HANDSHAKE:
    case HM_TRANSPORT_E_FATAL:
        return Tp3Status::PeerLost;
    case HM_TRANSPORT_E_RDMA_TAG_MISMATCH:
    case HM_TRANSPORT_E_RDMA_PROTOCOL:
    case HM_TRANSPORT_E_BAD_LAYOUT:
        return Tp3Status::SequenceMismatch;
    default:
        return Tp3Status::TransportError;
    }
}

std::string stock_status_desc(hm_transport_status_t st) {
    return "stock_status=" + std::to_string(int(st));
}

} // namespace

Tp3Status RoceTp3Transport::create(uint32_t local_rank, const HmRdmaAllGatherOps &ops,
                                   std::unique_ptr<RoceTp3Transport> &out, std::string &err) {
    out.reset();
    if (local_rank >= kWorldSize) {
        err = "RoCE rank must be in 0..2";
        return Tp3Status::InvalidArgument;
    }
    if (!ops.engine || !ops.health || !ops.allgather_bytes) {
        err = "RoCE adapter requires non-null engine, health, and allgather_bytes callbacks";
        return Tp3Status::MissingTransport;
    }
    if (ops.slots < 2u || ops.slots > HM_RDMA_MAX_SLOTS) {
        err = "RoCE adapter slots must be in 2..HM_RDMA_MAX_SLOTS (got " +
              std::to_string(ops.slots) + ")";
        return Tp3Status::InvalidArgument;
    }
    if (ops.max_payload_bytes == 0u || ops.max_payload_bytes > HM_RDMA_MAX_PAYLOAD_BYTES ||
        (ops.max_payload_bytes % 4u) != 0u) {
        err = "RoCE adapter max_payload_bytes must be non-zero, multiple of 4, <= "
              "HM_RDMA_MAX_PAYLOAD_BYTES";
        return Tp3Status::InvalidArgument;
    }
    if (ops.collective_timeout_ns == 0u ||
        ops.collective_timeout_ns > kMaxCollectiveTimeoutNs) {
        err = "RoCE adapter collective_timeout_ns must be in 1..1000000000 ns";
        return Tp3Status::InvalidArgument;
    }
    auto t = std::unique_ptr<RoceTp3Transport>(new RoceTp3Transport());
    t->local_rank_ = local_rank;
    t->ops_ = ops;
    t->expected_seq_ = 0u;
    t->completed_exchanges_.store(0u, std::memory_order_relaxed);
    t->fault_status_.store(int(Tp3Status::Ok), std::memory_order_relaxed);
    t->fault_detail_.clear();
    t->in_flight_.store(false, std::memory_order_relaxed);
    t->epoch_active_ = false;
    t->strict_epoch_ = false;
    t->current_epoch_ = 0u;
    t->last_started_epoch_ = 0u;
    t->has_started_epoch_ = false;
    t->exchanges_in_epoch_ = 0u;
    t->have_last_tag_ = false;
    t->last_stage_idx_ = 0u;
    t->last_phase_ = Tp3ExchangePhase::InputKAllGatherBf16;
    out = std::move(t);
    return Tp3Status::Ok;
}

Tp3Status RoceTp3Transport::poison(Tp3Status st, const std::string &detail) {
    if (st == Tp3Status::Ok) st = Tp3Status::TransportError;
    int expected = int(Tp3Status::Ok);
    if (!fault_status_.compare_exchange_strong(expected, int(st), std::memory_order_acq_rel,
                                               std::memory_order_acquire)) {
        st = Tp3Status(expected);
    }
    if (fault_detail_.empty()) fault_detail_ = detail;
    return st;
}

Tp3Status RoceTp3Transport::call_health(std::string &err) {
    const Tp3Status poisoned = fault_status();
    if (poisoned != Tp3Status::Ok) {
        err = fault_detail_.empty() ? "RoCE transport poisoned after prior fault" : fault_detail_;
        return poisoned;
    }
    const hm_transport_status_t hs = ops_.health(ops_.engine);
    if (hs != HM_TRANSPORT_OK) {
        err = "stock RDMA transport unhealthy (" + stock_status_desc(hs) + ")";
        return map_stock_status(hs);
    }
    return Tp3Status::Ok;
}

Tp3Status RoceTp3Transport::open_epoch(uint64_t epoch_id, bool strict, std::string &err) {
    if (in_flight_.load(std::memory_order_acquire)) {
        err = "cannot open epoch while an exchange is in flight";
        return Tp3Status::SequenceMismatch;
    }
    const Tp3Status poisoned = fault_status();
    if (poisoned != Tp3Status::Ok) {
        err = fault_detail_.empty() ? "RoCE transport poisoned after prior fault" : fault_detail_;
        return poisoned;
    }
    if (strict) {
        if (epoch_id == 0u) {
            err = "explicit epoch_id must be non-zero";
            return Tp3Status::InvalidArgument;
        }
        if (has_started_epoch_ && epoch_id <= last_started_epoch_) {
            err = "epoch_id must be strictly greater than the previous epoch (replay rejected)";
            return Tp3Status::SequenceMismatch;
        }
        last_started_epoch_ = epoch_id;
        has_started_epoch_ = true;
    }
    current_epoch_ = strict ? epoch_id : 0u;
    strict_epoch_ = strict;
    epoch_active_ = true;
    expected_seq_ = 0u;
    exchanges_in_epoch_ = 0u;
    have_last_tag_ = false;
    last_stage_idx_ = 0u;
    last_phase_ = Tp3ExchangePhase::InputKAllGatherBf16;
    err.clear();
    return Tp3Status::Ok;
}

Tp3Status RoceTp3Transport::begin_epoch(uint64_t epoch_id, std::string &err) {
    if (in_flight_.load(std::memory_order_acquire)) {
        err = "cannot begin epoch while an exchange is in flight";
        return Tp3Status::SequenceMismatch;
    }
    if (poisoned()) {
        const Tp3Status st = fault_status();
        err = fault_detail_.empty() ? "RoCE transport poisoned after prior fault" : fault_detail_;
        return st;
    }
    if (epoch_id == 0u) {
        err = "explicit epoch_id must be non-zero";
        return Tp3Status::InvalidArgument;
    }
    Tp3Status hst = call_health(err);
    if (hst != Tp3Status::Ok) return hst;
    return open_epoch(epoch_id, true, err);
}

Tp3Status RoceTp3Transport::check_health(uint32_t rank, std::string &err) {
    if (rank != local_rank_) {
        err = "rank mismatch on RoCE transport health check";
        return Tp3Status::InvalidArgument;
    }
    const Tp3Status poisoned = fault_status();
    if (poisoned != Tp3Status::Ok) {
        err = fault_detail_.empty() ? "RoCE transport poisoned after prior fault" : fault_detail_;
        return poisoned;
    }
    Tp3Status hst = call_health(err);
    if (hst != Tp3Status::Ok) return hst;
    if (ops_.require_explicit_epoch || strict_epoch_) {
        return Tp3Status::Ok;
    }
    // Legacy compatibility: callers that do not enable explicit epochs use check_health at
    // forward start as the boundary. This is the ONLY place expected_seq_ resets without
    // begin_epoch; allgather_bytes never resets on tag shape/seq.
    return open_epoch(0u, false, err);
}

Tp3Status RoceTp3Transport::allgather_bytes(uint32_t rank, const Tp3CollectiveTag &tag,
                                            const size_t rank_offsets[kWorldSize],
                                            const size_t rank_bytes[kWorldSize],
                                            const void *local_src, void *full_dst,
                                            std::chrono::steady_clock::time_point deadline,
                                            std::string &err) {
    if (rank != local_rank_ || !local_src || !full_dst) {
        err = "invalid RoCE allgather_bytes arguments";
        return Tp3Status::InvalidArgument;
    }
    const Tp3Status poisoned = fault_status();
    if (poisoned != Tp3Status::Ok) {
        err = fault_detail_.empty() ? "RoCE transport poisoned after prior fault" : fault_detail_;
        return poisoned;
    }
    if (tag.phase == Tp3ExchangePhase::OutputColAllGatherFp32 &&
        tag.wire_dtype != Tp3WireDtype::Fp32) {
        err = "RoCE FP32 output exchange rejects BF16 wire dtype";
        return Tp3Status::LossyWireRejected;
    }
    if (tag.phase == Tp3ExchangePhase::InputKAllGatherBf16 &&
        tag.wire_dtype != Tp3WireDtype::Bf16) {
        err = "RoCE input-K exchange requires native BF16 wire dtype";
        return Tp3Status::InvalidArgument;
    }
    if (!epoch_active_) {
        err = "RoCE exchange without an active epoch; call begin_epoch or check_health";
        return Tp3Status::SequenceMismatch;
    }
    if (tag.epoch != current_epoch_) {
        err = "RoCE epoch mismatch (tag epoch " + std::to_string(tag.epoch) + ", active " +
              std::to_string(current_epoch_) + ")";
        return Tp3Status::SequenceMismatch;
    }
    if (tag.seq != expected_seq_) {
        err = "RoCE exchange sequence mismatch (got " + std::to_string(tag.seq) + ", expected " +
              std::to_string(expected_seq_) + ")";
        return Tp3Status::SequenceMismatch;
    }
    // Protocol ordering: first exchange of an epoch is stage 0 InputK; each stage has one
    // InputK followed by one OutputCol exchange; stages advance strictly by one.
    if (!have_last_tag_) {
        if (tag.stage_idx != 0u || tag.phase != Tp3ExchangePhase::InputKAllGatherBf16) {
            err = "RoCE epoch must begin at stage 0 InputK";
            return Tp3Status::SequenceMismatch;
        }
    } else {
        const bool same_stage_ok = tag.stage_idx == last_stage_idx_ &&
                                   last_phase_ == Tp3ExchangePhase::InputKAllGatherBf16 &&
                                   tag.phase == Tp3ExchangePhase::OutputColAllGatherFp32;
        // stage_idx advances by one per projection; a stage_idx reset to 0 is permitted
        // only at an Input phase immediately after an Output phase (multi-batch reset by
        // the model owner). Sequence numbers must still be strictly increasing.
        const bool new_stage_ok =
            last_phase_ == Tp3ExchangePhase::OutputColAllGatherFp32 &&
            tag.phase == Tp3ExchangePhase::InputKAllGatherBf16 &&
            (tag.stage_idx == last_stage_idx_ + 1u || tag.stage_idx == 0u);
        if (!same_stage_ok && !new_stage_ok) {
            err = "RoCE stage exchange order must be InputK then OutputCol with monotonic stages";
            return Tp3Status::SequenceMismatch;
        }
    }
    const auto now0 = std::chrono::steady_clock::now();
    const bool finite_deadline = deadline != std::chrono::steady_clock::time_point::max();
    if (finite_deadline && now0 >= deadline) {
        err = "RoCE allgather deadline expired before post";
        return Tp3Status::Timeout;
    }
    if (finite_deadline) {
        const uint64_t remaining = uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now0).count());
        if (remaining < ops_.collective_timeout_ns) {
            err = "RoCE remaining deadline is smaller than the stock collective_timeout_ns; "
                  "refusing to start a potentially unbounded stock call";
            return Tp3Status::Timeout;
        }
    }
    size_t total_bytes = 0;
    if (!validate_disjoint_spans(rank_offsets, rank_bytes, ops_.max_payload_bytes, total_bytes,
                                 err)) {
        return Tp3Status::InvalidArgument;
    }
    bool expected_in_flight = false;
    if (!in_flight_.compare_exchange_strong(expected_in_flight, true, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        err = "concurrent/reentrant RoCE allgather is forbidden";
        return Tp3Status::SequenceMismatch;
    }
    struct InFlightGuard {
        std::atomic<bool> &flag;
        ~InFlightGuard() { flag.store(false, std::memory_order_release); }
    } guard{in_flight_};

    const uint32_t slot =
        uint32_t(completed_exchanges_.load(std::memory_order_acquire) % ops_.slots);
    const auto call_start = std::chrono::steady_clock::now();
    const hm_transport_status_t rc = ops_.allgather_bytes(
        ops_.engine, slot, rank_offsets, rank_bytes, local_src, full_dst);
    const auto call_end = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns =
        uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(call_end - call_start)
                     .count());
    if (rc != HM_TRANSPORT_OK) {
        const Tp3Status mapped = map_stock_status(rc);
        const std::string detail = "stock hm_rdma_allgather_bytes failed (" +
                                   stock_status_desc(rc) + ")";
        err = detail;
        return poison(mapped, detail);
    }
    if (elapsed_ns > ops_.collective_timeout_ns) {
        const std::string detail =
            "stock hm_rdma_allgather_bytes returned OK after exceeding collective_timeout_ns (" +
            std::to_string(elapsed_ns) + " ns > " +
            std::to_string(ops_.collective_timeout_ns) + " ns)";
        err = detail;
        return poison(Tp3Status::Timeout, detail);
    }
    if (finite_deadline && call_end >= deadline) {
        const std::string detail = "RoCE allgather completed after the caller deadline";
        err = detail;
        return poison(Tp3Status::Timeout, detail);
    }
    if (rank_bytes[rank] > 0u) {
        const auto *dst_slice =
            static_cast<const uint8_t *>(full_dst) + rank_offsets[rank];
        if (std::memcmp(dst_slice, local_src, rank_bytes[rank]) != 0) {
            const std::string detail =
                "stock allgather completion did not publish the local rank slice at rank_offset";
            err = detail;
            return poison(Tp3Status::SequenceMismatch, detail);
        }
    }
    ++expected_seq_;
    ++exchanges_in_epoch_;
    have_last_tag_ = true;
    last_stage_idx_ = tag.stage_idx;
    last_phase_ = tag.phase;
    completed_exchanges_.fetch_add(1u, std::memory_order_acq_rel);
    err.clear();
    return Tp3Status::Ok;
}

Tp3Status LocalCpuTp3Transport::poison_fabric(Tp3Status st) {
    int expected = int(Tp3Status::Ok);
    if (!fail_status_.compare_exchange_strong(expected, int(st), std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
        st = Tp3Status(expected);
    }
    pre_barrier_.cancel();
    post_barrier_.cancel();
    return st;
}

LocalCpuTp3Transport::LocalCpuTp3Transport(uint32_t spin_iters) : spin_iters_(spin_iters) {
    reset();
}

void LocalCpuTp3Transport::reset(const FaultConfig &fault) {
    fault_ = fault;
    fail_status_.store(int(Tp3Status::Ok), std::memory_order_relaxed);
    expected_seq_.store(0u, std::memory_order_relaxed);
    (void)pre_barrier_.init(kWorldSize, spin_iters_);
    (void)post_barrier_.init(kWorldSize, spin_iters_);
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        slots_[r] = SlotState{};
    }
    std::lock_guard<std::mutex> lk(log_mu_);
    log_.clear();
}

void LocalCpuTp3Transport::cancel() { (void)poison_fabric(Tp3Status::Cancelled); }

Tp3Status LocalCpuTp3Transport::check_health(uint32_t rank, std::string &err) {
    if (rank >= kWorldSize) {
        err = "invalid rank in LocalCpuTp3Transport::check_health";
        return Tp3Status::InvalidArgument;
    }
    if (fault_.missing_rank >= 0 && fault_.missing_rank < int(kWorldSize)) {
        err = "rank " + std::to_string(fault_.missing_rank) + " missing from 3-rank fabric";
        return Tp3Status::PeerLost;
    }
    const int st = fail_status_.load(std::memory_order_acquire);
    if (st != int(Tp3Status::Ok)) {
        err = "local CPU TP3 fabric poisoned after prior fault";
        return Tp3Status(st);
    }
    return Tp3Status::Ok;
}

Tp3Status LocalCpuTp3Transport::allgather_bytes(uint32_t rank, const Tp3CollectiveTag &tag,
                                                const size_t rank_offsets[kWorldSize],
                                                const size_t rank_bytes[kWorldSize],
                                                const void *local_src, void *full_dst,
                                                std::chrono::steady_clock::time_point deadline,
                                                std::string &err) {
    if (rank >= kWorldSize || !local_src || !full_dst) {
        err = "invalid LocalCpuTp3Transport allgather_bytes arguments";
        return Tp3Status::InvalidArgument;
    }
    if (fault_.missing_rank >= 0 && fault_.missing_rank < int(kWorldSize)) {
        err = "missing rank " + std::to_string(fault_.missing_rank);
        return Tp3Status::PeerLost;
    }
    {
        const int st = fail_status_.load(std::memory_order_acquire);
        if (st != int(Tp3Status::Ok)) {
            err = "fabric already poisoned";
            return Tp3Status(st);
        }
    }
    {
        const uint32_t expected = expected_seq_.load(std::memory_order_acquire);
        if (tag.seq != expected) {
            err = "local CPU fabric exchange sequence mismatch (got " +
                  std::to_string(tag.seq) + ", expected " + std::to_string(expected) +
                  "); call reset() for a new epoch";
            return poison_fabric(Tp3Status::SequenceMismatch);
        }
    }
    if (deadline != std::chrono::steady_clock::time_point::max() &&
        std::chrono::steady_clock::now() >= deadline) {
        err = "allgather deadline expired";
        return poison_fabric(Tp3Status::Timeout);
    }
    if (fault_.fault_at_stage >= 0 && int(tag.stage_idx) == fault_.fault_at_stage) {
        err = "injected stage fault at stage " + std::to_string(tag.stage_idx);
        return poison_fabric(fault_.fault_status);
    }
    size_t total_bytes = 0;
    if (!validate_disjoint_spans(rank_offsets, rank_bytes, 256ULL * 1024ULL * 1024ULL, total_bytes,
                                 err)) {
        return Tp3Status::InvalidArgument;
    }

    // Publish this rank's slice before pre-barrier.
    SlotState &my = slots_[rank];
    my.tag = tag;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        my.rank_offsets[r] = rank_offsets[r];
        my.rank_bytes[r] = rank_bytes[r];
    }
    my.data.resize(rank_bytes[rank]);
    std::memcpy(my.data.data(), local_src, rank_bytes[rank]);
    if (fault_.nonfinite_stage >= 0 && int(tag.stage_idx) == fault_.nonfinite_stage &&
        int(rank) == fault_.nonfinite_rank &&
        tag.phase == Tp3ExchangePhase::OutputColAllGatherFp32 &&
        my.data.size() >= sizeof(float)) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(my.data.data(), &qnan, sizeof(float));
    }
    my.valid = true;

    // Simulated hung peer: never enters pre_barrier_, forcing peers to hit bounded deadline.
    if (fault_.hang_stage >= 0 && int(tag.stage_idx) == fault_.hang_stage &&
        int(rank) == fault_.hang_rank) {
        const uint64_t wait_ns = remaining_ns_clamped(deadline);
        if (wait_ns > 0u) {
            std::this_thread::sleep_for(std::chrono::nanoseconds(wait_ns));
        }
        err = "simulated hung peer rank " + std::to_string(rank);
        return poison_fabric(Tp3Status::Timeout);
    }

    auto resolve_barrier_failure = [&](pool::PoolStatus bst, const char *which) -> Tp3Status {
        const int cur = fail_status_.load(std::memory_order_acquire);
        Tp3Status out_st = Tp3Status::Ok;
        if (cur != int(Tp3Status::Ok)) {
            out_st = poison_fabric(Tp3Status(cur));
        } else if (bst == pool::PoolStatus::Timeout || bst == pool::PoolStatus::Cancelled) {
            // Every explicit cancel/fault latches fail_status_ BEFORE setting the barrier poison
            // bit; observing Cancelled while fail_status_ is still Ok means a peer timed out inside
            // BoundedSpinBarrier and poisoned the barrier.
            out_st = poison_fabric(Tp3Status::Timeout);
        } else {
            out_st = poison_fabric(Tp3Status::TransportError);
        }
        err = std::string("allgather ") + which + " failed: " + tp3_status_name(out_st);
        return out_st;
    };

    const uint64_t timeout_ns = remaining_ns_clamped(deadline);
    const pool::PoolStatus bst = pre_barrier_.arrive_and_wait(rank, timeout_ns);
    if (bst != pool::PoolStatus::Ok) {
        return resolve_barrier_failure(bst, "pre-barrier");
    }

    // Verify all 3 ranks agree on exact sequence, stage, op, phase, dtype, and span tables.
    bool mismatch = false;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const SlotState &sr = slots_[r];
        if (!sr.valid || sr.tag.seq != tag.seq || sr.tag.stage_idx != tag.stage_idx ||
            sr.tag.layer_idx != tag.layer_idx || sr.tag.op != tag.op || sr.tag.phase != tag.phase ||
            sr.tag.wire_dtype != tag.wire_dtype || sr.tag.rows != tag.rows) {
            mismatch = true;
            break;
        }
        for (uint32_t k = 0; k < kWorldSize; ++k) {
            if (sr.rank_offsets[k] != rank_offsets[k] || sr.rank_bytes[k] != rank_bytes[k]) {
                mismatch = true;
                break;
            }
        }
    }
    if (!mismatch) {
        auto *dst_bytes = static_cast<uint8_t *>(full_dst);
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            std::memcpy(dst_bytes + rank_offsets[r], slots_[r].data.data(), rank_bytes[r]);
        }
        if (rank == 0u) {
            std::lock_guard<std::mutex> lk(log_mu_);
            log_.push_back(Tp3ExchangeRecord{tag, uint64_t(total_bytes)});
            expected_seq_.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    const pool::PoolStatus pst = post_barrier_.arrive_and_wait(rank, remaining_ns_clamped(deadline));
    if (mismatch) {
        err = "collective tag/layout mismatch across ranks";
        return poison_fabric(Tp3Status::SequenceMismatch);
    }
    if (pst != pool::PoolStatus::Ok) {
        return resolve_barrier_failure(pst, "post-barrier");
    }
    return Tp3Status::Ok;
}

std::vector<Tp3ExchangeRecord> LocalCpuTp3Transport::recorded_exchanges() const {
    std::lock_guard<std::mutex> lk(log_mu_);
    return log_;
}

uint32_t LocalCpuTp3Transport::distinct_stage_count() const {
    std::lock_guard<std::mutex> lk(log_mu_);
    std::set<uint32_t> stages;
    for (const auto &r : log_) stages.insert(r.tag.stage_idx);
    return uint32_t(stages.size());
}

void reduce3_canonical_fp32_diagnostic(const float *p0, const float *p1, const float *p2,
                                       float *out, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    auto vadd_pinned = [](__m512 a, __m512 b) -> __m512 {
        __m512 res;
        asm("vaddps {%2, %1, %0|%0, %1, %2}" : "=v"(res) : "v"(a), "vm"(b));
        return res;
    };
    for (; i + 16 <= n; i += 16) {
        __m512 s = vadd_pinned(vadd_pinned(_mm512_loadu_ps(p0 + i), _mm512_loadu_ps(p1 + i)),
                               _mm512_loadu_ps(p2 + i));
        _mm512_storeu_ps(out + i, s);
    }
#endif
    for (; i < n; ++i) {
        out[i] = rank_add_scalar(rank_add_scalar(p0[i], p1[i]), p2[i]);
    }
}

} // namespace hm::tp3
