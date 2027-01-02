#pragma once

#include "thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace hm::tp3 {

constexpr uint32_t kWorldSize = 3u;
constexpr uint32_t kDefaultMcapRows = 1200u;

enum class Tp3Status : int {
    Ok = 0,
    InvalidArgument = -1,
    InvalidGeometry = -2,
    ImpossibleSplitKZeroUlp = -3,
    LossyWireRejected = -4,
    ForbiddenTcpFallback = -5,
    MissingTransport = -6,
    PeerLost = -7,
    Timeout = -8,
    Cancelled = -9,
    NonFinite = -10,
    SequenceMismatch = -11,
    BatchCapExceeded = -12,
    TransportError = -13,
    IoError = -14
};

const char *tp3_status_name(Tp3Status st);

enum class Tp3TransportKind : uint8_t {
    RoceRdma = 0,       // libibverbs RoCE v2 via HmRdmaAllGatherOps adapter
    LocalCpuFabric = 1, // Bounded in-process 3-rank deterministic CPU fabric (offline tests)
    TcpForbidden = 2    // Explicitly represented so validator detects & rejects TCP fallback
};

enum class Tp3WireDtype : uint8_t {
    Fp32 = 0,
    Bf16 = 1
};

enum class Tp3ExactnessContract : uint8_t {
    // Strictly preserves 0-ULP bit-for-bit equality against the unsharded single-node baseline.
    StrictBaselineZeroUlp = 0
};

enum class Tp3ExecutionMode : uint8_t {
    // Full-K output-column sharding + lossless AllGather (zero FP32 reassociation, 0 ULP).
    FullKColumnShardAllGather = 0,
    // Row-parallel split-K partial-sum reduction (reassociates FP32 addition; rejected under
    // StrictBaselineZeroUlp because 0-ULP equivalence with baseline is impossible).
    SplitKPartialSum = 1
};

enum class Tp3StageOp : uint8_t {
    ConvOut = 0,
    AttnOProj = 1,
    FfnW2 = 2
};

enum class Tp3ExchangePhase : uint8_t {
    InputKAllGatherBf16 = 0,
    OutputColAllGatherFp32 = 1
};

struct Tp3CollectiveTag {
    uint32_t seq = 0;       // Monotonic exchange sequence (0, 1, ...)
    uint32_t stage_idx = 0; // Sharded projection stage index (0..47 for 24-layer d1-2B)
    uint32_t layer_idx = 0;
    Tp3StageOp op = Tp3StageOp::ConvOut;
    Tp3ExchangePhase phase = Tp3ExchangePhase::InputKAllGatherBf16;
    Tp3WireDtype wire_dtype = Tp3WireDtype::Bf16;
    uint32_t rows = 0;
    uint32_t rank_cols[kWorldSize] = {0, 0, 0};
};

struct Tp3ExchangeRecord {
    Tp3CollectiveTag tag;
    uint64_t total_wire_bytes = 0;
};

// Abstract CPU-only TP3 transport boundary.
// Implementations must never silently fall back to TCP or single-node execution.
class Tp3Transport {
public:
    virtual ~Tp3Transport() = default;

    virtual Tp3TransportKind kind() const = 0;
    virtual Tp3Status check_health(uint32_t rank, std::string &err) = 0;

    // One-round lossless disjoint-slice AllGather across 3 ranks (matching
    // hm_rdma_allgather_bytes semantics: rank r owns rank_bytes[r] at full_dst + rank_offsets[r]).
    virtual Tp3Status allgather_bytes(uint32_t rank, const Tp3CollectiveTag &tag,
                                      const size_t rank_offsets[kWorldSize],
                                      const size_t rank_bytes[kWorldSize], const void *local_src,
                                      void *full_dst,
                                      std::chrono::steady_clock::time_point deadline,
                                      std::string &err) = 0;

    // Typed lossless AllGather for row-major BF16 activation slices [rows, rank_cols[rank]] ->
    // full row-major [rows, sum(rank_cols)] BF16 (used for K-input gather before full-K GEMM).
    Tp3Status allgather_bf16_rows(uint32_t rank, const Tp3CollectiveTag &tag,
                                  const uint16_t *local_rows, uint16_t *full_rows,
                                  std::vector<uint8_t> &scratch,
                                  std::chrono::steady_clock::time_point deadline, std::string &err);

    // Typed lossless AllGather for row-major FP32 output-column slices [rows, rank_cols[rank]] ->
    // full row-major [rows, sum(rank_cols)] FP32. Rejects any non-finite FP32 value fail-closed.
    Tp3Status allgather_fp32_rows(uint32_t rank, const Tp3CollectiveTag &tag,
                                  const float *local_rows, float *full_rows,
                                  std::vector<uint8_t> &scratch,
                                  std::chrono::steady_clock::time_point deadline, std::string &err);
};

// C function-pointer vtable matching kernels/transport/include/halomesh_transport.h
// (`hm_rdma_engine_health` and `hm_rdma_allgather_bytes`). Enables 100% offline CPU protocol
// verification without linking libibverbs or touching any RDMA hardware device.
struct HmRdmaAllGatherOps {
    void *engine = nullptr;
    uint32_t slots = 64u;
    uint64_t max_payload_bytes = 80ULL * 1024ULL * 1024ULL;
    int (*health)(const void *engine) = nullptr;
    int (*allgather_bytes)(void *engine, uint32_t slot, const size_t rank_offsets[kWorldSize],
                           const size_t rank_bytes[kWorldSize], const void *local_src,
                           void *full_dst) = nullptr;
};

// RoCE v2 RDMA transport adapter enforcing disjoint spans, capacity bounds, strict monotonic
// sequence numbers, deadline checks, and fail-closed error propagation (zero TCP fallback).
class RoceTp3Transport final : public Tp3Transport {
public:
    static Tp3Status create(uint32_t local_rank, const HmRdmaAllGatherOps &ops,
                            std::unique_ptr<RoceTp3Transport> &out, std::string &err);

    Tp3TransportKind kind() const override { return Tp3TransportKind::RoceRdma; }
    Tp3Status check_health(uint32_t rank, std::string &err) override;
    Tp3Status allgather_bytes(uint32_t rank, const Tp3CollectiveTag &tag,
                              const size_t rank_offsets[kWorldSize],
                              const size_t rank_bytes[kWorldSize], const void *local_src,
                              void *full_dst, std::chrono::steady_clock::time_point deadline,
                              std::string &err) override;

    uint64_t completed_exchanges() const { return completed_exchanges_; }

private:
    uint32_t local_rank_ = 0;
    HmRdmaAllGatherOps ops_{};
    uint32_t expected_seq_ = 0;
    uint64_t completed_exchanges_ = 0;
};

struct LocalCpuFaultConfig {
    int missing_rank = -1;            // 0..2 simulates absent/dropped rank before compute
    int fault_at_stage = -1;          // 0..47 injects fault_status at that stage
    Tp3Status fault_status = Tp3Status::PeerLost;
    int hang_stage = -1;              // 0..47 simulates hung peer rank to test bounded deadline
    int hang_rank = -1;
    int nonfinite_stage = -1;         // 0..47 injects quiet NaN into FP32 output on rank
    int nonfinite_rank = -1;
};

// Bounded in-process 3-rank deterministic CPU fabric synchronized with BoundedSpinBarrier.
// Used for offline local CPU tests and 3-rank oracle verification; zero RDMA/device access.
class LocalCpuTp3Transport final : public Tp3Transport {
public:
    using FaultConfig = LocalCpuFaultConfig;

    explicit LocalCpuTp3Transport(uint32_t spin_iters = 256u);
    ~LocalCpuTp3Transport() override = default;

    void reset(const FaultConfig &fault = FaultConfig{});
    void cancel();

    Tp3TransportKind kind() const override { return Tp3TransportKind::LocalCpuFabric; }
    Tp3Status check_health(uint32_t rank, std::string &err) override;
    Tp3Status allgather_bytes(uint32_t rank, const Tp3CollectiveTag &tag,
                              const size_t rank_offsets[kWorldSize],
                              const size_t rank_bytes[kWorldSize], const void *local_src,
                              void *full_dst, std::chrono::steady_clock::time_point deadline,
                              std::string &err) override;

    std::vector<Tp3ExchangeRecord> recorded_exchanges() const;
    uint32_t distinct_stage_count() const;

private:
    Tp3Status poison_fabric(Tp3Status st);

    uint32_t spin_iters_ = 256u;
    FaultConfig fault_{};
    pool::BoundedSpinBarrier pre_barrier_;
    pool::BoundedSpinBarrier post_barrier_;
    std::atomic<int> fail_status_{int(Tp3Status::Ok)};

    struct SlotState {
        Tp3CollectiveTag tag;
        size_t rank_offsets[kWorldSize] = {0, 0, 0};
        size_t rank_bytes[kWorldSize] = {0, 0, 0};
        std::vector<uint8_t> data;
        bool valid = false;
    };
    SlotState slots_[kWorldSize];

    mutable std::mutex log_mu_;
    std::vector<Tp3ExchangeRecord> log_;
};

// Diagnostic / negative-control helper ONLY: canonical rank-order FP32 reduction ((p0 + p1) + p2)
// matching kernels/transport/src/reduce3.hpp. NOT valid as a 0-ULP single-node baseline
// substitute under split-K; exposed for oracle counterexample tests.
void reduce3_canonical_fp32_diagnostic(const float *p0, const float *p1, const float *p2,
                                       float *out, size_t n);

} // namespace hm::tp3
