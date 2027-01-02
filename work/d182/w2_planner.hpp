#pragma once
// D182: reusable host planner for 224-group whole-expert routed W2.
// Bridges actual hm_ml5 loader ownership (whole-expert rank-local byte spans)
// to the three Q/e224 kernels without launching anything:
//   Fast8 -> hm_w2_nm_fast8<224> (HMNL v1 record, 24xS grid, 2048B shared)
//   Dense -> hm_w2_dense<224>    (HMNL v1 record, 12xS grid, 4096B shared)
//   D5    -> hm_w2_d5_fast8<224> (D5-MX record,  24xS grid, 2048B shared)
// One whole native expert is one resident slot record; no K-shard, no new
// layout, no arithmetic change, no fallback, no hot record-body scan.
// Host-only C++20; no HIP/device dependency.
#ifndef W2_PLANNER_HPP
#define W2_PLANNER_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "d168_mapper.hpp"
#include "hm_ml5_loader.h"

namespace hm_w2p {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ---- fixed native routed W2 geometry (params: 1536 rows x 7168 cols) -------
inline constexpr u32 kN = 1536u;                 // expert_latent / output rows
inline constexpr u32 kK = 7168u;                 // expert_hidden / K columns
inline constexpr u32 kG = 224u;                  // MXFP4 groups of 32
inline constexpr u32 kRanks = 3u;                // native whole-expert split
inline constexpr u32 kMaxExperts = 512u;         // production n_experts
inline constexpr u32 kMaxSlots = 65535u;         // HIP gridDim.y bound
inline constexpr u32 kThreads = 256u;
inline constexpr u32 kNoId = 0xFFFFFFFFu;

inline constexpr u32 kNativeCols = kK / 2u;      // 3584 weight bytes/row
inline constexpr u32 kNativeWeightBytes = kN * kNativeCols;      // 5,505,024
inline constexpr u32 kNativeScaleBytes = kN * kG;                // 344,064
inline constexpr u32 kNativeBytes = kNativeWeightBytes + kNativeScaleBytes;

inline constexpr u32 kScaleStride = 1536u;       // roundup128(N)
inline constexpr u32 kColStride = 768u;          // roundup128(N/2)
inline constexpr u32 kBlockStride = kScaleStride + 32u * kColStride; // 26,112
inline constexpr u32 kBodyBytes = kG * kBlockStride;             // 5,849,088
inline constexpr u32 kHmnlHeaderBytes = 128u;
inline constexpr u32 kHmnlRecBytes = kHmnlHeaderBytes + kBodyBytes; // 5,849,216

inline constexpr u32 kD5TileRows = 64u;
inline constexpr u32 kD5BlockBytes = 1088u;      // 64 scales + 32*32 nibbles
inline constexpr u32 kD5PackScratchBytes = kD5BlockBytes + kD5TileRows * 16u; // 2112
inline constexpr u32 kD5RecBytes =
    ((kN * kG * 17u + 127u) / 128u) * 128u;      // 5,849,088

inline constexpr u32 kFastGridX = (kN + 63u) / 64u;   // 24
inline constexpr u32 kDenseGridX = (kN + 127u) / 128u; // 12
inline constexpr u32 kFastSharedBytes = 2048u;
inline constexpr u32 kDenseSharedBytes = 4096u;
inline constexpr u32 kD5SharedBytes = 2048u;

static_assert(kNativeBytes == 5849088u, "native expert bytes");
static_assert(kHmnlRecBytes == 5849216u, "HMNL record bytes");
static_assert(kD5RecBytes == 5849088u, "D5 record bytes");
static_assert((kHmnlRecBytes % 128u) == 0u && (kD5RecBytes % 128u) == 0u,
              "record strides must preserve 128B alignment");

enum class Layout : u8 { Hmnl = 0u, D5 = 1u };
enum class Kernel : u8 { Fast8 = 0u, Dense = 1u, D5 = 2u };

constexpr u64 record_bytes(Layout l) noexcept {
    return l == Layout::Hmnl ? u64(kHmnlRecBytes) : u64(kD5RecBytes);
}

struct KernelInfo {
    Kernel kernel;
    Layout layout;
    u32 grid_x;
    u32 block_x;
    u32 shared_bytes;
    bool uses_masks;
    bool uses_threshold;
};

constexpr KernelInfo kernel_info(Kernel k) noexcept {
    if (k == Kernel::Fast8)
        return {Kernel::Fast8, Layout::Hmnl, kFastGridX, kThreads, kFastSharedBytes, true, false};
    if (k == Kernel::Dense)
        return {Kernel::Dense, Layout::Hmnl, kDenseGridX, kThreads, kDenseSharedBytes, false, false};
    return {Kernel::D5, Layout::D5, kFastGridX, kThreads, kD5SharedBytes, true, true};
}

// Exact cost model exposed for Coordinator E (bytes, no timing claim).
struct CostModel {
    u64 record_bytes;               // per slot record stride
    u64 native_bytes;               // 5,849,088 per expert payload
    u64 staging_bytes;              // native staging copy per planner
    u64 pack_scratch_bytes;         // D168 mapper scratch / D5 block+group scratch
    u64 map_tmp_bytes;              // HMNL temp record for pinned D168 vector API
    u64 peak_pack_extra_bytes;      // staging + scratch + map_tmp (beyond arena)
    u64 hot_header_bytes_per_slot;  // 128 for HMNL; 0 for D5
    u64 hot_asc_bytes_per_slot;     // 4*G = 896

    constexpr u64 arena_bytes(u32 slots) const noexcept {
        return u64(slots) * record_bytes;
    }
    constexpr u64 peak_total_bytes(u32 slots) const noexcept {
        return arena_bytes(slots) + peak_pack_extra_bytes;
    }
    constexpr u64 hot_bytes(u32 slots) const noexcept {
        return u64(slots) * (hot_header_bytes_per_slot + hot_asc_bytes_per_slot);
    }
};

constexpr CostModel cost_model(Layout l) noexcept {
    if (l == Layout::Hmnl)
        return CostModel{kHmnlRecBytes, kNativeBytes, kNativeBytes, kBlockStride,
                         kHmnlRecBytes,
                         u64(kNativeBytes) + kBlockStride + kHmnlRecBytes,
                         kHmnlHeaderBytes, u64(kG) * 4u};
    return CostModel{kD5RecBytes, kNativeBytes, kNativeBytes, kD5PackScratchBytes, 0u,
                     u64(kNativeBytes) + kD5PackScratchBytes, 0u, u64(kG) * 4u};
}

enum class Code : u8 {
    Ok = 0,
    Geometry,      // fixed dims, slot counts, grid/buffers/alignment/overlap
    Ownership,     // loader owner/binding/span contract or expert not owned
    StaleSpan,     // loader spans/ranks changed after bind
    CorruptHeader, // HMNL header/CRC/FNV/tamper mismatch
    Scale,         // weight scale 255 / invalid activation scale / scale tag
    Activity,      // kernel activity tag (bit 2)
    Result,        // kernel result tag (bit 8)
    Kernel,        // combined/unknown kernel error bits (see kernel_err)
    Launch,        // stream/launch error at completion
    Slot,          // bad slot index or slot state (busy/in-use/not ready)
    Epoch,         // stale/unknown dispatch epoch
    Cancelled,     // cancelled completion; y not ready
    Recovery,      // recover precondition failed (in-flight or dirty slots)
    State,         // planner not open/bound/faulted/status-not-clear/fetch fail
};

const char *code_name(Code c) noexcept;

struct Status {
    Code code = Code::Ok;
    u32 detail = 0;     // code-specific: slot, (slot<<8)|why, (g<<16)|row, ...
    u32 kernel_err = 0; // err_flag word observed at completion
    constexpr bool ok() const noexcept { return code == Code::Ok; }
};

struct Outcome {
    Status status{};
    u32 epoch = 0;
    bool y_ready = false;
};

struct LayerKey {
    u32 layer = kNoId; // loader Binding::layer (0xFFFFFFFF for MTP layer)
    u32 group = kNoId; // loader Binding::group (execution group)
};

struct Config {
    u32 rank = 0;        // 0..2
    u32 capacity = 0;    // resident slots, 1..65535
    Layout layout = Layout::Hmnl;
    u8 *arena = nullptr; // caller-owned, 128B aligned, capacity*record_bytes
    u64 arena_bytes = 0;
};

struct Batch {
    u32 slots = 0;              // S: contiguous resident slots 0..S-1
    const u32 *masks = nullptr; // S*G (Fast8/D5; ignored/null for Dense)
    const float *act = nullptr; // S*G*32
    const float *asc = nullptr; // S*G
    float *y = nullptr;         // S*N
    u32 *err = nullptr;         // 4B err_flag, must be zero before begin
    u32 dense_threshold = 0;    // D5 only: 1..33; required 0 otherwise
};

struct Dim3 {
    u32 x = 1, y = 1, z = 1;
};

struct Launch {
    Kernel kernel = Kernel::Fast8;
    Layout layout = Layout::Hmnl;
    Dim3 grid;
    Dim3 block;
    u32 shared_bytes = 0;
    u32 N = kN, G = kG, K_live = kK;
    u32 dense_threshold = 0; // D5 only, else 0
    bool has_masks = true;
    const u8 *lay = nullptr;
    const u32 *masks = nullptr;
    const float *act = nullptr;
    const float *asc = nullptr;
    float *y = nullptr;
    u32 *err = nullptr;
    u32 batch_slots = 0;
    u32 epoch = 0;
};

inline void secure_zero(void *p, std::size_t n) noexcept {
    volatile u8 *v = static_cast<volatile u8 *>(p);
    for (std::size_t i = 0; i < n; ++i) v[i] = 0;
}

inline const char *code_name(Code c) noexcept {
    switch (c) {
    case Code::Ok: return "ok";
    case Code::Geometry: return "geometry";
    case Code::Ownership: return "ownership";
    case Code::StaleSpan: return "stale_span";
    case Code::CorruptHeader: return "corrupt_header";
    case Code::Scale: return "scale";
    case Code::Activity: return "activity";
    case Code::Result: return "result";
    case Code::Kernel: return "kernel";
    case Code::Launch: return "launch";
    case Code::Slot: return "slot";
    case Code::Epoch: return "epoch";
    case Code::Cancelled: return "cancelled";
    case Code::Recovery: return "recovery";
    case Code::State: return "state";
    }
    return "unknown";
}

// ---- internal helpers ------------------------------------------------------

inline bool span_equal(const hml5::Span &a, const hml5::Span &b) noexcept {
    if (a.tensor != b.tensor || a.rank != b.rank || a.shard != b.shard ||
        a.file_off != b.file_off || a.run_bytes != b.run_bytes ||
        a.run_count != b.run_count || a.run_stride != b.run_stride ||
        a.total_bytes != b.total_bytes || a.dtype != b.dtype || a.ndim != b.ndim ||
        a.split_axis != b.split_axis || a.n_heads != b.n_heads ||
        a.head_dim != b.head_dim || a.head_first != b.head_first ||
        a.head_count != b.head_count || a.expert != b.expert ||
        a.layer != b.layer || a.group != b.group || a.op != b.op ||
        a.align != b.align || a.flags != b.flags)
        return false;
    for (int i = 0; i < 4; ++i)
        if (a.shape[i] != b.shape[i] || a.lshape[i] != b.lshape[i] ||
            a.start[i] != b.start[i] || a.stride[i] != b.stride[i])
            return false;
    return true;
}

inline u32 owner_of(u32 expert, u32 n_experts) noexcept {
    const u32 base = n_experts / kRanks, rem = n_experts % kRanks;
    const u32 split = rem * (base + 1u);
    if (expert < split) return expert / (base + 1u);
    return rem + (expert - split) / base;
}

inline void owned_range(u32 n_experts, u32 rank, u32 &first, u32 &count) noexcept {
    const u32 base = n_experts / kRanks, rem = n_experts % kRanks;
    count = base + (rank < rem ? 1u : 0u);
    first = rank * base + (rank < rem ? rank : rem);
}

inline bool hmnl_header_ok(const u8 *h, u32 rank, u32 *why = nullptr) noexcept {
    auto bad = [&](u32 d) noexcept {
        if (why) *why = d;
        return false;
    };
    if (hm_d168::get32(h) != hm_d168::kMagic) return bad(1u);
    if (hm_d168::get16(h + 4) != hm_d168::kVersion ||
        hm_d168::get16(h + 6) != hm_d168::kHdrBytes ||
        hm_d168::get16(h + 8) != hm_d168::kAlignBytes ||
        hm_d168::get16(h + 10) != 0u)
        return bad(2u);
    if (hm_d168::get16(h + 12) != u16(rank) || hm_d168::get16(h + 14) != 0u)
        return bad(3u);
    if (hm_d168::get32(h + 16) != kN || hm_d168::get32(h + 20) != kG ||
        hm_d168::get32(h + 24) != kK || hm_d168::get32(h + 28) != 0u)
        return bad(4u);
    if (hm_d168::get64(h + 32) != u64(kBodyBytes) ||
        hm_d168::get64(h + 40) != u64(kScaleStride) ||
        hm_d168::get64(h + 48) != u64(kColStride) ||
        hm_d168::get64(h + 56) != u64(kBlockStride))
        return bad(5u);
    for (std::size_t i = 72; i < 120; ++i)
        if (h[i] != 0u) return bad(6u);
    if (hm_d168::get32(h + 124) != 0u) return bad(7u);
    if (hm_d168::crc32_hdr(h, 120) != hm_d168::get32(h + 120)) return bad(8u);
    return true;
}

inline bool find_scale255_hmnl(const u8 *rec, u32 *detail = nullptr) noexcept {
    const u8 *body = rec + kHmnlHeaderBytes;
    for (u32 g = 0; g < kG; ++g) {
        const u8 *blk = body + std::size_t(g) * kBlockStride;
        for (u32 r = 0; r < kN; ++r)
            if (blk[r] == 255u) {
                if (detail) *detail = (g << 16) | r;
                return true;
            }
    }
    return false;
}

// D5-MX 1088B-tile record from the published linear native view (N=1536, G=224,
// no tail rows). Arithmetic/layout is exactly d5.hip's consumer layout.
inline Status pack_d5(const u8 *native, u8 *rec, u64 *digest_out) noexcept {
    const u8 *weight = native;
    const u8 *scales = native + kNativeWeightBytes;
    const std::size_t wrow = std::size_t(kNativeCols);
    u64 h = 1469598103934665603ull;
    std::size_t outpos = 0;
    u8 grp[kD5TileRows * 16u];
    u8 blk[kD5BlockBytes];
    const u32 full_tiles = kN / kD5TileRows; // 24
    for (u32 tile = 0; tile < full_tiles; ++tile) {
        const u32 row0 = tile * kD5TileRows;
        for (u32 g = 0; g < kG; ++g) {
            for (u32 r = 0; r < kD5TileRows; ++r) {
                const u32 row = row0 + r;
                const u8 s = scales[std::size_t(row) * kG + g];
                if (s == 255u)
                    return Status{Code::Scale, (g << 16) | row, 0u};
                blk[r] = s;
            }
            for (u32 r = 0; r < kD5TileRows; ++r) {
                const u32 row = row0 + r;
                std::memcpy(&grp[r * 16u],
                            weight + std::size_t(row) * wrow + std::size_t(g) * 16u, 16u);
            }
            for (u32 j = 0; j < 32u; ++j) {
                const u32 byte_i = j >> 1u;
                const u32 sh = (j & 1u) * 4u;
                u8 *dst = blk + 64u + std::size_t(j) * 32u;
                for (u32 lane = 0; lane < 32u; ++lane) {
                    const u32 r0 = 2u * lane, r1 = r0 + 1u;
                    const u8 a = u8((grp[r0 * 16u + byte_i] >> sh) & 0xFu);
                    const u8 b = u8((grp[r1 * 16u + byte_i] >> sh) & 0xFu);
                    dst[lane] = u8(a | (b << 4u));
                }
            }
            hm_d168::fnv64_update(h, blk, sizeof blk);
            std::memcpy(rec + outpos, blk, sizeof blk);
            outpos += sizeof blk;
        }
    }
    if (outpos != kD5RecBytes) return Status{Code::Geometry, 30u, 0u};
    *digest_out = h;
    return Status{};
}

// ---- planner ---------------------------------------------------------------

enum class SlotState : u8 { Empty = 0, Ready = 1, InFlight = 2, Dirty = 3 };

class Planner {
public:
    Planner() = default;
    ~Planner() { close(); }
    Planner(const Planner &) = delete;
    Planner &operator=(const Planner &) = delete;

    Status open(const Config &cfg) {
        if (open_) return Status{Code::State, 0u, 0u};
        if (static_cast<u8>(cfg.layout) > 1u) return Status{Code::Geometry, 1u, 0u};
        if (cfg.rank >= kRanks) return Status{Code::Geometry, 2u, 0u};
        if (cfg.capacity == 0u || cfg.capacity > kMaxSlots)
            return Status{Code::Geometry, 3u, 0u};
        if (cfg.arena == nullptr) return Status{Code::Geometry, 4u, 0u};
        if ((reinterpret_cast<uintptr_t>(cfg.arena) & 127u) != 0u)
            return Status{Code::Geometry, 5u, 0u};
        const u64 rb = record_bytes(cfg.layout);
        if (u64(cfg.capacity) > std::numeric_limits<u64>::max() / rb)
            return Status{Code::Geometry, 6u, 0u};
        const u64 total = u64(cfg.capacity) * rb;
        if (cfg.arena_bytes < total) return Status{Code::Geometry, 7u, 0u};
        cfg_ = cfg;
        rec_stride_ = rb;
        arena_total_ = total;
        slots_.assign(cfg.capacity, SlotMeta{});
        staging_.assign(std::size_t(kNativeBytes), 0u);
        map_tmp_.clear();
        owned_.clear();
        bound_ = false;
        first_expert_ = owned_count_ = 0u;
        bound_ranks_ = 0u;
        bound_span_count_ = 0u;
        in_flight_ = cancelled_ = false;
        epoch_counter_ = flight_epoch_ = flight_slots_ = 0u;
        flight_err_ = nullptr;
        faulted_ = false;
        fault_ = Status{};
        secure_zero(cfg_.arena, std::size_t(arena_total_));
        open_ = true;
        return Status{};
    }

    void close() {
        if (!open_) return;
        secure_zero(cfg_.arena, std::size_t(arena_total_));
        secure_zero(staging_.data(), staging_.size());
        if (!map_tmp_.empty()) secure_zero(map_tmp_.data(), map_tmp_.size());
        clear_mapper_scratch();
        map_tmp_.clear();
        staging_.clear();
        slots_.clear();
        owned_.clear();
        open_ = false;
        bound_ = false;
        in_flight_ = false;
        cancelled_ = false;
        faulted_ = false;
        fault_ = Status{};
        flight_err_ = nullptr;
        flight_slots_ = 0u;
        flight_epoch_ = 0u;
    }

    bool is_open() const noexcept { return open_; }
    bool is_bound() const noexcept { return bound_; }
    bool faulted() const noexcept { return faulted_; }
    Status fault() const noexcept { return fault_; }
    Layout layout() const noexcept { return cfg_.layout; }
    u32 capacity() const noexcept { return open_ ? cfg_.capacity : 0u; }
    u32 owned_count() const noexcept { return bound_ ? owned_count_ : 0u; }
    u32 first_owned() const noexcept { return first_expert_; }
    bool owns(u32 expert) const noexcept {
        return bound_ && expert >= first_expert_ && (expert - first_expert_) < owned_count_;
    }
    u32 resident_count() const noexcept {
        u32 n = 0;
        for (const SlotMeta &m : slots_) if (m.state != SlotState::Empty) ++n;
        return n;
    }
    SlotState slot_state(u32 slot) const noexcept {
        return (open_ && slot < cfg_.capacity) ? slots_[slot].state : SlotState::Empty;
    }
    u32 slot_expert(u32 slot) const noexcept {
        return (open_ && slot < cfg_.capacity) ? slots_[slot].expert : kNoId;
    }
    bool in_flight() const noexcept { return in_flight_; }
    u32 in_flight_epoch() const noexcept { return in_flight_ ? flight_epoch_ : 0u; }
    // Host/staging access to a slot record. A sealed record is immutable until
    // zeroized/reloaded; callers must not mutate it (HMNL header CRC is checked
    // on the hot path, record bodies are checked only at seal/verify_slot).
    const u8 *record(u32 slot) const noexcept {
        return (open_ && slot < cfg_.capacity)
                   ? cfg_.arena + std::size_t(slot) * std::size_t(rec_stride_)
                   : nullptr;
    }
    u8 *record(u32 slot) noexcept {
        return (open_ && slot < cfg_.capacity)
                   ? cfg_.arena + std::size_t(slot) * std::size_t(rec_stride_)
                   : nullptr;
    }
    const u8 *arena() const noexcept { return open_ ? cfg_.arena : nullptr; }
    u8 *arena() noexcept { return open_ ? cfg_.arena : nullptr; }

    Status bind(const hml5::Loader &loader, LayerKey key) {
        if (!open_) return Status{Code::State, 0u, 0u};
        if (in_flight_) return Status{Code::State, 1u, 0u};
        for (const SlotMeta &m : slots_)
            if (m.state != SlotState::Empty) return Status{Code::State, 2u, 0u};
        bound_ = false;
        owned_.clear();
        first_expert_ = owned_count_ = 0u;
        bound_ranks_ = 0u;
        bound_span_count_ = 0u;
        if (loader.spec.expert_latent != kN || loader.spec.expert_hidden != kK)
            return Status{Code::Geometry, 10u, 0u};
        if (loader.spec.n_experts == 0u || loader.spec.n_experts > kMaxExperts)
            return Status{Code::Geometry, 11u, 0u};
        if (loader.census.ranks != kRanks) return Status{Code::Ownership, 1u, 0u};
        if (loader.spans.empty()) return Status{Code::Ownership, 2u, 0u};
        if (loader.bindings.size() != loader.tensors.size())
            return Status{Code::Ownership, 3u, 0u};
        const u32 ne = loader.spec.n_experts;
        struct ScanPair {
            bool have_w = false, have_s = false;
            hml5::Span w{}, s{};
            u32 wi = 0u, si = 0u;
        };
        std::vector<ScanPair> scan;
        scan.resize(std::size_t(ne));
        for (u32 si = 0; si < loader.spans.size(); ++si) {
            const hml5::Span &sp = loader.spans[si];
            if (sp.op != hml5::OP_EXPERT_W2 && sp.op != hml5::OP_EXPERT_W2_SCALE)
                continue;
            if (sp.tensor >= loader.bindings.size() || sp.tensor >= loader.tensors.size())
                return Status{Code::Ownership, 4u, 0u};
            const hml5::Binding &b = loader.bindings[sp.tensor];
            if (b.op != sp.op) return Status{Code::Ownership, 5u, 0u};
            if (b.layer != key.layer || b.group != key.group) continue;
            const bool weight = sp.op == hml5::OP_EXPERT_W2;
            if (b.own != hml5::OWN_EXPERT_SPLIT || b.state != hml5::BS_BOUND ||
                b.split_axis != 0u || b.unit_kind != 3u || b.unit_count != ne ||
                b.expert >= ne)
                return Status{Code::Ownership, 6u, 0u};
            const u32 e = b.expert;
            if (sp.expert != e) return Status{Code::Ownership, 7u, 0u};
            if (sp.rank != owner_of(e, ne)) return Status{Code::Ownership, 8u, 0u};
            const hml5::PubTensor &t = loader.tensors[sp.tensor];
            const u32 want_cols = weight ? kNativeCols : kG;
            const u64 want_bytes = weight ? kNativeWeightBytes : kNativeScaleBytes;
            if (!t.seen || t.dtype != hml5::DT_U8 || t.rank != 2u ||
                t.shape[0] != kN || t.shape[1] != want_cols || t.shape[2] != 0u ||
                t.shape[3] != 0u || t.alias_of != kNoId || t.shard != sp.shard)
                return Status{Code::Ownership, 9u, 0u};
            if (t.off_hi < t.off_lo || t.off_hi - t.off_lo != want_bytes ||
                t.abs_hi < t.abs_lo || t.abs_hi - t.abs_lo != want_bytes)
                return Status{Code::Ownership, 10u, 0u};
            if (sp.total_bytes != want_bytes || sp.run_bytes != want_bytes ||
                sp.run_count != 1u || sp.run_stride != 0u || sp.file_off != t.abs_lo ||
                sp.dtype != hml5::DT_U8 || sp.ndim != 2u ||
                sp.shape[0] != kN || sp.shape[1] != want_cols ||
                sp.shape[2] != 0u || sp.shape[3] != 0u ||
                sp.lshape[0] != kN || sp.lshape[1] != want_cols ||
                sp.lshape[2] != 0u || sp.lshape[3] != 0u ||
                sp.start[0] != 0u || sp.start[1] != 0u || sp.start[2] != 0u ||
                sp.start[3] != 0u || sp.stride[0] != want_cols || sp.stride[1] != 1u ||
                sp.stride[2] != 0u || sp.stride[3] != 0u || sp.split_axis != 0u ||
                sp.n_heads != 0u || sp.head_dim != 0u || sp.head_first != 0u ||
                sp.head_count != 0u || sp.layer != key.layer || sp.group != key.group ||
                sp.align != 1u)
                return Status{Code::Ownership, 11u, 0u};
            const u16 want_flags = u16(weight ? hml5::SP_NONE : hml5::SP_SCALE);
            if (sp.flags != want_flags) return Status{Code::Ownership, 12u, 0u};
            if (sp.shard >= loader.shards.size()) return Status{Code::Ownership, 13u, 0u};
            const hml5::Shard &sh = loader.shards[sp.shard];
            if (sp.file_off < sh.data_base) return Status{Code::Ownership, 14u, 0u};
            const u64 rel = sp.file_off - sh.data_base;
            if (rel > sh.data_len || sp.total_bytes > sh.data_len - rel)
                return Status{Code::Ownership, 15u, 0u};
            if (b.pair >= loader.bindings.size() || b.pair >= loader.tensors.size() ||
                b.pair == sp.tensor)
                return Status{Code::Ownership, 16u, 0u};
            const hml5::Binding &bp = loader.bindings[b.pair];
            if (bp.op != (weight ? hml5::OP_EXPERT_W2_SCALE : hml5::OP_EXPERT_W2) ||
                bp.pair != sp.tensor || bp.expert != e || bp.layer != key.layer ||
                bp.group != key.group || bp.own != hml5::OWN_EXPERT_SPLIT)
                return Status{Code::Ownership, 17u, 0u};
            ScanPair &sl = scan[std::size_t(e)];
            if (weight) {
                if (sl.have_w) return Status{Code::Ownership, 18u, 0u};
                sl.have_w = true;
                sl.w = sp;
                sl.wi = si;
            } else {
                if (sl.have_s) return Status{Code::Ownership, 18u, 0u};
                sl.have_s = true;
                sl.s = sp;
                sl.si = si;
            }
        }
        for (u32 e = 0; e < ne; ++e) {
            const ScanPair &sl = scan[std::size_t(e)];
            if (!sl.have_w || !sl.have_s) return Status{Code::Ownership, 19u, 0u};
            if (loader.bindings[sl.w.tensor].pair != sl.s.tensor ||
                loader.bindings[sl.s.tensor].pair != sl.w.tensor ||
                sl.w.rank != sl.s.rank)
                return Status{Code::Ownership, 20u, 0u};
        }
        u32 first = 0u, count = 0u;
        owned_range(ne, cfg_.rank, first, count);
        owned_.reserve(count);
        for (u32 e = first; e < first + count; ++e) {
            const ScanPair &sl = scan[std::size_t(e)];
            OwnedPair op;
            op.w = sl.w;
            op.s = sl.s;
            op.w_idx = sl.wi;
            op.s_idx = sl.si;
            owned_.push_back(op);
        }
        first_expert_ = first;
        owned_count_ = count;
        bound_ranks_ = loader.census.ranks;
        bound_span_count_ = loader.spans.size();
        bound_ = true;
        return Status{};
    }

    Status load(u32 slot, u32 expert, const hml5::Loader &loader) {
        if (!open_) return Status{Code::State, 0u, 0u};
        if (faulted_) return Status{Code::State, 1u, 0u};
        if (!bound_) return Status{Code::State, 2u, 0u};
        if (slot >= cfg_.capacity) return Status{Code::Slot, 0u, 0u};
        if (slots_[slot].state != SlotState::Empty) return Status{Code::Slot, 1u, 0u};
        if (!owns(expert)) return Status{Code::Ownership, 30u, 0u};
        if (loader.census.ranks != bound_ranks_ ||
            loader.spans.size() != bound_span_count_)
            return Status{Code::StaleSpan, 0u, 0u};
        const OwnedPair &op = owned_[std::size_t(expert - first_expert_)];
        if (op.w_idx >= loader.spans.size() || op.s_idx >= loader.spans.size())
            return Status{Code::StaleSpan, 1u, 0u};
        if (!span_equal(loader.spans[op.w_idx], op.w) ||
            !span_equal(loader.spans[op.s_idx], op.s))
            return Status{Code::StaleSpan, 2u, 0u};

        u8 *dst = record(slot);
        auto fail = [&](Status s) -> Status {
            secure_zero(staging_.data(), staging_.size());
            if (!map_tmp_.empty()) {
                secure_zero(map_tmp_.data(), map_tmp_.size());
                map_tmp_.clear();
            }
            if (dst) secure_zero(dst, std::size_t(rec_stride_));
            return s;
        };
        secure_zero(staging_.data(), staging_.size());
        u64 got_w = 0, got_s = 0;
        const hml5::Status sw = loader.fetch(
            op.w_idx, staging_.data(), u64(kNativeWeightBytes), &got_w);
        const hml5::Status ss = loader.fetch(
            op.s_idx, staging_.data() + kNativeWeightBytes, u64(kNativeScaleBytes), &got_s);
        if (sw != hml5::ST_OK || ss != hml5::ST_OK || got_w != kNativeWeightBytes ||
            got_s != kNativeScaleBytes)
            return fail(Status{Code::State,
                               10u + u32(sw != hml5::ST_OK ? sw : ss), 0u});
        u64 digest = 0;
        if (cfg_.layout == Layout::Hmnl) {
            hm_d168::NativeView view{staging_.data(),
                                     staging_.data() + kNativeWeightBytes,
                                     kNativeWeightBytes, kNativeScaleBytes, kN, kG};
            hm_d168::ShardSpec spec{cfg_.rank, 0u, kG, kK};
            std::string err;
            const bool ok = mapper_.map_shard(view, spec, kG, map_tmp_, err);
            clear_mapper_scratch();
            if (!ok || map_tmp_.size() != std::size_t(kHmnlRecBytes))
                return fail(Status{Code::State, 20u, 0u});
            std::string verr;
            if (!hm_d168::validate_panel(map_tmp_, int(cfg_.rank), int(kN), int(kG),
                                         int(kK), int(kG), true, verr))
                return fail(Status{Code::CorruptHeader, 20u, 0u});
            u32 sd = 0u;
            if (find_scale255_hmnl(map_tmp_.data(), &sd))
                return fail(Status{Code::Scale, sd, 0u});
            digest = hm_d168::get64(map_tmp_.data() + 64);
            std::memcpy(dst, map_tmp_.data(), std::size_t(kHmnlRecBytes));
            secure_zero(map_tmp_.data(), map_tmp_.size());
            map_tmp_.clear();
        } else {
            const Status ps = pack_d5(staging_.data(), dst, &digest);
            if (!ps.ok()) return fail(ps);
        }
        secure_zero(staging_.data(), staging_.size());
        slots_[slot].state = SlotState::Ready;
        slots_[slot].expert = expert;
        slots_[slot].digest = digest;
        return Status{};
    }

    Status zeroize(u32 slot) {
        if (!open_) return Status{Code::State, 0u, 0u};
        if (slot >= cfg_.capacity) return Status{Code::Slot, 0u, 0u};
        if (slots_[slot].state == SlotState::InFlight)
            return Status{Code::Slot, 1u, 0u};
        secure_zero(record(slot), std::size_t(rec_stride_));
        slots_[slot] = SlotMeta{};
        return Status{};
    }

    Status begin(Kernel kernel, const Batch &batch, Launch &out) {
        out = Launch{};
        if (!open_) return Status{Code::State, 0u, 0u};
        if (faulted_) return Status{Code::State, 1u, 0u};
        if (in_flight_) return Status{Code::State, 2u, 0u};
        if (!bound_) return Status{Code::State, 3u, 0u};
        if (static_cast<u8>(kernel) > 2u) return Status{Code::Geometry, 10u, 0u};
        const KernelInfo ki = kernel_info(kernel);
        if (ki.layout != cfg_.layout) return Status{Code::Geometry, 11u, 0u};
        const u32 S = batch.slots;
        if (S == 0u || S > cfg_.capacity) return Status{Code::Geometry, 12u, 0u};
        if (ki.uses_threshold) {
            if (batch.dense_threshold < 1u || batch.dense_threshold > 33u)
                return Status{Code::Geometry, 13u, 0u};
        } else if (batch.dense_threshold != 0u) {
            return Status{Code::Geometry, 14u, 0u};
        }
        if (ki.uses_masks && batch.masks == nullptr)
            return Status{Code::Geometry, 15u, 0u};
        if (batch.act == nullptr || batch.asc == nullptr || batch.y == nullptr ||
            batch.err == nullptr)
            return Status{Code::Geometry, 16u, 0u};
        auto aligned = [](const void *p, uintptr_t a) noexcept {
            return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
        };
        if (!aligned(batch.act, 4u) || !aligned(batch.asc, 4u) || !aligned(batch.y, 4u) ||
            !aligned(batch.err, 4u) || (ki.uses_masks && !aligned(batch.masks, 4u)))
            return Status{Code::Geometry, 17u, 0u};

        struct Range {
            uintptr_t a;
            u64 n;
        };
        Range rg[6];
        std::size_t nr = 0;
        auto add_range = [&](const void *p, u64 n) noexcept {
            const u64 a = u64(reinterpret_cast<uintptr_t>(p));
            if (n == 0u || a > u64(std::numeric_limits<uintptr_t>::max()) - n)
                return false;
            rg[nr++] = Range{uintptr_t(a), n};
            return true;
        };
        if (!add_range(cfg_.arena, arena_total_) ||
            (ki.uses_masks && !add_range(batch.masks, u64(S) * kG * 4u)) ||
            !add_range(batch.act, u64(S) * kK * 4u) ||
            !add_range(batch.asc, u64(S) * kG * 4u) ||
            !add_range(batch.y, u64(S) * kN * 4u) || !add_range(batch.err, 4u))
            return Status{Code::Geometry, 18u, 0u};
        for (std::size_t i = 0; i < nr; ++i)
            for (std::size_t j = i + 1; j < nr; ++j) {
                const u64 ai = u64(rg[i].a), aj = u64(rg[j].a);
                if (ai < aj + rg[j].n && aj < ai + rg[i].n)
                    return Status{Code::Geometry, 19u, 0u};
            }
        if (*batch.err != 0u) return Status{Code::State, 4u, 0u};

        for (u32 s = 0; s < S; ++s) {
            if (slots_[s].state != SlotState::Ready) return Status{Code::Slot, s, 0u};
            if (!owns(slots_[s].expert)) return Status{Code::Ownership, s, 0u};
            if (cfg_.layout == Layout::Hmnl) {
                u32 why = 0u;
                if (!hmnl_header_ok(record(s), cfg_.rank, &why)) {
                    Status f{Code::CorruptHeader, (s << 8) | why, 0u};
                    slots_[s].state = SlotState::Dirty;
                    faulted_ = true;
                    fault_ = f;
                    return f;
                }
            }
            const float *arow = batch.asc + std::size_t(s) * kG;
            for (u32 g = 0; g < kG; ++g) {
                u32 ab = 0u;
                std::memcpy(&ab, arow + g, 4u);
                if (ab == 0u || ab >= 0x7f800000u ||
                    ((ab & 0x7fffffu) != 0u && (ab & (ab - 1u)) != 0u))
                    return Status{Code::Scale, (s << 8) | g, 0u};
            }
        }
        if (epoch_counter_ == 0xFFFFFFFFu) return Status{Code::State, 20u, 0u};

        out.kernel = kernel;
        out.layout = cfg_.layout;
        out.grid = Dim3{ki.grid_x, S, 1u};
        out.block = Dim3{ki.block_x, 1u, 1u};
        out.shared_bytes = ki.shared_bytes;
        out.N = kN;
        out.G = kG;
        out.K_live = kK;
        out.dense_threshold = ki.uses_threshold ? batch.dense_threshold : 0u;
        out.has_masks = ki.uses_masks;
        out.lay = cfg_.arena;
        out.masks = ki.uses_masks ? batch.masks : nullptr;
        out.act = batch.act;
        out.asc = batch.asc;
        out.y = batch.y;
        out.err = batch.err;
        out.batch_slots = S;
        const u32 ep = ++epoch_counter_;
        out.epoch = ep;
        for (u32 s = 0; s < S; ++s) slots_[s].state = SlotState::InFlight;
        in_flight_ = true;
        cancelled_ = false;
        flight_epoch_ = ep;
        flight_slots_ = S;
        flight_err_ = batch.err;
        return Status{};
    }

    Status cancel(u32 epoch) {
        if (!open_) return Status{Code::State, 0u, 0u};
        if (!in_flight_) return Status{Code::State, 5u, 0u};
        if (epoch != flight_epoch_) return Status{Code::Epoch, 0u, 0u};
        cancelled_ = true;
        return Status{};
    }

    Outcome complete(u32 epoch, u32 stream_err) {
        Outcome out{};
        out.epoch = epoch;
        if (!open_) {
            out.status = Status{Code::State, 0u, 0u};
            return out;
        }
        if (!in_flight_) {
            out.status = Status{Code::State, 6u, 0u};
            return out;
        }
        if (epoch != flight_epoch_) {
            out.status = Status{Code::Epoch, 0u, 0u};
            out.epoch = flight_epoch_;
            return out;
        }
        const u32 err_word = flight_err_ ? *flight_err_ : 0u;
        const u32 S = flight_slots_;
        const u32 ep = flight_epoch_;
        out.epoch = ep;
        in_flight_ = false;
        bool failed = false;
        Status st{};
        if (stream_err != 0u) {
            st = Status{Code::Launch, stream_err, err_word};
            failed = true;
        } else if (err_word != 0u) {
            Code c = Code::Kernel;
            if (err_word == 1u) c = Code::Geometry;
            else if (err_word == 2u) c = Code::Activity;
            else if (err_word == 4u) c = Code::Scale;
            else if (err_word == 8u) c = Code::Result;
            st = Status{c, 0u, err_word};
            failed = true;
        }
        if (failed) {
            for (u32 s = 0; s < S; ++s) slots_[s].state = SlotState::Dirty;
            faulted_ = true;
            fault_ = st;
            out.status = st;
            out.y_ready = false;
        } else if (cancelled_) {
            for (u32 s = 0; s < S; ++s) slots_[s].state = SlotState::Ready;
            out.status = Status{Code::Cancelled, 0u, 0u};
            out.y_ready = false;
        } else {
            for (u32 s = 0; s < S; ++s) slots_[s].state = SlotState::Ready;
            out.status = Status{};
            out.y_ready = true;
        }
        cancelled_ = false;
        flight_slots_ = 0u;
        flight_err_ = nullptr;
        flight_epoch_ = 0u;
        return out;
    }

    Status recover() {
        if (!open_) return Status{Code::State, 0u, 0u};
        if (in_flight_) return Status{Code::Recovery, 1u, 0u};
        for (u32 s = 0; s < cfg_.capacity; ++s)
            if (slots_[s].state == SlotState::Dirty ||
                slots_[s].state == SlotState::InFlight)
                return Status{Code::Recovery, 2u | (s << 8), 0u};
        if (!faulted_) return Status{};
        faulted_ = false;
        fault_ = Status{};
        return Status{};
    }

    // Deep diagnostic validation only; never on the hot dispatch path.
    Status verify_slot(u32 slot) const {
        if (!open_) return Status{Code::State, 0u, 0u};
        if (slot >= cfg_.capacity) return Status{Code::Slot, 0u, 0u};
        if (slots_[slot].state != SlotState::Ready &&
            slots_[slot].state != SlotState::Dirty)
            return Status{Code::Slot, 1u, 0u};
        const u8 *rec = record(slot);
        if (cfg_.layout == Layout::Hmnl) {
            u32 why = 0u;
            if (!hmnl_header_ok(rec, cfg_.rank, &why))
                return Status{Code::CorruptHeader, why, 0u};
            if (hm_d168::get64(rec + 64) != slots_[slot].digest)
                return Status{Code::CorruptHeader, 42u, 0u};
            if (hm_d168::fnv64(rec + kHmnlHeaderBytes, kBodyBytes) !=
                hm_d168::get64(rec + 64))
                return Status{Code::CorruptHeader, 40u, 0u};
            u32 sd = 0u;
            if (find_scale255_hmnl(rec, &sd))
                return Status{Code::Scale, sd, 0u};
            return Status{};
        }
        if (hm_d168::fnv64(rec, kD5RecBytes) != slots_[slot].digest)
            return Status{Code::CorruptHeader, 41u, 0u};
        return Status{};
    }

private:
    struct SlotMeta {
        SlotState state = SlotState::Empty;
        u32 expert = 0u;
        u64 digest = 0u;
    };
    struct OwnedPair {
        hml5::Span w{}, s{};
        u32 w_idx = 0u, s_idx = 0u;
    };

    void clear_mapper_scratch() const {
        // Pinned D168 ShardMapper::map_shard clears its private scratch on any
        // rejection (null_native path). Use that public contract so no weight
        // bytes remain in the mapper after a load/close.
        hm_d168::NativeView none{};
        hm_d168::ShardSpec spec{0u, 0u, 0u, 0u};
        std::vector<hm_d168::u8> sink;
        std::string err;
        (void)mapper_.map_shard(none, spec, 0u, sink, err);
    }

    Config cfg_{};
    bool open_ = false;
    u64 rec_stride_ = 0u;
    u64 arena_total_ = 0u;
    u32 first_expert_ = 0u, owned_count_ = 0u;
    bool bound_ = false;
    u32 bound_ranks_ = 0u;
    std::size_t bound_span_count_ = 0u;
    std::vector<u8> staging_;
    std::vector<u8> map_tmp_;
    mutable hm_d168::ShardMapper mapper_{kG};
    std::vector<OwnedPair> owned_;
    std::vector<SlotMeta> slots_;
    bool in_flight_ = false;
    bool cancelled_ = false;
    u32 epoch_counter_ = 0u, flight_epoch_ = 0u, flight_slots_ = 0u;
    u32 *flight_err_ = nullptr;
    bool faulted_ = false;
    Status fault_{};
};

} // namespace hm_w2p

#endif // W2_PLANNER_HPP
