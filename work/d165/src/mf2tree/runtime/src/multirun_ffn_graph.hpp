#ifndef HM_MULTIRUN_FFN_GRAPH_HPP
#define HM_MULTIRUN_FFN_GRAPH_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

namespace hmrt {

inline constexpr uint32_t kMrFfnLayers = 40u;
inline constexpr uint32_t kMrFfnMaxFabricSlots = 64u;
inline constexpr uint32_t kMrFfnMaxSeqSlots = 256u;
inline constexpr uint32_t kMrFfnContextMax = 1048576u;
inline constexpr uint32_t kMrFfnMaxRuns = 8u;
inline constexpr uint32_t kMrFfnMaxRunRows = 9u;
inline constexpr uint32_t kMrFfnGroupedMin = 65u;
inline constexpr uint32_t kMrFfnMaxRows = 64u;
inline constexpr uint32_t kMrFfnMaxRowShapes = 24u;
inline constexpr uint32_t kMrFfnExperts = 384u;
inline constexpr uint32_t kMrFfnTopK = 6u;
inline constexpr uint32_t kMrFfnNoPrefix = UINT32_MAX;

static_assert(kMrFfnMaxRowShapes > 0u && kMrFfnMaxRowShapes <= 127u);
static_assert(std::size_t(kMrFfnMaxFabricSlots) * kMrFfnLayers * kMrFfnMaxRowShapes <
              std::numeric_limits<std::size_t>::max() / 2u);

enum class MrFfnMode : uint8_t {
    Off = 0,
    Legacy = 1,
    RowKeyed = 2,
};

// Strict allowlist parser for HALOMESH_MULTIRUN_FFN_GRAPHS (unset -> 0, "0", "1", "2").
inline bool parse_mr_ffn_mode(const char *value, uint32_t &out) {
    if (!value) {
        out = 0u;
        return true;
    }
    if (value[0] >= '0' && value[0] <= '2' && value[1] == '\0') {
        out = static_cast<uint32_t>(value[0] - '0');
        return true;
    }
    return false;
}

enum class MrFfnMoeMode : uint8_t {
    Fused,
    Separate,
    Grouped,
};

// Full multi-run spans with grouped_min == 65.
constexpr MrFfnMoeMode mr_ffn_moe_mode(uint32_t rows, bool tier1, bool u2) {
    if (rows >= kMrFfnGroupedMin) return MrFfnMoeMode::Grouped;
    return rows >= 2u && rows <= 16u && (tier1 || !u2)
               ? MrFfnMoeMode::Fused
               : MrFfnMoeMode::Separate;
}

enum class MrFfnDenyReason : uint8_t {
    Ok = 0,
    Disabled,
    CpOn,
    PipeOn,
    YocoActive,
    DualOrOrdered,
    InvalidPlan,
    ImageRows,
    SpecReplay,
    NotReplicated,
    Tier1Mismatch,
    BadGroupedMin,
    GroupedPath,
    BadRuns,
    BadRows,
    VerifyMismatch,
    NonContiguous,
    BadSlot,
    DuplicateSlotOrSeq,
    ActiveCapture,
    PrefixAttached,
    ContextOverflow,
    BadLayer,
    BadEpoch,
    BadTx,
    BadBuffer,
    NotFfnStage,
    EngramInStage,
};

struct MrFfnRun {
    uint32_t plan_slot = 0;
    uint32_t row = 0;
    uint32_t count = 0;
    uint32_t pos = 0;
    uint32_t seq_id = 0;
    int seqslot = -1;
    uint8_t kind = 0;
    bool active = false;
    bool deferred = false;
    bool has_capture = false;
    bool pos_matches_processed = false;
    uint32_t prefix_target = 0;
    uint32_t prefix_id = kMrFfnNoPrefix;
};

struct MrFfnBatch {
    uint32_t runs = 0;
    uint32_t slots = 0;
    uint32_t rows = 0;
    uint32_t base = 0;
    uint32_t live = 0;
    uint32_t original = 0;
    uint32_t offset = 0;
    uint32_t context = kMrFfnContextMax;
    uint32_t grouped_min = kMrFfnGroupedMin;
    bool valid_plan = false;
    bool hip_graphs = false;
    bool multirun_ffn_graphs = false;
    bool replicated = false;
    bool verify = false;
    bool cp = false;
    bool pipe = false;
    bool dual = false;
    bool ordered = false;
    bool yoco = false;
    bool image = false;
    bool any_nonzero_row_kind = false;
    bool spec_replay = false;
    bool tier1_requested = false;
    bool tier1_compiled = false;
    std::array<MrFfnRun, kMrFfnMaxRuns> run{};
};

struct MrFfnLayerInfo {
    uint32_t hc_ffn_rows = 0;
    uint32_t experts_count = 0;
    uint32_t moe_topk = 0;
    bool hc_ffn_replicated = false;
    bool gate_replicated = false;
    bool gate_is_fp8 = false;
    bool has_experts_dev = false;
    bool has_gate_bias = false;
};

struct MrFfnEpoch {
    uint64_t generation = 0;
    uint32_t fabric_slots = 0;
};

struct MrFfnStage {
    uint32_t layer = 0;
    uint32_t slot = 0;
    uintptr_t tx = 0;
    bool ffn = false;
    bool engram_in_stage = false;
    bool normalized = false;
    bool buffer_b = false;
    bool buffer_valid = false;
    bool tier1 = false;
    bool u2 = false;
    bool mapped = false;
};

constexpr MrFfnDenyReason check_mr_ffn_layer(const MrFfnLayerInfo &l) {
    if (!l.hc_ffn_replicated || l.hc_ffn_rows != 24u || !l.gate_replicated || l.gate_is_fp8 ||
        l.experts_count != kMrFfnExperts || l.moe_topk != kMrFfnTopK || !l.has_experts_dev ||
        !l.has_gate_bias)
        return MrFfnDenyReason::BadLayer;
    return MrFfnDenyReason::Ok;
}

inline MrFfnDenyReason check_mr_ffn_batch(const MrFfnBatch &b,
                                          MrFfnMode mode = MrFfnMode::Legacy) {
    if (mode == MrFfnMode::Off || !b.hip_graphs || !b.multirun_ffn_graphs)
        return MrFfnDenyReason::Disabled;
    if (b.cp) return MrFfnDenyReason::CpOn;
    if (b.pipe) return MrFfnDenyReason::PipeOn;
    if (b.yoco) return MrFfnDenyReason::YocoActive;
    if (b.dual || b.ordered) return MrFfnDenyReason::DualOrOrdered;
    if (!b.valid_plan) return MrFfnDenyReason::InvalidPlan;
    if (b.image || b.any_nonzero_row_kind) return MrFfnDenyReason::ImageRows;
    if (b.spec_replay) return MrFfnDenyReason::SpecReplay;
    if (!b.replicated) return MrFfnDenyReason::NotReplicated;
    if (b.tier1_requested && !b.tier1_compiled) return MrFfnDenyReason::Tier1Mismatch;
    if (b.grouped_min != kMrFfnGroupedMin) return MrFfnDenyReason::BadGroupedMin;
    const bool runs_ok = mode == MrFfnMode::RowKeyed
                             ? (b.runs >= 2u && b.runs <= kMrFfnMaxRuns)
                             : (b.runs == 2u || b.runs == 4u || b.runs == 8u);
    if (b.runs != b.slots || !runs_ok) return MrFfnDenyReason::BadRuns;
    if (b.base != 0u || b.offset != 0u || b.live != b.rows || b.original != b.rows)
        return MrFfnDenyReason::NonContiguous;
    if (b.rows < 2u || b.rows > kMrFfnMaxRuns * kMrFfnMaxRunRows) return MrFfnDenyReason::BadRows;
    // Grouped MoE routing calls hipMemsetAsync; keep it eager until memset capture is qualified.
    if (b.rows >= b.grouped_min) return MrFfnDenyReason::GroupedPath;
    if (b.context == 0u || b.context > kMrFfnContextMax) return MrFfnDenyReason::ContextOverflow;
    uint32_t expected_row = 0u;
    for (uint32_t i = 0u; i < b.runs; ++i) {
        const auto &r = b.run[i];
        if (r.plan_slot != i || r.row != expected_row) return MrFfnDenyReason::NonContiguous;
        if (r.kind != 0u) return MrFfnDenyReason::ImageRows;
        if (r.deferred || !r.pos_matches_processed) return MrFfnDenyReason::InvalidPlan;
        if (r.has_capture) return MrFfnDenyReason::ActiveCapture;
        if (r.prefix_target != 0u || r.prefix_id != kMrFfnNoPrefix)
            return MrFfnDenyReason::PrefixAttached;
        if (!r.active || r.seqslot < 0 || uint32_t(r.seqslot) >= kMrFfnMaxSeqSlots)
            return MrFfnDenyReason::BadSlot;
        if (r.count == 0u || r.count > kMrFfnMaxRunRows) return MrFfnDenyReason::BadRows;
        if (!b.verify && r.count > 1u) return MrFfnDenyReason::VerifyMismatch;
        if (r.pos >= b.context || r.count > b.context - r.pos)
            return MrFfnDenyReason::ContextOverflow;
        for (uint32_t j = 0u; j < i; ++j) {
            if (b.run[j].seqslot == r.seqslot || b.run[j].seq_id == r.seq_id)
                return MrFfnDenyReason::DuplicateSlotOrSeq;
        }
        expected_row += r.count;
    }
    if (expected_row != b.rows) return MrFfnDenyReason::BadRows;
    return MrFfnDenyReason::Ok;
}

class MrFfnKey {
    template <class> friend class MrFfnTable;
    friend MrFfnDenyReason make_mr_ffn_key(MrFfnEpoch, const MrFfnBatch &, const MrFfnStage &,
                                           const MrFfnLayerInfo &, MrFfnKey &, MrFfnMode);
    friend MrFfnDenyReason make_mr_ffn_key_from_counts(MrFfnEpoch, const std::array<uint32_t, kMrFfnMaxRuns> &,
                                                       uint32_t, bool, const MrFfnStage &,
                                                       const MrFfnLayerInfo &, MrFfnKey &);
    friend MrFfnDenyReason make_mr_ffn_key_from_rows(MrFfnEpoch, uint32_t, const MrFfnStage &,
                                                     const MrFfnLayerInfo &, MrFfnKey &);

    MrFfnEpoch epoch_{};
    uint32_t layer_ = 0;
    uint32_t slot_ = 0;
    uintptr_t tx_ = 0;
    bool normalized_ = false;
    bool buffer_b_ = false;
    bool tier1_ = false;
    bool u2_ = false;
    bool mapped_ = false;
    bool verify_ = false;
    bool row_keyed_ = false;
    uint32_t rows_ = 0;
    std::array<uint32_t, kMrFfnMaxRuns> counts_{};

    auto fields() const {
        return std::tie(epoch_.generation, epoch_.fabric_slots, layer_, slot_, tx_, normalized_,
                        buffer_b_, tier1_, u2_, mapped_, verify_, row_keyed_, rows_, counts_);
    }

    auto shape_fields_no_tx() const {
        return std::tie(epoch_.generation, epoch_.fabric_slots, layer_, slot_, normalized_,
                        buffer_b_, tier1_, u2_, mapped_, verify_, row_keyed_, rows_, counts_);
    }

public:
    MrFfnKey() = default;
    bool operator==(const MrFfnKey &other) const { return fields() == other.fields(); }
    bool same_shape_except_tx(const MrFfnKey &other) const {
        return shape_fields_no_tx() == other.shape_fields_no_tx();
    }
    uint64_t generation() const { return epoch_.generation; }
    uint32_t fabric_slots() const { return epoch_.fabric_slots; }
    uint32_t layer() const { return layer_; }
    uint32_t slot() const { return slot_; }
    uintptr_t tx() const { return tx_; }
    bool row_keyed() const { return row_keyed_; }
    uint32_t rows() const { return rows_; }
};

inline MrFfnDenyReason check_mr_ffn_stage_common(MrFfnEpoch epoch, const MrFfnStage &s,
                                                 const MrFfnLayerInfo &l) {
    if (!epoch.generation || !epoch.fabric_slots || epoch.fabric_slots > kMrFfnMaxFabricSlots)
        return MrFfnDenyReason::BadEpoch;
    if (!s.ffn) return MrFfnDenyReason::NotFfnStage;
    if (s.engram_in_stage) return MrFfnDenyReason::EngramInStage;
    if (!s.buffer_valid) return MrFfnDenyReason::BadBuffer;
    if (s.layer >= kMrFfnLayers) return MrFfnDenyReason::BadLayer;
    if (s.slot >= epoch.fabric_slots) return MrFfnDenyReason::BadSlot;
    if (!s.tx) return MrFfnDenyReason::BadTx;
    return check_mr_ffn_layer(l);
}

inline MrFfnDenyReason make_mr_ffn_key_from_counts(
    MrFfnEpoch epoch, const std::array<uint32_t, kMrFfnMaxRuns> &counts, uint32_t rows, bool verify,
    const MrFfnStage &s, const MrFfnLayerInfo &l, MrFfnKey &out) {
    const auto st = check_mr_ffn_stage_common(epoch, s, l);
    if (st != MrFfnDenyReason::Ok) return st;
    if (rows < 2u || rows > kMrFfnMaxRuns * kMrFfnMaxRunRows) return MrFfnDenyReason::BadRows;
    if (rows >= kMrFfnGroupedMin) return MrFfnDenyReason::GroupedPath;
    uint32_t runs = 0u, sum = 0u;
    bool seen_zero = false;
    std::array<uint32_t, kMrFfnMaxRuns> canon{};
    for (uint32_t i = 0u; i < kMrFfnMaxRuns; ++i) {
        const uint32_t c = counts[i];
        if (c == 0u) {
            seen_zero = true;
            continue;
        }
        if (seen_zero) return MrFfnDenyReason::NonContiguous;
        if (c > kMrFfnMaxRunRows) return MrFfnDenyReason::BadRows;
        if (!verify && c > 1u) return MrFfnDenyReason::VerifyMismatch;
        canon[i] = c;
        sum += c;
        ++runs;
    }
    if (runs != 2u && runs != 4u && runs != 8u) return MrFfnDenyReason::BadRuns;
    if (sum != rows) return MrFfnDenyReason::BadRows;
    MrFfnKey k{};
    k.epoch_ = epoch;
    k.layer_ = s.layer;
    k.slot_ = s.slot;
    k.tx_ = s.tx;
    k.normalized_ = s.normalized;
    k.buffer_b_ = s.buffer_b;
    k.tier1_ = s.tier1;
    k.u2_ = s.u2;
    k.mapped_ = s.mapped;
    k.verify_ = verify;
    k.counts_ = canon;
    out = k;
    return MrFfnDenyReason::Ok;
}

inline MrFfnDenyReason make_mr_ffn_key_from_rows(MrFfnEpoch epoch, uint32_t rows,
                                                 const MrFfnStage &s, const MrFfnLayerInfo &l,
                                                 MrFfnKey &out) {
    const auto st = check_mr_ffn_stage_common(epoch, s, l);
    if (st != MrFfnDenyReason::Ok) return st;
    if (rows < 2u || rows > kMrFfnMaxRuns * kMrFfnMaxRunRows) return MrFfnDenyReason::BadRows;
    if (rows >= kMrFfnGroupedMin) return MrFfnDenyReason::GroupedPath;
    MrFfnKey k{};
    k.epoch_ = epoch;
    k.layer_ = s.layer;
    k.slot_ = s.slot;
    k.tx_ = s.tx;
    k.normalized_ = s.normalized;
    k.buffer_b_ = s.buffer_b;
    k.tier1_ = s.tier1;
    k.u2_ = s.u2;
    k.mapped_ = s.mapped;
    k.row_keyed_ = true;
    k.rows_ = rows;
    out = k;
    return MrFfnDenyReason::Ok;
}

inline MrFfnDenyReason make_mr_ffn_key(MrFfnEpoch epoch, const MrFfnBatch &b, const MrFfnStage &s,
                                       const MrFfnLayerInfo &l, MrFfnKey &out,
                                       MrFfnMode mode = MrFfnMode::Legacy) {
    const auto bs = check_mr_ffn_batch(b, mode);
    if (bs != MrFfnDenyReason::Ok) return bs;
    if (s.tier1 != b.tier1_requested) return MrFfnDenyReason::Tier1Mismatch;
    if (mode == MrFfnMode::RowKeyed) return make_mr_ffn_key_from_rows(epoch, b.rows, s, l, out);
    std::array<uint32_t, kMrFfnMaxRuns> counts{};
    for (uint32_t i = 0u; i < b.runs; ++i) counts[i] = b.run[i].count;
    return make_mr_ffn_key_from_counts(epoch, counts, b.rows, b.verify, s, l, out);
}

enum class MrFfnLookup : uint8_t {
    Disabled,
    Invalid,
    TxMismatch,
    MissCold,
    MissConflict,
    Capture,
    Hit,
};

struct MrFfnStats {
    uint64_t hits = 0;
    uint64_t captures = 0;
    uint64_t miss_disabled = 0;
    uint64_t miss_ineligible = 0;
    uint64_t miss_grouped = 0;
    uint64_t miss_cold = 0;
    uint64_t miss_conflict = 0;
    uint64_t proto_tx_mismatch = 0;
    uint64_t capture_failures = 0;
    uint64_t replay_failures = 0;
    uint64_t purges = 0;
};

// Bounded table for FFN stages only.
// Legacy mode holds one executable cell per (fabric_slot, layer).
// RowKeyed mode indexes up to max_shapes_ distinct canonical row counts (<= kMrFfnMaxRowShapes).
// Shape conflicts never evict or destroy executables during an unfenced step.
template <class Exec>
class MrFfnTable {
    enum class State : uint8_t { Empty, Warm, Capturing, Ready };
    struct Cell {
        MrFfnKey key{};
        Exec exec{};
        State state = State::Empty;
    };

    MrFfnEpoch epoch_{};
    MrFfnMode mode_ = MrFfnMode::Legacy;
    uint32_t max_shapes_ = 1u;
    uint32_t shape_count_ = 0u;
    std::array<int8_t, kMrFfnGroupedMin> shape_index_{};
    std::vector<Cell> cells_{};
    std::size_t exec_count_ = 0;
    bool enabled_ = false;
    MrFfnStats stats_{};

    bool key_matches_table(const MrFfnKey &k) const {
        if (k.epoch_.generation != epoch_.generation ||
            k.epoch_.fabric_slots != epoch_.fabric_slots ||
            k.slot_ >= epoch_.fabric_slots || k.layer_ >= kMrFfnLayers || !k.tx_)
            return false;
        if (mode_ == MrFfnMode::RowKeyed)
            return k.row_keyed_ && k.rows_ >= 2u && k.rows_ < kMrFfnGroupedMin;
        return mode_ == MrFfnMode::Legacy && !k.row_keyed_;
    }

    Cell *cell_for(const MrFfnKey &k) {
        if (!key_matches_table(k)) return nullptr;
        std::size_t idx = std::size_t(k.slot_) * kMrFfnLayers + k.layer_;
        if (mode_ == MrFfnMode::RowKeyed) {
            const int8_t shape_slot = shape_index_[k.rows_];
            if (shape_slot < 0) return nullptr;
            idx = idx * max_shapes_ + std::size_t(shape_slot);
        }
        return idx < cells_.size() ? &cells_[idx] : nullptr;
    }

public:
    struct LookupResult {
        MrFfnLookup action = MrFfnLookup::Disabled;
        Exec *exec = nullptr;
    };

    explicit MrFfnTable(MrFfnEpoch epoch, MrFfnMode mode = MrFfnMode::Legacy,
                        uint32_t max_row_shapes = kMrFfnMaxRowShapes)
        : epoch_(epoch), mode_(mode) {
        shape_index_.fill(-1);
        if (mode_ == MrFfnMode::Off || !epoch.generation || !epoch.fabric_slots ||
            epoch.fabric_slots > kMrFfnMaxFabricSlots)
            return;
        if (mode_ == MrFfnMode::RowKeyed) {
            if (!max_row_shapes || max_row_shapes > kMrFfnMaxRowShapes) return;
            max_shapes_ = max_row_shapes;
        } else {
            max_shapes_ = 1u;
        }
        cells_.resize(std::size_t(epoch.fabric_slots) * kMrFfnLayers * max_shapes_);
        enabled_ = true;
    }

    MrFfnTable(const MrFfnTable &) = delete;
    MrFfnTable &operator=(const MrFfnTable &) = delete;

    bool enabled() const { return enabled_; }
    MrFfnMode mode() const { return mode_; }
    MrFfnEpoch epoch() const { return epoch_; }
    uint32_t max_shapes() const { return max_shapes_; }
    std::size_t capacity() const { return cells_.size(); }
    std::size_t executable_count() const { return exec_count_; }
    const MrFfnStats &stats() const { return stats_; }

    // Called only off the hot path (telemetry / tests).
    uint32_t distinct_shapes() const {
        if (mode_ == MrFfnMode::RowKeyed) return shape_count_;
        if (mode_ == MrFfnMode::Off) return 0u;
        using LegacyShape = std::pair<bool, std::array<uint32_t, kMrFfnMaxRuns>>;
        std::vector<LegacyShape> seen;
        for (const auto &c : cells_) {
            if (c.state == State::Empty) continue;
            LegacyShape s{c.key.verify_, c.key.counts_};
            if (std::find(seen.begin(), seen.end(), s) == seen.end()) seen.push_back(s);
        }
        return static_cast<uint32_t>(seen.size());
    }

    void disable_admission() { enabled_ = false; }

    void record_deny(MrFfnDenyReason reason) {
        if (reason == MrFfnDenyReason::Disabled) ++stats_.miss_disabled;
        else if (reason == MrFfnDenyReason::GroupedPath) ++stats_.miss_grouped;
        else if (reason != MrFfnDenyReason::Ok) ++stats_.miss_ineligible;
    }

    LookupResult lookup(const MrFfnKey &k) {
        if (!enabled_) {
            ++stats_.miss_disabled;
            return {MrFfnLookup::Disabled, nullptr};
        }
        if (!key_matches_table(k)) {
            ++stats_.miss_ineligible;
            return {MrFfnLookup::Invalid, nullptr};
        }
        if (mode_ == MrFfnMode::RowKeyed && shape_index_[k.rows_] < 0) {
            if (shape_count_ < max_shapes_) {
                ++stats_.miss_cold;
                return {MrFfnLookup::MissCold, nullptr};
            }
            ++stats_.miss_conflict;
            return {MrFfnLookup::MissConflict, nullptr};
        }
        Cell *c = cell_for(k);
        if (!c) {
            ++stats_.miss_ineligible;
            return {MrFfnLookup::Invalid, nullptr};
        }
        if (c->state == State::Empty) {
            ++stats_.miss_cold;
            return {MrFfnLookup::MissCold, nullptr};
        }
        if (c->state == State::Capturing) return {MrFfnLookup::Invalid, nullptr};
        if (c->key == k) {
            if (c->state == State::Warm) {
                c->state = State::Capturing;
                return {MrFfnLookup::Capture, &c->exec};
            }
            ++stats_.hits;
            return {MrFfnLookup::Hit, &c->exec};
        }
        if (c->key.same_shape_except_tx(k)) {
            ++stats_.proto_tx_mismatch;
            return {MrFfnLookup::TxMismatch, nullptr};
        }
        ++stats_.miss_conflict;
        return {MrFfnLookup::MissConflict, nullptr};
    }

    bool warm_after_fence(const MrFfnKey &k) {
        if (!enabled_ || !key_matches_table(k)) return false;
        if (mode_ == MrFfnMode::RowKeyed && shape_index_[k.rows_] < 0) {
            if (shape_count_ >= max_shapes_) return false;
            shape_index_[k.rows_] = static_cast<int8_t>(shape_count_++);
        }
        Cell *c = cell_for(k);
        if (!c || c->state != State::Empty) return false;
        c->key = k;
        c->state = State::Warm;
        return true;
    }

    bool publish_capture(const MrFfnKey &k) {
        Cell *c = cell_for(k);
        if (!c || c->state != State::Capturing || !(c->key == k)) return false;
        c->state = State::Ready;
        ++exec_count_;
        ++stats_.captures;
        return true;
    }

    template <class DestroyFn>
    bool abort_capture(const MrFfnKey &k, DestroyFn destroy_fn) {
        Cell *c = cell_for(k);
        if (!c || c->state != State::Capturing || !(c->key == k)) return false;
        ++stats_.capture_failures;
        const bool ok = destroy_fn(c->exec);
        c->key = {};
        c->state = State::Empty;
        if (!ok) enabled_ = false;
        return ok;
    }

    template <class DestroyFn>
    bool record_replay_failure(const MrFfnKey &k, DestroyFn destroy_fn) {
        Cell *c = cell_for(k);
        if (!c || !(c->key == k) ||
            (c->state != State::Capturing && c->state != State::Ready))
            return false;
        ++stats_.replay_failures;
        const bool was_ready = c->state == State::Ready;
        const bool ok = destroy_fn(c->exec);
        if (was_ready && exec_count_ > 0) --exec_count_;
        c->key = {};
        c->state = State::Empty;
        if (!ok) enabled_ = false;
        return ok;
    }

    // Caller must fence all GPU streams reading these executables first.
    template <class DestroyFn>
    bool destroy_all(DestroyFn destroy_fn) {
        enabled_ = false;
        bool all_ok = true;
        for (auto &c : cells_) {
            if (c.state == State::Capturing || c.state == State::Ready) {
                if (!destroy_fn(c.exec)) all_ok = false;
            }
            c.key = {};
            c.state = State::Empty;
        }
        exec_count_ = 0;
        shape_index_.fill(-1);
        shape_count_ = 0u;
        return all_ok;
    }

    // Caller must fence all GPU streams first. Leaves admission disabled on any failure.
    template <class DestroyFn>
    bool invalidate_after_fence(MrFfnEpoch next, DestroyFn destroy_fn) {
        ++stats_.purges;
        const bool destroy_ok = destroy_all(destroy_fn);
        if (!destroy_ok || next.generation <= epoch_.generation ||
            next.fabric_slots != epoch_.fabric_slots || !next.fabric_slots ||
            next.fabric_slots > kMrFfnMaxFabricSlots) {
            enabled_ = false;
            return false;
        }
        epoch_ = next;
        enabled_ = true;
        return true;
    }
};

} // namespace hmrt

#endif // HM_MULTIRUN_FFN_GRAPH_HPP
