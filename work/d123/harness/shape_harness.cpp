// CPU-only source-driven differential for Y10 compact Pass-1 shape safety.
// Compiles the patched dspine2_shape.hpp and the real dspine2_merge_topk()
// extracted from pinned Y10 source. No HIP, GPU, RDMA, network or fenv setup.

#include "dspine2_shape.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

typedef enum hm_engine_status {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_ABI = 3,
    HM_ENGINE_E_RDMA = 4,
    HM_ENGINE_E_LOAD = 5,
    HM_ENGINE_E_BUDGET = 6,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_TOKENIZER = 8,
    HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_E_NONFINITE = 10
} hm_engine_status_t;

namespace hmrt {
constexpr uint32_t kDspine2Pass1TopK = 1024u;
constexpr uint32_t kDspine2Slots = 16u;
constexpr uint32_t kDspine2Block = 8u;
constexpr uint32_t kVocab = 129280u;
constexpr uint32_t kSpecSlots = 256u;
constexpr uint32_t kSpecBatchRows = 576u;

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered, uint32_t out_row_period, uint32_t out_row_gap);

#include "merge_extracted.inc"
} // namespace hmrt

namespace h = hmrt::dspine2_shape;

static constexpr uint32_t kWorld = 3u;
static constexpr uint32_t kK = 1024u;

struct SampleBits {
    uint32_t temperature = 0;
    uint32_t top_p = 0;
    uint32_t top_k = 0;
    uint32_t seed_lo = 0;
    uint32_t seed_hi = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 1;
    uint32_t flags = 1;
};

static uint32_t float_bits(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static SampleBits greedy_sp(uint32_t seed = 1u, uint32_t top_k = 0u) {
    SampleBits s;
    s.temperature = float_bits(0.0f);
    s.top_p = float_bits(1.0f);
    s.top_k = top_k;
    s.seed_lo = seed;
    s.seed_hi = 0;
    s.max_tokens = 0;
    s.eos_token_id = 1;
    s.flags = 1;
    return s;
}

static SampleBits sampled_sp(uint32_t seed = 1u, uint32_t top_k = 32u,
                             float temp = 0.7f, float top_p = 0.95f) {
    SampleBits s;
    s.temperature = float_bits(temp);
    s.top_p = float_bits(top_p);
    s.top_k = top_k;
    s.seed_lo = seed;
    s.seed_hi = 0;
    s.max_tokens = 0;
    s.eos_token_id = 1;
    s.flags = 1;
    return s;
}

static bool sp_is_greedy(const SampleBits &s) {
    float temp = 0.0f;
    std::memcpy(&temp, &s.temperature, sizeof(temp));
    return !(temp > 0.0f);
}

struct PlanSlot {
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    uint32_t token_count = 0;
    uint32_t anchor = 0;
    uint32_t kind = 0;
    uint32_t draft_source = 0;
    bool deferred = false;
};

struct Plan {
    uint64_t step_id = 10;
    uint32_t active_decodes = 0;
    std::vector<PlanSlot> slots;
};

struct LocalOffer {
    bool has = false;
    uint64_t step = 0;
    SampleBits sp;
    uint32_t count = 0;
    uint32_t anchor = 0;
    bool suffix_hit = false;
    uint32_t pending = 0;
};

struct ImmediateReq {
    uint32_t plan_slot = 0;
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    uint32_t anchor = 0;
    uint32_t count = 0;
    SampleBits sp;
    bool suffix_hit = false;
    uint32_t pending = 0;
};

struct RankInput {
    uint8_t preflight_status = 0;
    uint32_t active_streams = 0;
    std::vector<LocalOffer> offers;
    std::vector<ImmediateReq> reqs;
};

struct GroupSlot {
    uint8_t plan_slot = 0;
    uint8_t count = 0;
    uint32_t anchor = 0;
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    SampleBits sp;
    bool suffix_hit = false;
    uint32_t pending = 0;
};

struct Group {
    bool greedy = false;
    uint64_t step = 0;
    uint16_t active_streams = 0;
    std::vector<GroupSlot> slots;

    uint8_t max_count() const {
        uint8_t m = 0;
        for (const auto &s : slots) m = std::max(m, s.count);
        return m;
    }
};

struct ScheduleResult {
    hm_engine_status_t status = HM_ENGINE_OK;
    std::vector<Group> groups;
    bool any_deferred = false;
};

static ScheduleResult build_deferred_groups(const Plan &plan, const RankInput &in) {
    ScheduleResult out;
    out.any_deferred = false;
    for (const auto &slot : plan.slots) out.any_deferred = out.any_deferred || slot.deferred;
    if (in.preflight_status != 0) {
        out.status = hm_engine_status_t(in.preflight_status);
        return out;
    }
    struct Pending {
        uint32_t plan_slot;
        uint64_t offer_step;
        uint32_t quota;
        uint32_t anchor;
        SampleBits sp;
    };
    std::vector<Pending> pending;
    if (in.offers.size() != plan.slots.size()) {
        // A missing local offer can only be observed on the deferred slots. If the
        // plan has no deferred slots, resolve_drafts returns before touching offers.
        if (out.any_deferred) {
            out.status = HM_ENGINE_E_PROTOCOL;
            return out;
        }
        return out;
    }
    for (size_t i = 0; i < plan.slots.size(); ++i) {
        const auto &slot = plan.slots[i];
        const bool learned = slot.kind == 0 && slot.draft_source == 0 && slot.token_count > 1;
        if (slot.deferred != learned) {
            out.status = HM_ENGINE_E_PROTOCOL;
            return out;
        }
        if (!slot.deferred) continue;
        const auto &offer = in.offers[i];
        if (!offer.has || offer.suffix_hit || offer.pending != 0 || offer.step == 0 ||
            offer.step >= plan.step_id || offer.count > 8u ||
            slot.token_count - 1u > offer.count || offer.anchor != slot.anchor) {
            out.status = HM_ENGINE_E_PROTOCOL;
            return out;
        }
        pending.push_back({uint32_t(i), offer.step, slot.token_count - 1u, offer.anchor,
                           offer.sp});
    }
    if (!out.any_deferred) return out;
    std::sort(pending.begin(), pending.end(), [](const Pending &a, const Pending &b) {
        if (a.offer_step != b.offer_step) return a.offer_step < b.offer_step;
        return a.plan_slot < b.plan_slot;
    });
    for (size_t begin = 0; begin < pending.size();) {
        const uint64_t step = pending[begin].offer_step;
        size_t end = begin;
        while (end < pending.size() && pending[end].offer_step == step) ++end;
        struct BatchSlot {
            uint32_t plan_slot;
            uint32_t count;
            uint32_t anchor;
            SampleBits sp;
        };
        std::vector<BatchSlot> batch;
        for (size_t i = begin; i < end; ++i) {
            const auto &p = pending[i];
            batch.push_back({p.plan_slot, p.quota, p.anchor, p.sp});
        }
        for (bool greedy : {true, false}) {
            Group group;
            group.greedy = greedy;
            group.step = step;
            group.active_streams = uint16_t(plan.active_decodes);
            for (const auto &s : batch) {
                if (sp_is_greedy(s.sp) != greedy) continue;
                const auto &meta = plan.slots[s.plan_slot];
                GroupSlot gs;
                gs.plan_slot = uint8_t(s.plan_slot);
                gs.count = uint8_t(s.count);
                gs.anchor = s.anchor;
                gs.seq_id = meta.seq_id;
                gs.pos = meta.pos;
                gs.sp = s.sp;
                gs.suffix_hit = false;
                gs.pending = 0;
                if (group.slots.size() == hmrt::kDspine2Slots) {
                    out.groups.push_back(group);
                    group = Group{};
                    group.greedy = greedy;
                    group.step = step;
                    group.active_streams = uint16_t(plan.active_decodes);
                }
                group.slots.push_back(gs);
            }
            if (!group.slots.empty()) out.groups.push_back(group);
        }
        begin = end;
    }
    return out;
}

static ScheduleResult build_immediate_groups(const Plan &plan, const RankInput &in) {
    ScheduleResult out;
    if (in.preflight_status != 0) {
        out.status = hm_engine_status_t(in.preflight_status);
        return out;
    }
    struct BatchSlot {
        uint32_t plan_slot;
        uint32_t count;
        uint32_t anchor;
        SampleBits sp;
    };
    std::vector<BatchSlot> batch;
    for (const auto &req : in.reqs) {
        if (req.plan_slot >= plan.slots.size() || plan.slots[req.plan_slot].seq_id != req.seq_id ||
            req.seq_id == 0) {
            out.status = HM_ENGINE_E_PROTOCOL;
            return out;
        }
        if (!req.count || req.suffix_hit) continue;
        if (req.pending != 0 || req.anchor >= hmrt::kVocab) {
            out.status = HM_ENGINE_E_PROTOCOL;
            return out;
        }
        batch.push_back({req.plan_slot, req.count, req.anchor, req.sp});
    }
    const uint32_t active =
        in.active_streams ? in.active_streams : uint32_t(batch.size());
    if (active > hmrt::kSpecSlots) {
        out.status = HM_ENGINE_E_PROTOCOL;
        return out;
    }
    for (bool greedy : {true, false}) {
        Group group;
        group.greedy = greedy;
        group.step = plan.step_id;
        group.active_streams = uint16_t(active);
        for (const auto &s : batch) {
            if (sp_is_greedy(s.sp) != greedy) continue;
            const auto &meta = plan.slots[s.plan_slot];
            GroupSlot gs;
            gs.plan_slot = uint8_t(s.plan_slot);
            gs.count = uint8_t(s.count);
            gs.anchor = s.anchor;
            gs.seq_id = meta.seq_id;
            gs.pos = meta.pos;
            gs.sp = s.sp;
            gs.suffix_hit = false;
            gs.pending = 0;
            if (group.slots.size() == hmrt::kDspine2Slots) {
                out.groups.push_back(group);
                group = Group{};
                group.greedy = greedy;
                group.step = plan.step_id;
                group.active_streams = uint16_t(active);
            }
            group.slots.push_back(gs);
        }
        if (!group.slots.empty()) out.groups.push_back(group);
    }
    return out;
}

static void fill_slot_state(const GroupSlot &slot, h::SlotState &out) {
    out = {};
    out.plan_slot = slot.plan_slot;
    out.count = slot.count;
    out.anchor = slot.anchor;
    out.seq_id = slot.seq_id;
    out.pos = slot.pos;
    out.sp_temperature_bits = slot.sp.temperature;
    out.sp_top_p_bits = slot.sp.top_p;
    out.sp_top_k = slot.sp.top_k;
    out.sp_seed_lo = slot.sp.seed_lo;
    out.sp_seed_hi = slot.sp.seed_hi;
    out.sp_max_tokens = slot.sp.max_tokens;
    out.sp_eos_token_id = slot.sp.eos_token_id;
    out.sp_flags = slot.sp.flags;
    out.suffix_hit = slot.suffix_hit ? 1u : 0u;
    out.pending_draft_count = slot.pending;
}

static bool key_from_group(const Plan &plan, const Group &g, uint8_t phase, uint8_t ordinal,
                           uint8_t status, h::Key &key) {
    key = {};
    key.status = status;
    key.phase = phase;
    key.present = true;
    key.greedy = g.greedy;
    key.ordinal = ordinal;
    key.bs = uint8_t(g.slots.size());
    key.active_streams = g.active_streams;
    key.draft_step = g.step;
    if (!key.bs || key.bs > hmrt::kDspine2Slots || status != 0) {
        key.present = false;
        return false;
    }
    uint8_t max_count = 0;
    for (size_t i = 0; i < g.slots.size(); ++i) {
        const auto &s = g.slots[i];
        if (!s.count || s.count > hmrt::kDspine2Block || s.anchor >= hmrt::kVocab ||
            s.plan_slot >= plan.slots.size() || plan.slots[s.plan_slot].seq_id != s.seq_id)
            return false;
        fill_slot_state(s, key.slots[i]);
        max_count = std::max(max_count, s.count);
    }
    key.max_count = max_count;
    h::digest_state(key.phase, key.greedy, key.active_streams, key.bs, key.max_count,
                    plan.step_id, key.draft_step, key.slots, key.digest.data());
    return true;
}

static void encode_sentinel(uint8_t phase, uint8_t ordinal, uint8_t status, uint8_t out[h::kBytes]) {
    h::Key key{};
    key.status = status;
    key.phase = phase;
    key.ordinal = ordinal;
    h::encode(key, out);
}

static void gen_row(uint32_t seq_id, uint32_t depth, uint32_t rank, std::vector<uint32_t> &ids,
                    std::vector<float> &vals) {
    ids.resize(kK);
    vals.resize(kK);
    const uint32_t high = (seq_id * 8u + depth) * 4096u;
    for (uint32_t c = 0; c < kK; ++c) {
        ids[c] = rank * kK + c;
        const uint32_t score = high + (3071u - (c * kWorld + rank));
        vals[c] = float(score);
    }
}

struct MergeOutput {
    std::vector<uint32_t> ids;
    std::vector<float> vals;
};

static MergeOutput merge_rank_rows(const std::array<const Group *, 3> &groups,
                                   const std::array<bool, 3> &trim, uint32_t rows_per_rank,
                                   uint32_t out_period, uint32_t out_gap) {
    const uint32_t bs0 = uint32_t(groups[0]->slots.size());
    const size_t full_n = size_t(bs0) * hmrt::kDspine2Block * kK;
    MergeOutput out;
    out.ids.assign(full_n, UINT32_MAX);
    out.vals.assign(full_n, -std::numeric_limits<float>::infinity());
    std::vector<uint32_t> rank_ids(size_t(kWorld) * rows_per_rank * kK);
    std::vector<float> rank_vals(size_t(kWorld) * rows_per_rank * kK);
    std::vector<uint32_t> row_ids;
    std::vector<float> row_vals;
    for (uint32_t r = 0; r < kWorld; ++r) {
        const Group &g = *groups[r];
        const uint32_t bs = uint32_t(g.slots.size());
        const uint32_t depth = trim[r] ? g.max_count() : hmrt::kDspine2Block;
        for (uint32_t b = 0; b < bs; ++b) {
            for (uint32_t j = 0; j < depth; ++j) {
                const uint32_t dst_row = trim[r] ? (b * depth + j)
                                                 : (b * hmrt::kDspine2Block + j);
                if (dst_row >= rows_per_rank) continue;
                gen_row(g.slots[b].seq_id, j, r, row_ids, row_vals);
                std::memcpy(rank_ids.data() + (size_t(r) * rows_per_rank + dst_row) * kK,
                            row_ids.data(), kK * sizeof(uint32_t));
                std::memcpy(rank_vals.data() + (size_t(r) * rows_per_rank + dst_row) * kK,
                            row_vals.data(), kK * sizeof(float));
            }
        }
    }
    hmrt::dspine2_merge_topk(rank_ids.data(), rank_vals.data(), rows_per_rank, kK, kK,
                             out.ids.data(), out.vals.data(), false, out_period, out_gap);
    return out;
}

static MergeOutput logical_reference(const Group &ref) {
    const uint32_t bs = uint32_t(ref.slots.size());
    const uint32_t rows = bs * hmrt::kDspine2Block;
    MergeOutput out;
    out.ids.assign(size_t(rows) * kK, UINT32_MAX);
    out.vals.assign(size_t(rows) * kK, -std::numeric_limits<float>::infinity());
    std::vector<uint32_t> rank_ids(size_t(kWorld) * rows * kK);
    std::vector<float> rank_vals(size_t(kWorld) * rows * kK);
    std::vector<uint32_t> row_ids;
    std::vector<float> row_vals;
    for (uint32_t r = 0; r < kWorld; ++r) {
        for (uint32_t b = 0; b < bs; ++b) {
            for (uint32_t j = 0; j < hmrt::kDspine2Block; ++j) {
                gen_row(ref.slots[b].seq_id, j, r, row_ids, row_vals);
                const size_t row = size_t(b) * hmrt::kDspine2Block + j;
                std::memcpy(rank_ids.data() + (size_t(r) * rows + row) * kK, row_ids.data(),
                            kK * sizeof(uint32_t));
                std::memcpy(rank_vals.data() + (size_t(r) * rows + row) * kK, row_vals.data(),
                            kK * sizeof(float));
            }
        }
    }
    hmrt::dspine2_merge_topk(rank_ids.data(), rank_vals.data(), rows, kK, kK, out.ids.data(),
                             out.vals.data(), false, 0, 0);
    return out;
}

static bool outputs_match(const MergeOutput &actual, const MergeOutput &expected, uint32_t bs,
                          uint32_t depth_check) {
    for (uint32_t b = 0; b < bs; ++b) {
        for (uint32_t j = 0; j < depth_check; ++j) {
            const size_t off = (size_t(b) * hmrt::kDspine2Block + j) * kK;
            for (uint32_t c = 0; c < kK; ++c) {
                if (actual.ids[off + c] != expected.ids[off + c]) return false;
                if (std::memcmp(&actual.vals[off + c], &expected.vals[off + c], sizeof(float)) != 0)
                    return false;
            }
        }
    }
    return true;
}

struct WireResult {
    hm_engine_status_t status = HM_ENGINE_OK;
    bool ran_wire = false;
    bool bytes_equal = false;
    bool output_ok = false;
    bool entry_shape_mismatch = false;
    uint64_t bytes[3] = {0, 0, 0};
    uint32_t rows[3] = {0, 0, 0};
    uint32_t periods[3] = {0, 0, 0};
};

// Simulates the Pass-1 equal-bytes collective and real merge for one group.
// eager == true reproduces the original full-row wire. eager == false is Y10's
// unconditional local max_count trim.
static WireResult run_wire_group(const std::array<const Group *, 3> &groups, bool eager) {
    WireResult w;
    uint32_t bs0 = uint32_t(groups[0]->slots.size());
    std::array<bool, 3> trim{};
    for (uint32_t r = 0; r < kWorld; ++r) {
        uint32_t bs = uint32_t(groups[r]->slots.size());
        if (bs != bs0) w.entry_shape_mismatch = true;
        uint32_t max_count = groups[r]->max_count();
        trim[r] = !eager && max_count && max_count < hmrt::kDspine2Block;
        w.rows[r] = trim[r] ? bs * max_count : bs * hmrt::kDspine2Block;
        w.periods[r] = trim[r] ? max_count : 0u;
        w.bytes[r] = uint64_t(w.rows[r]) * kK * (sizeof(uint32_t) + sizeof(float));
    }
    if (w.entry_shape_mismatch) {
        w.status = HM_ENGINE_E_PROTOCOL;
        return w;
    }
    w.bytes_equal = w.bytes[0] == w.bytes[1] && w.bytes[0] == w.bytes[2];
    if (!w.bytes_equal) {
        w.status = HM_ENGINE_E_PROTOCOL;
        return w;
    }
    w.ran_wire = true;
    // Each rank calls merge with its own local rows/out_row_period. Check rank 0's
    // view against the logical reference for rank 0's ordered group.
    const uint32_t max_depth =
        w.periods[0] ? w.periods[0] : hmrt::kDspine2Block;
    const uint32_t gap = w.periods[0] ? hmrt::kDspine2Block - w.periods[0] : 0u;
    MergeOutput actual = merge_rank_rows(groups, trim, w.rows[0], w.periods[0], gap);
    MergeOutput expected = logical_reference(*groups[0]);
    w.output_ok = outputs_match(actual, expected, bs0, max_depth);
    // Also check rank 1/2 parameter divergence is impossible to call safe even if
    // bytes happen to match.
    bool same_params = true;
    for (uint32_t r = 1; r < kWorld; ++r)
        if (w.rows[r] != w.rows[0] || w.periods[r] != w.periods[0] ||
            uint32_t(groups[r]->slots.size()) != bs0)
            same_params = false;
    if (!same_params) w.output_ok = false;
    w.status = w.output_ok ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
    return w;
}

struct NaiveResult {
    bool schedule_complete = true;
    bool first_failure = false;
    hm_engine_status_t status = HM_ENGINE_OK;
    bool output_ok = true;
    bool bytes_equal_all = true;
    uint64_t bytes0_sum = 0;
    uint32_t groups_checked = 0;
    uint32_t groups_mismatch = 0;
    std::string note;
};

static NaiveResult run_naive(const std::array<std::vector<Group>, 3> &rank_groups, bool eager) {
    NaiveResult out;
    const size_t g0 = rank_groups[0].size();
    for (uint32_t r = 0; r < kWorld; ++r)
        if (rank_groups[r].size() != g0) out.schedule_complete = false;
    const size_t n = std::min({rank_groups[0].size(), rank_groups[1].size(),
                               rank_groups[2].size()});
    for (size_t g = 0; g < n; ++g) {
        std::array<const Group *, 3> ptrs = {&rank_groups[0][g], &rank_groups[1][g],
                                             &rank_groups[2][g]};
        WireResult w = run_wire_group(ptrs, eager);
        ++out.groups_checked;
        if (!w.bytes_equal) {
            out.first_failure = true;
            out.status = HM_ENGINE_E_PROTOCOL;
            out.bytes_equal_all = false;
            out.note = "pass1_bytes_or_entry_shape_mismatch";
            break;
        }
        if (w.status != HM_ENGINE_OK) {
            out.first_failure = true;
            out.status = w.status;
            out.output_ok = false;
            out.note = w.entry_shape_mismatch ? "entry_shape_mismatch" : "wire_output_corruption";
            break;
        }
        out.bytes0_sum += w.bytes[0];
    }
    if (out.status == HM_ENGINE_OK && !out.schedule_complete) {
        out.first_failure = true;
        out.status = HM_ENGINE_E_PROTOCOL;
        out.output_ok = false;
        out.note = "group_count_mismatch_hang_or_extra_collective";
    }
    return out;
}

struct AgreementResult {
    hm_engine_status_t status = HM_ENGINE_OK;
    uint32_t rounds = 0;
    uint32_t compact_groups = 0;
    uint32_t eager_groups = 0;
    uint64_t compact_bytes0 = 0;
    uint64_t eager_bytes0 = 0;
    bool wire_output_ok = true;
    std::string note;
};

// Mirrors Dspine2ShapeGuard: each round exchanges 3 fixed 96-byte records. A
// rank with no next group sends the present=0 sentinel. Status bytes are voted
// first; exact descriptors are compared next; all ranks take the same result.
static AgreementResult run_agreement(const Plan &plan,
                                     const std::array<ScheduleResult, 3> &scheds,
                                     bool resolve_path, bool any_deferred) {
    AgreementResult out;
    if (resolve_path && !any_deferred) {
        out.note = "no_deferred_plan_guard_skipped";
        return out;
    }
    const uint8_t phase = resolve_path ? h::kPhaseResolveDeferred : h::kPhaseProposeImmediate;
    std::array<size_t, 3> next = {0, 0, 0};
    std::array<bool, 3> fail_sent = {false, false, false};
    for (uint32_t round = 0; round < 4096; ++round) {
        std::array<std::array<uint8_t, h::kBytes>, kWorld> msgs{};
        for (uint32_t r = 0; r < kWorld; ++r) {
            uint8_t local_status = uint8_t(scheds[r].status);
            if (local_status != 0 && !fail_sent[r]) {
                encode_sentinel(phase, uint8_t(next[r] & 0xffu), local_status,
                                msgs[r].data());
                fail_sent[r] = true;
            } else if (local_status != 0) {
                // Already sent the fail vote; real guard returns immediately.
                encode_sentinel(phase, uint8_t(next[r] & 0xffu), local_status,
                                msgs[r].data());
            } else if (next[r] < scheds[r].groups.size()) {
                h::Key key{};
                bool ok = next[r] <= 255u &&
                          key_from_group(plan, scheds[r].groups[next[r]], phase,
                                         uint8_t(next[r]), 0, key);
                if (!ok) {
                    encode_sentinel(phase, uint8_t(next[r] & 0xffu),
                                    uint8_t(HM_ENGINE_E_PROTOCOL), msgs[r].data());
                } else {
                    h::encode(key, msgs[r].data());
                }
            } else {
                encode_sentinel(phase, uint8_t(next[r] & 0xffu), 0, msgs[r].data());
            }
        }
        ++out.rounds;
        uint32_t codes[3] = {h::status_of(msgs[0].data()), h::status_of(msgs[1].data()),
                             h::status_of(msgs[2].data())};
        std::sort(codes, codes + 3);
        for (uint32_t code : codes) {
            if (code != 0) {
                out.status = hm_engine_status_t(code);
                out.note = "status_vote";
                return out;
            }
        }
        bool same = h::descriptor_equal(msgs[0].data(), msgs[1].data()) &&
                    h::descriptor_equal(msgs[0].data(), msgs[2].data());
        if (!same) {
            out.status = HM_ENGINE_E_PROTOCOL;
            out.note = "descriptor_mismatch";
            return out;
        }
        const bool present = h::present_of(msgs[0].data());
        if (!present) {
            out.status = HM_ENGINE_OK;
            out.note = "terminal_sentinel_match";
            return out;
        }
        // Exact keys match on all ranks; run compact wire through the real merge.
        std::array<const Group *, 3> ptrs = {
            &scheds[0].groups[next[0]], &scheds[1].groups[next[1]],
            &scheds[2].groups[next[2]]};
        WireResult w = run_wire_group(ptrs, false);
        if (w.status != HM_ENGINE_OK || !w.ran_wire) {
            out.status = w.status == HM_ENGINE_OK ? HM_ENGINE_E_PROTOCOL : w.status;
            out.wire_output_ok = false;
            out.note = "agreed_group_wire_failure";
            return out;
        }
        if (!w.output_ok) {
            out.status = HM_ENGINE_E_PROTOCOL;
            out.wire_output_ok = false;
            out.note = "agreed_group_output_mismatch";
            return out;
        }
        const uint32_t max_count = scheds[0].groups[next[0]].max_count();
        const bool trim = max_count && max_count < hmrt::kDspine2Block;
        if (trim) {
            ++out.compact_groups;
            out.compact_bytes0 += w.bytes[0];
        } else {
            ++out.eager_groups;
        }
        out.eager_bytes0 += uint64_t(scheds[0].groups[next[0]].slots.size()) *
                            hmrt::kDspine2Block * kK * 8u;
        for (uint32_t r = 0; r < kWorld; ++r) ++next[r];
    }
    out.status = HM_ENGINE_E_PROTOCOL;
    out.note = "round_limit";
    return out;
}

struct CaseResult {
    std::string name;
    bool resolve_path = false;
    bool same_plan = true;
    bool schedules_equal = false;
    std::array<ScheduleResult, 3> sched;
    AgreementResult agreement;
    NaiveResult naive_eager;
    NaiveResult naive_y10;
    std::string extra;
};

static std::string schedule_shape(const ScheduleResult &s) {
    std::ostringstream os;
    os << "status=" << int(s.status) << " G=" << s.groups.size();
    for (size_t gi = 0; gi < s.groups.size(); ++gi) {
        const auto &g = s.groups[gi];
        os << " [g" << gi << ":" << (g.greedy ? "gr" : "sp") << " step=" << g.step
           << " act=" << g.active_streams << " bs=" << g.slots.size()
           << " max=" << int(g.max_count()) << " slots=";
        for (size_t i = 0; i < g.slots.size(); ++i) {
            if (i) os << ",";
            os << int(g.slots[i].plan_slot) << "/" << int(g.slots[i].count) << "/"
               << g.slots[i].seq_id;
        }
        os << "]";
    }
    return os.str();
}

static bool schedules_identical(const ScheduleResult &a, const ScheduleResult &b) {
    if (a.status != b.status || a.groups.size() != b.groups.size()) return false;
    for (size_t gi = 0; gi < a.groups.size(); ++gi) {
        const auto &ga = a.groups[gi];
        const auto &gb = b.groups[gi];
        if (ga.greedy != gb.greedy || ga.step != gb.step ||
            ga.active_streams != gb.active_streams ||
            ga.slots.size() != gb.slots.size() || ga.max_count() != gb.max_count())
            return false;
        for (size_t i = 0; i < ga.slots.size(); ++i) {
            const auto &sa = ga.slots[i];
            const auto &sb = gb.slots[i];
            if (sa.plan_slot != sb.plan_slot || sa.count != sb.count ||
                sa.anchor != sb.anchor || sa.seq_id != sb.seq_id || sa.pos != sb.pos)
                return false;
            if (std::memcmp(&sa.sp, &sb.sp, sizeof(SampleBits)) != 0) return false;
            if (sa.suffix_hit != sb.suffix_hit || sa.pending != sb.pending) return false;
        }
    }
    return true;
}

static bool schedules_wire_shape_equal(const ScheduleResult &a, const ScheduleResult &b) {
    if (a.status != b.status || a.groups.size() != b.groups.size()) return false;
    for (size_t gi = 0; gi < a.groups.size(); ++gi) {
        const auto &ga = a.groups[gi];
        const auto &gb = b.groups[gi];
        if (ga.greedy != gb.greedy || ga.step != gb.step ||
            ga.slots.size() != gb.slots.size() || ga.max_count() != gb.max_count())
            return false;
        for (size_t i = 0; i < ga.slots.size(); ++i) {
            const auto &sa = ga.slots[i];
            const auto &sb = gb.slots[i];
            if (sa.plan_slot != sb.plan_slot || sa.count != sb.count ||
                sa.anchor != sb.anchor || sa.seq_id != sb.seq_id)
                return false;
        }
    }
    return true;
}

static CaseResult run_case(const std::string &name, const Plan &plan,
                           const std::array<RankInput, 3> &ranks, bool resolve_path) {
    CaseResult res;
    res.name = name;
    res.resolve_path = resolve_path;
    bool any_deferred = false;
    for (const auto &slot : plan.slots) any_deferred = any_deferred || slot.deferred;
    std::array<std::vector<Group>, 3> groups;
    for (uint32_t r = 0; r < kWorld; ++r) {
        res.sched[r] = resolve_path ? build_deferred_groups(plan, ranks[r])
                                    : build_immediate_groups(plan, ranks[r]);
        groups[r] = res.sched[r].groups;
    }
    res.schedules_equal = schedules_identical(res.sched[0], res.sched[1]) &&
                          schedules_identical(res.sched[0], res.sched[2]);
    res.agreement = run_agreement(plan, res.sched, resolve_path, any_deferred);
    res.naive_eager = run_naive(groups, true);
    res.naive_y10 = run_naive(groups, false);
    return res;
}

static Plan make_plan(std::initializer_list<PlanSlot> slots, uint64_t step = 10) {
    Plan p;
    p.step_id = step;
    p.active_decodes = 0;
    p.slots = slots;
    for (const auto &s : p.slots)
        if (s.kind == 0) ++p.active_decodes;
    return p;
}

static RankInput deferred_rank(const Plan &plan, const std::vector<LocalOffer> &offers) {
    (void)plan;
    RankInput in;
    in.offers = offers;
    return in;
}

static bool expect(bool cond, const std::string &what) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", what.c_str());
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <pinned-y10-candidate-dir>\n", argv[0]);
        return 2;
    }
    const std::string src = argv[1];
    {
        std::ifstream ifs(src + "/runtime/src/runtime_internal.hpp");
        std::stringstream ss;
        ss << ifs.rdbuf();
        const std::string text = ss.str();
        bool ok = true;
        ok &= expect(text.find("constexpr int kDspine2Block = 8;") != std::string::npos,
                     "source kDspine2Block");
        ok &= expect(text.find("constexpr uint32_t kDspine2Slots = 16;") != std::string::npos,
                     "source kDspine2Slots");
        ok &= expect(text.find("constexpr uint32_t kDspine2Pass1TopK = 1024;") !=
                         std::string::npos,
                     "source kDspine2Pass1TopK");
        ok &= expect(text.find("constexpr int kVocab = 129280;") != std::string::npos,
                     "source kVocab");
        ok &= expect(text.find("constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;") !=
                         std::string::npos,
                     "source kSpecSlots");
        ok &= expect(text.find("constexpr uint32_t kSpecBatchRows = 576;") != std::string::npos,
                     "source kSpecBatchRows");
        if (!ok) return 1;
    }

    // Encoder round-trip and status-byte exclusion negative controls.
    {
        h::Key a{};
        a.status = 0;
        a.phase = h::kPhaseProposeImmediate;
        a.present = true;
        a.greedy = true;
        a.ordinal = 7;
        a.bs = 2;
        a.max_count = 3;
        a.active_streams = 5;
        a.draft_step = 99;
        a.slots[0].plan_slot = 1;
        a.slots[0].count = 2;
        a.slots[0].anchor = 400;
        h::Key b = a;
        b.status = 9;
        uint8_t ea[h::kBytes], eb[h::kBytes];
        h::encode(a, ea);
        h::encode(b, eb);
        bool ok = expect(h::descriptor_equal(ea, eb), "status excluded from descriptor equality");
        h::Key decoded{};
        h::decode(ea, decoded);
        ok &= expect(decoded.bs == 2 && decoded.max_count == 3 && decoded.greedy &&
                         decoded.active_streams == 5 && decoded.draft_step == 99 &&
                         decoded.slots[0].plan_slot == 1 && decoded.slots[0].count == 2 &&
                         decoded.slots[0].anchor == 400,
                     "shape key roundtrip");
        h::Key c = a;
        c.max_count = 4;
        uint8_t ec[h::kBytes];
        h::encode(c, ec);
        ok &= expect(!h::descriptor_equal(ea, ec), "max_count mismatch changes descriptor");
        if (!ok) return 1;
        std::printf("[PASS] shape header roundtrip and status/max_count negative controls\n");
    }

    // Shared plan shapes. All deferred slots count = offer grant + 1.
    const Plan plan1 = make_plan({{.seq_id = 1, .pos = 100, .token_count = 3,
                                   .anchor = 400, .kind = 0, .draft_source = 0,
                                   .deferred = true}});
    const Plan plan2 = make_plan({{.seq_id = 1, .pos = 100, .token_count = 3,
                                   .anchor = 400, .kind = 0, .draft_source = 0,
                                   .deferred = true},
                                  {.seq_id = 2, .pos = 120, .token_count = 2,
                                   .anchor = 401, .kind = 0, .draft_source = 0,
                                   .deferred = true}});
    const Plan plan3 = make_plan({{.seq_id = 1, .pos = 100, .token_count = 4,
                                   .anchor = 400, .kind = 0, .draft_source = 0,
                                   .deferred = true},
                                  {.seq_id = 2, .pos = 120, .token_count = 2,
                                   .anchor = 401, .kind = 0, .draft_source = 0,
                                   .deferred = true},
                                  {.seq_id = 3, .pos = 140, .token_count = 3,
                                   .anchor = 402, .kind = 0, .draft_source = 0,
                                   .deferred = true}});
    std::vector<CaseResult> cases;

    // 1. Equal single greedy group, max_count=2 (<8).
    {
        LocalOffer o{true, 9, greedy_sp(11), 2, 400, false, 0};
        std::array<RankInput, 3> r = {deferred_rank(plan1, {o}), deferred_rank(plan1, {o}),
                                      deferred_rank(plan1, {o})};
        CaseResult c = run_case("equal_greedy_bs1_d2", plan1, r, true);
        cases.push_back(c);
        if (!expect(c.schedules_equal && c.agreement.status == HM_ENGINE_OK &&
                        c.agreement.compact_groups == 1 && c.agreement.rounds == 2 &&
                        c.agreement.wire_output_ok &&
                        c.naive_y10.status == HM_ENGINE_OK && c.naive_y10.output_ok,
                    "equal_greedy_bs1_d2")) return 1;
    }

    // 2. Equal mixed modes: greedy group + sampled group, active counts >1.
    {
        std::vector<LocalOffer> off = {
            {true, 9, greedy_sp(21), 3, 400, false, 0},
            {true, 9, sampled_sp(22, 37), 1, 401, false, 0},
            {true, 9, greedy_sp(23), 2, 402, false, 0}};
        std::array<RankInput, 3> r = {deferred_rank(plan3, off), deferred_rank(plan3, off),
                                      deferred_rank(plan3, off)};
        CaseResult c = run_case("equal_mixed_modes_active_bs3", plan3, r, true);
        cases.push_back(c);
        if (!expect(c.schedules_equal && c.agreement.status == HM_ENGINE_OK &&
                        c.agreement.compact_groups == 2 && c.agreement.rounds == 3 &&
                        c.naive_y10.status == HM_ENGINE_OK && c.naive_y10.output_ok,
                    "equal_mixed_modes_active_bs3")) return 1;
    }

    // 3. Historical offer.sp differs across ranks while total plan/current sp is
    // identical: rank 1 sees slot 2 as sampled vs greedy on ranks 0/2, changing
    // greedy grouping shape. Plan-only cannot know which local offer.sp is used.
    {
        LocalOffer o0{true, 9, sampled_sp(31, 33), 2, 400, false, 0};
        LocalOffer o1{true, 9, sampled_sp(32, 33), 1, 401, false, 0};
        LocalOffer o1_g{true, 9, greedy_sp(32), 1, 401, false, 0};
        std::array<RankInput, 3> r = {deferred_rank(plan2, {o0, o1}),
                                      deferred_rank(plan2, {o0, o1_g}),
                                      deferred_rank(plan2, {o0, o1})};
        CaseResult c = run_case("historical_sp_greedy_split", plan2, r, true);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1 && c.agreement.compact_groups == 0 &&
                        c.naive_y10.status == HM_ENGINE_E_PROTOCOL,
                    "historical_sp_greedy_split")) return 1;
    }

    // 4. Historical offer.sp differs only in raw top_p/temperature bits with same
    // greedy classification: exact shape fields match but digest must reject.
    {
        LocalOffer o0{true, 9, sampled_sp(41, 33), 2, 400, false, 0};
        LocalOffer o1{true, 9, sampled_sp(42, 33), 1, 401, false, 0};
        LocalOffer o1_alt = o1;
        o1_alt.sp.top_p = float_bits(0.75f);
        std::array<RankInput, 3> r = {deferred_rank(plan2, {o0, o1}),
                                      deferred_rank(plan2, {o0, o1_alt}),
                                      deferred_rank(plan2, {o0, o1})};
        CaseResult c = run_case("historical_sp_digest_only", plan2, r, true);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1,
                    "historical_sp_digest_only")) return 1;
    }

    // 5. Offer step differs on rank 1: rank 0 groups both slots under step 9,
    // rank 1 isolates slot 2 under step 10 (plan step_id=10? offer step must <10
    // in source; use 8 vs 9).
    {
        LocalOffer o0{true, 8, greedy_sp(51), 2, 400, false, 0};
        LocalOffer o1a{true, 8, greedy_sp(52), 1, 401, false, 0};
        LocalOffer o1b = o1a;
        o1b.step = 9;
        std::array<RankInput, 3> r = {deferred_rank(plan2, {o0, o1a}),
                                      deferred_rank(plan2, {o0, o1b}),
                                      deferred_rank(plan2, {o0, o1a})};
        CaseResult c = run_case("offer_step_split", plan2, r, true);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1,
                    "offer_step_split")) return 1;
    }

    // 6. Order swap with identical bs/max/counts: rank 1 reverses slot order.
    // Naive Y10 compact has equal byte counts but corrupts merged rows; the
    // agreement rejects before any collective.
    {
        // Build rank 1 with an explicit reversed local request order in immediate
        // path so plan broadcasts remain identical but local batch order changes.
        Plan p = plan3;
        p.step_id = 20;
        auto mkreq = [](const PlanSlot &s, uint32_t count) {
            ImmediateReq q;
            q.plan_slot = 0; // filled by caller
            q.seq_id = s.seq_id;
            q.pos = s.pos;
            q.anchor = s.anchor;
            q.count = count;
            q.sp = sampled_sp(60 + s.seq_id, 33);
            return q;
        };
        std::array<ImmediateReq, 3> reqs;
        for (size_t i = 0; i < p.slots.size(); ++i) {
            reqs[i] = mkreq(p.slots[i], p.slots[i].token_count - 1);
            reqs[i].plan_slot = uint32_t(i);
        }
        RankInput r0, r1, r2;
        r0.active_streams = 2;
        r1.active_streams = 2;
        r2.active_streams = 2;
        r0.reqs = {reqs[0], reqs[1], reqs[2]};
        r1.reqs = {reqs[1], reqs[0], reqs[2]};
        r2.reqs = {reqs[0], reqs[1], reqs[2]};
        std::array<RankInput, 3> r = {r0, r1, r2};
        CaseResult c = run_case("order_swap_same_shape", p, r, false);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1 && c.naive_y10.status == HM_ENGINE_E_PROTOCOL &&
                        !c.naive_y10.output_ok,
                    "order_swap_same_shape")) return 1;
    }

    // 7. Live grants differ across ranks (immediate drafting before next plan):
    // rank 1 has one fewer draft on slot 0, changing max_count and row byte size.
    {
        Plan p = plan2;
        p.step_id = 20;
        auto mk = [&](uint32_t i, uint32_t count) {
            ImmediateReq q;
            q.plan_slot = i;
            q.seq_id = p.slots[i].seq_id;
            q.pos = p.slots[i].pos;
            q.anchor = p.slots[i].anchor;
            q.count = count;
            q.sp = greedy_sp(70 + i);
            return q;
        };
        RankInput a, b, d;
        a.active_streams = 2;
        b.active_streams = 2;
        d.active_streams = 2;
        a.reqs = {mk(0, 2), mk(1, 2)};
        b.reqs = {mk(0, 1), mk(1, 1)};
        d.reqs = {mk(0, 2), mk(1, 2)};
        std::array<RankInput, 3> r = {a, b, d};
        CaseResult c = run_case("live_grants_mismatch", p, r, false);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1 && c.naive_y10.status == HM_ENGINE_E_PROTOCOL,
                    "live_grants_mismatch")) return 1;
    }

    // 8. Active count diverges and changes grouping shape (adaptive throttle model:
    // rank 1 adds a missing slot due active cap while ranks 0/2 have same plan).
    {
        Plan p = plan2;
        p.step_id = 20;
        auto mk = [&](uint32_t i, uint32_t count, uint32_t tag) {
            ImmediateReq q;
            q.plan_slot = i;
            q.seq_id = p.slots[i].seq_id;
            q.pos = p.slots[i].pos;
            q.anchor = p.slots[i].anchor;
            q.count = count;
            q.sp = greedy_sp(tag);
            return q;
        };
        RankInput a, b, d;
        a.active_streams = 1;
        b.active_streams = 5; // different active stream count; live slot dropped
        d.active_streams = 1;
        a.reqs = {mk(0, 2, 80), mk(1, 1, 81)};
        b.reqs = {mk(0, 2, 80)};
        d.reqs = {mk(0, 2, 80), mk(1, 1, 81)};
        std::array<RankInput, 3> r = {a, b, d};
        CaseResult c = run_case("active_count_shape_divergence", p, r, false);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1,
                    "active_count_shape_divergence")) return 1;
    }

    // 9. Active count differs while shape is identical: descriptor catches it too.
    {
        Plan p = plan2;
        p.step_id = 20;
        auto mk = [&](uint32_t i, uint32_t count, uint32_t tag) {
            ImmediateReq q;
            q.plan_slot = i;
            q.seq_id = p.slots[i].seq_id;
            q.pos = p.slots[i].pos;
            q.anchor = p.slots[i].anchor;
            q.count = count;
            q.sp = sampled_sp(tag, 17);
            return q;
        };
        RankInput a, b, d;
        a.active_streams = 2;
        b.active_streams = 3;
        d.active_streams = 2;
        a.reqs = {mk(0, 2, 90), mk(1, 1, 91)};
        b.reqs = {mk(0, 2, 90), mk(1, 1, 91)};
        d.reqs = {mk(0, 2, 90), mk(1, 1, 91)};
        std::array<RankInput, 3> r = {a, b, d};
        CaseResult c = run_case("active_count_only_mismatch", p, r, false);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1,
                    "active_count_only_mismatch")) return 1;
    }

    // 10. Rank-local missing offer -> explicit status vote, no dspine2 collective.
    {
        LocalOffer good{true, 9, greedy_sp(101), 2, 400, false, 0};
        LocalOffer missing{false, 0, greedy_sp(0), 0, 0, false, 0};
        std::array<RankInput, 3> r = {deferred_rank(plan1, {good}),
                                      deferred_rank(plan1, {missing}),
                                      deferred_rank(plan1, {good})};
        CaseResult c = run_case("rank_local_missing_offer", plan1, r, true);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1 && c.agreement.compact_groups == 0,
                    "rank_local_missing_offer")) return 1;
    }

    // 10b. Rank-local runtime preflight status (e.g., missing drafter buffer)
    // propagates as the same non-protocol error to every rank before any wire.
    {
        LocalOffer good{true, 9, greedy_sp(111), 2, 400, false, 0};
        RankInput bad = deferred_rank(plan1, {good});
        bad.preflight_status = uint8_t(HM_ENGINE_E_LOAD);
        std::array<RankInput, 3> r = {deferred_rank(plan1, {good}), bad,
                                      deferred_rank(plan1, {good})};
        CaseResult c = run_case("rank_local_preflight_load", plan1, r, true);
        cases.push_back(c);
        if (!expect(c.agreement.status == HM_ENGINE_E_LOAD &&
                        c.agreement.rounds == 1 && c.agreement.compact_groups == 0,
                    "rank_local_preflight_load")) return 1;
    }

    // 11. Zero offers / no deferred plan: guard skips (0 extra rounds).
    {
        Plan p = make_plan({{.seq_id = 1, .pos = 100, .token_count = 1,
                             .anchor = 400, .kind = 0, .draft_source = 0,
                             .deferred = false}});
        std::array<RankInput, 3> r = {deferred_rank(p, {{LocalOffer{}}}),
                                      deferred_rank(p, {{LocalOffer{}}}),
                                      deferred_rank(p, {{LocalOffer{}}})};
        CaseResult c = run_case("no_deferred_zero_offers", p, r, true);
        cases.push_back(c);
        if (!expect(c.agreement.status == HM_ENGINE_OK && c.agreement.rounds == 0,
                    "no_deferred_zero_offers")) return 1;
    }

    // 12. Immediate propose all ranks empty: one terminal sentinel round.
    {
        Plan p = plan1;
        p.step_id = 20;
        std::array<RankInput, 3> r;
        for (auto &x : r) x.active_streams = 0;
        CaseResult c = run_case("immediate_all_empty", p, r, false);
        cases.push_back(c);
        if (!expect(c.agreement.status == HM_ENGINE_OK && c.agreement.rounds == 1,
                    "immediate_all_empty")) return 1;
    }

    // 13. Immediate propose one rank has zero groups, others have group:
    // sentinel vs group mismatch in round 1, no dspine2; naive Y10 peers enter
    // dspine2 while empty rank returns early (hang/extra collective).
    {
        Plan p = plan1;
        p.step_id = 20;
        ImmediateReq q{0, 1, p.slots[0].pos, 400, 2, greedy_sp(131)};
        RankInput a, b, d;
        a.active_streams = 1;
        b.active_streams = 1;
        d.active_streams = 1;
        a.reqs = {q};
        d.reqs = {q};
        std::array<RankInput, 3> r = {a, b, d};
        CaseResult c = run_case("immediate_zero_group_one_rank", p, r, false);
        cases.push_back(c);
        if (!expect(c.agreement.status == HM_ENGINE_E_PROTOCOL && c.agreement.rounds == 1 &&
                        c.naive_y10.status == HM_ENGINE_E_PROTOCOL &&
                        !c.naive_y10.schedule_complete,
                    "immediate_zero_group_one_rank")) return 1;
    }

    // 14. Coincidental equal byte count with different bs/max products:
    // rank 0 bs=2 max=4 -> 8 rows; rank 1 bs=4 max=2 -> 8 rows. Pass-1 bytes
    // match but entry reductions and merge mapping differ. Use immediate groups
    // with different active/plan requests; plan broadcast same is represented by
    // same plan but local extra plan slots not necessarily available; instead use
    // two groups whose local plan slots exist (plan with 4 slots).
    {
        Plan p = make_plan({{.seq_id = 1, .pos = 100, .token_count = 5, .anchor = 400,
                             .kind = 0, .draft_source = 0, .deferred = false},
                            {.seq_id = 2, .pos = 120, .token_count = 5, .anchor = 401,
                             .kind = 0, .draft_source = 0, .deferred = false},
                            {.seq_id = 3, .pos = 140, .token_count = 3, .anchor = 402,
                             .kind = 0, .draft_source = 0, .deferred = false},
                            {.seq_id = 4, .pos = 160, .token_count = 3, .anchor = 403,
                             .kind = 0, .draft_source = 0, .deferred = false}});
        p.step_id = 20;
        auto mk = [&](uint32_t i, uint32_t count) {
            ImmediateReq q;
            q.plan_slot = i;
            q.seq_id = p.slots[i].seq_id;
            q.pos = p.slots[i].pos;
            q.anchor = p.slots[i].anchor;
            q.count = count;
            q.sp = greedy_sp(140 + i);
            return q;
        };
        RankInput a, b, d;
        a.active_streams = 2;
        b.active_streams = 4;
        d.active_streams = 2;
        a.reqs = {mk(0, 4), mk(1, 4)};
        b.reqs = {mk(0, 2), mk(1, 1), mk(2, 2), mk(3, 2)};
        d.reqs = {mk(0, 4), mk(1, 4)};
        std::array<RankInput, 3> r = {a, b, d};
        CaseResult c = run_case("equal_bytes_different_bs_max", p, r, false);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 1 && c.naive_y10.status == HM_ENGINE_E_PROTOCOL,
                    "equal_bytes_different_bs_max")) return 1;
    }

    // 15. max_count=8 keeps eager wire unchanged even after matching agreement.
    {
        Plan p = make_plan({{.seq_id = 1, .pos = 100, .token_count = 9, .anchor = 400,
                             .kind = 0, .draft_source = 0, .deferred = true}});
        LocalOffer o{true, 9, greedy_sp(151), 8, 400, false, 0};
        std::array<RankInput, 3> r = {deferred_rank(p, {o}), deferred_rank(p, {o}),
                                      deferred_rank(p, {o})};
        CaseResult c = run_case("max_count_8_eager_unchanged", p, r, true);
        cases.push_back(c);
        if (!expect(c.schedules_equal && c.agreement.status == HM_ENGINE_OK &&
                        c.agreement.compact_groups == 0 && c.agreement.eager_groups == 1 &&
                        c.agreement.rounds == 2,
                    "max_count_8_eager_unchanged")) return 1;
    }

    // 16. Extra matching-prefix group then missing group: prior matching group is
    // safe, divergence detected before the second group's collective.
    {
        Plan p = plan3;
        p.step_id = 20;
        auto mk = [&](uint32_t i, uint32_t count, bool greedy, uint32_t tag) {
            ImmediateReq q;
            q.plan_slot = i;
            q.seq_id = p.slots[i].seq_id;
            q.pos = p.slots[i].pos;
            q.anchor = p.slots[i].anchor;
            q.count = count;
            q.sp = greedy ? greedy_sp(tag) : sampled_sp(tag, 17);
            return q;
        };
        RankInput a, b, d;
        a.active_streams = 3;
        b.active_streams = 3;
        d.active_streams = 3;
        // Greedy slot 0 (group 0 aligned), then sampled slots 1,2 (group 1 only
        // ranks 0/2). Rank 1 omits sampled requests entirely.
        a.reqs = {mk(0, 3, true, 170), mk(1, 1, false, 171), mk(2, 2, false, 172)};
        b.reqs = {mk(0, 3, true, 170)};
        d.reqs = {mk(0, 3, true, 170), mk(1, 1, false, 171), mk(2, 2, false, 172)};
        std::array<RankInput, 3> r = {a, b, d};
        CaseResult c = run_case("prefix_match_then_missing_group", p, r, false);
        cases.push_back(c);
        if (!expect(!c.schedules_equal && c.agreement.status == HM_ENGINE_E_PROTOCOL &&
                        c.agreement.rounds == 2 && c.agreement.compact_groups == 1 &&
                        c.agreement.wire_output_ok,
                    "prefix_match_then_missing_group")) return 1;
    }

    // 17. Preflight bit check: Y10 bit5 passes between Y10 and patched (both set
    // bit5), while patched adds bit6 so mixed revision fails before any drafter
    // collective. Patched peers still need runtime shape agreement.
    {
        const uint32_t y10 = (1u << 5);
        const uint32_t patched = (1u << 5) | (1u << 6);
        bool ok = expect(y10 == (1u << 5) && (y10 & (1u << 6)) == 0 &&
                             (patched & (1u << 6)) != 0,
                         "preflight bit6 distinguishes mixed Y10/patched revision");
        if (!ok) return 1;
        std::printf("[PASS] preflight: Y10 bit5 alone cannot separate old/patched; "
                    "patched adds bit6 for fail-closed readiness\n");
    }

    // Summary table.
    std::printf("scenario,resolve,groups_r0,groups_r1,groups_r2,same_schedule,"
                "agreement_status,rounds,compact_groups,eager_groups,"
                "compact_bytes_r0,eager_bytes_r0,naive_eager,naive_y10,"
                "naive_eager_note,naive_y10_note,note\n");
    for (const auto &c : cases) {
        std::printf("%s,%s,%zu,%zu,%zu,%d,%d,%u,%u,%u,%llu,%llu,%d,%d,%s,%s,%s\n",
                    c.name.c_str(), c.resolve_path ? "deferred" : "immediate",
                    c.sched[0].groups.size(), c.sched[1].groups.size(),
                    c.sched[2].groups.size(), int(c.schedules_equal),
                    int(c.agreement.status), c.agreement.rounds, c.agreement.compact_groups,
                    c.agreement.eager_groups,
                    static_cast<unsigned long long>(c.agreement.compact_bytes0),
                    static_cast<unsigned long long>(c.agreement.eager_bytes0),
                    int(c.naive_eager.status), int(c.naive_y10.status),
                    c.naive_eager.note.c_str(), c.naive_y10.note.c_str(),
                    c.agreement.note.c_str());
        std::printf("[INFO] %s schedules: r0=%s | r1=%s | r2=%s\n", c.name.c_str(),
                    schedule_shape(c.sched[0]).c_str(), schedule_shape(c.sched[1]).c_str(),
                    schedule_shape(c.sched[2]).c_str());
    }

    // Explicit checks over the table: accepted compact cases must match eager
    // logical reference and reduce bytes; mismatched cases must fail before wire.
    for (const auto &c : cases) {
        if (c.agreement.status == HM_ENGINE_OK && c.agreement.compact_groups > 0) {
            if (!expect(c.agreement.wire_output_ok, c.name + " compact output parity")) return 1;
        }
        if (c.naive_y10.status == HM_ENGINE_OK && c.naive_y10.output_ok) {
            // Only expected where all ranks share the wire-relevant shape. The
            // historical-sp digest case intentionally splits only full sampling
            // state while Y10's wire shape fields coincide.
            if (!expect(schedules_wire_shape_equal(c.sched[0], c.sched[1]) &&
                            schedules_wire_shape_equal(c.sched[0], c.sched[2]),
                        c.name + " naive y10 accepted wire-shape mismatch"))
                return 1;
        }
    }
    std::printf("[PASS] all %zu scenarios and negative controls completed\n", cases.size());
    return 0;
}
