// D277 exact executable partitioner interface for coordinator A.
// Host-only interface/cost model; no runtime enablement or hardware claim.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace hm::partition {

// Source-grounded V limits (runtime_internal.hpp / forward.cpp / attention.hip).
inline constexpr uint32_t kWorld = 3;
inline constexpr uint32_t kTreeMaxRows = 16;
inline constexpr uint32_t kCyclicMaxRows = 18;
inline constexpr uint32_t kMaxBatchLogitsRows = 20;
inline constexpr uint32_t kLocalDecisions = 6;
inline constexpr uint32_t kInlineBytes = 96;
inline constexpr uint32_t kDecisionBytes = 8;
inline constexpr uint32_t kSpecBatchRows = 576;
inline constexpr uint32_t kSpecSlots = 256;
inline constexpr uint32_t kLayers = 40;
inline constexpr uint32_t kAttnLaunchesPerLayer = 3; // D229 minimum fused verify bank
inline constexpr uint32_t kTreeExtraLaunchPerLayer = 1;
inline constexpr uint32_t kRowMetaCopies = 5; // pos/token/kind/erow/valid H2D
inline constexpr uint32_t kTreeMaskCopies = 1;

enum class Strategy : uint8_t {
    SharedTree = 0,
    IndependentTree = 1,
    SegmentedSharedTrunk = 2,
    SegmentedBranchInclusive = 3,
    Serial = 4,
    Linear = 5,
    TwoChoice = 6,
};

inline const char* strategy_name(Strategy s) {
    switch (s) {
        case Strategy::SharedTree: return "fork_shared";
        case Strategy::IndependentTree: return "fork_independent";
        case Strategy::SegmentedSharedTrunk: return "fork_seg_shared_trunk";
        case Strategy::SegmentedBranchInclusive: return "fork_seg_branch_inclusive";
        case Strategy::Serial: return "serial";
        case Strategy::Linear: return "linear";
        case Strategy::TwoChoice: return "two_choice";
    }
    return "?";
}

enum class Status : uint8_t {
    Legal = 0,
    RejectStaleState = 1,
    RejectIllegalShape = 2,
    RejectOwnerRank = 3,
    RejectPosition = 4,
    RejectDominated = 5,
    RejectMissingAbi = 6,
};

inline const char* status_name(Status s) {
    switch (s) {
        case Status::Legal: return "LEGAL";
        case Status::RejectStaleState: return "REJECT_STALE_STATE";
        case Status::RejectIllegalShape: return "REJECT_ILLEGAL_SHAPE";
        case Status::RejectOwnerRank: return "REJECT_OWNER_RANK";
        case Status::RejectPosition: return "REJECT_POSITION";
        case Status::RejectDominated: return "REJECT_DOMINATED";
        case Status::RejectMissingAbi: return "REJECT_MISSING_ABI";
    }
    return "?";
}

struct TreeRowSpec {
    uint32_t row = 0;
    uint32_t user = 0;
    uint32_t abs_pos = 0;
    uint32_t token = 0;
    uint32_t parent = UINT32_MAX;
    uint16_t depth = 0;
    uint16_t mask = 0;
    uint8_t owner_rank = 0;
    uint8_t branch = 0;
    uint8_t kind = 0; // 0 U2/trunk, 1 fork, 2 leaf
};

struct UserPlan {
    uint32_t user = 0;
    uint32_t p0 = 0;
    std::vector<TreeRowSpec> rows;             // canonical BFS row order 0..R-1
    std::vector<uint32_t> trunk_path;          // root..fork row indices
    std::array<std::vector<uint32_t>, 2> branch_paths; // root..leaf row indices
    std::array<std::vector<uint32_t>, 2> branch_cont;  // after-fork row indices
    uint32_t fork_row = 0;
    uint32_t fork_depth = 0;
};

struct GroupRequest {
    uint32_t users = 1;
    std::vector<UserPlan> plans;
    uint64_t step_id = 0;
    uint64_t expected_step_id = 0;
    bool explicit_owner_rank_abi = false; // D265 TreeRowMeta.rank wired into exchange
    bool allow_tree_extra_launch = false;
};

struct CallRow {
    uint32_t user = 0;
    uint32_t slot = 0;
    uint32_t row = 0;
    uint32_t abs_pos = 0;
    uint32_t token = 0;
    uint32_t local_index = 0; // index within its run in this call
    uint8_t owner_rank = 0;
    uint8_t implicit_owner = 0;
    uint8_t branch = 0;
    uint8_t kind = 0;
    uint16_t depth = 0;
    uint16_t mask = 0;
};

struct RunSpan {
    uint32_t user = 0;
    uint32_t slot = 0;
    uint32_t begin = 0;
    uint32_t count = 0;
    uint32_t p0 = 0;
};

struct CallPlan {
    Strategy strategy = Strategy::IndependentTree;
    uint32_t call_index = 0;
    int32_t depends_on = -1;
    uint32_t branch_tag = 0; // 0=A/trunk? 0 branch A, 1 branch B, 2 trunk
    bool tree_plan = false;
    std::vector<CallRow> rows;
    std::vector<RunSpan> runs;
    uint32_t m = 0;
    uint32_t tree_rows = 0;
    uint32_t max_run_rows = 0;
    uint32_t exchange_passes = 0;
    uint32_t gather_passes = 0;
    uint32_t idle_rank_slots = 0;
    uint32_t staging_launches = 0;
    uint32_t attention_launches = 0;
    uint32_t tree_extra_launches = 0;
    bool ownership_preserved = true;
    bool positions_preserved = true;
    bool needs_missing_owner_abi = false;
    bool needs_missing_tree_abi = false;
};

struct CostVector {
    uint64_t physical_passes = 0;
    uint64_t scheduled_rows = 0;
    uint64_t visited_rows = 0;
    uint64_t attention_launches = 0;
    uint64_t staging_launches = 0;
    uint64_t exchange_passes = 0;
    uint64_t gather_passes = 0;
    uint64_t idle_rank_slots = 0;
    uint64_t state_launches = 0;
    uint64_t state_moved_bytes = 0;
    uint64_t delivered_tokens = 0;
    uint64_t parent_row_repeats = 0;
    uint64_t aborted_rows = 0;
};

struct PartitionDecision {
    Status status = Status::Legal;
    std::string reason;
    Strategy strategy = Strategy::IndependentTree;
    std::vector<CallPlan> calls;
    CostVector cost;
    bool ownership_preserved = true;
    bool positions_preserved = true;
    bool needs_missing_owner_abi = false;
    bool needs_missing_tree_abi = false;
};

inline const UserPlan* find_plan(const GroupRequest& req, uint32_t user) {
    for (const auto& p : req.plans)
        if (p.user == user) return &p;
    return nullptr;
}

inline const TreeRowSpec* find_row(const UserPlan& p, uint32_t row) {
    if (row >= p.rows.size()) return nullptr;
    return &p.rows[row];
}

inline bool mask_is_ancestor_self(const UserPlan& p, const TreeRowSpec& r) {
    uint16_t anc = 0;
    if (r.row < 16u) anc = uint16_t(1u << r.row);
    uint32_t cur = r.parent;
    uint32_t steps = 0;
    while (cur != UINT32_MAX && steps < p.rows.size()) {
        if (cur >= p.rows.size() || cur >= 16u) return false;
        anc = uint16_t(anc | uint16_t(1u << cur));
        cur = p.rows[cur].parent;
        ++steps;
    }
    if (cur != UINT32_MAX) return false;
    return r.mask == anc;
}

inline bool finalize_call(CallPlan& call, const GroupRequest& req, Status& status,
                          std::string& reason) {
    call.m = uint32_t(call.rows.size());
    call.runs.clear();
    call.exchange_passes = 0;
    call.gather_passes = 0;
    call.idle_rank_slots = 0;
    call.max_run_rows = 0;
    call.ownership_preserved = true;
    call.positions_preserved = true;
    call.needs_missing_owner_abi = false;
    call.needs_missing_tree_abi = false;
    if (!call.m || call.m > kSpecBatchRows) {
        status = Status::RejectIllegalShape;
        reason = "rows=" + std::to_string(call.m) + " outside 1..576";
        return false;
    }
    if (req.plans.size() > kSpecSlots) {
        status = Status::RejectIllegalShape;
        reason = "slots=" + std::to_string(req.plans.size()) + " >256";
        return false;
    }
    // Group consecutive rows by user/slot into runs.
    for (uint32_t i = 0; i < call.m;) {
        uint32_t user = call.rows[i].user;
        uint32_t slot = call.rows[i].slot;
        uint32_t j = i + 1;
        while (j < call.m && call.rows[j].user == user && call.rows[j].slot == slot) ++j;
        for (uint32_t q = i; q < j; ++q) {
            if (call.rows[q].user != user || call.rows[q].slot != slot) {
                status = Status::RejectIllegalShape;
                reason = "non-contiguous run rows";
                return false;
            }
        }
        const UserPlan* up = find_plan(req, user);
        if (!up) {
            status = Status::RejectIllegalShape;
            reason = "unknown user";
            return false;
        }
        for (uint32_t q = 0; q < j - i; ++q) {
            CallRow& cr = call.rows[i + q];
            cr.local_index = q;
            cr.implicit_owner = uint8_t(q % kWorld);
        }
        call.runs.push_back({user, slot, i, j - i, up->p0});
        call.max_run_rows = std::max(call.max_run_rows, j - i);
        i = j;
    }
    // Unique slot per call (V valid_spec_batch requires unique seq_id).
    for (uint32_t a = 0; a < call.runs.size(); ++a)
        for (uint32_t b = a + 1; b < call.runs.size(); ++b)
            if (call.runs[a].slot == call.runs[b].slot ||
                call.runs[a].user == call.runs[b].user) {
                status = Status::RejectIllegalShape;
                reason = "duplicate user/slot in one grouped call";
                return false;
            }
    call.tree_rows = call.tree_plan ? call.m : 0u;
    if (call.tree_plan) {
        if (call.m > kTreeMaxRows || call.tree_rows > kTreeMaxRows) {
            status = Status::RejectIllegalShape;
            reason = "attention_m=" + std::to_string(call.m) + " >16";
            return false;
        }
        if (call.runs.size() != 1u) {
            // D265 valid_tree_spec_batch: one active slot only.
            status = Status::RejectIllegalShape;
            reason = "tree ABI requires one active slot (runs=" +
                     std::to_string(call.runs.size()) + ")";
            return false;
        }
    }
    // Per-row position/mask/owner checks against the original D265 plan.
    for (CallRow& cr : call.rows) {
        const UserPlan* up = find_plan(req, cr.user);
        const TreeRowSpec* spec = up ? find_row(*up, cr.row) : nullptr;
        if (!up || !spec) {
            status = Status::RejectIllegalShape;
            reason = "row out of plan";
            return false;
        }
        if (cr.abs_pos != spec->abs_pos) {
            call.positions_preserved = false;
            status = Status::RejectPosition;
            reason = "row " + std::to_string(cr.row) + " abs_pos " +
                     std::to_string(cr.abs_pos) + " != " + std::to_string(spec->abs_pos);
            return false;
        }
        if (call.tree_plan) {
            if (cr.depth != spec->depth || cr.mask != spec->mask ||
                !mask_is_ancestor_self(*up, *spec)) {
                status = Status::RejectIllegalShape;
                reason = "tree mask/depth mismatch row=" + std::to_string(cr.row);
                return false;
            }
            if (cr.abs_pos != up->p0 + cr.depth) {
                call.positions_preserved = false;
                status = Status::RejectPosition;
                reason = "tree abs_pos != p0+depth";
                return false;
            }
        } else {
            // Linear segments must have contiguous positions within each run.
        }
        const uint8_t desired = spec->owner_rank;
        cr.owner_rank = desired;
        if (desired != cr.implicit_owner) {
            if (!req.explicit_owner_rank_abi) {
                call.ownership_preserved = false;
                status = Status::RejectOwnerRank;
                reason = "row " + std::to_string(cr.row) + " owner " +
                         std::to_string(desired) + " != implicit " +
                         std::to_string(cr.implicit_owner);
                return false;
            }
            call.needs_missing_owner_abi = true;
        }
    }
    if (!call.tree_plan) for (const RunSpan& rs : call.runs) {
        if (rs.count < 2) continue;
        const CallRow& first = call.rows[rs.begin];
        for (uint32_t q = 1; q < rs.count; ++q) {
            const CallRow& prev = call.rows[rs.begin + q - 1];
            const CallRow& cur = call.rows[rs.begin + q];
            if (cur.abs_pos != prev.abs_pos + 1u) {
                call.positions_preserved = false;
                status = Status::RejectPosition;
                reason = "non-contiguous linear run abs_pos";
                return false;
            }
        }
        (void)first;
    }
    // V per-run verify loop chunks g=min(want, avail, 20); cyclic only g<=18.
    for (const RunSpan& rs : call.runs) {
        uint32_t remaining = rs.count;
        uint32_t r0 = 0;
        while (remaining > 0) {
            uint32_t g = std::min<uint32_t>({remaining, kMaxBatchLogitsRows, 20u});
            (void)r0;
            if (g <= kCyclicMaxRows) {
                ++call.exchange_passes;
                ++call.gather_passes;
                const uint32_t max_owned = (g + 2u) / 3u;
                if (max_owned > kLocalDecisions || max_owned * kDecisionBytes > kInlineBytes) {
                    status = Status::RejectIllegalShape;
                    reason = "local_dec/inline overflow g=" + std::to_string(g);
                    return false;
                }
                if (req.explicit_owner_rank_abi) {
                    uint32_t owned[3]{};
                    for (uint32_t q = 0; q < g; ++q)
                        ++owned[call.rows[rs.begin + r0 + q].owner_rank % 3u];
                    for (uint32_t r = 0; r < 3; ++r) {
                        if (owned[r] > max_owned || owned[r] > kLocalDecisions) {
                            status = Status::RejectIllegalShape;
                            reason = "explicit owner rank load overflow";
                            return false;
                        }
                        call.idle_rank_slots += max_owned - owned[r];
                    }
                } else {
                    call.idle_rank_slots += 3u * max_owned - g;
                }
            } else {
                ++call.gather_passes; // >18 uses gather path, no cyclic exchange
            }
            r0 += g;
            remaining -= g;
        }
    }
    call.staging_launches = kRowMetaCopies + (call.tree_plan ? kTreeMaskCopies : 0u);
    call.attention_launches = kLayers * kAttnLaunchesPerLayer;
    call.tree_extra_launches =
        (call.tree_plan && req.allow_tree_extra_launch) ? kLayers * kTreeExtraLaunchPerLayer : 0u;
    if (call.tree_plan) call.needs_missing_tree_abi = true;
    status = Status::Legal;
    reason.clear();
    return true;
}

inline void add_call_cost(const CallPlan& c, CostVector& v) {
    ++v.physical_passes;
    v.scheduled_rows += c.m;
    v.attention_launches += c.attention_launches + c.tree_extra_launches;
    v.staging_launches += c.staging_launches;
    v.exchange_passes += c.exchange_passes;
    v.gather_passes += c.gather_passes;
    v.idle_rank_slots += c.idle_rank_slots;
}

inline CallRow make_row(const UserPlan& up, const TreeRowSpec& spec, uint32_t slot) {
    CallRow cr{};
    cr.user = up.user;
    cr.slot = slot;
    cr.row = spec.row;
    cr.abs_pos = spec.abs_pos;
    cr.token = spec.token;
    cr.owner_rank = spec.owner_rank;
    cr.branch = spec.branch;
    cr.kind = spec.kind;
    cr.depth = spec.depth;
    cr.mask = spec.mask;
    return cr;
}

inline PartitionDecision partition(const GroupRequest& req, Strategy strategy) {
    PartitionDecision out;
    out.strategy = strategy;
    if (req.users == 0 || req.plans.size() != req.users) {
        out.status = Status::RejectIllegalShape;
        out.reason = "users/plans mismatch";
        return out;
    }
    if (req.step_id != req.expected_step_id) {
        out.status = Status::RejectStaleState;
        out.reason = "stale step_id " + std::to_string(req.step_id) + " expected " +
                     std::to_string(req.expected_step_id);
        return out;
    }
    auto add = [&](CallPlan&& c) -> bool {
        Status st = Status::Legal;
        std::string why;
        if (!finalize_call(c, req, st, why)) {
            out.status = st;
            out.reason = why;
            out.ownership_preserved &= c.ownership_preserved;
            out.positions_preserved &= c.positions_preserved;
            return false;
        }
        out.ownership_preserved &= c.ownership_preserved;
        out.positions_preserved &= c.positions_preserved;
        out.needs_missing_owner_abi |= c.needs_missing_owner_abi;
        out.needs_missing_tree_abi |= c.needs_missing_tree_abi;
        add_call_cost(c, out.cost);
        out.calls.push_back(std::move(c));
        return true;
    };
    if (strategy == Strategy::SharedTree) {
        CallPlan c;
        c.strategy = strategy;
        c.tree_plan = true;
        c.branch_tag = 2;
        for (uint32_t u = 0; u < req.plans.size(); ++u)
            for (const TreeRowSpec& r : req.plans[u].rows)
                c.rows.push_back(make_row(req.plans[u], r, u));
        add(std::move(c));
        return out;
    }
    if (strategy == Strategy::IndependentTree) {
        for (uint32_t u = 0; u < req.plans.size(); ++u) {
            const UserPlan& up = req.plans[u];
            CallPlan c;
            c.strategy = strategy;
            c.call_index = u;
            c.tree_plan = true;
            c.branch_tag = 2;
            for (const TreeRowSpec& r : up.rows) c.rows.push_back(make_row(up, r, u));
            if (!add(std::move(c))) return out;
        }
        return out;
    }
    if (strategy == Strategy::SegmentedSharedTrunk) {
        // Call 0: trunk group (one run per user), contiguous depths 0..fork_depth.
        {
            CallPlan c;
            c.strategy = strategy;
            c.call_index = 0;
            c.depends_on = -1;
            c.branch_tag = 2;
            for (uint32_t u = 0; u < req.plans.size(); ++u) {
                const UserPlan& up = req.plans[u];
                for (uint32_t row : up.trunk_path) {
                    const TreeRowSpec* sp = find_row(up, row);
                    if (!sp) { out.status = Status::RejectIllegalShape; out.reason = "trunk row"; return out; }
                    c.rows.push_back(make_row(up, *sp, u));
                }
            }
            if (!add(std::move(c))) return out;
        }
        // Calls 1/2: branch continuation groups, causal dependency on trunk.
        for (uint32_t b = 0; b < 2; ++b) {
            CallPlan c;
            c.strategy = strategy;
            c.call_index = 1 + b;
            c.depends_on = 0;
            c.branch_tag = b;
            for (uint32_t u = 0; u < req.plans.size(); ++u) {
                const UserPlan& up = req.plans[u];
                for (uint32_t row : up.branch_cont[b]) {
                    const TreeRowSpec* sp = find_row(up, row);
                    if (!sp) { out.status = Status::RejectIllegalShape; out.reason = "branch row"; return out; }
                    c.rows.push_back(make_row(up, *sp, u));
                }
            }
            if (c.rows.empty()) continue;
            if (!add(std::move(c))) return out;
        }
        return out;
    }
    if (strategy == Strategy::SegmentedBranchInclusive) {
        for (uint32_t b = 0; b < 2; ++b) {
            CallPlan c;
            c.strategy = strategy;
            c.call_index = b;
            c.depends_on = -1;
            c.branch_tag = b;
            for (uint32_t u = 0; u < req.plans.size(); ++u) {
                const UserPlan& up = req.plans[u];
                for (uint32_t row : up.branch_paths[b]) {
                    const TreeRowSpec* sp = find_row(up, row);
                    if (!sp) { out.status = Status::RejectIllegalShape; out.reason = "branch path row"; return out; }
                    c.rows.push_back(make_row(up, *sp, u));
                }
            }
            if (!add(std::move(c))) return out;
        }
        return out;
    }
    out.status = Status::RejectIllegalShape;
    out.reason = "strategy not partitioned here";
    return out;
}

inline bool dominates(const CostVector& baseline, const CostVector& candidate) {
    // True if baseline is at least as good on every lower-is-better cost,
    // delivers at least as many tokens, and is strictly better somewhere.
    bool strict = baseline.delivered_tokens > candidate.delivered_tokens;
    auto le = [&](uint64_t b, uint64_t c, bool is_strict) {
        if (b > c) return false;
        if (b < c) strict = true;
        (void)is_strict;
        return true;
    };
    if (!le(baseline.physical_passes, candidate.physical_passes, false)) return false;
    if (!le(baseline.scheduled_rows, candidate.scheduled_rows, false)) return false;
    if (!le(baseline.visited_rows, candidate.visited_rows, false)) return false;
    if (!le(baseline.attention_launches, candidate.attention_launches, false)) return false;
    if (!le(baseline.staging_launches, candidate.staging_launches, false)) return false;
    if (!le(baseline.exchange_passes, candidate.exchange_passes, false)) return false;
    if (!le(baseline.gather_passes, candidate.gather_passes, false)) return false;
    if (!le(baseline.idle_rank_slots, candidate.idle_rank_slots, false)) return false;
    if (!le(baseline.state_launches, candidate.state_launches, false)) return false;
    if (!le(baseline.state_moved_bytes, candidate.state_moved_bytes, false)) return false;
    if (!le(baseline.parent_row_repeats, candidate.parent_row_repeats, false)) return false;
    if (!le(baseline.aborted_rows, candidate.aborted_rows, false)) return false;
    if (baseline.delivered_tokens < candidate.delivered_tokens) return false;
    return strict;
}

inline double total_launches(const CostVector& c) {
    return double(c.attention_launches) + double(c.staging_launches) +
           double(c.exchange_passes) + double(c.gather_passes) + double(c.state_launches);
}

inline double scalar_cost(const CostVector& c, double w_row, double w_launch) {
    return w_row * double(c.scheduled_rows) + w_launch * total_launches(c);
}

} // namespace hm::partition
