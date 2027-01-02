// D296 minimal synthetic CPU state bridge: D265 R11 plan -> D255/D228 commit.
// Host-only source witness; no device, runtime enablement, transport or speed claim.
#pragma once

#include "fork_journal.hpp"
#include "v_interface_delta.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::bridge {

inline constexpr uint32_t kR11Rows = 11;
inline constexpr uint32_t kR11C = 8;
inline constexpr uint32_t kR11S = 1;
inline constexpr uint32_t kR11T = 9;
inline constexpr uint32_t kR16Rows = 16;
inline constexpr uint32_t kR11MeaningfulMaskBits = kR11Rows * kR11Rows; // 121
inline constexpr uint32_t kR11PerRowMaskBits = 16; // uint16_t per row (D265 TreeRowMeta.mask)
inline constexpr uint32_t kR11MaskArrayBytes = kR11Rows * sizeof(uint16_t); // 22 B
inline constexpr uint32_t kV = 129280;

enum class Status : uint8_t {
    Ok = 0,
    RejectShape,
    RejectMaskAncestor,
    RejectMaskSibling,
    RejectMaskWidth,
    RejectMaskTruncation,
    RejectPosition,
    RejectOwnerRank,
    RejectStaleStep,
    RejectSharedCall,
    RejectR16UnchangedAbi,
    RejectNoBudget,
    RejectMapping,
};

inline const char* status_name(Status s) {
    switch (s) {
        case Status::Ok: return "OK";
        case Status::RejectShape: return "REJECT_SHAPE";
        case Status::RejectMaskAncestor: return "REJECT_MASK_ANCESTOR";
        case Status::RejectMaskSibling: return "REJECT_MASK_SIBLING";
        case Status::RejectMaskWidth: return "REJECT_MASK_WIDTH";
        case Status::RejectMaskTruncation: return "REJECT_MASK_TRUNCATION";
        case Status::RejectPosition: return "REJECT_POSITION";
        case Status::RejectOwnerRank: return "REJECT_OWNER_RANK";
        case Status::RejectStaleStep: return "REJECT_STALE_STEP";
        case Status::RejectSharedCall: return "REJECT_SHARED_CALL";
        case Status::RejectR16UnchangedAbi: return "REJECT_R16_UNCHANGED_ABI";
        case Status::RejectNoBudget: return "REJECT_NO_BUDGET";
        case Status::RejectMapping: return "REJECT_MAPPING";
    }
    return "?";
}

enum class Kind : uint8_t { U2 = 0, Fork = 1, Leaf = 2 };

struct Row {
    uint32_t index = 0;
    uint32_t slot = 0;
    uint32_t token = 0;
    uint32_t abs_pos = 0;
    int32_t parent = -1;
    uint16_t depth = 0;
    uint16_t mask = 0;
    uint8_t branch = 0;       // D265 branch: 0 trunk/shared, 1 leaf/child A, 2? see mapping
    uint8_t branch_rank = 0;  // D265 fork child rank 0/1
    uint8_t owner_rank = 0;   // verifier owner rank 0..2
    Kind kind = Kind::U2;
};

struct Call {
    std::vector<Row> rows;
    uint32_t p0 = 0;
    uint32_t slots_in_call = 1;
    uint64_t step_id = 0;
    uint64_t expected_step_id = 0;
    bool r16_shape = false;
};

struct Eligibility {
    Status status = Status::Ok;
    std::string reason;
    uint32_t first_bad_row = UINT32_MAX;
    bool wide_mask_required = true;
    bool needs_tree_abi = true;
    bool needs_owner_abi = false;
};

inline std::vector<std::vector<uint32_t>> children_of(const Call& c) {
    std::vector<std::vector<uint32_t>> ch(c.rows.size());
    for (const Row& r : c.rows)
        if (r.parent >= 0 && uint32_t(r.parent) < c.rows.size())
            ch[size_t(r.parent)].push_back(r.index);
    return ch;
}

inline Eligibility validate_r11_call(const Call& c, bool shared_call = false) {
    Eligibility e;
    if (c.r16_shape || c.rows.size() == kR16Rows) {
        e.status = Status::RejectR16UnchangedAbi;
        e.reason =
            "R16 refused on unchanged ABI: D228 ForkPlan is symmetric 1+C+2S, cannot "
            "represent D265 R16 l=(6,9); D255 packed mask ABI is 7 rows x 8 bits (64-bit) "
            "vs 16 rows / 256 mask bits; D277 accepts only a labeled C=1,S=7 R16 proxy";
        e.needs_tree_abi = true;
        return e;
    }
    if (shared_call || c.slots_in_call != 1) {
        e.status = Status::RejectSharedCall;
        e.reason =
            "shared tree call refused on unchanged ABI: D265 one-active-slot tree ABI and "
            "hm_attention tree gate m=S*R<=16 reject S>=2 (R11 m=22 at S=2); D255/D277 "
            "shared tree is legal only S=1; use independent per-slot calls";
        e.needs_tree_abi = true;
        return e;
    }
    if (c.step_id != c.expected_step_id) {
        e.status = Status::RejectStaleStep;
        e.reason = "stale step/owner epoch " + std::to_string(c.step_id) + " expected " +
                   std::to_string(c.expected_step_id);
        return e;
    }
    if (c.rows.size() != kR11Rows) {
        e.status = Status::RejectShape;
        e.reason = "R11 bridge requires 11 rows, got " + std::to_string(c.rows.size());
        return e;
    }
    const uint32_t R = uint32_t(c.rows.size());
    for (uint32_t i = 0; i < R; ++i) {
        const Row& r = c.rows[i];
        if (r.index != i) {
            e.status = Status::RejectShape;
            e.reason = "row index mismatch at " + std::to_string(i);
            return e;
        }
        if (r.slot != 0) {
            e.status = Status::RejectSharedCall;
            e.reason = "single-slot R11 call requires slot 0";
            return e;
        }
        if (r.token >= kV) {
            e.status = Status::RejectShape;
            e.reason = "token out of vocabulary row=" + std::to_string(i);
            return e;
        }
        if (r.parent < -1 || r.parent >= int32_t(R) || (r.parent >= 0 && uint32_t(r.parent) >= i)) {
            e.status = Status::RejectShape;
            e.reason = "illegal/cyclic parent row=" + std::to_string(i);
            return e;
        }
    }
    // Exact D265 R11 topology: rows 0..7 U2 chain, row8 Fork, rows9/10 leaves.
    for (uint32_t d = 0; d <= 7; ++d) {
        const Row& r = c.rows[d];
        const int32_t par = d == 0 ? -1 : int32_t(d - 1);
        if (r.kind != Kind::U2 || r.depth != d || r.parent != par || r.branch != 0 ||
            r.branch_rank != 0) {
            e.status = Status::RejectShape;
            e.reason = "R11 trunk topology mismatch row=" + std::to_string(d);
            return e;
        }
    }
    {
        const Row& r = c.rows[8];
        if (r.kind != Kind::Fork || r.depth != 8 || r.parent != 7 || r.branch != 0 ||
            r.branch_rank != 0) {
            e.status = Status::RejectShape;
            e.reason = "R11 fork row 8 topology mismatch";
            return e;
        }
        for (uint32_t j = 0; j < 2; ++j) {
            const Row& lr = c.rows[9 + j];
            if (lr.kind != Kind::Leaf || lr.depth != 9 || lr.parent != 8 ||
                lr.branch != j || lr.branch_rank != j) {
                e.status = Status::RejectShape;
                e.reason = "R11 leaf sibling topology mismatch row=" + std::to_string(9 + j);
                return e;
            }
        }
        if (c.rows[9].token == c.rows[10].token) {
            e.status = Status::RejectShape;
            e.reason = "sibling tokens must be distinct";
            return e;
        }
    }
    for (uint32_t i = 0; i < R; ++i) {
        const Row& r = c.rows[i];
        if (r.depth >= kR11Rows) {
            e.status = Status::RejectShape;
            e.reason = "depth exceeds 11-row tree";
            return e;
        }
        if (uint64_t(c.p0) + r.depth >= 1048576ULL) {
            e.status = Status::RejectPosition;
            e.reason = "p0+depth exceeds HM_CONTEXT_MAX";
            e.first_bad_row = i;
            return e;
        }
        if (r.abs_pos != c.p0 + uint32_t(r.depth)) {
            e.status = Status::RejectPosition;
            e.first_bad_row = i;
            e.reason = "row " + std::to_string(i) + " abs_pos " + std::to_string(r.abs_pos) +
                       " != p0+depth " + std::to_string(c.p0 + uint32_t(r.depth));
            return e;
        }
        if (r.owner_rank >= 3 || r.owner_rank != uint8_t(i % 3u)) {
            e.status = Status::RejectOwnerRank;
            e.first_bad_row = i;
            e.reason = "row " + std::to_string(i) + " owner_rank " +
                       std::to_string(unsigned(r.owner_rank)) + " != D265/implicit rank " +
                       std::to_string(i % 3u);
            return e;
        }
        uint16_t anc = uint16_t(1u << i);
        int32_t a = r.parent;
        uint32_t steps = 0;
        while (a >= 0) {
            if (++steps > R) {
                e.status = Status::RejectShape;
                e.reason = "parent cycle row=" + std::to_string(i);
                return e;
            }
            anc = uint16_t(anc | uint16_t(1u << uint32_t(a)));
            a = c.rows[size_t(a)].parent;
        }
        if ((r.mask >> R) != 0) {
            e.status = Status::RejectMaskWidth;
            e.first_bad_row = i;
            e.reason = "row " + std::to_string(i) + " mask has bits beyond 11-row tree";
            return e;
        }
        const uint16_t extra = uint16_t(r.mask & uint16_t(~anc));
        if (extra != 0) {
            e.status = Status::RejectMaskSibling;
            e.first_bad_row = i;
            e.reason = "row " + std::to_string(i) + " inactive sibling/extra mask bits";
            return e;
        }
        if ((r.mask & anc) != anc) {
            e.status = Status::RejectMaskAncestor;
            e.first_bad_row = i;
            e.reason = "row " + std::to_string(i) + " missing ancestor/self mask bits";
            return e;
        }
    }
    e.status = Status::Ok;
    e.wide_mask_required = true;
    e.needs_tree_abi = true;
    e.needs_owner_abi = false;
    return e;
}

inline Eligibility validate_r16_refusal(const Call& c) {
    Eligibility e;
    e.status = Status::RejectR16UnchangedAbi;
    e.needs_tree_abi = true;
    if (c.rows.size() != kR16Rows) {
        e.reason = "R16 refusal expects the 16-row D265 plan; got " +
                   std::to_string(c.rows.size());
    } else {
        e.reason =
            "R16 refused: D265 R16 validates (l=(6,9)) but D228 symmetric ForkPlan "
            "1+C+2S cannot represent asymmetric branches and D255 packed 7x8 mask ABI "
            "cannot represent 16 rows/256 bits";
    }
    return e;
}

inline Eligibility validate_shared_refusal(const Call& c, uint32_t users) {
    if (users >= 2 || c.slots_in_call >= 2) {
        Eligibility e;
        e.status = Status::RejectSharedCall;
        e.reason =
            "shared R11 tree call refused: m=S*11 exceeds 16 at S=2 (m=22), D265 tree plan "
            "requires one active slot, D255/D277 shared tree legal only S=1";
        return e;
    }
    return validate_r11_call(c, false);
}

// D255's published packed mask ABI is 7 rows x 8 bits = 56 bits. It truncates R11
// at row7/row8 and cannot carry row9/row10 masks (0x03ff/0x05ff) or 121 bits.
inline bool d255_packed_mask_fits(const Call& c) {
    if (c.rows.size() > hm::fork_state_interface::kTreeRows) return false;
    for (const Row& r : c.rows)
        if (r.mask > 0xffu) return false;
    return true;
}

inline uint32_t mask_meaningful_bits(const Call& c) {
    uint32_t bits = 0;
    for (const Row& r : c.rows) {
        uint16_t m = r.mask;
        while (m) {
            ++bits;
            m &= uint16_t(m - 1);
        }
    }
    return bits;
}

struct SourceEdge {
    bool linear_rows_ok = false;
    uint32_t first_bad_linear_row = UINT32_MAX;
    bool engine_plan_builder_can_emit_tree = false;
    bool step_plan_has_wide_tree_metadata = false;
    bool d255_mask_abi_fits = false;
    std::string detail;
};

inline SourceEdge probe_unchanged_v_source_abi(const Call& c) {
    SourceEdge s;
    for (uint32_t k = 0; k < c.rows.size(); ++k) {
        if (c.rows[k].abs_pos != c.p0 + k) {
            s.first_bad_linear_row = k;
            break;
        }
    }
    s.linear_rows_ok = (s.first_bad_linear_row == UINT32_MAX);
    // engine.cpp:1880-1891 always emits abs_pos=start_pos+k with no parent/depth/rank/mask;
    // runtime_internal.hpp:852 stores only tree_lo/tree_hi (64 bits, one global mask pair).
    s.engine_plan_builder_can_emit_tree = false;
    s.step_plan_has_wide_tree_metadata = false;
    s.d255_mask_abi_fits = d255_packed_mask_fits(c);
    s.detail =
        "V runtime/src first source edge: engine.cpp:1880-1891 plan builder is linear "
        "(abs_pos=start_pos+k, no tree parent/depth/rank/mask); runtime_internal.hpp:852 "
        "StepPlan has only tree_lo/tree_hi (64 bits) vs R11 121 mask positions (22 B "
        "uint16 masks, row10=0x05ff); forward.cpp:2826 rejects R11 at row " +
        std::to_string(s.first_bad_linear_row) +
        " (abs_pos=p0+9 != p0+10). Synthetic CPU bridge stops before runtime issuance.";
    return s;
}

inline uint32_t tree_mask_bits_required(const Call& /*c*/) {
    // D265 ABI_BYTES: R11 needs 11 uint16_t masks = 22 B storage, 121 meaningful bits.
    return kR11MeaningfulMaskBits;
}

inline bool to_fork_plan(const Call& c, hm::fork::ForkPlan& fp, uint32_t tag = 0,
                         std::string* why = nullptr) {
    Eligibility e = validate_r11_call(c);
    if (e.status != Status::Ok) {
        if (why) *why = e.reason;
        return false;
    }
    fp = hm::fork::ForkPlan{};
    fp.p0 = c.p0;
    fp.C = kR11C;
    fp.S = kR11S;
    fp.T = kR11T;
    fp.tag = tag;
    fp.trunk_tokens.resize(kR11T);
    for (uint32_t d = 0; d < kR11T; ++d) fp.trunk_tokens[d] = c.rows[d].token;
    fp.suffix[0] = {c.rows[9].token};
    fp.suffix[1] = {c.rows[10].token};
    for (uint32_t d = 0; d < kR11T; ++d) {
        const uint32_t prev = d == 0 ? 0u : fp.trunk_tokens[d - 1];
        fp.rows.push_back({d, d, c.p0 + d, fp.trunk_tokens[d], 0u, prev});
    }
    for (uint32_t name = 0; name < 2; ++name) {
        fp.rows.push_back({kR11T + name, kR11T, c.p0 + kR11T, fp.suffix[name][0],
                           1u + name, fp.trunk_tokens[kR11T - 1]});
    }
    fp.row_count = kR11Rows;
    if (fp.row_count != 1u + fp.C + 2u * fp.S || fp.T != fp.C + 1u) {
        if (why) *why = "ForkPlan shape arithmetic failed";
        return false;
    }
    if (fp.trunk_tokens[0] != c.rows[0].token || fp.rows[9].token != c.rows[9].token ||
        fp.rows[10].token != c.rows[10].token) {
        if (why) *why = "ForkPlan token mapping mismatch";
        return false;
    }
    return true;
}

enum class WalkStatus : uint8_t { Ok = 0, RejectNoBudget, RejectShape, RejectInput };

struct Walk {
    WalkStatus status = WalkStatus::Ok;
    std::string why;
    std::vector<uint32_t> path_rows;
    std::vector<uint32_t> emits;
    uint32_t kept = 0;
    uint32_t terminal = 0;
    hm::fork::Winner winner = hm::fork::Winner::A;
    bool eos = false;
    bool finished = false;
    bool correction = false;
    bool full_accept = false;
    bool truncated = false;
    uint32_t stop_row = 0;
};

// Walk the real D265 R11 topology using per-row frozen target outputs.
// target_out[r] is the target draw produced at row r. remaining is the maximum
// emitted tokens allowed (UINT32_MAX = unlimited).
inline Walk walk_r11(const Call& c, const std::vector<uint32_t>& target_out,
                     uint32_t remaining, uint32_t eos_id) {
    Walk w;
    Eligibility e = validate_r11_call(c);
    if (e.status != Status::Ok) {
        w.status = WalkStatus::RejectShape;
        w.why = e.reason;
        return w;
    }
    if (remaining == 0) {
        w.status = WalkStatus::RejectNoBudget;
        w.why = "zero output budget (V spec_verify_plan rows=0 -> capacity reject)";
        return w;
    }
    if (target_out.size() < c.rows.size()) {
        w.status = WalkStatus::RejectInput;
        w.why = "missing target outputs";
        return w;
    }
    auto ch = children_of(c);
    uint32_t cur = 0;
    w.path_rows.push_back(cur);
    while (true) {
        const uint32_t y = target_out[cur];
        w.emits.push_back(y);
        const uint32_t m = uint32_t(w.path_rows.size());
        w.stop_row = cur;
        const auto& kids = ch[cur];
        if (kids.empty()) {
            w.kept = m;
            w.terminal = y;
            w.full_accept = true;
            w.eos = (eos_id != 0 && y == eos_id);
            w.finished = w.eos;
            w.status = WalkStatus::Ok;
            return w;
        }
        if (eos_id != 0 && y == eos_id) {
            w.kept = m;
            w.terminal = y;
            w.eos = true;
            w.finished = true;
            w.correction = false;
            w.status = WalkStatus::Ok;
            return w;
        }
        uint32_t match = UINT32_MAX;
        for (uint32_t k : kids)
            if (c.rows[k].token == y) match = k;
        if (match == UINT32_MAX) {
            w.kept = m;
            w.terminal = y;
            w.correction = true;
            w.status = WalkStatus::Ok;
            return w;
        }
        if (m >= remaining) {
            w.kept = m;
            w.terminal = y;
            w.truncated = true;
            if (c.rows[cur].kind == Kind::Fork)
                w.winner = c.rows[match].branch_rank == 0 ? hm::fork::Winner::A
                                                          : hm::fork::Winner::B;
            w.status = WalkStatus::Ok;
            return w;
        }
        if (c.rows[cur].kind == Kind::Fork)
            w.winner = c.rows[match].branch_rank == 0 ? hm::fork::Winner::A
                                                       : hm::fork::Winner::B;
        cur = match;
        w.path_rows.push_back(cur);
    }
}

struct CommitCheck {
    bool ok = false;
    std::string why;
    hm::fork::ForkOutcome outcome;
};

inline CommitCheck commit_r11(const hm::fork::State& parent, const Call& c, const Walk& w,
                              hm::fork::ForkWorkspace& ws, uint32_t eos_id,
                              const hm::fork::RunOptions& opts = {}) {
    CommitCheck out;
    Eligibility e = validate_r11_call(c);
    if (e.status != Status::Ok) {
        out.why = e.reason;
        return out;
    }
    if (w.status != WalkStatus::Ok) {
        out.why = "walk not ok: " + w.why;
        return out;
    }
    hm::fork::ForkPlan fp;
    std::string why;
    if (!to_fork_plan(c, fp, 0, &why)) {
        out.why = why;
        return out;
    }
    if (parent.processed != c.p0 || parent.pos_tokens.size() != c.p0 ||
        parent.anchor != c.rows[0].token || parent.finished) {
        out.why = "parent state not at R11 p0/anchor or already finished";
        return out;
    }
    if (w.kept > kR11T + kR11S) {
        out.why = "kept exceeds R11 path capacity";
        return out;
    }
    if (w.kept == 0) {
        if (!w.emits.empty() || w.eos || w.finished) {
            out.why = "cancellation walk must emit nothing and not finish";
            return out;
        }
        out.outcome = hm::fork::run_fork_transaction(parent, fp, 0, hm::fork::Winner::A, 0,
                                                     eos_id, ws, opts);
        out.ok = true;
        return out;
    }
    if (eos_id != 0 && w.eos != (w.terminal == eos_id)) {
        out.why = "walk EOS flag inconsistent with terminal token";
        return out;
    }
    if (eos_id != 0 && !w.eos && w.terminal == eos_id) {
        out.why = "terminal equals EOS without eos flag";
        return out;
    }
    hm::fork::CommittedPath path;
    if (!hm::fork::build_committed_path(fp, w.kept, w.winner, w.terminal, eos_id, path)) {
        out.why = "D228 build_committed_path rejected (shape/EOS)";
        return out;
    }
    if (path.emits != w.emits || path.toks.size() != w.path_rows.size()) {
        out.why = "D228 committed path differs from D265 tree walk";
        return out;
    }
    for (size_t i = 0; i < w.path_rows.size(); ++i) {
        const uint32_t row = w.path_rows[i];
        if (row >= c.rows.size() || path.toks[i] != c.rows[row].token) {
            out.why = "D228 path token differs from D265 path row " + std::to_string(i);
            return out;
        }
    }
    if (w.full_accept && w.kept != kR11Rows - 1u) {
        out.why = "full accept must commit all 10 rows on the R11 path";
        return out;
    }
    out.outcome = hm::fork::run_fork_transaction(parent, fp, w.kept, w.winner, w.terminal,
                                                 eos_id, ws, opts);
    out.ok = true;
    return out;
}

struct SerialReference {
    bool ok = false;
    std::string why;
    hm::fork::State state;
    hm::fork::CommittedPath path;
};

inline SerialReference serial_reference(const hm::fork::State& parent, const Call& c,
                                        const Walk& w, uint32_t eos_id) {
    SerialReference out;
    Eligibility e = validate_r11_call(c);
    if (e.status != Status::Ok) {
        out.why = e.reason;
        return out;
    }
    if (w.status != WalkStatus::Ok) {
        out.why = "walk not ok";
        return out;
    }
    out.state = parent.clone();
    if (parent.processed != c.p0 || parent.pos_tokens.size() != c.p0 ||
        parent.anchor != c.rows[0].token || parent.finished) {
        out.why = "parent state not at R11 p0/anchor or already finished";
        return out;
    }
    if (w.kept == 0) {
        if (!w.emits.empty() || w.eos || w.finished) {
            out.why = "cancellation walk must emit nothing";
            return out;
        }
        out.ok = true;
        return out;
    }
    hm::fork::ForkPlan fp;
    std::string why;
    if (!to_fork_plan(c, fp, 0, &why)) {
        out.why = why;
        return out;
    }
    if (!hm::fork::build_committed_path(fp, w.kept, w.winner, w.terminal, eos_id, out.path)) {
        out.why = "D228 build_committed_path rejected reference path";
        return out;
    }
    if (out.path.emits != w.emits) {
        out.why = "reference emits differ from walk emits";
        return out;
    }
    hm::fork::State& st = out.state;
    for (uint32_t r = 0; r < w.kept; ++r) {
        const uint32_t pos = c.p0 + r;
        const uint32_t prev = pos > 0 ? st.pos_tokens[pos - 1] : 0u;
        hm::fork::write_position_state(st, pos, out.path.toks[r], out.path.branches[r], prev,
                                       pos > 0);
        st.pos_tokens.push_back(out.path.toks[r]);
        hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(out.path.toks[r]));
        st.emitted_tokens.push_back(out.path.emits[r]);
        ++st.processed;
        ++st.emitted;
        if (eos_id != 0 && out.path.emits[r] == eos_id) st.finished = true;
    }
    st.anchor = out.path.emits.back();
    out.ok = true;
    return out;
}

}  // namespace hm::bridge
