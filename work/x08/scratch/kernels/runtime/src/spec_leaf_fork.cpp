// spec_leaf_fork.cpp — host implementation of the opt-in two-leaf verify plan.
// Pure host C++: no HIP include, no device call, no change to any existing
// function. Added to runtime/CMakeLists.txt SOURCES.
#include "spec_leaf_fork.hpp"

namespace hmrt::lfk {

ForkError validate_fork(const ForkRequest &in, const ForkLayout &l) {
    if (!spec_greedy(in.sp)) return ForkError::NotGreedy;
    if (in.rows < 2u || !in.drafts) return ForkError::BadDepth;
    if (in.rows + kExtraRows > kMaxForkRows) return ForkError::TooManyRows;
    if (in.fork_depth != in.rows - 2u) return ForkError::BadDepth;
    if (in.anchor_token >= uint32_t(kVocab) || in.alt_token >= uint32_t(kVocab))
        return ForkError::BadToken;
    for (uint32_t i = 0; i + 1u < in.rows; ++i)
        if (in.drafts[i] >= uint32_t(kVocab)) return ForkError::BadToken;
    if (in.alt_token == in.drafts[in.rows - 2u]) return ForkError::SameAsPrimary;
    const ForkLayout want = fork_layout(in.start_pos, in.rows, in.row_base);
    if (!(l.ring_rows == want.ring_rows && l.rows == want.rows && l.fork_row == want.fork_row &&
          l.primary_leaf_row == want.primary_leaf_row && l.alt_row == want.alt_row &&
          l.alt_pos == want.alt_pos && l.journal_alt == want.journal_alt))
        return ForkError::BadState;
    // The bonus token of either leaf sits one position past the alternative row.
    if (uint64_t(l.alt_pos) + 1u > uint64_t(HM_CONTEXT_MAX)) return ForkError::ContextLimit;
    // compress_ratio is 2 on layers 2..19. An odd alternative position completes
    // the pair that also contains the sibling, so the sibling's compressed KV
    // would already be a finished group the alternative row must not read.
    if (l.alt_pos & 1u) return ForkError::OddAltPosition;
    if (in.prefix_capture_in_run) return ForkError::PrefixCapture;
    if (in.max_tokens && in.emitted >= in.max_tokens) return ForkError::BadState;
    return ForkError::Ok;
}

ForkError plan_fork(const ForkRequest &in, ForkLayout &out) {
    out = fork_layout(in.start_pos, in.rows, in.row_base);
    const ForkError pre = validate_fork(in, out);
    if (pre != ForkError::Ok) return pre;
    // Never enable a half-built path. The enumerated device hooks must exist
    // before any fork plan can reach the device.
    if (!DeviceGaps::complete()) return ForkError::DeviceIncomplete;
    return ForkError::Ok;
}

bool materialize_rows(const ForkRequest &in, const ForkLayout &l, RowPlan *rows,
                      uint32_t *journal, uint32_t journal_size) {
    if (!rows || !journal || !in.drafts) return false;
    if (journal_size < l.journal_alt + 1u) return false;
    // Rows 0..V-1: byte-identical to the unmodified production verify planner
    // (engine.cpp:1880-1896).
    for (uint32_t k = 0; k < l.ring_rows; ++k) {
        RowPlan rp{};
        rp.seq_id = in.seq_id;
        rp.abs_pos = in.start_pos + k;
        rp.token_id = k == 0 ? in.anchor_token : in.drafts[k - 1u];
        rp.kind = 0;
        rp.slot_index = in.slot_index;
        rp.image_embed_row = UINT32_MAX;
        rp.flags = 1u | 2u;
        rows[k] = rp;
    }
    // Row V: the frozen alternative leaf at the primary leaf's own position.
    RowPlan alt{};
    alt.seq_id = in.seq_id;
    alt.abs_pos = l.alt_pos;
    alt.token_id = in.alt_token;
    alt.kind = 0;
    alt.slot_index = in.slot_index;
    alt.image_embed_row = UINT32_MAX;
    alt.flags = 1u | 2u;
    rows[l.alt_row] = alt;
    // Journal: row j (j >= 1) is keyed to word base + j - 1 (engine.cpp:1581).
    for (uint32_t j = 1; j < l.ring_rows; ++j) journal[in.row_base + j - 1u] = rows[j].token_id;
    journal[l.journal_alt] = in.alt_token;
    return true;
}

bool fork_plan_consistent(const StepPlan &plan, uint32_t slot_index) {
    if (slot_index >= plan.slots.size()) return false;
    const auto &slot = plan.slots[slot_index];
    if (slot.kind || slot.token_count < 2u) return false;
    // Locate the slot's contiguous row range and reject an interleaved layout.
    uint32_t first = UINT32_MAX, count = 0;
    for (uint32_t r = 0; r < plan.rows.size(); ++r) {
        if (plan.rows[r].slot_index != slot_index) continue;
        if (first == UINT32_MAX) first = r;
        else if (r != first + count) return false;
        ++count;
    }
    if (first == UINT32_MAX || count != slot.token_count) return false;
    const uint32_t v = count - kExtraRows;
    if (v < 2u || v + kExtraRows > kMaxForkRows) return false;
    const ForkLayout l = fork_layout(slot.pos, v, first);
    for (uint32_t j = 0; j < count; ++j) {
        const auto &row = plan.rows[first + j];
        if (row.seq_id != slot.seq_id || row.slot_index != slot_index || row.kind ||
            row.flags != 3u || row.token_id >= uint32_t(kVocab))
            return false;
        const uint32_t want_pos = j < v ? slot.pos + j : l.alt_pos;
        if (row.abs_pos != want_pos) return false;
        if (j && row.token_id != plan.spec_drafts[first + j - 1u]) return false;
    }
    if (plan.rows[first + l.alt_row].token_id == plan.rows[first + l.primary_leaf_row].token_id)
        return false;
    // Same parity rule as validate_fork: an odd alternative position completes
    // the cr=2 pair that also contains the sibling.
    if (l.alt_pos & 1u) return false;
    // No other slot may claim this sequence, and no other slot's rows may carry
    // this slot's sequence id.
    for (uint32_t s = 0; s < plan.slots.size(); ++s) {
        if (s == slot_index) continue;
        if (plan.slots[s].seq_id == slot.seq_id) return false;
        for (uint32_t r = 0; r < plan.rows.size(); ++r)
            if (plan.rows[r].slot_index == s && plan.rows[r].seq_id == slot.seq_id) return false;
    }
    return true;
}

WalkResult walk_two_leaf(const ForkRequest &in, const ForkLayout &l, const uint32_t *target,
                         uint32_t remaining, uint32_t eos) {
    WalkResult out;
    if (!target || !in.drafts || in.rows < 2u) return out;
    if (l.rows != in.rows + kExtraRows || l.fork_row != in.rows - 2u ||
        l.primary_leaf_row != in.rows - 1u || l.alt_row != in.rows ||
        l.alt_pos != in.start_pos + in.rows - 1u)
        return out;
    if (!remaining) return out;
    uint32_t emitted = 0, accepted = 0;
    auto finish = [&](StopReason reason, bool eos_hit) {
        out.reason = reason;
        out.emitted_count = emitted;
        out.kept_depths = emitted;
        out.accepted_drafts = accepted;
        out.eos = eos_hit;
        return out;
    };
    auto emit = [&](uint32_t tok) -> bool {
        if (emitted >= remaining || emitted >= kMaxForkRows) return false;
        out.emitted_tokens[emitted++] = tok;
        return true;
    };
    // Row r predicts position start_pos + r + 1, whose production draft is
    // drafts[r]. The fork row predicts a position that carries two candidate
    // rows, so it is compared against both.
    for (uint32_t r = 0; r <= l.fork_row; ++r) {
        if (emitted >= remaining || emitted >= kMaxForkRows)
            return finish(StopReason::MaxTokens, false);
        const uint32_t tok = target[r];
        if (tok >= uint32_t(kVocab)) return WalkResult{};
        if (!emit(tok)) return finish(StopReason::MaxTokens, false);
        if (eos && tok == eos) return finish(StopReason::Eos, true);
        if (r < l.fork_row) {
            if (tok != in.drafts[r]) return finish(StopReason::Mismatch, false);
            ++accepted;
            continue;
        }
        if (tok == in.drafts[l.fork_row]) out.branch = 0;
        else if (tok == in.alt_token) out.branch = 1;
        else return finish(StopReason::Mismatch, false);
        ++accepted;
    }
    const uint32_t leaf = out.branch == 0 ? l.primary_leaf_row : l.alt_row;
    const uint32_t bonus = target[leaf];
    if (bonus >= uint32_t(kVocab)) return WalkResult{};
    if (emitted >= remaining || emitted >= kMaxForkRows)
        return finish(StopReason::MaxTokens, false);
    emit(bonus);
    const bool eos_hit = eos && bonus == eos;
    return finish(eos_hit ? StopReason::Eos : StopReason::Bonus, eos_hit);
}

CommitMap commit_map(const ForkRequest &in, const ForkLayout &l, const WalkResult &w) {
    CommitMap m;
    m.rows = l.rows;
    m.ring_rows = l.ring_rows;
    if (w.reason == StopReason::Invalid || !w.kept_depths ||
        w.kept_depths != w.emitted_count || w.kept_depths > l.rows || !in.drafts)
        return CommitMap{};
    m.kept_depths = w.kept_depths;
    m.branch = w.branch;
    m.alt_committed = w.branch == 1u;
    // Depth d maps to row d for d <= V-2, and to the taken leaf at depth V-1.
    for (uint32_t d = 0; d < w.kept_depths; ++d) {
        uint32_t row;
        if (d <= l.fork_row) row = d;
        else if (d == l.primary_leaf_row)
            row = w.branch == 1u ? l.alt_row : l.primary_leaf_row;
        else return CommitMap{};
        m.keep_rows[d] = uint16_t(row);
        m.keep[row] = 1;
        m.replay_rows[m.replay_count++] = uint16_t(row);
    }
    m.predecessor_row = m.keep_rows[w.kept_depths - 1u];
    m.predecessor_pos = in.start_pos + w.kept_depths - 1u;
    for (uint32_t r = 0; r < l.rows; ++r)
        if (!m.keep[r]) m.rollback_rows[m.rollback_count++] = uint16_t(r);
    // Only rows 0..V-1 ever reach the position-addressed window ring. The
    // rejected ring span is the complement of the kept ring prefix.
    uint32_t kept_ring = 0;
    while (kept_ring < l.ring_rows && m.keep[kept_ring]) ++kept_ring;
    m.ring_restore_start = kept_ring;
    m.ring_restore_rows = l.ring_rows - kept_ring;
    m.ring_restore_packed = in.row_base + kept_ring;
    return m;
}

bool verify_commit_map(const ForkRequest &in, const ForkLayout &l, const CommitMap &m) {
    if (!in.drafts || !m.rows || m.rows != l.rows || m.ring_rows != l.ring_rows) return false;
    if (!m.kept_depths || m.kept_depths > l.rows) return false;
    if (m.replay_count != m.kept_depths) return false;
    if (m.predecessor_row != m.keep_rows[m.kept_depths - 1u]) return false;
    if (m.predecessor_pos != in.start_pos + m.kept_depths - 1u) return false;
    uint32_t kept = 0, rejected = 0;
    for (uint32_t r = 0; r < l.rows; ++r) {
        if (m.keep[r]) ++kept;
        else ++rejected;
    }
    if (kept != m.kept_depths || rejected != m.rollback_count) return false;
    for (uint32_t i = 0; i < m.rollback_count; ++i) {
        const uint32_t r = m.rollback_rows[i];
        if (r >= l.rows || m.keep[r]) return false;
    }
    for (uint32_t d = 0; d < m.kept_depths; ++d) {
        const uint32_t r = m.keep_rows[d];
        if (r >= l.rows || !m.keep[r] || m.replay_rows[d] != uint16_t(r)) return false;
        if (d <= l.fork_row && r != d) return false;
        if (d == l.primary_leaf_row && r != (m.branch == 1u ? l.alt_row : l.primary_leaf_row))
            return false;
    }
    // A two-leaf plan can never keep both leaves, and can never keep the
    // sibling of a committed alternative.
    if (m.keep[l.primary_leaf_row] && m.keep[l.alt_row]) return false;
    if (m.branch == 1u && m.keep[l.primary_leaf_row]) return false;
    if (m.branch == 0u && m.keep[l.alt_row]) return false;
    if (m.branch >= 2u && (m.keep[l.primary_leaf_row] || m.keep[l.alt_row])) return false;
    // The ring restore span must cover exactly the rejected ring rows.
    if (m.ring_restore_start > l.ring_rows) return false;
    if (m.ring_restore_rows != l.ring_rows - m.ring_restore_start) return false;
    if (m.ring_restore_packed != in.row_base + m.ring_restore_start) return false;
    for (uint32_t r = 0; r < l.ring_rows; ++r) {
        const bool restored = r >= m.ring_restore_start;
        if (restored == m.keep[r]) return false;
    }
    return true;
}

} // namespace hmrt::lfk
