// d119_earlier_mismatch_probe.cpp -- minimal executable model of the earlier
// rank-local guards that run before the Y09 tail plan exchange.
//
// Source model (patched candidate):
//   runtime/src/dspine2.cpp:1838 (now folded into slot-0 agreement status)
//     if (agreed_k[b] < 1u || agreed_k[b] > batch.slots[b].count) target_st = E_PROTOCOL;
//   runtime/src/spec.cpp:1253
//     slot.token_count - 1 > s->offer.count  -> HM_ENGINE_E_PROTOCOL (still early)
//   runtime/src/dspine2.cpp:1549
//     rows = batch.rows() = bs * kDspine2Rows (used by pre-plan collectives)
//   runtime/src/dspine2.cpp:489
//     finish_hybrid local count guard returns E_PROTOCOL before its inline exchange
//
// These are models of the guards, not production-bound functions; they show
// why matching bs/target_k in the tail exchange is necessary but not sufficient
// to prove safe live compaction if an earlier rank-local decision diverges
// before that exchange is reached. The pass-1 validation is now folded into the
// existing slot-0 agreement status; the other early guards remain blockers.

#include <array>
#include <cstdint>
#include <cstdio>

enum Status : int { OK = 0, E_PROTOCOL = 9 };

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

// dspine2.cpp:1838 guard, evaluated independently on each rank before the
// slot-0 StepAgree exchange.
static Status pass1_count_guard(uint32_t agreed_k, uint32_t local_count) {
    return (agreed_k < 1u || agreed_k > local_count) ? E_PROTOCOL : OK;
}

// spec.cpp:1253 guard, evaluated independently in resolve_drafts before
// run_drafts_budgeted / dspine2_draft_batch.
static Status deferred_offer_guard(uint32_t plan_minus_anchor, uint32_t local_offer_count) {
    return plan_minus_anchor > local_offer_count ? E_PROTOCOL : OK;
}

int main() {
    // Owner-approved target_k = 5; local counts diverge (8, 4, 8). The old
    // early-return guard let rank 1 exit while ranks 0 and 2 reached the tail
    // exchange. After the D119 fold, every rank carries its local guard status
    // into the existing slot-0 exchange, whose sorted-status rule returns the
    // lowest error to all three.
    const std::array<uint32_t, 3> agreed_k = {5, 5, 5};
    const std::array<uint32_t, 3> local_counts = {8, 4, 8};
    const std::array<uint32_t, 3> same_counts = {8, 8, 8};
    std::array<Status, 3> st{};
    std::array<Status, 3> local_statuses{};
    for (uint32_t r = 0; r < 3; ++r)
        local_statuses[r] = pass1_count_guard(agreed_k[r], local_counts[r]);
    std::array<Status, 3> old_early = local_statuses;
    check(old_early[0] == OK && old_early[1] == E_PROTOCOL && old_early[2] == OK,
          "negative control: old early return made pass-1 guard asymmetric");
    std::array<Status, 3> folded = local_statuses;
    Status min_status = OK;
    for (Status s : folded)
        if (s != OK && (min_status == OK || s < min_status)) min_status = s;
    if (min_status != OK)
        for (auto &s : folded) s = min_status;
    check(folded[0] == E_PROTOCOL && folded[1] == E_PROTOCOL && folded[2] == E_PROTOCOL,
          "D119 fold: pass-1 count guard failure reaches every rank symmetrically");

    // Negative control: identical counts make the same owner decision symmetric.
    for (uint32_t r = 0; r < 3; ++r)
        local_statuses[r] = pass1_count_guard(agreed_k[r], same_counts[r]);
    check(local_statuses[0] == OK && local_statuses[1] == OK && local_statuses[2] == OK,
          "control: identical local counts make pass-1 owner adoption symmetric");

    // Deferred resolve_drafts guard: broadcast plan token_count-1 = 4, local
    // offers (4, 3, 4). Rank 1 exits before drafting; ranks 0/2 enter.
    const std::array<uint32_t, 3> plan_needs = {4, 4, 4};
    const std::array<uint32_t, 3> local_offers = {4, 3, 4};
    for (uint32_t r = 0; r < 3; ++r) st[r] = deferred_offer_guard(plan_needs[r], local_offers[r]);
    check(st[0] == OK && st[1] == E_PROTOCOL && st[2] == OK,
          "earlier deferred-offer guard: divergent local offer exits one rank before drafting");
    check(st[0] != st[1] || st[1] != st[2],
          "earlier deferred-offer guard is asymmetric without agreed offers");

    const std::array<uint32_t, 3> same_offers = {4, 4, 4};
    for (uint32_t r = 0; r < 3; ++r) st[r] = deferred_offer_guard(plan_needs[r], same_offers[r]);
    check(st[0] == OK && st[1] == OK && st[2] == OK,
          "control: identical offers make deferred drafting symmetric");

    // Earlier entry/backbone collectives use rows = bs * kDspine2Rows before the
    // tail StepAgree exchange; differing bs produces different payload lengths.
    constexpr uint32_t kRowsPerSlot = 8;
    const std::array<uint32_t, 3> bs = {8, 8, 7};
    const std::array<uint32_t, 3> rows = {bs[0] * kRowsPerSlot, bs[1] * kRowsPerSlot,
                                          bs[2] * kRowsPerSlot};
    check(rows[0] == rows[1] && rows[1] != rows[2],
          "earlier bs guard: differing bs desynchronizes pre-plan collective sizes");
    const std::array<uint32_t, 3> bs_same = {8, 8, 8};
    check(bs_same[0] * kRowsPerSlot == bs_same[1] * kRowsPerSlot &&
              bs_same[1] * kRowsPerSlot == bs_same[2] * kRowsPerSlot,
          "control: identical bs gives identical pre-plan collective sizes");

    // Remaining finish_hybrid early guard (dspine2.cpp:489): pending_draft_count
    // > local batch.slots[b].count returns locally before its inline exchange.
    const std::array<uint32_t, 3> pending = {3, 3, 3};
    const std::array<uint32_t, 3> local_counts2 = {8, 2, 8};
    for (uint32_t r = 0; r < 3; ++r)
        st[r] = (pending[r] > local_counts2[r] || local_counts2[r] > 8u) ? E_PROTOCOL : OK;
    check(st[0] == OK && st[1] == E_PROTOCOL && st[2] == OK,
          "remaining blocker: finish_hybrid local count guard can exit asymmetrically");

    std::printf("d119 earlier-mismatch probe: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
