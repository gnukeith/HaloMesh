// x08_replay.cpp — host differential for the X08 two-leaf verify patch.
//
// Compiled against the PATCHED production sources in scratch/kernels:
//   runtime/src/runtime_internal.hpp      (patched: SeqState::pending_alt_*)
//   hip/pages.hpp                         (unpatched: the real hm::attention_index mask)
//   runtime/src/spec_leaf_fork.{hpp,cpp}  (new production TU, compiled as-is)
// Exactly one production symbol is shimmed because it lives in a HIP translation
// unit: hmrt::spec_greedy, verbatim from runtime/src/spec.cpp:24.
//
// No hardware speed is inferred. Every number printed is a row count, a key-set
// comparison, or a byte count derived from production constants.
#include "runtime_internal.hpp"
#include "pages.hpp"
#include "spec_leaf_fork.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cstdlib>

using namespace hmrt;
using namespace hmrt::lfk;

// spec.cpp:24, verbatim. The only shimmed production symbol.
namespace hmrt {
bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }
} // namespace hmrt

namespace {

constexpr uint64_t kC1 = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kC2 = 0xbf58476d1ce4e5b9ULL;
constexpr uint64_t kC3 = 0x94d049bb133111ebULL;

inline uint64_t hmix(uint64_t x) {
    x += kC1;
    x = (x ^ (x >> 30)) * kC2;
    x = (x ^ (x >> 27)) * kC3;
    return x ^ (x >> 31);
}
inline uint64_t hcomb(uint64_t h, uint64_t v) { return hmix(h ^ (v + kC1 + (h << 6) + (h >> 2))); }

int g_fail = 0, g_checks = 0;
// Mutation switch. --mutant=1 replaces the alternative row's selector with the
// unmodified production selector, i.e. it leaves the sibling visible. The suite
// must FAIL in that mode, which is what makes the sibling-exclusion controls
// discriminating rather than decorative.
int g_mutant = 0;
void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        if (g_fail <= 24) std::printf("  FAIL  %s\n", what);
    }
}

// ---------------------------------------------------------------- world model
// Attention output is a function of (query, key set). A key is modelled by a
// content digest, so a key-set difference is directly observable and an
// identical key set implies an identical attention result for identical
// weights. No FP8/FP32 kernel arithmetic is modelled.

inline uint64_t window_content(uint64_t tag, uint32_t pos, uint32_t token) {
    return hcomb(hcomb(tag, pos), token);
}
inline uint64_t group_content(uint64_t tag, uint32_t group, uint32_t token) {
    return hcomb(hcomb(tag ^ 0x51ed270b, group), token);
}

// One run's shared KV bank: window rows, then compressed-group rows, then the
// two X08 tail slots (the alternative row's own window KV and its own latent).
struct Bank {
    uint32_t w_start = 0, w_end = 0, win_span = 0, n_run = 0, cr = 0;
    uint32_t stride = 0, total_width = 0;
    uint32_t tail_index = 0, tail_group_index = 0;
    std::vector<uint64_t> content;
    std::vector<int32_t> unpacked;

    // depth_token[d] is the token at position p0 + d, d < ring_rows.
    void build(uint32_t p0, uint32_t ring_rows, uint32_t cr_, uint64_t tag,
               const std::vector<uint32_t> &depth_token, uint32_t alt_token, bool fork) {
        cr = cr_;
        w_end = p0 + ring_rows - 1u;
        // forward.cpp:1140 anchors the window at p0, not at w_end.
        w_start = p0 >= uint32_t(kWindow) - 1u ? p0 - (uint32_t(kWindow) - 1u) : 0u;
        win_span = w_end - w_start + 1u;
        n_run = cr ? (w_end + 1u) / cr : 0u;
        stride = std::min<uint32_t>(w_end + 1u, uint32_t(kWindow)) +
                 std::min<uint32_t>(n_run, uint32_t(kIndexTopK));
        total_width = win_span + n_run;
        tail_index = total_width;
        tail_group_index = total_width + 1u;
        content.assign(total_width + 2u, 0);
        // ops::shared_kv_index reads unpacked[win_span + group]: production's
        // index map is indexed by BANK ROW, not by group.
        unpacked.assign(total_width, -1);
        auto tok_at = [&](uint32_t pos) -> uint32_t {
            if (pos < p0) return uint32_t(hmix(hcomb(tag ^ 0xC0, pos)) % uint64_t(kVocab));
            const uint32_t d = pos - p0;
            return d < depth_token.size() ? depth_token[d] : 0u;
        };
        for (uint32_t i = 0; i < win_span; ++i) {
            const uint32_t pos = w_start + i;
            content[i] = window_content(tag, pos, tok_at(pos));
        }
        for (uint32_t g = 0; g < n_run; ++g) {
            unpacked[win_span + g] = int32_t(win_span + g);
            const uint32_t last = g * cr + (cr - 1u);
            content[win_span + g] = group_content(tag, g, tok_at(last));
        }
        if (fork) {
            // The alternative row's own window KV and its own latent live in the
            // tail slots. The sibling's KV stays at its natural position slot,
            // which is exactly what makes the exclusion load-bearing.
            const uint32_t alt_pos = p0 + ring_rows - 1u;
            content[tail_index] = window_content(tag, alt_pos, alt_token);
            content[tail_group_index] = group_content(tag, cr ? alt_pos / cr : 0u, alt_token);
        }
    }
};

struct RowKeys {
    std::vector<uint64_t> contents;
    bool saw_error = false, saw_tail_window = false, saw_tail_group = false;
    uint32_t count = 0;
};

// Resolve one query row through the real hm::attention_index mask.
RowKeys resolve_row(const Bank &bank, uint32_t row_in_call, uint32_t m,
                    const std::vector<int32_t> &indices, const std::vector<uint16_t> &tree,
                    uint32_t tree_start, uint32_t n, uint32_t width) {
    hm_attention pa{};
    pa.indices = indices.data();
    pa.tree = tree.empty() ? nullptr : tree.data();
    pa.tree_start = tree_start;
    pa.m = m;
    pa.n = n;
    pa.width = width;
    RowKeys out;
    for (uint32_t i = 0; i < width; ++i) {
        const int k = hm::attention_index(pa, row_in_call, i);
        if (k == -2) out.saw_error = true;
        if (k < 0) continue;
        ++out.count;
        if (uint32_t(k) == bank.tail_index) out.saw_tail_window = true;
        if (uint32_t(k) == bank.tail_group_index) out.saw_tail_group = true;
        out.contents.push_back(bank.content[uint32_t(k)]);
    }
    std::sort(out.contents.begin(), out.contents.end());
    return out;
}

// One entry point for the alternative row's key selection so the mutation
// switch cannot drift away from the production path.
inline int32_t alt_or_mutant(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                             uint32_t cr, const int32_t *unpacked, uint32_t alt_pos,
                             uint32_t tail_index, uint32_t tail_group_index) {
    if (g_mutant == 1)
        return ops::shared_kv_index(pos, col, w_start, win_span, cr, nullptr, unpacked);
    return fork_key_index(pos, col, w_start, win_span, cr, nullptr, unpacked, true, alt_pos,
                          tail_index, tail_group_index);
}

bool same_keys(const RowKeys &a, const RowKeys &b) {
    return a.count == b.count && a.contents == b.contents;
}

// ------------------------------------------------------------------- fixture
struct Fixture {
    uint32_t p0 = 0, v = 0, cr = 0;
    uint64_t tag = 0, world_seed = 0, draft_seed = 0;
    std::vector<uint32_t> depth_token;  // depth 0..v-1
    std::vector<uint32_t> drafts;       // v-1, drafts[i] is the token at depth i+1
    uint32_t alt_token = 0;
};

Fixture make_fixture(uint32_t p0, uint32_t v, uint32_t cr, uint64_t world_seed,
                     uint64_t draft_seed) {
    Fixture f;
    f.p0 = p0;
    f.v = v;
    f.cr = cr;
    f.tag = hmix(world_seed ^ (uint64_t(p0) << 32) ^ v);
    f.world_seed = world_seed;
    f.draft_seed = draft_seed;
    f.depth_token.assign(v, 0);
    f.drafts.assign(v - 1, 0);
    f.depth_token[0] = uint32_t(hmix(hcomb(f.tag, 0xA5C0)) % uint64_t(kVocab));
    for (uint32_t i = 0; i + 1 < v; ++i) {
        f.drafts[i] = uint32_t(hmix(hcomb(draft_seed, i)) % uint64_t(kVocab));
        f.depth_token[i + 1] = f.drafts[i];
    }
    // The alternative is frozen from the DRAFTER seed only. It never observes a
    // target output, a target distribution, or any continuation.
    f.alt_token = uint32_t(hmix(hcomb(draft_seed ^ 0xFA11, 0xA17)) % uint64_t(kVocab));
    if (f.alt_token == f.drafts[v - 2]) f.alt_token = (f.alt_token + 1u) % uint32_t(kVocab);
    return f;
}

// The target is fixed by the world seed and indexed by DEPTH, so the fork
// forward and the two-forward baseline see the same prediction at the same
// position. Agreement between target and drafter is a stated modelling
// assumption, swept, never a licence to choose the proposal after the fact.
struct World {
    uint64_t seed;
    double p_accept, p_primary, p_alt;
    uint32_t fork_depth;   // the contested depth, V-1
    uint32_t other(uint32_t depth, uint32_t avoid_a, uint32_t avoid_b) const {
        uint32_t t = uint32_t(hmix(hcomb(seed ^ 0xBAD, depth)) % uint64_t(kVocab));
        for (int i = 0; i < 4 && (t == avoid_a || t == avoid_b); ++i)
            t = (t + 1u) % uint32_t(kVocab);
        return t;
    }
    uint32_t bonus(uint32_t depth) const {
        return uint32_t(hmix(hcomb(seed ^ 0xB0, depth)) % uint64_t(kVocab));
    }
    double u(uint32_t depth) const {
        return double(hmix(hcomb(seed ^ 0x1234, depth)) >> 11) * 0x1.0p-53;
    }
    // Prediction for the token at this depth, given the drafter's primary and
    // alternative proposals for it.
    uint32_t at(uint32_t depth, uint32_t primary, uint32_t alt) const {
        const double r = u(depth);
        if (depth == fork_depth) {
            if (r < p_primary) return primary;
            if (r < p_primary + p_alt) return alt;
            return other(depth, primary, alt);
        }
        if (r < p_accept) return primary;
        return other(depth, primary, alt);
    }
};

} // namespace

// ------------------------------------------------------------------ test 1
static void test_gate() {
    std::printf("[1] opt-in gate word\n");
    check(!gate_enabled(0, gate_encode(3), 0), "gate must be off without flags bit2");
    check(!gate_enabled(kGateFlag, 0, 0), "gate must reject a zero word");
    check(gate_enabled(kGateFlag, gate_encode(3), 0), "gate must accept a well-formed word");
    check(gate_fork_depth(gate_encode(3)) == 3u, "gate depth round-trip 3");
    check(gate_fork_depth(gate_encode(13)) == 13u, "gate depth round-trip 13");
    check(!gate_enabled(kGateFlag, gate_encode(3) | 0x1000u, 0), "gate must reject reserved bits");
    check(!gate_enabled(kGateFlag, gate_encode(3), 1u), "gate must reject tree_mask_hi");
    check(!gate_enabled(kGateFlag, gate_encode(3) | (2u << kGateRowsShift), 0),
          "gate must reject more than one extra row");
    check(!gate_enabled(kGateFlag, 0xBu, 0), "gate must reject a wrong magic");
    std::printf("    gate word for depth 3 = 0x%08x\n", gate_encode(3));
}

// ------------------------------------------------------------------ test 2
static void test_plan() {
    std::printf("[2] planner preconditions and the fail-closed device gate\n");
    Fixture f = make_fixture(4097u, 6u, 2u, 11, 22);
    ForkRequest req{};
    req.seq_id = 7;
    req.slot_index = 0;
    req.start_pos = f.p0;
    req.emitted = 3;
    req.rows = f.v;
    req.anchor_token = f.depth_token[0];
    req.drafts = f.drafts.data();
    req.alt_token = f.alt_token;
    req.fork_depth = f.v - 2u;
    req.row_base = 0;
    req.sp.temperature = 0.f;
    ForkLayout l = fork_layout(req.start_pos, req.rows, req.row_base);
    check(validate_fork(req, l) == ForkError::Ok, "baseline request must validate");
    check(plan_fork(req, l) == ForkError::DeviceIncomplete,
          "plan_fork must refuse while device gaps are open");
    check(!DeviceGaps::complete(), "DeviceGaps must stay open in this patch");
    check(l == fork_layout(req.start_pos, req.rows, req.row_base), "layout must be deterministic");
    check(l.alt_pos == req.start_pos + req.rows - 1u, "alt row shares the leaf position");
    check(l.alt_row == req.rows && l.primary_leaf_row == req.rows - 1u, "leaf row indices");
    check(l.ring_rows == req.rows, "only V rows own an absolute position slot");
    check(l.journal_alt == req.row_base + req.rows - 1u, "alt token rides the row journal");

    auto with = [&](void (*mutate)(ForkRequest &)) {
        ForkRequest r = req;
        mutate(r);
        return validate_fork(r, fork_layout(r.start_pos, r.rows, r.row_base));
    };
    check(with([](ForkRequest &r) { r.sp.temperature = 0.7f; }) == ForkError::NotGreedy,
          "sampled verify must be refused");
    check(with([](ForkRequest &r) { r.rows = 16u; }) == ForkError::TooManyRows,
          "V+1 > 16 must be refused");
    check(with([](ForkRequest &r) { r.fork_depth = 1u; }) == ForkError::BadDepth,
          "fork depth must be V-2");
    check(with([](ForkRequest &r) { r.alt_token = uint32_t(kVocab); }) == ForkError::BadToken,
          "alt token out of vocabulary");
    check(with([](ForkRequest &r) { r.alt_token = r.drafts[r.rows - 2u]; }) ==
              ForkError::SameAsPrimary,
          "alt equal to the primary leaf token must be refused");
    check(with([](ForkRequest &r) { r.start_pos = uint32_t(HM_CONTEXT_MAX) - 4u; }) ==
              ForkError::ContextLimit,
          "context overflow must be refused");
    check(with([](ForkRequest &r) { r.start_pos = 4096u; }) == ForkError::OddAltPosition,
          "odd alternative position must be refused");
    check(with([](ForkRequest &r) { r.prefix_capture_in_run = true; }) ==
              ForkError::PrefixCapture,
          "prefix capture inside the run must be refused");
    check(with([](ForkRequest &r) { r.emitted = 5u; r.max_tokens = 4u; }) ==
              ForkError::BadState,
          "an exhausted output budget must be refused");
}

// ------------------------------------------------------------------ test 3
static void test_default_rows() {
    std::printf("[3] production rows untouched by the patch\n");
    for (uint32_t v : {2u, 3u, 6u, 15u}) {
        Fixture f = make_fixture(8192u, v, 2u, 5, 6);
        ForkRequest req{};
        req.seq_id = 3;
        req.slot_index = 1;
        req.start_pos = f.p0;
        req.rows = f.v;
        req.anchor_token = f.depth_token[0];
        req.drafts = f.drafts.data();
        req.alt_token = f.alt_token;
        req.fork_depth = f.v - 2u;
        req.row_base = 4;
        req.sp.temperature = 0.f;
        ForkLayout l = fork_layout(req.start_pos, req.rows, req.row_base);
        std::vector<RowPlan> got(l.rows), want(f.v);
        std::vector<uint32_t> journal(l.journal_alt + 1u, 0xDEADBEEFu);
        check(materialize_rows(req, l, got.data(), journal.data(), uint32_t(journal.size())),
              "materialize_rows must succeed");
        // Independent mirror of engine.cpp:1880-1896, the unmodified planner.
        for (uint32_t k = 0; k < f.v; ++k) {
            RowPlan rp{};
            rp.seq_id = req.seq_id;
            rp.abs_pos = req.start_pos + k;
            rp.token_id = (k == 0) ? req.anchor_token : req.drafts[k - 1];
            rp.kind = 0;
            rp.slot_index = req.slot_index;
            rp.image_embed_row = UINT32_MAX;
            rp.flags = 1u | 2u;
            want[k] = rp;
        }
        check(std::memcmp(got.data(), want.data(), sizeof(RowPlan) * f.v) == 0,
              "rows 0..V-1 must be byte-identical to the unmodified planner");
        check(got[l.alt_row].abs_pos == got[l.primary_leaf_row].abs_pos,
              "alt row must sit at the primary leaf position");
        check(got[l.alt_row].token_id == f.alt_token, "alt row token");
        check(journal[l.journal_alt] == f.alt_token, "alt token must ride the row journal");
        for (uint32_t j = 1; j < f.v; ++j)
            check(journal[req.row_base + j - 1u] == got[j].token_id,
                  "every journal word must match its row");
    }
}

// ------------------------------------------------------------------ test 4
static void test_selection() {
    std::printf("[4] ancestry, sibling exclusion and the production tree mask\n");
    for (uint32_t cr : {0u, 1u, 2u}) {
        for (uint32_t v : {2u, 4u, 9u}) {
            // alt_pos = p0 + v - 1 must be even, so p0 and v must differ in parity.
            const uint32_t p0 = 4096u + (v % 2u == 0u ? 1u : 0u);
            Fixture f = make_fixture(p0, v, cr, 101, 202);
            ForkLayout l = fork_layout(p0, v, 0);
            Bank bank;
            bank.build(p0, l.ring_rows, cr, f.tag, f.depth_token, f.alt_token, true);
            fork_bind_bank(l, bank.win_span, bank.n_run);
            check(l.tail_index == bank.total_width && l.tail_group_index == bank.total_width + 1u,
                  "tail slots must follow the window and group keys");

            const uint32_t m = l.rows, width = bank.stride, n = l.tail_group_index + 1u;
            check(n - l.tree_start == 2u, "mask span must stay inside the kernel limit of 16");
            check(m <= 16u, "tree mask requires m <= 16");
            std::vector<int32_t> indices(size_t(m) * width, -1);
            std::vector<uint16_t> tree(m, 0);
            fork_tree_mask(l, m, tree.data());
            check(tree[l.alt_row] == 0b11u, "alt row must permit both tail keys");
            for (uint32_t r = 0; r < m; ++r)
                if (r != l.alt_row) check(tree[r] == 0u, "non-alt rows must mask both tail keys");
            for (uint32_t r = 0; r < m; ++r) {
                const uint32_t pos = r < l.ring_rows ? p0 + r : l.alt_pos;
                for (uint32_t c = 0; c < width; ++c)
                    indices[size_t(r) * width + c] =
                        r == l.alt_row
                            ? alt_or_mutant(pos, c, bank.w_start, bank.win_span, cr,
                                            bank.unpacked.data(), l.alt_pos, l.tail_index,
                                            l.tail_group_index)
                            : fork_key_index(pos, c, bank.w_start, bank.win_span, cr, nullptr,
                                             bank.unpacked.data(), false, l.alt_pos, l.tail_index,
                                             l.tail_group_index);
            }
            for (uint32_t r = 0; r < m; ++r) {
                RowKeys rk = resolve_row(bank, r, m, indices, tree, l.tree_start, n, width);
                check(!rk.saw_error, "no key may fall outside pa.n");
                if (r != l.alt_row) {
                    check(!rk.saw_tail_window && !rk.saw_tail_group,
                          "no production row may resolve a tail key");
                } else {
                    check(rk.saw_tail_window, "alt row must resolve its own window KV");
                    // The alt group is only reachable when it is inside the row's
                    // selectable group range (dense picks, at most kIndexTopK).
                    const uint32_t avail = cr ? (l.alt_pos + 1u) / cr : 0u;
                    const bool reachable =
                        cr == 1u && (l.alt_pos / cr) < std::min<uint32_t>(avail, uint32_t(kIndexTopK));
                    if (reachable) check(rk.saw_tail_group, "alt row must resolve its own latent");
                    if (cr != 1u) check(!rk.saw_tail_group,
                                         "only cr=1 layers can reach the alt group");
                }
            }
            // Tail-injection control: a selector that leaks a tail index into a
            // production row is caught by the mask, and only by the mask.
            {
                std::vector<int32_t> leak = indices;
                const uint32_t victim = l.fork_row ? l.fork_row - 1u : 0u;
                leak[size_t(victim) * width] = int32_t(l.tail_index);
                RowKeys masked = resolve_row(bank, victim, m, leak, tree, l.tree_start, n, width);
                RowKeys unmasked = resolve_row(bank, victim, m, leak, std::vector<uint16_t>(), 0, n,
                                               width);
                check(!masked.saw_tail_window,
                      "the tree mask must hide a leaked tail key from a production row");
                check(unmasked.saw_tail_window,
                      "without the mask the leaked tail key is visible (control)");
            }
            const uint64_t sibling = window_content(f.tag, l.alt_pos, f.drafts[v - 2u]);
            RowKeys alt_keys = resolve_row(bank, l.alt_row, m, indices, tree, l.tree_start, n, width);
            check(std::find(alt_keys.contents.begin(), alt_keys.contents.end(), sibling) ==
                      alt_keys.contents.end(),
                  "alt row must not see the sibling's window KV");

            // Negative control: the unmodified production selector on the same
            // row does expose the sibling, and the key set changes.
            std::vector<int32_t> naive(size_t(m) * width, -1);
            for (uint32_t r = 0; r < m; ++r) {
                const uint32_t pos = r < l.ring_rows ? p0 + r : l.alt_pos;
                for (uint32_t c = 0; c < width; ++c)
                    naive[size_t(r) * width + c] = ops::shared_kv_index(
                        pos, c, bank.w_start, bank.win_span, cr, nullptr, bank.unpacked.data());
            }
            std::vector<uint16_t> no_tree;
            RowKeys naive_alt = resolve_row(bank, l.alt_row, m, naive, no_tree, 0, n, width);
            check(!same_keys(alt_keys, naive_alt),
                  "sibling exclusion must change the alt row's key set");
            check(std::find(naive_alt.contents.begin(), naive_alt.contents.end(), sibling) !=
                      naive_alt.contents.end(),
                  "the unmodified selector must expose the sibling (control)");
            check(!naive_alt.saw_tail_window && !naive_alt.saw_tail_group,
                  "the unmodified selector must not know about tail slots");
        }
    }
}

// ------------------------------------------------------------------ test 5
static void test_equivalence() {
    std::printf("[5] fork step versus production step, per outcome\n");
    struct Shape { uint32_t p0, v, cr; };
    // p0 and v always differ in parity, so alt_pos = p0 + v - 1 is even.
    const Shape shapes[] = {{1u, 2u, 0u},      {1u, 4u, 2u},      {128u, 3u, 1u},
                            {4097u, 6u, 2u},  {4096u, 9u, 1u},   {65536u, 15u, 2u},
                            {100000u, 5u, 1u}, {301u, 12u, 2u},   {3u, 2u, 1u},
                            {5u, 4u, 1u},     {129u, 8u, 1u},    {2049u, 2u, 2u}};
    uint64_t cases = 0, primary = 0, alt = 0, fork_miss = 0, early = 0;
    uint64_t ctx_cmp = 0;
    for (const Shape &s : shapes) {
        for (uint32_t trial = 0; trial < 96; ++trial) {
            const uint64_t ws = 0x1000 + trial, ds = 0x7000 + trial * 7u;
            Fixture f = make_fixture(s.p0, s.v, s.cr, ws, ds);
            World world{ws ^ 0xABCD, 0.86, 0.07, 0.05, s.v - 1u};
            ForkLayout l = fork_layout(s.p0, f.v, 0);
            ForkRequest req{};
            req.seq_id = 1;
            req.slot_index = 0;
            req.start_pos = s.p0;
            req.rows = f.v;
            req.anchor_token = f.depth_token[0];
            req.drafts = f.drafts.data();
            req.alt_token = f.alt_token;
            req.fork_depth = f.v - 2u;
            req.row_base = 0;
            req.sp.temperature = 0.f;
            check(validate_fork(req, l) == ForkError::Ok, "fixture must validate");

            // ---- fork forward: one pass, V+1 rows.
            Bank fbank;
            fbank.build(s.p0, l.ring_rows, s.cr, f.tag, f.depth_token, f.alt_token, true);
            fork_bind_bank(l, fbank.win_span, fbank.n_run);
            const uint32_t m = l.rows, width = fbank.stride, n = l.tail_group_index + 1u;
            std::vector<int32_t> fi(size_t(m) * width, -1);
            std::vector<uint16_t> tree(m, 0);
            fork_tree_mask(l, m, tree.data());
            for (uint32_t r = 0; r < m; ++r) {
                const uint32_t pos = r < l.ring_rows ? s.p0 + r : l.alt_pos;
                for (uint32_t c = 0; c < width; ++c)
                    fi[size_t(r) * width + c] =
                        r == l.alt_row
                            ? alt_or_mutant(pos, c, fbank.w_start, fbank.win_span, s.cr,
                                            fbank.unpacked.data(), l.alt_pos, l.tail_index,
                                            l.tail_group_index)
                            : fork_key_index(pos, c, fbank.w_start, fbank.win_span, s.cr, nullptr,
                                             fbank.unpacked.data(), false, l.alt_pos,
                                             l.tail_index, l.tail_group_index);
            }
            std::vector<uint32_t> ftarget(m, 0);
            for (uint32_t r = 0; r < l.fork_row; ++r)
                ftarget[r] = world.at(r + 1u, f.drafts[r], f.alt_token);
            ftarget[l.fork_row] = world.at(l.ring_rows - 1u, f.drafts[l.fork_row], f.alt_token);
            ftarget[l.primary_leaf_row] = world.bonus(l.ring_rows);
            ftarget[l.alt_row] = world.bonus(l.ring_rows);

            WalkResult w = walk_two_leaf(req, l, ftarget.data(), UINT32_MAX, 0u);
            check(w.reason != StopReason::Invalid, "fork walk must produce a result");
            CommitMap cm = commit_map(req, l, w);
            check(verify_commit_map(req, l, cm), "fork commit map must verify");
            if (w.branch == 1u) ++alt;
            else if (w.branch == 0u) ++primary;
            else if (w.emitted_count == l.ring_rows - 1u) ++fork_miss;
            else ++early;

            // ---- production forward of V rows, same world.
            Bank bbank;
            bbank.build(s.p0, f.v, s.cr, f.tag, f.depth_token, f.alt_token, false);
            const uint32_t bwidth = bbank.stride;
            std::vector<int32_t> bi(size_t(f.v) * bwidth, -1);
            for (uint32_t r = 0; r < f.v; ++r)
                for (uint32_t c = 0; c < bwidth; ++c)
                    bi[size_t(r) * bwidth + c] = ops::shared_kv_index(
                        s.p0 + r, c, bbank.w_start, bbank.win_span, s.cr, nullptr,
                        bbank.unpacked.data());
            std::vector<uint32_t> btarget(f.v, 0);
            for (uint32_t r = 0; r < l.fork_row; ++r)
                btarget[r] = world.at(r + 1u, f.drafts[r], f.alt_token);
            btarget[l.fork_row] = world.at(l.ring_rows - 1u, f.drafts[l.fork_row], f.alt_token);
            btarget[l.primary_leaf_row] = world.bonus(l.ring_rows);
            const uint32_t accepted =
                greedy_commit_count(btarget.data(), f.drafts.data(), f.v, UINT32_MAX, 0u);

            // Rows 0..V-2 must see exactly the same keys in both passes.
            std::vector<uint16_t> no_tree;
            for (uint32_t r = 0; r < l.fork_row; ++r) {
                RowKeys a = resolve_row(fbank, r, m, fi, tree, l.tree_start, n, width);
                RowKeys b = resolve_row(bbank, r, f.v, bi, no_tree, 0, bbank.total_width, bwidth);
                check(same_keys(a, b), "trunk row contexts must match the production pass");
                ++ctx_cmp;
            }
            // The production leaf must also match.
            {
                RowKeys a = resolve_row(fbank, l.primary_leaf_row, m, fi, tree, l.tree_start, n, width);
                RowKeys b = resolve_row(bbank, l.primary_leaf_row, f.v, bi, no_tree, 0,
                                        bbank.total_width, bwidth);
                check(same_keys(a, b), "primary leaf context must match the production pass");
                ++ctx_cmp;
            }

            // Emitted-token comparison, scoped to what one pass can produce.
            if (accepted == f.v) {
                check(w.branch == 0u && w.emitted_count == accepted,
                      "full acceptance must take the primary branch");
                for (uint32_t i = 0; i < accepted && i < w.emitted_count; ++i)
                    check(btarget[i] == w.emitted_tokens[i], "primary path tokens must match");
            } else if (accepted == l.ring_rows - 1u) {
                // The production pass stopped at the contested depth.
                check(w.emitted_count == accepted || w.emitted_count == accepted + 1u,
                      "fork pass must emit accepted or accepted+1 tokens");
                for (uint32_t i = 0; i < accepted && i < w.emitted_count; ++i)
                    check(btarget[i] == w.emitted_tokens[i],
                          "tokens up to the contested depth must match");
                if (w.branch == 1u) {
                    // The extra token must equal what a one-row decode forward
                    // would emit for the alternative token at the same position.
                    std::vector<uint32_t> dt = f.depth_token;
                    dt.assign(l.ring_rows, 0u);
                    for (uint32_t i = 0; i < l.ring_rows - 1u; ++i) dt[i] = f.depth_token[i];
                    dt[l.ring_rows - 1u] = f.alt_token;
                    Bank dbank;
                    dbank.build(s.p0, l.ring_rows, s.cr, f.tag, dt, 0u, false);
                    const uint32_t dwidth = dbank.stride;
                    std::vector<int32_t> di(dwidth, -1);
                    for (uint32_t c = 0; c < dwidth; ++c)
                        di[c] = ops::shared_kv_index(s.p0 + l.ring_rows - 1u, c, dbank.w_start,
                                                     dbank.win_span, s.cr, nullptr,
                                                     dbank.unpacked.data());
                    RowKeys dk = resolve_row(dbank, 0, 1, di, no_tree, 0, dbank.total_width, dwidth);
                    RowKeys ak = resolve_row(fbank, l.alt_row, m, fi, tree, l.tree_start, n, width);
                    check(same_keys(dk, ak),
                          "alt row context must equal the equivalent decode row context");
                    ++ctx_cmp;
                    check(w.emitted_tokens[accepted] == world.bonus(l.ring_rows),
                          "the extra token must be the leaf bonus at that depth");
                }
            } else {
                check(w.branch == UINT32_MAX && w.emitted_count == accepted,
                      "an early mismatch must stop the fork pass identically");
                for (uint32_t i = 0; i < accepted && i < w.emitted_count; ++i)
                    check(btarget[i] == w.emitted_tokens[i], "early-mismatch tokens must match");
            }
            ++cases;
        }
    }
    std::printf("    cases=%llu primary=%llu alt=%llu fork_miss=%llu early=%llu"
                " context_comparisons=%llu\n",
                (unsigned long long)cases, (unsigned long long)primary,
                (unsigned long long)alt, (unsigned long long)fork_miss,
                (unsigned long long)early, (unsigned long long)ctx_cmp);
    check(alt > 0, "the sweep must exercise the alternative branch");
    check(primary > 0, "the sweep must exercise the primary branch");
    check(fork_miss > 0, "the sweep must exercise a contested-depth mismatch");
    check(early > 0, "the sweep must exercise an early mismatch");
}

// ------------------------------------------------------------------ test 6
static void test_collision() {
    std::printf("[6] cross-session collision controls\n");
    StepPlan plan;
    plan.spec_verify = 1;
    plan.flags = kGateFlag;
    plan.tree_lo = gate_encode(4);
    plan.tree_hi = 0;
    const uint32_t v = 6u;
    std::vector<std::vector<uint32_t>> drafts(2);
    for (uint32_t s = 0; s < 2; ++s) {
        SlotMeta sm{};
        sm.seq_id = 100u + s;
        sm.pos = 4097u + s * 1000u;
        sm.kind = 0;
        sm.flags = 1;
        sm.token_count = v + 1u;
        sm.sp.temperature = 0.f;
        sm.sp.flags = 1u;
        plan.slots.push_back(sm);
        Fixture f = make_fixture(sm.pos, v, 2u, 900 + s, 950 + s);
        drafts[s] = f.drafts;
        ForkRequest req{};
        req.seq_id = sm.seq_id;
        req.slot_index = s;
        req.start_pos = sm.pos;
        req.rows = v;
        req.anchor_token = f.depth_token[0];
        req.drafts = drafts[s].data();
        req.alt_token = f.alt_token;
        req.fork_depth = v - 2u;
        req.row_base = uint32_t(plan.rows.size());
        req.sp.temperature = 0.f;
        ForkLayout l = fork_layout(req.start_pos, req.rows, req.row_base);
        std::vector<RowPlan> rows(l.rows);
        check(materialize_rows(req, l, rows.data(), plan.spec_drafts, kSpecCompMaxRows),
              "materialize slot rows");
        for (const auto &r : rows) plan.rows.push_back(r);
    }
    check(fork_plan_consistent(plan, 0), "slot 0 must be consistent");
    check(fork_plan_consistent(plan, 1), "slot 1 must be consistent");

    const uint32_t alt0 = v;                       // alternative row of slot 0
    const uint32_t alt1 = (v + 1u) + v;            // alternative row of slot 1
    const uint32_t journal_alt0 = v - 1u;          // its journal word, base + V - 1

    StepPlan bad = plan;  // slot 1's alternative token written into slot 0's journal word
    bad.spec_drafts[journal_alt0] = bad.rows[alt1].token_id;
    check(!fork_plan_consistent(bad, 0), "journal aliasing across slots must be rejected");
    check(fork_plan_consistent(bad, 1),
          "corrupting slot 0's journal must not make slot 1 inconsistent");

    StepPlan bad2 = plan;  // alternative row mislabelled with the other slot
    bad2.rows[alt0].slot_index = 1;
    check(!fork_plan_consistent(bad2, 0), "a mislabelled alternative row must be rejected");

    StepPlan bad3 = plan;  // two slots claiming one sequence
    bad3.slots[1].seq_id = bad3.slots[0].seq_id;
    check(!fork_plan_consistent(bad3, 0), "two slots on one sequence must be rejected");

    StepPlan bad4 = plan;  // interleaved row layout
    std::swap(bad4.rows[1], bad4.rows[v + 1u]);
    check(!fork_plan_consistent(bad4, 0), "an interleaved row layout must be rejected");

    StepPlan bad5 = plan;  // alternative row moved off the primary leaf position
    bad5.rows[alt0].abs_pos += 1u;
    check(!fork_plan_consistent(bad5, 0),
          "an alternative row off the leaf position must be rejected");

    StepPlan bad6 = plan;  // a second extra row
    bad6.rows.push_back(bad6.rows[alt0]);
    bad6.slots[0].token_count += 1u;
    check(!fork_plan_consistent(bad6, 0), "a second extra row must be rejected");

    StepPlan bad7 = plan;  // alternative token equal to the primary leaf token
    bad7.rows[alt0].token_id = bad7.rows[alt0 - 1u].token_id;
    bad7.spec_drafts[alt0] = bad7.rows[alt0].token_id;
    check(!fork_plan_consistent(bad7, 0), "an alternative equal to the primary must be rejected");
}

// ------------------------------------------------------------------ test 7
static void test_cost() {
    std::printf("[7] row and pass accounting (analytic; no hardware claim)\n");
    // Bytes an extra row adds to one pass, from production constants only:
    // one extra row through the per-layer TP allreduce plus one extra head row.
    const double allreduce = double(kLayers) * double(kHidden) * 2.0; /* BF16 wire */
    const double head = double(kVocab) * 4.0;                        /* FP32 logits */
    const double row_bytes = allreduce + head;
    std::printf("    extra row: allreduce %.0f B + head %.0f B = %.0f B\n", allreduce, head,
                row_bytes);
    std::printf("    row-scaled bytes are charged in full on every step, taken or not.\n");
    std::printf("    active weight bytes per pass are NOT derivable from these sources"
                " (needs the model manifest), so no speedup ratio is claimed here.\n");
    for (uint32_t v : {2u, 4u, 8u, 15u}) {
        std::printf("    V=%-3u fork pass: %2u rows.  production pass: %2u rows."
                    "  alt branch saves the next pass.\n",
                    v, v + 1u, v);
        check(v + 1u <= kMaxForkRows, "V+1 must stay inside the tree-mask row limit");
    }
    std::printf("    falsifiable condition: P(alt) * (cost of one decode pass) >"
                " (cost of one extra row).\n");
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], "--mutant=", 9) == 0) g_mutant = std::atoi(argv[i] + 9);
    std::printf("X08 two-leaf verify differential (host, patched production sources)%s\n",
                g_mutant ? "  [MUTANT: sibling left visible]" : "");
    test_gate();
    test_plan();
    test_default_rows();
    test_selection();
    test_equivalence();
    test_collision();
    test_cost();
    std::printf("\nchecks=%d failures=%d\n", g_checks, g_fail);
    std::printf("%s\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS");
    return g_fail ? 1 : 0;
}
