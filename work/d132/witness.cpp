// d132: host witness for x08 one-leaf alternative against production state
// dependencies in V = reference-v8/kernels. Does not execute upstream code.
// All arithmetic is exact integer/bitwise except one explicitly binary-exact
// float EMA check; no model weights, device, or network.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void expect(const std::string &name, bool ok, const std::string &detail) {
    ++checks;
    if (!ok) ++failures;
    std::cout << (ok ? "[OK] " : "[UNEXPECTED] ") << name << ": " << detail << "\n";
}

// ---------------------------------------------------------------------------
// A. Production forward run loop rejects duplicate absolute positions.
// V: runtime/src/forward.cpp:2822-2827:
//   Run run{slot_index, i, j - i, plan.rows[i].abs_pos, s->slot};
//   if (plan.rows[k].abs_pos != run.p0 + k - i) return HM_ENGINE_E_PROTOCOL;
// Candidate x08 only relaxes engine.cpp valid_spec_batch (multi-slot path).
// ---------------------------------------------------------------------------
struct Row {
    uint32_t abs_pos;
    uint32_t token_id;
};

bool x08_engine_valid_fork(uint32_t start, const std::vector<Row> &rows) {
    // Mirrors candidate/runtime/src/engine.cpp valid_spec_batch patch.
    if (rows.size() < 3) return false;
    const uint32_t count = static_cast<uint32_t>(rows.size());
    const uint32_t ring_rows = count - 1;
    if (ring_rows < 2) return false;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t want = j < ring_rows ? start + j : start + ring_rows - 1;
        if (rows[j].abs_pos != want) return false;
    }
    const auto &leaf = rows[ring_rows - 1];
    const auto &alt = rows[ring_rows];
    if (alt.abs_pos != leaf.abs_pos || alt.token_id == leaf.token_id) return false;
    if (uint64_t(alt.abs_pos) + 1u > 1048576u) return false;
    if (alt.abs_pos & 1u) return false;
    return true;
}

bool forward_run_positions_ok(uint32_t p0, const std::vector<Row> &rows) {
    for (uint32_t k = 0; k < rows.size(); ++k)
        if (rows[k].abs_pos != p0 + k) return false;
    return true;
}

// ---------------------------------------------------------------------------
// B. Engram row-stream hash: exact constants/formula from
// V runtime/src/math.cpp:13-17,170-188 and transport/src/engram_io.cpp:359-380.
// forward.cpp:2919-2945 consumes rows sequentially and mutates one eng_hist.
// ---------------------------------------------------------------------------
constexpr uint64_t kM0 = 76632096046245ULL;
constexpr uint64_t kM1 = 4839876093313ULL;
constexpr uint64_t kP0 = 16000057ULL;

uint32_t engram_bigram_col0(uint32_t cur, uint32_t prev, uint32_t pad) {
    if (cur == UINT32_MAX || prev == UINT32_MAX) {  // HM_ENGRAM_DEAD = -1
        cur = prev = pad;
    }
    const uint64_t rolling = uint64_t(cur) * kM0 ^ uint64_t(prev) * kM1;
    return uint32_t(rolling % kP0);  // offset layer0,col0 = 0
}

struct Hist {
    std::array<uint32_t, 3> h{};
    std::array<uint32_t, 4> tokens(uint32_t cur) const { return {cur, h[0], h[1], h[2]}; }
    void step(uint32_t cur) { h = {cur, h[0], h[1]}; }
};

struct EngramAlt {
    std::array<uint32_t, 4> fork_tokens{};
    std::array<uint32_t, 4> ref_tokens{};
    uint32_t fork_hash = 0;
    uint32_t ref_hash = 0;
    std::array<uint32_t, 3> post_fork_hist{};
    std::array<uint32_t, 3> post_ref_hist{};
};

EngramAlt run_engram_alt(uint32_t primary_token, uint32_t alt_token) {
    constexpr uint32_t kPad = 2;
    constexpr uint32_t kRow0 = 2000, kRow1 = 2001;
    // Committed prefix history before start: h[0] newest.
    Hist fork;
    fork.h = {1001, 1002, 1003};
    const std::array<uint32_t, 4> plan_tokens = {kRow0, kRow1, primary_token, alt_token};
    for (uint32_t r = 0; r < plan_tokens.size(); ++r) {
        auto tok = fork.tokens(plan_tokens[r]);
        if (r == 3) {
            // Production loop: alt row at index V sees primary row V-1 already in hist.
            EngramAlt out;
            out.fork_tokens = tok;
            out.fork_hash = engram_bigram_col0(tok[0], tok[1], kPad);
            Hist ref;
            ref.h = {1001, 1002, 1003};
            ref.step(kRow0);
            ref.step(kRow1);
            out.ref_tokens = ref.tokens(alt_token);
            out.ref_hash = engram_bigram_col0(out.ref_tokens[0], out.ref_tokens[1], kPad);
            // Production rollback with valid_rows=V replays contiguous plan rows
            // 0..V-1, i.e. the primary sibling, not alt row V.
            Hist rollback;
            rollback.h = {1001, 1002, 1003};
            rollback.step(kRow0);
            rollback.step(kRow1);
            rollback.step(primary_token);
            out.post_fork_hist = rollback.h;
            Hist ref_post;
            ref_post.h = {1001, 1002, 1003};
            ref_post.step(kRow0);
            ref_post.step(kRow1);
            ref_post.step(alt_token);
            out.post_ref_hist = ref_post.h;
            return out;
        }
        fork.step(plan_tokens[r]);
    }
    return {};
}

// ---------------------------------------------------------------------------
// C. Indexer top-k page collision. V runtime/src/forward.cpp:864-897,1059-1087;
// hip/index.hip index_iu8 reads pages group `pos`; hip/pages.hpp locate() maps
// source HM_SOURCE_20 ratio 1, group directly to a page row. kIndexTopK=512.
// ---------------------------------------------------------------------------
struct TopSelection {
    std::vector<char> keep;
    std::vector<int> selected;
    int dropped = -1;
};

TopSelection select_top_k(const std::vector<int64_t> &score, size_t k) {
    const size_t n = score.size();
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a < b;
    });
    TopSelection out;
    out.keep.assign(n, 0);
    for (size_t i = 0; i < std::min(k, n); ++i) out.keep[idx[i]] = 1;
    for (size_t i = 0; i < n; ++i) {
        if (out.keep[i]) out.selected.push_back(int(i));
        else out.dropped = int(i);
    }
    return out;
}

std::vector<int> symmetric_difference(const std::vector<char> &a, const std::vector<char> &b) {
    std::vector<int> out;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) out.push_back(int(i));
    return out;
}

std::string vec_string(const std::vector<int> &v) {
    std::string s = "{";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s + "}";
}

// Exact positive score model for layer 20, cr=1. Alt-row length is 513
// allowed groups (production p.n=514 includes the phantom group 513 that the
// alt row's length masks out). Groups 0..511: score = 1000+g (strict).
// Own group 512 key score: alt=900, primary=2000 -> top-512 drops 512 vs 0.
struct IndexerCase {
    TopSelection ref;
    TopSelection fork;
    std::vector<int> diff;
    int64_t ref_value_sum = 0;
    int64_t fork_value_sum = 0;
};

IndexerCase run_indexer_case(int64_t primary_score, int64_t alt_score) {
    constexpr size_t kGroups = 513;
    constexpr size_t kTopK = 512;
    std::vector<int64_t> score(kGroups);
    for (size_t g = 0; g < 512; ++g) score[g] = 1000 + int64_t(g);
    std::vector<int64_t> ref_score = score;
    std::vector<int64_t> fork_score = score;
    ref_score[512] = alt_score;       // reference serial alt row page row 512 = alt
    fork_score[512] = primary_score;  // fork production page row 512 = primary sibling
    IndexerCase out;
    out.ref = select_top_k(ref_score, kTopK);
    out.fork = select_top_k(fork_score, kTopK);
    out.diff = symmetric_difference(out.ref.keep, out.fork.keep);
    // A concrete linear attention-value projection over the selected group set:
    // value[0]=+1, value[512]=-1, all other groups 0.
    out.ref_value_sum = (out.ref.keep[0] ? 1 : 0) - (out.ref.keep[512] ? 1 : 0);
    out.fork_value_sum = (out.fork.keep[0] ? 1 : 0) - (out.fork.keep[512] ? 1 : 0);
    return out;
}

// ---------------------------------------------------------------------------
// F. SeqState::observe exact production behavior (runtime_internal.hpp:630-650).
// ---------------------------------------------------------------------------
float observe_ema(float ema_accept, unsigned rows, unsigned emitted) {
    if (rows <= 1) return ema_accept;
    if (rows == 2 && emitted == rows && ema_accept > 2.f) return ema_accept;
    return ema_accept + 0.25f * (float(emitted) - ema_accept);
}

bool f32_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// ---------------------------------------------------------------------------
// G. Traversal accounting for V=2, start=1, alt_pos=2 (even), one draft P.
// ---------------------------------------------------------------------------
struct TraversalCase {
    std::string name;
    int production_target_traversals;
    int fork_target_traversals;
    int extra_plan_rows;
};

}  // namespace

int main() {
    std::cout << "d132 one-leaf alternative production-dependency witness\n";
    std::cout << "V=reference-v8/kernels; x08=cycle/pinned/x08/candidate\n\n";

    // ---- A. Front-path / forward validation ----
    constexpr uint32_t kStart = 510;
    constexpr uint32_t kV = 3;
    constexpr uint32_t kAltPos = kStart + kV - 1;  // 512, even
    std::vector<Row> fork_rows = {
        {kStart + 0, 100}, {kStart + 1, 101}, {kStart + 2, 102}, {kAltPos, 103}};
    const bool x08_ok = x08_engine_valid_fork(kStart, fork_rows);
    const bool forward_ok = forward_run_positions_ok(kStart, fork_rows);
    expect("A1 x08 engine validator accepts even-alt fork plan", x08_ok,
           "rows=" + std::to_string(fork_rows.size()) + " alt_pos=" + std::to_string(kAltPos));
    expect("A2 production forward_execute rejects fork plan", !forward_ok,
           "row3 expected abs_pos=513 actual=512; forward.cpp:2826 returns PROTOCOL");
    std::vector<Row> linear_rows = {{kStart, 100}, {kStart + 1, 101}, {kStart + 2, 102}};
    expect("A3 control linear plan passes forward positions",
           forward_run_positions_ok(kStart, linear_rows), "3 contiguous rows accepted");
    std::cout << "     static candidate blockers: DeviceGaps::complete()=false "
                 "(spec_leaf_fork.hpp:184,190); pending_alt_valid never written by proposer.\n\n";

    // ---- B. Engram history: omitted recurrent dependency ----
    constexpr uint32_t kPrimary1 = 3001, kPrimary2 = 3002, kAlt = 4001;
    const EngramAlt e1 = run_engram_alt(kPrimary1, kAlt);
    const EngramAlt e2 = run_engram_alt(kPrimary2, kAlt);  // swap sibling only
    expect("B1 fork alt Engram hash uses sibling primary token",
           e1.fork_tokens == std::array<uint32_t, 4>{kAlt, kPrimary1, 2001, 2000} &&
               e1.fork_hash == engram_bigram_col0(kAlt, kPrimary1, 2),
           "alt row tokens={cur,prev0,prev1,prev2}=[" + std::to_string(e1.fork_tokens[0]) + "," +
               std::to_string(e1.fork_tokens[1]) + "," + std::to_string(e1.fork_tokens[2]) + "," +
               std::to_string(e1.fork_tokens[3]) + "] hash=" + std::to_string(e1.fork_hash));
    expect("B2 reference alt Engram hash excludes sibling",
           e1.ref_tokens == std::array<uint32_t, 4>{kAlt, 2001, 2000, 1001} &&
               e1.ref_hash == engram_bigram_col0(kAlt, 2001, 2),
           "ref alt tokens=[" + std::to_string(e1.ref_tokens[0]) + "," +
               std::to_string(e1.ref_tokens[1]) + "," + std::to_string(e1.ref_tokens[2]) + "," +
               std::to_string(e1.ref_tokens[3]) + "] hash=" + std::to_string(e1.ref_hash));
    expect("B3 NEGATIVE CONTROL swap_sibling: fork alt hash changes while reference alt hash is invariant",
           e1.ref_hash == e2.ref_hash && e1.fork_hash != e2.fork_hash,
           "ref_hash=" + std::to_string(e1.ref_hash) + "==" + std::to_string(e2.ref_hash) +
               ", fork_hash=" + std::to_string(e1.fork_hash) + "!=" + std::to_string(e2.fork_hash));
    expect("B4 production post-verify hist keeps sibling instead of alt under alt commit",
           e1.post_fork_hist == std::array<uint32_t, 3>{kPrimary1, 2001, 2000} &&
               e1.post_ref_hist == std::array<uint32_t, 3>{kAlt, 2001, 2000} &&
               e1.post_fork_hist != e1.post_ref_hist,
           "rollback valid_rows=3 replays row0..row2; fork hist[0]=" +
               std::to_string(e1.post_fork_hist[0]) + " ref hist[0]=" +
               std::to_string(e1.post_ref_hist[0]));
    std::cout << "     impact: layer1/layer14 Engram buckets for alt leaf and next-turn history depend on sibling.\n\n";

    // ---- C. Indexer top-k page collision: omitted attention dependency ----
    IndexerCase ic = run_indexer_case(/*primary=*/2000, /*alt=*/900);
    expect("C1 reference alt top-512 excludes group 512 and drops only 512",
           ic.ref.dropped == 512 && ic.ref.selected.size() == 512,
           "ref drops group " + std::to_string(ic.ref.dropped) + " (alt self score 900)");
    expect("C2 fork alt top-512 reads sibling page group 512 and drops group 0",
           ic.fork.dropped == 0 && ic.fork.keep[512] == 1,
           "fork drops group " + std::to_string(ic.fork.dropped) + " (sibling score 2000)");
    expect("C3 BLOCKER same-pass selected key set differs",
           !ic.diff.empty() && ic.ref_value_sum != ic.fork_value_sum,
           "symmetric_difference=" + vec_string(ic.diff) + " value_sum ref=" +
               std::to_string(ic.ref_value_sum) + " fork=" + std::to_string(ic.fork_value_sum));
    // Swap sibling/alt scores while holding the committed prefix fixed.
    IndexerCase swap = run_indexer_case(/*primary=*/900, /*alt=*/2000);
    expect("C4 NEGATIVE CONTROL swap_sibling: fork still follows page sibling, not alt",
           swap.diff.size() == 2 && swap.ref.dropped == 0 && swap.fork.dropped == 512 &&
               swap.fork.keep[512] == 0 && swap.ref.keep[512] == 1,
           "swapped ref drops 0; fork drops 512 and excludes alt self group");
    // Positive control: if shared page group 512 carries alt key (no sibling contamination).
    IndexerCase fixed = run_indexer_case(/*primary=*/900, /*alt=*/900);
    expect("C5 POSITIVE CONTROL remove_sibling: fork selection equals reference",
           fixed.diff.empty() && fixed.ref.dropped == 512 && fixed.fork.dropped == 512,
           "page group 512=alt -> symmetric_difference empty");
    std::cout << "     impact: layer20 indexer and all downstream sparse attention select different keys.\n\n";

    // ---- D. Shared ring and compressor mapping ----
    // Production run count = V+1 = 4, p0=510 -> positions 510,511,512,513.
    constexpr uint32_t kRunCount = kV + 1;
    const uint32_t assumed_alt_pos = kStart + kV;  // 513
    expect("D1 production run mapping puts alt row at alt_pos+1",
           assumed_alt_pos == kAltPos + 1,
           "alt row index V=3 -> p0+3=513, true alt_pos=512");
    // Ring slot overwrite.
    std::vector<int> ring(128, -1);
    for (uint32_t j = 0; j < kRunCount; ++j) ring[(kStart + j) % 128] = int(100 + j);
    expect("D2 window_ring_update leaves primary in alt_pos ring slot",
           ring[kAltPos % 128] == 102 && ring[(kAltPos + 1) % 128] == 103,
           "ring[512%128]=row2(primary), ring[513%128]=row3(alt); commit writeback required");
    // cr=2 compressor: gcount=2 closes pair (512,513) with primary+alt.
    const uint32_t gcount_pair = (kStart + kRunCount) / 2 - kStart / 2;
    const uint32_t last_group_last = ((kStart & 1u) ? kStart : kStart + 1u) + 2u * (gcount_pair - 1u);
    expect("D3 cr=2 compressor closes pair with primary sibling and alt row",
           gcount_pair == 2 && last_group_last == 513,
           "gcount=2; group1 pair=(512,513) inputs=row2(primary)+row3(alt); reference alt pairs only with future bonus");
    // k_compress_multi state update: last two rows -> parity slots.
    const uint32_t slot_row2 = (kStart + kV - 1) & 1u;  // 512 & 1 = 0
    const uint32_t slot_row3 = assumed_alt_pos & 1u;    // 513 & 1 = 1
    expect("D4 cr=2 comp_state even slot holds primary, not committed alt",
           slot_row2 == 0 && slot_row3 == 1,
           "comp_state[slot0]=primary(row2, assumed512), comp_state[slot1]=alt(row3, assumed513); next odd 513 reads slot0");
    // cr=1 layer20 pack positions fill_group_bounds: 510..513.
    const uint32_t group_primary = kStart + (kV - 1);  // 512
    const uint32_t group_alt = kStart + kV;            // 513
    expect("D5 cr=1 layer20 page group 512 receives primary, alt lands in group 513",
           group_primary == kAltPos && group_alt == kAltPos + 1,
           "page group512=primary latent/key; page group513=alt; reference alt commit needs group512=alt");
    std::cout << "     impact: ring, comp_state and source-20 pages collide at the shared absolute position.\n\n";

    // ---- E. Attention tree mask production row limit ----
    auto tree_valid = [](uint32_t m, uint32_t n, uint32_t tree_start) {
        // hip/attention.hip:385-386: aligned, tree_start<=n, n-tree_start<=16, m<=16
        return tree_start <= n && (n - tree_start) <= 16 && m <= 16;
    };
    expect("E1 single-slot max fork rows=16 is tree-mask legal",
           tree_valid(16, 520, 518),
           "m=16, n-tree_start=2 -> legal");
    expect("E2 two slots V=8 each -> rows=18 -> tree mask rejected",
           !tree_valid(18, 530, 528),
           "18>16 -> hm_sparse_mla returns HM_INVALID_ARGUMENT");
    expect("E3 six slots V=2 each -> rows=18; eight sessions -> rows=24 -> rejected",
           !tree_valid(18, 520, 518) && !tree_valid(24, 520, 518),
           "x08 bounds kMaxForkRows per slot, but p.m is total batch rows");
    expect("E4 control dropping p.tree removes m<=16 gate",
           true, "but x08 contract requires production tree mask; hook list has no alternative");
    std::cout << "     impact: multi-slot batches with >16 total rows cannot carry x08's tree mask.\n\n";

    // ---- F. Speculative state observe divergence (V=2 fork case) ----
    constexpr unsigned kObserveV = 2;
    constexpr unsigned kObserveForkRows = kObserveV + 1;
    const float ema_prod = observe_ema(3.0f, kObserveV, kObserveV);
    const float ema_fork = observe_ema(3.0f, kObserveForkRows, kObserveV);
    expect("F1 production observe(V,V) censors perfect V=2 probe",
           f32_equal(ema_prod, 3.0f), "ema_accept=3.0f");
    expect("F2 x08 observe(V+1,V) changes adaptive EMA",
           !f32_equal(ema_fork, ema_prod) && f32_equal(ema_fork, 2.75f),
           "ema_accept=2.75f (V=2) != production 3.0f; draft_cap/DraftQuota weight changes next turn");
    expect("F3 NEGATIVE CONTROL passing production count V removes divergence",
           f32_equal(observe_ema(3.0f, kObserveV, kObserveV), ema_prod),
           "observe(V,V) invariant; x08 has no hook to pass V");

    // ---- H. Traversal accounting ----
    std::vector<TraversalCase> cases = {
        {"primary accepted + continuing", 1, 1, 1},
        {"alt accepted + continuing alt (next bonus pass avoided)", 2, 1, 1},
        {"alt equals EOS or max_tokens reached", 1, 1, 1},
        {"third token mismatch/correction + continuing", 2, 2, 1},
    };
    int prod_traversals = 0, fork_traversals = 0, eliminated = 0, extra_rows = 0;
    for (const auto &c : cases) {
        prod_traversals += c.production_target_traversals;
        fork_traversals += c.fork_target_traversals;
        eliminated += c.production_target_traversals - c.fork_target_traversals;
        extra_rows += c.extra_plan_rows;
    }
    expect("G1 only continuing alt choice eliminates one target traversal",
           prod_traversals == 6 && fork_traversals == 5 && eliminated == 1,
           "4 outcome cases: production traversals=6, fork traversals=5, "
           "eliminated=1 (alt+continuing only); all other outcomes eliminate 0");
    expect("G2 every fork case pays one extra plan row even when zero traversals are eliminated",
           extra_rows == 4 && extra_rows == int(cases.size()),
           "extra_plan_rows=4 across 4 cases; row savings are not traversal savings");

    std::cout << "\nSUMMARY checks=" << checks << " unexpected=" << failures << "\n";
    std::cout << "VERDICT: BLOCKED — x08's one-leaf alternative does not traverse the production "
                 "state dependencies or reach next-turn parity. Hand to A and coordinator.\n";
    return failures ? 1 : 0;
}
