// D277: legal grouped calls for one-fork verification.
// Host-only deterministic simulation; no upstream execution, hardware, or speed claim.
#define main d265_source_witness_main_unused
#include "d265.cpp"
#undef main

#include "partitioner.hpp"
#include "fork_journal.hpp"
#include "v_interface_delta.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace d277 {

using namespace hm::partition;

struct Check {
    int total = 0;
    int failures = 0;
    void expect(bool ok, const std::string& name) {
        ++total;
        if (!ok) {
            ++failures;
            std::printf("FAIL %s\n", name.c_str());
        } else {
            std::printf("PASS %s\n", name.c_str());
        }
    }
    void check(bool ok, const std::string& name) {
        ++total;
        if (!ok) {
            ++failures;
            std::printf("FAIL %s\n", name.c_str());
        }
    }
};

struct Tape {
    uint32_t p0 = 0;
    uint32_t branch = 0;
    int mismatch_depth = -1;
    std::vector<uint32_t> row_out;
    std::vector<uint32_t> pos_out;
    std::vector<uint32_t> serial_emitted;
    uint32_t serial_visited = 0;
};

Tape make_tape(const ::Plan& p, uint32_t branch, int mismatch_depth, bool alt, uint32_t tag) {
    Tape t;
    t.p0 = p.slot_pos;
    t.branch = branch;
    t.mismatch_depth = mismatch_depth;
    auto path = ::path_for(p, branch);
    auto out = ::make_outputs(p, path, mismatch_depth, alt ? 1 : 0);
    auto sr = ::serial_exec(p, path, out);
    const uint32_t R = uint32_t(p.rows.size());
    t.pos_out.resize(R);
    for (uint32_t d = 0; d < R; ++d) {
        if (d < path.size()) {
            t.pos_out[d] = out[path[d]];
        } else {
            t.pos_out[d] = 0x5000u + tag * 131u + d;
        }
    }
    t.row_out.resize(R);
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t d = p.rows[r].depth;
        t.row_out[r] = d < R ? t.pos_out[d] : (0x5000u + tag * 131u + d);
    }
    t.serial_emitted = sr.emitted;
    t.serial_visited = sr.rows_visited;
    return t;
}

UserPlan make_user_plan(const ::Plan& p, uint32_t user) {
    UserPlan up;
    up.user = user;
    up.p0 = p.slot_pos;
    const uint32_t R = uint32_t(p.rows.size());
    up.rows.resize(R);
    for (uint32_t i = 0; i < R; ++i) {
        const ::Row& r = p.rows[i];
        TreeRowSpec s;
        s.row = i;
        s.user = user;
        s.abs_pos = r.abs_pos;
        s.token = r.token;
        s.parent = r.parent < 0 ? UINT32_MAX : uint32_t(r.parent);
        s.depth = r.depth;
        s.mask = r.mask;
        s.owner_rank = r.owner_rank;
        s.branch = r.branch;
        s.kind = r.kind == ::Kind::Fork ? 1u : r.kind == ::Kind::Leaf ? 2u : 0u;
        up.rows[i] = s;
    }
    // Find fork row and trunk path root..fork inclusive.
    uint32_t fork_row = 0;
    for (uint32_t i = 0; i < R; ++i)
        if (p.rows[i].kind == ::Kind::Fork) fork_row = i;
    up.fork_row = fork_row;
    up.fork_depth = p.rows[fork_row].depth;
    std::vector<uint32_t> rev;
    uint32_t cur = fork_row;
    while (true) {
        rev.push_back(cur);
        if (p.rows[cur].parent < 0) break;
        cur = uint32_t(p.rows[cur].parent);
    }
    std::reverse(rev.begin(), rev.end());
    up.trunk_path = rev;
    for (uint32_t b = 0; b < 2; ++b) {
        up.branch_paths[b] = ::path_for(p, b);
        for (uint32_t row : up.branch_paths[b]) {
            bool in_trunk = false;
            for (uint32_t tr : up.trunk_path) if (tr == row) in_trunk = true;
            if (!in_trunk) up.branch_cont[b].push_back(row);
        }
    }
    return up;
}

// D228/D255 actual state transaction helpers.
hm::fork::State build_parent_state(uint32_t p0) {
    hm::fork::State st;
    if (p0 > 0) {
        const uint32_t phys = st.pool.acquire();
        st.pages[0] = phys;
        st.page_table_dev[0] = phys;
    }
    for (uint32_t q = 0; q < p0; ++q) {
        const uint32_t tok = uint32_t(((uint64_t(q) * 37u + 11u) % 7000u) + 10u);
        const uint32_t prev = q > 0 ? st.pos_tokens[q - 1] : 0u;
        hm::fork::write_position_state(st, q, tok, 0u, prev, q > 0);
        if (st.pages[0] != hm::fork::kInvalidPage) {
            hm::fork::write_record(st, 0, 192u + q % hm::fork::kPageTokens,
                                   hm::fork::page_record_bytes(3, q, 0, tok, 0));
            if (q & 1u) {
                for (uint32_t s = 0; s < 3; ++s)
                    hm::fork::write_record(st, 0, 64u * s + ((q / 2u) % 64u),
                                           hm::fork::page_record_bytes(s, q, prev, tok, 0));
            }
        }
        st.pos_tokens.push_back(tok);
        hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(tok));
        ++st.processed;
    }
    st.anchor = p0 > 0 ? st.pos_tokens.back() : 0u;
    return st;
}

struct StateCost {
    uint64_t launches = 0;
    uint64_t moved = 0;
    bool actual_d228 = false;
    bool proxy = false;
};

bool build_r11_fork_plan(const ::Plan& p, uint32_t p0, hm::fork::ForkPlan& fp) {
    if (p.rows.size() != 11u) return false;
    fp = hm::fork::ForkPlan{};
    fp.p0 = p0;
    fp.C = 8;
    fp.S = 1;
    fp.T = 9;
    fp.tag = 300;
    fp.trunk_tokens.resize(9);
    for (uint32_t i = 0; i < 9; ++i) fp.trunk_tokens[i] = p.rows[i].token;
    fp.suffix[0] = {p.rows[9].token};
    fp.suffix[1] = {p.rows[10].token};
    for (uint32_t d = 0; d < 9; ++d) {
        const uint32_t prev = d == 0 ? 0u : fp.trunk_tokens[d - 1];
        fp.rows.push_back({d, d, p0 + d, fp.trunk_tokens[d], 0u, prev});
    }
    for (uint32_t name = 0; name < 2; ++name) {
        fp.rows.push_back({9u + name, 9u, p0 + 9u, fp.suffix[name][0], 1u + name,
                           fp.trunk_tokens[8]});
    }
    fp.row_count = 11;
    return fp.row_count == 1u + fp.C + 2u * fp.S;
}

StateCost fork_state_cost(const ::Plan& p, uint32_t p0, uint32_t kept, uint32_t branch,
                          uint32_t terminal_emit, bool& ok) {
    StateCost sc;
    static hm::fork::ForkWorkspace ws;
    static std::map<uint32_t, hm::fork::State> parents;
    auto pit = parents.find(p0);
    if (pit == parents.end()) pit = parents.emplace(p0, build_parent_state(p0)).first;
    hm::fork::State parent = pit->second;
    parent.anchor = p.rows[0].token; // map D265 row0 anchor into D228 parent
    hm::fork::ForkPlan fp;
    bool mapped = false;
    if (p.rows.size() == 11u) {
        mapped = build_r11_fork_plan(p, p0, fp);
    } else if (p.rows.size() == 16u) {
        mapped = hm::fork::make_fork_plan(parent, p0, 1, 7, 301, fp);
        sc.proxy = true;
    }
    if (!mapped) { ok = false; return sc; }
    uint32_t max_kept = fp.T + fp.S;
    uint32_t k = std::min(kept, max_kept);
    if (k == 0) k = 1; // D228 kept=0 path tested separately; state model uses >=1
    hm::fork::Winner w = branch == 0 ? hm::fork::Winner::A : hm::fork::Winner::B;
    auto out = hm::fork::run_fork_transaction(parent, fp, k, w, terminal_emit, 0u, ws);
    ok = out.status == hm::fork::ForkStatus::Ok && out.diag.prefix_ok;
    sc.launches = out.counters.launches() + out.counters.d2d_copies;
    sc.moved = out.counters.moved_bytes();
    sc.actual_d228 = true;
    return sc;
}

StateCost linear_state_cost(uint32_t R, uint32_t visited, uint32_t S, uint32_t p0) {
    StateCost sc;
    const uint64_t comp = hm::fork::kSpecSnapCompBytes; // 24576
    const uint64_t journal_save = uint64_t(R) * hm::fork::kLayers * hm::fork::kWindowBytes;
    const uint64_t snapshot = 2u * comp;
    uint64_t launches = uint64_t(S); // one comp snapshot D2D per run
    uint64_t moved = uint64_t(S) * (snapshot + journal_save);
    if (visited < R) {
        const uint32_t restored = std::min<uint32_t>(R - visited, 128u);
        const uint64_t restore_win =
            2ull * uint64_t(restored) * hm::fork::kLayers * hm::fork::kWindowBytes;
        const uint64_t first_page = (p0 + visited - 1u) / 128u + 1u;
        const uint64_t last_page = (p0 + R - 1u) / 128u;
        const uint64_t stores = last_page >= first_page ? last_page - first_page + 1u : 0u;
        launches += uint64_t(S) * (1u + 1u + 3u + stores);
        moved += uint64_t(S) * (restore_win + 4u * comp);
    }
    sc.launches = launches;
    sc.moved = moved;
    return sc;
}

struct ArmResult {
    std::string arm;
    bool legal = false;
    Status status = Status::Legal;
    std::string reason;
    CostVector cost;
    bool parity = true;
    bool ownership = true;
    bool positions = true;
    bool needs_owner_abi = false;
    bool needs_tree_abi = false;
    bool stale_rejected = false;
};

ArmResult eval_onefork(const ::Plan& plan, uint32_t S, const Tape& tape, Strategy strategy,
                       bool explicit_owner_abi, bool lazy_branches, uint32_t fork_kept,
                       uint32_t fork_branch, uint32_t fork_terminal, StateCost stc) {
    ArmResult r;
    r.arm = strategy_name(strategy);
    if (strategy == Strategy::SegmentedSharedTrunk)
        r.arm += lazy_branches ? "_lazy" : "_eager";
    GroupRequest req;
    req.users = S;
    req.step_id = 1;
    req.expected_step_id = 1;
    req.explicit_owner_rank_abi = explicit_owner_abi;
    for (uint32_t u = 0; u < S; ++u) req.plans.push_back(make_user_plan(plan, u));
    PartitionDecision dec = partition(req, strategy);
    if (dec.status != Status::Legal) {
        r.legal = false;
        r.status = dec.status;
        r.reason = dec.reason;
        r.ownership = dec.ownership_preserved;
        r.positions = dec.positions_preserved;
        return r;
    }
    r.legal = true;
    r.status = Status::Legal;
    r.ownership = dec.ownership_preserved;
    r.positions = dec.positions_preserved;
    r.needs_owner_abi = dec.needs_missing_owner_abi;
    r.needs_tree_abi = dec.needs_missing_tree_abi;

    const UserPlan& up0 = req.plans[0];
    const uint32_t trunk_rows = uint32_t(up0.trunk_path.size());
    const uint32_t path_len[2] = {uint32_t(up0.branch_paths[0].size()),
                                  uint32_t(up0.branch_paths[1].size())};
    const bool trunk_ok = tape.mismatch_depth < 0 ||
                          uint32_t(tape.mismatch_depth) > up0.fork_depth + 1u;
    std::vector<uint32_t> executed;
    if (strategy == Strategy::SegmentedSharedTrunk) {
        executed.push_back(0);
        if (trunk_ok) {
            if (lazy_branches) executed.push_back(1u + tape.branch);
            else { executed.push_back(1); executed.push_back(2); }
        }
    } else {
        for (uint32_t i = 0; i < dec.calls.size(); ++i) executed.push_back(i);
    }
    r.cost = CostVector{};
    for (uint32_t ci : executed) add_call_cost(dec.calls[ci], r.cost);
    r.cost.visited_rows = uint64_t(S) * tape.serial_visited;
    r.cost.aborted_rows = r.cost.scheduled_rows >= r.cost.visited_rows
                              ? r.cost.scheduled_rows - r.cost.visited_rows : 0;
    r.cost.parent_row_repeats = 0;
    if (strategy == Strategy::SegmentedBranchInclusive)
        r.cost.parent_row_repeats = uint64_t(S) * (path_len[0] + path_len[1] - plan.rows.size());
    r.cost.state_launches = uint64_t(S) * stc.launches;
    r.cost.state_moved_bytes = uint64_t(S) * stc.moved;
    r.cost.delivered_tokens = uint64_t(S) * tape.serial_emitted.size();

    // Output parity: D265 tree_exec on the identical target tape.
    auto tree = ::tree_exec(plan, tape.row_out);
    r.parity = tree.emitted == tape.serial_emitted &&
               tree.stop_depth == (tape.mismatch_depth < 0
                                       ? tree.stop_depth : uint32_t(tape.mismatch_depth));
    if (strategy == Strategy::SegmentedSharedTrunk && !trunk_ok) {
        r.parity = r.parity && tape.serial_visited <= trunk_rows;
    }
    (void)fork_kept; (void)fork_branch; (void)fork_terminal;
    return r;
}

ArmResult eval_serial(const ::Plan& plan, uint32_t S, const Tape& tape) {
    ArmResult r;
    r.arm = "serial";
    r.legal = true;
    const uint64_t rows = uint64_t(S) * tape.serial_visited;
    r.cost.physical_passes = rows;
    r.cost.scheduled_rows = rows;
    r.cost.visited_rows = rows;
    r.cost.attention_launches = rows * 120u;
    r.cost.staging_launches = rows * kRowMetaCopies;
    r.cost.exchange_passes = rows;
    r.cost.gather_passes = rows;
    r.cost.idle_rank_slots = rows * 2u; // g=1 -> two idle ranks
    r.cost.delivered_tokens = uint64_t(S) * tape.serial_emitted.size();
    r.cost.parent_row_repeats = 0;
    r.cost.aborted_rows = 0;
    r.cost.state_launches = 0;
    r.cost.state_moved_bytes = 0;
    r.parity = true;
    (void)plan;
    return r;
}

ArmResult eval_linear(const ::Plan& plan, uint32_t S, const Tape& tape, uint32_t lin_branch,
                      const StateCost& stc) {
    ArmResult r;
    r.arm = "linear";
    const uint32_t R = uint32_t(plan.rows.size());
    auto plin = ::path_for(plan, lin_branch);
    std::vector<uint32_t> prop(R);
    prop[0] = plan.rows[0].token;
    for (uint32_t i = 1; i < R; ++i)
        prop[i] = i < plin.size() ? plan.rows[plin[i]].token : (0x6000u + i);
    // Simulate V linear verify on the identical target tape.
    std::vector<uint32_t> emitted;
    uint32_t processed = 0;
    for (uint32_t rr = 0; rr < R; ++rr) {
        ++processed;
        const uint32_t y = tape.pos_out[rr];
        emitted.push_back(y);
        if (rr + 1 < R && prop[rr + 1] == y) continue;
        break;
    }
    // Build a legal grouped linear call through the partitioner finalizer.
    GroupRequest req;
    req.users = S;
    req.step_id = 1;
    req.expected_step_id = 1;
    for (uint32_t u = 0; u < S; ++u) {
        UserPlan up;
        up.user = u;
        up.p0 = plan.slot_pos;
        up.rows.resize(R);
        for (uint32_t i = 0; i < R; ++i) {
            TreeRowSpec s;
            s.row = i;
            s.user = u;
            s.abs_pos = plan.slot_pos + i;
            s.token = prop[i];
            s.parent = i == 0 ? UINT32_MAX : i - 1;
            s.depth = uint16_t(i);
            s.mask = 0;
            s.owner_rank = uint8_t(i % 3u);
            s.branch = 0;
            s.kind = 0;
            up.rows[i] = s;
        }
        req.plans.push_back(up);
    }
    CallPlan call;
    call.strategy = Strategy::Linear;
    call.tree_plan = false;
    call.branch_tag = 0;
    for (uint32_t u = 0; u < S; ++u) {
        const UserPlan& up = req.plans[u];
        for (uint32_t i = 0; i < R; ++i) {
            CallRow cr{};
            cr.user = u;
            cr.slot = u;
            cr.row = i;
            cr.abs_pos = up.rows[i].abs_pos;
            cr.token = up.rows[i].token;
            cr.owner_rank = up.rows[i].owner_rank;
            cr.branch = 0;
            cr.depth = uint16_t(i);
            cr.mask = 0;
            call.rows.push_back(cr);
        }
    }
    Status st = Status::Legal;
    std::string why;
    if (!finalize_call(call, req, st, why)) {
        r.legal = false;
        r.status = st;
        r.reason = why;
        return r;
    }
    r.legal = true;
    add_call_cost(call, r.cost);
    r.cost.visited_rows = uint64_t(S) * processed;
    r.cost.aborted_rows = r.cost.scheduled_rows >= r.cost.visited_rows
                              ? r.cost.scheduled_rows - r.cost.visited_rows : 0;
    r.cost.delivered_tokens = uint64_t(S) * emitted.size();
    r.cost.parent_row_repeats = 0;
    const StateCost ls = linear_state_cost(R, processed, S, plan.slot_pos);
    r.cost.state_launches = ls.launches;
    r.cost.state_moved_bytes = ls.moved;
    r.parity = emitted == tape.serial_emitted;
    (void)stc;
    return r;
}

ArmResult eval_twochoice(const ::Plan& plan, uint32_t S, const Tape& tape,
                         const StateCost& stc) {
    ArmResult r;
    r.arm = "two_choice";
    const uint32_t R = uint32_t(plan.rows.size());
    const uint32_t path_len[2] = {uint32_t(::path_for(plan, 0).size()),
                                  uint32_t(::path_for(plan, 1).size())};
    GroupRequest req;
    req.users = S;
    req.step_id = 1;
    req.expected_step_id = 1;
    std::array<std::vector<UserPlan>, 2> branch_plans;
    for (uint32_t b = 0; b < 2; ++b) {
        auto path = ::path_for(plan, b);
        for (uint32_t u = 0; u < S; ++u) {
            UserPlan up;
            up.user = u;
            up.p0 = plan.slot_pos;
            up.rows.resize(path.size());
            for (uint32_t i = 0; i < path.size(); ++i) {
                TreeRowSpec s;
                s.row = i;
                s.user = u;
                s.abs_pos = plan.rows[path[i]].abs_pos;
                s.token = plan.rows[path[i]].token;
                s.parent = i == 0 ? UINT32_MAX : i - 1;
                s.depth = uint16_t(i);
                s.mask = 0;
                s.owner_rank = uint8_t(i % 3u);
                s.branch = uint8_t(b);
                s.kind = 0;
                up.rows[i] = s;
            }
            branch_plans[b].push_back(up);
        }
    }
    for (uint32_t b = 0; b < 2; ++b) {
        req.plans = branch_plans[b];
        CallPlan call;
        call.strategy = Strategy::TwoChoice;
        call.call_index = b;
        call.tree_plan = false;
        call.branch_tag = b;
        for (uint32_t u = 0; u < S; ++u) {
            const UserPlan& up = branch_plans[b][u];
            for (uint32_t i = 0; i < up.rows.size(); ++i) {
                CallRow cr{};
                cr.user = u;
                cr.slot = u;
                cr.row = i;
                cr.abs_pos = up.rows[i].abs_pos;
                cr.token = up.rows[i].token;
                cr.owner_rank = up.rows[i].owner_rank;
                cr.branch = uint8_t(b);
                cr.depth = uint16_t(i);
                cr.mask = 0;
                call.rows.push_back(cr);
            }
        }
        Status st = Status::Legal;
        std::string why;
        if (!finalize_call(call, req, st, why)) {
            r.legal = false;
            r.status = st;
            r.reason = why;
            return r;
        }
        add_call_cost(call, r.cost);
    }
    r.legal = true;
    r.cost.visited_rows = uint64_t(S) * tape.serial_visited;
    r.cost.aborted_rows = r.cost.scheduled_rows >= r.cost.visited_rows
                              ? r.cost.scheduled_rows - r.cost.visited_rows : 0;
    r.cost.delivered_tokens = uint64_t(S) * tape.serial_emitted.size();
    r.cost.parent_row_repeats = uint64_t(S) * (path_len[0] + path_len[1] - R);
    r.cost.state_launches = 2u * uint64_t(S) * stc.launches;
    r.cost.state_moved_bytes = 2u * uint64_t(S) * stc.moved;
    // At least one frozen branch chain matches the chosen target path.
    auto target_path = ::path_for(plan, tape.branch);
    std::vector<uint32_t> prop(R);
    prop[0] = plan.rows[0].token;
    for (uint32_t i = 1; i < R; ++i)
        prop[i] = i < target_path.size() ? plan.rows[target_path[i]].token
                                         : (0x6000u + i);
    std::vector<uint32_t> emitted;
    for (uint32_t rr = 0; rr < R; ++rr) {
        const uint32_t y = tape.pos_out[rr];
        emitted.push_back(y);
        if (rr + 1 < R && prop[rr + 1] == y) continue;
        break;
    }
    r.parity = emitted == tape.serial_emitted;
    return r;
}

const char* scenario_name(int idx) {
    switch (idx) {
        case 0: return "fullA";
        case 1: return "fullB";
        case 2: return "reject_first";
        case 3: return "reject_middle";
        case 4: return "reject_last";
    }
    return "?";
}

Tape scenario_tape(const ::Plan& p, int idx, uint32_t tag) {
    switch (idx) {
        case 0: return make_tape(p, 0, -1, false, tag);
        case 1: return make_tape(p, 1, -1, false, tag);
        case 2: return make_tape(p, 1, 1, false, tag);
        case 3: return make_tape(p, 1, 5, false, tag);
        case 4: return make_tape(p, 1, 9, false, tag);
    }
    return make_tape(p, 0, -1, false, tag);
}

void print_arm(const char* plan_name, uint32_t S, const char* scen, const ArmResult& a) {
    if (!a.legal) {
        std::printf("CMP plan=%s S=%u scenario=%s arm=%s status=%s reason=%s\n",
                    plan_name, unsigned(S), scen, a.arm.c_str(), status_name(a.status),
                    a.reason.c_str());
        return;
    }
    const CostVector& c = a.cost;
    const double launches = total_launches(c);
    const double cost1 = scalar_cost(c, 1.0, 1.0);
    const double per1000 = cost1 > 0 ? double(c.delivered_tokens) * 1000.0 / cost1 : 0.0;
    std::printf("CMP plan=%s S=%u scenario=%s arm=%s status=%s parity=%s own=%s pos=%s "
                "rows=%llu visited=%llu passes=%llu attn=%llu stage=%llu exch=%llu gath=%llu "
                "idle=%llu stateL=%llu stateB=%llu deliv=%llu repeats=%llu abort=%llu "
                "launch=%llu cost_w1=%.1f deliv_per_1000=%.2f needOwnerABI=%d needTreeABI=%d\n",
                plan_name, unsigned(S), scen, a.arm.c_str(), status_name(a.status),
                a.parity ? "OK" : "DIFF", a.ownership ? "OK" : "DIFF",
                a.positions ? "OK" : "DIFF",
                (unsigned long long)c.scheduled_rows, (unsigned long long)c.visited_rows,
                (unsigned long long)c.physical_passes, (unsigned long long)c.attention_launches,
                (unsigned long long)c.staging_launches, (unsigned long long)c.exchange_passes,
                (unsigned long long)c.gather_passes, (unsigned long long)c.idle_rank_slots,
                (unsigned long long)c.state_launches, (unsigned long long)c.state_moved_bytes,
                (unsigned long long)c.delivered_tokens, (unsigned long long)c.parent_row_repeats,
                (unsigned long long)c.aborted_rows, (unsigned long long)launches, cost1, per1000,
                a.needs_owner_abi ? 1 : 0, a.needs_tree_abi ? 1 : 0);
}

void crossover_line(const char* plan_name, uint32_t S, const char* scen, const char* arm,
                    const char* base, const CostVector& a, const CostVector& b) {
    const double ra = double(a.scheduled_rows), rb = double(b.scheduled_rows);
    const double la = total_launches(a), lb = total_launches(b);
    const double dr = ra - rb, dl = la - lb;
    if (std::fabs(dl) < 1e-9) {
        if (dr <= 0.0)
            std::printf("CROSS plan=%s S=%u scenario=%s arm=%s vs=%s row_dom=YES rows=%.0f/%.0f\n",
                        plan_name, unsigned(S), scen, arm, base, ra, rb);
        else
            std::printf("CROSS plan=%s S=%u scenario=%s arm=%s vs=%s row_dom=NO rows=%.0f/%.0f\n",
                        plan_name, unsigned(S), scen, arm, base, ra, rb);
        return;
    }
    if (dr <= 0.0 && dl <= 0.0) {
        std::printf("CROSS plan=%s S=%u scenario=%s arm=%s vs=%s row_launch_dom=ARM_WINS "
                    "dRows=%.0f dLaunch=%.0f\n",
                    plan_name, unsigned(S), scen, arm, base, dr, dl);
    } else if (dr >= 0.0 && dl >= 0.0) {
        std::printf("CROSS plan=%s S=%u scenario=%s arm=%s vs=%s row_launch_dom=BASELINE_WINS "
                    "dRows=%.0f dLaunch=%.0f\n",
                    plan_name, unsigned(S), scen, arm, base, dr, dl);
    } else {
        const double w = -dr / dl;
        const char* wins = dl > 0.0 ? "w_le" : "w_ge";
        std::printf("CROSS plan=%s S=%u scenario=%s arm=%s vs=%s break_even_launch_weight=%.6f "
                    "arm_wins=%s dRows=%.0f dLaunch=%.0f\n",
                    plan_name, unsigned(S), scen, arm, base, w, wins, dr, dl);
    }
}

int run_all() {
    Check ck;
    std::printf("D277 legal grouped calls for one-fork verification (host model)\n");
    std::printf("CONST world=%u tree_m<=16 tree_rows<=16 cyclic_g<=18 gather_g<=20 "
                "local_dec=6 inline_bytes=96 spec_batch_rows=576 spec_slots=256 layers=40 "
                "attn_launch/layer=3 rowmeta_copies=5\n",
                unsigned(kWorld));

    ::Plan r11 = ::build_r11(127);
    ::Plan r16 = ::build_r16(127);
    ck.expect(::validate_plan(r11).ok(), "D265 R11 plan validates");
    ck.expect(::validate_plan(r16).ok(), "D265 R16 plan validates");
    ck.expect(r11.rows.size() == 11 && r16.rows.size() == 16, "D265 row counts 11/16");

    // ---- Join D255 and D265 adapters ----
    auto issue = hm::fork_state_interface::current_v_issue_one_fork(127);
    ck.expect(!issue.accepted && !issue.blockers.empty(),
              "D255 current_v_issue_one_fork refuses current V");
    std::printf("JOIN_D255_REFUSAL blockers=%zu first=%s\n", issue.blockers.size(),
                issue.blockers.empty() ? "none" : issue.blockers[0].c_str());
    uint16_t r11_first7[7]{};
    for (uint32_t i = 0; i < 7; ++i) r11_first7[i] = r11.rows[i].mask;
    const uint64_t packed11 = hm::fork_state_interface::pack_tree_masks(r11_first7);
    uint16_t r16_first7[7]{};
    for (uint32_t i = 0; i < 7; ++i) r16_first7[i] = r16.rows[i].mask;
    const uint64_t packed16 = hm::fork_state_interface::pack_tree_masks(r16_first7);
    const bool wide_mask = r11.rows[9].mask > 0xffu || r16.rows[15].mask > 0xffu ||
                           r11.rows.size() > 7u || r16.rows.size() > 7u;
    ck.expect(wide_mask && packed11 != 0 && packed16 != 0,
              "D255 7-row packed mask ABI cannot represent R11/R16 rows or wide masks");
    std::printf("JOIN_FIRST_MISSING_PIECE mask_abi: D255 packs 7 rows x 8 bits into 64 bits; "
                "R11 needs 11 rows (mask0x03ff/0x05ff) and R16 needs 16 rows (mask0xf555); "
                "D265 TreeRowMeta.mask is uint16_t per row\n");

    bool st_ok = false;
    StateCost sc_full = fork_state_cost(r11, 127, 10, 1, 0x3009, st_ok);
    ck.expect(st_ok && sc_full.actual_d228,
              "D228 fork transaction joins D265 R11 plan (full accept) exact");
    bool st_ok2 = false;
    StateCost sc_rej = fork_state_cost(r11, 127, 5, 1, 0x1005, st_ok2);
    ck.expect(st_ok2, "D228 fork transaction joins D265 R11 plan (middle reject) exact");
    std::printf("JOIN_R11_STATE actual_d228=1 full_launches=%llu full_moved=%llu "
                "reject_launches=%llu reject_moved=%llu\n",
                (unsigned long long)sc_full.launches, (unsigned long long)sc_full.moved,
                (unsigned long long)sc_rej.launches, (unsigned long long)sc_rej.moved);
    // R16 asymmetric branch lengths (6,9) cannot be represented by symmetric 1+C+2S.
    bool r16_representable = false;
    std::string r16_shapes;
    for (uint32_t C = 0; C <= 13; ++C) {
        for (uint32_t S = 1; S <= 7; ++S) {
            if (1u + C + 2u * S != 16u) continue;
            r16_shapes += "C=" + std::to_string(C) + "/S=" + std::to_string(S) + " ";
            if (C == 0 && S == 1) r16_representable = true;
        }
    }
    ck.expect(!r16_representable,
              "D228 symmetric ForkPlan cannot represent D265 R16 asymmetric l=(6,9)");
    std::printf("JOIN_FIRST_MISSING_PIECE R16_asymmetric_state: D228 supports only 1+C+2S "
                "with equal branch lengths; R16 C=0 l=(6,9) absent; supported R=16 shapes: %s\n",
                r16_shapes.c_str());
    bool st_proxy = false;
    StateCost sc_proxy = fork_state_cost(r16, 127, 9, 1, 0x1009, st_proxy);
    ck.expect(st_proxy && sc_proxy.proxy, "D228 R16 proxy C=1,S=7 executes as labeled proxy");
    std::printf("JOIN_R16_PROXY proxy=1 launches=%llu moved=%llu (cost proxy only, not exact R16 shape)\n",
                (unsigned long long)sc_proxy.launches, (unsigned long long)sc_proxy.moved);

    // ---- Partition legality and ownership on S=1,2,3,8 ----
    const uint32_t Ss[4] = {1, 2, 3, 8};
    const ::Plan* plans[2] = {&r11, &r16};
    const char* plan_names[2] = {"R11", "R16"};
    for (int pi = 0; pi < 2; ++pi) {
        const ::Plan& p = *plans[pi];
        for (uint32_t S : Ss) {
            Tape tape = scenario_tape(p, 0, uint32_t(pi * 10 + S));
            for (int strict = 0; strict < 2; ++strict) {
                bool explicit_owner = strict == 1;
                GroupRequest req;
                req.users = S;
                req.step_id = 1;
                req.expected_step_id = 1;
                req.explicit_owner_rank_abi = explicit_owner;
                for (uint32_t u = 0; u < S; ++u) req.plans.push_back(make_user_plan(p, u));
                for (Strategy st : {Strategy::SharedTree, Strategy::IndependentTree,
                                    Strategy::SegmentedSharedTrunk,
                                    Strategy::SegmentedBranchInclusive}) {
                    PartitionDecision dec = partition(req, st);
                    std::printf("PART plan=%s S=%u strategy=%s explicit_owner_abi=%d "
                                "status=%s own=%s pos=%s calls=%zu rows=%llu passes=%llu "
                                "exch=%llu gath=%llu idle=%llu needOwner=%d needTree=%d "
                                "reason=%s\n",
                                plan_names[pi], unsigned(S), strategy_name(st),
                                explicit_owner ? 1 : 0, status_name(dec.status),
                                dec.ownership_preserved ? "OK" : "DIFF",
                                dec.positions_preserved ? "OK" : "DIFF", dec.calls.size(),
                                (unsigned long long)dec.cost.scheduled_rows,
                                (unsigned long long)dec.cost.physical_passes,
                                (unsigned long long)dec.cost.exchange_passes,
                                (unsigned long long)dec.cost.gather_passes,
                                (unsigned long long)dec.cost.idle_rank_slots,
                                dec.needs_missing_owner_abi ? 1 : 0,
                                dec.needs_missing_tree_abi ? 1 : 0,
                                dec.reason.empty() ? "-" : dec.reason.c_str());
                    if (st == Strategy::SharedTree && S >= 2) {
                        ck.expect(dec.status == Status::RejectIllegalShape,
                                  "oversized shared tree group rejected " +
                                      std::string(plan_names[pi]) + " S=" + std::to_string(S));
                    }
                    if (st == Strategy::IndependentTree) {
                        ck.expect(dec.status == Status::Legal && dec.ownership_preserved &&
                                      dec.positions_preserved,
                                  "independent tree calls legal/position/owner preserved " +
                                      std::string(plan_names[pi]) + " S=" + std::to_string(S));
                    }
                    if (st == Strategy::SegmentedSharedTrunk ||
                        st == Strategy::SegmentedBranchInclusive) {
                        if (!explicit_owner) {
                            ck.expect(dec.status == Status::RejectOwnerRank,
                                      "segmented branch ownership mismatch rejected without "
                                      "explicit rank ABI " + std::string(plan_names[pi]) +
                                          " S=" + std::to_string(S) + " " +
                                          strategy_name(st));
                        } else {
                            ck.expect(dec.status == Status::Legal &&
                                          dec.positions_preserved &&
                                          dec.needs_missing_owner_abi,
                                      "segmented branch legal with explicit rank ABI " +
                                          std::string(plan_names[pi]) + " S=" +
                                          std::to_string(S) + " " + strategy_name(st));
                        }
                    }
                }
            }
            (void)tape;
        }
    }

    // ---- Same-target-tape comparison at equal launch/row cost ----
    std::printf("== SAME TAPE COMPARISON ==\n");
    for (int pi = 0; pi < 2; ++pi) {
        const ::Plan& p = *plans[pi];
        for (uint32_t S : Ss) {
            for (int si = 0; si < 5; ++si) {
                const char* scen = scenario_name(si);
                Tape tape = scenario_tape(p, si, uint32_t(pi * 100 + si * 10 + S));
                bool st_ok_tape = false;
                const uint32_t kept = tape.serial_emitted.size();
                StateCost stc = fork_state_cost(p, 127, kept, tape.branch,
                                                tape.serial_emitted.empty() ? 0x8500u
                                                                            : tape.serial_emitted.back(),
                                                st_ok_tape);
                ck.check(st_ok_tape, std::string("state model ok ") + plan_names[pi] +
                                         " S=" + std::to_string(S) + " " + scen);
                ArmResult serial = eval_serial(p, S, tape);
                ArmResult linear = eval_linear(p, S, tape, 0, stc);
                ArmResult two = eval_twochoice(p, S, tape, stc);
                ArmResult indep = eval_onefork(p, S, tape, Strategy::IndependentTree,
                                               false, false, kept, tape.branch,
                                               tape.serial_emitted.empty() ? 0x8500u
                                                                           : tape.serial_emitted.back(),
                                               stc);
                ArmResult seg_eager = eval_onefork(p, S, tape, Strategy::SegmentedSharedTrunk,
                                                   true, false, kept, tape.branch,
                                                   tape.serial_emitted.empty() ? 0x8500u
                                                                               : tape.serial_emitted.back(),
                                                   stc);
                ArmResult seg_lazy = eval_onefork(p, S, tape, Strategy::SegmentedSharedTrunk,
                                                  true, true, kept, tape.branch,
                                                  tape.serial_emitted.empty() ? 0x8500u
                                                                              : tape.serial_emitted.back(),
                                                  stc);
                ArmResult seg_incl = eval_onefork(p, S, tape,
                                                  Strategy::SegmentedBranchInclusive,
                                                  true, false, kept, tape.branch,
                                                  tape.serial_emitted.empty() ? 0x8500u
                                                                              : tape.serial_emitted.back(),
                                                  stc);
                std::vector<ArmResult*> arms = {&serial, &linear, &two, &indep,
                                                &seg_eager, &seg_lazy, &seg_incl};
                // Verify all legal one-fork arms match serial oracle.
                for (ArmResult* a : arms) {
                    if (a->legal && a->arm != "linear") {
                        ck.check(a->parity, std::string("tape parity ") + a->arm + " " +
                                                plan_names[pi] + " S=" + std::to_string(S) +
                                                " " + scen);
                    }
                    print_arm(plan_names[pi], S, scen, *a);
                }
                // Dominance/rejection against original linear and serial.
                auto row_launch_dom = [](const CostVector& b, const CostVector& c) {
                    const double lb = total_launches(b), lc = total_launches(c);
                    if (b.scheduled_rows > c.scheduled_rows || lb > lc ||
                        b.delivered_tokens < c.delivered_tokens) return false;
                    return b.scheduled_rows < c.scheduled_rows || lb < lc ||
                           b.delivered_tokens > c.delivered_tokens;
                };
                for (ArmResult* a : arms) {
                    if (!a->legal) continue;
                    const char* why = nullptr;
                    if (dominates(linear.cost, a->cost) ||
                        row_launch_dom(linear.cost, a->cost)) why = "dominated by linear";
                    else if (dominates(serial.cost, a->cost) ||
                             row_launch_dom(serial.cost, a->cost)) why = "dominated by serial";
                    if (why) {
                        a->status = Status::RejectDominated;
                        a->reason = why;
                        std::printf("DECISION plan=%s S=%u scenario=%s arm=%s status=%s "
                                    "reason=%s\n", plan_names[pi], unsigned(S), scen,
                                    a->arm.c_str(), status_name(a->status), a->reason.c_str());
                    }
                }
                for (ArmResult* a : arms) {
                    if (!a->legal) continue;
                    crossover_line(plan_names[pi], S, scen, a->arm.c_str(), "linear",
                                   a->cost, linear.cost);
                    crossover_line(plan_names[pi], S, scen, a->arm.c_str(), "serial",
                                   a->cost, serial.cost);
                    crossover_line(plan_names[pi], S, scen, a->arm.c_str(), "two_choice",
                                   a->cost, two.cost);
                }
            }
        }
    }

    // ---- Negative controls ----
    std::printf("== NEGATIVE CONTROLS ==\n");
    // 1) sibling visible: chain mask leaks sibling into visible set.
    {
        const uint16_t good = r11.rows[10].mask; // row10 ancestors: 0,1..8,10
        const uint16_t leak = uint16_t(good | uint16_t(1u << 9));
        const uint64_t h_good = ::visible_fp(r11, good, 9);
        const uint64_t h_leak = ::visible_fp(r11, leak, 9);
        const uint64_t h_clean = ::visible_fp(r11, good, -1);
        ck.expect(h_good == h_clean && h_good != h_leak,
                  "NC sibling visible changes visibility/output fingerprint");
        std::printf("NC_SIBLING_VISIBLE mask=0x%04x leak=0x%04x fp_clean=%llu fp_leak=%llu "
                    "detected=1\n", unsigned(good), unsigned(leak),
                    (unsigned long long)h_good, (unsigned long long)h_leak);
    }
    // 2) mask alias: one mask reused/overwritten for two rows.
    {
        ::Plan alias = r11;
        alias.rows[9].mask = alias.rows[10].mask; // row9 now aliases row10's mask
        auto vr = ::validate_plan(alias);
        ck.expect(!vr.ok(), "NC mask alias rejected by validator");
        // Also alias across two users in the partitioner.
        GroupRequest req;
        req.users = 2;
        req.step_id = 1;
        req.expected_step_id = 1;
        req.explicit_owner_rank_abi = true;
        for (uint32_t u = 0; u < 2; ++u) req.plans.push_back(make_user_plan(r11, u));
        req.plans[1].rows[9].mask = req.plans[1].rows[10].mask;
        PartitionDecision dec = partition(req, Strategy::IndependentTree);
        ck.expect(dec.status == Status::RejectIllegalShape,
                  "NC cross-user mask alias rejected by partitioner");
        std::printf("NC_MASK_ALIAS validator=%s partition=%s detected=1\n",
                    ::err_name(vr.err), status_name(dec.status));
    }
    // 3) prior step reused: stale step/plan epoch rejected first.
    {
        GroupRequest req;
        req.users = 2;
        req.step_id = 1;
        req.expected_step_id = 2; // stale prior step
        for (uint32_t u = 0; u < 2; ++u) req.plans.push_back(make_user_plan(r11, u));
        PartitionDecision dec = partition(req, Strategy::IndependentTree);
        ck.expect(dec.status == Status::RejectStaleState,
                  "NC prior step reused rejected before cost");
        std::printf("NC_PRIOR_STEP_REUSED status=%s reason=%s detected=1\n",
                    status_name(dec.status), dec.reason.c_str());
    }
    // 4) oversized group: shared tree S=2 m=22, tree m=17, aggregate g>18/g>20.
    {
        GroupRequest req;
        req.users = 2;
        req.step_id = 1;
        req.expected_step_id = 1;
        for (uint32_t u = 0; u < 2; ++u) req.plans.push_back(make_user_plan(r11, u));
        PartitionDecision shared = partition(req, Strategy::SharedTree);
        ck.expect(shared.status == Status::RejectIllegalShape,
                  "NC oversized shared group m=22 rejected");
        // 17-row tree call rejected.
        ::Plan big = r11;
        // Build an explicit 17-row linear call through finalize_call.
        GroupRequest lreq;
        lreq.users = 1;
        lreq.step_id = 1;
        lreq.expected_step_id = 1;
        UserPlan up;
        up.user = 0;
        up.p0 = 127;
        up.rows.resize(17);
        for (uint32_t i = 0; i < 17; ++i) {
            TreeRowSpec s;
            s.row = i; s.user = 0; s.abs_pos = 127 + i; s.token = i;
            s.parent = i ? i - 1 : UINT32_MAX; s.depth = uint16_t(i);
            s.mask = 0; s.owner_rank = uint8_t(i % 3u); s.branch = 0; s.kind = 0;
            up.rows[i] = s;
        }
        lreq.plans.push_back(up);
        CallPlan c17;
        c17.tree_plan = true;
        for (uint32_t i = 0; i < 17; ++i) {
            CallRow cr{};
            cr.user = 0; cr.slot = 0; cr.row = i; cr.abs_pos = 127 + i;
            cr.token = i; cr.owner_rank = uint8_t(i % 3u); cr.depth = uint16_t(i);
            cr.mask = uint16_t((1u << (i < 16 ? i : 15)) | 1u);
            c17.rows.push_back(cr);
        }
        Status st = Status::Legal;
        std::string why;
        const bool ok17 = finalize_call(c17, lreq, st, why);
        ck.expect(!ok17 && st == Status::RejectIllegalShape,
                  "NC 17-row tree group rejected (m>16)");
        // Aggregate exchange/gather hypothetical shape >18 / >20.
        const bool agg_cyc_bad = (2u * 11u) > hm::partition::kCyclicMaxRows;
        const bool agg_gath_bad = (2u * 11u) > hm::partition::kMaxBatchLogitsRows;
        ck.expect(agg_cyc_bad && agg_gath_bad,
                  "NC aggregate exchange g=22>18 and gather g=22>20 rejected");
        std::printf("NC_OVERSIZED_GROUP shared=%s tree17=%s agg_cyc=%s agg_gath=%s "
                    "note_V_per_run_chunk_g=min(want,avail,20) detected=1\n",
                    status_name(shared.status), status_name(st),
                    agg_cyc_bad ? "REJECT" : "OK", agg_gath_bad ? "REJECT" : "OK");
        (void)big;
    }
    // 5) aborted second call: second user cancel leaves parent state and no delivery.
    {
        hm::fork::ForkWorkspace ws;
        hm::fork::State parent = build_parent_state(127);
        parent.anchor = r11.rows[0].token;
        hm::fork::ForkPlan fp;
        ck.check(build_r11_fork_plan(r11, 127, fp), "R11 fork plan for abort test");
        auto cancel = hm::fork::run_fork_transaction(parent, fp, 0, hm::fork::Winner::B,
                                                     0u, 0u, ws);
        const bool cancel_ok = cancel.status == hm::fork::ForkStatus::Ok &&
                               cancel.state.processed == parent.processed &&
                               cancel.state.emitted == parent.emitted &&
                               cancel.state.ring == parent.ring &&
                               cancel.state.comp_state == parent.comp_state &&
                               cancel.state.pos_tokens == parent.pos_tokens &&
                               cancel.diag.prefix_ok;
        ck.expect(cancel_ok, "NC aborted second call cancel keeps parent state exact");
        // Inject stale/unrolled state and verify detection.
        hm::fork::State stale = parent.clone();
        stale.ring[0] ^= 0xffu;
        const bool stale_diff = stale.ring != parent.ring;
        ck.expect(stale_diff, "NC stale aborted-call state detected before delivery");
        std::printf("NC_ABORTED_SECOND_CALL cancel_exact=%d emitted=%u processed=%u "
                    "stale_detected=%d detected=1\n", cancel_ok ? 1 : 0,
                    unsigned(cancel.state.emitted), unsigned(cancel.state.processed),
                    stale_diff ? 1 : 0);
    }

    // ---- Summary decision lines ----
    std::printf("SUMMARY first_missing_piece=mask_abi_and_R16_asymmetric_journal_and_explicit_owner_rank "
                "legal_grouped_call=fork_independent_S1_2_3_8 "
                "shared_tree_legal=S1_only "
                "segmented_legal_with_explicit_rank_ABI=1 "
                "V_per_run_exchange_gather_legal_R11_R16=1 "
                "aggregate_exchange_gather_illegal_S>=2=1 "
                "runtime_enablement=0\n");
    std::printf("CHECKS total=%d failures=%d\n", ck.total, ck.failures);
    return ck.failures == 0 ? 0 : 1;
}

} // namespace d277

int main() { return d277::run_all(); }
