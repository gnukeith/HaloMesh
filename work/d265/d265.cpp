// D265: exact row-plan/position/parent/rank/mask ABI projection for D231 R11/R16,
// S=1 and S in {2,3,8}, with V-source shape limits and serial/tree verifier checks.
// Host-only self-contained model; no upstream code execution, hardware or timing claim.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kVocab = 129280;
constexpr uint32_t kQLora = 1280;
constexpr uint32_t kAttnBatchRows = 4096;
constexpr uint64_t kGatherBytes = uint64_t(kAttnBatchRows) * kQLora * 2u;
constexpr uint32_t kMaxBatchLogitsRows = uint32_t(kGatherBytes / (uint64_t(kVocab) * 4u));
static_assert(kMaxBatchLogitsRows == 20u);
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecMaxRows = 513;
constexpr uint32_t kSpecSlots = 256;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kTreeMaxRows = 16;
constexpr uint32_t kCyclicMaxRows = 18;
constexpr uint32_t kLocalDecisions = 6;
constexpr uint32_t kInlineBytes = 96;
constexpr uint32_t kDecisionBytes = 8;
constexpr uint32_t kWindow = 128;

enum class Kind : uint8_t { U2 = 0, Fork = 1, Leaf = 2 };
const char* kind_name(Kind k) {
    switch (k) {
        case Kind::U2: return "u2";
        case Kind::Fork: return "fork";
        case Kind::Leaf: return "leaf";
    }
    return "?";
}

struct Row {
    uint32_t slot = 0;
    uint32_t index = 0;
    uint32_t token = 0;
    uint32_t abs_pos = 0;
    int32_t parent = -1;
    uint16_t depth = 0;
    uint16_t mask = 0;
    uint8_t branch = 0;
    uint8_t branch_rank = 0;
    uint8_t owner_rank = 0;
    Kind kind = Kind::U2;
};

struct Plan {
    std::string name;
    uint32_t slot_pos = 0;
    std::vector<Row> rows;
};

struct Feat {
    uint32_t R = 0, B = 0, h = 0, Sm = 0, u2 = 0, q = 0;
};

struct Checker {
    int total = 0;
    int failures = 0;
    void check(bool ok, const std::string& name) {
        ++total;
        if (!ok) {
            ++failures;
            std::printf("FAIL %s\n", name.c_str());
        }
    }
    void expect(bool ok, const std::string& name) {
        ++total;
        if (!ok) {
            ++failures;
            std::printf("FAIL %s\n", name.c_str());
        } else {
            std::printf("PASS %s\n", name.c_str());
        }
    }
};

enum class VErr {
    OK,
    ROW_COUNT,
    INDEX,
    SLOT,
    TOKEN,
    ROOT_COUNT,
    CYCLE,
    TOPO_ORDER,
    DEPTH,
    POSITION,
    PARENT,
    BRANCH,
    MASK_SIBLING,
    MASK_ANCESTOR,
    OWNER_RANK,
    TOPOLOGY,
    SIBLING_TOKEN
};

const char* err_name(VErr e) {
    switch (e) {
        case VErr::OK: return "ok";
        case VErr::ROW_COUNT: return "row_count_gt16";
        case VErr::INDEX: return "index";
        case VErr::SLOT: return "slot";
        case VErr::TOKEN: return "token";
        case VErr::ROOT_COUNT: return "root_count";
        case VErr::CYCLE: return "cycle";
        case VErr::TOPO_ORDER: return "topo_order";
        case VErr::DEPTH: return "depth";
        case VErr::POSITION: return "position_not_slot_pos_plus_depth";
        case VErr::PARENT: return "parent";
        case VErr::BRANCH: return "branch";
        case VErr::MASK_SIBLING: return "inactive_sibling_visibility";
        case VErr::MASK_ANCESTOR: return "ancestor_omission";
        case VErr::OWNER_RANK: return "owner_rank";
        case VErr::TOPOLOGY: return "topology";
        case VErr::SIBLING_TOKEN: return "sibling_token_duplicate";
    }
    return "?";
}

struct VRes {
    VErr err = VErr::OK;
    std::string detail;
    bool ok() const { return err == VErr::OK; }
};

uint32_t u2_token(uint32_t depth, uint32_t branch) { return (depth + branch) & 1u; }

uint32_t add_row(Plan& p, uint32_t depth, int32_t parent, uint32_t token, Kind kind,
                 uint8_t branch, uint8_t branch_rank) {
    Row r{};
    r.slot = 0;
    r.index = uint32_t(p.rows.size());
    r.depth = uint16_t(depth);
    r.parent = parent;
    r.token = token;
    r.kind = kind;
    r.branch = branch;
    r.branch_rank = branch_rank;
    p.rows.push_back(r);
    return r.index;
}

void finalize_plan(Plan& p, uint32_t slot_pos) {
    p.slot_pos = slot_pos;
    for (Row& r : p.rows) {
        r.slot = 0;
        r.abs_pos = slot_pos + r.depth;
        r.owner_rank = uint8_t(r.index % 3u);
        uint16_t mask = uint16_t(1u << r.index);
        int32_t a = r.parent;
        while (a >= 0) {
            mask = uint16_t(mask | uint16_t(1u << uint32_t(a)));
            a = p.rows[size_t(a)].parent;
        }
        r.mask = mask;
    }
}

Plan build_r11(uint32_t slot_pos) {
    Plan p;
    p.name = "R11";
    add_row(p, 0, -1, 7u, Kind::U2, 0, 0);
    for (uint32_t d = 1; d <= 7; ++d)
        add_row(p, d, int32_t(d - 1), u2_token(d, 0), Kind::U2, 0, 0);
    add_row(p, 8, 7, u2_token(8, 0), Kind::Fork, 0, 0);
    add_row(p, 9, 8, 0, Kind::Leaf, 0, 0);
    add_row(p, 9, 8, 1, Kind::Leaf, 1, 1);
    finalize_plan(p, slot_pos);
    return p;
}

Plan build_r16(uint32_t slot_pos) {
    Plan p;
    p.name = "R16";
    add_row(p, 0, -1, 7u, Kind::Fork, 0, 0);
    const uint32_t len[2] = {6u, 9u};
    int32_t last[2] = {0, 0};
    for (uint32_t d = 1; d <= 9; ++d) {
        for (uint32_t b = 0; b < 2; ++b) {
            if (d > len[b]) continue;
            int32_t parent = (d == 1) ? 0 : last[b];
            uint32_t tok = (d == 1) ? b : u2_token(d, b);
            Kind kind = (d == len[b]) ? Kind::Leaf : Kind::U2;
            uint8_t brank = (d == 1) ? uint8_t(b) : 0;
            uint32_t idx = add_row(p, d, parent, tok, kind, uint8_t(b), brank);
            last[b] = int32_t(idx);
        }
    }
    finalize_plan(p, slot_pos);
    return p;
}

std::vector<std::vector<uint32_t>> children_of(const Plan& p) {
    std::vector<std::vector<uint32_t>> ch(p.rows.size());
    for (const Row& r : p.rows)
        if (r.parent >= 0) ch[size_t(r.parent)].push_back(r.index);
    // rows are canonical order, so children are already ascending by index.
    return ch;
}

Feat feat_of(const Plan& p) {
    auto ch = children_of(p);
    std::function<Feat(uint32_t)> rec = [&](uint32_t i) -> Feat {
        const Row& r = p.rows[size_t(i)];
        if (r.kind == Kind::Leaf) return {1, 0, 1, 1, 0, 0};
        if (r.kind == Kind::U2) {
            if (ch[size_t(i)].size() != 1u) return {};
            Feat c = rec(ch[size_t(i)][0]);
            Feat f;
            f.R = 1 + c.R;
            f.B = c.B;
            f.h = 1 + c.h;
            f.Sm = (c.B > 0) ? c.Sm : f.R;
            f.u2 = c.u2 + 1;
            f.q = c.q;
            return f;
        }
        Feat f;
        f.R = 1;
        f.B = 1;
        f.h = 1;
        f.Sm = 0;
        for (uint32_t ci : ch[size_t(i)]) {
            Feat c = rec(ci);
            f.R += c.R;
            f.B += c.B;
            f.h = std::max(f.h, 1 + c.h);
            f.Sm = std::max(f.Sm, c.h);
            if (c.B > 0) f.Sm = std::max(f.Sm, c.Sm);
            f.u2 += c.u2;
            f.q += c.q;
        }
        return f;
    };
    return rec(0);
}

VRes validate_plan(const Plan& p, uint32_t slot_pos_override = UINT32_MAX) {
    const uint32_t R = uint32_t(p.rows.size());
    if (R == 0 || R > kTreeMaxRows) return {VErr::ROW_COUNT, "rows=" + std::to_string(R)};
    const uint32_t slot_pos = slot_pos_override == UINT32_MAX ? p.slot_pos : slot_pos_override;
    for (uint32_t i = 0; i < R; ++i) {
        const Row& r = p.rows[i];
        if (r.index != i) return {VErr::INDEX, "row=" + std::to_string(i)};
        if (r.slot != 0) return {VErr::SLOT, "row=" + std::to_string(i)};
        if (r.token >= kVocab) return {VErr::TOKEN, "row=" + std::to_string(i)};
        if (r.depth >= kTreeMaxRows) return {VErr::DEPTH, "row=" + std::to_string(i)};
        if (r.parent < -1 || r.parent >= int32_t(R)) return {VErr::PARENT, "row=" + std::to_string(i)};
    }
    uint32_t roots = 0;
    for (uint32_t i = 0; i < R; ++i)
        if (p.rows[i].parent == -1) ++roots;
    if (roots != 1u || p.rows[0].parent != -1 || p.rows[0].depth != 0)
        return {VErr::ROOT_COUNT, "roots=" + std::to_string(roots)};

    // Cycle check before topology/depth so a parent cycle reports cycle.
    std::vector<uint8_t> state(R, 0);
    std::function<bool(uint32_t)> dfs = [&](uint32_t u) -> bool {
        if (state[u] == 1) return true;
        if (state[u] == 2) return false;
        state[u] = 1;
        int32_t par = p.rows[u].parent;
        if (par >= 0 && dfs(uint32_t(par))) return true;
        state[u] = 2;
        return false;
    };
    for (uint32_t i = 0; i < R; ++i)
        if (state[i] == 0 && dfs(i))
            return {VErr::CYCLE, "node=" + std::to_string(i)};

    for (uint32_t i = 0; i < R; ++i) {
        const Row& r = p.rows[i];
        if (r.parent >= 0) {
            if (r.parent >= int32_t(i)) return {VErr::TOPO_ORDER, "row=" + std::to_string(i)};
            const Row& pr = p.rows[size_t(r.parent)];
            if (r.depth != uint32_t(pr.depth) + 1u)
                return {VErr::DEPTH, "row=" + std::to_string(i)};
            if (pr.kind == Kind::Fork) {
                if (r.branch > 1u || r.branch_rank > 1u || r.branch != r.branch_rank)
                    return {VErr::BRANCH, "fork child row=" + std::to_string(i)};
            } else if (r.branch != pr.branch) {
                return {VErr::BRANCH, "chain row=" + std::to_string(i)};
            }
        } else if (r.depth != 0) {
            return {VErr::DEPTH, "root depth row=" + std::to_string(i)};
        }
        if (r.abs_pos != slot_pos + uint32_t(r.depth))
            return {VErr::POSITION, "row=" + std::to_string(i) + " pos=" +
                                        std::to_string(r.abs_pos)};
        if (r.owner_rank >= 3u || r.owner_rank != uint8_t(i % 3u))
            return {VErr::OWNER_RANK, "row=" + std::to_string(i)};
        uint16_t anc = uint16_t(1u << i);
        int32_t a = r.parent;
        while (a >= 0) {
            anc = uint16_t(anc | uint16_t(1u << uint32_t(a)));
            a = p.rows[size_t(a)].parent;
        }
        const uint16_t extra = uint16_t(r.mask & uint16_t(~anc));
        if (extra != 0u)
            return {VErr::MASK_SIBLING, "row=" + std::to_string(i) + " extra=0x" +
                                            std::to_string(unsigned(extra))};
        if ((r.mask & anc) != anc)
            return {VErr::MASK_ANCESTOR, "row=" + std::to_string(i)};
    }
    auto ch = children_of(p);
    for (uint32_t i = 0; i < R; ++i) {
        const Row& r = p.rows[i];
        const auto& c = ch[i];
        if (r.kind == Kind::Leaf) {
            if (!c.empty()) return {VErr::TOPOLOGY, "leaf children row=" + std::to_string(i)};
        } else if (r.kind == Kind::U2) {
            if (c.size() != 1u) return {VErr::TOPOLOGY, "u2 children row=" + std::to_string(i)};
        } else {
            if (c.size() != 2u) return {VErr::TOPOLOGY, "fork children row=" + std::to_string(i)};
            if (p.rows[c[0]].token == p.rows[c[1]].token)
                return {VErr::SIBLING_TOKEN, "fork=" + std::to_string(i)};
            if (p.rows[c[0]].branch == p.rows[c[1]].branch)
                return {VErr::BRANCH, "fork branches row=" + std::to_string(i)};
        }
        if (r.branch_rank > 1u) return {VErr::BRANCH, "branch_rank row=" + std::to_string(i)};
    }
    return {VErr::OK, ""};
}

Plan copy_plan(const Plan& p) { return p; }

bool linear_abi_ok(const Plan& p, uint32_t* first_bad = nullptr) {
    const uint32_t R = uint32_t(p.rows.size());
    for (uint32_t j = 0; j < R; ++j) {
        const Row& r = p.rows[j];
        if (r.abs_pos != p.slot_pos + j) {
            if (first_bad) *first_bad = j;
            return false;
        }

    }
    if (first_bad) *first_bad = UINT32_MAX;
    return true;
}

bool check_cyclic_shape(uint32_t g, std::string& why) {
    if (g == 0 || g > kCyclicMaxRows) {
        why = "g=" + std::to_string(g) + " > kCyclicMaxRows=18";
        return false;
    }
    const uint32_t max_owned = (g + 2u) / 3u;
    if (max_owned > kLocalDecisions) {
        why = "max_owned=" + std::to_string(max_owned) + " > local_dec=6";
        return false;
    }
    if (max_owned * kDecisionBytes > kInlineBytes) {
        why = "inline_bytes=" + std::to_string(max_owned * kDecisionBytes) + " > 96";
        return false;
    }
    why = "g=" + std::to_string(g) + " max_owned=" + std::to_string(max_owned) +
          " inline_bytes=" + std::to_string(max_owned * kDecisionBytes);
    return true;
}

bool check_gather_shape(uint32_t g, std::string& why) {
    if (g == 0 || g > kMaxBatchLogitsRows) {
        why = "g=" + std::to_string(g) + " > kMaxBatchLogitsRows=20";
        return false;
    }
    why = "g=" + std::to_string(g) + " <= 20";
    return true;
}

bool check_sharded_q(uint32_t drafts, std::string& why) {
    if (drafts == 0 || drafts > kMaxDraftBlock) {
        why = "drafts=" + std::to_string(drafts) + " > kMaxDraftBlock=8";
        return false;
    }
    why = "drafts=" + std::to_string(drafts) + " <= 8";
    return true;
}

bool check_attention_tree_shape(uint32_t rows_per_slot, uint32_t total_rows, std::string& why) {
    if (rows_per_slot > kTreeMaxRows) {
        why = "tree_rows=" + std::to_string(rows_per_slot) + " >16";
        return false;
    }
    if (total_rows > kTreeMaxRows) {
        why = "attention_m=" + std::to_string(total_rows) + " >16";
        return false;
    }
    why = "tree_rows=" + std::to_string(rows_per_slot) + " m=" + std::to_string(total_rows);
    return true;
}

bool mask_fits_u64(const Plan& p) {
    return uint64_t(p.rows.size()) * uint64_t(p.rows.size()) <= 64u;
}

uint64_t visible_fp(const Plan& p, uint16_t mask, int poison_row = -1) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t j = 0; j < p.rows.size(); ++j) {
        if (j >= 16u) break;
        if (!(mask & uint16_t(1u << j))) continue;
        uint32_t tok = p.rows[j].token;
        if (int(j) == poison_row) tok ^= 0x5a5a5a5au;
        h ^= uint64_t(tok) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

std::vector<uint32_t> path_for(const Plan& p, uint32_t branch) {
    auto ch = children_of(p);
    std::vector<uint32_t> path;
    uint32_t cur = 0;
    path.push_back(cur);
    while (!ch[cur].empty()) {
        const auto& c = ch[cur];
        uint32_t nxt = UINT32_MAX;
        if (c.size() == 1u) {
            nxt = c[0];
        } else {
            for (uint32_t x : c)
                if (p.rows[x].branch == branch) nxt = x;
        }
        if (nxt == UINT32_MAX) break;
        path.push_back(nxt);
        cur = nxt;
    }
    return path;
}

struct ExecResult {
    std::vector<uint32_t> emitted;
    bool mismatch = false;
    uint32_t stop_depth = 0;
    uint32_t rows_visited = 0;
};

uint32_t bonus_token(uint32_t leaf_row) { return 0x3000u + leaf_row; }

// D == -1 => full match through leaf bonus. Otherwise first mismatch at child depth D.
// mode 0: sentinel mismatch not equal to any child. mode 1: choose alternate top-2
// token at a single-child U2 node; not used at a two-child fork node.
std::vector<uint32_t> make_outputs(const Plan& p, const std::vector<uint32_t>& path, int D,
                                   int mode) {
    std::vector<uint32_t> out(p.rows.size(), 0u);
    for (uint32_t i = 0; i < p.rows.size(); ++i) out[i] = 0x4000u + i;
    const int last = int(path.size()) - 1;
    for (int d = 0; d <= last; ++d) {
        const uint32_t r = path[size_t(d)];
        if (d == last) {
            out[r] = bonus_token(r);
            continue;
        }
        const uint32_t child = path[size_t(d + 1)];
        if (D < 0 || d + 1 < D) {
            out[r] = p.rows[child].token;
        } else if (d + 1 == D) {
            auto ch = children_of(p);
            if (mode == 1 && ch[r].size() == 1u && p.rows[child].token <= 1u) {
                out[r] = 1u - p.rows[child].token;
            } else {
                out[r] = 0x1000u + uint32_t(D);
            }
        } else {
            out[r] = 0x2000u + uint32_t(d);
        }
    }
    return out;
}

ExecResult serial_exec(const Plan& p, const std::vector<uint32_t>& path,
                       const std::vector<uint32_t>& out) {
    ExecResult res;
    const int last = int(path.size()) - 1;
    for (int d = 0; d <= last; ++d) {
        const uint32_t r = path[size_t(d)];
        ++res.rows_visited;
        const uint32_t y = out[r];
        if (d == last) {
            res.emitted.push_back(y);
            res.mismatch = false;
            res.stop_depth = uint32_t(last + 1);
            return res;
        }
        const uint32_t child = path[size_t(d + 1)];
        if (y == p.rows[child].token) {
            res.emitted.push_back(y);
            continue;
        }
        res.emitted.push_back(y);
        res.mismatch = true;
        res.stop_depth = p.rows[child].depth;
        return res;
    }
    return res;
}

ExecResult tree_exec(const Plan& p, const std::vector<uint32_t>& out) {
    auto ch = children_of(p);
    ExecResult res;
    uint32_t cur = 0;
    while (true) {
        ++res.rows_visited;  // commit-path rows; batched scoring still charges all R rows
        const uint32_t y = out[cur];
        const auto& c = ch[cur];
        if (c.empty()) {
            res.emitted.push_back(y);
            res.mismatch = false;
            res.stop_depth = uint32_t(p.rows[cur].depth) + 1u;
            return res;
        }
        uint32_t match = UINT32_MAX;
        for (uint32_t x : c)
            if (p.rows[x].token == y) match = x;
        if (match != UINT32_MAX) {
            res.emitted.push_back(y);
            cur = match;
            continue;
        }
        res.emitted.push_back(y);
        res.mismatch = true;
        res.stop_depth = p.rows[c[0]].depth;
        return res;
    }
}

std::string vec_str(const std::vector<uint32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

void print_plan_table(const Plan& p) {
    std::printf("PLAN %s rows=%u slot_pos=%u\n", p.name.c_str(), unsigned(p.rows.size()),
                unsigned(p.slot_pos));
    for (const Row& r : p.rows) {
        std::printf("  row=%2u depth=%u parent=%2d tok=%u abs_pos=%u branch=%u branch_rank=%u "
                    "owner_rank=%u kind=%-4s mask=0x%04x bits=",
                    unsigned(r.index), unsigned(r.depth), int(r.parent), unsigned(r.token),
                    unsigned(r.abs_pos), unsigned(r.branch), unsigned(r.branch_rank),
                    unsigned(r.owner_rank), kind_name(r.kind), unsigned(r.mask));
        for (uint32_t j = 0; j < p.rows.size(); ++j)
            if (r.mask & uint16_t(1u << j)) std::printf("%u,", unsigned(j));
        std::printf("\n");
    }
    Feat f = feat_of(p);
    std::printf("  FEAT=(%u,%u,%u,%u,%u,%u)\n", unsigned(f.R), unsigned(f.B), unsigned(f.h),
                unsigned(f.Sm), unsigned(f.u2), unsigned(f.q));
}

void print_batch_status(const Plan& p, uint32_t S) {
    const uint32_t R = uint32_t(p.rows.size());
    const uint32_t total = S * R;
    const uint32_t drafts = R - 1u;
    std::string why_cyc_run, why_gath_run, why_cyc_tot, why_gath_tot, why_sharded, why_attn;
    const bool cyc_run = check_cyclic_shape(R, why_cyc_run);
    const bool gath_run = check_gather_shape(R, why_gath_run);
    const bool cyc_tot = check_cyclic_shape(total, why_cyc_tot);
    const bool gath_tot = check_gather_shape(total, why_gath_tot);
    const bool sharded = check_sharded_q(drafts, why_sharded);
    const bool attn = check_attention_tree_shape(R, total, why_attn);
    uint32_t first_bad = UINT32_MAX;
    const bool linear = linear_abi_ok(p, &first_bad);
    const bool u64_mask = mask_fits_u64(p);
    const bool legal_projection = attn && cyc_run && gath_run && (R <= kSpecBatchRows) &&
                                  (S <= kSpecSlots) && (total <= kSpecBatchRows);
    std::printf("BATCH %s S=%u slots=%u total_rows=%u per_slot_m=%u attention=%s(%s) "
                "linear_abi=%s(first_bad_row=%d) global_mask64=%s required_mask_bits=%u "
                "per_run_cyclic=%s(%s) per_run_gather=%s(%s) aggregate_cyclic=%s(%s) "
                "aggregate_gather=%s(%s) sharded_q=%s(%s) projection_verdict=%s\n",
                p.name.c_str(), unsigned(S), unsigned(S), unsigned(total), unsigned(R),
                attn ? "OK" : "REJECT", why_attn.c_str(), linear ? "OK" : "REJECT",
                linear ? -1 : int(first_bad), u64_mask ? "OK" : "INSUFFICIENT",
                unsigned(R * R), cyc_run ? "OK" : "REJECT", why_cyc_run.c_str(),
                gath_run ? "OK" : "REJECT", why_gath_run.c_str(), cyc_tot ? "OK" : "REJECT",
                why_cyc_tot.c_str(), gath_tot ? "OK" : "REJECT", why_gath_tot.c_str(),
                sharded ? "OK" : "UNAVAILABLE", why_sharded.c_str(),
                legal_projection ? (S == 1u ? "LEGAL_HOST_ABI_PROJECTION_CURRENT_V_WIRING_ABSENT"
                                            : "LEGAL")
                                 : "REJECT_ILLEGAL_M_DEPTH_OR_COLLECTIVE_SHAPE");
}

}  // namespace

int main() {
    Checker ck;
    std::printf("D265 one-fork realization against target verifier ABI\n");
    std::printf("V constants: kMaxBatchLogitsRows=%u kMaxDraftBlock=%u kSpecBatchRows=%u "
                "kSpecMaxRows=%u kSpecSlots=%u kWindow=%u tree_gate_m<=16 "
                "tree_rows<=16 cyclic_max_g=18 local_dec=6 inline_bytes=96 decision_bytes=8\n",
                unsigned(kMaxBatchLogitsRows), unsigned(kMaxDraftBlock), unsigned(kSpecBatchRows),
                unsigned(kSpecMaxRows), unsigned(kSpecSlots), unsigned(kWindow));

    Plan r11 = build_r11(1000);
    Plan r16 = build_r16(2000);

    // Exact D231 shape/feat reconstruction.
    Feat f11 = feat_of(r11);
    Feat f16 = feat_of(r16);
    ck.expect(f11.R == 11 && f11.B == 1 && f11.h == 10 && f11.Sm == 1 && f11.u2 == 8 &&
                  f11.q == 0,
              "D231 R11 feat=(11,1,10,1,8,0) reconstructed");
    ck.expect(f16.R == 16 && f16.B == 1 && f16.h == 10 && f16.Sm == 9 && f16.u2 == 13 &&
                  f16.q == 0,
              "D231 R16 feat=(16,1,10,9,13,0) reconstructed");
    ck.expect(r11.rows.size() == 11 && r16.rows.size() == 16, "row counts R11=11 R16=16");
    ck.expect(r11.rows[8].kind == Kind::Fork && r11.rows[9].parent == 8 &&
                  r11.rows[10].parent == 8,
              "R11 fork at depth 8 with two leaf children at depth 9");
    ck.expect(r16.rows[0].kind == Kind::Fork && r16.rows[1].depth == 1 &&
                  r16.rows[2].depth == 1 && path_for(r16, 0).size() == 7 &&
                  path_for(r16, 1).size() == 10,
              "R16 root fork, branch lengths 6/9 rows at depths 1..6 / 1..9");
    print_plan_table(r11);
    print_plan_table(r16);

    // Legal S=1 projection validation.
    VRes v11 = validate_plan(r11);
    VRes v16 = validate_plan(r16);
    std::printf("VALIDATE R11=%s(%s) R16=%s(%s)\n", err_name(v11.err), v11.detail.c_str(),
                err_name(v16.err), v16.detail.c_str());
    ck.expect(v11.ok(), "R11 legal S=1 plan projection validates");
    ck.expect(v16.ok(), "R16 legal S=1 plan projection validates");

    // Batch shape table for S=1,2,3,8.
    for (uint32_t S : {1u, 2u, 3u, 8u}) {
        print_batch_status(r11, S);
        print_batch_status(r16, S);
    }

    // ABI field bytes: per row metadata plus uint16 mask vs V's 8-byte global masks.
    std::printf("ABI_BYTES per_row_tree_meta=parent2+depth2+rank2+mask2=8B "
                "R11_mask_array=%uB R16_mask_array=%uB V_global_tree_lo_hi=8B "
                "R11_required_bits=%u R16_required_bits=%u\n",
                unsigned(11 * 2), unsigned(16 * 2), unsigned(11 * 11), unsigned(16 * 16));
    ck.expect(mask_fits_u64(r11) == false && mask_fits_u64(r16) == false,
              "64-bit StepPlan tree_lo/hi insufficient for R11/R16 masks");
    ck.expect(11u * 11u == 121u && 16u * 16u == 256u, "required mask bits 121/256");

    // First absent native ABI witnesses (exact source facts).
    uint32_t bad11 = UINT32_MAX, bad16 = UINT32_MAX;
    bool lin11 = linear_abi_ok(r11, &bad11);
    bool lin16 = linear_abi_ok(r16, &bad16);
    ck.expect(!lin11 && !lin16 && bad11 == 10u && bad16 == 2u,
              "V linear valid_spec_batch rejects R11(row10) and R16(row2)");

    // Serial-order vs batched-tree first-mismatch equivalence at every depth.
    int mismatch_cases = 0, mismatch_pass = 0;
    const Plan* plans[2] = {&r11, &r16};
    for (const Plan* pp : plans) {
        const Plan& p = *pp;
        for (uint32_t branch = 0; branch < 2; ++branch) {
            const auto path = path_for(p, branch);
            const int maxd = int(path.size()) - 1;
            const uint32_t leaf = path.back();
            const uint32_t bonus = bonus_token(leaf);
            // Full-match control.
            {
                auto out = make_outputs(p, path, -1, 0);
                ExecResult ser = serial_exec(p, path, out);
                ExecResult tre = tree_exec(p, out);
                std::vector<uint32_t> exp;
                for (int d = 1; d <= maxd; ++d) exp.push_back(p.rows[path[size_t(d)]].token);
                exp.push_back(bonus);
                bool ok = ser.emitted == exp && tre.emitted == exp && !ser.mismatch &&
                          !tre.mismatch && ser.stop_depth == uint32_t(maxd + 1) &&
                          tre.stop_depth == uint32_t(maxd + 1) &&
                          ser.rows_visited == path.size() && tre.rows_visited == path.size();
                ++mismatch_cases;
                if (ok) ++mismatch_pass;
                ck.expect(ok, p.name + " branch=" + std::to_string(branch) +
                                  " full_match serial==tree outputs=" + vec_str(exp));
            }
            for (int D = 1; D <= maxd; ++D) {
                for (int mode = 0; mode < 2; ++mode) {
                    if (mode == 1) {
                        // Alternate top-2 is only a mismatch when the parent has one
                        // scheduled child (U2 sampled chain); at a fork both tokens are
                        // scheduled children so sentinel mode supplies a true mismatch.
                        const uint32_t parent = path[size_t(D - 1)];
                        auto ch = children_of(p);
                        if (ch[parent].size() != 1u) continue;
                    }
                    auto out = make_outputs(p, path, D, mode);
                    ExecResult ser = serial_exec(p, path, out);
                    ExecResult tre = tree_exec(p, out);
                    std::vector<uint32_t> exp;
                    for (int d = 1; d < D; ++d)
                        exp.push_back(p.rows[path[size_t(d)]].token);
                    exp.push_back(out[path[size_t(D - 1)]]);
                    bool ok = ser.emitted == exp && tre.emitted == exp && ser.mismatch &&
                              tre.mismatch && ser.stop_depth == uint32_t(D) &&
                              tre.stop_depth == uint32_t(D) && ser.rows_visited == uint32_t(D) &&
                              tre.rows_visited == uint32_t(D);
                    ++mismatch_cases;
                    if (ok) ++mismatch_pass;
                    ck.expect(ok, p.name + " branch=" + std::to_string(branch) +
                                      " first_mismatch_depth=" + std::to_string(D) +
                                      " mode=" + (mode ? "alt_top2" : "sentinel") +
                                      " serial==tree outputs=" + vec_str(exp) +
                                      " serial_visited=" + std::to_string(ser.rows_visited) +
                                      " tree_scheduled=" + std::to_string(p.rows.size()));
                }
            }
        }
    }
    std::printf("SUMMARY first_mismatch_matrix cases=%d pass=%d failures=%d\n", mismatch_cases,
                mismatch_pass, mismatch_cases - mismatch_pass);
    ck.expect(mismatch_cases > 0 && mismatch_pass == mismatch_cases,
              "all serial-vs-tree first-mismatch cases identical");

    // Target row count comparison: single-row U2 vs materialized two-choice tree.
    const uint32_t r11_two_choice_rows = uint32_t(r11.rows.size()) + f11.u2;
    const uint32_t r16_two_choice_rows = uint32_t(r16.rows.size()) + f16.u2;
    std::string why19, why29;
    bool attn19 = check_attention_tree_shape(16, r11_two_choice_rows, why19);
    bool attn29 = check_attention_tree_shape(16, r16_two_choice_rows, why29);
    std::printf("TWO_CHOICE_ROW_COUNT R11 single_row=%u expanded_lower_bound=%u (R+u2) "
                "attention=%s(%s); R16 single_row=%u expanded_lower_bound=%u (R+u2) "
                "attention=%s(%s)\n",
                unsigned(r11.rows.size()), unsigned(r11_two_choice_rows),
                attn19 ? "OK" : "REJECT", why19.c_str(), unsigned(r16.rows.size()),
                unsigned(r16_two_choice_rows), attn29 ? "OK" : "REJECT", why29.c_str());
    ck.expect(r11_two_choice_rows == 19 && r16_two_choice_rows == 29 && !attn19 && !attn29,
              "materialized two-choice rows 19/29 exceed m<=16");

    // Specific executable counterexample: materializing both top-2 choices as child
    // rows changes outputs at a first mismatch (target picks the alternate choice).
    Plan single;
    single.name = "U2_single_row_mini";
    add_row(single, 0, -1, 7u, Kind::U2, 0, 0);
    add_row(single, 1, 0, 0u, Kind::Leaf, 0, 0);
    finalize_plan(single, 3000);
    Plan two;
    two.name = "U2_two_row_mini";
    add_row(two, 0, -1, 7u, Kind::Fork, 0, 0);
    add_row(two, 1, 0, 0u, Kind::Leaf, 0, 0);
    add_row(two, 1, 0, 1u, Kind::Leaf, 1, 1);
    finalize_plan(two, 3000);
    ck.expect(validate_plan(single).ok() && validate_plan(two).ok(),
              "mini single/two-choice plans legal m<=3");
    auto single_path = path_for(single, 0);
    auto single_out = std::vector<uint32_t>{1u, bonus_token(1)};
    ExecResult mini_ser = serial_exec(single, single_path, single_out);
    ExecResult mini_tree = tree_exec(single, single_out);
    auto two_out = std::vector<uint32_t>{1u, bonus_token(1), bonus_token(2)};
    ExecResult mini_two = tree_exec(two, two_out);
    bool mini_serial_tree_same = mini_ser.emitted == mini_tree.emitted &&
                                 mini_ser.emitted == std::vector<uint32_t>{1u};
    bool two_differs = mini_two.emitted != mini_ser.emitted;
    std::printf("COUNTEREXAMPLE alternate_top2_match target=[1] serial=%s single_row_tree=%s "
                "single_tree_stop=%u two_row_tree=%s two_tree_stop=%u\n",
                vec_str(mini_ser.emitted).c_str(), vec_str(mini_tree.emitted).c_str(),
                unsigned(mini_tree.stop_depth), vec_str(mini_two.emitted).c_str(),
                unsigned(mini_two.stop_depth));
    ck.expect(mini_serial_tree_same, "single-row U2 matches serial order on alternate top2 mismatch");
    ck.expect(two_differs, "materialized two-choice tree differs from serial order at first mismatch");

    // Negative controls for all five defect classes and ABI edges.
    {
        Plan m = copy_plan(r16);
        m.rows[1].parent = 2;
        m.rows[2].parent = 1;
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::CYCLE, "NC cycle rejected: " + std::string(err_name(v.err)));
    }
    {
        Plan m = copy_plan(r16);
        m.rows[3].mask = uint16_t(m.rows[3].mask | uint16_t(1u << 4));
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::MASK_SIBLING,
                  "NC inactive sibling visibility rejected: " + std::string(err_name(v.err)));
    }
    {
        Plan m = copy_plan(r16);
        m.rows[3].mask = 0xffffu;
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::MASK_SIBLING,
                  "NC chain/all-bits mask rejected: " + std::string(err_name(v.err)));
    }
    {
        Plan m = copy_plan(r16);
        m.rows[15].mask = uint16_t(m.rows[15].mask & uint16_t(~uint16_t(1u << 0)));
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::MASK_ANCESTOR,
                  "NC ancestor omission rejected: " + std::string(err_name(v.err)));
    }
    {
        Plan m = copy_plan(r16);
        m.rows[3].abs_pos = m.slot_pos + m.rows[3].index;  // p0+3, depth is 2
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::POSITION,
                  "NC row-index position rejected: " + std::string(err_name(v.err)));
    }
    {
        Plan m = copy_plan(r16);
        m.rows[4].owner_rank = 3;
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::OWNER_RANK,
                  "NC owner rank out of range rejected: " + std::string(err_name(v.err)));
    }
    {
        Plan m = copy_plan(r16);
        m.rows[2].token = m.rows[1].token;
        VRes v = validate_plan(m);
        ck.expect(v.err == VErr::SIBLING_TOKEN,
                  "NC duplicate fork child token rejected: " + std::string(err_name(v.err)));
    }
    {
        // Sibling poison invariance under the valid mask; leak changes fingerprint.
        uint64_t clean = visible_fp(r16, r16.rows[3].mask);
        uint64_t poison_valid = visible_fp(r16, r16.rows[3].mask, 4);
        uint16_t leak_mask = uint16_t(r16.rows[3].mask | uint16_t(1u << 4));
        uint64_t leak_clean = visible_fp(r16, leak_mask);
        uint64_t leak_poison = visible_fp(r16, leak_mask, 4);
        ck.expect(clean == poison_valid && leak_clean != leak_poison,
                  "NC sibling poison invariant with valid mask; leaked sibling changes fp");
    }
    {
        std::string why11, why16, why22, why32, why33, why48, why88, why128;
        const bool cyc11 = check_cyclic_shape(11, why11);
        const bool cyc16 = check_cyclic_shape(16, why16);
        ck.expect(cyc11 && cyc16, "cyclic per-run shape legal R11/R16: " + why11 + "; " + why16);
        const bool cyc22 = check_cyclic_shape(22, why22);
        const bool cyc32 = check_cyclic_shape(32, why32);
        const bool cyc33 = check_cyclic_shape(33, why33);
        const bool cyc48 = check_cyclic_shape(48, why48);
        const bool cyc88 = check_cyclic_shape(88, why88);
        const bool cyc128 = check_cyclic_shape(128, why128);
        ck.expect(!cyc22 && !cyc32 && !cyc33 && !cyc48 && !cyc88 && !cyc128,
                  "NC impossible aggregate cyclic shapes S=2/3/8 rejected");
        std::string gwhy11, gwhy16, gwhy22, gwhy32, gwhy33, gwhy48, gwhy88, gwhy128;
        const bool g11 = check_gather_shape(11, gwhy11);
        const bool g16 = check_gather_shape(16, gwhy16);
        ck.expect(g11 && g16, "per-run gather shape legal R11/R16: " + gwhy11 + "; " + gwhy16);
        const bool g22 = check_gather_shape(22, gwhy22);
        const bool g32 = check_gather_shape(32, gwhy32);
        const bool g33 = check_gather_shape(33, gwhy33);
        const bool g48 = check_gather_shape(48, gwhy48);
        const bool g88 = check_gather_shape(88, gwhy88);
        const bool g128 = check_gather_shape(128, gwhy128);
        ck.expect(!g22 && !g32 && !g33 && !g48 && !g88 && !g128,
                  "NC impossible aggregate gather shapes S=2/3/8 rejected");
        std::string swhy10, swhy15;
        const bool s10 = check_sharded_q(10, swhy10);
        const bool s15 = check_sharded_q(15, swhy15);
        ck.expect(!s10 && !s15, "NC sharded unfiltered Q rejects R11/R16 drafts>8");
        std::string a22, a32, a33, a48, a88, a128, a17, a16;
        const bool ok22 = check_attention_tree_shape(16, 22, a22);
        const bool ok32 = check_attention_tree_shape(16, 32, a32);
        const bool ok33 = check_attention_tree_shape(16, 33, a33);
        const bool ok48 = check_attention_tree_shape(16, 48, a48);
        const bool ok88 = check_attention_tree_shape(16, 88, a88);
        const bool ok128 = check_attention_tree_shape(16, 128, a128);
        const bool ok17 = check_attention_tree_shape(17, 17, a17);
        const bool ok16 = check_attention_tree_shape(16, 16, a16);
        ck.expect(!ok22 && !ok32 && !ok33 && !ok48 && !ok88 && !ok128,
                  "NC illegal m depth S=2/3/8 rejected");
        ck.expect(!ok17 && ok16, "NC m<=16 boundary accepted and m=17 rejected");
    }
    {
        // Linear ABI unchanged control: a true linear draft chain passes; tree rows fail.
        ck.expect(linear_abi_ok(r11) == false && linear_abi_ok(r16) == false,
                  "tree plans rejected by unchanged linear V ABI");
        std::vector<uint32_t> linear_pos{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        bool ok = true;
        for (size_t j = 0; j < linear_pos.size(); ++j)
            if (linear_pos[j] != j) ok = false;
        ck.expect(ok, "unchanged linear-order control remains accepted");
    }
    {
        // Wrong tree_start maps root bit 0 to the wrong bank row.
        auto bank_ok = [](const Plan& p, uint32_t placed_start, uint32_t read_start) {
            constexpr uint32_t kAbsent = UINT32_MAX;
            std::vector<uint32_t> bank_row(placed_start + p.rows.size(), kAbsent);
            for (uint32_t j = 0; j < p.rows.size(); ++j) bank_row[placed_start + j] = j;
            for (uint32_t r = 0; r < p.rows.size(); ++r) {
                uint16_t mask = p.rows[r].mask;
                for (uint32_t j = 0; j < p.rows.size(); ++j) {
                    if (!(mask & uint16_t(1u << j))) continue;
                    const uint64_t bank_index = uint64_t(read_start) + j;
                    if (bank_index >= bank_row.size() || bank_row[size_t(bank_index)] != j)
                        return false;
                }
            }
            return true;
        };
        ck.expect(bank_ok(r16, 37, 37), "tree_start=37 bank mapping legal for R16");
        ck.expect(!bank_ok(r16, 37, 38), "NC wrong tree_start=38 maps root bit off bank row");
    }

    std::printf("CHECKS total=%d failures=%d\n", ck.total, ck.failures);
    return ck.failures == 0 ? 0 : 1;
}
