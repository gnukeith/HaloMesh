// Host verification suite for flash_spec_verify.hpp.
//
// Compiles cleanly with:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror test_flash_spec_verify.cpp
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror test_flash_spec_verify.cpp
//   clang++ -std=c++20 -O1 -g -fsanitize=address,undefined test_flash_spec_verify.cpp
//
// Stdout is intentionally limited to integers and ASCII strings so GCC and
// Clang optimized builds can be compared byte-for-byte.

#include "flash_spec_verify.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace {

using namespace flash_spec;

constexpr uint32_t V = kFlashVocab;

uint64_t g_checks = 0;
uint64_t g_fails = 0;
uint64_t g_hash = 14695981039346656037ull;

template <typename T>
void mix_val(T value) noexcept {
    const uint64_t x = static_cast<uint64_t>(value);
    for (int i = 0; i < 8; ++i) {
        g_hash ^= (x >> (8 * i)) & 0xFFull;
        g_hash *= 1099511628211ull;
    }
}

bool check(bool ok, const char* what) {
    ++g_checks;
    mix_val(ok ? 1u : 0u);
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what);
    }
    return ok;
}

struct TopoDef {
    const char* name;
    uint32_t m;
    std::array<int32_t, kMaxTreeNodes> parent;
};

constexpr std::array<TopoDef, 10> kTopos = {{
    {"chain-4", 4, {-1, 0, 1, 2, 0, 0, 0, 0}},
    {"chain-5", 5, {-1, 0, 1, 2, 3, 0, 0, 0}},
    {"binary-tree-5", 5, {-1, 0, 0, 1, 1, 0, 0, 0}},
    {"star-4", 4, {-1, -1, -1, -1, 0, 0, 0, 0}},
    {"skewed-6", 6, {-1, 0, 0, 1, 2, 3, 0, 0}},
    {"front-heavy-6", 6, {-1, -1, -1, 0, 0, 3, 0, 0}},
    {"caterpillar-6", 6, {-1, 0, 0, 1, 1, 2, 0, 0}},
    {"two-chain-6", 6, {-1, -1, 0, 1, 2, 3, 0, 0}},
    {"deep-tree-7", 7, {-1, 0, 1, 1, 2, 4, 5, 0}},
    {"full-ish-8", 8, {-1, 0, 0, 1, 1, 2, 2, 3}},
}};

constexpr std::array<uint32_t, 10> kPool = {
    0u, 1u, 7u, 42u, 87392u, 174784u, 123456u, 200000u, 262143u, 99999u,
};

DraftTree make_topo_tree(const TopoDef& topo, uint32_t token_base = 30000u) {
    DraftTree tree{};
    tree.size = topo.m;
    for (uint32_t i = 0u; i < topo.m; ++i) {
        tree.parent[i] = topo.parent[i];
        tree.token[i] = token_base + 31u * i;
        tree.draft_prob[i] = 0.1;
    }
    return tree;
}

void assign_draft_probs(DraftTree& tree, bool flat_full_vocab = false) {
    for (int32_t parent = -1; parent < static_cast<int32_t>(tree.size); ++parent) {
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < tree.size; ++i) {
            if (tree.parent[i] == parent) ++count;
        }
        if (count == 0u) continue;
        const double q = flat_full_vocab ? (2.0 / static_cast<double>(V))
                                         : (0.5 / static_cast<double>(count));
        for (uint32_t i = 0u; i < tree.size; ++i) {
            if (tree.parent[i] == parent) tree.draft_prob[i] = q;
        }
    }
}

struct ExpectedOutcome {
    Status status = Status::kOk;
    StopReason reason = StopReason::kNone;
    uint32_t accepted_len = 0u;
    std::array<uint16_t, kMaxTreeNodes> path{};
    uint32_t bonus = kInvalidToken;
    uint32_t commit_count = 0u;
    std::array<uint32_t, kMaxEmit> emitted{};
    uint32_t emitted_count = 0u;
};

bool failed_as(const VerifyResult& r, Status status) {
    return r.status == status && r.rollback.accepted_len == 0u &&
           r.rollback.commit_count == 0u &&
           r.rollback.bonus_token == kInvalidToken &&
           r.emitted_count == 0u && r.stop_reason == StopReason::kNone;
}

bool outcome_matches(
    const VerifyResult& r,
    const ExpectedOutcome& e,
    const DraftTree& tree,
    uint32_t vocab_size) {
    if (r.status != e.status) return false;
    if (r.status != Status::kOk) {
        return r.rollback.accepted_len == 0u && r.rollback.commit_count == 0u &&
               r.rollback.bonus_token == kInvalidToken && r.emitted_count == 0u &&
               r.stop_reason == StopReason::kNone;
    }
    if (r.stop_reason != e.reason ||
        r.rollback.accepted_len != e.accepted_len ||
        r.rollback.commit_count != e.commit_count ||
        r.rollback.bonus_token != e.bonus ||
        r.emitted_count != e.emitted_count) {
        return false;
    }
    if (r.rollback.commit_count != r.emitted_count) return false;
    const uint32_t bonus_count =
        (r.rollback.bonus_token == kInvalidToken) ? 0u : 1u;
    if (r.rollback.commit_count != r.rollback.accepted_len + bonus_count)
        return false;
    if (r.rollback.accepted_len > tree.size) return false;
    int32_t prev = -1;
    for (uint32_t i = 0u; i < r.rollback.accepted_len; ++i) {
        const uint32_t node = r.rollback.accepted_tree_path[i];
        if (node >= tree.size) return false;
        if (tree.parent[node] != prev) return false;
        if (r.emitted_tokens[i] != tree.token[node]) return false;
        if (e.path[i] != static_cast<uint16_t>(node)) return false;
        prev = static_cast<int32_t>(node);
    }
    if (r.rollback.bonus_token != kInvalidToken) {
        if (r.rollback.bonus_token >= vocab_size) return false;
        if (r.emitted_tokens[r.rollback.accepted_len] != r.rollback.bonus_token)
            return false;
    }
    for (uint32_t i = 0u; i < r.emitted_count; ++i) {
        if (r.emitted_tokens[i] != e.emitted[i]) return false;
    }
    return true;
}

void record_result(const VerifyResult& r) {
    mix_val(static_cast<uint32_t>(r.status));
    mix_val(static_cast<uint32_t>(r.stop_reason));
    mix_val(r.rollback.accepted_len);
    mix_val(r.rollback.commit_count);
    mix_val(r.rollback.bonus_token);
    mix_val(r.emitted_count);
    for (uint32_t i = 0u; i < r.rollback.accepted_len; ++i)
        mix_val(r.rollback.accepted_tree_path[i]);
    for (uint32_t i = 0u; i < r.emitted_count; ++i) mix_val(r.emitted_tokens[i]);
}

void check_outcome(
    const VerifyResult& r,
    const ExpectedOutcome& e,
    const DraftTree& tree,
    const char* what) {
    check(outcome_matches(r, e, tree, V), what);
    record_result(r);
}

ExpectedOutcome reference_greedy(
    const DraftTree& tree,
    const std::vector<uint32_t>& target_token,
    uint32_t eos_token,
    uint32_t max_tokens) {
    ExpectedOutcome out{};
    int32_t cur = -1;
    uint32_t ctx = 0u;
    uint32_t emitted = 0u;
    while (true) {
        if (emitted >= max_tokens) {
            out.reason = StopReason::kMaxTokens;
            break;
        }
        const uint32_t want = target_token[ctx];
        int32_t next = -1;
        for (uint32_t i = 0u; i < tree.size; ++i) {
            if (tree.parent[i] == cur && tree.token[i] == want) {
                next = static_cast<int32_t>(i);
                break;
            }
        }
        if (next >= 0) {
            out.emitted[emitted++] = want;
            out.path[out.accepted_len++] = static_cast<uint16_t>(next);
            if (eos_token != kInvalidToken && want == eos_token) {
                out.reason = StopReason::kEos;
                break;
            }
            if (emitted >= max_tokens) {
                out.reason = StopReason::kMaxTokens;
                break;
            }
            cur = next;
            ctx = static_cast<uint32_t>(next) + 1u;
        } else {
            out.emitted[emitted++] = want;
            out.bonus = want;
            if (eos_token != kInvalidToken && want == eos_token) {
                out.reason = StopReason::kEos;
            } else if (emitted >= max_tokens) {
                out.reason = StopReason::kMaxTokens;
            } else {
                bool has_child = false;
                for (uint32_t i = 0u; i < tree.size; ++i) {
                    if (tree.parent[i] == cur) {
                        has_child = true;
                        break;
                    }
                }
                out.reason = has_child ? StopReason::kMismatch : StopReason::kLeaf;
            }
            break;
        }
    }
    out.commit_count = emitted;
    out.emitted_count = emitted;
    return out;
}

struct LogitsBuilder {
    std::vector<float> buf;

    void reset(uint32_t m) { buf.assign(static_cast<size_t>(m + 1u) * V, -1000.0f); }
    float* row(uint32_t ctx) { return buf.data() + static_cast<size_t>(ctx) * V; }
    std::span<const float> root() const { return {buf.data(), V}; }
    std::span<const float> nodes(uint32_t m) const {
        return {buf.data() + V, static_cast<size_t>(m) * V};
    }
};

void run_greedy_chain_case(
    LogitsBuilder& lb,
    const std::vector<uint32_t>& tokens,
    const std::vector<double>& draft_probs,
    const std::vector<uint32_t>& target_token,
    uint32_t eos_token,
    uint32_t max_tokens,
    const char* what) {
    const uint32_t m = static_cast<uint32_t>(tokens.size());
    lb.reset(m);
    for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target_token[ctx]] = 1.0f;
    const VerifyResult r = verify_greedy_chain(
        std::span<const uint32_t>(tokens.data(), m),
        std::span<const double>(draft_probs.data(), m),
        lb.root(),
        lb.nodes(m),
        eos_token,
        max_tokens);
    DraftTree chain{};
    const Status made = make_chain_tree(
        std::span<const uint32_t>(tokens.data(), m),
        std::span<const double>(draft_probs.data(), m),
        chain);
    check(made == Status::kOk, "make_chain_tree ok");
    const ExpectedOutcome expected =
        reference_greedy(chain, target_token, eos_token, max_tokens);
    check_outcome(r, expected, chain, what);
}

void test_ties_and_laaa1_keys(LogitsBuilder& lb) {
    // Direct key parity with LA-AA1 flash_head::encode_greedy_key.
    const uint64_t k_pos_zero_10 = greedy_key(0.0f, 10u);
    const uint64_t k_neg_zero_10 = greedy_key(-0.0f, 10u);
    const uint64_t k_pos_zero_20 = greedy_key(0.0f, 20u);
    check(k_pos_zero_10 == k_neg_zero_10, "signed zero canonicalizes in greedy key");
    check(k_pos_zero_10 > k_pos_zero_20, "lower ID wins zero tie");
    check(greedy_key(3.5f, 7u) > greedy_key(3.0f, 0u), "larger score wins");
    check(greedy_key(-1.0f, 7u) > greedy_key(-2.0f, 0u), "larger negative wins");

    std::vector<float> row(V, -1000.0f);
    auto set_row = [&](uint32_t id, float score) { row[id] = score; };
    auto clear_row = [&]() { std::fill(row.begin(), row.end(), -1000.0f); };
    uint32_t picked = kInvalidToken;

    clear_row();
    set_row(10u, 3.5f);
    set_row(200000u, 3.5f);
    set_row(262143u, 3.5f);
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kOk &&
              picked == 10u,
          "argmax direct tie lowest ID");

    clear_row();
    set_row(87391u, -2.0f);
    set_row(87392u, -2.0f);
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kOk &&
              picked == 87391u,
          "argmax shard boundary 87391/87392 tie");

    clear_row();
    set_row(174783u, -2.0f);
    set_row(174784u, -2.0f);
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kOk &&
              picked == 174783u,
          "argmax shard boundary 174783/174784 tie");

    clear_row();
    set_row(7u, -0.0f);
    set_row(90000u, 0.0f);
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kOk &&
              picked == 7u,
          "argmax signed zero tie lowest ID");

    clear_row();
    set_row(5u, -3.25f);
    set_row(6u, -3.25f);
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kOk &&
              picked == 5u,
          "argmax negative tie lowest ID");

    clear_row();
    set_row(262143u, 1.25f);
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kOk &&
              picked == 262143u,
          "argmax last token id 262143");

    clear_row();
    set_row(123u, std::numeric_limits<float>::quiet_NaN());
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kNonFiniteLogit,
          "argmax rejects NaN");
    clear_row();
    set_row(5u, std::numeric_limits<float>::infinity());
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kNonFiniteLogit,
          "argmax rejects +Inf");
    clear_row();
    set_row(262143u, -std::numeric_limits<float>::infinity());
    check(argmax_lowest_id(std::span<const float>(row.data(), V), V, picked) ==
              Status::kNonFiniteLogit,
          "argmax rejects -Inf");

    // Tree tie: child token is 30000, tied token 500 is lower and not a child.
    DraftTree star{};
    star.size = 2u;
    star.parent[0] = -1;
    star.parent[1] = -1;
    star.token[0] = 30000u;
    star.token[1] = 200000u;
    star.draft_prob[0] = 0.1;
    star.draft_prob[1] = 0.1;
    lb.reset(star.size);
    lb.row(0u)[30000u] = 2.0f;
    lb.row(0u)[500u] = 2.0f;
    lb.row(1u)[100u] = 1.0f;
    lb.row(2u)[101u] = 1.0f;
    std::vector<uint32_t> tgt = {500u, 0u, 0u};
    VerifyResult r = verify_greedy(star, lb.root(), lb.nodes(star.size));
    ExpectedOutcome e = reference_greedy(star, tgt, kInvalidToken, kMaxEmit);
    check_outcome(r, e, star, "greedy tree tie picks lower non-child bonus");

    // Tie between two root children chooses the lower token ID child.
    star.token[0] = 30000u;
    star.token[1] = 30000u - 1u;
    lb.reset(star.size);
    lb.row(0u)[30000u] = 2.0f;
    lb.row(0u)[29999u] = 2.0f;
    lb.row(1u)[100u] = 1.0f;
    lb.row(2u)[101u] = 1.0f;
    tgt = {29999u, 100u, 101u};
    r = verify_greedy(star, lb.root(), lb.nodes(star.size));
    e = reference_greedy(star, tgt, kInvalidToken, kMaxEmit);
    check_outcome(r, e, star, "greedy tree tie picks lower child token");
}

void test_greedy_linear_chains(LogitsBuilder& lb) {
    std::vector<uint32_t> tokens(kMaxTreeNodes);
    std::vector<double> qs(kMaxTreeNodes);
    std::vector<uint32_t> target(kMaxTreeNodes + 1u);
    for (uint32_t m = 1u; m <= kMaxTreeNodes; ++m) {
        for (uint32_t i = 0u; i < m; ++i) {
            tokens[i] = 1000u + 17u * i;
            qs[i] = 0.1;
        }
        // Full accept then leaf bonus.
        for (uint32_t i = 0u; i < m; ++i) target[i] = tokens[i];
        target[m] = 50000u + m;
        run_greedy_chain_case(lb, tokens, qs, target, kInvalidToken, kMaxEmit,
                              "greedy chain full accept");

        // Mismatch at every depth.
        for (uint32_t k = 0u; k < m; ++k) {
            for (uint32_t i = 0u; i < k; ++i) target[i] = tokens[i];
            target[k] = 60000u + k;
            for (uint32_t i = k + 1u; i <= m; ++i) target[i] = 0u;
            run_greedy_chain_case(lb, tokens, qs, target, kInvalidToken, kMaxEmit,
                                  "greedy chain mismatch");
        }

        // EOS accepted mid-chain.
        const uint32_t e = (m > 1u) ? 1u : 0u;
        for (uint32_t i = 0u; i <= e; ++i) target[i] = tokens[i];
        for (uint32_t i = e + 1u; i <= m; ++i) target[i] = 0u;
        run_greedy_chain_case(lb, tokens, qs, target, tokens[e], kMaxEmit,
                              "greedy chain EOS accepted");

        // EOS draft rejected at root; non-EOS bonus must be emitted.
        for (uint32_t i = 0u; i < m; ++i) target[i] = tokens[i];
        target[m] = 50000u + m;
        target[0] = 61000u;
        run_greedy_chain_case(lb, tokens, qs, target, tokens[0], kMaxEmit,
                              "greedy chain EOS rejected");

        // EOS emitted as leaf bonus.
        for (uint32_t i = 0u; i < m; ++i) target[i] = tokens[i];
        target[m] = 62000u;
        run_greedy_chain_case(lb, tokens, qs, target, 62000u, kMaxEmit,
                              "greedy chain EOS bonus");

        // max_tokens truncation and zero.
        for (uint32_t i = 0u; i < m; ++i) target[i] = tokens[i];
        target[m] = 63000u;
        for (uint32_t limit : {0u, 1u, 2u, m}) {
            run_greedy_chain_case(lb, tokens, qs, target, kInvalidToken, limit,
                                  "greedy chain max_tokens");
        }
    }
}

std::vector<uint32_t> first_leaf_path(const DraftTree& tree) {
    std::vector<uint32_t> path;
    int32_t cur = -1;
    while (true) {
        const Children children = children_of(tree, cur);
        if (children.count == 0u) break;
        const uint32_t chosen = children.node[0];
        path.push_back(chosen);
        cur = static_cast<int32_t>(chosen);
    }
    return path;
}

void test_greedy_tree_topologies(LogitsBuilder& lb) {
    std::vector<uint32_t> target(kMaxTreeNodes + 1u);
    for (size_t ti = 0u; ti < kTopos.size(); ++ti) {
        const TopoDef& topo = kTopos[ti];
        DraftTree tree = make_topo_tree(topo);
        check(validate_tree(tree) == Status::kOk, "validate greedy topology");
        const uint32_t m = tree.size;

        // Full accept along first-child path to a leaf, then leaf bonus.
        const std::vector<uint32_t> path = first_leaf_path(tree);
        std::fill(target.begin(), target.end(), 0u);
        for (uint32_t idx = 0u; idx < path.size(); ++idx) {
            const uint32_t node = path[idx];
            const uint32_t pctx = (tree.parent[node] < 0)
                                      ? 0u
                                      : static_cast<uint32_t>(tree.parent[node]) + 1u;
            target[pctx] = tree.token[node];
        }
        const uint32_t leaf_ctx = path.back() + 1u;
        const uint32_t leaf_bonus = 88000u + static_cast<uint32_t>(ti);
        target[leaf_ctx] = leaf_bonus;
        lb.reset(m);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
        VerifyResult r = verify_greedy(tree, lb.root(), lb.nodes(m));
        ExpectedOutcome e = reference_greedy(tree, target, kInvalidToken, kMaxEmit);
        check_outcome(r, e, tree, "greedy tree full path");

        // Reject at root.
        target[0] = 75000u + static_cast<uint32_t>(ti);
        lb.reset(m);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
        r = verify_greedy(tree, lb.root(), lb.nodes(m));
        e = reference_greedy(tree, target, kInvalidToken, kMaxEmit);
        check_outcome(r, e, tree, "greedy tree reject root");

        // Accept first path node, reject at its context.
        std::fill(target.begin(), target.end(), 0u);
        target[0] = tree.token[path[0]];
        target[path[0] + 1u] = 76000u + static_cast<uint32_t>(ti);
        lb.reset(m);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
        r = verify_greedy(tree, lb.root(), lb.nodes(m));
        e = reference_greedy(tree, target, kInvalidToken, kMaxEmit);
        check_outcome(r, e, tree, "greedy tree reject after first");

        // Branch choice: reach first context with >=2 children and pick second child.
        uint32_t branch_ctx = kInvalidToken;
        Children branch_children{};
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) {
            const int32_t parent = (ctx == 0u) ? -1 : static_cast<int32_t>(ctx - 1u);
            const Children children = children_of(tree, parent);
            if (children.count >= 2u) {
                branch_ctx = ctx;
                branch_children = children;
                break;
            }
        }
        if (branch_ctx != kInvalidToken) {
            std::fill(target.begin(), target.end(), 0u);
            if (branch_ctx != 0u) {
                std::vector<uint32_t> ancestors;
                int32_t node = static_cast<int32_t>(branch_ctx - 1u);
                while (node >= 0) {
                    ancestors.push_back(static_cast<uint32_t>(node));
                    node = tree.parent[static_cast<uint32_t>(node)];
                }
                std::reverse(ancestors.begin(), ancestors.end());
                uint32_t pctx = 0u;
                for (uint32_t node_id : ancestors) {
                    target[pctx] = tree.token[node_id];
                    pctx = node_id + 1u;
                }
            }
            target[branch_ctx] = branch_children.token[1];
            lb.reset(m);
            for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
            r = verify_greedy(tree, lb.root(), lb.nodes(m));
            e = reference_greedy(tree, target, kInvalidToken, kMaxEmit);
            check_outcome(r, e, tree, "greedy tree branch selection");
        }

        // EOS accepted on first draft node.
        std::fill(target.begin(), target.end(), 0u);
        target[0] = tree.token[path[0]];
        lb.reset(m);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
        const uint32_t eos_first = tree.token[path[0]];
        r = verify_greedy(tree, lb.root(), lb.nodes(m), eos_first);
        e = reference_greedy(tree, target, eos_first, kMaxEmit);
        check_outcome(r, e, tree, "greedy tree EOS accepted");

        // EOS draft rejected; non-EOS bonus emitted.
        target[0] = 77000u + static_cast<uint32_t>(ti);
        lb.reset(m);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
        r = verify_greedy(tree, lb.root(), lb.nodes(m), eos_first);
        e = reference_greedy(tree, target, eos_first, kMaxEmit);
        check_outcome(r, e, tree, "greedy tree EOS rejected");

        // max_tokens=1 truncates after first accepted draft.
        std::fill(target.begin(), target.end(), 0u);
        target[0] = tree.token[path[0]];
        for (uint32_t idx = 1u; idx < path.size(); ++idx) {
            target[path[idx - 1u] + 1u] = tree.token[path[idx]];
        }
        target[leaf_ctx] = leaf_bonus;
        lb.reset(m);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
        r = verify_greedy(tree, lb.root(), lb.nodes(m), kInvalidToken, 1u);
        e = reference_greedy(tree, target, kInvalidToken, 1u);
        check_outcome(r, e, tree, "greedy tree max_tokens truncation");

        // NaN / +Inf / -Inf logit rejection, with zero partial output.
        struct Inject { uint32_t ctx; uint32_t pos; float val; };
        for (const Inject& inj : {
                 Inject{0u, 5u, std::numeric_limits<float>::quiet_NaN()},
                 Inject{1u, V - 1u, std::numeric_limits<float>::infinity()},
                 Inject{m, 0u, -std::numeric_limits<float>::infinity()},
             }) {
            lb.reset(m);
            for (uint32_t ctx = 0u; ctx <= m; ++ctx) lb.row(ctx)[target[ctx]] = 1.0f;
            lb.buf[static_cast<size_t>(inj.ctx) * V + inj.pos] = inj.val;
            const VerifyResult bad = verify_greedy(tree, lb.root(), lb.nodes(m));
            check(failed_as(bad, Status::kNonFiniteLogit),
                  "greedy tree rejects non-finite logit");
            record_result(bad);
        }

        // Tie at root with lower non-child token 500.
        lb.reset(m);
        lb.row(0u)[tree.token[path[0]]] = 2.0f;
        lb.row(0u)[500u] = 2.0f;
        for (uint32_t ctx = 1u; ctx <= m; ++ctx) lb.row(ctx)[100u] = 1.0f;
        std::fill(target.begin(), target.end(), 0u);
        target[0] = 500u;
        r = verify_greedy(tree, lb.root(), lb.nodes(m));
        e = reference_greedy(tree, target, kInvalidToken, kMaxEmit);
        check_outcome(r, e, tree, "greedy tree tie non-child lowest");
    }

    // General tree API enforces depth <= 6; explicit chain API supports M <= 8.
    DraftTree chain7{};
    chain7.size = 7u;
    for (uint32_t i = 0u; i < 7u; ++i) {
        chain7.parent[i] = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
        chain7.token[i] = 31000u + i;
        chain7.draft_prob[i] = 0.1;
    }
    check(validate_tree(chain7) == Status::kInvalidTreeShape,
          "general tree rejects depth 7 chain");
    lb.reset(7u);
    for (uint32_t ctx = 0u; ctx <= 7u; ++ctx) lb.row(ctx)[31000u + std::min(ctx, 6u)] = 1.0f;
    const VerifyResult deep = verify_greedy(chain7, lb.root(), lb.nodes(7u));
    check(failed_as(deep, Status::kInvalidTreeShape),
          "verify_greedy rejects depth 7 chain");
    record_result(deep);
}

void test_tree_validation() {
    const TopoDef& topo = kTopos[3];  // star-4
    DraftTree base = make_topo_tree(topo);
    check(validate_tree(base) == Status::kOk, "base validation ok");

    auto expect_invalid = [&](const DraftTree& tree, Status expected, const char* what) {
        const Status st = validate_tree(tree);
        check(st == expected, what);
        // Sampled entry point must fail closed too.
        std::vector<double> probs;
        SampledUniforms u{};
        const VerifyResult sr = verify_sampled(tree, probs, u);
        check(sr.status != Status::kOk && sr.rollback.commit_count == 0u &&
                  sr.emitted_count == 0u,
              "sampled fails closed on invalid tree");
        record_result(sr);
    };

    DraftTree t = base;
    t.size = 0u;
    expect_invalid(t, Status::kInvalidTreeShape, "zero size rejected");
    t = base;
    t.size = kMaxTreeNodes + 1u;
    expect_invalid(t, Status::kInvalidTreeShape, "oversize tree rejected");
    t = base;
    t.parent[1] = 1;
    expect_invalid(t, Status::kInvalidTreeShape, "self parent rejected");
    t = base;
    t.parent[1] = 2;
    expect_invalid(t, Status::kInvalidTreeShape, "forward parent rejected");
    t = base;
    t.parent[1] = -2;
    expect_invalid(t, Status::kInvalidTreeShape, "bad negative parent rejected");
    t = base;
    t.token[0] = V;
    expect_invalid(t, Status::kInvalidTokenId, "token id >= vocab rejected");
    t = base;
    t.draft_prob[0] = -0.1;
    expect_invalid(t, Status::kInvalidDraftProb, "negative draft prob rejected");
    t = base;
    t.draft_prob[0] = 1.1;
    expect_invalid(t, Status::kInvalidDraftProb, "draft prob > 1 rejected");
    t = base;
    t.draft_prob[0] = std::numeric_limits<double>::quiet_NaN();
    expect_invalid(t, Status::kInvalidDraftProb, "NaN draft prob rejected");
    t = base;
    for (uint32_t i = 0u; i < 4u; ++i) t.draft_prob[i] = 0.3;
    expect_invalid(t, Status::kDraftProbSumExceedsOne, "sibling sum > 1 rejected");
    t = base;
    t.token[1] = t.token[0];
    expect_invalid(t, Status::kDuplicateSiblingToken, "duplicate sibling rejected");

    check(validate_tree(base, 0u) == Status::kInvalidVocabSize,
          "vocab size zero rejected");
    check(validate_tree(base, kFlashVocab + 1u) == Status::kInvalidVocabSize,
          "vocab size over Flash cap rejected");
}

// ---------------------------------------------------------------------------
// Sampled distribution helpers and exact analytical proof
// ---------------------------------------------------------------------------

using Terms = std::vector<std::pair<uint32_t, double>>;

void fill_terms(std::vector<double>& probs, uint32_t ctx, const Terms& terms) {
    double* row = probs.data() + static_cast<size_t>(ctx) * V;
    for (const auto& [token, weight] : terms) row[token] += weight;
}

Terms make_skewed_terms(const DraftTree& tree, uint32_t ctx) {
    constexpr std::array<double, 10> weights = {
        307.0 / 1024.0, 225.0 / 1024.0, 154.0 / 1024.0, 102.0 / 1024.0,
        82.0 / 1024.0,  61.0 / 1024.0,  41.0 / 1024.0,  31.0 / 1024.0,
        15.0 / 1024.0,  6.0 / 1024.0,
    };
    const int32_t parent = (ctx == 0u) ? -1 : static_cast<int32_t>(ctx - 1u);
    const Children children = children_of(tree, parent);
    std::array<uint32_t, 10> tokens{};
    uint32_t count = 0u;
    for (uint32_t j = 0u; j < children.count; ++j) tokens[count++] = children.token[j];
    for (uint32_t k = 0u; k < kPool.size() && count < tokens.size(); ++k) {
        const uint32_t tok = kPool[(k + 3u * ctx) % kPool.size()];
        bool dup = false;
        for (uint32_t j = 0u; j < count; ++j) dup |= (tokens[j] == tok);
        if (!dup) tokens[count++] = tok;
    }
    Terms terms;
    terms.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        terms.emplace_back(tokens[i], weights[(i + ctx) % weights.size()]);
    }
    return terms;
}

Terms make_flat_support_terms(const DraftTree& tree, uint32_t ctx) {
    const int32_t parent = (ctx == 0u) ? -1 : static_cast<int32_t>(ctx - 1u);
    const Children children = children_of(tree, parent);
    constexpr std::array<uint32_t, 16> extras = {
        150000u, 150001u, 150002u, 222222u, 222223u, 222224u,
        43u,      44u,      45u,      46u,      47u,      48u,
        49u,      50u,      51u,      52u,
    };
    std::array<uint32_t, 16> tokens{};
    uint32_t count = 0u;
    for (uint32_t j = 0u; j < children.count; ++j) tokens[count++] = children.token[j];
    for (uint32_t tok : kPool) {
        if (count >= tokens.size()) break;
        bool dup = false;
        for (uint32_t j = 0u; j < count; ++j) dup |= (tokens[j] == tok);
        if (!dup) tokens[count++] = tok;
    }
    for (uint32_t tok : extras) {
        if (count >= tokens.size()) break;
        bool dup = false;
        for (uint32_t j = 0u; j < count; ++j) dup |= (tokens[j] == tok);
        if (!dup) tokens[count++] = tok;
    }
    check(count == tokens.size(), "flat support builds 16 unique tokens");
    Terms terms;
    terms.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) terms.emplace_back(tokens[i], 1.0 / 16.0);
    return terms;
}

Terms make_disjoint_terms() {
    return {
        {0u, 0.5},
        {123456u, 0.25},
        {200000u, 0.125},
        {262143u, 0.125},
    };
}

DraftTree make_identical_siblings_tree() {
    DraftTree tree{};
    tree.size = 6u;
    const std::array<int32_t, 6> parents = {-1, -1, 0, 1, 2, 3};
    const std::array<uint32_t, 6> tokens = {
        30001u, 30002u, 30003u, 30004u, 30005u, 30006u,
    };
    for (uint32_t i = 0u; i < 6u; ++i) {
        tree.parent[i] = parents[i];
        tree.token[i] = tokens[i];
        tree.draft_prob[i] = 0.25;
    }
    return tree;
}

void fill_identical_siblings_rows(const DraftTree& tree, std::vector<double>& probs) {
    (void)tree;
    fill_terms(probs, 0u,
               {{30001u, 160.0 / 1024.0},
                {30002u, 160.0 / 1024.0},
                {0u, 176.0 / 1024.0},
                {42u, 176.0 / 1024.0},
                {123456u, 176.0 / 1024.0},
                {262143u, 176.0 / 1024.0}});
    const Terms mid{{30003u, 128.0 / 1024.0},
                    {30004u, 128.0 / 1024.0},
                    {0u, 192.0 / 1024.0},
                    {42u, 192.0 / 1024.0},
                    {123456u, 192.0 / 1024.0},
                    {262143u, 192.0 / 1024.0}};
    fill_terms(probs, 1u, mid);
    fill_terms(probs, 2u, mid);
    const Terms deep{{30005u, 256.0 / 1024.0},
                     {30006u, 256.0 / 1024.0},
                     {0u, 128.0 / 1024.0},
                     {42u, 128.0 / 1024.0},
                     {123456u, 128.0 / 1024.0},
                     {262143u, 128.0 / 1024.0}};
    fill_terms(probs, 3u, deep);
    fill_terms(probs, 4u, deep);
    const Terms leaf{{0u, 400.0 / 1024.0},
                     {42u, 300.0 / 1024.0},
                     {123456u, 200.0 / 1024.0},
                     {262143u, 124.0 / 1024.0}};
    fill_terms(probs, 5u, leaf);
    fill_terms(probs, 6u, leaf);
}

enum class ResidualPolicy {
    kCorrect,
    kNoSiblingSubtraction,
};

struct AnalyticStats {
    double max_next_err = 0.0;
    double max_continue_err = 0.0;
    double max_balance_err = 0.0;
    double max_seq_err = 0.0;
    double max_mass_err = 0.0;
    double max_path_err = 0.0;
    double total_terminal_mass = 0.0;
    bool ok() const {
        return max_next_err < 1e-6 && max_continue_err < 1e-6 &&
               max_balance_err < 1e-6 && max_seq_err < 1e-6 &&
               max_mass_err < 1e-6 && max_path_err < 1e-6;
    }
};

struct AnalyticContext {
    Children children{};
    std::array<double, kMaxTreeNodes> accept_mass{};
    std::array<double, kMaxTreeNodes> residual_at_child{};
};

double residual_weight_at(
    const double* p,
    const Children& children,
    uint32_t token,
    ResidualPolicy policy) {
    double draft_mass = 0.0;
    if (policy == ResidualPolicy::kCorrect) {
        for (uint32_t j = 0u; j < children.count; ++j) {
            if (children.token[j] == token) draft_mass += children.prob[j];
        }
    } else {
        // Bug: only the first sibling is subtracted; other siblings leak full p.
        if (children.count > 0u && children.token[0] == token)
            draft_mass = children.prob[0];
    }
    const double diff = p[token] - draft_mass;
    return (diff > 0.0) ? diff : 0.0;
}

AnalyticStats analytic_distribution(
    const DraftTree& tree,
    const std::vector<double>& probs,
    ResidualPolicy policy) {
    AnalyticStats stats{};
    const uint32_t m = tree.size;
    std::array<AnalyticContext, kMaxTreeNodes + 1u> ctx_data{};
    std::array<double, kMaxTreeNodes + 1u> reach{};
    std::array<double, kMaxTreeNodes + 1u> target_reach{};
    reach[0] = 1.0;
    target_reach[0] = 1.0;

    // First pass: exact interval acceptance masses, residual at child tokens,
    // and exact path reach probabilities (interval product vs target product).
    for (uint32_t ctx = 0u; ctx <= m; ++ctx) {
        const int32_t parent = (ctx == 0u) ? -1 : static_cast<int32_t>(ctx - 1u);
        AnalyticContext& cd = ctx_data[ctx];
        cd.children = children_of(tree, parent);
        const double* p = probs.data() + static_cast<size_t>(ctx) * V;
        double sum_q = 0.0;
        for (uint32_t j = 0u; j < cd.children.count; ++j) {
            const double q = cd.children.prob[j];
            const double target = p[cd.children.token[j]];
            sum_q += q;
            const double alpha =
                (q > 0.0) ? ((target >= q) ? 1.0 : (target / q)) : 0.0;
            cd.accept_mass[j] = q * alpha;
            cd.residual_at_child[j] =
                residual_weight_at(p, cd.children, cd.children.token[j], policy);
            const double cont_mass = cd.accept_mass[j] + cd.residual_at_child[j];
            stats.max_continue_err =
                std::max(stats.max_continue_err, std::fabs(cont_mass - target));
        }
        (void)sum_q;
        if (ctx > 0u) {
            const uint32_t node = ctx - 1u;
            const int32_t node_parent = tree.parent[node];
            const uint32_t parent_ctx =
                (node_parent < 0) ? 0u : static_cast<uint32_t>(node_parent) + 1u;
            const AnalyticContext& pcd = ctx_data[parent_ctx];
            uint32_t child_idx = 0u;
            bool found = false;
            for (uint32_t j = 0u; j < pcd.children.count; ++j) {
                if (pcd.children.node[j] == node) {
                    child_idx = j;
                    found = true;
                    break;
                }
            }
            if (!found) continue;
            const double cont_mass =
                pcd.accept_mass[child_idx] + pcd.residual_at_child[child_idx];
            const double* pp = probs.data() + static_cast<size_t>(parent_ctx) * V;
            const double target_cont = pp[tree.token[node]];
            reach[ctx] = reach[parent_ctx] * cont_mass;
            target_reach[ctx] = target_reach[parent_ctx] * target_cont;
            stats.max_path_err =
                std::max(stats.max_path_err, std::fabs(reach[ctx] - target_reach[ctx]));
        }
    }

    // Second pass: full-vocab next-token marginal, residual balance, and exact
    // terminal sequence probabilities summed over all multi-branch paths.
    double total_terminal = 0.0;
    for (uint32_t ctx = 0u; ctx <= m; ++ctx) {
        const AnalyticContext& cd = ctx_data[ctx];
        const double* p = probs.data() + static_cast<size_t>(ctx) * V;
        struct ChildInfo {
            uint32_t token;
            double prob;
            double accept_mass;
        };
        std::array<ChildInfo, kMaxTreeNodes> sorted{};
        for (uint32_t j = 0u; j < cd.children.count; ++j) {
            sorted[j] = {cd.children.token[j], cd.children.prob[j], cd.accept_mass[j]};
        }
        for (uint32_t i = 1u; i < cd.children.count; ++i) {
            const ChildInfo key = sorted[i];
            uint32_t j = i;
            while (j > 0u && sorted[j - 1u].token > key.token) {
                sorted[j] = sorted[j - 1u];
                --j;
            }
            sorted[j] = key;
        }

        double sum_q = 0.0;
        double sum_accept = 0.0;
        for (uint32_t j = 0u; j < cd.children.count; ++j) {
            sum_q += cd.children.prob[j];
            sum_accept += cd.accept_mass[j];
        }
        const double reject_mass = (1.0 - sum_q) + (sum_q - sum_accept);

        double residual_total = 0.0;
        uint32_t sorted_idx = 0u;
        for (uint32_t y = 0u; y < V; ++y) {
            const bool is_sorted_child =
                (sorted_idx < cd.children.count && sorted[sorted_idx].token == y);
            const ChildInfo* child =
                is_sorted_child ? &sorted[sorted_idx] : nullptr;
            if (child) ++sorted_idx;

            double draft_mass = 0.0;
            if (policy == ResidualPolicy::kCorrect) {
                draft_mass = child ? child->prob : 0.0;
            } else {
                if (cd.children.count > 0u && cd.children.token[0] == y)
                    draft_mass = cd.children.prob[0];
            }
            const double diff = p[y] - draft_mass;
            const double weight = (diff > 0.0) ? diff : 0.0;
            residual_total += weight;

            const double next_mass = weight + (child ? child->accept_mass : 0.0);
            stats.max_next_err =
                std::max(stats.max_next_err, std::fabs(next_mass - p[y]));

            if (child) {
                const double cont = child->accept_mass + weight;
                stats.max_continue_err =
                    std::max(stats.max_continue_err, std::fabs(cont - p[y]));
            } else {
                const double seq_prob = reach[ctx] * weight;
                const double target_prob = target_reach[ctx] * p[y];
                stats.max_seq_err =
                    std::max(stats.max_seq_err, std::fabs(seq_prob - target_prob));
                total_terminal += seq_prob;
            }
        }
        stats.max_balance_err =
            std::max(stats.max_balance_err, std::fabs(residual_total - reject_mass));
    }
    stats.total_terminal_mass = total_terminal;
    stats.max_mass_err = std::fabs(total_terminal - 1.0);
    return stats;
}

void force_accept_child(
    const DraftTree& tree,
    const std::vector<double>& probs,
    SampledUniforms& u,
    uint32_t parent_ctx,
    uint32_t child_node) {
    const int32_t parent_id =
        (parent_ctx == 0u) ? -1 : static_cast<int32_t>(parent_ctx - 1u);
    const Children children = children_of(tree, parent_id);
    const double* p = probs.data() + static_cast<size_t>(parent_ctx) * V;
    double cum = 0.0;
    for (uint32_t j = 0u; j < children.count; ++j) {
        const uint32_t node = children.node[j];
        const double q = children.prob[j];
        if (node == child_node) {
            const double target = p[children.token[j]];
            const double alpha =
                (q > 0.0) ? ((target >= q) ? 1.0 : (target / q)) : 0.0;
            check(q > 0.0 && alpha > 0.0, "force accept child has positive proposal");
            u.proposal[parent_ctx] = cum + 0.5 * q;
            u.accept[parent_ctx] = 0.5 * alpha;
            u.residual[parent_ctx] = 0.5;
            return;
        }
        cum += q;
    }
    check(false, "force accept child found");
}

bool force_residual_token(
    const DraftTree& tree,
    const std::vector<double>& probs,
    SampledUniforms& u,
    uint32_t ctx,
    uint32_t target_token,
    bool& target_is_child) {
    const int32_t parent_id = (ctx == 0u) ? -1 : static_cast<int32_t>(ctx - 1u);
    const Children children = children_of(tree, parent_id);
    const double* p = probs.data() + static_cast<size_t>(ctx) * V;

    double total_q = 0.0;
    double target_draft_mass = 0.0;
    bool is_child = false;
    for (uint32_t j = 0u; j < children.count; ++j) {
        total_q += children.prob[j];
        if (children.token[j] == target_token) {
            target_draft_mass += children.prob[j];
            is_child = true;
        }
    }
    const double target_residual = p[target_token] - target_draft_mass;
    if (!(target_residual > 0.0)) return false;

    double cum_before = 0.0;
    double residual_total = 0.0;
    for (uint32_t y = 0u; y < V; ++y) {
        double draft_mass = 0.0;
        for (uint32_t j = 0u; j < children.count; ++j) {
            if (children.token[j] == y) {
                draft_mass += children.prob[j];
                break;
            }
        }
        const double diff = p[y] - draft_mass;
        const double w = (diff > 0.0) ? diff : 0.0;
        if (y < target_token) cum_before += w;
        residual_total += w;
    }
    if (!(residual_total > 0.0)) return false;

    if (total_q < 1.0 - 1e-12) {
        u.proposal[ctx] = total_q + 0.5 * (1.0 - total_q);
        u.accept[ctx] = 0.5;
    } else {
        double cum = 0.0;
        bool forced = false;
        for (uint32_t j = 0u; j < children.count; ++j) {
            const double q = children.prob[j];
            if (q <= 0.0) continue;
            const double target = p[children.token[j]];
            const double alpha = (target >= q) ? 1.0 : (target / q);
            if (alpha < 1.0) {
                u.proposal[ctx] = cum + 0.5 * q;
                u.accept[ctx] = 0.5 * (alpha + 1.0);
                forced = true;
                break;
            }
            cum += q;
        }
        if (!forced) return false;
    }
    u.residual[ctx] = (cum_before + 0.5 * target_residual) / residual_total;
    target_is_child = is_child;
    return true;
}

bool make_midpoint_uniforms(
    const DraftTree& tree,
    const std::vector<double>& probs,
    const std::vector<uint32_t>& accepted_nodes,
    uint32_t bonus_token,
    SampledUniforms& u) {
    for (uint32_t node : accepted_nodes) {
        const uint32_t parent_ctx =
            (tree.parent[node] < 0) ? 0u
                                    : static_cast<uint32_t>(tree.parent[node]) + 1u;
        force_accept_child(tree, probs, u, parent_ctx, node);
    }
    const uint32_t final_ctx =
        accepted_nodes.empty() ? 0u : accepted_nodes.back() + 1u;
    bool bonus_is_child = true;
    const bool forced =
        force_residual_token(tree, probs, u, final_ctx, bonus_token, bonus_is_child);
    check(forced && !bonus_is_child, "force residual bonus token");
    return forced && !bonus_is_child;
}

void check_midpoint_path(
    const DraftTree& tree,
    const std::vector<double>& probs,
    const std::vector<uint32_t>& accepted_nodes,
    uint32_t bonus_token,
    const char* what,
    std::span<const uint32_t> chain_tokens = {},
    std::span<const double> chain_qs = {}) {
    SampledUniforms u{};
    if (!make_midpoint_uniforms(tree, probs, accepted_nodes, bonus_token, u))
        return;

    const VerifyResult r =
        chain_tokens.empty()
            ? verify_sampled(tree, probs, u, kInvalidToken, kMaxEmit + 1u)
            : verify_sampled_chain(chain_tokens, chain_qs, probs, u,
                                   kInvalidToken, kMaxEmit + 1u);
    ExpectedOutcome e{};
    e.reason = children_of(tree, accepted_nodes.empty()
                                     ? -1
                                     : static_cast<int32_t>(accepted_nodes.back()))
                       .count == 0u
                   ? StopReason::kLeaf
                   : StopReason::kMismatch;
    e.accepted_len = static_cast<uint32_t>(accepted_nodes.size());
    for (uint32_t i = 0u; i < e.accepted_len; ++i) {
        e.path[i] = static_cast<uint16_t>(accepted_nodes[i]);
        e.emitted[i] = tree.token[accepted_nodes[i]];
    }
    e.bonus = bonus_token;
    e.emitted[e.accepted_len] = bonus_token;
    e.emitted_count = e.accepted_len + 1u;
    e.commit_count = e.emitted_count;
    check_outcome(r, e, tree, what);
}

void run_analytic_config(
    const DraftTree& tree,
    const std::vector<double>& probs,
    ResidualPolicy policy,
    bool expect_ok,
    const char* what,
    uint32_t max_depth = kMaxTreeDepth) {
    check(validate_tree(tree, V, max_depth) == Status::kOk, "analytic tree valid");
    check(validate_target_probs(probs, V, tree.size + 1u) == Status::kOk,
          "analytic target probs valid");
    const AnalyticStats stats = analytic_distribution(tree, probs, policy);
    const bool ok = stats.ok();
    check(ok == expect_ok, what);
    mix_val(ok ? 1u : 0u);
    mix_val(static_cast<uint32_t>(stats.max_next_err > 1e-6));
    mix_val(static_cast<uint32_t>(stats.max_continue_err > 1e-6));
    mix_val(static_cast<uint32_t>(stats.max_balance_err > 1e-6));
    mix_val(static_cast<uint32_t>(stats.max_seq_err > 1e-6));
    mix_val(static_cast<uint32_t>(stats.max_mass_err > 1e-6));
}

void test_sampled_linear_chains_and_rejection() {
    // Explicit M=1 rejection sampling formula check with dyadic probabilities.
    DraftTree one{};
    one.size = 1u;
    one.parent[0] = -1;
    one.token[0] = 0u;
    one.draft_prob[0] = 0.5;
    std::vector<double> probs(2u * V, 0.0);
    // root p = (3/16, 5/16, 8/16) on tokens 0,1,2; leaf p = token1.
    probs[0u] = 3.0 / 16.0;
    probs[1u] = 5.0 / 16.0;
    probs[2u] = 8.0 / 16.0;
    probs[V + 1u] = 1.0;

    SampledUniforms u{};
    u.proposal[0u] = 0.1;
    u.accept[0u] = 3.0 / 8.0 - 0.001;  // alpha = p/q = (3/16)/(1/2) = 3/8
    u.residual[0u] = 0.5;
    u.proposal[1u] = 0.0;
    u.accept[1u] = 0.0;
    u.residual[1u] = 0.5;
    VerifyResult r = verify_sampled(one, probs, u);
    ExpectedOutcome e{};
    e.accepted_len = 1u;
    e.path[0] = 0u;
    e.emitted[0] = 0u;
    e.bonus = 1u;
    e.emitted[1] = 1u;
    e.emitted_count = 2u;
    e.commit_count = 2u;
    e.reason = StopReason::kLeaf;
    check_outcome(r, e, one, "sampled M=1 accept path and leaf bonus");

    // Reject exactly at u_acc == alpha: residual must equal norm(max(0, p - q)).
    u.accept[0u] = 3.0 / 8.0;
    const double r1 = 5.0 / 16.0;
    const double r_total = 13.0 / 16.0;
    u.residual[0u] = 0.5 * (r1 / r_total);
    r = verify_sampled(one, probs, u);
    ExpectedOutcome rej{};
    rej.accepted_len = 0u;
    rej.bonus = 1u;
    rej.emitted[0] = 1u;
    rej.emitted_count = 1u;
    rej.commit_count = 1u;
    rej.reason = StopReason::kMismatch;
    check_outcome(r, rej, one, "sampled M=1 rejection residual token");

    // Residual selecting a child token continues into that child (chain M=2).
    DraftTree two{};
    two.size = 2u;
    two.parent[0] = -1;
    two.parent[1] = 0;
    two.token[0] = 10u;
    two.token[1] = 11u;
    two.draft_prob[0] = 0.25;
    two.draft_prob[1] = 0.25;
    std::vector<double> probs2(3u * V, 0.0);
    probs2[10u] = 0.5;
    probs2[20u] = 0.5;
    probs2[V + 11u] = 0.5;
    probs2[V + 21u] = 0.5;
    probs2[2u * V + 21u] = 0.5;
    probs2[2u * V + 22u] = 0.5;
    SampledUniforms u2{};
    // Root: force no-proposal (total q = 0.25), residual selects token 10.
    u2.proposal[0u] = 0.625;
    u2.accept[0u] = 0.5;
    // R = 1 - min(0.5, 0.25) = 0.75; r(10) = 0.25, r(20) = 0.5; first interval.
    u2.residual[0u] = 0.5 * (0.25 / 0.75);
    // Node 0 context: force accept child node 1 token 11 (q=0.25, p=0.5 -> alpha=1).
    u2.proposal[1u] = 0.125;
    u2.accept[1u] = 0.5;
    u2.residual[1u] = 0.5;
    // Leaf context 2: residual selects token 21 (p=0.5, first secondary token is 21 after 21 itself).
    u2.proposal[2u] = 0.5;
    u2.accept[2u] = 0.5;
    // Residual at leaf = p: token 21 weight 0.5, token 22 weight 0.5.
    u2.residual[2u] = 0.25;
    r = verify_sampled(two, probs2, u2);
    ExpectedOutcome cont{};
    cont.accepted_len = 2u;
    cont.path[0] = 0u;
    cont.path[1] = 1u;
    cont.emitted[0] = 10u;
    cont.emitted[1] = 11u;
    cont.bonus = 21u;
    cont.emitted[2] = 21u;
    cont.emitted_count = 3u;
    cont.commit_count = 3u;
    cont.reason = StopReason::kLeaf;
    check_outcome(r, cont, two, "sampled residual child token continues");

    // Residual near 1 selects the only positive token at max vocab boundary.
    DraftTree last{};
    last.size = 1u;
    last.parent[0] = -1;
    last.token[0] = 0u;
    last.draft_prob[0] = 0.0;
    std::vector<double> probs3(2u * V, 0.0);
    probs3[V + 100u] = 1.0;
    SampledUniforms u3{};
    u3.proposal[0u] = 0.5;
    u3.accept[0u] = 0.5;
    u3.residual[0u] = std::nextafter(1.0, 0.0);
    u3.proposal[1u] = 0.5;
    u3.accept[1u] = 0.5;
    u3.residual[1u] = 0.5;
    r = verify_sampled(last, probs3, u3);
    ExpectedOutcome last_exp{};
    last_exp.accepted_len = 0u;
    last_exp.bonus = V - 2u;
    last_exp.emitted[0] = V - 2u;
    last_exp.emitted_count = 1u;
    last_exp.commit_count = 1u;
    last_exp.reason = StopReason::kMismatch;
    // Only token V-2 is positive, so u_res = 1 - eps selects it without
    // falling off the end of the 262,144-token residual scan.
    std::fill(probs3.begin(), probs3.end(), 0.0);
    probs3[V - 2u] = 1.0;
    probs3[V + 100u] = 1.0;
    r = verify_sampled(last, probs3, u3);
    check_outcome(r, last_exp, last, "sampled last positive token at 262142");

    // Exhaustive analytical proof for linear chains M=1..8.
    for (uint32_t m = 1u; m <= kMaxTreeNodes; ++m) {
        std::vector<uint32_t> tokens(m);
        std::vector<double> qs(m);
        for (uint32_t i = 0u; i < m; ++i) {
            tokens[i] = 40000u + 7u * i;
            qs[i] = 0.4;
        }
        DraftTree chain{};
        check(make_chain_tree(
                  std::span<const uint32_t>(tokens.data(), m),
                  std::span<const double>(qs.data(), m),
                  chain) == Status::kOk,
              "sampled chain make ok");
        std::vector<double> chain_probs(static_cast<size_t>(m + 1u) * V, 0.0);
        for (uint32_t ctx = 0u; ctx <= m; ++ctx) {
            fill_terms(chain_probs, ctx, make_skewed_terms(chain, ctx));
        }
        run_analytic_config(chain, chain_probs, ResidualPolicy::kCorrect, true,
                            "sampled chain analytical exactness", kMaxTreeNodes);
        // Accept all chain nodes then leaf bonus token 0.
        std::vector<uint32_t> path(m);
        for (uint32_t i = 0u; i < m; ++i) path[i] = i;
        const std::span<const uint32_t> tok_span(tokens.data(), m);
        const std::span<const double> q_span(qs.data(), m);
        check_midpoint_path(chain, chain_probs, path, 0u,
                            "sampled chain midpoint full path", tok_span, q_span);
        check_midpoint_path(chain, chain_probs, {}, 0u,
                            "sampled chain midpoint root bonus", tok_span, q_span);
    }
}

std::vector<double> build_family_probs(const DraftTree& tree, uint32_t family_index) {
    const uint32_t m = tree.size;
    std::vector<double> probs(static_cast<size_t>(m + 1u) * V, 0.0);
    switch (family_index) {
        case 0u:  // skewed
            for (uint32_t ctx = 0u; ctx <= m; ++ctx)
                fill_terms(probs, ctx, make_skewed_terms(tree, ctx));
            break;
        case 1u:  // flat support (16 tokens, exact 1/16)
            for (uint32_t ctx = 0u; ctx <= m; ++ctx)
                fill_terms(probs, ctx, make_flat_support_terms(tree, ctx));
            break;
        case 2u:  // disjoint support
            for (uint32_t ctx = 0u; ctx <= m; ++ctx)
                fill_terms(probs, ctx, make_disjoint_terms());
            break;
        case 3u:  // flat full vocab, exact 1/V
            std::fill(probs.begin(), probs.end(), 1.0 / static_cast<double>(V));
            break;
        default:
            break;
    }
    return probs;
}

void test_sampled_tree_analytical_proof() {
    struct Config {
        size_t topo_index;
        uint32_t family;
        const char* name;
    };
    const std::array<Config, 14> configs = {{
        {3u, 0u, "skewed star-4"},
        {2u, 0u, "skewed binary-tree-5"},
        {5u, 0u, "skewed front-heavy-6"},
        {7u, 0u, "skewed two-chain-6"},
        {9u, 0u, "skewed full-ish-8"},
        {3u, 1u, "flat-support star-4"},
        {2u, 1u, "flat-support binary-tree-5"},
        {9u, 1u, "flat-support full-ish-8"},
        {3u, 2u, "disjoint-support star-4"},
        {5u, 2u, "disjoint-support front-heavy-6"},
        {9u, 2u, "disjoint-support full-ish-8"},
        {3u, 3u, "flat-full-vocab star-4"},
        {2u, 3u, "flat-full-vocab binary-tree-5"},
        {9u, 3u, "flat-full-vocab full-ish-8"},
    }};

    for (const Config& cfg : configs) {
        const TopoDef& topo = kTopos[cfg.topo_index];
        DraftTree tree = make_topo_tree(topo);
        assign_draft_probs(tree, cfg.family == 3u);
        const std::vector<double> probs = build_family_probs(tree, cfg.family);
        run_analytic_config(tree, probs, ResidualPolicy::kCorrect, true, cfg.name);

        // Deterministic midpoint checks tie the actual verifier code to the
        // exact interval formulas: one root residual bonus and one deepest path.
        const std::vector<uint32_t> path = first_leaf_path(tree);
        if (cfg.family != 2u) {
            check_midpoint_path(tree, probs, path, 0u,
                                "midpoint leaf path and bonus");
        }
        check_midpoint_path(tree, probs, {}, 0u, "midpoint root residual bonus");
    }

    // Identical-sibling family on a symmetric two-chain tree.
    DraftTree sym = make_identical_siblings_tree();
    std::vector<double> sym_probs(7u * V, 0.0);
    fill_identical_siblings_rows(sym, sym_probs);
    run_analytic_config(sym, sym_probs, ResidualPolicy::kCorrect, true,
                        "identical-sibling analytical exactness");
    check_midpoint_path(sym, sym_probs, {0u, 2u, 4u}, 0u,
                        "identical-sibling midpoint left chain");
    check_midpoint_path(sym, sym_probs, {1u, 3u, 5u}, 0u,
                        "identical-sibling midpoint right chain");
    check_midpoint_path(sym, sym_probs, {}, 0u,
                        "identical-sibling midpoint root bonus");

    // Negative control 1: omitting sibling residual subtraction must fail
    // the exact analytical distribution check.
    DraftTree nc_tree = make_topo_tree(kTopos[3]);  // star-4, four siblings
    assign_draft_probs(nc_tree);
    const std::vector<double> nc_probs = build_family_probs(nc_tree, 0u);
    const AnalyticStats clean = analytic_distribution(nc_tree, nc_probs, ResidualPolicy::kCorrect);
    const AnalyticStats mutant =
        analytic_distribution(nc_tree, nc_probs, ResidualPolicy::kNoSiblingSubtraction);
    check(clean.ok(), "negative control baseline exact");
    check(!mutant.ok(), "negative control no sibling residual subtraction caught");
    mix_val(clean.ok() ? 1u : 0u);
    mix_val(mutant.ok() ? 1u : 0u);
}

void test_verifier_exact_interval_marginal() {
    // Small-support multi-branch binary-tree-5. Every terminal sequence is
    // driven through the actual verifier at exact uniform-interval midpoints
    // and weighted by its analytical interval volume (no Monte Carlo).
    DraftTree tree{};
    tree.size = 5u;
    const std::array<int32_t, 5> parents = {-1, 0, 0, 1, 1};
    for (uint32_t i = 0u; i < 5u; ++i) {
        tree.parent[i] = parents[i];
        tree.token[i] = 30000u + 31u * i;
        tree.draft_prob[i] = (i == 0u) ? 0.5 : 0.25;
    }
    std::vector<double> probs(6u * V, 0.0);
    const double w = 1.0 / 32.0;
    fill_terms(probs, 0u, {{tree.token[0], 12.0 * w}, {0u, 12.0 * w}, {1u, 8.0 * w}});
    fill_terms(probs, 1u,
               {{tree.token[1], 9.0 * w},
                {tree.token[2], 5.0 * w},
                {0u, 8.0 * w},
                {1u, 10.0 * w}});
    fill_terms(probs, 2u,
               {{tree.token[3], 8.0 * w},
                {tree.token[4], 8.0 * w},
                {0u, 8.0 * w},
                {1u, 8.0 * w}});
    for (uint32_t ctx = 3u; ctx <= 5u; ++ctx) {
        fill_terms(probs, ctx, {{0u, 12.0 * w}, {1u, 8.0 * w}, {2u, 12.0 * w}});
    }
    check(validate_tree(tree) == Status::kOk, "verifier interval marginal tree valid");
    check(validate_target_probs(probs, V, 6u) == Status::kOk,
          "verifier interval marginal probs valid");

    const std::array<std::vector<uint32_t>, 6> support = {{
        {0u, 1u, tree.token[0]},
        {0u, 1u, tree.token[1], tree.token[2]},
        {0u, 1u, tree.token[3], tree.token[4]},
        {0u, 1u, 2u},
        {0u, 1u, 2u},
        {0u, 1u, 2u},
    }};
    auto first_index = [&](uint32_t tok) -> int {
        if (tok == 0u) return 0;
        if (tok == 1u) return 1;
        if (tok == tree.token[0]) return 2;
        return -1;
    };
    std::array<double, 3> first_mass{};
    std::map<std::vector<uint32_t>, double> observed_seq;
    std::map<std::vector<uint32_t>, double> target_seq;
    uint32_t leaf_calls = 0u;

    auto dfs = [&](auto&& self,
                   std::vector<uint32_t> path,
                   SampledUniforms uniforms,
                   double mass,
                   double target_prefix_prob,
                   int first_slot) -> void {
        const uint32_t ctx = path.empty() ? 0u : path.back() + 1u;
        const int32_t parent_id = (ctx == 0u) ? -1 : static_cast<int32_t>(ctx - 1u);
        const Children children = children_of(tree, parent_id);
        const double* p = probs.data() + static_cast<size_t>(ctx) * V;

        for (uint32_t j = 0u; j < children.count; ++j) {
            const uint32_t node = children.node[j];
            const uint32_t tok = children.token[j];
            const double q = children.prob[j];
            const double p_x = p[tok];
            const int slot = (first_slot >= 0) ? first_slot : first_index(tok);
            const double accept_mass = std::min(p_x, q);
            if (accept_mass > 0.0) {
                SampledUniforms next_u = uniforms;
                force_accept_child(tree, probs, next_u, ctx, node);
                std::vector<uint32_t> next_path = path;
                next_path.push_back(node);
                self(self, std::move(next_path), next_u, mass * accept_mass,
                     target_prefix_prob * p_x, slot);
            }
            const double residual_child_mass = std::max(0.0, p_x - q);
            if (residual_child_mass > 0.0) {
                SampledUniforms next_u = uniforms;
                bool is_child = false;
                check(force_residual_token(tree, probs, next_u, ctx, tok, is_child) &&
                          is_child,
                      "interval marginal residual child uniform");
                std::vector<uint32_t> next_path = path;
                next_path.push_back(node);
                self(self, std::move(next_path), next_u,
                     mass * residual_child_mass, target_prefix_prob * p_x, slot);
            }
        }

        for (uint32_t tok : support[ctx]) {
            bool is_child = false;
            for (uint32_t j = 0u; j < children.count; ++j)
                is_child |= (children.token[j] == tok);
            if (is_child) continue;
            const double p_y = p[tok];
            if (!(p_y > 0.0)) continue;
            SampledUniforms next_u = uniforms;
            bool forced_child = true;
            check(force_residual_token(tree, probs, next_u, ctx, tok, forced_child) &&
                      !forced_child,
                  "interval marginal residual bonus uniform");
            if (forced_child) continue;
            const VerifyResult r =
                verify_sampled(tree, probs, next_u, kInvalidToken, 10u);
            ExpectedOutcome e{};
            e.accepted_len = static_cast<uint32_t>(path.size());
            for (uint32_t i = 0u; i < path.size(); ++i) {
                e.path[i] = static_cast<uint16_t>(path[i]);
                e.emitted[i] = tree.token[path[i]];
            }
            e.bonus = tok;
            e.emitted[path.size()] = tok;
            e.emitted_count = static_cast<uint32_t>(path.size() + 1u);
            e.commit_count = e.emitted_count;
            e.reason = (children.count == 0u) ? StopReason::kLeaf : StopReason::kMismatch;
            check(outcome_matches(r, e, tree, V), "interval marginal verifier path");
            record_result(r);
            ++leaf_calls;

            const double seq_mass = mass * p_y;
            std::vector<uint32_t> seq_key;
            seq_key.reserve(path.size() + 1u);
            for (uint32_t node : path) seq_key.push_back(tree.token[node]);
            seq_key.push_back(tok);
            observed_seq[seq_key] += seq_mass;
            target_seq[seq_key] = target_prefix_prob * p_y;
            const int slot = (first_slot >= 0) ? first_slot : first_index(tok);
            check(slot >= 0, "interval marginal first token slot");
            if (slot >= 0) first_mass[static_cast<size_t>(slot)] += seq_mass;
        }
    };

    dfs(dfs, {}, SampledUniforms{}, 1.0, 1.0, -1);
    double total_mass = 0.0;
    double max_seq_err = 0.0;
    for (const auto& [key, mass] : observed_seq) {
        total_mass += mass;
        const auto it = target_seq.find(key);
        check(it != target_seq.end(), "interval marginal sequence target exists");
        if (it != target_seq.end())
            max_seq_err = std::max(max_seq_err, std::fabs(mass - it->second));
    }
    check(observed_seq.size() == target_seq.size(), "interval marginal sequence count");
    check(leaf_calls >= 20u, "interval marginal covered all paths");
    check(std::fabs(total_mass - 1.0) < 1e-6, "interval marginal total mass one");
    check(std::fabs(first_mass[0] - 12.0 * w) < 1e-6 &&
              std::fabs(first_mass[1] - 8.0 * w) < 1e-6 &&
              std::fabs(first_mass[2] - 12.0 * w) < 1e-6,
          "interval marginal first-token distribution equals target");
    check(max_seq_err < 1e-6, "interval marginal sequence probabilities equal target");
    mix_val(leaf_calls);
}

void test_sampled_eos_and_max_tokens() {
    // Root has one child = EOS (token 10), q=0.5; target p: 10=0.25, 20=0.75.
    DraftTree one{};
    one.size = 1u;
    one.parent[0] = -1;
    one.token[0] = 10u;
    one.draft_prob[0] = 0.5;
    std::vector<double> probs(2u * V, 0.0);
    probs[10u] = 0.25;
    probs[20u] = 0.75;
    probs[V + 30u] = 1.0;

    // EOS accepted via proposal: emit EOS, stop, no bonus.
    SampledUniforms u{};
    u.proposal[0u] = 0.25;  // inside child interval [0, 0.5)
    u.accept[0u] = 0.25;    // alpha = 0.25 / 0.5 = 0.5
    u.residual[0u] = 0.5;
    u.proposal[1u] = 0.0;
    u.accept[1u] = 0.0;
    u.residual[1u] = 0.5;
    VerifyResult r = verify_sampled(one, probs, u, 10u);
    ExpectedOutcome e{};
    e.accepted_len = 1u;
    e.path[0] = 0u;
    e.emitted[0] = 10u;
    e.emitted_count = 1u;
    e.commit_count = 1u;
    e.bonus = kInvalidToken;
    e.reason = StopReason::kEos;
    check_outcome(r, e, one, "sampled EOS accepted stops without bonus");

    // EOS draft rejected: u_acc >= alpha; residual selects non-EOS token 20.
    u.accept[0u] = 0.5;  // exact boundary rejects
    // Residual: r(10)=max(0,0.25-0.5)=0, r(20)=0.75 -> R=0.75.
    u.residual[0u] = 0.5;
    r = verify_sampled(one, probs, u, 10u);
    ExpectedOutcome rej{};
    rej.accepted_len = 0u;
    rej.bonus = 20u;
    rej.emitted[0] = 20u;
    rej.emitted_count = 1u;
    rej.commit_count = 1u;
    rej.reason = StopReason::kMismatch;
    check_outcome(r, rej, one, "sampled rejected EOS does not credit bonus");

    // EOS emitted as residual bonus: target p(EOS token 20)=0.75, child 10 p=0.25.
    probs[10u] = 0.25;
    probs[20u] = 0.75;
    u.proposal[0u] = 0.25;
    u.accept[0u] = 0.9;  // alpha=0.5, reject
    // Residual: r(10)=0, r(20)=0.75 -> R=0.75, select 20.
    u.residual[0u] = 0.5;
    r = verify_sampled(one, probs, u, 20u);
    ExpectedOutcome bonus_eos{};
    bonus_eos.accepted_len = 0u;
    bonus_eos.bonus = 20u;
    bonus_eos.emitted[0] = 20u;
    bonus_eos.emitted_count = 1u;
    bonus_eos.commit_count = 1u;
    bonus_eos.reason = StopReason::kEos;
    check_outcome(r, bonus_eos, one, "sampled EOS as residual bonus");

    // max_tokens truncation in sampled mode on a chain of 2 nodes.
    DraftTree two{};
    two.size = 2u;
    two.parent[0] = -1;
    two.parent[1] = 0;
    two.token[0] = 10u;
    two.token[1] = 11u;
    two.draft_prob[0] = 0.5;
    two.draft_prob[1] = 0.5;
    std::vector<double> p2(3u * V, 0.0);
    p2[10u] = 0.5;
    p2[20u] = 0.5;
    p2[V + 11u] = 0.5;
    p2[V + 21u] = 0.5;
    p2[2u * V + 22u] = 1.0;
    SampledUniforms u2{};
    u2.proposal[0u] = 0.25;  // accept child 0 alpha=1
    u2.accept[0u] = 0.5;
    u2.residual[0u] = 0.5;
    u2.proposal[1u] = 0.25;  // accept child 1 alpha=1
    u2.accept[1u] = 0.5;
    u2.residual[1u] = 0.5;
    u2.proposal[2u] = 0.5;
    u2.accept[2u] = 0.5;
    u2.residual[2u] = 0.5;
    r = verify_sampled(two, p2, u2, kInvalidToken, 0u);
    ExpectedOutcome zero{};
    zero.commit_count = 0u;
    zero.emitted_count = 0u;
    zero.reason = StopReason::kMaxTokens;
    check_outcome(r, zero, two, "sampled max_tokens zero");

    r = verify_sampled(two, p2, u2, kInvalidToken, 1u);
    ExpectedOutcome trunc1{};
    trunc1.accepted_len = 1u;
    trunc1.path[0] = 0u;
    trunc1.emitted[0] = 10u;
    trunc1.emitted_count = 1u;
    trunc1.commit_count = 1u;
    trunc1.reason = StopReason::kMaxTokens;
    check_outcome(r, trunc1, two, "sampled max_tokens one truncates");

    r = verify_sampled(two, p2, u2, kInvalidToken, 2u);
    ExpectedOutcome trunc2{};
    trunc2.accepted_len = 2u;
    trunc2.path[0] = 0u;
    trunc2.path[1] = 1u;
    trunc2.emitted[0] = 10u;
    trunc2.emitted[1] = 11u;
    trunc2.emitted_count = 2u;
    trunc2.commit_count = 2u;
    trunc2.reason = StopReason::kMaxTokens;
    check_outcome(r, trunc2, two, "sampled max_tokens two truncates");

    r = verify_sampled(two, p2, u2, kInvalidToken, 3u);
    ExpectedOutcome full3{};
    full3.accepted_len = 2u;
    full3.path[0] = 0u;
    full3.path[1] = 1u;
    full3.emitted[0] = 10u;
    full3.emitted[1] = 11u;
    full3.bonus = 22u;
    full3.emitted[2] = 22u;
    full3.emitted_count = 3u;
    full3.commit_count = 3u;
    full3.reason = StopReason::kMaxTokens;
    check_outcome(r, full3, two, "sampled max_tokens includes bonus");
}

void test_sampled_validation_errors() {
    DraftTree good{};
    good.size = 2u;
    good.parent[0] = -1;
    good.parent[1] = 0;
    good.token[0] = 10u;
    good.token[1] = 11u;
    good.draft_prob[0] = 0.25;
    good.draft_prob[1] = 0.25;
    std::vector<double> probs(3u * V, 0.0);
    probs[10u] = 0.5;
    probs[20u] = 0.5;
    probs[V + 11u] = 1.0;
    probs[2u * V + 0u] = 1.0;
    SampledUniforms u{};

    // Uniform boundaries: 0 valid, 1 rejected, negative rejected, NaN rejected.
    VerifyResult r = verify_sampled(good, probs, u);
    check(r.status == Status::kOk, "sampled minimal valid uniforms ok");
    record_result(r);
    u.proposal[0u] = 1.0;
    r = verify_sampled(good, probs, u);
    check(failed_as(r, Status::kInvalidUniform), "uniform 1.0 rejected");
    record_result(r);
    u.proposal[0u] = 0.0;
    u.accept[1u] = -0.1;
    r = verify_sampled(good, probs, u);
    check(failed_as(r, Status::kInvalidUniform), "negative uniform rejected");
    record_result(r);
    u.accept[1u] = 0.0;
    u.residual[2u] = std::numeric_limits<double>::quiet_NaN();
    r = verify_sampled(good, probs, u);
    check(failed_as(r, Status::kInvalidUniform), "NaN uniform rejected");
    record_result(r);
    u = SampledUniforms{};

    // Target probability validation.
    std::vector<double> bad = probs;
    bad[10u] = -0.1;
    bad[20u] = 1.1;
    r = verify_sampled(good, bad, u);
    check(failed_as(r, Status::kInvalidTargetProb), "negative target prob rejected");
    record_result(r);
    bad = probs;
    bad[10u] = 0.4;  // row sum 0.9
    r = verify_sampled(good, bad, u);
    check(failed_as(r, Status::kInvalidTargetProb), "unnormalized target row rejected");
    record_result(r);
    bad = probs;
    bad[3u] = std::numeric_limits<double>::quiet_NaN();
    r = verify_sampled(good, bad, u);
    check(failed_as(r, Status::kInvalidTargetProb), "NaN target prob rejected");
    record_result(r);
    bad = probs;
    bad[3u] = std::numeric_limits<double>::infinity();
    r = verify_sampled(good, bad, u);
    check(failed_as(r, Status::kInvalidTargetProb), "Inf target prob rejected");
    record_result(r);
    std::vector<double> short_probs(2u * V, 0.0);
    r = verify_sampled(good, short_probs, u);
    check(failed_as(r, Status::kInvalidTargetProb), "short target row buffer rejected");
    record_result(r);

    // EOS token out of vocab.
    r = verify_sampled(good, probs, u, V);
    check(failed_as(r, Status::kInvalidArgument), "EOS >= vocab rejected");
    record_result(r);

    // Broken tree parent index on sampled path.
    DraftTree bad_tree = good;
    bad_tree.parent[1] = 2;
    r = verify_sampled(bad_tree, probs, u);
    check(failed_as(r, Status::kInvalidTreeShape), "sampled broken parent rejected");
    record_result(r);

    // Duplicate sibling in sampled path.
    DraftTree dup{};
    dup.size = 2u;
    dup.parent[0] = -1;
    dup.parent[1] = -1;
    dup.token[0] = 10u;
    dup.token[1] = 10u;
    dup.draft_prob[0] = 0.2;
    dup.draft_prob[1] = 0.2;
    std::vector<double> dupp(3u * V, 0.0);
    dupp[10u] = 1.0;
    dupp[V] = 1.0;
    dupp[2u * V] = 1.0;
    r = verify_sampled(dup, dupp, u);
    check(failed_as(r, Status::kDuplicateSiblingToken),
          "sampled duplicate sibling rejected");
    record_result(r);

    // Linear chain M=8 accepted via chain API; depth-7 general tree rejected.
    std::vector<uint32_t> tokens(8u);
    std::vector<double> qs(8u, 0.1);
    for (uint32_t i = 0u; i < 8u; ++i) tokens[i] = 100u + i;
    std::vector<double> chain_probs(9u * V, 0.0);
    for (uint32_t i = 0u; i < 8u; ++i) chain_probs[i * V + tokens[i]] = 1.0;
    chain_probs[8u * V + 200u] = 1.0;
    SampledUniforms cu{};
    for (uint32_t i = 0u; i <= 8u; ++i) {
        cu.proposal[i] = 0.05;
        cu.accept[i] = 0.5;
        cu.residual[i] = 0.5;
    }
    r = verify_sampled_chain(
        std::span<const uint32_t>(tokens.data(), 8u),
        std::span<const double>(qs.data(), 8u),
        chain_probs,
        cu,
        kInvalidToken,
        kMaxEmit + 1u);
    ExpectedOutcome ch{};
    ch.accepted_len = 8u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        ch.path[i] = static_cast<uint16_t>(i);
        ch.emitted[i] = tokens[i];
    }
    ch.bonus = 200u;
    ch.emitted[8] = 200u;
    ch.emitted_count = 9u;
    ch.commit_count = 9u;
    ch.reason = StopReason::kLeaf;
    DraftTree chain8{};
    check(make_chain_tree(
              std::span<const uint32_t>(tokens.data(), 8u),
              std::span<const double>(qs.data(), 8u),
              chain8) == Status::kOk,
          "chain M=8 make ok");
    check_outcome(r, ch, chain8, "sampled chain M=8 full accept");
}

VerifyResult mutant_greedy_rejected_eos(
    const DraftTree& tree,
    std::span<const float> root_logits,
    std::span<const float> node_logits,
    uint32_t eos_token) {
    // Buggy greedy verifier: stops on any child token equal to EOS even when
    // the target argmax rejects that child.
    VerifyResult result{};
    uint32_t want = kInvalidToken;
    if (argmax_lowest_id(root_logits, V, want) != Status::kOk) return result;
    (void)node_logits;
    for (uint32_t i = 0u; i < tree.size; ++i) {
        if (tree.parent[i] == -1 && tree.token[i] == eos_token) {
            result.status = Status::kOk;
            result.stop_reason = StopReason::kEos;
            return result;
        }
    }
    result.status = Status::kOk;
    result.rollback.bonus_token = want;
    result.emitted_tokens[0] = want;
    result.emitted_count = 1u;
    result.rollback.commit_count = 1u;
    result.stop_reason = StopReason::kMismatch;
    return result;
}

void test_rollback_descriptor() {
    DraftTree tree = make_identical_siblings_tree();
    std::vector<double> probs(7u * V, 0.0);
    fill_identical_siblings_rows(tree, probs);
    const std::vector<uint32_t> accepted_nodes = {1u, 3u, 5u};
    SampledUniforms u{};
    check(make_midpoint_uniforms(tree, probs, accepted_nodes, 0u, u),
          "rollback descriptor uniforms");
    const VerifyResult r =
        verify_sampled(tree, probs, u, kInvalidToken, kMaxEmit + 1u);
    check(r.status == Status::kOk, "rollback descriptor status ok");
    check(r.rollback.accepted_len == 3u, "rollback accepted_len");
    check(r.rollback.accepted_tree_path[0] == 1u &&
              r.rollback.accepted_tree_path[1] == 3u &&
              r.rollback.accepted_tree_path[2] == 5u,
          "rollback accepted_tree_path exact non-contiguous path");
    check(r.rollback.commit_count == 4u && r.emitted_count == 4u,
          "rollback commit_count includes bonus");
    check(r.rollback.bonus_token == 0u, "rollback bonus_token");
    // LA-DEC3 replay must follow accepted_tree_path order, not flattened rows.
    std::vector<uint32_t> gdp_replay;
    for (uint32_t i = 0u; i < r.rollback.accepted_len; ++i)
        gdp_replay.push_back(r.rollback.accepted_tree_path[i]);
    check(gdp_replay == std::vector<uint32_t>({1u, 3u, 5u}),
          "LA-DEC3 GDP replay path order");
    check(gdp_replay != std::vector<uint32_t>({0u, 1u, 2u}),
          "LA-DEC3 replay is not flattened row order");
    // LA-DEC4 DSA KV keeps accepted path rows only; rejected siblings dropped.
    std::array<bool, kMaxTreeNodes> retained{};
    for (uint32_t i = 0u; i < r.rollback.accepted_len; ++i)
        retained[r.rollback.accepted_tree_path[i]] = true;
    bool rejected_dropped = true;
    for (uint32_t node = 0u; node < tree.size; ++node) {
        const bool is_accepted =
            (node == 1u || node == 3u || node == 5u);
        rejected_dropped &= (retained[node] == is_accepted);
    }
    check(rejected_dropped, "LA-DEC4 DSA KV drops rejected sibling rows");
    record_result(r);
}

void run_negative_controls(
    const DraftTree& star,
    const std::vector<double>& star_probs,
    const DraftTree& eos_tree,
    const std::vector<double>& eos_probs) {
    // 1. Omitting sibling residual subtraction (analytical exactness fails).
    {
        const AnalyticStats clean =
            analytic_distribution(star, star_probs, ResidualPolicy::kCorrect);
        const AnalyticStats bug =
            analytic_distribution(star, star_probs, ResidualPolicy::kNoSiblingSubtraction);
        check(clean.ok() && !bug.ok(),
              "negative control 1: no sibling residual subtraction");
    }

    // 2. Wrong tie-break (highest ID on tie) fails lowest-ID expectation.
    {
        std::vector<float> tie_row(V, -1.0f);
        tie_row[10u] = 1.0f;
        tie_row[200000u] = 1.0f;
        uint32_t correct_pick = kInvalidToken;
        check(argmax_lowest_id(std::span<const float>(tie_row.data(), V), V, correct_pick) ==
                  Status::kOk &&
                  correct_pick == 10u,
              "negative control 2 correct tie pick");
        auto mutant_highest_tie = [&]() -> uint32_t {
            uint32_t best = kInvalidToken;
            float best_val = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0u; i < V; ++i) {
                if (tie_row[i] >= best_val && tie_row[i] >= 1.0f) {
                    best_val = tie_row[i];
                    best = i;
                }
            }
            return best;
        };
        const uint32_t mutant_pick = mutant_highest_tie();
        check(mutant_pick != correct_pick && mutant_pick == 200000u,
              "negative control 2: wrong tie-break caught");
    }

    // 3. Crediting a rejected bonus/EOS draft token as an EOS stop.
    {
        SampledUniforms u{};
        u.proposal[0u] = 0.25;
        u.accept[0u] = 0.9;  // force rejection of EOS draft token 10
        u.residual[0u] = 0.5;
        const VerifyResult good = verify_sampled(eos_tree, eos_probs, u, 10u);
        ExpectedOutcome correct{};
        correct.accepted_len = 0u;
        correct.bonus = 20u;
        correct.emitted[0] = 20u;
        correct.emitted_count = 1u;
        correct.commit_count = 1u;
        correct.reason = StopReason::kMismatch;
        check(outcome_matches(good, correct, eos_tree, V),
              "negative control 3 clean rejected EOS result");
        // Buggy credit: stop as EOS and drop the non-EOS bonus token 20.
        VerifyResult buggy = good;
        buggy.rollback.bonus_token = kInvalidToken;
        buggy.rollback.commit_count = 0u;
        buggy.emitted_count = 0u;
        buggy.stop_reason = StopReason::kEos;
        check(!outcome_matches(buggy, correct, eos_tree, V),
              "negative control 3: rejected EOS bonus credit caught");
    }

    // 3b. A real mutant greedy walker that treats any child token equal to
    // EOS as an EOS stop even when target argmax rejects it.
    {
        std::vector<float> logits(2u * V, -1000.0f);
        logits[20u] = 1.0f;  // root target argmax is non-EOS bonus 20
        logits[V + 30u] = 1.0f;
        ExpectedOutcome expected{};
        expected.accepted_len = 0u;
        expected.bonus = 20u;
        expected.emitted[0] = 20u;
        expected.emitted_count = 1u;
        expected.commit_count = 1u;
        expected.reason = StopReason::kMismatch;
        // Buggy walker: if any root child is the EOS token, stop as EOS.
        const VerifyResult mutant = mutant_greedy_rejected_eos(
            eos_tree, std::span<const float>(logits.data(), V),
            std::span<const float>(logits.data() + V, V), 10u);
        // The real verifier emits bonus 20 and does not stop at EOS.
        const VerifyResult real = verify_greedy(
            eos_tree, std::span<const float>(logits.data(), V),
            std::span<const float>(logits.data() + V, V), 10u);
        check(outcome_matches(real, expected, eos_tree, V),
              "negative control 3b clean greedy rejected EOS");
        check(!outcome_matches(mutant, expected, eos_tree, V),
              "negative control 3b: mutant rejected EOS stop caught");
    }

    // 4. Broken tree parent index accepted by a naive validator.
    {
        DraftTree broken = star;
        broken.parent[1] = 2;  // forward reference / cycle-producing parent
        const Status real = validate_tree(broken);
        check(real == Status::kInvalidTreeShape,
              "negative control 4: real validator rejects broken parent");
        auto mutant_ignores_parent_order = [](const DraftTree& t) {
            return t.size > 0u && t.size <= kMaxTreeNodes;
        };
        check(mutant_ignores_parent_order(broken) == true && real != Status::kOk,
              "negative control 4: broken parent index caught");
        SampledUniforms u{};
        const VerifyResult r = verify_sampled(broken,
                                              std::vector<double>(
                                                  static_cast<size_t>(broken.size + 1u) * V,
                                                  0.0),
                                              u);
        check(failed_as(r, Status::kInvalidTreeShape),
              "negative control 4: sampled rejects broken parent");
        record_result(r);
    }
}

}  // namespace

int main() {
    LogitsBuilder lb;

    test_ties_and_laaa1_keys(lb);
    test_greedy_linear_chains(lb);
    test_greedy_tree_topologies(lb);
    test_tree_validation();
    test_sampled_linear_chains_and_rejection();
    test_sampled_tree_analytical_proof();
    test_verifier_exact_interval_marginal();
    test_sampled_eos_and_max_tokens();
    test_sampled_validation_errors();
    test_rollback_descriptor();

    DraftTree star = make_topo_tree(kTopos[3]);
    assign_draft_probs(star);
    const std::vector<double> star_probs = build_family_probs(star, 0u);

    DraftTree eos_tree{};
    eos_tree.size = 1u;
    eos_tree.parent[0] = -1;
    eos_tree.token[0] = 10u;
    eos_tree.draft_prob[0] = 0.5;
    std::vector<double> eos_probs(2u * V, 0.0);
    eos_probs[10u] = 0.25;
    eos_probs[20u] = 0.75;
    eos_probs[V + 30u] = 1.0;
    run_negative_controls(star, star_probs, eos_tree, eos_probs);

    const bool pass = (g_fails == 0u);
    std::printf(
        "FLASH_SPEC_VERIFY checks=%llu fails=%llu hash=%016llx verdict=%s\n",
        static_cast<unsigned long long>(g_checks),
        static_cast<unsigned long long>(g_fails),
        static_cast<unsigned long long>(g_hash),
        pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
