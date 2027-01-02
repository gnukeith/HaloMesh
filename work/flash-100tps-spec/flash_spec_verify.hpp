#pragma once

// Exact Tier-0 lossless speculative verifier for Mistral 5 Flash.
//
// Geometry:
//   vocab = 262,144; general tree size M <= 8, depth D <= 6.
//   Pure linear chains are supported through length M <= 8 via the explicit
//   chain entry points (the general tree API enforces D <= 6).
//
// Greedy verification:
//   At each visited context the target argmax is chosen with the exact same
//   64-bit key as LA-AA1's flash_head::encode_greedy_key / merge_rank_picks:
//   finite FP32 score, -0.0f canonicalized to +0.0f, lower global token ID
//   wins ties. Any NaN or +/-Inf logit in a supplied target row fails closed
//   with Status::kNonFiniteLogit and no emitted tokens.
//
// Sampled verification (temp > 0), exact sibling residual subtraction:
//   At a visited parent context u, let C be its children in ascending node
//   index order, with distinct tokens x_c and draft probabilities
//   q_c = draft_prob[c] (sum q_c <= 1). For target distribution p_u:
//     proposal draw: child c with probability q_c; no proposal with 1-sum q_c
//     acceptance   : accept child c iff u_acc < min(1, p_u(x_c) / q_c)
//     rejection    : residual r_u(y) = max(0, p_u(y) - sum_{c in C, x_c == y} q_c)
//     residual draw: y with probability r_u(y) / R, R = sum_y r_u(y)
//   This is exact: P(emit x_c and continue) = min(p_u(x_c), q_c)
//   + max(0, p_u(x_c) - q_c) = p_u(x_c); for non-child y, q_c is zero and
//   P(emit y as bonus) = r_u(y) = p_u(y). If residual selects a child token,
//   verification continues at that child; otherwise y is emitted as the bonus
//   token and the round ends. Sibling subtraction is the q_residual term:
//   every sibling's q_c is removed at its token before clamping at zero.
//   For a linear chain (one child) this collapses to standard rejection
//   sampling with residual norm(max(0, p - q_sub)) and acceptance u < p(x)/q(x).
//
// Rollback descriptor consumed by LA-DEC3 / LA-DEC4:
//   accepted_len            accepted draft nodes along accepted_tree_path
//   accepted_tree_path[]    ordered node indices from root to deepest accepted
//   commit_count            emitted/committed tokens this round =
//                           accepted_len + (bonus emitted ? 1 : 0), clamped by
//                           EOS and max_tokens
//   bonus_token             emitted bonus token, or kInvalidToken if none
//   LA-DEC3 gdp_commit_kernel replays the accepted_tree_path rows in order
//   (accepted_len rows) from the base GDP state; rejected sibling/descendant
//   rows are never replayed. LA-DEC4 DSA KV commit keeps only those accepted
//   path rows and drops all other temporary tree rows. The bonus token starts
//   the next round as the known anchor row.
//
// All functions are deterministic and allocation-free. Probabilities use
// double precision for the host exactness proof; all lengths are validated
// before any output is written.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace flash_spec {

inline constexpr uint32_t kFlashVocab = 262144u;
inline constexpr uint32_t kMaxTreeNodes = 8u;
inline constexpr uint32_t kMaxTreeDepth = 6u;
inline constexpr uint32_t kMaxEmit = kMaxTreeNodes + 1u;
inline constexpr uint32_t kInvalidToken = 0xFFFFFFFFu;
inline constexpr double kTargetSumTol = 1e-6;
inline constexpr double kDraftSumTol = 1e-12;

static_assert(kMaxEmit == kMaxTreeNodes + 1u);
static_assert(kMaxTreeNodes <= 255u);

enum class Status : uint32_t {
    kOk = 0,
    kInvalidArgument = 1,
    kInvalidVocabSize = 2,
    kInvalidTreeShape = 3,
    kInvalidTokenId = 4,
    kDuplicateSiblingToken = 5,
    kInvalidDraftProb = 6,
    kDraftProbSumExceedsOne = 7,
    kInvalidTargetProb = 8,
    kNonFiniteLogit = 9,
    kInvalidUniform = 10,
    kDegenerateResidual = 11,
};

inline constexpr std::string_view status_name(Status status) noexcept {
    switch (status) {
        case Status::kOk: return "ok";
        case Status::kInvalidArgument: return "invalid_argument";
        case Status::kInvalidVocabSize: return "invalid_vocab_size";
        case Status::kInvalidTreeShape: return "invalid_tree_shape";
        case Status::kInvalidTokenId: return "invalid_token_id";
        case Status::kDuplicateSiblingToken: return "duplicate_sibling_token";
        case Status::kInvalidDraftProb: return "invalid_draft_prob";
        case Status::kDraftProbSumExceedsOne: return "draft_prob_sum_exceeds_one";
        case Status::kInvalidTargetProb: return "invalid_target_prob";
        case Status::kNonFiniteLogit: return "non_finite_logit";
        case Status::kInvalidUniform: return "invalid_uniform";
        case Status::kDegenerateResidual: return "degenerate_residual";
    }
    return "unknown";
}

enum class StopReason : uint32_t {
    kNone = 0,
    kMismatch = 1,
    kLeaf = 2,
    kEos = 3,
    kMaxTokens = 4,
};

inline constexpr std::string_view stop_reason_name(StopReason reason) noexcept {
    switch (reason) {
        case StopReason::kNone: return "none";
        case StopReason::kMismatch: return "mismatch";
        case StopReason::kLeaf: return "leaf";
        case StopReason::kEos: return "eos";
        case StopReason::kMaxTokens: return "max_tokens";
    }
    return "unknown";
}

struct DraftTree {
    uint32_t size = 0u;
    std::array<int32_t, kMaxTreeNodes> parent{};
    std::array<uint32_t, kMaxTreeNodes> token{};
    std::array<double, kMaxTreeNodes> draft_prob{};

    DraftTree() noexcept {
        parent.fill(-1);
        token.fill(0u);
        draft_prob.fill(0.0);
    }
};

struct RollbackDescriptor {
    uint32_t accepted_len = 0u;
    std::array<uint16_t, kMaxTreeNodes> accepted_tree_path{};
    uint32_t commit_count = 0u;
    uint32_t bonus_token = kInvalidToken;
};

struct VerifyResult {
    Status status = Status::kInvalidArgument;
    RollbackDescriptor rollback{};
    StopReason stop_reason = StopReason::kNone;
    uint32_t emitted_count = 0u;
    std::array<uint32_t, kMaxEmit> emitted_tokens{};
};

struct SampledUniforms {
    // Context 0 is the virtual root; context i+1 is the output context of node i.
    std::array<double, kMaxTreeNodes + 1> proposal{};
    std::array<double, kMaxTreeNodes + 1> accept{};
    std::array<double, kMaxTreeNodes + 1> residual{};
};

struct Children {
    uint32_t count = 0u;
    std::array<uint32_t, kMaxTreeNodes> node{};
    std::array<uint32_t, kMaxTreeNodes> token{};
    std::array<double, kMaxTreeNodes> prob{};
};

inline Children children_of(const DraftTree& tree, int32_t parent) noexcept {
    Children children{};
    for (uint32_t i = 0u; i < tree.size; ++i) {
        if (tree.parent[i] == parent) {
            children.node[children.count] = i;
            children.token[children.count] = tree.token[i];
            children.prob[children.count] = tree.draft_prob[i];
            ++children.count;
        }
    }
    return children;
}

inline int32_t find_child_by_token(const Children& children, uint32_t token) noexcept {
    for (uint32_t j = 0u; j < children.count; ++j) {
        if (children.token[j] == token) return static_cast<int32_t>(children.node[j]);
    }
    return -1;
}

inline Status validate_tree(
    const DraftTree& tree,
    uint32_t vocab_size = kFlashVocab,
    uint32_t max_depth = kMaxTreeDepth) noexcept {
    if (vocab_size == 0u || vocab_size > kFlashVocab) return Status::kInvalidVocabSize;
    if (tree.size == 0u || tree.size > kMaxTreeNodes) return Status::kInvalidTreeShape;

    std::array<uint32_t, kMaxTreeNodes> depth{};
    for (uint32_t i = 0u; i < tree.size; ++i) {
        const int32_t p = tree.parent[i];
        if (p < -1 || p >= static_cast<int32_t>(i)) return Status::kInvalidTreeShape;
        if (tree.token[i] >= vocab_size) return Status::kInvalidTokenId;
        const double q = tree.draft_prob[i];
        if (!std::isfinite(q) || q < 0.0 || q > 1.0) return Status::kInvalidDraftProb;
        depth[i] = (p < 0) ? 1u : depth[static_cast<uint32_t>(p)] + 1u;
        if (depth[i] > max_depth) return Status::kInvalidTreeShape;
    }

    // Validate sibling uniqueness and draft sub-probability sum for every context.
    for (int32_t parent = -1; parent < static_cast<int32_t>(tree.size); ++parent) {
        double sum_q = 0.0;
        uint32_t count = 0u;
        std::array<uint32_t, kMaxTreeNodes> tokens{};
        for (uint32_t i = 0u; i < tree.size; ++i) {
            if (tree.parent[i] != parent) continue;
            for (uint32_t j = 0u; j < count; ++j) {
                if (tokens[j] == tree.token[i]) return Status::kDuplicateSiblingToken;
            }
            tokens[count++] = tree.token[i];
            sum_q += tree.draft_prob[i];
        }
        if (sum_q > 1.0 + kDraftSumTol) return Status::kDraftProbSumExceedsOne;
    }
    return Status::kOk;
}

inline uint64_t greedy_key(float score, uint32_t token) noexcept {
    // Mirrors LA-AA1 flash_head::encode_greedy_key with a global token ID.
    const uint32_t bits = (score == 0.0f) ? 0u : std::bit_cast<uint32_t>(score);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(~token);
}

inline Status argmax_lowest_id(
    std::span<const float> logits,
    uint32_t vocab_size,
    uint32_t& token_out) noexcept {
    if (vocab_size == 0u || vocab_size > kFlashVocab || logits.size() != vocab_size)
        return Status::kInvalidVocabSize;
    uint64_t best_key = 0u;
    uint32_t best_token = kInvalidToken;
    bool have_best = false;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float value = logits[i];
        if (!std::isfinite(value)) return Status::kNonFiniteLogit;
        const uint64_t key = greedy_key(value, i);
        if (!have_best || key > best_key) {
            best_key = key;
            best_token = i;
            have_best = true;
        }
    }
    if (!have_best) return Status::kInvalidArgument;
    token_out = best_token;
    return Status::kOk;
}

inline Status validate_target_probs(
    std::span<const double> target_probs,
    uint32_t vocab_size,
    uint32_t num_rows) noexcept {
    if (vocab_size == 0u || vocab_size > kFlashVocab || num_rows == 0u ||
        target_probs.size() != static_cast<size_t>(vocab_size) * num_rows)
        return Status::kInvalidTargetProb;
    for (uint32_t row = 0u; row < num_rows; ++row) {
        const double* p = target_probs.data() + static_cast<size_t>(row) * vocab_size;
        double sum = 0.0;
        for (uint32_t y = 0u; y < vocab_size; ++y) {
            const double v = p[y];
            if (!std::isfinite(v) || v < 0.0) return Status::kInvalidTargetProb;
            sum += v;
        }
        if (std::fabs(sum - 1.0) > kTargetSumTol) return Status::kInvalidTargetProb;
    }
    return Status::kOk;
}

namespace detail {

inline VerifyResult fail(Status status) noexcept {
    VerifyResult result{};
    result.status = status;
    return result;
}

inline VerifyResult verify_greedy_impl(
    const DraftTree& tree,
    std::span<const float> root_logits,
    std::span<const float> node_logits,
    uint32_t eos_token,
    uint32_t max_tokens,
    uint32_t vocab_size,
    uint32_t max_depth) noexcept {
    const Status tree_status = validate_tree(tree, vocab_size, max_depth);
    if (tree_status != Status::kOk) return fail(tree_status);
    if (eos_token != kInvalidToken && eos_token >= vocab_size)
        return fail(Status::kInvalidArgument);
    if (root_logits.size() != vocab_size ||
        node_logits.size() != static_cast<size_t>(tree.size) * vocab_size)
        return fail(Status::kInvalidArgument);

    // Fail closed on any non-finite logit in any supplied row before traversal.
    std::array<uint32_t, kMaxTreeNodes + 1> target_token{};
    Status status = argmax_lowest_id(root_logits, vocab_size, target_token[0]);
    if (status != Status::kOk) return fail(status);
    for (uint32_t i = 0u; i < tree.size; ++i) {
        status = argmax_lowest_id(
            node_logits.subspan(static_cast<size_t>(i) * vocab_size, vocab_size),
            vocab_size,
            target_token[i + 1u]);
        if (status != Status::kOk) return fail(status);
    }

    VerifyResult result{};
    int32_t cur = -1;
    uint32_t ctx = 0u;
    uint32_t emitted = 0u;
    while (true) {
        if (emitted >= max_tokens) {
            result.stop_reason = StopReason::kMaxTokens;
            break;
        }
        const uint32_t want = target_token[ctx];
        const Children children = children_of(tree, cur);
        const int32_t next = find_child_by_token(children, want);
        if (next >= 0) {
            result.emitted_tokens[emitted++] = want;
            result.rollback.accepted_tree_path[result.rollback.accepted_len++] =
                static_cast<uint16_t>(next);
            if (eos_token != kInvalidToken && want == eos_token) {
                result.stop_reason = StopReason::kEos;
                break;
            }
            if (emitted >= max_tokens) {
                result.stop_reason = StopReason::kMaxTokens;
                break;
            }
            cur = next;
            ctx = static_cast<uint32_t>(next) + 1u;
        } else {
            result.emitted_tokens[emitted++] = want;
            result.rollback.bonus_token = want;
            if (eos_token != kInvalidToken && want == eos_token) {
                result.stop_reason = StopReason::kEos;
            } else if (emitted >= max_tokens) {
                result.stop_reason = StopReason::kMaxTokens;
            } else {
                result.stop_reason =
                    (children.count == 0u) ? StopReason::kLeaf : StopReason::kMismatch;
            }
            break;
        }
    }
    result.rollback.commit_count = emitted;
    result.emitted_count = emitted;
    result.status = Status::kOk;
    return result;
}

struct ChildProposal {
    uint32_t token;
    double prob;
};

inline VerifyResult verify_sampled_impl(
    const DraftTree& tree,
    std::span<const double> target_probs,
    const SampledUniforms& uniforms,
    uint32_t eos_token,
    uint32_t max_tokens,
    uint32_t vocab_size,
    uint32_t max_depth) noexcept {
    const Status tree_status = validate_tree(tree, vocab_size, max_depth);
    if (tree_status != Status::kOk) return fail(tree_status);
    if (eos_token != kInvalidToken && eos_token >= vocab_size)
        return fail(Status::kInvalidArgument);
    const uint32_t num_rows = tree.size + 1u;
    const Status prob_status = validate_target_probs(target_probs, vocab_size, num_rows);
    if (prob_status != Status::kOk) return fail(prob_status);
    for (uint32_t ctx = 0u; ctx <= tree.size; ++ctx) {
        const double up = uniforms.proposal[ctx];
        const double ua = uniforms.accept[ctx];
        const double ur = uniforms.residual[ctx];
        if (!std::isfinite(up) || !std::isfinite(ua) || !std::isfinite(ur) ||
            up < 0.0 || up >= 1.0 || ua < 0.0 || ua >= 1.0 ||
            ur < 0.0 || ur >= 1.0)
            return fail(Status::kInvalidUniform);
    }

    VerifyResult result{};
    int32_t cur = -1;
    uint32_t ctx = 0u;
    uint32_t emitted = 0u;

    auto emit_accepted = [&](uint32_t node, uint32_t token) -> bool {
        result.emitted_tokens[emitted++] = token;
        result.rollback.accepted_tree_path[result.rollback.accepted_len++] =
            static_cast<uint16_t>(node);
        if (eos_token != kInvalidToken && token == eos_token) {
            result.stop_reason = StopReason::kEos;
            return false;
        }
        if (emitted >= max_tokens) {
            result.stop_reason = StopReason::kMaxTokens;
            return false;
        }
        cur = static_cast<int32_t>(node);
        ctx = node + 1u;
        return true;
    };

    while (true) {
        if (emitted >= max_tokens) {
            result.stop_reason = StopReason::kMaxTokens;
            break;
        }
        const double* p =
            target_probs.data() + static_cast<size_t>(ctx) * vocab_size;
        const Children children = children_of(tree, cur);
        const double u_prop = uniforms.proposal[ctx];
        const double u_acc = uniforms.accept[ctx];
        const double u_res = uniforms.residual[ctx];

        // 1. Draft proposal interval: child c with probability q_c, none with 1-sum q_c.
        int32_t proposed = -1;
        double cum_q = 0.0;
        for (uint32_t j = 0u; j < children.count; ++j) {
            const double q = children.prob[j];
            if (q <= 0.0) continue;
            const double next_q = cum_q + q;
            if (u_prop < next_q) {
                proposed = static_cast<int32_t>(j);
                break;
            }
            cum_q = next_q;
        }

        // 2. Acceptance u < min(1, p(x) / q(x)).
        if (proposed >= 0) {
            const uint32_t node = children.node[static_cast<uint32_t>(proposed)];
            const uint32_t token = children.token[static_cast<uint32_t>(proposed)];
            const double q = children.prob[static_cast<uint32_t>(proposed)];
            const double target = p[token];
            const double alpha = (target >= q) ? 1.0 : (target / q);
            if (u_acc < alpha) {
                if (!emit_accepted(node, token)) break;
                continue;
            }
        }

        // 3. Residual distribution r(y) = max(0, p(y) - sum_siblings q_c * 1[y == x_c]).
        // Sibling tokens are sorted once so both O(vocab) passes do O(1) work per token.
        std::array<ChildProposal, kMaxTreeNodes> proposals{};
        for (uint32_t j = 0u; j < children.count; ++j) {
            proposals[j] = {children.token[j], children.prob[j]};
        }
        for (uint32_t i = 1u; i < children.count; ++i) {
            const ChildProposal key = proposals[i];
            uint32_t j = i;
            while (j > 0u && proposals[j - 1u].token > key.token) {
                proposals[j] = proposals[j - 1u];
                --j;
            }
            proposals[j] = key;
        }

        double residual_total = 0.0;
        uint32_t sorted_idx = 0u;
        for (uint32_t y = 0u; y < vocab_size; ++y) {
            double draft_mass = 0.0;
            if (sorted_idx < children.count && proposals[sorted_idx].token == y) {
                draft_mass = proposals[sorted_idx].prob;
                ++sorted_idx;
            }
            const double target = p[y];
            if (target > draft_mass) residual_total += target - draft_mass;
        }
        if (!(residual_total > 0.0)) return fail(Status::kDegenerateResidual);

        const double threshold = u_res * residual_total;
        double cumulative = 0.0;
        uint32_t chosen = kInvalidToken;
        uint32_t last_positive = kInvalidToken;
        sorted_idx = 0u;
        for (uint32_t y = 0u; y < vocab_size; ++y) {
            double draft_mass = 0.0;
            if (sorted_idx < children.count && proposals[sorted_idx].token == y) {
                draft_mass = proposals[sorted_idx].prob;
                ++sorted_idx;
            }
            const double target = p[y];
            const double weight = (target > draft_mass) ? (target - draft_mass) : 0.0;
            if (weight > 0.0) last_positive = y;
            cumulative += weight;
            if (weight > 0.0 && threshold < cumulative) {
                chosen = y;
                break;
            }
        }
        if (chosen == kInvalidToken) chosen = last_positive;
        if (chosen == kInvalidToken) return fail(Status::kDegenerateResidual);

        int32_t residual_child = -1;
        for (uint32_t j = 0u; j < children.count; ++j) {
            if (children.token[j] == chosen) {
                residual_child = static_cast<int32_t>(children.node[j]);
                break;
            }
        }
        if (residual_child >= 0) {
            if (!emit_accepted(static_cast<uint32_t>(residual_child), chosen)) break;
            continue;
        }

        // 4. Non-child residual token is the bonus token and ends the round.
        result.emitted_tokens[emitted++] = chosen;
        result.rollback.bonus_token = chosen;
        if (eos_token != kInvalidToken && chosen == eos_token) {
            result.stop_reason = StopReason::kEos;
        } else if (emitted >= max_tokens) {
            result.stop_reason = StopReason::kMaxTokens;
        } else {
            result.stop_reason =
                (children.count == 0u) ? StopReason::kLeaf : StopReason::kMismatch;
        }
        break;
    }

    result.rollback.commit_count = emitted;
    result.emitted_count = emitted;
    result.status = Status::kOk;
    return result;
}

}  // namespace detail

inline VerifyResult verify_greedy(
    const DraftTree& tree,
    std::span<const float> root_logits,
    std::span<const float> node_logits,
    uint32_t eos_token = kInvalidToken,
    uint32_t max_tokens = kMaxEmit,
    uint32_t vocab_size = kFlashVocab) noexcept {
    return detail::verify_greedy_impl(
        tree, root_logits, node_logits, eos_token, max_tokens, vocab_size, kMaxTreeDepth);
}

inline VerifyResult verify_sampled(
    const DraftTree& tree,
    std::span<const double> target_probs,
    const SampledUniforms& uniforms,
    uint32_t eos_token = kInvalidToken,
    uint32_t max_tokens = kMaxEmit,
    uint32_t vocab_size = kFlashVocab) noexcept {
    return detail::verify_sampled_impl(
        tree, target_probs, uniforms, eos_token, max_tokens, vocab_size, kMaxTreeDepth);
}

inline Status make_chain_tree(
    std::span<const uint32_t> tokens,
    std::span<const double> draft_probs,
    DraftTree& out) noexcept {
    if (tokens.empty() || tokens.size() > kMaxTreeNodes ||
        tokens.size() != draft_probs.size())
        return Status::kInvalidTreeShape;
    out = DraftTree{};
    out.size = static_cast<uint32_t>(tokens.size());
    for (uint32_t i = 0u; i < out.size; ++i) {
        out.parent[i] = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
        out.token[i] = tokens[i];
        out.draft_prob[i] = draft_probs[i];
    }
    return Status::kOk;
}

inline VerifyResult verify_greedy_chain(
    std::span<const uint32_t> draft_tokens,
    std::span<const double> draft_probs,
    std::span<const float> root_logits,
    std::span<const float> node_logits,
    uint32_t eos_token = kInvalidToken,
    uint32_t max_tokens = kMaxEmit,
    uint32_t vocab_size = kFlashVocab) noexcept {
    DraftTree tree{};
    const Status status = make_chain_tree(draft_tokens, draft_probs, tree);
    if (status != Status::kOk) return detail::fail(status);
    return detail::verify_greedy_impl(
        tree,
        root_logits,
        node_logits,
        eos_token,
        max_tokens,
        vocab_size,
        kMaxTreeNodes);
}

inline VerifyResult verify_sampled_chain(
    std::span<const uint32_t> draft_tokens,
    std::span<const double> draft_probs,
    std::span<const double> target_probs,
    const SampledUniforms& uniforms,
    uint32_t eos_token = kInvalidToken,
    uint32_t max_tokens = kMaxEmit,
    uint32_t vocab_size = kFlashVocab) noexcept {
    DraftTree tree{};
    const Status status = make_chain_tree(draft_tokens, draft_probs, tree);
    if (status != Status::kOk) return detail::fail(status);
    return detail::verify_sampled_impl(
        tree,
        target_probs,
        uniforms,
        eos_token,
        max_tokens,
        vocab_size,
        kMaxTreeNodes);
}

}  // namespace flash_spec
