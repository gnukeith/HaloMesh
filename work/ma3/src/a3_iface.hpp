// a3_iface.hpp -- A3 frozen test interface.
//
// The policy may read exactly three things per step, per sequence:
//   (1) the verified past of that sequence (committed target token ids),
//   (2) per-source proposal traces, which are Absent when no model trace exists,
//   (3) the outcome of the PREVIOUS step.
// It never sees target logits, activations, RNG state, client tapes, or the
// continuation it is about to be verified against. Tokens are opaque uint32
// ids: no tokenizer is used or assumed here. The coordinator maps text to ids
// separately.
//
// Constants are transcribed from V (../reference-v8/kernels) and from the
// public configs in cycle/public; each carries its origin.
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace a3 {

using TokenId = uint32_t;

// ---------------------------------------------------------------- constants
// ds-stock-config.json text_config.vocab_size / runtime_internal.hpp:37
constexpr uint32_t kVocab = 129280;
// runtime_internal.hpp:56
constexpr uint32_t kWindow = 128;
// runtime_internal.hpp:69 and ds-stock-config dspark_block_size
constexpr uint32_t kMtpBlock = 5;
// runtime_internal.hpp:71 and drafters/dspine2-config.json dspine2_config.block_size
constexpr uint32_t kDspine2Block = 8;
// runtime_internal.hpp:72 -- DSpine2 pads every slot to 8 block rows (a09)
constexpr uint32_t kDspine2RowsPerSlot = 8;
// runtime_internal.hpp:86-87
constexpr uint32_t kDspine2HybridMaxRows = 16;
constexpr uint32_t kDspine2HybridMaxDrafts = kDspine2HybridMaxRows - 1u;
// runtime_internal.hpp:102
constexpr uint32_t kMaxDraftBlock = 8;
// runtime_internal.hpp:110
constexpr uint32_t kSpecBatchRows = 576;
// runtime_internal.hpp:123-124
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1u;
// runtime_internal.hpp:127-129
constexpr float kDraftBackoffEma = 1.25f;
constexpr uint32_t kDraftBackoffRejects = 3;
constexpr uint32_t kDraftProbeSteps = 4;
// runtime_internal.hpp:1515-1520 (Engine defaults)
constexpr uint32_t kSuffixLimitDefault = 128;
constexpr uint32_t kSuffixMinDefault = 4;
constexpr uint32_t kSpecMaxActiveDefault = 3;
constexpr uint32_t kSpecMultiKDefault = 2;
// runtime_internal.hpp:106
constexpr TokenId kEosId = 1;
// runtime_internal.hpp:469
constexpr uint32_t kHistoryCapacity = 65536;
// halomesh_runtime.h:24-26
constexpr uint32_t kDraftSourceSuffix = 1u;
constexpr uint32_t kDraftSourceTemplate = 2u;
constexpr uint32_t kDraftSourcePool = 3u;

// ---------------------------------------------------------------- sources
enum class Source : uint8_t {
    None = 0,
    History = 1,     // verbatim copy of this sequence's own verified past
    NativeMtp = 2,   // target's own next-n layers (DSpark path in V)
    DSpine2 = 3,     // external DSpine2 drafter
    Dfly = 4,        // present in V, deliberately NOT bound by this study
};
constexpr unsigned kSourceCount = 5;

inline const char *source_name(Source s) {
    switch (s) {
    case Source::None: return "none";
    case Source::History: return "history";
    case Source::NativeMtp: return "native_mtp";
    case Source::DSpine2: return "dspine2";
    case Source::Dfly: return "dfly_unbound";
    }
    return "?";
}

// ---------------------------------------------------------------- workload
// The four classes named by the assignment. The class is an input label; it
// never selects a proposal by itself, it only partitions the statistics.
enum class Workload : uint8_t { Code = 0, Debugging = 1, Edits = 2, Reasoning = 3 };
constexpr unsigned kWorkloadCount = 4;

inline const char *workload_name(Workload w) {
    switch (w) {
    case Workload::Code: return "code";
    case Workload::Debugging: return "debugging";
    case Workload::Edits: return "edits";
    case Workload::Reasoning: return "reasoning";
    }
    return "?";
}

// ---------------------------------------------------------------- traces
// A proposal trace is what a source WOULD propose at this step. Absent is the
// honest state of this packet: there is no matched target logit, activation,
// RNG or per-token client tape. Nothing here is ever a learned token.
struct ProposalTrace {
    bool present = false;
    // Only meaningful when present. Never populated from any model in this
    // study; the fixtures that populate it are labelled synthetic.
    std::vector<TokenId> tokens;
    // Caller-declared provenance of the trace producer.
    uint32_t source_id = 0;
    // True when the fixture, not a model, produced these ids.
    bool synthetic = false;
    // Set only by the deliberate future-leak control.
    bool declares_future = false;
};

// ---------------------------------------------------------------- provenance
enum class Prov : uint8_t {
    None = 0,
    // Every proposed id was read from this sequence's own verified past at
    // `offset`. Causal by construction.
    VerifiedPastCopy = 1,
    // Ids came from a caller-declared trace. Causal only if the producer is;
    // the policy records the declaration and an offline audit checks it.
    DeclaredTrace = 2,
    // Ids could not be tied to the verified past. Never admissible.
    Unverified = 3,
};

// ---------------------------------------------------------------- labels
// Position classification, decided BEFORE any proposal is emitted.
enum class Position : uint8_t {
    // No admissible history proposal: the continuation is not available from
    // the verified past. The policy is predicting new content.
    Unseen = 0,
    // An admissible history proposal exists: the continuation is present in
    // the verified past and uncontradicted.
    Repetition = 1,
};

// ---------------------------------------------------------------- decision
struct Decision {
    bool offer = false;
    Source source = Source::None;
    uint32_t k = 0;                 // drafts offered
    std::vector<TokenId> tokens;    // k ids, only for a history proposal
    Prov prov = Prov::None;
    uint32_t prov_offset = 0;       // verified-past offset of a copy
    uint32_t prov_source_id = 0;    // declared trace source id
    Position position = Position::Unseen;
    uint32_t ctx_match = 0;         // backward context match length of the copy
    uint32_t witnesses = 0;         // independent past occurrences agreeing at depth 1
    uint32_t contradicting = 0;     // independent past occurrences disagreeing at depth 1
    bool eligible[kSourceCount] = {};   // indexed by Source
    // Charges, in exact integers. Every offered proposal carries all three.
    uint32_t draft_rows = 0;         // drafter backbone rows actually consumed
    uint32_t reserved_draft_rows = 0; // rows the allocator withheld for this slot
    uint32_t verify_rows = 0;        // target rows, == executed + 1
    uint32_t host_probes = 0;        // bounded host compares; V has no such ledger
    bool exploration = false;       // charged depth-1 probe of an unknown source
    uint32_t score = 0;             // expected accepts per charged row, fixed point
    std::string note;
};

// ---------------------------------------------------------------- outcome
// Produced by the harness AFTER verification, from the previous step. This is
// the only channel through which a result reaches the policy.
struct Outcome {
    uint32_t offered = 0;
    uint32_t executed = 0;   // drafts that received a target row
    uint32_t accepted = 0;
    uint32_t rejected = 0;
    uint32_t discarded = 0;  // offered, never reached the target
    uint32_t unused = 0;     // reached the target, never compared
    uint32_t committed = 0;  // committed target tokens this step
    bool finished = false;   // EOS or an output cap stopped the stream
};

// ---------------------------------------------------------------- ledger
struct LedgerEntry {
    uint32_t seq_id = 0;
    uint32_t step = 0;
    Source source = Source::None;
    Position position = Position::Unseen;
    Prov prov = Prov::None;
    bool exploration = false;
    uint32_t ctx_match = 0;
    uint32_t witnesses = 0;
    uint32_t contradicting = 0;
    uint32_t offered = 0, executed = 0, accepted = 0, rejected = 0;
    uint32_t discarded = 0, unused = 0, committed = 0;
    uint32_t draft_rows = 0, reserved_draft_rows = 0;
    uint32_t verify_rows = 0, host_probes = 0;
};

struct Ledger {
    std::vector<LedgerEntry> entries;

    // Conservation laws. Every one must hold for every entry; the runner
    // reports the first violation and the offending entry.
    static bool entry_conserves(const LedgerEntry &e, std::string *why) {
        auto fail = [&](const char *m) { if (why) *why = m; return false; };
        if (e.offered != e.executed + e.discarded) return fail("offered != executed + discarded");
        if (e.executed != e.accepted + e.rejected + e.unused)
            return fail("executed != accepted + rejected + unused");
        if (e.accepted > e.executed) return fail("accepted > executed");
        if (e.rejected > 1u) return fail("rejected > 1");
        if (e.committed != e.accepted + 1u) return fail("committed != accepted + 1");
        // Every step commits at least the anchor row, so the target row count
        // is executed + 1 whether or not any draft was offered.
        if (e.verify_rows != e.executed + 1u) return fail("verify_rows != executed + 1");
        if (e.executed && e.draft_rows + e.verify_rows + e.host_probes == 0u)
            return fail("executed proposal with zero total charge");
        if (e.prov == Prov::Unverified) return fail("unverified provenance admitted");
        return true;
    }

    struct Totals {
        uint32_t steps = 0, offered = 0, executed = 0, accepted = 0, rejected = 0;
        uint32_t discarded = 0, unused = 0, committed = 0;
        uint32_t draft_rows = 0, reserved_draft_rows = 0;
        uint32_t verify_rows = 0, host_probes = 0;
        uint32_t unseen_positions = 0, repetition_positions = 0;
        uint32_t accepted_at_repetition = 0, accepted_at_unseen = 0;
        uint32_t exploration_steps = 0;
    };

    Totals totals() const {
        Totals t;
        for (const auto &e : entries) {
            ++t.steps;
            t.offered += e.offered; t.executed += e.executed; t.accepted += e.accepted;
            t.rejected += e.rejected; t.discarded += e.discarded; t.unused += e.unused;
            t.committed += e.committed;
            t.draft_rows += e.draft_rows;
            t.reserved_draft_rows += e.reserved_draft_rows;
            t.verify_rows += e.verify_rows;
            t.host_probes += e.host_probes;
            if (e.position == Position::Unseen) {
                ++t.unseen_positions;
                t.accepted_at_unseen += e.accepted;
            } else {
                ++t.repetition_positions;
                t.accepted_at_repetition += e.accepted;
            }
            if (e.exploration) ++t.exploration_steps;
        }
        return t;
    }
};

// ---------------------------------------------------------------- config
struct Config {
    // Source binding. Caps come from the real configs, never from a guess.
    uint32_t vocab = kVocab;
    uint32_t history_limit = kSuffixLimitDefault;   // V suffix_limit
    uint32_t history_min_match = kSuffixMinDefault; // V suffix_min
    uint32_t history_strong_ctx = 12;               // V's own match cap in ngram_draft
    uint32_t history_probe_budget = 64;             // V's probe loop bound
    uint32_t mtp_max_k = kMtpBlock;                 // dspark_block_size
    uint32_t dspine2_max_k = kDspine2Block;         // dspine2 block_size
    uint32_t dspine2_hybrid_max_drafts = kDspine2HybridMaxDrafts;
    uint32_t dspine2_rows_per_slot = kDspine2RowsPerSlot;  // padded rows
    // Weights loaded. A source whose weights are absent can never be eligible.
    bool mtp_loaded = false;
    bool dspine2_loaded = false;
    bool dfly_loaded = false;
    // Batch geometry.
    uint32_t spec_batch_rows = kSpecBatchRows;
    uint32_t spec_max_drafts = kSpecMaxDrafts;
    // Candidate-only knobs.
    uint32_t unknown_probe_period = 8;   // steps between charged depth-1 probes
    uint32_t unknown_min_support = 4;    // outcomes before a source may scale
    uint32_t host_probe_budget = 4096;   // explicit bound V does not have
    // Corroboration only compares this deep. A continuation corroborated to
    // this depth by consensus is treated as corroborated to the full cap; the
    // bound keeps the host work finite and is charged like everything else.
    uint32_t history_corroborate_cap = 32;
    // Control knob. When true the estimator treats censored positions and
    // unoffered steps as rejections. Used only to prove the censoring rules
    // discriminate; never enabled in a reported run.
    bool naive_censoring = false;
    // Baseline-only knobs (V defaults).
    bool adaptive = true;
    uint32_t spec_max_active = kSpecMaxActiveDefault;
    uint32_t spec_multi_k = kSpecMultiKDefault;
};

// ---------------------------------------------------------------- step input
struct StepInput {
    uint32_t seq_id = 0;
    uint32_t step = 0;
    TokenId anchor = 0;        // last committed token, == past.at(end-1)
    uint32_t processed = 0;    // absolute position of the anchor row
    uint32_t emitted = 0;      // generated tokens so far
    uint32_t max_tokens = 0;   // 0 == unbounded
    Workload workload = Workload::Code;
    uint32_t out_remaining = 0;  // max_tokens - emitted, 0 == unbounded
    uint32_t ctx_remaining = 0;  // HM_CONTEXT_MAX - processed
    ProposalTrace trace_mtp;
    ProposalTrace trace_dspine2;
    // External seed, the V hm_engine_seed_drafts channel.
    bool has_seed = false;
    uint32_t seed_source_id = 0;
    std::vector<TokenId> seed_tokens;
    // Whole-batch budgets for this step.
    uint32_t draft_row_budget = 0;
    uint32_t verify_row_budget = 0;
};

// ---------------------------------------------------------------- policy
// Defined in a3_history.hpp; only the pointer type is needed here.
struct VerifiedPast;

// Both policies consume the identical StepInput vector and the identical
// verified past, so any difference in the ledger is a policy difference.
struct Policy {
    virtual ~Policy() = default;
    virtual const char *name() const = 0;
    virtual void reset() = 0;
    virtual std::vector<Decision> plan(const std::vector<StepInput> &in,
                                       const std::vector<const VerifiedPast *> &past) = 0;
    virtual void observe_decision(const Decision &d, const StepInput &si,
                                 const Outcome &o) = 0;
};

} // namespace a3
