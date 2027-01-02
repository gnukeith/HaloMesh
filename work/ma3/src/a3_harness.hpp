// a3_harness.hpp -- the frozen step loop.
//
// Causal boundary, enforced structurally: the policy receives the verified
// past and the declared traces, and nothing else. The target stream lives in
// this file and is never passed to a policy. The only channel back into a
// policy is the Outcome of a step that has already been verified.
#pragma once

#include "a3_baseline.hpp"
#include "a3_candidate.hpp"
#include "a3_fixtures.hpp"

#include <functional>
#include <string>

namespace a3 {

enum class TraceMode : uint8_t { None = 0, SyntheticPastCopy = 1, SyntheticFutureLeak = 2 };
enum class SeedMode : uint8_t { None = 0, PastCopy = 1, FutureLeak = 2 };

struct SeqFixture {
    uint32_t seq_id = 0;
    Workload workload = Workload::Code;
    std::vector<TokenId> stream;   // prompt followed by the target continuation
    uint32_t prompt_len = 0;
    uint32_t max_tokens = 0;       // 0 == unbounded
    uint32_t ctx_limit = kContextMax;
    TraceMode mtp_mode = TraceMode::None;
    TraceMode dspine2_mode = TraceMode::None;
    SeedMode seed_mode = SeedMode::None;
    uint32_t seed_len = 8;
    uint32_t seed_every = 1;
};

struct RunOptions {
    uint32_t step_cap = 8192;
    bool eos_enabled = true;
};

struct SeqRun {
    std::vector<TokenId> committed;   // generated tokens only
    uint32_t steps = 0;
    bool finished = false;
    bool truncated = false;           // stopped by the step cap
};

struct RunResult {
    Ledger ledger;
    std::vector<SeqRun> seqs;
    std::vector<std::vector<Decision>> decisions;   // per step, per sequence
    std::vector<std::vector<StepInput>> inputs;     // per step, per sequence
    uint64_t state_hash = 0;
};

// spec.cpp:1664 greedy_commit_count, with limit == rows.
inline uint32_t greedy_commit_count(const TokenId *target, const TokenId *drafts, uint32_t rows,
                                    bool eos, TokenId eos_id) {
    for (uint32_t r = 0; r < rows; ++r)
        if ((eos && target[r] == eos_id) || (r + 1 < rows && target[r] != drafts[r])) return r + 1;
    return rows;
}

inline RunResult run(Policy &policy, const std::vector<SeqFixture> &fx, const Config &cfg,
                     const RunOptions &opt) {
    RunResult res;
    const uint32_t n = uint32_t(fx.size());
    res.seqs.resize(n);
    std::vector<VerifiedPast> past(n);
    std::vector<uint32_t> gen(n, 0);        // generated tokens committed
    std::vector<bool> done(n, false);

    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < fx[i].prompt_len; ++j)
            past[i].append(fx[i].stream[j], cfg.history_limit != 0);
    }

    for (uint32_t step = 1; step <= opt.step_cap; ++step) {
        uint32_t active = 0;
        for (uint32_t i = 0; i < n; ++i) if (!done[i]) ++active;
        if (!active) break;

        std::vector<StepInput> in;
        std::vector<uint32_t> idx;
        std::vector<const VerifiedPast *> pp;
        for (uint32_t i = 0; i < n; ++i) {
            if (done[i]) continue;
            const SeqFixture &f = fx[i];
            StepInput si;
            si.seq_id = f.seq_id;
            si.step = step;
            si.anchor = past[i].at(past[i].end - 1u);
            si.processed = past[i].end - 1u;
            si.emitted = gen[i];
            si.max_tokens = f.max_tokens;
            si.workload = f.workload;
            si.out_remaining = f.max_tokens ? f.max_tokens - gen[i] : 0u;
            si.ctx_remaining = f.ctx_limit > si.processed ? f.ctx_limit - si.processed : 0u;
            si.draft_row_budget = cfg.spec_batch_rows - std::max(active, uint32_t(1));
            si.verify_row_budget = cfg.spec_batch_rows;   // total target rows

            const uint32_t gen_base = f.prompt_len + gen[i];
            if (f.mtp_mode == TraceMode::SyntheticPastCopy && past[i].end > 128) {
                const uint32_t off = past[i].end - 65u;
                si.trace_mtp.present = true;
                si.trace_mtp.synthetic = true;
                si.trace_mtp.source_id = kDraftSourceTemplate;
                for (uint32_t j = 0; j < cfg.mtp_max_k && off + j < past[i].end; ++j)
                    si.trace_mtp.tokens.push_back(past[i].at(off + j));
            } else if (f.mtp_mode == TraceMode::SyntheticFutureLeak) {
                si.trace_mtp.present = true;
                si.trace_mtp.synthetic = true;
                si.trace_mtp.declares_future = true;
                si.trace_mtp.source_id = kDraftSourceTemplate;
                for (uint32_t j = 0; j < cfg.mtp_max_k && gen_base + j < f.stream.size(); ++j)
                    si.trace_mtp.tokens.push_back(f.stream[gen_base + j]);
            }
            if (f.dspine2_mode == TraceMode::SyntheticPastCopy && past[i].end > 128) {
                const uint32_t off = past[i].end - 65u;
                si.trace_dspine2.present = true;
                si.trace_dspine2.synthetic = true;
                si.trace_dspine2.source_id = kDraftSourceTemplate;
                for (uint32_t j = 0; j < cfg.dspine2_max_k && off + j < past[i].end; ++j)
                    si.trace_dspine2.tokens.push_back(past[i].at(off + j));
            } else if (f.dspine2_mode == TraceMode::SyntheticFutureLeak) {
                si.trace_dspine2.present = true;
                si.trace_dspine2.synthetic = true;
                si.trace_dspine2.declares_future = true;
                si.trace_dspine2.source_id = kDraftSourceTemplate;
                for (uint32_t j = 0; j < cfg.dspine2_max_k && gen_base + j < f.stream.size(); ++j)
                    si.trace_dspine2.tokens.push_back(f.stream[gen_base + j]);
            }

            if (f.seed_mode != SeedMode::None && (step % f.seed_every) == 0u) {
                si.has_seed = true;
                si.seed_source_id = kDraftSourceTemplate;
                if (f.seed_mode == SeedMode::PastCopy && past[i].end > 128) {
                    const uint32_t off = past[i].end - 65u;
                    for (uint32_t j = 0; j < f.seed_len && off + j < past[i].end; ++j)
                        si.seed_tokens.push_back(past[i].at(off + j));
                } else if (f.seed_mode == SeedMode::FutureLeak) {
                    for (uint32_t j = 0; j < f.seed_len && gen_base + j < f.stream.size(); ++j)
                        si.seed_tokens.push_back(f.stream[gen_base + j]);
                }
            }
            in.push_back(si);
            idx.push_back(i);
            pp.push_back(&past[i]);
        }

        std::vector<Decision> dec = policy.plan(in, pp);
        res.decisions.push_back(dec);
        res.inputs.push_back(in);

        for (uint32_t t = 0; t < in.size(); ++t) {
            const uint32_t i = idx[t];
            const SeqFixture &f = fx[i];
            const Decision &d = dec[t];
            const uint32_t gen_base = f.prompt_len + gen[i];

            const uint32_t out_rem = f.max_tokens
                                         ? std::min(f.max_tokens - gen[i], kSpecMaxRows)
                                         : kSpecMaxRows;
            const uint32_t ctx_rem = f.ctx_limit > in[t].processed
                                         ? f.ctx_limit - in[t].processed : 0u;
            const uint32_t rows = std::min({d.k + 1u, kSpecMaxRows, ctx_rem, out_rem});
            const uint32_t executed = rows > 0 ? rows - 1u : 0u;
            const uint32_t discarded = d.k > executed ? d.k - executed : 0u;

            std::vector<TokenId> tgt(rows ? rows : 1u, 0u);
            uint32_t avail = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                if (gen_base + r >= f.stream.size()) break;
                tgt[r] = f.stream[gen_base + r];
                ++avail;
            }
            if (!avail) { done[i] = true; res.seqs[i].finished = true; continue; }

            const uint32_t committed_rows =
                greedy_commit_count(tgt.data(), d.tokens.data(), avail, opt.eos_enabled, kEosId);
            const uint32_t accepted = std::min(committed_rows > 0 ? committed_rows - 1u : 0u, executed);
            const uint32_t rejected = (committed_rows - 1u < executed) ? 1u : 0u;
            const uint32_t unused = executed - accepted - rejected;

            Outcome o;
            o.offered = d.k;
            o.executed = executed;
            o.accepted = accepted;
            o.rejected = rejected;
            o.discarded = discarded;
            o.unused = unused;
            o.committed = committed_rows;
            o.finished = false;
            if (opt.eos_enabled && committed_rows > 0 &&
                tgt[committed_rows - 1u] == kEosId)
                o.finished = true;
            if (f.max_tokens && gen[i] + committed_rows >= f.max_tokens) o.finished = true;
            if (gen_base + committed_rows >= f.stream.size()) o.finished = true;

            for (uint32_t r = 0; r < committed_rows; ++r) {
                past[i].append(tgt[r], cfg.history_limit != 0);
                res.seqs[i].committed.push_back(tgt[r]);
            }
            gen[i] += committed_rows;
            ++res.seqs[i].steps;

            LedgerEntry e;
            e.seq_id = f.seq_id;
            e.step = step;
            e.source = d.source;
            e.position = d.position;
            e.prov = d.prov;
            e.exploration = d.exploration;
            e.ctx_match = d.ctx_match;
            e.witnesses = d.witnesses;
            e.contradicting = d.contradicting;
            e.offered = o.offered;
            e.executed = o.executed;
            e.accepted = o.accepted;
            e.rejected = o.rejected;
            e.discarded = o.discarded;
            e.unused = o.unused;
            e.committed = o.committed;
            e.draft_rows = d.draft_rows;          // spent even when discarded
            e.reserved_draft_rows = d.reserved_draft_rows;
            e.verify_rows = executed + 1u;        // actual target rows
            e.host_probes = d.host_probes;
            res.ledger.entries.push_back(e);

            policy.observe_decision(d, in[t], o);
            if (o.finished) { done[i] = true; res.seqs[i].finished = true; }
        }
    }

    for (uint32_t i = 0; i < n; ++i)
        if (!done[i]) res.seqs[i].truncated = true;

    if (auto *cand = dynamic_cast<CandidatePolicy *>(&policy)) res.state_hash = cand->state_hash();
    return res;
}

} // namespace a3
