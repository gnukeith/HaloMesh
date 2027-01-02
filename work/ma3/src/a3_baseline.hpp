// a3_baseline.hpp -- exact transcription of V's shipped proposal policy.
//
// Sources: spec.cpp plan_drafts (1128), allocate_drafts (1096), pack_drafts
// (1119), apply_external_seed (1078), ngram_draft (976);
// runtime_internal.hpp SeqState::observe (636), draft_cap (657), backed_off
// (631), DraftQuota (715); spec.cpp spec_verify_plan (202);
// engine.cpp batch_draft_counts (1690) and step_plan_build (1867).
//
// The transcription keeps V's defects on purpose: they are the subject.
#pragma once

#include "a3_history.hpp"

#include <map>

namespace a3 {

// HM_CONTEXT_MAX: kPageTableStride (8192) * HM_PAGE_TOKENS (128) = 1048576,
// matching text_config.max_position_embeddings.
constexpr uint32_t kContextMax = 1048576u;

struct BaselineSeq {
    uint32_t seq_id = 0;
    // runtime_internal.hpp:611-635 defaults
    float ema_accept = 3.f;
    uint16_t reject_streak = 0;
    uint16_t backoff_steps = 0;
    bool suffix_hit = false;
    bool pending_q_deterministic = false;
    uint32_t pending_draft_count = 0;
    uint32_t external_source = 0;
    uint64_t offer_step = 0;
    uint32_t offer_anchor = 0, offer_count = 0;
    bool finished = false;
    bool spec_enabled = true;
    uint32_t processed = 0, emitted = 0, max_tokens = 0;
    std::vector<TokenId> pending_drafts;

    bool backed_off() const {                     // runtime_internal.hpp:631
        return reject_streak >= kDraftBackoffRejects ||
               (reject_streak && ema_accept < kDraftBackoffEma);
    }

    void observe(unsigned rows, unsigned emitted_rows) {   // runtime_internal.hpp:636
        if (rows <= 1) {
            if (backed_off() && backoff_steps < UINT16_MAX) ++backoff_steps;
            return;
        }
        const bool accepted_any = emitted_rows > 1;
        if (accepted_any) {
            reject_streak = 0;
            backoff_steps = 0;
        } else {
            if (reject_streak < UINT16_MAX) ++reject_streak;
            backoff_steps = 0;
        }
        // One-draft perfect acceptance is censored at two.
        if (rows == 2 && emitted_rows == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f * (float(emitted_rows) - ema_accept);
        if (accepted_any && ema_accept < kDraftBackoffEma) ema_accept = kDraftBackoffEma;
    }

    uint32_t draft_cap(unsigned active, bool adaptive, unsigned max_active,
                       unsigned multi_k) const {          // runtime_internal.hpp:657
        if (!adaptive || active <= 1) return kSpecMaxDrafts;
        const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;
        if (suffix_hit) {
            if (backed_off()) return probe_due ? 1u : 0u;
            return active <= max_active ? kSpecMaxDrafts : 16u;
        }
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);
        if (!limit) return 0u;
        if (backed_off()) return probe_due ? 1u : 0u;
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }

    uint32_t available_drafts() const {            // runtime_internal.hpp:686
        return offer_count ? offer_count : pending_draft_count;
    }
};

struct DraftQuota {                                // runtime_internal.hpp:715
    unsigned limit = 0, granted = 0;
    float weight = 1.f;
    DraftQuota() = default;
    DraftQuota(const BaselineSeq &s, unsigned k, bool adaptive) : limit(k) {
        if (adaptive) weight = std::max(1.f, s.suffix_hit ? float(k) : s.ema_accept);
    }
};

// spec.cpp:1096. Ties keep plan order because the comparison is strict.
inline void allocate_drafts(std::vector<DraftQuota> &slots, unsigned budget) {
    unsigned demand = 0;
    for (auto &s : slots) demand += s.limit;
    if (demand <= budget) {
        for (auto &s : slots) s.granted = s.limit;
        return;
    }
    for (auto &s : slots) {
        s.granted = s.limit && budget;
        budget -= s.granted;
    }
    while (budget) {
        DraftQuota *best = nullptr;
        for (auto &s : slots) {
            if (s.granted == s.limit) continue;
            if (!best || s.weight * (1 + best->granted) > best->weight * (1 + s.granted))
                best = &s;
        }
        if (!best) break;
        ++best->granted;
        --budget;
    }
}

// spec.cpp:202
struct VerifyPlan {
    uint32_t rows = 0, drafts = 0;
};
inline VerifyPlan spec_verify_plan(uint32_t available, uint32_t start_pos, uint32_t emitted,
                                   uint32_t max_tokens) {
    VerifyPlan out;
    const uint32_t K = std::min<uint32_t>(available, kSpecMaxDrafts);
    const uint32_t out_rem =
        max_tokens == 0 ? kSpecMaxRows : (emitted < max_tokens ? max_tokens - emitted : 0u);
    const uint32_t ctx_rem =
        start_pos < kContextMax ? kContextMax - start_pos : 0u;
    const uint32_t V = std::min<uint32_t>({K + 1u, kSpecMaxRows, ctx_rem, out_rem});
    out.rows = V;
    out.drafts = V > 0 ? V - 1u : 0u;
    return out;
}

class BaselinePolicy final : public Policy {
public:
    explicit BaselinePolicy(Config cfg) : cfg_(cfg) {}

    const char *name() const override { return "v8_shipped"; }
    void reset() override { seqs_.clear(); }

    std::vector<Decision> plan(const std::vector<StepInput> &in,
                               const std::vector<const VerifiedPast *> &past) override {
        const unsigned active = unsigned(in.size());
        std::vector<Decision> out(in.size());
        std::vector<DraftQuota> quotas(in.size());
        std::vector<uint64_t> probes(in.size(), 0);

        for (unsigned i = 0; i < in.size(); ++i) {
            const StepInput &si = in[i];
            BaselineSeq &s = seq(si.seq_id);
            s.seq_id = si.seq_id;
            s.spec_enabled = true;
            s.processed = si.processed;
            s.emitted = si.emitted;
            s.max_tokens = si.max_tokens;
            Decision &d = out[i];
            d.eligible[0] = cfg_.history_limit != 0 && past[i]->indexed();

            // plan_drafts prologue (spec.cpp:1140).
            s.offer_step = 0; s.offer_anchor = 0; s.offer_count = 0;
            s.pending_draft_count = 0;
            s.pending_q_deterministic = s.suffix_hit = false;

            if (s.finished || s.processed >= kContextMax - 1u) continue;
            uint32_t remaining = kContextMax - s.processed - 1u;
            if (s.max_tokens) {
                if (s.emitted >= s.max_tokens) continue;
                remaining = std::min(remaining, s.max_tokens - s.emitted - 1u);
            }
            if (!remaining) continue;

            if (cfg_.history_limit) {
                // spec.cpp:1157 -- an external seed bypasses the quota entirely.
                if (si.has_seed) {
                    const uint32_t lim = std::min(cfg_.history_limit, remaining);
                    s.external_source = si.seed_source_id;
                    s.pending_draft_count = std::min(lim, uint32_t(si.seed_tokens.size()));
                    s.pending_drafts.assign(si.seed_tokens.begin(),
                                            si.seed_tokens.begin() + s.pending_draft_count);
                    s.pending_q_deterministic = s.suffix_hit = true;
                    d.eligible[0] = true;
                    continue;                       // no quota: D1
                }
                s.pending_drafts.assign(cfg_.history_limit, 0u);
                uint32_t source = 0, best = 0;
                const uint32_t n = ngram_draft_v(*past[i], s.pending_drafts.data(),
                                                 cfg_.history_limit, cfg_.history_min_match,
                                                 cfg_.spec_max_drafts, &source, &best,
                                                 &probes[i]);
                if (n >= 6 || (n >= 4 && s.ema_accept < float(n))) {
                    s.pending_q_deterministic = s.suffix_hit = true;
                    const uint32_t cap = s.draft_cap(active, cfg_.adaptive, cfg_.spec_max_active,
                                                     cfg_.spec_multi_k);
                    s.pending_draft_count = std::min({n, remaining, cap});
                    if (!s.pending_draft_count) {
                        s.pending_q_deterministic = s.suffix_hit = false;
                        continue;
                    }
                    quotas[i] = DraftQuota(s, s.pending_draft_count, cfg_.adaptive);
                    d.ctx_match = best;
                    d.prov_offset = source;
                    continue;
                }
            }

            // Trained drafter (spec.cpp:1183). Only one of the two bound
            // sources is modelled here; DFly exists in V but is out of scope.
            uint32_t src_max = 0;
            if (cfg_.dspine2_loaded) src_max = cfg_.dspine2_max_k;
            else if (cfg_.mtp_loaded) src_max = cfg_.mtp_max_k;
            if (!src_max) continue;
            const uint32_t k = std::min({remaining,
                                         s.draft_cap(active, cfg_.adaptive, cfg_.spec_max_active,
                                                     cfg_.spec_multi_k),
                                         src_max});
            if (!k) continue;
            quotas[i] = DraftQuota(s, k, cfg_.adaptive);
        }

        // Draft-side allocation (spec.cpp:1200). Note the budget formula.
        const uint32_t draft_budget =
            cfg_.spec_batch_rows - std::max(active, unsigned(in.size()));
        allocate_drafts(quotas, draft_budget);

        // pack_drafts skips every suffix_hit slot (spec.cpp:1123): the reserved
        // rows are withheld and never consumed. That is D2/D3.
        uint32_t packed_rows = 0;
        for (unsigned i = 0; i < in.size(); ++i) {
            Decision &d = out[i];
            BaselineSeq &s = seq(in[i].seq_id);
            d.reserved_draft_rows = quotas[i].granted;
            if (!quotas[i].granted || s.suffix_hit) continue;
            packed_rows += quotas[i].granted;
        }

        // Deferred offer path (spec.cpp:1204).
        for (unsigned i = 0; i < in.size(); ++i) {
            BaselineSeq &s = seq(in[i].seq_id);
            const uint32_t k = quotas[i].granted;
            if (!k || s.suffix_hit) continue;
            s.offer_step = in[i].step;
            s.offer_anchor = in[i].anchor;
            s.offer_count = k;
        }

        // Verify-side sizing (engine.cpp:1690 batch_draft_counts). With two or
        // more slots V allocates the remaining batch jointly, in plan order,
        // so the result depends on the order the requests arrived in.
        std::vector<uint32_t> counts(in.size(), 0u);
        std::vector<DraftQuota> q2(in.size());
        bool any_drafts = false, sized = true;
        if (in.size() >= 2) {
            for (unsigned i = 0; i < in.size(); ++i) {
                BaselineSeq &s = seq(in[i].seq_id);
                const uint32_t avail = s.available_drafts();
                if (!avail) continue;
                const uint32_t count = std::min(avail,
                                                s.draft_cap(active, cfg_.adaptive,
                                                            cfg_.spec_max_active,
                                                            cfg_.spec_multi_k));
                const VerifyPlan vp =
                    spec_verify_plan(count, s.processed, s.emitted, s.max_tokens);
                if (!vp.rows) { sized = false; break; }
                q2[i] = DraftQuota(s, vp.drafts, cfg_.adaptive);
                counts[i] = 1u;
                any_drafts |= vp.drafts != 0u;
            }
            if (sized && any_drafts && active < cfg_.spec_batch_rows)
                allocate_drafts(q2, cfg_.spec_batch_rows - active);
            else
                sized = false;
        }
        for (unsigned i = 0; i < in.size(); ++i) {
            Decision &d = out[i];
            BaselineSeq &s = seq(in[i].seq_id);
            const uint32_t avail = s.available_drafts();
            if (!avail) continue;
            uint32_t rows;
            if (in.size() >= 2) {
                if (!sized) continue;
                rows = counts[i] + q2[i].granted;
            } else {
                rows = spec_verify_plan(avail, s.processed, s.emitted, s.max_tokens).rows;
            }
            if (!rows) continue;

            // Materialise the proposal the harness will verify.
            if (s.suffix_hit) {
                d.source = Source::History;
                d.prov = in[i].has_seed ? Prov::DeclaredTrace : Prov::VerifiedPastCopy;
                d.prov_source_id = s.external_source;
                d.k = rows - 1u;
                d.tokens.assign(s.pending_drafts.begin(),
                                s.pending_drafts.begin() + std::min<uint32_t>(d.k,
                                    uint32_t(s.pending_drafts.size())));
                d.position = Position::Repetition;
                d.draft_rows = 0;              // pack_drafts skipped this slot
            } else {
                const bool mtp = !cfg_.dspine2_loaded;
                const ProposalTrace &tr = mtp ? in[i].trace_mtp : in[i].trace_dspine2;
                d.source = mtp ? Source::NativeMtp : Source::DSpine2;
                d.prov = Prov::DeclaredTrace;
                d.prov_source_id = tr.source_id;
                d.k = rows - 1u;
                d.tokens.assign(tr.tokens.begin(),
                                tr.tokens.begin() + std::min<uint32_t>(d.k,
                                    uint32_t(tr.tokens.size())));
                d.draft_rows = mtp ? d.k : cfg_.dspine2_rows_per_slot;  // DSpine2 pads
            }
            d.offer = d.k > 0;
            d.verify_rows = rows;
            d.host_probes = 0;   // V keeps no probe ledger
        }

        // V keeps no probe ledger; this attributes the measured work so the
        // comparison is not silently free.
        for (unsigned i = 0; i < in.size(); ++i) out[i].host_probes = uint32_t(probes[i]);
        (void)packed_rows;
        return out;
    }

    void observe_decision(const Decision &, const StepInput &si, const Outcome &o) override {
        BaselineSeq &s = seq(si.seq_id);
        // forward.cpp:3293 -- rows is the plan's row count, emitted is the
        // committed row count.
        const uint32_t rows = o.executed + 1u;
        s.observe(rows, o.committed);
        s.processed += o.committed;
        s.emitted += o.committed;
        if (o.finished) s.finished = true;
        s.pending_draft_count = 0;
        s.offer_count = 0;
        s.suffix_hit = false;
        s.pending_q_deterministic = false;
        s.external_source = 0;
    }

    BaselineSeq &seq(uint32_t id) {
        auto it = seqs_.find(id);
        if (it == seqs_.end()) it = seqs_.emplace(id, BaselineSeq{}).first;
        return it->second;
    }

private:
    Config cfg_;
    std::map<uint32_t, BaselineSeq> seqs_;
};

} // namespace a3
