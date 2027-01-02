// a3_candidate.hpp -- A3 causal proposal policy.
//
// Rules, in the order they are applied:
//   1. Eligibility. Each source carries a hard predicate bound to the real
//      configs. A source whose weights or trace are absent is never eligible
//      and is never charged.
//   2. Provenance. A history proposal is a verbatim copy of this sequence's
//      own verified past. An external seed is admissible only when every id is
//      proven to be such a copy; otherwise it is refused and the refusal is
//      recorded in the ledger.
//   3. Depth. The history depth is the longest continuation that no
//      independent past occurrence of the same context contradicts, further
//      capped by the measured conditional survival at depth.
//   4. Exploration. A source without enough evidence may only be offered at
//      depth one, at most once per probe period, and the probe is charged.
//   5. Selection. Highest expected accepted depth per charged row, in exact
//      integer arithmetic. Ties resolve by charge, then by source index, then
//      by sequence id, so the outcome never depends on request order or on a
//      rank's physical slot ids.
//   6. Charging. Every proposal is charged drafter rows, target rows and host
//      probes. A source that consumes no drafter rows reserves none.
#pragma once

#include "a3_history.hpp"

#include <array>
#include <cstring>
#include <map>

namespace a3 {

constexpr uint32_t kSurvivalDepth = 128;

struct SourceStat {
    uint32_t offers = 0;        // proposals offered
    uint32_t evidence = 0;      // proposals with at least one determined position
    uint32_t accepted = 0;
    uint32_t rejected = 0;
    uint32_t censored = 0;      // positions whose outcome was never determined
    uint32_t probe_clock = 0;
    // Conditional survival at depth d, over positions whose outcome was
    // determined. offered_at[d] excludes every censored position.
    std::array<uint32_t, kSurvivalDepth + 1> offered_at{};
    std::array<uint32_t, kSurvivalDepth + 1> survived_at{};
};

struct CandidateSeq {
    uint32_t seq_id = 0;
    uint32_t steps = 0;
    uint32_t unseen_positions = 0;
    uint32_t repetition_positions = 0;
    uint32_t refused_seeds = 0;
    SourceStat stat[kSourceCount][kWorkloadCount];

    SourceStat &at(Source s, Workload w) { return stat[unsigned(s)][unsigned(w)]; }
    const SourceStat &at(Source s, Workload w) const { return stat[unsigned(s)][unsigned(w)]; }
};

inline void append_u32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(uint8_t((v >> (8 * i)) & 0xffu));
}

// Canonical byte serialisation: fixed field order, little-endian uint32 only.
inline std::vector<uint8_t> serialize_state(const CandidateSeq &s) {
    std::vector<uint8_t> out;
    append_u32(out, s.seq_id);
    append_u32(out, s.steps);
    append_u32(out, s.unseen_positions);
    append_u32(out, s.repetition_positions);
    append_u32(out, s.refused_seeds);
    for (unsigned src = 0; src < kSourceCount; ++src)
        for (unsigned w = 0; w < kWorkloadCount; ++w) {
            const SourceStat &st = s.stat[src][w];
            append_u32(out, st.offers);
            append_u32(out, st.evidence);
            append_u32(out, st.accepted);
            append_u32(out, st.rejected);
            append_u32(out, st.censored);
            append_u32(out, st.probe_clock);
            for (uint32_t d = 0; d <= kSurvivalDepth; ++d) append_u32(out, st.offered_at[d]);
            for (uint32_t d = 0; d <= kSurvivalDepth; ++d) append_u32(out, st.survived_at[d]);
        }
    return out;
}

inline uint64_t fnv1a(const std::vector<uint8_t> &b) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t c : b) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

class CandidatePolicy final : public Policy {
public:
    explicit CandidatePolicy(Config cfg) : cfg_(cfg) {}

    const char *name() const override { return "a3_causal"; }
    void reset() override { seqs_.clear(); }

    std::vector<Decision> plan(const std::vector<StepInput> &in,
                               const std::vector<const VerifiedPast *> &past) override {
        std::vector<Decision> out(in.size());
        for (unsigned i = 0; i < in.size(); ++i) out[i] = evaluate(in[i], *past[i]);

        // Budget admission. Deterministic order: best score first, then the
        // lowest sequence id. Never depends on the request order.
        std::vector<unsigned> order(in.size());
        for (unsigned i = 0; i < in.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
            const Decision &x = out[a], &y = out[b];
            if (x.score != y.score) return x.score > y.score;
            return in[a].seq_id < in[b].seq_id;
        });
        uint32_t used_draft = 0, used_verify = 0;
        for (unsigned i : order) {
            Decision &d = out[i];
            if (!d.offer) continue;
            const uint32_t room_v = in[i].verify_row_budget > used_verify
                                        ? in[i].verify_row_budget - used_verify : 0u;
            const uint32_t room_d = in[i].draft_row_budget > used_draft
                                        ? in[i].draft_row_budget - used_draft : 0u;
            if (d.draft_rows > room_d) {
                d.offer = false;
                d.note += "dropped:draft_budget;";
            } else if (d.verify_rows > room_v) {
                // Shrink to the largest depth that fits. A padded DSpine2 slot
                // cannot shrink its drafter rows, so it is dropped instead.
                const uint32_t max_k = room_v > 0 ? room_v - 1u : 0u;
                if (d.source == Source::DSpine2 || !max_k) {
                    d.offer = false;
                    d.note += "dropped:verify_budget;";
                } else {
                    d.k = std::min(d.k, max_k);
                    d.tokens.resize(std::min<size_t>(d.tokens.size(), d.k));
                    d.verify_rows = d.k + 1u;
                    d.note += "shrunk:verify_budget;";
                    if (!d.k) { d.offer = false; d.verify_rows = 0; }
                }
            }
            if (!d.offer) { d.draft_rows = 0; d.verify_rows = 0; d.k = 0; continue; }
            used_draft += d.draft_rows;
            used_verify += d.verify_rows;
        }
        return out;
    }

    // The outcome carries no source or workload, so the harness routes the
    // decision that produced it alongside it.
    void observe_decision(const Decision &d, const StepInput &si, const Outcome &o) override {
        CandidateSeq &s = seq(si.seq_id);
        ++s.steps;
        if (d.position == Position::Unseen) ++s.unseen_positions;
        else ++s.repetition_positions;
        // The probe clock advances on every step for every eligible source, so
        // a source that was not offered still gets its next probe on schedule.
        // Advancing it only on offers would stall the schedule after the first
        // probe and freeze the source at depth one forever.
        for (Source src : {Source::History, Source::NativeMtp, Source::DSpine2})
            if (d.eligible[unsigned(src)]) ++s.at(src, si.workload).probe_clock;
        if (!d.offer) {
            if (d.prov == Prov::Unverified) ++s.refused_seeds;
            if (cfg_.naive_censoring) {
                // Control only: an unoffered step is booked as a rejection of
                // every eligible source. The real rule never does this.
                for (Source src : {Source::History, Source::NativeMtp, Source::DSpine2}) {
                    if (!d.eligible[unsigned(src)]) continue;
                    SourceStat &st = s.at(src, si.workload);
                    ++st.offers; ++st.evidence; ++st.rejected;
                    ++st.offered_at[1];
                }
            }
            return;
        }
        SourceStat &st = s.at(d.source, si.workload);
        ++st.offers;
        st.censored += o.discarded + o.unused;
        st.accepted += o.accepted;
        st.rejected += o.rejected;
        // Determined positions are exactly accepted + rejected. A censored
        // position enters neither numerator nor denominator. The control knob
        // widens this to every executed position, which is the mistake.
        const uint32_t determined =
            cfg_.naive_censoring ? o.executed : (o.accepted + o.rejected);
        if (determined) ++st.evidence;
        const uint32_t hi = std::min(determined, kSurvivalDepth);
        for (uint32_t dd = 1; dd <= hi; ++dd) {
            ++st.offered_at[dd];
            if (dd <= o.accepted) ++st.survived_at[dd];
        }
    }

    CandidateSeq &seq(uint32_t id) {
        auto it = seqs_.find(id);
        if (it == seqs_.end()) it = seqs_.emplace(id, CandidateSeq{}).first;
        it->second.seq_id = id;
        return it->second;
    }

    const CandidateSeq *find(uint32_t id) const {
        auto it = seqs_.find(id);
        return it == seqs_.end() ? nullptr : &it->second;
    }

    uint64_t state_hash() const {
        std::vector<uint8_t> all;
        for (const auto &kv : seqs_) {
            auto b = serialize_state(kv.second);
            all.insert(all.end(), b.begin(), b.end());
        }
        return fnv1a(all);
    }

private:
    static uint32_t expected_accept_fp(const SourceStat &st, uint32_t k) {
        uint64_t acc = 0;
        for (uint32_t d = 1; d <= k && d <= kSurvivalDepth; ++d) {
            if (!st.offered_at[d]) continue;
            acc += (uint64_t(st.survived_at[d]) << 16) / st.offered_at[d];
        }
        return uint32_t(std::min<uint64_t>(acc, 0xffffffffu));
    }

    // Deepest depth whose conditional survival clears one quarter, in integers.
    uint32_t survival_depth(const SourceStat &st, uint32_t cap) const {
        uint32_t best = 0;
        for (uint32_t d = 1; d <= cap && d <= kSurvivalDepth; ++d) {
            if (!st.offered_at[d]) break;
            if (uint64_t(st.survived_at[d]) * 100u >= uint64_t(st.offered_at[d]) * 25u) best = d;
            else break;
        }
        return best;
    }

    uint32_t score_of(const SourceStat &st, uint32_t k, uint32_t charge) const {
        if (st.evidence < cfg_.unknown_min_support) return 0u;
        const uint32_t e = expected_accept_fp(st, k);
        const uint32_t c = charge ? charge : 1u;
        return uint32_t(std::min<uint64_t>((uint64_t(e) * 1024u) / c, 0xffffffffu));
    }

    Decision evaluate(const StepInput &si, const VerifiedPast &past) {
        Decision d;
        CandidateSeq &s = seq(si.seq_id);
        uint64_t probes = 0;

        const uint32_t out_rem =
            si.max_tokens ? std::min(si.out_remaining, kSpecMaxRows) : kSpecMaxRows;
        const uint32_t rows_room =
            std::min({si.ctx_remaining, out_rem, kSpecMaxRows, cfg_.spec_max_drafts + 1u});
        const uint32_t draft_room = rows_room > 0 ? rows_room - 1u : 0u;

        // ---- eligibility, bound to the real configs
        d.eligible[unsigned(Source::History)] =
            cfg_.history_limit != 0 && past.indexed() &&
            past.end - past.begin >= cfg_.history_min_match + 6u && draft_room > 0;
        // V runs exactly one trained drafter and DSpine2 takes precedence, as
        // in run_drafts (spec.cpp:1449). DFly is present in V and deliberately
        // unbound here, so it is never eligible even when its weights load.
        d.eligible[unsigned(Source::NativeMtp)] =
            cfg_.mtp_loaded && !cfg_.dspine2_loaded && si.trace_mtp.present && draft_room > 0;
        d.eligible[unsigned(Source::DSpine2)] =
            cfg_.dspine2_loaded && si.trace_dspine2.present && draft_room > 0;
        d.eligible[unsigned(Source::Dfly)] = false;

        // ---- external seed: provenance first, corroboration second
        std::vector<Candidate> seed_cands;
        uint32_t seed_off = 0;
        bool seed_verified = false;
        if (si.has_seed) {
            seed_verified = verify_seed_provenance(past, si.seed_tokens, cfg_, &seed_off,
                                                   &seed_cands, &probes);
            if (!seed_verified) {
                d.prov = Prov::Unverified;
                d.position = Position::Unseen;
                d.note += "seed_refused:provenance;";
                d.host_probes = uint32_t(probes);
                return d;
            }
        }

        // ---- history proposal
        if (d.eligible[unsigned(Source::History)]) {
            HistoryProposal hp = propose_uncontradicted(past, cfg_, draft_room, &probes);
            if (seed_verified) {
                const uint32_t cap = std::min({cfg_.history_limit, draft_room,
                                               uint32_t(si.seed_tokens.size())});
                const Corroboration sc = corroborate_offset(
                    past, seed_cands, seed_off, cap, cfg_.history_corroborate_cap, &probes);
                const uint32_t sk = std::min(sc.depth, cap);
                if (!sk) {
                    d.note += "seed_refused:contradicted;";
                } else if (!hp.offer || sk > hp.k) {
                    hp.offer = true;
                    hp.k = sk;
                    hp.source = seed_off;
                    hp.tokens.assign(si.seed_tokens.begin(), si.seed_tokens.begin() + sk);
                    hp.witnesses = sc.witnesses;
                    hp.contradicting = sc.contradicting;
                    hp.ctx_match = 0;
                    hp.unique_context = false;
                }
            }
            if (hp.offer) {
                const SourceStat &st = s.at(Source::History, si.workload);
                uint32_t k = hp.k;
                if (st.evidence >= cfg_.unknown_min_support) k = std::min(k, survival_depth(st, k));
                if (k) {
                    d.offer = true;
                    d.source = Source::History;
                    d.k = k;
                    d.tokens.assign(hp.tokens.begin(), hp.tokens.begin() + k);
                    d.prov = Prov::VerifiedPastCopy;
                    d.prov_offset = hp.source;
                    d.position = Position::Repetition;
                    d.ctx_match = hp.ctx_match;
                    d.witnesses = hp.witnesses;
                    d.contradicting = hp.contradicting;
                    d.draft_rows = 0;               // consumes no drafter rows
                    d.verify_rows = k + 1u;
                    d.host_probes = uint32_t(probes);
                    d.score = score_of(st, k, d.verify_rows + d.host_probes);
                    return d;
                }
            }
        }
        d.position = Position::Unseen;
        d.host_probes = uint32_t(probes);

        // ---- trained proposal
        Source tr = Source::None;
        const ProposalTrace *trace = nullptr;
        uint32_t src_max = 0;
        if (d.eligible[unsigned(Source::DSpine2)]) {
            tr = Source::DSpine2; trace = &si.trace_dspine2; src_max = cfg_.dspine2_max_k;
        } else if (d.eligible[unsigned(Source::NativeMtp)]) {
            tr = Source::NativeMtp; trace = &si.trace_mtp; src_max = cfg_.mtp_max_k;
        }
        if (tr == Source::None || !trace || trace->tokens.empty()) return d;

        const SourceStat &st = s.at(tr, si.workload);
        const uint32_t cap = std::min({src_max, draft_room, uint32_t(trace->tokens.size())});
        if (!cap) return d;
        uint32_t k = 0;
        if (st.evidence < cfg_.unknown_min_support) {
            // Exploration: depth one only, rate limited, fully charged.
            if (st.probe_clock % cfg_.unknown_probe_period == 0u) {
                k = 1u;
                d.exploration = true;
            }
        } else {
            k = survival_depth(st, cap);
        }
        if (!k) return d;
        d.offer = true;
        d.source = tr;
        d.k = k;
        d.tokens.assign(trace->tokens.begin(), trace->tokens.begin() + k);
        d.prov = Prov::DeclaredTrace;
        d.prov_source_id = trace->source_id;
        d.draft_rows = tr == Source::DSpine2 ? cfg_.dspine2_rows_per_slot : k;
        d.verify_rows = k + 1u;
        d.score = score_of(st, k, d.draft_rows + d.verify_rows);
        return d;
    }

    Config cfg_;
    std::map<uint32_t, CandidateSeq> seqs_;
};

} // namespace a3
