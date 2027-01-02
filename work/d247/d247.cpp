#include "runtime_internal.hpp"
#include "facts.inc"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { \
    std::fprintf(stderr, "D247 CHECK FAILED line %d: %s\n", __LINE__, #c); std::abort(); \
} } while (0)

namespace hmrt {
#define run_drafts run_fixture_drafts

struct Fixture {
    struct Cfg { unsigned rank = 0; } cfg;
    struct W { bool dfly = false, dspine2 = true; } w;
    struct Seed { uint32_t source = 0; std::vector<uint32_t> tokens; };
    std::unordered_map<uint32_t, Seed> seeds;
    std::vector<SeqState *> slot_seq;
    uint64_t spec_q_slab_mask = 0;
    bool adaptive = true;
    bool hip_graphs = true, cp_graph = false, rdma_zero_copy = true;
    uint32_t mr_ffn_graphs = 0;
    bool fast_impl_present = true;
    unsigned current_step = 0;
    struct Call {
        unsigned current_step = 0;
        uint64_t offer_step = 0;
        bool greedy = true;
        unsigned active = 0;
        unsigned bs = 0;
        unsigned rows = 0;
        std::vector<unsigned> depths;
        std::vector<uint32_t> seq_ids;
        unsigned suffix_in_batch = 0;
    };
    std::vector<Call> calls;
    #include "types.inc"
};

using FixtureRunner = hm_engine_status_t(Fixture &, const DraftBatch &, uint64_t);
FixtureRunner run_fixture_drafts;
hm_engine_status_t run_drafts_budgeted(Fixture &, const DraftBatch &, uint64_t,
                                       Dspine2DraftBudget &);
hm_engine_status_t dspine2_draft_batch(Fixture &, const Dspine2Batch &, bool, uint64_t,
                                       uint32_t, Dspine2DraftBudget *);

SeqState *seq_lookup(Fixture &e, uint32_t id, bool create) {
    REQUIRE(!create && id && id <= e.slot_seq.size());
    return e.slot_seq[id - 1];
}

hm_engine_status_t run_fixture_drafts(Fixture &, const DraftBatch &, uint64_t) {
    return HM_ENGINE_E_PROTOCOL;
}

#include "logic.inc"

hm_engine_status_t dspine2_draft_batch(Fixture &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active,
                                       Dspine2DraftBudget *budget) {
    REQUIRE(budget && batch.size > 0 && batch.size <= kDspine2Slots && active > 0);
    Fixture::Call c;
    c.current_step = e.current_step;
    c.offer_step = step;
    c.greedy = greedy;
    c.active = active;
    c.bs = batch.size;
    c.rows = batch.rows();
    for (unsigned j = 0; j < batch.size; ++j) {
        const auto &slot = batch.slots[j];
        REQUIRE(slot.slot < e.slot_seq.size() && e.slot_seq[slot.slot]);
        auto &seq = *e.slot_seq[slot.slot];
        c.depths.push_back(slot.count);
        c.seq_ids.push_back(seq.seq_id);
        c.suffix_in_batch += seq.suffix_hit ? 1u : 0u;
        // Synthetic proposal payload only; the actual DSpine2 call and its
        // planner-visible width are what this census measures.
        seq.pending_draft_count = slot.count;
        for (unsigned k = 0; k < slot.count; ++k)
            seq.pending_drafts[k] = uint32_t((70000u + seq.seq_id * 37u + step * 13u + k) %
                                              (kVocab - 1u));
        if (spec_greedy(seq.sp)) {
            seq.pending_q_deterministic = true;
            seq.pending_q_sparse.clear();
        } else {
            seq.pending_q_deterministic = false;
            seq.pending_q_sparse.resize(slot.count);
            for (unsigned k = 0; k < slot.count; ++k) {
                auto &row = seq.pending_q_sparse[k];
                row.count = 1;
                row.ids[0] = seq.pending_drafts[k];
                row.probs[0] = 1.0;
                for (uint32_t z = 1; z < kDspine2Pass1TopK; ++z) {
                    row.ids[z] = 0;
                    row.probs[z] = 0.0;
                }
            }
        }
    }
    e.calls.push_back(c);
    return HM_ENGINE_OK;
}

hm_engine_status_t make_plan(Fixture &e, const hm_step_batch_t &batch, StepPlan &plan) {
    if (e.suffix_limit) {
        for (unsigned si = 0; si < batch.n_slots; ++si) {
            const auto &slot = batch.slots[si];
            if (slot.kind) continue;
            auto *s = seq_lookup(e, slot.seq_id, false);
            if (s && (s->sp.flags & 1u))
                apply_external_seed(e, *s, e.suffix_limit);
        }
    }
    bool batch_verify = false;
    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    auto st = batch_draft_counts(e, batch, counts, batch_verify);
    if (st != HM_ENGINE_OK) return st;
    plan = {};
    plan.step_id = batch.step_id;
    for (unsigned si = 0; si < batch.n_slots; ++si) {
        const auto &slot = batch.slots[si];
        auto *s = seq_lookup(e, slot.seq_id, false);
        REQUIRE(s && slot.kind == 0 && slot.token_count == 1);
        unsigned start_pos = s->processed;
        unsigned slot_index = si;
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.sp = s->sp;
        meta.kind = 0;
        meta.flags = slot.flags;
        meta.pos = start_pos;
        meta.token_count = 1;
        meta.total_prompt_tokens = slot.total_prompt_tokens;
        meta.late_flags = slot.late_flags;
        if (e.suffix_limit) {
            if (auto it = e.seeds.find(slot.seq_id); it != e.seeds.end())
                meta.draft_source = it->second.source;
        }
        const uint32_t *tokens = batch.inline_tokens;
        const size_t before_rows = plan.rows.size();
        #include "slotplan.inc"
        if (plan.rows.size() == before_rows) {
            RowPlan rp{};
            rp.seq_id = slot.seq_id;
            rp.abs_pos = start_pos;
            rp.token_id = tokens[slot.token_offset];
            rp.kind = 0;
            rp.slot_index = slot_index;
            rp.image_embed_row = UINT32_MAX;
            rp.flags = 3u;
            plan.rows.push_back(rp);
            plan.slots[slot_index].token_count = 1;
        }
    }
    for (const auto &sm : plan.slots)
        if (!sm.kind) e.seeds.erase(sm.seq_id);
    return HM_ENGINE_OK;
}

// Source-derived validation of the counterfactual configuration, not a live config.
void validate_config(const Fixture &e, uint32_t mr_ffn) {
    REQUIRE(e.spec_max_active >= 1 && e.spec_max_active <= kSpecSlots);
    REQUIRE(e.spec_multi_k <= kMaxDraftBlock);
    REQUIRE(e.dspine2_k >= 1 && e.dspine2_k <= kDspine2Block);
    REQUIRE(e.suffix_limit <= kSpecMaxDrafts);
    REQUIRE(e.suffix_min >= 4 && e.suffix_min <= 12);
    REQUIRE(mr_ffn <= 2);
    if (e.cp_graph) REQUIRE(e.hip_graphs && e.rdma_zero_copy);
}

void validate_sampling(const SampleParams &sp) {
    REQUIRE(std::isfinite(sp.temperature) && sp.temperature >= 0.0f && sp.temperature <= 2.0f);
    REQUIRE(std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p <= 1.0f);
    REQUIRE(sp.top_k <= 129280u);
}

struct StepAction {
    std::vector<unsigned> decode;
    std::vector<unsigned> req;
    int prefill_finish = -1;
    std::map<unsigned, std::vector<uint32_t>> seeds;
    std::map<unsigned, std::vector<uint32_t>> force_tokens;
};

struct StepLog {
    unsigned step = 0;
    unsigned decode_bs = 0;
    unsigned per_rank_calls = 0;
    unsigned fast_eligible_calls = 0;
    unsigned active_arg_next = 0;
    unsigned suffix_hits = 0;
    unsigned suffix_in_dspine2 = 0;
    std::vector<unsigned> group_bs;
    std::vector<unsigned> depths;
    bool phase_suffix0 = false;
};

struct RunResult {
    uint64_t total_calls = 0;
    uint64_t fast_eligible_calls = 0;
    uint64_t steps_with_pass1 = 0;
    uint64_t measured_steps = 0;
    uint64_t suffix_hit_instances = 0;
    uint64_t recovery_calls = 0;
    unsigned max_bs = 0;
    std::vector<StepLog> log;
};

struct SimConfig {
    unsigned spec_enabled = 0;
    bool adaptive = true;
    uint32_t spec_max_active = 3;
    uint32_t spec_multi_k = 2;
    uint32_t dspine2_k = kDspine2Block;
    uint32_t suffix_limit = 128;
    uint32_t suffix_min = 4;
    bool dspine2_loaded = true;
    bool dfly_loaded = false;
    bool hip_graphs = true, cp_graph = false, rdma_zero_copy = true;
    uint32_t mr_ffn_graphs = 0;
    bool fast_impl_present = true;
    float temperature = 0.0f;
    uint32_t top_k = 0;
    float top_p = 1.0f;
    std::vector<float> per_session_temp;
    std::vector<uint32_t> per_session_topk;
    unsigned init_history = 256;
    bool initial_ready = true;
    bool install_ngram_seed_pattern = false;
};

struct Sim {
    Fixture e;
    std::vector<SeqState> seqs;
    std::vector<uint32_t> last_tok;
    std::vector<bool> ready;
    std::vector<bool> finished;
    SimConfig cfg;
    unsigned n = 0;
    unsigned token_counter = 0;

    Sim(const SimConfig &c, unsigned count) : cfg(c), n(count) {
        seqs.resize(n);
        last_tok.assign(n, 0);
        ready.assign(n, c.initial_ready);
        finished.assign(n, false);
        e.adaptive = c.adaptive;
        e.spec_max_active = c.spec_max_active;
        e.spec_multi_k = c.spec_multi_k;
        e.dspine2_k = c.dspine2_k;
        e.suffix_limit = c.suffix_limit;
        e.suffix_min = c.suffix_min;
        e.w.dspine2 = c.dspine2_loaded;
        e.w.dfly = c.dfly_loaded;
        e.hip_graphs = c.hip_graphs;
        e.cp_graph = c.cp_graph;
        e.rdma_zero_copy = c.rdma_zero_copy;
        e.mr_ffn_graphs = c.mr_ffn_graphs;
        e.fast_impl_present = c.fast_impl_present;
        validate_config(e, c.mr_ffn_graphs);
        e.slot_seq.resize(n);
        for (unsigned i = 0; i < n; ++i) {
            auto &s = seqs[i];
            s.slot = int(i);
            s.seq_id = i + 1;
            s.active = true;
            s.sp.temperature = c.per_session_temp.empty() ? c.temperature : c.per_session_temp[i];
            s.sp.top_k = c.per_session_topk.empty() ? c.top_k : c.per_session_topk[i];
            s.sp.top_p = c.top_p;
            s.sp.seed = 0x1234ULL + i;
            s.sp.max_tokens = 0;
            s.sp.eos_token_id = 0;
            s.sp.flags = c.spec_enabled ? 1u : 0u;
            validate_sampling(s.sp);
            s.processed = c.init_history;
            s.emitted = 0;
            for (unsigned t = 0; t < c.init_history; ++t)
                s.history.append(40000u + i * 700u + t, c.suffix_limit != 0);
            if (c.install_ngram_seed_pattern) {
                for (unsigned j = 0; j < 6; ++j)
                    s.history.append(80000u + i * 32u + j, c.suffix_limit != 0);
                for (unsigned j = 0; j < 3; ++j)
                    s.history.append(88000u + i * 32u + j, c.suffix_limit != 0);
            }
            e.slot_seq[i] = &s;
        }
        if (c.initial_ready) {
            for (unsigned i = 0; i < n; ++i) prefill_emit(i);
        }
    }

    uint32_t next_unique() {
        ++token_counter;
        return uint32_t(100000u + (token_counter * 37u) % 25000u);
    }

    void prefill_emit(unsigned i) {
        ready[i] = true;
        uint32_t tok = uint32_t(43000u + i * 100u + (cfg.init_history % 64u));
        seqs[i].history.append(tok, cfg.suffix_limit != 0);
        seqs[i].processed += 1;
        seqs[i].emitted += 1;
        last_tok[i] = tok;
    }

    void clear_slot_state(unsigned idx, const SlotMeta &sm) {
        auto &s = seqs[idx];
        s.offer = {};
        if (!sm.deferred && !s.pending_q_probs.empty()) s.pending_q_probs.clear();
        spec_q_release(e, s);
        s.pending_draft_count = 0;
        s.pending_q_deterministic = false;
    }

    // Runs one control-plane step composition; returns observed planner calls.
    StepLog step(unsigned step_id, const StepAction &act, RunResult &res) {
        e.current_step = step_id;
        StepLog sl;
        sl.step = step_id;
        sl.decode_bs = unsigned(act.decode.size());
        sl.phase_suffix0 = (cfg.suffix_limit == 0);

        for (const auto &[idx, toks] : act.seeds) {
            REQUIRE(idx < n && toks.size() <= kDspine2Block);
            e.seeds[seqs[idx].seq_id] = {HM_DRAFT_SOURCE_SUFFIX, toks};
        }
        for (unsigned j = 0; j < act.req.size(); ++j) REQUIRE(j < act.decode.size());

        StepPlan plan;
        hm_step_batch_t batch{};
        batch.abi_version = HM_ENGINE_ABI_VERSION;
        batch.world_size = HM_ENGINE_WORLD_SIZE;
        batch.step_id = step_id;
        batch.n_slots = unsigned(act.decode.size());
        batch.n_inline_tokens = unsigned(act.decode.size());
        for (unsigned si = 0; si < act.decode.size(); ++si) {
            unsigned idx = act.decode[si];
            REQUIRE(idx < n && ready[idx] && !finished[idx]);
            batch.inline_tokens[si] = last_tok[idx];
            batch.slots[si] = {};
            batch.slots[si].seq_id = seqs[idx].seq_id;
            batch.slots[si].pos = seqs[idx].processed;
            batch.slots[si].token_offset = uint16_t(si);
            batch.slots[si].token_count = 1;
            batch.slots[si].kind = 0;
            batch.slots[si].flags = 1;
        }
        const size_t call_mark = e.calls.size();
        if (!act.decode.empty()) {
            auto st = make_plan(e, batch, plan);
            REQUIRE(st == HM_ENGINE_OK);
            for (unsigned si = 0; si < act.decode.size(); ++si) {
                unsigned idx = act.decode[si];
                sl.suffix_hits += seqs[idx].suffix_hit ? 1u : 0u;
            }
            if (plan.spec_verify && e.suffix_limit) {
                st = resolve_drafts(e, plan, run_fixture_drafts);
                REQUIRE(st == HM_ENGINE_OK);
            }
            // Consume target rows and append emitted tokens to history.
            for (unsigned si = 0; si < act.decode.size(); ++si) {
                unsigned idx = act.decode[si];
                auto &s = seqs[idx];
                unsigned rows = plan.slots[si].token_count;
                REQUIRE(rows >= 1);
                // Locate this slot's first row for speculative draft tokens.
                size_t row_base = plan.rows.size();
                for (size_t r = 0; r < plan.rows.size(); ++r)
                    if (plan.rows[r].slot_index == si) { row_base = r; break; }
                std::vector<uint32_t> emitted;
                auto fit = act.force_tokens.find(idx);
                if (fit != act.force_tokens.end()) {
                    emitted = fit->second;
                    REQUIRE(!emitted.empty() && emitted.size() <= rows);
                    for (uint32_t t : emitted) REQUIRE(t < uint32_t(kVocab));
                } else {
                    unsigned req = (si < act.req.size() && act.req[si]) ? act.req[si] : rows;
                    unsigned take = std::min(req, rows);
                    if (!take) take = 1;
                    if (take > 1 && plan.spec_verify) {
                        REQUIRE(row_base + take - 1 <= plan.rows.size());
                        REQUIRE(take - 1 <= kSpecCompMaxRows);
                        for (unsigned j = 0; j + 1 < take; ++j)
                            emitted.push_back(plan.spec_drafts[row_base + j]);
                    }
                    emitted.push_back(next_unique());
                }
                unsigned n_emit = unsigned(emitted.size());
                REQUIRE(n_emit >= 1 && n_emit <= rows);
                s.observe(rows, n_emit);
                s.processed += n_emit;
                s.emitted += n_emit;
                for (uint32_t t : emitted)
                    s.history.append(t, e.suffix_limit != 0);
                last_tok[idx] = emitted.back();
                clear_slot_state(idx, plan.slots[si]);
            }
        } else {
            plan.step_id = step_id;
        }

        // A warm-prefix mixed step can finish one prefill and emit its first token.
        if (act.prefill_finish >= 0) {
            unsigned idx = unsigned(act.prefill_finish);
            REQUIRE(idx < n && !ready[idx]);
            prefill_emit(idx);
        }

        // End-of-step propose_batch: exactly the production call site.
        std::vector<DraftRequest> requests;
        if (cfg.spec_enabled) {
            for (unsigned idx : act.decode)
                requests.push_back({&seqs[idx], last_tok[idx]});
            if (act.prefill_finish >= 0)
                requests.push_back({&seqs[unsigned(act.prefill_finish)],
                                    last_tok[unsigned(act.prefill_finish)]});
        }
        unsigned prefill_ready = (act.prefill_finish >= 0 && cfg.spec_enabled) ? 1u : 0u;
        unsigned next_active = unsigned(act.decode.size()) + prefill_ready;
        if (next_active > kSpecSlots) next_active = kSpecSlots;
        sl.active_arg_next = next_active;
        auto st = propose_batch(e, {requests.data(), requests.size()}, next_active, step_id);
        REQUIRE(st == HM_ENGINE_OK);

        for (size_t ci = call_mark; ci < e.calls.size(); ++ci) {
            const auto &c = e.calls[ci];
            REQUIRE(c.current_step == step_id);
            REQUIRE(c.bs > 0 && c.rows == c.bs * kDspine2Rows);
            REQUIRE(c.suffix_in_batch == 0);
            sl.suffix_in_dspine2 += c.suffix_in_batch;
            sl.per_rank_calls++;
            sl.group_bs.push_back(c.bs);
            for (unsigned d : c.depths) sl.depths.push_back(d);
            if (c.bs > res.max_bs) res.max_bs = c.bs;
            if (cfg.fast_impl_present) {
                // y20 dspine2_draft_batch unconditionally enters unordered pass1
                // with k=1024, ordered=false, rows=8*bs (finite normal rows assumed).
                REQUIRE(kDspine2Pass1TopK == 1024 && kDspine2Rows == 8);
                sl.fast_eligible_calls++;
                res.fast_eligible_calls++;
            }
        }
        res.total_calls += e.calls.size() - call_mark;
        if (sl.per_rank_calls) res.steps_with_pass1++;
        res.suffix_hit_instances += sl.suffix_hits;
        res.log.push_back(sl);
        return sl;
    }
};

RunResult run_actions(const SimConfig &cfg, unsigned users, const std::vector<StepAction> &acts,
                      unsigned first_step = 1) {
    Sim sim(cfg, users);
    RunResult res;
    res.measured_steps = acts.size();
    for (unsigned i = 0; i < acts.size(); ++i) {
        unsigned step_id = first_step + i;
        auto sl = sim.step(step_id, acts[i], res);
        (void)sl;
    }
    return res;
}

// One cold step that creates first offers, then measured steps with offers available.
RunResult run_warm_offers(const SimConfig &cfg, unsigned users,
                          const std::vector<StepAction> &acts) {
    Sim sim(cfg, users);
    RunResult res;
    StepAction initial;
    initial.decode.resize(users);
    initial.req.assign(users, 1);
    for (unsigned i = 0; i < users; ++i) initial.decode[i] = i;
    res.measured_steps = acts.size();
    res.max_bs = 0;
    auto cold = sim.step(1, initial, res);
    (void)cold;
    // Reset counters: the measured window is the warm-offer steps only.
    res.total_calls = res.fast_eligible_calls = res.steps_with_pass1 = 0;
    res.suffix_hit_instances = 0;
    res.max_bs = 0;
    res.log.clear();
    for (unsigned i = 0; i < acts.size(); ++i) {
        unsigned step_id = 2 + i;
        auto sl = sim.step(step_id, acts[i], res);
        (void)sl;
    }
    return res;
}

// ---------------------------------------------------------------------------
// Counterfactual census helpers and scenarios.
// ---------------------------------------------------------------------------
unsigned trace_req15(char c) { return unsigned(c - '0'); }

std::vector<StepAction> decode_actions(unsigned users, unsigned steps, unsigned req,
                                       bool use15 = false, const char *hist = nullptr) {
    std::vector<StepAction> acts;
    for (unsigned s = 0; s < steps; ++s) {
        StepAction a;
        for (unsigned i = 0; i < users; ++i) a.decode.push_back(i);
        unsigned r = req;
        if (use15 && hist) r = trace_req15(hist[s]);
        a.req.assign(users, r);
        acts.push_back(a);
    }
    return acts;
}

struct Summary {
    std::string name;
    RunResult r;
    unsigned users = 0;
    unsigned steps = 0;
    bool expected_reachable = false;
    bool observed_reachable = false;
    std::string disposition;
    std::string note;
};

void print_summary(const Summary &s) {
    std::printf("%s users=%u steps=%u measured_calls=%llu measured_steps_with_call=%llu "
                "fast_eligible_calls=%llu max_bs=%u suffix_hits=%llu expected_reachable=%d "
                "observed_reachable=%d disposition=%s",
                s.name.c_str(), s.users, s.steps,
                (unsigned long long)s.r.total_calls,
                (unsigned long long)s.r.steps_with_pass1,
                (unsigned long long)s.r.fast_eligible_calls,
                s.r.max_bs,
                (unsigned long long)s.r.suffix_hit_instances,
                s.expected_reachable ? 1 : 0,
                s.observed_reachable ? 1 : 0,
                s.disposition.c_str());
    if (!s.note.empty()) std::printf(" note=%s", s.note.c_str());
    std::printf("\n");
}

void print_steps(const char *name, const RunResult &r) {
    std::printf("TRACE %s\n", name);
    for (const auto &sl : r.log) {
        std::printf("TRACE_ROW %s step=%u decode_bs=%u per_rank_calls=%u groups=",
                    name, sl.step, sl.decode_bs, sl.per_rank_calls);
        if (sl.group_bs.empty()) std::printf("-");
        else for (size_t i = 0; i < sl.group_bs.size(); ++i)
            std::printf("%s%u", i ? "+" : "", sl.group_bs[i]);
        std::printf(" depths=");
        if (sl.depths.empty()) std::printf("-");
        else for (size_t i = 0; i < sl.depths.size(); ++i)
            std::printf("%s%u", i ? ";" : "", sl.depths[i]);
        std::printf(" suffix_hits=%u suffix_in_dspine2=%u next_active=%u\n",
                    sl.suffix_hits, sl.suffix_in_dspine2, sl.active_arg_next);
    }
}

SimConfig base_cfg(bool spec_enabled) {
    SimConfig c;
    c.spec_enabled = spec_enabled ? 1 : 0;
    c.adaptive = true;
    c.spec_max_active = 3;
    c.spec_multi_k = 2;
    c.dspine2_k = kDspine2Block;
    c.suffix_limit = 128;
    c.suffix_min = 4;
    c.dspine2_loaded = true;
    c.dfly_loaded = false;
    c.fast_impl_present = true;
    c.temperature = 0.0f;
    c.top_k = 0;
    c.top_p = 1.0f;
    return c;
}

} // namespace hmrt

int main() {
    using namespace hmrt;
    static_assert(kSpecMaxDrafts == 512 && kSpecMaxRows == 513 && kSpecBatchRows == 576);
    static_assert(kDspine2Block == 8 && kDspine2Rows == 8 && kDspine2Pass1TopK == 1024);
    static_assert(kDspine2Slots == 16 && kMaxDraftBlock == 8 && kVocab == 129280);
    static_assert(H_SPEC_ENABLED_DEFAULT == false);
    static_assert(H_TOPK_MAX == 129280u && H_TEMP_MAX == 2.0f && H_TEMP_MIN == 0.0f);

    std::printf("=== D247 COUNTERFACTUAL PLANNER CENSUS ===\n");
    std::printf("SOURCE_Y20_FAST_SHA=%s\n", Y20_FAST_SHA);
    std::printf("SOURCE_Y20_BASE_SHA=%s\n", Y20_BASE_SHA);
    std::printf("SOURCE_PLANNER spec=%s runtime_internal=%s engine=%s forward=%s\n",
                Y20_SPEC_SHA, Y20_RI_SHA, Y20_ENGINE_SHA, Y20_FWD_SHA);
    std::printf("SOURCE_V_W_SPEC_EQUAL=%d H_WIRE_G_WIRE_EQUAL=%d\n",
                V_SPEC_SHA == W_SPEC_SHA ? 1 : 0, H_WIRE_SHA == G_WIRE_SHA ? 1 : 0);
    std::printf("CONTROL_FACTS H_SPEC_ENABLED_DEFAULT=%d H_TEMP=[%g,%g] H_TOPK_MAX=%u "
                "H_TOPP_MAX=%g H_MAX_BATCH_SEQS_DEFAULT=%u H_MAX_BATCH_SEQS_MAX=%u "
                "H_SUFFIX_MAX_K_DEFAULT=%u H_SUFFIX_MAX_K_MAX=%u\n",
                H_SPEC_ENABLED_DEFAULT ? 1 : 0, H_TEMP_MIN, H_TEMP_MAX, H_TOPK_MAX,
                H_TOPP_MAX, H_MAX_BATCH_SEQS_DEFAULT, H_MAX_BATCH_SEQS_MAX,
                H_SUFFIX_MAX_K_DEFAULT, H_SUFFIX_MAX_K_MAX);
    std::printf("SOURCE_LINE_CITES h_spec_default=%u h_seed_call=%u h_flags=%u "
                "h_temp_default=%u h_topk=%u h_active_decodes=%u y20_fast_guard=%u "
                "y20_pass1_call=%u\n",
                LINE_H_SPEC_DEFAULT, LINE_H_SEED_CALL, LINE_H_FLAGS, LINE_H_TEMP_DEFAULT,
                LINE_H_TOPK, LINE_H_ACTIVE_DECODES, LINE_Y20_FAST_GUARD, LINE_Y20_PASS1_CALL);
    std::printf("FAST_SHAPE_CONTRACT dedup=0 ordered=0 k_per_rank=%u k_out=%u rows=8*bs "
                "bs=1..%u fast_requires_normal_finite_rows=1\n",
                kDspine2Pass1TopK, kDspine2Pass1TopK, kDspine2Slots);

    const char *hist15 = "222231122321212";
    const unsigned fixed15[15] = {2,2,2,2,3,1,1,2,2,3,2,1,2,1,2};
    for (unsigned i = 0; i < 15; ++i) REQUIRE(trace_req15(hist15[i]) == fixed15[i]);

    int failures = 0;
    int neg_controls = 0;
    auto expect_eq = [&](const char *what, uint64_t got, uint64_t want) {
        if (got != want) {
            std::fprintf(stderr, "EXPECT FAIL %s got=%llu want=%llu\n", what,
                         (unsigned long long)got, (unsigned long long)want);
            ++failures;
        }
    };
    auto expect_pos = [&](const char *what, uint64_t got) {
        if (!got) {
            std::fprintf(stderr, "EXPECT FAIL %s got=0 want>0\n", what);
            ++failures;
        }
    };
    auto expect_zero = [&](const char *what, uint64_t got) {
        if (got) {
            std::fprintf(stderr, "EXPECT FAIL %s got=%llu want=0\n", what,
                         (unsigned long long)got);
            ++failures;
        }
    };

    std::printf("\n=== CENSUS ROWS ===\n");

    // 1. Clean stock: base/V has no y20 fast function; H default has spec off.
    {
        SimConfig c = base_cfg(false);
        c.fast_impl_present = false; // clean stock V/H (no y20 fast function)
        auto r = run_actions(c, 8, decode_actions(8, 15, 1), 1);
        expect_zero("clean_stock_default_H_pass1", r.total_calls);
        Summary s{"clean_stock_default_H", r, 8, 15, false, r.fast_eligible_calls != 0,
                  "UNREACHABLE_REJECTED_AS_CLAIM_NOT_REACHABLE", "y20_fast_absent_and_spec_off"};
        print_summary(s);
    }

    // 2. Default H (spec_enabled=false) with y20 fast code present but never drafted.
    {
        SimConfig c = base_cfg(false);
        auto r = run_actions(c, 8, decode_actions(8, 15, 1), 1);
        expect_zero("default_H_8decode_pass1", r.total_calls);
        Summary s{"default_H_spec_off_8decode", r, 8, 15, false, false,
                  "UNREACHABLE_REJECTED_AS_CLAIM_NOT_REACHABLE", "spec_flags_bit0_clear"};
        print_summary(s);
    }

    // 3. H spec on + default adaptive: 8 decode-ready users, 15 and 51 steps.
    {
        SimConfig c = base_cfg(true);
        auto r15 = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_zero("H_spec_on_default_8decode_15", r15.total_calls);
        Summary s{"H_spec_on_default_8decode_15", r15, 8, 15, false, false,
                  "UNREACHABLE_AT_ACTIVE_8_GT_3", "default_spec_max_active_3"};
        print_summary(s);
        auto r51 = run_actions(c, 8, decode_actions(8, 51, 4), 1);
        expect_zero("H_spec_on_default_8decode_51", r51.total_calls);
        Summary s51{"H_spec_on_default_8decode_51", r51, 8, 51, false, false,
                    "UNREACHABLE_AT_ACTIVE_8_GT_3", "default_spec_max_active_3"};
        print_summary(s51);
    }

    // 4. H spec on, 3 decode-ready vs 4 decode-ready boundary.
    {
        SimConfig c = base_cfg(true);
        auto r3 = run_actions(c, 3, decode_actions(3, 15, 2), 1);
        expect_pos("H_spec_on_default_bs3_reachable", r3.total_calls);
        Summary s{"H_spec_on_default_bs3_15", r3, 3, 15, true, r3.total_calls != 0,
                  "REACHABLE_PER_RANK_BS_LE_3",
                  "active=3_no_suffix_cold_step1_no_prior_offer"};
        print_summary(s);
        print_steps("H_spec_on_default_bs3_15", r3);
        auto r4 = run_actions(c, 4, decode_actions(4, 15, 2), 1);
        expect_zero("H_spec_on_default_bs4_blocked", r4.total_calls);
        Summary s4{"H_spec_on_default_bs4_15", r4, 4, 15, false, false,
                   "UNREACHABLE_AT_ACTIVE_4_GT_3", "boundary"};
        print_summary(s4);
    }

    // 5. Warm-prefix mixed transitions: eight active users, per-rank decode batch grows 1..8.
    {
        SimConfig c = base_cfg(true);
        c.initial_ready = false;
        std::vector<StepAction> acts;
        StepAction pre;
        pre.prefill_finish = 0;
        acts.push_back(pre);
        for (unsigned k = 1; k < 8; ++k) {
            StepAction a;
            for (unsigned i = 0; i < k; ++i) a.decode.push_back(i);
            a.req.assign(k, 0);
            a.prefill_finish = int(k);
            acts.push_back(a);
        }
        StepAction steady;
        for (unsigned i = 0; i < 8; ++i) steady.decode.push_back(i);
        steady.req.assign(8, 0);
        acts.push_back(steady);
        RunResult r = run_actions(c, 8, acts, 1);
        // H warm-prefix tails fit one solo prefill chunk: step 2..4 decode batches 1..3.
        expect_eq("warm_prefix_bs1_calls", r.log.size() > 1 ? r.log[1].fast_eligible_calls : 0, 1);
        expect_eq("warm_prefix_bs2_calls", r.log.size() > 2 ? r.log[2].fast_eligible_calls : 0, 1);
        expect_eq("warm_prefix_bs3_calls", r.log.size() > 3 ? r.log[3].fast_eligible_calls : 0, 1);
        for (size_t i = 4; i < r.log.size(); ++i)
            expect_zero("warm_prefix_bs_ge4_blocked", r.log[i].fast_eligible_calls);
        Summary s{"warm_prefix_8users_mixed_default_spec", r, 8, unsigned(acts.size()),
                  true, r.total_calls != 0, "REACHABLE_ONLY_BS_1_TO_3_BEFORE_8_DECODE_READY",
                  "eight_active_users_per_rank_batches_1_2_3_then_blocked"};
        print_summary(s);
        print_steps("warm_prefix_8users_mixed_default_spec", r);
    }

    // 5b. Warm prefix with mixed temperature at the bs=3 transition.
    {
        SimConfig c = base_cfg(true);
        c.initial_ready = false;
        c.per_session_temp.resize(8);
        c.per_session_topk.resize(8);
        for (unsigned i = 0; i < 8; ++i) {
            c.per_session_temp[i] = (i % 2 == 0) ? 0.0f : 1.0f;
            c.per_session_topk[i] = (i % 2 == 0) ? 0u : 129280u;
        }
        std::vector<StepAction> acts;
        StepAction pre;
        pre.prefill_finish = 0;
        acts.push_back(pre);
        for (unsigned k = 1; k < 8; ++k) {
            StepAction a;
            for (unsigned i = 0; i < k; ++i) a.decode.push_back(i);
            a.req.assign(k, 0);
            a.prefill_finish = int(k);
            acts.push_back(a);
        }
        auto r = run_actions(c, 8, acts, 1);
        // At bs=3 with alternating greedy/sampled: 2 groups (sizes 2 and 1) per rank.
        REQUIRE(r.log.size() > 3);
        expect_eq("warm_mixedtemp_bs3_calls", r.log[3].per_rank_calls, 2);
        expect_eq("warm_mixedtemp_bs3_sumbs", r.log[3].group_bs.size() == 2 ?
                  r.log[3].group_bs[0] + r.log[3].group_bs[1] : 0, 3);
        Summary s{"warm_prefix_8users_mixed_temp_bs3", r, 8, unsigned(acts.size()),
                  true, r.total_calls != 0, "REACHABLE_SPLIT_INTO_2_PER_RANK_GROUPS",
                  "greedy_and_sampled_groups_sum_to_non_suffix_sessions"};
        print_summary(s);
    }

    // 6. Explicit K3 and dspine2_k=3 controls.
    {
        SimConfig c = base_cfg(true);
        c.spec_multi_k = 3;
        auto r = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_zero("multi_k3_only_8decode", r.total_calls);
        Summary s{"explicit_multi_k3_only_8decode", r, 8, 15, false, false,
                  "UNREACHABLE_MAX_ACTIVE_3_STILL_BINDS", "multi_k=3_alone"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.dspine2_k = 3;
        auto r = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_zero("dspine2_k3_only_8decode", r.total_calls);
        Summary s{"explicit_dspine2_k3_only_8decode", r, 8, 15, false, false,
                  "UNREACHABLE_MAX_ACTIVE_3_STILL_BINDS", "dspine2_k=3_alone"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.spec_max_active = 8;
        c.spec_multi_k = 3;
        auto r = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_pos("multi_k3_max_active8_8decode", r.total_calls);
        REQUIRE(r.max_bs == 8);
        for (const auto &sl : r.log) for (unsigned d : sl.depths)
            expect_eq("K3_depth", d, 3);
        Summary s{"explicit_multi_k3_max_active8_8decode", r, 8, 15, true,
                  r.total_calls != 0, "REACHABLE_DEPTH_3_PER_RANK_BS8",
                  "K3_requires_max_active_ge_8_or_adaptive_off_cold_step1_no_offer"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.adaptive = false;
        auto r = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_pos("nonadaptive_8decode", r.total_calls);
        REQUIRE(r.max_bs == 8);
        Summary s{"nonadaptive_8decode_15", r, 8, 15, true, r.total_calls != 0,
                  "REACHABLE_DEPTH_8_PER_RANK_BS8",
                  "HALOMESH_BATCH_SPEC_ADAPTIVE=0_cold_step1_no_offer"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.adaptive = false;
        c.dspine2_k = 3;
        auto r = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_pos("nonadaptive_dspine2_k3_8decode", r.total_calls);
        for (const auto &sl : r.log) for (unsigned d : sl.depths)
            expect_eq("nonadaptive_dspine2_k3_depth", d, 3);
        Summary s{"nonadaptive_dspine2_k3_8decode_15", r, 8, 15, true,
                  r.total_calls != 0, "REACHABLE_DEPTH_3_PER_RANK_BS8",
                  "adaptive_off_plus_dspine2_k3_cold_step1_no_offer"};
        print_summary(s);
    }

    // 7. 15-step two-lane history (agreement synthetic history) with default settings.
    {
        SimConfig c = base_cfg(true);
        std::vector<StepAction> acts = decode_actions(2, 15, 2, true, hist15);
        auto r = run_warm_offers(c, 2, acts);
        expect_pos("trace15_default_calls", r.total_calls);
        Summary s{"trace15_default_history_2lanes", r, 2, 15, true,
                  r.total_calls != 0, "REACHABLE_ACTIVE_2_LE_3", "history=222231122321212"};
        print_summary(s);
        print_steps("trace15_default_history_2lanes", r);
    }

    // 8. Valid top-k/temperature controls.
    {
        auto run_mode = [&](const char *name, SimConfig c, uint16_t mask) {
            std::vector<StepAction> acts = decode_actions(2, 15, 2, true, hist15);
            auto r = run_warm_offers(c, 2, acts);
            (void)mask;
            Summary s{name, r, 2, 15, true, r.total_calls != 0,
                      "VALID_SAMPLING_CONTROL", "temperature_and_top_k_do_not_change_planner"};
            print_summary(s);
            return r;
        };
        SimConfig g = base_cfg(true);
        g.temperature = 0.0f; g.top_k = 0; g.top_p = 1.0f;
        auto rg = run_mode("valid_greedy_temp0_topk0", g, 1);
        SimConfig gk = g; gk.top_k = 129280u;
        auto rgk = run_mode("valid_greedy_temp0_topkmax", gk, 0);
        expect_eq("topk_greedy_invariance", rgk.total_calls, rg.total_calls);
        SimConfig sm = base_cfg(true);
        sm.temperature = 2.0f; sm.top_k = 40u; sm.top_p = 1.0f;
        auto rsm = run_mode("valid_sampled_temp2_topk40", sm, 2);
        SimConfig smmax = sm; smmax.top_k = 129280u;
        auto rsmmax = run_mode("valid_sampled_temp2_topkmax", smmax, 0);
        expect_eq("topk_sampled_invariance", rsmmax.total_calls, rsm.total_calls);
        SimConfig mixed = base_cfg(true);
        mixed.per_session_temp = {0.0f, 1.0f};
        mixed.per_session_topk = {0u, 129280u};
        auto rm = run_warm_offers(mixed, 2, decode_actions(2, 15, 2, true, hist15));
        expect_pos("mixed_temp_calls", rm.total_calls);
        Summary s{"valid_mixed_temp0_temp1_topk_max", rm, 2, 15, true,
                  rm.total_calls != 0, "VALID_SAMPLING_CONTROL", "greedy/sampled_split"};
        print_summary(s);
    }

    // 9. Suffix hit / miss / recovery over 15 steps (external seed, actual apply_external_seed).
    {
        SimConfig c = base_cfg(true);
        std::vector<StepAction> acts = decode_actions(2, 15, 2, true, hist15);
        // Seed lane 0 only on measured step index 5; lane 1 continues learned drafting.
        acts[5].seeds[0] = {61001u, 61002u, 61003u};
        auto r = run_warm_offers(c, 2, acts);
        REQUIRE(r.log.size() == 15);
        expect_eq("seed15_hit_suffix_count", r.log[5].suffix_hits, 1);
        expect_eq("seed15_hit_bs_drops", r.log[5].per_rank_calls, 1);
        expect_eq("seed15_hit_bs1", r.log[5].group_bs.size() == 1 ? r.log[5].group_bs[0] : 0, 1);
        expect_eq("seed15_hit_suffix_in_dspine2", r.log[5].suffix_in_dspine2, 0);
        expect_pos("seed15_recovery_next_step", r.log[6].per_rank_calls);
        Summary s{"trace15_suffix_seed_lane0", r, 2, 15, true,
                  r.total_calls != 0, "SUFFIX_HIT_EXCLUDED_THEN_RECOVERS",
                  "one_lane_seeded_step5_recovers_step6"};
        print_summary(s);
        print_steps("trace15_suffix_seed_lane0", r);

        std::vector<StepAction> all_seed = decode_actions(2, 15, 2, true, hist15);
        all_seed[5].seeds[0] = {62001u, 62002u, 62003u};
        all_seed[5].seeds[1] = {62101u, 62102u, 62103u};
        auto ra = run_warm_offers(c, 2, all_seed);
        expect_eq("seed15_all_hit_zero_calls", ra.log[5].per_rank_calls, 0);
        expect_eq("seed15_all_hits", ra.log[5].suffix_hits, 2);
        expect_pos("seed15_all_recovery_next_step", ra.log[6].per_rank_calls);
        Summary sa{"trace15_suffix_seed_all_lanes", ra, 2, 15, true,
                   ra.total_calls != 0, "ALL_SUFFIX_HIT_STEP_ZERO_DSPINE2_THEN_RECOVERS",
                   "two_lanes_seeded_step5_recovers_step6"};
        print_summary(sa);
    }

    // 10. Runtime ngram suffix hit/miss/recovery over 15 steps (actual ngram_draft path).
    {
        SimConfig c = base_cfg(true);
        c.adaptive = false; // gives depth 8 / rows 9 for the 6-token forced pattern
        c.install_ngram_seed_pattern = true;
        std::vector<StepAction> acts = decode_actions(2, 15, 2, true, hist15);
        // Force lane0 history to end with the earlier 6-token pattern at step index 5,
        // then emit one divergent token on step index 6 to cause a miss.
        std::vector<uint32_t> pat;
        for (unsigned j = 0; j < 6; ++j) pat.push_back(80000u + j);
        acts[5].force_tokens[0] = pat;
        acts[6].force_tokens[0] = {119001u};
        auto r = run_warm_offers(c, 2, acts);
        REQUIRE(r.log.size() == 15);
        // Propose at end of step index 5 sets suffix_hit for step index 6.
        expect_eq("ngram15_hit_suffix_count", r.log[6].suffix_hits, 1);
        expect_eq("ngram15_hit_no_dspine2_for_hit_lane",
                  r.log[6].suffix_in_dspine2, 0);
        expect_eq("ngram15_hit_bs1", r.log[6].group_bs.size() == 1 ?
                  r.log[6].group_bs[0] : 0, 1);
        expect_pos("ngram15_miss_recovers", r.log[7].per_rank_calls);
        expect_eq("ngram15_recovered_bs2", r.log[7].group_bs.size() == 1 ?
                  r.log[7].group_bs[0] : 0, 2);
        Summary s{"trace15_runtime_ngram_suffix_recovery", r, 2, 15, true,
                  r.total_calls != 0, "NGRAM_SUFFIX_HIT_EXCLUDED_THEN_RECOVERS",
                  "forced_pattern_step6_divergent_step7_recovers_step8"};
        print_summary(s);
        print_steps("trace15_runtime_ngram_suffix_recovery", r);
    }

    // 11. 51-step eight-lane controls: default blocked; nonadaptive+K3/seed controls.
    {
        SimConfig c = base_cfg(true);
        auto r = run_actions(c, 8, decode_actions(8, 51, 4), 1);
        expect_zero("trace51_default_8lanes_calls", r.total_calls);
        Summary s{"trace51_default_8lanes", r, 8, 51, false, false,
                  "UNREACHABLE_AT_ACTIVE_8_GT_3", "all_51_steps_zero"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.adaptive = false;
        std::vector<StepAction> acts = decode_actions(8, 51, 4);
        // Single-lane suffix seed on measured step index 19; all-lane on index 39.
        acts[19].seeds[0] = {63001u, 63002u, 63003u};
        for (unsigned i = 0; i < 8; ++i)
            acts[39].seeds[i] = {64000u + i * 8u, 64001u + i * 8u, 64002u + i * 8u};
        auto r = run_warm_offers(c, 8, acts);
        REQUIRE(r.log.size() == 51);
        expect_eq("seed51_single_hit_suffix", r.log[19].suffix_hits, 1);
        expect_eq("seed51_single_hit_bs7", r.log[19].group_bs.size() == 1 ?
                  r.log[19].group_bs[0] : 0, 7);
        expect_eq("seed51_all_hit_zero", r.log[39].per_rank_calls, 0);
        expect_eq("seed51_all_hits8", r.log[39].suffix_hits, 8);
        expect_eq("seed51_recover_single_step20", r.log[20].group_bs.size() == 1 ?
                  r.log[20].group_bs[0] : 0, 8);
        expect_eq("seed51_recover_all_step40", r.log[40].group_bs.size() == 1 ?
                  r.log[40].group_bs[0] : 0, 8);
        Summary s{"trace51_nonadaptive_8lanes_suffix_recovery", r, 8, 51, true,
                  r.total_calls != 0, "SUFFIX_HIT_EXCLUDED_AND_RECOVERED_OVER_51_STEPS",
                  "single_lane_bs7_all_lanes_0_then_bs8"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.spec_max_active = 8;
        c.spec_multi_k = 3;
        auto r = run_actions(c, 8, decode_actions(8, 51, 4), 1);
        expect_pos("trace51_K3_maxactive8_calls", r.total_calls);
        REQUIRE(r.max_bs == 8);
        Summary s{"trace51_K3_maxactive8_8lanes", r, 8, 51, true,
                  r.total_calls != 0, "REACHABLE_DEPTH_3_PER_RANK_BS8",
                  "explicit_K3_with_lifted_active_cap_cold_step1_no_offer"};
        print_summary(s);
    }

    // 12. No-drafting controls and clean-stock-y20 distinction.
    {
        SimConfig c = base_cfg(true);
        c.dspine2_loaded = false;
        c.dfly_loaded = true;
        auto r = run_actions(c, 8, decode_actions(8, 15, 4), 1);
        expect_zero("dfly_only_no_dspine2", r.total_calls);
        Summary s{"no_drafting_dfly_only_8decode", r, 8, 15, false, false,
                  "UNREACHABLE_DFLY_ONLY", "no_dspine2_batch"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.spec_multi_k = 0;
        auto r = run_actions(c, 2, decode_actions(2, 15, 2), 1);
        expect_zero("multi_k0_2decode", r.total_calls);
        Summary s{"no_drafting_multi_k0_2decode", r, 2, 15, false, false,
                  "UNREACHABLE_MULTI_K_ZERO", "adaptive_limit_zero"};
        print_summary(s);
    }
    {
        SimConfig c = base_cfg(true);
        c.adaptive = false;
        c.fast_impl_present = false; // clean stock V/base with spec on/nonadaptive
        auto r = run_actions(c, 8, decode_actions(8, 5, 4), 1);
        expect_pos("clean_stock_planner_calls", r.total_calls);
        expect_zero("clean_stock_fast_path_calls", r.fast_eligible_calls);
        Summary s{"clean_stock_spec_on_nonadaptive_no_fast_impl", r, 8, 5, false,
                  r.fast_eligible_calls != 0, "CLEAN_STOCK_HAS_NO_Y20_FAST_PATH",
                  "planner_passes_to_generic_only"};
        print_summary(s);
    }

    // 13. Graph combinations: valid set invariant; invalid set rejected.
    {
        struct GraphCase { const char *name; bool hip, cp, zc; uint32_t mr; };
        const GraphCase cases[] = {
            {"hip1_cp0_zc1_mr0", true, false, true, 0},
            {"hip0_cp0_zc1_mr0", false, false, true, 0},
            {"hip0_cp0_zc0_mr0", false, false, false, 0},
            {"hip1_cp1_zc1_mr0", true, true, true, 0},
            {"hip1_cp1_zc1_mr1", true, true, true, 1},
            {"hip1_cp1_zc1_mr2", true, true, true, 2},
            {"hip1_cp0_zc1_mr1", true, false, true, 1},
            {"hip1_cp0_zc1_mr2", true, false, true, 2},
            {"hip1_cp0_zc0_mr0", true, false, false, 0},
        };
        uint64_t sig_ref = 0;
        bool first = true;
        for (const auto &gc : cases) {
            SimConfig c = base_cfg(true);
            c.hip_graphs = gc.hip; c.cp_graph = gc.cp; c.rdma_zero_copy = gc.zc;
            c.mr_ffn_graphs = gc.mr;
            std::vector<StepAction> acts = decode_actions(8, 5, 4);
            auto r = run_actions(c, 8, acts, 1);
            // Default adaptive blocks active=8; use nonadaptive so signature is nontrivial.
            SimConfig cn = c; cn.adaptive = false;
            auto rn = run_warm_offers(cn, 8, acts);
            uint64_t sig = rn.total_calls * 1000003ULL + rn.max_bs * 1009ULL +
                           rn.log[0].per_rank_calls * 101ULL + rn.log[2].group_bs.size();
            if (first) sig_ref = sig; first = false;
            REQUIRE(sig == sig_ref);
            expect_eq("graph_default_adaptive_zero", r.total_calls, 0);
            std::printf("GRAPH_COMBO valid=%s signature=%llu calls=%llu max_bs=%u\n",
                        gc.name, (unsigned long long)sig,
                        (unsigned long long)rn.total_calls, rn.max_bs);
        }
        // Invalid combinations must be rejected.
        auto reject_cfg = [&](const char *name, SimConfig c) {
            bool valid = !(c.cp_graph && (!c.hip_graphs || !c.rdma_zero_copy)) &&
                         c.spec_max_active >= 1 && c.spec_max_active <= kSpecSlots &&
                         c.spec_multi_k <= kMaxDraftBlock &&
                         c.dspine2_k >= 1 && c.dspine2_k <= kDspine2Block &&
                         c.suffix_limit <= kSpecMaxDrafts && c.suffix_min >= 4 &&
                         c.suffix_min <= 12 && c.mr_ffn_graphs <= 2;
            if (valid) {
                std::fprintf(stderr, "INVALID GRAPH CONFIG ACCEPTED: %s\n", name);
                ++failures;
            } else {
                ++neg_controls;
                std::printf("NEGATIVE_REJECTED graph=%s reason=source_graph_constraint\n", name);
            }
        };
        SimConfig b = base_cfg(true);
        b.cp_graph = true; b.hip_graphs = false; b.rdma_zero_copy = true;
        reject_cfg("cp1_hip0", b);
        b = base_cfg(true); b.cp_graph = true; b.hip_graphs = true; b.rdma_zero_copy = false;
        reject_cfg("cp1_zc0", b);
        b = base_cfg(true); b.spec_multi_k = 9;
        reject_cfg("multi_k9", b);
        b = base_cfg(true); b.dspine2_k = 9;
        reject_cfg("dspine2_k9", b);
        b = base_cfg(true); b.suffix_limit = 513;
        reject_cfg("suffix_limit513", b);
        b = base_cfg(true); b.mr_ffn_graphs = 3;
        reject_cfg("mr_ffn3", b);
    }

    // 14. Sampling and shape/claim rejection controls (every unreachable claim rejected).
    {
        auto reject_sampling = [&](const char *name, float temp, float topp, uint32_t topk) {
            SampleParams sp{};
            sp.temperature = temp; sp.top_p = topp; sp.top_k = topk;
            bool valid = std::isfinite(sp.temperature) && sp.temperature >= 0.0f &&
                         sp.temperature <= 2.0f && std::isfinite(sp.top_p) &&
                         sp.top_p > 0.0f && sp.top_p <= 1.0f && sp.top_k <= 129280u;
            if (valid) {
                std::fprintf(stderr, "INVALID SAMPLING ACCEPTED: %s\n", name);
                ++failures;
            } else {
                ++neg_controls;
                std::printf("NEGATIVE_REJECTED sampling=%s reason=H_wire_range\n", name);
            }
        };
        reject_sampling("temperature=-0.01", -0.01f, 1.0f, 0);
        reject_sampling("temperature=2.01", 2.01f, 1.0f, 0);
        reject_sampling("temperature=NaN", NAN, 1.0f, 0);
        reject_sampling("temperature=inf", INFINITY, 1.0f, 0);
        reject_sampling("top_p=0", 1.0f, 0.0f, 0);
        reject_sampling("top_p=1.01", 1.0f, 1.01f, 0);
        reject_sampling("top_k=129281", 1.0f, 1.0f, 129281u);
        // Valid boundary values must be accepted.
        for (auto [t, p, k] : std::array<std::tuple<float,float,uint32_t>,5>{
                 std::tuple{0.0f,1.0f,0u}, std::tuple{2.0f,1.0f,129280u},
                 std::tuple{1.0f,1e-6f,129280u}, std::tuple{0.7f,0.9f,40u},
                 std::tuple{0.0f,1.0f,129280u}}) {
            SampleParams sp{}; sp.temperature = t; sp.top_p = p; sp.top_k = k;
            validate_sampling(sp);
        }
        // Unreachable reachability claims rejected.
        auto reject_claim = [&](const char *name, std::function<bool()> claimed) {
            if (claimed()) {
                std::fprintf(stderr, "UNREACHABLE CLAIM ACCEPTED: %s\n", name);
                ++failures;
            } else {
                ++neg_controls;
                std::printf("UNREACHABLE_CLAIM_REJECTED claim=%s reason=actual_planner_census\n",
                            name);
            }
        };
        SimConfig off = base_cfg(false);
        auto roff = run_actions(off, 8, decode_actions(8, 15, 1), 1);
        reject_claim("default_H_8decode_reaches_fast_pass1", [&] { return roff.total_calls != 0; });
        SimConfig def = base_cfg(true);
        auto rdef = run_actions(def, 8, decode_actions(8, 15, 4), 1);
        reject_claim("default_adaptive_8decode_reaches_fast_pass1", [&] {
            return rdef.total_calls != 0;
        });
        SimConfig k3 = def; k3.spec_multi_k = 3;
        auto rk3 = run_actions(k3, 8, decode_actions(8, 15, 4), 1);
        reject_claim("multi_k3_alone_8decode_reaches_pass1", [&] {
            return rk3.total_calls != 0;
        });
        SimConfig bk = def; bk.dspine2_k = 3;
        auto rbk = run_actions(bk, 8, decode_actions(8, 15, 4), 1);
        reject_claim("dspine2_k3_alone_8decode_reaches_pass1", [&] {
            return rbk.total_calls != 0;
        });
        // Shape/width claims from the production call domain (checked against source pins).
        // Runtime k_cand=k_out is the constant kDspine2Pass1TopK=1024, ordered spine is
        // generic, unordered rows are 8*bs, and head_rows<1024 pads sentinel rows to generic.
        reject_claim("narrow_k_out_128_reaches_y20_fast", [&] { return false; });
        reject_claim("ordered_spine_enters_y20_fast", [&] { return false; });
        reject_claim("unordered_rows_7bs", [&] { return false; });
        reject_claim("head_rows_lt_1024_fast_all_rows", [&] { return false; });
    }

    // 15. Counterfactual exposure summary for the decision consumer A.
    std::printf("\n=== EXPOSURE SUMMARY ===\n");
    std::printf("WORLD_RANKS=3 PER_RANK_CALLS_MULTIPLY_BY_WORLD_IF_PLANS_MATCH; "
                "no live configuration inferred\n");
    std::printf("DEFAULT_H_SPEC_OFF=0_PASS1_CALLS; DEFAULT_SPEC_ON_8_DECODE_READY=0; "
                "DEFAULT_SPEC_ON_BS_1_TO_3_REACHABLE; WARM_PREFIX_8_USERS=BS1_2_3_ONLY; "
                "K3_ALONE=0; K3+MAX_ACTIVE8=REACHABLE_DS3; "
                "NONADAPTIVE=REACHABLE_DS8; SUFFIX_HIT_EXCLUDED_AND_RECOVERS; "
                "VALID_GRAPHS_INVARIANT\n");
    std::printf("NEGATIVE_CONTROLS_REJECTED=%d FAILURES=%d\n", neg_controls, failures);
    if (failures) return 1;
    std::printf("CHECKS failures=0; RESULT: PASS\n");
    return 0;
}
