// B08 CPU trace: learned draft counts under concurrency.
// Linked against the UNMODIFIED reference sources (spec.cpp, engine.cpp, dspine2.cpp,
// collectives.cpp). Device entry points are host traps (stub/), so reaching a device path
// aborts instead of pretending to succeed.
#include "runtime_internal.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef B08_PATCHED
#include "b08_policy.hpp"
#endif

using namespace hmrt;

namespace {

// ------------------------------------------------------------------ rig
alignas(64) unsigned char g_engine_bytes[sizeof(Engine)];
Engine *g_engine = nullptr;
Engine &E() {
    if (!g_engine) g_engine = new (g_engine_bytes) Engine(); // never destroyed: ~Engine needs a device
    return *g_engine;
}

enum class Arch { DSpark = 0, DFly = 1, DSpine2 = 2 };
const char *arch_name(Arch a) {
    return a == Arch::DSpark ? "dspark" : a == Arch::DFly ? "dfly2" : "dspine2";
}

struct Scenario {
    std::string name = "unnamed";
    Arch arch = Arch::DSpine2;
    unsigned sessions = 1;
    unsigned steps = 64;
    bool staggered = false;
    unsigned stagger_gap = 8;
    unsigned prefill_tokens = 16;
    bool prefill_ring = false;
    bool suffix = true; // suffix_limit != 0 -> deferred path
    bool adaptive = true;
    unsigned max_active = 3, multi_k = 2, dspark_k = 5, dspine2_k = 8;
    unsigned suffix_limit = 128, suffix_min = 4;
    int arm = 0; // 0 source default, 1 alternate planner (patched build only), 2 always-on
    double p_accept = 0.6; // synthetic scorer only, never read by a planner
    int history = 0; // 0 plain, 1 repetitive, 2 adversarial ragged/zero
    bool sampled = false;
    uint64_t seed = 1;
    bool underproduce = false; // negative control: drafter returns fewer drafts than granted
};

struct Stream {
    SeqState *seq = nullptr;
    uint32_t id = 0;
    uint32_t arrive = 0;
    bool live = false;
    bool prefilled = false;
    uint32_t last_token = 0;
    double p_accept = 0.6;
    uint64_t rng = 0;
    // metrics
    uint64_t granted_learned = 0, granted_suffix = 0, verified_rows = 0;
    uint64_t eligible_steps = 0, zero_steps = 0, zero_run = 0, max_zero_run = 0;
    uint64_t first_grant_step = UINT64_MAX;
    uint64_t src_granted = 0;
    uint64_t model_emitted = 0, model_accepted = 0;
    uint64_t backed_off_steps = 0;
};

// ------------------------------------------------------------------ model drafter (host stand-in)
struct Drafter {
    Arch arch = Arch::DSpine2;
    uint64_t step = 0;
    uint32_t base_rows = 0;
    uint32_t active_decodes = 0;
    bool underproduce = false;
    bool eager = false; // eager path: build the local budget the way run_drafts does
    double confidence = 0.9; // drafter-side confidence for the DSpine2 early stop; NOT the scorer
    // mirror of the Dspine2DraftBudget that resolve_drafts builds
    uint32_t global_room = 0, hybrid_used = 0, hybrid_reserved = 0;
    bool have_slot_limits = false;
    std::vector<uint32_t> slot_max_drafts;
    // metrics
    uint64_t calls = 0, groups = 0, rows = 0, hybrid_ext = 0, work_rows = 0;
    double last_min_cum_prob = 0.0;
};
Drafter g_drafter;

uint32_t model_token(uint32_t anchor, uint32_t j, uint64_t step) {
    uint64_t h = (uint64_t(anchor) + 1) * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t(j) + 1) * 0xc2b2ae3d27d4eb4fULL;
    h ^= step * 0x165667b19e3779f9ULL;
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 32;
    return uint32_t(h % (uint64_t(kVocab) - 1)) + 1;
}

void fill_drafts(Engine &e, SeqState &s, unsigned count, bool greedy, uint32_t anchor, uint64_t step) {
    s.pending_draft_count = count;
    for (unsigned j = 0; j < count; ++j) s.pending_drafts[j] = model_token(anchor, j, step);
    s.pending_q_deterministic = greedy;
    s.pending_q_probs.clear();
    s.pending_q_sparse.clear();
    spec_q_release(e, s);
    if (greedy) return;
    if (g_drafter.arch == Arch::DSpine2) {
        s.pending_q_sparse.resize(count);
        for (unsigned j = 0; j < count; ++j) {
            auto &row = s.pending_q_sparse[j];
            row.count = 1;
            row.ids[0] = s.pending_drafts[j];
            row.probs[0] = 1.0;
        }
    } else {
        s.pending_q_probs.assign(size_t(count) * kVocab, 0.0);
        for (unsigned j = 0; j < count; ++j)
            s.pending_q_probs[size_t(j) * kVocab + s.pending_drafts[j]] = 1.0;
    }
}

// MIRROR of run_drafts_budgeted's per-group accounting plus dspine2_draft_batch::finish_hybrid
// (reference-v8/kernels/runtime/src/spec.cpp:1431 and dspine2.cpp:1900-1930). The device drafter
// itself is not executed; only its host-side group/budget arithmetic is reproduced, and the real
// dspine2_hybrid_suffix_extend runs on top of it.
hm_engine_status_t flush_dspine2(Engine &e, const Dspine2Batch &group, bool greedy, uint64_t step,
                                 uint32_t group_rows) {
    if (g_drafter.hybrid_reserved < group_rows) return HM_ENGINE_E_PROTOCOL;
    g_drafter.hybrid_reserved -= group_rows;
    const uint32_t active = g_drafter.active_decodes ? g_drafter.active_decodes : group.size;
    const double min_cum = dspine2_stream_min_cum_prob(e.dspine2_min_cum_prob, active);
    g_drafter.last_min_cum_prob = min_cum;
    for (uint32_t b = 0; b < group.size; ++b) {
        const auto &s = group.slots[b];
        auto &seq = *e.slot_seq[s.slot];
        unsigned count = s.count;
        if (g_drafter.underproduce && count > 1) --count;
        unsigned produced = 0;
        double cum = 1.0;
        for (unsigned j = 0; j < count; ++j) {
            cum *= g_drafter.confidence;
            if (j && min_cum > 0.0 && cum < min_cum) break;
            ++produced;
        }
        if (!produced) produced = 1;
        fill_drafts(e, seq, produced, greedy, s.anchor, step);
    }
    uint32_t old_group_rows = 0, cur_rows = 0;
    Dspine2HybridBudget hb{};
    hb.has_slot_max_drafts = g_drafter.have_slot_limits;
    for (uint32_t b = 0; b < group.size; ++b) {
        const auto slot_idx = group.slots[b].slot;
        const auto &seq = *e.slot_seq[slot_idx];
        if (seq.pending_draft_count > group.slots[b].count || group.slots[b].count > kDspine2Block)
            return HM_ENGINE_E_PROTOCOL;
        old_group_rows += 1u + group.slots[b].count;
        cur_rows += 1u + seq.pending_draft_count;
        if (hb.has_slot_max_drafts) {
            if (slot_idx >= g_drafter.slot_max_drafts.size()) return HM_ENGINE_E_PROTOCOL;
            hb.slot_max_drafts[b] = g_drafter.slot_max_drafts[slot_idx];
        }
    }
    const uint32_t freed = old_group_rows - cur_rows;
    const uint32_t committed = g_drafter.hybrid_used + cur_rows + g_drafter.hybrid_reserved;
    hb.global_room = g_drafter.global_room + freed;
    hb.hybrid_room = committed < kDspine2HybridMaxRows ? kDspine2HybridMaxRows - committed : 0u;
    hm_engine_status_t st = dspine2_hybrid_suffix_extend(e, group, greedy, &hb);
    if (st != HM_ENGINE_OK) return st;
    uint32_t new_group_rows = 0;
    for (uint32_t b = 0; b < group.size; ++b)
        new_group_rows += 1u + e.slot_seq[group.slots[b].slot]->pending_draft_count;
    if (new_group_rows > g_drafter.global_room + old_group_rows) return HM_ENGINE_E_PROTOCOL;
    g_drafter.global_room = (g_drafter.global_room + old_group_rows) - new_group_rows;
    g_drafter.hybrid_used += new_group_rows;
    g_drafter.hybrid_ext += new_group_rows - cur_rows;
    g_drafter.rows += cur_rows - group.size; // learned drafts only
    // DSpine2 pass 1 is a fixed 8-row block per slot; the tail adds at most
    // (max granted in the group - 1) steps over every slot (dspine2.cpp:1905-1990).
    uint32_t eff_max = 0;
    for (uint32_t b = 0; b < group.size; ++b) eff_max = std::max(eff_max, group.slots[b].count);
    g_drafter.work_rows += uint64_t(group.size) * kDspine2Rows;
    g_drafter.work_rows += uint64_t(eff_max > 1 ? eff_max - 1 : 0) * group.size;
    ++g_drafter.groups;
    return HM_ENGINE_OK;
}

hm_engine_status_t model_run(Engine &e, const DraftBatch &batch, uint64_t step) {
    ++g_drafter.calls;
    g_drafter.step = step;
    if (g_drafter.eager) {
        // MIRROR of run_drafts' local budget (spec.cpp:1477).
        uint32_t total_rows = 0;
        for (unsigned i = 0; i < batch.size; ++i) total_rows += 1u + batch.slots[i].count;
        g_drafter.hybrid_reserved = total_rows;
        g_drafter.global_room = total_rows < kSpecBatchRows ? kSpecBatchRows - total_rows : 0u;
        g_drafter.hybrid_used = 0;
        g_drafter.active_decodes = batch.size;
        g_drafter.have_slot_limits = false;
    }
    if (g_drafter.arch == Arch::DSpark) {
        // MIRROR of run_drafts' DSpark grouping (spec.cpp:1486): groups of kDsparkSlots.
        for (unsigned first = 0; first < batch.size; first += kDsparkSlots) {
            DsparkBatch group;
            group.size = std::min(kDsparkSlots, batch.size - first);
            for (unsigned j = 0; j < group.size; ++j) {
                const auto &s = batch.slots[first + j];
                group.slots[j] = {group.rows, s.count, s.anchor, s.slot, s.pos};
                group.rows += s.count;
                group.width = std::max(group.width, s.window() + s.count);
            }
            ++g_drafter.groups;
            g_drafter.rows += group.rows;
            g_drafter.work_rows += group.rows; // DSpark work scales with the granted count
            for (unsigned j = 0; j < group.size; ++j) {
                const auto &s = group.slots[j];
                auto &seq = *e.slot_seq[s.slot];
                unsigned count = s.count;
                if (g_drafter.underproduce && count > 1) --count;
                fill_drafts(e, seq, count, spec_greedy(seq.sp), s.anchor, step);
            }
        }
        return HM_ENGINE_OK;
    }
    for (bool greedy : {true, false}) {
        DflyBatch dfly;
        Dspine2Batch dsp;
        uint32_t group_rows = 0;
        for (unsigned i = 0; i < batch.size; ++i) {
            const auto &s = batch.slots[i];
            auto &seq = *e.slot_seq[s.slot];
            if (spec_greedy(seq.sp) != greedy) continue;
            if (g_drafter.arch == Arch::DFly) {
                if (!dfly.add(s, nullptr, nullptr)) return HM_ENGINE_E_PROTOCOL;
                if (dfly.size == kDflySlots) {
                    ++g_drafter.groups;
                    g_drafter.rows += dfly.noise_rows;
                    g_drafter.work_rows += uint64_t(dfly.size) * kDflyRows; // fixed block per slot
                    for (unsigned j = 0; j < dfly.size; ++j) {
                        auto &q = *e.slot_seq[dfly.slots[j].slot];
                        unsigned count = dfly.slots[j].count;
                        if (g_drafter.underproduce && count > 1) --count;
                        fill_drafts(e, q, count, greedy, dfly.slots[j].anchor, step);
                    }
                    dfly = {};
                }
            } else {
                if (!dsp.add(s, nullptr, nullptr)) return HM_ENGINE_E_PROTOCOL;
                group_rows += 1u + s.count;
                if (dsp.size == kDspine2Slots) {
                    hm_engine_status_t st = flush_dspine2(e, dsp, greedy, step, group_rows);
                    if (st != HM_ENGINE_OK) return st;
                    dsp = {};
                    group_rows = 0;
                }
            }
        }
        if (g_drafter.arch == Arch::DFly && dfly.size) {
            ++g_drafter.groups;
            g_drafter.rows += dfly.noise_rows;
            g_drafter.work_rows += uint64_t(dfly.size) * kDflyRows;
            for (unsigned j = 0; j < dfly.size; ++j) {
                auto &q = *e.slot_seq[dfly.slots[j].slot];
                unsigned count = dfly.slots[j].count;
                if (g_drafter.underproduce && count > 1) --count;
                fill_drafts(e, q, count, greedy, dfly.slots[j].anchor, step);
            }
        }
        if (g_drafter.arch == Arch::DSpine2 && dsp.size) {
            hm_engine_status_t st = flush_dspine2(e, dsp, greedy, step, group_rows);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    return HM_ENGINE_OK;
}

// ------------------------------------------------------------------ scorer (synthetic, post-freeze)
bool g_plan_frozen = false;
uint64_t g_scorer_calls_before_freeze = 0;

uint32_t draw_accepted(Stream &st, unsigned drafts) {
    if (!g_plan_frozen) ++g_scorer_calls_before_freeze;
    uint32_t accepted = 0;
    for (unsigned j = 0; j < drafts; ++j) {
        st.rng = st.rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u = double((st.rng >> 11) & ((uint64_t(1) << 53) - 1)) / double(uint64_t(1) << 53);
        if (u >= st.p_accept) break;
        ++accepted;
    }
    return accepted;
}

// ------------------------------------------------------------------ invariants
struct Invariants {
    uint64_t checked = 0, failed = 0;
    std::string first_failure;
    void check(bool ok, const char *what) {
        ++checked;
        if (ok) return;
        ++failed;
        if (first_failure.empty()) first_failure = what;
        std::fprintf(stderr, "INVARIANT FAILED: %s\n", what);
    }
};
Invariants g_inv;

void check_plan(const StepPlan &plan, const hm_step_batch_t &batch, const char *tag) {
    uint32_t total = 0;
    bool per_slot_ok = true;
    for (const auto &sm : plan.slots) {
        total += sm.token_count;
        if (sm.token_count > kSpecMaxRows) per_slot_ok = false;
    }
    g_inv.check(plan.rows.size() == total, "plan rows equal the sum of slot token counts");
    g_inv.check(plan.rows.size() <= size_t(kSpecBatchRows) || !plan.spec_verify,
                "verify plan rows stay inside kSpecBatchRows");
    g_inv.check(per_slot_ok, "each slot stays inside kSpecMaxRows");
    if (plan.spec_verify && plan.slots.size() > 1)
        g_inv.check(valid_spec_batch(plan), "multi-slot verify plan passes valid_spec_batch");
    // frozen broadcast round trip
    std::vector<uint32_t> words;
    bool wire_ok = plan_build_words(plan, words) == HM_ENGINE_OK;
    StepPlan parsed;
    if (wire_ok) plan_parse_words(words, parsed);
    bool same = wire_ok && parsed.slots.size() == plan.slots.size() &&
                parsed.rows.size() == plan.rows.size() && parsed.spec_verify == plan.spec_verify;
    if (same)
        for (size_t i = 0; i < plan.rows.size(); ++i)
            if (parsed.rows[i].token_id != plan.rows[i].token_id ||
                parsed.rows[i].abs_pos != plan.rows[i].abs_pos ||
                parsed.rows[i].slot_index != plan.rows[i].slot_index) {
                same = false;
                break;
            }
    g_inv.check(same, "frozen plan survives plan_build_words -> plan_parse_words");
    (void)batch;
    (void)tag;
}

// ------------------------------------------------------------------ scenario
struct Totals {
    uint64_t steps = 0, spec_steps = 0, plain_steps = 0;
    uint64_t verified_rows = 0, drafter_rows = 0, hybrid_ext = 0, groups = 0, work_rows = 0;
    uint64_t learned_granted = 0, suffix_granted = 0;
    uint64_t model_emitted = 0, model_accepted = 0;
    uint64_t offer_active_max = 0, verify_active_max = 0;
    double min_cum_prob_last = 0.0;
};

void seed_history(SeqState &s, int mode, bool index, uint32_t id) {
    if (mode == 0) return;
    if (mode == 1) { // repetitive: the target keeps emitting a short cycle
        for (unsigned j = 0; j < 64; ++j) s.history.append(100 + j % 8, index);
        return;
    }
    // adversarial but reachable: ragged per-stream shapes
    switch (id % 4) {
    case 0: break; // no history at all
    case 1: // shorter than suffix_min + 6
        for (unsigned j = 0; j < 5; ++j) s.history.append(j, index);
        break;
    case 2: // begin == end, as after a cold prefix restore (prefix.cpp:757)
        for (unsigned j = 0; j < 40; ++j) s.history.append(7, index);
        s.history.begin = s.history.end;
        break;
    default: // all-zero tokens, long enough to match
        for (unsigned j = 0; j < 96; ++j) s.history.append(0, index);
        break;
    }
}

void run_scenario(const Scenario &sc, FILE *out) {
    Engine &e = E();
    e.seqs.clear();
    e.seeds.clear();
    e.pending_prefix.clear();
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    e.last_step_id = 0;
    e.cfg.rank = 0;
    e.adaptive = sc.adaptive && sc.arm != 2;
    e.spec_max_active = sc.max_active;
    e.spec_multi_k = sc.multi_k;
    e.dspark_k = sc.dspark_k;
    e.dspine2_k = sc.dspine2_k;
    e.suffix_limit = sc.suffix ? sc.suffix_limit : 0;
    e.suffix_min = sc.suffix_min;
    e.spec_q_logits = nullptr;
    e.spec_q_slab_mask = 0;
    e.fabric.connected = false;
    e.dspine2_min_cum_prob = 0.30f;
    e.w.dfly.reset();
    e.w.dspine2.reset();
    if (sc.arch == Arch::DFly) e.w.dfly = std::make_unique<ModelWeights::DflyW>();
    if (sc.arch == Arch::DSpine2) e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();

    std::vector<SeqState> seqs(sc.sessions);
    std::vector<Stream> streams(sc.sessions);
    for (unsigned i = 0; i < sc.sessions; ++i) {
        SeqState &s = seqs[i];
        s = SeqState{};
        s.seq_id = i + 1;
        s.slot = int(i);
        s.active = true;
        s.processed = 0;
        s.emitted = 0;
        s.sp = SampleParams{};
        s.sp.temperature = sc.sampled ? 0.7f : 0.f;
        s.sp.flags = 1u;
        s.sp.max_tokens = 0;
        s.ema_accept = 3.f;
        s.reject_streak = 0;
        s.backoff_steps = 0;
        s.suffix_hit = false;
        seed_history(s, sc.history, e.suffix_limit != 0, i);
        e.seqs[s.seq_id] = &s;
        e.slot_seq[s.slot] = &s;
        Stream &st = streams[i];
        st.seq = &s;
        st.id = s.seq_id;
        st.arrive = sc.staggered ? i * sc.stagger_gap : 0;
        st.live = false;
        st.prefilled = false;
        st.last_token = 400 + i;
        st.p_accept = sc.p_accept;
        st.rng = sc.seed * 1000003ULL + i * 7919ULL + 1;
    }

    g_drafter = Drafter{};
    g_drafter.arch = sc.arch;
    g_drafter.underproduce = sc.underproduce;
    g_drafter.slot_max_drafts.assign(kMaxSeqSlots, 0);
    Totals tot;

#ifdef B08_PATCHED
    b08::Policy *policy = (sc.arm == 1) ? b08::install_policy() : nullptr;
    if (policy) {
        policy->reset(sc.sessions);
        policy->set_engine(&e);
    } else {
        b08::disable_policy();
    }
#endif

    for (unsigned step = 0; step < sc.steps; ++step) {
        ++tot.steps;
        // ---- control-plane shaped batch
        hm_step_batch_t batch{};
        batch.abi_version = HM_ENGINE_ABI_VERSION;
        batch.world_size = HM_ENGINE_WORLD_SIZE;
        batch.step_id = e.last_step_id + 1; // the engine expects last_step_id + 1
        batch.flags = sc.prefill_ring ? kPrefillRing : 0u;
        uint32_t n_slots = 0, n_tokens = 0, decodes = 0, prefill_rows = 0;
        std::vector<uint32_t> ring;
        std::vector<unsigned> prefill_slots; // streams whose prefill finished in this step
        for (unsigned i = 0; i < sc.sessions; ++i) {
            Stream &st = streams[i];
            if (step < st.arrive) continue;
            if (!st.live) st.live = true;
            auto &slot = batch.slots[n_slots];
            slot.seq_id = st.id;
            if (!st.prefilled) {
                slot.kind = 1;
                slot.flags = 1u | 2u;
                slot.pos = st.seq->processed;
                slot.token_count = uint16_t(sc.prefill_tokens);
                slot.token_offset = uint16_t(n_tokens);
                for (unsigned t = 0; t < sc.prefill_tokens; ++t) {
                    uint32_t tok = 300 + i * 16 + t;
                    if (sc.prefill_ring) ring.push_back(tok);
                    else batch.inline_tokens[n_tokens + t] = tok;
                }
                n_tokens += sc.prefill_tokens;
                prefill_rows += sc.prefill_tokens;
                prefill_slots.push_back(i);
            } else {
                slot.kind = 0;
                slot.flags = 1u;
                slot.pos = st.seq->processed;
                slot.token_count = 1;
                slot.token_offset = uint16_t(n_tokens);
                if (sc.prefill_ring) ring.push_back(st.last_token);
                else batch.inline_tokens[n_tokens] = st.last_token;
                n_tokens += 1;
                ++decodes;
            }
            ++n_slots;
        }
        if (!n_slots) continue;
        batch.n_slots = n_slots;
        if (sc.prefill_ring) {
            e.token_ring[0] = ring;
            batch.token_ring_slot = 0;
            batch.token_ring_offset = 0;
            batch.token_ring_count = uint32_t(ring.size());
            batch.n_inline_tokens = 0;
        } else {
            batch.n_inline_tokens = n_tokens;
        }
        tot.verify_active_max = std::max<uint64_t>(tot.verify_active_max, decodes);

        // ---- real plan build (learned draft counts decided here, then frozen)
        StepPlan plan;
#ifdef B08_PATCHED
        if (policy) policy->begin_step(step, decodes, prefill_rows, n_slots);
#endif
        hm_engine_status_t st = step_plan_build(e, batch, plan);
        g_inv.check(st == HM_ENGINE_OK, "step_plan_build returns OK");
        e.last_step_id = batch.step_id;
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr, "step_plan_build status %d at step %u\n", int(st), step);
            break;
        }
        check_plan(plan, batch, sc.name.c_str());
        if (plan.spec_verify) ++tot.spec_steps; else ++tot.plain_steps;
        g_plan_frozen = true;

        // ---- deferred drafts are resolved against the frozen plan
        if (plan.spec_verify && e.suffix_limit) {
            g_drafter.base_rows = uint32_t(plan.rows.size());
            g_drafter.active_decodes = decodes;
            g_drafter.global_room = kSpecBatchRows - std::min<uint32_t>(kSpecBatchRows, g_drafter.base_rows);
            g_drafter.hybrid_used = 0;
            g_drafter.hybrid_reserved = 0;
            g_drafter.have_slot_limits = true;
            for (const auto &sm : plan.slots)
                if (sm.deferred) g_drafter.hybrid_reserved += sm.token_count;
            for (const auto &sm : plan.slots) {
                if (!sm.deferred) continue;
                SeqState *s = e.seqs.at(sm.seq_id);
                // MIRROR of resolve_drafts' slot_max_allowed (spec.cpp:1273)
                const uint32_t ctx_rem = sm.pos < uint32_t(HM_CONTEXT_MAX) ? uint32_t(HM_CONTEXT_MAX) - sm.pos : 0u;
                const uint32_t out_rem = sm.sp.max_tokens == 0
                                             ? kSpecMaxRows
                                             : (s->emitted < sm.sp.max_tokens ? sm.sp.max_tokens - s->emitted : 0u);
                const uint32_t slot_max_tokens = std::min({kSpecMaxRows, ctx_rem, out_rem,
                                                           std::max<uint32_t>(sm.token_count - 1u + 1u, kDspine2HybridMaxRows)});
                const uint32_t live_cap = slot_max_tokens > 1u ? slot_max_tokens - 1u : 0u;
                g_drafter.slot_max_drafts[s->slot] =
                    (e.adaptive && s->backed_off()) ? std::min(sm.token_count - 1u, live_cap) : live_cap;
            }
            uint64_t rows_before = plan.rows.size();
            g_drafter.eager = false;
            st = resolve_drafts(e, plan, model_run);
            g_inv.check(st == HM_ENGINE_OK, "resolve_drafts honours the frozen plan");
            if (st != HM_ENGINE_OK) {
                std::fprintf(stderr, "resolve_drafts status %d at step %u\n", int(st), step);
                break;
            }
            g_inv.check(plan.rows.size() <= size_t(kSpecBatchRows), "resolved rows stay inside kSpecBatchRows");
            (void)rows_before;
        }

        // ---- per-stream bookkeeping from the frozen plan
        uint32_t base = 0;
        for (size_t si = 0; si < plan.slots.size(); ++si) {
            const auto &sm = plan.slots[si];
            const auto &bslot = batch.slots[si]; // plan slots are pushed in batch order
            base += sm.token_count;
            if (sm.kind == 3) continue;
            Stream *stp = nullptr;
            for (auto &cand : streams)
                if (cand.id == sm.seq_id) stp = &cand;
            if (!stp) continue;
            Stream &stream = *stp;
            SeqState &s = *stream.seq;
            unsigned drafts = sm.token_count ? sm.token_count - 1u : 0u;
            bool suffix_only = sm.draft_source != 0;
            if (sm.kind == 1) {
                stream.prefilled = true;
                stream.verified_rows += sm.token_count;
                s.processed += sm.token_count;
                for (unsigned t = 0; t < sm.token_count; ++t) {
                    uint32_t tok = (sc.prefill_ring ? ring[bslot.token_offset + t]
                                                    : batch.inline_tokens[bslot.token_offset + t]);
                    if (sc.history == 1) tok = 100 + (s.history.end % 8);
                    s.history.append(tok, e.suffix_limit != 0);
                    stream.last_token = tok;
                }
                continue;
            }
            tot.verified_rows += sm.token_count;
            stream.verified_rows += sm.token_count;
            if (suffix_only) {
                stream.granted_suffix += drafts;
                tot.suffix_granted += drafts;
            } else {
                stream.granted_learned += drafts;
                tot.learned_granted += drafts;
                if (stream.first_grant_step == UINT64_MAX && drafts) stream.first_grant_step = step;
            }
            // eligibility for the "no learned draft" statistics
            bool eligible = !s.finished && (s.sp.flags & 1u) && s.processed < HM_CONTEXT_MAX - 1;
            if (eligible) {
                ++stream.eligible_steps;
                if (s.backed_off()) ++stream.backed_off_steps;
                if (!drafts || suffix_only) {
                    ++stream.zero_steps;
                    ++stream.zero_run;
                    stream.max_zero_run = std::max(stream.max_zero_run, stream.zero_run);
                } else {
                    stream.zero_run = 0;
                }
            }
            // ---- scorer: acceptance is drawn only now, after the plan is frozen
            unsigned accepted = drafts ? draw_accepted(stream, drafts) : 0;
            uint32_t valid_rows = accepted + 1u;
            stream.model_accepted += accepted;
            stream.model_emitted += valid_rows;
            tot.model_accepted += accepted;
            tot.model_emitted += valid_rows;
            s.observe(sm.token_count, valid_rows);
            s.processed += valid_rows;
            for (uint32_t t = 0; t < valid_rows; ++t) {
                uint32_t tok = (t < drafts) ? s.pending_drafts[t] : model_token(stream.last_token, 0, step + t);
                if (sc.history == 1) tok = 100 + (s.history.end % 8);
                if (sc.history == 2) tok = (stream.id % 4 == 3) ? 0u : tok;
                s.history.append(tok, e.suffix_limit != 0);
                stream.last_token = tok;
                ++s.emitted;
            }
            s.pending_draft_count = 0;
            s.pending_q_probs.clear();
            s.pending_q_sparse.clear();
            spec_q_release(e, s);
            s.pending_q_deterministic = false;
            s.suffix_hit = false;
        }
        g_plan_frozen = false;

        // ---- offers for the next step (mirrors forward.cpp:3350-3358)
        DraftRequest requests[kSpecSlots];
        unsigned pending = 0, prefill_ready = 0;
        for (unsigned i = 0; i < sc.sessions; ++i) {
            Stream &st = streams[i];
            if (!st.live) continue;
            bool was_prefill = std::find(prefill_slots.begin(), prefill_slots.end(), i) != prefill_slots.end();
            if (!st.prefilled && !was_prefill) continue;
            SeqState &s = *st.seq;
            if (s.finished || !(s.sp.flags & 1u)) continue;
            if (pending >= kSpecSlots) break;
            requests[pending++] = {&s, st.last_token};
            if (was_prefill) ++prefill_ready; // forward.cpp:3357
        }
        if (!pending) continue;
        const unsigned next_active = std::min<unsigned>(kSpecSlots, decodes + prefill_ready);
        tot.offer_active_max = std::max<uint64_t>(tot.offer_active_max, next_active);
#ifdef B08_PATCHED
        if (policy) policy->begin_offer(step, next_active, pending);
#endif
        if (e.suffix_limit) {
            st = propose_batch(e, {requests, pending}, next_active, batch.step_id);
            g_inv.check(st == HM_ENGINE_OK, "propose_batch (deferred) returns OK");
        } else {
            DraftBatch db;
            st = plan_drafts(e, {requests, pending}, next_active, db, 0);
            g_inv.check(st == HM_ENGINE_OK, "plan_drafts (eager) returns OK");
            if (st == HM_ENGINE_OK && db.size) {
                g_drafter.eager = true;
                st = model_run(e, db, batch.step_id);
                g_drafter.eager = false;
                g_inv.check(st == HM_ENGINE_OK, "model drafter (eager) returns OK");
            }
        }
#ifdef B08_PATCHED
        if (policy) policy->end_step();
#endif
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr, "offer stage status %d at step %u\n", int(st), step);
            break;
        }
    }

    tot.drafter_rows = g_drafter.rows;
    tot.hybrid_ext = g_drafter.hybrid_ext;
    tot.groups = g_drafter.groups;
    tot.work_rows = g_drafter.work_rows;
    tot.min_cum_prob_last = g_drafter.last_min_cum_prob;

    // ---- report
    uint64_t min_granted = UINT64_MAX, max_granted = 0, sum_granted = 0;
    uint64_t slowest_granted = 0, slowest_emitted = UINT64_MAX;
    uint64_t worst_zero_run = 0, eligible_total = 0;
    for (const auto &st : streams) {
        min_granted = std::min(min_granted, st.granted_learned);
        max_granted = std::max(max_granted, st.granted_learned);
        sum_granted += st.granted_learned;
        worst_zero_run = std::max(worst_zero_run, st.max_zero_run);
        eligible_total += st.eligible_steps;
        if (st.model_emitted < slowest_emitted) {
            slowest_emitted = st.model_emitted;
            slowest_granted = st.granted_learned;
        }
    }
    double jain = 0.0;
    if (sc.sessions) {
        double s1 = double(sum_granted), s2 = 0.0;
        for (const auto &st : streams) s2 += double(st.granted_learned) * double(st.granted_learned);
        jain = s2 > 0 ? (s1 * s1) / (double(sc.sessions) * s2) : 0.0;
    }
#ifdef B08_PATCHED
    if (policy)
        std::fprintf(out,
                     "    policy: calls=%" PRIu64 " topups=%" PRIu64 " rejected=%" PRIu64
                     " src_granted=%" PRIu64 " alt_granted=%" PRIu64 " dominance_violations=%" PRIu64 "\n",
                     policy->calls(), policy->topups(), policy->rejected(), policy->src_total(),
                     policy->alt_total(), policy->dominance_violations());
#endif
    std::fprintf(out,
                 "%-28s %-8s arm=%d n=%-3u steps=%-4u spec=%-4" PRIu64 " learned=%-6" PRIu64
                 " suffix=%-6" PRIu64 " rows=%-7" PRIu64 " draft_rows=%-7" PRIu64 " work=%-7" PRIu64
                 " ext=%-5" PRIu64
                 " groups=%-4" PRIu64 " min/stream=%-5" PRIu64 " max/stream=%-5" PRIu64
                 " worst_zero_run=%-4" PRIu64 " jain=%.3f slowest_granted=%-5" PRIu64
                 " model_emit=%-7" PRIu64 " min_cum=%.4f\n",
                 sc.name.c_str(), arch_name(sc.arch), sc.arm, sc.sessions, sc.steps, tot.spec_steps,
                 tot.learned_granted, tot.suffix_granted, tot.verified_rows, tot.drafter_rows,
                 tot.work_rows, tot.hybrid_ext, tot.groups, min_granted == UINT64_MAX ? 0 : min_granted,
                 max_granted,
                 worst_zero_run, jain, slowest_granted, tot.model_emitted, tot.min_cum_prob_last);
    (void)eligible_total;
}

// ------------------------------------------------------------------ single-step probe
struct Probe {
    unsigned sessions;
    bool suffix;
    bool adaptive;
    unsigned max_active, multi_k;
    int arm;
    Arch arch;
};

void run_probe(const Probe &p, FILE *out) {
    Engine &e = E();
    e.seqs.clear();
    e.seeds.clear();
    e.pending_prefix.clear();
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    e.last_step_id = 0;
    e.cfg.rank = 0;
    e.adaptive = p.adaptive;
    e.spec_max_active = p.max_active;
    e.spec_multi_k = p.multi_k;
    e.dspark_k = 5;
    e.dspine2_k = 8;
    e.suffix_limit = p.suffix ? 128 : 0;
    e.suffix_min = 4;
    e.spec_q_logits = nullptr;
    e.fabric.connected = false;
    e.w.dfly.reset();
    e.w.dspine2.reset();
    if (p.arch == Arch::DFly) e.w.dfly = std::make_unique<ModelWeights::DflyW>();
    if (p.arch == Arch::DSpine2) e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
    std::vector<SeqState> seqs(p.sessions);
    std::vector<Stream> streams(p.sessions);
    DraftRequest requests[kSpecSlots];
    for (unsigned i = 0; i < p.sessions; ++i) {
        SeqState &s = seqs[i];
        s = SeqState{};
        s.seq_id = i + 1;
        s.slot = int(i);
        s.active = true;
        s.processed = 128;
        s.sp = SampleParams{};
        s.sp.temperature = 0.f;
        s.sp.flags = 1u;
        s.ema_accept = 3.f;
        e.seqs[s.seq_id] = &s;
        e.slot_seq[s.slot] = &s;
        streams[i].seq = &s;
        streams[i].id = s.seq_id;
        streams[i].last_token = 400 + i;
        requests[i] = {&s, 400 + i};
    }
    g_drafter = Drafter{};
    g_drafter.arch = p.arch;
    g_drafter.slot_max_drafts.assign(kMaxSeqSlots, 0);

#ifdef B08_PATCHED
    b08::Policy *policy = (p.arm == 1) ? b08::install_policy() : nullptr;
    if (policy) {
        policy->reset(p.sessions);
        policy->set_engine(&e);
    } else {
        b08::disable_policy();
    }
#endif

    // offer stage
    unsigned offer_granted_total = 0, offer_slots = 0;
    if (p.suffix) {
#ifdef B08_PATCHED
        if (policy) policy->begin_offer(0, p.sessions, p.sessions);
#endif
        hm_engine_status_t st = propose_batch(e, {requests, p.sessions}, p.sessions, 1);
        g_inv.check(st == HM_ENGINE_OK, "probe propose_batch OK");
        for (unsigned i = 0; i < p.sessions; ++i)
            if (seqs[i].offer.count) {
                ++offer_slots;
                offer_granted_total += seqs[i].offer.count;
            }
    } else {
        DraftBatch db;
#ifdef B08_PATCHED
        if (policy) policy->begin_offer(0, p.sessions, p.sessions);
#endif
        hm_engine_status_t st = plan_drafts(e, {requests, p.sessions}, p.sessions, db, 0);
        g_inv.check(st == HM_ENGINE_OK, "probe plan_drafts OK");
        if (st == HM_ENGINE_OK && db.size) {
            g_drafter.eager = true;
            model_run(e, db, 1);
            g_drafter.eager = false;
            offer_slots = db.size;
            offer_granted_total = db.rows;
        }
    }
#ifdef B08_PATCHED
    if (policy) policy->end_step();
#endif

    // verify stage: one decode slot per session
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    e.last_step_id = 1; // the offer above was made at step 1; resolve needs offer.step < plan.step_id
    batch.step_id = e.last_step_id + 1;
    batch.n_slots = p.sessions;
    batch.n_inline_tokens = p.sessions;
    for (unsigned i = 0; i < p.sessions; ++i) {
        auto &slot = batch.slots[i];
        slot.seq_id = i + 1;
        slot.kind = 0;
        slot.flags = 1;
        slot.pos = seqs[i].processed;
        slot.token_count = 1;
        slot.token_offset = uint16_t(i);
        batch.inline_tokens[i] = 400 + i;
    }
    StepPlan plan;
#ifdef B08_PATCHED
    if (policy) policy->begin_step(0, p.sessions, 0, p.sessions);
#endif
    hm_engine_status_t st = step_plan_build(e, batch, plan);
    g_inv.check(st == HM_ENGINE_OK, "probe step_plan_build OK");
    unsigned verify_slots = 0, verify_drafts = 0, deferred = 0;
    if (st == HM_ENGINE_OK) {
        check_plan(plan, batch, "probe");
        for (const auto &sm : plan.slots) {
            if (sm.token_count > 1) ++verify_slots;
            verify_drafts += sm.token_count ? sm.token_count - 1u : 0u;
            if (sm.deferred) ++deferred;
        }
        if (plan.spec_verify && e.suffix_limit) {
            g_drafter.base_rows = uint32_t(plan.rows.size());
            g_drafter.active_decodes = p.sessions;
            g_drafter.global_room = kSpecBatchRows - std::min<uint32_t>(kSpecBatchRows, g_drafter.base_rows);
            g_drafter.hybrid_used = 0;
            g_drafter.hybrid_reserved = 0;
            g_drafter.have_slot_limits = true;
            for (const auto &sm : plan.slots)
                if (sm.deferred) g_drafter.hybrid_reserved += sm.token_count;
            for (const auto &sm : plan.slots) {
                if (!sm.deferred) continue;
                SeqState *s = e.seqs.at(sm.seq_id);
                const uint32_t ctx_rem = sm.pos < uint32_t(HM_CONTEXT_MAX) ? uint32_t(HM_CONTEXT_MAX) - sm.pos : 0u;
                const uint32_t out_rem = kSpecMaxRows;
                const uint32_t slot_max_tokens = std::min({kSpecMaxRows, ctx_rem, out_rem,
                                                           std::max<uint32_t>(sm.token_count, kDspine2HybridMaxRows)});
                const uint32_t live_cap = slot_max_tokens > 1u ? slot_max_tokens - 1u : 0u;
                g_drafter.slot_max_drafts[s->slot] = live_cap;
            }
            st = resolve_drafts(e, plan, model_run);
            g_inv.check(st == HM_ENGINE_OK, "probe resolve_drafts OK");
            if (st != HM_ENGINE_OK)
                std::fprintf(stderr, "probe resolve_drafts status %d (arch=%s n=%u)\n", int(st),
                             arch_name(p.arch), p.sessions);
        }
    }
#ifdef B08_PATCHED
    if (policy) policy->end_step();
#endif
    std::fprintf(out,
                 "probe arch=%-8s n=%-3u %s arm=%d offer_slots=%-3u offer_drafts=%-4u "
                 "verify=%d verify_slots=%-3u verify_drafts=%-4u rows=%-4zu deferred=%-3u "
                 "draft_rows=%-5" PRIu64 " work=%-5" PRIu64 " ext=%-4" PRIu64 " min_cum=%.4f\n",
                 arch_name(p.arch), p.sessions, p.suffix ? "deferred" : "eager   ", p.arm, offer_slots,
                 offer_granted_total, plan.spec_verify, verify_slots, verify_drafts, plan.rows.size(),
                 deferred, g_drafter.rows, g_drafter.work_rows, g_drafter.hybrid_ext,
                 g_drafter.last_min_cum_prob);
}

// ------------------------------------------------------------------ negative controls
struct ControlResult {
    int failures = 0;
    void expect(bool ok, const char *what) {
        std::fprintf(stdout, "control %-58s %s\n", what, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
};

// A hand-built plan that exceeds the row budget must be rejected by the real validator, and a
// small well-formed plan must pass. Without both directions the check proves nothing.
void control_plan_validation(ControlResult &cr) {
    auto build = [](uint32_t slots, uint32_t rows_per_slot, uint32_t first_pos) {
        StepPlan plan;
        plan.step_id = 1;
        plan.spec_verify = 1;
        for (uint32_t s = 0; s < slots; ++s) {
            SlotMeta sm{};
            sm.seq_id = s + 1;
            sm.pos = first_pos;
            sm.token_count = rows_per_slot;
            sm.kind = 0;
            sm.sp.flags = 1u;
            plan.slots.push_back(sm);
        }
        uint32_t base = 0;
        for (uint32_t s = 0; s < slots; ++s) {
            for (uint32_t j = 0; j < rows_per_slot; ++j) {
                RowPlan rp{};
                rp.seq_id = s + 1;
                rp.abs_pos = first_pos + j;
                rp.token_id = 5;
                rp.kind = 0;
                rp.slot_index = s;
                rp.image_embed_row = UINT32_MAX;
                rp.flags = 3u; // every row of a verify slot carries engram+emit+verify bits
                plan.rows.push_back(rp);
                if (j && base + j - 1 < kSpecCompMaxRows) plan.spec_drafts[base + j - 1] = 5;
            }
            base += rows_per_slot;
        }
        return plan;
    };
    StepPlan good = build(2, 3, 10);
    cr.expect(valid_spec_batch(good), "small well-formed verify plan is accepted");
    StepPlan over = build(2, 300, 10);
    cr.expect(!valid_spec_batch(over), "600-row verify plan is rejected (kSpecBatchRows=576)");
    StepPlan huge_slot = build(1, 600, 10);
    cr.expect(!valid_spec_batch(huge_slot), "600-row single slot is rejected (kSpecMaxRows=513)");
    std::vector<uint32_t> words;
    cr.expect(plan_build_words(good, words) == HM_ENGINE_OK && words.size() > 0,
              "accepted plan serialises for the frozen broadcast");
    StepPlan parsed;
    plan_parse_words(words, parsed);
    cr.expect(parsed.rows.size() == good.rows.size() && parsed.spec_verify == 1,
              "frozen broadcast round trip keeps rows and spec_verify");
}

// A drafter that returns fewer drafts than the frozen plan promised must be rejected by
// resolve_drafts. This is the check that keeps "counts" honest.
static hm_engine_status_t control_underproduce_run(bool underproduce, ControlResult *cr) {
    Engine &e = E();
    e.seqs.clear();
    e.seeds.clear();
    e.pending_prefix.clear();
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    e.last_step_id = 0;
    e.cfg.rank = 0;
    e.adaptive = true;
    e.spec_max_active = 3;
    e.spec_multi_k = 2;
    e.dspark_k = 5;
    e.dspine2_k = 8;
    e.suffix_limit = 128;
    e.suffix_min = 4;
    e.w.dfly.reset();
    e.w.dspine2.reset();
    g_drafter = Drafter{};
    g_drafter.arch = Arch::DSpark;
    g_drafter.slot_max_drafts.assign(kMaxSeqSlots, 0);
    std::vector<SeqState> seqs(2);
    DraftRequest requests[2];
    for (unsigned i = 0; i < 2; ++i) {
        SeqState &s = seqs[i];
        s = SeqState{};
        s.seq_id = i + 1;
        s.slot = int(i);
        s.processed = 128;
        s.sp.flags = 1u;
        s.sp.temperature = 0.f;
        s.ema_accept = 3.f;
        e.seqs[s.seq_id] = &s;
        e.slot_seq[s.slot] = &s;
        requests[i] = {&s, 400 + i};
    }
    hm_engine_status_t st = propose_batch(e, {requests, 2}, 2, 1);
    if (cr) cr->expect(st == HM_ENGINE_OK, "deferred offer for the control batch");
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    e.last_step_id = 1;
    batch.step_id = 2;
    batch.n_slots = 2;
    batch.n_inline_tokens = 2;
    for (unsigned i = 0; i < 2; ++i) {
        auto &slot = batch.slots[i];
        slot.seq_id = i + 1;
        slot.kind = 0;
        slot.flags = 1;
        slot.pos = seqs[i].processed;
        slot.token_count = 1;
        slot.token_offset = uint16_t(i);
        batch.inline_tokens[i] = 400 + i;
    }
    StepPlan plan;
    st = step_plan_build(e, batch, plan);
    if (cr) cr->expect(st == HM_ENGINE_OK && plan.spec_verify == 1, "control plan builds as a verify plan");
    g_drafter.base_rows = uint32_t(plan.rows.size());
    g_drafter.active_decodes = 2;
    g_drafter.global_room = kSpecBatchRows - std::min<uint32_t>(kSpecBatchRows, g_drafter.base_rows);
    g_drafter.hybrid_used = 0;
    g_drafter.hybrid_reserved = 0;
    for (const auto &sm : plan.slots)
        if (sm.deferred) g_drafter.hybrid_reserved += sm.token_count;
    g_drafter.underproduce = underproduce;
    return resolve_drafts(e, plan, model_run);
}

// Each run rebuilds the offers and the plan, because a rejected resolve consumes the state.
void control_underproduce(ControlResult &cr) {
    cr.expect(control_underproduce_run(true, &cr) == HM_ENGINE_E_PROTOCOL,
              "under-producing drafter is rejected (E_PROTOCOL)");
    cr.expect(control_underproduce_run(false, nullptr) == HM_ENGINE_OK,
              "an exact drafter resolves the same shape of plan");
}

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string mode = argc > 1 ? argv[1] : "all";
    FILE *out = stdout;
    std::fprintf(out, "# B08 trace: arch n path arm ... (learned drafts are opportunities, not throughput)\n");

    if (mode == "probe" || mode == "all") {
        std::fprintf(out, "## single-step probe, source defaults (spec_max_active=3, spec_multi_k=2)\n");
        for (Arch a : {Arch::DSpark, Arch::DFly, Arch::DSpine2})
            for (unsigned n : {1u, 2u, 3u, 4u, 8u, 16u})
                for (bool suffix : {false, true})
                    run_probe({n, suffix, true, 3, 2, 0, a}, out);
        std::fprintf(out, "## single-step probe, configured variants\n");
        for (Arch a : {Arch::DSpark, Arch::DFly, Arch::DSpine2}) {
            for (unsigned n : {1u, 2u, 3u, 4u, 8u, 16u}) {
                run_probe({n, true, true, 3, 3, 0, a}, out);  // multi_k=3
                run_probe({n, true, true, 8, 2, 0, a}, out);  // max_active=8
                run_probe({n, true, false, 3, 2, 2, a}, out); // always-on (adaptive=0)
            }
        }
#ifdef B08_PATCHED
        std::fprintf(out, "## single-step probe, alternate planner\n");
        for (Arch a : {Arch::DSpark, Arch::DFly, Arch::DSpine2})
            for (unsigned n : {1u, 2u, 3u, 4u, 8u, 16u})
                for (bool suffix : {false, true}) run_probe({n, suffix, true, 3, 2, 1, a}, out);
#endif
    }

    if (mode == "controls" || mode == "all") {
        std::fprintf(out, "## negative controls\n");
        ControlResult cr;
        control_plan_validation(cr);
        control_underproduce(cr);
        std::fprintf(out, "## control failures: %d\n", cr.failures);
        if (cr.failures) ++g_inv.failed;
    }

    if (mode == "loop" || mode == "all") {
        std::fprintf(out, "## closed-loop traces (synthetic acceptance drives observe(); never a speed claim)\n");
        for (Arch a : {Arch::DSpark, Arch::DFly, Arch::DSpine2}) {
            for (unsigned n : {1u, 2u, 3u, 4u, 8u, 16u}) {
                Scenario sc;
                sc.name = std::string("steady-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 96;
                sc.suffix = true;
                sc.arm = 0;
                run_scenario(sc, out);
            }
            for (unsigned n : {4u, 8u, 16u}) {
                Scenario sc;
                sc.name = std::string("stagger-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 128;
                sc.staggered = true;
                sc.stagger_gap = 6;
                sc.suffix = true;
                run_scenario(sc, out);
            }
            for (unsigned n : {2u, 8u}) {
                Scenario sc;
                sc.name = std::string("eager-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 96;
                sc.suffix = false;
                run_scenario(sc, out);
            }
            for (unsigned n : {8u}) {
                Scenario sc;
                sc.name = std::string("repetitive-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 96;
                sc.history = 1;
                run_scenario(sc, out);
                Scenario ragged;
                ragged.name = std::string("ragged-") + std::to_string(n);
                ragged.arch = a;
                ragged.sessions = n;
                ragged.steps = 96;
                ragged.history = 2;
                run_scenario(ragged, out);
            }
            {
                Scenario ring;
                ring.name = "stagger-ring-8";
                ring.arch = a;
                ring.sessions = 8;
                ring.steps = 128;
                ring.staggered = true;
                ring.stagger_gap = 6;
                ring.prefill_ring = true;
                run_scenario(ring, out);
                Scenario dk;
                dk.name = "dspine2-k3-8";
                dk.arch = a;
                dk.sessions = 8;
                dk.steps = 96;
                dk.dspine2_k = 3;
                run_scenario(dk, out);
            }
            {
                Scenario sc;
                sc.name = "k3-multik";
                sc.arch = a;
                sc.sessions = 8;
                sc.steps = 96;
                sc.multi_k = 3;
                run_scenario(sc, out);
                Scenario ma;
                ma.name = "max-active-8";
                ma.arch = a;
                ma.sessions = 8;
                ma.steps = 96;
                ma.max_active = 8;
                run_scenario(ma, out);
                Scenario always;
                always.name = "always-on";
                always.arch = a;
                always.sessions = 8;
                always.steps = 96;
                always.arm = 2;
                run_scenario(always, out);
            }
        }
#ifdef B08_PATCHED
        for (Arch a : {Arch::DSpark, Arch::DFly, Arch::DSpine2}) {
            for (unsigned n : {1u, 2u, 3u, 4u, 8u, 16u}) {
                Scenario sc;
                sc.name = std::string("alt-steady-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 96;
                sc.arm = 1;
                run_scenario(sc, out);
            }
            for (unsigned n : {4u, 8u, 16u}) {
                Scenario sc;
                sc.name = std::string("alt-stagger-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 128;
                sc.staggered = true;
                sc.stagger_gap = 6;
                sc.arm = 1;
                run_scenario(sc, out);
            }
            for (unsigned n : {2u, 8u}) {
                Scenario sc;
                sc.name = std::string("alt-eager-") + std::to_string(n);
                sc.arch = a;
                sc.sessions = n;
                sc.steps = 96;
                sc.suffix = false;
                sc.arm = 1;
                run_scenario(sc, out);
            }
            {
                Scenario sc;
                sc.name = "alt-repetitive-8";
                sc.arch = a;
                sc.sessions = 8;
                sc.steps = 96;
                sc.history = 1;
                sc.arm = 1;
                run_scenario(sc, out);
                Scenario ragged;
                ragged.name = "alt-ragged-8";
                ragged.arch = a;
                ragged.sessions = 8;
                ragged.steps = 96;
                ragged.history = 2;
                ragged.arm = 1;
                run_scenario(ragged, out);
                Scenario ring;
                ring.name = "alt-stagger-ring-8";
                ring.arch = a;
                ring.sessions = 8;
                ring.steps = 128;
                ring.staggered = true;
                ring.stagger_gap = 6;
                ring.prefill_ring = true;
                ring.arm = 1;
                run_scenario(ring, out);
                Scenario dk;
                dk.name = "alt-dspine2-k3-8";
                dk.arch = a;
                dk.sessions = 8;
                dk.steps = 96;
                dk.dspine2_k = 3;
                dk.arm = 1;
                run_scenario(dk, out);
                Scenario sampled;
                sampled.name = "alt-sampled-4";
                sampled.arch = a;
                sampled.sessions = 4;
                sampled.steps = 48;
                sampled.sampled = true;
                sampled.arm = 1;
                run_scenario(sampled, out);
            }
        }
#endif
    }

    std::fprintf(out, "## invariants: checked=%" PRIu64 " failed=%" PRIu64 " scorer_before_freeze=%" PRIu64 "\n",
                 g_inv.checked, g_inv.failed, g_scorer_calls_before_freeze);
    if (g_inv.failed) std::fprintf(out, "## first failure: %s\n", g_inv.first_failure.c_str());
    return g_inv.failed ? 1 : 0;
}
