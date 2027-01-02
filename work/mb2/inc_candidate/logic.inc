#line 12 "spec.cpp"
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
#line 944 "spec.cpp"
void TokenHistory::grow(uint32_t slot, bool index) {
    // Reserve once and double the initialized pages when full. The hash
    // table needs all buckets immediately. Prefix pages stay contiguous.
    static_assert(std::has_single_bit(capacity) && capacity % kWindow == 0);
    if (tokens.empty()) {
        tokens.reserve(capacity);
        if (index) {
            previous.reserve(capacity);
            latest.resize(capacity);
        }
    }
    const auto size = std::bit_ceil(std::max<unsigned>(kWindow, slot + 1));
    tokens.resize(size);
    if (!latest.empty()) previous.resize(size);
}

void TokenHistory::append(uint32_t token, bool index) {
    const uint32_t pos = end, slot = pos % capacity;
    if (slot >= tokens.size()) grow(slot, index);
    tokens[slot] = token;
    ++end;
    if (previous.empty()) return;
    // Roll the four-token polynomial modulo 2^64, dropping the oldest term.
    constexpr uint64_t p = 131071;
    key = key * p + token;
    if (pos - begin >= 4) key -= at(pos - 4) * (p * p * p * p);
    if (pos - begin < 3) return;
    uint32_t &head = latest[mix64(key) % capacity];
    previous[slot] = head;
    head = end;
}

uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum) {
    if (!limit || h.previous.empty() || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = std::max(h.begin,h.end > h.capacity ? h.end - h.capacity : 0u);
    uint32_t best = 0, source = 0, p = h.end;
    // Absolute end offsets expire on wrap. Bound collision work and compare actual tokens.
    for (int probe = 0; probe < 64; ++probe) {
        p = h.previous[(p - 1) % h.capacity];
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) ++n;
        if (n >= minimum && (n > best || (n == best && h.end - source < limit))) {
            best = n;
            source = p;
            if (best == 12 && h.end - source >= limit) break;
        }
    }
    if (!best) return 0;
    uint32_t cap = best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u;
    uint32_t count = std::min({limit, cap, h.end - source});
    for (uint32_t j = 0; j < count; ++j) drafts[j] = h.at(source + j);
    return count;
}

uint32_t ngram_draft_extended(const TokenHistory &h, uint32_t anchor, const uint32_t *drafts,
                              uint32_t k_ds, uint32_t *out_ext, uint32_t max_ext, uint32_t minimum) {
    if (!max_ext || !k_ds || k_ds > kDspine2Block || !drafts || !out_ext ||
        h.previous.empty() || h.latest.empty() || h.end <= h.begin || h.end - h.begin < 5u)
        return 0;
    const uint32_t min_probe = std::max<uint32_t>(4u, minimum);
    const bool has_anchor = (h.at(h.end - 1u) == anchor);
    uint32_t ext[1u + kDspine2Block];
    uint32_t ext_len = 0;
    if (!has_anchor) {
        if (anchor >= uint32_t(kVocab)) return 0;
        ext[ext_len++] = anchor;
    }
    for (uint32_t i = 0; i < k_ds; ++i) {
        if (drafts[i] >= uint32_t(kVocab)) return 0;
        ext[ext_len++] = drafts[i];
    }
    auto v_at = [&](uint32_t pos) -> uint32_t {
        return pos < h.end ? h.at(pos) : ext[pos - h.end];
    };
    const uint32_t v_end = h.end + ext_len;
    const uint32_t first = std::max(h.begin, h.end > h.capacity ? h.end - h.capacity : 0u);
    if (v_end - first < min_probe) return 0;

    uint32_t best_eff = 0, best_cont = 0, best_avail = 0;
    constexpr uint64_t p_mul = 131071ULL;
    // Probe from the end of the DSpine2 block backward. Mid-block hits extend
    // only when history agrees verbatim with the remaining drafted tokens so
    // d[0..k_ds-1] and their pending_q_sparse entries remain untouched.
    for (int j = int(k_ds) - 1; j >= 0; --j) {
        const uint32_t d_pos = h.end + (has_anchor ? uint32_t(j + 1) : uint32_t(j + 2));
        if (d_pos - first < 4u) continue;
        const uint32_t overlap = v_end - d_pos;
        uint64_t key = 0;
        for (uint32_t t = 0; t < 4u; ++t) key = key * p_mul + v_at(d_pos - 4u + t);
        uint32_t p = h.latest[mix64(key) % h.capacity];
        for (int probe = 0; probe < 64; ++probe) {
            if (p < first + 4u) break;
            if (p < h.end && h.end - p >= 6u && h.end - p > overlap) {
                bool agreed = true;
                for (uint32_t m = 0; m < overlap; ++m) {
                    if (h.at(p + m) != ext[d_pos - h.end + m]) {
                        agreed = false;
                        break;
                    }
                }
                if (agreed) {
                    uint32_t n = 0;
                    while (n < 12u && p - first > n && d_pos - first > n &&
                           h.at(p - 1u - n) == v_at(d_pos - 1u - n))
                        ++n;
                    const uint32_t eff_n = n + overlap;
                    const uint32_t cont = p + overlap;
                    const uint32_t avail = h.end - cont;
                    if (n >= 4u && eff_n >= min_probe &&
                        (eff_n > best_eff || (eff_n == best_eff && avail > best_avail))) {
                        best_eff = eff_n;
                        best_cont = cont;
                        best_avail = avail;
                        if (best_eff >= 12u && best_avail >= max_ext) break;
                    }
                }
            }
            p = h.previous[(p - 1u) % h.capacity];
        }
        if (best_eff >= 12u && best_avail >= max_ext) break;
    }
    if (!best_eff) return 0;
    const uint32_t cap = best_eff >= 10u ? kSpecMaxDrafts : best_eff >= 6u ? 48u : 24u;
    const uint32_t count = std::min({max_ext, cap, best_avail});
    for (uint32_t m = 0; m < count; ++m) {
        const uint32_t tok = h.at(best_cont + m);
        if (tok >= uint32_t(kVocab)) return m;
        out_ext[m] = tok;
    }
    return count;
}
#line 24 "spec.cpp"
bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }

void spec_q_release(Fixture &e, SeqState &s) {
    for (uint32_t j = 0; j < kMaxDraftBlock; ++j) {
        uint16_t row = s.pending_q_sharded_rows[j].slab_row;
        if (row < kSpecQSlabRows) {
            e.spec_q_slab_mask &= ~(uint64_t(1) << row);
            s.pending_q_sharded_rows[j] = {};
        }
    }
    s.pending_q_sharded = false;
    s.pending_q_temp = 0.f;
    s.pending_q_sharded_count = 0;
    s.pending_q_sparse.clear();
}
#line 188 "spec.cpp"
SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows, uint32_t q_sharded_count,
                                uint32_t q_sparse_count) {
    if (spec_greedy(sp)) return SpecVerifyMode::Greedy;
    /* The last row (V - 1) samples a pure target bonus token; only the V - 1
     * draft rows consume proposal distributions. */
    if (rows <= 1) return SpecVerifyMode::Lossless;
    if (pending_deterministic) return SpecVerifyMode::OneHot;
    if (q_sharded_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_sparse_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_probs_size < size_t(rows - 1) * kVocab) return SpecVerifyMode::Missing;
    return SpecVerifyMode::Lossless;
}

SpecVerifyPlan spec_verify_plan(uint32_t pending_draft_count, const uint32_t *pending_drafts,
                                uint32_t start_pos, uint32_t emitted, uint32_t max_tokens) {
    SpecVerifyPlan out;
    uint32_t K = std::min<uint32_t>(pending_draft_count, kSpecMaxDrafts);
    uint32_t out_rem =
        max_tokens == 0 ? kSpecMaxRows : (emitted < max_tokens ? max_tokens - emitted : 0u);
    uint32_t ctx_rem = start_pos < uint32_t(HM_CONTEXT_MAX)
                           ? uint32_t(HM_CONTEXT_MAX) - start_pos
                           : 0u;
    uint32_t V = std::min<uint32_t>({K + 1u, kSpecMaxRows, ctx_rem, out_rem});
    out.rows = V;
    out.drafts = V > 0 ? V - 1u : 0u;
    out.draft_tokens = {pending_drafts,out.drafts};
    return out;
}
#line 428 "dspine2.cpp"
void dspine2_update_greedy_active(uint32_t bs, const Dspine2Batch &batch, uint32_t j,
                                  const double *step_probs, double min_cum_prob, double *cum_prob,
                                  uint32_t &active_mask) {
    for (uint32_t b = 0; b < bs; ++b) {
        if (!(active_mask & (1u << b))) continue;
        if (j >= batch.slots[b].count) {
            active_mask &= ~(1u << b);
            continue;
        }
        cum_prob[b] *= step_probs[b];
        if (j + 1u >= batch.slots[b].count || (min_cum_prob > 0.0 && cum_prob[b] < min_cum_prob))
            active_mask &= ~(1u << b);
    }
}

double dspine2_stream_min_cum_prob(double base_min_cum_prob, uint32_t active_streams) {
    if (!(base_min_cum_prob > 0.0) || !std::isfinite(base_min_cum_prob)) return 0.0;
    const double clamped_base = std::min(base_min_cum_prob, 1.0);
    if (active_streams <= 1u) return clamped_base;
    // Calibrated intra-sequence MoE persistence (U_seq(8) = 25.00 on 384 experts, top-6)
    // and shared/expert byte ratio for DeepSeek (384 experts, top-6).
    constexpr double kAlphaIntra = 0.5303;
    constexpr double kSharedExpertsEq = 14505089344.0 / (double(kLayers) * 18800640.0);
    constexpr double kStepP = (double(kTopK) * (1.0 - kAlphaIntra)) / double(kExperts);
    auto u_batch = [](uint32_t s, double m) {
        const double u_seq =
            double(kExperts) - (double(kExperts) - double(kTopK)) * std::pow(1.0 - kStepP, m - 1.0);
        return double(kExperts) * (1.0 - std::pow(1.0 - u_seq / double(kExperts), double(s)));
    };
    auto theta = [&](uint32_t s) {
        const double u1 = u_batch(s, 4.0);
        const double u2 = u_batch(s, 5.0);
        return (u2 - u1) / (kSharedExpertsEq + u2);
    };
    // Saturate monotonically past peak marginal expert cost so larger batches never
    // loosen stopping relative to smaller batches (compute/KV still grows with M).
    const double t1 = theta(1u);
    double best = t1;
    const uint32_t lim = std::min<uint32_t>(active_streams, kDspine2Slots);
    for (uint32_t s = 2u; s <= lim; ++s) best = std::max(best, theta(s));
    return std::min(1.0, clamped_base * (best / t1));
}
#line 1096 "spec.cpp"
void allocate_drafts(std::span<DraftQuota> slots, unsigned budget) {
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
            if (!best || s.weight*(1+best->granted) > best->weight*(1+s.granted)) best = &s;
        }
        if (!best) break;
        ++best->granted;
        --budget;
    }
}

static void pack_drafts(std::span<const DraftRequest> requests, const DraftQuota *quotas,
                        DraftBatch &batch, bool sparse_q = false) {
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto [s, anchor] = requests[i];
        unsigned k = quotas[i].granted;
        if (!k || s->suffix_hit) continue;
        if (!sparse_q && !spec_greedy(s->sp) && !spec_unfiltered(s->sp))
            s->pending_q_probs.reserve(size_t(k) * kVocab);
        auto &slot = batch.slots[batch.size++];
        slot = {batch.rows, k, anchor, unsigned(s->slot), s->processed};
        batch.width = std::max(batch.width, slot.window() + k);
        batch.rows += k;
    }
}

hm_engine_status_t plan_drafts(Fixture &e, std::span<const DraftRequest> requests,
                               unsigned active, DraftBatch &batch, uint64_t defer_step) {
    batch = {};
    if (requests.size() > kSpecSlots || active > kSpecSlots) return HM_ENGINE_E_CAPACITY;
    std::bitset<kMaxSeqSlots> seen;
    for (auto [s,anchor] : requests) {
        if (!s || s->slot < 0 || s->slot >= kMaxSeqSlots || anchor >= kVocab ||
            seen[s->slot]) return HM_ENGINE_E_PROTOCOL;
        seen.set(s->slot);
    }
    DraftQuota quotas[kSpecSlots];
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto *s = requests[i].seq;
        s->offer = {};
        s->pending_draft_count = 0;
        s->pending_q_probs.clear();
        spec_q_release(e, *s);
        s->pending_q_deterministic = s->suffix_hit = false;
        if (s->finished || !(s->sp.flags & 1u) || s->processed >= HM_CONTEXT_MAX-1) continue;
        unsigned remaining = HM_CONTEXT_MAX-s->processed-1;
        if (s->sp.max_tokens) {
            if (s->emitted >= s->sp.max_tokens) continue;
            remaining = std::min(remaining,s->sp.max_tokens-s->emitted-1);
        }
        if (!remaining) continue;
        if (e.suffix_limit) {
            // Workers skip the same slots. The next plan carries the seed IDs.
            if ((e.cfg.rank && s->external_source) ||
                apply_external_seed(e,*s,std::min(e.suffix_limit,remaining))) continue;
            auto n = ngram_draft(s->history,s->pending_drafts,e.suffix_limit,e.suffix_min);
            // Long suffixes always win. Short exact matches (4-5 drafts, e.g.
            // when HALOMESH_SUFFIX_MAX_K is small) only replace DSpark when
            // its learned expectation (ema_accept - 1) cannot cover them.
            if (n >= 6 || (n >= 4 && s->ema_accept < float(n))) {
                s->pending_q_deterministic = s->suffix_hit = true;
                unsigned cap = s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k);
                s->pending_draft_count = std::min({n,remaining,cap});
                if (!s->pending_draft_count) {
                    s->pending_q_deterministic = s->suffix_hit = false;
                    continue;
                }
                quotas[i] = DraftQuota(*s,s->pending_draft_count,e.adaptive);
                continue;
            }
        }
        unsigned k = std::min({remaining,s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k),
                               e.w.dfly ? kDflyRows-1 : (e.w.dspine2 ? e.dspine2_k : e.dspark_k)});
        if (!k || (e.w.dfly && s->processed+kDflyRows > HM_CONTEXT_MAX) ||
            (e.w.dspine2 && s->processed+kDspine2Rows > HM_CONTEXT_MAX)) continue;
        quotas[i] = DraftQuota(*s,k,e.adaptive);
    }
    // Bound trained proposals before either the dense Q allocation or the
    // backbone. Keep cheap suffix matches intact for a changed next batch.
    // External seeds stay rank-local until the verification plan is broadcast.
    allocate_drafts({quotas,requests.size()},kSpecBatchRows-std::max(active,unsigned(requests.size())));
    if (!defer_step) {
        pack_drafts(requests, quotas, batch, bool(e.w.dspine2));
        return HM_ENGINE_OK;
    }
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto [s, anchor] = requests[i];
        unsigned k = quotas[i].granted;
        if (!k || s->suffix_hit) continue;
        s->offer = {defer_step, anchor, k, s->sp};
        std::fill_n(s->pending_drafts, k, 0u); // Canonical empty rows on the wire.
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t propose_batch(Fixture &e, std::span<const DraftRequest> requests,
                                 unsigned active, uint64_t step) {
    if (requests.size() > kSpecSlots || active > kSpecSlots) return HM_ENGINE_E_CAPACITY;
    for (const auto &request : requests) {
        auto *s = request.seq;
        if (!s || unsigned(s->slot) >= e.slot_seq.size() || e.slot_seq[s->slot] != s)
            return HM_ENGINE_E_PROTOCOL;
    }
    DraftBatch batch;
    auto st = plan_drafts(e, requests, active, batch, e.suffix_limit ? step : 0);
    if (st != HM_ENGINE_OK || !batch.size) return st;
    if (e.w.dspine2) {
        Dspine2DraftBudget local_budget{};
        local_budget.active_streams = active ? active : batch.size;
        uint32_t total_rows = 0;
        for (unsigned i = 0; i < batch.size; ++i) total_rows += 1u + batch.slots[i].count;
        local_budget.global_room = total_rows < kSpecBatchRows ? kSpecBatchRows - total_rows : 0u;
        local_budget.hybrid_reserved = total_rows;
        return run_drafts_budgeted(e, batch, step, local_budget);
    }
    return run_drafts(e, batch, step);
}

// Resolve the surviving offers on all ranks after the normal plan broadcast,
// before any target row, KV snapshot or callback can see an empty token.
hm_engine_status_t resolve_drafts(Fixture &e, StepPlan &plan, FixtureRunner &run) {
    if (plan.slots.size() > HM_STEP_MAX_SLOTS) return HM_ENGINE_E_PROTOCOL;
    struct Work { SeqState *seq; unsigned base; } pending[kSpecSlots];
    uint32_t slot_new_count[HM_STEP_MAX_SLOTS] = {};
    unsigned n = 0, base = 0;
    uint32_t active_decodes = 0;
    for (unsigned i = 0; i < plan.slots.size(); ++i) {
        auto &slot = plan.slots[i];
        slot_new_count[i] = slot.token_count;
        if (!slot.kind) ++active_decodes;
        unsigned first = base;
        if (slot.token_count > plan.rows.size() - base) return HM_ENGINE_E_PROTOCOL;
        base += slot.token_count;
        // With seeds enabled every learned verification needs its offer.
        bool learned = !slot.kind && !slot.draft_source && slot.token_count > 1;
        if (slot.deferred != (learned && e.suffix_limit)) return HM_ENGINE_E_PROTOCOL;
        if (!slot.deferred) continue;
        auto *s = seq_lookup(e, slot.seq_id, false);
        if (!plan.spec_verify || plan.spec_replay ||
            !(slot.sp.flags & 1u) || !s || unsigned(s->slot) >= e.slot_seq.size() ||
            unsigned(s->slot) >= kMaxSeqSlots ||
            e.slot_seq[s->slot] != s || s->seq_id != slot.seq_id || s->processed != slot.pos ||
            s->finished || s->suffix_hit || s->pending_draft_count || !s->pending_q_probs.empty() ||
            s->pending_q_sharded || !s->pending_q_sparse.empty() || !s->offer.step ||
            s->offer.step >= plan.step_id || s->offer.count > kMaxDraftBlock ||
            slot.token_count - 1 > s->offer.count || n >= kSpecSlots ||
            base > kSpecBatchRows || plan.rows[first].slot_index != i ||
            plan.rows[first].token_id != s->offer.anchor) return HM_ENGINE_E_PROTOCOL;
        for (unsigned j = 1; j < slot.token_count; ++j)
            if (plan.spec_drafts[first + j - 1] || plan.rows[first + j].token_id) return HM_ENGINE_E_PROTOCOL;
        pending[n++] = {s, first};
    }
    if (base != plan.rows.size()) return HM_ENGINE_E_PROTOCOL;
    if (!n) return HM_ENGINE_OK;
    if (base > kSpecBatchRows) return HM_ENGINE_E_PROTOCOL;

    // Delayed sequences keep their original proposal RNG step. Gather each
    // step once even when the new plan interleaves owners from several steps.
    auto before = [](Work a, Work b) {
        return std::pair{a.seq->offer.step, a.base} < std::pair{b.seq->offer.step, b.base};
    };
    if (!std::is_sorted(pending, pending + n, before)) std::sort(pending, pending + n, before);
    DraftRequest requests[kSpecSlots];
    DraftQuota quotas[kSpecSlots];
    auto meta = [&](Work w) -> SlotMeta & { return plan.slots[plan.rows[w.base].slot_index]; };
    auto slot_max_allowed = [&](const SlotMeta &slot, const SeqState &s,
                                uint32_t granted) -> uint32_t {
        const uint32_t ctx_rem = slot.pos < uint32_t(HM_CONTEXT_MAX)
                                     ? uint32_t(HM_CONTEXT_MAX) - slot.pos
                                     : 0u;
        const uint32_t out_rem = slot.sp.max_tokens == 0
                                     ? kSpecMaxRows
                                     : (s.emitted < slot.sp.max_tokens
                                            ? slot.sp.max_tokens - s.emitted
                                            : 0u);
        const uint32_t slot_max_tokens =
            std::min({kSpecMaxRows, ctx_rem, out_rem,
                      std::max<uint32_t>(granted + 1u, kDspine2HybridMaxRows)});
        if (!e.w.dspine2) return granted;
        const uint32_t live_cap = slot_max_tokens > 1u ? slot_max_tokens - 1u : 0u;
        return (e.adaptive && s.backed_off()) ? std::min(granted, live_cap) : live_cap;
    };
    // Share global kSpecBatchRows and kDspine2HybridMaxRows headroom across all offer steps
    // and greedy/sampled subgroups. Capture per-slot limits from live slot.sp before
    // overwriting w.seq->sp with w.seq->offer.sp.
    Dspine2DraftBudget budget{};
    budget.global_room = kSpecBatchRows - base;
    budget.hybrid_used = 0u;
    budget.hybrid_reserved = 0u;
    budget.active_streams = active_decodes;
    budget.has_slot_limits = true;
    for (unsigned k = 0; k < n; ++k) {
        const auto &slot = meta(pending[k]);
        budget.hybrid_reserved += slot.token_count;
        budget.slot_max_drafts[pending[k].seq->slot] =
            slot_max_allowed(slot, *pending[k].seq, slot.token_count - 1u);
    }
    bool any_resized = false, any_grown = false;
    for (unsigned begin = 0; begin < n;) {
        auto step = pending[begin].seq->offer.step;
        unsigned size = 0;
        while (begin + size < n && pending[begin + size].seq->offer.step == step) {
            auto w = pending[begin + size];
            // The native caller may have changed the target sampler since the offer.
            w.seq->sp = w.seq->offer.sp;
            requests[size] = {w.seq, w.seq->offer.anchor};
            quotas[size++].granted = meta(w).token_count - 1;
        }
        DraftBatch batch;
        pack_drafts({requests, size}, quotas, batch, bool(e.w.dspine2));
        auto st = (&run == &run_drafts) ? run_drafts_budgeted(e, batch, step, budget)
                                        : run(e, batch, step);
        for (auto w : std::span(pending + begin, size)) w.seq->sp = meta(w).sp;
        if (st != HM_ENGINE_OK) return st;
        for (unsigned i = 0; i < size; ++i) {
            auto w = pending[begin + i];
            const uint32_t slot_idx = plan.rows[w.base].slot_index;
            auto &slot = plan.slots[slot_idx];
            auto &s = *w.seq;
            const uint32_t max_allowed = slot_max_allowed(slot, s, quotas[i].granted);
            const bool count_ok = e.w.dspine2
                                      ? (s.pending_draft_count >= 1u &&
                                         s.pending_draft_count <= max_allowed)
                                      : (s.pending_draft_count == quotas[i].granted);
            const uint32_t actual_tokens = s.pending_draft_count + 1u;
            if (!count_ok ||
                (!s.pending_q_sparse.empty() && s.pending_q_sparse.size() != s.pending_draft_count) ||
                spec_verify_mode(s.offer.sp, false, s.pending_q_probs.size(), actual_tokens,
                                 s.sharded_q_count(), uint32_t(s.pending_q_sparse.size())) ==
                    SpecVerifyMode::Missing)
                return HM_ENGINE_E_PROTOCOL;
            for (unsigned j = 1; j < actual_tokens; ++j)
                if (s.pending_drafts[j - 1] >= kVocab) return HM_ENGINE_E_PROTOCOL;
            const uint32_t in_place_tokens = std::min<uint32_t>(actual_tokens, slot.token_count);
            for (unsigned j = 1; j < in_place_tokens; ++j)
                plan.spec_drafts[w.base + j - 1] = plan.rows[w.base + j].token_id =
                    s.pending_drafts[j - 1];
            slot_new_count[slot_idx] = actual_tokens;
            if (actual_tokens != slot.token_count) {
                any_resized = true;
                if (actual_tokens > slot.token_count) any_grown = true;
            }
            slot.deferred = false;
            s.offer = {};
        }
        begin += size;
    }
    if (any_resized) {
        static_assert(kSpecMaxRows <= kSpecBatchRows);
        uint32_t new_total = 0;
        for (unsigned i = 0; i < plan.slots.size(); ++i) {
            if (slot_new_count[i] > kSpecBatchRows - new_total) return HM_ENGINE_E_PROTOCOL;
            new_total += slot_new_count[i];
        }
        if (plan.rows.size() > kSpecBatchRows ||
            (plan.slots.size() == 1u && new_total > kSpecMaxRows))
            return HM_ENGINE_E_PROTOCOL;
        uint32_t new_drafts[kSpecCompMaxRows] = {};
        if (!any_grown) {
            uint32_t old_base = 0, new_base = 0;
            for (unsigned i = 0; i < plan.slots.size(); ++i) {
                auto &slot = plan.slots[i];
                const uint32_t old_count = slot.token_count;
                const uint32_t new_count = slot_new_count[i];
                for (uint32_t j = 0; j < new_count; ++j) {
                    plan.rows[new_base + j] = plan.rows[old_base + j];
                    if (!slot.kind && j > 0u)
                        new_drafts[new_base + j - 1u] = plan.spec_drafts[old_base + j - 1u];
                }
                slot.token_count = new_count;
                old_base += old_count;
                new_base += new_count;
            }
            plan.rows.resize(new_base);
        } else {
            std::array<RowPlan, kSpecBatchRows> new_rows{};
            struct WipeGuard {
                RowPlan *rows;
                size_t rows_bytes;
                uint32_t *drafts;
                size_t drafts_bytes;
                ~WipeGuard() {
                    explicit_bzero(rows, rows_bytes);
                    explicit_bzero(drafts, drafts_bytes);
                }
            } wipe{new_rows.data(), sizeof(new_rows), new_drafts, sizeof(new_drafts)};
            uint32_t old_base = 0, new_base = 0;
            for (unsigned i = 0; i < plan.slots.size(); ++i) {
                auto &slot = plan.slots[i];
                const uint32_t old_count = slot.token_count;
                const uint32_t new_count = slot_new_count[i];
                const uint32_t copy_n = std::min(old_count, new_count);
                for (uint32_t j = 0; j < copy_n; ++j) {
                    new_rows[new_base + j] = plan.rows[old_base + j];
                    if (!slot.kind && j > 0u)
                        new_drafts[new_base + j - 1u] = plan.spec_drafts[old_base + j - 1u];
                }
                if (new_count > old_count) {
                    auto *s = seq_lookup(e, slot.seq_id, false);
                    if (!s || slot.kind || s->pending_draft_count != new_count - 1u)
                        return HM_ENGINE_E_PROTOCOL;
                    for (uint32_t j = old_count; j < new_count; ++j) {
                        const uint32_t tok = s->pending_drafts[j - 1u];
                        if (tok >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
                        new_rows[new_base + j] = {slot.seq_id, slot.pos + j, tok, 0u, i,
                                                  UINT32_MAX, 3u};
                        new_drafts[new_base + j - 1u] = tok;
                    }
                }
                slot.token_count = new_count;
                old_base += old_count;
                new_base += new_count;
            }
            plan.rows.assign(new_rows.data(), new_rows.data() + new_base);
            std::copy_n(new_drafts, kSpecCompMaxRows, plan.spec_drafts);
            return HM_ENGINE_OK;
        }
        std::copy_n(new_drafts, kSpecCompMaxRows, plan.spec_drafts);
        explicit_bzero(new_drafts, sizeof(new_drafts));
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t run_drafts_budgeted(Fixture &e, const DraftBatch &batch, uint64_t step,
                                       Dspine2DraftBudget &budget) {
    if (e.w.dspine2) {
        const uint32_t active = budget.active_streams ? budget.active_streams : batch.size;
        for (bool greedy : {true, false}) {
            Dspine2Batch group;
            uint32_t group_rows = 0;
            for (unsigned i = 0; i < batch.size; ++i) {
                const auto &s = batch.slots[i];
                if (s.slot >= e.slot_seq.size() || !e.slot_seq[s.slot])
                    return HM_ENGINE_E_PROTOCOL;
                auto &seq = *e.slot_seq[s.slot];
                if (spec_greedy(seq.sp) != greedy) continue;
                bool prev = s.pos && seq.dfly_prev_valid;
                if (prev && (seq.dfly_prev_pos != s.pos - 1 || !seq.dfly_prev_x_norm || !seq.dfly_prev_topk))
                    return HM_ENGINE_E_PROTOCOL;
                if (!group.add(s, prev ? seq.dfly_prev_x_norm : nullptr,
                               prev ? seq.dfly_prev_topk : nullptr))
                    return HM_ENGINE_E_PROTOCOL;
                group_rows += 1u + s.count;
                if (group.size == kDspine2Slots) {
                    if (budget.hybrid_reserved < group_rows) return HM_ENGINE_E_PROTOCOL;
                    budget.hybrid_reserved -= group_rows;
                    hm_engine_status_t st =
                        dspine2_draft_batch(e, group, greedy, step, active, &budget);
                    if (st != HM_ENGINE_OK) return st;
                    group = {};
                    group_rows = 0;
                }
            }
            if (group.size) {
                if (budget.hybrid_reserved < group_rows) return HM_ENGINE_E_PROTOCOL;
                budget.hybrid_reserved -= group_rows;
                hm_engine_status_t st =
                    dspine2_draft_batch(e, group, greedy, step, active, &budget);
                if (st != HM_ENGINE_OK) return st;
            }
        }
        return HM_ENGINE_OK;
    }
    return run_drafts(e, batch, step);
}
#line 1692 "engine.cpp"
static hm_engine_status_t batch_draft_counts(Fixture &e, const hm_step_batch_t &batch,
                                             uint32_t *counts, bool &verify) {
    if (batch.n_slots < 2) return HM_ENGINE_OK;
    DraftQuota quotas[kSpecSlots];
    uint32_t decodes = 0, prefill = 0;
    unsigned active = std::count_if(batch.slots,batch.slots+batch.n_slots,
                                    [](auto &slot) { return !slot.kind; });
    bool any = false;
    for (unsigned i = 0; i < batch.n_slots; ++i) {
        const auto &slot = batch.slots[i];
        if (slot.kind == 3) continue;
        if (slot.kind == 1 && !prefill && (batch.flags & kPrefillRing)) {
            auto *seq = seq_lookup(e,slot.seq_id,false);
            if (seq && seq->emitted && seq->history.end > seq->processed) return HM_ENGINE_OK;
            prefill = slot.token_count;
            continue;
        }
        if (slot.kind || slot.token_count != 1 || !(slot.flags & 1u) || ++decodes > kSpecSlots)
            return HM_ENGINE_OK;
        auto *s = seq_lookup(e, slot.seq_id, false);
        if (!s) return HM_ENGINE_OK;
        // Adaptive batches can share a target pass with plain, anchor-only
        // requests. The nonadaptive control keeps its all-or-nothing policy.
        bool enabled = s->sp.flags & 1u;
        if (!enabled && !e.adaptive) return HM_ENGINE_OK;
        auto count = enabled ? std::min(s->available_drafts(),
                                        s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k)) : 0u;
        auto plan = spec_verify_plan(count,s->pending_drafts,s->processed,s->emitted,s->sp.max_tokens);
        if (!plan.rows) return HM_ENGINE_E_CAPACITY;
        quotas[i] = DraftQuota(*s,plan.drafts,e.adaptive);
        counts[i] = 1;
        any |= plan.drafts != 0;
    }
    if (!any || prefill+decodes >= kSpecBatchRows) return HM_ENGINE_OK;
    verify = true;
    allocate_drafts({quotas,batch.n_slots},kSpecBatchRows-prefill-decodes);
    for (unsigned i = 0; i < batch.n_slots; ++i) counts[i] += quotas[i].granted;
    return HM_ENGINE_OK;
}
