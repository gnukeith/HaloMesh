#include "runtime_internal.hpp"
#include <bit>
#include <numeric>
namespace hmrt {
using hipStream_t=void*; constexpr int hipMemcpyHostToDevice=1, hipSuccess=0;
static int hipMemsetAsync(void*,int,size_t,hipStream_t){std::abort();}
static int hipMemcpyAsync(void*,const void*,size_t,int,hipStream_t){std::abort();}
hm_engine_status_t run_drafts(Engine&,const DraftBatch&,uint64_t){std::abort();}
hm_engine_status_t run_drafts_budgeted(Engine&,const DraftBatch&,uint64_t,Dspine2DraftBudget&){std::abort();}
static constexpr uint32_t kPlanMagic = 0x484D5035u;
SeqState *seq_lookup(Engine &e, uint32_t seq_id, bool create) {
    auto it = e.seqs.find(seq_id);
    if (it != e.seqs.end()) return it->second;
    if (!create) return nullptr;
    int slot = -1;
    for (int i = 0; i < kMaxSeqSlots; ++i)
        if (!e.slot_seq[i]) { slot = i; break; }
    if (slot < 0) return nullptr;
    auto state = std::make_unique<SeqState>();
    SeqState *s = state.get();
    s->seq_id = seq_id;
    s->slot = slot;
    if (e.w.has_ext_draft()) {
        s->dfly_prev_x_norm = e.dfly_hidden + slot * kHidden;
        s->dfly_prev_topk = e.dfly_picks + slot * 3 * kIndexTopK;
    }
    s->active = true;
    s->pages.assign(kPageTableStride, UINT32_MAX);
    s->eng_hist[0] = s->eng_hist[1] = s->eng_hist[2] = -1;
    auto stream = static_cast<hipStream_t>(e.stream);
    /* Async-zero page table on engine stream to avoid global default-stream stall on arrivals. */
    if (hipMemsetAsync(static_cast<void *>(e.page_table_dev + size_t(slot) * kPageTableStride), 0xFF,
              size_t(kPageTableStride) * 4, stream) != hipSuccess) return nullptr;
    /* Compressor state: kv 0, gate -inf. Precomputed static template avoids per-arrival heap alloc. */
    static const auto kCompInit = [] {
        std::array<float, 3 * 4 * kKVDim> a{};
        for (int cidx = 0; cidx < 3; ++cidx)
            for (int j = 0; j < 2 * kKVDim; ++j)
                a[(cidx * 4 + 2) * kKVDim + j] = -INFINITY;
        return a;
    }();
    if (hipMemcpyAsync(e.comp_state + size_t(slot) * 3 * 4 * kKVDim, kCompInit.data(),
              kCompInit.size() * sizeof(float), hipMemcpyHostToDevice, stream) != hipSuccess)
        return nullptr;
    /* Async-zero per-slot rings/draft state on arrival so recycled slots never
     * expose prior-tenant rows under YOCO late-layer skips or non-spec runs. */
    if ((e.window_ring &&
         hipMemsetAsync(e.window_ring + size_t(slot) * kSpecSnapWinBytes, 0,
                        kSpecSnapWinBytes, stream) != hipSuccess) ||
        (e.mtp_ring &&
         hipMemsetAsync(e.mtp_ring + size_t(slot) * kPrefixMtpBytes, 0,
                        kPrefixMtpBytes, stream) != hipSuccess) ||
        (e.dfly_window &&
         hipMemsetAsync(e.dfly_window + size_t(slot) * 3 * kWindow * kKVDim, 0,
                        kDflyWindowBytes, stream) != hipSuccess) ||
        (e.dfly_hidden &&
         hipMemsetAsync(e.dfly_hidden + size_t(slot) * kHidden, 0,
                        size_t(kHidden) * sizeof(uint16_t), stream) != hipSuccess) ||
        (e.dfly_picks &&
         hipMemsetAsync(e.dfly_picks + size_t(slot) * 3 * kIndexTopK, 0,
                        size_t(3) * kIndexTopK * sizeof(int32_t), stream) != hipSuccess))
        return nullptr;
    auto pi = e.pending_images.find(seq_id);
    if (pi != e.pending_images.end()) {
        s->images = std::move(pi->second);
        e.pending_images.erase(pi);
    }
    auto ps = e.pending_sp.find(seq_id);
    if (ps != e.pending_sp.end()) {
        s->sp = ps->second;
        s->has_sample = true;
        e.pending_sp.erase(ps);
    }
    s->rng = Rng(s->sp.seed);
    e.seqs.emplace(seq_id, s);
    e.slot_seq[slot] = s;
    return state.release();
}
static void push32(std::vector<uint32_t> &v, uint32_t x) { v.push_back(x); }
static uint32_t rd32(const std::vector<uint32_t> &v, size_t &i) { return i < v.size() ? v[i++] : 0; }

hm_engine_status_t plan_build_words(const StepPlan &plan, std::vector<uint32_t> &words) {
    words.clear();
    if (plan.rows.size() > kMaxRows || plan.slots.size() > HM_STEP_MAX_SLOTS ||
        (plan.spec_verify && plan.rows.size() > kSpecBatchRows)) return HM_ENGINE_E_CAPACITY;
    push32(words, kPlanMagic);
    push32(words, 0); /* total words, patched below */
    push32(words, uint32_t(plan.step_id));
    push32(words, uint32_t(plan.step_id >> 32));
    push32(words, uint32_t(plan.kv_generation));
    push32(words, uint32_t(plan.kv_generation >> 32));
    push32(words, plan.flags);
    push32(words, plan.tree_lo);
    push32(words, plan.tree_hi);
    push32(words, uint32_t(plan.slots.size()));
    push32(words, uint32_t(plan.rows.size()));
    push32(words, plan.n_image_rows);
    push32(words, plan.spec_verify);
    push32(words, plan.spec_replay);
    for (auto pins : plan.prefix_pins) {
        push32(words,uint32_t(pins));
        push32(words,uint32_t(pins >> 32));
    }
    // The row journal is live only for verification. A plain decode should
    // never pay for an empty 576-word proposal array on the wire.
    if (plan.spec_verify)
        words.insert(words.end(),plan.spec_drafts,plan.spec_drafts+plan.rows.size());
    for (const auto &sm : plan.slots) {
        push32(words, sm.seq_id);
        push32(words, sm.pos);
        push32(words, sm.token_count);
        push32(words, uint32_t(sm.kind) | (uint32_t(sm.flags) << 8) | (uint32_t(sm.deferred) << 16));
        float t = sm.sp.temperature, tp = sm.sp.top_p;
        uint32_t tb, tpb;
        std::memcpy(&tb, &t, 4);
        std::memcpy(&tpb, &tp, 4);
        push32(words, tb);
        push32(words, tpb);
        push32(words, sm.sp.top_k);
        push32(words, uint32_t(sm.sp.seed));
        push32(words, uint32_t(sm.sp.seed >> 32));
        push32(words, sm.sp.max_tokens);
        push32(words, sm.sp.eos_token_id);
        push32(words, sm.sp.flags);
        push32(words, uint32_t(sm.prefix.scope));
        push32(words, uint32_t(sm.prefix.scope >> 32));
        push32(words, sm.prefix.target);
        push32(words, sm.prefix.id);
        for (auto cut : sm.prefix.cuts) push32(words,cut);
        push32(words, sm.total_prompt_tokens);
        push32(words, sm.late_flags);
        push32(words, sm.draft_source);
        push32(words, sm.prefix_start);
    }
    for (const auto &r : plan.rows) {
        push32(words, r.seq_id);
        push32(words, r.abs_pos);
        push32(words, r.token_id);
        push32(words, r.kind);
        push32(words, r.slot_index);
        push32(words, r.image_embed_row);
        push32(words, r.flags);
    }
    words[1] = uint32_t(words.size());
    return HM_ENGINE_OK;
}

bool valid_spec_batch(const StepPlan &plan) {
    const size_t n = plan.slots.size();
    if (n < 2 || n > HM_STEP_MAX_SLOTS || plan.rows.size() > kSpecBatchRows || plan.n_image_rows)
        return false;
    uint32_t base = 0, decodes = 0, prefills = 0;
    for (unsigned i = 0; i < n; ++i) {
        const auto &slot = plan.slots[i];
        for (unsigned j = 0; j < i; ++j)
            if (plan.slots[j].seq_id == slot.seq_id) return false;
        if (slot.kind == 3 && !slot.token_count) continue;
        if (!slot.token_count || slot.token_count > plan.rows.size()-base ||
            uint64_t(slot.pos)+slot.token_count > HM_CONTEXT_MAX) return false;
        if (slot.kind == 1) {
            if (++prefills > 1 || !(plan.flags & kPrefillRing)) return false;
        } else if (slot.kind || slot.token_count > kSpecMaxRows ||
                   (!(slot.sp.flags & 1u) && (slot.token_count != 1 || slot.draft_source)) ||
                   ++decodes > kSpecSlots) return false;
        for (unsigned j = 0; j < slot.token_count; ++j) {
            const auto &row = plan.rows[base+j];
            bool emit = !slot.kind || ((slot.flags & 1u) && j+1 == slot.token_count);
            if (row.seq_id != slot.seq_id || row.slot_index != i || row.kind ||
                row.flags != (emit ? 3u : 1u) || row.abs_pos != slot.pos+j ||
                row.token_id >= kVocab || (!slot.kind && j && row.token_id != plan.spec_drafts[base+j-1]))
                return false;
        }
        base += slot.token_count;
    }
    return decodes && base == plan.rows.size();
}

void plan_parse_words(const std::vector<uint32_t> &words, StepPlan &plan) {
    plan.clear();
    size_t i = 0;
    uint32_t magic = rd32(words, i);
    if (magic != kPlanMagic) return;
    uint32_t total = rd32(words, i);
    if (total != words.size()) return;
    uint32_t slo = rd32(words, i), shi = rd32(words, i);
    plan.step_id = uint64_t(slo) | (uint64_t(shi) << 32);
    uint32_t glo = rd32(words, i), ghi = rd32(words, i);
    plan.kv_generation = uint64_t(glo) | (uint64_t(ghi) << 32);
    plan.flags = rd32(words, i);
    plan.tree_lo = rd32(words, i);
    plan.tree_hi = rd32(words, i);
    uint32_t nslots = rd32(words, i), nrows = rd32(words, i);
    plan.n_image_rows = rd32(words, i);
    plan.spec_verify = rd32(words, i);
    plan.spec_replay = rd32(words, i);
    for (auto &pins : plan.prefix_pins) {
        pins = rd32(words,i);
        pins |= uint64_t(rd32(words,i)) << 32;
    }
    if (nslots > HM_STEP_MAX_SLOTS || nrows > kMaxRows || plan.spec_verify > 1 ||
        total != kPlanHeaderWords + nslots*kPlanSlotWords + nrows*(7+plan.spec_verify) ||
        (plan.spec_verify && (!nrows || nrows > (nslots == 1 ? kSpecMaxRows : kSpecBatchRows) || !nslots))) {
        plan.clear();
        return;
    }
    if (plan.spec_verify)
        for (unsigned j = 0; j < nrows; ++j) plan.spec_drafts[j] = rd32(words,i);
    plan.slots.resize(nslots);
    for (uint32_t s = 0; s < nslots; ++s) {
        auto &sm = plan.slots[s];
        sm.seq_id = rd32(words, i);
        sm.pos = rd32(words, i);
        sm.token_count = rd32(words, i);
        uint32_t kf = rd32(words, i);
        sm.kind = uint8_t(kf & 0xff);
        sm.flags = uint8_t(kf >> 8);
        sm.deferred = (kf & (1u << 16)) != 0;
        if ((kf >> 17) || (sm.deferred && (!plan.spec_verify || sm.kind || sm.token_count < 2 ||
                                           sm.token_count > kMaxDraftBlock+1))) {
            plan.clear();
            return;
        }
        uint32_t tb = rd32(words, i), tpb = rd32(words, i);
        std::memcpy(&sm.sp.temperature, &tb, 4);
        std::memcpy(&sm.sp.top_p, &tpb, 4);
        sm.sp.top_k = rd32(words, i);
        uint32_t sl = rd32(words, i), sh = rd32(words, i);
        sm.sp.seed = uint64_t(sl) | (uint64_t(sh) << 32);
        sm.sp.max_tokens = rd32(words, i);
        sm.sp.eos_token_id = rd32(words, i);
        sm.sp.flags = rd32(words, i);
        sm.prefix.scope = rd32(words, i);
        sm.prefix.scope |= uint64_t(rd32(words, i)) << 32;
        sm.prefix.target = rd32(words, i);
        sm.prefix.id = rd32(words, i);
        for (auto &cut : sm.prefix.cuts) cut = rd32(words,i);
        sm.total_prompt_tokens = rd32(words,i);
        sm.late_flags = rd32(words,i);
        sm.draft_source = rd32(words,i);
        sm.prefix_start = rd32(words,i);
        if (sm.total_prompt_tokens > HM_CONTEXT_MAX ||
            sm.prefix_start > HM_CONTEXT_MAX ||
            (sm.late_flags & ~HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS) ||
            sm.draft_source > HM_DRAFT_SOURCE_POOL ||
            !sm.prefix.valid() || (sm.total_prompt_tokens && sm.prefix.target > sm.total_prompt_tokens) ||
            sm.prefix.target % kWindow || ((sm.prefix.target || sm.prefix.id != kNoPrefix) &&
            (sm.kind != 1 || !(sm.flags & 2u)))) {
            plan.clear();
            return;
        }
    }
    plan.rows.resize(nrows);
    for (uint32_t r = 0; r < nrows; ++r) {
        auto &rp = plan.rows[r];
        rp.seq_id = rd32(words, i);
        rp.abs_pos = rd32(words, i);
        rp.token_id = rd32(words, i);
        rp.kind = rd32(words, i);
        rp.slot_index = rd32(words, i);
        rp.image_embed_row = rd32(words, i);
        rp.flags = rd32(words, i);
    }
    if (plan.spec_verify && nslots > 1 && !valid_spec_batch(plan)) plan.clear();
}
bool PrefixRequest::valid() const {
    if (id > kNoPrefix || target > HM_CONTEXT_MAX || target%kWindow) return false;
    unsigned prev = 0;
    for (auto cut : cuts) {
        if (!cut) { prev = target; continue; }
        if (cut%kWindow || cut <= prev || cut >= target) return false;
        prev = cut;
    }
    return true;
}
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }

void spec_q_release(Engine &e, SeqState &s) {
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

bool apply_external_seed(Engine &e, SeqState &s, unsigned limit) {
    if (!limit) return false;
    auto it = e.seeds.find(s.seq_id);
    if (it == e.seeds.end()) return false;
    auto &seed = it->second;
    s.offer = {};
    s.external_source = seed.source;
    s.pending_draft_count = std::min(limit,unsigned(seed.tokens.size()));
    std::copy_n(seed.tokens.data(),s.pending_draft_count,s.pending_drafts);
    s.pending_q_probs.clear();
    spec_q_release(e, s);
    s.pending_q_deterministic = s.suffix_hit = true;
    return true;
}

// The caller has already reserved one anchor per live sequence. Give each
// sequence one draft before allocating by weight / (anchor + drafts).
// Stable ties use plan order, independent of a rank's physical slot IDs.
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

hm_engine_status_t plan_drafts(Engine &e, std::span<const DraftRequest> requests,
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
hm_engine_status_t resolve_drafts(Engine &e, StepPlan &plan, DraftRunner &run) {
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
static float e4m3_val(uint8_t code) {
    int e = (code >> 3) & 15, m = code & 7;
    float v = e == 0 ? float(m) * 0x1p-9f : (1.f + float(m) / 8.f) * std::ldexp(1.f, e - 7);
    return (code & 0x80) ? -v : v;
}
static uint16_t f32_bf16(float f) { return f32_to_bf16(f); }

static bool apply_patches(std::vector<uint8_t> &out, size_t off, uint32_t total,
                          const uint8_t *pages_raw, uint32_t pages_count,
                          const uint8_t *exc_raw, uint32_t exc_count,
                          const uint8_t *vals_raw, uint32_t vals_count, uint32_t value_bytes) {
    if (pages_count == 0) return exc_count == 0 && vals_count == 0;
    uint32_t blocks_n = (uint64_t(total) + 31) / 32;
    uint32_t zero_span = std::min<uint32_t>(32, blocks_n);
    if (exc_count < zero_span || !vals_count) return false;
    for (uint32_t i = 0; i < zero_span; ++i) {
        uint32_t m, b;
        std::memcpy(&m, exc_raw + size_t(i) * 8, 4);
        std::memcpy(&b, exc_raw + size_t(i) * 8 + 4, 4);
        if (m != 0 || b != 0) return false;
    }
    uint64_t total_masks = 0;
    for (uint32_t pi = 0; pi < pages_count; ++pi) {
        uint32_t pbase;
        std::memcpy(&pbase, pages_raw + size_t(pi) * 4, 4);
        if (pbase == 0) continue;
        uint32_t span = std::min<uint32_t>(32, blocks_n - pi * 32);
        if (pi * 32 >= blocks_n || uint64_t(pbase) + span > exc_count) return false;
        for (uint32_t bi = 0; bi < span; ++bi) {
            uint32_t mask, base;
            std::memcpy(&mask, exc_raw + size_t(pbase + bi) * 8, 4);
            std::memcpy(&base, exc_raw + size_t(pbase + bi) * 8 + 4, 4);
            if (base > vals_count) return false;
            total_masks += __builtin_popcount(mask);
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t bit = 1u << lane;
                if (!(mask & bit)) continue;
                uint64_t idx = uint64_t(pi * 32 + bi) * 32 + lane;
                if (idx >= total) return false;
                uint64_t vpos = uint64_t(base) + __builtin_popcount(mask & (bit - 1));
                if (vpos + 1 >= vals_count) return false;
                if (value_bytes == 1) out[off + idx] = vals_raw[vpos];
                else {
                    uint16_t v;
                    std::memcpy(&v, vals_raw + size_t(vpos) * 2, 2);
                    out[off + idx * 2] = uint8_t(v);
                    out[off + idx * 2 + 1] = uint8_t(v >> 8);
                }
            }
        }
    }
    return total_masks == uint64_t(vals_count - 1);
}
static bool is_routed_scale(const IndexTensor &t) {
    return t.dtype == DType::E8M0 &&
           (t.section <= HM_HMIDX_SECTION_MTP || t.section == HM_HMIDX_SECTION_DSPINE2) &&
           t.name.find(".ffn.experts.") != std::string::npos &&
           (t.name.ends_with(".w1.scale") || t.name.ends_with(".w3.scale") ||
            t.name.ends_with(".w2.scale"));
}
bool routed_u2(const IndexTensor &t) {
    return t.storage == HM_HMIDX_STORAGE_UE8M0_2BIT && is_routed_scale(t);
}
LayerU2Table compute_layer_u2_ok(std::span<const IndexTensor> tensors) {
    LayerU2Table ok;
    for (auto &sec : ok) sec.fill(true);
    for (const auto &t : tensors) {
        if (is_routed_scale(t) && t.storage != HM_HMIDX_STORAGE_UE8M0_2BIT &&
            t.section < kHmidxSections && t.layer >= 0 && t.layer < kLayers) {
            ok[t.section][t.layer] = false;
        }
    }
    return ok;
}
bool layer_allows_u2(const LayerU2Table &ok, const IndexTensor &t) {
    return !(is_routed_scale(t) && t.section < kHmidxSections && t.layer >= 0 &&
             t.layer < kLayers && !ok[t.section][t.layer]);
}

// Validate host bytes before publishing a device address. Page offsets are
// mask indices. Every nonempty page owns consecutive records, and each base
// counts exception values preceding its mask, excluding the final sentinel.
bool scales2_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical,
                  hm_scales2 &view) {
    view = {};
    if (!host || !dev || (uintptr_t(dev)&3u) || !logical || logical > UINT32_MAX ||
        len < 60 || std::memcmp(host,"HMU2",4)) return false;
    auto u32 = [&](size_t off) { uint32_t v; std::memcpy(&v,host+off,4); return v; };
    auto u64 = [&](size_t off) { uint64_t v; std::memcpy(&v,host+off,8); return v; };
    const uint64_t words = u64(24), pages = u64(32), records = u64(40), values = u64(48);
    const uint64_t blocks = (logical+31)/32;
    const uint64_t empty = std::min<uint64_t>(blocks,32);
    if (u32(4) != 1 || u64(8) != logical || u32(20) || words != (logical+15)/16 ||
        pages > (logical+1023)/1024 || records > blocks+empty || values > logical+1)
        return false;
    const size_t dir = 56+4*words, masks = dir+4*pages, vals = masks+8*records;
    if (vals+values != len) return false;
    hm_scales2 s{reinterpret_cast<const uint32_t *>(dev+56),u32(16),nullptr,nullptr,nullptr};
    if (pages || records || values) {
        if (pages != (logical+1023)/1024 || records < empty || !values || host[len-1]) return false;
        for (size_t j = 0; j < empty; ++j) if (u64(masks+8*j)) return false;
        size_t next = empty, prefix = 0;
        for (size_t i = 0; i < pages; ++i) {
            size_t base = u32(dir+4*i);
            if (!base) continue;
            const size_t span = std::min<uint64_t>(32,blocks-i*32);
            if (base != next || span > records-next) return false;
            for (size_t j = 0; j < span; ++j) {
                size_t offset = masks+8*(base+j);
                uint32_t mask = u32(offset);
                unsigned live = unsigned(std::min<uint64_t>(32,logical-32*(i*32+j)));
                if ((live < 32 && mask >> live) || u32(offset+4) != prefix) return false;
                prefix += __builtin_popcount(mask);
            }
            next += span;
        }
        if (next != records || prefix+1 != values) return false;
        s.pages = reinterpret_cast<const uint32_t *>(dev+dir);
        s.exceptions = reinterpret_cast<const hm_exceptions *>(dev+masks);
        s.values = dev+vals;
    }
    view = s;
    return true;
}

static bool unpack_u2(const uint8_t *src, size_t len, uint64_t logical, std::vector<uint8_t> &out) {
    hm_scales2 view;
    if (!scales2_view(src,src,len,logical,view)) return false;
    const auto n = uint32_t(logical);
    const auto *codes = reinterpret_cast<const uint8_t *>(view.codes);
    out.assign(n, 0);
    uint8_t lutb[4];
    std::memcpy(lutb, &view.lut, 4);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t word;
        std::memcpy(&word, codes + size_t(i / 16) * 4, 4);
        out[i] = lutb[(word >> (2 * (i % 16))) & 3];
    }
    if (view.pages) {
        uint64_t counts[3];
        std::memcpy(counts,src+32,sizeof(counts));
        if (counts[2] > UINT32_MAX ||
            !apply_patches(out,0,n,reinterpret_cast<const uint8_t *>(view.pages),uint32_t(counts[0]),
                           reinterpret_cast<const uint8_t *>(view.exceptions),uint32_t(counts[1]),
                           view.values,uint32_t(counts[2]),1)) return false;
    }
    return true;
}
bool zip3_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical, hm_zip3 &view) {
    if (!host || !dev || len < 41 || std::memcmp(host, "HMZ3", 4) != 0) return false;
    uint32_t version;
    uint64_t n, blocks, escapes;
    std::memcpy(&version, host + 4, 4);
    std::memcpy(&n, host + 8, 8);
    std::memcpy(&blocks, host + 24, 8);
    std::memcpy(&escapes, host + 32, 8);
    if (version != 2 || !n || n > len - 41 || n % 32 || logical != n * 2 || host[16] > 249 ||
        blocks != n / 32 || blocks > (len - 41 - n) / 16 || escapes > UINT32_MAX ||
        escapes != len - 41 - n - blocks * 16 || host[len - 1] != 0 ||
        (uintptr_t(dev + 40 + n) & 3u)) return false;
    uint64_t count = 0;
    const uint8_t *planes = host + 40 + n, *prefix = planes + blocks * 12;
    for (size_t b = 0; b < blocks; ++b) {
        uint32_t words[3], start;
        std::memcpy(words, planes + b*12, 12);
        std::memcpy(&start, prefix + b*4, 4);
        if (start != count) return false;
        count += __builtin_popcount(words[0] & words[1] & words[2]);
    }
    if (count != escapes) return false;
    view = {dev + 40, reinterpret_cast<const uint32_t *>(dev + 40 + n),
            reinterpret_cast<const uint32_t *>(dev + 40 + n + blocks*12),
            dev + 40 + n + blocks*16, host[16]};
    return true;
}

static bool unpack_z3(const uint8_t *src, size_t len, uint64_t logical, std::vector<uint8_t> &out) {
    if (len < 40 || std::memcmp(src, "HMZ3", 4) != 0) return false;
    const uint8_t *p = src + 4;
    auto rd32 = [&]() { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
    uint32_t version = rd32();
    uint64_t n; std::memcpy(&n, p, 8); p += 8;
    uint8_t first = *p++;
    p += 7;
    uint64_t blocks, esc;
    std::memcpy(&blocks, p, 8); p += 8;
    std::memcpy(&esc, p, 8); p += 8;
    if (version != 2 || n == 0 || first > 249 || n > len || esc > n || blocks != (n + 31) / 32 || src[len - 1]) return false;
    uint64_t expected = 40 + n + blocks * 12 + blocks * 4 + esc + 1;
    if (len != expected || logical != n * 2) return false;
    const uint8_t *sm = p;
    p += n;
    const uint8_t *planes = p;
    p += blocks * 12;
    const uint8_t *prefix = p;
    p += blocks * 4;
    const uint8_t *exps = p;
    out.resize(size_t(n) * 2);
    uint64_t escaped = 0;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t b = i / 32, lane = i % 32;
        uint32_t pl[3];
        std::memcpy(pl, planes + b * 12, 12);
        uint32_t pref;
        std::memcpy(&pref, prefix + b * 4, 4);
        if (!lane && pref != escaped) return false;
        uint32_t code = ((pl[0] >> lane) & 1u) | (((pl[1] >> lane) & 1u) << 1) |
                        (((pl[2] >> lane) & 1u) << 2);
        uint32_t mask = pl[0] & pl[1] & pl[2];
        uint32_t bit = 1u << lane;
        uint32_t exponent = (first + code) & 0xff;
        if (mask & bit) {
            uint64_t vpos = uint64_t(pref) + __builtin_popcount(mask & (bit - 1));
            if (vpos >= esc) return false;
            ++escaped;
            exponent = exps[vpos];
        }
        uint8_t s = sm[i];
        uint16_t word = uint16_t((s & 0x7f) | (exponent << 7) | ((s & 0x80) << 8));
        out[i * 2] = uint8_t(word);
        out[i * 2 + 1] = uint8_t(word >> 8);
    }
    return escaped == esc;
}
static bool unpack_mda2(const uint8_t *src, size_t len, uint64_t logical, std::vector<uint8_t> &out) {
    struct __attribute__((packed)) H {
        char magic[4];
        uint32_t version, rows, cols, rank, flags;
        uint64_t data_len, scales_len, a_count, b_count, pages, exc, vals;
        uint64_t data_off, scales_off, a_off, b_off, pages_off, exc_off, vals_off;
    };
    if (len < sizeof(H)) return false;
    H h;
    std::memcpy(&h, src, sizeof(h));
    if (std::memcmp(h.magic, "MDA2", 4) != 0 || h.version != 2 || h.rank != 32 || h.flags != 0 ||
        h.rows == 0 || h.cols == 0 || h.rows % 32 || h.cols % 32 || h.data_len != uint64_t(h.rows) * h.cols ||
        h.scales_len != uint64_t(h.rows / 32) * (h.cols / 32) || h.a_count != uint64_t(32) * h.cols ||
        h.b_count != uint64_t(h.rows) * 32)
        return false;
    if (logical != uint64_t(h.rows) * h.cols * 2) return false;
    auto check = [&](uint64_t off, uint64_t bytes) { return off >= sizeof(H) && (off % 16) == 0 && off + bytes <= len; };
    if (!check(h.data_off, h.data_len) || !check(h.scales_off, h.scales_len) ||
        !check(h.a_off, h.a_count * 4) || !check(h.b_off, h.b_count * 4) ||
        !check(h.pages_off, h.pages * 4) || !check(h.exc_off, h.exc * 8) ||
        !check(h.vals_off, h.vals * 2))
        return false;
    const uint8_t *codes = src + h.data_off;
    const uint8_t *scales = src + h.scales_off;
    const float *a = reinterpret_cast<const float *>(src + h.a_off);
    const float *b = reinterpret_cast<const float *>(src + h.b_off);
    uint32_t rows = h.rows, cols = h.cols;
    std::vector<uint16_t> flat(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            float delta = 0.f;
            for (int j = 0; j < 32; ++j)
                delta = std::fmaf(b[size_t(r) * 32 + j], a[size_t(j) * cols + c], delta);
            uint8_t code = codes[size_t(r) * cols + c];
            float mag = e4m3_val(code & 0x7f);
            if (code & 0x80) mag = -mag;
            float sc = std::ldexp(1.f, int(scales[size_t(r / 32) * (cols / 32) + c / 32]) - 127);
            float v = mag * sc;
            flat[size_t(r) * cols + c] = f32_bf16(v + delta);
        }
    }
    out.assign(size_t(rows) * cols * 2, 0);
    std::memcpy(out.data(), flat.data(), out.size());
    if (h.pages) {
        if (h.pages != (logical / 2 + 1023) / 1024 || h.exc == 0 || h.vals == 0) return false;
        if (!apply_patches(out, 0, rows * cols, src + h.pages_off, uint32_t(h.pages), src + h.exc_off,
                           uint32_t(h.exc), src + h.vals_off, uint32_t(h.vals), 2))
            return false;
    } else if (h.exc || h.vals) return false;
    return true;
}
uint8_t storage_unpack(uint32_t storage, const uint8_t *src, uint64_t stored,
                       uint64_t logical, std::vector<uint8_t> &out) {
    switch (storage) {
    case HM_HMIDX_STORAGE_RAW: return stored == logical ? 1 : 0;
    case HM_HMIDX_STORAGE_UE8M0_2BIT:
        return unpack_u2(src, size_t(stored), logical, out) ? 1 : 0;
    case HM_HMIDX_STORAGE_ZIPSERV3B:
        return unpack_z3(src, size_t(stored), logical, out) ? 1 : 0;
    case HM_HMIDX_STORAGE_MODE_A:
        return unpack_mda2(src, size_t(stored), logical, out) ? 1 : 0;
    default: return 0;
    }
}

static bool native_zip3(const IndexTensor &t) {
    return t.storage == HM_HMIDX_STORAGE_ZIPSERV3B && t.dtype == DType::BF16 &&
           t.local_rows && t.local_cols && !(t.local_cols%32) &&
           !(t.section == HM_HMIDX_SECTION_DFLY && t.name.find(".shared_experts.") != std::string::npos);
}

size_t tensor_side_bytes(const IndexTensor &t, bool allow_u2) {
    if (t.storage == HM_HMIDX_STORAGE_RAW || native_zip3(t) || (allow_u2 && routed_u2(t))) return 0;
    return (t.logical_len+255)&~size_t(255);
}

// Only formats without a device reader consume the side arena. The host
// and device addresses can differ, including for the native scale directory.
bool TensorSide::bind(const IndexTensor &t, const uint8_t *src, const uint8_t *dev,
                      std::vector<uint8_t> &raw, TensorRef &tr, bool allow_u2) {
    if (!src || !dev || !t.stored_len || t.stored_len > t.logical_len) return false;
    tr = {dev,t.logical_len,t.dtype,t.axis,t.local_rows,t.local_cols,t.glob_rows,
          t.glob_cols,t.row_off,t.col_off,t.replicated,t.scale};
    if (t.section == HM_HMIDX_SECTION_DFLY && t.name.ends_with(".gate.bias_vl")) {
        if (t.stored_len%sizeof(float)) return false;
        for (size_t b = 0; b < t.stored_len; b += sizeof(float)) {
            float bias;
            std::memcpy(&bias,src+b,sizeof(bias));
            if (bias != 0.f) return false;
        }
    }
    if (t.storage == HM_HMIDX_STORAGE_RAW) return t.stored_len == t.logical_len;
    if (allow_u2 && routed_u2(t)) return scales2_view(src,dev,t.stored_len,t.logical_len,tr.scales2);
    if (native_zip3(t)) {
        tr.is_zip3 = zip3_view(src,dev,t.stored_len,t.logical_len,tr.zip3);
        return tr.is_zip3;
    }
    const auto advance = tensor_side_bytes(t, allow_u2);
    if (!host || !device || advance > remaining ||
        !storage_unpack(t.storage,src,t.stored_len,t.logical_len,raw) || raw.size() != t.logical_len)
        return false;
    std::memcpy(host,raw.data(),raw.size());
    tr.ptr = device;
    host += advance;
    device += advance;
    remaining -= advance;
    return true;
}
}
#include "workspace.cpp"
