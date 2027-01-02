// mb4 host harness: three ranks over a model of the real transport primitives.
//
// Compiles the real extracted V functions (or the candidate's patched copies)
// with only the engine type renamed, and drives them through a transport model
// that reproduces the two properties read in transport/src/rdma_fabric.cpp:
// an inline exchange needs all live peers on the same consecutive sequence
// with the same length, and an equal-byte allgather rejects a length mismatch
// on the receiver. A missing or desynchronised peer ends in a fatal fabric,
// exactly as set_fatal does. No device, network, model or timing is involved.
#include "runtime_internal.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numeric>
#include <string_view>
#include <thread>
#include <vector>

#define REQUIRE(c)                                                                      \
    do {                                                                                \
        if (!(c)) {                                                                     \
            std::fprintf(stderr, "check %d: %s\n", __LINE__, #c);                       \
            std::abort();                                                               \
        }                                                                               \
    } while (0)

namespace hmrt {

#define run_drafts run_fixture_drafts

// ---------------------------------------------------------------- transport model
struct Model {
    struct Rec {
        unsigned rank = 0;
        int type = 0; // 0 inline header, 1 allgather body
        uint32_t kind = 0, ordinal = 0, status = 0;
        uint32_t words[24]{};
        size_t bytes = 0;
        std::vector<uint8_t> body;
    };
    std::mutex m;
    std::condition_variable cv;
    bool fatal = false;
    std::array<bool, 3> silent{}, done{}, waiting{};
    // One mailbox ring per rank, indexed by round, like the real inline
    // mailboxes: a record stays readable until the ring laps.
    static constexpr unsigned kRing = 8;
    struct InlBox {
        uint64_t round = UINT64_MAX;
        uint32_t len = 0;
        uint8_t bytes[HM_RDMA_INLINE_MAX_BYTES]{};
    } inl[3][kRing];
    uint64_t inl_next[3]{};
    struct AgBox {
        uint64_t round = UINT64_MAX;
        size_t bytes = 0;
        std::vector<uint8_t> data;
    } ag[3][kRing];
    uint64_t ag_next[3]{};
    struct Waiter {
        int type = 0;
        uint64_t round = 0;
        uint32_t len = 0;
        size_t bytes = 0;
    } wait[3]{};
    std::vector<Rec> recs;
    size_t rec_base = 0;
    std::array<unsigned, 3> timeouts{};
    bool overflow = false;

    static bool live(const Model &f, unsigned r) { return !f.silent[r]; }
    static bool inl_ready(const Model &f, unsigned me, uint64_t round, uint32_t len) {
        for (unsigned r = 0; r < 3; ++r) {
            if (r == me || !live(f, r)) continue;
            const auto &b = f.inl[r][round % kRing];
            if (b.round != round || b.len != len) return false;
        }
        return true;
    }
    static bool ag_ready(const Model &f, unsigned me, uint64_t round, size_t bytes) {
        for (unsigned r = 0; r < 3; ++r) {
            if (r == me || !live(f, r)) continue;
            const auto &b = f.ag[r][round % kRing];
            if (b.round != round || b.bytes != bytes) return false;
        }
        return true;
    }
    static bool can_progress(const Model &f, unsigned r) {
        if (!f.waiting[r]) return true;
        const auto &w = f.wait[r];
        return w.type == 0 ? inl_ready(f, r, w.round, w.len) : ag_ready(f, r, w.round, w.bytes);
    }
    // Every live rank is parked and at least one cannot advance: no message can
    // ever arrive, so the real transport would run into its collective timeout.
    static bool deadlocked(const Model &f) {
        bool any = false;
        for (unsigned r = 0; r < 3; ++r) {
            if (!live(f, r)) continue;
            if (!f.waiting[r]) return false;   // someone is still computing
            if (can_progress(f, r)) return false; // someone can still advance
            any = true;
        }
        return any;
    }
    // A live peer that already returned from the phase will never post again.
    static bool peer_gone(const Model &f, unsigned me) {
        for (unsigned r = 0; r < 3; ++r)
            if (r != me && live(f, r) && f.done[r] && !f.waiting[r]) return true;
        return false;
    }
    void record(Rec &&r) {
        if (recs.size() - rec_base >= 4096) {
            overflow = true;
            return;
        }
        recs.push_back(std::move(r));
    }
};

// ---------------------------------------------------------------- engine fixture
struct Entry {
    uint32_t bs = 0, rows = 0, max_count = 0;
    uint64_t step = 0;
    bool greedy = false;
    struct Slot {
        uint32_t slot, count, pos, anchor;
        uint64_t seed;
        float temperature, top_p;
        uint32_t top_k;
        bool operator==(const Slot &) const = default;
    };
    std::vector<Slot> slots;
    bool operator==(const Entry &o) const {
        return bs == o.bs && rows == o.rows && max_count == o.max_count && step == o.step &&
               greedy == o.greedy && slots == o.slots;
    }
};

struct Fixture {
    struct {
        unsigned rank = 0;
    } cfg;
    struct {
        bool connected = true;
        void *rdma = reinterpret_cast<void *>(1);
        int peer_link[3] = {1, 0, 0};
    } fabric;
    struct {
        bool dfly = false, dspine2 = true;
        uint32_t head_rows = 43093, head_off = 0;
    } w;
    std::vector<SeqState *> slot_seq;
    uint64_t spec_q_slab_mask = 0;
    bool adaptive = true;
    uint32_t suffix_limit = 128, suffix_min = 4;
    uint32_t dspine2_k = kDspine2Block, dspark_k = kMtpBlock;
    float dspine2_min_cum_prob = 0.30f;
    uint32_t spec_max_active = 3, spec_multi_k = 2;
    bool rdma_zero_copy = true, tier1_fusions = false;
    void *pipe = nullptr;
    Model *model = nullptr;
    // harness bookkeeping
    std::vector<Entry> entries;
    bool fail_inside_group = false;
};

using FixtureRunner = hm_engine_status_t(Fixture &, const DraftBatch &, uint64_t);
FixtureRunner run_drafts;
hm_engine_status_t dspine2_draft_batch(Fixture &, const Dspine2Batch &, bool, uint64_t, uint32_t,
                                       Dspine2DraftBudget *);
SeqState *seq_lookup(Fixture &e, uint32_t id, bool create) {
    REQUIRE(!create && id && id <= e.slot_seq.size());
    return e.slot_seq[id - 1];
}
bool apply_external_seed(Fixture &, SeqState &, unsigned) { return false; }
hm_engine_status_t run_drafts(Fixture &, const DraftBatch &, uint64_t) { std::abort(); }

// ---------------------------------------------------------------- modelled primitives
static hm_engine_status_t model_inline(Fixture &e, hm_rdma_inline_exchange_t &ex) {
    Model &f = *e.model;
    std::unique_lock<std::mutex> lk(f.m);
    const unsigned me = e.cfg.rank;
    if (f.fatal) return HM_ENGINE_E_RDMA;
    const uint64_t round = f.inl_next[me];
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me || !Model::live(f, r)) continue;
        const auto &b = f.inl[r][round % Model::kRing];
        if (b.round == round && b.len != ex.length) { // receiver length check
            f.fatal = true;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
        if (b.round != UINT64_MAX && b.round > round) { // peer is ahead: skipped exchange
            f.fatal = true;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
    }
    auto &box = f.inl[me][round % Model::kRing];
    if (box.round != UINT64_MAX && box.round + Model::kRing > round) { // ring lapped
        f.fatal = true;
        f.cv.notify_all();
        return HM_ENGINE_E_RDMA;
    }
    f.inl_next[me] = round + 1;
    box.round = round;
    box.len = ex.length;
    std::memcpy(box.bytes, ex.local, ex.length);
    Model::Rec rec;
    rec.rank = me;
    rec.type = 0;
    rec.bytes = ex.length;
    std::memcpy(rec.words, ex.local, sizeof(rec.words));
    rec.kind = rec.words[21];
    rec.status = rec.words[1];
    rec.ordinal = rec.words[2];
    f.record(std::move(rec));
    f.wait[me] = {0, round, ex.length, 0};
    f.waiting[me] = true;
    f.cv.notify_all();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    for (;;) {
        if (Model::inl_ready(f, me, round, ex.length)) break;
        if (Model::deadlocked(f) || Model::peer_gone(f, me) ||
            std::chrono::steady_clock::now() > deadline) {
            f.fatal = true;
            f.timeouts[me]++;
            f.waiting[me] = false;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
        f.cv.wait_for(lk, std::chrono::milliseconds(5));
    }
    unsigned link = 0;
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me) continue;
        std::memset(ex.peer[link], 0, HM_RDMA_INLINE_MAX_BYTES);
        std::memcpy(ex.peer[link], f.inl[r][round % Model::kRing].bytes, ex.length);
        ++link;
    }
    f.waiting[me] = false;
    f.cv.notify_all();
    return HM_ENGINE_OK;
}

static hm_engine_status_t model_allgather(Fixture &e, const void *local, size_t bytes, void *dst,
                                          bool keep) {
    Model &f = *e.model;
    std::unique_lock<std::mutex> lk(f.m);
    const unsigned me = e.cfg.rank;
    if (f.fatal) return HM_ENGINE_E_RDMA;
    const uint64_t round = f.ag_next[me];
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me || !Model::live(f, r)) continue;
        const auto &b = f.ag[r][round % Model::kRing];
        if (b.round == round && b.bytes != bytes) { // receiver length check
            f.fatal = true;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
        if (b.round != UINT64_MAX && b.round > round) {
            f.fatal = true;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
    }
    auto &box = f.ag[me][round % Model::kRing];
    if (box.round != UINT64_MAX && box.round + Model::kRing > round) {
        f.fatal = true;
        f.cv.notify_all();
        return HM_ENGINE_E_RDMA;
    }
    f.ag_next[me] = round + 1;
    box.round = round;
    box.bytes = bytes;
    Model::Rec rec;
    rec.rank = me;
    rec.type = 1;
    rec.bytes = bytes;
    if (keep) {
        box.data.assign(static_cast<const uint8_t *>(local),
                        static_cast<const uint8_t *>(local) + bytes);
        rec.body = box.data;
    } else {
        box.data.clear();
    }
    f.record(std::move(rec));
    f.wait[me] = {1, round, 0, bytes};
    f.waiting[me] = true;
    f.cv.notify_all();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    for (;;) {
        if (Model::ag_ready(f, me, round, bytes)) break;
        if (Model::deadlocked(f) || Model::peer_gone(f, me) ||
            std::chrono::steady_clock::now() > deadline) {
            f.fatal = true;
            f.timeouts[me]++;
            f.waiting[me] = false;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
        f.cv.wait_for(lk, std::chrono::milliseconds(5));
    }
    if (dst && keep) {
        auto *out = static_cast<uint8_t *>(dst);
        for (unsigned r = 0; r < 3; ++r) {
            if (r == me) {
                std::memcpy(out + size_t(r) * bytes, local, bytes);
            } else {
                const auto &b = f.ag[r][round % Model::kRing];
                std::memcpy(out + size_t(r) * bytes, b.data.data(), bytes);
            }
        }
    }
    f.waiting[me] = false;
    f.cv.notify_all();
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_inline(Fixture &e, hm_rdma_inline_exchange_t &ex, uint64_t) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    return model_inline(e, ex);
}

hm_engine_status_t allgather_equal_bytes(Fixture &e, const void *local_src, size_t per_rank_bytes,
                                         void *dst_3x) {
    if (!e.fabric.connected || !e.fabric.rdma || !local_src || !dst_3x || !per_rank_bytes ||
        per_rank_bytes * 3u > HM_RDMA_MAX_PAYLOAD_BYTES)
        return HM_ENGINE_E_PROTOCOL;
    return model_allgather(e, local_src, per_rank_bytes, dst_3x, true);
}

// The group's own Pass-1 full-packet allgather: same rendezvous and same
// receiver length check, payload not retained (131072 B per rank at bs=2).
static hm_engine_status_t model_group_collective(Fixture &e, size_t bytes) {
    return model_allgather(e, nullptr, bytes, nullptr, false);
}

#include "gate.inc"
#include "logic.inc"

size_t packet_length(uint32_t rows, uint32_t k) {
#include "length.inc"
    return per_rank_bytes;
}

hm_engine_status_t dspine2_draft_batch(Fixture &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active, Dspine2DraftBudget *budget) {
    REQUIRE(step && budget && active >= batch.size);
    const uint32_t bs = batch.size, rows = batch.rows();
    uint32_t max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) max_count = std::max(max_count, batch.slots[b].count);
    const uint32_t k_cand = kDspine2Pass1TopK;
    Entry entry;
    entry.bs = bs;
    entry.rows = rows;
    entry.max_count = max_count;
    entry.step = step;
    entry.greedy = greedy;
    for (uint32_t b = 0; b < bs; ++b) {
        const auto &x = batch.slots[b];
        const auto &s = *e.slot_seq[x.slot];
        entry.slots.push_back({x.slot, x.count, x.pos, x.anchor, s.sp.seed, s.sp.temperature,
                               s.sp.top_p, s.sp.top_k});
    }
    e.entries.push_back(std::move(entry));
    const size_t per_rank_bytes = packet_length(rows, k_cand);
    auto st = model_group_collective(e, per_rank_bytes);
    if (st != HM_ENGINE_OK) return st;
    if (e.fail_inside_group) return HM_ENGINE_E_PROTOCOL;
    if (!greedy) return HM_ENGINE_E_PROTOCOL; // no sampled arithmetic in this fixture
    const auto threshold = dspine2_stream_min_cum_prob(e.dspine2_min_cum_prob, active);
    uint32_t mask = (1u << bs) - 1u;
    double prob[kDspine2Slots]{}, cum[kDspine2Slots]{};
    std::fill_n(prob, bs, 1.0);
    std::fill_n(cum, bs, 1.0);
    for (unsigned j = 0; j < max_count; ++j) {
        for (unsigned b = 0; b < bs; ++b) {
            REQUIRE(mask & (1u << b));
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            seq.pending_drafts[j] = 1000u + step * 16u + j;
            seq.pending_q_deterministic = true;
            seq.pending_draft_count = j + 1;
        }
        dspine2_update_greedy_active(bs, batch, j, prob, threshold, cum, mask);
    }
    REQUIRE(mask == 0);
    for (unsigned b = 0; b < bs; ++b) {
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        uint32_t extra[kSpecMaxDrafts]{};
        REQUIRE(ngram_draft_extended(seq.history, batch.slots[b].anchor, seq.pending_drafts,
                                     seq.pending_draft_count, extra, e.suffix_limit,
                                     e.suffix_min) == 0);
    }
    return HM_ENGINE_OK;
}

// ---------------------------------------------------------------- plan construction
hm_engine_status_t make_plan(Fixture &e, const hm_step_batch_t &batch, StepPlan &plan) {
    bool batch_verify = false;
    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    auto st = batch_draft_counts(e, batch, counts, batch_verify);
    if (st != HM_ENGINE_OK) return st;
    plan = {};
    plan.step_id = batch.step_id + 1;
    for (unsigned si = 0; si < batch.n_slots; ++si) {
        const auto &slot = batch.slots[si];
        auto *s = seq_lookup(e, slot.seq_id, false);
        unsigned start_pos = s->processed, slot_index = si;
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.sp = s->sp;
        meta.flags = 1;
        meta.pos = start_pos;
        meta.token_count = 1;
        const auto *tokens = batch.inline_tokens;
#include "slotplan.inc"
        } else {
            plan.rows.push_back({s->seq_id, s->processed, tokens[si], 0, si, UINT32_MAX, 3u});
        }
    }
    return HM_ENGINE_OK;
}

// ---------------------------------------------------------------- rank fixture
struct RankRun {
    Fixture e;
    hm_step_batch_t batch{};
    std::vector<SeqState> seqs;
    std::vector<DraftRequest> req;
    int rounding = FE_TONEAREST;
    hm_engine_status_t status = HM_ENGINE_OK;
    StepPlan resolved;
    unsigned n = 0, alloc = 0;

    RankRun(unsigned slots, unsigned alloc_, int mode, unsigned rank, unsigned mk,
            unsigned max_active, unsigned suffix, bool adaptive_, float threshold, Model *m,
            uint64_t seed)
        : seqs(alloc_), req(alloc_), rounding(mode), n(slots), alloc(alloc_) {
        REQUIRE(slots >= 1 && slots <= alloc_ && alloc_ <= kSpecSlots);
        e.cfg.rank = rank;
        e.spec_multi_k = mk;
        e.spec_max_active = max_active;
        e.adaptive = adaptive_;
        e.suffix_limit = suffix;
        e.dspine2_min_cum_prob = threshold;
        e.model = m;
        e.w.head_off = rank * 43093u;
        batch.n_slots = slots;
        batch.step_id = 1;
        batch.n_inline_tokens = slots;
        for (unsigned i = 0; i < alloc_; ++i) {
            auto &s = seqs[i];
            s.slot = int(i);
            s.seq_id = i + 1;
            s.active = i < slots;
            s.sp.flags = 1;
            s.sp.temperature = 0.f;
            s.sp.max_tokens = 8192;
            s.sp.seed = seed;
            s.processed = 409600;
            s.emitted = 1;
            for (unsigned t = 0; t < s.processed; ++t)
                s.history.append(50000u + (t + i * 97u) % 70000u, suffix != 0);
            s.history.append(100u + i, suffix != 0);
        }
        for (unsigned i = 0; i < slots; ++i) {
            e.slot_seq.push_back(&seqs[i]);
            batch.slots[i].seq_id = i + 1;
            batch.slots[i].token_count = 1;
            batch.slots[i].flags = 1;
            batch.slots[i].token_offset = i;
            batch.inline_tokens[i] = 100 + i;
            req[i] = {&seqs[i], batch.inline_tokens[i]};
        }
    }
    void activate_extra() {
        REQUIRE(n + 1 <= alloc);
        seqs[n].active = true;
        e.slot_seq.push_back(&seqs[n]);
        batch.slots[n].seq_id = n + 1;
        batch.slots[n].token_count = 1;
        batch.slots[n].flags = 1;
        batch.slots[n].token_offset = n;
        batch.inline_tokens[n] = 100 + n;
        batch.n_slots = n + 1;
        batch.n_inline_tokens = n + 1;
        ++n;
    }
    void set() const { REQUIRE(!std::fesetround(rounding)); }
    void consume(const StepPlan &plan, unsigned requested) {
        set();
        for (unsigned i = 0; i < batch.n_slots; ++i) {
            auto &s = seqs[i];
            unsigned rows = plan.slots[i].token_count;
            if (!(rows >= 1 && rows <= 9 && rows == s.pending_draft_count + 1)) {
                std::fprintf(stderr, "consume i=%u rows=%u pending=%u offer=%llu suffix_hit=%d "
                             "spec_verify=%u slots=%zu step=%llu\n", i, rows, s.pending_draft_count,
                             (unsigned long long)s.offer.step, int(s.suffix_hit), plan.spec_verify,
                             plan.slots.size(), (unsigned long long)plan.step_id);
                REQUIRE(false);
            }
            if (requested) REQUIRE(requested <= rows);
            const unsigned expected = requested ? requested : std::min(rows, 4u);
            uint32_t targets[9]{};
            for (unsigned j = 0; j + 1 < rows; ++j) targets[j] = s.pending_drafts[j];
            targets[expected - 1] = 30000 + batch.step_id;
            auto accepted = spec_valid_rows(rows, greedy_commit_count(targets, s.pending_drafts, rows,
                                                                     s.sp.max_tokens - s.emitted,
                                                                     s.sp.eos_token_id));
            REQUIRE(accepted == expected);
            for (unsigned k = 0; k < accepted; ++k) s.history.append(targets[k], e.suffix_limit != 0);
            s.observe(rows, accepted);
            s.processed += accepted;
            s.emitted += accepted;
            s.pending_draft_count = 0;
            s.pending_q_deterministic = false;
            batch.inline_tokens[i] = targets[accepted - 1];
            req[i].anchor = targets[accepted - 1];
        }
        ++batch.step_id;
    }
};

// ---------------------------------------------------------------- phases and checks
enum Phase { Propose = 0, Resolve = 1 };
enum : unsigned {
    V_STATUS = 1u,      // ranks returned different status codes
    V_LONE = 2u,        // a rank entered a group another rank did not enter
    V_DESC = 4u,        // entered groups differ in descriptor
    V_UNADMITTED = 8u,  // a rank entered a group that was not unanimously admitted
    V_RECCOUNT = 16u,   // ranks published different numbers of gate records
    V_STALE = 32u,      // a published descriptor does not describe the group that ran
};

struct PhaseOut {
    std::array<hm_engine_status_t, 3> status{};
    std::array<std::vector<Entry>, 3> entries;
    std::vector<Model::Rec> recs;
    unsigned viol = 0;
    std::array<unsigned, 3> rounds{}, framed{}, gcolls{}, gbytes{};
};

struct GroupRec {
    uint32_t ordinal = 0;
    const Model::Rec *hdr = nullptr;
    const Model::Rec *body = nullptr;
};

static std::array<std::vector<GroupRec>, 3> group_records(const std::vector<Model::Rec> &recs) {
    std::array<std::vector<GroupRec>, 3> out;
    for (unsigned r = 0; r < 3; ++r) {
        const Model::Rec *pending = nullptr;
        for (const auto &rec : recs) {
            if (rec.rank != r) continue;
            if (rec.type == 0) {
                if (pending) out[r].push_back({pending->ordinal, pending, nullptr});
                pending = rec.kind == 1u ? &rec : nullptr;
            } else if (pending && rec.bytes == size_t(pending->words[20]) * 4u) {
                out[r].push_back({pending->ordinal, pending, &rec});
                pending = nullptr;
            }
        }
        if (pending) out[r].push_back({pending->ordinal, pending, nullptr});
    }
    return out;
}

// Recomputed from the observed wire records, independently of the gate code.
static bool admitted(const std::array<std::vector<GroupRec>, 3> &g, uint32_t ordinal) {
    const GroupRec *rec[3] = {nullptr, nullptr, nullptr};
    for (unsigned r = 0; r < 3; ++r)
        for (const auto &x : g[r])
            if (x.ordinal == ordinal) {
                if (rec[r]) return false;
                rec[r] = &x;
            }
    for (unsigned r = 0; r < 3; ++r) {
        if (!rec[r] || !rec[r]->body) return false;
        if (rec[r]->hdr->status != 0u) return false;
        if (std::memcmp(rec[r]->hdr->words, rec[0]->hdr->words, sizeof(rec[0]->hdr->words)) != 0)
            return false;
        if (rec[r]->body->body != rec[0]->body->body) return false;
    }
    return true;
}

static unsigned violations(const PhaseOut &o, bool gated) {
    unsigned v = 0;
    if (!(o.status[0] == o.status[1] && o.status[1] == o.status[2])) v |= V_STATUS;
    const auto &e0 = o.entries[0];
    for (unsigned r = 1; r < 3; ++r) {
        if (o.entries[r].size() != e0.size()) {
            v |= V_LONE;
            continue;
        }
        for (size_t i = 0; i < e0.size(); ++i)
            if (!(o.entries[r][i] == e0[i])) v |= V_DESC;
    }
    if (gated) {
        size_t counts[3]{};
        for (const auto &rec : o.recs) ++counts[rec.rank];
        if (counts[0] != counts[1] || counts[1] != counts[2]) v |= V_RECCOUNT;
        const auto groups = group_records(o.recs);
        for (unsigned r = 0; r < 3; ++r)
            for (size_t i = 0; i < o.entries[r].size(); ++i) {
                if (i >= groups[r].size() || !admitted(groups, groups[r][i].ordinal)) {
                    v |= V_UNADMITTED;
                    break;
                }
                // The published descriptor must describe the group that ran.
                const auto &g = groups[r][i];
                const auto &e = o.entries[r][i];
                bool fresh = g.hdr->words[6] == e.bs && g.hdr->words[7] == e.rows &&
                             (g.hdr->words[8] & 1u) == unsigned(e.greedy) &&
                             (g.hdr->words[8] >> 8) == e.max_count &&
                             g.body->body.size() == size_t(e.bs) * 20u * 4u;
                for (size_t b = 0; fresh && b < e.slots.size(); ++b) {
                    const uint32_t *w = reinterpret_cast<const uint32_t *>(g.body->body.data()) +
                                        b * 20u;
                    const auto &s = e.slots[b];
                    fresh = w[1] == s.slot && w[2] == s.pos && w[3] == s.anchor && w[4] == s.count &&
                            w[8] == std::bit_cast<uint32_t>(s.temperature) &&
                            w[9] == std::bit_cast<uint32_t>(s.top_p) && w[10] == s.top_k &&
                            w[11] == uint32_t(s.seed) && w[12] == uint32_t(s.seed >> 32);
                }
                if (!fresh) v |= V_STALE;
            }
    }
    return v;
}

struct Hooks {
    bool skip_rank2 = false;
    std::array<int, 3> step_offset{0, 0, 0};
};

static PhaseOut run_phase(std::array<std::unique_ptr<RankRun>, 3> &ranks, Phase ph,
                          const StepPlan *plan, const Hooks &hk) {
    Model &f = *ranks[0]->e.model;
    {
        std::lock_guard<std::mutex> lk(f.m);
        f.recs.clear();
        f.done = {false, false, false};
        f.waiting = {false, false, false};
    }
    for (auto &r : ranks) r->e.entries.clear();
    std::array<std::thread, 3> th;
    for (unsigned id = 0; id < 3; ++id) {
        th[id] = std::thread([&, id] {
            auto &r = *ranks[id];
            r.set();
            if (hk.skip_rank2 && id == 2) {
                r.status = HM_ENGINE_E_PROTOCOL; // declines without publishing anything
            } else if (ph == Propose) {
                r.status = propose_batch(r.e, {r.req.data(), r.req.size()}, r.batch.n_slots,
                                         uint64_t(int64_t(r.batch.step_id) + hk.step_offset[id]));
            } else {
                auto b = *plan;
                b.step_id = uint64_t(int64_t(b.step_id) + hk.step_offset[id]);
                r.status = resolve_drafts(r.e, b, run_fixture_drafts);
                r.resolved = b;
            }
            std::lock_guard<std::mutex> lk(f.m);
            f.done[id] = true;
            f.cv.notify_all();
        });
    }
    for (auto &t : th) t.join();
    PhaseOut out;
    for (unsigned id = 0; id < 3; ++id) {
        out.status[id] = ranks[id]->status;
        out.entries[id] = ranks[id]->e.entries;
    }
    {
        std::lock_guard<std::mutex> lk(f.m);
        out.recs = f.recs;
    }
    for (const auto &rec : out.recs) {
        if (rec.type == 0) {
            out.rounds[rec.rank]++;
            out.framed[rec.rank] += HM_RDMA_INLINE_MAX_BYTES;
        } else if (rec.bytes >= 65536u) {
            out.gcolls[rec.rank]++;
            out.gbytes[rec.rank] += unsigned(rec.bytes);
        } else {
            out.rounds[rec.rank]++;
            out.framed[rec.rank] += unsigned(rec.bytes);
        }
    }
    return out;
}

// ---------------------------------------------------------------- cases
enum Fault {
    Clean, Order, Previous, Mode, Seed, StepId, Cancel, Late, AllEmpty, OneEmpty, StaleConfig,
    ConfigFlow, Silent, ExtraGroup, StepDiv, CommonSplit
};

struct Case {
    const char *name;
    unsigned n;
    std::array<int, 3> modes;
    unsigned k, cap, suffix;
    bool adaptive;
    Fault fault;
};

struct Outcome {
    unsigned viol = 0, hist_viol = 0;
    std::array<unsigned, 3> status{}, entered{};
    unsigned rounds = 0, framed = 0, gcolls = 0, gbytes = 0;
    bool fatal = false;
    std::vector<uint32_t> first_body;  // rank 0's first group body
    std::vector<uint32_t> second_body; // rank 2's first group body
};

static void apply_fault(std::array<std::unique_ptr<RankRun>, 3> &ranks, Fault fault, bool before_resolve) {
    auto &r2 = *ranks[2];
    if (before_resolve) {
        // Only the faults that must land between the two phases.
        if (fault == StepId) --r2.seqs[0].offer.step;
        if (fault == CommonSplit) {
            for (auto &r : ranks) --r->seqs[0].offer.step;
        }
        if (fault == Late) r2.e.fail_inside_group = true;
        return;
    }
    switch (fault) {
    case Clean: break;
    case Order: std::swap(r2.req[0], r2.req[1]); break;
    case Previous:
        r2.seqs[0].dfly_prev_valid = true;
        r2.seqs[0].dfly_prev_pos = r2.seqs[0].processed;
        break;
    case Mode: r2.seqs[0].sp.temperature = 0.75f; break;
    case Seed: r2.seqs[0].sp.seed ^= 0x100000000ULL; break;
    case StepId: break;
    case CommonSplit: break;
    case Cancel:
    case OneEmpty:
        for (auto &s : r2.seqs) s.finished = true;
        break;
    case AllEmpty:
        for (auto &r : ranks)
            for (auto &s : r->seqs) s.finished = true;
        break;
    case Late: r2.e.fail_inside_group = true; break;
    case StaleConfig: r2.e.dspine2_min_cum_prob = 0.25f; break;
    case ConfigFlow: r2.e.suffix_limit = 64; break;
    case Silent: break;
    case ExtraGroup: r2.activate_extra(); break;
    case StepDiv: break;
    }
}

static Outcome run_case(const Case &c, bool gated, std::array<uint64_t, 3> seeds = {0, 0, 0},
                         bool seed_final_only = false) {
    Model model;
    std::array<std::unique_ptr<RankRun>, 3> ranks;
    for (unsigned r = 0; r < 3; ++r)
        ranks[r] = std::make_unique<RankRun>(c.n, c.n + (c.fault == ExtraGroup ? 1u : 0u), c.modes[r],
                                             r, c.k, c.cap, c.suffix, c.adaptive, 0.30f, &model,
                                             seed_final_only ? 0 : seeds[r]);
    Hooks hk;
    hk.skip_rank2 = c.fault == Silent;
    if (c.fault == StepDiv) hk.step_offset = {0, 0, -1};
    Outcome out;
    const std::string_view history = "222231122321212";
    const bool debug = std::getenv("MB4_DEBUG") != nullptr;
    size_t step_no = 0;
    for (char ch : history) {
        auto p = run_phase(ranks, Propose, nullptr, Hooks{});
        out.hist_viol |= violations(p, gated);
        if (debug)
            for (const auto &rec : p.recs)
                std::fprintf(stderr, "  rec rank=%u type=%d kind=%u ord=%u status=%u w0=%08x w1=%08x w2=%u w6=%u bytes=%zu\n",
                             rec.rank, rec.type, rec.kind, rec.ordinal, rec.status, rec.words[0],
                             rec.words[1], rec.words[2], rec.words[6], rec.bytes);
        if (debug)
            std::fprintf(stderr, "step %zu propose status=%u/%u/%u viol=%u entries=%zu/%zu/%zu recs=%zu\n",
                         step_no, unsigned(p.status[0]), unsigned(p.status[1]), unsigned(p.status[2]),
                         violations(p, gated), p.entries[0].size(), p.entries[1].size(),
                         p.entries[2].size(), p.recs.size());
        StepPlan plan;
        ranks[0]->set();
        REQUIRE(make_plan(ranks[0]->e, ranks[0]->batch, plan) == HM_ENGINE_OK);
        auto q = run_phase(ranks, Resolve, &plan, Hooks{});
        out.hist_viol |= violations(q, gated);
        if (debug)
            for (const auto &rec : q.recs)
                std::fprintf(stderr, "  qrec rank=%u type=%d kind=%u ord=%u status=%u w6=%u w7=%u bytes=%zu\n",
                             rec.rank, rec.type, rec.kind, rec.ordinal, rec.status, rec.words[6],
                             rec.words[7], rec.bytes);
        if (debug)
            std::fprintf(stderr, "step %zu resolve status=%u/%u/%u viol=%u entries=%zu/%zu/%zu recs=%zu\n",
                         step_no, unsigned(q.status[0]), unsigned(q.status[1]), unsigned(q.status[2]),
                         violations(q, gated), q.entries[0].size(), q.entries[1].size(),
                         q.entries[2].size(), q.recs.size());
        const unsigned requested = c.n > 2 ? 0u : unsigned(ch - '0');
        for (auto &r : ranks) r->consume(r->resolved, requested);
        ++step_no;
    }
    if (seed_final_only)
        // Only the first sequence carries the crafted seed, so the descriptors
        // differ in exactly the two adjacent seed words of one slot.
        for (unsigned r = 0; r < 3; ++r) ranks[r]->seqs[0].sp.seed = seeds[r];
    apply_fault(ranks, c.fault, false);
    const auto p = run_phase(ranks, Propose, nullptr, hk);
    out.viol |= violations(p, gated);
    PhaseOut q;
    bool ran_resolve = false;
    const bool all_ok = p.status[0] == HM_ENGINE_OK && p.status[1] == HM_ENGINE_OK &&
                         p.status[2] == HM_ENGINE_OK;
    // A missing peer is injected in both phases, so both phases must run.
    if (all_ok || c.fault == Silent) {
        StepPlan plan;
        ranks[0]->set();
        REQUIRE(make_plan(ranks[0]->e, ranks[0]->batch, plan) == HM_ENGINE_OK);
        apply_fault(ranks, c.fault, true);
        q = run_phase(ranks, Resolve, &plan, hk);
        out.viol |= violations(q, gated);
        ran_resolve = true;
    }
    for (unsigned r = 0; r < 3; ++r) {
        out.status[r] = unsigned(p.status[r] != HM_ENGINE_OK ? p.status[r]
                                                             : (ran_resolve ? q.status[r] : p.status[r]));
        out.entered[r] = unsigned(p.entries[r].size() + (ran_resolve ? q.entries[r].size() : 0));
        out.rounds += p.rounds[r] + (ran_resolve ? q.rounds[r] : 0);
        out.framed += p.framed[r] + (ran_resolve ? q.framed[r] : 0);
        out.gcolls += p.gcolls[r] + (ran_resolve ? q.gcolls[r] : 0);
        out.gbytes += p.gbytes[r] + (ran_resolve ? q.gbytes[r] : 0);
    }
    const PhaseOut *phases[2] = {&p, &q};
    for (const PhaseOut *ph : phases) {
        if (!ran_resolve && ph == &q) break;
        const auto groups = group_records(ph->recs);
        if (!groups[0].empty() && groups[0][0].body) {
            const auto &b = groups[0][0].body->body;
            out.first_body.resize(b.size() / 4u);
            std::memcpy(out.first_body.data(), b.data(), b.size());
            if (!groups[2].empty() && groups[2][0].body) {
                const auto &c = groups[2][0].body->body;
                out.second_body.resize(c.size() / 4u);
                std::memcpy(out.second_body.data(), c.data(), c.size());
            }
            break;
        }
    }
    out.fatal = model.fatal;
    return out;
}

// A crafted pair of 64-bit seeds whose two adjacent descriptor words collide
// under the 64-bit FNV-1a word digest that dspine2_hybrid_suffix_extend already
// uses. Equality of that digest is not equality of the descriptor.
static Outcome run_seed_collision(const Case &c, bool gated) {
    const Outcome probe = run_case(c, gated);
    REQUIRE(probe.first_body.size() >= 13 * 4 / 4);
    const size_t words = probe.first_body.size();
    REQUIRE(words % 20 == 0);
    uint64_t s0 = 14695981039346656037ULL;
    for (size_t i = 0; i < 11; ++i) {
        s0 ^= uint64_t(probe.first_body[i]);
        s0 *= 1099511628211ULL;
    }
    // The two free seed words sit next to each other at body words 11 and 12.
    // With f(x) = (s0 ^ x) * P, two records collide when f(a1) ^ a2 == f(b1) ^ b2,
    // so it is enough that f(a1) and f(b1) agree in their upper 32 bits: a
    // birthday search over ~2^18 candidate seeds finds such a pair.
    const uint64_t P = 1099511628211ULL;
    std::vector<std::pair<uint32_t, uint32_t>> samples;
    samples.reserve(1u << 20);
    uint64_t sm = 0x243f6a8885a308d3ULL;
    for (uint32_t i = 0; i < (1u << 20); ++i) {
        sm += 0x9e3779b97f4a7c15ULL;
        uint64_t z = sm;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        const uint32_t x = uint32_t(z ^ (z >> 31));
        samples.push_back({uint32_t(((s0 ^ uint64_t(x)) * P) >> 32), x});
    }
    std::sort(samples.begin(), samples.end());
    uint32_t a1 = 0, b1 = 0;
    size_t collisions = 0;
    for (size_t i = 1; i < samples.size(); ++i)
        if (samples[i].first == samples[i - 1].first && samples[i].second != samples[i - 1].second) {
            if (!collisions) {
                a1 = samples[i - 1].second;
                b1 = samples[i].second;
            }
            ++collisions;
        }
    std::printf("  birthday search: samples=%zu collisions=%zu a1=%08x b1=%08x\n", samples.size(),
                collisions, a1, b1);
    REQUIRE(a1 != b1);
    const uint64_t d = ((s0 ^ a1) * P) ^ ((s0 ^ b1) * P);
    REQUIRE((d >> 32) == 0);
    const uint32_t a2 = 0x0badf00du, b2 = a2 ^ uint32_t(d);
    // Ranks 0 and 1 share one seed, so only rank 2's descriptor differs.
    const uint64_t wa = (uint64_t(a2) << 32) | a1, vb = (uint64_t(b2) << 32) | b1;
    const std::array<uint64_t, 3> seeds = {wa, wa, vb};
    Outcome out = run_case(c, gated, seeds, true);
    REQUIRE(out.first_body.size() == words);
    for (size_t i = 0; i < 11; ++i) REQUIRE(out.first_body[i] == probe.first_body[i]);
    auto digest = [](const std::vector<uint32_t> &w) {
        uint64_t h = 14695981039346656037ULL;
        for (uint32_t x : w) {
            h ^= uint64_t(x);
            h *= 1099511628211ULL;
        }
        return h;
    };
    if (out.first_body.size() != out.second_body.size()) {
        std::printf("    body sizes differ %zu vs %zu\n", out.first_body.size(), out.second_body.size());
    } else {
        for (size_t i = 0; i < out.first_body.size(); ++i)
            if (out.first_body[i] != out.second_body[i])
                std::printf("    body word %zu differs: %08x vs %08x\n", i, out.first_body[i],
                            out.second_body[i]);
    }
    std::printf("  collision seeds rank0=%016llx rank2=%016llx digest0=%016llx digest2=%016llx "
                "equal=%d\n",
                (unsigned long long)wa, (unsigned long long)vb,
                (unsigned long long)digest(out.first_body), (unsigned long long)digest(out.second_body),
                int(!out.first_body.empty() && !out.second_body.empty() &&
                    digest(out.first_body) == digest(out.second_body)));
    return out;
}

static void print_case(const std::string &arm, const Case &c, const Outcome &o) {
    std::printf("%-8s %-18s viol=%2u hist=%2u status=%u/%u/%u entered=%u/%u/%u fatal=%d "
                "gate_rounds=%u gate_bytes=%u group_colls=%u group_bytes=%u\n",
                arm.c_str(), c.name, o.viol, o.hist_viol, o.status[0], o.status[1], o.status[2], o.entered[0],
                o.entered[1], o.entered[2], int(o.fatal), o.rounds, o.framed, o.gcolls, o.gbytes);
}

} // namespace hmrt

int main(int argc, char **argv) {
    using namespace hmrt;
    const std::string arm = argc > 1 ? argv[1] : "cand";
    const bool gated = arm != "base";
    constexpr int N = FE_TONEAREST, U = FE_UPWARD;
    const std::array<int, 3> same{N, N, N}, wide{U, U, N}, narrow{N, U, U};
    struct Spec {
        const char *name;
        unsigned n;
        std::array<int, 3> modes;
        unsigned k, cap;
        bool adaptive;
        Fault fault;
    };
    const Spec specs[] = {
        {"control", 2, same, 2, 3, true, Clean},
        {"eightlane", 8, same, 2, 8, true, Clean},
        {"narrow", 2, narrow, 2, 3, true, Clean},
        {"wide", 2, wide, 2, 3, true, Clean},
        {"order", 2, same, 2, 3, true, Order},
        {"prev", 2, same, 2, 3, true, Previous},
        {"mode", 2, same, 2, 3, true, Mode},
        {"seed", 2, same, 2, 3, true, Seed},
        {"stepdiv", 2, same, 2, 3, true, StepDiv},
        {"staleconfig", 2, same, 2, 3, true, StaleConfig},
        {"configflow", 2, same, 2, 3, true, ConfigFlow},
        {"cancel", 2, same, 2, 3, true, Cancel},
        {"allempty", 2, same, 2, 3, true, AllEmpty},
        {"split", 2, same, 2, 3, true, CommonSplit},
        {"extragroup", 16, same, 2, 3, true, ExtraGroup},
        {"late", 2, same, 2, 3, true, Late},
        {"silent", 2, same, 2, 3, true, Silent},
        {"seedcollision", 2, same, 2, 3, true, Clean},
    };
    std::vector<std::string> names;
    names.reserve(64);
    std::vector<Case> cases;
    for (const auto &s : specs)
        for (unsigned suffix : {128u, 0u}) {
            names.push_back(std::string(s.name) + (suffix ? "-deferred" : "-eager"));
            cases.push_back({names.back().c_str(), s.n, s.modes, s.k, s.cap, suffix, s.adaptive,
                             s.fault});
        }
    const int saved = std::fegetround();
    unsigned failed = 0, ran = 0;
    const char *only_case = std::getenv("MB4_ONLY");
    for (const auto &c : cases) {
        const std::string full = c.name;
        const std::string base = full.substr(0, full.rfind('-'));
        if (only_case && base != only_case) continue;
        auto only = [&](const char *a, const char *b) {
            return arm == a && base != b && base != "control";
        };
        if (arm == "base" && base == "seedcollision") continue; // no gate records to collide
        if (only("digest", "seedcollision") || only("noterminal", "cancel") ||
            only("stale", "split") || only("noorder", "stepdiv") || only("ready", "seed"))
            continue;
        const Outcome o = base == "seedcollision" ? run_seed_collision(c, gated) : run_case(c, gated);
        print_case(arm, c, o);
        ++ran;
        bool expect_clean = true, report_only = false;
        unsigned expect_viol = 0, expect_any = 0, forbid = 0;
        if (arm == "base") {
            // The unpatched path has no gate. These cases must show an
            // asymmetric status, a lone group entry or a differing descriptor;
            // the rest either cannot diverge in this fixture or already fail
            // symmetrically, and are reported without an expectation.
            static const char *must_fail[] = {
                "wide-deferred", "wide-eager", "prev-deferred", "prev-eager", "mode-deferred",
                "mode-eager", "seed-deferred", "seed-eager", "stepdiv-deferred", "stepdiv-eager",
                "late-deferred", "late-eager", "silent-deferred", "silent-eager", "cancel-deferred",
                "cancel-eager", "configflow-eager", "order-eager", "narrow-eager"};
            static const char *must_clean[] = {
                "control-deferred", "control-eager", "eightlane-deferred", "eightlane-eager",
                "narrow-deferred", "order-deferred", "staleconfig-deferred", "staleconfig-eager",
                "configflow-deferred", "allempty-deferred", "allempty-eager", "split-deferred",
                "split-eager", "extragroup-deferred", "extragroup-eager"};
            bool mf = false, mc = false;
            for (const char *n : must_fail) mf = mf || full == n;
            for (const char *n : must_clean) mc = mc || full == n;
            if (mf) expect_clean = false, expect_any = ~0u;
            else if (!mc) report_only = true;
        } else if (arm == "cand") {
            if (base == "silent") expect_clean = false, expect_viol = V_STATUS | V_RECCOUNT;
        } else if (arm == "digest") {
            if (base == "seedcollision") expect_clean = false, expect_viol = V_DESC;
            forbid = V_LONE | V_STATUS;
        } else if (arm == "noterminal") {
            if (base == "cancel") expect_clean = false, expect_viol = V_STATUS;
        } else if (arm == "stale") {
            // Only the deferred path splits a scope into two groups.
            if (full == "split-deferred") expect_clean = false, expect_viol = V_STALE;
        } else if (arm == "noorder") {
            if (base == "stepdiv") expect_clean = false, expect_viol = V_DESC;
        } else if (arm == "ready") {
            if (base == "seed") expect_clean = false, expect_viol = V_DESC;
        }
        if (o.hist_viol != 0) {
            std::printf("  FAIL %s: history diverged (%u)\n", c.name, o.hist_viol);
            ++failed;
        }
        if (report_only) continue;
        if (expect_clean && o.viol != 0) {
            std::printf("  FAIL %s: unexpected violations %u\n", c.name, o.viol);
            ++failed;
        }
        if ((o.viol & expect_viol) != expect_viol) {
            std::printf("  FAIL %s: expected %u, got %u\n", c.name, expect_viol, o.viol);
            ++failed;
        }
        if (expect_any && (o.viol & expect_any) == 0) {
            std::printf("  FAIL %s: expected a violation, got none\n", c.name);
            ++failed;
        }
        if ((o.viol & forbid) != 0) {
            std::printf("  FAIL %s: forbidden violations %u\n", c.name, o.viol & forbid);
            ++failed;
        }
    }
    REQUIRE(!std::fesetround(saved));
    std::printf("arm=%s cases=%u checks_failed=%u\n", arm.c_str(), ran, failed);
    return failed ? 1 : 0;
}
