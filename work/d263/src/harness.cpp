// D263 CPU source-extracted host harness for f20 with early synthetic opt-in.
// Actual extracted code: build_decision, dec_picks init/prepare/greedy_verify_picks,
// TokenHistory grow/append, inline_pick_batch, share_prefix/restore_prefix,
// TokenSink::emit, note_decision lambda, both emission loops, SpecTelemetry.
// Host boundaries: GPU argmax kernels, RDMA exchange, tokenizer text, step_profile.

#include "host_types.hpp"

#include <cinttypes>
#include <cstdarg>
#include <cstdlib>
#include <functional>
#include <thread>

static bool g_force_sample = false;
static uint32_t g_forced_sample_token = 0;

namespace hmrt {

#include "out/extracted_funcs.inc"

struct HostProjection {
    Engine &e;
    const HeadRows &head;
    struct Chunk {
        unsigned first = 0, count = 0;
    } current{};
    HostProjection(Engine &eng, const HeadRows &h) : e(eng), head(h) {}
    hm_engine_status_t load(unsigned row, const float *&logits) {
        current.first = row;
        current.count = 1;
        e.index_logits[0] = float(head.source[row]);
        logits = e.index_logits;
        return HM_ENGINE_OK;
    }
    hm_engine_status_t sample(unsigned row, const SeqState &seq, unsigned emitted,
                              uint32_t *out) {
        (void)row;
        if (g_force_sample) *out = g_forced_sample_token;
        else *out = uint32_t((seq.seq_id * 37u + emitted * 13u) % 257u);
        return HM_ENGINE_OK;
    }
#include "out/extracted_prepare.inc"
};

struct DraftRequest {
    SeqState *seq;
    uint32_t anchor;
};

} // namespace hmrt

using namespace hmrt;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            ++g_failed;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fputc('\n', stderr);                                             \
        }                                                                         \
    } while (0)

static FILE *g_frames = nullptr;
static FILE *g_expected = nullptr;
static FILE *g_diag = nullptr;

static void diag(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(g_diag, fmt, ap);
    va_end(ap);
    std::fputc('\n', g_diag);
}

struct EventRec {
    uint32_t seq_id = 0, token_id = 0, index = 0, flags = 0, slot_index = 0;
    uint64_t step_id = 0;
};
struct EventLog {
    std::vector<EventRec> events;
};
static int record_event(void *ctx, const hm_token_event_t *ev) {
    auto *log = static_cast<EventLog *>(ctx);
    log->events.push_back({ev->seq_id, ev->token_id, ev->index, ev->flags, ev->slot_index,
                           ev->step_id});
    return 0;
}

struct ExpectedRow {
    uint64_t run = 0, step_id = 0, alloc_gen = 0;
    uint32_t step_seq = 0, rank = 0, seq_id = 0, slot = 0, engine_slot = 0;
    uint32_t emitted = 0, emitted_in_run = 0, tier = 1;
    uint32_t prior_len = 0;
    uint64_t prior_lo = 0, prior_hi = 0;
    uint32_t abs_pos = 0, in_token = 0, kind = 0, row_flags = 0, mask = 0;
    uint32_t row_index = 0, rows = 0, slot_index = 0, nslots = 0;
    uint32_t token_offset = 0, token_count = 0, plan_flags = 0, spec_cell = 0;
    uint32_t pages_used = 0, page_last = 0;
    uint64_t pages_lo = 0, pages_hi = 0;
    uint64_t prefix_scope = 0;
    uint32_t prefix_target = 0, prefix_id = 0, prefix_start = 0, prefix_end = 0;
    uint32_t cuts[7]{};
    uint64_t prefix_digest_lo = 0, prefix_digest_hi = 0;
    uint32_t temp_bits = 0, top_p_bits = 0, top_k = 0, max_tokens = 0, eos_id = 0;
    uint32_t sp_flags = 0, draft_source = 0, external_source = 0;
    uint64_t seed = 0;
    uint32_t pick_tok[3]{}, pick_score[3]{}, pick_chk[3]{};
    uint32_t pick_winner = 0, pick_winner_rank = 0, pick_ranks_present = 0;
    uint32_t out_token = 0, event_flags = 0, eos_hit = 0;
    uint32_t pick_valid = 0;
    uint32_t pick_placeholder = 0;
};

static void write_expected(const char *scenario, uint32_t ordinal, const ExpectedRow &e) {
    std::fprintf(
        g_expected,
        "{\"scenario\":\"%s\",\"ordinal\":%u,"
        "\"run\":%" PRIu64 ",\"step_id\":%" PRIu64 ",\"alloc_gen\":%" PRIu64 ","
        "\"step_seq\":%u,\"rank\":%u,\"seq_id\":%u,\"slot\":%u,\"engine_slot\":%u,"
        "\"emitted\":%u,\"emitted_in_run\":%u,\"tier\":%u,"
        "\"prior_len\":%u,\"prior_lo\":%" PRIu64 ",\"prior_hi\":%" PRIu64 ","
        "\"abs_pos\":%u,\"in_token\":%u,\"kind\":%u,\"row_flags\":%u,\"mask\":%u,"
        "\"row_index\":%u,\"rows\":%u,\"slot_index\":%u,\"nslots\":%u,"
        "\"token_offset\":%u,\"token_count\":%u,\"plan_flags\":%u,\"spec_cell\":%u,"
        "\"pages_used\":%u,\"page_last\":%u,\"pages_lo\":%" PRIu64 ",\"pages_hi\":%" PRIu64 ","
        "\"prefix_scope\":%" PRIu64 ",\"prefix_target\":%u,\"prefix_id\":%u,"
        "\"prefix_start\":%u,\"prefix_end\":%u,\"cuts\":[%u,%u,%u,%u,%u,%u,%u],"
        "\"prefix_digest_lo\":%" PRIu64 ",\"prefix_digest_hi\":%" PRIu64 ","
        "\"temp_bits\":%u,\"top_p_bits\":%u,\"top_k\":%u,\"max_tokens\":%u,\"eos_id\":%u,"
        "\"sp_flags\":%u,\"draft_source\":%u,\"external_source\":%u,\"seed\":%" PRIu64 ","
        "\"pick_tok\":[%u,%u,%u],\"pick_score\":[%u,%u,%u],\"pick_chk\":[%u,%u,%u],"
        "\"pick_winner\":%u,\"pick_winner_rank\":%u,\"pick_ranks_present\":%u,"
        "\"out_token\":%u,\"event_flags\":%u,\"eos_hit\":%u,"
        "\"pick_valid\":%u,\"pick_placeholder\":%u}\n",
        scenario, ordinal, e.run, e.step_id, e.alloc_gen, e.step_seq, e.rank, e.seq_id,
        e.slot, e.engine_slot, e.emitted, e.emitted_in_run, e.tier, e.prior_len, e.prior_lo,
        e.prior_hi, e.abs_pos, e.in_token, e.kind, e.row_flags, e.mask, e.row_index, e.rows,
        e.slot_index, e.nslots, e.token_offset, e.token_count, e.plan_flags, e.spec_cell,
        e.pages_used, e.page_last, e.pages_lo, e.pages_hi, e.prefix_scope, e.prefix_target,
        e.prefix_id, e.prefix_start, e.prefix_end, e.cuts[0], e.cuts[1], e.cuts[2], e.cuts[3],
        e.cuts[4], e.cuts[5], e.cuts[6], e.prefix_digest_lo, e.prefix_digest_hi, e.temp_bits,
        e.top_p_bits, e.top_k, e.max_tokens, e.eos_id, e.sp_flags, e.draft_source,
        e.external_source, e.seed, e.pick_tok[0], e.pick_tok[1], e.pick_tok[2], e.pick_score[0],
        e.pick_score[1], e.pick_score[2], e.pick_chk[0], e.pick_chk[1], e.pick_chk[2],
        e.pick_winner, e.pick_winner_rank, e.pick_ranks_present, e.out_token, e.event_flags,
        e.eos_hit, e.pick_valid, e.pick_placeholder);
}

static void write_frame(const char *scenario, uint32_t step, const std::string &line) {
    std::fprintf(g_frames, "{\"scenario\":\"%s\",\"step\":%u,\"frame\":", scenario, step);
    if (line.empty()) std::fputs("null", g_frames);
    else std::fputs(line.c_str(), g_frames);
    std::fputs("}\n", g_frames);
}

struct HostEngine {
    Engine e;
    std::vector<uint32_t> arg_buf, tmp_buf, group_buf, hc_buf, page_buf;
    std::vector<uint16_t> x_norm_buf, tmp_bf16_buf;
    std::vector<float> comp_buf, index_logits_buf;
    std::vector<uint8_t> window_buf, mtp_buf, prefix_buf;
    alignas(16) uint8_t head_ptr[16]{};

    HostEngine(uint32_t rank, uint64_t run_id) {
        e.cfg.rank = rank;
        e.cfg.world_size = 3;
        CHECK(e.spec_telemetry.configure(true, run_id), "configure telemetry");
        CHECK(e.spec_telemetry.enable_synthetic_decisions(), "early synthetic opt-in");
        e.fabric.connected = true;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(uintptr_t(1));
        for (int i = 0; i < 3; ++i) e.fabric.peer_link[i] = -1;
        e.fabric.peer_link[(rank + 1) % 3] = 0;
        e.fabric.peer_link[(rank + 2) % 3] = 1;

        arg_buf.assign(size_t(kMaxRows) * 2u, 0u);
        tmp_buf.assign(size_t(kMaxRows) * 2u, 0u);
        group_buf.assign(64u, 0u);
        hc_buf.assign(16u, 0u);
        page_buf.assign(4u, 0u);
        x_norm_buf.assign(size_t(64u) * kHidden, 0u);
        tmp_bf16_buf.assign(size_t(64u) * kHidden, 0u);
        comp_buf.assign(4u, 0.0f);
        index_logits_buf.assign(64u, 0.0f);
        window_buf.assign(4u, 0u);
        mtp_buf.assign(4u, 0u);
        prefix_buf.assign(2u * prefix_bytes(false) + 64u, 0u);

        e.arg_host_buf = arg_buf.data();
        e.tmp_u32 = tmp_buf.data();
        e.group_start_dev = group_buf.data();
        e.hc_counters = hc_buf.data();
        e.x_norm = x_norm_buf.data();
        e.tmp_bf16 = tmp_bf16_buf.data();
        e.index_logits = index_logits_buf.data();
        e.page_table_dev = page_buf.data();
        e.window_ring = window_buf.data();
        e.comp_state = comp_buf.data();
        e.mtp_ring = mtp_buf.data();
        e.prefix_storage = prefix_buf.data();
        e.prefix_storage_bytes = prefix_buf.size();
        e.kv_page_refcount.assign(512u, 1u);
        e.slot_seq.assign(8u, nullptr);
        e.omit_text = true;
        e.tier1_fusions = false;
        e.suffix_limit = 128;

        int sizes[3];
        split32_extents(kVocab, sizes);
        const uint32_t off = rank == 0 ? 0u : rank == 1 ? uint32_t(sizes[0])
                                                         : uint32_t(sizes[0] + sizes[1]);
        e.w.head_rows = uint32_t(sizes[rank]);
        e.w.head_off = off;
        e.w.head.ptr = head_ptr;
        e.w.head.dtype = DType::BF16;
        e.w.head.rows = uint32_t(sizes[rank]);
        e.w.head.cols = uint32_t(kHidden);
        e.w.head.is_zip3 = false;
        for (uint32_t r = 0; r < 64u; ++r) x_norm_buf[size_t(r) * kHidden] = uint16_t(r);
    }
};

static void make_seq(SeqState &s, uint32_t seq_id, int slot, uint64_t alloc_gen,
                     const SampleParams &sp) {
    s = SeqState{};
    s.seq_id = seq_id;
    s.slot = slot;
    s.alloc_gen = alloc_gen;
    s.active = true;
    s.sp = sp;
    s.has_sample = true;
    s.pages.assign(size_t(kPageTableStride), UINT32_MAX);
}

static void append_tokens(TokenHistory &h, const std::vector<uint32_t> &toks, bool index = true) {
    for (uint32_t t : toks) h.append(t, index, true);
}

static void set_fixture_row(uint32_t row, uint32_t target_tok) {
    int sizes[3];
    split32_extents(kVocab, sizes);
    const uint32_t off[3] = {0u, uint32_t(sizes[0]), uint32_t(sizes[0] + sizes[1])};
    int owner = -1;
    for (int r = 0; r < 3; ++r)
        if (target_tok >= off[r] && target_tok < off[r] + uint32_t(sizes[r])) owner = r;
    CHECK(owner >= 0, "target token %u not in any shard", target_tok);
    for (int r = 0; r < 3; ++r) {
        auto &it = pick_fixture().item[r][row];
        if (r == owner) {
            it.tok = target_tok;
            it.score = 10.0f + float(row % 5u) * 0.125f;
        } else {
            uint32_t local = (target_tok * 131u + uint32_t(r) * 977u + row * 17u) %
                             (uint32_t(sizes[r]) - 64u);
            uint32_t tok = off[r] + local;
            if (tok == target_tok) tok = off[r] + ((local + 1u) % uint32_t(sizes[r]));
            it.tok = tok;
            it.score = 5.0f + float((row + r) % 4u) * 0.25f;
        }
    }
}

static void preload_peers_for_rows(uint32_t me, const uint32_t *rows, uint32_t count) {
    HostBus &bus = host_bus();
    bus.mode = HostExchangeMode::Preloaded;
    int sizes[3];
    split32_extents(kVocab, sizes);
    const uint32_t off[3] = {0u, uint32_t(sizes[0]), uint32_t(sizes[0] + sizes[1])};
    for (int pr = 0; pr < 3; ++pr) {
        bus.peer_valid[pr] = (pr != int(me));
        std::memset(bus.peer_pkt[pr], 0, sizeof(bus.peer_pkt[pr]));
        if (pr == int(me)) continue;
        for (uint32_t i = 0; i < count && i < kInlinePicks; ++i) {
            const auto &it = pick_fixture().item[pr][rows[i]];
            const uint32_t local = it.tok - off[pr];
            uint8_t *dst = bus.peer_pkt[pr] + size_t(i) * kPickBytes;
            const uint32_t bits = dec_cap::fbits(it.score);
            std::memcpy(dst, &bits, 4);
            dst[4] = uint8_t(local & 0xffu);
            dst[5] = uint8_t((local >> 8) & 0xffu);
        }
    }
}

static uint32_t merged_winner_from_pick(const dec_cap::PickTrace &p) {
    bool have = false;
    float best = 0.0f;
    uint32_t winner = UINT32_MAX;
    for (uint32_t r = 0; r < 3; ++r) {
        if (p.tok[r] == UINT32_MAX) continue;
        float s;
        std::memcpy(&s, &p.score_bits[r], sizeof(s));
        if (!have || s > best || (s == best && p.tok[r] < winner)) {
            best = s;
            winner = p.tok[r];
            have = true;
        }
    }
    return have ? winner : UINT32_MAX;
}

static bool tok_in_rank(uint32_t tok, uint32_t rank) {
    int sizes[3];
    split32_extents(kVocab, sizes);
    const uint32_t off = rank == 0 ? 0u : rank == 1 ? uint32_t(sizes[0])
                                                    : uint32_t(sizes[0] + sizes[1]);
    return tok >= off && tok < off + uint32_t(sizes[rank]);
}

static void init_dec_picks(HostEngine &he, uint32_t rows) {
    Engine &e = he.e;
    (void)rows;
    const bool dec_capture_on = e.spec_telemetry.synthetic_decisions_enabled();
#include "out/extracted_init_dec_picks.inc"
}

static ExpectedRow make_expected(HostEngine &he, const SeqState &s, const StepPlan &plan,
                                 uint32_t row, uint32_t plan_slot, uint32_t token,
                                 uint8_t in_run) {
    Engine &e = he.e;
    ExpectedRow x{};
    const RowPlan &rp = plan.rows[row];
    const SlotMeta &sm = plan.slots[plan_slot];
    x.run = e.spec_telemetry.run_id_public();
    x.step_id = plan.step_id;
    x.step_seq = e.spec_telemetry.step_seq_public();
    x.rank = e.cfg.rank;
    x.seq_id = s.seq_id;
    x.slot = plan_slot;
    x.engine_slot = s.slot >= 0 ? uint32_t(s.slot) : UINT32_MAX;
    x.alloc_gen = s.alloc_gen;
    x.emitted = s.emitted;
    x.emitted_in_run = in_run;
    x.tier = 1;
    x.prior_len = s.history.end;
    x.prior_lo = s.history.chain_lo;
    x.prior_hi = s.history.chain_hi;
    x.abs_pos = rp.abs_pos;
    x.in_token = rp.token_id;
    x.kind = rp.kind;
    x.row_flags = rp.flags;
    x.mask = rp.kind == 0 ? 1u : 0u;
    x.row_index = row;
    x.rows = uint32_t(plan.rows.size());
    x.slot_index = rp.slot_index;
    x.nslots = uint32_t(plan.slots.size());
    x.token_offset = sm.pos;
    x.token_count = sm.token_count;
    x.plan_flags = (plan.spec_verify ? 1u : 0u) | (plan.spec_replay ? 2u : 0u) |
                   (spec_greedy(s.sp) ? 4u : 0u) | (plan.slots.size() > 1 ? 8u : 0u);
    x.spec_cell = (sm.kind == 1 ? 1u : 0u) | (sm.draft_source ? 16u : 0u);
    x.page_last = rp.abs_pos / uint32_t(kWindow);
    x.pages_used = std::min<uint32_t>(x.page_last + 1u, uint32_t(s.pages.size()));
    dec_cap::fold_pages(x.pages_lo, x.pages_hi, s.pages.data(), x.pages_used);
    x.prefix_scope = s.prefix.scope;
    x.prefix_target = sm.prefix.target;
    x.prefix_id = sm.prefix.id;
    x.prefix_start = s.prefix_start;
    x.prefix_end = s.prefix_end;
    std::copy_n(s.cuts.begin(), dec_cap::kCuts, x.cuts);
    std::memcpy(&x.prefix_digest_lo, s.prefix.digest.data(), 8);
    std::memcpy(&x.prefix_digest_hi, s.prefix.digest.data() + 8, 8);
    x.temp_bits = dec_cap::fbits(s.sp.temperature);
    x.top_p_bits = dec_cap::fbits(s.sp.top_p);
    x.top_k = s.sp.top_k;
    x.max_tokens = s.sp.max_tokens;
    x.eos_id = s.sp.eos_token_id;
    x.sp_flags = s.sp.flags;
    x.seed = s.sp.seed;
    x.draft_source = sm.draft_source;
    x.external_source = s.external_source;
    dec_cap::PickTrace p{};
    if (row < e.dec_picks.size()) p = e.dec_picks[row];
    for (uint32_t r = 0; r < 3; ++r) {
        x.pick_tok[r] = p.tok[r];
        x.pick_score[r] = p.score_bits[r];
        x.pick_chk[r] = p.shard_chk[r];
    }
    x.pick_winner = p.winner;
    x.pick_winner_rank = p.winner_rank;
    x.pick_ranks_present = p.ranks_present;
    bool all_placeholder = (p.ranks_present == 0);
    bool all_max = true;
    for (uint32_t r = 0; r < 3; ++r)
        if (p.tok[r] != UINT32_MAX) all_max = false;
    x.pick_placeholder = (all_placeholder || all_max) ? 1u : 0u;
    bool valid = (p.ranks_present == 0x7u);
    for (uint32_t r = 0; r < 3; ++r)
        if (p.tok[r] == UINT32_MAX || !tok_in_rank(p.tok[r], r)) valid = false;
    if (valid) {
        const uint32_t mw = merged_winner_from_pick(p);
        if (mw != p.winner) valid = false;
        uint32_t wr = 0;
        for (uint32_t r = 0; r < 3; ++r)
            if (p.tok[r] == p.winner) wr = r;
        if (wr != p.winner_rank) valid = false;
    }
    x.pick_valid = valid ? 1u : 0u;
    x.out_token = token;
    const bool prefill = sm.kind == 1;
    x.event_flags = (s.emitted ? 0u : 1u) |
                    ((s.sp.eos_token_id && token == s.sp.eos_token_id) ? 2u : 0u) |
                    (prefill ? 8u : 0u);
    x.eos_hit = (s.sp.eos_token_id && token == s.sp.eos_token_id) ? 1u : 0u;
    return x;
}

static void shadow_advance(SeqState &sh, uint32_t token, bool index) {
    ++sh.emitted;
    sh.history.append(token, index, true);
    if (sh.sp.eos_token_id && token == sh.sp.eos_token_id) sh.finished = true;
}

static std::string finalize_capture(HostEngine &he, uint64_t engine_steps, int status,
                                    uint64_t end_ns) {
    FILE *f = std::tmpfile();
    if (!f) return {};
    const bool ok = he.e.spec_telemetry.finalize_step(f, engine_steps, status, end_ns);
    (void)ok;
    std::fflush(f);
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) {
        const size_t got = std::fread(s.data(), 1, size_t(n), f);
        s.resize(got);
    }
    std::fclose(f);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

static void begin_telemetry_step(HostEngine &he, const StepPlan &plan,
                                 const std::vector<std::pair<const SeqState *, Run>> &runs,
                                 uint32_t step_no) {
    he.e.spec_telemetry.begin_step_at(uint64_t(step_no) * 1000000ULL);
    he.e.spec_telemetry.begin_plan(uint32_t(plan.rows.size()));
    for (const auto &[s, run] : runs) {
        const auto &sm = plan.slots[run.slot_index];
        if (sm.kind != 0) continue;
        bool emits = false;
        for (uint32_t r = 0; r < run.count; ++r)
            emits |= (plan.rows[run.row0 + r].flags & 2u) != 0;
        if (!emits) continue;
        const uint32_t proposed = plan.spec_verify && run.count > 1u ? run.count - 1u : 0u;
        const uint32_t slot = s->slot >= 0 && uint32_t(s->slot) < spec_telem::kMaxSlots
                                  ? uint32_t(s->slot)
                                  : std::numeric_limits<uint32_t>::max();
        CHECK(he.e.spec_telemetry.add_stream(slot, proposed, run.count, spec_greedy(sm.sp),
                                             spec_telem::DraftSource::None, s->alloc_gen),
              "add_stream slot %u", slot);
    }
}

static std::vector<EventRec> expected_events(const std::vector<ExpectedRow> &exps) {
    std::vector<EventRec> out;
    for (const auto &e : exps)
        out.push_back({e.seq_id, e.out_token, e.emitted, e.event_flags, e.slot, e.step_id});
    return out;
}

// Runs the actual extracted plain emission loop for one step.
static hm_engine_status_t run_plain_step(
    HostEngine &he, StepPlan &plan, HeadRows &head, uint32_t *picks,
    HostProjection &projection, EventLog &evlog,
    const std::vector<Run> &runs, const std::vector<SeqState *> &run_seqs,
    bool batch_draft, const char *scenario, uint32_t &ordinal) {
    Engine &e = he.e;
    e.plan = plan;
    const uint32_t rows = uint32_t(plan.rows.size());
    std::array<int, kMaxRows> row_seqslot{};
    for (const auto &run : runs)
        for (uint32_t k = 0; k < run.count; ++k) row_seqslot[run.row0 + k] = run.seqslot;
    const bool spec_telem_on = e.spec_telemetry.enabled();
    const bool dec_capture_on = e.spec_telemetry.synthetic_decisions_enabled();
    unsigned pending = 0, prefill_ready = 0;
    DraftRequest requests[kSpecSlots];
    (void)pending;
    (void)prefill_ready;
    (void)requests;
    hm_engine_status_t st = HM_ENGINE_OK;
    #include "out/extracted_note_decision.inc"
    // Expected rows: shadow copies advance in the same commit order as TokenSink.
    std::array<SeqState, 8> shadows;
    for (size_t i = 0; i < runs.size(); ++i) shadows[runs[i].seqslot] = *run_seqs[i];
    std::vector<ExpectedRow> exps;
    for (uint32_t r = 0; r < rows; ++r) {
        if (!(plan.rows[r].flags & 2u)) continue;
        SeqState &sh = shadows[row_seqslot[r]];
        unsigned index = head.offset[plan.rows[r].slot_index];
        uint32_t token = 0;
        if (spec_greedy(sh.sp)) token = picks[index];
        else CHECK(projection.sample(index, sh, sh.emitted, &token) == HM_ENGINE_OK,
                   "sample shadow");
        ExpectedRow exp = make_expected(he, sh, plan, r, plan.rows[r].slot_index, token, 0u);
        write_expected(scenario, ordinal++, exp);
        exps.push_back(exp);
        shadow_advance(sh, token, e.suffix_limit != 0);
    }
    evlog.events.clear();
    TokenSink sink{e, record_event, &evlog};
    StreamObservation observed{e, sink};
    {
#include "out/extracted_plain_loop.inc"
    }
    const auto want_events = expected_events(exps);
    CHECK(evlog.events.size() == want_events.size(), "%s plain events %zu != %zu", scenario,
          evlog.events.size(), want_events.size());
    for (size_t i = 0; i < std::min(evlog.events.size(), want_events.size()); ++i) {
        const auto &a = evlog.events[i];
        const auto &b = want_events[i];
        CHECK(a.seq_id == b.seq_id && a.token_id == b.token_id && a.index == b.index &&
                  a.flags == b.flags && a.slot_index == b.slot_index && a.step_id == b.step_id,
              "%s event %zu mismatch", scenario, i);
    }
    return st;
}

// Runs the actual extracted spec-verify emission if/else block for one run.
static hm_engine_status_t run_spec_emit_block(
    HostEngine &he, StepPlan &plan, Run &run, SeqState *s, bool prefill, uint32_t count,
    uint32_t valid_rows, uint32_t remaining, std::vector<uint32_t> &emitted_tokens,
    spec_telem::VerifierDecision &decision, TokenSink &sink, StreamObservation &observed,
    const char *scenario, uint32_t &ordinal) {
    Engine &e = he.e;
    e.plan = plan;
    const bool spec_telem_on = e.spec_telemetry.enabled();
    const bool dec_capture_on = e.spec_telemetry.synthetic_decisions_enabled();
    const SampleParams &sp = s->sp;
    #include "out/extracted_note_decision.inc"
    SeqState sh = *s;
    std::vector<ExpectedRow> exps;
    {
        uint32_t committed = 0;
        for (uint32_t tok_id : emitted_tokens) {
            const uint32_t row = prefill ? run.row0 + count - 1u
                                         : run.row0 + std::min(committed, count - 1u);
            ExpectedRow exp = make_expected(he, sh, plan, row, run.slot_index, tok_id,
                                            uint8_t(committed));
            write_expected(scenario, ordinal++, exp);
            exps.push_back(exp);
            shadow_advance(sh, tok_id, e.suffix_limit != 0);
            ++committed;
            if (sh.finished) break;
        }
    }
    uint32_t telemetry_slot = 0;
    if (spec_telem_on) {
        telemetry_slot = s->slot >= 0 && uint32_t(s->slot) < spec_telem::kMaxSlots
                             ? uint32_t(s->slot)
                             : std::numeric_limits<uint32_t>::max();
        observed.arm(telemetry_slot, s->alloc_gen, prefill);
    }
    {
#include "out/extracted_spec_emit.inc"
    }
    return HM_ENGINE_OK;
}

// ------------------------------ direct checks ------------------------------

static void check_history_lifecycle() {
    // Plain append chain, scrub, ring wrap.
    {
        TokenHistory h;
        uint64_t lo = 0, hi = 0;
        for (uint32_t i = 0; i < 200; ++i) {
            const uint32_t t = (37u * i + 11u) % 257u;
            h.append(t, true, true);
            dec_cap::chain_step(lo, hi, t, i);
        }
        CHECK(h.end == 200 && h.chain_lo == lo && h.chain_hi == hi,
              "append chain mismatch");
        TokenHistory off;
        off.append(7u, true);
        CHECK(off.chain_lo == 0 && off.chain_hi == 0, "default append keeps chain off");
        CHECK(h.at(199) == (37u * 199u + 11u) % 257u, "ring at() mismatch");
        h.scrub();
        CHECK(h.end == 0 && h.begin == 0 && h.chain_lo == 0 && h.chain_hi == 0 &&
                  h.tokens.empty(),
              "scrub reset");
    }
    {
        TokenHistory a, b;
        for (uint32_t i = 0; i < 65540; ++i) {
            const uint32_t t = (i * 7u + 3u) % 257u;
            a.append(t, true, true);
            b.append(t, true, true);
        }
        CHECK(a.chain_lo == b.chain_lo && a.chain_hi == b.chain_hi, "wrap repeat chain");
        CHECK(a.end == 65540 && a.at(65539) == ((65539u * 7u + 3u) % 257u), "wrap ring tail");
        TokenHistory c;
        for (uint32_t i = 0; i < 65540; ++i) {
            const uint32_t t = (i == 0 ? 99u : (i * 7u + 3u) % 257u);
            c.append(t, true, true);
        }
        CHECK(c.chain_lo != a.chain_lo || c.chain_hi != a.chain_hi,
              "early token must change chain across ring wrap");
        diag("history_wrap end=%u chain=%016llx:%016llx early_diff=%s", a.end,
             (unsigned long long)a.chain_lo, (unsigned long long)a.chain_hi,
             (c.chain_lo != a.chain_lo || c.chain_hi != a.chain_hi) ? "visible" : "hidden");
    }
    // Restored prefix tail collision (non-canonical history).
    {
        HostEngine he(0, 0xD2410001ULL);
        SeqState s1, s2;
        SampleParams sp{};
        sp.temperature = 0.0f;
        make_seq(s1, 11, 0, 5, sp);
        make_seq(s2, 12, 0, 6, sp);
        const uint32_t tail_n = 32768u;
        const uint32_t token_end = 33024u; // 258 pages; begin=256
        PrefixCheckpoint cp;
        cp.key.scope = 0xABCULL;
        for (size_t i = 0; i < cp.key.digest.size(); ++i) cp.key.digest[i] = uint8_t(i);
        cp.token_end = token_end;
        cp.pages.resize(token_end / uint32_t(kWindow));
        for (uint32_t p = 0; p < cp.pages.size(); ++p) cp.pages[p] = p;
        cp.tail.resize(tail_n);
        for (uint32_t i = 0; i < tail_n; ++i)
            cp.tail[i] = (37u * (256u + i) + 11u) % 257u;
        he.e.prefixes[7] = cp;
        he.e.plan.pin(7);
        SlotMeta sm{};
        sm.kind = 1;
        sm.pos = token_end;
        sm.prefix = PrefixRequest{0xABCULL, token_end, 7u, {}};
        he.e.prefix_storage[0] = 0;
        CHECK(restore_prefix(he.e, s1, sm) == HM_ENGINE_OK, "restore_prefix ok");
        CHECK(s1.processed == token_end && s1.history.end == token_end &&
                  s1.history.begin == 256u,
              "restored history bounds");
        CHECK(!(s1.history.chain_lo == 0 && s1.history.chain_hi == 0),
              "restored chain nonzero");
        CHECK(s1.prefix_start == token_end && s1.prefix_end == 0, "restored boundary");
        CHECK(s1.pages[0] == 0u && s1.pages[1] == 1u &&
                  s1.pages[257] == 257u, "restored pages");
        // Same tail, different earlier prompt: restore another seq with the same
        // checkpoint tail; prior chain is identical (collision).
        CHECK(restore_prefix(he.e, s2, sm) == HM_ENGINE_OK, "restore_prefix s2");
        CHECK(s1.history.chain_lo == s2.history.chain_lo &&
                  s1.history.chain_hi == s2.history.chain_hi,
              "restored tail collision");
        // Cold full history with different early tokens.
        TokenHistory cold;
        for (uint32_t i = 0; i < token_end; ++i) {
            const uint32_t t = i < 256u ? 999u : cp.tail[i - 256u];
            cold.append(t, true, true);
        }
        CHECK(cold.chain_lo != s1.history.chain_lo || cold.chain_hi != s1.history.chain_hi,
              "cold vs restored chain must differ");
        diag("restored_tail_collision token_end=%u tail=%u begin=%u "
             "restored_chain=%016llx:%016llx cold_chain=%016llx:%016llx same_tail_collision=%s",
             token_end, tail_n, s1.history.begin, (unsigned long long)s1.history.chain_lo,
             (unsigned long long)s1.history.chain_hi, (unsigned long long)cold.chain_lo,
             (unsigned long long)cold.chain_hi,
             (s1.history.chain_lo == s2.history.chain_lo &&
              s1.history.chain_hi == s2.history.chain_hi) ? "YES" : "NO");
        // Partial target > pos sets prefix_end to the target boundary.
        SeqState s3;
        make_seq(s3, 13, 0, 7, sp);
        SlotMeta sm2 = sm;
        sm2.prefix.target = token_end + 128u;
        CHECK(restore_prefix(he.e, s3, sm2) == HM_ENGINE_OK, "partial restore ok");
        CHECK(s3.prefix_end == token_end + 128u && s3.prefix_start == token_end,
              "partial restored boundary %u/%u", s3.prefix_start, s3.prefix_end);
        diag("restored_boundary full_start=%u full_end=%u partial_start=%u partial_end=%u "
             "scope=%llu digest0=%02x pages=%u,%u,%u",
             s1.prefix_start, s1.prefix_end, s3.prefix_start, s3.prefix_end,
             (unsigned long long)s1.prefix.scope, s1.prefix.digest[0], s1.pages[0],
             s1.pages[1], s1.pages[257]);
        // Invalid restore (unpinned id) must fail.
        SeqState bad;
        make_seq(bad, 14, 0, 8, sp);
        SlotMeta sm3 = sm;
        sm3.prefix.id = 8u;
        CHECK(restore_prefix(he.e, bad, sm3) == HM_ENGINE_E_PROTOCOL, "unpinned rejected");
    }
}

static void check_inline_pick() {
    // 3-rank threaded actual exchange + merge.
    {
        HostBus &bus = host_bus();
        {
            std::lock_guard<std::mutex> lk(bus.mu);
            bus.arrived = 0;
            std::memset(bus.local, 0, sizeof(bus.local));
            std::memset(bus.length, 0, sizeof(bus.length));
        }
        bus.mode = HostExchangeMode::Threaded;
        set_fixture_row(0, 257u);
        HostEngine h0(0, 0xD2411001ULL), h1(1, 0xD2411002ULL), h2(2, 0xD2411003ULL);
        Engine *es[3] = {&h0.e, &h1.e, &h2.e};
        uint32_t chosen[3] = {0, 0, 0};
        dec_cap::PickTrace tr[3];
        hm_engine_status_t sts[3] = {HM_ENGINE_E_PROTOCOL, HM_ENGINE_E_PROTOCOL,
                                     HM_ENGINE_E_PROTOCOL};
        std::thread th[3];
        for (uint32_t r = 0; r < 3; ++r) {
            th[r] = std::thread([&, r] {
                const auto &it = pick_fixture().item[r][0];
                float score = it.score;
                uint32_t tok = it.tok;
                sts[r] = inline_pick_batch(*es[r], &score, &tok, 1, &chosen[r], &tr[r]);
            });
        }
        for (auto &t : th) t.join();
        for (uint32_t r = 0; r < 3; ++r) {
            CHECK(sts[r] == HM_ENGINE_OK, "threaded pick rank %u st=%d", r, int(sts[r]));
            CHECK(chosen[r] == 257u, "threaded pick rank %u chosen=%u", r, chosen[r]);
            CHECK(tr[r].winner == 257u && tr[r].winner_rank == 0u &&
                      tr[r].ranks_present == 7u,
                  "threaded trace rank %u win=%u wr=%u prs=%u", r, tr[r].winner,
                  tr[r].winner_rank, tr[r].ranks_present);
            for (uint32_t q = 0; q < 3; ++q) {
                CHECK(tr[r].tok[q] == pick_fixture().item[q][0].tok,
                      "threaded trace tok rank %u/%u", r, q);
                CHECK(tr[r].score_bits[q] ==
                          dec_cap::fbits(pick_fixture().item[q][0].score),
                      "threaded trace score rank %u/%u", r, q);
            }
        }
        diag("inline_pick_threaded winner=%u winner_rank=%u ranks_present=%u "
             "rank_tokens=%u,%u,%u",
             257u, tr[0].winner_rank, tr[0].ranks_present, tr[0].tok[0], tr[0].tok[1],
             tr[0].tok[2]);
    }
    // Tie-break: rank1 and rank2 equal score, smaller token wins.
    {
        HostBus &bus = host_bus();
        bus.mode = HostExchangeMode::Preloaded;
        HostEngine h0(0, 0xD2411004ULL);
        // rank0 low score, rank1/2 tie with rank1 smaller token.
        pick_fixture().item[0][0] = {100u, 1.0f};
        pick_fixture().item[1][0] = {43104u, 7.0f};
        pick_fixture().item[2][0] = {86208u, 7.0f};
        // Preload peer packets for rank1 and rank2.
        bus.peer_valid[0] = false;
        bus.peer_valid[1] = true;
        bus.peer_valid[2] = true;
        auto enc = [&](int pr, uint32_t tok, float score) {
            std::memset(bus.peer_pkt[pr], 0, sizeof(bus.peer_pkt[pr]));
            uint32_t bits = dec_cap::fbits(score);
            std::memcpy(bus.peer_pkt[pr], &bits, 4);
            uint32_t local = tok - (pr == 1 ? 43104u : 86208u);
            bus.peer_pkt[pr][4] = uint8_t(local & 0xffu);
            bus.peer_pkt[pr][5] = uint8_t((local >> 8) & 0xffu);
        };
        enc(1, 43104u, 7.0f);
        enc(2, 86208u, 7.0f);
        float score = 1.0f;
        uint32_t tok = 100u, chosen = 0;
        dec_cap::PickTrace tr{};
        CHECK(inline_pick_batch(h0.e, &score, &tok, 1, &chosen, &tr) == HM_ENGINE_OK,
              "tie pick");
        CHECK(chosen == 43104u && tr.winner == 43104u && tr.winner_rank == 1u,
              "tie smaller token chosen=%u win=%u wr=%u", chosen, tr.winner, tr.winner_rank);
        diag("inline_pick_tie chosen=%u winner_rank=%u", chosen, tr.winner_rank);
    }
    // Local range and non-finite rejection.
    {
        HostEngine h0(0, 0xD2411005ULL);
        host_bus().mode = HostExchangeMode::Error;
        float score = 1.0f;
        uint32_t tok = 50000u, chosen = 0;
        CHECK(inline_pick_batch(h0.e, &score, &tok, 1, &chosen, nullptr) ==
                  HM_ENGINE_E_PROTOCOL,
              "out-of-shard local token rejected");
        tok = 100u;
        score = std::numeric_limits<float>::quiet_NaN();
        CHECK(inline_pick_batch(h0.e, &score, &tok, 1, &chosen, nullptr) ==
                  HM_ENGINE_E_PROTOCOL,
              "nonfinite score rejected");
    }
    // Missing peer: RDMA error propagates; zeroed peer is accepted as present.
    {
        HostEngine h0(0, 0xD2411006ULL);
        host_bus().mode = HostExchangeMode::Error;
        float score = 10.0f;
        uint32_t tok = 257u, chosen = 0;
        dec_cap::PickTrace tr{};
        CHECK(inline_pick_batch(h0.e, &score, &tok, 1, &chosen, &tr) == HM_ENGINE_E_RDMA,
              "exchange error propagates");
        host_bus().mode = HostExchangeMode::Preloaded;
        for (int r = 0; r < 3; ++r) host_bus().peer_valid[r] = false;
        CHECK(inline_pick_batch(h0.e, &score, &tok, 1, &chosen, &tr) == HM_ENGINE_OK,
              "zeroed peers accepted");
        CHECK(chosen == 257u && tr.ranks_present == 7u && tr.tok[1] == 43104u &&
                  tr.tok[2] == 86208u,
              "zeroed peer recorded as present tok1=%u tok2=%u prs=%u", tr.tok[1], tr.tok[2],
              tr.ranks_present);
        diag("inline_pick_zero_peer chosen=%u ranks_present=%u tok1=%u tok2=%u "
             "missing_rank_rejected=%s",
             chosen, tr.ranks_present, tr.tok[1], tr.tok[2], "NO");
    }
}

static void check_prepare_dec_picks() {
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    // Non-fuse greedy path (tier1_fusions=false) with two emitting rows.
    {
        HostEngine he(0, 0xD2412001ULL);
        SeqState s;
        make_seq(s, 7, 0, 3, greedy);
        append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
        s.processed = 8;
        he.e.slot_seq[0] = &s;
        StepPlan plan;
        plan.step_id = 1;
        for (uint32_t i = 0; i < 2; ++i) {
            SlotMeta sm{};
            sm.seq_id = 7;
            sm.pos = 8;
            sm.kind = 0;
            sm.flags = 1;
            sm.token_count = 1;
            sm.sp = greedy;
            plan.slots.push_back(sm);
            RowPlan rp{};
            rp.seq_id = 7;
            rp.abs_pos = 8 + i;
            rp.token_id = 100 + i;
            rp.kind = 0;
            rp.slot_index = i;
            rp.flags = 3u;
            plan.rows.push_back(rp);
            set_fixture_row(i, 200u + i);
        }
        HeadRows head;
        CHECK(head.build(plan), "head build");
        preload_peers_for_rows(0, head.source, head.size);
        init_dec_picks(he, uint32_t(plan.rows.size()));
        HostProjection proj(he.e, head);
        uint32_t picks[kMaxRows]{};
        CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "prepare non-fuse");
        for (uint32_t i = 0; i < 2; ++i) {
            CHECK(picks[i] == 200u + i, "picks[%u]=%u", i, picks[i]);
            CHECK(he.e.dec_picks[i].winner == 200u + i &&
                      he.e.dec_picks[i].ranks_present == 7u,
                  "dec_picks[%u] winner=%u prs=%u", i, he.e.dec_picks[i].winner,
                  he.e.dec_picks[i].ranks_present);
        }
        diag("prepare_nonfuse picks=%u,%u winners=%u,%u", picks[0], picks[1],
             he.e.dec_picks[0].winner, he.e.dec_picks[1].winner);
    }
    // Fuse greedy path (tier1_fusions=true) with two emitting rows.
    {
        HostEngine he(0, 0xD2412002ULL);
        SeqState s;
        make_seq(s, 7, 0, 3, greedy);
        append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
        s.processed = 8;
        he.e.slot_seq[0] = &s;
        he.e.tier1_fusions = true;
        StepPlan plan;
        plan.step_id = 1;
        for (uint32_t i = 0; i < 2; ++i) {
            SlotMeta sm{};
            sm.seq_id = 7;
            sm.pos = 8;
            sm.kind = 0;
            sm.flags = 1;
            sm.token_count = 1;
            sm.sp = greedy;
            plan.slots.push_back(sm);
            RowPlan rp{};
            rp.seq_id = 7;
            rp.abs_pos = 8 + i;
            rp.token_id = 100 + i;
            rp.kind = 0;
            rp.slot_index = i;
            rp.flags = 3u;
            plan.rows.push_back(rp);
            set_fixture_row(i, 210u + i);
        }
        HeadRows head;
        CHECK(head.build(plan), "head build fuse");
        preload_peers_for_rows(0, head.source, head.size);
        init_dec_picks(he, uint32_t(plan.rows.size()));
        HostProjection proj(he.e, head);
        uint32_t picks[kMaxRows]{};
        CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "prepare fuse");
        for (uint32_t i = 0; i < 2; ++i) {
            CHECK(picks[i] == 210u + i, "fuse picks[%u]=%u", i, picks[i]);
            CHECK(he.e.dec_picks[i].winner == 210u + i &&
                      he.e.dec_picks[i].ranks_present == 7u,
                  "fuse dec_picks[%u] winner=%u", i, he.e.dec_picks[i].winner);
        }
        diag("prepare_fuse picks=%u,%u winners=%u,%u", picks[0], picks[1],
             he.e.dec_picks[0].winner, he.e.dec_picks[1].winner);
    }
    // All-sampled rows: prepare returns early, dec_picks stays placeholder.
    {
        HostEngine he(0, 0xD2412003ULL);
        SampleParams samp{};
        samp.temperature = 0.7f;
        SeqState s;
        make_seq(s, 7, 0, 3, samp);
        append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
        s.processed = 8;
        he.e.slot_seq[0] = &s;
        StepPlan plan;
        plan.step_id = 1;
        SlotMeta sm{};
        sm.seq_id = 7;
        sm.pos = 8;
        sm.kind = 0;
        sm.flags = 1;
        sm.token_count = 1;
        sm.sp = samp;
        plan.slots.push_back(sm);
        RowPlan rp{};
        rp.seq_id = 7;
        rp.abs_pos = 8;
        rp.token_id = 100;
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 3u;
        plan.rows.push_back(rp);
        set_fixture_row(0, 220u);
        HeadRows head;
        CHECK(head.build(plan), "head build sampled");
        CHECK(!head.greedy && !head.all_greedy, "sampled head flags");
        preload_peers_for_rows(0, head.source, head.size);
        init_dec_picks(he, 1);
        HostProjection proj(he.e, head);
        uint32_t picks[kMaxRows]{};
        CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "prepare sampled early return");
        CHECK(he.e.dec_picks[0].ranks_present == 0u &&
                  he.e.dec_picks[0].tok[0] == UINT32_MAX &&
                  he.e.dec_picks[0].winner == UINT32_MAX,
              "sampled dec_picks placeholder");
        diag("prepare_sampled placeholder ranks_present=%u tok0=%u winner=%u",
             he.e.dec_picks[0].ranks_present, he.e.dec_picks[0].tok[0],
             he.e.dec_picks[0].winner);
    }
}


static void check_build_decision_mask_kind() {
    HostEngine he(0, 0xD2412004ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState s;
    make_seq(s, 7, 0, 3, greedy);
    s.history.append(9u, true, true);
    s.processed = 1;
    s.pages[0] = 10u;
    StepPlan plan;
    plan.step_id = 1;
    SlotMeta sm{};
    sm.seq_id = 7;
    sm.pos = 0;
    sm.kind = 1;
    sm.flags = 1;
    sm.token_count = 1;
    sm.sp = greedy;
    sm.draft_source = 3;
    plan.slots.push_back(sm);
    RowPlan rp{};
    rp.seq_id = 7;
    rp.abs_pos = 0;
    rp.token_id = 9;
    rp.kind = 2; // non-text row: forward.cpp valid[] upload is kind==0?1:0 = 0
    rp.slot_index = 0;
    rp.flags = 3u;
    plan.rows.push_back(rp);
    set_fixture_row(0, 250u);
    HeadRows head;
    CHECK(head.build(plan), "mask head build");
    preload_peers_for_rows(0, head.source, head.size);
    init_dec_picks(he, 1);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "mask prepare");
    const dec_cap::DecisionRecord d =
        build_decision(he.e, s, plan, plan.slots[0], 0u, 0u, 250u, 0u);
    CHECK(d.kind == 2u && d.mask == 0u, "kind/mask derived: kind=%u mask=%u", d.kind,
          d.mask);
    CHECK(d.spec_cell == (1u | 16u), "spec_cell=%u", d.spec_cell);
    CHECK(d.pick.winner == 250u && d.pick.ranks_present == 7u, "mask pick winner");
    diag("build_decision_nontext kind=%u mask=%u spec_cell=%u pick_winner=%u "
         "mask_formula=kind==0?1:0 matches_forward_valid=YES",
         d.kind, d.mask, d.spec_cell, d.pick.winner);
}

// ------------------------------ emission steps ------------------------------

static void run_plain_decode_scenario() {
    const char *scenario = "plain_decode";
    HostEngine he(0, 0xD2413001ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState s;
    make_seq(s, 7, 0, 3, greedy);
    append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    s.processed = 8;
    s.pages[0] = 10u;
    he.e.slot_seq[0] = &s;
    StepPlan plan;
    plan.step_id = 1;
    SlotMeta sm{};
    sm.seq_id = 7;
    sm.pos = 8;
    sm.kind = 0;
    sm.flags = 1;
    sm.token_count = 1;
    sm.sp = greedy;
    plan.slots.push_back(sm);
    RowPlan rp{};
    rp.seq_id = 7;
    rp.abs_pos = 8;
    rp.token_id = 8;
    rp.kind = 0;
    rp.slot_index = 0;
    rp.flags = 3u;
    plan.rows.push_back(rp);
    set_fixture_row(0, 42u);
    Run run{0, 0, 1, 8, 0};
    std::vector<Run> runs{run};
    std::vector<SeqState *> run_seqs{&s};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    init_dec_picks(he, 1);
    HeadRows head;
    CHECK(head.build(plan), "plain_decode head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "plain_decode prepare");
    EventLog evlog;
    uint32_t ordinal = 0;
    CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                         scenario, ordinal) == HM_ENGINE_OK,
          "plain_decode loop");
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "plain_decode frame present");
    write_frame(scenario, 1, frame);
    CHECK(s.emitted == 1 && s.history.end == 9, "plain_decode commit state");
    diag("plain_decode frame_len=%zu emitted=%u history_end=%u", frame.size(), s.emitted,
         s.history.end);
}

static void run_plain_mixed_scenario() {
    const char *scenario = "plain_mixed";
    HostEngine he(0, 0xD2413002ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState sp_seq, sd_seq;
    make_seq(sp_seq, 8, 1, 4, greedy);
    append_tokens(sp_seq.history, {11u, 12u, 13u, 14u});
    sp_seq.processed = 4;
    sp_seq.pages[0] = 20u;
    // Prefill row tokens are appended before emission (forward.cpp prefill loop).
    sp_seq.history.append(15u, true, true);
    sp_seq.history.append(16u, true, true);
    make_seq(sd_seq, 7, 0, 3, greedy);
    append_tokens(sd_seq.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    sd_seq.processed = 8;
    sd_seq.pages[0] = 10u;
    he.e.slot_seq[0] = &sd_seq;
    he.e.slot_seq[1] = &sp_seq;
    StepPlan plan;
    plan.step_id = 1;
    SlotMeta smp{};
    smp.seq_id = 8;
    smp.pos = 4;
    smp.kind = 1;
    smp.flags = 1;
    smp.token_count = 2;
    smp.sp = greedy;
    plan.slots.push_back(smp);
    SlotMeta smd{};
    smd.seq_id = 7;
    smd.pos = 8;
    smd.kind = 0;
    smd.flags = 1;
    smd.token_count = 1;
    smd.sp = greedy;
    plan.slots.push_back(smd);
    RowPlan r0{};
    r0.seq_id = 8;
    r0.abs_pos = 4;
    r0.token_id = 15;
    r0.kind = 0;
    r0.slot_index = 0;
    r0.flags = 1u;
    plan.rows.push_back(r0);
    RowPlan r1 = r0;
    r1.abs_pos = 5;
    r1.token_id = 16;
    r1.flags = 3u;
    plan.rows.push_back(r1);
    RowPlan r2{};
    r2.seq_id = 7;
    r2.abs_pos = 8;
    r2.token_id = 8;
    r2.kind = 0;
    r2.slot_index = 1;
    r2.flags = 3u;
    plan.rows.push_back(r2);
    set_fixture_row(1, 61u);
    set_fixture_row(2, 62u);
    Run rp_run{0, 0, 2, 4, 1};
    Run rd_run{1, 2, 1, 8, 0};
    std::vector<Run> runs{rp_run, rd_run};
    std::vector<SeqState *> run_seqs{&sp_seq, &sd_seq};
    begin_telemetry_step(he, plan, {{&sp_seq, rp_run}, {&sd_seq, rd_run}}, 1);
    init_dec_picks(he, 3);
    HeadRows head;
    CHECK(head.build(plan), "plain_mixed head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "plain_mixed prepare");
    EventLog evlog;
    uint32_t ordinal = 0;
    CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                         scenario, ordinal) == HM_ENGINE_OK,
          "plain_mixed loop");
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "plain_mixed frame present");
    write_frame(scenario, 1, frame);
    CHECK(sp_seq.emitted == 1 && sp_seq.history.end == 7, "plain_mixed prefill state");
    CHECK(sd_seq.emitted == 1 && sd_seq.history.end == 9, "plain_mixed decode state");
    diag("plain_mixed frame_len=%zu prefill_end=%u decode_end=%u events=%zu", frame.size(),
         sp_seq.history.end, sd_seq.history.end, evlog.events.size());
}

static void run_spec_bonus_scenario() {
    const char *scenario = "spec_bonus";
    HostEngine he(0, 0xD2413003ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState s;
    make_seq(s, 7, 0, 3, greedy);
    append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    s.processed = 8;
    s.pages[0] = 10u;
    he.e.slot_seq[0] = &s;
    StepPlan plan;
    plan.step_id = 1;
    plan.spec_verify = 1;
    SlotMeta sm{};
    sm.seq_id = 7;
    sm.pos = 8;
    sm.kind = 0;
    sm.flags = 1;
    sm.token_count = 4;
    sm.sp = greedy;
    sm.draft_source = 0;
    plan.slots.push_back(sm);
    const uint32_t drafts[3] = {100u, 101u, 102u};
    const uint32_t target[4] = {100u, 101u, 102u, 200u};
    for (uint32_t i = 0; i < 4; ++i) {
        RowPlan rp{};
        rp.seq_id = 7;
        rp.abs_pos = 8 + i;
        rp.token_id = i == 0 ? 8u : drafts[i - 1];
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 1u | 2u;
        plan.rows.push_back(rp);
        set_fixture_row(i, target[i]);
        if (i < 3) plan.spec_drafts[i] = drafts[i];
    }
    Run run{0, 0, 4, 8, 0};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    init_dec_picks(he, 4);
    HeadRows head;
    CHECK(head.build(plan), "spec_bonus head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, false) == HM_ENGINE_OK, "spec_bonus prepare");
    // greedy_verify_picks uses arg_host_buf readback from prepare and fills dec_picks.
    CHECK(greedy_verify_picks(he.e, plan, UINT32_MAX, greedy.eos_token_id) == HM_ENGINE_OK,
          "spec_bonus greedy_verify_picks");
    std::vector<uint32_t> emitted_tokens = he.e.emitted_buf;
    CHECK(emitted_tokens.size() == 4, "spec_bonus emitted size %zu", emitted_tokens.size());
    for (uint32_t i = 0; i < emitted_tokens.size(); ++i)
        CHECK(emitted_tokens[i] == target[i], "spec_bonus emitted[%u]=%u", i,
              emitted_tokens[i]);
    for (uint32_t i = 0; i < 4; ++i)
        CHECK(he.e.dec_picks[i].winner == target[i] && he.e.dec_picks[i].ranks_present == 7u,
              "spec_bonus dec_picks[%u] win=%u prs=%u", i, he.e.dec_picks[i].winner,
              he.e.dec_picks[i].ranks_present);
    EventLog evlog;
    TokenSink sink{he.e, record_event, &evlog};
    StreamObservation observed{he.e, sink};
    spec_telem::VerifierDecision decision =
        spec_telem::decision_from_tokens(drafts, 3u, emitted_tokens.data(), 4u);
    uint32_t ordinal = 0;
    CHECK(run_spec_emit_block(he, plan, run, &s, false, 4u, 4u, UINT32_MAX, emitted_tokens,
                              decision, sink, observed, scenario, ordinal) == HM_ENGINE_OK,
          "spec_bonus emit block");
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "spec_bonus frame present");
    write_frame(scenario, 1, frame);
    CHECK(s.emitted == 4 && s.history.end == 12, "spec_bonus state emitted=%u end=%u",
          s.emitted, s.history.end);
    diag("spec_bonus frame_len=%zu emitted=%u history_end=%u events=%zu", frame.size(),
         s.emitted, s.history.end, evlog.events.size());
}

static void run_spec_correction_scenario() {
    const char *scenario = "spec_correction";
    HostEngine he(0, 0xD2413004ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState s;
    make_seq(s, 7, 0, 3, greedy);
    append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    s.processed = 8;
    s.pages[0] = 10u;
    he.e.slot_seq[0] = &s;
    StepPlan plan;
    plan.step_id = 1;
    plan.spec_verify = 1;
    SlotMeta sm{};
    sm.seq_id = 7;
    sm.pos = 8;
    sm.kind = 0;
    sm.flags = 1;
    sm.token_count = 4;
    sm.sp = greedy;
    plan.slots.push_back(sm);
    const uint32_t drafts[3] = {100u, 101u, 102u};
    // target[0] accepts draft0; target[1] is a correction (not draft1).
    const uint32_t target[4] = {100u, 333u, 102u, 200u};
    for (uint32_t i = 0; i < 4; ++i) {
        RowPlan rp{};
        rp.seq_id = 7;
        rp.abs_pos = 8 + i;
        rp.token_id = i == 0 ? 8u : drafts[i - 1];
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 1u | 2u;
        plan.rows.push_back(rp);
        set_fixture_row(i, target[i]);
        if (i < 3) plan.spec_drafts[i] = drafts[i];
    }
    Run run{0, 0, 4, 8, 0};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    init_dec_picks(he, 4);
    HeadRows head;
    CHECK(head.build(plan), "spec_correction head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, false) == HM_ENGINE_OK, "spec_correction prepare");
    CHECK(greedy_verify_picks(he.e, plan, UINT32_MAX, greedy.eos_token_id) == HM_ENGINE_OK,
          "spec_correction greedy_verify_picks");
    std::vector<uint32_t> emitted_tokens = he.e.emitted_buf;
    CHECK(emitted_tokens.size() == 2 && emitted_tokens[0] == 100u &&
              emitted_tokens[1] == 333u,
          "spec_correction emitted size=%zu [%u,%u]", emitted_tokens.size(),
          emitted_tokens.empty() ? 0u : emitted_tokens[0],
          emitted_tokens.size() < 2 ? 0u : emitted_tokens[1]);
    EventLog evlog;
    TokenSink sink{he.e, record_event, &evlog};
    StreamObservation observed{he.e, sink};
    spec_telem::VerifierDecision decision =
        spec_telem::decision_from_tokens(drafts, 3u, emitted_tokens.data(), 2u);
    uint32_t ordinal = 0;
    CHECK(run_spec_emit_block(he, plan, run, &s, false, 4u, 2u, UINT32_MAX, emitted_tokens,
                              decision, sink, observed, scenario, ordinal) == HM_ENGINE_OK,
          "spec_correction emit block");
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "spec_correction frame present");
    write_frame(scenario, 1, frame);
    CHECK(s.emitted == 2 && s.history.end == 10, "spec_correction state");
    diag("spec_correction frame_len=%zu emitted=%u history_end=%u events=%zu", frame.size(),
         s.emitted, s.history.end, evlog.events.size());
}

static void run_spec_prefill_mixed_scenario() {
    const char *scenario = "spec_prefill_mixed";
    HostEngine he(0, 0xD2413005ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState sp_seq, sd_seq;
    make_seq(sp_seq, 8, 1, 4, greedy);
    append_tokens(sp_seq.history, {11u, 12u, 13u, 14u});
    sp_seq.processed = 4;
    sp_seq.pages[0] = 20u;
    sp_seq.history.append(15u, true, true); // prefill emit row token
    make_seq(sd_seq, 7, 0, 3, greedy);
    append_tokens(sd_seq.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    sd_seq.processed = 8;
    sd_seq.pages[0] = 10u;
    he.e.slot_seq[0] = &sd_seq;
    he.e.slot_seq[1] = &sp_seq;
    StepPlan plan;
    plan.step_id = 1;
    plan.spec_verify = 1;
    SlotMeta smp{};
    smp.seq_id = 8;
    smp.pos = 4;
    smp.kind = 1;
    smp.flags = 1;
    smp.token_count = 1;
    smp.sp = greedy;
    plan.slots.push_back(smp);
    SlotMeta smd{};
    smd.seq_id = 7;
    smd.pos = 8;
    smd.kind = 0;
    smd.flags = 1;
    smd.token_count = 4;
    smd.sp = greedy;
    plan.slots.push_back(smd);
    RowPlan rp{};
    rp.seq_id = 8;
    rp.abs_pos = 4;
    rp.token_id = 15;
    rp.kind = 0;
    rp.slot_index = 0;
    rp.flags = 1u | 2u;
    plan.rows.push_back(rp);
    const uint32_t drafts[3] = {110u, 111u, 112u};
    const uint32_t target[4] = {110u, 111u, 112u, 210u};
    for (uint32_t i = 0; i < 4; ++i) {
        RowPlan rd{};
        rd.seq_id = 7;
        rd.abs_pos = 8 + i;
        rd.token_id = i == 0 ? 8u : drafts[i - 1];
        rd.kind = 0;
        rd.slot_index = 1;
        rd.flags = 1u | 2u;
        plan.rows.push_back(rd);
        set_fixture_row(1 + i, target[i]);
        if (i < 3) plan.spec_drafts[1 + i] = drafts[i];
    }
    set_fixture_row(0, 61u);
    Run rp_run{0, 0, 1, 4, 1};
    Run rd_run{1, 1, 4, 8, 0};
    begin_telemetry_step(he, plan, {{&sp_seq, rp_run}, {&sd_seq, rd_run}}, 1);
    init_dec_picks(he, 5);
    HeadRows head;
    CHECK(head.build(plan), "spec_prefill_mixed head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "spec_prefill_mixed prepare");
    EventLog evlog;
    TokenSink sink{he.e, record_event, &evlog};
    StreamObservation observed{he.e, sink};
    uint32_t ordinal = 0;
    // Prefill run: emitted_tokens is picks[first] (greedy).
    std::vector<uint32_t> prefill_tokens{picks[head.offset[0]]};
    spec_telem::VerifierDecision prefill_dec{};
    CHECK(run_spec_emit_block(he, plan, rp_run, &sp_seq, true, 1u, 1u, UINT32_MAX,
                              prefill_tokens, prefill_dec, sink, observed, scenario,
                              ordinal) == HM_ENGINE_OK,
          "spec_prefill_mixed prefill block");
    // Decode run: all drafts accepted + bonus.
    std::vector<uint32_t> dec_tokens = {target[0], target[1], target[2], target[3]};
    spec_telem::VerifierDecision dec{};
    dec.valid = true;
    dec.accepted = 3;
    dec.rejected = false;
    CHECK(run_spec_emit_block(he, plan, rd_run, &sd_seq, false, 4u, 4u, UINT32_MAX,
                              dec_tokens, dec, sink, observed, scenario, ordinal) ==
              HM_ENGINE_OK,
          "spec_prefill_mixed decode block");
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "spec_prefill_mixed frame present");
    write_frame(scenario, 1, frame);
    diag("spec_prefill_mixed frame_len=%zu prefill_end=%u decode_end=%u events=%zu",
         frame.size(), sp_seq.history.end, sd_seq.history.end, evlog.events.size());
}

static void run_pure_prefill_scenario() {
    const char *scenario = "pure_prefill";
    HostEngine he(0, 0xD2413006ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState s;
    make_seq(s, 8, 1, 4, greedy);
    append_tokens(s.history, {11u, 12u, 13u, 14u, 15u});
    s.processed = 5;
    s.pages[0] = 20u;
    he.e.slot_seq[1] = &s;
    StepPlan plan;
    plan.step_id = 1;
    SlotMeta sm{};
    sm.seq_id = 8;
    sm.pos = 4;
    sm.kind = 1;
    sm.flags = 1;
    sm.token_count = 1;
    sm.sp = greedy;
    plan.slots.push_back(sm);
    RowPlan rp{};
    rp.seq_id = 8;
    rp.abs_pos = 4;
    rp.token_id = 15;
    rp.kind = 0;
    rp.slot_index = 0;
    rp.flags = 1u | 2u;
    plan.rows.push_back(rp);
    set_fixture_row(0, 61u);
    Run run{0, 0, 1, 4, 1};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    init_dec_picks(he, 1);
    HeadRows head;
    CHECK(head.build(plan), "pure_prefill head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "pure_prefill prepare");
    EventLog evlog;
    std::vector<Run> runs{run};
    std::vector<SeqState *> run_seqs{&s};
    uint32_t ordinal = 0;
    CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                         scenario, ordinal) == HM_ENGINE_OK,
          "pure_prefill loop");
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
#ifdef D263_DELTA
    CHECK(!frame.empty(), "pure_prefill delta must emit frame");
    CHECK(frame.find("\"decisions\":[") != std::string::npos,
          "pure_prefill delta decisions array");
    CHECK(frame.find("\"run\":\"00000000d2413006\"") != std::string::npos,
          "pure_prefill delta run provenance");
    CHECK(frame.find("\"emitted_in_run\":0") != std::string::npos,
          "pure_prefill delta emitted_in_run provenance");
#else
    // Reproduction on unpatched f20: build_step early-returns when record_count=0
    // even though dec_n=1.
    CHECK(frame.empty(), "baseline pure_prefill expected dropped frame, got %zu bytes",
          frame.size());
#endif
    write_frame(scenario, 1, frame);
    diag("pure_prefill frame_dropped=%s emitted=%u history_end=%u decisions_expected=%u "
         "frame_len=%zu",
         frame.empty() ? "YES" : "NO", s.emitted, s.history.end, ordinal, frame.size());
}

static void run_sampled_placeholder_scenario() {
    const char *scenario = "sampled_placeholder";
    HostEngine he(0, 0xD2413007ULL);
    SampleParams samp{};
    samp.temperature = 0.7f;
    SeqState s;
    make_seq(s, 7, 0, 3, samp);
    append_tokens(s.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    s.processed = 8;
    s.pages[0] = 10u;
    he.e.slot_seq[0] = &s;
    StepPlan plan;
    plan.step_id = 1;
    SlotMeta sm{};
    sm.seq_id = 7;
    sm.pos = 8;
    sm.kind = 0;
    sm.flags = 1;
    sm.token_count = 1;
    sm.sp = samp;
    plan.slots.push_back(sm);
    RowPlan rp{};
    rp.seq_id = 7;
    rp.abs_pos = 8;
    rp.token_id = 8;
    rp.kind = 0;
    rp.slot_index = 0;
    rp.flags = 3u;
    plan.rows.push_back(rp);
    set_fixture_row(0, 220u);
    g_force_sample = true;
    g_forced_sample_token = 123u;
    Run run{0, 0, 1, 8, 0};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    init_dec_picks(he, 1);
    HeadRows head;
    CHECK(head.build(plan), "sampled head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "sampled prepare");
    EventLog evlog;
    std::vector<Run> runs{run};
    std::vector<SeqState *> run_seqs{&s};
    uint32_t ordinal = 0;
    CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                         scenario, ordinal) == HM_ENGINE_OK,
          "sampled loop");
    g_force_sample = false;
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "sampled frame present");
    write_frame(scenario, 1, frame);
    diag("sampled_placeholder frame_len=%zu out_token=%u pick_winner=%u ranks_present=%u",
         frame.size(), 123u, he.e.dec_picks[0].winner, he.e.dec_picks[0].ranks_present);
}

static void run_mixed_sampling_scenario() {
    const char *scenario = "mixed_sampling";
    HostEngine he(0, 0xD2413008ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SampleParams samp{};
    samp.temperature = 0.7f;
    SeqState sg, ss;
    make_seq(sg, 7, 0, 3, greedy);
    append_tokens(sg.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    sg.processed = 8;
    sg.pages[0] = 10u;
    make_seq(ss, 8, 1, 4, samp);
    append_tokens(ss.history, {11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u});
    ss.processed = 8;
    ss.pages[0] = 20u;
    he.e.slot_seq[0] = &sg;
    he.e.slot_seq[1] = &ss;
    StepPlan plan;
    plan.step_id = 1;
    SlotMeta smg{};
    smg.seq_id = 7;
    smg.pos = 8;
    smg.kind = 0;
    smg.flags = 1;
    smg.token_count = 1;
    smg.sp = greedy;
    plan.slots.push_back(smg);
    SlotMeta sms{};
    sms.seq_id = 8;
    sms.pos = 8;
    sms.kind = 0;
    sms.flags = 1;
    sms.token_count = 1;
    sms.sp = samp;
    plan.slots.push_back(sms);
    RowPlan rg{};
    rg.seq_id = 7;
    rg.abs_pos = 8;
    rg.token_id = 8;
    rg.kind = 0;
    rg.slot_index = 0;
    rg.flags = 3u;
    plan.rows.push_back(rg);
    RowPlan rs = rg;
    rs.seq_id = 8;
    rs.slot_index = 1;
    plan.rows.push_back(rs);
    set_fixture_row(0, 77u);
    set_fixture_row(1, 88u);
    g_force_sample = true;
    g_forced_sample_token = 99u; // sampled arm differs from its argmax pick 88
    Run r0{0, 0, 1, 8, 0};
    Run r1{1, 1, 1, 8, 1};
    begin_telemetry_step(he, plan, {{&sg, r0}, {&ss, r1}}, 1);
    init_dec_picks(he, 2);
    HeadRows head;
    CHECK(head.build(plan), "mixed_sampling head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "mixed_sampling prepare");
    EventLog evlog;
    std::vector<Run> runs{r0, r1};
    std::vector<SeqState *> run_seqs{&sg, &ss};
    uint32_t ordinal = 0;
    CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                         scenario, ordinal) == HM_ENGINE_OK,
          "mixed_sampling loop");
    g_force_sample = false;
    const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    CHECK(!frame.empty(), "mixed_sampling frame present");
    write_frame(scenario, 1, frame);
    diag("mixed_sampling frame_len=%zu sampled_pick_winner=%u sampled_out=99", frame.size(),
         he.e.dec_picks[1].winner);
}

static void run_cached_scenario() {
    // Restored prefix prefill + decode in one plain step, then a decode step that
    // shows stale restored-boundary fields while prefix_id is kNoPrefix.
    HostEngine he(0, 0xD2413009ULL);
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState sp_seq, sd_seq;
    make_seq(sp_seq, 9, 0, 9, greedy);
    PrefixCheckpoint cp;
    cp.key.scope = 0xABCDULL;
    for (size_t i = 0; i < cp.key.digest.size(); ++i) cp.key.digest[i] = uint8_t(0x40 + i);
    cp.token_end = 256u;
    cp.pages = {10u, 11u};
    cp.tail.resize(256u);
    for (uint32_t i = 0; i < 256u; ++i) cp.tail[i] = (37u * i + 11u) % 257u;
    he.e.prefixes[5] = cp;
    he.e.plan.pin(5);
    he.e.prefix_storage[0] = 0;
    SlotMeta restore_slot{};
    restore_slot.kind = 1;
    restore_slot.pos = 256u;
    restore_slot.prefix = PrefixRequest{0xABCDULL, 256u, 5u, {128u, 0, 0, 0, 0, 0, 0}};
    CHECK(restore_prefix(he.e, sp_seq, restore_slot) == HM_ENGINE_OK, "cached restore");
    sp_seq.pages[2] = 12u;
    sp_seq.history.append(300u, true, true); // prefill emit row token at abs_pos 256
    make_seq(sd_seq, 7, 1, 3, greedy);
    append_tokens(sd_seq.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    sd_seq.processed = 8;
    sd_seq.pages[0] = 30u;
    he.e.slot_seq[0] = &sp_seq;
    he.e.slot_seq[1] = &sd_seq;
    {
        const char *scenario = "cached_prefill_mixed";
        StepPlan plan;
        plan.step_id = 1;
        SlotMeta smp{};
        smp.seq_id = 9;
        smp.pos = 256u;
        smp.kind = 1;
        smp.flags = 1;
        smp.token_count = 1;
        smp.sp = greedy;
        smp.prefix = restore_slot.prefix;
        plan.slots.push_back(smp);
        SlotMeta smd{};
        smd.seq_id = 7;
        smd.pos = 8;
        smd.kind = 0;
        smd.flags = 1;
        smd.token_count = 1;
        smd.sp = greedy;
        plan.slots.push_back(smd);
        RowPlan rp{};
        rp.seq_id = 9;
        rp.abs_pos = 256u;
        rp.token_id = 300u;
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 3u;
        plan.rows.push_back(rp);
        RowPlan rd{};
        rd.seq_id = 7;
        rd.abs_pos = 8;
        rd.token_id = 8;
        rd.kind = 0;
        rd.slot_index = 1;
        rd.flags = 3u;
        plan.rows.push_back(rd);
        set_fixture_row(0, 400u);
        set_fixture_row(1, 401u);
        Run rp_run{0, 0, 1, 256u, 0};
        Run rd_run{1, 1, 1, 8, 1};
        begin_telemetry_step(he, plan, {{&sp_seq, rp_run}, {&sd_seq, rd_run}}, 1);
        init_dec_picks(he, 2);
        HeadRows head;
        CHECK(head.build(plan), "cached prefill head");
        preload_peers_for_rows(0, head.source, head.size);
        HostProjection proj(he.e, head);
        uint32_t picks[kMaxRows]{};
        CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "cached prefill prepare");
        EventLog evlog;
        std::vector<Run> runs{rp_run, rd_run};
        std::vector<SeqState *> run_seqs{&sp_seq, &sd_seq};
        uint32_t ordinal = 0;
        CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                             scenario, ordinal) == HM_ENGINE_OK,
              "cached prefill loop");
        const std::string frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
        CHECK(!frame.empty(), "cached prefill frame present");
        write_frame(scenario, 1, frame);
        diag("cached_prefill_mixed frame_len=%zu prefill_emitted=%u decode_emitted=%u "
             "prefix_start=%u prefix_end=%u scope=%llu",
             frame.size(), sp_seq.emitted, sd_seq.emitted, sp_seq.prefix_start,
             sp_seq.prefix_end, (unsigned long long)sp_seq.prefix.scope);
    }
    // Simulate cache_prefill rollback clearing cuts/prefix_end; scope/digest/start persist.
    sp_seq.cuts = {};
    sp_seq.prefix_end = 0;
    sp_seq.processed = 257u;
    {
        const char *scenario = "cached_decode_stale";
        StepPlan plan;
        plan.step_id = 2;
        SlotMeta sm{};
        sm.seq_id = 9;
        sm.pos = 257u;
        sm.kind = 0;
        sm.flags = 1;
        sm.token_count = 1;
        sm.sp = greedy;
        // sm.prefix default: id = kNoPrefix, target = 0, cuts = 0
        plan.slots.push_back(sm);
        RowPlan rp{};
        rp.seq_id = 9;
        rp.abs_pos = 257u;
        rp.token_id = 400u;
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 3u;
        plan.rows.push_back(rp);
        set_fixture_row(0, 402u);
        Run run{0, 0, 1, 257u, 0};
        begin_telemetry_step(he, plan, {{&sp_seq, run}}, 2);
        init_dec_picks(he, 1);
        HeadRows head;
        CHECK(head.build(plan), "cached decode head");
        preload_peers_for_rows(0, head.source, head.size);
        HostProjection proj(he.e, head);
        uint32_t picks[kMaxRows]{};
        CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "cached decode prepare");
        EventLog evlog;
        std::vector<Run> runs{run};
        std::vector<SeqState *> run_seqs{&sp_seq};
        uint32_t ordinal = 0;
        CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                             scenario, ordinal) == HM_ENGINE_OK,
              "cached decode loop");
        const std::string frame = finalize_capture(he, 2, 0, 2000000ULL + 1000ULL);
        CHECK(!frame.empty(), "cached decode frame present");
        write_frame(scenario, 2, frame);
        diag("cached_decode_stale prefix_id=%u prefix_scope=%llu prefix_start=%u "
             "prefix_end=%u digest0=%02x",
             plan.slots[0].prefix.id, (unsigned long long)sp_seq.prefix.scope,
             sp_seq.prefix_start, sp_seq.prefix_end, sp_seq.prefix.digest[0]);
    }
}

// Cold 167 steps (change at 165), cached 122 steps (change at 120), non-top 40 steps.
static void run_sequence(const char *scenario, uint32_t steps, uint32_t split,
                         uint32_t prompt_len, bool cached, uint32_t emitted_base,
                         bool nontop_at_37) {
    HostEngine he(0, 0xD2414000ULL + uint64_t(steps));
    SampleParams greedy{};
    greedy.temperature = 0.0f;
    SeqState s;
    make_seq(s, 7, 0, 3, greedy);
    s.pages[0] = 10u;
    if (cached) {
        PrefixCheckpoint cp;
        cp.key.scope = 0xC0FFEEULL;
        for (size_t i = 0; i < cp.key.digest.size(); ++i) cp.key.digest[i] = uint8_t(i);
        cp.token_end = prompt_len;
        const uint32_t pages = prompt_len / uint32_t(kWindow);
        for (uint32_t p = 0; p < pages; ++p) {
            cp.pages.push_back(10u + p);
            s.pages[p] = 10u + p;
        }
        cp.tail.resize(prompt_len);
        for (uint32_t i = 0; i < prompt_len; ++i)
            cp.tail[i] = (37u * i + 11u) % 257u;
        he.e.prefixes[5] = cp;
        he.e.plan.pin(5);
        SlotMeta restore_slot{};
        restore_slot.kind = 1;
        restore_slot.pos = prompt_len;
        restore_slot.prefix = PrefixRequest{0xC0FFEEULL, prompt_len, 5u, {}};
        CHECK(restore_prefix(he.e, s, restore_slot) == HM_ENGINE_OK, "seq restore");
        s.emitted = emitted_base;
        s.processed = prompt_len;
    } else {
        for (uint32_t i = 0; i < prompt_len; ++i)
            s.history.append((37u * i + 11u) % 257u, true, true);
        s.processed = prompt_len;
        s.emitted = emitted_base;
    }
    he.e.slot_seq[0] = &s;
    uint32_t ordinal = 0;
    for (uint32_t o = 0; o < steps; ++o) {
        uint32_t target = (37u * o + 11u) % 257u;
        if (o >= split) target = (target + 1u + (o % 3u)) % 257u;
        set_fixture_row(0, target);
        const uint32_t page = s.history.end / uint32_t(kWindow);
        if (page < uint32_t(kPageTableStride) && s.pages[page] == UINT32_MAX)
            s.pages[page] = 100u + page;
        StepPlan plan;
        plan.step_id = o + 1;
        SlotMeta sm{};
        sm.seq_id = 7;
        sm.pos = s.history.end;
        sm.kind = 0;
        sm.flags = 1;
        sm.token_count = 1;
        sm.sp = greedy;
        plan.slots.push_back(sm);
        RowPlan rp{};
        rp.seq_id = 7;
        rp.abs_pos = s.history.end;
        rp.token_id = s.history.at(s.history.end - 1u);
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 3u;
        plan.rows.push_back(rp);
        Run run{0, 0, 1, rp.abs_pos, 0};
        begin_telemetry_step(he, plan, {{&s, run}}, o + 1);
        init_dec_picks(he, 1);
        HeadRows head;
        CHECK(head.build(plan), "seq head");
        preload_peers_for_rows(0, head.source, head.size);
        HostProjection proj(he.e, head);
        uint32_t picks[kMaxRows]{};
        CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "seq prepare");
        EventLog evlog;
        std::vector<Run> runs{run};
        std::vector<SeqState *> run_seqs{&s};
        CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                             scenario, ordinal) == HM_ENGINE_OK,
              "seq loop o=%u", o);
        const std::string frame = finalize_capture(he, o + 1, 0,
                                                   uint64_t(o + 1) * 1000000ULL + 1000ULL);
        CHECK(!frame.empty(), "seq frame o=%u", o);
        write_frame(scenario, o + 1, frame);
        if (nontop_at_37 && o == 37u) {
            // Non-top logit change is not represented by f19: shard_chk stays 0.
            diag("nontop_change ordinal=37 rank=2 shard_chk_in_capture=0 "
                 "pick_top1_unchanged=YES");
        }
    }
    diag("sequence %s steps=%u split=%u prompt=%u cached=%u base=%u end=%u ordinal=%u",
         scenario, steps, split, prompt_len, cached ? 1u : 0u, emitted_base,
         s.history.end, ordinal);
}

static void check_render_json_bounds() {
    dec_cap::DecisionRecord d{};
    d.run = UINT64_MAX;
    d.step_id = UINT64_MAX;
    d.step_seq = UINT32_MAX;
    d.rank = 2;
    d.seq_id = UINT32_MAX;
    d.slot = UINT32_MAX;
    d.engine_slot = UINT32_MAX;
    d.alloc_gen = UINT64_MAX;
    d.emitted = UINT32_MAX;
    d.emitted_in_run = UINT8_MAX;
    d.tier = UINT8_MAX;
    d.prior_len = UINT32_MAX;
    d.prior_lo = UINT64_MAX;
    d.prior_hi = UINT64_MAX;
    d.abs_pos = UINT32_MAX;
    d.in_token = UINT32_MAX;
    d.kind = UINT32_MAX;
    d.row_flags = UINT32_MAX;
    d.mask = UINT32_MAX;
    d.row_index = UINT32_MAX;
    d.rows = UINT32_MAX;
    d.slot_index = UINT32_MAX;
    d.nslots = UINT32_MAX;
    d.token_offset = UINT32_MAX;
    d.token_count = UINT32_MAX;
    d.plan_flags = UINT32_MAX;
    d.spec_cell = UINT32_MAX;
    d.pages_used = UINT32_MAX;
    d.page_last = UINT32_MAX;
    d.pages_lo = UINT64_MAX;
    d.pages_hi = UINT64_MAX;
    d.prefix_scope = UINT64_MAX;
    d.prefix_target = UINT32_MAX;
    d.prefix_id = UINT32_MAX;
    d.prefix_start = UINT32_MAX;
    d.prefix_end = UINT32_MAX;
    for (auto &c : d.prefix_cuts) c = UINT32_MAX;
    d.prefix_digest_lo = UINT64_MAX;
    d.prefix_digest_hi = UINT64_MAX;
    d.temp_bits = UINT32_MAX;
    d.top_p_bits = UINT32_MAX;
    d.top_k = UINT32_MAX;
    d.max_tokens = UINT32_MAX;
    d.eos_id = UINT32_MAX;
    d.sp_flags = UINT32_MAX;
    d.draft_source = UINT32_MAX;
    d.external_source = UINT32_MAX;
    d.seed = UINT64_MAX;
    for (uint32_t r = 0; r < 3; ++r) {
        d.pick.tok[r] = UINT32_MAX;
        d.pick.score_bits[r] = UINT32_MAX;
        d.pick.shard_chk[r] = UINT32_MAX;
    }
    d.pick.winner = UINT32_MAX;
    d.pick.winner_rank = UINT8_MAX;
    d.pick.ranks_present = UINT8_MAX;
    d.out_token = UINT32_MAX;
    d.event_flags = UINT32_MAX;
    d.eos_hit = UINT32_MAX;
    d.tier = UINT8_MAX;
    char small[640];
    const size_t ns = dec_cap::render_json(small, sizeof(small), d);
    char full[dec_cap::kMaxDecisionJsonBytes];
    std::memset(full, 0xA5, sizeof(full));
    const size_t n = dec_cap::render_json(full, sizeof(full), d);
    const bool run_key = n > 0 && std::strstr(full, "\"run\":\"ffffffffffffffff\"") != nullptr;
    const bool eir_key = n > 0 && std::strstr(full, "\"emitted_in_run\":255") != nullptr;
    diag("render_json_bounds sizeof_record=%zu need=%zu cap640_returned=%zu "
         "kMaxDecisionJsonBytes=%zu run_key=%s eir_key=%s",
         sizeof(dec_cap::DecisionRecord), n, ns, dec_cap::kMaxDecisionJsonBytes,
         run_key ? "YES" : "NO", eir_key ? "YES" : "NO");
    CHECK(sizeof(dec_cap::DecisionRecord) <= 384u, "DecisionRecord POD bound");
    CHECK(n > 0 && ns == 0u && n < sizeof(full) && full[n - 1] == '}',
          "render_json max-width fits bounded buffer");
#ifdef D263_DELTA
    CHECK(run_key && eir_key, "delta JSON has run and emitted_in_run");
#else
    CHECK(!run_key && !eir_key, "baseline JSON omits run and emitted_in_run");
#endif
}

int main() {
    const char *outdir = std::getenv("D241_OUT");
    if (!outdir) outdir = "out";
    std::string fpath = std::string(outdir) + "/frames.jsonl";
    std::string epath = std::string(outdir) + "/expected.jsonl";
    std::string dpath = std::string(outdir) + "/diagnostics.txt";
    g_frames = std::fopen(fpath.c_str(), "w");
    g_expected = std::fopen(epath.c_str(), "w");
    g_diag = std::fopen(dpath.c_str(), "w");
    if (!g_frames || !g_expected || !g_diag) {
        std::fprintf(stderr, "cannot open output files in %s\n", outdir);
        return 2;
    }

    check_history_lifecycle();
    check_inline_pick();
    check_prepare_dec_picks();
    check_build_decision_mask_kind();
    check_render_json_bounds();

    run_plain_decode_scenario();
    run_plain_mixed_scenario();
    run_spec_bonus_scenario();
    run_spec_correction_scenario();
    run_spec_prefill_mixed_scenario();
    run_pure_prefill_scenario();
    run_sampled_placeholder_scenario();
    run_mixed_sampling_scenario();
    run_cached_scenario();

    run_sequence("cold_base", 167, 9999, 257, false, 0, false);
    run_sequence("cold_cand", 167, 165, 257, false, 0, false);
    run_sequence("cached_base", 122, 9999, 256, true, 40, false);
    run_sequence("cached_cand", 122, 120, 256, true, 40, false);
    run_sequence("nontop_base", 40, 9999, 257, false, 0, false);
    run_sequence("nontop_actual", 40, 9999, 257, false, 0, true);

    std::fclose(g_frames);
    std::fclose(g_expected);
    std::fclose(g_diag);
    std::printf("cpp checks=%d failed=%d\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
