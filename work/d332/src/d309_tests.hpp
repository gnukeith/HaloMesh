#ifndef D309_TESTS_HPP
#define D309_TESTS_HPP
// D309: exact streaming original-history witness tests + 72-decision cost.
// Aggregates only in artifacts (verdicts/coordinates/counts/bytes/ns).

#include "history_stream_adapter.hpp"

namespace d309t {

using d309::HResult;
using d309::HVerdict;
using d309::Witness;

struct Rec {
    std::string name, verdict, stage, sub;
    int ordinal = -1, rank = -1, local = -1;
    uint64_t words = 0, n1 = 0, n2 = 0, n3 = 0;
};
static std::vector<Rec> g_rec;

static uint64_t pnow_ns() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
static const char *vname(HVerdict v) { return d309::hverdict_name(v); }

static void rec_direct(const char *name, const HResult &r, uint64_t n1 = 0, uint64_t n2 = 0,
                       uint64_t n3 = 0, int ord_override = -2) {
    Rec o;
    o.name = name;
    o.verdict = vname(r.verdict);
    o.stage = "history_state";
    o.sub = r.sub ? r.sub : "-";
    o.ordinal = ord_override != -2 ? ord_override : r.ordinal;
    o.rank = -1;
    o.local = r.local;
    o.words = r.words;
    o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void rec_old(const char *name, const d294::IResult &r, uint64_t n1 = 0, uint64_t n2 = 0,
                    uint64_t n3 = 0) {
    Rec o;
    o.name = name;
    o.verdict = d289::verdict_name(r.verdict);
    o.stage = d294::istage_name(r.stage);
    o.sub = r.sub ? r.sub : "-";
    o.ordinal = r.ordinal; o.rank = r.rank; o.local = r.local;
    o.words = r.words; o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void rec_info(const char *name, uint64_t n1, uint64_t n2 = 0, uint64_t n3 = 0) {
    Rec o; o.name = name; o.verdict = "INFO"; o.stage = "none"; o.sub = "-";
    o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void expect_h(const char *name, HResult r, HVerdict v, const char *sub, int ord, int local) {
    bool ok = r.verdict == v && r.ordinal == ord && r.local == local;
    if (sub) ok = ok && r.sub && std::strcmp(r.sub, sub) == 0;
    CHECK(ok, "D309 %s expected %s/%s/%d/%d got %s/%s/%d/%d", name, vname(v),
          sub ? sub : "-", ord, local, vname(r.verdict), r.sub ? r.sub : "-", r.ordinal, r.local);
    rec_direct(name, r);
}

// ---- deterministic source tape + ring snapshots (bounded) ----
static uint32_t tape_word(uint64_t tag, uint32_t pos) {
    return uint32_t((37u * uint64_t(pos) + 11u + 1009u * (tag % 97u) +
                     ((pos >> 16) & 15u) * 31u) % 257u);
}
struct TapeCtx {
    uint64_t tag = 0;
    uint32_t len = 0, readable = UINT32_MAX, base_len = 0;
    const uint32_t *app = nullptr;
    uint32_t app_count = 0;
    int flip_pos = -1;
    uint32_t flip_xor = 1;
    bool overshoot = false;
    uint64_t calls = 0, written = 0;
};
static uint32_t tape_fetch(void *vctx, uint32_t pos, uint32_t want, uint32_t *out) {
    auto *c = static_cast<TapeCtx *>(vctx);
    c->calls++;
    const uint32_t lim = std::min(c->len, c->readable);
    uint32_t n = 0;
    while (n < want && pos + n < lim) {
        const uint32_t p = pos + n;
        uint32_t tok = 0;
        if (c->base_len && p >= c->base_len) {
            const uint32_t off = p - c->base_len;
            if (!c->app || off >= c->app_count) break;
            tok = c->app[off];
        } else {
            tok = tape_word(c->tag, p);
        }
        if (int(p) == c->flip_pos) tok ^= (c->flip_xor ? c->flip_xor : 1u);
        out[n++] = tok;
    }
    if (c->overshoot && want > 0) {
        for (uint32_t i = 0; i < want; ++i) out[i] = tape_word(c->tag, pos + i);
        c->written += want;
        return want + 1u;
    }
    c->written += n;
    return n;
}

struct StreamFx {
    uint64_t tag = 1;
    uint32_t base_end = 0;
    uint32_t begin = 0; // history.begin (D266 restored tail start or 0)
    uint32_t reused_tokens = 0, prefix_start = 0, prefix_end = 0;
    uint64_t scope = 0x5C01ULL;
    uint32_t req_target = 0, req_id = d309::kNoU32;
    uint32_t cuts[7] = {};
    std::vector<uint32_t> pages, outputs, ring_words;
    uint32_t storage_len = 0;
    int flip_pos = -1;
    void build_ring() {
        TokenHistory h;
        if (begin > 0) {
            h.begin = h.end = begin;
            for (uint32_t p = begin; p < base_end; ++p) {
                uint32_t t = tape_word(tag, p);
                if (int(p) == flip_pos) t ^= 1u;
                h.append(t, false, false);
            }
        } else {
            for (uint32_t p = 0; p < base_end; ++p) {
                uint32_t t = tape_word(tag, p);
                if (int(p) == flip_pos) t ^= 1u;
                h.append(t, false, true);
            }
        }
        storage_len = uint32_t(h.tokens.size());
        ring_words.assign(h.tokens.begin(), h.tokens.end());
    }
};

static Witness row_witness(const StreamFx &st, uint32_t j, uint32_t row_ord, uint32_t emitted,
                           uint32_t seq_id, TapeCtx &ctx) {
    ctx = TapeCtx{};
    ctx.tag = st.tag;
    ctx.len = st.base_end + j;
    ctx.readable = ctx.len;
    ctx.base_len = st.base_end;
    ctx.app = st.outputs.empty() ? nullptr : st.outputs.data();
    ctx.app_count = j;
    d309::CaptureInput in;
    in.row_ordinal = row_ord;
    in.emitted = emitted;
    in.seq_id = seq_id;
    in.scope = st.scope;
    in.target = st.req_target;
    in.id = st.req_id;
    in.cuts = st.cuts;
    in.reused_tokens = st.reused_tokens;
    in.reused_pages = uint32_t(st.pages.size());
    in.prefix_start = st.prefix_start;
    in.prefix_end = st.prefix_end;
    in.page_ids = st.pages.empty() ? nullptr : st.pages.data();
    in.append_begin = st.base_end;
    in.append_count = j;
    in.append_tokens = st.outputs.empty() ? nullptr : st.outputs.data();
    in.base_ring = st.ring_words.empty() ? nullptr : st.ring_words.data();
    in.ring_storage_len = st.storage_len;
    in.ring_capacity = d309::kRingCapacity;
    in.base_end = st.base_end;
    in.ring_begin = st.begin;
    in.ring_end = st.base_end + j;
    in.ring_append_count = j;
    in.ring_appended = in.append_tokens;
    in.chain_state = 1;
    in.chain_owner = st.scope;
    d309::OriginalSource src{&ctx, &tape_fetch};
    return d309::capture_witness(in, src, st.base_end + j);
}
static StreamFx simple_stream(uint32_t L, uint64_t tag = 1) {
    StreamFx s;
    s.tag = tag; s.base_end = L; s.begin = 0; s.reused_tokens = 0;
    s.scope = 0x5C01ULL; s.req_target = 0; s.req_id = d309::kNoU32;
    s.build_ring();
    return s;
}

// Legacy D294 arm: rebuild hist_tokens from ring.at(i) (the false-equal/6789 path).
static d294::IntArm legacy_arm(const StreamFx &st, uint32_t j, uint32_t row_ord, uint32_t emitted,
                               uint32_t seq_id) {
    d294::IntArm a;
    a.step_id = 1; a.step_seq = 1; a.run = 0xD309L;
    a.committed = 1; a.finished = 0; a.refused = 0; a.status = 0;
    d294::IntRow r;
    r.meta.seq_id = seq_id;
    r.meta.abs_pos = st.base_end + j;
    r.meta.token_id = 5;
    r.meta.kind = 0; r.meta.flags = 3u; r.meta.slot_index = 0;
    r.meta.image_embed_row = UINT32_MAX;
    r.mask = 1; r.mode = 0;
    r.epoch.step_id = 1; r.epoch.kv_generation = 5;
    r.epoch.prefix_scope = st.scope;
    r.epoch.prefix_start = st.prefix_start; r.epoch.prefix_end = st.prefix_end;
    r.epoch.token_end = st.base_end + j;
    for (uint32_t c = 0; c < 7; ++c) r.epoch.cuts[c] = st.cuts[c];
    const uint32_t end = st.base_end + j;
    r.hist_tokens.resize(end);
    for (uint32_t i = 0; i < end; ++i) {
        if (i < st.base_end) {
            const uint32_t slot = i % d309::kRingCapacity;
            r.hist_tokens[i] = slot < st.storage_len ? st.ring_words[slot] : 0u;
        } else {
            r.hist_tokens[i] = st.outputs[i - st.base_end];
        }
    }
    r.hist.chain_state = 1; r.hist.begin = st.begin; r.hist.end = end;
    r.hist.chain_owner = st.scope;
    r.hist.tokens = r.hist_tokens.data();
    r.hist.tokens_len = uint32_t(r.hist_tokens.size());
    r.rank_evidence = 7;
    r.lgen = std::make_shared<d294::LogitGen>();
    r.lgen->base_tag = 0xD309C0DEULL;
    r.org = 1; r.path = 1; r.chosen = 0; r.sampled = 5; r.draws = 0; r.draw = 0;
    r.rel = 1; r.acc = 0; r.sflags = 1; r.prs = 7; r.win = 5; r.winrank = 0;
    r.out_token = 5; r.ev = 0;
    r.json_emitted = emitted; r.json_ems = emitted; r.json_pl = st.base_end;
    r.cb_present = true; r.cb_outcome = 1;
    r.stop_present = true; r.max_tokens = 0; r.eos_id = 0; r.eos_hit = 0;
    (void)row_ord;
    a.rows.push_back(std::move(r));
    a.frame_present = a.frame_decisions_present = a.frame_slots_present = true;
    a.frame_decision_count = 1;
    d294::FrameSlot sl;
    sl.present = true; sl.slot_id_present = true; sl.slot_id = 0;
    sl.outcome_present = true; sl.outcome = 1; sl.stop_present = true; sl.stop = 0;
    sl.delivery_present = true; sl.d_accepted = 1;
    sl.final_present = true; sl.finished = false; sl.emitted = emitted;
    a.slots.push_back(sl);
    d294::bind_slot_owner(a, 0u, 0x33200u);
    return a;
}

// Build a small integrated arm matching a witness row (logits differ only on demand).
static d294::IntArm int_arm_from_witness(const Witness &w, uint32_t j, uint32_t seq_id,
                                         uint64_t lgen_tag = 0xD309AAULL) {
    d294::IntArm a;
    a.step_id = 1; a.step_seq = 1; a.run = 0xD3091ULL;
    a.committed = 1; a.finished = 0; a.refused = 0; a.status = 0;
    d294::IntRow r;
    r.meta.seq_id = seq_id;
    r.meta.abs_pos = w.len;
    r.meta.token_id = 5;
    r.meta.kind = 0; r.meta.flags = 3u; r.meta.slot_index = 0;
    r.meta.image_embed_row = UINT32_MAX;
    r.mask = 1; r.mode = 0;
    r.epoch.step_id = 1; r.epoch.kv_generation = 5;
    r.epoch.prefix_scope = w.req.scope;
    r.epoch.prefix_start = w.reuse.prefix_start;
    r.epoch.prefix_end = w.reuse.prefix_end;
    r.epoch.token_end = w.len;
    for (uint32_t c = 0; c < 7; ++c) r.epoch.cuts[c] = w.req.cuts[c];
    // hist placeholder only used by old path/d289 (stream path supplies dummy history)
    r.hist.chain_state = w.ring.chain_state; r.hist.begin = w.ring.ring_begin;
    r.hist.end = w.ring.ring_end; r.hist.chain_owner = w.ring.chain_owner;
    r.rank_evidence = 7;
    r.lgen = std::make_shared<d294::LogitGen>();
    r.lgen->base_tag = lgen_tag;
    r.org = 1; r.path = 1; r.chosen = 0; r.sampled = 5; r.draws = 0; r.draw = 0;
    r.rel = 1; r.acc = 0; r.sflags = 1; r.prs = 7; r.win = 5; r.winrank = 0;
    r.out_token = 5; r.ev = 0;
    r.json_emitted = j; r.json_ems = j; r.json_pl = w.len;
    r.cb_present = true; r.cb_outcome = 1;
    r.stop_present = true; r.max_tokens = 0; r.eos_id = 0; r.eos_hit = 0;
    a.rows.push_back(std::move(r));
    return a;
}

static void bind_d309_burst_frame(d294::IntArm &a) {
    a.frame_present = a.frame_decisions_present = a.frame_slots_present = true;
    a.frame_decision_count = uint32_t(a.rows.size());
    a.slots.clear();
    a.slot_owner.clear();
    for (uint32_t i = 0; i < 8u; ++i) {
        d294::FrameSlot sl;
        sl.present = true; sl.slot_id_present = true; sl.slot_id = i;
        sl.outcome_present = true; sl.outcome = 1; sl.stop_present = true; sl.stop = 0;
        sl.delivery_present = true; sl.d_accepted = 9;
        sl.final_present = true; sl.finished = false; sl.emitted = 9;
        a.slots.push_back(sl);
        d294::bind_slot_owner(a, i, 0x33200u + i);
    }
}

static void run_all(const std::string &outdir) {
    const uint64_t t_start = pnow_ns();
    rec_info("d309_sizes", sizeof(Witness), sizeof(d309::RingView),
             d309::fixed_workspace_bytes());

    // ---- A. reproduce legacy false EQUAL / 6789 unchanged ----
    {
        StreamFx a = simple_stream(409600u, 11);
        StreamFx b = simple_stream(409600u, 11);
        b.flip_pos = 100; b.build_ring();
        CHECK(a.ring_words == b.ring_words, "d309 pos100 rings identical");
        TapeCtx ca, cb;
        Witness wa = row_witness(a, 0, 0, 0, 7, ca);
        Witness wb = row_witness(b, 0, 0, 0, 7, cb);
        cb.flip_pos = 100;
        HResult hr = d309::compare_witness(wa, wb, 0);
        expect_h("orig409600_pos100_same_ring", hr, HVerdict::Mismatch, "history", 0, 105);
        rec_info("orig409600_pos100_words", hr.words, hr.fetch_calls, hr.fetch_words);
        d294::IntArm la = legacy_arm(a, 0, 0, 0, 7), lb = legacy_arm(b, 0, 0, 0, 7);
        d294::IResult lr = d294::compare_integrated(la, lb);
        CHECK(lr.verdict == d289::Verdict::Equal, "legacy pos100 false EQUAL");
        rec_old("legacy_pos100_false_equal", lr, 1u /*ring same*/, 0, 0);
    }
    {
        StreamFx a = simple_stream(409600u, 12);
        StreamFx b = simple_stream(409600u, 12);
        b.flip_pos = 400000; b.build_ring();
        CHECK(a.ring_words != b.ring_words, "d309 pos400000 ring differs");
        TapeCtx ca, cb;
        Witness wa = row_witness(a, 0, 0, 0, 7, ca);
        Witness wb = row_witness(b, 0, 0, 0, 7, cb);
        cb.flip_pos = 400000;
        HResult hr = d309::compare_witness(wa, wb, 0);
        expect_h("orig409600_pos400000", hr, HVerdict::Mismatch, "history", 0, 400005);
        if (hr.local == 400005) rec_info("orig409600_abs_vs_alias", 400005u, 6789u, hr.words);
        d294::IntArm la = legacy_arm(a, 0, 0, 0, 7), lb = legacy_arm(b, 0, 0, 0, 7);
        d294::IResult lr = d294::compare_integrated(la, lb);
        bool ok = lr.verdict == d289::Verdict::Mismatch && lr.stage == d294::IStage::State &&
                  lr.local == 6789;
        CHECK(ok, "legacy 6789 got v=%d st=%d local=%d", int(lr.verdict), int(lr.stage), lr.local);
        rec_old("legacy_pos400000_6789", lr, 6789u, 400005u, 0);
    }

    // ---- B. lengths 0/65535/65536/65537/409600 + partial chunks ----
    const uint32_t lens[5] = {0u, 65535u, 65536u, 65537u, 409600u};
    for (uint32_t L : lens) {
        StreamFx a = simple_stream(L, 21), b = simple_stream(L, 21);
        TapeCtx ca, cb;
        Witness wa = row_witness(a, 0, 0, 0, 7, ca);
        Witness wb = row_witness(b, 0, 0, 0, 7, cb);
        HResult hr = d309::compare_witness(wa, wb, 0);
        char name[64];
        std::snprintf(name, sizeof(name), "len_%u_equal", L);
        expect_h(name, hr, HVerdict::Equal, nullptr, -1, -1);
        const uint32_t chunks = (L + d309::kChunkWords - 1u) / d309::kChunkWords;
        const uint32_t win_lo = L > d309::kRingCapacity ? L - d309::kRingCapacity : 0u;
        const uint32_t ring_exp = L > win_lo ? L - win_lo : 0u;
        CHECK(hr.words == L && hr.fetch_calls == 2ull * chunks &&
              hr.fetch_words == 2ull * L && hr.ring_checks == ring_exp,
              "d309 len %u cost words=%llu calls=%llu bytes=%llu rings=%llu", L,
              (unsigned long long)hr.words, (unsigned long long)hr.fetch_calls,
              (unsigned long long)hr.fetch_words, (unsigned long long)hr.ring_checks);
        {
            char cname[64];
            std::snprintf(cname, sizeof(cname), "len_%u_cost", L);
            rec_info(cname, hr.words, hr.fetch_calls, hr.fetch_words);
        }
        if (L > 0) {
            StreamFx m = simple_stream(L, 21);
            m.flip_pos = int(L - 1u); m.build_ring();
            TapeCtx cm;
            Witness wm = row_witness(m, 0, 0, 0, 7, cm);
            cm.flip_pos = int(L - 1u);
            HResult hf = d309::compare_witness(wa, wm, 0);
            std::snprintf(name, sizeof(name), "len_%u_flip_last", L);
            expect_h(name, hf, HVerdict::Mismatch, "history", 0, int(5u + L - 1u));
            CHECK(hf.fetch_calls == 2ull * chunks, "len flip calls");
            StreamFx f0 = simple_stream(L, 21);
            f0.flip_pos = 0; f0.build_ring();
            TapeCtx cf;
            Witness w0 = row_witness(f0, 0, 0, 0, 7, cf);
            cf.flip_pos = 0;
            if (L > d309::kRingCapacity)
                CHECK(f0.ring_words == a.ring_words, "len %u flip0 same ring after wrap", L);
            HResult h0 = d309::compare_witness(wa, w0, 0);
            std::snprintf(name, sizeof(name), "len_%u_flip_first", L);
            expect_h(name, h0, HVerdict::Mismatch, "history", 0, 5);
        }
    }
    // partial chunk explicit: 65535 last chunk 1023, 65537 last chunk 1
    {
        StreamFx a = simple_stream(65535u, 22), b = simple_stream(65535u, 22);
        b.flip_pos = 65534; b.build_ring();
        TapeCtx ca, cb;
        Witness wab = row_witness(a,0,0,0,7,ca), wbb = row_witness(b,0,0,0,7,cb);
        cb.flip_pos = 65534;
        HResult hr = d309::compare_witness(wab, wbb, 0);
        expect_h("partial_chunk_65535_last", hr, HVerdict::Mismatch, "history", 0, 65539);
        CHECK(hr.fetch_calls == 2u * 64u, "partial 65535 calls=%llu",
              (unsigned long long)hr.fetch_calls);
        rec_info("partial_chunk_65535_cost", hr.fetch_calls, hr.fetch_words, hr.words);
    }
    {
        StreamFx a = simple_stream(65537u, 23), b = simple_stream(65537u, 23);
        b.flip_pos = 65536; b.build_ring();
        CHECK(a.ring_words != b.ring_words, "65537 last-token flip in ring");
        TapeCtx ca, cb;
        Witness wab = row_witness(a,0,0,0,7,ca), wbb = row_witness(b,0,0,0,7,cb);
        cb.flip_pos = 65536;
        HResult hr = d309::compare_witness(wab, wbb, 0);
        expect_h("partial_chunk_65537_last", hr, HVerdict::Mismatch, "history", 0, 65541);
        CHECK(hr.fetch_calls == 2u * 65u, "partial 65537 calls=%llu",
              (unsigned long long)hr.fetch_calls);
        rec_info("partial_chunk_65537_cost", hr.fetch_calls, hr.fetch_words, hr.words);
    }
    {
        StreamFx a = simple_stream(409600u, 24), b = simple_stream(409600u, 24);
        b.flip_pos = 1024; b.build_ring();
        TapeCtx ca, cb;
        Witness wab = row_witness(a,0,0,0,7,ca), wbb = row_witness(b,0,0,0,7,cb);
        cb.flip_pos = 1024;
        HResult hr = d309::compare_witness(wab, wbb, 0);
        expect_h("chunk_boundary_409600_1024", hr, HVerdict::Mismatch, "history", 0, 1029);
    }

    // ---- C. first mismatch at 0/100/400000/last on 409600 ----
    {
        const uint32_t pts[4] = {0u, 100u, 400000u, 409599u};
        const char *names[4] = {"orig409600_flip0", "orig409600_flip100",
                                "orig409600_flip400000", "orig409600_flip_last"};
        for (int i = 0; i < 4; ++i) {
            StreamFx a = simple_stream(409600u, 31 + uint64_t(i));
            StreamFx b = simple_stream(409600u, 31 + uint64_t(i));
            b.flip_pos = int(pts[i]); b.build_ring();
            TapeCtx ca, cb;
            Witness wab = row_witness(a,0,0,0,7,ca), wbb = row_witness(b,0,0,0,7,cb);
            cb.flip_pos = int(pts[i]);
            HResult hr = d309::compare_witness(wab, wbb, 0);
            expect_h(names[i], hr, HVerdict::Mismatch, "history", 0, int(5u + pts[i]));
        }
    }

    // ---- D. unknown/stale/request/reuse/append/ring controls ----
    {
        StreamFx s; s.tag = 41; s.base_end = 4096; s.begin = 0; s.scope = 0x6001;
        s.outputs.assign(16, 0); for (uint32_t k=0;k<16;++k) s.outputs[k]=tape_word(41, 4096+k);
        s.build_ring();
        TapeCtx ca, cb;
        Witness wa = row_witness(s, 1, 3, 2, 7, ca);
        Witness wb = row_witness(s, 1, 3, 2, 7, cb);
        HResult eq = d309::compare_witness(wa, wb, 3);
        CHECK(eq.verdict == HVerdict::Equal && eq.words == 4097, "d309 base row equal");
        // unknown/stale observer
        { Witness x = wa; x.present = false; expect_h("unknown_missing_observer",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 0); }
        { Witness x = wa; x.fresh = false; expect_h("unknown_stale_observer",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 2); }
        { Witness x = wa; x.cancelled = true; expect_h("unknown_cancelled_observer",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 2); }
        { Witness x = wa; x.row_ordinal = 4; expect_h("unknown_ordinal_stale",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 0); }
        { HResult r = d309::compare_witness(wa, wb, 4); expect_h("unknown_expected_ordinal",
            r, HVerdict::Unknown, "observer", 4, 0); }
        { Witness x = wa; x.emitted ^= 1u; expect_h("unknown_emitted_diff",
            d309::compare_witness(wa, x, 3), HVerdict::Unknown, "observer", 3, 1); }
        { Witness x = wa; x.ring.chain_state = 0; expect_h("unknown_chain_off",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 4); }
        { Witness x = wa; x.ring.chain_state = 2; expect_h("unknown_chain_origin",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 4); }
        { Witness x = wa; x.src.fetch = nullptr; expect_h("unknown_missing_source",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 5); }
        { Witness x = wa; x.len ^= 1u; expect_h("unknown_len_header_mismatch",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 5); }
        { Witness x = wa; x.ring.storage_len = 0; expect_h("unknown_empty_ring",
            d309::compare_witness(x, wb, 3), HVerdict::Unknown, "observer", 3, 6); }
        // short fetch / overshoot
        {
            TapeCtx cShort = cb; cShort.readable = 2003u;
            Witness x = wb; x.src.ctx = &cShort;
            HResult r = d309::compare_witness(wa, x, 3);
            expect_h("unknown_short_source", r, HVerdict::Unknown, "history", 3, 5 + 2003);
        }
        {
            TapeCtx cOver = cb; cOver.overshoot = true;
            Witness x = wb; x.src.ctx = &cOver;
            expect_h("unknown_overshoot_source", d309::compare_witness(wa, x, 3),
                     HVerdict::Unknown, "history", 3, 5);
        }
        // request fields
        const uint32_t rfields[5] = {0u, 2u, 3u, 6u, 10u};
        const char *rnames[5] = {"request_scope_lo", "request_target", "request_id",
                                 "request_cut2", "request_cut6"};
        for (int i = 0; i < 5; ++i) {
            Witness x = wa;
            if (rfields[i] == 0) x.req.scope ^= 1ULL;
            else if (rfields[i] == 2) x.req.target ^= 128u;
            else if (rfields[i] == 3) x.req.id = 7u;
            else x.req.cuts[rfields[i] - 4u] ^= 128u;
            HResult r = d309::compare_witness(wa, x, 3);
            expect_h(rnames[i], r, HVerdict::Mismatch, "request", 3, int(rfields[i]));
        }
        { Witness x = wa; x.req.scope ^= (1ULL << 32);
          expect_h("request_scope_hi", d309::compare_witness(wa, x, 3),
                   HVerdict::Mismatch, "request", 3, 1); }
        // reuse fields
        { Witness x = wa; x.reuse.reused_tokens += 128;
          expect_h("reuse_tokens", d309::compare_witness(wa, x, 3),
                   HVerdict::Mismatch, "reuse", 3, 0); }
        { StreamFx s2 = s; s2.pages.resize(1); s2.pages[0] = 9;
          TapeCtx c2; Witness w2 = row_witness(s2, 1, 3, 2, 7, c2);
          expect_h("reuse_pages_count", d309::compare_witness(wa, w2, 3),
                   HVerdict::Mismatch, "reuse", 3, 1); }
        { Witness x = wa; x.reuse.prefix_start ^= 128u;
          expect_h("reuse_prefix_start", d309::compare_witness(wa, x, 3),
                   HVerdict::Mismatch, "reuse", 3, 2); }
        { Witness x = wa; x.reuse.prefix_end ^= 128u;
          expect_h("reuse_prefix_end", d309::compare_witness(wa, x, 3),
                   HVerdict::Mismatch, "reuse", 3, 3); }
        // reuse pages exact chunked (restored 409600 pages=3200, mutate idx 2559)
        {
            StreamFx p; p.tag = 42; p.base_end = 409600; p.reused_tokens = 409600;
            p.prefix_start = 409600; p.req_id = 3; p.req_target = 409600;
            p.begin = 409600 - 32768; p.pages.resize(3200);
            for (uint32_t k = 0; k < 3200; ++k) p.pages[k] = 1000u + k;
            p.build_ring();
            TapeCtx c1, c2;
            Witness p1 = row_witness(p, 0, 0, 0, 7, c1);
            Witness p2 = row_witness(p, 0, 0, 0, 7, c2);
            HResult eqp = d309::compare_witness(p1, p2, 0);
            CHECK(eqp.verdict == HVerdict::Equal && eqp.page_words == 3200 &&
                  eqp.words == 409600, "d309 restored409600 equal");
            Witness p3 = p2; p3.reuse.page_ids = nullptr;
            expect_h("reuse_missing_pages", d309::compare_witness(p1, p3, 0),
                     HVerdict::Unknown, "reuse", 0, 4);
            StreamFx pdup = p; pdup.pages[2559] ^= 1u;
            TapeCtx c3; Witness p4 = row_witness(pdup, 0, 0, 0, 7, c3);
            HResult rp = d309::compare_witness(p1, p4, 0);
            expect_h("reuse_page_id_diff", rp, HVerdict::Mismatch, "reuse_pages", 0, 2559);
            CHECK(rp.page_words == 2048u, "reuse page chunk stop=%llu",
                  (unsigned long long)rp.page_words);
        }
        // append descriptor/token + header
        {
            // same original [0,4097), split 4096+1 vs 4095+2 -> begin mismatch
            StreamFx f = s;
            f.base_end = 4095;
            f.outputs = {tape_word(41, 4095), tape_word(41, 4096)};
            f.build_ring();
            TapeCtx cf;
            Witness wf = row_witness(f, 2, 3, 2, 7, cf);
            HResult r = d309::compare_witness(wa, wf, 3);
            expect_h("append_begin_split", r, HVerdict::Mismatch, "append", 3, 0);
        }
        { Witness x = wa; x.append.begin = 4098; // structural break
          expect_h("unknown_append_inconsistent", d309::compare_witness(wa, x, 3),
                   HVerdict::Unknown, "append", 3, 2); }
        { Witness x = wa; x.ring.ring_begin ^= 128u;
          expect_h("header_begin", d309::compare_witness(wa, x, 3),
                   HVerdict::Mismatch, "history", 3, 1); }
        { Witness x = wa; x.ring.chain_owner ^= (1ULL << 32);
          expect_h("header_owner_hi", d309::compare_witness(wa, x, 3),
                   HVerdict::Mismatch, "history", 3, 4); }
        // stale append tape vs source
        {
            TapeCtx cstale;
            Witness x = row_witness(s, 1, 3, 2, 7, cstale);
            uint32_t bad[16];
            std::copy_n(s.outputs.begin(), 16, bad);
            bad[0] ^= 1u;
            x.append.tokens = bad; x.ring.appended = bad;
            expect_h("unknown_stale_append_tape", d309::compare_witness(wa, x, 3),
                     HVerdict::Unknown, "append", 3, 2);
        }
        // stale ring snapshot at visible slot
        {
            StreamFx big = simple_stream(409600u, 51);
            StreamFx big2 = simple_stream(409600u, 51);
            big2.ring_words[400000u % d309::kRingCapacity] ^= 1u;
            TapeCtx c1, c2;
            Witness w1 = row_witness(big, 0, 0, 0, 7, c1);
            Witness w2 = row_witness(big2, 0, 0, 0, 7, c2);
            HResult r = d309::compare_witness(w1, w2, 0);
            expect_h("stale_ring_snapshot", r, HVerdict::Mismatch, "ring", 0, 400005);
            // ring missing slot deep in visible window -> UNKNOWN ring
            Witness w3 = w1; w3.ring.storage_len = 1000u;
            expect_h("unknown_ring_missing_slot", d309::compare_witness(w1, w3, 0),
                     HVerdict::Unknown, "ring", 0, 344069);
        }
    }

    // ---- E. fork/cancel ----
    {
        StreamFx base; base.tag = 61; base.base_end = 256; base.begin = 0;
        base.outputs.assign(8, 0);
        for (uint32_t k = 0; k < 8; ++k) base.outputs[k] = tape_word(61, 256 + k);
        base.build_ring();
        TapeCtx ca, cb;
        Witness wa = row_witness(base, 1, 0, 0, 7, ca);
        Witness wb = row_witness(base, 1, 0, 0, 7, cb);
        expect_h("fork_append_equal", d309::compare_witness(wa, wb, 0),
                 HVerdict::Equal, nullptr, -1, -1);
        CHECK(wa.len == 257, "fork len %u", wa.len);
        StreamFx br = base; br.outputs[0] ^= 1u;
        TapeCtx cc;
        Witness wc = row_witness(br, 1, 0, 0, 7, cc);
        expect_h("fork_append_first_diff", d309::compare_witness(wa, wc, 0),
                 HVerdict::Mismatch, "history", 0, 261);
        StreamFx br8 = base; br8.outputs[7] ^= 1u;
        TapeCtx c8a, c8b;
        Witness w8a = row_witness(base, 8, 0, 0, 7, c8a);
        Witness w8b = row_witness(br8, 8, 0, 0, 7, c8b);
        expect_h("fork_append_last_diff", d309::compare_witness(w8a, w8b, 0),
                 HVerdict::Mismatch, "history", 0, int(5u + 256u + 7u));
        { Witness x = wa; x.req.id = 9u;
          expect_h("fork_request_diff", d309::compare_witness(wa, x, 0),
                   HVerdict::Mismatch, "request", 0, 3); }
        { Witness x = wa; x.cancelled = true;
          expect_h("fork_cancel_unknown", d309::compare_witness(wa, x, 0),
                   HVerdict::Unknown, "observer", 0, 2); }
        // cancelled branch dropped append: same len? handle via drop with shorter end
        {
            TapeCtx cz;
            Witness wz = row_witness(base, 0, 0, 0, 7, cz); // no appended output
            HResult r = d309::compare_witness(wa, wz, 0);
            // header end differs (257 vs 256) reported as append count mismatch first
            expect_h("fork_cancel_dropped_append", r, HVerdict::Mismatch, "append", 0, 1);
        }
    }

    // ---- F. real extracted reserve/pin/restore + fork/cancel ----
    {
        constexpr uint32_t L = 33024u; // 258 pages, tail 32768 (begin=256)
        constexpr uint64_t kScope = 0xAA01ULL;
        HostEngine he(0, 0xD3090001ULL);
        SeqState prod;
        make_seq(prod, 21, 0, 3, SampleParams{});
        prod.prefix.scope = kScope;
        prod.history.chain_owner = kScope;
        for (uint32_t p = 0; p < L; ++p) prod.history.append(tape_word(71, p), false, true);
        prod.processed = L;
        for (uint32_t p = 0; p < 258u; ++p) prod.pages[p] = 10u + p;
        const uint32_t id = reserve_prefix(he.e, prod);
        CHECK(id < kNoPrefix, "d309 reserve id=%u", id);
        pin_prefix(he.e, prod, id);
        const PrefixCheckpoint &cp = he.e.prefixes[id];
        CHECK(cp.hist_valid == 1 && cp.hist_end == L && cp.hist_owner == prod.prefix.scope.persistent(),
              "d309 cp hist valid=%u end=%u", unsigned(cp.hist_valid), cp.hist_end);
        SlotMeta sm{};
        sm.seq_id = 22; sm.kind = 1; sm.pos = L; sm.token_count = 1;
        sm.prefix.scope = prod.prefix.scope.persistent();
        sm.prefix.target = L; sm.prefix.id = id;
        for (uint32_t c = 0; c < 7; ++c) sm.prefix.cuts[c] = 0;
        auto restore_one = [&](SeqState &s) {
            make_seq(s, 22, 1, 4, SampleParams{});
            hm_engine_status_t st = restore_prefix(he.e, s, sm);
            CHECK(st == HM_ENGINE_OK, "d309 restore st=%d", int(st));
            CHECK(s.history.begin == 256u && s.history.end == L &&
                  s.history.chain_state == 1u && s.prefix_start == L &&
                  s.prefix.scope.persistent() == sm.prefix.scope,
                  "d309 restored state begin=%u end=%u chain=%u start=%u",
                  s.history.begin, s.history.end, unsigned(s.history.chain_state), s.prefix_start);
        };
        SeqState s1, s2;
        restore_one(s1); restore_one(s2);
        std::vector<uint32_t> ring1(s1.history.tokens.begin(), s1.history.tokens.end());
        std::vector<uint32_t> ring2(s2.history.tokens.begin(), s2.history.tokens.end());
        CHECK(ring1 == ring2 && ring1.size() == s1.history.tokens.size(), "d309 restore rings equal");
        auto seq_witness = [&](const SeqState &s, const std::vector<uint32_t> &ring,
                               const std::vector<uint32_t> &outputs, uint32_t app_prefix,
                               TapeCtx &ctx, bool present = true, bool fresh = true,
                               bool cancelled = false) {
            ctx = TapeCtx{};
            ctx.tag = 71; ctx.len = s.history.end; ctx.readable = ctx.len;
            ctx.base_len = L; ctx.app = outputs.empty() ? nullptr : outputs.data();
            ctx.app_count = app_prefix;
            d309::CaptureInput in;
            in.row_ordinal = 0; in.emitted = uint32_t(app_prefix); in.seq_id = s.seq_id;
            in.scope = sm.prefix.scope; in.target = sm.prefix.target; in.id = sm.prefix.id;
            in.cuts = sm.prefix.cuts.data();
            in.reused_tokens = sm.pos;
            in.reused_pages = uint32_t(cp.pages.size());
            in.prefix_start = s.prefix_start; in.prefix_end = s.prefix_end;
            in.page_ids = s.pages.data();
            in.append_begin = L; in.append_count = app_prefix;
            in.append_tokens = outputs.empty() ? nullptr : outputs.data();
            in.base_ring = ring.empty() ? nullptr : ring.data();
            in.ring_storage_len = uint32_t(ring.size());
            in.ring_capacity = d309::kRingCapacity; in.base_end = L;
            in.ring_begin = s.history.begin; in.ring_end = s.history.end;
            in.ring_append_count = app_prefix;
            in.ring_appended = in.append_tokens;
            in.chain_state = s.history.chain_state;
            in.chain_owner = s.history.chain_owner;
            d309::OriginalSource src{&ctx, &tape_fetch};
            return d309::capture_witness(in, src, s.history.end, present, fresh, cancelled);
        };
        {
            std::vector<uint32_t> no_out;
            TapeCtx c1, c2;
            Witness w1 = seq_witness(s1, ring1, no_out, 0, c1);
            Witness w2 = seq_witness(s2, ring2, no_out, 0, c2);
            HResult r = d309::compare_witness(w1, w2, 0);
            expect_h("restored33024_equal", r, HVerdict::Equal, nullptr, -1, -1);
            CHECK(r.words == L && r.page_words == 258u && r.fetch_calls == 2u * 33u &&
                  r.ring_checks == 32768u, "restored cost w=%llu pw=%llu fc=%llu rc=%llu",
                  (unsigned long long)r.words, (unsigned long long)r.page_words,
                  (unsigned long long)r.fetch_calls, (unsigned long long)r.ring_checks);
            rec_info("restored33024_cost", r.words, r.fetch_calls, r.page_words);
            // same ring (tail 256..), different original at pos100 (before begin=256)
            TapeCtx cf; cf = c2;
            Witness wf = w2; wf.src.ctx = &cf; cf.flip_pos = 100;
            HResult rf = d309::compare_witness(w1, wf, 0);
            expect_h("restored33024_pos100_same_ring", rf, HVerdict::Mismatch,
                     "history", 0, 105);
            CHECK(ring1 == ring2, "restore original flip@100 keeps ring identical");
            // same ring/different original at pos256 (tail start, ring visible)
            TapeCtx cf2; cf2 = c2; cf2.flip_pos = 256;
            Witness wf2 = w2; wf2.src.ctx = &cf2;
            expect_h("restored33024_pos256", d309::compare_witness(w1, wf2, 0),
                     HVerdict::Mismatch, "history", 0, 261);
            // request/reuse/page/header mutations on real witness
            { Witness x = w1; x.req.id ^= 1u;
              expect_h("restored_request_id", d309::compare_witness(w1, x, 0),
                       HVerdict::Mismatch, "request", 0, 3); }
            { Witness x = w1; x.req.target ^= 128u;
              expect_h("restored_request_target", d309::compare_witness(w1, x, 0),
                       HVerdict::Mismatch, "request", 0, 2); }
            { Witness x = w1; x.reuse.reused_tokens ^= 128u;
              expect_h("restored_reuse_tokens", d309::compare_witness(w1, x, 0),
                       HVerdict::Mismatch, "reuse", 0, 0); }
            { Witness x = w1; x.ring.chain_owner ^= 1ULL;
              expect_h("restored_header_owner", d309::compare_witness(w1, x, 0),
                       HVerdict::Mismatch, "history", 0, 3); }
            // page id mutation on real restored s.pages
            std::vector<uint32_t> badpages(s1.pages.begin(), s1.pages.begin() + 258);
            badpages[200] ^= 1u;
            SeqState sx = s1;
            for (uint32_t p = 0; p < 258; ++p) sx.pages[p] = badpages[p];
            TapeCtx cx;
            Witness wx = seq_witness(sx, ring1, no_out, 0, cx);
            // note page_ids points sx.pages; sx still alive here
            expect_h("restored_page_id", d309::compare_witness(w1, wx, 0),
                     HVerdict::Mismatch, "reuse_pages", 0, 200);
            // fork: append same vs diverging output at pos L
            std::vector<uint32_t> oa = {tape_word(71, L)};
            std::vector<uint32_t> ob = {tape_word(71, L) ^ 1u};
            s1.history.append(oa[0], false, true);
            s2.history.append(ob[0], false, true);
            TapeCtx cfa, cfb;
            Witness wfa = seq_witness(s1, ring1, oa, 1, cfa);
            Witness wfb = seq_witness(s2, ring2, ob, 1, cfb);
            expect_h("restored_fork_output_diff", d309::compare_witness(wfa, wfb, 0),
                     HVerdict::Mismatch, "history", 0, int(5u + L));
            SeqState s3;
            restore_one(s3);
            std::vector<uint32_t> ring3(s3.history.tokens.begin(), s3.history.tokens.end());
            s3.history.append(oa[0], false, true);
            TapeCtx cfs;
            Witness wfs = seq_witness(s3, ring3, oa, 1, cfs);
            expect_h("restored_fork_equal_output", d309::compare_witness(wfa, wfs, 0),
                     HVerdict::Equal, nullptr, -1, -1);
            CHECK(wfa.len == L + 1u && wfs.len == L + 1u, "fork len %u %u", wfa.len, wfs.len);
            // cancel: restored s4 marked cancelled/stale at capture
            SeqState s4;
            restore_one(s4);
            std::vector<uint32_t> ring4(s4.history.tokens.begin(), s4.history.tokens.end());
            TapeCtx cfc;
            Witness wfc = seq_witness(s4, ring4, no_out, 0, cfc, true, false, true);
            expect_h("restored_cancel_observer", d309::compare_witness(w1, wfc, 0),
                     HVerdict::Unknown, "observer", 0, 2);
        }
    }

    // ---- G. 72-decision / 8-unique-stream burst + cost ----
    {
        constexpr uint32_t RBASE = 409600u;
        constexpr uint32_t NSTREAM = 8u, NROW = 9u;
        const uint32_t reuse_len[NSTREAM] = {0u, 32768u, 33024u, 65536u,
                                             131072u, 262144u, 409600u, 98304u};
        std::array<StreamFx, NSTREAM> st;
        for (uint32_t i = 0; i < NSTREAM; ++i) {
            auto &s = st[i];
            s.tag = 100u + i;
            s.base_end = RBASE;
            s.scope = 0xB000ULL + i;
            s.outputs.resize(NROW);
            for (uint32_t k = 0; k < NROW; ++k)
                s.outputs[k] = tape_word(s.tag, RBASE + k) ^ (k + 3u);
            if (reuse_len[i] == 0u) {
                s.req_id = d309::kNoU32; s.req_target = 0; s.reused_tokens = 0;
                s.prefix_start = 0; s.prefix_end = 0; s.begin = 0; s.pages.clear();
            } else {
                s.req_id = i; s.req_target = reuse_len[i];
                s.reused_tokens = reuse_len[i];
                s.prefix_start = reuse_len[i];
                s.prefix_end = 0;
                s.begin = reuse_len[i] - std::min(32768u, reuse_len[i]);
                s.pages.resize(reuse_len[i] / 128u);
                for (uint32_t p = 0; p < s.pages.size(); ++p)
                    s.pages[p] = 1000u * (i + 1u) + p;
            }
            s.build_ring();
        }
        std::vector<TapeCtx> ctxA(72), ctxB(72);
        std::vector<Witness> wA(72), wB(72);
        d294::IntArm armA, armB;
        armA.step_id = armB.step_id = 1;
        armA.step_seq = armB.step_seq = 1;
        armA.run = armB.run = 0xD309B;
        armA.committed = armB.committed = 72;
        armA.finished = armB.finished = 0;
        armA.refused = armB.refused = 0;
        armA.status = armB.status = 0;
        uint64_t old_mat_bytes_arm = 0, new_ring_bytes_arm = 0, new_pages_bytes_arm = 0;
        uint64_t new_outputs_bytes_arm = 0;
        for (uint32_t i = 0; i < NSTREAM; ++i) {
            new_ring_bytes_arm += uint64_t(st[i].ring_words.size()) * 4u;
            new_pages_bytes_arm += uint64_t(st[i].pages.size()) * 4u;
            new_outputs_bytes_arm += uint64_t(st[i].outputs.size()) * 4u;
            for (uint32_t j = 0; j < NROW; ++j) {
                const uint32_t row = i * NROW + j;
                wA[row] = row_witness(st[i], j, row, j, 7u + i, ctxA[row]);
                wB[row] = row_witness(st[i], j, row, j, 7u + i, ctxB[row]);
                old_mat_bytes_arm += uint64_t(RBASE + j) * 4u;
                d294::IntArm aa = int_arm_from_witness(wA[row], j, 7u + i,
                                                      0xD309B000ULL + i);
                d294::IntArm bb = int_arm_from_witness(wB[row], j, 7u + i,
                                                      0xD309B000ULL + i);
                armA.rows.push_back(aa.rows[0]);
                armB.rows.push_back(bb.rows[0]);
            }
        }
        uint64_t t0 = pnow_ns();
        uint64_t hwords = 0, hpages = 0, hcalls = 0, hfetch = 0, hrings = 0;
        bool all_eq = true;
        for (uint32_t row = 0; row < 72u; ++row) {
            HResult hr = d309::compare_witness(wA[row], wB[row], row);
            all_eq &= (hr.verdict == HVerdict::Equal);
            hwords += hr.words; hpages += hr.page_words; hcalls += hr.fetch_calls;
            hfetch += hr.fetch_words; hrings += hr.ring_checks;
        }
        uint64_t t_hist = pnow_ns() - t0;
        CHECK(all_eq, "d309 burst72 history loop equal");
        const uint64_t exp_words = uint64_t(NSTREAM) * (NROW * RBASE + (NROW * (NROW - 1u)) / 2u);
        CHECK(hwords == exp_words, "burst72 words=%llu exp=%llu", (unsigned long long)hwords,
              (unsigned long long)exp_words);
        bind_d309_burst_frame(armA);
        bind_d309_burst_frame(armB);
        uint64_t t1 = pnow_ns();
        d294::IResult ri = d294::compare_integrated_stream(armA, armB, wA, wB);
        uint64_t t_int = pnow_ns() - t1;
        CHECK(ri.verdict == d289::Verdict::Equal, "burst72 integrated stream equal");
        CHECK(ri.words == 72ULL * 129280ULL, "burst72 logits words=%llu",
              (unsigned long long)ri.words);
        rec_old("burst72_equal", ri, hwords, hcalls, t_int);
        rec_info("burst72_words", hwords, hpages, hcalls);
        rec_info("burst72_fetch", hcalls, hfetch, hrings);
        rec_info("burst72_time", t_hist, t_int, hpages);
        rec_info("burst72_mem_old", old_mat_bytes_arm, 0, 0);
        const uint64_t new_meta = uint64_t(72) * sizeof(Witness) + new_ring_bytes_arm +
                                  new_pages_bytes_arm + new_outputs_bytes_arm +
                                  d309::fixed_workspace_bytes();
        rec_info("burst72_mem_new", new_meta, new_ring_bytes_arm, new_pages_bytes_arm);
        rec_info("burst72_struct", sizeof(Witness), sizeof(TapeCtx), sizeof(d294::IntRow));

        // first mismatch coordinates across the burst
        struct Mut { const char *name; uint32_t stream, pos; uint32_t exp_ord, exp_local; };
        const Mut muts[4] = {
            {"burst_flip0", 2u, 0u, 18u, 5u},
            {"burst_flip100", 0u, 100u, 0u, 105u},
            {"burst_flip400000", 4u, 400000u, 36u, 400005u},
            {"burst_flip_last", 7u, 409599u, 63u, 409604u},
        };
        for (const auto &m : muts) {
            std::vector<Witness> wBm = wB;
            std::vector<TapeCtx> ctxM(72);
            for (uint32_t j = 0; j < NROW; ++j) {
                const uint32_t row = m.stream * NROW + j;
                wBm[row] = row_witness(st[m.stream], j, row, j, 7u + m.stream, ctxM[row]);
                ctxM[row].flip_pos = int(m.pos);
            }
            // only stream m.stream rows use ctxM; other rows use original ctxB -> copy ctx pointers
            for (uint32_t row = 0; row < 72u; ++row) {
                if (row / NROW != m.stream) wBm[row].src.ctx = &ctxB[row];
            }
            d294::IResult r = d294::compare_integrated_stream(armA, armB, wA, wBm);
            bool ok = r.verdict == d289::Verdict::Mismatch && r.stage == d294::IStage::State &&
                      r.sub && std::string(r.sub) == "history" &&
                      r.ordinal == int(m.exp_ord) && r.local == int(m.exp_local);
            CHECK(ok, "D309 %s exp %u/%u got %d/%s/%d/%d", m.name, m.exp_ord, m.exp_local,
                  int(r.verdict), r.sub ? r.sub : "-", r.ordinal, r.local);
            rec_old(m.name, r, m.pos, 5u + m.pos, 6789u);
        }
        // last row (ordinal 71) last appended token: pos = 409600 + 7 = 409607, local 409612
        {
            std::vector<Witness> wBm = wB;
            std::vector<TapeCtx> ctxM(1);
            wBm[71] = row_witness(st[7], 8, 71, 8, 14, ctxM[0]);
            ctxM[0].flip_pos = int(RBASE + 7u);
            d294::IResult r = d294::compare_integrated_stream(armA, armB, wA, wBm);
            bool ok = r.verdict == d289::Verdict::Mismatch && r.stage == d294::IStage::State &&
                      r.sub && std::string(r.sub) == "history" && r.ordinal == 71 &&
                      r.local == int(5u + RBASE + 7u);
            CHECK(ok, "burst71 appended last got %d/%s/%d/%d", int(r.verdict),
                  r.sub ? r.sub : "-", r.ordinal, r.local);
            rec_old("burst_last_appended_row71", r, RBASE + 7u, 5u + RBASE + 7u, 409612u);
        }
        // stage priority: history before logits, ordered_inputs before history
        {
            std::vector<Witness> wBm = wB;
            std::vector<TapeCtx> ctxM(1);
            wBm[0] = row_witness(st[0], 0, 0, 0, 7, ctxM[0]);
            ctxM[0].flip_pos = 100;
            d294::IntArm armC = armB;
            armC.rows[0].lgen = std::make_shared<d294::LogitGen>(*armB.rows[0].lgen);
            armC.rows[0].lgen->mut_rank = 2; armC.rows[0].lgen->mut_local = 43071;
            armC.rows[0].lgen->mut_xor = 1;
            d294::IResult r = d294::compare_integrated_stream(armA, armC, wA, wBm);
            bool ok = r.verdict == d289::Verdict::Mismatch && r.stage == d294::IStage::State &&
                      r.sub && std::string(r.sub) == "history" && r.ordinal == 0 && r.local == 105;
            CHECK(ok, "stage history before logits got %d/%d/%s/%d/%d", int(r.verdict),
                  int(r.stage), r.sub ? r.sub : "-", r.ordinal, r.local);
            rec_old("stage_history_before_logits", r, 0, 0, 0);
        }
        {
            std::vector<Witness> wBm = wB;
            std::vector<TapeCtx> ctxM(1);
            wBm[0] = row_witness(st[0], 0, 0, 0, 7, ctxM[0]);
            ctxM[0].flip_pos = 100;
            d294::IntArm armC = armB;
            armC.rows[0].meta.abs_pos ^= 1u;
            d294::IResult r = d294::compare_integrated_stream(armA, armC, wA, wBm);
            bool ok = r.verdict == d289::Verdict::Mismatch && r.stage == d294::IStage::State &&
                      r.sub && std::string(r.sub) == "ordered_inputs" &&
                      r.ordinal == 0 && r.local == 1;
            CHECK(ok, "stage ordered_inputs before history got %d/%s/%d/%d", int(r.verdict),
                  r.sub ? r.sub : "-", r.ordinal, r.local);
            rec_old("stage_ordered_inputs_before_history", r, 0, 0, 0);
        }
    }

    const uint64_t elapsed = pnow_ns() - t_start;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    Rec tot; tot.name = "d309_total"; tot.verdict = "INFO"; tot.stage = "none"; tot.sub = "-";
    tot.n1 = elapsed; tot.n2 = uint64_t(ru.ru_maxrss); tot.n3 = uint64_t(g_checks);
    g_rec.push_back(tot);
    FILE *jf = std::fopen((outdir + "/d309_results.jsonl").c_str(), "w");
    if (!jf) return;
    for (const auto &o : g_rec)
        std::fprintf(jf, "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":\"%s\",\"sub\":\"%s\","
                         "\"ordinal\":%d,\"rank\":%d,\"local\":%d,\"words\":%llu,"
                         "\"n1\":%llu,\"n2\":%llu,\"n3\":%llu}\n",
                     o.name.c_str(), o.verdict.c_str(), o.stage.c_str(), o.sub.c_str(),
                     o.ordinal, o.rank, o.local, (unsigned long long)o.words,
                     (unsigned long long)o.n1, (unsigned long long)o.n2,
                     (unsigned long long)o.n3);
    std::fclose(jf);
    FILE *sf = std::fopen((outdir + "/d309_summary.txt").c_str(), "w");
    if (!sf) return;
    std::fprintf(sf, "D309 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu\n",
                 g_rec.size(), g_checks, g_failed, (unsigned long long)elapsed,
                 (unsigned long long)ru.ru_maxrss);
    std::fclose(sf);
    std::printf("D309 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu\n",
                g_rec.size(), g_checks, g_failed, (unsigned long long)elapsed,
                (unsigned long long)ru.ru_maxrss);
}

} // namespace d309t

#endif
