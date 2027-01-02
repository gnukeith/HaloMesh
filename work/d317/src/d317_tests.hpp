#ifndef D317_TESTS_HPP
#define D317_TESTS_HPP
// D317: multi-frame ordinal join over synthetic cold 166 / warm 121 replays.
// Synthetic fixtures stay in memory; outputs contain only aggregate verdicts,
// coordinates, counts and sizes (no raw scores/tokens/histories/frames).

#include "d317_join.hpp"

#include <random>
#include <sys/resource.h>

namespace d317 {

struct OutRec {
    std::string name, verdict, stage, sub;
    int ordinal = -1, rank = -1, local = -1;
    uint64_t words = 0, n1 = 0, n2 = 0, n3 = 0;
};
static std::vector<OutRec> g_out;
static std::string g_outdir;
static uint32_t g_max_frame_bytes = 0, g_max_frame_rows = 0, g_max_legal_rows = 0;
static uint64_t g_frames_built = 0;
static const char *vname(Verdict v) { return d289::verdict_name(v); }

static void record(const char *name, const JResult &r, uint64_t n1 = 0, uint64_t n2 = 0,
                   uint64_t n3 = 0) {
    OutRec o;
    o.name = name;
    o.verdict = vname(r.verdict);
    o.stage = r.stage ? r.stage : "-";
    o.sub = r.sub ? r.sub : "-";
    o.ordinal = r.ordinal;
    o.rank = r.rank;
    o.local = r.local;
    o.words = r.words;
    o.n1 = n1;
    o.n2 = n2;
    o.n3 = n3;
    g_out.push_back(o);
}
static void record_info(const char *name, uint64_t n1, uint64_t n2, uint64_t n3) {
    OutRec o;
    o.name = name;
    o.verdict = "INFO";
    o.stage = "none";
    o.sub = "-";
    o.n1 = n1;
    o.n2 = n2;
    o.n3 = n3;
    g_out.push_back(o);
}
static uint64_t pnow_ns() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
static uint64_t clk_fixed(void *) { return 123456u; }

struct ReplaySpec {
    uint64_t run = 0x3170001ULL;
    uint32_t seq = 7;
    uint64_t gen = 3;
    uint32_t decisions = 166;
    uint32_t base_len = 0;
    uint32_t claimed_reuse = 0;
    uint64_t prefix_scope = 0;
    uint32_t prefix_start = 0, prefix_end = 0;
    int mut_ordinal = -1;
    int mut_rank = 2, mut_local = 43071;
    uint32_t mut_xor = 1;
    int hist_flip_pos = -1;
    int hist_trunc_ordinal = -1;
    uint32_t hist_trunc_len = 0;
    int eos_ordinal = -1;
    uint32_t eos_id = 1;
    uint32_t max_tokens = 4096;
    uint32_t cb_accepted = 1, cb_refused = 0, cb_suppressed = 0, cb_unattempted = 0;
    int cb_diff_ordinal = -1;
    uint32_t cb_diff_field = 0, cb_diff_val = 0;
    bool cb_diff_from = false;
    int rank_evidence_missing_ordinal = -1;
    int rank_evidence_missing_rank = 2;
    int missing_rank_record_ordinal = -1;
    int missing_rank_record_rank = 2;
    int missing_row_ordinal = -1;
    int duplicate_ordinal = -1;
    int duplicate_rank = 0;
    bool completion_present = true;
    int completion_missing_ordinal = -1;
    int completion_status_diff_ordinal = -1;
    uint32_t completion_status_diff = 1;
    bool permute_frames = false;
    bool permute_rows = false;
    uint32_t perm_seed = 1;
    int partition_style = 0;
    std::vector<uint32_t> explicit_frame_sizes;
    bool delay_rank2 = false;
    uint32_t delay_rank2_upto = 0;
};

static std::string render_join_frame(uint64_t run, uint32_t step_id, uint32_t step_seq,
                                     const std::vector<JRecord> &recs) {
    spec_telem::SpecTelemetry t;
    t.set_clock(&clk_fixed);
    CHECK(t.configure(true, run), "d317 frame configure");
    CHECK(t.enable_synthetic_decisions(), "d317 frame synthetic");
    t.begin_step_at(uint64_t(step_id) * 1000000ULL);
    t.begin_plan(8u);
    for (uint32_t i = 0; i < 8u; ++i)
        CHECK(t.add_stream(i, 8u, 9u, true, spec_telem::DraftSource::None, i + 1u),
              "d317 add_stream");
    for (uint32_t i = 0; i < 8u; ++i)
        CHECK(t.complete_plain(i, 9u, false, i + 1u), "d317 complete_plain");
    for (const auto &r : recs) {
        dec_cap::DecisionRecord d{};
        d.run = r.req.run;
        d.step_id = step_id;
        d.step_seq = step_seq;
        d.rank = r.rank;
        d.seq_id = r.req.seq;
        d.slot = 0u;
        d.engine_slot = 0u;
        d.alloc_gen = r.req.gen;
        d.emitted = r.ordinal;
        d.emitted_in_run = uint8_t(r.emitted_in_run);
        d.tier = 1u;
        d.prior_len = r.prior_len;
        d.prior_lo = 0x1111000000000000ULL ^ uint64_t(r.ordinal);
        d.prior_hi = 0x2222000000000000ULL ^ uint64_t(r.ordinal);
        d.abs_pos = r.abs_pos;
        d.in_token = r.in_token;
        d.kind = r.kind;
        d.row_flags = r.flags;
        d.mask = r.mask;
        d.row_index = r.row;
        d.rows = r.rows;
        d.slot_index = r.slot_index;
        d.nslots = 1u;
        d.token_offset = 0u;
        d.token_count = 1u;
        d.plan_flags = 1u;
        d.spec_cell = 0u;
        d.pages_used = 1u;
        d.page_last = 0u;
        d.pages_lo = 0u;
        d.pages_hi = 0u;
        d.prefix_scope = r.prefix_scope;
        d.prefix_target = 0u;
        d.prefix_id = 128u;
        d.prefix_start = r.prefix_start;
        d.prefix_end = r.prefix_end;
        for (uint32_t c = 0; c < dec_cap::kCuts; ++c) d.prefix_cuts[c] = 0u;
        d.prefix_digest_lo = 0u;
        d.prefix_digest_hi = 0u;
        d.temp_bits = 0u;
        d.top_p_bits = 0x3f800000u;
        d.top_k = 0u;
        d.max_tokens = r.max_tokens;
        d.eos_id = r.eos_id;
        d.sp_flags = 0u;
        d.draft_source = 0u;
        d.external_source = 0u;
        d.seed = 0u;
        for (uint32_t rk = 0; rk < 3u; ++rk) {
            d.pick.tok[rk] = 1000u + r.ordinal * 3u + rk;
            d.pick.score_bits[rk] = 0x3f000000u;
            d.pick.shard_chk[rk] = 0u;
        }
        d.pick.winner = r.out_token;
        d.pick.winner_rank = 0u;
        d.pick.ranks_present = 7u;
        d.out_token = r.out_token;
        d.event_flags = r.event_flags;
        d.eos_hit = r.eos_hit;
        d.pad1 = 0u;
        d.smp.origin = uint8_t(r.org);
        d.smp.path = uint8_t(r.path);
        d.smp.chosen_row = r.srow;
        d.smp.sampled = r.sres;
        d.smp.draw_id = r.draw;
        d.smp.draws = uint8_t(r.draws);
        d.smp.relation = uint8_t(r.rel);
        d.smp.accepted_before = uint16_t(r.acc);
        d.smp.flags = uint16_t(r.sflags);
        t.note_decision(d);
    }
    return finalize_to_string(t, 1u, 0, 2000000u);
}

static void overlay_sidecar(JRecord &dst, const JRecord &src) {
    dst.rank_evidence = src.rank_evidence;
    dst.reuse_known = src.reuse_known;
    dst.claimed_reuse = src.claimed_reuse;
    dst.input_count = src.input_count;
    dst.executed = src.executed;
    dst.cb_known = src.cb_known;
    dst.cb_accepted = src.cb_accepted;
    dst.cb_refused = src.cb_refused;
    dst.cb_suppressed = src.cb_suppressed;
    dst.cb_unattempted = src.cb_unattempted;
    dst.eos_known = src.eos_known;
    dst.finished = src.finished;
    dst.lgen_tag = src.lgen_tag;
    dst.mut_rank = src.mut_rank;
    dst.mut_local = src.mut_local;
    dst.mut_xor = src.mut_xor;
    dst.hist_len_override = src.hist_len_override;
    dst.hist_id = src.hist_id;
}

static std::vector<uint32_t> auto_partition(uint32_t total, int style) {
    std::vector<uint32_t> out;
    if (style == 0) {
        while (total) {
            const uint32_t n = std::min<uint32_t>(72u, total);
            out.push_back(n);
            total -= n;
        }
        return out;
    }
    static const uint32_t pat1[] = {61u, 71u, 44u, 69u, 55u, 72u, 37u, 66u};
    static const uint32_t pat2[] = {33u, 72u, 18u, 67u, 51u, 70u, 41u, 72u, 29u, 64u};
    const uint32_t *pat = style == 1 ? pat1 : pat2;
    const size_t pn = style == 1 ? 8u : 10u;
    size_t pi = 0;
    while (total) {
        const uint32_t want = pat[pi % pn];
        ++pi;
        const uint32_t n = std::min<uint32_t>(want, total);
        out.push_back(n);
        total -= n;
    }
    return out;
}

static JReplay build_replay(const std::vector<ReplaySpec> &specs) {
    JReplay rp;
    for (size_t si = 0; si < specs.size(); ++si) {
        const ReplaySpec &sp = specs[si];
        RequestHist h;
        h.base.resize(sp.base_len);
        for (uint32_t i = 0; i < sp.base_len; ++i)
            h.base[i] = (37u * i + 11u) % 257u;
        h.emitted.resize(sp.decisions);
        for (uint32_t o = 0; o < sp.decisions; ++o)
            h.emitted[o] = (37u * (sp.base_len + o) + 11u) % 257u;
        h.flip_pos = sp.hist_flip_pos;
        h.owner = 0x31700000ULL ^ sp.run ^ (uint64_t(sp.seq) << 32) ^ sp.gen;
        h.kv_gen = 5u + sp.gen;
        const uint32_t hist_id = uint32_t(rp.hists.size());
        rp.hists.push_back(h);

        std::vector<JRecord> recs;
        recs.reserve(size_t(sp.decisions) * 3u + 1u);
        for (uint32_t o = 0; o < sp.decisions; ++o) {
            if (int(o) == sp.missing_row_ordinal) continue;
            const bool eos_hit = (sp.eos_ordinal >= 0 && int(o) == sp.eos_ordinal);
            const uint32_t hist_len = sp.base_len + o;
            const uint32_t tok = h.emitted[o];
            for (uint32_t rk = 0; rk < 3u; ++rk) {
                if (int(o) == sp.missing_rank_record_ordinal &&
                    int(rk) == sp.missing_rank_record_rank)
                    continue;
                JRecord r;
                r.req = {sp.run, sp.seq, sp.gen};
                r.ordinal = o;
                r.rank = rk;
                r.emitted_in_run = o;
                r.prior_len = hist_len;
                r.abs_pos = hist_len;
                r.in_token = tok;
                r.kind = 0u;
                r.flags = 3u;
                r.mask = 1u;
                r.row = o % 9u;
                r.rows = 9u;
                r.slot_index = 0u;
                r.prefix_scope = sp.prefix_scope;
                r.prefix_start = sp.prefix_start;
                r.prefix_end = sp.prefix_end;
                r.out_token = tok;
                r.event_flags = 0u;
                r.eos_id = sp.eos_id;
                r.max_tokens = sp.max_tokens;
                r.eos_hit = eos_hit ? 1u : 0u;
                r.prs = 7u;
                r.win = tok;
                r.winrank = 0u;
                r.has_smp = true;
                r.org = 1u;
                r.path = 1u;
                r.srow = r.row;
                r.sres = tok;
                r.draw = 0u;
                r.draws = 0u;
                r.rel = 1u;
                r.acc = 0u;
                r.sflags = 1u;
                r.rank_evidence = 7u;
                if (int(o) == sp.rank_evidence_missing_ordinal)
                    r.rank_evidence = 7u & ~(1u << sp.rank_evidence_missing_rank);
                r.reuse_known = true;
                r.claimed_reuse = sp.claimed_reuse;
                r.input_count = hist_len + 1u;
                r.executed = 1u;
                r.cb_known = true;
                r.cb_accepted = sp.cb_accepted;
                r.cb_refused = sp.cb_refused;
                r.cb_suppressed = sp.cb_suppressed;
                r.cb_unattempted = sp.cb_unattempted;
                if (sp.cb_diff_ordinal >= 0 &&
                    ((sp.cb_diff_from && int(o) >= sp.cb_diff_ordinal) ||
                     (!sp.cb_diff_from && int(o) == sp.cb_diff_ordinal))) {
                    if (sp.cb_diff_field == 0u) r.cb_accepted = sp.cb_diff_val;
                    else if (sp.cb_diff_field == 1u) r.cb_refused = sp.cb_diff_val;
                    else if (sp.cb_diff_field == 2u) r.cb_suppressed = sp.cb_diff_val;
                    else r.cb_unattempted = sp.cb_diff_val;
                }
                r.eos_known = true;
                r.finished = eos_hit;
                r.lgen_tag = 0xD3170000ULL ^ (sp.run << 16) ^
                             (uint64_t(sp.seq) << 40) ^ (sp.gen << 32) ^ uint64_t(o);
                r.mut_rank = -1;
                r.mut_local = -1;
                r.mut_xor = 0u;
                if (int(o) == sp.mut_ordinal) {
                    r.mut_rank = sp.mut_rank;
                    r.mut_local = sp.mut_local;
                    r.mut_xor = sp.mut_xor;
                }
                r.hist_len_override = (int(o) == sp.hist_trunc_ordinal)
                                          ? sp.hist_trunc_len
                                          : UINT32_MAX;
                r.hist_id = hist_id;
                recs.push_back(r);
            }
        }
        if (sp.duplicate_ordinal >= 0) {
            for (const auto &r : recs) {
                if (int(r.ordinal) == sp.duplicate_ordinal &&
                    int(r.rank) == sp.duplicate_rank) {
                    recs.push_back(r);
                    break;
                }
            }
        }
        if (sp.delay_rank2) {
            std::vector<JRecord> early, late;
            for (const auto &r : recs) {
                if (r.rank == 2u && r.ordinal < sp.delay_rank2_upto) early.push_back(r);
                else late.push_back(r);
            }
            recs = late;
            recs.insert(recs.end(), early.begin(), early.end());
        }
        if (sp.permute_rows) {
            std::mt19937 rng(sp.perm_seed);
            std::shuffle(recs.begin(), recs.end(), rng);
        }
        std::vector<uint32_t> sizes = sp.explicit_frame_sizes.empty()
                                          ? auto_partition(uint32_t(recs.size()),
                                                           sp.partition_style)
                                          : sp.explicit_frame_sizes;
        size_t off = 0;
        const size_t frame_start = rp.frames.size();
        for (size_t fi = 0; fi < sizes.size(); ++fi) {
            const uint32_t n = sizes[fi];
            if (n == 0) continue;
            CHECK(off + n <= recs.size(), "d317 partition exceeds records");
            if (off + n > recs.size()) break;
            std::vector<JRecord> part(recs.begin() + off, recs.begin() + off + n);
            for (auto &r : part) {
                r.step_id = uint32_t(fi) + 1u;
                r.step_seq = uint32_t(fi) + 1u;
            }
            const std::string frame = render_join_frame(sp.run, uint32_t(fi) + 1u,
                                                        uint32_t(fi) + 1u, part);
            CHECK(!frame.empty(), "d317 frame nonempty");
            CHECK(frame.size() <= 65536u, "d317 frame bytes=%zu <=65536", frame.size());
            if (uint32_t(frame.size()) > g_max_frame_bytes) g_max_frame_bytes = uint32_t(frame.size());
            if (uint32_t(part.size()) > g_max_frame_rows) g_max_frame_rows = uint32_t(part.size());
            if (part.size() <= 72u && uint32_t(part.size()) > g_max_legal_rows)
                g_max_legal_rows = uint32_t(part.size());
            ++g_frames_built;
            std::vector<JRecord> parsed = parse_join_frame(frame);
            CHECK(parsed.size() == part.size(), "d317 frame parsed=%zu expected=%zu",
                  parsed.size(), part.size());
            for (size_t k = 0; k < parsed.size() && k < part.size(); ++k) {
                CHECK(parsed[k].req == part[k].req &&
                          parsed[k].ordinal == part[k].ordinal &&
                          parsed[k].rank == part[k].rank &&
                          parsed[k].emitted_in_run == part[k].emitted_in_run,
                      "d317 parsed key exact");
                overlay_sidecar(parsed[k], part[k]);
            }
            JFrame jf;
            jf.recs = std::move(parsed);
            jf.bytes = uint32_t(frame.size());
            rp.frames.push_back(std::move(jf));
            off += n;
        }
        CHECK(off == recs.size(), "d317 partition consumed %zu of %zu", off, recs.size());
        if (sp.permute_frames && rp.frames.size() > frame_start) {
            std::mt19937 rng(sp.perm_seed ^ 0x9e3779b9u);
            std::shuffle(rp.frames.begin() + long(frame_start), rp.frames.end(), rng);
        }
        if (sp.completion_present) {
            for (uint32_t o = 0; o < sp.decisions; ++o) {
                if (int(o) == sp.completion_missing_ordinal) continue;
                JCompletion c;
                c.req = {sp.run, sp.seq, sp.gen};
                c.ordinal = o;
                c.status = (int(o) == sp.completion_status_diff_ordinal)
                               ? sp.completion_status_diff
                               : 0u;
                c.after_step = true;
                rp.completions.push_back(c);
            }
        }
    }
    return rp;
}

static void expect(const char *name, const JResult &r, Verdict ev, const char *es,
                   const char *esub, int eo, int er, int el, uint64_t ew,
                   uint64_t n1 = 0, uint64_t n2 = 0) {
    const bool ok = r.verdict == ev && r.stage && std::string(r.stage) == es &&
                    r.sub && std::string(r.sub) == esub && r.ordinal == eo &&
                    r.rank == er && r.local == el &&
                    (ew == UINT64_MAX || r.words == ew);
    CHECK(ok, "D317 %s expected %d/%s/%s/%d/%d/%d words=%llu got %d/%s/%s/%d/%d/%d words=%llu",
          name, int(ev), es, esub, eo, er, el, (unsigned long long)ew, int(r.verdict),
          r.stage ? r.stage : "-", r.sub ? r.sub : "-", r.ordinal, r.rank, r.local,
          (unsigned long long)r.words);
    record(name, r, n1, n2, 0);
}

static void expect_equal(const char *name, const JResult &r, uint64_t ew, uint32_t n_ord,
                         uint32_t n_a, uint32_t n_b) {
    const bool ok = r.verdict == Verdict::Equal && r.stage && std::string(r.stage) == "none" &&
                    r.sub && std::string(r.sub) == "-" && r.ordinal == -1 && r.rank == -1 &&
                    r.local == -1 && r.words == ew && r.joined_a == n_ord && r.joined_b == n_ord;
    CHECK(ok, "D317 %s expected EQUAL words=%llu joined=%u/%u got %d/%s/%s/%d/%d/%d "
              "words=%llu joined=%u/%u",
          name, (unsigned long long)ew, n_ord, n_ord, int(r.verdict),
          r.stage ? r.stage : "-", r.sub ? r.sub : "-", r.ordinal, r.rank, r.local,
          (unsigned long long)r.words, r.joined_a, r.joined_b);
    record(name, r, n_a, n_b, n_ord);
}

static ReplaySpec cold_spec(uint32_t decisions) {
    ReplaySpec s;
    s.run = 0x317C01ULL;
    s.decisions = decisions;
    s.base_len = 0u;
    s.claimed_reuse = 0u;
    s.prefix_scope = 0u;
    return s;
}
static ReplaySpec warm_spec(uint32_t decisions) {
    ReplaySpec s;
    s.run = 0x317A01ULL;
    s.decisions = decisions;
    s.base_len = 8u;
    s.claimed_reuse = 8u;
    s.prefix_scope = 0x3170001ULL;
    s.prefix_start = 8u;
    s.prefix_end = 8u;
    return s;
}

static int run_all(const std::string &outdir) {
    g_outdir = outdir;
    const int c0 = g_checks;
    const int f0 = g_failed;
    const uint64_t t_start = pnow_ns();
    record_info("d317_struct_sizes", sizeof(JRecord), sizeof(JOrdinal), sizeof(JResult));

    // 1. Cold 166 equal: varying burst partitions + delayed rank-2 progress + frame permutation.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.permute_frames = true;
        b.perm_seed = 0x101u;
        b.delay_rank2 = true;
        b.delay_rank2_upto = 90u;
        uint64_t t0 = pnow_ns();
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        uint64_t tbuild = pnow_ns() - t0;
        std::reverse(rb.completions.begin(), rb.completions.end());
        uint64_t t1 = pnow_ns();
        JResult r = compare_replays(ra, rb);
        uint64_t tcmp = pnow_ns() - t1;
        expect_equal("cold_equal_166", r, 166ULL * 129280ULL, 166u, ra.frames.size(),
                     rb.frames.size());
        record_info("cold_equal_166_cost", ra.frames.size(), rb.frames.size(), tbuild);
        record_info("cold_equal_166_compare_ns", tcmp, r.completions_a, r.completions_b);
        CHECK(r.completions_a == 166u && r.completions_b == 166u,
              "d317 cold completions after step bound");
    }

    // 2. Cold first genuine mismatch at global ordinal 165, rank 2 local 43071.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.permute_frames = true;
        b.perm_seed = 0x102u;
        b.delay_rank2 = true;
        b.delay_rank2_upto = 90u;
        b.mut_ordinal = 165;
        b.mut_rank = 2;
        b.mut_local = 43071;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        JResult r = compare_replays(ra, rb);
        expect("cold_first_mismatch_165", r, Verdict::Mismatch, "logits", "logits", 165, 2,
               43071, 165ULL * 129280ULL);
    }

    // 3. Warm 121 equal with restored prefix reuse and varied partitions/progress.
    {
        ReplaySpec a = warm_spec(121);
        ReplaySpec b = a;
        b.partition_style = 2;
        b.permute_frames = true;
        b.perm_seed = 0x103u;
        b.delay_rank2 = true;
        b.delay_rank2_upto = 60u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        std::reverse(rb.completions.begin(), rb.completions.end());
        JResult r = compare_replays(ra, rb);
        expect_equal("warm_equal_121", r, 121ULL * 129280ULL, 121u, ra.frames.size(),
                     rb.frames.size());
        record_info("warm_equal_121_cost", ra.frames.size(), rb.frames.size(),
                    r.completions_a);
    }

    // 4. Warm first genuine mismatch at global ordinal 120, rank 0 local 17.
    {
        ReplaySpec a = warm_spec(121);
        ReplaySpec b = a;
        b.partition_style = 2;
        b.permute_frames = true;
        b.perm_seed = 0x104u;
        b.delay_rank2 = true;
        b.delay_rank2_upto = 60u;
        b.mut_ordinal = 120;
        b.mut_rank = 0;
        b.mut_local = 17;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        JResult r = compare_replays(ra, rb);
        expect("warm_first_mismatch_120", r, Verdict::Mismatch, "logits", "logits", 120, 0,
               17, 120ULL * 129280ULL);
    }

    // 5. Negative boundary just before 165/120.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.mut_ordinal = 164;
        b.mut_rank = 1;
        b.mut_local = 1024;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("cold_mismatch_164_negative", compare_replays(ra, rb), Verdict::Mismatch,
               "logits", "logits", 164, 1, 1024, 164ULL * 129280ULL);
    }
    {
        ReplaySpec a = warm_spec(121);
        ReplaySpec b = a;
        b.partition_style = 2;
        b.mut_ordinal = 119;
        b.mut_rank = 2;
        b.mut_local = 43071;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("warm_mismatch_119_negative", compare_replays(ra, rb), Verdict::Mismatch,
               "logits", "logits", 119, 2, 43071, 119ULL * 129280ULL);
    }

    // 6. Frame + row permutation equal control.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 2;
        b.permute_frames = true;
        b.permute_rows = true;
        b.perm_seed = 0x106u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        std::reverse(rb.completions.begin(), rb.completions.end());
        expect_equal("permutation_equal_166", compare_replays(ra, rb),
                     166ULL * 129280ULL, 166u, ra.frames.size(), rb.frames.size());
    }

    // 7. Repeated sequence ID across frames/ordinals (normal) and duplicate key (negative).
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        JResult r = compare_replays(ra, rb);
        CHECK(r.joined_a == 166u && r.joined_b == 166u,
              "d317 repeated seq normal joins 166 distinct ordinals");
        record_info("repeated_seq_normal_joined", r.joined_a, r.joined_b,
                    ra.frames.size() + rb.frames.size());
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.duplicate_ordinal = 40;
        b.duplicate_rank = 1;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("repeated_seq_duplicate_negative", compare_replays(ra, rb), Verdict::Unknown,
               "join", "duplicate_key", 40, 1, 0, 40ULL * 129280ULL);
    }
    {
        ReplaySpec a1 = cold_spec(6);
        a1.run = 0x317A11ULL;
        a1.seq = 7;
        a1.gen = 1;
        ReplaySpec a2 = a1;
        a2.run = 0x317A12ULL;
        ReplaySpec b1 = a1, b2 = a2;
        JReplay ra = build_replay({a1, a2});
        JReplay rb = build_replay({b1, b2});
        JResult r = compare_replays(ra, rb);
        expect_equal("repeated_seq_cross_run_equal", r, 12ULL * 129280ULL, 12u,
                     ra.frames.size(), rb.frames.size());
        ReplaySpec b2m = a2;
        b2m.mut_ordinal = 3;
        b2m.mut_rank = 0;
        b2m.mut_local = 17;
        JReplay rbm = build_replay({b1, b2m});
        JResult rm = compare_replays(ra, rbm);
        expect("repeated_seq_cross_run_mismatch", rm, Verdict::Mismatch, "logits", "logits",
               3, 0, 17, 9ULL * 129280ULL);
        CHECK(rm.run == 0x317A12ULL, "d317 cross-run mismatch reports second request run");
    }

    // 8. Missing earlier row, per-rank silence, rank evidence bit.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.missing_row_ordinal = 50;
        b.mut_ordinal = 100;
        b.mut_rank = 2;
        b.mut_local = 43071;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("missing_earlier_row_negative", compare_replays(ra, rb), Verdict::Unknown,
               "join", "missing_row", 50, -1, -1, 50ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.missing_rank_record_ordinal = 60;
        b.missing_rank_record_rank = 2;
        b.mut_ordinal = 120;
        b.mut_rank = 0;
        b.mut_local = 17;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("missing_rank_silence_negative", compare_replays(ra, rb), Verdict::Unknown,
               "rank_evidence", "rank_evidence", 60, 2, 0, 60ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.rank_evidence_missing_ordinal = 40;
        b.rank_evidence_missing_rank = 2;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("rank_evidence_missing_bit_negative", compare_replays(ra, rb),
               Verdict::Unknown, "rank_evidence", "rank_evidence", 40, 2, 0,
               40ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.delay_rank2 = true;
        b.delay_rank2_upto = 166u;
        b.permute_frames = true;
        b.perm_seed = 0x108u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect_equal("rank_progress_delayed_equal", compare_replays(ra, rb),
                     166ULL * 129280ULL, 166u, ra.frames.size(), rb.frames.size());
    }

    // 9. Identical prefix vs claimed reuse, and missing claimed reuse history.
    {
        ReplaySpec a = warm_spec(121);
        ReplaySpec b = a;
        b.claimed_reuse = 4u; // same prefix tokens, different claimed reuse
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("identical_prefix_claimed_reuse_mismatch", compare_replays(ra, rb),
               Verdict::Mismatch, "history_state", "reuse", 0, -1, 0, 0);
    }
    {
        ReplaySpec a = warm_spec(121);
        ReplaySpec b = a;
        b.claimed_reuse = 9u; // claims more reused tokens than the 8-token base
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("prefix_reuse_missing_history_negative", compare_replays(ra, rb),
               Verdict::Unknown, "history_state", "reuse", 0, -1, 0, 0);
    }

    // 10. Original cumulative history early flip (not local-ordinal window).
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.hist_flip_pos = 20; // first enters history at global ordinal 21
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("history_original_early_flip_negative", compare_replays(ra, rb),
               Verdict::Mismatch, "history_state", "history", 21, -1, 25,
               21ULL * 129280ULL);
    }

    // 11. Callback census differences (D307 false-equal #1 bound).
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.cb_diff_ordinal = 30;
        b.cb_diff_field = 2u; // suppressed
        b.cb_diff_val = 9u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("callback_census_mismatch_negative", compare_replays(ra, rb),
               Verdict::Mismatch, "callback", "callback", 30, -1, 2, 30ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        a.cb_accepted = 56u;
        a.cb_refused = 1u;
        a.cb_suppressed = 10u;
        ReplaySpec b = cold_spec(166);
        b.cb_accepted = 65u;
        b.cb_refused = 1u;
        b.cb_suppressed = 1u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("callback_shared_vs_independent_negative", compare_replays(ra, rb),
               Verdict::Mismatch, "callback", "callback", 0, -1, 0, 0);
    }

    // 12. Completion events after step frames.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.partition_style = 1;
        b.permute_frames = true;
        b.perm_seed = 0x10Cu;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        std::reverse(rb.completions.begin(), rb.completions.end());
        JResult r = compare_replays(ra, rb);
        expect_equal("completion_after_step_equal", r, 166ULL * 129280ULL, 166u,
                     ra.frames.size(), rb.frames.size());
        CHECK(r.completions_a == 166u && r.completions_b == 166u,
              "d317 completion after step count bound");
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.completion_missing_ordinal = 70;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("completion_missing_negative", compare_replays(ra, rb), Verdict::Unknown,
               "completion", "completion", 70, -1, 0, 70ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.completion_status_diff_ordinal = 80;
        b.completion_status_diff = 1u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("completion_status_mismatch_negative", compare_replays(ra, rb),
               Verdict::Mismatch, "completion", "completion", 80, -1, 1,
               80ULL * 129280ULL);
    }

    // 13. EOS termination and parameter controls.
    {
        ReplaySpec a = cold_spec(51);
        a.eos_ordinal = 50;
        a.eos_id = 1u;
        ReplaySpec b = a;
        b.partition_style = 1;
        b.permute_frames = true;
        b.perm_seed = 0x10Du;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect_equal("eos_equal", compare_replays(ra, rb), 51ULL * 129280ULL, 51u,
                     ra.frames.size(), rb.frames.size());
    }
    {
        ReplaySpec a = cold_spec(51);
        a.eos_ordinal = 50;
        ReplaySpec b = cold_spec(51);
        b.eos_ordinal = -1;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("eos_hit_mismatch_negative", compare_replays(ra, rb), Verdict::Mismatch,
               "commit_cancel", "eos", 50, -1, 8, 50ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(20);
        a.eos_id = 1u;
        ReplaySpec b = cold_spec(20);
        b.eos_id = 2u;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("eos_id_param_mismatch_negative", compare_replays(ra, rb), Verdict::Mismatch,
               "commit_cancel", "eos", 0, -1, 7, 0);
    }

    // 14. Legal 72-row burst limit enforced; 73-row frame rejected.
    {
        ReplaySpec a = cold_spec(25);
        ReplaySpec b = a;
        b.explicit_frame_sizes = {73u, 2u};
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("frame_over_72_rows_negative", compare_replays(ra, rb), Verdict::Unknown,
               "join", "frame_limit", 24, 0, 73, 24ULL * 129280ULL);
    }

    // 15. Global earliest ordinal ordering: later state vs earlier logits and reverse.
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.mut_ordinal = 10;
        b.mut_rank = 2;
        b.mut_local = 43071;
        b.hist_flip_pos = 19; // earliest history mismatch ordinal 20
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("later_state_vs_earlier_logits", compare_replays(ra, rb),
               Verdict::Mismatch, "logits", "logits", 10, 2, 43071, 10ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.hist_flip_pos = 9; // earliest history mismatch ordinal 10 local 14
        b.mut_ordinal = 20;
        b.mut_rank = 0;
        b.mut_local = 17;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("earlier_state_vs_later_logits", compare_replays(ra, rb),
               Verdict::Mismatch, "history_state", "history", 10, -1, 14,
               10ULL * 129280ULL);
    }
    {
        ReplaySpec a = cold_spec(166);
        ReplaySpec b = a;
        b.mut_ordinal = 40;
        b.mut_rank = 0;
        b.mut_local = 17;
        b.missing_row_ordinal = 50;
        JReplay ra = build_replay({a});
        JReplay rb = build_replay({b});
        expect("earlier_logits_vs_later_missing_row", compare_replays(ra, rb),
               Verdict::Mismatch, "logits", "logits", 40, 0, 17, 40ULL * 129280ULL);
    }

    const uint64_t elapsed = pnow_ns() - t_start;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    record_info("d317_frame_bounds", g_max_legal_rows, g_max_frame_bytes, g_frames_built);
    record_info("d317_illegal_frame_rows", g_max_frame_rows, 0, 0);
    record_info("d317_total", elapsed, uint64_t(ru.ru_maxrss),
                uint64_t(g_checks - c0));
    FILE *jf = std::fopen((g_outdir + "/d317_results.jsonl").c_str(), "w");
    if (!jf) return 2;
    for (const auto &o : g_out) {
        std::fprintf(jf, "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":\"%s\","
                         "\"sub\":\"%s\",\"ordinal\":%d,\"rank\":%d,\"local\":%d,"
                         "\"words\":%llu,\"n1\":%llu,\"n2\":%llu,\"n3\":%llu}\n",
                     o.name.c_str(), o.verdict.c_str(), o.stage.c_str(), o.sub.c_str(),
                     o.ordinal, o.rank, o.local, (unsigned long long)o.words,
                     (unsigned long long)o.n1, (unsigned long long)o.n2,
                     (unsigned long long)o.n3);
    }
    std::fclose(jf);
    const int checks = g_checks - c0;
    const int failed = g_failed - f0;
    FILE *sf = std::fopen((g_outdir + "/d317_summary.txt").c_str(), "w");
    if (!sf) return 3;
    std::fprintf(sf, "D317 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu "
                     "sizeof_JRecord=%zu sizeof_JOrdinal=%zu\n",
                 g_out.size(), checks, failed, (unsigned long long)elapsed,
                 (unsigned long long)ru.ru_maxrss, sizeof(JRecord), sizeof(JOrdinal));
    std::fclose(sf);
    std::printf("D317 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu\n",
                g_out.size(), checks, failed, (unsigned long long)elapsed,
                (unsigned long long)ru.ru_maxrss);
    return failed ? 1 : 0;
}

} // namespace d317

#endif
