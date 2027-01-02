#ifndef D317_JOIN_HPP
#define D317_JOIN_HPP
// D317 own multi-frame ordinal join for paired prefix replay.
// Joins actual emitted DecisionRecord JSON frames by exact (run, seq, alloc_gen,
// ordinal, rank), binds cumulative original history, prefix reuse claims,
// callback census, completion events and EOS, then compares ordinal-major.
// Does not modify D294/D307 comparators or D308/D309 fields.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace d317 {

using d289::Verdict;
using d289::Result;

struct ReqKey {
    uint64_t run = 0;
    uint32_t seq = 0;
    uint64_t gen = 0;
    bool operator<(const ReqKey &o) const {
        if (run != o.run) return run < o.run;
        if (seq != o.seq) return seq < o.seq;
        return gen < o.gen;
    }
    bool operator==(const ReqKey &o) const {
        return run == o.run && seq == o.seq && gen == o.gen;
    }
};

struct RequestHist {
    std::vector<uint32_t> base;
    std::vector<uint32_t> emitted;
    int flip_pos = -1;
    uint64_t owner = 0x317u;
    uint64_t kv_gen = 5u;
};

struct JRecord {
    ReqKey req;
    uint32_t ordinal = 0;
    uint32_t rank = 0;
    uint32_t emitted_in_run = 0;
    uint32_t step_id = 0, step_seq = 0, slot_index = 0;
    uint32_t prior_len = 0, abs_pos = 0, in_token = 0, kind = 0, flags = 3, mask = 1;
    uint32_t row = 0, rows = 9;
    uint64_t prefix_scope = 0;
    uint32_t prefix_start = 0, prefix_end = 0;
    uint32_t out_token = 0, event_flags = 0, eos_id = 0, max_tokens = 0, eos_hit = 0;
    uint32_t prs = 0, win = UINT32_MAX, winrank = 0xff;
    bool has_smp = false;
    uint32_t org = 0, path = 0, srow = UINT32_MAX, sres = UINT32_MAX;
    uint32_t draws = 0, rel = 0, acc = 0, sflags = 0;
    uint64_t draw = 0;
    // Sidecar join fields not carried in the current DecisionRecord JSON.
    uint32_t rank_evidence = 7u;
    bool reuse_known = true;
    uint32_t claimed_reuse = 0, input_count = 0, executed = 0;
    bool cb_known = true;
    uint32_t cb_accepted = 0, cb_refused = 0, cb_suppressed = 0, cb_unattempted = 0;
    bool eos_known = true, finished = false;
    uint64_t lgen_tag = 0;
    int32_t mut_rank = -1, mut_local = -1;
    uint32_t mut_xor = 0;
    uint32_t hist_len_override = UINT32_MAX;
    uint32_t hist_id = 0;
};

struct JFrame {
    std::vector<JRecord> recs;
    uint32_t bytes = 0;
};

struct JCompletion {
    ReqKey req;
    uint32_t ordinal = 0;
    uint32_t status = 0;
    bool after_step = false;
};

struct JReplay {
    std::vector<JFrame> frames;
    std::vector<RequestHist> hists;
    std::vector<JCompletion> completions;
};

struct JOrdinal {
    ReqKey req;
    uint32_t ordinal = 0;
    uint32_t present_mask = 0;
    bool has_rank[3] = {false, false, false};
    JRecord rec[3]{};
    bool duplicate = false;
    uint32_t duplicate_rank = 0;
    bool overflow = false;
    uint32_t overflow_rank = 0, overflow_rows = 0;
    bool ordinal_mismatch = false;
    uint32_t mismatch_rank = 0;
    bool rank_conflict = false;
    uint32_t conflict_rank = 0;
    bool completion_present = false;
    bool completion_duplicate = false;
    uint32_t completion_status = 0;
    bool completion_after_step = false;
    d294::IntRow row;
    bool reuse_known = true;
    uint32_t claimed_reuse = 0, input_count = 0, executed = 0, base_len = 0;
    bool cb_known = true;
    uint32_t cb_accepted = 0, cb_refused = 0, cb_suppressed = 0, cb_unattempted = 0;
    bool eos_known = true, finished = false;
    uint32_t eos_id = 0, eos_hit = 0, max_tokens = 0, event_flags = 0;
    uint64_t lgen_tag = 0;
    int32_t mut_rank = -1, mut_local = -1;
    uint32_t mut_xor = 0;
};

struct JJoined {
    std::map<ReqKey, std::map<uint32_t, JOrdinal>> reqs;
    uint32_t total_joined = 0;
    uint32_t frames = 0;
    uint32_t max_rows_in_frame = 0;
    uint64_t raw_records = 0;
    uint32_t completions = 0;
    bool illegal_frame = false;
};

struct JResult {
    Verdict verdict = Verdict::Unknown;
    const char *stage = "none";
    const char *sub = "-";
    int32_t ordinal = -1, rank = -1, local = -1;
    uint64_t run = 0;
    uint32_t seq_id = 0;
    uint64_t alloc_gen = 0;
    uint64_t words = 0;
    uint32_t joined_a = 0, joined_b = 0;
    uint32_t frames_a = 0, frames_b = 0;
    uint32_t completions_a = 0, completions_b = 0;
};

inline bool jget_num(const std::string &s, size_t from, const char *pat, uint64_t &v,
                     bool hex = false) {
    size_t p = s.find(pat, from);
    if (p == std::string::npos) return false;
    p += std::strlen(pat);
    if (hex) {
        while (p < s.size() && s[p] == '"') ++p;
        uint64_t x = 0;
        size_t q = p;
        while (q < s.size()) {
            const char c = s[q];
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else break;
            x = (x << 4) | uint64_t(d);
            ++q;
        }
        if (q == p) return false;
        v = x;
        return true;
    }
    uint64_t x = 0;
    size_t q = p;
    while (q < s.size() && s[q] >= '0' && s[q] <= '9') {
        x = x * 10 + uint64_t(s[q] - '0');
        ++q;
    }
    if (q == p) return false;
    v = x;
    return true;
}

// Parses the actual DecisionRecord JSON emitted by the patched f20 headers.
// Only identity/decision fields are taken from the frame; sidecar join fields
// (history identity, reuse claim, callback census, lgen mutation) are attached
// by the caller. Returns records in frame emission order.
inline std::vector<JRecord> parse_join_frame(const std::string &frame) {
    std::vector<JRecord> out;
    size_t p = frame.find("\"decisions\":[");
    if (p == std::string::npos) return out;
    p = frame.find('[', p) + 1;
    while (p < frame.size()) {
        size_t ob = frame.find('{', p);
        if (ob == std::string::npos) break;
        int depth = 0;
        size_t i = ob;
        bool instr = false;
        for (; i < frame.size(); ++i) {
            const char c = frame[i];
            if (c == '"') instr = !instr;
            else if (!instr && c == '{') ++depth;
            else if (!instr && c == '}') {
                --depth;
                if (depth == 0) { ++i; break; }
            }
        }
        const std::string rec = frame.substr(ob, i - ob);
        JRecord d;
        uint64_t v = 0;
        if (jget_num(rec, 0, "\"o\":", v)) d.ordinal = uint32_t(v);
        if (jget_num(rec, 0, "\"r\":", v)) d.rank = uint32_t(v);
        if (jget_num(rec, 0, "\"run\":\"", v, true)) d.req.run = v;
        if (jget_num(rec, 0, "\"emitted_in_run\":", v)) d.emitted_in_run = uint32_t(v);
        if (jget_num(rec, 0, "\"seq\":", v)) d.req.seq = uint32_t(v);
        if (jget_num(rec, 0, "\"g\":", v)) d.req.gen = v;
        if (jget_num(rec, 0, "\"st\":", v)) d.step_id = uint32_t(v);
        if (jget_num(rec, 0, "\"ss\":", v)) d.step_seq = uint32_t(v);
        if (jget_num(rec, 0, "\"sl\":", v)) d.slot_index = uint32_t(v);
        size_t in = rec.find("\"in\":{");
        if (in != std::string::npos) {
            if (jget_num(rec, in, "\"pl\":", v)) d.prior_len = uint32_t(v);
            if (jget_num(rec, in, "\"pos\":", v)) d.abs_pos = uint32_t(v);
            if (jget_num(rec, in, "\"tok\":", v)) d.in_token = uint32_t(v);
            if (jget_num(rec, in, "\"k\":", v)) d.kind = uint32_t(v);
            if (jget_num(rec, in, "\"fl\":", v)) d.flags = uint32_t(v);
            if (jget_num(rec, in, "\"msk\":", v)) d.mask = uint32_t(v);
            if (jget_num(rec, in, "\"row\":", v)) d.row = uint32_t(v);
            if (jget_num(rec, in, "\"rows\":", v)) d.rows = uint32_t(v);
        }
        {
            size_t pr = rec.find("\"pr\":[\"");
            if (pr != std::string::npos) {
                unsigned long long scope = 0;
                unsigned target = 0, pid = 0, ps = 0, pe = 0;
                if (std::sscanf(rec.c_str() + pr, "\"pr\":[\"%llx\",%u,%u,%u,%u",
                                &scope, &target, &pid, &ps, &pe) == 5) {
                    d.prefix_scope = uint64_t(scope);
                    d.prefix_start = ps;
                    d.prefix_end = pe;
                }
            }
        }
        if (jget_num(rec, 0, "\"prs\":", v)) d.prs = uint32_t(v);
        if (jget_num(rec, 0, "\"out\":", v)) d.out_token = uint32_t(v);
        if (jget_num(rec, 0, "\"ev\":", v)) d.event_flags = uint32_t(v);
        {
            size_t winp = rec.find("\"win\":[");
            if (winp != std::string::npos) {
                unsigned long long a = 0, b = 0, c = 0;
                if (std::sscanf(rec.c_str() + winp, "\"win\":[%llu,%llu,%llu]",
                                &a, &b, &c) == 3) {
                    d.win = uint32_t(a);
                    d.winrank = uint32_t(b);
                }
            }
        }
        {
            size_t sp = rec.find("\"sp\":[");
            if (sp != std::string::npos) {
                unsigned tb = 0, tpb = 0, tk = 0, mt = 0, eid = 0;
                if (std::sscanf(rec.c_str() + sp, "\"sp\":[%u,%u,%u,%u,%u",
                                &tb, &tpb, &tk, &mt, &eid) == 5) {
                    d.max_tokens = mt;
                    d.eos_id = eid;
                }
            }
        }
        {
            size_t ds = rec.find("\"ds\":[");
            if (ds != std::string::npos) {
                unsigned dr = 0, eh = 0;
                if (std::sscanf(rec.c_str() + ds, "\"ds\":[%u,%u]", &dr, &eh) == 2)
                    d.eos_hit = eh;
            }
        }
        {
            size_t sm = rec.find("\"smp\":[");
            if (sm != std::string::npos) {
                unsigned o = 0, pa = 0, sr = 0, sre = 0, dr = 0, re = 0, ac = 0, ff = 0;
                unsigned long long dg = 0;
                if (std::sscanf(rec.c_str() + sm,
                                "\"smp\":[%u,%u,%u,%u,\"%16llx\",%u,%u,%u,%u]",
                                &o, &pa, &sr, &sre, &dg, &dr, &re, &ac, &ff) == 9) {
                    d.has_smp = true;
                    d.org = o;
                    d.path = pa;
                    d.srow = sr;
                    d.sres = sre;
                    d.draw = uint64_t(dg);
                    d.draws = dr;
                    d.rel = re;
                    d.acc = ac;
                    d.sflags = ff;
                }
            }
        }
        out.push_back(d);
        p = i;
    }
    return out;
}

inline bool same_shared(const JRecord &a, const JRecord &b) {
    return a.emitted_in_run == b.emitted_in_run && a.in_token == b.in_token &&
           a.abs_pos == b.abs_pos && a.kind == b.kind && a.flags == b.flags &&
           a.mask == b.mask && a.prefix_scope == b.prefix_scope &&
           a.prefix_start == b.prefix_start && a.prefix_end == b.prefix_end &&
           a.out_token == b.out_token && a.event_flags == b.event_flags &&
           a.eos_id == b.eos_id && a.max_tokens == b.max_tokens && a.eos_hit == b.eos_hit &&
           a.prs == b.prs && a.win == b.win && a.winrank == b.winrank &&
           a.has_smp == b.has_smp && a.org == b.org && a.path == b.path &&
           a.srow == b.srow && a.sres == b.sres && a.draws == b.draws &&
           a.draw == b.draw && a.rel == b.rel && a.acc == b.acc && a.sflags == b.sflags &&
           a.rank_evidence == b.rank_evidence && a.reuse_known == b.reuse_known &&
           a.claimed_reuse == b.claimed_reuse && a.input_count == b.input_count &&
           a.executed == b.executed && a.cb_known == b.cb_known &&
           a.cb_accepted == b.cb_accepted && a.cb_refused == b.cb_refused &&
           a.cb_suppressed == b.cb_suppressed && a.cb_unattempted == b.cb_unattempted &&
           a.eos_known == b.eos_known && a.finished == b.finished &&
           a.lgen_tag == b.lgen_tag && a.mut_rank == b.mut_rank &&
           a.mut_local == b.mut_local && a.mut_xor == b.mut_xor &&
           a.hist_len_override == b.hist_len_override && a.hist_id == b.hist_id;
}

inline void finalize_ordinal(JOrdinal &o, const std::vector<RequestHist> &hists) {
    uint32_t prim = 0;
    bool found = false;
    for (uint32_t r = 0; r < 3; ++r) {
        if (o.has_rank[r]) {
            if (!found) { prim = r; found = true; }
            else if (!same_shared(o.rec[prim], o.rec[r])) {
                o.rank_conflict = true;
                o.conflict_rank = r;
            }
        }
    }
    if (!found) return;
    const JRecord &p = o.rec[prim];
    d294::IntRow &row = o.row;
    row = d294::IntRow{};
    row.meta.seq_id = o.req.seq;
    row.meta.abs_pos = p.abs_pos;
    row.meta.token_id = p.in_token;
    row.meta.kind = p.kind;
    row.meta.flags = p.flags;
    row.meta.slot_index = p.slot_index;
    row.meta.image_embed_row = UINT32_MAX;
    row.mask = uint8_t(p.mask);
    row.mode = 0u;
    const RequestHist &h = hists[p.hist_id];
    const uint32_t base_len = uint32_t(h.base.size());
    const uint32_t hist_len = base_len + o.ordinal;
    o.base_len = base_len;
    row.hist_tokens.resize(hist_len);
    for (uint32_t i = 0; i < base_len; ++i) row.hist_tokens[i] = h.base[i];
    for (uint32_t i = 0; i < o.ordinal; ++i) {
        const uint32_t tok = i < h.emitted.size() ? h.emitted[i] : 0u;
        row.hist_tokens[base_len + i] = tok;
    }
    if (h.flip_pos >= 0 && uint32_t(h.flip_pos) < hist_len)
        row.hist_tokens[size_t(h.flip_pos)] ^= 1u;
    row.hist.chain_state = 1u;
    row.hist.begin = 0u;
    row.hist.end = hist_len;
    row.hist.chain_owner = h.owner;
    row.hist.tokens = row.hist_tokens.data();
    row.hist.tokens_len = p.hist_len_override != UINT32_MAX
                              ? (p.hist_len_override < hist_len ? p.hist_len_override : hist_len)
                              : hist_len;
    row.epoch.step_id = uint64_t(o.ordinal) + 1u;
    row.epoch.kv_generation = h.kv_gen;
    row.epoch.prefix_scope = p.prefix_scope;
    row.epoch.prefix_start = p.prefix_start;
    row.epoch.prefix_end = p.prefix_end;
    row.epoch.token_end = hist_len;
    for (uint32_t c = 0; c < 7; ++c) row.epoch.cuts[c] = 0u;
    row.rank_evidence = uint8_t(p.rank_evidence);
    row.shard_words[0] = d289::kShardWords[0];
    row.shard_words[1] = d289::kShardWords[1];
    row.shard_words[2] = d289::kShardWords[2];
    row.stride_words = d289::kSpecQMaxHeadRows;
    row.lgen = std::make_shared<d294::LogitGen>();
    row.lgen->base_tag = p.lgen_tag;
    row.lgen->mut_rank = p.mut_rank;
    row.lgen->mut_local = p.mut_local;
    row.lgen->mut_xor = p.mut_xor;
    row.org = p.org;
    row.path = p.path;
    row.chosen = p.srow;
    row.sampled = p.sres;
    row.draws = p.draws;
    row.draw = p.draw;
    row.rel = p.rel;
    row.acc = p.acc;
    row.sflags = p.sflags;
    row.prs = p.prs;
    row.win = p.win;
    row.winrank = p.winrank;
    row.out_token = p.out_token;
    row.ev = p.event_flags;
    row.json_emitted = p.ordinal;
    row.json_ems = p.emitted_in_run;
    row.json_pl = p.prior_len;
    o.reuse_known = p.reuse_known;
    o.claimed_reuse = p.claimed_reuse;
    o.input_count = p.input_count;
    o.executed = p.executed;
    o.cb_known = p.cb_known;
    o.cb_accepted = p.cb_accepted;
    o.cb_refused = p.cb_refused;
    o.cb_suppressed = p.cb_suppressed;
    o.cb_unattempted = p.cb_unattempted;
    o.eos_known = p.eos_known;
    o.finished = p.finished;
    o.eos_id = p.eos_id;
    o.eos_hit = p.eos_hit;
    o.max_tokens = p.max_tokens;
    o.event_flags = p.event_flags;
    o.lgen_tag = p.lgen_tag;
    o.mut_rank = p.mut_rank;
    o.mut_local = p.mut_local;
    o.mut_xor = p.mut_xor;
}

inline JJoined join_replay(const JReplay &rp) {
    JJoined out;
    out.frames = uint32_t(rp.frames.size());
    for (const auto &fr : rp.frames) {
        if (fr.recs.size() > out.max_rows_in_frame)
            out.max_rows_in_frame = uint32_t(fr.recs.size());
        if (fr.recs.size() > 72u) {
            out.illegal_frame = true;
            if (fr.recs.size() > 72u) {
                const JRecord &ov = fr.recs[72];
                JOrdinal &jo = out.reqs[ov.req][ov.ordinal];
                jo.req = ov.req;
                jo.ordinal = ov.ordinal;
                jo.overflow = true;
                jo.overflow_rank = ov.rank;
                jo.overflow_rows = uint32_t(fr.recs.size());
            }
        }
        for (const auto &rec : fr.recs) {
            ++out.raw_records;
            if (rec.rank >= 3u) continue;
            JOrdinal &jo = out.reqs[rec.req][rec.ordinal];
            jo.req = rec.req;
            jo.ordinal = rec.ordinal;
            if (rec.emitted_in_run != rec.ordinal) {
                jo.ordinal_mismatch = true;
                jo.mismatch_rank = rec.rank;
            }
            const uint32_t bit = 1u << rec.rank;
            if (jo.has_rank[rec.rank]) {
                jo.duplicate = true;
                jo.duplicate_rank = rec.rank;
                continue;
            }
            jo.has_rank[rec.rank] = true;
            jo.present_mask |= bit;
            jo.rec[rec.rank] = rec;
        }
    }
    out.completions = uint32_t(rp.completions.size());
    for (const auto &c : rp.completions) {
        auto rit = out.reqs.find(c.req);
        if (rit == out.reqs.end()) continue;
        auto oit = rit->second.find(c.ordinal);
        if (oit == rit->second.end()) continue;
        JOrdinal &jo = oit->second;
        if (jo.completion_present) jo.completion_duplicate = true;
        jo.completion_present = true;
        jo.completion_status = c.status;
        jo.completion_after_step = c.after_step;
    }
    for (auto &rq : out.reqs) {
        for (auto &kv : rq.second) {
            finalize_ordinal(kv.second, rp.hists);
            ++out.total_joined;
        }
    }
    return out;
}

inline JResult make_res(Verdict v, const char *stage, const char *sub, const ReqKey &req,
                        uint32_t ordinal, int rank, int local) {
    JResult r;
    r.verdict = v;
    r.stage = stage;
    r.sub = sub;
    r.ordinal = int32_t(ordinal);
    r.rank = rank;
    r.local = local;
    r.run = req.run;
    r.seq_id = req.seq;
    r.alloc_gen = req.gen;
    return r;
}

inline JResult map_d294(const d294::IResult &r, const ReqKey &req, uint32_t o) {
    JResult j = make_res(r.verdict, d294::istage_name(r.stage), r.sub ? r.sub : "-", req, o,
                         r.rank, r.local);
    return j;
}

inline bool has_later(const std::map<uint32_t, JOrdinal> *m, uint32_t o) {
    if (!m) return false;
    auto it = m->upper_bound(o);
    return it != m->end();
}

inline JResult compare_joined(const JJoined &a, const JJoined &b) {
    JResult out;
    out.joined_a = a.total_joined;
    out.joined_b = b.total_joined;
    out.frames_a = a.frames;
    out.frames_b = b.frames;
    out.completions_a = a.completions;
    out.completions_b = b.completions;
    std::vector<ReqKey> reqs;
    for (const auto &kv : a.reqs) reqs.push_back(kv.first);
    for (const auto &kv : b.reqs)
        if (a.reqs.find(kv.first) == a.reqs.end()) reqs.push_back(kv.first);
    std::sort(reqs.begin(), reqs.end());
    uint64_t words = 0;
    for (const auto &req : reqs) {
        auto ra = a.reqs.find(req);
        auto rb = b.reqs.find(req);
        const std::map<uint32_t, JOrdinal> *ma = ra == a.reqs.end() ? nullptr : &ra->second;
        const std::map<uint32_t, JOrdinal> *mb = rb == b.reqs.end() ? nullptr : &rb->second;
        uint32_t max_o = 0;
        if (ma && !ma->empty()) max_o = std::max(max_o, ma->rbegin()->first + 1u);
        if (mb && !mb->empty()) max_o = std::max(max_o, mb->rbegin()->first + 1u);
        for (uint32_t o = 0; o < max_o; ++o) {
            const JOrdinal *oa = nullptr;
            const JOrdinal *ob = nullptr;
            if (ma) {
                auto it = ma->find(o);
                if (it != ma->end()) oa = &it->second;
            }
            if (mb) {
                auto it = mb->find(o);
                if (it != mb->end()) ob = &it->second;
            }
            if (!oa || !ob) {
                const bool gap = has_later(ma, o) || has_later(mb, o);
                JResult r = make_res(Verdict::Unknown, "join",
                                     gap ? "missing_row" : "ordered_inputs", req, o, -1, -1);
                r.words = words;
                return r;
            }
            if (oa->duplicate || ob->duplicate) {
                const uint32_t rk = oa->duplicate ? oa->duplicate_rank : ob->duplicate_rank;
                JResult r = make_res(Verdict::Unknown, "join", "duplicate_key", req, o,
                                     int32_t(rk), 0);
                r.words = words;
                return r;
            }
            if (oa->overflow || ob->overflow) {
                const JOrdinal &x = oa->overflow ? *oa : *ob;
                JResult r = make_res(Verdict::Unknown, "join", "frame_limit", req, o,
                                     int32_t(x.overflow_rank), int32_t(x.overflow_rows));
                r.words = words;
                return r;
            }
            if (oa->ordinal_mismatch || ob->ordinal_mismatch) {
                const uint32_t rk = oa->ordinal_mismatch ? oa->mismatch_rank : ob->mismatch_rank;
                JResult r = make_res(Verdict::Unknown, "join", "ordinal_mismatch", req, o,
                                     int32_t(rk), 0);
                r.words = words;
                return r;
            }
            if (oa->rank_conflict || ob->rank_conflict) {
                const uint32_t rk = oa->rank_conflict ? oa->conflict_rank : ob->conflict_rank;
                JResult r = make_res(Verdict::Unknown, "join", "rank_conflict", req, o,
                                     int32_t(rk), 0);
                r.words = words;
                return r;
            }
            for (uint32_t rk = 0; rk < 3; ++rk) {
                const uint32_t bit = 1u << rk;
                if ((oa->present_mask & bit) == 0 || (ob->present_mask & bit) == 0) {
                    JResult r = make_res(Verdict::Unknown, "rank_evidence", "rank_evidence",
                                         req, o, int32_t(rk), 0);
                    r.words = words;
                    return r;
                }
            }
            // Prefix reuse claim is state identity; compare before payload stages.
            if (!oa->reuse_known || !ob->reuse_known) {
                JResult r = make_res(Verdict::Unknown, "history_state", "reuse", req, o, -1, 0);
                r.words = words;
                return r;
            }
            if (oa->claimed_reuse > oa->base_len || ob->claimed_reuse > ob->base_len) {
                JResult r = make_res(Verdict::Unknown, "history_state", "reuse", req, o, -1, 0);
                r.words = words;
                return r;
            }
            const uint32_t rv_a[3] = {oa->claimed_reuse, oa->input_count, oa->executed};
            const uint32_t rv_b[3] = {ob->claimed_reuse, ob->input_count, ob->executed};
            for (uint32_t f = 0; f < 3; ++f) {
                if (rv_a[f] != rv_b[f]) {
                    JResult r = make_res(Verdict::Mismatch, "history_state", "reuse", req, o,
                                         -1, int32_t(f));
                    r.words = words;
                    return r;
                }
            }
            d294::IntArm aa, bb;
            aa.rows.push_back(oa->row);
            bb.rows.push_back(ob->row);
            aa.step_id = oa->row.epoch.step_id;
            bb.step_id = ob->row.epoch.step_id;
            aa.step_seq = oa->ordinal + 1u;
            bb.step_seq = ob->ordinal + 1u;
            aa.run = req.run;
            bb.run = req.run;
            aa.committed = 1u;
            bb.committed = 1u;
            aa.cancelled = aa.refused = aa.finished = aa.status = 0u;
            bb.cancelled = bb.refused = bb.finished = bb.status = 0u;
            d294::IResult r = d294::compare_integrated(aa, bb);
            if (r.verdict != Verdict::Equal) {
                JResult j = map_d294(r, req, o);
                j.words = words;
                return j;
            }
            // Callback delivery census (D307 false-equal #1 bound by join).
            if (!oa->cb_known || !ob->cb_known) {
                JResult j = make_res(Verdict::Unknown, "callback", "callback", req, o, -1, 0);
                j.words = words;
                return j;
            }
            const uint32_t ca[4] = {oa->cb_accepted, oa->cb_refused, oa->cb_suppressed,
                                    oa->cb_unattempted};
            const uint32_t cb[4] = {ob->cb_accepted, ob->cb_refused, ob->cb_suppressed,
                                    ob->cb_unattempted};
            for (uint32_t f = 0; f < 4; ++f) {
                if (ca[f] != cb[f]) {
                    JResult j = make_res(Verdict::Mismatch, "callback", "callback", req, o,
                                         -1, int32_t(f));
                    j.words = words;
                    return j;
                }
            }
            // Completion event after step frames (bound by join key).
            if (oa->completion_duplicate || ob->completion_duplicate) {
                JResult j = make_res(Verdict::Unknown, "join", "duplicate_completion", req, o,
                                     -1, 0);
                j.words = words;
                return j;
            }
            if (oa->completion_present != ob->completion_present) {
                JResult j = make_res(Verdict::Unknown, "completion", "completion", req, o, -1, 0);
                j.words = words;
                return j;
            }
            if (oa->completion_present && oa->completion_status != ob->completion_status) {
                JResult j = make_res(Verdict::Mismatch, "completion", "completion", req, o,
                                     -1, 1);
                j.words = words;
                return j;
            }
            // EOS / termination parameters.
            if (!oa->eos_known || !ob->eos_known) {
                JResult j = make_res(Verdict::Unknown, "commit_cancel", "eos", req, o, -1, 7);
                j.words = words;
                return j;
            }
            const uint32_t ea[5] = {oa->eos_id, oa->eos_hit, oa->max_tokens, oa->event_flags,
                                    oa->finished ? 1u : 0u};
            const uint32_t eb[5] = {ob->eos_id, ob->eos_hit, ob->max_tokens, ob->event_flags,
                                    ob->finished ? 1u : 0u};
            for (uint32_t f = 0; f < 5; ++f) {
                if (ea[f] != eb[f]) {
                    JResult j = make_res(Verdict::Mismatch, "commit_cancel", "eos", req, o,
                                         -1, int32_t(7 + f));
                    j.words = words;
                    return j;
                }
            }
            words += r.words;
        }
    }
    out.verdict = Verdict::Equal;
    out.stage = "none";
    out.sub = "-";
    out.words = words;
    return out;
}

inline JResult compare_replays(const JReplay &a, const JReplay &b) {
    JJoined ja = join_replay(a);
    JJoined jb = join_replay(b);
    JResult r = compare_joined(ja, jb);
    return r;
}

} // namespace d317

#endif
