// D222 bounded fixture: real structs/layout/callers from H ffi.rs + V/f15 kernels,
// 3-rank split (43104/43104/43072), 6 B pick exchange + optional 4 B shard xor,
// real spec_telemetry.hpp frames (v1 stock / v2 with decisions delta).
#include "spec_telemetry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace hmrt;
namespace telem = hmrt::spec_telem;

constexpr uint32_t kVocab = 129280;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kPrompt = 257;
constexpr uint32_t kCachedPrefix = 128;
constexpr uint32_t kMaxOrd = 180;

#define OUT "out"

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; \
    std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); } } while (0)

struct Ext { uint32_t off[3], size[3]; };
static Ext split_ext(uint32_t dim) {
    Ext e{};
    uint32_t blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    uint32_t off = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        e.size[r] = (base + (r < rem ? 1u : 0u)) * 32u;
        e.off[r] = off;
        off += e.size[r];
    }
    return e;
}

static uint32_t shared_tok(uint32_t o) { return (37u * o + 11u) % 257u; }

struct ArmSpec {
    std::string name;
    uint32_t split = 1000000;      // first ordinal whose token differs
    uint32_t hidden_score_ord = UINT32_MAX; // same token, owner rank +1 ULP
    uint32_t hidden_chk_ord = UINT32_MAX;   // same top1s, rank2 non-top +1 ULP
    uint32_t cache_swap_ord = UINT32_MAX;   // physical page swap, ranking same
    uint32_t mask_ord = UINT32_MAX;         // row kind/mask differs
    uint32_t prefix_cut_ord = UINT32_MAX;   // prefix cut/target differs at o==0
    uint32_t cut_delta = 0;
    uint32_t emitted_base = 0;              // parked/resume cumulative base
    uint32_t start_ordinal = 0;             // fixture capture window start
    uint32_t stop_after_ord = UINT32_MAX;   // truncated capture
    bool mixed_caller = false;              // H run_mixed_batch layout for decode rows
    bool eos_at_60 = false;
    uint32_t temp_bits_override = 0;
    uint32_t missing_rank = UINT32_MAX;     // omit rank
    bool duplicate_rank_swap = false;       // put rank2 token in rank1 range
};

static uint32_t arm_tok(const ArmSpec &a, uint32_t o) {
    uint32_t t = shared_tok(o);
    if (o >= a.split) t = (t + 1u + (o % 3u)) % 257u;
    return t;
}

struct RankPick { uint32_t tok, score_bits, chk; };
struct PickModel { RankPick r[3]; };

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// Exact source rule: owner rank carries the winner score; every other rank has a
// strictly smaller local top1. hidden_score_ord shifts owner score by 1 ULP.
// shard checksum folds every local logit bits (non-top +1 ULP at hidden_chk_ord).
static PickModel make_pick(const ArmSpec &a, uint32_t o, const Ext &ext) {
    PickModel pm{};
    const uint32_t target = arm_tok(a, o);
    uint32_t owner = 0;
    for (uint32_t r = 0; r < 3; ++r)
        if (target >= ext.off[r] && target < ext.off[r] + ext.size[r]) owner = r;
    for (uint32_t r = 0; r < 3; ++r) {
        uint32_t tok;
        float score;
        if (r == owner) {
            tok = target;
            score = 10.0f + float((o + r) % 7u) * 0.125f;
            if (o == a.hidden_score_ord) score = std::nextafter(score, INFINITY);
        } else {
            uint32_t local = (mix32(o * 131u + r * 977u) % (ext.size[r] - 64u));
            // keep local tokens away from the owner token
            tok = ext.off[r] + local;
            if (tok == target) tok = ext.off[r] + ((local + 1u) % ext.size[r]);
            score = 8.0f + float((o + r) % 5u) * 0.25f;
        }
        uint32_t bits = dec_cap::fbits(score);
        uint32_t chk = 0;
        // bounded loop over the real shard width (43104/43104/43072)
        for (uint32_t li = 0; li < ext.size[r]; ++li) {
            uint32_t gtok = ext.off[r] + li;
            uint32_t vbits;
            if (gtok == tok) vbits = bits;
            else {
                float v = -2.0f + float((li * 3u + o * 7u + r) % 29u) * 0.0625f;
                if (o == a.hidden_chk_ord && r == 2 && li == 17u)
                    v = std::nextafter(v, INFINITY);
                vbits = dec_cap::fbits(v);
            }
            chk += mix32(vbits ^ (li * 0x9e3779b9u));
        }
        pm.r[r] = {tok, bits, chk};
    }
    if (a.missing_rank < 3) pm.r[a.missing_rank].tok = UINT32_MAX;
    if (a.duplicate_rank_swap) {
        // claim rank2 shard token as rank1 top1 (invalid local range)
        pm.r[1].tok = ext.off[2] + 5u;
    }
    return pm;
}

struct Binding {
    uint64_t prompt_lo = 0, prompt_hi = 0;
    uint32_t prompt_len = 0, prefix_tokens = 0, emitted_base = 0;
    uint32_t temp_bits, top_p_bits, top_k, seed_lo, seed_hi, eos_id, flags;
    bool operator==(const Binding &) const = default;
};
static Binding make_binding(const ArmSpec &a) {
    Binding b{};
    b.prompt_len = kPrompt;
    b.prefix_tokens = a.name.find("cached") == 0 ? kCachedPrefix : 0u;
    b.emitted_base = a.emitted_base;
    uint64_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < kPrompt; ++i) dec_cap::chain_step(lo, hi, shared_tok(i), i);
    b.prompt_lo = lo; b.prompt_hi = hi;
    float t = 0.0f;
    b.temp_bits = a.temp_bits_override ? a.temp_bits_override : dec_cap::fbits(t);
    b.top_p_bits = dec_cap::fbits(1.0f);
    b.top_k = 0; b.seed_lo = 0; b.seed_hi = 0; b.eos_id = 1; b.flags = 1;
    return b;
}

struct HEvent { uint32_t seq_id, slot_index, token_id, index, flags; uint64_t step_id; };

struct ArmCapture {
    ArmSpec spec;
    Binding bind;
    std::vector<dec_cap::DecisionRecord> rec;
    std::vector<HEvent> ev;
    std::vector<std::string> frames; // stock telemetry step lines
    std::vector<std::string> frames_delta;
    std::vector<uint32_t> frame_first_ord, frame_last_ord;
    std::vector<uint32_t> pages = std::vector<uint32_t>(8192, UINT32_MAX);
};

struct FileTelem : telem::SpecTelemetry {
    FILE *out = nullptr;
    bool finalize_step_queued(uint64_t n, int status, uint64_t end) {
        return finalize_step(out, n, status, end);
    }
};


// Build one arm through the exact H caller rule:
//  decode:  slot0 pos=last_pos, token_count=1, token_offset=slot, inline token=last_token
//  mixed :  slot0 prefill chunk (4 rows, emit on last), slot1 decode pos=last_pos,
//           token_offset=chunk; decode row index=4, rows=5, nslots=2
static ArmCapture build_arm(const ArmSpec &a) {
    ArmCapture c{};
    c.spec = a;
    c.bind = make_binding(a);
    const Ext ext = split_ext(kVocab);
    // prompt pages 0..2 allocated (prompt len 257 => 3 pages of 128)
    for (uint32_t p = 0; p < 3; ++p) c.pages[p] = 100u + p;
    uint32_t pages_allocated = 3;
    // history chain over prompt + emitted prefix
    uint64_t h_lo = c.bind.prompt_lo, h_hi = c.bind.prompt_hi;
    uint32_t h_len = kPrompt;
    // arm own emitted tokens (arm_tok sequence)
    std::vector<uint32_t> emitted;
    const uint32_t total = std::min<uint32_t>(kMaxOrd, a.stop_after_ord);
    for (uint32_t o = a.start_ordinal; o < total; ++o) {
        const uint32_t out_tok = arm_tok(a, o);
        while (h_len / kWindow >= pages_allocated) {
            c.pages[pages_allocated] = 100u + pages_allocated;
            ++pages_allocated;
        }
        if (o == a.cache_swap_ord && a.cache_swap_ord != UINT32_MAX) c.pages[1] = 777u;
        const bool mixed = a.mixed_caller;
        const uint32_t rows = mixed ? 5u : 1u;
        const uint32_t row_index = mixed ? 4u : 0u;
        const uint32_t nslots = mixed ? 2u : 1u;
        const uint32_t slot_index = mixed ? 1u : 0u;
        const uint32_t token_offset = mixed ? 4u : 0u;
        const uint32_t in_token = o == 0 ? shared_tok(kPrompt - 1u) : emitted.back();
        const uint32_t abs_pos = kPrompt + o - 1u;
        const uint32_t cell_kind = (a.mask_ord == o) ? 2u : 0u;
        const uint32_t mask = cell_kind == 0 ? 1u : 0u;
        const uint32_t row_flags = 3u;
        const PickModel pm = make_pick(a, o, ext);
        dec_cap::PickTrace pt{};
        for (uint32_t r = 0; r < 3; ++r) {
            pt.tok[r] = pm.r[r].tok;
            pt.score_bits[r] = pm.r[r].score_bits;
            pt.shard_chk[r] = pm.r[r].chk;
        }
        dec_cap::merge_pick(pt, 0);
        const uint32_t winner = pt.winner;
        CHECK(winner == out_tok || a.missing_rank < 3 || a.duplicate_rank_swap,
              "model winner %u != arm token %u at o=%u", winner, out_tok, o);
        dec_cap::DecisionRecord d{};
        d.run = 0xD222D222ULL;
        d.step_id = o + 1u;
        d.step_seq = o + 1u;
        d.rank = 0;
        d.seq_id = 7;
        d.slot = slot_index;
        d.engine_slot = 0;
        d.alloc_gen = 3;
        d.emitted = a.emitted_base + o;
        d.emitted_in_run = 0;
        d.prior_len = h_len;
        d.prior_lo = h_lo;
        d.prior_hi = h_hi;
        d.abs_pos = abs_pos;
        d.in_token = in_token;
        d.kind = cell_kind;
        d.row_flags = row_flags;
        d.mask = mask;
        d.row_index = row_index;
        d.rows = rows;
        d.slot_index = slot_index;
        d.nslots = nslots;
        d.token_offset = token_offset;
        d.token_count = 1;
        d.plan_flags = 4u;
        d.spec_cell = 0;
        uint64_t plo = 0, phi = 0;
        for (uint32_t p = 0; p <= abs_pos / kWindow && p < c.pages.size(); ++p) {
            if (c.pages[p] == UINT32_MAX) continue;
            uint64_t v = (uint64_t(p) << 32) | c.pages[p];
            plo = dec_cap::mix64(plo ^ v);
            phi = dec_cap::mix64(phi ^ (v * 0x9e3779b97f4a7c15ULL) ^ plo);
        }
        d.pages_used = abs_pos / kWindow + 1u;
        d.page_last = abs_pos / kWindow;
        d.pages_lo = plo;
        d.pages_hi = phi;
        d.prefix_scope = 0x51A0E5ULL;
        d.prefix_target = c.bind.prefix_tokens >= kWindow ? kWindow : 0u;
        d.prefix_id = c.bind.prefix_tokens ? 5u : UINT32_MAX;
        d.prefix_start = c.bind.prefix_tokens;
        d.prefix_end = c.bind.prefix_tokens;
        for (uint32_t k = 0; k < dec_cap::kCuts; ++k)
            d.prefix_cuts[k] =
                (k == 0 && c.bind.prefix_tokens && a.prefix_cut_ord != UINT32_MAX &&
                 o >= a.prefix_cut_ord) ? (kWindow + a.cut_delta) : 0u;
        uint64_t pdig_lo = 0, pdig_hi = 0;
        for (uint32_t i = 0; i < kPrompt; ++i)
            dec_cap::chain_step(pdig_lo, pdig_hi, shared_tok(i), i);
        d.prefix_digest_lo = pdig_lo;
        d.prefix_digest_hi = pdig_hi;
        d.temp_bits = c.bind.temp_bits;
        d.top_p_bits = c.bind.top_p_bits;
        d.top_k = c.bind.top_k;
        d.max_tokens = 0;
        d.eos_id = (a.eos_at_60 && o == 60u) ? out_tok : 1u;
        d.sp_flags = c.bind.flags;
        d.seed = 0;
        d.draft_source = 0;
        d.external_source = 0;
        d.pick = pt;
        d.out_token = out_tok;
        d.event_flags = (o == 0 ? 1u : 0u) | (d.eos_id == out_tok ? 2u : 0u);
        d.eos_hit = d.eos_id == out_tok ? 1u : 0u;
        d.tier = 1;
        c.rec.push_back(d);
        HEvent ev{};
        ev.seq_id = 7;
        ev.slot_index = slot_index;
        ev.token_id = out_tok;
        ev.index = d.emitted;
        ev.flags = d.event_flags;
        ev.step_id = d.step_id;
        c.ev.push_back(ev);
        emitted.push_back(out_tok);
        dec_cap::chain_step(h_lo, h_hi, out_tok, abs_pos + 1u);
        ++h_len;
    }
    return c;
}

// Simpler per-step frame builder accurate for both v1 (stock) and v2 (delta).
static void build_frames(ArmCapture &c) {
    c.frames.clear(); c.frames_delta.clear();
    c.frame_first_ord.clear(); c.frame_last_ord.clear();
    FileTelem tele;
    tele.configure(true, 0xD222D222ULL);
    for (size_t i = 0; i < c.rec.size(); ++i) {
        const auto &d = c.rec[i];
        for (int delta = 0; delta < 2; ++delta) {
            FILE *f = std::tmpfile();
            tele.out = f;
            tele.begin_step_at(uint64_t(i + 1) * 1000000ULL);
            tele.begin_plan(d.rows);
            tele.add_stream(0, 0, 1, true, telem::DraftSource::None, d.alloc_gen);
            telem::TokenDelivery del{1, 0, 0, 0};
            tele.complete_plain(0, 1, false, d.alloc_gen, &del);
            if (delta) tele.note_decision(d);
            tele.finalize_step_queued(i + 1, 0, uint64_t(i + 1) * 1000000ULL);
            std::fflush(f);
            long pos = std::ftell(f);
            std::rewind(f);
            std::string line(size_t(pos), '\0');
            (void)std::fread(line.data(), 1, line.size(), f);
            std::fclose(f);
            if (!line.empty() && line.back() == '\n') line.pop_back();
            (delta ? c.frames_delta : c.frames).push_back(line);
        }
        c.frame_first_ord.push_back(uint32_t(i));
        c.frame_last_ord.push_back(uint32_t(i));
    }
    tele.out = nullptr;
}

// ---------------- comparators ----------------
enum class Status { NO_DIVERGENCE, FIRST_MISMATCH, REJECTED };
struct Diff {
    Status st = Status::NO_DIVERGENCE;
    int ordinal = -1;
    std::string boundary, field, reject;
};

static bool in_rank_range(uint32_t tok, uint32_t r, const Ext &e) {
    return tok != UINT32_MAX && tok >= e.off[r] && tok < e.off[r] + e.size[r];
}


struct CompareOpts { int tier = 1; bool check_layout = false; bool use_frames = false; };

// Contract comparator (ignores layout step_id/step_seq/row/slot counts; layout
// tracked separately). Order: binding -> plan/input -> cache/prefix -> sampler ->
// pick A -> checksum B -> token/flags.
static Diff compare_capture(const ArmCapture &A, const ArmCapture &B,
                            const CompareOpts &opt = {}) {
    Diff r{};
    if (!(A.bind == B.bind)) {
        r.st = Status::REJECTED; r.reject = "BINDING_MISMATCH"; r.boundary = "binding";
        return r;
    }
    const Ext ext = split_ext(kVocab);
    const uint32_t n = std::min(A.rec.size(), B.rec.size());
    if (A.rec.size() != B.rec.size()) {
        r.st = Status::REJECTED; r.reject = "TRUNCATED_OR_LENGTH"; r.boundary = "capture";
        r.ordinal = int(n);
        return r;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const auto &a = A.rec[i], &b = B.rec[i];
        int ord = int(a.emitted - A.bind.emitted_base);
        if (ord != int(b.emitted - B.bind.emitted_base)) {
            r.st = Status::REJECTED; r.reject = "ORDINAL_MISMATCH"; r.ordinal = ord; return r;
        }
        // rank validation first (reject malformed capture)
        for (int arm = 0; arm < 2; ++arm) {
            const auto &d = arm ? b : a;
            for (uint32_t q = 0; q < 3; ++q) {
                if (!(d.pick.ranks_present & (1u << q)) || d.pick.tok[q] == UINT32_MAX) {
                    r.st = Status::REJECTED; r.reject = "MISSING_RANK"; r.ordinal = ord;
                    r.field = "rank" + std::to_string(q); return r;
                }
                if (!in_rank_range(d.pick.tok[q], q, ext)) {
                    r.st = Status::REJECTED; r.reject = "RANK_RANGE"; r.ordinal = ord;
                    r.field = "rank" + std::to_string(q); return r;
                }
            }
        }
        auto hit = [&](const std::string &boundary, const std::string &field) {
            r.st = Status::FIRST_MISMATCH; r.ordinal = ord; r.boundary = boundary; r.field = field;
            return r;
        };
        // 1. input history / row state / mask
        if (a.prior_len != b.prior_len) return hit("input", "prior_len");
        if (a.prior_lo != b.prior_lo || a.prior_hi != b.prior_hi) return hit("input", "prior_digest");
        if (a.abs_pos != b.abs_pos) return hit("input", "abs_pos");
        if (a.in_token != b.in_token) return hit("input", "in_token");
        if (a.kind != b.kind) return hit("input", "kind");
        if (a.mask != b.mask) return hit("mask", "mask");
        if ((a.row_flags & 2u) != (b.row_flags & 2u)) return hit("mask", "emit_flag");
        // 2. cache position / pages
        if (a.pages_lo != b.pages_lo || a.pages_hi != b.pages_hi)
            return hit("cache", "pages_digest");
        if (a.pages_used != b.pages_used) return hit("cache", "pages_used");
        // 3. prefix attachment
        if (a.prefix_scope != b.prefix_scope) return hit("prefix", "scope");
        if (a.prefix_target != b.prefix_target) return hit("prefix", "target");
        if (a.prefix_id != b.prefix_id) return hit("prefix", "id");
        if (a.prefix_start != b.prefix_start) return hit("prefix", "start");
        if (a.prefix_end != b.prefix_end) return hit("prefix", "end");
        if (a.prefix_digest_lo != b.prefix_digest_lo || a.prefix_digest_hi != b.prefix_digest_hi)
            return hit("prefix", "digest");
        for (uint32_t k = 0; k < dec_cap::kCuts; ++k)
            if (a.prefix_cuts[k] != b.prefix_cuts[k]) return hit("prefix", "cut");
        // 4. sampler / EOS / draft source
        if (a.temp_bits != b.temp_bits) return hit("sampler", "temperature");
        if (a.top_p_bits != b.top_p_bits) return hit("sampler", "top_p");
        if (a.top_k != b.top_k) return hit("sampler", "top_k");
        if (a.seed != b.seed) return hit("sampler", "seed");
        if (a.eos_id != b.eos_id) return hit("eos", "eos_id");
        if (a.sp_flags != b.sp_flags) return hit("sampler", "flags");
        if (a.plan_flags != b.plan_flags) return hit("plan", "plan_flags");
        if (a.draft_source != b.draft_source || a.external_source != b.external_source)
            return hit("plan", "draft_source");
        // 5. per-rank pick (Tier A: token+score exact bits; Tier B adds shard chk)
        for (uint32_t q = 0; q < 3; ++q) {
            if (a.pick.tok[q] != b.pick.tok[q]) return hit("pick", "rank_tok" + std::to_string(q));
            if (a.pick.score_bits[q] != b.pick.score_bits[q])
                return hit("pick", "rank_score" + std::to_string(q));
        }
        if (a.pick.winner != b.pick.winner || a.pick.winner_rank != b.pick.winner_rank)
            return hit("pick", "winner");
        if (opt.tier >= 2)
            for (uint32_t q = 0; q < 3; ++q)
                if (a.pick.shard_chk[q] != b.pick.shard_chk[q])
                    return hit("vector", "rank_chk" + std::to_string(q));
        // 6. emitted token / flags
        if (a.out_token != b.out_token) return hit("token", "out_token");
        if (a.event_flags != b.event_flags) return hit("token", "event_flags");
        if (a.eos_hit != b.eos_hit) return hit("token", "eos_hit");
        if (opt.check_layout) {
            if (a.row_index != b.row_index || a.rows != b.rows)
                return hit("layout", "row_layout");
            if (a.slot_index != b.slot_index || a.nslots != b.nslots)
                return hit("layout", "slot_layout");
            if (a.token_offset != b.token_offset) return hit("layout", "token_offset");
            if (a.step_id != b.step_id) return hit("layout", "step_id");
        }
    }
    r.st = Status::NO_DIVERGENCE;
    return r;
}

// Stock TokenRing/callback tape: relative index = event.index - emitted_base.
static Diff compare_stock_tokens(const ArmCapture &A, const ArmCapture &B) {
    Diff r{};
    if (A.ev.size() != B.ev.size()) {
        r.st = Status::REJECTED; r.reject = "TRUNCATED"; r.ordinal = int(std::min(A.ev.size(), B.ev.size()));
        return r;
    }
    for (size_t i = 0; i < A.ev.size(); ++i) {
        const auto &a = A.ev[i], &b = B.ev[i];
        int ord = int((a.index - A.bind.emitted_base) - (b.index - B.bind.emitted_base));
        if (ord != 0) { r.st = Status::REJECTED; r.reject = "OFF_BY_ONE"; r.ordinal = int(i); return r; }
        if (a.token_id != b.token_id) {
            r.st = Status::FIRST_MISMATCH; r.ordinal = int(a.index - A.bind.emitted_base);
            r.boundary = "callback"; r.field = "token_id"; return r;
        }
        if (a.flags != b.flags) {
            r.st = Status::FIRST_MISMATCH; r.ordinal = int(a.index - A.bind.emitted_base);
            r.boundary = "callback"; r.field = "flags"; return r;
        }
    }
    r.st = Status::NO_DIVERGENCE;
    return r;
}

// Stock spec_telemetry semantic compare: take only fields present in v1 frames
// (strip step/step_seq/run/engine_steps/ms/device/status and schema). We compare
// the v1 frame text after normalizing those volatile fields by finding first
// differing byte delta between the two arm frame strings. Returns ordinal from
// frame bounds if any difference else -1.
static int compare_stock_frames(const ArmCapture &A, const ArmCapture &B) {
    const size_t n = std::min(A.frames.size(), B.frames.size());
    for (size_t i = 0; i < n; ++i) {
        std::string a = A.frames[i], b = B.frames[i];
        // normalize step_seq/engine_steps/cumulative totals by cutting at "\"slots\":["
        // Semantic prefix up to slots is all identical for plain steps; compare all.
        // Different step ids make bytes differ only if counts differ; strip step numbers.
        auto strip = [](std::string s) {
            for (const char *key : {"\"engine_steps\":", "\"step\":", "\"wall_ms\":",
                                    "\"draft_ms\":", "\"draft_gen_ms\":", "\"verify_ms\":",
                                    "\"rollback_ms\":", "\"committed_per_ms\":",
                                    "\"delivered_accepted\":", "\"bytes_attempted\":",
                                    "\"records_attempted\":", "\"records_written\":",
                                    "\"bytes_written\":", "\"bytes_dropped\":"}) {
                size_t p = 0;
                while ((p = s.find(key, p)) != std::string::npos) {
                    size_t q = p + std::strlen(key);
                    while (q < s.size() && (std::isdigit((unsigned char)s[q]) ||
                                            s[q] == '.' || s[q] == '-')) ++q;
                    s.replace(p, q - p, key + std::string("*"));
                    p += std::strlen(key) + 1;
                }
            }
            return s;
        };
        if (strip(a) != strip(b)) return int(i);
    }
    return -1;
}

static void write_file(const std::string &path, const std::string &s) {
    std::ofstream f(path, std::ios::binary);
    f << s;
}

int main() {
    std::filesystem::create_directories(OUT);
    // ---- real-struct size bindings ----
    static_assert(sizeof(HEvent) == 32); // 5x u32 + u64 (subset of 40 B C ABI)
    // real ABI sizes from halomesh_engine.h (bound in bind step): HmTokenEvent 40 B,
    // HmStepSlot 48 B, HmStepBatch 13560 B, TokenSlot 16 B.
    const size_t rec_size = sizeof(dec_cap::DecisionRecord);
    char sample[1024];
    ArmSpec base; base.name = "cold_stock";
    ArmCapture A = build_arm(base);
    build_frames(A);
    size_t json_len = dec_cap::render_json(sample, sizeof(sample), A.rec[0]);
    CHECK(json_len > 0 && json_len < sizeof(sample), "render len %zu", json_len);

    // ---- 1. cold 165 + hidden score drift 37 + hidden checksum 11 + cache 20 ----
    ArmSpec b_cold; b_cold.name = "cold_cand";
    b_cold.split = 165; b_cold.hidden_score_ord = 37; b_cold.hidden_chk_ord = 11;
    ArmCapture Bc = build_arm(b_cold); build_frames(Bc);
    auto r_stock = compare_stock_tokens(A, Bc);
    CHECK(r_stock.st == Status::FIRST_MISMATCH && r_stock.ordinal == 165,
          "stock cold first token %d", r_stock.ordinal);
    auto r_t1 = compare_capture(A, Bc, {1});
    CHECK(r_t1.st == Status::FIRST_MISMATCH && r_t1.ordinal == 37 && r_t1.boundary == "pick" &&
              r_t1.field.rfind("rank_score", 0) == 0,
          "tierA cold first %d %s %s", r_t1.ordinal, r_t1.boundary.c_str(), r_t1.field.c_str());
    auto r_t2 = compare_capture(A, Bc, {2});
    CHECK(r_t2.st == Status::FIRST_MISMATCH && r_t2.ordinal == 11 && r_t2.boundary == "vector",
          "tierB cold first %d %s %s", r_t2.ordinal, r_t2.boundary.c_str(), r_t2.field.c_str());
    auto r_frames = compare_stock_frames(A, Bc);
    CHECK(r_frames < 0, "stock v1 frames unexpectedly differ at %d", r_frames);

    // ---- 2. cached 120 + cache swap 20 (+ hidden chk 11) ----
    ArmSpec c1; c1.name = "cached_stock"; c1.emitted_base = 40; c1.start_ordinal = 0;
    ArmSpec c2; c2.name = "cached_cand"; c2.emitted_base = 40; c2.split = 120;
    c2.cache_swap_ord = 20; c2.hidden_chk_ord = 11;
    ArmCapture C1 = build_arm(c1); build_frames(C1);
    ArmCapture C2 = build_arm(c2); build_frames(C2);
    auto rc_stock = compare_stock_tokens(C1, C2);
    CHECK(rc_stock.st == Status::FIRST_MISMATCH && rc_stock.ordinal == 120,
          "stock cached first token %d", rc_stock.ordinal);
    auto rc_t1 = compare_capture(C1, C2, {1});
    CHECK(rc_t1.st == Status::FIRST_MISMATCH && rc_t1.ordinal == 20 && rc_t1.boundary == "cache",
          "tierA cached first %d %s %s", rc_t1.ordinal, rc_t1.boundary.c_str(), rc_t1.field.c_str());
    auto rc_t2 = compare_capture(C1, C2, {2});
    CHECK(rc_t2.st == Status::FIRST_MISMATCH && rc_t2.ordinal == 11 && rc_t2.boundary == "vector",
          "tierB cached first %d %s", rc_t2.ordinal, rc_t2.boundary.c_str());

    // ---- 3. same ranking different cache only (tokens identical through 180) ----
    ArmSpec k1; k1.name = "cache_same";
    ArmSpec k2; k2.name = "cache_diff"; k2.cache_swap_ord = 0;
    ArmCapture K1 = build_arm(k1); build_frames(K1);
    ArmCapture K2 = build_arm(k2); build_frames(K2);
    CHECK(compare_stock_tokens(K1, K2).st == Status::NO_DIVERGENCE, "cache-only stock sees equal");
    auto rk = compare_capture(K1, K2, {1});
    CHECK(rk.st == Status::FIRST_MISMATCH && rk.ordinal == 0 && rk.boundary == "cache",
          "cache-only tierA %d %s", rk.ordinal, rk.boundary.c_str());

    // ---- 4. hidden score only: same token from ordinal 0..164 ----
    ArmSpec h1; h1.name = "hid_score";
    ArmSpec h2; h2.name = "hid_score2"; h2.hidden_score_ord = 37;
    ArmCapture H1 = build_arm(h1); ArmCapture H2 = build_arm(h2);
    CHECK(compare_stock_tokens(H1, H2).st == Status::NO_DIVERGENCE, "hidden score tokens equal");
    auto rh = compare_capture(H1, H2, {1});
    CHECK(rh.st == Status::FIRST_MISMATCH && rh.ordinal == 37 && rh.boundary == "pick" &&
              rh.field.rfind("rank_score", 0) == 0,
          "hidden score tierA %d %s %s", rh.ordinal, rh.boundary.c_str(), rh.field.c_str());

    // ---- 5. deep vector drift at fixed top1: Tier A misses, Tier B catches ----
    ArmSpec v1; v1.name = "vec_a";
    ArmSpec v2; v2.name = "vec_b"; v2.hidden_chk_ord = 11;
    ArmCapture V1 = build_arm(v1); ArmCapture V2 = build_arm(v2);
    CHECK(compare_capture(V1, V2, {1}).st == Status::NO_DIVERGENCE, "tierA misses non-top drift");
    auto rv = compare_capture(V1, V2, {2});
    CHECK(rv.st == Status::FIRST_MISMATCH && rv.ordinal == 11 && rv.boundary == "vector",
          "tierB vector %d %s", rv.ordinal, rv.boundary.c_str());

    // ---- 6. decode vs mixed caller layout equivalence ----
    ArmSpec m1; m1.name = "mix_a";
    ArmSpec m2; m2.name = "mix_b"; m2.mixed_caller = true;
    ArmCapture M1 = build_arm(m1); ArmCapture M2 = build_arm(m2);
    auto rm_contract = compare_capture(M1, M2, {2, false});
    CHECK(rm_contract.st == Status::NO_DIVERGENCE, "decode vs mixed contract equal");
    auto rm_layout = compare_capture(M1, M2, {2, true});
    CHECK(rm_layout.st == Status::FIRST_MISMATCH && rm_layout.boundary == "layout",
          "layout flagged when requested: %s", rm_layout.boundary.c_str());

    // ---- 7. mask/kind negative control + prefix cut ----
    ArmSpec mk1; mk1.name = "mask_a";
    ArmSpec mk2; mk2.name = "mask_b"; mk2.mask_ord = 5;
    ArmCapture MK1 = build_arm(mk1); ArmCapture MK2 = build_arm(mk2);
    auto rmk = compare_capture(MK1, MK2, {1});
    CHECK(rmk.st == Status::FIRST_MISMATCH && rmk.ordinal == 5 &&
              (rmk.boundary == "input" || rmk.boundary == "mask"),
          "mask mismatch %d %s", rmk.ordinal, rmk.boundary.c_str());
    ArmSpec p1; p1.name = "cached_px";
    ArmSpec p2; p2.name = "cached_py"; p2.prefix_cut_ord = 0; p2.cut_delta = 128;
    ArmCapture P1 = build_arm(p1); ArmCapture P2 = build_arm(p2);
    auto rp = compare_capture(P1, P2, {1});
    CHECK(rp.st == Status::REJECTED || (rp.st == Status::FIRST_MISMATCH && rp.ordinal == 0),
          "prefix cut %d %s %s", rp.ordinal, rp.boundary.c_str(), rp.reject.c_str());

    // ---- 8. EOS stop ----
    ArmSpec e1; e1.name = "eos_a"; e1.eos_at_60 = true;
    ArmSpec e2; e2.name = "eos_b"; e2.eos_at_60 = true;
    ArmCapture E1 = build_arm(e1); ArmCapture E2 = build_arm(e2);
    CHECK(compare_capture(E1, E2, {2}).st == Status::NO_DIVERGENCE, "eos same arm equal");
    CHECK(E1.rec[60].event_flags == 2u && E1.rec[60].eos_hit == 1u, "eos flags at 60");

    // ---- 9. rank capture failures ----
    ArmSpec q1; q1.name = "rank_a";
    ArmSpec q2; q2.name = "rank_b"; q2.missing_rank = 2;
    ArmCapture Q1 = build_arm(q1); ArmCapture Q2 = build_arm(q2);
    auto rq = compare_capture(Q1, Q2, {1});
    CHECK(rq.st == Status::REJECTED && rq.reject == "MISSING_RANK", "missing rank %s", rq.reject.c_str());
    ArmSpec q3; q3.name = "rank_c"; q3.duplicate_rank_swap = true;
    ArmCapture Q3 = build_arm(q3);
    auto rq3 = compare_capture(Q1, Q3, {1});
    CHECK(rq3.st == Status::REJECTED && rq3.reject == "RANK_RANGE", "bad rank range %s", rq3.reject.c_str());

    // ---- 10. truncated capture ----
    ArmSpec t2; t2.name = "trunc"; t2.stop_after_ord = 100;
    ArmCapture T2 = build_arm(t2);
    auto rt = compare_capture(A, T2, {1});
    CHECK(rt.st == Status::REJECTED && rt.reject == "TRUNCATED_OR_LENGTH", "trunc %s", rt.reject.c_str());

    // ---- 11. sampler mismatch (binding) ----
    ArmSpec s2; s2.name = "cold_cand"; s2.temp_bits_override = dec_cap::fbits(0.7f);
    ArmCapture S2 = build_arm(s2);
    auto rs = compare_capture(A, S2, {1});
    CHECK(rs.st == Status::REJECTED && rs.reject == "BINDING_MISMATCH", "sampler %s", rs.reject.c_str());

    // ---- 12. emitted_base off-by-one control ----
    ArmSpec ob; ob.name = "cached_stock"; ob.emitted_base = 41;
    ArmCapture OB = build_arm(ob);
    auto ro = compare_capture(C1, OB, {1});
    CHECK(ro.st == Status::REJECTED && (ro.reject == "BINDING_MISMATCH" || ro.reject == "ORDINAL_MISMATCH"),
          "base shift %s", ro.reject.c_str());
    // stock tape catches off-by-one relative index
    ArmSpec ob2; ob2.name = "cached_stock"; ob2.emitted_base = 41;
    ArmCapture OB2 = build_arm(ob2);
    // same tokens but engine index shifted +1 -> relative mapping still same;
    // emulate wrong H emitted_base=40 with engine index +1 -> OFF_BY_ONE
    OB2.bind.emitted_base = 40;
    for (auto &e : OB2.ev) e.index += 1;
    CHECK(compare_stock_tokens(C1, OB2).reject == "OFF_BY_ONE", "stock off by one");

    // ---- 13. tie-break rule exactness (same score -> smaller token wins) ----
    dec_cap::PickTrace tie{};
    tie.tok[0] = 100; tie.score_bits[0] = dec_cap::fbits(5.0f);
    tie.tok[1] = 50; tie.score_bits[1] = dec_cap::fbits(5.0f);
    tie.tok[2] = 70; tie.score_bits[2] = dec_cap::fbits(4.9999f);
    dec_cap::merge_pick(tie, 0);
    CHECK(tie.winner == 50 && tie.winner_rank == 1, "tie-break winner %u rank %u", tie.winner, tie.winner_rank);

    // ---- 14. repeat determinism ----
    ArmSpec rep = base; ArmCapture A2 = build_arm(rep);
    bool same_bytes = A.rec.size() == A2.rec.size();
    for (size_t i = 0; same_bytes && i < A.rec.size(); ++i) {
        char x[1024], y[1024];
        size_t xn = dec_cap::render_json(x, sizeof(x), A.rec[i]);
        size_t yn = dec_cap::render_json(y, sizeof(y), A2.rec[i]);
        same_bytes = xn == yn && std::memcmp(x, y, xn) == 0;
    }
    CHECK(same_bytes, "same arm repeat not byte identical");

    // ---- 15. long-history > TokenHistory ring (409601 prompt): digest only, bounded ----
    {
        uint64_t lo = 0, hi = 0;
        for (uint32_t p = 0; p < 409601u; ++p)
            dec_cap::chain_step(lo, hi, shared_tok(p % 257u), p);
        uint64_t lo2 = lo, hi2 = hi;
        dec_cap::chain_step(lo2, hi2, shared_tok(0), 409601u);
        CHECK((lo != lo2 || hi != hi2) && lo2 != 0 && hi2 != 0, "long chain moves");
    }

    // ---- outputs ----
    {
        std::ofstream o(OUT "/frames_cold_stock.jsonl");
        for (auto &l : A.frames) o << l << "\n";
        std::ofstream d(OUT "/frames_cold_delta.jsonl");
        for (auto &l : A.frames_delta) d << l << "\n";
    }
    auto diff_json = [](const Diff &d) {
        char b[256];
        std::snprintf(b, sizeof(b),
                      "{\"status\":\"%s\",\"ordinal\":%d,\"boundary\":\"%s\",\"field\":\"%s\",\"reject\":\"%s\"}",
                      d.st == Status::NO_DIVERGENCE ? "NO_DIVERGENCE" :
                      d.st == Status::FIRST_MISMATCH ? "FIRST_MISMATCH" : "REJECTED",
                      d.ordinal, d.boundary.c_str(), d.field.c_str(), d.reject.c_str());
        return std::string(b);
    };
    std::string res = "{\n";
    res += " \"record_bytes\":" + std::to_string(rec_size) + ",\n";
    res += " \"record_json_bytes\":" + std::to_string(json_len) + ",\n";
    res += " \"wire_tierA_extra_bytes\":0,\n \"wire_tierB_extra_per_rank_pick\":4,\n";
    res += " \"cold_stock\":" + diff_json(r_stock) + ",\n";
    res += " \"cold_tierA\":" + diff_json(r_t1) + ",\n";
    res += " \"cold_tierB\":" + diff_json(r_t2) + ",\n";
    res += " \"cached_stock\":" + diff_json(rc_stock) + ",\n";
    res += " \"cached_tierA\":" + diff_json(rc_t1) + ",\n";
    res += " \"cached_tierB\":" + diff_json(rc_t2) + ",\n";
    res += " \"cache_only_tierA\":" + diff_json(rk) + ",\n";
    res += " \"hidden_score_tierA\":" + diff_json(rh) + ",\n";
    res += " \"vector_tierA\":" + diff_json(compare_capture(V1, V2, {1})) + ",\n";
    res += " \"vector_tierB\":" + diff_json(rv) + ",\n";
    res += " \"mixed_contract\":" + diff_json(rm_contract) + ",\n";
    res += " \"mixed_layout\":" + diff_json(rm_layout) + ",\n";
    res += " \"mask\":" + diff_json(rmk) + ",\n";
    res += " \"prefix_cut\":" + diff_json(rp) + ",\n";
    res += " \"missing_rank\":" + diff_json(rq) + ",\n";
    res += " \"rank_range\":" + diff_json(rq3) + ",\n";
    res += " \"truncated\":" + diff_json(rt) + ",\n";
    res += " \"sampler_mismatch\":" + diff_json(rs) + ",\n";
    res += " \"base_shift\":" + diff_json(ro) + ",\n";
    res += " \"stock_frames_cold_first_diff\":" + std::to_string(r_frames) + ",\n";
    res += " \"checks\":" + std::to_string(g_checks) + ",\"failed\":" + std::to_string(g_failed) + "\n}\n";
    write_file(OUT "/result.json", res);

    std::printf("D222 fixture checks=%d failed=%d rec=%zu json=%zu\n", g_checks, g_failed,
                rec_size, json_len);
    std::printf("stock cold=%d cached=%d | tierA cold=%d(%s) cached=%d(%s) | tierB cold=%d(%s) cached=%d(%s)\n",
                r_stock.ordinal, rc_stock.ordinal, r_t1.ordinal, r_t1.field.c_str(),
                rc_t1.ordinal, rc_t1.field.c_str(), r_t2.ordinal, r_t2.field.c_str(),
                rc_t2.ordinal, rc_t2.field.c_str());
    return g_failed ? 1 : 0;
}
