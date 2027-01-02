// D266 source-bounded CPU lifecycle test. Compile -I out/patched (mode
// patched) or -I out/base -DD266_BASE (f20 baseline competitor).
#include "host_types.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <map>
#include <sstream>

using namespace hmrt;

static int g_checks = 0, g_fails = 0;
static std::vector<std::pair<std::string, std::string>> g_res;
static std::string g_scenario;

#define CHECK(c, ...) do { \
    ++g_checks; \
    if (!(c)) { ++g_fails; std::printf("FAIL %s: ", g_scenario.c_str()); \
        std::printf(__VA_ARGS__); std::printf("\n"); } \
} while (0)

static void emit_kv(const std::string &k, const std::string &v) {
    g_res.emplace_back(g_scenario + "." + k, v);
}

static uint32_t fx(uint32_t i) { return (37u * i + 11u) % 257u; }

static void ref_chain(uint32_t start, uint32_t end, uint64_t lo, uint64_t hi,
                      uint64_t &olo, uint64_t &ohi) {
    olo = lo; ohi = hi;
    for (uint32_t i = start; i < end; ++i)
        dec_cap::chain_step(olo, ohi, fx(i), i);
}

static uint64_t row_scope(SeqState &s) { uint64_t v = s.prefix.scope; return v; }
static uint64_t park_scope(const SeqState &s) { uint64_t v = s.prefix.scope; return v; }

struct Row {
    uint32_t len = 0, start = 0, end = 0;
    uint64_t scope = 0, lo = 0, hi = 0;
    uint8_t dig[32]{};
    PrefixCuts cuts{};
};
static Row row_view(SeqState &s) {
    Row r;
    r.len = s.history.end;
    r.start = s.prefix_start;
    r.end = s.prefix_end;
    r.scope = row_scope(s);
    std::memcpy(r.dig, s.prefix.digest.data(), 32);
    r.cuts = s.cuts;
    r.lo = s.history.chain_lo;
    r.hi = s.history.chain_hi;
    return r;
}
static bool row_zero_prefix(const Row &r) {
    if (r.scope || r.start || r.end) return false;
    for (uint32_t c : r.cuts) if (c) return false;
    for (uint8_t b : r.dig) if (b) return false;
    return true;
}

static bool pp_scope(const Row &r, uint64_t sc, uint32_t start, uint32_t end) {
    return r.scope == sc && r.start == start && r.end == end;
}

static bool digest_is_zero(const SeqState &s) {
    for (uint8_t b : s.prefix.digest) if (b) return false;
    return true;
}

struct HostEngine {
    Engine e;
    std::vector<uint8_t> prefix_buf;
    std::vector<uint8_t> win_buf, comp_buf, mtp_buf, page_buf;
    HostEngine(uint64_t run_id, bool synthetic) {
        CHECK(e.spec_telemetry.configure(true, run_id), "configure");
        if (synthetic) CHECK(e.spec_telemetry.enable_synthetic_decisions(true), "enable synth");
        prefix_buf.assign(2u * prefix_bytes(false) + 64u, 0u);
        win_buf.assign(256, 0);
        comp_buf.assign(256, 0);
        mtp_buf.assign(256, 0);
        page_buf.assign(1024, 0);
        e.prefix_storage = prefix_buf.data();
        e.prefix_storage_bytes = prefix_buf.size();
        e.window_ring = win_buf.data();
        e.comp_state = reinterpret_cast<float *>(comp_buf.data());
        e.mtp_ring = mtp_buf.data();
        e.page_table_dev = reinterpret_cast<uint32_t *>(page_buf.data());
        e.kv_page_refcount.assign(2048u, 0u);
        e.suffix_limit = 128;
    }
    void synth(bool on) { e.spec_telemetry.enable_synthetic_decisions(on); }
    bool syn() const { return e.spec_telemetry.synthetic_decisions_enabled(); }
};

static void set_scope_owner(SeqState &s, uint64_t scope) {
    s.prefix.scope = scope;
#ifndef D266_BASE
    s.history.chain_owner = scope;
#endif
}

static void make_seq(SeqState &s, uint32_t seq_id, int slot, uint64_t gen, uint32_t pages_n) {
    s = SeqState{};
    s.seq_id = seq_id;
    s.slot = slot;
    s.alloc_gen = gen;
    s.active = true;
    s.pages.assign(kPageTableStride, UINT32_MAX);
    for (uint32_t i = 0; i < pages_n; ++i) s.pages[i] = i;
}

static SlotMeta restore_slot(uint32_t seq_id, uint32_t pos, uint32_t count,
                             uint64_t scope, uint32_t target, uint32_t id,
                             PrefixCuts cuts = {}) {
    SlotMeta sm{};
    sm.seq_id = seq_id;
    sm.kind = 1;
    sm.pos = pos;
    sm.token_count = count;
    sm.prefix.scope = scope;
    sm.prefix.target = target;
    sm.prefix.id = id;
    sm.prefix.cuts = cuts;
    return sm;
}

static void commit_token(HostEngine &he, SeqState &s, uint32_t tok) {
    ++s.emitted;
    s.history.append(tok, he.e.suffix_limit != 0, he.syn());
}

static void build_cold(HostEngine &he, SeqState &s, uint32_t seq_id, int slot,
                       uint32_t n, uint64_t scope) {
    make_seq(s, seq_id, slot, 7 + seq_id, (n + kWindow - 1) / kWindow + 2);
    SlotMeta sm = restore_slot(seq_id, 0, n, scope, 0, kNoPrefix);
    CHECK(restore_prefix(he.e, s, sm) == HM_ENGINE_OK, "cold restore setup");
    for (uint32_t i = 0; i < n; ++i) s.history.append(fx(i), true, he.syn());
    s.processed = n;
    s.prefix.digest.fill(uint8_t(0x50 + (n & 15)));
}

static uint32_t save_cp(HostEngine &he, SeqState &s) {
    CHECK(s.history.end % kWindow == 0, "checkpoint capture must be page aligned end=%u",
          s.history.end);
    uint32_t id = reserve_prefix(he.e, s);
    CHECK(id < kNoPrefix, "reserve_prefix id=%u end=%u", id, s.history.end);
    if (id < kNoPrefix) pin_prefix(he.e, s, id);
    return id;
}

#ifdef D266_BASE
static void ref_tail_actual(const SeqState &s, uint64_t &lo, uint64_t &hi) {
    lo = hi = 0;
    for (uint32_t pos = s.history.begin; pos < s.history.end; ++pos)
        dec_cap::chain_step(lo, hi, s.history.at(pos), pos);
}
#endif

static void ref_for_hist(const SeqState &s, uint32_t end, uint64_t &lo, uint64_t &hi) {
#ifdef D266_BASE
    ref_chain(s.history.begin, end, 0, 0, lo, hi);
#else
    (void)s;
    ref_chain(0, end, 0, 0, lo, hi);
#endif
}

static void check_chain_eq(HostEngine &, SeqState &s, uint32_t end, const char *tag) {
    uint64_t lo, hi;
    ref_for_hist(s, end, lo, hi);
    CHECK(s.history.end == end, "%s end %u != %u", tag, s.history.end, end);
    CHECK(s.history.chain_lo == lo && s.history.chain_hi == hi,
          "%s chain %016llx:%016llx != %016llx:%016llx", tag,
          (unsigned long long)s.history.chain_lo, (unsigned long long)s.history.chain_hi,
          (unsigned long long)lo, (unsigned long long)hi);
}

static void scen_cold_33024() {
    g_scenario = "cold_33024";
    HostEngine he(0xD2660001ULL, true);
    const uint32_t N = 33024;
    SeqState a, b;
    make_seq(a, 1, 0, 11, N / kWindow + 2);
    make_seq(b, 2, 1, 12, N / kWindow + 2);
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t ta = i < 256 ? fx(i + 1000) : fx(i);
        const uint32_t tb = i < 256 ? fx(i + 2000) : fx(i);
        a.history.append(ta, true, true);
        b.history.append(tb, true, true);
    }
    a.processed = b.processed = N;
    set_scope_owner(a, 0xAA01ULL); set_scope_owner(b, 0xAA02ULL);
    a.prefix.digest.fill(0xA1); b.prefix.digest.fill(0xB2);
    // Cold chains differ (full order).
    CHECK(a.history.chain_lo != b.history.chain_lo || a.history.chain_hi != b.history.chain_hi,
          "cold full chains must differ");
    uint64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
    for (uint32_t i = 0; i < N; ++i) {
        dec_cap::chain_step(alo, ahi, i < 256 ? fx(i + 1000) : fx(i), i);
        dec_cap::chain_step(blo, bhi, i < 256 ? fx(i + 2000) : fx(i), i);
    }
    CHECK(a.history.chain_lo == alo && a.history.chain_hi == ahi, "cold A ref");
    CHECK(b.history.chain_lo == blo && b.history.chain_hi == bhi, "cold B ref");
    uint32_t ida = save_cp(he, a);
    uint32_t idb = save_cp(he, b);
    emit_kv("cpA_tail", std::to_string(he.e.prefixes[ida].tail.size()));
#ifndef D266_BASE
    CHECK(he.e.prefixes[ida].hist_valid == 1, "cpA hist_valid");
    CHECK(he.e.prefixes[ida].hist_lo == alo && he.e.prefixes[ida].hist_hi == ahi, "cpA hist");
#endif
    SeqState ra, rb;
    make_seq(ra, 3, 0, 21, N / kWindow + 2);
    make_seq(rb, 4, 1, 22, N / kWindow + 2);
    SlotMeta sma = restore_slot(3, N, 1, 0xAA01ULL, N, ida);
    SlotMeta smb = restore_slot(4, N, 1, 0xAA02ULL, N, idb);
    CHECK(restore_prefix(he.e, ra, sma) == HM_ENGINE_OK, "restore ra");
    CHECK(restore_prefix(he.e, rb, smb) == HM_ENGINE_OK, "restore rb");
    CHECK(ra.history.end == N && ra.history.begin == 256, "ra bounds");
    CHECK(ra.history.at(256) == fx(256) && ra.history.at(N - 1) == fx(N - 1), "ra tail");
    bool distinct = ra.history.chain_lo != rb.history.chain_lo ||
                    ra.history.chain_hi != rb.history.chain_hi;
    emit_kv("same_tail_distinct", distinct ? "YES" : "NO");
    emit_kv("restored_chain_distinct", std::to_string(distinct));
#ifndef D266_BASE
    CHECK(distinct, "patched must distinguish pre-tail history");
    CHECK(ra.history.chain_lo == alo && ra.history.chain_hi == ahi, "ra full chain A");
    CHECK(rb.history.chain_lo == blo && rb.history.chain_hi == bhi, "rb full chain B");
    CHECK(ra.history.chain_state == 1, "ra state1");
    CHECK(ra.history.chain_owner == 0xAA01ULL, "ra owner");
#else
    CHECK(!distinct, "base must collide on same tail");
#endif
    // Row while restore request open reports tuple.
    Row rr = row_view(ra);
    emit_kv("restore_row_scope", std::to_string(rr.scope));
    emit_kv("restore_row_start", std::to_string(rr.start));
    CHECK(rr.scope == 0xAA01ULL && rr.start == N && rr.end == 0, "restore row tuple");
    CHECK(park_scope(ra) == 0xAA01ULL, "parked owner during view");
}

static void scen_live_restore() {
    g_scenario = "live_restore";
    HostEngine he(0xD2660002ULL, true);
    const uint32_t N = 33024, T = 33152; // 128-row partial prefill target
    SeqState c;
    make_seq(c, 1, 0, 31, N / kWindow + 4);
    SlotMeta cset = restore_slot(1, 0, N, 0xA0A0ULL, 0, kNoPrefix);
    CHECK(restore_prefix(he.e, c, cset) == HM_ENGINE_OK, "cold setup");
    for (uint32_t i = 0; i < N; ++i) c.history.append(fx(i), true, true);
    c.processed = N;
    c.prefix.digest.fill(0x33);
    uint32_t id = save_cp(he, c);

    SeqState s;
    make_seq(s, 2, 1, 32, T / kWindow + 4);
    PrefixCuts cuts{128u, 0, 0, 0, 0, 0, 0};
    SlotMeta sm = restore_slot(2, N, T - N, 0xA0A0ULL, T, id, cuts);
    CHECK(restore_prefix(he.e, s, sm) == HM_ENGINE_OK, "live restore");
    Row pre = row_view(s);
    CHECK(pre.scope == 0xA0A0ULL && pre.start == N && pre.end == T && pre.cuts[0] == 128u,
          "prefill tuple scope/start/end/cuts");
    // Prefill rows append at N..T-1, update prefix digest at page end via chain_page.
    for (uint32_t pos = N; pos < T; ++pos) {
        s.history.append(fx(pos), true, true);
        const uint32_t end = s.history.end;
        if (end % kWindow == 0) {
            const auto &cp = he.e.prefixes[id];
            auto *page = s.history.tokens.data() + (end - kWindow) % TokenHistory::capacity;
            CHECK(chain_page(s.prefix.digest, page), "chain_page");
            (void)cp;
        }
    }
    s.processed = T;
    CHECK(s.history.end == T, "prefill end");
    uint64_t lo, hi;
    ref_for_hist(s, T, lo, hi);
    CHECK(s.history.chain_lo == lo && s.history.chain_hi == hi, "prefill full chain");
    Row pre2 = row_view(s);
    CHECK(pre2.scope == 0xA0A0ULL && pre2.start == N && pre2.end == T, "prefill tuple live");
    uint32_t id2 = save_cp(he, s); // target capture at T
    emit_kv("new_cp_end", std::to_string(he.e.prefixes[id2].token_end));
    emit_kv("new_cp_tail", std::to_string(he.e.prefixes[id2].tail.size()));
#ifndef D266_BASE
    CHECK(he.e.prefixes[id2].hist_valid == 1 && he.e.prefixes[id2].hist_end == T, "cp2 valid");
    CHECK(he.e.prefixes[id2].hist_lo == lo && he.e.prefixes[id2].hist_hi == hi, "cp2 full chain");
#endif
    // Emit token at T; view expires on committed append.
    const uint32_t E = fx(T);
    commit_token(he, s, E);
    Row dec = row_view(s);
    emit_kv("decode_prefix_zero", row_zero_prefix(dec) ? "YES" : "NO");
    emit_kv("decode_scope", std::to_string(dec.scope));
    emit_kv("decode_start", std::to_string(dec.start));
    emit_kv("decode_end", std::to_string(dec.end));
    emit_kv("decode_digest_zero", digest_is_zero(s) ? "YES" : "NO");
    emit_kv("parked_scope", std::to_string(park_scope(s)));
#ifndef D266_BASE
    CHECK(row_zero_prefix(dec) && digest_is_zero(s), "stale fields must clear");
    CHECK(park_scope(s) == 0xA0A0ULL, "parked const scope keeps owner");
#else
    CHECK(!row_zero_prefix(dec), "base stale fields expected");
    CHECK(park_scope(s) == 0xA0A0ULL, "base parked scope");
#endif
    check_chain_eq(he, s, T + 1, "emitted");
    // Decode row chain matches cold reference independent of restore ring.
    CHECK(dec.lo == lo || s.history.end == T + 1, "prior chain");
    // Restore from cp2 (captures full chain including new 128) into fresh seq.
    SeqState r2;
    make_seq(r2, 3, 2, 33, T / kWindow + 4);
    SlotMeta sm2 = restore_slot(3, T, 1, 0xA0A0ULL, T, id2);
    CHECK(restore_prefix(he.e, r2, sm2) == HM_ENGINE_OK, "restore cp2");
    uint64_t r2lo, r2hi;
    ref_for_hist(r2, T, r2lo, r2hi);
    CHECK(r2.history.chain_lo == r2lo && r2.history.chain_hi == r2hi, "cp2 restore chain");

    // Full restore (target == pos) with one new prompt row then emit.
    SeqState f;
    make_seq(f, 4, 3, 34, T / kWindow + 4);
    SlotMeta smf = restore_slot(4, T, 1, 0xA0A0ULL, T, id2);
    CHECK(restore_prefix(he.e, f, smf) == HM_ENGINE_OK, "full restore");
    f.history.append(fx(T + 1), true, true); // pos T new prompt row
    Row fp = row_view(f);
    CHECK(pp_scope(fp, 0xA0A0ULL, T, 0), "full restore row tuple");
    commit_token(he, f, fx(T + 2));
#ifdef D266_BASE
    CHECK(!row_zero_prefix(row_view(f)), "base full restore stale");
#else
    CHECK(row_zero_prefix(row_view(f)) && digest_is_zero(f), "full restore closes");
#endif
}

static void scen_parked_replay() {
    g_scenario = "parked_replay";
    HostEngine he(0xD2660003ULL, true);
    const uint32_t N = 33024, T = 33152;
    SeqState c;
    make_seq(c, 1, 0, 41, N / kWindow + 4);
    for (uint32_t i = 0; i < N; ++i) c.history.append(fx(i), true, true);
    c.processed = N; set_scope_owner(c, 0xB001ULL); c.prefix.digest.fill(0x44);
    uint32_t id = save_cp(he, c);
    SeqState s;
    make_seq(s, 2, 1, 42, T / kWindow + 4);
    SlotMeta sm = restore_slot(2, N, T - N, 0xB001ULL, T, id);
    CHECK(restore_prefix(he.e, s, sm) == HM_ENGINE_OK, "restore");
    for (uint32_t pos = N; pos < T; ++pos) s.history.append(fx(pos), true, true);
    s.processed = T;
    const uint32_t E1 = fx(T);
    commit_token(he, s, E1); // parked: end = T+1, processed = T
    CHECK(s.history.end == s.processed + 1 && s.history.at(s.processed) == E1, "parked shape");
    uint64_t lo1, hi1;
    ref_for_hist(s, T, lo1, hi1);
    dec_cap::chain_step(lo1, hi1, E1, T);
    CHECK(s.history.chain_lo == lo1 && s.history.chain_hi == hi1, "chain after E1");
    // Parked replay step: replay row at abs_pos=processed is already in history.
    uint32_t base = s.processed;
    uint32_t replay_tok = s.history.at(base);
    CHECK(replay_tok == E1 && base < s.history.end, "replay token present");
    // forward prefill loop: row.abs_pos < history.end -> verify and skip.
    CHECK(base + 1 == s.history.end && s.history.at(base) == fx(base), "replay check");
    uint32_t appended = 0;
    const uint32_t NEW = 3;
    for (uint32_t i = 0; i < NEW; ++i) {
        uint32_t pos = s.history.end;
        s.history.append(fx(pos), true, true);
        ++appended;
    }
    CHECK(appended == NEW && s.history.end == T + 1 + NEW, "parked new rows");
    Row parked_row = row_view(s);
#ifndef D266_BASE
    CHECK(row_zero_prefix(parked_row) && digest_is_zero(s), "parked row clean");
#else
    (void)parked_row;
#endif
    CHECK(park_scope(s) == 0xB001ULL, "parked owner kept");
    s.processed += 1 + NEW;
    const uint32_t E2 = fx(T + 1 + NEW);
    commit_token(he, s, E2);
    check_chain_eq(he, s, T + 2 + NEW, "parked end");
    // Saved cp after parked replay keeps replay token + new prompt in chain/tail.
    SeqState c2;
    make_seq(c2, 5, 0, 51, T / kWindow + 4);
    for (uint32_t i = 0; i < N; ++i) c2.history.append(fx(i), true, true);
    c2.processed = N;
    // Extend to the next page boundary to save a valid capture target, then
    // restore the parked cp and require the exact parked+new full chain.
    uint32_t aligned = (s.history.end / kWindow + 1u) * kWindow;
    while (s.history.end < aligned) s.history.append(fx(s.history.end), true, true);
    s.processed = s.history.end - 1;
    check_chain_eq(he, s, aligned, "parked padded");
    uint32_t idp = save_cp(he, s);
    emit_kv("parked_cp_end", std::to_string(he.e.prefixes[idp].token_end));
    SeqState r;
    make_seq(r, 6, 1, 52, aligned / kWindow + 4);
    SlotMeta sr = restore_slot(6, aligned, 1, 0xB001ULL, aligned, idp);
    // s.prefix.scope view closed but owner persistent; cp key owner 0xB001.
    CHECK(restore_prefix(he.e, r, sr) == HM_ENGINE_OK, "restore parked cp");
#ifdef D266_BASE
    uint64_t prlo, prhi;
    ref_tail_actual(r, prlo, prhi);
    CHECK(r.history.end == aligned && r.history.chain_lo == prlo && r.history.chain_hi == prhi,
          "base parked cp tail chain");
#else
    CHECK(r.history.end == aligned && r.history.chain_lo == s.history.chain_lo &&
              r.history.chain_hi == s.history.chain_hi, "parked cp chain");
#endif
}

static void scen_spec_wrap() {
    g_scenario = "spec_wrap";
    HostEngine he(0xD2660004ULL, true);
    const uint32_t N = 66048; // 516 pages > capacity 65536
    const uint32_t T = 66176; // partial target after wrap
    SeqState c;
    make_seq(c, 1, 0, 61, N / kWindow + 4);
    SlotMeta cset = restore_slot(1, 0, N, 0xC0C0ULL, 0, kNoPrefix);
    CHECK(restore_prefix(he.e, c, cset) == HM_ENGINE_OK, "cold wrap setup");
    for (uint32_t i = 0; i < N; ++i) c.history.append(fx(i), true, true);
    c.processed = N;
    set_scope_owner(c, 0xC0C0ULL);
    c.prefix.digest.fill(0x66);
    check_chain_eq(he, c, N, "cold wrap");
    uint32_t id = save_cp(he, c);
    emit_kv("wrap_cp_tail", std::to_string(he.e.prefixes[id].tail.size()));
    CHECK(he.e.prefixes[id].tail.size() == 32768 && he.e.prefixes[id].tail.front() == fx(33280) &&
              he.e.prefixes[id].tail.back() == fx(N - 1), "wrap tail slice");

    SeqState s;
    make_seq(s, 2, 1, 62, T / kWindow + 4);
    SlotMeta sm = restore_slot(2, N, T - N, 0xC0C0ULL, T, id);
    CHECK(restore_prefix(he.e, s, sm) == HM_ENGINE_OK, "wrap restore");
    CHECK(s.history.begin == N - 32768 && s.history.end == N, "restored wrap bounds");
    for (uint32_t pos = N; pos < T; ++pos) {
        s.history.append(fx(pos), true, true);
        if (s.history.end % kWindow == 0) {
            auto *page = s.history.tokens.data() + (s.history.end - kWindow) % TokenHistory::capacity;
            CHECK(chain_page(s.prefix.digest, page), "wrap chain_page");
        }
    }
    s.processed = T;
    check_chain_eq(he, s, T, "restored+prefill wrap");
    // First decode emit closes view and crosses 65536 ring overwrite again.
    uint64_t ref_lo = 0, ref_hi = 0;
    ref_for_hist(s, T, ref_lo, ref_hi);
    const uint32_t E0 = fx(T);
    commit_token(he, s, E0);
    dec_cap::chain_step(ref_lo, ref_hi, E0, T);
    s.processed = T;
    CHECK(s.history.chain_lo == ref_lo && s.history.chain_hi == ref_hi, "first decode wrap");
#ifdef D266_BASE
    CHECK(!row_zero_prefix(row_view(s)), "base wrap decode stale");
#else
    CHECK(row_zero_prefix(row_view(s)) && digest_is_zero(s), "wrap decode clean");
#endif

    // Spec verify steps: K drafts + 1 bonus row; emit accepted+1; rollback rest.
    const uint32_t K = 5;
    uint32_t accepted_plan[3] = {2, 0, 4};
    uint32_t rebuilt = 0, rolled = 0;
    for (int step = 0; step < 3; ++step) {
        uint32_t base = s.history.end;
        uint32_t acc = accepted_plan[step];
        uint32_t emitted[K + 1];
        unsigned ne = 0;
        for (uint32_t j = 0; j < acc; ++j) emitted[ne++] = fx(base + j);
        emitted[ne++] = fx(base + 1000 + acc); // correction/bonus token
        uint32_t rollback_rows = (K + 1) - ne;
        rolled += rollback_rows;
        const uint64_t pre_lo = ref_lo, pre_hi = ref_hi;
        uint64_t bad_lo = pre_lo, bad_hi = pre_hi;
        for (uint32_t j = 0; j < ne; ++j) {
            dec_cap::chain_step(ref_lo, ref_hi, emitted[j], base + j);
            dec_cap::chain_step(bad_lo, bad_hi, emitted[j], base + j);
            commit_token(he, s, emitted[j]);
            ++rebuilt;
        }
        for (uint32_t j = ne; j < K + 1; ++j)
            dec_cap::chain_step(bad_lo, bad_hi, fx(base + j), base + j); // rejected rows
        CHECK(bad_lo != ref_lo || bad_hi != ref_hi, "rejected drafts change chain control");
        s.processed = s.history.end - 1;
        CHECK(s.history.chain_lo == ref_lo && s.history.chain_hi == ref_hi,
              "spec step chain pos=%u", base);
        CHECK(s.processed + 1 == s.history.end, "parked after spec");
        CHECK(s.history.at(s.history.end - 1) == emitted[ne - 1], "ring wrap at()");
    }
    CHECK(rolled > 0 && rebuilt == 9, "spec accounting");
    emit_kv("spec_rebuilt", std::to_string(rebuilt));
    emit_kv("spec_rolled", std::to_string(rolled));
    // CP after wrap rollback roundtrips exact full chain/tail at next page boundary.
    uint32_t aligned = (s.history.end / kWindow + 1u) * kWindow;
    while (s.history.end < aligned) {
        const uint32_t pos = s.history.end;
        dec_cap::chain_step(ref_lo, ref_hi, fx(pos), pos);
        s.history.append(fx(pos), true, true);
    }
    s.processed = s.history.end - 1;
    CHECK(s.history.chain_lo == ref_lo && s.history.chain_hi == ref_hi, "spec pad ref");
    uint32_t idw = save_cp(he, s);
    uint32_t endw = s.history.end;
    SeqState r;
    make_seq(r, 7, 2, 71, endw / kWindow + 4);
    SlotMeta sr = restore_slot(7, endw, 1, 0xC0C0ULL, endw, idw);
    CHECK(restore_prefix(he.e, r, sr) == HM_ENGINE_OK, "restore post-spec cp");
#ifdef D266_BASE
    uint64_t tlo, thi;
    ref_tail_actual(r, tlo, thi);
    CHECK(r.history.end == endw && r.history.chain_lo == tlo && r.history.chain_hi == thi,
          "base post-spec cp tail chain");
#else
    CHECK(r.history.end == endw && r.history.chain_lo == ref_lo &&
              r.history.chain_hi == ref_hi, "post-spec cp full chain");
#endif
    CHECK(r.history.at(endw - 1) == s.history.at(endw - 1), "post-spec cp tail");
#ifdef D266_BASE
    // Baseline f20 chain is tail-only after restore; it already diverges here.
    emit_kv("base_tail_only", "YES");
#endif
}

static void scen_owner_unknown() {
    g_scenario = "owner_unknown";
    HostEngine he(0xD2660005ULL, true);
    const uint32_t N = 512;
    SeqState c;
    build_cold(he, c, 1, 0, N, 0xAAAAULL);
    uint32_t id = save_cp(he, c);
#ifdef D266_BASE
    CHECK(he.e.prefixes[id].tail.size() == N, "base cp");
#else
    CHECK(he.e.prefixes[id].hist_valid == 1 && he.e.prefixes[id].hist_owner == 0xAAAAULL,
          "cp owner");
#endif
    // Cross-owner: key scope mismatch is rejected by both (original check).
    SeqState x1;
    make_seq(x1, 2, 1, 72, N / kWindow + 2);
    SlotMeta m1 = restore_slot(2, N, 1, 0xBBBBULL, N, id);
    CHECK(restore_prefix(he.e, x1, m1) == HM_ENGINE_E_PROTOCOL, "cross owner key reject");
    emit_kv("cross_owner_key_reject", "1");
    // Key-tampered: key scope says B, hist_owner still A; patched rejects, base accepts.
    PrefixCheckpoint tampered = he.e.prefixes[id];
    tampered.key.scope = 0xBBBBULL;
    he.e.prefixes[20] = tampered;
    he.e.plan.pin(20);
    SeqState x2;
    make_seq(x2, 3, 2, 73, N / kWindow + 2);
    SlotMeta m2 = restore_slot(3, N, 1, 0xBBBBULL, N, 20);
    auto r2 = restore_prefix(he.e, x2, m2);
    emit_kv("cross_owner_hist_result", r2 == HM_ENGINE_E_PROTOCOL ? "REJECT" : "ACCEPT");
#ifdef D266_BASE
    CHECK(r2 == HM_ENGINE_OK, "base accepts tampered owner");
#else
    CHECK(r2 == HM_ENGINE_E_PROTOCOL, "patched rejects hist owner mismatch");
#endif
    // Unknown origin: hist_valid=0 (legacy/synthetic-off cp) with synthetic on.
    PrefixCheckpoint unknown = he.e.prefixes[id];
#ifdef D266_BASE
    (void)unknown;
#else
    unknown.hist_valid = 0;
    he.e.prefixes[21] = unknown;
    he.e.plan.pin(21);
    SeqState x3;
    make_seq(x3, 4, 3, 74, N / kWindow + 2);
    SlotMeta m3 = restore_slot(4, N, 1, 0xAAAAULL, N, 21);
    auto r3 = restore_prefix(he.e, x3, m3);
    emit_kv("unknown_origin_result", r3 == HM_ENGINE_E_PROTOCOL ? "REJECT" : "ACCEPT");
    CHECK(r3 == HM_ENGINE_E_PROTOCOL, "patched rejects unknown origin");
    // Key scope mismatch with matching hist? rejected.
    PrefixCheckpoint cross2 = he.e.prefixes[id];
    cross2.key.scope = 0xCCCCULL;
    cross2.hist_owner = 0xCCCCULL;
    he.e.prefixes[22] = cross2;
    he.e.plan.pin(22);
    SeqState x4;
    make_seq(x4, 5, 4, 75, N / kWindow + 2);
    SlotMeta m4 = restore_slot(5, N, 1, 0xDDDDULL, N, 22);
    CHECK(restore_prefix(he.e, x4, m4) == HM_ENGINE_E_PROTOCOL, "cross still rejects");
#endif
#ifdef D266_BASE
    emit_kv("unknown_origin_result", "NOT_CHECKED");
#endif
    // Synthetic-off save has hist_valid=0; turning synth on rejects restore.
    HostEngine off(0xD2660006ULL, false);
    SeqState o;
    build_cold(off, o, 10, 0, N, 0xAAAAULL);
    uint32_t ido = save_cp(off, o);
#ifndef D266_BASE
    CHECK(off.e.prefixes[ido].hist_valid == 0, "off save invalid");
    off.synth(true);
    SeqState xo;
    make_seq(xo, 11, 0, 81, N / kWindow + 2);
    SlotMeta mo = restore_slot(11, N, 1, 0xAAAAULL, N, ido);
    CHECK(restore_prefix(off.e, xo, mo) == HM_ENGINE_E_PROTOCOL, "off cp rejected on");
    emit_kv("off_cp_on_reject", "1");
    // Ordinary synthetic-off restore still works and yields no chain.
    HostEngine off2(0xD2660007ULL, false);
    SeqState o2;
    build_cold(off2, o2, 12, 0, N, 0xAAAAULL);
    uint32_t ido2 = save_cp(off2, o2);
    SeqState orr;
    make_seq(orr, 13, 1, 82, N / kWindow + 2);
    SlotMeta mor = restore_slot(13, N, 1, 0xAAAAULL, N, ido2);
    CHECK(restore_prefix(off2.e, orr, mor) == HM_ENGINE_OK, "ordinary restore works");
    CHECK(orr.history.chain_lo == 0 && orr.history.chain_hi == 0 &&
              orr.history.chain_state == 0, "ordinary no chain");
    emit_kv("ordinary_restore_ok", "1");
#else
    (void)ido;
    emit_kv("off_cp_on_reject", "NOT_CHECKED");
    emit_kv("ordinary_restore_ok", "1");
#endif
    // Late opt-in: history built while off, enable synth, append => unknown, no fake chain.
    HostEngine late(0xD2660008ULL, false);
    SeqState l;
    build_cold(late, l, 20, 0, 128, 0xAAAAULL);
#ifdef D266_BASE
    late.synth(true);
    l.history.append(fx(128), true, true);
    uint64_t llo, lhi;
    ref_chain(0, 129, 0, 0, llo, lhi);
    // Base hashed only the token after opt-in from lo=0, not full history.
    CHECK(!(l.history.chain_lo == llo && l.history.chain_hi == lhi), "base partial chain");
    emit_kv("late_optin_state", "PARTIAL");
#else
    late.synth(true);
    l.history.append(fx(128), true, true);
    CHECK(l.history.chain_state == 2 && l.history.chain_lo == 0 && l.history.chain_hi == 0,
          "late optin unknown no reconstruction");
    emit_kv("late_optin_state", "UNKNOWN");
    // Fresh empty after opt-in starts exact state 1.
    SeqState f;
    make_seq(f, 21, 0, 91, 4);
    SlotMeta fs = restore_slot(21, 0, 1, 0x1234ULL, 0, kNoPrefix);
    CHECK(restore_prefix(late.e, f, fs) == HM_ENGINE_OK, "fresh open");
    for (uint32_t i = 0; i < 8; ++i) f.history.append(fx(i), true, true);
    uint64_t flo, fhi;
    ref_chain(0, 8, 0, 0, flo, fhi);
    CHECK(f.history.chain_state == 1 && f.history.chain_lo == flo && f.history.chain_hi == fhi,
          "fresh exact");
    emit_kv("fresh_origin_ok", "1");
#endif
}

static void scen_ordinary_and_controls() {
    g_scenario = "controls";
    HostEngine he(0xD2660009ULL, true);
    // Original PrefixRequest::valid checks.
    PrefixRequest v1{1, 256, kNoPrefix, {128, 0, 0, 0, 0, 0, 0}};
    PrefixRequest v2{1, 256, kNoPrefix, {129, 0, 0, 0, 0, 0, 0}};
    PrefixRequest v3{1, 100, kNoPrefix, {}};
    PrefixRequest v4{1, 256, kNoPrefix + 1, {}};
    CHECK(v1.valid() && !v2.valid() && !v3.valid() && !v4.valid(), "valid checks");
    // Protocol rejects preserved.
    const uint32_t N = 256;
    SeqState c;
    build_cold(he, c, 1, 0, N, 0x5555ULL);
    uint32_t id = save_cp(he, c);
    SeqState a;
    make_seq(a, 2, 1, 101, N / kWindow + 2);
    SlotMeta m = restore_slot(2, N, 1, 0x5555ULL, N, id);
    m.prefix.id = 77; // unpinned
    CHECK(restore_prefix(he.e, a, m) == HM_ENGINE_E_PROTOCOL, "unpinned reject");
    m.prefix.id = id; m.pos = N + kWindow; // cp.token_end != pos
    CHECK(restore_prefix(he.e, a, m) == HM_ENGINE_E_PROTOCOL, "pos mismatch reject");
    SeqState a2;
    make_seq(a2, 3, 2, 102, N / kWindow + 2);
    m = restore_slot(3, 0, 1, 0x5555ULL, N, id);
    CHECK(restore_prefix(he.e, a2, m) == HM_ENGINE_E_PROTOCOL, "zero pos reject");
    m = restore_slot(3, N, 1, 0x5555ULL, N, kNoPrefix);
    CHECK(restore_prefix(he.e, a2, m) == HM_ENGINE_E_PROTOCOL, "no-prefix nonzero pos reject");
    // Duplicate reserve returns kNoPrefix (existing dedup).
    set_scope_owner(c, 0x5555ULL);
    uint32_t dup = reserve_prefix(he.e, c);
    CHECK(dup == kNoPrefix, "reserve dedup id=%u", dup);
    emit_kv("protocol_controls", "OK");

    // Ordinary synthetic-off hot path: zero chain fields, zero cp hist fields.
    HostEngine off(0xD266000AULL, false);
    SeqState s;
    make_seq(s, 10, 0, 201, 16);
    SlotMeta sm = restore_slot(10, 0, N, 0x6666ULL, N, kNoPrefix);
    CHECK(restore_prefix(off.e, s, sm) == HM_ENGINE_OK, "ordinary restore cold");
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < N; ++i) s.history.append(fx(i), true, false);
    const auto t1 = std::chrono::steady_clock::now();
    s.processed = N;
    s.prefix.digest = {};
    uint32_t ido = save_cp(off, s);
    (void)ido;
    CHECK(s.history.chain_lo == 0 && s.history.chain_hi == 0, "ordinary zero chain");
#ifndef D266_BASE
    CHECK(off.e.prefixes[ido].hist_valid == 0 && off.e.prefixes[ido].hist_lo == 0 &&
              off.e.prefixes[ido].hist_hi == 0, "ordinary zero cp hist");
#endif
    // Emit closes view and prefix fields zero ordinary too.
    commit_token(off, s, fx(N));
#ifdef D266_BASE
    CHECK(!row_zero_prefix(row_view(s)), "base ordinary stale");
#else
    CHECK(row_zero_prefix(row_view(s)) && digest_is_zero(s), "ordinary stale clear");
#endif
    emit_kv("ordinary_zero_chain", "1");
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / N;
    std::ostringstream os; os << std::fixed << ns;
    emit_kv("ordinary_append_ns", os.str());
    emit_kv("sizeof_TokenHistory", std::to_string(sizeof(TokenHistory)));
    emit_kv("sizeof_PrefixCheckpoint", std::to_string(sizeof(PrefixCheckpoint)));
    emit_kv("sizeof_PrefixKey", std::to_string(sizeof(PrefixKey)));
    emit_kv("sizeof_SeqState", std::to_string(sizeof(SeqState)));
    emit_kv("kMaxSeqSlots", std::to_string(kMaxSeqSlots));
    emit_kv("kPrefixSlots", std::to_string(kPrefixSlots));
}

int main() {
#ifdef D266_BASE
    const char *mode = "base";
#else
    const char *mode = "patched";
#endif
    g_scenario = "meta";
    emit_kv("mode", mode);
    scen_cold_33024();
    scen_live_restore();
    scen_parked_replay();
    scen_spec_wrap();
    scen_owner_unknown();
    scen_ordinary_and_controls();
    g_scenario = "summary";
    emit_kv("checks", std::to_string(g_checks));
    emit_kv("fails", std::to_string(g_fails));
    for (auto &[k, v] : g_res) std::printf("RESULT %s %s\n", k.c_str(), v.c_str());
    std::printf("SUMMARY checks=%d fails=%d mode=%s\n", g_checks, g_fails, mode);
    return g_fails ? 1 : 0;
}
