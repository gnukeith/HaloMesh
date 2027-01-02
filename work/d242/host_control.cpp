// D242 host control: synthetic canaries only, offline FILE* renderer.
// Baseline: -I <pinned/f19/candidate/runtime/src>
// Delta:    -DD242_DELTA -I work/d242/delta/runtime/src
#include "spec_telemetry.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {

using hmrt::dec_cap::DecisionRecord;
using hmrt::dec_cap::render_json;
using namespace hmrt::spec_telem;

inline constexpr std::size_t kNoFail = ~std::size_t(0);
inline constexpr unsigned char kUnusedByte = 0xA5u;

volatile std::size_t g_fail_after = kNoFail;
std::uint64_t g_allocs = 0;

void *raw_alloc(std::size_t n) noexcept {
    ++g_allocs;
    const std::size_t left = g_fail_after;
    if (left == 0) return nullptr;
    if (left != kNoFail) g_fail_after = left - 1u;
    return std::malloc(n ? n : 1);
}

} // namespace

__attribute__((noinline)) void *operator new(std::size_t n) {
    void *p = raw_alloc(n);
    if (!p) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void *operator new[](std::size_t n) { return ::operator new(n); }
__attribute__((noinline)) void *operator new(std::size_t n, const std::nothrow_t &) noexcept { return raw_alloc(n); }
__attribute__((noinline)) void *operator new[](std::size_t n, const std::nothrow_t &) noexcept { return raw_alloc(n); }
__attribute__((noinline)) void *operator new(std::size_t n, std::align_val_t a) {
    const std::size_t alignment = static_cast<std::size_t>(a);
    const std::size_t rounded = ((n ? n : 1u) + alignment - 1u) / alignment * alignment;
    ++g_allocs;
    const std::size_t left = g_fail_after;
    if (left == 0) throw std::bad_alloc();
    if (left != kNoFail) g_fail_after = left - 1u;
    void *p = std::aligned_alloc(alignment, rounded);
    if (!p) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void *operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
__attribute__((noinline)) void *operator new(std::size_t n, std::align_val_t a, const std::nothrow_t &) noexcept {
    try {
        return ::operator new(n, a);
    } catch (...) {
        return nullptr;
    }
}
__attribute__((noinline)) void *operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t &) noexcept {
    try {
        return ::operator new(n, a);
    } catch (...) {
        return nullptr;
    }
}
__attribute__((noinline)) void operator delete(void *p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, const std::nothrow_t &) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p, const std::nothrow_t &) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, std::size_t, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p, std::size_t, std::align_val_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, std::align_val_t, const std::nothrow_t &) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void *p, std::align_val_t, const std::nothrow_t &) noexcept { std::free(p); }

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool ok, const char *expr, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct FailGuard {
    explicit FailGuard(std::size_t after) { g_fail_after = after; }
    ~FailGuard() { g_fail_after = kNoFail; }
    FailGuard(const FailGuard &) = delete;
    FailGuard &operator=(const FailGuard &) = delete;
};

std::uint64_t g_test_clock = 1'000'000u;
std::uint64_t test_clock(void *) {
    g_test_clock += 1000u;
    return g_test_clock;
}

std::string read_tmp(FILE *fp) {
    if (!fp) return {};
    if (std::fflush(fp) != 0) return {};
    if (std::fseek(fp, 0, SEEK_END) != 0) return {};
    const long sz = std::ftell(fp);
    if (sz <= 0 || std::fseek(fp, 0, SEEK_SET) != 0) return {};
    std::string out(static_cast<std::size_t>(sz), '\0');
    const std::size_t got = std::fread(out.data(), 1, out.size(), fp);
    out.resize(got);
    return out;
}

bool render_step(SpecTelemetry &t, std::uint64_t steps, int status, std::uint64_t end_ns,
                 std::string &out) {
    FILE *fp = std::tmpfile();
    if (!fp) return false;
    const bool ok = t.finalize_step(fp, steps, status, end_ns);
    out = read_tmp(fp);
    std::fclose(fp);
    return ok;
}

struct Marker {
    std::string text;
    bool hex;
};

bool marker_present(const std::string &hay, const Marker &m) {
    std::size_t pos = 0;
    while ((pos = hay.find(m.text, pos)) != std::string::npos) {
        const char prev = pos ? hay[pos - 1u] : '\0';
        const char next = pos + m.text.size() < hay.size() ? hay[pos + m.text.size()] : '\0';
        if (m.hex) {
            if (prev == '"' && next == '"') return true;
        } else if ((prev == ':' || prev == ',' || prev == '[') &&
                   (next == ',' || next == ']' || next == '}')) {
            return true;
        }
        ++pos;
    }
    return false;
}

std::string hex16(std::uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string dec64(std::uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    return std::string(buf);
}

struct Canary {
    DecisionRecord rec;
    std::vector<Marker> markers;
};

Canary make_canary(std::uint32_t stream, std::uint32_t serial) {
    Canary c;
    DecisionRecord &d = c.rec;
    const std::uint64_t s = stream;
    const std::uint64_t k = serial;
    const std::uint64_t u = s * 100u + k;
    d.run = 0x2420000000000000ULL | (s << 32) | k;
    d.step_id = 700000u + u;
    d.step_seq = 1u;
    d.rank = 0u;
    d.seq_id = static_cast<std::uint32_t>(710000u + u);
    d.slot = stream * 3u;
    d.engine_slot = static_cast<std::uint32_t>(720000u + u);
    d.slot_index = stream;
    d.alloc_gen = 730000u + u;
    d.emitted = 1u;
    d.emitted_in_run = 0u;
    d.tier = 1u;
    d.prior_len = 100u + stream;
    d.prior_lo = 0x1111000000000000ULL | (s << 40) | (k << 32) | 0xA11CEu;
    d.prior_hi = 0x2222000000000000ULL | (s << 40) | (k << 32) | 0xB0B1Eu;
    d.abs_pos = static_cast<std::uint32_t>(740000u + u);
    d.in_token = static_cast<std::uint32_t>(750000u + u);
    d.kind = 0u;
    d.row_flags = 2u;
    d.mask = 1u;
    d.row_index = stream;
    d.rows = 16u;
    d.nslots = 16u;
    d.token_offset = 0u;
    d.token_count = 1u;
    d.plan_flags = 4u;
    d.spec_cell = 0u;
    d.pages_used = 1u;
    d.page_last = 0u;
    d.pages_lo = 0x3333000000000000ULL | (s << 40) | (k << 32) | 0xC0DEu;
    d.pages_hi = 0x4444000000000000ULL | (s << 40) | (k << 32) | 0xD00Du;
    d.prefix_scope = 0x5555000000000000ULL | (s << 40) | (k << 32) | 0xE0E0u;
    d.prefix_target = 1u;
    d.prefix_id = 1u;
    d.prefix_start = 0u;
    d.prefix_end = 0u;
    d.prefix_digest_lo = 0x6666000000000000ULL | (s << 40) | (k << 32) | 0xF00Du;
    d.prefix_digest_hi = 0x7777000000000000ULL | (s << 40) | (k << 32) | 0x1234u;
    d.temp_bits = 0u;
    d.top_p_bits = 0u;
    d.top_k = 0u;
    d.max_tokens = 0u;
    d.eos_id = 0u;
    d.sp_flags = 0u;
    d.external_source = 0u;
    d.seed = 0x8888000000000000ULL | (s << 40) | (k << 32) | 0x5EEDu;
    d.draft_source = 0u;
    d.eos_hit = 0u;
    d.pick.tok[0] = static_cast<std::uint32_t>(760000u + u);
    d.pick.tok[1] = static_cast<std::uint32_t>(770000u + u);
    d.pick.tok[2] = static_cast<std::uint32_t>(780000u + u);
    d.pick.score_bits[0] = static_cast<std::uint32_t>(790000u + u);
    d.pick.score_bits[1] = static_cast<std::uint32_t>(800000u + u);
    d.pick.score_bits[2] = static_cast<std::uint32_t>(810000u + u);
    d.pick.winner = d.pick.tok[0];
    d.pick.winner_rank = 0u;
    d.pick.ranks_present = 7u;
    d.out_token = static_cast<std::uint32_t>(820000u + u);
    d.event_flags = 0u;
    c.markers = {
        {dec64(d.step_id), false}, {dec64(d.seq_id), false},
        {dec64(d.engine_slot), false}, {dec64(d.alloc_gen), false},
        {dec64(d.abs_pos), false}, {dec64(d.in_token), false},
        {dec64(d.out_token), false}, {dec64(d.pick.tok[0]), false},
        {dec64(d.pick.tok[1]), false}, {dec64(d.pick.tok[2]), false},
        {dec64(d.pick.score_bits[0]), false}, {dec64(d.pick.score_bits[1]), false},
        {dec64(d.pick.score_bits[2]), false},
        {hex16(d.prior_lo), true}, {hex16(d.prior_hi), true},
        {hex16(d.pages_lo), true}, {hex16(d.pages_hi), true},
        {hex16(d.prefix_scope), true}, {hex16(d.prefix_digest_lo), true},
        {hex16(d.prefix_digest_hi), true}, {hex16(d.seed), true}};
    return c;
}

DecisionRecord make_large_record() {
    DecisionRecord d{};
    constexpr std::uint32_t u32 = std::numeric_limits<std::uint32_t>::max();
    constexpr std::uint64_t u64 = std::numeric_limits<std::uint64_t>::max();
    d.run = u64;
    d.step_id = u64;
    d.step_seq = u32;
    d.rank = u32;
    d.seq_id = u32;
    d.slot = u32;
    d.engine_slot = u32;
    d.slot_index = u32;
    d.alloc_gen = u64;
    d.emitted = u32;
    d.prior_len = u32;
    d.prior_lo = u64;
    d.prior_hi = u64;
    d.abs_pos = u32;
    d.in_token = u32;
    d.kind = u32;
    d.row_flags = u32;
    d.mask = u32;
    d.row_index = u32;
    d.rows = u32;
    d.nslots = u32;
    d.token_offset = u32;
    d.token_count = u32;
    d.plan_flags = u32;
    d.spec_cell = u32;
    d.pages_used = u32;
    d.page_last = u32;
    d.pages_lo = u64;
    d.pages_hi = u64;
    d.prefix_scope = u64;
    d.prefix_target = u32;
    d.prefix_id = u32;
    d.prefix_start = u32;
    d.prefix_end = u32;
    for (std::uint32_t &x : d.prefix_cuts) x = u32;
    d.prefix_digest_lo = u64;
    d.prefix_digest_hi = u64;
    d.temp_bits = u32;
    d.top_p_bits = u32;
    d.top_k = u32;
    d.max_tokens = u32;
    d.eos_id = u32;
    d.sp_flags = u32;
    d.draft_source = u32;
    d.external_source = u32;
    d.seed = u64;
    for (std::uint32_t i = 0; i < 3u; ++i) {
        d.pick.tok[i] = u32;
        d.pick.score_bits[i] = u32;
        d.pick.shard_chk[i] = u32;
    }
    d.pick.winner = u32;
    d.pick.winner_rank = std::numeric_limits<std::uint8_t>::max();
    d.pick.ranks_present = std::numeric_limits<std::uint8_t>::max();
    d.out_token = u32;
    d.event_flags = u32;
    d.eos_hit = u32;
    d.tier = std::numeric_limits<std::uint8_t>::max();
    return d;
}

bool skip_ws(const std::string &s, std::size_t &i) {
    while (i < s.size() &&
           (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t'))
        ++i;
    return true;
}

bool parse_string(const std::string &s, std::size_t &i) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i++]);
        if (c == '"') return true;
        if (c < 0x20u) return false;
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char esc = s[i++];
            if (esc == 'u') {
                if (i + 4u > s.size()) return false;
                for (int k = 0; k < 4; ++k) {
                    const char h = s[i++];
                    if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
                          (h >= 'A' && h <= 'F')))
                        return false;
                }
            } else if (!(esc == '"' || esc == '\\' || esc == '/' || esc == 'b' ||
                         esc == 'f' || esc == 'n' || esc == 'r' || esc == 't')) {
                return false;
            }
        }
    }
    return false;
}

bool parse_number(const std::string &s, std::size_t &i) {
    const std::size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    if (s[i] == '0') {
        ++i;
    } else {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i > start;
}

bool parse_value(const std::string &s, std::size_t &i, int depth) {
    if (depth > 32 || i >= s.size()) return false;
    const char c = s[i];
    if (c == '"') return parse_string(s, i);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(s, i);
    if (c == '{') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        for (;;) {
            skip_ws(s, i);
            if (!parse_string(s, i)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            skip_ws(s, i);
            if (!parse_value(s, i, depth + 1)) return false;
            skip_ws(s, i);
            if (i >= s.size()) return false;
            if (s[i] == ',') { ++i; continue; }
            if (s[i] == '}') { ++i; return true; }
            return false;
        }
    }
    if (c == '[') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        for (;;) {
            skip_ws(s, i);
            if (!parse_value(s, i, depth + 1)) return false;
            skip_ws(s, i);
            if (i >= s.size()) return false;
            if (s[i] == ',') { ++i; continue; }
            if (s[i] == ']') { ++i; return true; }
            return false;
        }
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    return false;
}

bool json_valid(const std::string &s) {
    std::size_t i = 0;
    skip_ws(s, i);
    if (!parse_value(s, i, 0)) return false;
    skip_ws(s, i);
    return i == s.size();
}

#ifdef D242_DELTA
bool extract_decisions(const std::string &frame, std::vector<std::string> &out) {
    out.clear();
    const std::string key = "\"decisions\":[";
    const std::size_t pos = frame.find(key);
    if (pos == std::string::npos) return true;
    std::size_t i = pos + key.size();
    skip_ws(frame, i);
    if (i < frame.size() && frame[i] == ']') {
        ++i;
        skip_ws(frame, i);
        return i < frame.size() && frame[i] == '}';
    }
    for (;;) {
        skip_ws(frame, i);
        const std::size_t start = i;
        if (!parse_value(frame, i, 0)) return false;
        out.push_back(frame.substr(start, i - start));
        skip_ws(frame, i);
        if (i >= frame.size()) return false;
        if (frame[i] == ',') { ++i; continue; }
        if (frame[i] == ']') {
            ++i;
            skip_ws(frame, i);
            return i < frame.size() && frame[i] == '}';
        }
        return false;
    }
}

std::string strip_decisions(std::string frame) {
    const std::string key = ",\"decisions\":[";
    const std::size_t pos = frame.find(key);
    if (pos == std::string::npos) return frame;
    std::size_t i = pos + key.size() - 1u;
    if (!parse_value(frame, i, 0)) return {};
    frame.erase(pos, i - pos);
    const std::string v2 = "spec_telemetry.v2";
    const std::string v1 = "spec_telemetry.v1";
    const std::size_t sv = frame.find(v2);
    if (sv != std::string::npos) frame.replace(sv, v2.size(), v1);
    return frame;
}

bool counts_equal(const Counts &a, const Counts &b) {
    return std::memcmp(&a, &b, sizeof(Counts)) == 0;
}
#endif

void run_stream_step(SpecTelemetry &t, std::uint32_t streams, bool hostile, bool synthetic) {
#ifdef D242_DELTA
    if (synthetic) CHECK(t.enable_synthetic_decisions());
#else
    (void)synthetic;
#endif
    t.begin_step_at(1000u);
    t.begin_plan(streams);
    for (std::uint32_t i = 0; i < streams; ++i) {
        CHECK(t.add_stream(i, 0u, 1u, true, DraftSource::None, i + 1u));
        if (hostile || synthetic) {
            const Canary c = make_canary(i, 0u);
            t.note_decision(c.rec);
        }
        CHECK(t.complete_plain(i, 1u, false, i + 1u));
    }
}

void test_render_bounds() {
    const DecisionRecord large = make_large_record();
    char good[2048];
    std::memset(good, kUnusedByte, sizeof(good));
    std::size_t need = 0;
#ifdef D242_DELTA
    need = render_json(nullptr, 0u, large);
    CHECK(need > 0u);
    CHECK(need < hmrt::dec_cap::kMaxDecisionJsonBytes);
#else
    need = render_json(good, sizeof(good), large);
    CHECK(need > 640u);
#endif
    const std::size_t got = render_json(good, sizeof(good), large);
    CHECK(got == need);
    CHECK(got < sizeof(good));
    CHECK(good[got] == '\0');
    CHECK(json_valid(std::string(good, got)));

    char tiny[64];
    std::memset(tiny, kUnusedByte, sizeof(tiny));
    const std::size_t trunc = render_json(tiny, sizeof(tiny), large);
#ifdef D242_DELTA
    CHECK(trunc == 0u);
    bool untouched = true;
    for (const char ch : tiny) {
        if (static_cast<unsigned char>(ch) != kUnusedByte) untouched = false;
    }
    CHECK(untouched);
    CHECK(render_json(good, need, large) == 0u);
    CHECK(render_json(good, need + 1u, large) == need);
#else
    CHECK(trunc == sizeof(tiny));
    CHECK(!json_valid(std::string(tiny, trunc)));
#endif
}

void test_large_record_frame() {
    SpecTelemetry t;
    t.set_clock(&test_clock);
    CHECK(t.configure(true, 0x2420000000000001ULL));
#ifdef D242_DELTA
    CHECK(t.enable_synthetic_decisions());
#endif
    const DecisionRecord large = make_large_record();
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    t.note_decision(large);
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    std::string frame;
    const bool ok = render_step(t, 1u, 0, 2000u, frame);
    CHECK(ok);
    CHECK(!frame.empty());
    CHECK(frame.find("\"decisions\":[") != std::string::npos);
#ifdef D242_DELTA
    CHECK(frame.find('\0') == std::string::npos);
    CHECK(json_valid(frame));
    CHECK(frame.find("4294967295") != std::string::npos);
#else
    CHECK(frame.find('\0') != std::string::npos || !json_valid(frame));
#endif
    CHECK(t.invariant_clamps() == 0u);
}

void test_record_limits() {
    const DecisionRecord c = make_large_record();
#ifdef D242_DELTA
    SpecState off;
    off.begin_step_at(1000u);
    off.begin_plan(1u);
    off.note_decision(c);
    CHECK(off.dec_n == 0u);
    CHECK(off.invariant_clamps == 0u);
#endif
    SpecState direct;
    direct.begin_step_at(1000u);
    direct.begin_plan(1u);
#ifdef D242_DELTA
    direct.synthetic_decisions = true;
#endif
    for (std::uint32_t i = 0; i < hmrt::dec_cap::kMaxDecisions; ++i)
        direct.note_decision(c);
    CHECK(direct.dec_n == hmrt::dec_cap::kMaxDecisions);
    direct.note_decision(c);
    CHECK(direct.dec_n == hmrt::dec_cap::kMaxDecisions);
    CHECK(direct.invariant_clamps == 1u);

    SpecTelemetry t;
    t.set_clock(&test_clock);
    CHECK(t.configure(true, 0x2420000000000002ULL));
#ifdef D242_DELTA
    CHECK(t.enable_synthetic_decisions());
#endif
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    for (std::uint32_t i = 0; i < 200u; ++i) t.note_decision(c);
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    std::string frame;
    const bool ok = render_step(t, 1u, 0, 2000u, frame);
#ifdef D242_DELTA
    CHECK(ok);
    CHECK(json_valid(frame));
    CHECK(frame.find("\"decisions\"") == std::string::npos);
    CHECK(frame.find("spec_telemetry.v1") != std::string::npos);
    CHECK(frame.find("\"committed\":1") != std::string::npos);
    CHECK(t.output_health().unsubmitted_unknown_records == 0u);
    CHECK(t.output_health().loss_consistent());
#else
    CHECK(!ok);
    CHECK(frame.empty());
    CHECK(t.output_health().unsubmitted_unknown_records == 1u);
    CHECK(t.output_health().frames_dropped == 1u);
#endif
    CHECK(t.total_stats().steps == 1u);
    CHECK(t.total_stats().decode_streams == 1u);
    CHECK(t.total_stats().committed == 1u);
}

void test_ordinary_leak_and_synthetic() {
    const Canary c = make_canary(0u, 0u);
    SpecTelemetry t;
    t.set_clock(&test_clock);
    CHECK(t.configure(true, 0x2420000000000010ULL));
    run_stream_step(t, 1u, true, false);
    std::string frame;
    CHECK(render_step(t, 1u, 0, 2000u, frame));
    CHECK(json_valid(frame));
    CHECK(t.invariant_clamps() == 0u);
#ifdef D242_DELTA
    CHECK(frame.find("\"decisions\"") == std::string::npos);
    CHECK(frame.find("spec_telemetry.v1") != std::string::npos);
    for (const auto &m : c.markers) CHECK(!marker_present(frame, m));
    CHECK(!t.synthetic_decisions_enabled());
    CHECK(t.enable_synthetic_decisions());
    CHECK(t.synthetic_decisions_enabled());
    SpecTelemetry syn;
    syn.set_clock(&test_clock);
    CHECK(syn.configure(true, 0x2420000000000011ULL));
    CHECK(syn.enable_synthetic_decisions());
    run_stream_step(syn, 1u, true, false);
    std::string sframe;
    CHECK(render_step(syn, 1u, 0, 2000u, sframe));
    CHECK(json_valid(sframe));
    CHECK(sframe.find("\"decisions\":[") != std::string::npos);
    CHECK(sframe.find("spec_telemetry.v2") != std::string::npos);
    for (const auto &m : c.markers) CHECK(marker_present(sframe, m));
    CHECK(syn.invariant_clamps() == 0u);

    SpecTelemetry stopped;
    stopped.set_clock(&test_clock);
    CHECK(stopped.configure(true, 0x2420000000000012ULL));
    CHECK(stopped.enable_synthetic_decisions());
    run_stream_step(stopped, 1u, true, false);
    std::string before_stop;
    CHECK(render_step(stopped, 1u, 0, 2000u, before_stop));
    CHECK(before_stop.find("\"decisions\":[") != std::string::npos);
    stopped.stop_output();
    CHECK(!stopped.synthetic_decisions_enabled());
    run_stream_step(stopped, 1u, true, false);
    std::string after_stop;
    CHECK(render_step(stopped, 2u, 0, 3000u, after_stop));
    CHECK(json_valid(after_stop));
    CHECK(after_stop.find("\"decisions\"") == std::string::npos);
    for (const auto &m : c.markers) CHECK(!marker_present(after_stop, m));

    SpecTelemetry unconfigured;
    CHECK(!unconfigured.enable_synthetic_decisions());
    CHECK(!unconfigured.synthetic_decisions_enabled());
    CHECK(unconfigured.configure(false, 0u));
    CHECK(!unconfigured.synthetic_decisions_enabled());
    CHECK(!unconfigured.enable_synthetic_decisions());
#else
    CHECK(frame.find("\"decisions\":[") != std::string::npos);
    CHECK(frame.find("spec_telemetry.v2") != std::string::npos);
    for (const auto &m : c.markers) CHECK(marker_present(frame, m));
#endif
}

void test_per_stream_matrix() {
    for (const std::uint32_t streams : {1u, 8u, 16u}) {
        std::vector<Canary> canaries;
        for (std::uint32_t i = 0; i < streams; ++i)
            canaries.push_back(make_canary(i, 0u));

        SpecTelemetry pure;
        pure.set_clock(&test_clock);
        const std::uint64_t id = 0x2420000000000100ULL + streams;
        CHECK(pure.configure(true, id));
        run_stream_step(pure, streams, false, false);
        std::string pure_frame;
        CHECK(render_step(pure, 1u, 0, 2000u, pure_frame));
        CHECK(json_valid(pure_frame));
        for (const auto &c : canaries)
            for (const auto &m : c.markers) CHECK(!marker_present(pure_frame, m));

        SpecTelemetry hostile;
        hostile.set_clock(&test_clock);
        CHECK(hostile.configure(true, id));
        run_stream_step(hostile, streams, true, false);
        std::string hostile_frame;
        CHECK(render_step(hostile, 1u, 0, 2000u, hostile_frame));
        CHECK(json_valid(hostile_frame));
#ifdef D242_DELTA
        CHECK(hostile_frame == pure_frame);
        SpecTelemetry syn;
        syn.set_clock(&test_clock);
        CHECK(syn.configure(true, id));
        run_stream_step(syn, streams, true, true);
        std::string syn_frame;
        CHECK(render_step(syn, 1u, 0, 2000u, syn_frame));
        CHECK(json_valid(syn_frame));
        CHECK(syn_frame.find("spec_telemetry.v2") != std::string::npos);
        std::vector<std::string> recs;
        CHECK(extract_decisions(syn_frame, recs));
        CHECK(recs.size() == streams);
        for (std::uint32_t i = 0; i < streams && i < recs.size(); ++i) {
            for (const auto &m : canaries[i].markers) CHECK(marker_present(recs[i], m));
            for (std::uint32_t j = 0; j < streams; ++j) {
                if (j == i) continue;
                for (const auto &m : canaries[j].markers)
                    CHECK(!marker_present(recs[i], m));
            }
        }
        CHECK(strip_decisions(syn_frame) == pure_frame);
        CHECK(counts_equal(pure.total_stats(), syn.total_stats()));
        CHECK(counts_equal(pure.by_s(streams), syn.by_s(streams)));
        for (std::uint32_t i = 0; i < streams; ++i) {
            CHECK(pure.slot_stats(i).steps == 1u);
            CHECK(pure.slot_stats(i).committed == 1u);
            CHECK(syn.slot_stats(i).steps == pure.slot_stats(i).steps);
            CHECK(syn.slot_stats(i).committed == pure.slot_stats(i).committed);
        }
        CHECK(syn.total_stats().steps == 1u);
        CHECK(syn.total_stats().decode_streams == streams);
        CHECK(syn.total_stats().plain_streams == streams);
        CHECK(syn.total_stats().committed == streams);
#else
        CHECK(hostile_frame != pure_frame);
        CHECK(hostile_frame.find("\"decisions\":[") != std::string::npos);
        CHECK(hostile_frame.find("spec_telemetry.v2") != std::string::npos);
        for (const auto &c : canaries)
            for (const auto &m : c.markers) CHECK(marker_present(hostile_frame, m));
#endif
        CHECK(pure.total_stats().steps == 1u);
        CHECK(pure.total_stats().decode_streams == streams);
        CHECK(pure.total_stats().committed == streams);
        CHECK(pure.by_s(streams).steps == 1u);
    }
}

void test_cleanup() {
    alignas(SpecState) static unsigned char storage[sizeof(SpecState)];
    DecisionRecord rec{};
    rec.prior_lo = 0xDEADBEEFCAFEBABEULL;
    unsigned char pattern[8];
    {
        const std::uint64_t pat = rec.prior_lo;
        std::memcpy(pattern, &pat, sizeof(pattern));
    }
    auto scan_pattern = [&](const unsigned char *p, std::size_t n) {
        volatile const unsigned char *v = p;
        for (std::size_t i = 0; i + sizeof(pattern) <= n; ++i) {
            bool match = true;
            for (std::size_t k = 0; k < sizeof(pattern); ++k) {
                if (v[i + k] != pattern[k]) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    };

    SpecState *s = new (storage) SpecState();
    s->begin_step_at(1000u);
    s->begin_plan(1u);
#ifdef D242_DELTA
    s->synthetic_decisions = true;
#endif
    s->note_decision(rec);
    CHECK(s->dec_n == 1u);
    s->~SpecState();
    const bool left_after_dtor = scan_pattern(storage, sizeof(storage));
#ifdef D242_DELTA
    CHECK(!left_after_dtor);
#else
    CHECK(left_after_dtor);
#endif

#ifdef D242_DELTA
    SpecState *live = new (storage) SpecState();
    live->synthetic_decisions = true;
    live->begin_step_at(1000u);
    live->begin_plan(1u);
    live->dec[0] = rec;
    live->dec_n = 1u;
    live->work_buf.ensure();
    CHECK(live->work_buf.data != nullptr);
    if (live->work_buf.data)
        std::memset(live->work_buf.data, static_cast<char>(kUnusedByte), 1024u);
    live->work_buf.size = 123u;
    live->scrub_sensitive();
    CHECK(live->dec_n == 0u);
    CHECK(!live->synthetic_decisions);
    CHECK(live->work_buf.size == 0u);
    CHECK(!scan_pattern(reinterpret_cast<const unsigned char *>(live->dec.data()),
                        live->dec.size() * sizeof(live->dec[0])));
    if (live->work_buf.data) {
        volatile const unsigned char *v =
            reinterpret_cast<const volatile unsigned char *>(live->work_buf.data);
        bool zero = true;
        for (std::size_t i = 0; i < 1024u; ++i)
            if (v[i] != 0u) zero = false;
        CHECK(zero);
    }
    live->~SpecState();

    LineBuffer b;
    b.ensure();
    CHECK(b.data != nullptr);
    if (b.data) std::memset(b.data, static_cast<char>(kUnusedByte), 1024u);
    b.size = 77u;
    b.scrub();
    CHECK(b.size == 0u);
    CHECK(!b.overflow);
    if (b.data) {
        volatile const unsigned char *v =
            reinterpret_cast<const volatile unsigned char *>(b.data);
        bool zero = true;
        for (std::size_t i = 0; i < 1024u; ++i)
            if (v[i] != 0u) zero = false;
        CHECK(zero);
    }
#endif
}

void test_allocation_failures() {
    {
        LineBuffer b;
        {
            FailGuard fg(0u);
            b.ensure();
        }
        CHECK(b.data == nullptr);
        CHECK(b.overflow);
        b.puts("{\"a\":1}\n");
        CHECK(b.size == 0u);
    }
    {
        SpecState s;
        s.begin_step_at(1000u);
        s.begin_plan(1u);
        CHECK(s.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(s.complete_plain(0u, 1u, false, 1u));
        bool ok = true;
        {
            FailGuard fg(0u);
            ok = s.finalize_step_sink(1u, 0, 2000u);
        }
        CHECK(!ok);
        CHECK(s.sink.unsubmitted_unknown_records == 1u);
        CHECK(s.sink.records_attempted == 1u);
        CHECK(s.sink.frames_dropped == 1u);
        CHECK(s.sink.bytes_written == 0u);
        CHECK(s.total.steps == 1u);
        CHECK(s.total.committed == 1u);
    }
    {
        SpecTelemetry t;
        bool ok = true;
        {
            FailGuard fg(0u);
            ok = t.configure(true, 0x2420000000000020ULL);
        }
        CHECK(!ok);
        CHECK(!t.enabled());
#ifdef D242_DELTA
        CHECK(!t.enable_synthetic_decisions());
#endif
        {
            FailGuard fg(1u);
            ok = t.configure(true, 0x2420000000000021ULL);
        }
        CHECK(!ok);
        CHECK(!t.enabled());
        CHECK(t.configure(true, 0x2420000000000022ULL));
        CHECK(t.enabled());
    }
    {
        SpecTelemetry z;
        z.set_clock(&test_clock);
        CHECK(z.configure(true, 0x2420000000000023ULL));
#ifdef D242_DELTA
        CHECK(z.enable_synthetic_decisions());
#endif
        z.begin_step_at(1000u);
        z.begin_plan(1u);
        CHECK(z.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        const DecisionRecord rec = make_canary(0u, 0u).rec;
        char buf[2048];
        const std::uint64_t a0 = g_allocs;
        z.note_decision(rec);
        const std::size_t n = render_json(buf, sizeof(buf), rec);
        CHECK(n > 0u && n < sizeof(buf));
        CHECK(g_allocs == a0);
        CHECK(z.complete_plain(0u, 1u, false, 1u));
    }
    {
        SpecTelemetry off;
        CHECK(off.configure(false, 0u));
        const DecisionRecord rec = make_canary(0u, 0u).rec;
        const std::uint64_t a0 = g_allocs;
        off.begin_step_at(1000u);
        off.begin_plan(1u);
        off.note_decision(rec);
        CHECK(!off.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(!off.finalize_step_sink(1u, 0, 2000u));
        CHECK(g_allocs == a0);
    }
}

std::string build_sequence(bool hostile, bool synthetic) {
    std::string all;
    for (const std::uint32_t streams : {1u, 8u, 16u}) {
        g_test_clock = 1'000'000u;
        SpecTelemetry t;
        t.set_clock(&test_clock);
        CHECK(t.configure(true, 0x2420000000000000ULL + streams));
        run_stream_step(t, streams, hostile, synthetic);
        std::string frame;
        CHECK(render_step(t, 1u, 0, 2000u, frame));
        all += frame;
    }
    return all;
}

int write_stdout(const std::string &s) {
    const std::size_t wrote = std::fwrite(s.data(), 1, s.size(), stdout);
    return wrote == s.size() && g_failures == 0 ? 0 : 1;
}

void run_tests() {
    test_render_bounds();
    test_large_record_frame();
    test_record_limits();
    test_ordinary_leak_and_synthetic();
    test_per_stream_matrix();
    test_cleanup();
    test_allocation_failures();
    std::fprintf(stderr, "checks=%d failures=%d\n", g_checks, g_failures);
}

} // namespace

int main(int argc, char **argv) {
    if (argc > 1) {
        const char *mode = argv[1];
        if (std::strcmp(mode, "--ordinary") == 0)
            return write_stdout(build_sequence(false, false));
        if (std::strcmp(mode, "--hostile") == 0)
            return write_stdout(build_sequence(true, false));
#ifdef D242_DELTA
        if (std::strcmp(mode, "--synthetic") == 0)
            return write_stdout(build_sequence(true, true));
#endif
        std::fprintf(stderr, "unknown mode: %s\n", mode);
        return 2;
    }
    run_tests();
    return g_failures == 0 ? 0 : 1;
}
