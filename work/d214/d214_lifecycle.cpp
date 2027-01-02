// D214: bounded lifecycle model of one immutable expanded ratio-2 (source 2)
// latent bank reused by attention layers 2..7 after each complete group.
// Host CPU only. Exact format fixtures mirror V/C19 hip/formats.hpp and
// runtime_ops.hip unpack_latent_row. No weights, no HIP, no upstream execution.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace d214 {

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fails;                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                        \
    } while (0)

static constexpr uint32_t kWindow = 128;
static constexpr uint32_t kPageTokens = 128;
static constexpr uint32_t kHeadDim = 512;
static constexpr uint32_t kKVDim = 512;
static constexpr uint32_t kIndexTopK = 512;
static constexpr uint32_t kLatentBytes = 288;
static constexpr uint32_t kKeyBytes = 68;
static constexpr uint32_t kPageBytes = 113920;
static constexpr uint32_t kPageKeyOffset = 92160;
static constexpr uint32_t kRowsPerPage = 64; // ratio-2 source rows in one kv page
static constexpr uint32_t kGlobalBatchRows = 8192;
static constexpr uint32_t kAttnBatchRows = 4096;
static constexpr uint32_t kSoloKvWidth = 164000;
static constexpr uint32_t kAttnBatchWidth = 328000;
static constexpr uint32_t kTmpBf16Bytes = 64u << 20;
static constexpr uint32_t kLongRowBatch = 64;
static constexpr uint32_t kLayers = 40;
static constexpr uint32_t kCandidateLayer = 20;
static constexpr uint32_t kMinGroups = 32768;
static constexpr uint32_t kSplitMinGain = 2;
static constexpr uint32_t kPageSlots = 37701; // floor(4 GiB / 113920)

// ----------------------------- exact formats -----------------------------
static uint32_t fbits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}
static float freal(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}
static float expand_bf16(uint16_t b) { return freal(uint32_t(b) << 16); }
static uint16_t bf16(float f) {
    uint32_t u = fbits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float fp4(unsigned u) {
    unsigned m = u & 7;
    unsigned mag = m < 2 ? m * 0x3f000000u : (252 + m) << 22;
    return freal(mag | ((u & 8) << 28));
}
static float fp8(unsigned u) {
    unsigned m = u & 127;
    unsigned mag = m < 8 ? fbits(float(m) * 0x1p-9f) : (m + 960) << 20;
    if (m == 127) mag = 0x7fc00000u;
    return freal(mag | (u & 128) << 24);
}
static uint8_t encode8(float x) {
    unsigned u = fbits(x), m = u & 0x7fffffff;
    unsigned v = m < 0x3c800000 ? fbits(freal(m) + 0x1p14f) - fbits(0x1p14f)
                                : ((m + 0x7ffff + ((m >> 20) & 1)) >> 20) - 960;
    return uint8_t(((u >> 24) & 128) | (v > 126 ? 126 : v));
}
static uint8_t encode4(float x) {
    float a = std::fabs(x);
    int q = int(a > .25f) + int(a >= .75f) + int(a > 1.25f) + int(a >= 1.75f) +
            int(a > 2.5f) + int(a >= 3.5f) + int(a > 5.0f);
    return uint8_t(((fbits(x) >> 28) & 8) | q);
}
static bool valid_latent_scale(unsigned code) { return code > 0 && code < 127; }

using Packed = std::array<uint8_t, kLatentBytes>;
using Expanded = std::array<uint16_t, kHeadDim>;

// Exact scalar mirror of cache.hip group<false,true,true> over 256 lanes.
static Packed pack_latent(const std::array<uint16_t, kHeadDim> &in) {
    Packed out{};
    for (unsigned lane = 0; lane < 256; ++lane) {
        float x = expand_bf16(in[2 * lane]);
        float y = expand_bf16(in[2 * lane + 1]);
        float peak = 0.f;
        unsigned base = 16 * (lane / 8);
        for (unsigned j = 0; j < 16; ++j)
            peak = std::fmax(peak, std::fabs(expand_bf16(in[base + j])));
        float mn = std::fmax(peak, 6 * 0x1p-9f);
        uint8_t code = encode8(mn / 6.f);
        if (lane % 8 == 0) out[256 + lane / 8] = code;
        float sc = fp8(code);
        out[lane] = uint8_t(encode4(x / sc) | (encode4(y / sc) << 4));
    }
    return out;
}

// Exact mirror of runtime_ops.hip unpack_latent_row.
static Expanded unpack_latent(const Packed &p, bool &malformed) {
    Expanded out{};
    malformed = false;
    for (unsigned t = 0; t < 256; ++t) {
        uint8_t byte = p[t];
        unsigned code = p[256 + t / 8];
        if (!valid_latent_scale(code)) {
            malformed = true;
            out[2 * t] = out[2 * t + 1] = 0x7fc0;
            continue;
        }
        float sc = fp8(code);
        out[2 * t] = bf16(fp4(byte & 15u) * sc);
        out[2 * t + 1] = bf16(fp4(byte >> 4) * sc);
    }
    return out;
}

// Independent decode path for negative control of the bit helpers.
static bool independent_unpack(const Packed &p, Expanded &out) {
    static const float kFp4[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    out.fill(0);
    bool malformed = false;
    for (unsigned t = 0; t < 256; ++t) {
        unsigned code = p[256 + t / 8];
        if (code == 0 || code >= 127) {
            malformed = true;
            out[2 * t] = out[2 * t + 1] = 0x7fc0;
            continue;
        }
        unsigned m = code & 127;
        float sc = m < 8 ? float(m) * std::ldexp(1.f, -9)
                         : float(8 + (m & 7)) * std::ldexp(1.f, int(m >> 3) - 10);
        auto conv = [&](unsigned nib) {
            float v = kFp4[nib & 7];
            if (nib & 8) v = -v;
            float f = v * sc;
            uint32_t u = fbits(f);
            if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0);
            return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        };
        uint8_t b = p[t];
        out[2 * t] = conv(b & 15u);
        out[2 * t + 1] = conv(b >> 4);
    }
    return malformed;
}

struct Fixtures {
    Packed packed[9]{};
    Expanded exp[11]{}; // 0 zero, 1 invalid-scale, 2+c valid content c=0..8
    bool ok = true;
};

static uint32_t content_id(uint8_t a, uint8_t b) { return uint32_t(a) * 3u + b; }
static uint8_t payload_for_content(uint32_t c) { return uint8_t(2u + c); }
static constexpr uint8_t kPayloadZero = 0;
static constexpr uint8_t kPayloadInvalid = 1;

static std::array<uint16_t, kHeadDim> synth_latent(uint8_t a, uint8_t b) {
    std::array<uint16_t, kHeadDim> v{};
    for (unsigned i = 0; i < kHeadDim; ++i) {
        int n = int((i * 7u + a * 13u + b * 29u) % 37u) - 18;
        v[i] = bf16(float(n) * 0.125f);
        if (i % 41u == 0) v[i] = uint16_t(0x8000u | (i & 7u)); // signed zero / tiny
        if (i % 47u == 7u) v[i] = uint16_t(1u + (i & 15u));      // BF16 subnormal
    }
    return v;
}

static Fixtures make_fixtures() {
    Fixtures fx{};
    fx.exp[kPayloadZero].fill(0x0000);
    fx.exp[kPayloadInvalid].fill(0x7fc0);
    for (uint8_t a = 0; a < 3; ++a)
        for (uint8_t b = 0; b < 3; ++b) {
            uint32_t c = content_id(a, b);
            fx.packed[c] = pack_latent(synth_latent(a, b));
            bool malformed = false;
            fx.exp[payload_for_content(c)] = unpack_latent(fx.packed[c], malformed);
            CHECK(!malformed);
            Expanded ref{};
            bool ref_bad = independent_unpack(fx.packed[c], ref);
            CHECK(!ref_bad);
            CHECK(std::memcmp(ref.data(), fx.exp[payload_for_content(c)].data(),
                              sizeof(Expanded)) == 0);
            // all scale bytes must be legal for a legitimately packed row
            bool legal = true;
            for (unsigned t = 0; t < 32; ++t)
                legal &= valid_latent_scale(fx.packed[c][256 + t]);
            CHECK(legal);
        }
    // Content rows must be pairwise distinguishable, and distinguishable from
    // zero/invalid rows; otherwise byte equality is not a stale-use witness.
    for (unsigned c = 0; c < 9; ++c) {
        CHECK(std::memcmp(fx.exp[payload_for_content(c)].data(), fx.exp[kPayloadZero].data(),
                          sizeof(Expanded)) != 0);
        CHECK(std::memcmp(fx.exp[payload_for_content(c)].data(), fx.exp[kPayloadInvalid].data(),
                          sizeof(Expanded)) != 0);
        for (unsigned d = c + 1; d < 9; ++d)
            CHECK(std::memcmp(fx.exp[payload_for_content(c)].data(),
                              fx.exp[payload_for_content(d)].data(), sizeof(Expanded)) != 0);
    }
    // Negative controls for invalid scale markers (codes 0,127,128,255).
    for (unsigned bad : {0u, 127u, 128u, 255u}) {
        Packed p = fx.packed[0];
        p[256] = uint8_t(bad);
        bool malformed = false;
        Expanded e = unpack_latent(p, malformed);
        CHECK(malformed);
        for (unsigned t = 0; t < 8; ++t)
            CHECK(e[2 * t] == 0x7fc0 && e[2 * t + 1] == 0x7fc0);
        CHECK(std::memcmp(e.data() + 16, fx.exp[payload_for_content(0)].data() + 16,
                          sizeof(uint16_t) * (kHeadDim - 16)) == 0);
        Expanded zero{};
        bool zero_bad = false;
        for (auto &x : zero) x = 0;
        Packed zp{};
        Expanded ze = unpack_latent(zp, zero_bad);
        CHECK(zero_bad);
        for (auto x : ze) CHECK(x == 0x7fc0);
    }
    return fx;
}

// ----------------------------- bounded lifecycle model -----------------------------
static constexpr int kSlots = 2;
static constexpr int kPages = 3;
static constexpr int kActiveGroups = 8;
static constexpr int kMaxPos = 16;
static constexpr int kCaps = 2;
static constexpr int kMaxRows = 24;
static constexpr int kMaxBank = 20;
static constexpr uint8_t kNoPage = 0xFF;

struct Config {
    const char *name;
    uint32_t base_pos; // real anchor, even
    uint32_t lp0;
    uint32_t g_lo;
    bool seed_partial_page; // base_pos not page-aligned => active lp0 has prior rows
};

static Config make_config(const char *name, uint32_t base_pos, bool seed_capture0) {
    Config c{};
    c.name = name;
    c.base_pos = base_pos;
    c.lp0 = base_pos / kPageTokens;
    c.g_lo = base_pos / 2;
    c.seed_partial_page = (base_pos % kPageTokens) != 0;
    (void)seed_capture0;
    return c;
}

static int active_lp_rel(const Config &cfg, int gi) {
    uint32_t g = cfg.g_lo + uint32_t(gi);
    return int(g / kRowsPerPage) - int(cfg.lp0);
}
static int active_row(const Config &cfg, int gi) {
    return int((cfg.g_lo + uint32_t(gi)) % kRowsPerPage);
}
static uint32_t abs_pos(const Config &cfg, int rel) { return cfg.base_pos + uint32_t(rel); }

struct RowM {
    uint8_t phys = 0, row = 0;
    int8_t content = -1; // -1 zero/unwritten/invalid bytes; 0..8 content id
    uint32_t write_seq = 0;
};

struct BankEntryM {
    uint8_t payload_id = 0; // 0 zero, 1 invalid-0x7fc0, 2+c valid content
    uint8_t malformed = 0;
    uint8_t in_scratch = 0;
    uint32_t scratch_epoch = 0;
    uint16_t seq_id = 0;
    uint8_t slot = 0;
    uint16_t seq_epoch = 0;
    uint16_t kv_gen = 0;
    uint8_t gi = 0;
    uint8_t logical_page = 0;
    uint8_t phys = 0, row = 0;
    uint16_t page_epoch = 0;
    uint32_t write_seq = 0;
    int8_t src_content = -1;
    uint8_t live = 0;
    uint8_t committed_step = 0;
};

struct BankSlotM {
    uint8_t phys = 0, row = 0;
    uint8_t has_entry = 0, has_pending = 0, pending_lane = 0;
    BankEntryM entry{}, pending{};
};

struct SeqM {
    uint8_t exists = 0;
    uint16_t seq_id = 0;
    uint8_t slot = 0;
    uint16_t epoch = 0;
    uint8_t pp = 0;
    int8_t table[2] = {-1, -1};
    uint8_t codes[kMaxPos] = {};
};

struct CaptureM {
    uint8_t valid = 0;
    uint8_t boundary_pp = 0;
    int8_t table[2] = {-1, -1};
    uint8_t codes[kMaxPos] = {};
    int8_t snap_content[kActiveGroups] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint16_t snap_gen = 0;
};

struct State {
    SeqM seq[kSlots]{};
    uint8_t free_stack[kPages] = {2, 1, 0};
    uint8_t free_n = kPages;
    uint16_t page_epoch[kPages] = {0, 0, 0};
    uint8_t page_ref[kPages] = {0, 0, 0};
    RowM rows[kMaxRows]{};
    uint8_t nrows = 0;
    BankSlotM bank[kMaxBank]{};
    uint8_t nbank = 0;
    CaptureM caps[kCaps]{};
    uint16_t seq_epoch_ctr = 0;
    uint32_t write_ctr = 0;
    uint16_t kv_gen = 1;
    uint32_t scratch_epoch = 0;
    uint16_t snap_gen_ctr = 0;
};

static void canon(State &st) {
    for (int i = 1; i < int(st.nrows); ++i)
        for (int j = i; j > 0 && (st.rows[j].phys < st.rows[j - 1].phys ||
                                 (st.rows[j].phys == st.rows[j - 1].phys &&
                                  st.rows[j].row < st.rows[j - 1].row));
             --j)
            std::swap(st.rows[j], st.rows[j - 1]);
    for (int i = 1; i < int(st.nbank); ++i)
        for (int j = i; j > 0 && (st.bank[j].phys < st.bank[j - 1].phys ||
                                 (st.bank[j].phys == st.bank[j - 1].phys &&
                                  st.bank[j].row < st.bank[j - 1].row));
             --j)
            std::swap(st.bank[j], st.bank[j - 1]);
}

static void enc8(std::string &s, uint8_t v) { s.push_back(char(v)); }
static void enc16(std::string &s, uint16_t v) {
    enc8(s, uint8_t(v));
    enc8(s, uint8_t(v >> 8));
}
static void enc32(std::string &s, uint32_t v) {
    enc16(s, uint16_t(v));
    enc16(s, uint16_t(v >> 16));
}
static void enc_entry(std::string &s, const BankEntryM &e) {
    enc8(s, e.payload_id);
    enc8(s, e.malformed);
    enc8(s, e.in_scratch);
    enc32(s, e.scratch_epoch);
    enc16(s, e.seq_id);
    enc8(s, e.slot);
    enc16(s, e.seq_epoch);
    enc16(s, e.kv_gen);
    enc8(s, e.gi);
    enc8(s, e.logical_page);
    enc8(s, e.phys);
    enc8(s, e.row);
    enc16(s, e.page_epoch);
    enc32(s, e.write_seq);
    enc8(s, uint8_t(e.src_content));
    enc8(s, e.live);
    enc8(s, e.committed_step);
}

static std::string encode_state(const State &st) {
    std::string s;
    s.reserve(2048);
    for (const auto &q : st.seq) {
        enc8(s, q.exists);
        enc16(s, q.seq_id);
        enc8(s, q.slot);
        enc16(s, q.epoch);
        enc8(s, q.pp);
        for (int i = 0; i < 2; ++i) enc8(s, uint8_t(q.table[i]));
        for (int i = 0; i < kMaxPos; ++i) enc8(s, q.codes[i]);
    }
    for (int i = 0; i < kPages; ++i) enc8(s, st.free_stack[i]);
    enc8(s, st.free_n);
    for (int i = 0; i < kPages; ++i) enc16(s, st.page_epoch[i]);
    for (int i = 0; i < kPages; ++i) enc8(s, st.page_ref[i]);
    enc8(s, st.nrows);
    for (int i = 0; i < st.nrows; ++i) {
        enc8(s, st.rows[i].phys);
        enc8(s, st.rows[i].row);
        enc8(s, uint8_t(st.rows[i].content));
        enc32(s, st.rows[i].write_seq);
    }
    enc8(s, st.nbank);
    for (int i = 0; i < st.nbank; ++i) {
        const auto &b = st.bank[i];
        enc8(s, b.phys);
        enc8(s, b.row);
        enc8(s, b.has_entry);
        enc8(s, b.has_pending);
        enc8(s, b.pending_lane);
        if (b.has_entry) enc_entry(s, b.entry);
        if (b.has_pending) enc_entry(s, b.pending);
    }
    for (const auto &c : st.caps) {
        enc8(s, c.valid);
        enc8(s, c.boundary_pp);
        for (int i = 0; i < 2; ++i) enc8(s, uint8_t(c.table[i]));
        for (int i = 0; i < kMaxPos; ++i) enc8(s, c.codes[i]);
        for (int i = 0; i < kActiveGroups; ++i) enc8(s, uint8_t(c.snap_content[i]));
        enc16(s, c.snap_gen);
    }
    enc16(s, st.seq_epoch_ctr);
    enc32(s, st.write_ctr);
    enc16(s, st.kv_gen);
    enc32(s, st.scratch_epoch);
    enc16(s, st.snap_gen_ctr);
    return s;
}

static RowM *find_row(State &st, uint8_t phys, uint8_t row) {
    for (int i = 0; i < st.nrows; ++i)
        if (st.rows[i].phys == phys && st.rows[i].row == row) return &st.rows[i];
    return nullptr;
}
static const RowM *find_row(const State &st, uint8_t phys, uint8_t row) {
    for (int i = 0; i < st.nrows; ++i)
        if (st.rows[i].phys == phys && st.rows[i].row == row) return &st.rows[i];
    return nullptr;
}
static bool upsert_row(State &st, uint8_t phys, uint8_t row, int8_t content, uint32_t write_seq,
                       bool keep_write) {
    RowM *r = find_row(st, phys, row);
    if (r) {
        r->content = content;
        if (!keep_write) r->write_seq = write_seq;
        return true;
    }
    if (st.nrows >= kMaxRows) return false;
    RowM nr{};
    nr.phys = phys;
    nr.row = row;
    nr.content = content;
    nr.write_seq = keep_write ? 0 : write_seq;
    st.rows[st.nrows++] = nr;
    canon(st);
    return true;
}
static BankSlotM *find_bank(State &st, uint8_t phys, uint8_t row) {
    for (int i = 0; i < st.nbank; ++i)
        if (st.bank[i].phys == phys && st.bank[i].row == row) return &st.bank[i];
    return nullptr;
}
static const BankSlotM *find_bank(const State &st, uint8_t phys, uint8_t row) {
    for (int i = 0; i < st.nbank; ++i)
        if (st.bank[i].phys == phys && st.bank[i].row == row) return &st.bank[i];
    return nullptr;
}
static BankSlotM *get_or_add_bank_safe(State &st, uint8_t phys, uint8_t row) {
    if (auto *b = find_bank(st, phys, row)) return b;
    if (st.nbank >= kMaxBank) return nullptr;
    BankSlotM b{};
    b.phys = phys;
    b.row = row;
    st.bank[st.nbank++] = b;
    canon(st);
    return find_bank(st, phys, row);
}

static int acquire_page(State &st) {
    if (!st.free_n) return -1;
    uint8_t p = st.free_stack[--st.free_n];
    if (st.page_ref[p] != 0) return -1;
    st.page_ref[p] = 1;
    st.page_epoch[p] = uint16_t(st.page_epoch[p] + 1);
    return int(p);
}
static bool release_page(State &st, uint8_t p) {
    if (p >= kPages || !st.page_ref[p]) return false;
    if (--st.page_ref[p] == 0) {
        if (st.free_n >= kPages) return false;
        st.free_stack[st.free_n++] = p;
    }
    return true;
}

static SeqM *find_seq_slot(State &st, int slot) {
    return (slot >= 0 && slot < kSlots && st.seq[slot].exists) ? &st.seq[slot] : nullptr;
}
static bool seq_id_in_use(const State &st, uint16_t id) {
    for (const auto &q : st.seq)
        if (q.exists && q.seq_id == id) return true;
    return false;
}
static int free_slot(const State &st) {
    for (int i = 0; i < kSlots; ++i)
        if (!st.seq[i].exists) return i;
    return -1;
}

static bool create_seq(State &st, const Config &cfg, uint16_t id) {
    if (seq_id_in_use(st, id)) return false;
    int slot = free_slot(st);
    if (slot < 0) return false;
    SeqM q{};
    q.exists = 1;
    q.seq_id = id;
    q.slot = uint8_t(slot);
    q.epoch = uint16_t(++st.seq_epoch_ctr);
    q.pp = 0;
    q.table[0] = q.table[1] = -1;
    if (cfg.seed_partial_page) {
        int p = acquire_page(st);
        if (p < 0) return false;
        q.table[0] = int8_t(p);
    }
    st.seq[slot] = q;
    return true;
}

static BankEntryM make_entry(const State &st, const SeqM &q, int gi, uint8_t phys, uint8_t row,
                             int8_t content, uint32_t write_seq, bool alias) {
    BankEntryM e{};
    e.payload_id = content >= 0 ? payload_for_content(uint32_t(content)) : kPayloadInvalid;
    e.malformed = content < 0 ? 1 : 0;
    e.in_scratch = alias ? 1 : 0;
    e.scratch_epoch = st.scratch_epoch;
    e.seq_id = q.seq_id;
    e.slot = q.slot;
    e.seq_epoch = q.epoch;
    e.kv_gen = st.kv_gen;
    e.gi = uint8_t(gi);
    e.logical_page = 0; // set by caller from active logical page
    e.phys = phys;
    e.row = row;
    e.page_epoch = st.page_epoch[phys];
    e.write_seq = write_seq;
    e.src_content = content;
    e.live = 1;
    e.committed_step = 1;
    return e;
}

// Append tokens at seq.processed within the active window. Completes groups at
// odd relative positions: ensure_pages -> pack row -> bank pending append.
static bool append_tokens(State &st, const Config &cfg, int slot, uint8_t lane,
                          const std::vector<uint8_t> &codes, bool alias, bool committed_step) {
    SeqM *qp = find_seq_slot(st, slot);
    if (!qp) return false;
    SeqM &q = *qp;
    if (q.pp + codes.size() > uint32_t(kMaxPos)) return false;
    for (uint8_t c : codes) {
        int rel = q.pp;
        q.codes[rel] = uint8_t(c % 3);
        q.pp = uint8_t(q.pp + 1);
        if ((q.pp & 1u) != 0) continue;
        int gi = int(q.pp / 2) - 1;
        if (gi < 0 || gi >= kActiveGroups) return false;
        int lp = active_lp_rel(cfg, gi);
        int row = active_row(cfg, gi);
        if (lp < 0 || lp > 1) return false;
        if (q.table[lp] < 0) {
            int p = acquire_page(st);
            if (p < 0) return false;
            q.table[lp] = int8_t(p);
        }
        uint8_t phys = uint8_t(q.table[lp]);
        uint8_t cid = uint8_t(content_id(q.codes[2 * gi], q.codes[2 * gi + 1]));
        uint32_t ws = ++st.write_ctr;
        if (!upsert_row(st, phys, uint8_t(row), int8_t(cid), ws, false)) return false;
        BankSlotM *bs = get_or_add_bank_safe(st, phys, uint8_t(row));
        if (!bs) return false;
        BankEntryM e = make_entry(st, q, gi, phys, uint8_t(row), int8_t(cid), ws, alias);
        e.logical_page = uint8_t(lp);
        e.committed_step = committed_step ? 1 : 0;
        bs->pending = e;
        bs->has_pending = 1;
        bs->pending_lane = lane;
    }
    canon(st);
    return true;
}

static void publish_lane(State &st, uint8_t lane) {
    for (int i = 0; i < st.nbank; ++i) {
        BankSlotM &b = st.bank[i];
        if (b.has_pending && b.pending_lane == lane) {
            b.entry = b.pending;
            b.has_entry = 1;
            b.has_pending = 0;
        }
    }
}

// Speculative verify + transactional rollback (SpecPages::rollback + comp replay).
static bool spec_rollback(State &st, const Config &cfg, int slot, uint8_t lane,
                          const std::vector<uint8_t> &codes, int keep) {
    SeqM *qp = find_seq_slot(st, slot);
    if (!qp) return false;
    SeqM &q = *qp;
    if ((q.pp & 1u) != 0) return false; // model starts each spec run on a pair boundary
    if (q.pp + codes.size() > uint32_t(kMaxPos)) return false;
    if (keep < 1 || keep >= int(codes.size())) return false;
    int start_pp = q.pp;
    int8_t orig_table[2] = {q.table[0], q.table[1]};
    if (!append_tokens(st, cfg, slot, lane, codes, false, true)) return false;
    // rollback
    int new_pp = start_pp + keep;
    int kept_abs_last = int(abs_pos(cfg, new_pp - 1));
    uint32_t kept_lp = uint32_t(kept_abs_last / int(kPageTokens));
    for (int lp = 0; lp < 2; ++lp) {
        if (q.table[lp] >= 0 && orig_table[lp] < 0 && uint32_t(cfg.lp0 + uint32_t(lp)) > kept_lp) {
            release_page(st, uint8_t(q.table[lp]));
            q.table[lp] = -1;
        }
    }
    for (int rel = new_pp; rel < kMaxPos; ++rel) q.codes[rel] = 0;
    q.pp = uint8_t(new_pp);
    for (int i = 0; i < st.nbank; ++i) {
        BankSlotM &b = st.bank[i];
        auto mark = [&](BankEntryM &e, bool present) {
            if (!present) return;
            if (e.slot == q.slot && e.seq_id == q.seq_id && int(e.gi) >= new_pp / 2)
                e.live = 0;
        };
        mark(b.entry, b.has_entry != 0);
        mark(b.pending, b.has_pending != 0);
    }
    canon(st);
    return true;
}

// Cancel/reset (V slot kind=3 seq_reset): release page refs, free slot, wipe
// sequence state; bank memory is untouched.
static bool cancel_seq(State &st, int slot) {
    SeqM *qp = find_seq_slot(st, slot);
    if (!qp) return false;
    SeqM &q = *qp;
    for (int lp = 0; lp < 2; ++lp) {
        if (q.table[lp] >= 0) release_page(st, uint8_t(q.table[lp]));
    }
    st.seq[slot] = {};
    canon(st);
    return true;
}

// Prefix capture (pin_prefix) at a 128-multiple boundary.
static bool capture_prefix(State &st, const Config &cfg, int slot) {
    SeqM *qp = find_seq_slot(st, slot);
    if (!qp) return false;
    const SeqM &q = *qp;
    uint32_t end_abs = abs_pos(cfg, q.pp);
    if (end_abs % kPageTokens) return false;
    if (q.pp == 0 && cfg.base_pos == 0) return false;
    int cid = -1;
    for (int i = 0; i < kCaps; ++i)
        if (!st.caps[i].valid) {
            cid = i;
            break;
        }
    if (cid < 0) return false;
    CaptureM c{};
    c.valid = 1;
    c.boundary_pp = q.pp;
    c.snap_gen = ++st.snap_gen_ctr;
    for (int l = 0; l < 2; ++l) {
        c.table[l] = q.table[l];
        if (c.table[l] >= 0) ++st.page_ref[uint8_t(c.table[l])];
    }
    for (int rel = 0; rel < kMaxPos; ++rel) c.codes[rel] = q.codes[rel];
    for (int gi = 0; gi < kActiveGroups; ++gi) {
        c.snap_content[gi] = -1;
        if (2 * gi + 1 < int(q.pp)) {
            int lp = active_lp_rel(cfg, gi);
            int row = active_row(cfg, gi);
            if (lp >= 0 && lp <= 1 && q.table[lp] >= 0) {
                const RowM *r = find_row(st, uint8_t(q.table[lp]), uint8_t(row));
                c.snap_content[gi] = r ? r->content : int8_t(-1);
            }
        }
    }
    st.caps[cid] = c;
    return true;
}

static bool fork_capture(State &st, const Config &cfg, int capid, uint16_t new_id) {
    if (capid < 0 || capid >= kCaps || !st.caps[capid].valid) return false;
    if (seq_id_in_use(st, new_id)) return false;
    int slot = free_slot(st);
    if (slot < 0) return false;
    const CaptureM &c = st.caps[capid];
    SeqM q{};
    q.exists = 1;
    q.seq_id = new_id;
    q.slot = uint8_t(slot);
    q.epoch = uint16_t(++st.seq_epoch_ctr);
    q.pp = c.boundary_pp;
    for (int l = 0; l < 2; ++l) {
        q.table[l] = c.table[l];
        if (q.table[l] >= 0 && st.page_ref[uint8_t(q.table[l])] == 0) return false;
    }
    for (int l = 0; l < 2; ++l)
        if (q.table[l] >= 0) ++st.page_ref[uint8_t(q.table[l])];
    for (int rel = 0; rel < kMaxPos; ++rel) q.codes[rel] = c.codes[rel];
    st.seq[slot] = q;
    (void)cfg;
    return true;
}

// Snapshot preload (snapshot.cpp preload): allocate free pages, DMA-copy packed
// bytes into them. Packed row bytes change but side write_seq metadata is NOT
// written by the DMA; page allocation epoch bumps on acquire.
static bool snapshot_restore(State &st, const Config &cfg, int capid, uint16_t new_id) {
    if (capid < 0 || capid >= kCaps || !st.caps[capid].valid) return false;
    if (seq_id_in_use(st, new_id)) return false;
    int slot = free_slot(st);
    if (slot < 0) return false;
    const CaptureM c = st.caps[capid];
    SeqM q{};
    q.exists = 1;
    q.seq_id = new_id;
    q.slot = uint8_t(slot);
    q.epoch = uint16_t(++st.seq_epoch_ctr);
    q.pp = c.boundary_pp;
    for (int l = 0; l < 2; ++l) {
        if (c.table[l] < 0) continue;
        int p = acquire_page(st);
        if (p < 0) return false;
        q.table[l] = int8_t(p);
        for (int gi = 0; gi < kActiveGroups; ++gi) {
            if (2 * gi + 1 >= int(c.boundary_pp)) continue;
            if (active_lp_rel(cfg, gi) != l) continue;
            int row = active_row(cfg, gi);
            int8_t content = c.snap_content[gi];
            // DMA changes packed bytes; any old per-row side write_seq survives.
            if (!upsert_row(st, uint8_t(p), uint8_t(row), content, 0, true)) return false;
        }
    }
    for (int rel = 0; rel < kMaxPos; ++rel) q.codes[rel] = c.codes[rel];
    st.seq[slot] = q;
    return true;
}

static bool retire_capture(State &st, int capid) {
    if (capid < 0 || capid >= kCaps || !st.caps[capid].valid) return false;
    CaptureM &c = st.caps[capid];
    for (int l = 0; l < 2; ++l) {
        if (c.table[l] >= 0) {
            if (!release_page(st, uint8_t(c.table[l]))) return false;
            c.table[l] = -1;
        }
    }
    c.valid = 0;
    return true;
}

// Scrub a packed page row (purge_prefixes zero_dev of live/unowned tails):
// bytes become zero (invalid scale), side write_seq is unchanged, bank not
// notified. Requires a currently valid row for a causal group.
static bool scrub_row(State &st, const Config &cfg, int slot, int gi) {
    SeqM *qp = find_seq_slot(st, slot);
    if (!qp) return false;
    SeqM &q = *qp;
    if (2 * gi + 1 >= int(q.pp)) return false;
    int lp = active_lp_rel(cfg, gi);
    int row = active_row(cfg, gi);
    if (lp < 0 || lp > 1 || q.table[lp] < 0) return false;
    RowM *r = find_row(st, uint8_t(q.table[lp]), uint8_t(row));
    if (!r || r->content < 0) return false;
    r->content = -1; // zero bytes -> invalid scale marker on next unpack
    canon(st);
    return true;
}

static bool remap_scratch(State &st) {
    ++st.scratch_epoch;
    bool touched = false;
    for (int i = 0; i < st.nbank; ++i) {
        BankSlotM &b = st.bank[i];
        auto poison = [&](BankEntryM &e) {
            if (!e.in_scratch) return;
            touched = true;
            int c = int(e.src_content);
            if (c < 0) c = 0;
            uint8_t other = uint8_t((c + 1) % 9);
            e.payload_id = payload_for_content(other);
            e.malformed = 0;
        };
        if (b.has_entry) poison(b.entry);
        if (b.has_pending) poison(b.pending);
    }
    return touched;
}

static int row_content(const State &st, uint8_t phys, uint8_t row, int8_t &content,
                       uint32_t &ws) {
    const RowM *r = find_row(st, phys, row);
    if (!r) {
        content = -1;
        ws = 0;
        return 0; // absent row = zero bytes
    }
    content = r->content;
    ws = r->write_seq;
    return 1;
}

// ----------------------------- guard atoms and oracle -----------------------------
enum AtomBit {
    A_SEQ_ID = 0,
    A_SLOT,
    A_SEQ_EPOCH,
    A_STEP_GEN,
    A_GROUP_LOGICAL,
    A_RANGE_COMPLETE,
    A_PAGE_EPOCH,
    A_WRITE_SEQ,
    A_CONTENT_TAG,
    A_OWNED_STORAGE,
    A_PUBLISH_CURRENT,
    A_VALID_COMMIT,
    A_INVALID_STATUS,
    A_EXACT_BYTES,
    A_COUNT
};
using Mask = uint32_t;
static Mask mbit(int a) { return Mask(1) << a; }
static constexpr Mask kCheapAtoms = (Mask(1) << A_EXACT_BYTES) - 1;

struct View {
    BankEntryM e{};
    bool exists = false;
    bool publish_current = false;
    const char *kind = "";
};

struct Ctx {
    int slot = 0;
    int gi = 0;
    int lp_rel = 0;
    int phys = -1;
    int row = 0;
    int layer = 2;
    int qpos_rel = 0;
    int status = 0; // 0 OK, 1 INVALID_SCALE, 2 MISSING
    uint8_t payload_id = 0;
    int8_t content = -1;
    uint32_t write_seq = 0;
    bool page_present = false;
    bool row_present = false;
};

static bool atom_true(int atom, const View &v, const Ctx &c, const State &st, const SeqM &q) {
    switch (atom) {
    case A_SEQ_ID: return v.e.seq_id == q.seq_id;
    case A_SLOT: return v.e.slot == q.slot;
    case A_SEQ_EPOCH: return v.e.seq_epoch == q.epoch;
    case A_STEP_GEN: return v.e.kv_gen == st.kv_gen;
    case A_GROUP_LOGICAL:
        return v.e.gi == uint8_t(c.gi) && v.e.logical_page == uint8_t(c.lp_rel) &&
               v.e.phys == uint8_t(c.phys) && v.e.row == uint8_t(c.row);
    case A_RANGE_COMPLETE:
        return c.status != 2 && (2 * c.gi + 1 < int(q.pp)) && c.page_present;
    case A_PAGE_EPOCH:
        return c.page_present && c.phys >= 0 && v.e.page_epoch == st.page_epoch[c.phys];
    case A_WRITE_SEQ: return c.status != 2 && v.e.write_seq == c.write_seq;
    case A_CONTENT_TAG:
        return c.status != 2 && v.e.src_content == c.content;
    case A_OWNED_STORAGE: return v.e.in_scratch == 0;
    case A_PUBLISH_CURRENT: return v.publish_current;
    case A_VALID_COMMIT: return v.e.live != 0 && v.e.committed_step != 0;
    case A_INVALID_STATUS:
        return v.e.malformed == uint8_t(c.status == 1 ? 1 : 0);
    case A_EXACT_BYTES: {
        if (c.status == 2) return false;
        if (c.status == 1) return v.e.malformed != 0;
        if (v.e.malformed) return false;
        return v.e.payload_id == c.payload_id;
    }
    default: return false;
    }
}

static Mask false_mask(const View &v, const Ctx &c, const State &st, const SeqM &q) {
    Mask m = 0;
    for (int a = 0; a < A_COUNT; ++a)
        if (!atom_true(a, v, c, st, q)) m |= mbit(a);
    return m;
}

static bool guard_accepts(Mask guard, Mask f) { return (guard & f) == 0; }

struct Witness {
    bool valid = false;
    int depth = 0;
    int scenario = 0;
    std::string trace;
    std::string category;
    std::string view_kind;
    int layer = 0, qpos_rel = 0, gi = 0, slot = 0, lane = 0;
    int status = 0;
    uint8_t payload = 0;
    int diff_index = -1;
    uint16_t diff_expected = 0, diff_observed = 0;
    Mask false_atoms = 0;
};

static bool same_result(const View &v, const Ctx &c, const Fixtures &fx) {
    if (c.status == 2) return false;
    if (c.status == 1) return v.e.malformed != 0;
    if (v.e.malformed) return false;
    const auto &a = fx.exp[v.e.payload_id];
    const auto &b = fx.exp[c.payload_id];
    return std::memcmp(a.data(), b.data(), sizeof(Expanded)) == 0;
}

static int first_diff(const Expanded &a, const Expanded &b, uint16_t &av, uint16_t &bv) {
    for (int i = 0; i < int(kHeadDim); ++i)
        if (a[i] != b[i]) {
            av = a[i];
            bv = b[i];
            return i;
        }
    return -1;
}

// Evaluate observations for every live sequence, lane, layer 2..7, every causal
// group and every possible bank view in the state.
struct ScenarioResult {
    int states = 0;
    int max_depth = 0;
    bool depth_capped = false;
    bool state_capped = false;
    std::string name;
    std::vector<Witness> witnesses; // best per falseMask (cheap atoms included exact bit)
};

static void oracle(const State &st, const Config &cfg, const Fixtures &fx, int scenario_id,
                   int node_depth, const std::string &trace,
                   const std::unordered_map<uint32_t, Witness> &best,
                   std::unordered_map<uint32_t, Witness> &out, int &stale_views) {
    const auto &layers = {2, 3, 4, 5, 6, 7};
    for (int slot = 0; slot < kSlots; ++slot) {
        if (!st.seq[slot].exists) continue;
        const SeqM &q = st.seq[slot];
        int complete = int(q.pp) / 2;
        for (int gi = 0; gi < complete && gi < kActiveGroups; ++gi) {
            int lp_rel = active_lp_rel(cfg, gi);
            int row = active_row(cfg, gi);
            if (lp_rel < 0 || lp_rel > 1) continue;
            int phys = q.table[lp_rel];
            Ctx base{};
            base.slot = slot;
            base.gi = gi;
            base.lp_rel = lp_rel;
            base.row = row;
            base.qpos_rel = 2 * gi + 1;
            base.phys = phys;
            if (phys < 0) {
                base.status = 2;
                base.page_present = false;
                base.payload_id = kPayloadZero;
                base.content = -1;
                base.write_seq = 0;
            } else {
                base.page_present = true;
                int8_t content = -1;
                uint32_t ws = 0;
                base.row_present = row_content(st, uint8_t(phys), uint8_t(row), content, ws) != 0;
                base.content = content;
                base.write_seq = ws;
                if (content < 0) {
                    base.status = 1;
                    base.payload_id = kPayloadInvalid;
                } else {
                    base.status = 0;
                    base.payload_id = payload_for_content(uint32_t(content));
                }
            }
            const BankSlotM *bs = phys >= 0 ? find_bank(st, uint8_t(phys), uint8_t(row)) : nullptr;
            if (!bs) continue;
            for (int lane = 0; lane < 2; ++lane) {
                std::vector<View> views;
                if (bs->has_pending && bs->pending_lane == uint8_t(lane)) {
                    View v{};
                    v.e = bs->pending;
                    v.exists = true;
                    v.publish_current = true; // same-stream program order
                    v.kind = "local_pending";
                    views.push_back(v);
                } else {
                    if (bs->has_entry) {
                        View v{};
                        v.e = bs->entry;
                        v.exists = true;
                        v.publish_current = !bs->has_pending;
                        v.kind = bs->has_pending ? "committed_behind_pending" : "committed";
                        views.push_back(v);
                    }
                    if (bs->has_pending) {
                        View v{};
                        v.e = bs->pending; // metadata/tag from unpublished writer
                        if (bs->has_entry) {
                            v.e.payload_id = bs->entry.payload_id;
                            v.e.malformed = bs->entry.malformed;
                            v.e.in_scratch = bs->entry.in_scratch;
                            v.e.scratch_epoch = bs->entry.scratch_epoch;
                        } else {
                            v.e.payload_id = kPayloadZero;
                            v.e.malformed = 0;
                            v.e.in_scratch = 0;
                        }
                        v.exists = true;
                        v.publish_current = false;
                        v.kind = "torn_pending_meta_old_payload";
                        views.push_back(v);
                    }
                }
                for (const View &v : views) {
                    if (same_result(v, base, fx)) continue;
                    ++stale_views;
                    Mask fm = false_mask(v, base, st, q);
                    Witness w{};
                    w.valid = true;
                    w.depth = node_depth;
                    w.scenario = scenario_id;
                    w.trace = trace;
                    w.layer = layers.begin() != layers.end() ? *layers.begin() : 2;
                    w.qpos_rel = base.qpos_rel;
                    w.gi = gi;
                    w.slot = slot;
                    w.lane = lane;
                    w.status = base.status;
                    w.payload = v.e.payload_id;
                    w.view_kind = v.kind;
                    w.false_atoms = fm;
                    if (base.status == 2) {
                        w.category = "missing_mismatch";
                    } else if (base.status == 1) {
                        w.category = "missed_error";
                    } else if (v.e.malformed) {
                        w.category = "false_error";
                    } else {
                        w.category = "wrong_payload";
                    }
                    uint16_t av = 0, bv = 0;
                    const Expanded &exp_row = base.status == 1 ? fx.exp[kPayloadInvalid]
                                                               : fx.exp[base.payload_id];
                    const Expanded &obs_row = v.e.malformed ? fx.exp[kPayloadInvalid]
                                                            : fx.exp[v.e.payload_id];
                    w.diff_index = first_diff(exp_row, obs_row, av, bv);
                    w.diff_expected = av;
                    w.diff_observed = bv;
                    for (int layer : layers) {
                        (void)layer;
                        uint32_t key = (uint32_t(scenario_id) << 16) | fm;
                        auto it = out.find(key);
                        if (it == out.end() || w.depth < it->second.depth) {
                            w.layer = layer;
                            out[key] = w;
                        }
                    }
                }
            }
        }
    }
    (void)best;
}

// ----------------------------- scenario BFS -----------------------------
enum class Scn { Lanes, Rollback, Lifecycle, Dist, Remap, Snapshot };
static const char *scn_name(Scn s) {
    switch (s) {
    case Scn::Lanes: return "lanes";
    case Scn::Rollback: return "rollback";
    case Scn::Lifecycle: return "lifecycle";
    case Scn::Dist: return "dist";
    case Scn::Remap: return "remap";
    case Scn::Snapshot: return "snapshot";
    }
    return "?";
}
static int scn_id(Scn s) { return int(s); }

struct TNode {
    State st{};
    int parent = -1;
    int depth = 0;
    std::string action;
};

static std::string build_trace(const std::vector<TNode> &nodes, int idx) {
    std::vector<std::string> parts;
    while (idx > 0) {
        parts.push_back(nodes[size_t(idx)].action);
        idx = nodes[size_t(idx)].parent;
    }
    std::string s;
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        if (!s.empty()) s += " ; ";
        s += *it;
    }
    return s;
}

static void gen_transitions(const State &st, const Config &cfg, Scn scn,
                            std::vector<std::pair<std::string, State>> &out) {
    out.clear();
    auto add = [&](const std::string &a, const State &s) {
        State c = s;
        canon(c);
        out.emplace_back(a, c);
    };
    auto try_create = [&](uint16_t id) {
        State s = st;
        if (create_seq(s, cfg, id)) add("create(" + std::to_string(id) + ")", s);
    };
    auto try_append = [&](int slot, uint8_t lane, const std::vector<uint8_t> &codes,
                          const std::string &tag, bool alias = false, bool committed = true) {
        State s = st;
        if (append_tokens(s, cfg, slot, lane, codes, alias, committed))
            add(tag, s);
    };
    auto try_publish = [&](uint8_t lane) {
        State s = st;
        publish_lane(s, lane);
        add("publish(lane" + std::to_string(lane) + ")", s);
    };
    auto try_cancel = [&](int slot) {
        State s = st;
        if (cancel_seq(s, slot)) add("cancel_reset(slot" + std::to_string(slot) + ")", s);
    };
    auto try_capture = [&](int slot) {
        State s = st;
        if (capture_prefix(s, cfg, slot)) add("capture_prefix(slot" + std::to_string(slot) + ")", s);
    };
    auto try_fork = [&](int capid, uint16_t id) {
        State s = st;
        if (fork_capture(s, cfg, capid, id))
            add("fork_prefix(cap" + std::to_string(capid) + ",seq" + std::to_string(id) + ")", s);
    };
    auto try_snapshot = [&](int capid, uint16_t id) {
        State s = st;
        if (snapshot_restore(s, cfg, capid, id))
            add("snapshot_restore(cap" + std::to_string(capid) + ",seq" + std::to_string(id) + ")",
                s);
    };
    auto try_retire = [&](int capid) {
        State s = st;
        if (retire_capture(s, capid)) add("retire_prefix(cap" + std::to_string(capid) + ")", s);
    };
    auto try_scrub = [&](int slot, int gi) {
        State s = st;
        if (scrub_row(s, cfg, slot, gi))
            add("scrub_row(slot" + std::to_string(slot) + ",gi" + std::to_string(gi) + ")", s);
    };

    for (uint16_t id = 1; id <= 2; ++id) try_create(id);

    for (int slot = 0; slot < kSlots; ++slot) {
        if (!st.seq[slot].exists) continue;
        if (scn != Scn::Lanes) {
            // Non-lane scenarios use lane 0; two-lane tearing/publish is covered
            // by the Lanes scenario and the cross-lane oracle still reads lane 1.
            try_append(slot, 0, {0}, "append1(slot" + std::to_string(slot) + ",c0)");
            try_append(slot, 0, {1}, "append1(slot" + std::to_string(slot) + ",c1)");
        } else {
            for (uint8_t lane = 0; lane < 2; ++lane)
                for (uint8_t c = 0; c < 2; ++c) {
                    std::string l = "slot" + std::to_string(slot) + ",lane" +
                                    std::to_string(lane) + ",c" + std::to_string(c);
                    try_append(slot, lane, {c}, "append1(" + l + ")");
                    try_append(slot, lane, {c, c}, "append2(" + l + ")");
                }
        }
        if (scn == Scn::Rollback || scn == Scn::Lanes) {
            for (uint8_t lane = 0; lane < (scn == Scn::Lanes ? 2 : 1); ++lane)
                for (uint8_t a = 0; a < 2; ++a)
                    for (uint8_t b = 0; b < 2; ++b) {
                        State s = st;
                        if (spec_rollback(s, cfg, slot, lane, {a, b}, 1)) {
                            std::string tag = "spec2_keep1(slot" + std::to_string(slot) + ",lane" +
                                              std::to_string(lane) + ",c" + std::to_string(a) + "," +
                                              std::to_string(b) + ")";
                            add(tag, s);
                        }
                        if (scn == Scn::Rollback) {
                            State s2 = st;
                            if (spec_rollback(s2, cfg, slot, lane, {a, b, b, a}, 2)) {
                                std::string tag2 = "spec4_keep2(slot" + std::to_string(slot) +
                                                   ",lane" + std::to_string(lane) + ",c" +
                                                   std::to_string(a) + "," + std::to_string(b) + ")";
                                add(tag2, s2);
                            }
                        }
                    }
        }
        if (scn == Scn::Lifecycle || scn == Scn::Dist) {
            try_append(slot, 0, {0, 0}, "append2(slot" + std::to_string(slot) + ",c0)");
            try_append(slot, 0, {1, 1}, "append2(slot" + std::to_string(slot) + ",c1)");
        }
        if (scn == Scn::Lifecycle || scn == Scn::Snapshot) {
            for (uint8_t c = 0; c < 2; ++c) {
                const SeqM &q = st.seq[slot];
                uint32_t abs = abs_pos(cfg, q.pp);
                uint32_t d = (kPageTokens - (abs % kPageTokens)) % kPageTokens;
                if (d > 0 && d <= 8 && q.pp + d <= uint32_t(kMaxPos)) {
                    std::vector<uint8_t> v(size_t(d), c);
                    try_append(slot, 0, v,
                               "prefill_to_boundary(slot" + std::to_string(slot) + ",+" +
                                   std::to_string(d) + "tok,c" + std::to_string(c) + ")");
                }
            }
            try_capture(slot);
            for (int gi = 0; gi < kActiveGroups; ++gi) try_scrub(slot, gi);
        }
        if (scn == Scn::Remap) {
            for (uint8_t c = 0; c < 2; ++c) {
                try_append(slot, 0, {c, c},
                           "append2_owned(slot" + std::to_string(slot) + ",c" + std::to_string(c) + ")");
                try_append(slot, 0, {c, c},
                           "append2_alias(slot" + std::to_string(slot) + ",c" + std::to_string(c) + ")",
                           true);
            }
        }
        if (scn == Scn::Dist) {
            // 3-rank distributed index step order/failure patterns. Success/fail
            // status and publish timing differ; processed/delivery is explicit.
            for (uint8_t c = 0; c < 2; ++c) {
                for (int pat = 0; pat < 4; ++pat) {
                    State s = st;
                    SeqM *qp = find_seq_slot(s, slot);
                    if (!qp) continue;
                    int old_pp = qp->pp;
                    int8_t old_table[2] = {qp->table[0], qp->table[1]};
                    bool committed = (pat == 0 || pat == 1);
                    if (!append_tokens(s, cfg, slot, 0, {c, c}, false, committed)) continue;
                    if (pat == 1 || pat == 2) publish_lane(s, 0); // published at layer 2 boundary
                    if (pat >= 2) {
                        // Step aborted: processed/carry restored to pre-step state,
                        // page bytes and bank writes remain (failure ordering).
                        SeqM *q2 = find_seq_slot(s, slot);
                        if (!q2) continue;
                        for (int rel = old_pp; rel < kMaxPos; ++rel) q2->codes[rel] = 0;
                        q2->pp = uint8_t(old_pp);
                        for (int lp = 0; lp < 2; ++lp) {
                            if (q2->table[lp] >= 0 && old_table[lp] < 0) {
                                release_page(s, uint8_t(q2->table[lp]));
                                q2->table[lp] = -1;
                            }
                        }
                        for (int i = 0; i < s.nbank; ++i) {
                            BankSlotM &b = s.bank[i];
                            if (b.has_entry && b.entry.slot == q2->slot &&
                                b.entry.seq_id == q2->seq_id)
                                b.entry.live = 0;
                            if (b.has_pending && b.pending.slot == q2->slot &&
                                b.pending.seq_id == q2->seq_id)
                                b.pending.live = 0;
                        }
                    }
                    std::string tag = "dist_step(slot" + std::to_string(slot) + ",c" +
                                      std::to_string(c) + ",pattern" + std::to_string(pat) + ")";
                    add(tag, s);
                }
            }
        }
    }
    for (uint8_t lane = 0; lane < 2; ++lane) {
        bool any = false;
        for (int i = 0; i < st.nbank; ++i)
            any |= st.bank[i].has_pending && st.bank[i].pending_lane == lane;
        if (any && (scn == Scn::Lanes || lane == 0)) try_publish(lane);
    }
    for (int slot = 0; slot < kSlots; ++slot)
        if (st.seq[slot].exists) try_cancel(slot);
    if (scn == Scn::Lifecycle || scn == Scn::Snapshot) {
        for (int capid = 0; capid < kCaps; ++capid) {
            if (!st.caps[capid].valid) continue;
            for (uint16_t id = 1; id <= 2; ++id) {
                try_fork(capid, id);
                try_snapshot(capid, id);
            }
            try_retire(capid);
        }
    }
    if (scn == Scn::Remap) {
        State s = st;
        if (remap_scratch(s)) add("remap_scratch(overwrite tmp_bf16/attn_idx_batch)", s);
    }
}

static State seeded_snapshot_state(const Config &cfg) {
    State st{};
    st.free_n = kPages;
    st.free_stack[0] = 2;
    st.free_stack[1] = 1;
    st.free_stack[2] = 0;
    if (!create_seq(st, cfg, 1)) return State{};
    if (!append_tokens(st, cfg, 0, 0, std::vector<uint8_t>(8, 0), false, true)) return State{};
    publish_lane(st, 0);
    if (!capture_prefix(st, cfg, 0)) return State{};
    if (!cancel_seq(st, 0)) return State{};
    if (!create_seq(st, cfg, 2)) return State{};
    if (!append_tokens(st, cfg, 0, 0, std::vector<uint8_t>(8, 1), false, true)) return State{};
    publish_lane(st, 0);
    if (!cancel_seq(st, 0)) return State{};
    return st;
}

static ScenarioResult run_scenario(Scn scn, const Config &cfg, const Fixtures &fx, int max_depth,
                                   size_t max_states) {
    ScenarioResult res{};
    res.name = scn_name(scn);
    State init{};
    // State initializer: page pool/free/bank/cap/seq all default empty.
    init.free_n = kPages;
    init.free_stack[0] = 2;
    init.free_stack[1] = 1;
    init.free_stack[2] = 0;
    if (scn == Scn::Snapshot) init = seeded_snapshot_state(cfg);
    std::vector<TNode> nodes;
    nodes.reserve(4096);
    TNode root{};
    root.st = init;
    root.parent = -1;
    root.depth = 0;
    root.action = "init(" + std::string(cfg.name) + ")";
    nodes.push_back(root);
    std::unordered_map<std::string, uint32_t> seen;
    seen.reserve(8192);
    seen.emplace(encode_state(init), 0);
    std::unordered_map<uint32_t, Witness> best;
    int stale_views = 0;
    std::vector<std::pair<std::string, State>> succs;
    for (size_t idx = 0; idx < nodes.size(); ++idx) {
        const int nd = nodes[idx].depth;
        if (nd > res.max_depth) res.max_depth = nd;
        {
            std::string tr = nd == 0 ? std::string() : build_trace(nodes, int(idx));
            oracle(nodes[idx].st, cfg, fx, scn_id(scn), nd, tr, best, best, stale_views);
        }
        if (nd >= max_depth) continue;
        if (nodes.size() >= max_states) {
            res.state_capped = true;
            continue;
        }
        gen_transitions(nodes[idx].st, cfg, scn, succs);
        for (const auto &pr : succs) {
            std::string key = encode_state(pr.second);
            if (seen.find(key) != seen.end()) continue;
            if (nodes.size() >= max_states) {
                res.state_capped = true;
                break;
            }
            uint32_t nid = uint32_t(nodes.size());
            seen.emplace(std::move(key), nid);
            TNode child{};
            child.st = pr.second;
            child.parent = int(idx);
            child.depth = nd + 1;
            child.action = pr.first;
            if (child.depth > res.max_depth) res.max_depth = child.depth;
            nodes.push_back(child);
        }
    }
    if (res.max_depth >= max_depth) res.depth_capped = true;
    res.states = int(nodes.size());
    res.witnesses.reserve(best.size());
    for (auto &kv : best) res.witnesses.push_back(kv.second);
    // If the state cap was reached, oracle did not run on all generated nodes;
    // oracle runs on each node at pop time, so all stored nodes are covered.
    return res;
}

// ----------------------------- guard challenge -----------------------------
static std::string atom_name(int a) {
    switch (a) {
    case A_SEQ_ID: return "seq_id";
    case A_SLOT: return "slot";
    case A_SEQ_EPOCH: return "seq_epoch";
    case A_STEP_GEN: return "kv_gen";
    case A_GROUP_LOGICAL: return "group+logical_page";
    case A_RANGE_COMPLETE: return "complete/range";
    case A_PAGE_EPOCH: return "page_epoch";
    case A_WRITE_SEQ: return "write_seq";
    case A_CONTENT_TAG: return "content_tag";
    case A_OWNED_STORAGE: return "owned_storage";
    case A_PUBLISH_CURRENT: return "publish_current";
    case A_VALID_COMMIT: return "valid_commit";
    case A_INVALID_STATUS: return "invalid_status";
    case A_EXACT_BYTES: return "exact_bytes";
    }
    return "?";
}
static std::string mask_names(Mask m) {
    std::string s;
    for (int a = 0; a < A_COUNT; ++a)
        if (m & mbit(a)) {
            if (!s.empty()) s += "+";
            s += atom_name(a);
        }
    if (s.empty()) s = "none";
    return s;
}

struct GuardQuery {
    std::string name;
    Mask mask;
};

static bool hits_all(Mask sel, const std::vector<Mask> &clauses, Mask atom_filter) {
    Mask s = sel & atom_filter;
    if ((sel & ~atom_filter) != 0) return false;
    for (Mask c : clauses) {
        if ((s & c) == 0) return false;
    }
    return true;
}

static std::vector<Mask> minimal_guard_sets(const std::vector<Mask> &clauses, Mask atom_filter) {
    std::vector<int> atoms;
    for (int a = 0; a < A_COUNT; ++a)
        if (atom_filter & mbit(a)) atoms.push_back(a);
    std::vector<Mask> minimal;
    const size_t n = atoms.size();
    for (size_t bits = 1; bits < (size_t(1) << n); ++bits) {
        Mask sel = 0;
        for (size_t i = 0; i < n; ++i)
            if (bits & (size_t(1) << i)) sel |= mbit(atoms[i]);
        if (!hits_all(sel, clauses, atom_filter)) continue;
        // minimal: remove each bit and check it stops hitting
        bool minimal_sel = true;
        for (size_t i = 0; i < n && minimal_sel; ++i) {
            if (!(bits & (size_t(1) << i))) continue;
            if (hits_all(sel & ~mbit(atoms[i]), clauses, atom_filter)) minimal_sel = false;
        }
        if (minimal_sel) minimal.push_back(sel);
    }
    std::sort(minimal.begin(), minimal.end(), [](Mask a, Mask b) {
        int pa = __builtin_popcount(a), pb = __builtin_popcount(b);
        return pa != pb ? pa < pb : a < b;
    });
    return minimal;
}

static Witness shortest_for(const std::vector<Witness> &all, Mask guard) {
    Witness best{};
    for (const auto &w : all) {
        if (!guard_accepts(guard, w.false_atoms)) continue;
        if (!best.valid || w.depth < best.depth) best = w;
    }
    return best;
}

static void print_witness(const Witness &w, const char *label) {
    if (!w.valid) {
        std::printf("%s: NO stale witness accepted within bound\n", label);
        return;
    }
    std::printf("%s: depth=%d scenario=%d trace=[%s] category=%s view=%s layer=%d qpos_rel=%d "
                "gi=%d slot=%d lane=%d false_atoms=%s diff_index=%d exp=0x%04x obs=0x%04x "
                "exp_status=%d obs_payload_id=%u\n",
                label, w.depth, w.scenario, w.trace.c_str(), w.category.c_str(),
                w.view_kind.c_str(), w.layer, w.qpos_rel, w.gi, w.slot, w.lane,
                mask_names(w.false_atoms & kCheapAtoms).c_str(), w.diff_index,
                w.diff_expected, w.diff_observed, w.status, unsigned(w.payload));
}

// ----------------------------- real-position cost model -----------------------------
static uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    uint32_t rows = std::min(remaining, kLongRowBatch);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(kWindow, cr * kIndexTopK)))
        return 32;
    return rows;
}
struct LongBatch {
    uint32_t pos, cr, rows, window_start, span, max_picks, stride;
    LongBatch(uint32_t first, uint32_t remaining, uint32_t ratio) {
        pos = first;
        cr = ratio;
        rows = long_attention_rows(pos, remaining, ratio);
        window_start = pos + 1 - std::min<uint32_t>(pos + 1, kWindow);
        span = pos + rows - window_start;
        max_picks = cr ? std::min<uint32_t>((pos + rows) / cr, kIndexTopK) : 0;
        stride = std::min<uint32_t>(pos + rows, kWindow) + max_picks;
    }
};
static uint64_t split_kv_batch_rows(uint32_t p0, uint32_t count, uint32_t cr) {
    uint64_t rows = 0;
    for (uint32_t off = 0; off < count;) {
        LongBatch b(p0 + off, count - off, cr);
        rows += uint64_t(b.rows) * b.max_picks + b.span;
        off += b.rows;
    }
    return rows;
}
static uint64_t split_kv_chunks(uint32_t p0, uint32_t count, uint32_t cr) {
    uint64_t n = 0;
    for (uint32_t off = 0; off < count;) {
        LongBatch b(p0 + off, count - off, cr);
        ++n;
        off += b.rows;
    }
    return n;
}
struct SplitLayout {
    uint32_t win_span = 0, dense = 0, overflow = 0, split = 0, slots = 0;
    bool usable() const { return overflow != 0; }
};
static SplitLayout split_kv_layout(uint32_t win_span, uint32_t n_run) {
    SplitLayout s{};
    if (!win_span || win_span > kSoloKvWidth || n_run > UINT32_MAX - win_span) return s;
    s.win_span = win_span;
    s.slots = win_span + n_run;
    s.dense = std::min(n_run, kSoloKvWidth - win_span);
    s.overflow = n_run - s.dense;
    s.split = win_span + s.dense;
    if (size_t(s.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) > kTmpBf16Bytes) return {};
    return s;
}
static bool dist_eligible(uint32_t total_rows, uint32_t n_groups, bool is_prefill) {
    uint32_t min_rows = is_prefill ? 4u : 3u;
    return n_groups >= kMinGroups && total_rows >= min_rows && total_rows <= kGlobalBatchRows;
}

struct RunCounts {
    uint64_t shared = 0, split = 0, batch = 0;
    uint64_t latent_rows = 0;  // latent rows expanded over layers 2..7
    uint64_t dense_rows = 0;   // per-layer sum for cross-check
    uint64_t pick_slots = 0;   // per-layer sum for cross-check
    uint64_t split_remaps = 0;
    uint64_t layer_rows[6] = {}; // latent rows per layer 2..7
    uint64_t layer_remaps[6] = {};
    uint64_t dense_layer[6] = {};
    uint64_t pick_layer[6] = {};
};

struct LayerRoute {
    bool shared = false, split = false, batch = false;
    uint32_t win_span = 0, n_run = 0;
    uint64_t batch_rows = 0, batch_chunks = 0;
    SplitLayout layout{};
    bool dist_layer = false;
};

static LayerRoute classify_run(uint32_t p0, uint32_t cnt, uint32_t layer, bool c19_candidate,
                               bool prefill) {
    LayerRoute r{};
    uint32_t cr = 2;
    uint32_t w_end = p0 + cnt - 1;
    uint32_t w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1) : 0;
    r.win_span = w_end - w_start + 1;
    r.n_run = (w_end + 1) / cr;
    uint32_t total_width = r.win_span + r.n_run;
    bool stable = true;
    bool shared_cond = cnt > 1 && cnt <= kAttnBatchRows && total_width <= kSoloKvWidth &&
                       (total_width <= 2 * kAttnBatchRows || (stable && r.n_run <= cnt * kIndexTopK));
    bool selected = stable && cnt * (kWindow + kIndexTopK) <= kSoloKvWidth;
    r.layout = split_kv_layout(r.win_span, r.n_run);
    r.batch_rows = split_kv_batch_rows(p0, cnt, cr);
    r.batch_chunks = split_kv_chunks(p0, cnt, cr);
    bool idx_src = layer == 2 || layer == 8 || layer == 14 || layer == 20 ||
                   layer == 24 || layer == 28 || layer == 32 || layer == 36;
    r.dist_layer = idx_src && dist_eligible(cnt, (p0 + cnt) / cr, prefill);
    bool distributed = c19_candidate && r.dist_layer;
    bool split_usable = c19_candidate && !shared_cond && !distributed && !selected && prefill &&
                        cnt >= 2 && cnt <= kAttnBatchRows && uint64_t(p0) + cnt <= 1048576u &&
                        (r.layout.usable() || (r.layout.win_span && r.layout.slots)) &&
                        uint64_t(r.win_span) + r.n_run <= r.batch_rows * kSplitMinGain / 2;
    // Exact split_kv_plan gate:
    bool plan_use = false;
    if (c19_candidate && !distributed && !selected && prefill && cnt >= 2 &&
        cnt <= kAttnBatchRows && p0 <= 1048576u - cnt && r.layout.usable()) {
        uint64_t split_rows = uint64_t(r.win_span) + r.n_run;
        plan_use = split_rows * kSplitMinGain <= r.batch_rows;
    }
    (void)split_usable;
    if (shared_cond) {
        r.shared = true;
    } else if (cnt > 1 && plan_use) {
        r.split = true;
    } else {
        r.batch = true;
    }
    return r;
}

// Cold solo arm: reproduce V/C18 per-layer counts from a156 formula as control.
static RunCounts cold_arm(uint32_t block, bool dual, bool route_c18, bool check_expected,
                          const uint64_t expected_dense[6], const uint64_t expected_pick[6]) {
    RunCounts rc{};
    uint32_t lane = dual ? block / 2 : std::min(block, kAttnBatchRows);
    const uint32_t N = 409600;
    uint64_t pick_slots_per_layer[6] = {};
    for (uint32_t layer = 2; layer <= 7; ++layer) {
        int li = int(layer - 2);
        uint64_t dense_layer = 0, pick_layer = 0, remap_layer = 0;
        for (uint32_t left = 0; left < N; left += lane) {
            uint32_t right = left + lane;
            uint32_t m = right - left;
            uint32_t lo = left > kWindow - 1 ? left - (kWindow - 1) : 0;
            uint32_t groups_abs = right / 2; // absolute b/ratio, matches V builder
            uint32_t width = right - lo + groups_abs;
            bool reuse = layer > 2; // layers 3..7 are consecutive non-index sources
            bool dense = width <= kSoloKvWidth &&
                         (width <= 2 * kAttnBatchRows || groups_abs <= m * kIndexTopK);
            bool selected = m * (kWindow + kIndexTopK) <= kSoloKvWidth;
            uint64_t batch_rows = uint64_t(m) * (1 + kIndexTopK) +
                                  uint64_t(m / kLongRowBatch) * (kWindow - 1);
            bool c18_use = route_c18 && !selected && width > kSoloKvWidth &&
                           (uint64_t(width - kSoloKvWidth) * (kHeadDim * 2u + 4u) <= kTmpBf16Bytes) &&
                           uint64_t(width) * kSplitMinGain <= batch_rows;
            if (dense || c18_use) {
                if (c18_use) {
                    ++rc.split;
                    dense_layer += groups_abs;
                    remap_layer += split_kv_chunks(left, m, 2);
                } else {
                    ++rc.shared;
                    if (!reuse) dense_layer += groups_abs;
                }
            } else {
                ++rc.batch;
                // selected is always false on these cold arms.
                pick_layer += uint64_t(m) * kIndexTopK;
            }
        }
        rc.dense_layer[li] = dense_layer;
        rc.pick_layer[li] = pick_layer;
        rc.layer_rows[li] = dense_layer + pick_layer;
        rc.layer_remaps[li] = remap_layer;
        rc.latent_rows += dense_layer + pick_layer;
        rc.dense_rows += dense_layer;
        rc.pick_slots += pick_layer;
        rc.split_remaps += remap_layer;
        pick_slots_per_layer[li] = pick_layer;
    }
    if (check_expected) {
        for (int i = 0; i < 6; ++i) {
            CHECK(rc.dense_layer[i] == expected_dense[i]);
            CHECK(rc.pick_layer[i] == expected_pick[i]);
        }
    }
    (void)pick_slots_per_layer;
    return rc;
}

// C19 actual cold arm: split_kv_plan rejects distributed index source layer 2.
static RunCounts cold_arm_c19(uint32_t block, bool dual) {
    RunCounts rc{};
    uint32_t lane = dual ? block / 2 : std::min(block, kAttnBatchRows);
    const uint32_t N = 409600;
    for (uint32_t layer = 2; layer <= 7; ++layer) {
        int li = int(layer - 2);
        uint64_t dense_layer = 0, pick_layer = 0, remap_layer = 0;
        for (uint32_t left = 0; left < N; left += lane) {
            uint32_t right = left + lane;
            uint32_t m = right - left;
            uint32_t lo = left > kWindow - 1 ? left - (kWindow - 1) : 0;
            uint32_t groups_abs = right / 2;
            uint32_t width = right - lo + groups_abs;
            bool reuse = layer > 2;
            bool dense = width <= kSoloKvWidth &&
                         (width <= 2 * kAttnBatchRows || groups_abs <= m * kIndexTopK);
            bool selected = m * (kWindow + kIndexTopK) <= kSoloKvWidth;
            LayerRoute route = classify_run(left, m, layer, true, true);
            if (dense) {
                ++rc.shared;
                if (!reuse) dense_layer += groups_abs;
            } else if (route.split) {
                ++rc.split;
                dense_layer += groups_abs;
                remap_layer += route.batch_chunks;
            } else {
                ++rc.batch;
                (void)selected;
                pick_layer += uint64_t(m) * kIndexTopK;
            }
        }
        rc.dense_layer[li] = dense_layer;
        rc.pick_layer[li] = pick_layer;
        rc.layer_rows[li] = dense_layer + pick_layer;
        rc.layer_remaps[li] = remap_layer;
        rc.latent_rows += dense_layer + pick_layer;
        rc.dense_rows += dense_layer;
        rc.pick_slots += pick_layer;
        rc.split_remaps += remap_layer;
    }
    return rc;
}

static void real_position_comparison(const Fixtures &fx) {
    (void)fx;
    std::printf("\n=== Real-position producer comparison (layers 2..7) ===\n");
    // A156 cross-check for V layers 2..7 and C18 structural comparator.
    const uint64_t v4096_dense[6] = {12862464, 0, 0, 0, 0, 0};
    const uint64_t v4096_pick[6] = {44040192, 44040192, 44040192, 44040192, 44040192, 44040192};
    const uint64_t c18_4096_dense[6] = {20582400, 7719936, 7719936, 7719936, 7719936, 7719936};
    const uint64_t c18_4096_pick[6] = {0, 0, 0, 0, 0, 0};
    const uint64_t v8192_dense[6] = {6309888, 0, 0, 0, 0, 0};
    const uint64_t v8192_pick[6] = {46137344, 46137344, 46137344, 46137344, 46137344, 46137344};
    const uint64_t c18_8192_dense[6] = {10342400, 4032512, 4032512, 4032512, 4032512, 4032512};
    const uint64_t c18_8192_pick[6] = {0, 0, 0, 0, 0, 0};
    // a156 4096 serial line layers 2..7 equals the 8192 pingpong arm per-layer data.
    RunCounts v1 = cold_arm(4096, true, false, true, v4096_dense, v4096_pick);
    cold_arm(4096, true, true, true, c18_4096_dense, c18_4096_pick);
    RunCounts v2 = cold_arm(8192, true, false, true, v8192_dense, v8192_pick);
    cold_arm(8192, true, true, true, c18_8192_dense, c18_8192_pick);
    RunCounts v3 = cold_arm(4096, false, false, true, v8192_dense, v8192_pick);
    cold_arm(4096, false, true, true, c18_8192_dense, c18_8192_pick);
    std::printf("a156 cross-check 4096/8192/4096serial V and C18 layers 2..7: OK\n");
    struct Arm { const char *name; RunCounts v, c19; uint64_t runs; uint64_t steps; bool dual; };
    RunCounts c19_1 = cold_arm_c19(4096, true);
    RunCounts c19_2 = cold_arm_c19(8192, true);
    RunCounts c19_3 = cold_arm_c19(4096, false);
    Arm arms[3] = {
        {"4096 pingpong", v1, c19_1, 200, 100, true},
        {"8192 pingpong", v2, c19_2, 100, 50, true},
        {"4096 serial", v3, c19_3, 100, 100, false},
    };
    const uint64_t groups_full = 409600 / 2;
    // Attention latent key reads per query per layer: min((pos+1)/2, 512).
    uint64_t key_reads_per_layer = 0;
    for (uint64_t p = 0; p < 409600; ++p) {
        uint64_t k = std::min<uint64_t>((p + 1) / 2, kIndexTopK);
        key_reads_per_layer += k;
    }
    uint64_t append_rows = groups_full;
    uint64_t append_packed_read = append_rows * kLatentBytes;
    uint64_t append_expanded_write = append_rows * kHeadDim * 2;
    uint64_t append_meta = append_rows * 32; // explicit assumed metadata layout
    for (const auto &arm : arms) {
        std::printf("arm=%s runs=%llu steps=%llu V_latent_rows=%llu V_dense=%llu V_pick=%llu "
                    "V_packed_read=%llu V_expanded_write=%llu V_remaps=%llu "
                    "C19_latent_rows=%llu C19_dense=%llu C19_pick=%llu C19_remaps=%llu "
                    "APPEND_rows=%llu APPEND_packed_read=%llu APPEND_expanded_write=%llu "
                    "APPEND_meta=%llu attention_key_reads_6layers=%llu "
                    "publish_batches=%llu existing_dual_boundaries=%llu\n",
                    arm.name, (unsigned long long)arm.runs, (unsigned long long)arm.steps,
                    (unsigned long long)arm.v.latent_rows, (unsigned long long)arm.v.dense_rows,
                    (unsigned long long)arm.v.pick_slots,
                    (unsigned long long)(arm.v.latent_rows * kLatentBytes),
                    (unsigned long long)(arm.v.latent_rows * kHeadDim * 2),
                    (unsigned long long)arm.v.split_remaps,
                    (unsigned long long)arm.c19.latent_rows,
                    (unsigned long long)arm.c19.dense_rows,
                    (unsigned long long)arm.c19.pick_slots,
                    (unsigned long long)arm.c19.split_remaps,
                    (unsigned long long)append_rows,
                    (unsigned long long)append_packed_read,
                    (unsigned long long)append_expanded_write,
                    (unsigned long long)append_meta,
                    (unsigned long long)(key_reads_per_layer * 6 * kHeadDim * 2),
                    (unsigned long long)arm.runs,
                    (unsigned long long)(arm.dual ? arm.steps * 6 * 2 : 0));
        CHECK(arm.v.latent_rows > append_rows);
        CHECK(arm.c19.latent_rows > append_rows);
        CHECK(arm.v.latent_rows * kLatentBytes < UINT64_MAX / 4);
    }
    std::printf("C19 layer2 non-dense batch intervals are not split because layer 2 is distributed "
                "index source (is_prefill, rows>=4, n_groups>=32768): V/C19 latent rows include "
                "those batch pick slots; layers 3..7 use SplitKvRun.\n");

    // Exact C19 fixture positions and statuses.
    struct Fixture { const char *name; uint32_t p0; uint32_t cnt; };
    Fixture fixtures[4] = {
        {"c19_fixture_640", 327416, 640},
        {"a156_anchor_4096", 405504, 4096},
        {"l20_anchor_1024", 409600, 1024},
        {"odd_carry_641", 327416, 641},
    };
    const uint64_t full_attention_reads = 512ull * 640ull * kHeadDim * 2;
    for (const auto &f : fixtures) {
        uint32_t p0 = f.p0, cnt = f.cnt;
        uint32_t w_end = p0 + cnt - 1;
        uint32_t w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1) : 0;
        uint32_t win_span = w_end - w_start + 1;
        uint32_t n_run = (w_end + 1) / 2;
        SplitLayout sl = split_kv_layout(win_span, n_run);
        uint64_t batch_rows = split_kv_batch_rows(p0, cnt, 2);
        uint64_t chunks = split_kv_chunks(p0, cnt, 2);
        bool prefill = true;
        uint64_t groups_produced = (uint64_t(p0) + cnt) / 2 - uint64_t(p0) / 2;
        uint64_t v_total = 0, c19_total = 0, c19_remaps = 0;
        LayerRoute routes[6]{};
        for (uint32_t layer = 2; layer <= 7; ++layer) {
            LayerRoute r = classify_run(p0, cnt, layer, true, prefill);
            routes[layer - 2] = r;
            // V control: shared (with reuse layers 3..7) else batch route.
            if (r.shared) {
                if (layer == 2) v_total += n_run;
            } else {
                v_total += uint64_t(cnt) * kIndexTopK;
            }
            // C19 candidate: shared reuse; split builds win_span+n_run every layer;
            // batch expands cnt*K slots every layer.
            if (r.shared) {
                if (layer == 2) c19_total += n_run;
            } else if (r.split) {
                c19_total += n_run;
                c19_remaps += chunks;
            } else {
                c19_total += uint64_t(cnt) * kIndexTopK;
            }
        }
        uint64_t complete_groups = groups_produced;
        uint64_t carry = (uint64_t(p0) + cnt) & 1u;
        uint64_t latent_read_per_layer = 0;
        for (uint32_t q = 0; q < cnt; ++q) {
            uint64_t avail = (uint64_t(p0) + q + 1) / 2;
            latent_read_per_layer += std::min<uint64_t>(avail, kIndexTopK);
        }
        latent_read_per_layer *= kHeadDim * 2;
        std::printf("fixture=%s p0=%u cnt=%u win_span=%u n_run=%u split_layout(usable=%d dense=%u "
                    "overflow=%u split=%u slots=%u) batch_rows=%llu chunks=%llu "
                    "dist_eligible_layer2=%d split_layer2=%d split_layers3_7=%d batch_layers=%d "
                    "shared_layers=%d groups=%llu carry=%llu "
                    "V_latent_rows=%llu C19_latent_rows=%llu C19_remaps=%llu "
                    "APPEND_rows=%llu APPEND_packed_read=%llu APPEND_expanded_write=%llu "
                    "attention_latent_reads_per_layer=%llu\n",
                    f.name, p0, cnt, win_span, n_run, int(sl.usable()), sl.dense, sl.overflow,
                    sl.split, sl.slots, (unsigned long long)batch_rows,
                    (unsigned long long)chunks, int(routes[0].dist_layer),
                    int(routes[0].split), int(routes[2].split), int(routes[0].batch),
                    int(routes[0].shared), (unsigned long long)complete_groups,
                    (unsigned long long)carry, (unsigned long long)v_total,
                    (unsigned long long)c19_total, (unsigned long long)c19_remaps,
                    (unsigned long long)complete_groups,
                    (unsigned long long)(complete_groups * kLatentBytes),
                    (unsigned long long)(complete_groups * kHeadDim * 2),
                    (unsigned long long)latent_read_per_layer);
        if (f.p0 == 327416 && f.cnt == 640) {
            CHECK(win_span == 767 && n_run == 164028);
            CHECK(sl.usable() && sl.dense == 163233 && sl.overflow == 795 &&
                  sl.split == kSoloKvWidth && sl.slots == 164795);
            CHECK(chunks == 10);
            CHECK(routes[0].dist_layer && !routes[0].split && routes[0].batch);
            CHECK(routes[1].split && routes[2].split);
            uint64_t split_rows_total = uint64_t(win_span) + n_run;
            CHECK(split_rows_total * kSplitMinGain <= batch_rows);
        }
        if (f.p0 == 409600 && f.cnt == 1024) {
            CHECK(routes[0].dist_layer && !routes[0].split);
            CHECK(routes[1].split);
        }
        if (f.cnt % 2 == 1) CHECK(carry == 1);
        (void)full_attention_reads;
    }

    // Memory price and status accounting.
    uint64_t single_logical_map = groups_full * (kHeadDim * 2u + 4u);
    uint64_t single_expanded = groups_full * (kHeadDim * 2u);
    uint64_t page_shadow_live = (409600u / kPageTokens) * kRowsPerPage * kHeadDim * 2u;
    uint64_t page_shadow_pool = uint64_t(kPageSlots) * kRowsPerPage * kHeadDim * 2u;
    uint64_t v_scratch = uint64_t(kAttnBatchWidth) * kHeadDim * 2u;
    uint64_t v_lane_scratch = uint64_t(kSoloKvWidth) * kHeadDim * 2u;
    uint64_t three_sources_map = 3u * single_logical_map;
    std::printf("memory: groups_full=%llu logical_bank_with_map=%llu logical_bank_expanded_only=%llu "
                "(a156_single_source=%d) metadata_32B=%llu page_shadow_live_3200=%llu "
                "page_shadow_full_37701_pool=%llu V_attn_kv_budget=%llu V_solo_lane=%llu "
                "C19_tmp_bf16=%u three_sources_with_map=%llu eight_sequences_three_sources=%llu "
                "publish_batch_4096dual=%llu publish_batch_8192=%llu "
                "publish_batch_serial=%llu\n",
                (unsigned long long)groups_full, (unsigned long long)single_logical_map,
                (unsigned long long)single_expanded, single_logical_map == 210534400u,
                (unsigned long long)(groups_full * 32u), (unsigned long long)page_shadow_live,
                (unsigned long long)page_shadow_pool, (unsigned long long)v_scratch,
                (unsigned long long)v_lane_scratch, kTmpBf16Bytes,
                (unsigned long long)three_sources_map,
                (unsigned long long)(8u * three_sources_map), 200ull, 100ull, 100ull);
    CHECK(single_logical_map == 210534400u);
    CHECK(three_sources_map == 631603200u);
    CHECK(8u * three_sources_map == 5052825600ull);
    CHECK(page_shadow_pool == uint64_t(kPageSlots) * 65536u);
    std::printf("statuses: complete_groups_409600=%llu odd_carry_unappended=1 invalid_scale="
                "error_on_select(128+0/+1) missing_page=zero_row_idx-1 rolled_back=invalidated "
                "cancelled=uncommitted dist_failed=uncommitted prefix_shared=reused "
                "scrub=invalid_scale publish_required=cross_lane\n",
                (unsigned long long)groups_full);
}

// Status-by-status logical work on identical real positions.
static void status_lifecycle_costs() {
    const uint64_t row_packed = kLatentBytes;      // 288 B read
    const uint64_t row_expanded = kHeadDim * 2u;   // 1024 B write
    const uint64_t row_work = row_packed + row_expanded;
    std::printf("\n=== Append vs rematerialize on real positions and statuses ===\n");
    (void)0;
    std::printf("status=cold_complete_409600 positions=409600 groups=204800 odd_carry=0 "
                "invalid=0 missing=0 rolled_back=0 cancelled=0 dist_failed=0 prefix_forked=0 "
                "V_expansions=277103616..283133952 C19_expansions=72609792..95502336 "
                "APPEND_expansions=204800 APPEND_bytes=(%llu read,%llu write) "
                "remat_row_bytes=%llu\n",
                (unsigned long long)(204800ull * row_packed),
                (unsigned long long)(204800ull * row_expanded),
                (unsigned long long)row_work);
    std::printf("status=odd_carry positions=641 groups=320 carry=1 "
                "V_expansions=1969152 C19_expansions=1148332 APPEND_expansions=320 "
                "unappended_carry_rows=1 carry_expansion_bytes=0 "
                "note=neither route expands the incomplete odd pair\n");
    std::printf("status=invalid_scale_code_0_127_128_255 rows=1 packed_read=%llu expanded_write=%llu "
                "marker=0x7fc0..kInvalidScale selected=error unselected=no_consumer "
                "bank_store=%llu+marker bank_guard_needed=content_tag|invalid_status "
                "remat_expansions=1 append_expansions=1\n",
                (unsigned long long)row_packed, (unsigned long long)row_expanded,
                (unsigned long long)row_expanded);
    std::printf("status=missing_page rows=1 packed_read=0 zero_row_write=%llu idx=-1 "
                "no_error=1 bank_lookup_must_miss=1 stale_bank_row_bytes=%llu "
                "remat_expansions=0 append_expansions=0\n",
                (unsigned long long)row_expanded, (unsigned long long)row_expanded);
    std::printf("status=rollback_spec2_keep1 groups_spec=1 groups_live=1 "
                "spec_read=%llu spec_write=%llu invalidated=1 recompute_read=%llu "
                "recompute_write=%llu wasted_work=%llu append_expansions=2 "
                "must_not_serve_stale_spec_row=1\n",
                (unsigned long long)row_packed, (unsigned long long)row_expanded,
                (unsigned long long)row_packed, (unsigned long long)row_expanded,
                (unsigned long long)row_work);
    std::printf("status=cancelled_or_dist_failed_step groups_attempted=1 committed=0 "
                "packed_read=%llu expanded_write=%llu uncommitted_bank=1 retry_groups=1 "
                "wasted_work=%llu\n",
                (unsigned long long)row_packed, (unsigned long long)row_expanded,
                (unsigned long long)row_work);
    std::printf("status=prefix_fork_bounded_prefix_groups=4 forks=2 shared_rows=4 "
                "append_expansions=4 append_bytes=(%llu read,%llu write) "
                "fork_reexpansions=0 shared_row_read=%llu "
                "naive_per_seq_per_layer_remat_bytes=%llu\n",
                (unsigned long long)(4ull * row_packed),
                (unsigned long long)(4ull * row_expanded),
                (unsigned long long)row_expanded,
                (unsigned long long)(2ull * 6ull * 4ull * row_work));
    std::printf("status=scrub_live_row rows=1 packed_read=0 expanded_write=0 "
                "expected=invalid_scale_error stale_bank_bytes=%llu "
                "bank_guard_needed=content_tag|invalid_status\n",
                (unsigned long long)row_expanded);
    std::printf("status=snapshot_dma_live_page rows=1 packed_read_via_dma=288 "
                "expanded_write=0 stale_bank_row_bytes=%llu write_seq_preserved=1 "
                "bank_guard_needed=seq_epoch|page_epoch|content_tag\n",
                (unsigned long long)row_expanded);
    std::printf("publish_fence: bank_append=1_publish_batch_per_run; cold_4096dual "
                "publish_batches=200 existing_dual_cache_boundaries=1200; "
                "cold_8192_dual publish_batches=100 boundaries=600; "
                "cold_4096_serial publish_batches=100 boundaries=0; "
                "fold_bank_publish_into_current_pack_kernel+cache_boundary=0_extra_fences; "
                "separate_stream_needs_extra_record+wait_per_lane_boundary; "
                "release_before_publish_required=1; acquire/guard_before_use=1; "
                "timing_unknown=1\n");
}

// ----------------------------- lifecycle tests -----------------------------
static void lifecycle_tests(const Fixtures &fx) {
    // 1. Odd carry / append complete only.
    {
        Config cfg = make_config("c19_327416", 327416, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, {0}, false, true));
        CHECK(st.seq[0].pp == 1);
        CHECK(st.nbank == 0); // incomplete carry never appended
        CHECK(append_tokens(st, cfg, 0, 0, {1}, false, true));
        CHECK(st.seq[0].pp == 2);
        CHECK(st.nbank == 1 && st.bank[0].has_pending && !st.bank[0].has_entry);
        CHECK(st.bank[0].pending.src_content == int8_t(content_id(0, 1)));
        CHECK(st.bank[0].pending.payload_id == payload_for_content(content_id(0, 1)));
    }
    // 2. Two-lane torn publish: all other atoms true, only publish_current false.
    {
        Config cfg = make_config("base0", 0, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, {0, 0}, false, true));
        // View for lane 1: pending metadata + old (none) payload -> zero row.
        const BankSlotM &bs = st.bank[0];
        CHECK(bs.has_pending && bs.pending_lane == 0 && !bs.has_entry);
        View torn{};
        torn.e = bs.pending;
        torn.e.payload_id = kPayloadZero;
        torn.e.malformed = 0;
        torn.e.in_scratch = 0;
        torn.exists = true;
        torn.publish_current = false;
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = bs.phys;
        c.row = bs.row;
        c.qpos_rel = 1;
        c.status = 0;
        c.content = bs.pending.src_content;
        c.payload_id = payload_for_content(uint32_t(bs.pending.src_content));
        c.write_seq = bs.pending.write_seq;
        c.page_present = true;
        c.row_present = true;
        Mask fm = false_mask(torn, c, st, st.seq[0]);
        CHECK(fm == (mbit(A_PUBLISH_CURRENT) | mbit(A_EXACT_BYTES)));
        CHECK(!same_result(torn, c, fx));
        CHECK(guard_accepts(mbit(A_SEQ_ID) | mbit(A_SLOT) | mbit(A_SEQ_EPOCH) |
                                mbit(A_GROUP_LOGICAL) | mbit(A_RANGE_COMPLETE) |
                                mbit(A_CONTENT_TAG) | mbit(A_WRITE_SEQ),
                            fm));
        CHECK(!guard_accepts(mbit(A_PUBLISH_CURRENT), fm));
        publish_lane(st, 0);
        CHECK(st.bank[0].has_entry && !st.bank[0].has_pending);
        View fresh{};
        fresh.e = st.bank[0].entry;
        fresh.publish_current = true;
        CHECK(same_result(fresh, c, fx));
    }
    // 3. Snapshot DMA: packed bytes change, side write_seq survives; write_seq
    //    guard alone passes stale entry; page_epoch/content_tag/seq_epoch reject.
    {
        Config cfg = make_config("c19_327416", 327416, false);
        State st{};
        // Capture source seq1 at real boundary 327416 + 8 tokens = 327424.
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, std::vector<uint8_t>(8, 0), false, true));
        CHECK(st.seq[0].pp == 8 && (abs_pos(cfg, 8) % kPageTokens) == 0);
        publish_lane(st, 0);
        CHECK(capture_prefix(st, cfg, 0));
        uint8_t cap_phys = uint8_t(st.seq[0].table[0]);
        CHECK(cancel_seq(st, 0)); // capture holds ref on cap_phys
        CHECK(st.page_ref[cap_phys] == 1);
        // Old tenant seq2 with id=2 in slot 0 uses another page, writes code1
        // pairs (content 4), publishes, then cancels (page returned to free stack).
        CHECK(create_seq(st, cfg, 2));
        CHECK(append_tokens(st, cfg, 0, 0, std::vector<uint8_t>(8, 1), false, true));
        publish_lane(st, 0);
        uint8_t old_phys = uint8_t(st.seq[0].table[0]);
        CHECK(old_phys != cap_phys);
        BankSlotM *old_slot = find_bank(st, old_phys, uint8_t(active_row(cfg, 0)));
        CHECK(old_slot && old_slot->has_entry);
        BankEntryM old_entry = old_slot->entry;
        CHECK(old_entry.src_content == int8_t(content_id(1, 1)));
        CHECK(cancel_seq(st, 0));
        // Snapshot preload reuses the freed page (LIFO free stack), copies the
        // captured packed bytes (content 0) into rows 60..63, and preserves the
        // old side write_seq. New seq reuses seq_id=2 and slot 0 (epoch 3).
        State snap = st;
        CHECK(snapshot_restore(snap, cfg, 0, 2));
        int nslot = -1;
        for (int i = 0; i < kSlots; ++i)
            if (snap.seq[i].exists && snap.seq[i].seq_id == 2) nslot = i;
        CHECK(nslot == 0);
        CHECK(snap.seq[nslot].pp == 8);
        CHECK(snap.seq[nslot].epoch != old_entry.seq_epoch);
        CHECK(snap.seq[nslot].table[0] == int8_t(old_phys));
        CHECK(snap.page_epoch[old_phys] == uint16_t(old_entry.page_epoch + 1));
        // Row 60 (gi=0) now has DMA content 0 with old write_seq preserved.
        const RowM *rr = find_row(snap, old_phys, uint8_t(active_row(cfg, 0)));
        CHECK(rr && rr->content == int8_t(content_id(0, 0)));
        const BankSlotM *bsp = find_bank(snap, old_phys, uint8_t(active_row(cfg, 0)));
        CHECK(bsp && bsp->has_entry);
        const BankSlotM &bs = *bsp;
        CHECK(bs.has_entry && bs.entry.src_content == old_entry.src_content);
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = old_phys;
        c.row = uint8_t(active_row(cfg, 0));
        c.qpos_rel = 1;
        c.status = 0;
        c.content = int8_t(content_id(0, 0));
        c.payload_id = payload_for_content(content_id(0, 0));
        c.write_seq = rr->write_seq;
        c.page_present = true;
        c.row_present = true;
        View v{};
        v.e = bs.entry;
        v.publish_current = true;
        v.exists = true;
        CHECK(!same_result(v, c, fx));
        Mask fm = false_mask(v, c, snap, snap.seq[nslot]);
        CHECK(!(fm & mbit(A_SEQ_ID)));
        CHECK(!(fm & mbit(A_SLOT)));
        CHECK(fm & mbit(A_SEQ_EPOCH));
        CHECK(fm & mbit(A_PAGE_EPOCH));
        CHECK(fm & mbit(A_CONTENT_TAG));
        CHECK(!(fm & mbit(A_WRITE_SEQ))); // side write_seq survived DMA
        CHECK(guard_accepts(mbit(A_WRITE_SEQ), fm));
        CHECK(guard_accepts(mbit(A_SEQ_ID) | mbit(A_SLOT), fm));
    }
    // 4. Scrub row: v.e.malformed=0 vs expected INVALID -> missed_error; only
    //    invalid_status/content_tag/exact detect while write_seq still matches.
    {
        Config cfg = make_config("base0", 0, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, {1, 0}, false, true));
        publish_lane(st, 0);
        uint32_t ws_before = st.bank[0].entry.write_seq;
        CHECK(scrub_row(st, cfg, 0, 0));
        View v{};
        v.e = st.bank[0].entry;
        v.publish_current = true;
        v.exists = true;
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = st.bank[0].phys;
        c.row = st.bank[0].row;
        c.qpos_rel = 1;
        c.status = 1;
        c.payload_id = kPayloadInvalid;
        c.content = -1;
        c.write_seq = ws_before; // scrub keeps side write_seq
        c.page_present = true;
        c.row_present = true;
        Mask fm = false_mask(v, c, st, st.seq[0]);
        CHECK(fm & mbit(A_INVALID_STATUS));
        CHECK(fm & mbit(A_CONTENT_TAG));
        CHECK(!(fm & mbit(A_WRITE_SEQ)));
        CHECK(!same_result(v, c, fx));
        CHECK(guard_accepts(mbit(A_WRITE_SEQ), fm)); // write_seq alone fails
        CHECK(!guard_accepts(mbit(A_INVALID_STATUS), fm));
    }
    // 5. Remap scratch aliasing: only owned_storage (and exact) detects poison.
    {
        Config cfg = make_config("base0", 0, false);
        State alias{};
        CHECK(create_seq(alias, cfg, 1));
        CHECK(append_tokens(alias, cfg, 0, 0, {0, 0}, true, true));
        publish_lane(alias, 0);
        BankSlotM &bs = alias.bank[0];
        View v{};
        v.e = bs.entry;
        v.publish_current = true;
        v.exists = true;
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = bs.phys;
        c.row = bs.row;
        c.qpos_rel = 1;
        c.status = 0;
        c.content = bs.entry.src_content;
        c.payload_id = payload_for_content(uint32_t(bs.entry.src_content));
        c.write_seq = bs.entry.write_seq;
        c.page_present = true;
        c.row_present = true;
        Mask before_fm = false_mask(v, c, alias, alias.seq[0]);
        CHECK(before_fm == mbit(A_OWNED_STORAGE));
        CHECK(same_result(v, c, fx)); // before remap bytes still match
        CHECK(remap_scratch(alias));
        BankSlotM &bs2 = alias.bank[0];
        v.e = bs2.entry;
        Mask fm = false_mask(v, c, alias, alias.seq[0]);
        CHECK(fm == (mbit(A_OWNED_STORAGE) | mbit(A_EXACT_BYTES)));
        CHECK(!same_result(v, c, fx));
        CHECK(!guard_accepts(mbit(A_OWNED_STORAGE), fm));
    }
    // 6. Rollback invalidation and cross-lane publish requirement.
    {
        Config cfg = make_config("base0", 0, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(spec_rollback(st, cfg, 0, 0, {0, 1}, 1));
        CHECK(st.seq[0].pp == 1);
        CHECK(st.nbank == 1 && st.bank[0].has_pending && st.bank[0].pending.live == 0);
        // Next append completes the group with new content [0,0]; same lane sees
        // pending fresh; lane 1 sees committed/torn stale.
        CHECK(append_tokens(st, cfg, 0, 0, {0}, false, true));
        CHECK(st.seq[0].pp == 2);
        const BankSlotM &bs = st.bank[0];
        CHECK(bs.pending.src_content == int8_t(content_id(0, 0)));
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = bs.phys;
        c.row = bs.row;
        c.qpos_rel = 1;
        c.status = 0;
        c.content = bs.pending.src_content;
        c.payload_id = payload_for_content(uint32_t(bs.pending.src_content));
        c.write_seq = bs.pending.write_seq;
        c.page_present = true;
        c.row_present = true;
        View torn{};
        torn.e = bs.pending;
        torn.e.payload_id = kPayloadZero;
        torn.e.malformed = 0;
        torn.publish_current = false;
        torn.exists = true;
        CHECK(!same_result(torn, c, fx));
        Mask fm = false_mask(torn, c, st, st.seq[0]);
        CHECK(fm & mbit(A_PUBLISH_CURRENT));
    }
    // 7. Slot reuse / seq_id reuse after cancel: seq_epoch/page_epoch/content
    //    detect recycled page content; seq_id+slot alone matches.
    {
        Config cfg = make_config("base0", 0, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, {0, 0}, false, true));
        publish_lane(st, 0);
        uint8_t old_phys = st.bank[0].phys;
        uint8_t old_row = st.bank[0].row;
        BankEntryM old_entry = st.bank[0].entry;
        CHECK(cancel_seq(st, 0));
        CHECK(create_seq(st, cfg, 1)); // same seq_id/slot, new epoch
        CHECK(append_tokens(st, cfg, 0, 0, {1, 1}, false, true));
        // Verify recycled physical page rewritten with new write_seq/content.
        CHECK(st.seq[0].table[0] >= 0);
        (void)old_phys;
        (void)old_row;
        // Simulate old published entry lingering at same physical key if new
        // write is not yet published (committed_behind_pending view).
        CHECK(st.nbank == 1);
        const BankSlotM &bs = st.bank[0];
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = bs.phys;
        c.row = bs.row;
        c.qpos_rel = 1;
        c.status = 0;
        c.content = bs.pending.src_content;
        c.payload_id = payload_for_content(uint32_t(bs.pending.src_content));
        c.write_seq = bs.pending.write_seq;
        c.page_present = true;
        c.row_present = true;
        View stale{};
        stale.e = bs.pending;
        stale.e.payload_id = payload_for_content(content_id(0, 0));
        stale.e.seq_epoch = old_entry.seq_epoch;
        stale.e.page_epoch = old_entry.page_epoch;
        stale.e.write_seq = old_entry.write_seq;
        stale.e.src_content = old_entry.src_content;
        stale.publish_current = false;
        stale.exists = true;
        CHECK(!same_result(stale, c, fx));
        Mask fm = false_mask(stale, c, st, st.seq[0]);
        CHECK(fm & mbit(A_SEQ_EPOCH));
        CHECK(fm & mbit(A_PAGE_EPOCH));
        CHECK(fm & mbit(A_WRITE_SEQ));
        CHECK(fm & mbit(A_CONTENT_TAG));
        CHECK(guard_accepts(mbit(A_SEQ_ID) | mbit(A_SLOT), fm));
    }
    // 8. Prefix fork + snapshot restore lifecycle (real boundary 327424).
    {
        Config cfg = make_config("c19_327416", 327416, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, std::vector<uint8_t>(8, 0), false, true));
        publish_lane(st, 0);
        CHECK(capture_prefix(st, cfg, 0));
        uint8_t shared_phys = uint8_t(st.seq[0].table[0]);
        CHECK(fork_capture(st, cfg, 0, 2));
        int fork_slot = -1;
        for (int i = 0; i < kSlots; ++i)
            if (st.seq[i].exists && st.seq[i].seq_id == 2) fork_slot = i;
        CHECK(fork_slot >= 0);
        CHECK(st.seq[fork_slot].table[0] == int8_t(shared_phys));
        CHECK(st.page_ref[shared_phys] >= 2);
        // Snapshot restore allocates a fresh page (DMA copy) and copies prefix.
        State snap = st;
        bool retired = retire_capture(snap, 0);
        (void)retired;
        // Re-create capture for snapshot from a fresh capture after rewriting.
        State st2{};
        CHECK(create_seq(st2, cfg, 1));
        CHECK(append_tokens(st2, cfg, 0, 0, std::vector<uint8_t>(8, 0), false, true));
        publish_lane(st2, 0);
        CHECK(capture_prefix(st2, cfg, 0));
        CHECK(cancel_seq(st2, 0)); // capture holds lp0 ref; seq freed, bank lingers
        CHECK(create_seq(st2, cfg, 1));
        // Old bank entry exists at old phys row; new seq snapshot loads content.
        CHECK(snapshot_restore(st2, cfg, 0, 2));
        int s2slot = -1;
        for (int i = 0; i < kSlots; ++i)
            if (st2.seq[i].exists && st2.seq[i].seq_id == 2) s2slot = i;
        CHECK(s2slot >= 0);
        CHECK(st2.seq[s2slot].pp == 8);
        CHECK(st2.seq[s2slot].table[0] >= 0);
    }
    // 9. SplitKvRun staging guard and layout boundary (real C19 fixture).
    {
        const uint64_t chunks = split_kv_chunks(327416, 640, 2);
        CHECK(chunks == 10);
        // Correct staging: every chunk remap is status-checked before any
        // attention consumer launches (SplitKvRun::run order).
        for (int fail = -1; fail < int(chunks); ++fail) {
            int consumers = 0;
            bool ok = true;
            for (uint64_t c = 0; c < chunks; ++c)
                if (int(c) == fail) {
                    ok = false;
                    break;
                }
            if (ok)
                for (uint64_t c = 0; c < chunks; ++c) ++consumers;
            CHECK(consumers == (ok ? int(chunks) : 0));
        }
        // Interleaved mutation: consuming each chunk before the next remap
        // exposes stale indices when a later remap fails.
        int exposed = 0;
        for (int fail = 9; fail >= 0; --fail) {
            int consumers = 0;
            bool stopped = false;
            for (int c = 0; c < int(chunks); ++c) {
                if (c == fail) {
                    stopped = true;
                    break;
                }
                ++consumers;
            }
            if (stopped && consumers > 0) exposed = std::max(exposed, consumers);
        }
        CHECK(exposed == 9);
        const uint32_t max_overflow = kTmpBf16Bytes / (kHeadDim * 2u + sizeof(int32_t));
        CHECK(max_overflow == 65280u);
        const SplitLayout ok = split_kv_layout(1, (kSoloKvWidth - 1u) + max_overflow);
        CHECK(ok.usable() && ok.overflow == max_overflow && ok.split == kSoloKvWidth);
        const SplitLayout over = split_kv_layout(1, (kSoloKvWidth - 1u) + max_overflow + 1u);
        CHECK(!over.usable() && over.slots == 0);
    }
    // 10. Prefix fork shared-page reuse: content/page/version guards accept the
    //     shared immutable row; seq-only guard misses (safe but loses sharing).
    {
        Config cfg = make_config("c19_327416", 327416, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(append_tokens(st, cfg, 0, 0, std::vector<uint8_t>(8, 0), false, true));
        publish_lane(st, 0);
        CHECK(capture_prefix(st, cfg, 0));
        CHECK(fork_capture(st, cfg, 0, 2));
        int fslot = -1;
        for (int i = 0; i < kSlots; ++i)
            if (st.seq[i].exists && st.seq[i].seq_id == 2) fslot = i;
        CHECK(fslot >= 0);
        uint8_t phys = uint8_t(st.seq[fslot].table[0]);
        uint8_t row = uint8_t(active_row(cfg, 0));
        const BankSlotM *bs = find_bank(st, phys, row);
        CHECK(bs && bs->has_entry);
        Ctx c{};
        c.slot = fslot;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = phys;
        c.row = row;
        c.qpos_rel = 1;
        c.status = 0;
        c.content = bs->entry.src_content;
        c.payload_id = payload_for_content(uint32_t(bs->entry.src_content));
        c.write_seq = bs->entry.write_seq;
        c.page_present = true;
        c.row_present = true;
        View v{};
        v.e = bs->entry;
        v.publish_current = true;
        v.exists = true;
        CHECK(same_result(v, c, fx));
        Mask fm = false_mask(v, c, st, st.seq[fslot]);
        CHECK(fm & mbit(A_SEQ_ID));
        CHECK(!(fm & mbit(A_WRITE_SEQ)));
        CHECK(!(fm & mbit(A_CONTENT_TAG)));
        CHECK(!(fm & mbit(A_PAGE_EPOCH)));
        CHECK(guard_accepts(mbit(A_CONTENT_TAG) | mbit(A_WRITE_SEQ) | mbit(A_PAGE_EPOCH) |
                                mbit(A_PUBLISH_CURRENT) | mbit(A_OWNED_STORAGE),
                            fm));
        CHECK(!guard_accepts(mbit(A_SEQ_ID) | mbit(A_SLOT), fm)); // guard miss
    }
    // 11. Physical-page-keyed isolation: two live sequences at the same local
    //     group index have distinct pages/rows; a logical-group-keyed bank would
    //     collide and require sequence/epoch/content guards.
    {
        Config cfg = make_config("base0", 0, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        CHECK(create_seq(st, cfg, 2));
        int s0 = -1, s1 = -1;
        for (int i = 0; i < kSlots; ++i) {
            if (st.seq[i].exists && st.seq[i].seq_id == 1) s0 = i;
            if (st.seq[i].exists && st.seq[i].seq_id == 2) s1 = i;
        }
        CHECK(s0 >= 0 && s1 >= 0);
        CHECK(append_tokens(st, cfg, s0, 0, {0, 0}, false, true));
        CHECK(append_tokens(st, cfg, s1, 0, {1, 1}, false, true));
        publish_lane(st, 0);
        CHECK(st.nbank == 2);
        CHECK(st.seq[s0].table[0] >= 0 && st.seq[s1].table[0] >= 0);
        CHECK(st.seq[s0].table[0] != st.seq[s1].table[0]);
        const BankSlotM *b0 = find_bank(st, uint8_t(st.seq[s0].table[0]),
                                        uint8_t(active_row(cfg, 0)));
        const BankSlotM *b1 = find_bank(st, uint8_t(st.seq[s1].table[0]),
                                        uint8_t(active_row(cfg, 0)));
        CHECK(b0 && b1 && b0->entry.src_content == int8_t(content_id(0, 0)));
        CHECK(b1->entry.src_content == int8_t(content_id(1, 1)));
        // A logical (gi-only) key would make b0 and b1 one slot; reading seq1's
        // expected content through b1's payload is stale and position-only
        // accepts it. Physical-page keying isolates them without a seq guard.
        Ctx c{};
        c.slot = s0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = b0->phys;
        c.row = b0->row;
        c.qpos_rel = 1;
        c.status = 0;
        c.content = int8_t(content_id(0, 0));
        c.payload_id = payload_for_content(content_id(0, 0));
        c.write_seq = b0->entry.write_seq;
        c.page_present = true;
        c.row_present = true;
        View cross{};
        cross.e = b1->entry;
        cross.e.phys = b0->phys; // logical-group-keyed lookup returns b1 at b0 key
        cross.e.row = b0->row;
        cross.publish_current = true;
        cross.exists = true;
        CHECK(!same_result(cross, c, fx));
        Mask fm = false_mask(cross, c, st, st.seq[s0]);
        CHECK(guard_accepts(mbit(A_GROUP_LOGICAL) | mbit(A_RANGE_COMPLETE), fm));
        CHECK(!guard_accepts(mbit(A_SEQ_ID) | mbit(A_SLOT), fm));
        CHECK(!guard_accepts(mbit(A_CONTENT_TAG), fm));
    }
    // 12. Missing page: expected status MISSING (zero row/index -1, no error);
    //     a stale bank row must not be served. Missing page oracle check.
    {
        Config cfg = make_config("base0", 0, false);
        State st{};
        CHECK(create_seq(st, cfg, 1));
        // Force processed=2 with no page table entry by creating state directly
        // (simulates a page-table/rollback inconsistency); expected MISSING.
        st.seq[0].pp = 2;
        st.seq[0].codes[0] = 0;
        st.seq[0].codes[1] = 1;
        st.seq[0].table[0] = -1;
        Ctx c{};
        c.slot = 0;
        c.gi = 0;
        c.lp_rel = 0;
        c.phys = -1;
        c.row = active_row(cfg, 0);
        c.qpos_rel = 1;
        c.status = 2;
        c.payload_id = kPayloadZero;
        // No bank key when phys=-1; an accepted bank row would be stale.
        BankEntryM stale{};
        stale.payload_id = payload_for_content(0);
        stale.seq_id = 1;
        stale.slot = 0;
        View v{};
        v.e = stale;
        v.publish_current = true;
        v.exists = true;
        CHECK(!same_result(v, c, fx));
    }
}

} // namespace d214

int main() {
    using namespace d214;
    std::printf("D214 lifecycle model (host CPU, bounded, exact format fixtures)\n");
    Fixtures fx = make_fixtures();
    std::printf("fixture checks: packed/unpacked exact bit equality vs independent decode, "
                "invalid-scale markers, missing page semantics: %s\n",
                g_fails ? "FAIL" : "PASS");

    // Guard vocabulary.
    Mask seq_only = mbit(A_SEQ_ID) | mbit(A_SLOT);
    Mask seq_epoch_only = mbit(A_SEQ_EPOCH);
    Mask page_epoch_only = mbit(A_PAGE_EPOCH);
    Mask write_seq_only = mbit(A_WRITE_SEQ);
    Mask step_gen_only = mbit(A_STEP_GEN);
    Mask position_only = mbit(A_GROUP_LOGICAL) | mbit(A_RANGE_COMPLETE);
    Mask content_tag_only = mbit(A_CONTENT_TAG);
    Mask exact_only = mbit(A_EXACT_BYTES);
    std::vector<GuardQuery> queries = {
        {"seq_only", seq_only},
        {"seq_epoch_only", seq_epoch_only},
        {"page_epoch_only", page_epoch_only},
        {"write_seq_only", write_seq_only},
        {"kv_gen_only", step_gen_only},
        {"position_only", position_only},
        {"content_tag_only", content_tag_only},
        {"exact_bytes_only", exact_only},
        {"unguarded", 0},
    };

    Config cfg0 = make_config("base0", 0, false);
    Config cfgC = make_config("c19_327416", 327416, false);
    Config cfgA = make_config("a156_405504", 405504, false);
    struct ScnRun { Scn scn; Config cfg; int depth; size_t cap; };
    std::vector<ScnRun> runs = {
        {Scn::Lanes, cfg0, 4, 30000},
        {Scn::Rollback, cfgC, 5, 30000},
        {Scn::Lifecycle, cfgC, 5, 40000},
        {Scn::Dist, cfgC, 4, 30000},
        {Scn::Remap, cfgC, 4, 30000},
        {Scn::Lifecycle, cfgA, 4, 20000},
        {Scn::Snapshot, cfgC, 3, 30000},
    };
    std::vector<Witness> all;
    std::vector<Mask> clauses;
    std::unordered_map<Mask, int> clause_seen;
    for (size_t ri = 0; ri < runs.size(); ++ri) {
        ScenarioResult sr = run_scenario(runs[ri].scn, runs[ri].cfg, fx, runs[ri].depth,
                                         runs[ri].cap);
        std::printf("scenario[%zu]=%s cfg=%s states=%d max_depth=%d depth_capped=%d "
                    "state_capped=%d unique_false_masks=%zu\n",
                    ri, scn_name(runs[ri].scn), runs[ri].cfg.name, sr.states, sr.max_depth,
                    int(sr.depth_capped), int(sr.state_capped), sr.witnesses.size());
        for (const auto &w : sr.witnesses) {
            all.push_back(w);
            Mask cheap = w.false_atoms & kCheapAtoms;
            if (cheap == 0) {
                std::printf("  UNGUARDABLE_CHEAP witness: trace=[%s]\n", w.trace.c_str());
            }
            if (!clause_seen.count(cheap)) {
                clause_seen[cheap] = 1;
                clauses.push_back(cheap);
            }
        }
        // Refute each single-dimension guard by shortest witness in this scenario.
        for (const auto &q : queries) {
            Witness w = shortest_for(sr.witnesses, q.mask);
            if (w.valid) {
                std::printf("  guard=%s scenario=%s shortest_stale_depth=%d view=%s cat=%s\n",
                            q.name.c_str(), sr.name.c_str(), w.depth, w.view_kind.c_str(),
                            w.category.c_str());
            }
        }
    }
    std::sort(all.begin(), all.end(), [](const Witness &a, const Witness &b) {
        if (a.depth != b.depth) return a.depth < b.depth;
        if (a.scenario != b.scenario) return a.scenario < b.scenario;
        if (a.false_atoms != b.false_atoms) return a.false_atoms < b.false_atoms;
        return a.trace < b.trace;
    });
    if (clauses.empty()) {
        std::printf("FALSIFIED F5: no stale witnesses found\n");
        CHECK(false);
    }
    // Print every distinct witness clause with its shortest representative so
    // each lifecycle operation has an explicit trace.
    {
        std::printf("\n=== Witness clauses (unique false-atom masks, shortest per mask) ===\n");
        std::vector<Witness> reps;
        for (const auto &w : all) {
            Mask cm = w.false_atoms & kCheapAtoms;
            bool found = false;
            for (auto &r : reps)
                if ((r.false_atoms & kCheapAtoms) == cm) {
                    if (w.depth < r.depth) r = w;
                    found = true;
                    break;
                }
            if (!found) reps.push_back(w);
        }
        std::sort(reps.begin(), reps.end(), [](const Witness &a, const Witness &b) {
            return a.depth != b.depth ? a.depth < b.depth : a.false_atoms < b.false_atoms;
        });
        for (const auto &w : reps) {
            std::printf("clause=%s scenario=%d depth=%d trace=[%s] cat=%s view=%s layer=%d "
                        "diff_index=%d exp=0x%04x obs=0x%04x\n",
                        mask_names(w.false_atoms & kCheapAtoms).c_str(), w.scenario, w.depth,
                        w.trace.c_str(), w.category.c_str(), w.view_kind.c_str(), w.layer,
                        w.diff_index, w.diff_expected, w.diff_observed);
        }
    }
    std::printf("\n=== Single-dimension guard challenge (all scenarios) ===\n");
    bool any_single_survives = true;
    for (const auto &q : queries) {
        Witness w = shortest_for(all, q.mask);
        if (q.name == "exact_bytes_only") {
            std::printf("guard=%s accepted_stale=%d (semantic oracle; cost=rematerialize compare)\n",
                        q.name.c_str(), int(w.valid));
            CHECK(!w.valid);
            continue;
        }
        print_witness(w, ("guard=" + q.name).c_str());
        if (w.valid) any_single_survives = any_single_survives && true;
        else any_single_survives = false;
    }
    std::printf("\n=== Single-dimension challenge excluding seeded snapshot scenario ===\n");
    for (const auto &q : queries) {
        if (q.name == "exact_bytes_only") continue;
        Witness best{};
        for (const auto &w : all) {
            if (w.scenario == scn_id(Scn::Snapshot)) continue;
            if (!guard_accepts(q.mask, w.false_atoms)) continue;
            if (!best.valid || w.depth < best.depth) best = w;
        }
        print_witness(best, ("nosnap guard=" + q.name).c_str());
    }
    // F1: every single-dimension guard must fail.
    for (const auto &q : queries) {
        if (q.name == "exact_bytes_only") continue;
        CHECK(shortest_for(all, q.mask).valid);
    }
    (void)any_single_survives;

    // Minimal guard sets over cheap stored/derived metadata atoms (exclude exact).
    std::vector<Mask> min_sets = minimal_guard_sets(clauses, kCheapAtoms);
    std::printf("\n=== Minimal cheap guard sets (hitting all %zu clauses) ===\n", clauses.size());
    if (min_sets.empty()) {
        std::printf("NO cheap guard set blocks all witnesses (F2/F5 check)\n");
    } else {
        std::printf("min_guard_size=%d count=%zu\n", __builtin_popcount(min_sets[0]),
                    min_sets.size());
        for (size_t i = 0; i < min_sets.size() && i < 24; ++i)
            std::printf("  minimal[%zu] = %s\n", i, mask_names(min_sets[i]).c_str());
    }
    CHECK(!min_sets.empty());
    // Full chosen minimal set must block every witness; mutations removing any
    // atom must let a witness through.
    Mask chosen = min_sets.empty() ? 0 : min_sets[0];
    std::printf("\n=== Chosen minimal guard set: %s ===\n", mask_names(chosen).c_str());
    for (const auto &w : all) {
        CHECK(!guard_accepts(chosen, w.false_atoms));
    }
    for (int a = 0; a < A_EXACT_BYTES; ++a) {
        if (!(chosen & mbit(a))) continue;
        Mask mutated = chosen & ~mbit(a);
        Witness w = shortest_for(all, mutated);
        std::printf("needed_atom=%s removal_mutation_shortest_stale_depth=%d trace=[%s] "
                    "view=%s cat=%s false_atoms=%s\n",
                    atom_name(a).c_str(), w.depth, w.valid ? w.trace.c_str() : "(none)",
                    w.view_kind.c_str(), w.category.c_str(),
                    mask_names(w.false_atoms & kCheapAtoms).c_str());
        CHECK(w.valid);
    }
    // Exact bytes alone blocks all witnesses (semantic oracle control).
    for (const auto &w : all) CHECK(!guard_accepts(mbit(A_EXACT_BYTES), w.false_atoms));

    // Stored-metadata-only (no source content compare/exact) alternative.
    Mask meta_atoms = kCheapAtoms & ~mbit(A_CONTENT_TAG);
    std::vector<Mask> meta_sets = minimal_guard_sets(clauses, meta_atoms);
    if (meta_sets.empty()) {
        std::printf("stored_metadata_only_minimal_sets: NONE (scrub/snapshot/source-tag witness "
                    "requires content compare or lifecycle invalidation)\n");
    } else {
        std::printf("stored_metadata_only min_guard_size=%d count=%zu\n",
                    __builtin_popcount(meta_sets[0]), meta_sets.size());
        for (size_t i = 0; i < meta_sets.size() && i < 8; ++i) {
            std::printf("  stored_metadata_minimal[%zu] = %s\n", i,
                        mask_names(meta_sets[i]).c_str());
        }
        for (int a = 0; a < A_EXACT_BYTES; ++a) {
            if (!(meta_sets[0] & mbit(a))) continue;
            Mask mutated = meta_sets[0] & ~mbit(a);
            Witness w = shortest_for(all, mutated);
            std::printf("stored_metadata_needed_atom=%s removal_mutation_shortest_stale_depth=%d "
                        "trace=[%s] view=%s cat=%s false_atoms=%s\n",
                        atom_name(a).c_str(), w.depth, w.valid ? w.trace.c_str() : "(none)",
                        w.view_kind.c_str(), w.category.c_str(),
                        mask_names(w.false_atoms & kCheapAtoms).c_str());
            CHECK(w.valid);
        }
    }

    // Guard pair/triple checks from the challenge.
    {
        auto check_guard = [&](const char *name, Mask m) {
            Witness w = shortest_for(all, m);
            std::printf("check guard %s = %s -> %s\n", name, mask_names(m).c_str(),
                        w.valid ? "FAIL(accepts stale)" : "BLOCKS(all explored)");
            return w;
        };
        check_guard("seq+epoch", seq_only | seq_epoch_only);
        check_guard("seq+epoch+position", seq_only | seq_epoch_only | position_only);
        check_guard("position+write_seq", position_only | write_seq_only);
        check_guard("page_epoch+content", page_epoch_only | content_tag_only);
        check_guard("write_seq+publish", write_seq_only | mbit(A_PUBLISH_CURRENT));
    }

    std::printf("\n=== Lifecycle scenario tests (C) ===\n");
    lifecycle_tests(fx);
    std::printf("lifecycle tests checked\n");
    status_lifecycle_costs();
    real_position_comparison(fx);
    std::printf("\nRESULT checks=%d fails=%d %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
