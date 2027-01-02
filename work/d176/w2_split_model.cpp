#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef MUTATION
#define MUTATION 0
#endif

namespace {

constexpr int kN = 1536;
constexpr int kG = 224;
constexpr int kRanks = 3;
constexpr int kSplit[kRanks] = {75, 75, 74};
constexpr int kOffset[kRanks] = {0, 75, 150};
constexpr size_t kHeaderBytes = 24;

static_assert(kG == 7168 / 32, "7168 inputs give 224 E8M0 groups");
static_assert(kSplit[0] + kSplit[1] + kSplit[2] == kG, "split covers 224 groups");
static_assert(kOffset[1] == kSplit[0] && kOffset[2] == kSplit[0] + kSplit[1], "offsets");

static int g_failures = 0;
static bool g_print = true;

static void fail_msg(const char* why) {
    std::fprintf(stderr, "FAIL %s\n", why);
    ++g_failures;
}

static void require(bool ok, const char* why) {
    if (!ok) {
        fail_msg(why);
        std::exit(1);
    }
}

static inline uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
static inline float from_bits(uint32_t u) { return std::bit_cast<float>(u); }

// Volatile stores force the exact binary32 operation and rounding point.
static inline float fadd(float a, float b) {
    volatile float r = a + b;
    return r;
}
static inline float fmul(float a, float b) {
    volatile float r = a * b;
    return r;
}
static inline float ffma(float a, float b, float c) {
    volatile float r = std::fmaf(a, b, c);
    return r;
}

static uint16_t bf16_from_f32_bits(uint32_t u) {
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t frac = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (frac) return static_cast<uint16_t>(sign | 0x7FC0u);
        return static_cast<uint16_t>(sign | 0x7F80u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounded = (u + 0x7FFFu + lsb) >> 16;
    return static_cast<uint16_t>(rounded & 0xFFFFu);
}

static uint32_t bf16_to_f32_bits(uint16_t w) {
    return static_cast<uint32_t>(w) << 16;
}

[[maybe_unused]] static uint16_t bf16_add(uint16_t a, uint16_t b) {
    const float fa = from_bits(bf16_to_f32_bits(a));
    const float fb = from_bits(bf16_to_f32_bits(b));
    return bf16_from_f32_bits(bits(fadd(fa, fb)));
}

static float e2m1(uint8_t c) {
    static constexpr uint32_t mag[8] = {
        0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u};
    return from_bits(mag[c & 7u] | ((c & 8u) ? 0x80000000u : 0u));
}

struct GroupInput {
    std::array<uint8_t, 16> bytes{};
    std::array<uint32_t, 32> x_bits{};
    uint32_t asc_bits = 0x3F800000u;
    uint8_t ws_scale = 127;
    uint32_t mask = 0;
};

static void set_x(GroupInput& g, int j, uint32_t u) { g.x_bits[j] = u; }

static void set_nibble(GroupInput& g, int j, uint8_t code) {
    uint8_t& b = g.bytes[j / 2];
    if (j & 1) b = static_cast<uint8_t>((b & 0x0Fu) | ((code & 0x0Fu) << 4));
    else b = static_cast<uint8_t>((b & 0xF0u) | (code & 0x0Fu));
}

static uint32_t validate_group(const GroupInput& gi) {
    uint32_t bad = 0;
    const uint32_t ab = gi.asc_bits;
    if (ab == 0 || ab >= 0x7F800000u || ((ab & 0x7FFFFFu) && (ab & (ab - 1u)))) bad |= 4u;
    if (gi.ws_scale == 255) bad |= 4u;
    for (int j = 0; j < 32; ++j) {
        const uint32_t mag = gi.x_bits[j] & 0x7FFFFFFFu;
        const bool live = ((gi.mask >> j) & 1u) != 0;
        if (mag >= 0x7F800000u || (mag != 0 && !live)) bad |= 2u;
    }
    return bad;
}

// Term for one output row and one group, matching a139 stage arithmetic.
static float compute_term(const GroupInput& gi, bool sparse) {
    require(validate_group(gi) == 0, "valid group input");
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool preserve_zero = false;
    for (int j = 0; j < 32; ++j) {
        const uint32_t mag = gi.x_bits[j] & 0x7FFFFFFFu;
        const bool live = ((gi.mask >> j) & 1u) != 0;
        preserve_zero |= (mag != 0 && mag < (25u << 23));
        if (!live && !preserve_zero && sparse) continue;
        const uint8_t b = gi.bytes[j / 2];
        const uint8_t nib = (j & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
        const float x = from_bits(gi.x_bits[j]);
        const float w = e2m1(nib);
        p[(j / 2) & 3] = ffma(x, w, p[(j / 2) & 3]);
    }
    const float v = fadd(fadd(p[0], p[1]), fadd(p[2], p[3]));
    const uint8_t s = gi.ws_scale;
    const uint32_t ws_bits = (s == 0) ? 0x00400000u : (static_cast<uint32_t>(s) << 23);
    const float ws = from_bits(ws_bits);
    const float asc = from_bits(gi.asc_bits);
    const float t1 = fmul(v, asc);
    const float t2 = fmul(t1, ws);
    return t2;
}

static float term_checked(const GroupInput& gi) {
    const float dense = compute_term(gi, false);
    const float sparse = compute_term(gi, true);
    require(bits(dense) == bits(sparse), "witness/random group dense matches sparse");
    return dense;
}

static uint32_t finish_lanes(const float L[8]) {
    const float v0 = fadd(L[0], L[4]);
    const float v1 = fadd(L[1], L[5]);
    const float v2 = fadd(L[2], L[6]);
    const float v3 = fadd(L[3], L[7]);
    const float a = fadd(v0, v2);
    const float b = fadd(v1, v3);
    return bits(fadd(a, b));
}

static uint32_t canonical_wave(const float* terms) {
    float L[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < kG; ++g) L[g & 7] = fadd(L[g & 7], terms[g]);
    return finish_lanes(L);
}

static uint32_t canonical_seq(const float* terms) {
    float acc = 0.0f;
    for (int g = 0; g < kG; ++g) acc = fadd(acc, terms[g]);
    return bits(acc);
}

static uint32_t rank_partial(const float* terms, int start, int len, bool offset_aware) {
    float L[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int l = 0; l < len; ++l) {
        const int g = start + l;
        const int w = offset_aware ? (g & 7) : (l & 7);
        L[w] = fadd(L[w], terms[g]);
    }
    return finish_lanes(L);
}

static uint32_t combine_fp32(const uint32_t y[3], int order) {
    const float f0 = from_bits(y[0]);
    const float f1 = from_bits(y[1]);
    const float f2 = from_bits(y[2]);
    float r;
    if (order == 0) r = fadd(fadd(f0, f1), f2);
    else if (order == 1) r = fadd(fadd(f0, f2), f1);
    else r = fadd(fadd(f1, f2), f0);
    return bits(r);
}

#if MUTATION == 3
static uint16_t combine_bf16(const uint32_t y[3], int order) {
    return bf16_from_f32_bits(combine_fp32(y, order));
}
#else
static uint16_t combine_bf16(const uint32_t y[3], int order) {
    uint16_t b[3];
    for (int i = 0; i < 3; ++i) b[i] = bf16_from_f32_bits(y[i]);
    uint16_t r;
    if (order == 0) r = bf16_add(bf16_add(b[0], b[1]), b[2]);
    else if (order == 1) r = bf16_add(bf16_add(b[0], b[2]), b[1]);
    else r = bf16_add(bf16_add(b[1], b[2]), b[0]);
    return r;
}
#endif

static void rank_partials_row(const float* terms, uint32_t y[3]) {
    for (int r = 0; r < kRanks; ++r) y[r] = rank_partial(terms, kOffset[r], kSplit[r], false);
}

struct Grid {
    std::vector<float> t;
    Grid() : t(static_cast<size_t>(kN) * kG, 0.0f) {}
    float& at(int row, int g) { return t[static_cast<size_t>(row) * kG + g]; }
    float get(int row, int g) const { return t[static_cast<size_t>(row) * kG + g]; }
    const float* row_ptr(int row) const {
        return &t[static_cast<size_t>(row) * kG];
    }
};

static GroupInput group_term_a() {
    // v = 1 + 2^-8: x0=1*w(2)=1, x2=2^-8*w(1)=2^-9, x4=2^-8*w(1)=2^-9.
    GroupInput g;
    set_x(g, 0, 0x3F800000u);
    set_x(g, 2, 0x3B800000u);
    set_x(g, 4, 0x3B800000u);
    set_nibble(g, 0, 2);
    set_nibble(g, 2, 1);
    set_nibble(g, 4, 1);
    g.mask = 0x15u;
    g.asc_bits = 0x3F800000u;
    g.ws_scale = 127;
    return g;
}

static GroupInput group_term_b24() {
    // 0.5 * 2^-23 = 2^-24.
    GroupInput g;
    set_x(g, 0, 0x3F800000u);
    set_nibble(g, 0, 1);
    g.mask = 0x1u;
    g.asc_bits = 0x3F800000u;
    g.ws_scale = 104;
    return g;
}

static GroupInput group_term_b8() {
    // 0.5 * 2^-7 = 2^-8.
    GroupInput g;
    set_x(g, 0, 0x3F800000u);
    set_nibble(g, 0, 1);
    g.mask = 0x1u;
    g.asc_bits = 0x3F800000u;
    g.ws_scale = 120;
    return g;
}

static Grid make_grid_fp32_three_group() {
    Grid grid;
    grid.at(0, 0) = term_checked(group_term_a());
    grid.at(0, 76) = term_checked(group_term_b24());
    grid.at(0, 82) = term_checked(group_term_b24());
    return grid;
}

static Grid make_grid_bf16_two_group() {
    Grid grid;
    grid.at(0, 0) = term_checked(group_term_a());
    grid.at(0, 76) = term_checked(group_term_b8());
    return grid;
}

static Grid make_grid_all_three_ranks() {
    Grid grid;
    grid.at(0, 2) = term_checked(group_term_a());
    grid.at(0, 80) = term_checked(group_term_b24());
    grid.at(0, 156) = term_checked(group_term_b24());
    return grid;
}

static Grid random_grid(uint32_t seed, int active_rows) {
    Grid grid;
    uint32_t s = seed;
    auto rnd = [&s]() {
        s = 1664525u * s + 1013904223u;
        return s;
    };
    for (int r = 0; r < active_rows; ++r) {
        for (int g = 0; g < kG; ++g) {
            GroupInput gi;
            gi.asc_bits = static_cast<uint32_t>(120 + (rnd() % 12u)) << 23;
            gi.ws_scale = static_cast<uint8_t>(110 + (rnd() % 40u));
            uint32_t mask = 0;
            for (int j = 0; j < 32; ++j) {
                const bool live = (rnd() % 100u) < 35u;
                if (!live) continue;
                mask |= (1u << j);
                const uint32_t e = 118u + (rnd() % 12u);  // 2^-9 through 2^2
                const uint32_t sign = (rnd() & 1u) ? 0x80000000u : 0u;
                gi.x_bits[j] = sign | (e << 23);
            }
            gi.mask = mask;
            for (uint8_t& b : gi.bytes) b = static_cast<uint8_t>(rnd() & 0xFFu);
            const float dense = compute_term(gi, false);
            const float sparse = compute_term(gi, true);
            require(bits(dense) == bits(sparse), "random group dense==sparse");
            grid.at(r, g) = dense;
        }
    }
    return grid;
}

static uint8_t msg_type_rank_partial_fp32 = 1;
static uint8_t msg_type_rank_partial_bf16 = 2;
static uint8_t msg_type_acc_fp32 = 3;
static uint8_t msg_type_lanes_fp32 = 4;
static uint8_t msg_type_result_fp32 = 5;
static uint8_t msg_type_result_bf16 = 6;
static uint8_t msg_type_terms_fp32 = 7;
static uint8_t msg_type_ring_fp32 = 8;
static uint8_t msg_type_ring_bf16 = 9;

struct WireMsg {
    int src = 0;
    int dst = 0;
    uint8_t type = 0;
    size_t payload = 0;
};

struct WireModel {
    std::vector<WireMsg> msgs;
    void send(int src, int dst, uint8_t type, size_t payload) {
        msgs.push_back(WireMsg{src, dst, type, payload});
    }
    size_t payload_total() const {
        size_t n = 0;
        for (const WireMsg& m : msgs) n += m.payload;
        return n;
    }
    size_t header_total() const { return msgs.size() * kHeaderBytes; }
    size_t total() const { return payload_total() + header_total(); }
    size_t sent_by(int rank) const {
        size_t n = 0;
        for (const WireMsg& m : msgs) if (m.src == rank) n += m.payload + kHeaderBytes;
        return n;
    }
    void print(const char* name) const {
        if (!g_print) return;
        std::printf("WIRE %-42s msgs=%2zu payload=%7zu header=%4zu total=%7zu "
                    "sent_r0=%6zu sent_r1=%6zu sent_r2=%6zu\n",
                    name, msgs.size(), payload_total(), header_total(), total(),
                    sent_by(0), sent_by(1), sent_by(2));
    }
};

struct ChainResult {
    std::vector<uint32_t> final_fp32;
    std::vector<uint16_t> final_bf16;
};

static ChainResult ordered_seq_chain(const Grid& grid, WireModel* wm) {
    std::vector<float> acc(kN, 0.0f);
    for (int r = 0; r < kN; ++r)
        for (int g = 0; g < kSplit[0]; ++g) acc[r] = fadd(acc[r], grid.get(r, g));
    if (wm) wm->send(0, 1, msg_type_acc_fp32, static_cast<size_t>(kN) * 4);
    std::vector<float> recv = acc;  // rank 1 receives the FP32 state
    for (int r = 0; r < kN; ++r) {
#if MUTATION == 1
        float local = 0.0f;
        for (int g = kOffset[1]; g < kOffset[1] + kSplit[1]; ++g)
            local = fadd(local, grid.get(r, g));
        recv[r] = fadd(recv[r], local);
#else
        for (int g = kOffset[1]; g < kOffset[1] + kSplit[1]; ++g)
            recv[r] = fadd(recv[r], grid.get(r, g));
#endif
    }
    if (wm) wm->send(1, 2, msg_type_acc_fp32, static_cast<size_t>(kN) * 4);
    acc = recv;                    // rank 2 receives the updated FP32 state
    for (int r = 0; r < kN; ++r)
        for (int g = kOffset[2]; g < kOffset[2] + kSplit[2]; ++g)
            acc[r] = fadd(acc[r], grid.get(r, g));
    ChainResult out;
    out.final_fp32.resize(kN);
    out.final_bf16.resize(kN);
    for (int r = 0; r < kN; ++r) {
        out.final_fp32[r] = bits(acc[r]);
        out.final_bf16[r] = bf16_from_f32_bits(out.final_fp32[r]);
    }
    if (wm) {
        wm->send(2, 0, msg_type_result_bf16, static_cast<size_t>(kN) * 2);
        wm->send(2, 1, msg_type_result_bf16, static_cast<size_t>(kN) * 2);
    }
    return out;
}

static ChainResult ordered_wave_chain(const Grid& grid, WireModel* wm) {
    ChainResult out;
    out.final_fp32.resize(kN);
    out.final_bf16.resize(kN);
#if MUTATION == 2
    // Mutation: collapse the eight lane states to one rank output and combine
    // rank outputs directly.
    for (int r = 0; r < kN; ++r) {
        uint32_t y[3];
        rank_partials_row(grid.row_ptr(r), y);
        out.final_fp32[r] = combine_fp32(y, 0);
        out.final_bf16[r] = bf16_from_f32_bits(out.final_fp32[r]);
    }
    if (wm) {
        wm->send(0, 1, msg_type_lanes_fp32, static_cast<size_t>(kN) * 8 * 4);
        wm->send(1, 2, msg_type_lanes_fp32, static_cast<size_t>(kN) * 8 * 4);
        wm->send(2, 0, msg_type_result_bf16, static_cast<size_t>(kN) * 2);
        wm->send(2, 1, msg_type_result_bf16, static_cast<size_t>(kN) * 2);
    }
    return out;
#else
    std::vector<std::array<float, 8>> lanes(kN);
    for (auto& row : lanes) row.fill(0.0f);
    for (int r = 0; r < kN; ++r)
        for (int g = kOffset[0]; g < kOffset[0] + kSplit[0]; ++g) {
            const int w = g & 7;
            lanes[r][w] = fadd(lanes[r][w], grid.get(r, g));
        }
    if (wm) wm->send(0, 1, msg_type_lanes_fp32, static_cast<size_t>(kN) * 8 * 4);
    std::vector<std::array<float, 8>> recv = lanes;  // rank 1 receives 8 lanes
    for (int r = 0; r < kN; ++r)
        for (int g = kOffset[1]; g < kOffset[1] + kSplit[1]; ++g) {
            const int w = g & 7;
            recv[r][w] = fadd(recv[r][w], grid.get(r, g));
        }
    if (wm) wm->send(1, 2, msg_type_lanes_fp32, static_cast<size_t>(kN) * 8 * 4);
    lanes = recv;  // rank 2 receives the updated eight lane states
    for (int r = 0; r < kN; ++r)
        for (int g = kOffset[2]; g < kOffset[2] + kSplit[2]; ++g) {
            const int w = g & 7;
            lanes[r][w] = fadd(lanes[r][w], grid.get(r, g));
        }
    for (int r = 0; r < kN; ++r) {
        out.final_fp32[r] = finish_lanes(lanes[r].data());
        out.final_bf16[r] = bf16_from_f32_bits(out.final_fp32[r]);
    }
    if (wm) {
        wm->send(2, 0, msg_type_result_bf16, static_cast<size_t>(kN) * 2);
        wm->send(2, 1, msg_type_result_bf16, static_cast<size_t>(kN) * 2);
    }
    return out;
#endif
}

static std::vector<uint32_t> canonical_rows(const Grid& grid, bool wave) {
    std::vector<uint32_t> out(kN);
    for (int r = 0; r < kN; ++r)
        out[r] = wave ? canonical_wave(grid.row_ptr(r)) : canonical_seq(grid.row_ptr(r));
    return out;
}

static void check_chain_exact(const Grid& grid, bool wave, const char* name) {
    const ChainResult got = wave ? ordered_wave_chain(grid, nullptr) : ordered_seq_chain(grid, nullptr);
    const std::vector<uint32_t> ref = canonical_rows(grid, wave);
    for (int r = 0; r < kN; ++r) {
        require(got.final_fp32[r] == ref[r], name);
        require(got.final_bf16[r] == bf16_from_f32_bits(ref[r]), name);
    }
}

static void print_certificate(const Grid& grid, const char* name) {
    if (!g_print) return;
    const float* t = grid.row_ptr(0);
    float L[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < kG; ++g) L[g & 7] = fadd(L[g & 7], t[g]);
    const uint32_t v0 = bits(fadd(L[0], L[4]));
    const uint32_t v1 = bits(fadd(L[1], L[5]));
    const uint32_t v2 = bits(fadd(L[2], L[6]));
    const uint32_t v3 = bits(fadd(L[3], L[7]));
    const uint32_t z = finish_lanes(L);
    uint32_t y[3];
    rank_partials_row(t, y);
    const uint32_t r0 = combine_fp32(y, 0);
    const uint32_t r1 = combine_fp32(y, 1);
    const uint32_t r2 = combine_fp32(y, 2);
    const uint16_t bf_ref = bf16_from_f32_bits(z);
    const uint16_t bf_r0 = combine_bf16(y, 0);
    std::printf("CERT %s row=0\n", name);
    std::printf("  terms g0=%08x g2=%08x g76=%08x g80=%08x g82=%08x g156=%08x\n",
                bits(t[0]), bits(t[2]), bits(t[76]), bits(t[80]), bits(t[82]), bits(t[156]));
    std::printf("  wave lanes %08x %08x %08x %08x %08x %08x %08x %08x\n",
                bits(L[0]), bits(L[1]), bits(L[2]), bits(L[3]),
                bits(L[4]), bits(L[5]), bits(L[6]), bits(L[7]));
    std::printf("  wave v0=%08x v1=%08x v2=%08x v3=%08x z=%08x seq=%08x\n",
                v0, v1, v2, v3, z, canonical_seq(t));
    std::printf("  rank y0=%08x y1=%08x y2=%08x fp32_sum=%08x/%08x/%08x\n",
                y[0], y[1], y[2], r0, r1, r2);
    std::printf("  bf16 canonical_fp32=%04x fp32sum_r0=%04x bf16part_r0=%04x\n",
                bf_ref, bf16_from_f32_bits(r0), bf_r0);
    std::printf("  canonical_wave_fp32_to_bf16=%04x canonical_seq_fp32_to_bf16=%04x\n",
                bf16_from_f32_bits(z), bf16_from_f32_bits(canonical_seq(t)));
}

static void wire_recipes() {
    const size_t p4 = static_cast<size_t>(kN) * 4;
    const size_t p2 = static_cast<size_t>(kN) * 2;
    const size_t chunk4 = (static_cast<size_t>(kN) / 3) * 4;
    const size_t chunk2 = (static_cast<size_t>(kN) / 3) * 2;
    {
        WireModel w;
        for (int s = 0; s < 3; ++s)
            for (int d = 0; d < 3; ++d)
                if (s != d) w.send(s, d, msg_type_rank_partial_fp32, p4);
        w.print("naive_fp32_all2all");
    }
    {
        WireModel w;
        for (int step = 0; step < 4; ++step)
            for (int r = 0; r < 3; ++r) w.send(r, (r + 1) % 3, msg_type_ring_fp32, chunk4);
        w.print("naive_fp32_ring");
    }
    {
        WireModel w;
        w.send(1, 0, msg_type_rank_partial_fp32, p4);
        w.send(2, 0, msg_type_rank_partial_fp32, p4);
        w.send(0, 1, msg_type_result_bf16, p2);
        w.send(0, 2, msg_type_result_bf16, p2);
        w.print("naive_fp32_gather_bcast_bf16");
    }
    {
        WireModel w;
        w.send(1, 0, msg_type_rank_partial_fp32, p4);
        w.send(2, 0, msg_type_rank_partial_fp32, p4);
        w.send(0, 1, msg_type_result_fp32, p4);
        w.send(0, 2, msg_type_result_fp32, p4);
        w.print("naive_fp32_gather_bcast_fp32");
    }
    {
        WireModel w;
        for (int s = 0; s < 3; ++s)
            for (int d = 0; d < 3; ++d)
                if (s != d) w.send(s, d, msg_type_rank_partial_bf16, p2);
        w.print("naive_bf16_all2all");
    }
    {
        WireModel w;
        for (int step = 0; step < 4; ++step)
            for (int r = 0; r < 3; ++r) w.send(r, (r + 1) % 3, msg_type_ring_bf16, chunk2);
        w.print("naive_bf16_ring");
    }
    {
        WireModel w;
        w.send(1, 0, msg_type_rank_partial_bf16, p2);
        w.send(2, 0, msg_type_rank_partial_bf16, p2);
        w.send(0, 1, msg_type_result_bf16, p2);
        w.send(0, 2, msg_type_result_bf16, p2);
        w.print("naive_bf16_gather_bcast");
    }
    {
        WireModel w;
        w.send(1, 0, msg_type_terms_fp32, static_cast<size_t>(kSplit[1]) * p4);
        w.send(2, 0, msg_type_terms_fp32, static_cast<size_t>(kSplit[2]) * p4);
        w.print("central_terms_fp32_owner_only");
        w.send(0, 1, msg_type_result_bf16, p2);
        w.send(0, 2, msg_type_result_bf16, p2);
        w.print("central_terms_fp32_then_bf16_bcast");
    }
}

[[maybe_unused]] static void test_witnesses() {
    // W1: minimal FP32-partial-combine counterexample.
    const Grid g1 = make_grid_fp32_three_group();
    const float* t1 = g1.row_ptr(0);
    require(bits(t1[0]) == 0x3F808000u, "W1 term g0 = 1+2^-8");
    require(bits(t1[76]) == 0x33800000u, "W1 term g76 = 2^-24");
    require(bits(t1[82]) == 0x33800000u, "W1 term g82 = 2^-24");
    require(canonical_wave(t1) == 0x3F808000u, "W1 canonical wave = a");
    require(canonical_seq(t1) == 0x3F808000u, "W1 canonical seq = a");
    uint32_t y[3];
    rank_partials_row(t1, y);
    require(y[0] == 0x3F808000u && y[1] == 0x34000000u && y[2] == 0x00000000u,
            "W1 rank partials");
    for (int ord = 0; ord < 3; ++ord) {
        require(combine_fp32(y, ord) == 0x3F808001u, "W1 rank FP32 sum = a+ulp");
        require(combine_bf16(y, ord) == 0x3F80u, "W1 BF16-partial sum equals canonical BF16");
    }
    require(bf16_from_f32_bits(canonical_wave(t1)) == 0x3F80u, "W1 canonical BF16");
    require(bf16_from_f32_bits(0x3F808001u) == 0x3F81u, "W1 FP32-sum BF16 differs");
    print_certificate(g1, "W1_fp32_3group");

    // W2: minimal BF16-boundary counterexample (two active groups).
    const Grid g2 = make_grid_bf16_two_group();
    const float* t2 = g2.row_ptr(0);
    require(bits(t2[0]) == 0x3F808000u, "W2 term g0 = 1+2^-8");
    require(bits(t2[76]) == 0x3B800000u, "W2 term g76 = 2^-8");
    require(canonical_wave(t2) == 0x3F810000u, "W2 canonical wave = 1+2^-7");
    require(canonical_seq(t2) == 0x3F810000u, "W2 canonical seq = 1+2^-7");
    rank_partials_row(t2, y);
    require(y[0] == 0x3F808000u && y[1] == 0x3B800000u && y[2] == 0u, "W2 rank partials");
    for (int ord = 0; ord < 3; ++ord) {
        require(combine_fp32(y, ord) == 0x3F810000u, "W2 FP32 sum matches canonical");
        require(combine_bf16(y, ord) == 0x3F80u, "W2 BF16-partial sum differs");
    }
    require(bf16_from_f32_bits(canonical_wave(t2)) == 0x3F81u, "W2 canonical BF16");
    print_certificate(g2, "W2_bf16_2group");

    // W3: all three ranks active. Wave and sequential canonical schedules
    // themselves disagree; rank left fold matches sequential and differs wave.
    const Grid g3 = make_grid_all_three_ranks();
    const float* t3 = g3.row_ptr(0);
    require(canonical_wave(t3) == 0x3F808001u, "W3 canonical wave");
    require(canonical_seq(t3) == 0x3F808000u, "W3 canonical seq");
    rank_partials_row(t3, y);
    require(y[0] == 0x3F808000u && y[1] == 0x33800000u && y[2] == 0x33800000u,
            "W3 rank partials");
    require(combine_fp32(y, 0) == 0x3F808000u, "W3 rank order 01+2");
    require(combine_fp32(y, 1) == 0x3F808000u, "W3 rank order 02+1");
    require(combine_fp32(y, 2) == 0x3F808001u, "W3 rank order 12+0");
    for (int ord = 0; ord < 3; ++ord) {
        require(combine_bf16(y, ord) == 0x3F80u, "W3 BF16 partial sum");
    }
    require(bf16_from_f32_bits(canonical_wave(t3)) == 0x3F81u, "W3 canonical wave BF16");
    require(bf16_from_f32_bits(canonical_seq(t3)) == 0x3F80u, "W3 canonical seq BF16");
    print_certificate(g3, "W3_all3_ranks");

    // Exact chain protocols preserve their respective canonical schedules.
    check_chain_exact(g1, false, "W1 ordered seq chain exact");
    check_chain_exact(g1, true, "W1 ordered wave chain exact");
    check_chain_exact(g2, false, "W2 ordered seq chain exact");
    check_chain_exact(g2, true, "W2 ordered wave chain exact");
    check_chain_exact(g3, false, "W3 ordered seq chain exact");
    check_chain_exact(g3, true, "W3 ordered wave chain exact");

    // Wire cost of the two exact chains from actual simulated message points.
    {
        WireModel w;
        const ChainResult r = ordered_seq_chain(g1, &w);
        (void)r;
        w.print("ordered_seq_chain_fp32_to_bf16");
        require(w.payload_total() == 2 * static_cast<size_t>(kN) * 4 + 2 * static_cast<size_t>(kN) * 2,
                "seq chain payload");
    }
    {
        WireModel w;
        const ChainResult r = ordered_wave_chain(g1, &w);
        (void)r;
        w.print("ordered_wave_chain_fp32_to_bf16");
        require(w.payload_total() == 2 * 8 * static_cast<size_t>(kN) * 4 +
                                         2 * static_cast<size_t>(kN) * 2,
                "wave chain payload");
    }
    wire_recipes();
}

[[maybe_unused]] static void test_equality_controls() {
    // Zero, one active group, and two active groups are tree-independent in
    // the FP32-partial-combine model.
    float zero[kG] = {};
    require(canonical_wave(zero) == 0u && canonical_seq(zero) == 0u, "zero canonical");
    uint32_t y[3];
    rank_partials_row(zero, y);
    for (int ord = 0; ord < 3; ++ord) require(combine_fp32(y, ord) == 0u, "zero rank");

    const std::array<std::pair<GroupInput, uint32_t>, 6> vals = {{
        {group_term_a(), 0x3F808000u},
        {group_term_b24(), 0x33800000u},
        {group_term_b8(), 0x3B800000u},
        {GroupInput{}, 0x00000000u},
        {[] {
             GroupInput g;
             set_x(g, 0, 0x3F800000u);
             set_nibble(g, 0, 2);
             g.mask = 1;
             g.ws_scale = 127;
             return g;
         }(), 0x3F800000u},
        {[] {
             GroupInput g;
             set_x(g, 0, 0x40000000u);
             set_nibble(g, 0, 2);
             g.mask = 1;
             g.ws_scale = 127;
             return g;
         }(), 0x40000000u}
    }};

    // Single active group anywhere in every rank.
    for (const auto& v : vals) {
        for (int pos : {0, 2, 74, 75, 76, 80, 82, 149, 150, 156, 223}) {
            float t[kG] = {};
            t[pos] = from_bits(v.second);
            const uint32_t rw = canonical_wave(t);
            const uint32_t rs = canonical_seq(t);
            rank_partials_row(t, y);
            // A single nonzero term can be +0 (skipped case) or t; +0 is
            // neutral. For nonzero finite t all trees give t.
            if (v.second != 0u) {
                require(rw == v.second && rs == v.second, "one-term canonical");
                for (int ord = 0; ord < 3; ++ord)
                    require(combine_fp32(y, ord) == v.second, "one-term rank");
            } else {
                require(rw == 0u && rs == 0u, "one-zero canonical");
            }
        }
    }

    // Exhaustive bounded two-term placements over representative positions
    // and four reachable term pairs.
    const std::vector<int> positions = {
        0, 1, 2, 3, 4, 5, 6, 7, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
        148, 149, 150, 151, 156, 157, 220, 221, 222, 223};
    const std::array<std::pair<uint32_t, uint32_t>, 4> pairs = {{
        {0x3F808000u, 0x33800000u},
        {0x3B800000u, 0x3B800000u},
        {0x3F800000u, 0xBF800000u},
        {0x40000000u, 0x3F000000u},
    }};
    int pair_cases = 0;
    for (const auto& pr : pairs) {
        for (int p1 : positions) {
            for (int p2 : positions) {
                if (p1 == p2) continue;
                float t[kG] = {};
                t[p1] = from_bits(pr.first);
                t[p2] = from_bits(pr.second);
                const uint32_t rw = canonical_wave(t);
                const uint32_t rs = canonical_seq(t);
                rank_partials_row(t, y);
                require(rw == rs, "two-term wave==seq");
                for (int ord = 0; ord < 3; ++ord)
                    require(combine_fp32(y, ord) == rw, "two-term rank==canonical");
                ++pair_cases;
            }
        }
    }
    if (g_print)
        std::printf("EQUALITY cases zero=1 one_group=66 two_group_pairs=%d "
                    "fp32_partial_tree_independent_under_3_terms\n", pair_cases);

    // Local-reset wave indexing vs global-offset lane indexing on the witness
    // and random grids.
    for (int ri = 0; ri < 2; ++ri) {
        const Grid g = ri == 0 ? make_grid_all_three_ranks() : random_grid(0xD176u, 2);
        for (int r = 0; r < (ri == 0 ? 1 : 2); ++r) {
            const float* t = g.row_ptr(r);
            for (int rank = 0; rank < kRanks; ++rank) {
                require(rank_partial(t, kOffset[rank], kSplit[rank], false) ==
                        rank_partial(t, kOffset[rank], kSplit[rank], true),
                        "local-reset vs offset-aware rank partial");
            }
        }
    }

    // Native dead weight code -0 preserves -0 after a live tiny negative
    // product underflows; zero-filling that dead code turns -0 into +0.
    // Sparse skip and dense native both execute the dead column here because
    // preserve_zero is true and must agree bitwise.
    GroupInput sz;
    sz.bytes.fill(0x88);  // native -0 weight code on every dead column
    for (int q = 0; q < 4; ++q) {
        const int j = 2 * q;
        set_x(sz, j, 0x80000001u);  // -2^-149, minimum negative subnormal
        sz.mask |= (1u << j);
        set_nibble(sz, j, 1);       // +0.5: -2^-150 ties to -0 in FMA
        set_nibble(sz, j + 1, 8);   // native -0 weight on dead column
    }
    sz.ws_scale = 127;
    GroupInput zf = sz;
    for (int j = 0; j < 32; ++j)
        if (((sz.mask >> j) & 1u) == 0) set_nibble(zf, j, 0);
    const float sz_native_dense = compute_term(sz, false);
    const float sz_native_sparse = compute_term(sz, true);
    const float sz_zerofill = compute_term(zf, false);
    require(sz_native_dense == 0.0f && bits(sz_native_dense) == 0x80000000u,
            "signed-zero native dense term = -0");
    require(sz_native_sparse == 0.0f && bits(sz_native_sparse) == 0x80000000u,
            "signed-zero native sparse term = -0");
    require(sz_zerofill == 0.0f && bits(sz_zerofill) == 0x00000000u,
            "signed-zero zero-filled dead codes = +0");
    if (g_print)
        std::printf("SIGNED_ZERO_WITNESS native_dense=%08x native_sparse=%08x zero_fill=%08x\n",
                    bits(sz_native_dense), bits(sz_native_sparse), bits(sz_zerofill));
}

[[maybe_unused]] static void test_random_order_and_chains() {
    int rows = 0;
    int mismatch_wave_fp32sum = 0;
    int mismatch_seq_fp32sum = 0;
    int mismatch_wave_bf16part = 0;
    int mismatch_seq_bf16part = 0;
    for (int trial = 0; trial < 32; ++trial) {
        const Grid g = random_grid(0xA139D176u + static_cast<uint32_t>(trial) * 97u, 2);
        const auto ref_wave = canonical_rows(g, true);
        const auto ref_seq = canonical_rows(g, false);
        for (int r = 0; r < 2; ++r) {
            ++rows;
            const float* t = g.row_ptr(r);
            uint32_t y[3];
            rank_partials_row(t, y);
            const uint32_t rw = ref_wave[r];
            const uint32_t rs = ref_seq[r];
            const uint32_t rank0 = combine_fp32(y, 0);
            if (rank0 != rw) ++mismatch_wave_fp32sum;
            if (rank0 != rs) ++mismatch_seq_fp32sum;
            const uint16_t bf_rank = combine_bf16(y, 0);
            if (bf_rank != bf16_from_f32_bits(rw)) ++mismatch_wave_bf16part;
            if (bf_rank != bf16_from_f32_bits(rs)) ++mismatch_seq_bf16part;
        }
        // Ordered chains preserve full FP32 and final BF16 for every row.
        const ChainResult seq = ordered_seq_chain(g, nullptr);
        const ChainResult wave = ordered_wave_chain(g, nullptr);
        for (int r = 0; r < kN; ++r) {
            require(seq.final_fp32[r] == ref_seq[r], "random ordered seq fp32");
            require(seq.final_bf16[r] == bf16_from_f32_bits(ref_seq[r]), "random ordered seq bf16");
            require(wave.final_fp32[r] == ref_wave[r], "random ordered wave fp32");
            require(wave.final_bf16[r] == bf16_from_f32_bits(ref_wave[r]), "random ordered wave bf16");
        }
    }
    if (g_print)
        std::printf("RANDOM trials=32 active_rows=%d fp32_sum_mismatch_vs_wave=%d vs_seq=%d "
                    "bf16_part_mismatch_vs_wave=%d vs_seq=%d\n",
                    rows, mismatch_wave_fp32sum, mismatch_seq_fp32sum,
                    mismatch_wave_bf16part, mismatch_seq_bf16part);
    require(mismatch_wave_fp32sum > 0 && mismatch_seq_fp32sum > 0,
            "random packings show FP32 rank-sum mismatch");
}

[[maybe_unused]] static void print_vector_json() {
    const Grid g1 = make_grid_fp32_three_group();
    const Grid g2 = make_grid_bf16_two_group();
    const Grid g3 = make_grid_all_three_ranks();
    const float* t1 = g1.row_ptr(0);
    const float* t2 = g2.row_ptr(0);
    const float* t3 = g3.row_ptr(0);
    uint32_t y1[3], y2[3], y3[3];
    rank_partials_row(t1, y1);
    rank_partials_row(t2, y2);
    rank_partials_row(t3, y3);
    std::printf("{\n");
    std::printf("  \"name\": \"d176_routed_w2_split_gate_vector\",\n");
    std::printf("  \"dimensions\": {\"N\": 1536, \"K\": 7168, \"group_size\": 32, "
                "\"G\": 224, \"split\": [75,75,74], \"offsets\": [0,75,150]},\n");
    std::printf("  \"defaults\": {\"inactive_codes\": \"0x00\", \"inactive_x_bits\": \"0x00000000\", "
                "\"inactive_ws_scale\": 127, \"inactive_asc_bits\": \"0x3f800000\", \"inactive_mask\": 0},\n");
    std::printf("  \"group_recipes\": {\n");
    std::printf("    \"A_1_plus_2m8\": {\"mask\": \"0x00000015\", \"ws_scale\": 127, "
                "\"asc_bits\": \"0x3f800000\", \"packed_bytes_hex\": \"02010100000000000000000000000000\", "
                "\"x_overrides\": {\"0\":\"0x3f800000\", \"2\":\"0x3b800000\", \"4\":\"0x3b800000\"}, "
                "\"term_bits\": \"0x3f808000\"},\n");
    std::printf("    \"B_2m24\": {\"mask\": \"0x00000001\", \"ws_scale\": 104, "
                "\"asc_bits\": \"0x3f800000\", \"packed_bytes_hex\": \"01000000000000000000000000000000\", "
                "\"x_overrides\": {\"0\":\"0x3f800000\"}, \"term_bits\": \"0x33800000\"},\n");
    std::printf("    \"C_2m8\": {\"mask\": \"0x00000001\", \"ws_scale\": 120, "
                "\"asc_bits\": \"0x3f800000\", \"packed_bytes_hex\": \"01000000000000000000000000000000\", "
                "\"x_overrides\": {\"0\":\"0x3f800000\"}, \"term_bits\": \"0x3b800000\"}\n");
    std::printf("  },\n");
    std::printf("  \"vectors\": {\n");
    std::printf("    \"W1_fp32_three_group\": {\n");
    std::printf("      \"output_row\": 0, \"active_groups\": {\"0\":\"A_1_plus_2m8\", \"76\":\"B_2m24\", \"82\":\"B_2m24\"},\n");
    std::printf("      \"term_bits\": {\"0\":\"0x%08x\", \"76\":\"0x%08x\", \"82\":\"0x%08x\"},\n",
                bits(t1[0]), bits(t1[76]), bits(t1[82]));
    std::printf("      \"canonical_wave_fp32\": \"0x%08x\", \"canonical_seq_fp32\": \"0x%08x\",\n",
                canonical_wave(t1), canonical_seq(t1));
    std::printf("      \"rank_partial_fp32\": [\"0x%08x\",\"0x%08x\",\"0x%08x\"],\n",
                y1[0], y1[1], y1[2]);
    std::printf("      \"rank_sum_fp32_order_012\": \"0x%08x\", \"rank_sum_fp32_order_021\": \"0x%08x\", "
                "\"rank_sum_fp32_order_120\": \"0x%08x\",\n",
                combine_fp32(y1, 0), combine_fp32(y1, 1), combine_fp32(y1, 2));
    std::printf("      \"bf16_canonical_from_fp32\": \"0x%04x\", \"bf16_rank_fp32sum\": \"0x%04x\", "
                "\"bf16_rank_bf16partials\": \"0x%04x\",\n",
                bf16_from_f32_bits(canonical_wave(t1)), bf16_from_f32_bits(combine_fp32(y1, 0)),
                combine_bf16(y1, 0));
    std::printf("      \"expected\": {\"fp32_rank_sum_differs\": true, \"bf16_fp32sum_differs\": true, "
                "\"bf16_partial_sum_equals_canonical\": true}\n");
    std::printf("    },\n");
    std::printf("    \"W2_bf16_two_group\": {\n");
    std::printf("      \"output_row\": 0, \"active_groups\": {\"0\":\"A_1_plus_2m8\", \"76\":\"C_2m8\"},\n");
    std::printf("      \"term_bits\": {\"0\":\"0x%08x\", \"76\":\"0x%08x\"},\n",
                bits(t2[0]), bits(t2[76]));
    std::printf("      \"canonical_wave_fp32\": \"0x%08x\", \"canonical_seq_fp32\": \"0x%08x\",\n",
                canonical_wave(t2), canonical_seq(t2));
    std::printf("      \"rank_partial_fp32\": [\"0x%08x\",\"0x%08x\",\"0x%08x\"],\n",
                y2[0], y2[1], y2[2]);
    std::printf("      \"rank_sum_fp32_order_012\": \"0x%08x\",\n", combine_fp32(y2, 0));
    std::printf("      \"bf16_canonical_from_fp32\": \"0x%04x\", \"bf16_rank_bf16partials\": \"0x%04x\",\n",
                bf16_from_f32_bits(canonical_wave(t2)), combine_bf16(y2, 0));
    std::printf("      \"expected\": {\"fp32_rank_sum_equals_canonical\": true, "
                "\"bf16_partial_sum_differs\": true}\n");
    std::printf("    },\n");
    std::printf("    \"W3_all_three_ranks\": {\n");
    std::printf("      \"output_row\": 0, \"active_groups\": {\"2\":\"A_1_plus_2m8\", \"80\":\"B_2m24\", \"156\":\"B_2m24\"},\n");
    std::printf("      \"term_bits\": {\"2\":\"0x%08x\", \"80\":\"0x%08x\", \"156\":\"0x%08x\"},\n",
                bits(t3[2]), bits(t3[80]), bits(t3[156]));
    std::printf("      \"canonical_wave_fp32\": \"0x%08x\", \"canonical_seq_fp32\": \"0x%08x\",\n",
                canonical_wave(t3), canonical_seq(t3));
    std::printf("      \"rank_partial_fp32\": [\"0x%08x\",\"0x%08x\",\"0x%08x\"],\n",
                y3[0], y3[1], y3[2]);
    std::printf("      \"rank_sum_fp32_order_012\": \"0x%08x\", \"rank_sum_fp32_order_021\": \"0x%08x\", "
                "\"rank_sum_fp32_order_120\": \"0x%08x\",\n",
                combine_fp32(y3, 0), combine_fp32(y3, 1), combine_fp32(y3, 2));
    std::printf("      \"bf16_canonical_wave\": \"0x%04x\", \"bf16_canonical_seq\": \"0x%04x\", "
                "\"bf16_rank_bf16partials\": \"0x%04x\",\n",
                bf16_from_f32_bits(canonical_wave(t3)), bf16_from_f32_bits(canonical_seq(t3)),
                combine_bf16(y3, 0));
    std::printf("      \"expected\": {\"canonical_wave_differs_from_seq\": true, "
                "\"rank_order_012_matches_seq_not_wave\": true, \"rank_order_120_matches_wave\": true}\n");
    std::printf("    }\n");
    std::printf("  },\n");
    std::printf("  \"mutations\": [\n");
    std::printf("    {\"id\":1, \"change\":\"rank1 pre-sums its own groups instead of continuing the ordered accumulator\", "
                "\"caught_by\":\"W1 ordered_seq_chain vs canonical_seq\"},\n");
    std::printf("    {\"id\":2, \"change\":\"collapse 8-lane state to one rank partial at rank boundary\", "
                "\"caught_by\":\"W1 ordered_wave_chain vs canonical_wave\"},\n");
    std::printf("    {\"id\":3, \"change\":\"skip BF16 rounding at rank boundary and sum partials in FP32\", "
                "\"caught_by\":\"W2 bf16_partial_sum_differs expectation\"}\n");
    std::printf("  ]\n");
    std::printf("}\n");
}

#if MUTATION != 0
static int run_mutation() {
#if MUTATION == 1
    const Grid g = make_grid_fp32_three_group();
    const ChainResult r = ordered_seq_chain(g, nullptr);
    const uint32_t ref = canonical_seq(g.row_ptr(0));
    if (r.final_fp32[0] != ref) {
        std::printf("MUTATION 1 CAUGHT ordered_seq_chain row0=%08x canonical_seq=%08x\n",
                    r.final_fp32[0], ref);
        return 0;
    }
    std::printf("MUTATION 1 NOT CAUGHT\n");
    return 1;
#elif MUTATION == 2
    const Grid g = make_grid_fp32_three_group();
    const ChainResult r = ordered_wave_chain(g, nullptr);
    const uint32_t ref = canonical_wave(g.row_ptr(0));
    if (r.final_fp32[0] != ref) {
        std::printf("MUTATION 2 CAUGHT ordered_wave_chain row0=%08x canonical_wave=%08x\n",
                    r.final_fp32[0], ref);
        return 0;
    }
    std::printf("MUTATION 2 NOT CAUGHT\n");
    return 1;
#elif MUTATION == 3
    const Grid g = make_grid_bf16_two_group();
    uint32_t y[3];
    rank_partials_row(g.row_ptr(0), y);
    const uint16_t got = combine_bf16(y, 0);
    const uint16_t ref = bf16_from_f32_bits(canonical_wave(g.row_ptr(0)));
    if (got == ref) {
        std::printf("MUTATION 3 CAUGHT bf16_partial_equals=%04x canonical=%04x\n", got, ref);
        return 0;
    }
    std::printf("MUTATION 3 NOT CAUGHT got=%04x ref=%04x\n", got, ref);
    return 1;
#else
    return 0;
#endif
}
#endif

static bool fp32_env_ok() {
    if (std::fegetround() != FE_TONEAREST) return false;
    const volatile float tiny = from_bits(0x00400000u);  // 2^-127 subnormal
    return tiny > 0.0f;
}

}  // namespace

int main(int argc, char** argv) {
    if (std::fesetround(FE_TONEAREST) != 0) {
        std::fprintf(stderr, "FAIL fesetround\n");
        return 1;
    }
    if (!fp32_env_ok()) {
        std::fprintf(stderr, "FAIL binary32 RNE/denormal environment\n");
        return 1;
    }
#if MUTATION != 0
    (void)argc;
    (void)argv;
    return run_mutation();
#else
    if (argc > 1 && std::strcmp(argv[1], "--emit-vector") == 0) {
        g_print = false;
        test_witnesses();
        g_print = true;
        if (g_failures != 0) return 1;
        print_vector_json();
        return 0;
    }
    std::printf("ENV binary32 RNE denormals=on\n");
    test_witnesses();
    test_equality_controls();
    test_random_order_and_chains();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILURES=%d\n", g_failures);
        return 1;
    }
    std::printf("PASS all d176 checks\n");
    return 0;
#endif
}
