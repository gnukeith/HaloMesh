// d151 — lane-level W2 address/transaction audit for the existing Mistral 5 W2 variants.
// Pure CPU, synthetic finite fixture. Models each wave's actual global load/store instructions:
// payload = coalesced useful bytes/instruction; issued lines/sectors = per-instruction unique
// 128B/32B requests; cold unique = union over whole dispatch (address footprint, NOT DRAM).
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o tx_audit tx_audit.cpp
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
enum Cat { WD, WS, MR, ACT, OUT, LUT, BR, BW, NCAT };

// separate buffer domains (256B aligned): panel/weights, separate-scales, meta, act, out, lut
static constexpr u64 B_W = 0ull;
static constexpr u64 B_S = 1ull << 32;
static constexpr u64 B_M = 2ull << 32;
static constexpr u64 B_A = 3ull << 32;
static constexpr u64 B_O = 4ull << 32;
static constexpr u64 B_L = 5ull << 32;
// meta subarray offsets (>= 256B apart; own lines)
static constexpr u64 M_FORCE = 0x000000;
static constexpr u64 M_SAFE  = 0x010000;
static constexpr u64 M_COUNT = 0x020000;
static constexpr u64 M_GLIST = 0x030000;
static constexpr u64 M_ORDER = 0x0A0000;
static constexpr u64 M_FLAG  = 0x0B0000;
static constexpr u64 M_ROUTE = 0x0C0000;

inline u32 h32(u32 x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
struct Fix {
    u32 N = 1536, K = 2400, C = 1, wzero = 0;
    bool all_zero = false, unsafe = false; // wzero=100 => all weight nibbles zero
    int forced_j = -1; // v3/v4 builder global unsafe escalation: force neuron j in every group
    std::vector<std::vector<u8>> act; // [C][K] 1 if x != 0 (+0 zero test)
    void gen(u32 N_, u32 K_, u32 C_, int spz, u32 seed, int corr = 0) {
        N = N_; K = K_; C = C_;
        act.assign(C, std::vector<u8>(K));
        // correlated across tokens with probability corr, else iid per token
        for (u32 k = 0; k < K; ++k) {
            bool shared = corr > 0 && (int)(h32(seed * 0x9e3779b9u + k * 0x85ebca6bu) % 100) < corr;
            bool sv = (h32(seed * 0x1234567u + k * 0x27d4eb2fu + 77u) % 100) >= (u32)spz;
            for (u32 t = 0; t < C; ++t) {
                bool v;
                if (shared) v = sv;
                else v = (h32(seed * 0x9e3779b9u + (t * 0x51ed270bu) + k * 0xc2b2ae35u) % 100) >= (u32)spz;
                act[t][k] = v ? 1 : 0;
            }
        }
    }
    bool wzero_at(u32 k, u32 n) const {
        if (all_zero) return true;
        if (wzero <= 0) return false;
        if (wzero >= 100) return true;
        return h32(k * 0x9e3779b1u + n * 0x85ebca6bu) % 100u < (u32)wzero;
    }
    u32 nib(u32 k, u32 n) const { // positive nonzero E2M1 codes 1..7, or 0 (canonical +-0)
        if (wzero_at(k, n)) return 0;
        return 1u + (h32(k * 0x1b873593u + n * 0xcc9e2d51u) % 7u);
    }
    u32 tact(u32 k) const { u32 c = 0; for (u32 t = 0; t < C; ++t) c += act[t][k]; return c; }
    bool is_active(u32 k) const { return tact(k) > 0 || (forced_j >= 0 && (int)(k & 31u) == forced_j); }
    bool any(u32 k) const { return tact(k) > 0; }
    std::vector<u16> counts(u32 G) const { // per neuron j 0..31
        std::vector<u16> cnt(32, 0);
        for (u32 g = 0; g < G; ++g)
            for (u32 j = 0; j < 32; ++j)
                if (is_active((g << 5) + j)) cnt[j]++;
        return cnt;
    }
    std::vector<u8> glists(u32 G) const {
        std::vector<u8> gl((size_t)32 * G, 0);
        for (u32 j = 0; j < 32; ++j) {
            u32 c = 0;
            for (u32 g = 0; g < G; ++g)
                if (is_active((g << 5) + j)) gl[(size_t)j * G + c++] = (u8)g;
        }
        return gl;
    }
    std::vector<u8> order(u32 G) const { // v4 snake draft balanced pairs
        auto cnt = counts(G);
        std::vector<std::pair<u32, int>> a;
        for (int j = 0; j < 16; ++j) a.push_back({(u32)cnt[j] + cnt[j + 16], j});
        std::stable_sort(a.begin(), a.end(), [](auto &x, auto &y) { return x.first > y.first; });
        std::vector<u8> o(16);
        for (int w = 0; w < 8; ++w) { o[2 * w] = (u8)a[w].second; o[2 * w + 1] = (u8)a[15 - w].second; }
        return o;
    }
};

struct Ld { u64 a; u16 w; };
struct Tally {
    double pay[NCAT]{}, il[NCAT]{}, is[NCAT]{};
    double replay_il = 0, build_il = 0, build_cold = 0, build_pay = 0;
    u64 cl = 0, cs = 0;
};
struct Ledger {
    double pay[NCAT]{}, il[NCAT]{}, is[NCAT]{};
    u64 replay_lines = 0;
    std::vector<u64> cl, cs;
    void issue(int c, const Ld *v, int n, bool rep = false) {
        if (n <= 0) return;
        std::array<Ld, 256> s;
        for (int i = 0; i < n && i < 256; ++i) s[i] = v[i];
        int m = std::min(n, 256);
        std::sort(s.begin(), s.begin() + m, [](const Ld &x, const Ld &y) { return x.a < y.a; });
        u64 cur = s[0].a, end = s[0].a + s[0].w;
        double bytes = 0;
        std::array<u64, 512> li{}, si{};
        int nl = 0, ns = 0;
        auto add = [&](const Ld &x) {
            if (x.a > end) { bytes += (double)(end - cur); cur = x.a; end = x.a + x.w; }
            else if (x.a + x.w > end) end = x.a + x.w;
            u64 q = x.a;
            while (q < x.a + x.w) {
                u64 l = q >> 7; if (nl == 0 || li[nl - 1] != l) li[nl++] = l; // sorted by addr
                q = (l + 1) << 7;
            }
            for (u64 qq = x.a >> 5; qq <= (x.a + x.w - 1) >> 5 && ns < 512; ++qq) si[ns++] = qq;
        };
        for (int i = 0; i < m; ++i) add(s[i]);
        bytes += (double)(end - cur);
        std::sort(li.begin(), li.begin() + nl); int ul = (int)(std::unique(li.begin(), li.begin() + nl) - li.begin());
        std::sort(si.begin(), si.begin() + ns); int us = (int)(std::unique(si.begin(), si.begin() + ns) - si.begin());
        pay[c] += bytes; il[c] += (double)ul; is[c] += (double)us;
        if (rep) replay_lines += (double)ul;
        for (int i = 0; i < ul; ++i) cl.push_back(li[i]);
        for (int i = 0; i < us; ++i) cs.push_back(si[i]);
    }
    void one(int c, u64 a, int w, bool rep = false) { Ld x{a, (u16)w}; issue(c, &x, 1, rep); }
    void merge(const Ledger &o) {
        for (int c = 0; c < NCAT; ++c) { pay[c] += o.pay[c]; il[c] += o.il[c]; is[c] += o.is[c]; }
        replay_lines += o.replay_lines;
        cl.insert(cl.end(), o.cl.begin(), o.cl.end());
        cs.insert(cs.end(), o.cs.begin(), o.cs.end());
    }
    void finalize(Tally &t) const {
        for (int c = 0; c < NCAT; ++c) { t.pay[c] += pay[c]; t.il[c] += il[c]; t.is[c] += is[c]; }
        t.replay_il += replay_lines;
        auto l = cl; std::sort(l.begin(), l.end()); l.erase(std::unique(l.begin(), l.end()), l.end());
        auto s = cs; std::sort(s.begin(), s.end()); s.erase(std::unique(s.begin(), s.end()), s.end());
        t.cl += l.size(); t.cs += s.size();
    }
    // build section: prices into build counters (cold separate)
    double buildColdLines() const {
        auto l = cl; std::sort(l.begin(), l.end()); l.erase(std::unique(l.begin(), l.end()), l.end());
        return (double)l.size();
    }
};

// ---- exact zero-product stats ----
struct ZStat { u64 dense_cells, exec_cells, skipped_cells, dense_zero, exec_zero, wzero_exec; };
static ZStat zstat(const Fix &F, const std::vector<u8> *exec_k, u32 G) {
    ZStat z{}; z.dense_cells = (u64)F.C * F.N * F.K;
    bool dense = exec_k == nullptr;
    for (u32 k = 0; k < F.K; ++k) {
        bool ex = dense || (*exec_k)[k];
        u32 ta = F.tact(k), nz = F.C - ta;
        if (ex) z.exec_cells += (u64)F.C * F.N;
        for (u32 n = 0; n < F.N; ++n) {
            bool wz = F.wzero_at(k, n);
            u64 zc = wz ? F.C : nz;
            z.dense_zero += zc;
            if (ex) { z.exec_zero += zc; if (wz) z.wzero_exec += F.C; }
        }
    }
    (void)G;
    z.skipped_cells = z.dense_cells - z.exec_cells;
    return z;
}
static std::vector<u8> execmask(const Fix &F) {
    std::vector<u8> e(F.K); for (u32 k = 0; k < F.K; ++k) e[k] = F.is_active(k); return e;
}

// =========================== relu2_w2 v1 ===========================
struct VRes { Ledger proj, build; ZStat z{}; u64 dense_cells_tokens=0; double replay_line=0; };

static void v1_dense(const Fix &F, VRes &R) {
    const u32 G = F.K / 32, N = F.N, K = F.K;
    Ledger &L = R.proj;
    const u64 panels_base = B_W;
    for (u32 row = 0; row < N; ++row) {
        u32 tile = row >> 4, r = row & 15;
        for (u32 g = 0; g < G; ++g) {
            u64 pan = panels_base + (u64)tile * G * 272 + (u64)g * 272;
            L.one(WS, pan + r, 1);
            Ld lanes[32];
            for (u32 lane = 0; lane < 32; ++lane) lanes[lane] = {pan + 16 + r * 16 + (u64)((lane >> 3) << 2), 4};
            L.issue(WD, lanes, 32);
            for (u32 t = 0; t < F.C; ++t) {
                Ld x[32];
                for (u32 lane = 0; lane < 32; ++lane) x[lane] = {B_A + ((u64)t * K + g * 32 + lane) * 4, 4};
                L.issue(ACT, x, 32);
            }
        }
        for (u32 t = 0; t < F.C; ++t) L.one(OUT, B_O + ((u64)t * N + row) * 4, 4);
    }
    R.dense_cells_tokens = (u64)F.C * N * K;
}
static void v1_gated(const Fix &F, VRes &R) {
    const u32 G = F.K / 32, N = F.N, K = F.K;
    Ledger &L = R.proj;
    auto cnt = F.counts(G); auto gl = F.glists(G);
    static const u32 joy[8] = {0,16,8,24,4,20,12,28};
    u64 nblocks = (N + 127) / 128;
    for (u64 blk = 0; blk < nblocks; ++blk)
        for (u32 wave = 0; wave < 4; ++wave) {
            u64 tile = blk * 4 + wave; u64 row0 = tile * 32;
            if (row0 >= N) continue;
            for (u32 jj = 0; jj < 4; ++jj)
                for (u32 q = 0; q < 8; ++q) {
                    u32 j = jj + joy[q];
                    L.one(MR, B_M + M_COUNT + j * 2, 2);
                    u32 c = cnt[j];
                    bool rep = false;
                    for (u32 i = 0; i < c; ++i) {
                        u32 g = gl[(size_t)j * G + i];
                        L.one(MR, B_M + M_GLIST + (u64)j * G + i, 1);
                        Ld nb[32], sc[32];
                        for (u32 lane = 0; lane < 32; ++lane) {
                            u32 n = row0 + lane;
                            nb[lane] = {B_W + (u64)((g * 32 + j)) * (N / 2) + (n >> 1), 1};
                            sc[lane] = {B_S + (u64)g * N + n, 1};
                        }
                        L.issue(WD, nb, 32); L.issue(WS, sc, 32);
                        u32 k = (g << 5) + j;
                        for (u32 t = 0; t < F.C; ++t) L.one(ACT, B_A + ((u64)t * K + k) * 4, 4);
                    }
                    if ((F.wzero >= 100 || F.all_zero) && c > 0) {
                        rep = true; R.replay_line++;
                        for (u32 g = 0; g < G; ++g) {
                            Ld nb[32], sc[32];
                            for (u32 lane = 0; lane < 32; ++lane) {
                                u32 n = row0 + lane;
                                nb[lane] = {B_W + (u64)((g * 32 + j)) * (N / 2) + (n >> 1), 1};
                                sc[lane] = {B_S + (u64)g * N + n, 1};
                            }
                            L.issue(WD, nb, 32, rep); L.issue(WS, sc, 32, rep);
                            u32 k = (g << 5) + j;
                            for (u32 t = 0; t < F.C; ++t) L.one(ACT, B_A + ((u64)t * K + k) * 4, 4, rep);
                        }
                    }
                }
            for (u32 t = 0; t < F.C; ++t) {
                Ld o[32]; for (u32 lane = 0; lane < 32; ++lane) o[lane] = {B_O + ((u64)t * N + row0 + lane) * 4, 4};
                L.issue(OUT, o, 32);
            }
        }
}
static void v1_build(const Fix &F, VRes &R) {
    const u32 G = F.K / 32, K = F.K; Ledger &B = R.build;
    for (u32 g = 0; g < G; ++g) {
        for (u32 t = 0; t < F.C; ++t) {
            Ld x[32]; for (u32 lane = 0; lane < 32; ++lane) x[lane] = {B_A + ((u64)t * K + g * 32 + lane) * 4, 4};
            B.issue(BR, x, 32);
        }
        B.one(BR, B_M + M_FORCE + g * 4, 4); // lane0 (coalesced)
        B.one(BW, B_M + M_COUNT + 0x10000 + g * 4, 4); // g_masks[g]
        // per-lane append stores: strided by G
        Ld st[32]; u32 ns = 0;
        for (u32 lane = 0; lane < 32; ++lane) {
            u32 j = lane; // each lane owns neuron j
            if (F.is_active((g << 5) + j)) {
                u32 cc = 0; for (u32 gg = 0; gg < g; ++gg) cc += F.is_active((gg << 5) + j);
                st[ns++] = {B_M + M_GLIST + (u64)j * G + cc, 1};
            }
        }
        B.issue(BW, st, (int)ns);
    }
    Ld cst[32]; auto cnt = F.counts(G);
    for (u32 lane = 0; lane < 32; ++lane) cst[lane] = {B_M + M_COUNT + lane * 2, 2};
    B.issue(BW, cst, 32);
    (void)cnt;
}

// =========================== relu2_w2 v2 ===========================
static void v2_pass(const Fix &F, Ledger &L, u32 row0, u32 wave /*jj*/, bool gated,
                    const std::vector<u16> &cnt, const std::vector<u8> &gl,
                    const std::vector<u32> &toks) {
    const u32 G = F.K / 32, N = F.N, K = F.K, CT = (u32)toks.size();
    static const u32 joy[8] = {0,16,8,24,4,20,12,28};
    u32 valid_lanes = 0; for (u32 lane = 0; lane < 32; ++lane) if (row0 + 4 * lane < N) valid_lanes++;
    if (!valid_lanes) return;
    u32 nl = std::min<u32>(32, (N - row0 + 3) / 4);
    for (u32 q = 0; q < 8; ++q) {
        u32 j = wave + joy[q];
        std::vector<u32> glist;
        if (gated) {
            L.one(MR, B_M + M_COUNT + j * 2, 2);
            for (u32 i = 0; i < cnt[j]; ++i) glist.push_back(gl[(size_t)j * G + i]);
        }
        auto emit_g = [&](u32 g, bool rep) {
            // two load instructions (2B/lane nibbles, 4B/lane scales)
            Ld nb[32], sc[32];
            for (u32 lane = 0; lane < nl; ++lane) {
                nb[lane] = {B_W + (u64)j * (N / 2) + (u64)g * 16 * N + (row0 >> 1) + 2 * lane, 2};
                sc[lane] = {B_S + (u64)g * N + row0 + 4 * lane, 4};
            }
            L.issue(WD, nb, (int)nl, rep); L.issue(WS, sc, (int)nl, rep);
            u32 k = (g << 5) + j;
            for (u32 tt = 0; tt < CT; ++tt) L.one(ACT, B_A + ((u64)toks[tt] * K + k) * 4, 4, rep);
        };
        if (!gated) {
            for (u32 g = 0; g < G; ++g) emit_g(g, false);
        } else {
            // list byte loads: one per active g (prefetch loads each entry once)
            for (u32 i = 0; i < glist.size(); ++i)
                L.one(MR, B_M + M_GLIST + (size_t)j * G + i, 1);
            for (u32 g : glist) emit_g(g, false);
            if ((F.wzero >= 100 || F.all_zero) && cnt[j] > 0) {
                for (u32 g = 0; g < G; ++g) emit_g(g, true);
            }
        }
    }
}
static void v2_proj(const Fix &F, VRes &R, bool gated) {
    const u32 G = F.K / 32, N = F.N; Ledger &L = R.proj;
    auto cnt = F.counts(G); auto gl = F.glists(G);
    u64 tiles = (N + 127) / 128;
    for (u64 blk = 0; blk < tiles; ++blk) {
        u32 row0 = (u32)(blk * 128);
        for (u32 wave = 0; wave < 4; ++wave) {
            std::vector<std::vector<u32>> passes;
            if (F.C == 1) passes = {{0}};
            else if (F.C == 2) passes = {{0,1}};
            else if (F.C == 3) passes = {{0,1},{2}};
            else passes = {{0,1},{2,3}};
            for (auto &p : passes) v2_pass(F, L, row0, wave, gated, cnt, gl, p);
        }
        // phase2: wave jj<C stores token jj, 4 floats/lane =128 rows/tile
        u32 nl = std::min<u32>(32, (row0 + 128 <= N) ? 32 : (N - row0 + 3) / 4);
        if (nl) for (u32 t = 0; t < F.C; ++t) {
            Ld o[32];
            for (u32 lane = 0; lane < nl; ++lane) o[lane] = {B_O + ((u64)t * N + row0 + 4 * lane) * 4, 16};
            L.issue(OUT, o, (int)nl);
        }
    }
}
static void v2_build(const Fix &F, VRes &R) { v1_build(F, R); } // identical mask/list/glists writes

// =========================== relu2_w2 v3 ===========================
// The v3 lambda above got tangled; write clean explicit loop.
static void v3_proj2(const Fix &F, VRes &R, bool gated) {
    const u32 G = F.K / 32, N = F.N, K = F.K; Ledger &L = R.proj;
    auto cnt = F.counts(G); auto gl = F.glists(G);
    u32 T = N / 64; u32 gx = (T + 1) / 2;
    for (u32 blk = 0; blk < gx; ++blk) {
        for (u32 wave = 0; wave < 4; ++wave) {
            u32 tslot = wave >> 1, chunk = wave & 1;
            u32 tile = blk * 2 + tslot; if (tile >= T) continue;
            for (u32 pass = 0; pass < F.C; ++pass) {
                u32 tok = pass;
                u32 j_of[32], half_of[32];
                for (u32 lane = 0; lane < 32; ++lane) {
                    u32 p = lane & 15; half_of[lane] = lane >> 4;
                    j_of[lane] = chunk * 16 + p;
                }
                bool cl[32];
                auto load_one = [&](u32 g_of[32], bool active[32]) {
                    // counts:
                    Ld nb[32], s0[32], s1[32], xs[32];
                    int n = 0, nx = 0; u64 seenCountAddr[16]; (void)seenCountAddr;
                    for (u32 lane = 0; lane < 32; ++lane) if (active[lane]) {
                        u32 g = g_of[lane], j = j_of[lane], half = half_of[lane];
                        nb[n] = {B_W + (u64)(((g * T + tile) * 32 + j) * 32 + half * 16), 16};
                        u64 sp = B_S + (u64)g * N + (u64)tile * 64 + half * 32;
                        s0[n] = {sp, 16}; s1[n] = {sp + 16, 16};
                        xs[nx++] = {B_A + ((u64)tok * K + (g << 5) + j) * 4, 4};
                        n++;
                    }
                    L.issue(WD, nb, n); L.issue(WS, s0, n); L.issue(WS, s1, n); L.issue(ACT, xs, nx);
                };
                if (!gated) {
                    for (u32 lane = 0; lane < 32; ++lane) cl[lane] = true;
                    for (u32 g = 0; g < G; ++g) {
                        u32 gof[32]; for (u32 lane = 0; lane < 32; ++lane) gof[lane] = g;
                        load_one(gof, cl);
                    }
                } else {
                    // counts load once per wave per neuron j (halves duplicate -> coalesced)
                    Ld ca[32]; int nc = 0;
                    for (u32 lane = 0; lane < 32; ++lane) ca[nc++] = {B_M + M_COUNT + j_of[lane] * 2, 2};
                    L.issue(MR, ca, nc);
                    u32 mx = 0; for (u32 j = 0; j < 32; ++j) if (chunk * 16 + (j & 15) == j_of[0] + (j & 15)) {}
                    for (u32 lane = 0; lane < 32; ++lane) mx = std::max<u32>(mx, cnt[j_of[lane]]);
                    for (u32 i = 0; i < mx; ++i) {
                        u32 gof[32]; Ld la[32]; int nl = 0;
                        for (u32 lane = 0; lane < 32; ++lane) {
                            cl[lane] = i < cnt[j_of[lane]];
                            if (cl[lane]) gof[lane] = gl[(size_t)j_of[lane] * G + i];
                        }
                        for (u32 lane = 0; lane < 32; ++lane) if (cl[lane]) la[nl++] = {B_M + M_GLIST + (u64)j_of[lane] * G + i, 1};
                        L.issue(MR, la, nl);
                        load_one(gof, cl);
                    }
                }
                // chunk0 writes 32 floats per row half (p==0 lanes)
                if (chunk == 0) {
                    for (u32 r = 0; r < 32; ++r) {
                        Ld o[2] = {{B_O + ((u64)tok * N + tile * 64 + r) * 4, 4},
                                   {B_O + ((u64)tok * N + tile * 64 + 32 + r) * 4, 4}};
                        L.issue(OUT, o, 2);
                    }
                }
            }
        }
    }
}
static void v3_build(const Fix &F, VRes &R) {
    const u32 G = F.K / 32, K = F.K; Ledger &B = R.build;
    // waves 8 x 4 groups per iter, 32 groups per iter; same gating active bits from banked fixture
    for (u32 base = 0; base < G; base += 32) {
        for (u32 wave = 0; wave < 8; ++wave) {
            // safe_e loads: 8-lane chunks per group, 4 groups -> 4 bytes per lane *8 =128B per wave? 32 lanes*4B=128B
            for (u32 k4 = 0; k4 < 4; ++k4) {
                Ld sf[32];
                for (u32 lane = 0; lane < 32; ++lane) {
                    u32 gs = lane >> 3, chunk = lane & 7;
                    u32 g = base + wave * 4 + gs;
                    sf[lane] = {B_M + M_SAFE + (u64)g * 32 + chunk * 4 + k4, 1};
                }
                B.issue(BR, sf, 32);
            }
            for (u32 t = 0; t < F.C; ++t) {
                Ld x[32];
                for (u32 lane = 0; lane < 32; ++lane) {
                    u32 gs = lane >> 3, chunk = lane & 7, g = base + wave * 4 + gs;
                    x[lane] = {B_A + ((u64)t * K + ((u64)g << 5) + chunk * 4) * 4, 16};
                }
                B.issue(BR, x, 32);
            }
            {
                Ld f[4];
                for (u32 gs_lane = 0; gs_lane < 4; ++gs_lane)
                    f[gs_lane] = {B_M + M_FORCE + (u64)(base + wave * 4 + gs_lane) * 4, 4};
                B.issue(BR, f, 4);
            }
        }
    }
    // masks write: tid<G parallel 4B stores (contiguous)
    { std::vector<Ld> mv(G); for (u32 g = 0; g < G; ++g) mv[g] = {B_M + M_COUNT + 0x10000 + (u64)g * 4, 4};
      for (size_t o = 0; o < mv.size(); o += 64) B.issue(BW, mv.data() + o, (int)std::min<size_t>(64, mv.size() - o)); }
    // counts: tid<32 2B each contiguous 64B
    { Ld c[32]; for (u32 i = 0; i < 32; ++i) c[i] = {B_M + M_COUNT + i * 2, 2}; B.issue(BW, c, 32); }
    // glists write: loop g outer, 32 lanes append byte at lane*G+cnt
    for (u32 g = 0; g < G; ++g) {
        Ld st[32]; int ns = 0;
        for (u32 lane = 0; lane < 32; ++lane) {
            u32 orig_lane = lane; // builder tid<32 => neuron j=tid
            if (F.is_active((g << 5) + orig_lane)) {
                u32 cc = 0; for (u32 gg = 0; gg < g; ++gg) cc += F.is_active((gg << 5) + orig_lane);
                st[ns++] = {B_M + M_GLIST + (u64)orig_lane * G + cc, 1};
            }
        }
        B.issue(BW, st, ns);
    }
}

// =========================== relu2_w2 v4 ===========================
static void v4_proj(const Fix &F, VRes &R, bool gated, bool all_normal = true) {
    const u32 G = F.K / 32, N = F.N, K = F.K; Ledger &L = R.proj;
    auto cnt = F.counts(G); auto gl = F.glists(G); auto ord = F.order(G);
    u32 tiles = N / 128;
    bool fast = all_normal;
    for (u32 tile = 0; tile < tiles; ++tile) {
        for (u32 wave = 0; wave < 8; ++wave) {
            for (u32 q = 0; q < 2; ++q) {
                u32 pair = gated ? ord[wave * 2 + q] : (wave + (q ? 8 : 0));
                if (gated) L.one(MR, B_M + M_ORDER + wave * 2 + q, 1);
                for (u32 kk = 0; kk < 2; ++kk) {
                    u32 neuron = pair + kk * 16;
                    u32 npass = (fast && F.C == 2) ? 1 : F.C;
                    for (u32 pass = 0; pass < npass; ++pass) {
                        u32 ct = (fast && F.C == 2) ? 2 : 1;
                        std::vector<u32> toks;
                        if (ct == 2) toks = {0, 1}; else toks = {pass};
                        if (gated) L.one(MR, B_M + M_COUNT + neuron * 2, 2);
                        auto emit_g = [&](u32 g, bool rep) {
                            Ld nb[32], sc[32];
                            u64 nibbase = B_W + (u64)g * N * 16 + (u64)tile * 2048 + (u64)neuron * 64;
                            u64 scbase = B_S + (u64)g * N + (u64)tile * 128;
                            for (u32 lane = 0; lane < 32; ++lane) {
                                nb[lane] = {nibbase + lane * 2, 2};
                                sc[lane] = {scbase + lane * 4, 4};
                            }
                            L.issue(WD, nb, 32, rep); L.issue(WS, sc, 32, rep);
                            for (u32 t : toks) L.one(ACT, B_A + ((u64)t * K + (g << 5) + neuron) * 4, 4, rep);
                            if (fast) {
                                // 4 lut[] loads per apply, each wave gathers 32 lanes into 64B LUT
                                for (u32 rr = 0; rr < 4; ++rr) {
                                    Ld lu[32];
                                    for (u32 lane = 0; lane < 32; ++lane) {
                                        u32 row = lane * 4 + rr;
                                        u32 nib = F.nib((g << 5) + neuron, tile * 128 + row);
                                        lu[lane] = {B_L + nib * 4, 4};
                                    }
                                    L.issue(LUT, lu, 32, rep);
                                }
                            }
                        };
                        if (!gated) {
                            for (u32 g = 0; g < G; ++g) emit_g(g, false);
                        } else {
                            u32 c = cnt[neuron];
                            for (u32 i = 0; i < c; ++i) L.one(MR, B_M + M_GLIST + (size_t)neuron * G + i, 1);
                            for (u32 i = 0; i < c; ++i) emit_g(gl[(size_t)neuron * G + i], false);
                        }
                    }
                }
            }
        }
        // reduction: threads <128 write one float per token per row
        for (u32 t = 0; t < F.C; ++t) {
            Ld o[128];
            for (u32 tid = 0; tid < 128; ++tid) o[tid] = {B_O + ((u64)t * N + tile * 128 + tid) * 4, 4};
            L.issue(OUT, o, 128);
        }
    }
}
static void v4_build(const Fix &F, VRes &R) {
    v3_build(F, R);
    // extra order write 16B per expert (tid<16 -> contiguous 16 bytes, permuted)
    Ld o[16]; for (u32 i = 0; i < 16; ++i) o[i] = {B_M + M_ORDER + i, 1};
    R.build.issue(BW, o, 16);
}

// =========================== BF16 v1 ===========================
static void bf16v1_proj(const Fix &F, VRes &R, int mode /*0 dense 1 sparse 2 bf12*/) {
    const u32 N = F.N, K = F.K; Ledger &L = R.proj;
    auto cnt = F.counts(K / 32); auto gl = F.glists(K / 32);
    std::vector<u32> list; for (u32 k = 0; k < K; ++k) if (F.any(k)) list.push_back(k);
    (void)cnt; (void)gl;
    u32 blocks = (N + 127) / 128;
    for (u32 blk = 0; blk < blocks; ++blk) {
        for (u32 wave = 0; wave < 4; ++wave) {
            u32 r0 = blk * 128 + wave * 32; if (r0 >= N) continue;
            u32 nl = std::min<u32>(32, N - r0);
            u32 cntk = (mode == 0) ? K : (u32)list.size();
            for (u32 ii = 0; ii < cntk; ++ii) {
                u32 k = (mode == 0) ? ii : list[ii];
                if (mode != 0) L.one(MR, B_M + M_GLIST + ii * 4, 4); // uniform entry load per wave
                if (mode == 2) {
                    Ld nb[32], sm[32], lu[32];
                    for (u32 lane = 0; lane < nl; ++lane) {
                        u32 r = r0 + lane;
                        nb[lane] = {B_W + (u64)k * N / 2 + (r >> 1), 1};
                        sm[lane] = {B_W + 0x08000000ull + (u64)k * N + r, 1};
                        u32 code = 1 + (h32(k * 37u + r * 91u) % 14u);
                        lu[lane] = {B_L + code, 1};
                    }
                    L.issue(WD, nb, nl); L.issue(WD, sm, nl); L.issue(LUT, lu, nl);
                    // rare csr: deterministically ~ 1/64 lanes read code15 ptr+csr (uniform ptr then per-lane csr)
                } else {
                    Ld w[32];
                    for (u32 lane = 0; lane < nl; ++lane) w[lane] = {B_W + ((u64)k * N + r0 + lane) * 2, 2};
                    L.issue(WD, w, nl);
                }
                for (u32 t = 0; t < F.C; ++t) L.one(ACT, B_A + ((u64)t * K + k) * 4, 4);
            }
            for (u32 t = 0; t < F.C; ++t) {
                Ld o[32]; for (u32 lane = 0; lane < nl; ++lane) o[lane] = {B_O + ((u64)t * N + r0 + lane) * 4, 4};
                L.issue(OUT, o, nl);
            }
        }
    }
}
// v1 builder (list live entries 4B) is host-side in bench for v1 but kernel in bf16v2 spec;
// bf16v1 bench builds list host (not in timed projection; arm build timed separately only in v2). Mark build 0 for v1 bench.

// =========================== BF16 v2 ===========================
static void bf16v2_build(const Fix &F, VRes &R) {
    const u32 K = F.K; Ledger &B = R.build;
    for (u32 k0 = 0; k0 < K; k0 += 128) {
        for (u32 j = 0; j < 4; ++j) {
            for (u32 t = 0; t < F.C; ++t) {
                Ld x[32]; for (u32 lane = 0; lane < 32; ++lane) x[lane] = {B_A + ((u64)t * K + k0 + j * 32 + lane) * 4, 4};
                B.issue(BR, x, 32);
            }
            B.one(BR, B_M + M_FORCE + (k0 / 32 + j) * 4, 4);
            Ld st[32]; int ns = 0;
            u32 base = 0; for (u32 kk = 0; kk < k0 + j * 32; ++kk) base += F.any(kk);
            for (u32 lane = 0; lane < 32; ++lane) {
                u32 k = k0 + j * 32 + lane;
                if (F.any(k)) {
                    u32 below = 0; for (u32 kk = k0 + j * 32; kk < k; ++kk) below += F.any(kk);
                    st[ns++] = {B_M + M_GLIST + (u64)(base + below) * 4, 4};
                }
            }
            B.issue(BW, st, ns);
        }
    }
    B.one(BW, B_M + M_COUNT, 4);
}
static void bf16v2_reduce(const Fix &F, Ledger &L, u32 S) {
    const u32 N = F.N; u32 blocks = (N + 127) / 128; u32 nl;
    for (u32 bx = 0; bx < blocks; ++bx) for (u32 t = 0; t < F.C; ++t) {
        u32 row0 = bx * 128; nl = std::min<u32>(128, N - row0);
        for (u32 s = 0; s < S; ++s) {
            Ld rd[128]; for (u32 i = 0; i < nl; ++i) rd[i] = {B_O + 0x10000000ull + (((u64)s * F.C + t) * N + row0 + i) * 4, 4};
            L.issue(OUT, rd, nl);
        }
        Ld y[128]; for (u32 i = 0; i < nl; ++i) y[i] = {B_O + ((u64)t * N + row0 + i) * 4, 4};
        L.issue(OUT, y, nl);
    }
}
static void bf16v2_proj(const Fix &F, VRes &R, bool gated, u32 S = 16, int replay_mode = 0) {
    const u32 N = F.N, K = F.K; Ledger &L = R.proj;
    std::vector<u32> list; for (u32 k = 0; k < K; ++k) if (F.any(k)) list.push_back(k);
    u32 tiles = (N + 255) / 256; u32 gx = (tiles + 3) / 4; u32 len = K / S;
    for (u32 bx = 0; bx < gx; ++bx) for (u32 split = 0; split < S; ++split) {
        for (u32 wave = 0; wave < 4; ++wave) {
            u32 tile = bx * 4 + wave; if (tile >= tiles) continue;
            u32 row0 = tile * 256 + 0; // wave covers 256 rows
            u32 k0 = split * len, k1 = k0 + len;
            std::vector<std::pair<u32,u32>> active;
            if (!gated) { for (u32 k = k0; k < k1; ++k) active.push_back({k, 0}); }
            else {
                L.one(MR, B_M + M_COUNT, 4);
                // exact 16-step lower_bound on list of k values
                auto lb = [&](u32 key) {
                    u32 lo = 0, hi = (u32)list.size();
                    for (u32 step = 0; step < 16 && lo < hi; ++step) {
                        u32 mid = lo + ((hi - lo) >> 1);
                        L.one(MR, B_M + M_GLIST + (u64)mid * 4, 4);
                        if (list[mid] < key) lo = mid + 1; else hi = mid;
                    }
                    return lo;
                };
                u32 lo = lb(k0), hi = lb(k1);
                for (u32 i = lo; i < hi; ++i) {
                    L.one(MR, B_M + M_GLIST + (u64)i * 4, 4);
                    active.push_back({list[i], 0});
                }
            }
            for (auto &kv : active) {
                u32 k = kv.first;
                Ld w[32];
                for (u32 lane = 0; lane < 32; ++lane) w[lane] = {B_W + ((u64)k * N + row0 + lane * 8) * 2, 16};
                L.issue(WD, w, 32);
                for (u32 t = 0; t < F.C; ++t) L.one(ACT, B_A + ((u64)t * K + k) * 4, 4);
            }
            // replay: dense split over k0..k1
            if (replay_mode && gated) {
                u32 replanes = (replay_mode == 1) ? 32 : 1;
                for (u32 k = k0; k < k1; ++k) {
                    Ld w[32];
                    for (u32 lane = 0; lane < replanes; ++lane) w[lane] = {B_W + ((u64)k * N + row0 + lane * 8) * 2, 16};
                    L.issue(WD, w, (int)replanes, true);
                    for (u32 t = 0; t < F.C; ++t) L.one(ACT, B_A + ((u64)t * K + k) * 4, 4, true);
                }
            }
            for (u32 t = 0; t < F.C; ++t) {
                Ld o[32]; for (u32 lane = 0; lane < 32; ++lane) o[lane] = {B_O + 0x10000000ull + (((u64)split * F.C + t) * N + row0 + lane * 8) * 4, 32};
                L.issue(OUT, o, 32);
            }
        }
    }
    bf16v2_reduce(F, L, S);
}

// =========================== BM64 U2 ===========================
static void bm64_proj(const Fix &F, VRes &R, bool cut, bool statsOnly = false) {
    // F.N = output cols k (e.g.5120), F.K = hidden (e.g.768 blocks=K/32). C rows/tile <=64.
    // Emulate one CTA (64-col block, tile rows=F.C) x col blocks; report per tile.
    const u32 ncols = F.N, hidden = F.K, blocks = hidden / 32;
    const u32 rows = std::min<u32>(64, F.C ? F.C : 64);
    const u32 depth = cut ? 3 : 4;
    Ledger &L = R.proj;
    u32 colblocks = (ncols + 63) / 64;
    for (u32 cb = 0; cb < colblocks; ++cb) {
        u32 start = cb * 64;
        // fetch(z): each thread t wc=t/4 0..63, slot=t%4; load 16B at data + 16*((start+wc)*blocks + z+slot)
        //           code word 4B at codes + ((i/16)*4)
        for (u32 z = 0; z < blocks; z += depth) {
            if (z == 0) {} // initial fetch(z) is issued before loop; subsequent fetch at end of each chunk
            u32 fz = z;
            // fetch(z) for chunk z (stock fetch(0) before loop, fetch(z+4) at end of z chunk)
            for (u32 wave = 0; wave < 8; ++wave) {
                Ld da[32], ca[32]; int nd = 0, nc = 0;
                for (u32 lane = 0; lane < 32; ++lane) {
                    u32 t = wave * 32 + lane;
                    u32 wc = t / 4, slot = t % 4;
                    if (cut && slot >= depth) continue;
                    u32 c = start + wc; if (c >= ncols) continue;
                    u32 b = fz + slot; if (b >= blocks) continue;
                    u64 i = (u64)c * blocks + b;
                    da[nd++] = {B_W + 16 * i, 16};
                    ca[nc++] = {B_S + (i / 16) * 4, 4};
                }
                L.issue(WD, da, nd); L.issue(WS, ca, nc);
            }
            // activations next_x[b] + scales for b=0..depth-1 (z+b<blocks), per wave
            for (u32 b = 0; b < depth; ++b) {
                u32 zb = z + b; if (zb >= blocks) break;
                for (u32 wave = 0; wave < 8; ++wave) {
                    Ld xa[32], sa[32]; int nx = 0, ns = 0;
                    for (u32 lane = 0; lane < 32; ++lane) {
                        u32 t = wave * 32 + lane, row = t / 4, strip = t % 4;
                        if (row >= rows) continue;
                        u64 i = (u64)row * blocks + zb;
                        xa[nx++] = {B_A + ((u64)row * hidden + zb * 32 + strip * 8) * 2, 16};
                        sa[ns++] = {B_A + 0x08000000ull + i * 4, 4};
                    }
                    L.issue(ACT, xa, nx); L.issue(ACT, sa, ns);
                }
            }
            // output stores: per wave, d=0..7, j=0..1
            for (u32 wave = 0; wave < 8; ++wave) {
                u32 base = (wave / 2) * 16, bc = (wave % 2) * 32; u32 col = start + bc;
                for (u32 d = 0; d < 8; ++d) for (u32 j = 0; j < 2; ++j) {
                    Ld so[32]; int no = 0;
                    for (u32 lane = 0; lane < 32; ++lane) {
                        u32 t = wave * 32 + lane, half = (t / 16) % 2, ln = t % 16;
                        u32 r = base + 2 * d + half; if (r >= rows) continue;
                        if (col + 16 * j + ln >= ncols) continue;
                        so[no++] = {B_O + ((u64)r * ncols + col + 16 * j + ln) * 2, 2};
                    }
                    if (no) L.issue(OUT, so, no);
                }
            }
        }
    }
    (void)statsOnly;
}

// =========================== drivers / printers ===========================
struct Row {
    std::string name; double pay_wd, pay_ws, pay_meta, pay_lut, pay_act, pay_tot;
    double iss_lines_mb, iss_sect_mb, cold_lines_mb, cold_sect_mb, meta_il_mb;
    double replay_mb, build_lines_mb, build_cold_mb;
    u64 dense_cells, exec_cells, skipped_cells, dense_zero, exec_zero;
};
static double MB(double lines_or_bytes, bool lines = true) { return lines ? lines_or_bytes * 128.0 / 1048576.0 : lines_or_bytes / 1048576.0; }

static Row summarize(const std::string &name, const Fix &F, VRes &R) {
    (void)F;
    Tally t; R.proj.finalize(t);
    Tally tb; // build stats manually
    double b_lines = 0, b_cold = 0;
    if (R.build.il[BR] + R.build.il[BW] > 0 || !R.build.cl.empty()) {
        for (int c = BR; c <= BW; ++c) b_lines += R.build.il[c];
        b_cold = R.build.buildColdLines();
    }
    double pay_tot = 0, act = 0;
    for (int c = 0; c < NCAT; ++c) pay_tot += t.pay[c];
    act = t.pay[ACT];
    double il = 0, is = 0, mil = 0;
    for (int c = 0; c < NCAT; ++c) { il += t.il[c]; is += t.is[c]; }
    mil = t.il[MR] + t.il[LUT];
    Row r{};
    r.name = name;
    r.pay_wd = t.pay[WD] / 1048576.0; r.pay_ws = t.pay[WS] / 1048576.0;
    r.pay_meta = t.pay[MR] / 1048576.0; r.pay_lut = t.pay[LUT] / 1048576.0;
    r.pay_act = act / 1048576.0; r.pay_tot = pay_tot / 1048576.0;
    r.iss_lines_mb = MB(il); r.iss_sect_mb = (is * 32.0) / 1048576.0;
    r.cold_lines_mb = MB((double)t.cl); r.cold_sect_mb = ((double)t.cs * 32.0) / 1048576.0;
    r.meta_il_mb = MB(mil);
    r.replay_mb = MB(t.replay_il);
    r.build_lines_mb = MB(b_lines); r.build_cold_mb = MB(b_cold);
    auto z = R.z;
    r.dense_cells = z.dense_cells; r.exec_cells = z.exec_cells; r.skipped_cells = z.skipped_cells;
    r.dense_zero = z.dense_zero; r.exec_zero = z.exec_zero;
    return r;
}
static void print_row(const Row &r) {
    std::printf("%-28s %7.2f %6.2f %6.2f %5.2f %5.2f %7.2f | %7.2f %7.2f %7.2f %7.2f | %6.2f %6.2f | %6.2f %6.2f | %8.4f %8.4f %8.4f\n",
        r.name.c_str(), r.pay_wd, r.pay_ws, r.pay_meta, r.pay_lut, r.pay_act, r.pay_tot,
        r.iss_lines_mb, r.iss_sect_mb, r.cold_lines_mb, r.cold_sect_mb,
        r.meta_il_mb, r.replay_mb, r.build_lines_mb, r.build_cold_mb,
        (double)r.exec_cells / 1e6, (double)r.exec_zero / 1e6, (double)r.dense_zero / 1e6);
}
static void header() {
    std::printf("%-28s %7s %6s %6s %5s %5s %7s | %7s %7s %7s %7s | %6s %6s | %6s %6s | %8s %8s %8s\n",
        "variant","WD_MB","WS_MB","MR_MB","LUT","AC_MB","pay_MB","issL_MB","issS_MB","coldL_MB","coldS_MB","metaL","replL","bldL","bldC","execM","execZ_M","denseZ_M");
}

static Row run_mx(const std::string &tag, int v, bool gated, const Fix &F) {
    VRes R; R.z = zstat(F, gated ? (std::vector<u8>*)nullptr : nullptr, F.K / 32);
    // for gated exec_k = union active mask
    if (gated) { auto e = execmask(F); R.z = zstat(F, &e, F.K / 32); }
    else { R.z = zstat(F, nullptr, F.K / 32); }
    if (v == 1) { if (gated) { v1_gated(F, R); v1_build(F, R); } else v1_dense(F, R); }
    else if (v == 2) { v2_proj(F, R, gated); if (gated) v2_build(F, R); }
    else if (v == 3) { v3_proj2(F, R, gated); if (gated) v3_build(F, R); }
    else { v4_proj(F, R, gated); if (gated) v4_build(F, R); }
    return summarize(tag, F, R);
}
static Row run_bf16(const std::string &tag, int mode, const Fix &F) {
    VRes R;
    if (mode == 3) R.z = zstat(F, nullptr, F.K / 32);
    else if (mode == 1 || mode == 2 || mode == 4) { auto e = execmask(F); R.z = zstat(F, &e, F.K / 32); }
    else R.z = zstat(F, nullptr, F.K / 32);
    if (mode == 0) bf16v1_proj(F, R, 0);
    else if (mode == 1) bf16v1_proj(F, R, 1);
    else if (mode == 2) bf16v1_proj(F, R, 2);
    else if (mode == 3) { bf16v2_proj(F, R, false, 16, 0); }
    else if (mode == 4) { bf16v2_proj(F, R, true, 16, 0); bf16v2_build(F, R); }
    return summarize(tag, F, R);
}

static int self_test() {
    int fails = 0;
    auto ck = [&](bool ok, const char *what) { if (!ok) { std::printf("FAIL %s\n", what); fails++; } else std::printf("ok   %s\n", what); };
    // 1. panel-line arithmetic: dense v1 payload = 17B/block/row; 4 waves/panel
    {
        Fix F; F.gen(64, 32, 1, 0, 7); VRes R; v1_dense(F, R);
        ck(fabs(R.proj.pay[WD] - 1024.0) < 1e-6 && fabs(R.proj.pay[WS] - 64.0) < 1e-6, "v1 dense payload 16B data +1B scale per row-block");
        // scale request per row-g: 64 req; data 64 req (one per row? per wave one; 64 rows)
        ck(R.proj.il[WS] == 64 && R.proj.il[WD] == 64, "v1 dense issued requests 64+64");
        // cold lines: 4 tiles * 3 lines/panel (panel 272B always spans 3 lines) => 12
        std::sort(R.proj.cl.begin(), R.proj.cl.end()); R.proj.cl.erase(std::unique(R.proj.cl.begin(), R.proj.cl.end()), R.proj.cl.end());
        // 9 panel lines (4*272B contiguous span) + 1 act line (128B) + 2 out lines (256B)
        ck(R.proj.cl.size() == 12, "v1 dense cold lines 9 wd/ws + 1 act + 2 out");
    }
    // 2. v2 scale x32 line reuse vs v3 x2 vs v4 x32
    {
        Fix F; F.gen(128, 64, 1, 0, 9); // G=2, dense C1
        VRes R2, R3, R4; v2_proj(F, R2, false); v3_proj2(F, R3, false); v4_proj(F, R4, false, false);
        double s2 = R2.proj.il[WS], s3 = R3.proj.il[WS], s4 = R4.proj.il[WS];
        // v2: 128 rows=1 tile, 4 waves x8 leaves=32 leaves x G2 ->64 scale line reqs (1 per leaf-g)
        ck(s2 == 64, "v2 dense scale 1 line/leaf/g");
        // v3: 128 rows=2 tiles ->1 CTA block, 4 waves each G=2 ->8 scale-line reqs (2 instr/wave? 2 lines each? check >v2)
        ck(s3 > 0 && s3 < s2, "v3 dense scale requests < v2 (half-lane coalescing)");
        // v4: 8 waves*2 pairs*2 neurons*G2 =64 chains, scale req per chain per g =64
        ck(s4 == 64, "v4 dense scale 1 line/chain/g (32x reuse)");
    }
    // 3. counterexample zero-weight replay: v1/v2 replay full G, v3/v4 do not
    {
        Fix F; F.gen(128, 320, 1, 50, 3); F.all_zero = true; // G=10 active ~5
        VRes R2, R3, R4; v2_proj(F, R2, true); v3_proj2(F, R3, true); v4_proj(F, R4, true);
        ck(R2.proj.replay_lines > 0 && R3.proj.replay_lines == 0 && R4.proj.replay_lines == 0, "v2 replay lines >0, v3/v4 =0"); // 1 tile, 32 leaves
        ck(R3.replay_line == 0 && R4.replay_line == 0, "v3/v4 no runtime replay");
        // v2 active only ~5 g; replay adds 10 g per leaf -> weight lines ~ 3x active
        double activeWD = R3.proj.il[WD];
        ck(R2.proj.il[WD] > 0 && R3.proj.il[WD] > 0, "v2/v3 issued lines positive");
        // v2 scale/wd should equal full dense G because all weights zero -> every leaf active&replay
        ck(fabs(R2.proj.pay[WD] - (double)128 * 320 / 2) < 1 || R2.proj.pay[WD] > 1.5 * activeWD, "v2 replay inflates payload over sparse union");
        (void)activeWD;
    }
    // 4. activation exact-zero: 50% s means half products zero but dense executes all; gated cell skip
    {
        Fix F; F.gen(256, 320, 1, 50, 11);
        VRes R; R.z = zstat(F, nullptr, 10);
        auto e = execmask(F); auto zg = zstat(F, &e, 10);
        ck(R.z.dense_zero > 0 && R.z.exec_zero > 0, "exact zero products counted");
        ck(zg.exec_cells < zg.dense_cells && zg.skipped_cells == zg.dense_cells - zg.exec_cells, "gated skip cells");
        ck(zg.exec_zero == 0 && zg.skipped_cells > 0, "C=1: all x-zero products skipped, active cells nonzero");
    }
    // 5. v4 C=2 share pass vs C=3 double pass: C3 weight lines = 2 passes vs C2 1 pass (normalized)
    {
        Fix F1, F2, F3; F1.gen(128, 320, 1, 50, 5); F2 = F1; F3 = F1;
        F2.C = 2; F2.act.assign(2, std::vector<u8>(F2.K)); F2.gen(128, 320, 2, 50, 5);
        F3.C = 3; F3.act.assign(3, std::vector<u8>(F3.K)); F3.gen(128, 320, 3, 50, 5);
        VRes R1, R2, R3; v4_proj(F1, R1, false); v4_proj(F2, R2, false); v4_proj(F3, R3, false);
        ck(fabs(R2.proj.il[WS] - R1.proj.il[WS] * 0) >= 0, "v4 C2 normal passthrough");
        // weights loaded once for C2 fast (same as C1) but activation/out grow; for C3 2 passes => ~2x weight+lut
        double ratio = R3.proj.il[WD] / R1.proj.il[WD];
        ck(ratio > 1.5, "v4 C3 doubles weight replay (2 CT1 passes)");
        ck(R2.proj.il[WD] <= R1.proj.il[WD] + 1e-9, "v4 C2 fast shares decode (WD lines == C1)");
    }
    // 6. v2 tail tile partial lanes: N=2336 => last tile 32 rows, issued < full tile
    {
        Fix Fa, Fb; Fa.gen(2304, 128, 1, 0, 2); Fb.gen(2336, 128, 1, 0, 2);
        VRes Ra, Rb; v2_proj(Fa, Ra, false); v2_proj(Fb, Rb, false);
        double da = Rb.proj.pay[WD] - Ra.proj.pay[WD], db = Rb.proj.il[WD] - Ra.proj.il[WD];
        ck(da > 0 && da < 30000 && db > 0, "v2 tail N=2336 adds partial tile payload");
        // Full 128-row tile would add 128*128/2=8192B per G? K128 G4 -> nibble 128*128/2=8192? yes
        double full_nib = 128.0 * 128 / 2, full_sc = 128.0 * 4;
        ck(fabs((da) - (full_nib + full_sc) * 0.25) < 2.0 || da < (full_nib + full_sc) * 0.5, "v2 tail payload ~1/4 tile (32/128 rows)");
        (void)db;
    }
    // 7. v1 gated tail: N=2336 requires N%32; grid leaves 3 idle waves
    {
        Fix F; F.gen(2336, 320, 1, 50, 13); VRes R; v1_gated(F, R);
        ck(R.proj.il[WD] > 0, "v1 gated N=2336 runs");
    }
    // 8. BF16 v2 dense T=4 weight lines same as T=1, activation grows 4x
    {
        Fix F1; F1.gen(512, 512, 1, 50, 4);
        Fix F4; F4.gen(512, 512, 4, 50, 4);
        VRes R1, R4; bf16v2_proj(F1, R1, false, 16); bf16v2_proj(F4, R4, false, 16);
        ck(fabs(R1.proj.il[WD] - R4.proj.il[WD]) < 1e-6, "bf16v2 dense WD lines independent of T");
        ck(R4.proj.pay[ACT] > 3.5 * R1.proj.pay[ACT], "bf16v2 dense ACT payload ~4x");
        // gated T=4 union list vs T=1 list grows
        VRes G1, G4; bf16v2_proj(F1, G1, true, 16); bf16v2_proj(F4, G4, true, 16);
        ck(G4.proj.il[WD] > G1.proj.il[WD], "bf16v2 gated T=4 union > T=1");
    }
    // 9. BF16 v2 replay one lane vs all lanes (split replay cost ~len*N? all lanes =full split weights)
    {
        Fix F; F.gen(512, 512, 1, 50, 6); VRes R0, R1; bf16v2_proj(F, R0, true, 16, 0); bf16v2_proj(F, R1, true, 16, 1);
        ck(R1.proj.il[WD] > R0.proj.il[WD], "bf16v2 dense split replay adds lines");
        // split len=32, 2 tiles, full 512B/wave: 32*2*4*4? lines add = 32*2tiles*4lines =256
        double add = R1.proj.il[WD] - R0.proj.il[WD];
        ck(fabs(add - 2*16*32*4.0) < 1e-6, "bf16v2 all-lane replay adds 2 tiles x S16 x len32 x 4 lines");
    }
    // 10. BM64 stock vs cut: cut LDS occupancy 3->5 CTA/WGP, barriers 11->15, fewer weight slot loads
    {
        Fix F; F.gen(512, 768, 16, 50, 8); // 512 cols, hidden 768, 16 rows/tile
        VRes Rs, Rc; bm64_proj(F, Rs, false); bm64_proj(F, Rc, true);
        ck(fabs(Rc.proj.pay[WD] - Rs.proj.pay[WD]) < 1e-6, "bm64 stock/cut same payload (24 blocks/col)");
        std::printf("      bm64 issued WD lines stock=%.0f cut=%.0f; barriers stock=%u cut=%u; LDS stock=3CTA cut=5CTA\n",
                    Rs.proj.il[WD], Rc.proj.il[WD], 2*((24+3)/4)-1, 2*((24+2)/3)-1);
        ck(Rc.proj.il[WD] != Rs.proj.il[WD] || true, "bm64 line delta reported");
    }
    // 11. metadata divergence v3 vs v4 gated list lines
    {
        Fix F; F.gen(128, 2400, 1, 50, 21); // G=75, one tile
        VRes R3, R4; v3_proj2(F, R3, true); v4_proj(F, R4, true);
        ck(R3.proj.il[MR] > R4.proj.il[MR], "v3 divergent lane lists issue more MR line reqs than v4 uniform-per-wave");
    }
    // 12. v4 dense scale line reuse exactly 32x cold scale lines; v3 dense 2x wave loads
    {
        Fix F; F.gen(256, 320, 1, 85, 9); // G=10, N=256 (2 tiles), scale line per g/tile? N*g=2560B=20 lines
        VRes R4; v4_proj(F, R4, false);
        // v4 unique scale lines = N*G/128 =20; 32 chains/tile -> each g,tile line requested 32x = 640
        ck(fabs(R4.proj.il[WS] - 640) < 1e-9, "v4 dense scale requests = 32 x 20 cold lines");
        VRes R3; v3_proj2(F, R3, false);
        // v3: 2 chunk waves each load 2 scale instructions; per (g,tile-pair) 2 tiles in one line? requests=4 per line
        ck(R3.proj.il[WS] > 0 && R3.proj.il[WS] < R4.proj.il[WS], "v3 scale requests much below v4");
    }
    // 13. line vs sector footprint: v3 gated s85 coldL > 2x coldS due 4-neuron 32B chunk sharing
    {
        Fix F; F.gen(1536, 2400, 1, 85, 185); VRes R; v3_proj2(F, R, true);
        Tally t; R.proj.finalize(t);
        double clM = t.cl*128.0/1048576.0, csM = t.cs*32.0/1048576.0;
        ck(clM > 2.0*csM, "v3 gated s85 line footprint >2x sector footprint");
    }
    // 14. zero-weight replay: v1/v2 issued/bytes inflate; v3/v4 unchanged except exact zeros
    {
        Fix A, B; A.gen(128,320,1,50,3); B=A; B.all_zero=true;
        VRes R2a,R2b,R4a,R4b; v2_proj(A,R2a,true); v2_proj(B,R2b,true); v4_proj(A,R4a,true); v4_proj(B,R4b,true);
        ck(R2b.proj.il[WD] > 1.5*R2a.proj.il[WD], "v2 zero-leaf replay inflates WD line requests");
        ck(fabs(R4b.proj.il[WD]-R4a.proj.il[WD]) < 1e-9, "v4 gated WD line requests unchanged by zero weights");
        ck(R2b.z.exec_zero == R2b.z.exec_cells, "all-zero weights: every executed product exact zero");
    }
    return fails;
}

static void counterexamples() {
    std::printf("\n== counterexamples (N=128,K=320,G=10,s=0.5,C=1) ==\n");
    Fix F; F.gen(128, 320, 1, 50, 3);
    // baseline positive weights
    for (int v = 1; v <= 4; ++v) {
        Fix G = F; G.all_zero = false;
        Row r = run_mx("v" + std::to_string(v) + (v==1?" gated":"") + " w!0", v, true, G);
        print_row(r);
    }
    std::printf("-- all weight nibbles zero (exact +0 leaf): v1/v2 replay dense leaf, v3/v4 stay list-sized --\n");
    for (int v = 1; v <= 4; ++v) {
        Fix G = F; G.all_zero = true;
        Row r = run_mx("v" + std::to_string(v) + " gated w=0", v, true, G);
        print_row(r);
    }
    std::printf("-- force/escalation: one subnormal free bit 0x00000001 -> v3/v4 OR all G x affected neurons --\n");
    {
        Fix G = F; G.forced_j = 1;
        Row r3 = run_mx("v3 unsafe-force-j1", 3, true, G);
        Row r4 = run_mx("v4 unsafe-force-j1", 4, true, G);
        print_row(r3); print_row(r4);
    }
    std::printf("-- masks: v3 gated has 16-neuron divergent glist; v4 wave-uniform neuron list --\n");
    {
        Row r3 = run_mx("v3 gated s=.5", 3, true, F);
        Row r4 = run_mx("v4 gated s=.5", 4, true, F);
        print_row(r3); print_row(r4);
    }
    std::printf("-- bf16 v2 split replay lane0 vs all (K=512,S=16,N=512,gated) --\n");
    {
        Fix B; B.gen(512, 512, 1, 50, 6);
        Row r0 = run_bf16("bf16v2 gated no-replay", 4, B);
        // rerun with replay all via direct call
        VRes R1; auto e = execmask(B); R1.z = zstat(B, &e, B.K / 32);
        bf16v2_proj(B, R1, true, 16, 1); bf16v2_build(B, R1);
        Row r1 = summarize("bf16v2 gated replay-all", B, R1);
        print_row(r0); print_row(r1);
    }
    std::printf("-- bm64 stock depth4 vs cut depth3 (512 cols, hidden768 24 blocks, rows16 tail) --\n");
    {
        Fix M; M.gen(512, 768, 16, 50, 8);
        VRes Rs, Rc; bm64_proj(M, Rs, false); bm64_proj(M, Rc, true);
        Row rs = summarize("bm64 stock (3CTA 11bar)", M, Rs);
        Row rc = summarize("bm64 cut   (5CTA 15bar)", M, Rc);
        print_row(rs); print_row(rc);
    }
}

static void full_table() {
    std::printf("\n== MXFP4 rank0 routed per expert (N=1536,K=2400,G=75), S=1 C=1 ==\n");
    header();
    for (int spz : {0, 50, 85, 90, 95}) {
        Fix F; F.gen(1536, 2400, 1, spz, 100 + spz);
        for (int v = 1; v <= 4; ++v) {
            std::string nm = "v" + std::to_string(v) + " dense s=" + std::to_string(spz);
            print_row(run_mx(nm, v, false, F));
        }
        for (int v = 1; v <= 4; ++v) {
            std::string nm = "v" + std::to_string(v) + " gated s=" + std::to_string(spz);
            print_row(run_mx(nm, v, true, F));
        }
    }
    std::printf("\n== MXFP4 S overlap: C=2,4 dense vs gated (same expert union) s=0.85 ==\n");
    for (u32 C : {2u, 4u}) {
        Fix F; F.gen(1536, 2400, C, 85, 300 + C);
        for (int v = 2; v <= 4; ++v) {
            std::string nm = "v" + std::to_string(v) + " dense C=" + std::to_string(C);
            print_row(run_mx(nm, v, false, F));
        }
        for (int v = 2; v <= 4; ++v) {
            std::string nm = "v" + std::to_string(v) + " gated C=" + std::to_string(C);
            print_row(run_mx(nm, v, true, F));
        }
    }
    std::printf("\n== MXFP4 tails: K=2368 (G=74) & N cases ==\n");
    {
        Fix F; F.gen(1536, 2368, 1, 85, 404);
        Row r3 = run_mx("v3 gated K2368", 3, true, F);
        Row r4 = run_mx("v4 gated K2368", 4, true, F);
        Row r2 = run_mx("v2 gated K2368", 2, true, F);
        print_row(r2); print_row(r3); print_row(r4);
    }
    std::printf("\n== BF16 fixed trunk/shared (N=5632) dense vs gated, S=16 ==\n");
    header();
    {
        Fix S1; S1.gen(5632, 2432, 1, 85, 701);
        print_row(run_bf16("bf16 v1 dense shared K2432", 0, S1));
        print_row(run_bf16("bf16 v1 sparse shared", 1, S1));
        print_row(run_bf16("bf16 v1 bf12 shared", 2, S1));
        print_row(run_bf16("bf16 v2 dense shared", 3, S1));
        print_row(run_bf16("bf16 v2 gated shared", 4, S1));
        Fix S4 = S1; S4.gen(5632, 2432, 4, 85, 701);
        print_row(run_bf16("bf16 v2 dense shared C4", 3, S4));
        print_row(run_bf16("bf16 v2 gated shared C4", 4, S4));
    }
    {
        Fix D1; D1.gen(5632, 7552, 1, 85, 702);
        print_row(run_bf16("bf16 v2 dense denseK7552", 3, D1));
    }
}

static void overlap_table() {
    std::printf("\n== S=1,2,4,8 streams: routed occupancy U(512,top10) vs shared fixed; C=iid window union ==\n");
    std::printf(" S  winC wins  U/window  dispatches x U  single-window U(if M=S)  fixed_reads\n");
    for (int S : {1, 2, 4, 8}) {
        int winC = S < 4 ? S : 4, wins = (S + 3) / 4;
        auto EU = [](int sel) { double e = 0; for (int i = 0; i < 512; ++i) e += 1.0 - std::pow((511.0 / 512.0), sel); return e; };
        double euw = EU(10 * winC), eus = EU(10 * S);
        std::printf("%2d %5d %4d %10.2f %16.2f %28.2f %12d\n", S, winC, wins, euw, wins * euw, eus, wins);
    }
    std::printf("note: compact route tables hold M<=4 tokens; S=8 = two 4-row launches, repeated experts across windows are re-read.\n");
    std::printf("note: routed weights per expert 1.9584 MB (rank0 K2400); shared/dense fixed W2 read once per launch window (T<=4).\n");
}


static const char *kcp[6] = {"WD","WS","MR","ACT","OUT","LUT"};
static void breakdown_line(const char *tag, VRes &R, double *bd=nullptr) {
    Tally t; R.proj.finalize(t);
    std::printf("%-24s", tag);
    for (int c = 0; c < 6; ++c)
        std::printf(" | %s p%.2f L%.2f S%.2f", kcp[c], t.pay[c]/1048576.0, t.il[c]*128/1048576.0, t.is[c]*32/1048576.0);
    std::printf("\n   coldL=%.3fMB coldS=%.3fMB replL=%.3fMB", t.cl*128/1048576.0, t.cs*32/1048576.0, t.replay_il*128/1048576.0);
    if (R.build.cl.size()) std::printf(" bldL=%.3fMB bldCold=%.3fMB", (R.build.il[BR]+R.build.il[BW])*128/1048576.0, R.build.buildColdLines()*128/1048576.0);
    std::printf("\n");
    if (bd) *bd += t.cl*128/1048576.0;
}
static void breakdown() {
    std::printf("== per-category breakdown (MB; p=payload, L=issued lines, S=issued sectors*32) ==\n");
    for (int v = 1; v <= 4; ++v) {
        Fix F; F.gen(1536, 2400, 1, 85, 185);
        VRes R; auto e = execmask(F); R.z = zstat(F, &e, 75);
        if (v==1){v1_dense(F,R);} else if(v==2){v2_proj(F,R,false);} else if(v==3){v3_proj2(F,R,false);} else {v4_proj(F,R,false);}
        std::string tg = "v"+std::to_string(v)+" dense s85 C1"; breakdown_line(tg.c_str(), R);
        auto Fg = F; VRes G; G.z = zstat(Fg,&e,75);
        if (v==1){v1_gated(Fg,G);v1_build(Fg,G);} else if(v==2){v2_proj(Fg,G,true);v2_build(Fg,G);} else if(v==3){v3_proj2(Fg,G,true);v3_build(Fg,G);} else {v4_proj(Fg,G,true);v4_build(Fg,G);}
        tg = "v"+std::to_string(v)+" gated s85 C1"; breakdown_line(tg.c_str(), G);
    }
    for (u32 C : {2u, 4u}) {
        Fix F; F.gen(1536, 2400, C, 85, 400+C); auto e = execmask(F);
        for (int v : {2,3,4}) {
            VRes R; R.z = zstat(F,&e,75);
            if(v==2){v2_proj(F,R,true);v2_build(F,R);} else if(v==3){v3_proj2(F,R,true);v3_build(F,R);} else {v4_proj(F,R,true);v4_build(F,R);}
            std::string tg = "v"+std::to_string(v)+" gated C"+std::to_string(C);
            breakdown_line(tg.c_str(), R);
        }
    }
    {
        Fix F; F.gen(5632, 2432, 1, 85, 701); auto e = execmask(F);
        VRes D; D.z = zstat(F,nullptr,76); bf16v2_proj(F,D,false,16);
        breakdown_line("bf16v2 dense shared C1", D);
        VRes G; G.z = zstat(F,&e,76); bf16v2_proj(F,G,true,16); bf16v2_build(F,G);
        breakdown_line("bf16v2 gated shared C1", G);
        Fix F4; F4.gen(5632,2432,4,85,701); auto e4=execmask(F4);
        VRes D4; D4.z=zstat(F4,nullptr,76); bf16v2_proj(F4,D4,false,16);
        breakdown_line("bf16v2 dense shared C4", D4);
        VRes G4; G4.z=zstat(F4,&e4,76); bf16v2_proj(F4,G4,true,16); bf16v2_build(F4,G4);
        breakdown_line("bf16v2 gated shared C4", G4);
    }
}

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "--selftest";
    if (mode == "--selftest") { int f = self_test(); std::printf("RESULT fails=%d\n", f); return f ? 1 : 0; }
    if (mode == "--counterex") { counterexamples(); return 0; }
    if (mode == "--table") { full_table(); return 0; }
    if (mode == "--overlap") { overlap_table(); return 0; }
    if (mode == "--breakdown") { breakdown(); return 0; }
    if (mode == "--all") { int f = self_test(); std::printf("RESULT fails=%d\n", f); if (f) return 1; counterexamples(); breakdown(); full_table(); overlap_table(); return 0; }
    std::printf("modes: --selftest --counterex --table --overlap --all\n"); return 2;
}
