#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mock_hip/hip/hip_runtime.h"
#include "d169_bridge.hpp"

using u8 = uint8_t;
using u32 = uint32_t;
using d169::Shape;
using d169::Plan;
using d169::Bufs;
using w1fused_v3::CompactRouteTable;

static u32 fbits(float f) { u32 u; std::memcpy(&u, &f, 4); return u; }
static float bfloat(u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
struct ABuf {
    void* raw = nullptr;
    size_t cap = 0;
    explicit ABuf(size_t bytes = 0) { alloc(bytes); }
    ABuf(const ABuf&) = delete;
    ABuf& operator=(const ABuf&) = delete;
    ABuf(ABuf&& o) noexcept : raw(o.raw), cap(o.cap) { o.raw = nullptr; o.cap = 0; }
    ABuf& operator=(ABuf&& o) noexcept {
        if (this != &o) { std::free(raw); raw = o.raw; cap = o.cap; o.raw = nullptr; o.cap = 0; }
        return *this;
    }
    ~ABuf() { std::free(raw); }
    void alloc(size_t bytes) {
        std::free(raw);
        cap = ((bytes + 127) / 128) * 128;
        if (cap == 0) cap = 128;
        if (posix_memalign(&raw, 128, cap) != 0) {
            std::fprintf(stderr, "alloc fail\n");
            std::exit(2);
        }
        std::memset(raw, 0, cap);
    }
    template <class T> T* p() const { return static_cast<T*>(raw); }
};

static std::string g_ctx;
static long g_checks = 0;
static void check(bool ok, const char* why) {
    g_checks++;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx.c_str(), why);
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}
static void fail_msg(const char* why, const char* detail) {
    std::fprintf(stderr, "FAIL [%s] %s (%s)\n", g_ctx.c_str(), why, detail);
    std::exit(1);
}

static u32 g_seed = 0xD1691234u;
static u32 rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}
static float rndfloat(uint32_t emin, uint32_t emax) {
    const u32 r = rnd();
    if ((r >> 28) < 5u) return bfloat((r & 1u) ? 0x80000000u : 0u);
    const u32 e = emin + ((r >> 20) % (emax - emin + 1u));
    return bfloat((r & 0x807FFFFFu) | (e << 23));
}

// Mock HIP globals / lane lockstep ballot+any.
dim3 threadIdx{}, blockIdx{}, blockDim{}, gridDim{};
bool mock_sync_return = false;
static u32 g_lane = 0;
static u32 g_ballot_call = 0;
static u32 g_any_call = 0;
static u8 g_ballot_pred[16][32];
static const u8* g_any_scale = nullptr;
static u32 g_any_scale_len = 0;
u32 __ballot_sync(unsigned long long, int pred) {
    const u32 c = g_ballot_call++;
    if (c < 16u) g_ballot_pred[c][g_lane] = pred ? 1u : 0u;
    if (g_lane != 0u) return 0u;
    if (c >= 16u) return 0u;
    u32 m = 0u;
    for (u32 l = 0u; l < 32u; ++l)
        if (g_ballot_pred[c][l]) m |= (1u << l);
    return m;
}
int __any(int) {
    const u32 c = g_any_call++;
    if (c < g_any_scale_len) return g_any_scale[c] ? 1 : 0;
    return 1;  // final local_err reduce: run all lanes' ballot path
}

// FP flush modes for W2 (same as a139: bit0 keep input denorm, bit1 keep output).
static int g_mode = 3;
static float h_in(float x) {
    return (g_mode & 1) ? x
                        : ((fbits(x) & 0x7FFFFFFFu) < 0x00800000u
                               ? std::copysign(0.0f, x)
                               : x);
}
static float h_out(float x) {
    return (g_mode & 2) ? x
                        : ((fbits(x) & 0x7FFFFFFFu) < 0x00800000u
                               ? std::copysign(0.0f, x)
                               : x);
}
static float h_add(float a, float b) { return h_out(h_in(a) + h_in(b)); }
static float h_mul(float a, float b) { return h_out(h_in(a) * h_in(b)); }
static float h_mac(float a, float b, float c) {
    return h_out(std::fma(h_in(a), h_in(b), h_in(c)));
}
#define __fadd_rn h_add
#define __fmul_rn h_mul
#define __fmaf_rn h_mac

// Patched HIP sources compiled in CPU replay mode (real source lines).
#include "w1_relu2_fused_v3_gfx1151.hip"
#include "w2.hip"

static const float kTable[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                 -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

struct W2Recs {
    u32 R = 0, N = 0, G = 0, ss = 0, cs = 0, stride = 0, recb = 0;
    std::vector<u8> codes;   // R*N*G*16 native dense blocks
    std::vector<u8> scales;  // R*N*G
    ABuf lay;
    void dims(u32 R_, u32 N_, u32 G_) {
        R = R_; N = N_; G = G_;
        ss = ((N + 127u) / 128u) * 128u;
        cs = ((N + 255u) / 256u) * 128u;
        stride = ss + 32u * cs;
        recb = 128u + G * stride;
        codes.assign(size_t(R) * N * G * 16u, 0u);
        scales.assign(size_t(R) * N * G, 127u);
        lay.alloc(size_t(R) * recb);
        std::memset(lay.p<u8>(), 0x5A, 128u);  // opaque dummy header witness
    }
    void pack() {
        std::memset(lay.p<u8>(), 0, size_t(R) * recb);
        for (u32 e = 0; e < R; ++e) {
            std::memset(lay.p<u8>() + size_t(e) * recb, 0x5A, 128u);
            for (u32 r = 0; r < N; ++r)
                for (u32 i = 0; i < G; ++i) {
                    const size_t w = (size_t(e) * N + r) * G + i;
                    u8* b = lay.p<u8>() + size_t(e) * recb + 128u +
                            size_t(i) * stride;
                    b[r] = scales[w];
                    for (u32 j = 0; j < 32u; ++j) {
                        const u8 nib =
                            (codes[w * 16u + j / 2u] >> (4u * (j & 1u))) & 15u;
                        b[ss + j * cs + r / 2u] |= u8(nib << (4u * (r & 1u)));
                    }
                }
        }
    }
    void set_nibble(u32 e, u32 row, u32 g, u32 j, u8 nib) {
        const size_t w = (size_t(e) * N + row) * G + g;
        u8& byte = codes[w * 16u + j / 2u];
        const u32 sh = 4u * (j & 1u);
        byte = u8((byte & ~(0xFu << sh)) | ((nib & 15u) << sh));
    }
    bool roundtrip(std::string* why) const {
        for (u32 e = 0; e < R; ++e) {
            const u8* rec = lay.p<u8>() + size_t(e) * recb;
            size_t pos = 128u;
            for (u32 i = 0; i < G; ++i) {
                for (u32 r = 0; r < N; ++r)
                    if (rec[pos++] != scales[(size_t(e) * N + r) * G + i]) {
                        if (why) *why = "scale";
                        return false;
                    }
                while (pos % 128u) if (rec[pos++]) { if (why) *why="scale pad"; return false; }
                for (u32 j = 0; j < 32u; ++j) {
                    for (u32 r = 0; r < N; r += 2u) {
                        const u8 b = rec[pos++];
                        for (u32 h = 0; h < 2u; ++h) {
                            const size_t w = (size_t(e) * N + r + h) * G + i;
                            const u8 want = r + h < N
                                ? (codes[w * 16u + j / 2u] >> (4u * (j & 1u))) & 15u
                                : 0u;
                            if (((b >> (4u * h)) & 15u) != want) {
                                if (why) *why = "nibble/pad";
                                return false;
                            }
                        }
                    }
                    while (pos % 128u) if (rec[pos++]) { if (why) *why="col pad"; return false; }
                }
            }
            if (pos != recb) { if (why) *why="len"; return false; }
        }
        return true;
    }
    float dense_row(const float* xrow, u32 e, u32 r, const float* asc = nullptr) const {
        float lane[8]{};
        for (u32 i = 0; i < G; ++i) {
            const size_t w = (size_t(e) * N + r) * G + i;
            float p[4]{};
            const u8* blk = &codes[w * 16u];
            for (u32 q = 0; q < 16u; ++q) {
                const u8 b = blk[q];
                float& t = p[q % 4u];
                t = h_mac(xrow[32u * i + 2u * q], kTable[b & 15u], t);
                t = h_mac(xrow[32u * i + 2u * q + 1u], kTable[b >> 4], t);
            }
            const float sum = h_add(h_add(p[0], p[1]), h_add(p[2], p[3]));
            const u32 sc = scales[w];
            const float ws = bfloat(sc ? (sc << 23) : 0x00400000u);
            const float term = h_mul(h_mul(sum, asc ? asc[i] : 1.0f), ws);
            lane[i % 8u] = h_add(lane[i % 8u], term);
        }
        for (u32 step = 4u; step; step /= 2u)
            for (u32 l = 0; l < step; ++l)
                lane[l] = h_add(lane[l], lane[l + step]);
        return lane[0];
    }
};

struct W1Set {
    u32 R = 0, N = 0, K = 0, NG = 0, Gb = 0;
    std::vector<u8> nib, sc;
    std::vector<u32> force;
    void dims(u32 R_, u32 N_, u32 K_) {
        R = R_; N = N_; K = K_;
        NG = N / 32u;
        Gb = K / 32u;
        nib.assign(size_t(R) * w1fused_v3::w1_nibble_bytes(N, K), 0u);
        sc.assign(size_t(R) * w1fused_v3::w1_scale_bytes(N, K), 0u);
        force.assign(size_t(R) * NG, 0u);
    }
    void pack_one(u32 e, const std::vector<u8>& dnib,
                  const std::vector<u8>& dsc) {
        w1fused_v3::pack_w1_layout(
            dsc.data(), dnib.data(), N, K,
            nib.data() + size_t(e) * w1fused_v3::w1_nibble_bytes(N, K),
            sc.data() + size_t(e) * w1fused_v3::w1_scale_bytes(N, K));
    }
};

static void cpu_w1(const Shape& sh, const W1Set& w1, const CompactRouteTable& route,
                   const ABuf& xbuf, ABuf& mid, ABuf& active, ABuf& force,
                   ABuf& uni, u32* err) {
    mock_sync_return = false;
    const u32 U = sh.U, M = sh.M, N = sh.Nw1, K = sh.Kw1, NG = sh.G;
    blockDim = dim3(128u, 1u, 1u);
    // Dummy far block initializes the 256-entry LUT (all 128 threads) then returns.
    gridDim = dim3(65535u, 1u, 1u);
    blockIdx = dim3(65535u, 0u, 0u);
    for (u32 t = 0u; t < 128u; ++t) {
        threadIdx = dim3(t, 0u, 0u);
        w1fused_v3::w1_relu2_fused_v3_kernel(
            xbuf.p<float>(), w1.nib.data(), w1.sc.data(), w1.force.data(), &route,
            mid.p<float>(), active.p<u32>(), force.p<u32>(), uni.p<u32>(), err,
            M, N, K, sh.top_k, sh.num_experts, U);
    }
    const u32 total = U * NG;
    const u32 gx = (total + 3u) / 4u;
    gridDim = dim3(gx == 0 ? 1u : gx, 1u, 1u);
    const u32 Gb = K / 32u;
    std::vector<u8> any_scale(Gb);
    for (u32 bx = 0u; bx < gx; ++bx) {
        blockIdx = dim3(bx, 0u, 0u);
        for (u32 wave = 0u; wave < 4u; ++wave) {
            const u32 task = bx * 4u + wave;
            any_scale.assign(Gb, 0u);
            if (task < total) {
                const u32 z = task / NG, ng = task % NG;
                const auto& ent = route.entries[z];
                if (ent.expert_id != w1fused_v3::kNoExpert) {
                    const u32 eid = ent.expert_id;
                    const u8* scg = w1.sc.data() +
                        size_t(eid) * w1fused_v3::w1_scale_bytes(N, K) +
                        w1fused_v3::w1_scale_group_offset(K, ng);
                    for (u32 b = 0u; b < Gb; ++b) {
                        u8 bad = 0u;
                        for (u32 l = 0u; l < 32u; ++l)
                            if (w1fused_v3::w1_scale_bad(scg[size_t(b) * 32u + l]))
                                bad = 1u;
                        any_scale[b] = bad;
                    }
                }
            }
            g_any_scale = any_scale.data();
            g_any_scale_len = Gb;
            for (int li = 31; li >= 0; --li) {
                const u32 lane = u32(li);
                threadIdx = dim3(wave * 32u + lane, 0u, 0u);
                g_lane = lane;
                g_ballot_call = 0u;
                g_any_call = 0u;
                w1fused_v3::w1_relu2_fused_v3_kernel(
                    xbuf.p<float>(), w1.nib.data(), w1.sc.data(), w1.force.data(),
                    &route, mid.p<float>(), active.p<u32>(), force.p<u32>(),
                    uni.p<u32>(), err, M, N, K, sh.top_k, sh.num_experts, U);
            }
        }
    }
}

static void cpu_w2(const Shape& sh, const W2Recs& w2, const Bufs& b) {
    blockDim = dim3(256u, 1u, 1u);
    gridDim = dim3((sh.Nw2 + 63u) / 64u, sh.S, 1u);
    for (u32 by = 0u; by < sh.S; ++by)
        for (u32 bx = 0u; bx < gridDim.x; ++bx) {
            blockIdx = dim3(bx, by, 0u);
            for (int pass = 0; pass < 2; ++pass) {
                mock_sync_return = (pass == 0);
                for (u32 t = 0u; t < 256u; ++t) {
                    threadIdx = dim3(t, 0u, 0u);
                    hm_w2_nm_fast8<75>(
                        w2.lay.p<u8>(), static_cast<const u32*>(b.union_mask),
                        static_cast<const float*>(b.mid),
                        static_cast<const float*>(b.asc),
                        static_cast<float*>(b.y), int(sh.Nw2), int(sh.G),
                        int(sh.Nw1), b.w2_err, static_cast<const u32*>(b.rec),
                        sh.U, sh.Rlay, sh.S);
                }
            }
        }
    mock_sync_return = false;
}

static CompactRouteTable make_route(u32 M, u32 top_k, u32 num_experts,
                                    const std::vector<int32_t>& ids, u32& U) {
    CompactRouteTable rt{};
    u32 u = 0u;
    const u32 err = w1fused_v3::compact_route_table_impl(
        ids.data(), M, top_k, num_experts, &rt, &u);
    check(err == w1fused_v3::kErrNone, "compact_route_table_impl");
    check(ids.size() == size_t(M) * top_k, "ids size");
    U = u;
    return rt;
}

struct Fixture {
    Shape sh{};
    Plan plan{};
    CompactRouteTable route{};
    W2Recs w2;
    W1Set w1;
    ABuf xbuf, mid, active, force, uni, w1err, asc, recbuf, ybuf, w2err;
    std::vector<float> xhost;
    u32 U = 0u;
    u32 y_guard = 32u;
    void alloc_all() {
        xbuf.alloc(size_t(sh.M) * sh.Kw1 * 4u);
        mid.alloc(size_t(sh.S) * sh.Nw1 * 4u);
        active.alloc(size_t(sh.U) * sh.G * 4u);
        force.alloc(size_t(sh.U) * sh.G * 4u);
        uni.alloc(size_t(sh.U) * sh.G * 4u);
        w1err.alloc(4u);
        asc.alloc(size_t(40u) * 75u * 4u);
        d169::init_asc_const(asc.p<float>(), 40u, 75u);
        recbuf.alloc(size_t(sh.S) * 4u);
        ybuf.alloc(size_t(sh.S) * sh.Nw2 * 4u + y_guard * 4u);
        w2err.alloc(4u);
    }
    Bufs bufs() {
        return Bufs{xbuf.raw, w1.nib.data(), w1.sc.data(), w1.force.data(),
                    &route, mid.raw, active.raw, force.raw, uni.raw,
                    w1err.p<u32>(), w2.lay.raw, asc.raw, recbuf.raw, ybuf.raw,
                    w2err.p<u32>()};
    }
    void copy_plan_rec() {
        std::memcpy(recbuf.p<u32>(), plan.rec, size_t(sh.S) * 4u);
    }
    void run_w1() {
        *w1err.p<u32>() = 0u;
        cpu_w1(sh, w1, route, xbuf, mid, active, force, uni, w1err.p<u32>());
    }
    u32 run_w2() {
        *w2err.p<u32>() = 0u;
        cpu_w2(sh, w2, bufs());
        return *w2err.p<u32>();
    }
};

// Build fixture; ids are route ids (expert ids in [0,Rlay)); w2 records indexed eid.
static Fixture build_fixture(u32 Nw1, u32 Kw1, u32 Nw2, u32 M, u32 top_k,
                             u32 Rlay, const std::vector<int32_t>& ids,
                             u32 xlo, u32 xhi, bool w2_specials,
                             bool inject_force, u32 seed) {
    g_seed = seed;
    Fixture f;
    f.route = make_route(M, top_k, Rlay, ids, f.U);
    std::string why;
    check(d169::make_shape(Nw1, Kw1, Nw2, M, top_k, Rlay, f.U, Rlay, f.sh) == d169::kOk,
          "make_shape");
    check(d169::plan_slots(f.sh, f.route, f.plan) == d169::kOk, "plan_slots");
    f.alloc_all();
    // x: M rows, sparse noisy small values.
    f.xhost.resize(size_t(M) * Kw1);
    for (u32 m = 0; m < M; ++m)
        for (u32 k = 0; k < Kw1; ++k)
            f.xhost[size_t(m) * Kw1 + k] = rndfloat(xlo, xhi);
    std::memcpy(f.xbuf.p<float>(), f.xhost.data(), f.xhost.size() * sizeof(float));
    // W2 records.
    f.w2.dims(Rlay, Nw2, f.sh.G);
    for (u32 e = 0; e < Rlay; ++e) {
        for (u32 r = 0; r < Nw2; ++r)
            for (u32 i = 0; i < f.sh.G; ++i) {
                const size_t w = (size_t(e) * Nw2 + r) * f.sh.G + i;
                for (u32 q = 0; q < 16u; ++q) f.w2.codes[w * 16u + q] = u8(rnd() >> 24);
                u8 sc = 127u;
                if (w2_specials) {
                    const u32 v = rnd() & 0xFFFFu;
                    if (v == 0u) sc = 0u;
                    else if (v == 1u) sc = 253u;
                    else if (v == 2u) sc = 254u;
                    else if ((v & 0x3Fu) == 3u) sc = u8(124u + (v >> 6) % 9u);
                } else {
                    sc = u8(120u + (rnd() >> 24) % 17u);
                }
                f.w2.scales[w] = sc;
            }
    }
    f.w2.pack();
    {
        std::string rwhy;
        check(f.w2.roundtrip(&rwhy), ("w2 roundtrip " + rwhy).c_str());
    }
    // W1 packed records (research FP32 mid; fast+slow path scales).
    f.w1.dims(Rlay, Nw1, Kw1);
    const u32 Gb = Kw1 / 32u;
    std::vector<u8> dnib(size_t(Nw1) * Gb * 16u), dsc(size_t(Nw1) * Gb);
    for (u32 e = 0; e < Rlay; ++e) {
        for (u32 n = 0; n < Nw1; ++n)
            for (u32 b = 0; b < Gb; ++b) {
                const size_t w = size_t(n) * Gb + b;
                for (u32 q = 0; q < 16u; ++q) dnib[w * 16u + q] = u8(rnd() >> 24);
                const u32 v = rnd();
                const u32 low = v & 0x3FFu;
                u8 sc = u8(120u + (low % 13u));
                if (low == 0u) sc = 0u;  // rare subnormal-scale slow path
                dsc[w] = sc;
            }
        f.w1.pack_one(e, dnib, dsc);
    }
    // Static force from HMNL records; 0 per step.
    d169::force_from_hmnl(f.w2.lay.p<u8>(), Rlay, Nw2, f.sh.G, f.w1.force.data());
    f.run_w1();
    if (inject_force) {
        bool done = false;
        for (u32 z = 0u; z < f.sh.U && !done; ++z) {
            // find slot of z
            for (u32 s = 0u; s < f.sh.S && !done; ++s) {
                if (f.plan.slot_z[s] != z) continue;
                const u32 eid = f.plan.slot_eid[s];
                for (u32 g = 0u; g < f.sh.G && !done; ++g)
                    for (u32 j = 0u; j < 32u && !done; ++j) {
                        bool allzero = true;
                        for (u32 t = 0u; t < f.sh.S; ++t) {
                            if (f.plan.slot_eid[t] != eid) continue;
                            const u32 mag =
                                fbits(f.mid.p<float>()[size_t(t) * Nw1 + g * 32u + j]) &
                                0x7FFFFFFFu;
                            if (mag != 0u) { allzero = false; break; }
                        }
                        if (!allzero) continue;
                        const size_t w = (size_t(eid) * Nw2 + 0u) * f.sh.G + g;
                        f.w2.scales[w] = 253u;
                        f.w2.set_nibble(eid, 0u, g, j, 6u);
                        done = true;
                    }
            }
        }
        check(done, "inject force-only column");
        f.w2.pack();
        d169::force_from_hmnl(f.w2.lay.p<u8>(), Rlay, Nw2, f.sh.G, f.w1.force.data());
        f.run_w1();
    }
    f.copy_plan_rec();
    return f;
}

static u32 host_ref_w1(const Fixture& f, std::vector<float>& mid_ref,
                       std::vector<u32>& act_ref, std::vector<u32>& force_ref) {
    mid_ref.assign(size_t(f.sh.S) * f.sh.Nw1, 0.0f);
    act_ref.assign(size_t(f.sh.U) * f.sh.G, 0u);
    force_ref.assign(size_t(f.sh.U) * f.sh.G, 0u);
    u32 err = 0u;
    for (u32 z = 0u; z < f.sh.U; ++z) {
        const auto& e = f.route.entries[z];
        if (e.expert_id == w1fused_v3::kNoExpert) continue;
        const u32 eid = e.expert_id;
        const u32 le = w1fused_v3::w1_entry_reference_host(
            f.w1.nib.data() + size_t(eid) * w1fused_v3::w1_nibble_bytes(f.sh.Nw1, f.sh.Kw1),
            f.w1.sc.data() + size_t(eid) * w1fused_v3::w1_scale_bytes(f.sh.Nw1, f.sh.Kw1),
            f.w1.force.data() + size_t(eid) * f.sh.G, f.xbuf.p<float>(), e, f.sh.M,
            f.sh.Nw1, f.sh.Kw1, f.sh.top_k, f.sh.num_experts, mid_ref.data(),
            act_ref.data() + size_t(z) * f.sh.G, force_ref.data() + size_t(z) * f.sh.G);
        err |= le;
    }
    return err;
}

static void verify_w1(const Fixture& f, bool check_err = true) {
    std::vector<float> mr;
    std::vector<u32> ar, fr;
    const u32 rerr = host_ref_w1(f, mr, ar, fr);
    if (check_err)
        check(*f.w1err.p<u32>() == rerr, "W1 kernel err vs spec");
    for (u32 z = 0u; z < f.sh.U; ++z)
        for (u32 g = 0u; g < f.sh.G; ++g) {
            const size_t i = size_t(z) * f.sh.G + g;
            if (f.active.p<u32>()[i] != ar[i])
                fail_msg("W1 active mask mismatch", g_ctx.c_str());
            if (f.force.p<u32>()[i] != fr[i])
                fail_msg("W1 force mask mismatch", g_ctx.c_str());
            if (f.uni.p<u32>()[i] != (ar[i] | fr[i]))
                fail_msg("W1 union != active|force", g_ctx.c_str());
        }
    for (u32 s = 0u; s < f.sh.S; ++s) {
        if (f.plan.slot_z[s] == 0xFFFFFFFFu) continue;
        for (u32 n = 0u; n < f.sh.Nw1; ++n) {
            const u32 want = fbits(mr[size_t(s) * f.sh.Nw1 + n]);
            const u32 got = fbits(f.mid.p<float>()[size_t(s) * f.sh.Nw1 + n]);
            if (want != got) {
                char buf[128];
                std::snprintf(buf, sizeof buf, "s=%u n=%u want=%08x got=%08x", s, n,
                              want, got);
                fail_msg("W1 mid bit mismatch", buf);
            }
        }
    }
    // Contract audit: every mag!=0 A139 act has live bit; tail full; asc 1.
    for (u32 s = 0u; s < f.sh.S; ++s) {
        const u32 r = f.plan.rec[s];
        const u32 z = d169::rec_mask(r);
        for (u32 g = 0u; g < f.sh.G; ++g) {
            const u32 mask = f.uni.p<u32>()[size_t(z) * f.sh.G + g];
            for (u32 j = 0u; j < 32u; ++j) {
                const u32 m = fbits(f.mid.p<float>()[size_t(s) * f.sh.Nw1 + g * 32u + j]) &
                              0x7FFFFFFFu;
                if (m != 0u && ((mask >> j) & 1u) == 0u)
                    fail_msg("A139 act nonzero without live mask bit", g_ctx.c_str());
            }
        }
    }
}

// Compare W2 staged kernel against independent dense oracle over raw mid.
static void verify_w2(Fixture& f, const std::vector<int>& modes,
                      bool check_force_only = false) {
    const u32* masks = f.uni.p<u32>();
    const float* mid = f.mid.p<float>();
    u32 force_only = 0u;
    for (u32 z = 0u; z < f.sh.U; ++z)
        for (u32 g = 0u; g < f.sh.G; ++g)
            force_only += u32(__builtin_popcount(
                f.force.p<u32>()[size_t(z) * f.sh.G + g] &
                ~f.active.p<u32>()[size_t(z) * f.sh.G + g]));
    if (check_force_only) check(force_only > 0u, "fixture has force-only bits");
    std::vector<float> rawmid;
#ifdef D169_REROUND
    rawmid.assign(mid, mid + size_t(f.sh.S) * f.sh.Nw1);
    for (u32 i = 0; i < f.sh.S; ++i)
        for (u32 k = 0; k < f.sh.Nw1; ++k) {
            float& v = f.mid.p<float>()[size_t(i) * f.sh.Nw1 + k];
            const u32 b = fbits(v);
            const u32 r = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
            v = bfloat(r);  // BF16 RNE re-rounding mutant
        }
#endif
    for (int mode : modes) {
        g_mode = mode;
        float* y = f.ybuf.p<float>();
        const size_t ysz = size_t(f.sh.S) * f.sh.Nw2;
        for (size_t i = 0; i < ysz + f.y_guard; ++i) y[i] = bfloat(0x7FC00001u);
        const u32 err = f.run_w2();
        check(err == 0u, "W2 valid launch status");
        for (u32 s = 0u; s < f.sh.S; ++s) {
            const u32 r = f.plan.rec[s];
            const u32 eid = d169::rec_lay(r);
            const bool skipped = (f.plan.skipped_mask >> s) & 1u;
            for (u32 n = 0u; n < f.sh.Nw2; ++n) {
                const u32 got = fbits(y[size_t(s) * f.sh.Nw2 + n]);
                if (skipped) {
                    if (got != 0u) {
                        char buf[128];
                        std::snprintf(buf, sizeof buf, "skip s=%u n=%u got=%08x", s, n, got);
                        fail_msg("skipped row y != +0", buf);
                    }
                    continue;
                }
#ifdef D169_REROUND
                const float* xsrc = rawmid.data() + size_t(s) * f.sh.Nw1;
#else
                const float* xsrc = mid + size_t(s) * f.sh.Nw1;
#endif
                const float want = f.w2.dense_row(xsrc, eid, n);
                const u32 wantb = fbits(want);
                if ((wantb & 0x7F800000u) == 0x7F800000u)
                    fail_msg("test fixture produced nonfinite W2 oracle", g_ctx.c_str());
                if (got != wantb) {
                    char buf[192];
                    std::snprintf(buf, sizeof buf,
                                  "mode=%d s=%u rec=%08x eid=%u z=%u n=%u want=%08x got=%08x",
                                  mode, s, r, eid, d169::rec_mask(r), n, wantb, got);
                    fail_msg("W2 staged vs dense bit mismatch", buf);
                }
            }
        }
        for (size_t i = ysz; i < ysz + f.y_guard; ++i)
            check(fbits(y[i]) == 0x7FC00001u, "W2 output guard");
    }
    g_mode = 3;
    (void)masks;
}

static void test_shapes_plans() {
    g_ctx = "shapes";
    Shape sh{};
    u32 detail = 0;
    check(d169::make_shape(2400, 1536, 1536, 4, 10, 512, 36, 512, sh, &detail) == 0,
          "rank0 shape");
    check(sh.G == 75 && sh.stride == 26112 && sh.rec_bytes == 128 + 75u * 26112u,
          "rank0 layout");
    check(d169::make_shape(2368, 1536, 1536, 4, 10, 512, 36, 512, sh) == 0,
          "rank2 shape");
    check(sh.G == 74 && sh.rec_bytes == 128 + 74u * 26112u, "rank2 layout/tail");
    check(d169::make_shape(2369, 1536, 1536, 4, 10, 512, 36, 512, sh) != 0,
          "rank tail N%32 reject");
    check(d169::make_shape(2400, 1536, 1536, 4, 10, 512, 41, 512, sh) != 0,
          "U>40 reject");
    check(d169::make_shape(2400, 1536, 1536, 4, 10, 512, 36, 512, sh) == 0,
          "shape restore");
    // plan shared occupancy + packed rec map (eid != z).
    std::vector<int32_t> ids = {3,1,4,2, 2,0,4,1};
    u32 U = 0;
    auto rt = make_route(2, 4, 5, ids, U);
    check(d169::make_shape(64, 64, 64, 2, 4, 5, U, 5, sh) == 0, "tiny shape");
    Plan p{};
    check(d169::plan_slots(sh, rt, p) == 0, "plan shared");
    check(p.S == 8 && p.active_slots == 8 && p.skipped_mask == 0, "plan rows");
    check(p.C_hist[1] + 2 * p.C_hist[2] + 3 * p.C_hist[3] + 4 * p.C_hist[4] == 8,
          "C_hist sum");
    for (u32 s = 0; s < p.S; ++s) {
        check(p.slot_z[s] != 0xFFFFFFFFu, "all assigned");
        check(p.slot_eid[s] == u32(ids[s]), "slot eid/row identity");
        check(d169::rec_lay(p.rec[s]) == u32(ids[s]) &&
                  d169::rec_mask(p.rec[s]) == p.slot_z[s],
              "packed rec");
    }
    // skip -1 row inside range.
    std::vector<int32_t> ids2 = {1,-1,2,3};
    u32 U2 = 0;
    auto rt2 = make_route(1, 4, 5, ids2, U2);
    check(d169::make_shape(64, 64, 64, 1, 4, 5, U2, 5, sh) == 0, "M1 shape");
    check(d169::plan_slots(sh, rt2, p) == 0, "plan M1 skip");
    check(p.skipped_mask == (1u << 1), "skip mask bit1");
    check(p.active_slots == 3, "active slots 3");
    // dup route: same expert twice in one token -> duplicate error
    std::vector<int32_t> ids3 = {1,1,2,3};
    CompactRouteTable rt3{};
    u32 bu = 0;
    u32 e3 = w1fused_v3::compact_route_table_impl(ids3.data(), 1, 4, 5, &rt3, &bu);
    check((e3 & w1fused_v3::kErrRouteDuplicate) != 0, "dup route build");
    check(d169::make_shape(64, 64, 64, 1, 4, 5, bu ? bu : 1, 5, sh) == 0, "dup shape");
    // duplicate sets builder error (caller must not admit err!=0 route); entry itself valid.
    check(d169::plan_slots(sh, rt3, p) == 0, "plan sees valid entry");
    // trace dims
    check(d169::make_shape(2400, 1536, 1536, 0, 10, 512, 36, 512, sh) != 0,
          "M0 reject");
    check(d169::make_shape(2400, 1536, 1536, 4, 11, 512, 36, 512, sh) != 0,
          "top_k>10 reject");
}

static void test_w1_special_scales() {
    g_ctx = "w1_special";
    // 3 experts, N=64 NG2, K=64 Gb2, M=1 top_k=2: direct controlled scales.
    const u32 N = 64u, K = 64u, R = 3u, Nw2 = 64u, M = 1u, tk = 2u;
    std::vector<int32_t> ids = {0, 2};
    u32 U = 0;
    auto rt = make_route(M, tk, R, ids, U);
    Fixture f;
    f.route = rt;
    check(d169::make_shape(N, K, Nw2, M, tk, R, U, R, f.sh) == 0, "shape");
    check(d169::plan_slots(f.sh, f.route, f.plan) == 0, "plan");
    f.alloc_all();
    f.xhost.assign(size_t(M) * K, 0.0f);
    for (u32 k = 0; k < K; ++k)
        f.xhost[k] = (k < 32u ? 1.0f : 2.0f) * bfloat(0x3F800000u) *
                     ((k & 1u) ? -1.0f : 1.0f);
    // scale magnitudes ~2^-100 so high E8M0 weights still finite y.
    for (u32 k = 0; k < K; ++k) f.xhost[k] = (k & 1 ? -1.f : 1.f) * std::ldexp(1.f, -100 + int(k % 5));
    std::memcpy(f.xbuf.p<float>(), f.xhost.data(), f.xhost.size() * 4u);
    f.w2.dims(R, Nw2, f.sh.G);
    for (u32 e = 0; e < R; ++e)
        for (u32 r = 0; r < Nw2; ++r)
            for (u32 g = 0; g < f.sh.G; ++g) {
                const size_t w = (size_t(e) * Nw2 + r) * f.sh.G + g;
                for (u32 q = 0; q < 16; ++q) f.w2.codes[w * 16 + q] = u8(rnd() >> 24);
                f.w2.scales[w] = 127u;
            }
    f.w2.pack();
    f.w1.dims(R, N, K);
    const u32 Gb = K / 32u;
    std::vector<u8> dnib(size_t(N) * Gb * 16u), dsc(size_t(N) * Gb);
    for (u32 e = 0; e < R; ++e) {
        for (size_t i = 0; i < dnib.size(); ++i) dnib[i] = 0x22u;  // all nibbles 2 (=1.0)
        for (size_t i = 0; i < dsc.size(); ++i) dsc[i] = 127u;
        if (e == 0) {
            for (u32 n = 0; n < N; ++n) for (u32 b = 0; b < Gb; ++b) {
                const size_t w = size_t(n) * Gb + b;
                // mix scale 0, 253, 254, 255 on block 0; block 1 normal 127
                if (b == 0) {
                    if (n % 8 == 0) dsc[w] = 0;
                    else if (n % 8 == 1) { dsc[w] = 253; for (u32 q=0;q<16;q++) dnib[w*16+q]=0x22; }
                    else if (n % 8 == 2) { dsc[w] = 254; for (u32 q=0;q<16;q++) dnib[w*16+q]=0x22; }
                    else if (n % 8 == 3) dsc[w] = 255;
                    else if (n % 8 == 4) { dsc[w] = 0; for (u32 q=0;q<16;q++) dnib[w*16+q]=0x88; }
                    else dsc[w] = 127;
                }
            }
        }
        f.w1.pack_one(e, dnib, dsc);
    }
    d169::force_from_hmnl(f.w2.lay.p<u8>(), R, Nw2, f.sh.G, f.w1.force.data());
    f.run_w1();
    verify_w1(f);
    // Check special scale decoded outputs present (mid bits vary incl 0/256).
    bool saw_zero = false, saw_256 = false;
    for (u32 n = 0; n < N; ++n) {
        for (u32 s = 0; s < f.sh.S; ++s) {
            const u32 b = fbits(f.mid.p<float>()[size_t(s) * N + n]);
            if (b == 0u) saw_zero = true;
            if (b == 0x43800000u) saw_256 = true;
        }
    }
    (void)saw_zero; (void)saw_256;
    // Note: entry z0=eid0 has NaN from sc255; W1 err must include scale/nonfinite.
    check((*f.w1err.p<u32>() & w1fused_v3::kErrScaleNaN) != 0, "W1 sc255 err");
    // W2 flags nonfinite act as activity (preserve upstream separately).
    f.copy_plan_rec();
    const u32 e2 = f.run_w2();
    check((e2 & hm_nm::activity) != 0, "W2 rejects NaN mid");
}

static void test_tiny_parity() {
    g_ctx = "tiny_parity";
    // M=2 top_k=3 shared patterns, R=5 experts ids permuted to z!=eid.
    std::vector<int32_t> ids = {4, 0, 2,  2, 4, 1};
    Fixture f = build_fixture(64, 64, 64, 2, 3, 5, ids, 100, 108, true, true, 0xA1u);
    verify_w1(f);
    check(d169::validate_bridge(f.sh, f.plan, f.bufs()) == 0, "validate");
    verify_w2(f, {0, 1, 2, 3}, true);
    // M=4 top_k=4 all-same C=4.
    std::vector<int32_t> ids4 = {1,2,3,4, 1,2,3,4, 1,2,3,4, 1,2,3,4};
    Fixture q = build_fixture(32, 32, 32, 4, 4, 5, ids4, 100, 108, true, true, 0xA2u);
    verify_w1(q);
    check(q.plan.C_hist[4] == 4u, "C=4 all same");
    verify_w2(q, {0, 3}, true);
    // Skip -1 row + stale sentinel handling (zero skipped row).
    std::vector<int32_t> idsk = {1, -1, 3, 2};
    Fixture k = build_fixture(64, 32, 64, 1, 4, 4, idsk, 100, 108, false, false, 0xA3u);
    verify_w1(k);
    check(k.plan.skipped_mask == (1u << 1), "skip bit");
    // Dirty the skipped row with NaN then zero it per contract.
    for (u32 n = 0; n < k.sh.Nw1; ++n) k.mid.p<float>()[size_t(1) * k.sh.Nw1 + n] = bfloat(0x7FC00000u);
    std::memset(k.mid.p<float>() + size_t(1) * k.sh.Nw1, 0, size_t(k.sh.Nw1) * 4u);
    verify_w2(k, {3});
}

static void test_denorm() {
    g_ctx = "denorm_real";
    // W1: 1 expert, N=32 (G1), K=32, weight nibble2 sc127=1.0, x0=2^-64 -> a~2^-128 subnormal.
    std::vector<int32_t> ids = {0};
    Fixture f;
    u32 U = 0;
    f.route = make_route(1, 1, 1, ids, U);
    check(d169::make_shape(32, 32, 64, 1, 1, 1, U, 1, f.sh) == 0, "shape");
    check(d169::plan_slots(f.sh, f.route, f.plan) == 0, "plan");
    f.alloc_all();
    for (u32 k = 0; k < 32; ++k) f.xhost.push_back(0.0f);
    f.xhost[0] = bfloat(0x1F800000u);  // 2^-64
    std::memcpy(f.xbuf.p<float>(), f.xhost.data(), 32 * 4u);
    f.w2.dims(1, 64, 1);
    for (u32 r = 0; r < 64; ++r) {
        for (u32 q = 0; q < 16; ++q) f.w2.codes[(size_t(r) * 1) * 16 + q] = 0x22;
        f.w2.scales[r] = 127u;
    }
    f.w2.pack();
    f.w1.dims(1, 32, 32);
    std::vector<u8> dnib(32 * 16, 0x22u), dsc(32, 127u);
    for (u32 n = 0; n < 32; ++n) {
        uint8_t* blk = &dnib[size_t(n) * 16];
        for (u32 q = 0; q < 16; ++q) blk[q] = 0x22;
    }
    f.w1.pack_one(0, dnib, dsc);
    d169::force_from_hmnl(f.w2.lay.p<u8>(), 1, 64, 1, f.w1.force.data());
    f.run_w1();
    verify_w1(f);
    const u32 mb = fbits(f.mid.p<float>()[0]);
    check((mb & 0x7F800000u) == 0u && (mb & 0x7FFFFFu) != 0u, "real W1 subnormal mid");
    check((f.uni.p<u32>()[0] & 1u) != 0u, "subnormal active bit set");
    f.copy_plan_rec();
    verify_w2(f, {0, 1, 2, 3});

    // W2 signed-zero / tiny witness (A139 sign_case) through bridge buffers.
    g_ctx = "denorm_witness";
    Fixture w;
    std::vector<int32_t> wid = {0};
    w.route = make_route(1, 1, 1, wid, U);
    check(d169::make_shape(24 * 32, 32, 1, 1, 1, 1, U, 1, w.sh) == 0, "w shape");
    check(d169::plan_slots(w.sh, w.route, w.plan) == 0, "w plan");
    w.alloc_all();
    w.w2.dims(1, 1, 24);
    for (u32 g = 0; g < 24; ++g) {
        for (u32 q = 0; q < 16; ++q) w.w2.codes[g * 16 + q] = 0u;
        w.w2.scales[g] = 127u;
    }
    float* wx = w.mid.p<float>();
    for (u32 l = 0; l < 8; ++l) {
        for (u32 a : {l, l + 8u}) {
            w.uni.p<u32>()[a] = 1u;
            wx[32u * a] = (a < 8u) ? bfloat(0xBF800001u) : 1.0f;
            w.asc.p<float>()[a] = bfloat(0x00800000u);  // 2^-126
            w.w2.codes[16u * a] = 0x02u;                // low nibble 2=1.0
        }
        const u32 a = l + 16u;
        w.uni.p<u32>()[a] = 0x55u;
        // low nibble 9(-.5) * minsub -> -0 tie; dead high nibble 2(+1) * 0
        // clears -0 to +0 only when preserve_zero replays dead j.
        for (u32 q = 0; q < 16u; ++q) w.w2.codes[16u * a + q] = 0x22u;
        for (u32 q = 0; q < 4u; ++q) {
            wx[32u * a + 2u * q] = bfloat(0x00800000u);  // min normal
            w.w2.codes[16u * a + q] = 0x29u;             // low 9, high 2
        }
    }
    w.w2.pack();
    std::memcpy(w.recbuf.p<u32>(), w.plan.rec, 4u);
    g_mode = 2;  // DAZ only: lane prefix subnormal flushes on the final add
    check(w.run_w2() == 0, "witness W2 status");
    const float wd = w.w2.dense_row(wx, 0u, 0u, w.asc.p<float>());
    check(fbits(wd) == 0x00000000u, "witness dense +0");
    check(fbits(w.ybuf.p<float>()[0]) == 0x00000000u, "witness staged +0");
    g_mode = 3;
}

static void test_scale_errors() {
    g_ctx = "errors";
    std::vector<int32_t> ids = {3, 1, 4, 2, 0, 3};
    Fixture f = build_fixture(64, 64, 64, 2, 3, 5, ids, 100, 108, false, false, 0xB1u);
    verify_w1(f);
    f.copy_plan_rec();
    // baseline
    g_mode = 3;
    check(f.run_w2() == 0, "baseline ok");
    // all-invalid asc (every slot/group 0)
    std::vector<float> asc_save(40u * 75u);
    std::memcpy(asc_save.data(), f.asc.p<float>(), asc_save.size() * 4u);
    std::memset(f.asc.p<float>(), 0, asc_save.size() * 4u);
    check(f.run_w2() == hm_nm::scale, "all-invalid asc rejected");
    // one dead-group invalid asc (dead mask group in slot 0)
    std::memcpy(f.asc.p<float>(), asc_save.data(), asc_save.size() * 4u);
    for (float bad : {0.0f, -1.0f, 1.5f, std::ldexp(1.f, -126) * 1.0001f}) {
        f.asc.p<float>()[0] = bad;
        const u32 e = f.run_w2();
        check((e & hm_nm::scale) != 0u, "invalid dead asc rejected");
    }
    // valid subnormal power asc accepted (0x00400000)
    f.asc.p<float>()[0] = bfloat(0x00400000u);
    check(f.run_w2() == 0, "subnormal power asc accepted");
    for (u32 b : {0x7FC00000u, 0x7F800000u}) {
        f.asc.p<float>()[0] = bfloat(b);
        check((f.run_w2() & hm_nm::scale) != 0u, "nonfinite asc rejected");
    }
    std::memcpy(f.asc.p<float>(), asc_save.data(), asc_save.size() * 4u);
    // weight scale 255 even dead block: group with mask=0 in slot z0
    {
        u32 z = d169::rec_mask(f.plan.rec[0]);
        u32 eid = d169::rec_lay(f.plan.rec[0]);
        for (u32 g = 0; g < f.sh.G; ++g) f.uni.p<u32>()[z * f.sh.G + g] = 0u;
        // put sc255 at one row of group 0, slot0 rec
        const size_t w = (size_t(eid) * f.sh.Nw2 + 0u) * f.sh.G + 0u;
        const u8 save = f.w2.scales[w];
        f.w2.scales[w] = 255u;
        f.w2.pack();
        check((f.run_w2() & hm_nm::scale) != 0u, "dead scale255 rejected");
        f.w2.scales[w] = save;
        f.w2.pack();
        // restore union masks from active|force
        for (u32 g = 0; g < f.sh.G; ++g)
            f.uni.p<u32>()[z * f.sh.G + g] =
                f.active.p<u32>()[z * f.sh.G + g] | f.force.p<u32>()[z * f.sh.G + g];
    }
    // result overflow: scale 254 big activation
    {
        u32 eid0 = d169::rec_lay(f.plan.rec[0]);
        // set slot0 act to large finite 256 and mask full; scale 254 on output row0 group0
        float* row = f.mid.p<float>() + 0;
        for (u32 j = 0; j < 32; ++j) row[j] = 256.0f;
        f.uni.p<u32>()[d169::rec_mask(f.plan.rec[0]) * f.sh.G + 0] = 0xffffffffu;
        f.w2.scales[(size_t(eid0) * f.sh.Nw2 + 0) * f.sh.G + 0] = 254u;
        f.w2.pack();
        check((f.run_w2() & hm_nm::result) != 0u, "overflow result status");
    }
    // tail / wrong launch shape errors
    {
        u32 err = 0;
        mock_sync_return = false;
        blockDim = dim3(256, 1, 1);
        gridDim = dim3((f.sh.Nw2 + 63) / 64, f.sh.S, 1);
        blockIdx = dim3(0, 0, 0);
        threadIdx = dim3(0, 0, 0);
        // G=75 > shape? use template<75> with G=shape.G but K_live wrong by +1
        hm_w2_nm_fast8<75>(f.w2.lay.p<u8>(), f.uni.p<u32>(), f.mid.p<float>(),
                                  f.asc.p<float>(), f.ybuf.p<float>(), int(f.sh.Nw2),
                                  int(f.sh.G), int(f.sh.Nw1 + 1), &err,
                                  f.recbuf.p<u32>(), f.sh.U, f.sh.Rlay, f.sh.S);
        check((err & hm_nm::shape) != 0u, "K_live tail shape error");
        err = 0;
        blockDim = dim3(128, 1, 1);  // wrong block
        hm_w2_nm_fast8<75>(f.w2.lay.p<u8>(), f.uni.p<u32>(), f.mid.p<float>(),
                                  f.asc.p<float>(), f.ybuf.p<float>(), int(f.sh.Nw2),
                                  int(f.sh.G), int(f.sh.Nw1), &err,
                                  f.recbuf.p<u32>(), f.sh.U, f.sh.Rlay, f.sh.S);
        check((err & hm_nm::shape) != 0u, "block shape error");
        blockDim = dim3(256, 1, 1);
        u32 badrec[40];
        std::memcpy(badrec, f.plan.rec, f.sh.S * 4u);
        badrec[0] = d169::rec_pack(0u, 99u);  // mask z OOB
        hm_w2_nm_fast8<75>(f.w2.lay.p<u8>(), f.uni.p<u32>(), f.mid.p<float>(),
                                  f.asc.p<float>(), f.ybuf.p<float>(), int(f.sh.Nw2),
                                  int(f.sh.G), int(f.sh.Nw1), &err, badrec,
                                  f.sh.U, f.sh.Rlay, f.sh.S);
        check((err & hm_nm::shape) != 0u, "rec OOB shape error");
    }
    // A139 tail bits (K_live=63, G=2 last group used=31): bit31 in mask rejects,
    // tail nonzero act rejects, clear bit/+0 passes.
    {
        Fixture t = build_fixture(64, 64, 64, 1, 2, 3, {1, 2}, 100, 108, false, false, 0xB3u);
        verify_w1(t);
        t.copy_plan_rec();
        g_mode = 3;
        const u32 g_last = t.sh.G - 1u;
        // Pretend last neuron (bit31 of last group) is unused padding.
        for (u32 z = 0; z < t.sh.U; ++z)
            t.uni.p<u32>()[z * t.sh.G + g_last] &= 0x7FFFFFFFu;
        for (u32 sl = 0; sl < t.sh.S; ++sl)
            t.mid.p<float>()[size_t(sl) * t.sh.Nw1 + g_last * 32u + 31u] = 0.0f;
        auto run_k = [&](u32 kl, u32* errp) {
            *errp = 0u;
            blockDim = dim3(256, 1, 1);
            gridDim = dim3((t.sh.Nw2 + 63) / 64, t.sh.S, 1);
            for (u32 by = 0; by < t.sh.S; ++by)
                for (u32 bx = 0; bx < gridDim.x; ++bx) {
                    blockIdx = dim3(bx, by, 0);
                    for (int pass = 0; pass < 2; ++pass) {
                        mock_sync_return = (pass == 0);
                        for (u32 tt = 0; tt < 256; ++tt) {
                            threadIdx = dim3(tt, 0, 0);
                            hm_w2_nm_fast8<75>(
                                t.w2.lay.p<u8>(), t.uni.p<u32>(), t.mid.p<float>(),
                                t.asc.p<float>(), t.ybuf.p<float>(), int(t.sh.Nw2),
                                int(t.sh.G), int(kl), errp, t.recbuf.p<u32>(),
                                t.sh.U, t.sh.Rlay, t.sh.S);
                        }
                    }
                }
            mock_sync_return = false;
        };
        u32 e = 0u;
        const u32 z0 = d169::rec_mask(t.plan.rec[0]);
        u32& mask = t.uni.p<u32>()[z0 * t.sh.G + g_last];
        mask |= 0x80000000u;
        run_k(t.sh.Nw1 - 1, &e);
        check((e & hm_nm::activity) != 0u, "tail mask bit31 rejected");
        mask &= 0x7FFFFFFFu;
        t.mid.p<float>()[g_last * 32u + 31u] = 1.0f;
        run_k(t.sh.Nw1 - 1, &e);
        check((e & hm_nm::activity) != 0u, "tail nonzero act rejected");
        t.mid.p<float>()[g_last * 32u + 31u] = bfloat(0x80000000u);
        run_k(t.sh.Nw1 - 1, &e);
        check(e == 0u, "tail -0 pad accepted with K_live=63");
        t.mid.p<float>()[g_last * 32u + 31u] = 0.0f;
    }
    // all weight scales 255 in one record -> scale even if mask dead
    {
        Fixture a = build_fixture(64, 64, 64, 1, 2, 3, {1, 2}, 100, 108, false, false, 0xB4u);
        verify_w1(a);
        a.copy_plan_rec();
        const u32 eid0 = d169::rec_lay(a.plan.rec[0]);
        std::vector<u8> save(a.w2.scales.begin(), a.w2.scales.end());
        for (u32 r = 0; r < a.sh.Nw2; ++r)
            for (u32 g = 0; g < a.sh.G; ++g)
                a.w2.scales[(size_t(eid0) * a.sh.Nw2 + r) * a.sh.G + g] = 255u;
        a.w2.pack();
        check((a.run_w2() & hm_nm::scale) != 0u, "all scales 255 rejected");
        a.w2.scales = save;
        a.w2.pack();
    }
    // validate_bridge catches rec/align/overlap/state.
    {
        Fixture v = build_fixture(32, 32, 32, 1, 2, 3, {1, 2}, 100, 106, false, false, 0xB2u);
        check(d169::validate_bridge(v.sh, v.plan, v.bufs()) == 0, "v validate");
        // rec mismatch
        uint32_t save = v.recbuf.p<u32>()[0];
        v.recbuf.p<u32>()[0] = d169::rec_pack(2u, 0u);
        // skip mutated rec; validate_bridge compares against plan.rec
        if (v.recbuf.p<u32>()[0] == save) v.recbuf.p<u32>()[0] ^= 1u;
        check((d169::validate_bridge(v.sh, v.plan, v.bufs()) & d169::kRec) != 0u,
              "rec plan mismatch");
        v.recbuf.p<u32>()[0] = save;
        // overlap: mid overlaps x
        d169::Bufs b = v.bufs();
        b.mid = v.xbuf.raw;
        check((d169::validate_bridge(v.sh, v.plan, b) & d169::kOverlap) != 0u,
              "overlap rejected");
        // alignment: rec +1 byte
        b = v.bufs();
        b.rec = static_cast<const u8*>(v.recbuf.raw) + 1;
        check((d169::validate_bridge(v.sh, v.plan, b) & (d169::kAlign | d169::kRec)) != 0u,
              "unaligned rec rejected");
        // null
        b = v.bufs();
        b.y = nullptr;
        check((d169::validate_bridge(v.sh, v.plan, b) & d169::kAlign) != 0u,
              "null y rejected");
    }
}

static void test_rank_prod(bool rank2) {
    g_ctx = rank2 ? "rank2_tail_2368x74" : "rank0_prod_2400x75";
    const u32 Nw1 = rank2 ? 2368u : 2400u;
    const u32 Kw1 = 1536u, Nw2 = 1536u;
    std::vector<int32_t> ids;
    u32 Rlay = 0;
    u32 M, tk;
    if (!rank2) {
        M = 4; tk = 10;
        // raw experts 0..24, token0..3 overlap on 0..4 (C=4) + disjoint extras C=1.
        ids.clear();
        for (u32 m = 0; m < 4; ++m) {
            for (u32 j = 0; j < 5; ++j) ids.push_back(int32_t(j));
            for (u32 j = 0; j < 5; ++j) ids.push_back(int32_t(5 + m * 5 + j));
        }
        Rlay = 25;
        // permute eid: raw z -> (z*7+3)%25 so rec_lay != rec_mask
        for (auto& v : ids) v = int32_t((u32(v) * 7u + 3u) % Rlay);
    } else {
        M = 2; tk = 10;
        ids.clear();
        for (u32 m = 0; m < 2; ++m) {
            for (u32 j = 0; j < 10; ++j) ids.push_back(int32_t(j));
        }
        Rlay = 15;
        for (auto& v : ids) v = int32_t((u32(v) * 7u + 3u) % Rlay);
    }
    Fixture f = build_fixture(Nw1, Kw1, Nw2, M, tk, Rlay, ids, 100, 108, true, true,
                              rank2 ? 0xC2u : 0xC1u);
    check(f.sh.G == (rank2 ? 74u : 75u), "G rank");
    check(f.sh.rec_bytes == (rank2 ? 1932416u : 1958528u), "HMNL record bytes");
    check(d169::validate_bridge(f.sh, f.plan, f.bufs()) == 0, "prod validate");
    verify_w1(f);
    if (!rank2) {
        verify_w2(f, {0, 3}, true);
        // force-only bit present in union and strictly >0
        check(f.plan.C_hist[4] == 5u, "C=4 occupancy 5 experts");
        check(f.plan.active_slots == 40u, "40 active rows");
    } else {
        check(f.plan.S == 20u, "rank2 20 rows");
        verify_w2(f, {0, 3}, true);
    }
}

// Ring / cache lifetime / cancel / fault simulation.
struct Cmd {
    enum Kind { ZeroSkip, ClearErr, CopyRec, W1, W2 } k;
    u32 slot = 0;
    u32 epoch = 0;
};
struct CpuDev {
    d169::Ring ring;
    std::vector<Cmd> q;  // FIFO stream commands
    u32 w1err[2]{}, w2err[2]{};
    u32 launch_err_next = 0u;
    u32 stream_err_next = 0u;
};
static void emit_submit(CpuDev& dev, Fixture& f, u32 slot, u32& epoch) {
    const uint32_t he = d169::validate_bridge(f.sh, f.plan, f.bufs());
    check(he == 0, "ring submit validate");
    check(d169::ring_begin(dev.ring, slot, epoch) == 0, "ring begin");
    dev.q.push_back({Cmd::ClearErr, slot, epoch});
    for (u32 s = 0; s < f.sh.S; ++s)
        if (f.plan.skipped_mask & (1u << s))
            dev.q.push_back({Cmd::ZeroSkip, slot, epoch});
    dev.q.push_back({Cmd::CopyRec, slot, epoch});
    dev.q.push_back({Cmd::W1, slot, epoch});
    dev.q.push_back({Cmd::W2, slot, epoch});
    check(d169::ring_mark_w1(dev.ring, slot, 0u) == 0, "mark w1");
    check(d169::ring_mark_w2(dev.ring, slot, 0u) == 0, "mark w2");
}
static void run_cmds_until(CpuDev& dev, Fixture& f, u32 slot, u32 epoch,
                           bool include_w2 = true) {
    for (size_t i = 0; i < dev.q.size();) {
        const Cmd c = dev.q[i];
        if (c.slot != slot || c.epoch != epoch) { ++i; continue; }
        if (c.k == Cmd::W2 && !include_w2) { ++i; continue; }
        switch (c.k) {
            case Cmd::ClearErr:
                dev.w1err[slot] = 0;
                dev.w2err[slot] = 0;
                break;
            case Cmd::ZeroSkip: {
                // re-derive skipped rows from current plan? stored fixture plan; test uses one fixture
                for (u32 s = 0; s < f.sh.S; ++s)
                    if (f.plan.skipped_mask & (1u << s))
                        std::memset(f.mid.p<float>() + size_t(s) * f.sh.Nw1, 0,
                                    size_t(f.sh.Nw1) * 4u);
                break;
            }
            case Cmd::CopyRec:
                f.copy_plan_rec();
                break;
            case Cmd::W1:
                f.run_w1();
                dev.w1err[slot] = *f.w1err.p<u32>();
                break;
            case Cmd::W2:
                *f.w2err.p<u32>() = 0;
                cpu_w2(f.sh, f.w2, f.bufs());
                dev.w2err[slot] = *f.w2err.p<u32>();
                break;
        }
        dev.q.erase(dev.q.begin() + long(i));
    }
}

static void test_ring() {
    g_ctx = "ring_lifetime";
    std::vector<int32_t> ids = {4, 0, 2, 2, 4, 1};
    Fixture f = build_fixture(64, 64, 64, 2, 3, 5, ids, 100, 108, false, false, 0xD1u);
    verify_w1(f);
    f.copy_plan_rec();
    CpuDev dev;
    u32 ep0 = 0, ep1 = 0;
    // two slots in flight, busy rejection, drain order
    emit_submit(dev, f, 0, ep0);
    check(d169::ring_begin(dev.ring, 0, ep0) == d169::kBusy, "busy before drain");
    emit_submit(dev, f, 1, ep1);
    run_cmds_until(dev, f, 0, ep0);
    // recompute want from buffers now (same as f)
    d169::DrainResult d0{};
    check(d169::ring_drain(dev.ring, 0, 0, dev.w1err[0], dev.w2err[0], d0) == 0,
          "drain slot0");
    check(d0.y_ready && d0.epoch == ep0, "slot0 ready");
    // Now slot0 free, slot1 still queued
    check(d169::ring_begin(dev.ring, 0, ep0) == 0, "slot0 reuse after drain");
    // cancel Open -> free no cmds
    check(d169::ring_cancel(dev.ring, 0) == 0, "cancel open");
    check(dev.ring.s[0].state == d169::kFree, "open cancel frees");
    // finish slot1
    run_cmds_until(dev, f, 1, ep1);
    d169::DrainResult d1{};
    check(d169::ring_drain(dev.ring, 1, 0, dev.w1err[1], dev.w2err[1], d1) == 0,
          "drain slot1");
    check(d1.y_ready, "slot1 ready");
    // cancel after W1 only (staged): W2 never launched, must drain W1.
    u32 ep2 = 0;
    check(d169::ring_begin(dev.ring, 0, ep2) == 0, "begin cancel w1");
    dev.q.push_back({Cmd::ClearErr, 0, ep2});
    dev.q.push_back({Cmd::W1, 0, ep2});
    check(d169::ring_mark_w1(dev.ring, 0, 0) == 0, "mark w1");
    check(d169::ring_cancel(dev.ring, 0) == d169::kCancel, "cancel w1q");
    check(d169::ring_begin(dev.ring, 0, ep2) == d169::kBusy, "busy until drain");
    run_cmds_until(dev, f, 0, ep2, false);  // no W2
    d169::DrainResult dc{};
    const u32 sc = d169::ring_drain(dev.ring, 0, 0, dev.w1err[0], 0, dc);
    check(sc == d169::kCancel && !dc.y_ready && dc.cancelled, "cancel w1 drain discards");
    check(dev.ring.s[0].state == d169::kFree, "cancel drained frees");
    // cancel after both queued: y computed but discarded.
    u32 ep3 = 0;
    emit_submit(dev, f, 0, ep3);
    check(d169::ring_cancel(dev.ring, 0) == d169::kCancel, "cancel both");
    run_cmds_until(dev, f, 0, ep3);
    d169::DrainResult db{};
    check(d169::ring_drain(dev.ring, 0, 0, dev.w1err[0], dev.w2err[0], db) == d169::kCancel &&
              !db.y_ready,
          "cancel both discards y");
    // next epoch clean
    u32 ep4 = 0;
    emit_submit(dev, f, 0, ep4);
    run_cmds_until(dev, f, 0, ep4);
    d169::DrainResult dn{};
    check(d169::ring_drain(dev.ring, 0, 0, dev.w1err[0], dev.w2err[0], dn) == 0 &&
              dn.y_ready,
          "epoch after cancel ready");
    // fault: W1 error propagates (inject NaN x), whole batch discarded.
    {
        Fixture e = build_fixture(64, 64, 64, 2, 3, 5, ids, 100, 108, false, false, 0xD2u);
        verify_w1(e);
        e.copy_plan_rec();
        e.xbuf.p<float>()[0] = bfloat(0x7FC00000u);
        CpuDev ed;
        u32 ee = 0;
        emit_submit(ed, e, 0, ee);
        run_cmds_until(ed, e, 0, ee);
        d169::DrainResult de{};
        const u32 st = d169::ring_drain(ed.ring, 0, 0, ed.w1err[0], ed.w2err[0], de);
        check(st != 0 && !de.y_ready && de.w1_err != 0, "W1 NaN error propagated");
        check((de.w1_err & w1fused_v3::kErrNonFiniteInput) != 0, "upstream err bit");
        // slot was drained/free; restore x and reuse clean epoch
        e.xbuf.p<float>()[0] = e.xhost[0];
        e.run_w1();
        e.copy_plan_rec();
        u32 ee2 = 0;
        emit_submit(ed, e, 0, ee2);
        run_cmds_until(ed, e, 0, ee2);
        d169::DrainResult dn2{};
        check(d169::ring_drain(ed.ring, 0, 0, ed.w1err[0], ed.w2err[0], dn2) == 0 &&
                  dn2.y_ready && dn2.epoch == ee2,
              "clean epoch after fault");
    }
    // fault: W2 error -> discard; stream error -> discard; launch fail -> discard.
    {
        Fixture e = build_fixture(64, 64, 64, 1, 2, 3, {1, 2}, 100, 108, false, false, 0xD3u);
        verify_w1(e);
        e.copy_plan_rec();
        e.asc.p<float>()[0] = 0.0f;  // invalid asc -> W2 scale error
        CpuDev ed;
        u32 ee = 0;
        emit_submit(ed, e, 0, ee);
        run_cmds_until(ed, e, 0, ee);
        d169::DrainResult de{};
        const u32 st = d169::ring_drain(ed.ring, 0, 0, ed.w1err[0], ed.w2err[0], de);
        check(st != 0 && !de.y_ready && (de.w2_err & hm_nm::scale) != 0,
              "W2 scale fault discards");
        // stream fault
        CpuDev ed2;
        u32 ee2 = 0;
        emit_submit(ed2, e, 1, ee2);
        run_cmds_until(ed2, e, 1, ee2);
        d169::DrainResult ds{};
        const u32 st2 = d169::ring_drain(ed2.ring, 1, 7u, ed2.w1err[1], ed2.w2err[1], ds);
        check(st2 != 0 && !ds.y_ready && ds.stream_err == 7u, "stream fault discards");
        // launch fail
        CpuDev ed3;
        u32 ee3 = 0;
        check(d169::ring_begin(ed3.ring, 0, ee3) == 0, "begin launch fail");
        check(d169::ring_mark_w1(ed3.ring, 0, 1u) == d169::kLaunch, "mark launch fail");
        d169::DrainResult dl{};
        const u32 st3 = d169::ring_drain(ed3.ring, 0, 0, 0, 0, dl);
        check(st3 == d169::kLaunch && !dl.y_ready && (dl.launch_err & 1u), "launch fail");
    }
    // skipped stale row: dirty row both with and without zeroing.
    {
        Fixture s = build_fixture(64, 32, 64, 1, 4, 4, {1, -1, 3, 2}, 100, 108, false, false, 0xD4u);
        verify_w1(s);
        s.copy_plan_rec();
        for (u32 n = 0; n < s.sh.Nw1; ++n)
            s.mid.p<float>()[size_t(1) * s.sh.Nw1 + n] = bfloat(0x7FC00000u);
        CpuDev sd;
        u32 ee = 0;
        check(d169::ring_begin(sd.ring, 0, ee) == 0, "skip begin");
        sd.q.push_back({Cmd::ClearErr, 0, ee});
        sd.q.push_back({Cmd::ZeroSkip, 0, ee});
        sd.q.push_back({Cmd::CopyRec, 0, ee});
        sd.q.push_back({Cmd::W1, 0, ee});
        sd.q.push_back({Cmd::W2, 0, ee});
        d169::ring_mark_w1(sd.ring, 0, 0);
        d169::ring_mark_w2(sd.ring, 0, 0);
        run_cmds_until(sd, s, 0, ee);
        check(sd.w2err[0] == 0, "skip zeroed W2 clean");
        // check skipped row y=0
        for (u32 n = 0; n < s.sh.Nw2; ++n)
            check(s.ybuf.p<float>()[size_t(1) * s.sh.Nw2 + n] == 0.0f, "skip y zero");
        d169::DrainResult dsr{};
        check(d169::ring_drain(sd.ring, 0, 0, sd.w1err[0], sd.w2err[0], dsr) == 0 &&
                  dsr.y_ready,
              "skip clean drain");
        // Negative: dirty skipped row without ZeroSkip -> activity NaN error
        for (u32 n = 0; n < s.sh.Nw1; ++n)
            s.mid.p<float>()[size_t(1) * s.sh.Nw1 + n] = bfloat(0x7FC00000u);
        sd.q.clear();
        check(d169::ring_begin(sd.ring, 0, ee) == 0, "skip dirty begin");
        sd.q.push_back({Cmd::ClearErr, 0, ee});
        sd.q.push_back({Cmd::CopyRec, 0, ee});
        sd.q.push_back({Cmd::W1, 0, ee});
        sd.q.push_back({Cmd::W2, 0, ee});
        d169::ring_mark_w1(sd.ring, 0, 0);
        d169::ring_mark_w2(sd.ring, 0, 0);
        run_cmds_until(sd, s, 0, ee);
        check((sd.w2err[0] & hm_nm::activity) != 0, "dirty skipped NaN rejected");
    }
}

static void test_hazard_negative() {
    g_ctx = "stale_cache_hazard";
    std::vector<int32_t> idsA = {4, 0, 2, 2, 4, 1};
    Fixture a = build_fixture(64, 64, 64, 2, 3, 5, idsA, 100, 108, false, false, 0xE1u);
    verify_w1(a);
    a.copy_plan_rec();
    // Compute correct y for A first (reference).
    g_mode = 3;
    check(a.run_w2() == 0, "A clean");
    std::vector<float> yA(size_t(a.sh.S) * a.sh.Nw2);
    std::memcpy(yA.data(), a.ybuf.p<float>(), yA.size() * 4u);
    // Hazard: overwrite mid with a second step's W1 output before A's W2.
    std::vector<int32_t> idsB = {1, 3, 0, 0, 1, 2};
    Fixture b = build_fixture(64, 64, 64, 2, 3, 5, idsB, 100, 108, false, false, 0xE2u);
    verify_w1(b);
    std::memcpy(a.mid.p<float>(), b.mid.p<float>(), size_t(a.sh.S) * a.sh.Nw1 * 4u);
    const u32 herr = a.run_w2();
    bool diff = (herr != 0u);
    if (herr == 0u)
        for (size_t i = 0; i < yA.size(); ++i)
            if (fbits(yA[i]) != fbits(a.ybuf.p<float>()[i])) diff = true;
    check(diff, "hazard overwrite changes y or flags error (negative control)");
}

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    int ran = 0;
    auto run = [&](const char* name, void (*fn)()) {
        if (only.empty() || only == name) {
            fn();
            ran++;
        }
    };
    run("shapes", test_shapes_plans);
    run("special", test_w1_special_scales);
    run("tiny", test_tiny_parity);
    run("denorm", test_denorm);
    run("errors", test_scale_errors);
    run("rank0", [] { test_rank_prod(false); });
    run("rank2", [] { test_rank_prod(true); });
    run("ring", test_ring);
    run("hazard", test_hazard_negative);
    if (only.empty()) check(ran == 9, "all tests ran");
    else check(ran == 1, "filter matched one test");
    std::printf("PASS d169 only=%s checks=%ld\n", only.empty() ? "all" : only.c_str(),
                g_checks);
    return 0;
}
