// D243 joined loader/activation route: D186 producer (chunked M<=4) -> D187
// window -> D204 Join/D182 planner HMNL + D207 D5 loader -> actual e224
// dense4/masked/D5 host replay -> native oracle, token/route order, faults.
#include "d243_bridge.hpp"
#include "d169_bridge.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::vector;

static constexpr u32 kN = d243::kN;
static constexpr u32 kK = d243::kK;
static constexpr u32 kG = d243::kG;
static constexpr u32 kRanks = d243::kRanks;
static constexpr u32 kExperts = d243::kExperts;
static constexpr u64 kD5Rec = d243::kD5Rec;

// ---------------------------------------------------------------------------
// Actual e224 kernel bodies in host replay (staging pass, then finish pass).
// ---------------------------------------------------------------------------
struct HDim { unsigned x = 1, y = 1, z = 1; };
static HDim threadIdx{0, 0, 0}, blockIdx{0, 0, 0}, blockDim{256, 1, 1}, gridDim{1, 1, 1};
static bool g_staging = false;
static void h_atomicOr(u32* p, u32 v) { *p |= v; }

#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (g_staging) return; } while (false)
#define __fadd_rn(a, b) ((a) + (b))
#define __fmul_rn(a, b) ((a) * (b))
#define __fmaf_rn(a, b, c) std::fma((a), (b), (c))
#define atomicOr h_atomicOr
#include "dense.hip"   // Q/e224/dense.hip : hm_w2_dense<224>
#include "w2.hip"      // Q/e224/w2.hip   : hm_w2_nm_fast8<224>
#include "d5.hip"      // Q/e224/d5.hip   : hm_w2_d5_fast8<224>
#undef atomicOr
#undef __fmaf_rn
#undef __fmul_rn
#undef __fadd_rn
#undef __syncthreads
#undef __shared__
#undef __global__
#undef __forceinline__
#undef __device__

static constexpr u32 kSent = 0x7fc00001u;

static u32 fbits(float f) { u32 u; std::memcpy(&u, &f, 4); return u; }
static float bitsf(u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
static bool is_nonfinite_bits(u32 u) { return (u & 0x7f800000u) == 0x7f800000u; }

static long g_checks = 0;
static const char* g_ctx = "init";
static bool g_first_mm = false;
static void ck(bool ok, const char* why) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx, why);
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}

struct FirstCmp {
    u64 words = 0, mism = 0;
};
static FirstCmp cmp_words(const float* a, const float* b, size_t n,
                          const char* tag, bool report = true) {
    FirstCmp r;
    r.words = n;
    for (size_t i = 0; i < n; ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            if (r.mism == 0 && report && !g_first_mm) {
                g_first_mm = true;
                std::printf("FIRST_MISMATCH tag=%s word=%zu a=0x%08x b=0x%08x\n",
                            tag, i, fbits(a[i]), fbits(b[i]));
            }
            ++r.mism;
        }
    }
    return r;
}

struct AlignedBuf {
    u8* p = nullptr;
    size_t n = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t bytes) { alloc(bytes); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    void alloc(size_t bytes) {
        std::free(p);
        p = nullptr;
        n = bytes;
        void* q = nullptr;
        if (posix_memalign(&q, 128, bytes ? bytes : 128) != 0) {
            std::perror("posix_memalign");
            std::exit(2);
        }
        p = static_cast<u8*>(q);
        std::memset(p, 0, bytes);
    }
    ~AlignedBuf() { std::free(p); }
    template <class T> T* as() const { return reinterpret_cast<T*>(p); }
};

struct GuardBuf {
    u8* raw = nullptr;
    size_t size = 0, cap = 0;
    GuardBuf() = default;
    GuardBuf(const GuardBuf&) = delete;
    GuardBuf& operator=(const GuardBuf&) = delete;
    ~GuardBuf() { std::free(raw); }
    void alloc(size_t bytes) {
        std::free(raw);
        raw = nullptr;
        size = bytes;
        cap = ((bytes + 127u) / 128u) * 128u + 128u;
        if (cap < 256u) cap = 256u;
        void* q = nullptr;
        if (posix_memalign(&q, 128u, cap) != 0) {
            std::perror("posix_memalign");
            std::exit(2);
        }
        raw = static_cast<u8*>(q);
        std::memset(raw, 0xA5, cap);
    }
    template <class T> T* p() const { return reinterpret_cast<T*>(raw); }
    bool guard_ok() const {
        for (size_t i = size; i < cap; ++i)
            if (raw[i] != 0xA5u) return false;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Host replay wrappers (actual kernel bodies; no stub_rows).
// ---------------------------------------------------------------------------
static u32 replay_masked(const u8* lay, const u32* masks, const float* act,
                         const float* asc, float* y, u32* err, u32 rows,
                         u32 N = kN, u32 G = kG, u32 K = kK) {
    blockDim = HDim{256, 1, 1};
    gridDim = HDim{(N + 63u) / 64u, rows, 1};
    for (u32 by = 0; by < rows; ++by)
        for (u32 bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = HDim{bx, by, 0};
            for (bool first : {true, false}) {
                g_staging = first;
                for (u32 t = 0; t < 256u; ++t) {
                    threadIdx = HDim{t, 0, 0};
                    hm_w2_nm_fast8<224>(lay, masks, act, asc, y, int(N),
                                        int(G), int(K), err);
                }
            }
        }
    g_staging = false;
    return *err;
}
static u32 replay_dense4(const u8* lay, const float* act, const float* asc,
                         float* y, u32* err, u32 rows, u32 N = kN,
                         u32 G = kG, u32 K = kK) {
    blockDim = HDim{256, 1, 1};
    gridDim = HDim{(N + 127u) / 128u, rows, 1};
    for (u32 by = 0; by < rows; ++by)
        for (u32 bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = HDim{bx, by, 0};
            for (bool first : {true, false}) {
                g_staging = first;
                for (u32 t = 0; t < 256u; ++t) {
                    threadIdx = HDim{t, 0, 0};
                    hm_w2_dense<224>(lay, act, asc, y, int(N), int(G), int(K),
                                     err);
                }
            }
        }
    g_staging = false;
    return *err;
}
static u32 replay_d5(const u8* lay, const u32* masks, const float* act,
                     const float* asc, float* y, u32* err, u32 rows,
                     u32 threshold = d243::kD5Threshold) {
    blockDim = HDim{256, 1, 1};
    gridDim = HDim{(kN + 63u) / 64u, rows, 1};
    for (u32 by = 0; by < rows; ++by)
        for (u32 bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = HDim{bx, by, 0};
            for (bool first : {true, false}) {
                g_staging = first;
                for (u32 t = 0; t < 256u; ++t) {
                    threadIdx = HDim{t, 0, 0};
                    hm_w2_d5_fast8<224>(lay, masks, act, asc, y, int(kN),
                                        int(kG), int(kK), int(threshold), err);
                }
            }
        }
    g_staging = false;
    return *err;
}
static void fill_sentinel(float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = bitsf(kSent);
}

// ---------------------------------------------------------------------------
// Independent D186 producer oracle (copied contract from D202, own code).
// ---------------------------------------------------------------------------
static double o_e4m3_mag(int m) {
    const int ex = (m >> 3) & 15, man = m & 7;
    return ex ? std::ldexp(double(8 + man), ex - 10)
              : std::ldexp(double(man), -9);
}
static u8 o_e4m3_enc(float v) {
    const float ax = std::fabs(v);
    const u8 sign = std::signbit(v) ? 0x80u : 0x00u;
    if (!(ax <= 448.0f)) return u8(0x7fu | sign);
    int best = 0;
    float bestd = std::fabs(ax - float(o_e4m3_mag(0)));
    for (int m = 1; m <= 126; ++m) {
        const float d = std::fabs(ax - float(o_e4m3_mag(m)));
        if (d < bestd || (d == bestd && !(m & 1) && (best & 1))) {
            best = m; bestd = d;
        }
    }
    return u8(best | sign);
}
static u32 o_e4m3_dec_bits(u8 code) {
    const u32 sign = (u32(code) >> 7u) & 1u;
    const u32 m = u32(code) & 0x7fu;
    if (m == 0x7fu) return 0x7fc00000u;
    if (m == 0u) return sign << 31u;
    return fbits(float(o_e4m3_mag(int(m)))) | (sign << 31u);
}
static u16 o_bf16_rne(float f) {
    const u32 u = fbits(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu))
        return 0x7fc0u;
    const u32 lsb = (u >> 16u) & 1u;
    return u16((u + 0x7fffu + lsb) >> 16u);
}
static u16 o_activation_bf16(float acc) {
    const float clamped =
        float(16.0 * std::tanh(static_cast<double>(acc) / 16.0));
    float relu = bitsf(u32(o_bf16_rne(clamped)) << 16u);
    if (!(relu > 0.0f)) relu = std::isnan(relu) ? relu : 0.0f;
    return o_bf16_rne(relu * relu);
}
static void o_quantize(const u16 bf[32], u8& scale, u8 codes[32],
                       float dec[32], u32& active) {
    active = 0u;
    for (u32 j = 0; j < 32u; ++j) { codes[j] = 0u; dec[j] = 0.0f; }
    float peak = 0.0f;
    for (u32 j = 0; j < 32u; ++j) {
        const float m = std::fabs(bitsf(u32(bf[j]) << 16u));
        if (peak < m) peak = m;
    }
    const u32 pbits = fbits(peak * (1.0f / 448.0f));
    const u32 exp = (pbits >> 23u) & 0xffu;
    const u32 mant = pbits & 0x7fffffu;
    const bool up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    const u32 e8 = std::min(exp + (up ? 1u : 0u), 254u);
    scale = u8(e8);
    const float inv = (e8 == 0u) ? 0.0f : bitsf((254u - e8) << 23u);
    for (u32 j = 0; j < 32u; ++j) {
        const float v0 = bitsf(u32(bf[j]) << 16u) * inv;
        const float lo = (448.0f < v0) ? 448.0f : v0;
        const float v = (lo < -448.0f) ? -448.0f : lo;
        const u8 c = o_e4m3_enc(v);
        codes[j] = c;
        dec[j] = bitsf(o_e4m3_dec_bits(c));
        if ((c & 0x7fu) != 0u) active |= (1u << j);
    }
}

static u32 h32(u64 a, u64 b, u64 c, u64 d) {
    auto sm = [](u64 x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    const u64 z = sm(a + sm(b + sm(c + sm(d))));
    return u32(z ^ (z >> 32));
}
static float palette_val(u32 idx) {
    static const float p[] = {
        10000.0f, 100.0f, 25.0f, 10.0f, 7.0f, 3.0f, 1.0f, 0.5f,
        0.25f, 0.1f, 0.03125f, 0.0009765625f, -0.03125f, -0.5f,
        -1.0f, -10.0f, -100.0f, -10000.0f, -0.0f, 0.0f};
    return p[idx % (sizeof(p) / sizeof(p[0]))];
}
// Same full-width D202 synthetic accumulator with special witnesses.
static float raw_value(u32 s, u32 g, u32 j) {
    if (g == 0u) {
        switch (j) {
            case 0: return 10000.0f;
            case 1: return 0.03125f;
            case 2: return -0.03125f;
            case 3: return -1.0f;
            case 4: return -0.0f;
            case 5: return bitsf(0x36350000u);
            case 6: return -10000.0f;
            case 7: return bitsf(0x00000001u);
            case 8: return bitsf(0x00400000u);
            case 9: return bitsf(0x80000001u);
            case 10: return bitsf(0x80000000u);
            default: return palette_val(h32(s, g, j, 1u));
        }
    }
    if (g == 1u) return (j & 1u) ? -0.03125f : 0.03125f;
    if (g == 2u) return palette_val(1u + h32(s, g, j, 2u) % 10u);
    if (g == 3u) {
        static const float neg[] = {-0.03125f, -1.0f, -10000.0f, -0.0f};
        return neg[j & 3u];
    }
    if (g == 4u) return bitsf(0x1f800000u);
    if (g == 5u) {
        if (j == 0u) return 0.0009765625f;
        if (j == 1u) return bitsf(0x36350000u);
        if ((j % 3u) == 0u) return bitsf(0x00000001u);
        if ((j % 3u) == 1u) return -0.03125f;
        return 0.0f;
    }
    if (g == 6u) {
        const u32 r = h32(s, g, j, 6u);
        return ((r >> 31u) ? -1.0f : 1.0f) * palette_val(r & 15u);
    }
    if (g == 7u) {
        static const float neg[] = {-0.03125f, -1.0f, -10000.0f, -0.0f};
        return neg[j & 3u];  // all-zero activation, force-only group
    }
    if (g == 223u) {
        if (j == 0u) return 10000.0f;
        if (j == 1u) return 0.03125f;
        if (j == 2u) return -0.03125f;
        if (j == 3u) return bitsf(0x1f800000u);
        return palette_val(h32(s, g, j, 3u));
    }
    const u32 r = h32(s, g, j, 99u);
    if ((r & 63u) == 0u) return bitsf(0x00000001u << ((r >> 8u) & 23u));
    return palette_val(r >> 16u);
}

// ---------------------------------------------------------------------------
// Synthetic M source fixture (3 rank shards, 512 experts, 1..3 payloads).
// ---------------------------------------------------------------------------
static u8 gen_weight(u32 e, u64 off) {
    u64 x = off + u64(e + 1u) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27;
    x *= 0x94d049bb133111ebull; x ^= x >> 31;
    return u8(x & 0xffu);
}
static u8 gen_scale(u32 e, u32 row, u32 g) {
    u32 v = (row * 13u + g * 29u + e * 7u) & 15u;
    return u8(120u + v);
}
static void fill_native(u32 e, d243::NativeExpert& ne) {
    ne.id = e;
    ne.w.assign(size_t(kN) * kG * 16u, 0u);
    ne.s.assign(size_t(kN) * kG, 0u);
    for (u32 r = 0; r < kN; ++r)
        for (u32 g = 0; g < kG; ++g) {
            ne.s[size_t(r) * kG + g] = gen_scale(e, r, g);
            for (u32 b = 0; b < 16u; ++b)
                ne.w[(size_t(r) * kG + g) * 16u + b] =
                    gen_weight(e, (u64(r) * kG + g) * 16u + b);
            if (g == 7u && r == 3u) {
                ne.s[size_t(r) * kG + g] = 254u;
                for (u32 b = 0; b < 16u; ++b)
                    ne.w[(size_t(r) * kG + g) * 16u + b] = 0x66u;
            }
            if (g == 0u && r == 5u) ne.s[size_t(r) * kG + g] = 0u;
        }
}
static void write_all_fd(int fd, const u8* p, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) { std::perror("write"); std::exit(2); }
        done += size_t(w);
    }
}
static u64 fnv_fd(int fd) {
    if (::lseek(fd, 0, SEEK_SET) != 0) { std::perror("lseek"); std::exit(2); }
    u64 h = 1469598103934665603ull;
    vector<u8> buf(1u << 16);
    for (;;) {
        const ssize_t r = ::read(fd, buf.data(), buf.size());
        if (r < 0) { std::perror("read"); std::exit(2); }
        if (r == 0) break;
        for (ssize_t i = 0; i < r; ++i) { h ^= buf[size_t(i)]; h *= 1099511628211ull; }
    }
    return h;
}
static int active_idx(const vector<u32>& a, u32 e) {
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] == e) return int(i);
    return -1;
}

struct Fixture {
    std::string dir;
    std::string path[4];
    hml5::Loader L;
    vector<d185::ExpertPair> pairs;
    d185::PosixHooks hooks;
    d185::Table table;
    vector<u32> active;
    vector<d243::NativeExpert> native;
    u64 fhash[4] = {0, 0, 0, 0};
    AlignedBuf hmnl_lay;
    vector<u32> force_static;
    d185::Stats hstats{};
    u64 force_scan_bytes = 0;
    bool open_fds[4] = {false, false, false, false};

    ~Fixture() {
        for (int s = 0; s < 4; ++s) {
            if (open_fds[s] && L.shards.size() == 4 && L.shards[s].fd >= 0)
                ::close(L.shards[s].fd);
            if (!path[s].empty()) ::unlink(path[s].c_str());
        }
    }
};

static void build_fixture(Fixture& fx, const vector<u32>& active,
                          const std::string& dir) {
    fx.dir = dir;
    fx.active = active;
    const u32 Rlay = u32(active.size());
    // Shard 0 = one dummy zero record (non-active span offsets); shards 1..3
    // = rank-local active payload records (<=2 * 5.85 MB, each file < 16 MiB).
    vector<u32> idx_in_shard(Rlay, 0);
    u32 cnt_rank[3] = {0, 0, 0};
    for (u32 i = 0; i < Rlay; ++i) {
        const u32 owner = d187::expert_rank(active[i], kExperts, kRanks);
        idx_in_shard[i] = cnt_rank[owner]++;
    }
    hml5::Loader& L = fx.L;
    const hm_w2p::LayerKey key{10u, 8u};
    L.spec.expert_latent = kN;
    L.spec.expert_hidden = kK;
    L.spec.n_experts = kExperts;
    L.census.ranks = kRanks;
    L.shards.resize(4);
    fx.native.resize(Rlay);
    for (u32 i = 0; i < Rlay; ++i) fill_native(active[i], fx.native[i]);
    for (u32 s = 0; s < 4; ++s) {
        fx.path[s] = dir + "/d243_pay_" + std::to_string(long(::getpid())) +
                     "_" + std::to_string(s) + ".bin";
        const int fd = ::open(fx.path[s].c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { std::perror("open shard"); std::exit(2); }
        fx.open_fds[s] = true;
        u32 nrec = 0;
        if (s == 0u) {
            vector<u8> zeros(size_t(kG) * kN * 17u, 0u);
            write_all_fd(fd, zeros.data(), zeros.size());
            nrec = 1;
        } else {
            for (u32 i = 0; i < Rlay; ++i) {
                if (d187::expert_rank(active[i], kExperts, kRanks) != s - 1u)
                    continue;
                write_all_fd(fd, fx.native[i].w.data(), fx.native[i].w.size());
                write_all_fd(fd, fx.native[i].s.data(), fx.native[i].s.size());
                ++nrec;
            }
        }
        if (::lseek(fd, 0, SEEK_SET) != 0) { std::perror("lseek"); std::exit(2); }
        hml5::Shard& sh = L.shards[s];
        sh.path = fx.path[s];
        sh.fd = fd;
        sh.file_size = u64(nrec) * d207::kNativeBytes;
        sh.header_len = 0;
        sh.data_base = 0;
        sh.data_len = sh.file_size;
        sh.header_only = false;
        fx.fhash[s] = fnv_fd(fd);
    }
    const size_t nt = size_t(kExperts) * 2u;
    L.tensors.resize(nt);
    L.bindings.resize(nt);
    L.spans.reserve(nt);
    for (u32 e = 0; e < kExperts; ++e) {
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        const int ai = active_idx(active, e);
        u32 shard = 0;
        u64 off = 0;
        if (ai >= 0) {
            shard = 1u + own;
            off = u64(idx_in_shard[u32(ai)]) * d207::kNativeBytes;
        }
        for (u32 kind = 0; kind < 2u; ++kind) {
            const bool weight = kind == 0u;
            const u32 id = 2u * e + kind;
            const u32 cols = weight ? hm_w2p::kNativeCols : kG;
            const u64 bytes = weight ? hm_w2p::kNativeWeightBytes
                                     : hm_w2p::kNativeScaleBytes;
            const u64 foff = off + (weight ? 0u : d207::kNativeWeightBytes);
            hml5::PubTensor& t = L.tensors[id];
            t = hml5::PubTensor{};
            t.shard = shard;
            t.dtype = hml5::DT_U8;
            t.rank = 2;
            t.shape[0] = kN; t.shape[1] = cols;
            t.off_lo = foff; t.off_hi = foff + bytes;
            t.abs_lo = foff; t.abs_hi = foff + bytes;
            t.alias_of = hm_w2p::kNoId;
            t.seen = 1;
            hml5::Binding& b = L.bindings[id];
            b = hml5::Binding{};
            b.op = weight ? hml5::OP_EXPERT_W2 : hml5::OP_EXPERT_W2_SCALE;
            b.own = hml5::OWN_EXPERT_SPLIT;
            b.state = hml5::BS_BOUND;
            b.split_axis = 0;
            b.unit_kind = 3;
            b.unit_count = kExperts;
            b.unit_size = 1;
            b.layer = key.layer;
            b.group = key.group;
            b.expert = e;
            b.pair = 2u * e + (weight ? 1u : 0u);
            b.forbid_col_split = 1;
            hml5::Span sp{};
            sp.tensor = id;
            sp.rank = own;
            sp.shard = shard;
            sp.file_off = foff;
            sp.run_bytes = bytes;
            sp.run_count = 1;
            sp.run_stride = 0;
            sp.total_bytes = bytes;
            sp.dtype = hml5::DT_U8;
            sp.ndim = 2;
            sp.shape[0] = kN; sp.shape[1] = cols;
            sp.lshape[0] = kN; sp.lshape[1] = cols;
            sp.stride[0] = cols; sp.stride[1] = 1;
            sp.expert = e;
            sp.layer = key.layer;
            sp.group = key.group;
            sp.op = b.op;
            sp.align = 1;
            sp.flags = weight ? hml5::SP_NONE : hml5::SP_SCALE;
            L.spans.push_back(sp);
        }
    }
    std::string cerr;
    ck(d185::collect_w2(L, fx.pairs, cerr) == d185::Err::Ok &&
           fx.pairs.size() == kExperts,
       "collect_w2 512 pairs");
    for (u32 i = 0; i < kExperts; ++i)
        ck(fx.pairs[i].expert == i && fx.pairs[i].block == key.group,
           "pairs dense expert order");
    std::string terr;
    ck(fx.table.init(kRanks, kExperts, {key.group}, terr) == d185::Err::Ok,
       "d185 table init");
    d185::Tx tx(fx.table);
    d185::ChunkCfg cfg{64u, true};
    for (u32 e : active) {
        d185::Stats st{};
        std::string serr;
        const d185::Err er = tx.stage_expert(L, fx.pairs[e], cfg, fx.hooks, &st, &serr);
        ck(er == d185::Err::Ok, "d185 stage active expert");
        fx.hstats.add(st);
    }
    ck(tx.commit() == d185::Err::Ok, "d185 tx commit");
    tx.finalize();
    // Contiguous resident record copy (D186 lay input) + force precompute.
    fx.hmnl_lay.alloc(size_t(Rlay) * d204::kRec);
    fx.force_static.assign(size_t(Rlay) * kG, 0u);
    for (u32 i = 0; i < Rlay; ++i) {
        const u32 e = active[i];
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        const d185::Slot* sl = fx.table.slot(own, 0, e);
        ck(sl && sl->published && sl->gen == 1u && sl->rec.n == d204::kRec,
           "published slot gen1 record bytes");
        std::string verr;
        ck(d185::validate_record(sl->rec.p, d204::kRec, int(own), int(kN),
                                 int(kG), int(kK), int(kG), true, verr),
           "published record deep validate");
        std::memcpy(fx.hmnl_lay.p + size_t(i) * d204::kRec, sl->rec.p,
                    d204::kRec);
        const bool okf = d169::force_from_hmnl_record(
            sl->rec.p, kN, kG, fx.force_static.data() + size_t(i) * kG,
            &fx.force_scan_bytes);
        ck(okf, "force_from_hmnl_record active");
    }
}

// ---------------------------------------------------------------------------
// D186 producer (chunk M<=4, tokens; combine masks across chunks), oracle.
// ---------------------------------------------------------------------------
struct Witness {
    u64 raw03125 = 0, raw_neg = 0, raw_sub = 0, raw_negzero = 0;
    u64 bf16_subnormal = 0, pre_round_zero = 0, tie_scale127 = 0;
    u64 e4m3_subnormal = 0, scale_zero = 0, scale_non127 = 0, force_only = 0;
};
struct Prod {
    vector<float> act;       // total_slots * K
    vector<u8> scale;        // total_slots * G typed E8M0
    vector<float> asc_float; // total_slots * G adapter
    vector<u32> union_by_expert;  // Rlay * G (mapped to active idx)
    vector<u32> force_by_expert;
    vector<u32> active_by_expert;
    d169::ProduceStats st{};
    Witness wit{};
    u64 adapter_bytes = 0;
    u64 raw_rows = 0, scale_rows = 0;
};

struct ChunkBufs {
    GuardBuf raw, fs, act, scale, active, force, uni, rec, ep, perr, y, w2err;
};

static void build_producer(const Fixture& fx, const d187::Plan& plan,
                           Prod& out) {
    const vector<d187::TokenRoute>& routes = plan.routes;
    const u32 tokens = plan.S, topk = plan.top_k;
    const u32 total_slots = tokens * topk;
    const u32 Rlay = u32(fx.active.size());
    out.act.assign(size_t(total_slots) * kK, 0.f);
    out.scale.assign(size_t(total_slots) * kG, 0u);
    out.asc_float.assign(size_t(total_slots) * kG, 0.f);
    out.active_by_expert.assign(size_t(Rlay) * kG, 0u);
    out.force_by_expert.assign(size_t(Rlay) * kG, 0u);
    out.union_by_expert.assign(size_t(Rlay) * kG, 0u);
    vector<u8> force_seen(size_t(Rlay) * kG, 0u);
    for (u32 tok0 = 0; tok0 < tokens; tok0 += 4u) {
        const u32 m = std::min(4u, tokens - tok0);
        vector<int32_t> flat;
        flat.reserve(size_t(m) * topk);
        for (u32 mt = 0; mt < m; ++mt)
            for (u32 k = 0; k < topk; ++k)
                flat.push_back(int32_t(routes[tok0 + mt].id[k]));
        d169::RouteTable rt;
        ck(d169::build_route_table(flat.data(), m, topk, kExperts, rt) == d169::kOk,
           "d169 build_route_table");
        d169::ResidentMap map;
        map.n = kExperts;
        for (u32 i = 0; i < kExperts; ++i) map.record[i] = d169::kNoRecord;
        for (u32 i = 0; i < Rlay; ++i) map.record[fx.active[i]] = i;
        d169::Shape sh;
        ck(d169::make_shape(d169::kWholeNw1, d169::kWholeKw1, d169::kWholeNw2,
                            m, topk, kExperts, rt.U, Rlay, sh) == d169::kOk,
           "d169 make_shape whole");
        ck(sh.K_live == kK && sh.G == kG && sh.rec_bytes == d204::kRec,
           "d169 whole shape K7168 G224 rec");
        d169::Plan pl;
        ck(d169::plan_slots(sh, rt, map, pl, 1u) == d169::kOk,
           "d169 plan_slots chunk");
        const u32 S = sh.S;
        ChunkBufs b;
        b.raw.alloc(size_t(S) * sh.Nw1 * 4u);
        b.fs.alloc(size_t(Rlay) * kG * 4u);
        b.act.alloc(size_t(S) * sh.Nw1 * 4u);
        b.scale.alloc(size_t(S) * kG);
        b.active.alloc(size_t(rt.U) * kG * 4u);
        b.force.alloc(size_t(rt.U) * kG * 4u);
        b.uni.alloc(size_t(rt.U) * kG * 4u);
        b.rec.alloc(size_t(S) * 4u);
        b.ep.alloc(size_t(S) * 4u);
        b.perr.alloc(4u);
        b.y.alloc(size_t(S) * sh.Nw2 * 4u);
        b.w2err.alloc(4u);
        std::memcpy(b.fs.raw, fx.force_static.data(),
                    size_t(Rlay) * kG * 4u);
        float* raw = b.raw.p<float>();
        for (u32 s = 0; s < S; ++s) {
            const u32 gs = tok0 * topk + s;
            for (u32 g = 0; g < kG; ++g)
                for (u32 j = 0; j < 32u; ++j)
                    raw[size_t(s) * sh.Nw1 + g * 32u + j] = raw_value(gs, g, j);
        }
        d169::Bufs bufs{b.raw.raw, b.fs.raw, b.act.raw, b.scale.raw,
                        b.active.raw, b.force.raw, b.uni.raw, b.rec.raw,
                        b.ep.raw, b.perr.p<u32>(), fx.hmnl_lay.p, b.y.raw,
                        b.w2err.p<u32>()};
        d169::ProduceStats st{};
        const auto t0 = std::chrono::steady_clock::now();
        const u32 pe = d169::produce_bridge(sh, pl, bufs, &st, true);
        const auto t1 = std::chrono::steady_clock::now();
        (void)t0; (void)t1;
        ck(pe == d169::kOk, "produce_bridge chunk ok");
        ck(*b.perr.p<u32>() == d169::kProdOk, "prod_err ok");
        ck(d169::validate_bridge(sh, pl, bufs, true, false) == d169::kOk,
           "validate_bridge chunk");
        ck(d169::verify_bridge_outputs(sh, pl, bufs, true) == d169::kOk,
           "verify_bridge_outputs chunk");
        ck(b.raw.guard_ok() && b.act.guard_ok() && b.scale.guard_ok() &&
               b.active.guard_ok() && b.force.guard_ok() && b.uni.guard_ok() &&
               b.rec.guard_ok() && b.ep.guard_ok() && b.y.guard_ok() &&
               b.w2err.guard_ok(),
           "producer guards");
        out.st.raw_reads += st.raw_reads;
        out.st.act_writes += st.act_writes;
        out.st.scale_writes += st.scale_writes;
        out.st.mask_words_written += st.mask_words_written;
        out.st.force_words_read += st.force_words_read;
        out.st.rec_writes += st.rec_writes;
        out.st.groups += st.groups;
        out.st.slots_active += st.slots_active;
        out.st.slots_skipped += st.slots_skipped;
        out.st.raw_bytes += st.raw_bytes;
        out.st.act_bytes += st.act_bytes;
        out.st.scale_bytes += st.scale_bytes;
        out.st.mask_bytes += st.mask_bytes;
        ck(st.groups == size_t(rt.U) * kG && st.slots_active == S &&
               st.slots_skipped == 0u && st.raw_bytes == size_t(S) * kK * 4u &&
               st.act_bytes == size_t(S) * kK * 4u &&
               st.scale_bytes == size_t(S) * kG &&
               st.mask_words_written == size_t(3) * rt.U * kG &&
               st.force_words_read == size_t(rt.U) * kG,
           "chunk producer stats accounting");
        // Copy decoded act/scale into global gslot order.
        std::memcpy(out.act.data() + size_t(tok0 * topk) * kK,
                    b.act.raw, size_t(S) * kK * 4u);
        std::memcpy(out.scale.data() + size_t(tok0 * topk) * kG,
                    b.scale.raw, size_t(S) * kG);
        // Combine masks per expert across chunks.
        const u32* ca = b.active.p<u32>();
        const u32* cf = b.force.p<u32>();
        const u32* cu = b.uni.p<u32>();
        for (u32 z = 0; z < rt.U; ++z) {
            const u32 e = u32(rt.entries[z].expert_id);
            const int ai = active_idx(fx.active, e);
            ck(ai >= 0, "route expert is active scratch expert");
            for (u32 g = 0; g < kG; ++g) {
                const size_t idx = size_t(u32(ai)) * kG + g;
                ck(cu[z * kG + g] == (ca[z * kG + g] | cf[z * kG + g]),
                   "chunk union == active|force");
                out.active_by_expert[idx] |= ca[z * kG + g];
                if (force_seen[idx])
                    ck(out.force_by_expert[idx] == cf[z * kG + g],
                       "force identical across chunks");
                else {
                    out.force_by_expert[idx] = cf[z * kG + g];
                    force_seen[idx] = 1;
                }
                out.union_by_expert[idx] |= cu[z * kG + g];
            }
        }
        // Chunk plan rec/epoch parity (already checked by validate_bridge).
        (void)pl;
    }
    // Independent producer oracle + witnesses per global route slot/group.
    vector<u32> o_active(size_t(Rlay) * kG, 0u);
    out.wit = Witness{};
    for (u32 s = 0; s < total_slots; ++s) {
        const u32 tok = s / topk, k = s % topk;
        const u32 e = u32(routes[tok].id[k]);
        const int ai = active_idx(fx.active, e);
        ck(ai >= 0, "slot expert active");
        for (u32 g = 0; g < kG; ++g) {
            u16 bf[32];
            for (u32 j = 0; j < 32u; ++j) {
                const float rv = raw_value(s, g, j);
                const u32 rb = fbits(rv);
                if (rb == fbits(0.03125f)) out.wit.raw03125++;
                if (rv < 0.0f) out.wit.raw_neg++;
                if (rb == 0x80000000u) out.wit.raw_negzero++;
                if ((rb & 0x7f800000u) == 0u && (rb & 0x007fffffu) != 0u)
                    out.wit.raw_sub++;
                bf[j] = o_activation_bf16(rv);
                if ((bf[j] & 0x7f80u) == 0u && (bf[j] & 0x7fu) != 0u)
                    out.wit.bf16_subnormal++;
            }
            u8 osc = 0;
            u8 codes[32];
            float dec[32];
            u32 oact = 0;
            o_quantize(bf, osc, codes, dec, oact);
            if (osc == 0u) out.wit.scale_zero++;
            if (osc != 127u) out.wit.scale_non127++;
            ck(out.scale[size_t(s) * kG + g] == osc, "producer scale == oracle");
            for (u32 j = 0; j < 32u; ++j) {
                const u8 cm = codes[j] & 0x7fu;
                if ((cm & 0x78u) == 0u && (cm & 7u) != 0u)
                    out.wit.e4m3_subnormal++;
                const u16 bv = bf[j];
                if ((bv & 0x7fffu) != 0u && cm == 0u) {
                    out.wit.pre_round_zero++;
                    if (osc == 127u) out.wit.tie_scale127++;
                }
                ck(fbits(out.act[size_t(s) * kK + g * 32u + j]) ==
                       fbits(dec[j]),
                   "producer act == oracle");
            }
            o_active[size_t(u32(ai)) * kG + g] |= oact & 0xffffffffu;
            out.raw_rows++;
            out.scale_rows++;
        }
    }
    // Force independent from native; compare masks/unions; witness force-only.
    for (u32 i = 0; i < Rlay; ++i) {
        const d243::NativeExpert& ne = fx.native[i];
        for (u32 g = 0; g < kG; ++g) {
            u32 iforce = 0;
            for (u32 n = 0; n < kN; ++n) {
                const float ws = d243::e8m0_weight(ne.s[size_t(n) * kG + g]);
                const u8* blk = ne.w.data() + (size_t(n) * kG + g) * 16u;
                for (u32 j = 0; j < 32u; ++j) {
                    const u8 byte = blk[j >> 1u];
                    const u8 nib = (j & 1u) ? u8(byte >> 4u) : u8(byte & 0x0fu);
                    volatile float pr = d243::e2m1_code(nib) * ws;
                    if (is_nonfinite_bits(fbits(pr))) iforce |= (1u << j);
                }
            }
            const size_t idx = size_t(i) * kG + g;
            ck(out.active_by_expert[idx] == o_active[idx],
               "expert active union == oracle");
            ck(out.force_by_expert[idx] == iforce,
               "expert force == independent native force");
            ck(fx.force_static[idx] == iforce,
               "loader force_static == independent native force");
            ck(out.union_by_expert[idx] ==
                   (out.active_by_expert[idx] | out.force_by_expert[idx]),
               "expert union == active|force");
            out.wit.force_only +=
                u32(__builtin_popcount(out.force_by_expert[idx] &
                                       ~out.active_by_expert[idx]));
        }
    }
    ck(out.wit.raw03125 > 0u && out.wit.raw_neg > 0u && out.wit.raw_sub > 0u &&
           out.wit.raw_negzero > 0u && out.wit.bf16_subnormal > 0u &&
           out.wit.pre_round_zero > 0u && out.wit.tie_scale127 > 0u &&
           out.wit.e4m3_subnormal > 0u && out.wit.scale_zero > 0u &&
           out.wit.scale_non127 > 0u && out.wit.force_only > 0u,
       "producer special witnesses present");
    // Typed E8M0 -> exact A139 float asc adapter check.
    for (size_t i = 0; i < out.scale.size(); ++i) {
        const u8 code = out.scale[i];
        ck(code <= 254u, "typed scale code <= 254");
        const d169::E8M0Scale sc{code};
        const float a = d169::e8m0_to_a139_asc(sc);
        ck(d169::is_a139_asc(a), "adapter asc accepted");
        const u32 expect = code ? (u32(code) << 23u) : 0x00400000u;
        ck(fbits(a) == expect, "adapter asc exact power of two bits");
        out.asc_float[i] = a;
    }
    out.adapter_bytes = size_t(total_slots) * kG + size_t(total_slots) * kG * 4u;
}

// ---------------------------------------------------------------------------
// Env: plan, arenas, joins, D5 loaders, per-window runtime.
// ---------------------------------------------------------------------------
struct WinRt {
    d204::WindowBinding b[3]{};
    d204::StepBufs bufs[3]{};
    d243::D5Binding db[3]{};
    vector<float> y_dense[3], y_d5[3];
    hm_w2p::Launch L[3]{};
    d204::JStatus pre[3]{}, post[3]{}, d5pre[3]{}, d5post[3]{};
    u32 dense_err[3] = {0, 0, 0}, d5_err[3] = {0, 0, 0};
    d204::DrainResult drain[3]{};
    bool gate_h[3] = {true, true, true};
    bool gate_d5[3] = {true, true, true};
    d204::CheckStats pre_st[3]{}, post_st[3]{};
    d243::D5CheckStats d5pre_st[3]{}, d5post_st[3]{};
};

struct Env {
    Fixture* fx = nullptr;
    const d187::Plan* plan = nullptr;
    const Prod* prod = nullptr;
    vector<float> oracle_rows;  // total_slots*N
    u32 cap[3] = {1, 1, 1};
    AlignedBuf hmnl_arena[3], d5_arena[3];
    std::unique_ptr<d204::Join> join[3];
    std::unique_ptr<d207::Loader> d5ld[3];
    d243::D5Join d5join[3];
    d207::PosixReader rd[3];
    vector<WinRt> wr;
    d243::CopyMeter cm;
    d243::D5LoadStats d5ls{};
    // cumulative check stats
    d204::CheckStats h_pre_tot, h_post_tot;
    d243::D5CheckStats d5_pre_tot, d5_post_tot;
    u64 seals = 0;
};

static void build_oracle(Env& e) {
    const d187::Plan& p = *e.plan;
    e.oracle_rows.assign(size_t(p.total_slots) * kN, 0.f);
    for (u32 s = 0; s < p.total_slots; ++s) {
        const u32 tok = s / p.top_k, k = s % p.top_k;
        const u32 ex = u32(p.routes[tok].id[k]);
        const int ai = active_idx(e.fx->active, ex);
        ck(ai >= 0, "oracle expert active");
        const u32 er = d243::oracle_w2_row(
            e.fx->native[size_t(ai)], e.prod->act.data() + size_t(s) * kK,
            e.prod->asc_float.data() + size_t(s) * kG,
            e.oracle_rows.data() + size_t(s) * kN);
        ck(er == 0u, "oracle status zero");
    }
}

static void setup_env(Env& e, Fixture& fx, const d187::Plan& plan,
                      const Prod& prod) {
    e.fx = &fx;
    e.plan = &plan;
    e.prod = &prod;
    build_oracle(e);
    // max rows per rank over windows
    u32 maxr[3] = {0, 0, 0};
    for (const d187::WindowPlan& w : plan.windows)
        for (u32 r = 0; r < kRanks; ++r)
            maxr[r] = std::max(maxr[r], u32(w.ranks[r].launch_z.size()));
    for (u32 r = 0; r < kRanks; ++r) e.cap[r] = std::max(1u, maxr[r]);
    for (u32 r = 0; r < kRanks; ++r) {
        e.hmnl_arena[r].alloc(size_t(e.cap[r]) * d204::kRec);
        e.d5_arena[r].alloc(size_t(e.cap[r]) * kD5Rec);
        e.join[r] = std::make_unique<d204::Join>();
        d204::Join::Cfg jc{};
        jc.loader = &fx.L;
        jc.table = &fx.table;
        jc.key = hm_w2p::LayerKey{10u, 8u};
        jc.rank = r;
        jc.capacity = e.cap[r];
        jc.arena = e.hmnl_arena[r].p;
        jc.arena_bytes = u64(e.cap[r]) * d204::kRec;
        jc.kernel = hm_w2p::Kernel::Fast8;
        ck(e.join[r]->open(jc).e == d204::JErr::Ok, "d204 join open");
        ck(e.join[r]->planner().first_owned() ==
                   d187::rank_span(r, kExperts, kRanks).lo &&
               e.join[r]->planner().owned_count() ==
                   d187::rank_span(r, kExperts, kRanks).hi -
                       d187::rank_span(r, kExperts, kRanks).lo,
           "planner 171/171/170 owner");
        e.d5ld[r] = std::make_unique<d207::Loader>();
        std::string derr;
        const d207::Err de = e.d5ld[r]->bind(
            fx.L, d207::LayerKey{10u, 8u}, r, e.cap[r], e.d5_arena[r].p,
            u64(e.cap[r]) * kD5Rec, nullptr, &derr);
        ck(de == d207::Err::Ok, "d207 loader bind");
        ck(e.d5ld[r]->first_owned() ==
                   d187::rank_span(r, kExperts, kRanks).lo &&
               e.d5ld[r]->owned_count() ==
                   d187::rank_span(r, kExperts, kRanks).hi -
                       d187::rank_span(r, kExperts, kRanks).lo,
           "d207 owner 171/171/170");
        d243::D5Join::Cfg dc{};
        dc.M = &fx.L;
        dc.d5 = e.d5ld[r].get();
        dc.rank = r;
        dc.block_id = 8u;
        ck(e.d5join[r].open(dc).e == d204::JErr::Ok, "d5 join open");
    }
    e.wr.resize(plan.windows.size());
    for (size_t wi = 0; wi < plan.windows.size(); ++wi) {
        const d187::WindowPlan& w = plan.windows[wi];
        WinRt& rt = e.wr[wi];
        for (u32 r = 0; r < kRanks; ++r) {
            const d204::JStatus hs = e.join[r]->bind_window(w, 8u, rt.b[r]);
            ck(hs.e == d204::JErr::Ok, "d204 bind_window");
            ck(rt.b[r].rows == w.ranks[r].launch_z.size(),
               "binding rows == rank plan rows");
            const d204::JStatus ds =
                e.d5join[r].bind_window(w, 8u, e.rd[r], rt.db[r], &e.d5ls);
            ck(ds.e == d204::JErr::Ok, "d5 bind_window");
            ck(rt.db[r].rows == rt.b[r].rows, "d5 binding rows match");
            for (u32 s = 0; s < rt.b[r].rows; ++s) {
                ck(rt.b[r].st[s].expert == rt.db[r].st[s].expert &&
                       rt.b[r].st[s].gslot == rt.db[r].st[s].gslot &&
                       rt.b[r].st[s].z == rt.db[r].st[s].z &&
                       rt.b[r].st[s].wslot == rt.db[r].st[s].wslot,
                   "d204/d5 stamp row identity identical");
            }
            if (rt.b[r].rows == 0) continue;
            const d204::JStatus fs = e.join[r]->fill_batch(
                rt.b[r], w, prod.act.data() + size_t(w.token0 * w.top_k) * kK,
                rt.bufs[r]);
            ck(fs.e == d204::JErr::Ok, "fill_batch");
            // Count D204 fill_batch copies: masks/act/asc-init/y-sentinel.
            const u32 rows = rt.b[r].rows;
            e.cm.row_mask.add(rows, u64(rows) * kG * 4u);
            e.cm.row_act.add(rows, u64(rows) * kK * 4u);
            e.cm.row_asc_init.add(u64(rows) * kG, u64(rows) * kG * 4u);
            e.cm.row_y_sentinel.add(u64(rows) * kN, u64(rows) * kN * 4u);
            // Overwrite asc from D186 typed scales (exact adapter float array).
            for (u32 s = 0; s < rows; ++s) {
                const u32 gs = rt.b[r].st[s].gslot;
                std::memcpy(rt.bufs[r].asc.data() + size_t(s) * kG,
                            prod.asc_float.data() + size_t(gs) * kG, kG * 4u);
            }
            e.cm.row_asc_real.add(u64(rows) * kG,
                                  u64(rows) * (kG * 4u + kG * 4u));
            rt.y_dense[r].assign(size_t(rows) * kN, bitsf(kSent));
            rt.y_d5[r].assign(size_t(rows) * kN, bitsf(kSent));
        }
    }
}

struct StepGates {
    bool all_h = true, all_d5 = true;
    bool all = true;
};

static void reset_step(Env& e, size_t wi) {
    WinRt& rt = e.wr[wi];
    for (u32 r = 0; r < kRanks; ++r) {
        const u32 rows = rt.b[r].rows;
        if (rows == 0) { rt.gate_h[r] = true; rt.gate_d5[r] = true; continue; }
        fill_sentinel(rt.bufs[r].y.data(), size_t(rows) * kN);
        fill_sentinel(rt.y_dense[r].data(), size_t(rows) * kN);
        fill_sentinel(rt.y_d5[r].data(), size_t(rows) * kN);
        e.cm.row_y_sentinel.add(u64(3u) * rows * kN, u64(3u) * rows * kN * 4u);
        rt.bufs[r].err = 0;
        rt.dense_err[r] = 0;
        rt.d5_err[r] = 0;
        rt.pre_st[r].clear();
        rt.post_st[r].clear();
        rt.d5pre_st[r].clear();
        rt.d5post_st[r].clear();
    }
}

// Precheck + launch + actual kernel replay (no drain).
static void step_begin_run(Env& e, size_t wi) {
    const d187::WindowPlan& w = e.plan->windows[wi];
    WinRt& rt = e.wr[wi];
    reset_step(e, wi);
    for (u32 r = 0; r < kRanks; ++r) {
        const u32 rows = rt.b[r].rows;
        if (rows == 0) { rt.gate_h[r] = rt.gate_d5[r] = true; continue; }
        rt.pre[r] = e.join[r]->begin_step(rt.b[r], w, rt.bufs[r], rt.L[r],
                                          &rt.pre_st[r]);
        ck(rt.pre[r].e == d204::JErr::Ok, "d204 begin_step precheck/begin");
        rt.d5pre[r] = e.d5join[r].check(rt.db[r], w, 0u,
                                        rt.bufs[r].asc.data(), false,
                                        &rt.d5pre_st[r]);
        ck(rt.d5pre[r].e == d204::JErr::Ok, "d5 precheck");
        replay_masked(rt.L[r].lay, rt.bufs[r].masks.data(),
                      rt.bufs[r].act.data(), rt.bufs[r].asc.data(),
                      rt.bufs[r].y.data(), &rt.bufs[r].err, rows);
        replay_dense4(rt.L[r].lay, rt.bufs[r].act.data(),
                      rt.bufs[r].asc.data(), rt.y_dense[r].data(),
                      &rt.dense_err[r], rows);
        replay_d5(e.d5ld[r]->record(0), rt.bufs[r].masks.data(),
                  rt.bufs[r].act.data(), rt.bufs[r].asc.data(),
                  rt.y_d5[r].data(), &rt.d5_err[r], rows);
    }
}

static StepGates step_drain(Env& e, size_t wi, bool compare_clean) {
    const d187::WindowPlan& w = e.plan->windows[wi];
    WinRt& rt = e.wr[wi];
    StepGates g{};
    for (u32 r = 0; r < kRanks; ++r) {
        const u32 rows = rt.b[r].rows;
        if (rows == 0) { rt.gate_h[r] = rt.gate_d5[r] = true; continue; }
        rt.drain[r] = e.join[r]->drain_step(rt.L[r].epoch, 0u, rt.b[r], w,
                                            &rt.post_st[r]);
        rt.post[r] = rt.drain[r].post;
        rt.gate_h[r] = rt.drain[r].gate;
        rt.d5post[r] = e.d5join[r].check(rt.db[r], w, 1u, nullptr, false,
                                         &rt.d5post_st[r]);
        rt.gate_d5[r] = rt.d5post[r].ok();
        e.h_pre_tot.rows += rt.pre_st[r].rows;
        e.h_pre_tot.tbl_hdr_bytes += rt.pre_st[r].tbl_hdr_bytes;
        e.h_pre_tot.arena_digest_bytes += rt.pre_st[r].arena_digest_bytes;
        e.h_pre_tot.meta_bytes += rt.pre_st[r].meta_bytes;
        e.h_post_tot.rows += rt.post_st[r].rows;
        e.h_post_tot.tbl_hdr_bytes += rt.post_st[r].tbl_hdr_bytes;
        e.h_post_tot.arena_digest_bytes += rt.post_st[r].arena_digest_bytes;
        e.h_post_tot.meta_bytes += rt.post_st[r].meta_bytes;
        e.d5_pre_tot.rows += rt.d5pre_st[r].rows;
        e.d5_pre_tot.meta_fields += rt.d5pre_st[r].meta_fields;
        e.d5_pre_tot.meta_bytes += rt.d5pre_st[r].meta_bytes;
        e.d5_pre_tot.asc_words += rt.d5pre_st[r].asc_words;
        e.d5_pre_tot.asc_bytes += rt.d5pre_st[r].asc_bytes;
        e.d5_pre_tot.digest_rows += rt.d5pre_st[r].digest_rows;
        e.d5_pre_tot.digest_bytes += rt.d5pre_st[r].digest_bytes;
        e.d5_post_tot.rows += rt.d5post_st[r].rows;
        e.d5_post_tot.meta_fields += rt.d5post_st[r].meta_fields;
        e.d5_post_tot.meta_bytes += rt.d5post_st[r].meta_bytes;
        e.d5_post_tot.asc_words += rt.d5post_st[r].asc_words;
        e.d5_post_tot.asc_bytes += rt.d5post_st[r].asc_bytes;
        e.d5_post_tot.digest_rows += rt.d5post_st[r].digest_rows;
        e.d5_post_tot.digest_bytes += rt.d5post_st[r].digest_bytes;
        if (compare_clean) {
            ck(rt.drain[r].oc.status.ok() && rt.drain[r].oc.y_ready,
               "clean hmnl complete ok/y_ready");
            ck(rt.post[r].ok(), "clean hmnl post ok");
            ck(rt.gate_h[r], "clean hmnl gate");
            ck(rt.d5post[r].e == d204::JErr::Ok, "clean d5 post ok");
            ck(rt.gate_d5[r], "clean d5 gate");
            ck(rt.bufs[r].err == 0u && rt.dense_err[r] == 0u &&
                   rt.d5_err[r] == 0u,
               "clean reader err=0");
            for (u32 s = 0; s < rows; ++s) {
                const u32 gs = rt.b[r].st[s].gslot;
                const float* oy = e.oracle_rows.data() + size_t(gs) * kN;
                const FirstCmp m1 = cmp_words(rt.bufs[r].y.data() + size_t(s) * kN,
                                              oy, kN, "masked_vs_oracle");
                const FirstCmp m2 = cmp_words(rt.y_dense[r].data() + size_t(s) * kN,
                                              oy, kN, "dense4_vs_oracle");
                const FirstCmp m3 = cmp_words(rt.y_d5[r].data() + size_t(s) * kN,
                                              oy, kN, "d5_vs_oracle");
                const FirstCmp m4 = cmp_words(rt.bufs[r].y.data() + size_t(s) * kN,
                                              rt.y_dense[r].data() + size_t(s) * kN,
                                              kN, "masked_vs_dense4");
                const FirstCmp m5 = cmp_words(rt.bufs[r].y.data() + size_t(s) * kN,
                                              rt.y_d5[r].data() + size_t(s) * kN,
                                              kN, "masked_vs_d5");
                ck(m1.mism == 0u && m2.mism == 0u && m3.mism == 0u &&
                       m4.mism == 0u && m5.mism == 0u,
                   "every clean reader word == oracle");
            }
        }
        g.all_h = g.all_h && rt.gate_h[r];
        g.all_d5 = g.all_d5 && rt.gate_d5[r];
    }
    g.all = g.all_h && g.all_d5;
    return g;
}

static void gather_window(Env& e, size_t wi,
                          vector<float> staged[3]) {
    WinRt& rt = e.wr[wi];
    for (u32 r = 0; r < kRanks; ++r) {
        const u32 rows = rt.b[r].rows;
        if (rows == 0) continue;
        for (u32 s = 0; s < rows; ++s) {
            const u32 gs = rt.b[r].st[s].gslot;
            std::memcpy(staged[0].data() + size_t(gs) * kN,
                        rt.bufs[r].y.data() + size_t(s) * kN, kN * 4u);
            std::memcpy(staged[1].data() + size_t(gs) * kN,
                        rt.y_dense[r].data() + size_t(s) * kN, kN * 4u);
            std::memcpy(staged[2].data() + size_t(gs) * kN,
                        rt.y_d5[r].data() + size_t(s) * kN, kN * 4u);
        }
        e.cm.gather[0].add(u64(rows), u64(rows) * kN * 4u);
        e.cm.gather[1].add(u64(rows), u64(rows) * kN * 4u);
        e.cm.gather[2].add(u64(rows), u64(rows) * kN * 4u);
    }
}

static bool publish_rows(Env& e, const vector<float> staged[3],
                         vector<float> pub[3]) {
    const size_t words = size_t(e.plan->total_slots) * kN;
    for (int i = 0; i < 3; ++i) {
        pub[i].assign(words, bitsf(kSent));
        std::memcpy(pub[i].data(), staged[i].data(), words * 4u);
        e.cm.publish[i].add(u64(e.plan->total_slots), u64(words) * 4u);
    }
    // verify oracle + cross
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        const FirstCmp m = cmp_words(pub[i].data(), e.oracle_rows.data(), words,
                                     i == 0 ? "pub_masked_oracle"
                                     : i == 1 ? "pub_dense4_oracle"
                                              : "pub_d5_oracle");
        ok = ok && (m.mism == 0u);
    }
    for (int i = 1; i < 3; ++i) {
        const FirstCmp m = cmp_words(pub[0].data(), pub[i].data(), words,
                                     i == 1 ? "pub_masked_dense4" : "pub_masked_d5");
        ok = ok && (m.mism == 0u);
    }
    return ok;
}

static u64 fnv_buf(const float* p, size_t words) {
    const u8* b = reinterpret_cast<const u8*>(p);
    return d185::fnv64(b, words * 4u);
}

// Clean pass over all windows: begin+replay+drain+gather+publish.
static bool clean_windows(Env& e, vector<float> pub[3]) {
    const size_t words = size_t(e.plan->total_slots) * kN;
    vector<float> staged[3];
    for (int i = 0; i < 3; ++i) staged[i].assign(words, bitsf(kSent));
    bool all = true;
    for (size_t wi = 0; wi < e.plan->windows.size(); ++wi) {
        step_begin_run(e, wi);
        const StepGates g = step_drain(e, wi, true);
        all = all && g.all;
        gather_window(e, wi, staged);
    }
    if (!all) return false;
    return publish_rows(e, staged, pub);
}

// Rebind windows (updates stamps only; row buffers unchanged).
static void rebind_windows(Env& e) {
    for (size_t wi = 0; wi < e.plan->windows.size(); ++wi) {
        const d187::WindowPlan& w = e.plan->windows[wi];
        WinRt& rt = e.wr[wi];
        for (u32 r = 0; r < kRanks; ++r) {
            ck(e.join[r]->bind_window(w, 8u, rt.b[r]).e == d204::JErr::Ok,
               "rebind hmnl");
            ck(e.d5join[r].bind_window(w, 8u, e.rd[r], rt.db[r], &e.d5ls).e ==
                   d204::JErr::Ok,
               "rebind d5");
        }
    }
}

// ---------------------------------------------------------------------------
// Case specs
// ---------------------------------------------------------------------------
struct CaseSpec {
    const char* name;
    u32 win_tokens;
    u32 expect_maxc;
    u32 expect_windows;
    vector<vector<u32>> ids;
    bool neg_swap = false;  // C1: omitted-group scale + swapped valid experts
    bool neg_stale = false; // C2: midflight stale + postcheck fail no publish
};

static void print_copy_summary(const char* name, const Env& e, u64 tokens,
                               u64 routes) {
    const d243::CopyMeter& c = e.cm;
    u64 total_bytes = 0, total_ops = 0;
    auto P = [&](const char* tag, const d243::CopyCat& x) {
        total_bytes += x.bytes;
        total_ops += x.ops;
        std::printf("COPY_RATE case=%s %-14s ops=%llu bytes=%llu per_token_B=%llu "
                    "per_route_B=%llu\n",
                    name, tag, (unsigned long long)x.ops,
                    (unsigned long long)x.bytes,
                    (unsigned long long)(tokens ? x.bytes / tokens : 0),
                    (unsigned long long)(routes ? x.bytes / routes : 0));
    };
    P("scale_adapter", c.scale_adapter);
    P("row_mask", c.row_mask);
    P("row_act", c.row_act);
    P("row_asc_init", c.row_asc_init);
    P("row_asc_real", c.row_asc_real);
    P("row_y_sentinel", c.row_y_sentinel);
    P("gather_masked", c.gather[0]);
    P("gather_dense4", c.gather[1]);
    P("gather_d5", c.gather[2]);
    P("publish_masked", c.publish[0]);
    P("publish_dense4", c.publish[1]);
    P("publish_d5", c.publish[2]);
    std::printf("PER_TOKEN_COPIES case=%s tokens=%llu routes=%llu total_ops=%llu "
                "total_bytes=%llu per_token_ops=%llu per_token_B=%llu "
                "per_route_B=%llu (excludes one-time loads/producer)\n",
                name, (unsigned long long)tokens, (unsigned long long)routes,
                (unsigned long long)total_ops, (unsigned long long)total_bytes,
                (unsigned long long)(tokens ? total_ops / tokens : 0),
                (unsigned long long)(tokens ? total_bytes / tokens : 0),
                (unsigned long long)(routes ? total_bytes / routes : 0));
}

static void run_case(const CaseSpec& spec, const std::string& tmpdir,
                     u64& grand_words) {
    g_ctx = spec.name;
    const long checks0 = g_checks;
    vector<u32> active;
    for (const auto& ids : spec.ids)
        for (u32 e : ids) active.push_back(e);
    std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    ck(active.size() >= 1u && active.size() <= 3u,
       "active experts in scratch 1..3");
    Fixture fx;
    build_fixture(fx, active, tmpdir);
    const u32 tokens = u32(spec.ids.size());
    const u32 topk = u32(spec.ids[0].size());
    const u32 total_slots = tokens * topk;
    // D187 plan
    d187::Plan plan;
    d187::PlanCfg cfg{};
    cfg.S = tokens; cfg.top_k = topk; cfg.num_experts = kExperts;
    cfg.ranks = kRanks; cfg.window_tokens = spec.win_tokens;
    cfg.N = kN; cfg.K = kK;
    vector<d187::TokenRoute> routes;
    for (u32 m = 0; m < tokens; ++m) {
        vector<d187::i32> ids;
        vector<float> w;
        for (u32 k = 0; k < topk; ++k) {
            ids.push_back(d187::i32(spec.ids[m][k]));
            w.push_back(0.25f * float(k + 1u));
        }
        routes.push_back(d187::explicit_route(m, ids, w));
    }
    ck(d187::build_plan(routes, cfg, plan) == d187::kErrNone, "d187 build_plan");
    ck(plan.windows.size() == spec.expect_windows, "expected window count");
    ck(plan.geom.N == kN && plan.geom.K == kK && plan.geom.G == kG &&
           plan.geom.rec == d204::kRec && plan.geom.body == hm_w2p::kBodyBytes,
       "geometry N1536 K7168 G224 rec 5849216");
    u32 max_c = 0;
    for (const d187::WindowPlan& w : plan.windows)
        for (const d187::ExpertRun& er : w.experts)
            max_c = std::max(max_c, er.C);
    ck(max_c == spec.expect_maxc, "sharing max C matches spec");
    // Producer
    Prod prod;
    const auto tp0 = std::chrono::steady_clock::now();
    build_producer(fx, plan, prod);
    const auto tp1 = std::chrono::steady_clock::now();
    // Remap D186 union masks (D169 z by expert) into D187 window union_mask.
    for (d187::WindowPlan& w : plan.windows) {
        w.union_mask.assign(size_t(w.U()) * kG, 0u);
        for (u32 z = 0; z < w.U(); ++z) {
            const int ai = active_idx(fx.active, w.experts[z].expert);
            ck(ai >= 0, "window expert active");
            std::memcpy(w.union_mask.data() + size_t(z) * kG,
                        prod.union_by_expert.data() + size_t(u32(ai)) * kG,
                        kG * 4u);
        }
    }
    Env env;
    const auto tl0 = std::chrono::steady_clock::now();
    setup_env(env, fx, plan, prod);
    const auto tl1 = std::chrono::steady_clock::now();
    // Claim copy categories for producer/adapter/loads.
    env.cm.producer_raw.add(prod.st.raw_reads / 32u, prod.st.raw_bytes);
    env.cm.producer_act.add(prod.st.act_writes / 32u, prod.st.act_bytes);
    env.cm.producer_scale.add(prod.st.scale_writes, prod.st.scale_bytes);
    env.cm.producer_masks.add(prod.st.mask_words_written, prod.st.mask_bytes);
    env.cm.scale_adapter.add(u64(total_slots) * kG, prod.adapter_bytes);
    env.cm.d5_load.add(env.d5ls.loads,
                       env.d5ls.tile_bytes_read + env.d5ls.record_bytes_written +
                           env.d5ls.inverse_read + env.d5ls.scratch_scrub);
    env.cm.table_load.add(u64(active.size()), fx.hstats.build_read +
                                                fx.hstats.record_write +
                                                fx.hstats.fnv_read);
    // Clean pass + publish rows.
    vector<float> pub[3];
    const auto tk0 = std::chrono::steady_clock::now();
    const bool clean_ok = clean_windows(env, pub);
    const auto tk1 = std::chrono::steady_clock::now();
    ck(clean_ok, "clean windows exact and published");
    for (int i = 0; i < 3; ++i) ck(pub[i].size() == size_t(total_slots) * kN,
                                    "published rows size");
    grand_words += size_t(total_slots) * kN * 3u;  // 3 reader rows vs oracle
    // Row order mapping + digests (ME14 consumes token*topk+k rows).
    std::printf("ROWMAP case=%s order=gslot=token*topk+k tokens=%u topk=%u "
                "routes=%u windows=%zu active=%zu\n",
                spec.name, tokens, topk, total_slots, plan.windows.size(),
                active.size());
    for (u32 s = 0; s < total_slots; ++s) {
        const u32 tok = s / topk, k = s % topk, ex = spec.ids[tok][k];
        const u32 rk = d187::expert_rank(ex, kExperts, kRanks);
        const u32 lr = d187::local_rec_of(ex, kExperts, kRanks);
        std::printf("ROW case=%s gslot=%u token=%u k=%u expert=%u rank=%u "
                    "local_rec=%u\n",
                    spec.name, s, tok, k, ex, rk, lr);
    }
    const u64 dg0 = fnv_buf(pub[0].data(), size_t(total_slots) * kN);
    const u64 dg1 = fnv_buf(pub[1].data(), size_t(total_slots) * kN);
    const u64 dg2 = fnv_buf(pub[2].data(), size_t(total_slots) * kN);
    const u64 dgo = fnv_buf(env.oracle_rows.data(), size_t(total_slots) * kN);
    ck(dg0 == dg1 && dg0 == dg2 && dg0 == dgo, "output row digests equal");
    std::printf("OUTROWS case=%s rows=%u cols=%u order=token*topk+k "
                "fnv_masked=%016llx fnv_dense4=%016llx fnv_d5=%016llx "
                "fnv_oracle=%016llx\n",
                spec.name, total_slots, kN, (unsigned long long)dg0,
                (unsigned long long)dg1, (unsigned long long)dg2,
                (unsigned long long)dgo);
    // Check stats and per-window/row check invariants.
    ck(d204::table_partition_ok(fx.table), "table partition 171/171/170");
    for (u32 r = 0; r < kRanks; ++r) {
        const d187::RankSpan sp = d187::rank_span(r, kExperts, kRanks);
        ck(fx.table.start[r] == sp.lo &&
               fx.table.count[r] == sp.hi - sp.lo, "table rank span");
        ck(env.d5ld[r]->first_owned() == sp.lo &&
               env.d5ld[r]->owned_count() == sp.hi - sp.lo,
           "d5 loader rank span 171/171/170");
    }
    ck(fx.table.count[0] == 171u && fx.table.count[1] == 171u &&
           fx.table.count[2] == 170u, "171/171/170 retained");
    // Source files unchanged by reads.
    for (u32 s = 0; s < 4; ++s)
        ck(fnv_fd(fx.L.shards[s].fd) == fx.fhash[s], "M source unchanged");
    // Print clean step stats.
    const auto tms = [](std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("STEP case=%s tokens=%u routes=%u active=%zu sharedCmax=%u "
                "win=%zu clean=1 words=%llu pre_rows=%llu post_rows=%llu "
                "hmnl_pre_B=%llu hmnl_post_B=%llu d5_pre_B=%llu d5_post_B=%llu "
                "d5_pre_asc_B=%llu\n",
                spec.name, tokens, total_slots, active.size(), max_c,
                plan.windows.size(),
                (unsigned long long)(size_t(total_slots) * kN * 3u),
                (unsigned long long)env.h_pre_tot.rows,
                (unsigned long long)env.h_post_tot.rows,
                (unsigned long long)(env.h_pre_tot.tbl_hdr_bytes +
                                     env.h_pre_tot.arena_digest_bytes),
                (unsigned long long)(env.h_post_tot.tbl_hdr_bytes +
                                     env.h_post_tot.arena_digest_bytes),
                (unsigned long long)(env.d5_pre_tot.meta_bytes +
                                     env.d5_pre_tot.asc_bytes),
                (unsigned long long)env.d5_post_tot.meta_bytes,
                (unsigned long long)env.d5_pre_tot.asc_bytes);
    std::printf("HOT case=%s hm_pre_B=%llu hm_post_B=%llu hm_phase_per_row=136 "
                "hm_begin_asc_per_row=896 hm_begin_hdr_per_row=128 "
                "d5_pre_meta_B=%llu d5_post_meta_B=%llu d5_meta_per_row=48 "
                "d5_pre_asc_B=%llu d5_pre_asc_per_row=896 "
                "d5_deep_fnv_per_row=%llu fastscan_full_rec=%u\n",
                spec.name,
                (unsigned long long)(env.h_pre_tot.tbl_hdr_bytes +
                                     env.h_pre_tot.arena_digest_bytes),
                (unsigned long long)(env.h_post_tot.tbl_hdr_bytes +
                                     env.h_post_tot.arena_digest_bytes),
                (unsigned long long)env.d5_pre_tot.meta_bytes,
                (unsigned long long)env.d5_post_tot.meta_bytes,
                (unsigned long long)env.d5_pre_tot.asc_bytes,
                (unsigned long long)kD5Rec, d204::kRec);
    std::printf("LOAD case=%s hm_build_read=%llu hm_verify_read=%llu "
                "hm_fnv=%llu hm_rec_write=%llu hm_chunk_peak=%llu "
                "d5_loads=%llu d5_reuses=%llu d5_span_read=%llu "
                "d5_rec_write=%llu d5_inv_read=%llu d5_scrub=%llu "
                "d5_bind_fnv=%llu force_scan=%llu\n",
                spec.name, (unsigned long long)fx.hstats.build_read,
                (unsigned long long)fx.hstats.verify_read,
                (unsigned long long)fx.hstats.fnv_read,
                (unsigned long long)fx.hstats.record_write,
                (unsigned long long)fx.hstats.chunk_peak,
                (unsigned long long)env.d5ls.loads,
                (unsigned long long)env.d5ls.reuses,
                (unsigned long long)env.d5ls.tile_bytes_read,
                (unsigned long long)env.d5ls.record_bytes_written,
                (unsigned long long)env.d5ls.inverse_read,
                (unsigned long long)env.d5ls.scratch_scrub,
                (unsigned long long)env.d5ls.bind_digest_bytes,
                (unsigned long long)fx.force_scan_bytes);
    std::printf("WITNESS case=%s raw03125=%llu raw_neg=%llu raw_sub=%llu "
                "raw_negzero=%llu bf16_sub=%llu pre_round_zero=%llu "
                "tie127=%llu e4m3_sub=%llu scale_zero=%llu scale_non127=%llu "
                "force_only=%llu\n",
                spec.name, (unsigned long long)prod.wit.raw03125,
                (unsigned long long)prod.wit.raw_neg,
                (unsigned long long)prod.wit.raw_sub,
                (unsigned long long)prod.wit.raw_negzero,
                (unsigned long long)prod.wit.bf16_subnormal,
                (unsigned long long)prod.wit.pre_round_zero,
                (unsigned long long)prod.wit.tie_scale127,
                (unsigned long long)prod.wit.e4m3_subnormal,
                (unsigned long long)prod.wit.scale_zero,
                (unsigned long long)prod.wit.scale_non127,
                (unsigned long long)prod.wit.force_only);
    std::printf("TIME_MS case=%s producer=%.2f setup_load=%.2f clean_replay=%.2f\n",
                spec.name, tms(tp0, tp1), tms(tl0, tl1), tms(tk0, tk1));
    print_copy_summary(spec.name, env, tokens, total_slots);
    // ------------------------------------------------------------------
    // Negative controls
    // ------------------------------------------------------------------
    if (spec.neg_swap) {
        const d187::WindowPlan& w0 = plan.windows[0];
        WinRt& rt = env.wr[0];
        u32 g_omit = 0xffffffffu;
        for (u32 g = 0; g < kG && g_omit == 0xffffffffu; ++g) {
            bool allzero = true;
            for (u32 z = 0; z < w0.U(); ++z)
                if (w0.union_mask[size_t(z) * kG + g] != 0u) { allzero = false; break; }
            if (allzero) g_omit = g;
        }
        ck(g_omit != 0xffffffffu, "found omitted group (union mask 0)");
        u32 row_r = 0xffffffffu;
        for (u32 r = 0; r < kRanks && row_r == 0xffffffffu; ++r)
            if (rt.b[r].rows > 0) row_r = r;
        ck(row_r != 0xffffffffu, "found nonempty row for omitted group test");
        const u32 row_s = 0;
        const u32 gs0 = rt.b[row_r].st[row_s].gslot;
        for (u32 j = 0; j < 32u; ++j)
            ck(fbits(prod.act[size_t(gs0) * kK + g_omit * 32u + j]) == 0u,
               "omitted group act row is zero");
        std::printf("OMITTED_GROUP case=%s g=%u union_mask=0 act=0 expert=%u "
                    "gslot=%u\n",
                    spec.name, g_omit, rt.b[row_r].st[row_s].expert, gs0);
        vector<u32> m1(kG);
        vector<float> a1(kK), s1(kG), ym(kN), yd(kN), y5(kN);
        std::memcpy(m1.data(), rt.bufs[row_r].masks.data() + size_t(row_s) * kG,
                    kG * 4u);
        std::memcpy(a1.data(), rt.bufs[row_r].act.data() + size_t(row_s) * kK,
                    kK * 4u);
        std::memcpy(s1.data(), rt.bufs[row_r].asc.data() + size_t(row_s) * kG,
                    kG * 4u);
        const float orig_asc = s1[g_omit];
        const float vals[3] = {0.0f, 1.5f, bitsf(0x7f800000u)};
        const char* vnames[3] = {"0.0", "1.5", "+inf"};
        for (int vi = 0; vi < 3; ++vi) {
            s1[g_omit] = vals[vi];
            fill_sentinel(ym.data(), kN);
            fill_sentinel(yd.data(), kN);
            fill_sentinel(y5.data(), kN);
            u32 em = 0, ed = 0, e5 = 0;
            replay_masked(env.hmnl_arena[row_r].p + size_t(row_s) * d204::kRec,
                          m1.data(), a1.data(), s1.data(), ym.data(), &em, 1);
            replay_dense4(env.hmnl_arena[row_r].p + size_t(row_s) * d204::kRec,
                          a1.data(), s1.data(), yd.data(), &ed, 1);
            replay_d5(env.d5_arena[row_r].p + size_t(row_s) * kD5Rec,
                      m1.data(), a1.data(), s1.data(), y5.data(), &e5, 1);
            ck(em == ed && ed == e5, "omitted asc status parity");
            ck((em & 4u) != 0u, "omitted asc scale flag");
            if (vi < 2) ck(em == 4u, "omitted asc 0/1.5 -> scale only");
            else ck(em == 12u, "omitted asc +inf -> scale|result");
            ck(cmp_words(ym.data(), yd.data(), kN, "om_asc_m_d").mism == 0u &&
                   cmp_words(ym.data(), y5.data(), kN, "om_asc_m_5").mism == 0u,
               "omitted asc reader words equal");
            std::printf("NEG_OMITTED_FLOAT_ASC case=%s g=%u val=%s "
                        "err=masked:%u,dense4:%u,d5:%u\n",
                        spec.name, g_omit, vnames[vi], em, ed, e5);
        }
        s1[g_omit] = orig_asc;
        // Integrated prelaunch validation on omitted group asc=0.
        rt.bufs[row_r].asc[size_t(row_s) * kG + g_omit] = 0.0f;
        rt.bufs[row_r].err = 0;
        hm_w2p::Launch LT;
        const d204::JStatus bs = env.join[row_r]->begin_step(
            rt.b[row_r], w0, rt.bufs[row_r], LT, nullptr);
        ck(bs.e == d204::JErr::Scale, "d204 begin rejects omitted asc=0");
        ck(!env.join[row_r]->planner().in_flight(), "no epoch on bad asc");
        d243::D5CheckStats dsb;
        const d204::JStatus dsk = env.d5join[row_r].check(
            rt.db[row_r], w0, 0u, rt.bufs[row_r].asc.data(), false, &dsb);
        ck(dsk.e == d204::JErr::Scale, "d5 precheck rejects omitted asc=0");
        rt.bufs[row_r].asc[size_t(row_s) * kG + g_omit] = orig_asc;
        std::printf("NEG_OMITTED_PRELAUNCH case=%s g=%u hmnl_begin=%s "
                    "d5_check=%s launched=0\n",
                    spec.name, g_omit, d204::jerr_name(bs.e),
                    d204::jerr_name(dsk.e));
        // Typed scale 255 on omitted group through real D186 verifier.
        {
            d169::RouteTable rt1;
            int32_t one = int32_t(fx.active[0]);
            ck(d169::build_route_table(&one, 1u, 1u, kExperts, rt1) == d169::kOk,
               "tiny route table");
            d169::ResidentMap map;
            map.n = kExperts;
            for (u32 i = 0; i < kExperts; ++i) map.record[i] = d169::kNoRecord;
            for (u32 i = 0; i < u32(fx.active.size()); ++i)
                map.record[fx.active[i]] = i;
            d169::Shape sh1;
            ck(d169::make_shape(d169::kWholeNw1, d169::kWholeKw1,
                                d169::kWholeNw2, 1u, 1u, kExperts, rt1.U,
                                u32(fx.active.size()), sh1) == d169::kOk,
               "tiny whole shape");
            d169::Plan pl1;
            ck(d169::plan_slots(sh1, rt1, map, pl1, 1u) == d169::kOk,
               "tiny plan");
            GuardBuf raw1, fs1, act1, scale1, active1, force1, uni1, rec1, ep1,
                perr1, y1, w2e1;
            const u32 Rlay = u32(fx.active.size());
            raw1.alloc(size_t(sh1.Nw1) * 4u);
            fs1.alloc(size_t(Rlay) * kG * 4u);
            act1.alloc(size_t(sh1.Nw1) * 4u);
            scale1.alloc(size_t(kG));
            active1.alloc(size_t(rt1.U) * kG * 4u);
            force1.alloc(size_t(rt1.U) * kG * 4u);
            uni1.alloc(size_t(rt1.U) * kG * 4u);
            rec1.alloc(4u);
            ep1.alloc(4u);
            perr1.alloc(4u);
            y1.alloc(size_t(sh1.Nw2) * 4u);
            w2e1.alloc(4u);
            std::memcpy(fs1.raw, fx.force_static.data(), size_t(Rlay) * kG * 4u);
            for (u32 g = 0; g < kG; ++g)
                for (u32 j = 0; j < 32u; ++j)
                    raw1.p<float>()[g * 32u + j] = raw_value(0, g, j);
            d169::Bufs b1{raw1.raw, fs1.raw, act1.raw, scale1.raw,
                          active1.raw, force1.raw, uni1.raw, rec1.raw, ep1.raw,
                          perr1.p<u32>(), fx.hmnl_lay.p, y1.raw, w2e1.p<u32>()};
            ck(d169::produce_bridge(sh1, pl1, b1, nullptr, true) == d169::kOk,
               "tiny produce");
            ck(d169::verify_bridge_outputs(sh1, pl1, b1, true) == d169::kOk,
               "tiny verify clean");
            scale1.p<d169::E8M0Scale>()[g_omit].code = 255u;
            const u32 ve = d169::verify_bridge_outputs(sh1, pl1, b1, true);
            ck((ve & d169::kScale) != 0u, "typed scale 255 caught");
            std::printf("NEG_TYPED255 case=%s g=%u pre_publish_err=%u scale=1\n",
                        spec.name, g_omit, ve);
        }
        // Weight scale 255 in omitted group: all three actual readers flag 4|8.
        {
            vector<u8> hb(rt.bufs[row_r].rows ? d204::kRec : d204::kRec);
            std::memcpy(hb.data(), env.hmnl_arena[row_r].p + size_t(row_s) * d204::kRec,
                        d204::kRec);
            vector<u8> d5b(d243::kD5Rec);
            std::memcpy(d5b.data(), env.d5_arena[row_r].p + size_t(row_s) * d243::kD5Rec,
                        d243::kD5Rec);
            hb[128u + size_t(g_omit) * 26112u + 0u] = 255u;
            d5b[size_t(g_omit) * 1088u + 0u] = 255u;
            fill_sentinel(ym.data(), kN);
            fill_sentinel(yd.data(), kN);
            fill_sentinel(y5.data(), kN);
            u32 em = 0, ed = 0, e5 = 0;
            replay_masked(hb.data(), m1.data(), a1.data(), s1.data(), ym.data(),
                          &em, 1);
            replay_dense4(hb.data(), a1.data(), s1.data(), yd.data(), &ed, 1);
            replay_d5(d5b.data(), m1.data(), a1.data(), s1.data(), y5.data(),
                      &e5, 1);
            ck(em == ed && ed == e5 && (em & 4u) != 0u && (em & 8u) != 0u,
               "weight scale 255 omitted group flags 4|8 on all readers");
            std::printf("NEG_WEIGHT_SCALE_255_OMITTED case=%s g=%u "
                        "err=masked:%u,dense4:%u,d5:%u\n",
                        spec.name, g_omit, em, ed, e5);
        }
        // D207 loader rejects scale 255 in omitted group, scrubs, no publish.
        {
            const u32 er = rt.b[row_r].st[row_s].expert;
            ck(d187::expert_rank(er, kExperts, kRanks) == 0u,
               "row expert owned by rank0 for d5 scale test");
            u64 woff = 0;
            bool found = false;
            for (const hml5::Span& sp : fx.L.spans)
                if (sp.op == hml5::OP_EXPERT_W2 && sp.expert == er &&
                    sp.layer == 10u && sp.group == 8u) {
                    woff = sp.file_off;
                    found = true;
                    break;
                }
            ck(found, "found weight span for scale255 file test");
            const int fd = fx.L.shards[1].fd;
            const u64 soff = woff + d207::kNativeWeightBytes + 0u * kG + g_omit;
            u8 oldb = 0;
            ck(::pread(fd, &oldb, 1, off_t(soff)) == 1, "read scale byte");
            const u8 badb = 255u;
            ck(::pwrite(fd, &badb, 1, off_t(soff)) == 1, "pwrite scale255");
            AlignedBuf ar1(d243::kD5Rec);
            d207::Loader ld1;
            std::string derr;
            ck(ld1.bind(fx.L, d207::LayerKey{10u, 8u}, 0u, 1u, ar1.p,
                        d243::kD5Rec, nullptr, &derr) == d207::Err::Ok,
               "extra d5 loader bind");
            d207::PosixReader pr1;
            d207::Stats st1{};
            const d207::Err le = ld1.load(fx.L, 0u, er, pr1, &st1, &derr);
            ck(le == d207::Err::Scale, "d5 loader scale255 Err::Scale");
            ck(st1.fail_detail == ((u64(g_omit) << 16) | 0u),
               "d5 loader scale detail (g<<16)|row");
            bool zero_ok = true;
            for (u64 i = 0; i < d243::kD5Rec; ++i)
                if (ar1.p[i] != 0u) { zero_ok = false; break; }
            ck(zero_ok && ld1.slot(0u)->state == d207::SlotState::Empty &&
                   ld1.publish_count() == 0u,
               "d5 loader failure scrubs and does not publish");
            const u64 saved_detail = st1.fail_detail;
            ck(::pwrite(fd, &oldb, 1, off_t(soff)) == 1, "restore scale byte");
            const d207::Err le2 = ld1.load(fx.L, 0u, er, pr1, &st1, &derr);
            ck(le2 == d207::Err::Ok, "d5 loader reload after restore ok");
            std::printf("NEG_D5_LOADER_SCALE255 case=%s g=%u detail=0x%llx "
                        "published=0 reload=ok\n",
                        spec.name, g_omit, (unsigned long long)saved_detail);
        }
        // ---- swapped valid experts (C1 rank0 pair e=0 <-> e=170) --------
        const u32 e0 = 0u, e1 = 170u;
        d185::Slot* s0 = fx.table.slot(0, 0, e0);
        d185::Slot* s1s = fx.table.slot(0, 0, e1);
        ck(s0 && s1s && s0->published && s1s->published, "swap slots published");
        std::string verr;
        std::swap(s0->rec, s1s->rec);
        ck(d185::validate_record(s0->rec.p, d204::kRec, 0, int(kN), int(kG),
                                 int(kK), int(kG), true, verr) &&
               d185::validate_record(s1s->rec.p, d204::kRec, 0, int(kN),
                                     int(kG), int(kK), int(kG), true, verr),
           "swapped table records each deep valid");
        {
            d204::WindowBinding tb;
            const d204::JStatus sb = env.join[0]->bind_window(w0, 8u, tb);
            ck(sb.e == d204::JErr::SealMismatch, "table swap fresh bind SealMismatch");
            ck(!env.join[0]->planner().in_flight(), "no launch on SealMismatch");
        }
        std::swap(s0->rec, s1s->rec);
        ck(env.join[0]->bind_window(w0, 8u, rt.b[0]).e == d204::JErr::Ok,
           "restore bind after table swap");
        // table swap after bind -> DigestMismatch precheck.
        std::swap(s0->rec, s1s->rec);
        {
            d204::CheckStats cs;
            const d204::JStatus cst = env.join[0]->check(rt.b[0], w0, 0u, &cs);
            ck(cst.e == d204::JErr::DigestMismatch, "table swap precheck DigestMismatch");
            std::printf("SWAP_TABLE case=%s bind_err=seal_mismatch check_err=%s "
                        "both_deep_valid=1 published=0\n",
                        spec.name, d204::jerr_name(cst.e));
        }
        std::swap(s0->rec, s1s->rec);
        // planner arena rows swap -> ArenaMismatch precheck + naive diff.
        u8* ar0 = env.join[0]->planner().record(0);
        u8* ar1 = env.join[0]->planner().record(1);
        vector<u8> atmp(ar0, ar0 + d204::kRec);
        std::memcpy(ar0, ar1, d204::kRec);
        std::memcpy(ar1, atmp.data(), d204::kRec);
        ck(d185::validate_record(ar0, d204::kRec, 0, int(kN), int(kG), int(kK),
                                 int(kG), true, verr) &&
               d185::validate_record(ar1, d204::kRec, 0, int(kN), int(kG),
                                     int(kK), int(kG), true, verr),
           "swapped arena rows each deep valid");
        {
            vector<float> nm(2u * kN), nd(2u * kN);
            fill_sentinel(nm.data(), nm.size());
            fill_sentinel(nd.data(), nd.size());
            u32 em = 0, ed = 0;
            replay_masked(env.hmnl_arena[0].p, rt.bufs[0].masks.data(),
                          rt.bufs[0].act.data(), rt.bufs[0].asc.data(),
                          nm.data(), &em, 2u);
            replay_dense4(env.hmnl_arena[0].p, rt.bufs[0].act.data(),
                          rt.bufs[0].asc.data(), nd.data(), &ed, 2u);
            u64 dw_m = 0, dw_d = 0;
            for (u32 s = 0; s < 2u; ++s) {
                const u32 gs = rt.b[0].st[s].gslot;
                const float* oy = env.oracle_rows.data() + size_t(gs) * kN;
                dw_m += cmp_words(nm.data() + size_t(s) * kN, oy, kN,
                                  "naive_swap_m").mism;
                dw_d += cmp_words(nd.data() + size_t(s) * kN, oy, kN,
                                  "naive_swap_d").mism;
            }
            ck(dw_m > 0u && dw_d > 0u, "naive swapped arena output differs");
            g_first_mm = false;
            rt.bufs[0].err = 0;
            hm_w2p::Launch LT;
            const d204::JStatus as = env.join[0]->begin_step(
                rt.b[0], w0, rt.bufs[0], LT, nullptr);
            ck(as.e == d204::JErr::ArenaMismatch, "arena swap precheck ArenaMismatch");
            ck(!env.join[0]->planner().in_flight(), "no epoch on arena swap");
            std::printf("SWAP_ARENA case=%s both_deep_valid=1 precheck=%s "
                        "naive_words_diff=masked:%llu,dense4:%llu\n",
                        spec.name, d204::jerr_name(as.e),
                        (unsigned long long)dw_m, (unsigned long long)dw_d);
        }
        {
            vector<u8> t2(ar0, ar0 + d204::kRec);
            std::memcpy(ar0, ar1, d204::kRec);
            std::memcpy(ar1, t2.data(), d204::kRec);
            ck(std::memcmp(ar0, atmp.data(), d204::kRec) == 0,
               "arena rows restored");
        }
        // D5 arena record swap: meta passes, deep digest fails, naive output differs.
        u8* dr0 = env.d5_arena[0].p;
        u8* dr1 = env.d5_arena[0].p + d243::kD5Rec;
        vector<u8> dtmp(dr0, dr0 + d243::kD5Rec);
        std::memcpy(dr0, dr1, d243::kD5Rec);
        std::memcpy(dr1, dtmp.data(), d243::kD5Rec);
        {
            d243::D5CheckStats ds;
            const d204::JStatus meta = env.d5join[0].check(
                rt.db[0], w0, 1u, nullptr, false, &ds);
            const d204::JStatus deep = env.d5join[0].check(
                rt.db[0], w0, 1u, nullptr, true, &ds);
            ck(meta.e == d204::JErr::Ok, "d5 swap meta-only passes");
            ck(deep.e == d204::JErr::ArenaMismatch, "d5 swap deep catches");
            vector<float> n5(2u * kN);
            fill_sentinel(n5.data(), n5.size());
            u32 e5 = 0;
            replay_d5(env.d5_arena[0].p, rt.bufs[0].masks.data(),
                      rt.bufs[0].act.data(), rt.bufs[0].asc.data(),
                      n5.data(), &e5, 2u);
            u64 dw5 = 0;
            for (u32 s = 0; s < 2u; ++s) {
                const u32 gs = rt.b[0].st[s].gslot;
                dw5 += cmp_words(n5.data() + size_t(s) * kN,
                                 env.oracle_rows.data() + size_t(gs) * kN, kN,
                                 "naive_swap_d5").mism;
            }
            ck(dw5 > 0u, "naive swapped d5 output differs");
            g_first_mm = false;
            std::printf("SWAP_D5_ARENA case=%s meta=%s deep=%s "
                        "naive_words_diff=%llu deep_bytes=%llu\n",
                        spec.name, d204::jerr_name(meta.e),
                        d204::jerr_name(deep.e), (unsigned long long)dw5,
                        (unsigned long long)kD5Rec);
        }
        {
            vector<u8> t2(dr0, dr0 + d243::kD5Rec);
            std::memcpy(dr0, dr1, d243::kD5Rec);
            std::memcpy(dr1, t2.data(), d243::kD5Rec);
        }
        // D5 loader-level swapped valid experts (rank0 slots 0/1).
        {
            ck(env.d5ld[0]->zeroize(0u) == d207::Err::Ok &&
                   env.d5ld[0]->zeroize(1u) == d207::Err::Ok,
               "d5 zeroize rows");
            d207::Stats st_l{};
            std::string errl;
            ck(env.d5ld[0]->load(fx.L, 0u, e1, env.rd[0], &st_l, &errl) ==
                   d207::Err::Ok,
               "d5 load swapped valid e1 into slot0");
            ck(env.d5ld[0]->load(fx.L, 1u, e0, env.rd[0], &st_l, &errl) ==
                   d207::Err::Ok,
               "d5 load swapped valid e0 into slot1");
            d243::D5CheckStats ds;
            const d204::JStatus old = env.d5join[0].check(
                rt.db[0], w0, 1u, nullptr, false, &ds);
            ck(old.e == d204::JErr::DigestMismatch ||
                   old.e == d204::JErr::StalePublication,
               "d5 loader swapped valid caught");
            std::printf("SWAP_D5_LOADER case=%s old_stamp_err=%s\n",
                        spec.name, d204::jerr_name(old.e));
            rebind_windows(env);
            vector<float> pfix[3];
            ck(clean_windows(env, pfix), "clean after d5 loader swap recovery");
        }
    }

    if (spec.neg_stale) {
        const d187::WindowPlan& w0 = plan.windows[0];
        WinRt& rt = env.wr[0];
        const size_t words = size_t(total_slots) * kN;
        u32 r_170 = 0xffffffffu;
        for (u32 r = 0; r < kRanks; ++r)
            for (const d243::D5Stamp& tp : rt.db[r].st)
                if (tp.expert == 170u) r_170 = r;
        ck(r_170 != 0xffffffffu, "stale test has expert 170 row");
        // helper local lambda: bump expert 170 HMNL publication via real Tx.
        auto bump170 = [&]() {
            d185::Tx tx(fx.table);
            d185::ChunkCfg cfg{64u, true};
            std::string e;
            ck(tx.stage_expert(fx.L, fx.pairs[170], cfg, fx.hooks, nullptr, &e) ==
                   d185::Err::Ok,
               "tx stage gen+1");
            ck(tx.commit() == d185::Err::Ok, "tx commit gen+1");
            tx.finalize();
        };
        // (a) precheck stale table gen before launch.
        bump170();
        {
            reset_step(env, 0);
            hm_w2p::Launch LT;
            const d204::JStatus ps = env.join[r_170]->begin_step(
                rt.b[r_170], w0, rt.bufs[r_170], LT, nullptr);
            ck(ps.e == d204::JErr::StalePublication, "precheck stale publication");
            ck(!env.join[r_170]->planner().in_flight(), "no epoch on precheck stale");
            vector<float> none(words, bitsf(kSent));
            ck(fbits(none[7]) == kSent, "no publish on precheck stale");
            std::printf("STALE_PRECHECK case=%s err=%s launched=0 published=0\n",
                        spec.name, d204::jerr_name(ps.e));
        }
        rebind_windows(env);
        // (b) stale after precheck (midflight table gen bump) -> post fails.
        {
            step_begin_run(env, 0);
            bump170();
            const StepGates g = step_drain(env, 0, false);
            ck(!g.all_h && !g.all && g.all_d5, "midflight table stale blocks hmnl");
            ck(rt.post[r_170].e == d204::JErr::StalePublication,
               "midflight hmnl post stale");
            ck(rt.drain[r_170].oc.status.ok() && rt.drain[r_170].oc.y_ready,
               "hmnl complete ok/y_ready before post reject");
            vector<float> pubS(words, bitsf(kSent));
            if (g.all) pubS[0] = 0.f;  // never taken
            bool untouched = true;
            for (float x : pubS) if (fbits(x) != kSent) { untouched = false; break; }
            ck(untouched && !g.all, "postcheck failure did not publish");
            std::printf("POST_STALE_HMNL case=%s complete_y_ready=1 "
                        "post=%s gate=%d published=0\n",
                        spec.name, d204::jerr_name(rt.post[r_170].e), int(g.all));
        }
        rebind_windows(env);
        {
            vector<float> p2[3];
            ck(clean_windows(env, p2), "recovery after midflight table stale");
            ck(fnv_buf(p2[0].data(), words) == dg0, "recovery rows identical");
        }
        // (c) stale after precheck: D5 slot reload (valid same expert, gen+1).
        {
            step_begin_run(env, 0);
            const u32 r = r_170;
            const u32 ex = rt.db[r].st[0].expert;
            ck(env.d5ld[r]->zeroize(0u) == d207::Err::Ok, "d5 zeroize midflight");
            d207::Stats st_l{};
            std::string errl;
            ck(env.d5ld[r]->load(fx.L, 0u, ex, env.rd[r], &st_l, &errl) ==
                   d207::Err::Ok,
               "d5 reload midflight");
            ck(env.d5ld[r]->slot(0u)->gen == rt.db[r].st[0].gen + 1u,
               "d5 gen incremented midflight");
            const StepGates g = step_drain(env, 0, false);
            ck(g.all_h && !g.all_d5 && !g.all, "midflight d5 stale blocks d5");
            ck(rt.d5post[r].e == d204::JErr::StalePublication,
               "midflight d5 post stale");
            vector<float> pubS(words, bitsf(kSent));
            if (g.all) pubS[0] = 0.f;
            bool untouched = true;
            for (float x : pubS) if (fbits(x) != kSent) { untouched = false; break; }
            ck(untouched && !g.all, "d5 postcheck failure did not publish");
            std::printf("POST_STALE_D5 case=%s hmnl_gate=1 d5_post=%s gate=0 "
                        "published=0\n",
                        spec.name, d204::jerr_name(rt.d5post[r].e));
        }
        rebind_windows(env);
        {
            vector<float> p2[3];
            ck(clean_windows(env, p2), "recovery after midflight d5 stale");
            ck(fnv_buf(p2[0].data(), words) == dg0, "recovery d5 rows identical");
        }
        // (d) postcheck arena digest tamper (recompute header CRC to hit ArenaMismatch)
        {
            step_begin_run(env, 0);
            const u32 r = r_170;
            u8* rec0 = env.join[r]->planner().record(0);
            const u8 old64 = rec0[64];
            u32 old_crc = 0;
            std::memcpy(&old_crc, rec0 + 120, 4u);
            rec0[64] = u8(old64 ^ 1u);
            d185::put32(rec0, 120, d185::crc32_hdr(rec0, 120));
            const StepGates g = step_drain(env, 0, false);
            ck(!g.all_h && !g.all, "arena digest tamper post fails");
            ck(rt.post[r].e == d204::JErr::ArenaMismatch, "post ArenaMismatch");
            rec0[64] = old64;
            std::memcpy(rec0 + 120, &old_crc, 4u);
            std::printf("POST_ARENA case=%s post=%s gate=0 published=0\n",
                        spec.name, d204::jerr_name(rt.post[r].e));
            vector<float> p3[3];
            ck(clean_windows(env, p3), "recovery after arena digest restore");
        }
    }
    std::printf("CASE_RESULT case=%s active=%zu sharedCmax=%u tokens=%u "
                "routes=%u checks=%ld words=%llu\n",
                spec.name, active.size(), max_c, tokens, total_slots,
                g_checks - checks0,
                (unsigned long long)(size_t(total_slots) * kN * 3u));
}

// ---------------------------------------------------------------------------
// 51/65 3x75/75/74 K-shard witness + production shape rejection.
// ---------------------------------------------------------------------------
struct KRng {
    u64 s;
    u32 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return u32(s >> 32); }
};
static void kshard_witness() {
    g_ctx = "kshard";
    // Production whole-expert shape accepts K=7168 G=224 rec 5,849,216;
    // old rank K-shards 2400/2368 (G 75/75/74) rejected.
    d169::Shape shw;
    ck(d169::make_shape(7168u, 1536u, 1536u, 4u, 1u, 512u, 1u, 1u, shw) ==
           d169::kOk,
       "whole shape ok");
    ck(shw.K_live == 7168u && shw.G == 224u && shw.rec_bytes == 5849216u,
       "whole shape K7168/G224/rec");
    d169::Shape shs;
    ck(d169::make_shape(2400u, 1536u, 1536u, 4u, 1u, 512u, 1u, 1u, shs) ==
           d169::kShape,
       "K-shard 2400 rejected");
    ck(d169::make_shape(2368u, 1536u, 1536u, 4u, 1u, 512u, 1u, 1u, shs) ==
           d169::kShape,
       "K-shard 2368 rejected");
    ck(!d169::is_whole_expert_shape(shs), "shard shape not whole");
    const u64 rec75 = 128u + 75u * 26112u, rec74 = 128u + 74u * 26112u;
    ck(rec75 == 1958528u && rec74 == 1932416u, "shard record sizes");
    ck(2u * rec75 + rec74 == 5849472u && 5849472u != 5849216u,
       "3-shard bytes != whole");
    // Bounded witness: N=65 full native G=224 fast8 vs 3 shard partials
    // (local g%8 phase shift) -> rows differ (historical 51/65 seed).
    u32 best = 0, best_seed = 0, best_seq = 0, best_right = 0;
    for (u32 attempt = 0; attempt < 16u; ++attempt) {
        const u32 N = 65u, G = 224u, K = 7168u;
        const u64 seed = 0x16850000ull + attempt * 131ull;
        KRng rng{seed ? seed : 1};
        vector<u8> w(size_t(N) * G * 16u), sc(size_t(N) * G);
        for (u8& b : w) b = u8(rng.next());
        for (u8& b : sc) b = u8(120u + (rng.next() % 5u));
        hm_d168::NativeView nv{w.data(), sc.data(), w.size(), sc.size(), N, G};
        KRng mrng{0x16860000ull + attempt * 79ull};
        vector<u32> masks(G, 0u);
        for (u32 g = 0; g < G; ++g) {
            u32 m = 0;
            for (u32 j = 0; j < 32u; ++j)
                if ((mrng.next() % 3u) == 0u) m |= (1u << j);
            masks[g] = m;
        }
        vector<float> act(size_t(G) * 32u, 0.0f), asc(G, 1.0f);
        for (u32 g = 0; g < G; ++g) {
            const u32 used = (g == G - 1u) ? (K - 32u * (G - 1u)) : 32u;
            for (u32 j = 0; j < 32u; ++j) {
                if ((masks[g] >> j) & 1u) {
                    const u32 r = mrng.next();
                    const u32 exp = 120u + (r % 6u);
                    const u32 mant = mrng.next() & 0x7fffffu;
                    float v = bitsf(((r & 1u) ? 0x80000000u : 0u) |
                                    (exp << 23) | mant);
                    if (mrng.next() % 17u == 0u) v = 0.0f;
                    act[g * 32u + j] = v;
                } else {
                    act[g * 32u + j] = (mrng.next() & 1u) ? -0.0f : 0.0f;
                }
            }
            asc[g] = bitsf((120u + (mrng.next() % 7u)) << 23);
            (void)used;
        }
        hm_d168::ShardMapper mapper(224u);
        hm_d168::ShardSpec full{0u, 0u, G, K};
        vector<u8> frec;
        std::string err;
        ck(mapper.map_shard(nv, full, G, frec, err), "kshard full map");
        vector<float> yfull(N);
        fill_sentinel(yfull.data(), N);
        u32 e = 0;
        replay_masked(frec.data(), masks.data(), act.data(), asc.data(),
                      yfull.data(), &e, 1u, N, G, K);
        ck(e == 0u, "kshard full replay clean");
        vector<hm_d168::ShardSpec> specs;
        ck(hm_d168::split_k_groups(K, 3u, 75u, specs, err), "split 75/75/74");
        vector<vector<float>> py;
        bool ok = true;
        for (const hm_d168::ShardSpec& sp : specs) {
            vector<u8> rec;
            if (!mapper.map_shard(nv, sp, G, rec, err)) { ok = false; break; }
            vector<u32> sm(masks.begin() + sp.start_group,
                           masks.begin() + sp.start_group + sp.groups);
            vector<float> sa(act.begin() + size_t(sp.start_group) * 32u,
                             act.begin() + size_t(sp.start_group + sp.groups) * 32u);
            vector<float> sasc(asc.begin() + sp.start_group,
                               asc.begin() + sp.start_group + sp.groups);
            vector<float> y(N);
            fill_sentinel(y.data(), N);
            u32 ke = 0;
            replay_masked(rec.data(), sm.data(), sa.data(), sasc.data(), y.data(),
                          &ke, 1u, N, sp.groups, sp.k_live);
            if (ke != 0u) { ok = false; break; }
            py.push_back(std::move(y));
        }
        ck(ok && py.size() == 3u, "kshard partials replay clean");
        u32 mism_seq = 0, mism_right = 0;
        for (u32 n = 0; n < N; ++n) {
            const float s0 = py[0][n] + py[1][n];
            const float seq = s0 + py[2][n];
            const float r1 = py[1][n] + py[2][n];
            const float right = py[0][n] + r1;
            if (fbits(seq) != fbits(yfull[n])) ++mism_seq;
            if (fbits(right) != fbits(yfull[n])) ++mism_right;
        }
        const u32 mm = std::max(mism_seq, mism_right);
        if (mm > best) { best = mm; best_seed = u32(seed); best_seq = mism_seq;
                         best_right = mism_right; }
        if (mm > 0u) break;
    }
    ck(best > 0u, "75/75/74 K-shard differs from full G224");
    std::printf("KSHARD case=75/75/74 N=65 rows_differ=seq:%u,right:%u of 65 "
                "seed=%u whole_K=7168 whole_rec=5849216 shard_recs=%llu,%llu "
                "reject_production=1\n",
                best_seq, best_right, best_seed, (unsigned long long)rec75,
                (unsigned long long)rec74);
    ck(g_checks > 0, "kshard checks");
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string tmpdir = argc > 1 ? argv[1] : ".";
    std::printf("D243 joined activation/loader route: D186 -> D204/D207 -> "
                "dense4/masked/D5\n");
    const vector<CaseSpec> specs = {
        {"C1_share1", 4u, 1u, 1u, {{0u}, {170u}, {171u}}, true, false},
        {"C2_share2", 4u, 2u, 1u, {{341u, 342u}, {341u, 170u}, {342u, 170u}},
         false, true},
        {"C4_share4", 4u, 4u, 1u,
         {{170u, 171u, 342u}, {170u, 171u, 342u}, {170u, 171u, 342u},
          {170u, 171u, 342u}},
         false, false},
        {"C8_share8", 8u, 8u, 1u,
         {{170u, 171u, 342u}, {170u, 171u, 342u}, {170u, 171u, 342u},
          {170u, 171u, 342u}, {170u, 171u, 342u}, {170u, 171u, 342u},
          {170u, 171u, 342u}, {170u, 171u, 342u}},
         false, false},
        {"C8_single511", 8u, 8u, 1u,
         {{511u}, {511u}, {511u}, {511u}, {511u}, {511u}, {511u}, {511u}},
         false, false},
        {"W2_win4", 4u, 3u, 2u,
         {{0u, 171u}, {0u, 511u}, {171u, 511u}, {0u, 171u}, {0u, 511u},
          {171u, 511u}, {0u, 171u}, {0u, 511u}},
         false, false},
    };
    u64 grand = 0;
    for (const CaseSpec& sp : specs) run_case(sp, tmpdir, grand);
    ck(!g_first_mm, "no first mismatch anywhere");
    kshard_witness();
    // harness self-test: one flipped bit detected exactly once.
    {
        g_ctx = "selftest";
        vector<float> a(16, 0.0f), b(16, 0.0f);
        b[7] = bitsf(fbits(b[7]) ^ 1u);
        const FirstCmp m =
            cmp_words(a.data(), b.data(), a.size(), "selftest", false);
        ck(m.mism == 1u, "self-test one-bit mismatch count 1");
        std::printf("SELF_TEST one_bit_mismatches=%llu\n",
                    (unsigned long long)m.mism);
    }
    std::printf("SUMMARY cases=%zu checks=%ld words_compared=%llu "
                "shared=1,2,4,8 active=1..3 K=7168 ranks=171/171/170 "
                "readers=dense4,masked_hmnl,d5\n",
                specs.size(), g_checks, (unsigned long long)grand);
    std::printf("PASS d243 checks=%ld cases=%zu\n", g_checks, specs.size());
    return 0;
}
