// D295: D273 single-copy lease API -> D281 route/dispatch -> checked residual
// consumer (ME16 F32_F32 Asc -> ME14 norm/up/shared/fused write -> D262 read).
#include "d295_adapter.hpp"
#include "d262.cpp"
#include "me16_agg.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::vector;
using std::string;
using std::unique_ptr;

static constexpr u32 kN = 1536u, kK = 7168u, kG = 224u, kH = 5632u, kS = 3u;
static constexpr u32 kRanks = 3u, kExperts = 512u, kTopK = 2u;
static constexpr u64 kD5Rec = d243::kD5Rec;
static const u32 kActiveA[8] = {0u, 1u, 170u, 171u, 341u, 342u, 400u, 511u};

static u64 d295_checks = 0, d295_fails = 0;
static const char* g_ctx = "init";
static void ck(bool ok, const char* why) {
    ++d295_checks;
    if (!ok) {
        ++d295_fails;
        std::printf("FAIL [%s] %s\n", g_ctx, why);
    }
}

static inline u32 fbits(float f) { u32 u; std::memcpy(&u, &f, 4); return u; }
static inline float bitsf(u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
static constexpr u32 kSent = 0x7fc00001u;
static u64 h32(u64 a, u64 b, u64 c, u64 d) {
    u64 h = 0x9e3779b97f4a7c15ull;
    h = (h ^ a) * 0xff51afd7ed558ccdull;
    h = (h ^ b) * 0xc4ceb9fe1a85ec53ull;
    h = (h ^ c) * 0x165667b19e3779f9ull;
    h = (h ^ d) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
    return h;
}

// ---------------------------------------------------------------------------
// Host replay wrappers for actual e224 dense4/masked/D5 bodies.
// ---------------------------------------------------------------------------
static u32 replay_masked(const u8* lay, const u32* masks, const float* act,
                         const float* asc, float* y, u32* err, u32 rows) {
    blockDim = Dim{256, 1, 1};
    gridDim = Dim{(kN + 63u) / 64u, rows, 1};
    for (u32 by = 0; by < rows; ++by)
        for (u32 bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = Dim{bx, by, 0};
            for (bool first : {true, false}) {
                replay_staging = first;
                for (u32 t = 0; t < 256u; ++t) {
                    threadIdx = Dim{t, 0, 0};
                    hm_w2_nm_fast8<224>(lay, masks, act, asc, y, int(kN),
                                        int(kG), int(kK), err);
                }
            }
        }
    replay_staging = false;
    return *err;
}
static u32 replay_dense4(const u8* lay, const float* act, const float* asc,
                         float* y, u32* err, u32 rows) {
    blockDim = Dim{256, 1, 1};
    gridDim = Dim{(kN + 127u) / 128u, rows, 1};
    for (u32 by = 0; by < rows; ++by)
        for (u32 bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = Dim{bx, by, 0};
            for (bool first : {true, false}) {
                replay_staging = first;
                for (u32 t = 0; t < 256u; ++t) {
                    threadIdx = Dim{t, 0, 0};
                    hm_w2_dense<224>(lay, act, asc, y, int(kN), int(kG),
                                     int(kK), err);
                }
            }
        }
    replay_staging = false;
    return *err;
}
static u32 replay_d5(const u8* lay, const u32* masks, const float* act,
                     const float* asc, float* y, u32* err, u32 rows) {
    blockDim = Dim{256, 1, 1};
    gridDim = Dim{(kN + 63u) / 64u, rows, 1};
    for (u32 by = 0; by < rows; ++by)
        for (u32 bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = Dim{bx, by, 0};
            for (bool first : {true, false}) {
                replay_staging = first;
                for (u32 t = 0; t < 256u; ++t) {
                    threadIdx = Dim{t, 0, 0};
                    hm_w2_d5_fast8<224>(lay, masks, act, asc, y, int(kN),
                                        int(kG), int(kK),
                                        int(d243::kD5Threshold), err);
                }
            }
        }
    replay_staging = false;
    return *err;
}

// ---------------------------------------------------------------------------
// Synthetic M source fixture (3 rank shards, 8 whole experts).
// ---------------------------------------------------------------------------
static u8 gen_weight(u32 e, u64 off) {
    u64 x = off + u64(e + 1u) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27;
    x *= 0x94d049bb133111ebull; x ^= x >> 31;
    return u8(x & 0xffu);
}
static u8 gen_scale(u32 e, u32 row, u32 g) {
    return u8(120u + ((row * 13u + g * 29u + e * 7u) & 15u));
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
                ne.s[size_t(r) * kG + g] = 254u; // 2^127 retained with w=0 -> finite 0
                for (u32 b = 0; b < 16u; ++b)
                    ne.w[(size_t(r) * kG + g) * 16u + b] = 0u;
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
static void pwrite_all(int fd, const u8* p, size_t n, u64 off) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, off_t(off + done));
        if (w <= 0) { std::perror("pwrite"); std::exit(2); }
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
    for (size_t i = 0; i < a.size(); ++i) if (a[i] == e) return int(i);
    return -1;
}
static u64 fnv_bytes(const void* p, size_t n) {
    const u8* q = static_cast<const u8*>(p);
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
    return h;
}
static u64 fnv_f32(const vector<float>& v) {
    return fnv_bytes(v.data(), v.size() * 4u);
}
static u64 fnv_u16(const vector<u16>& v) { return fnv_bytes(v.data(), v.size() * 2u); }

struct AlignedBuf {
    u8* p = nullptr; size_t n = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t b) { alloc(b); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { std::free(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
        return *this;
    }
    ~AlignedBuf() { std::free(p); }
    void alloc(size_t b) {
        std::free(p); p = nullptr; n = b;
        void* q = nullptr;
        if (posix_memalign(&q, 128u, b ? b : 128u) != 0) std::abort();
        p = static_cast<u8*>(q);
        std::memset(p, 0, b);
    }
};

struct Fixture {
    vector<u32> active;
    string path[8];
    hml5::Loader L;
    vector<d185::ExpertPair> pairs;
    d185::PosixHooks hooks;
    d244::GuardedTable gt;
    vector<d243::NativeExpert> native, native_b;
    vector<u32> shard_of, off_in_shard;
    AlignedBuf hmnl_lay;
    vector<u32> force_static;
    bool open_fds[8] = {false, false, false, false, false, false, false, false};
    ~Fixture() {
        for (int s = 0; s < 8; ++s) {
            if (open_fds[s] && L.shards.size() == 7 && L.shards[s].fd >= 0)
                ::close(L.shards[s].fd);
            if (!path[s].empty()) ::unlink(path[s].c_str());
        }
    }
};

static void build_fixture(Fixture& fx, const vector<u32>& active,
                          const std::string& dir) {
    fx.active = active;
    const u32 Rlay = u32(active.size());
    vector<u32> idx_in_shard(Rlay, 0);
    u32 cnt_rank[3] = {0, 0, 0};
    for (u32 i = 0; i < Rlay; ++i)
        idx_in_shard[i] = cnt_rank[d187::expert_rank(active[i], kExperts, kRanks)]++;
    hml5::Loader& L = fx.L;
    const hm_w2p::LayerKey key{10u, 8u};
    L.spec.expert_latent = kN; L.spec.expert_hidden = kK;
    L.spec.n_experts = kExperts; L.census.ranks = kRanks;
    // 7 shards: dummy + 2 per rank (<=2 records/shard, <16 MiB each)
    constexpr u32 kShards = 7u;
    L.shards.resize(kShards);
    fx.native.resize(Rlay);
    for (u32 i = 0; i < Rlay; ++i) fill_native(active[i], fx.native[i]);
    for (u32 s = 0; s < kShards; ++s) {
        fx.path[s] = dir + "/d295_pay_" + std::to_string(long(::getpid())) +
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
            const u32 rank = (s - 1u) / 2u, half = (s - 1u) % 2u;
            for (u32 i = 0; i < Rlay; ++i) {
                if (d187::expert_rank(active[i], kExperts, kRanks) != rank)
                    continue;
                if ((idx_in_shard[i] / 2u) != half) continue;
                write_all_fd(fd, fx.native[i].w.data(), fx.native[i].w.size());
                write_all_fd(fd, fx.native[i].s.data(), fx.native[i].s.size());
                ++nrec;
            }
        }
        if (::lseek(fd, 0, SEEK_SET) != 0) { std::perror("lseek"); std::exit(2); }
        hml5::Shard& sh = L.shards[s];
        sh.path = fx.path[s]; sh.fd = fd;
        sh.file_size = u64(nrec) * d207::kNativeBytes;
        sh.header_len = 0; sh.data_base = 0; sh.data_len = sh.file_size;
        sh.header_only = false;
        (void)fnv_fd(fd);
    }
    const size_t nt = size_t(kExperts) * 2u;
    L.tensors.resize(nt); L.bindings.resize(nt); L.spans.reserve(nt);
    for (u32 e = 0; e < kExperts; ++e) {
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        const int ai = active_idx(active, e);
        u32 shard = 0; u64 off = 0;
        if (ai >= 0) {
            shard = 1u + own * 2u + idx_in_shard[u32(ai)] / 2u;
            off = u64(idx_in_shard[u32(ai)] % 2u) * d207::kNativeBytes;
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
            t.shard = shard; t.dtype = hml5::DT_U8; t.rank = 2;
            t.shape[0] = kN; t.shape[1] = cols;
            t.off_lo = foff; t.off_hi = foff + bytes;
            t.abs_lo = foff; t.abs_hi = foff + bytes;
            t.alias_of = hm_w2p::kNoId; t.seen = 1;
            hml5::Binding& b = L.bindings[id];
            b = hml5::Binding{};
            b.op = weight ? hml5::OP_EXPERT_W2 : hml5::OP_EXPERT_W2_SCALE;
            b.own = hml5::OWN_EXPERT_SPLIT; b.state = hml5::BS_BOUND;
            b.split_axis = 0; b.unit_kind = 3; b.unit_count = kExperts;
            b.unit_size = 1; b.layer = key.layer; b.group = key.group;
            b.expert = e; b.pair = 2u * e + (weight ? 1u : 0u);
            b.forbid_col_split = 1;
            hml5::Span sp{};
            sp.tensor = id; sp.rank = own; sp.shard = shard;
            sp.file_off = foff; sp.run_bytes = bytes; sp.run_count = 1;
            sp.run_stride = 0; sp.total_bytes = bytes; sp.dtype = hml5::DT_U8;
            sp.ndim = 2; sp.shape[0] = kN; sp.shape[1] = cols;
            sp.lshape[0] = kN; sp.lshape[1] = cols;
            sp.stride[0] = cols; sp.stride[1] = 1;
            sp.expert = e; sp.layer = key.layer; sp.group = key.group;
            sp.op = b.op; sp.align = 1;
            sp.flags = weight ? hml5::SP_NONE : hml5::SP_SCALE;
            L.spans.push_back(sp);
        }
    }
    std::string cerr;
    ck(d185::collect_w2(L, fx.pairs, cerr) == d185::Err::Ok && fx.pairs.size() == kExperts,
       "collect_w2 512 pairs");
    std::string terr;
    ck(fx.gt.init(kRanks, kExperts, {key.group}, terr) == d185::Err::Ok,
       "guarded table init");
    d244::LeaseTx tx(fx.gt);
    d185::ChunkCfg cfg{64u, true};
    for (u32 e : active) {
        d185::Stats st{}; std::string serr;
        ck(tx.stage(L, fx.pairs[e], cfg, fx.hooks, &st, &serr) == d185::Err::Ok,
           "stage active expert");
    }
    ck(tx.commit() == d244::GErr::Ok, "tx commit");
    ck(tx.finalize() == d244::GErr::Ok, "tx finalize");
    fx.shard_of.assign(Rlay, 0); fx.off_in_shard.assign(Rlay, 0);
    for (u32 i = 0; i < Rlay; ++i) {
        fx.shard_of[i] = 1u + d187::expert_rank(active[i], kExperts, kRanks) * 2u +
                         idx_in_shard[i] / 2u;
        fx.off_in_shard[i] = u64(idx_in_shard[i] % 2u) * d207::kNativeBytes;
    }
    fx.native_b.resize(Rlay);
    for (u32 i = 0; i < Rlay; ++i) {
        fx.native_b[i] = fx.native[i];
        d243::NativeExpert& nb = fx.native_b[i];
        for (size_t k = 0; k < nb.w.size(); ++k) nb.w[k] ^= u8(0x11u + ((k * 7u) & 0x22u));
        for (size_t k = 0; k < nb.s.size(); ++k)
            nb.s[k] = u8(120u + ((u32(nb.s[k]) + u32(k * 5u) + 3u) & 15u));
    }
    fx.hmnl_lay.alloc(size_t(Rlay) * d204::kRec);
    fx.force_static.assign(size_t(Rlay) * kG, 0u);
    for (u32 i = 0; i < Rlay; ++i) {
        const u32 e = active[i];
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        const d185::Slot* sl = fx.gt.table().slot(own, 0, e);
        ck(sl && sl->published && sl->gen == 1u && sl->rec.n == d204::kRec,
           "published slot gen1");
        std::string verr;
        ck(d185::validate_record(sl->rec.p, d204::kRec, int(own), int(kN),
                                 int(kG), int(kK), int(kG), true, verr),
           "published record deep validate");
        std::memcpy(fx.hmnl_lay.p + size_t(i) * d204::kRec, sl->rec.p, d204::kRec);
    }
}
static void write_native_to_shard(Fixture& fx, u32 ai, bool b_version) {
    const d243::NativeExpert& ne = b_version ? fx.native_b[ai] : fx.native[ai];
    const int fd = fx.L.shards[fx.shard_of[ai]].fd;
    const u64 off = fx.off_in_shard[ai];
    pwrite_all(fd, ne.w.data(), ne.w.size(), off);
    pwrite_all(fd, ne.s.data(), ne.s.size(), off + d207::kNativeWeightBytes);
}

// ---------------------------------------------------------------------------
// Case production (D281 recipe: slot_act_asc, D187 plan, D243 oracle rows)
// ---------------------------------------------------------------------------
struct CaseSpec {
    const char* name;
    u32 T;
    bool shared;
    vector<vector<u32>> ids;
};
static vector<CaseSpec> make_cases() {
    vector<CaseSpec> v;
    v.push_back({"T1_disjoint", 1u, false,
                 {{0u, 171u}}});
    v.push_back({"T2_disjoint", 2u, false,
                 {{0u, 171u}, {341u, 511u}}});
    v.push_back({"T2_shared", 2u, true,
                 {{0u, 171u}, {0u, 171u}}});
    v.push_back({"T8_mixed", 8u, true,
                 {{0u, 171u}, {0u, 171u}, {341u, 511u}, {341u, 511u},
                  {0u, 171u}, {170u, 342u}, {1u, 400u}, {511u, 170u}}});
    return v;
}

static void slot_act_asc(u32 m, u32 k, vector<float>& act, vector<float>& asc) {
    act.resize(kK); asc.resize(kG);
    for (u32 j = 0; j < kK; ++j)
        act[j] = float(int(h32(m, k, j, 0xac7u) % 2001u) - 1000) / 256.0f;
    for (u32 j = 0; j < kG; ++j)
        asc[j] = d243::e8m0_weight(u8(120u + (h32(m, k, j, 0xa5cu) % 15u)));
}

struct Prod {
    vector<float> act, asc;
    u64 asc_non127 = 0, asc_negzero = 0;
};

struct Case {
    CaseSpec spec;
    d187::Plan plan;
    Prod prod;
    vector<float> oracle;
    std::unique_ptr<d262::Fixtures> fx;
    vector<vector<float>> shared_p;
    vector<u16> shared_out;
};

// specs struct copied from d281 (read/norm constants)
struct Specs {
    vector<u16> rl_main_bf, norm_w1;
    vector<float> rl_main;
    d262::ReadSpec spec1;
    d262::Cfg primary;
};
static Specs make_specs() {
    Specs s;
    s.rl_main_bf = {0xbfe8u, 0xbff3u, 0xbff3u};
    s.rl_main = d262::expand_vec(s.rl_main_bf);
    s.norm_w1.resize(kH);
    u64 seed = 0xd2620001ull;
    for (auto& v : s.norm_w1) v = d262::gen_bf16(seed, 512u);
    s.spec1 = d262::ReadSpec{s.rl_main.data(), s.norm_w1.data(), d262::kEps};
    s.primary = d262::Cfg{};
    return s;
}

static void build_case_case(Case& c, u32 ci) {
    (void)ci;
    c.plan = d187::Plan{};
    d187::PlanCfg pcfg{};
    pcfg.S = c.spec.T; pcfg.top_k = kTopK; pcfg.num_experts = kExperts;
    pcfg.ranks = kRanks; pcfg.window_tokens = 4u; pcfg.N = kN; pcfg.K = kK;
    vector<d187::TokenRoute> routes;
    for (u32 m = 0; m < c.spec.T; ++m) {
        vector<d187::i32> rid(kTopK);
        vector<float> rw(kTopK);
        float sum = 0.0f;
        for (u32 k = 0; k < kTopK; ++k) {
            const u32 id = c.spec.ids[m][k];
            const float lg = float(int(h32(m, k, id, 0x1e16u) % 2001u) - 1000) / 256.0f;
            const float s = d187::sigmoid_decl(lg);
            rid[k] = d187::i32(id); rw[k] = s;
            sum = d187::fadd(sum, s);
        }
        for (u32 k = 0; k < kTopK; ++k)
            rw[k] = d187::fmul(d187::fdiv(rw[k], sum), d187::kRoutedScale);
        routes.push_back(d187::explicit_route(m, rid, rw));
    }
    ck(d187::build_plan(routes, pcfg, c.plan) == d187::kErrNone, "d187 build_plan");
    ck(c.plan.G == kG && c.plan.N == kN && c.plan.K == kK &&
           c.plan.total_slots == c.spec.T * kTopK, "plan geometry 224 groups");
    for (auto& w : c.plan.windows) w.union_mask.assign(size_t(w.U()) * kG, 0xffffffffu);
    const u32 slots = c.plan.total_slots;
    c.prod.act.assign(size_t(slots) * kK, 0.f);
    c.prod.asc.assign(size_t(slots) * kG, 0.f);
    c.oracle.assign(size_t(slots) * kN, 0.f);
    vector<float> act, asc;
    for (u32 g = 0; g < slots; ++g) {
        const u32 m = g / kTopK, k = g % kTopK;
        slot_act_asc(m, k, act, asc);
        std::memcpy(c.prod.act.data() + size_t(g) * kK, act.data(), kK * 4u);
        std::memcpy(c.prod.asc.data() + size_t(g) * kG, asc.data(), kG * 4u);
        for (float a : asc) {
            const u32 ab = fbits(a);
            ck(ab != 0u && (ab & 0x7fffffu) == 0u && ab < 0x7f800000u,
               "asc exact nonzero power of two");
            if (ab != 0x3f800000u) ++c.prod.asc_non127;
            if (ab == 0x80000000u) ++c.prod.asc_negzero;
        }
    }
    c.prod.asc_non127 = 0; c.prod.asc_negzero = 0;
    for (float a : c.prod.asc) {
        const u32 ab = fbits(a);
        if (ab != 0x3f800000u) ++c.prod.asc_non127;
        if (ab == 0x80000000u) ++c.prod.asc_negzero;
    }
}

// Recompute oracle separately.
static void compute_oracle(const Fixture& fx, Case& c, bool b0 = false) {
    vector<float> act, asc;
    c.oracle.assign(size_t(c.plan.total_slots) * kN, 0.f);
    for (u32 g = 0; g < c.plan.total_slots; ++g) {
        const u32 m = g / kTopK, k = g % kTopK;
        const u32 e = c.spec.ids[m][k];
        const int ai = active_idx(fx.active, e);
        ck(ai >= 0, "oracle active expert");
        const d243::NativeExpert& ne =
            (b0 && e == 0u) ? fx.native_b[size_t(ai)] : fx.native[size_t(ai)];
        const u32 er = d243::oracle_w2_row(
            ne, c.prod.act.data() + size_t(g) * kK,
            c.prod.asc.data() + size_t(g) * kG,
            c.oracle.data() + size_t(g) * kN);
        ck(er == 0u, "oracle status zero");
    }
}

// ---- ME14 affine / shared / fused write / D262 read (D281 chain) ----------
struct AffineOut { vector<u16> normed, routed; };
static AffineOut affine_5632(const vector<float>& latent, const d262::Fixtures& fx, u32 T) {
    AffineOut a;
    a.normed.assign(size_t(T) * kN, 0u);
    a.routed.assign(size_t(T) * kH, 0u);
    me14::latent_norm(latent.data(), fx.norm_w.data(), T, kN, me14::kNormEps,
                      me14::NormSqrt::kHostDouble, a.normed.data());
    const d199::Ownership own = d199::Ownership::production();
    vector<u16> slice;
    for (u32 r = 0; r < own.ranks; ++r) {
        const u32 r0 = own.row_own.begin[r], nr = own.row_own.count[r];
        slice.assign(size_t(T) * nr, 0u);
        me14::up_proj_rows(a.normed.data(), fx.up.data(), T, kN, r0, nr, slice.data());
        for (u32 t = 0; t < T; ++t)
            std::memcpy(a.routed.data() + size_t(t) * kH + r0,
                        slice.data() + size_t(t) * nr, size_t(nr) * 2u);
    }
    return a;
}
static vector<u16> shared_out_s(u32 T, u32 S,
                                const vector<vector<float>>& partials) {
    const d199::Ownership own = d199::Ownership::production();
    vector<u16> out(size_t(T) * kH, 0u);
    const u32 e = d199::shared_reduce(own, T, kH, S, partials, out.data(), nullptr);
    ck(e == d199::kOk, "shared_reduce ok");
    return out;
}
static vector<u16> write_fused(u32 T, const d262::Fixtures& fx,
                               const vector<u16>& routed,
                               const vector<u16>& shared_out) {
    const d199::Ownership own = d199::Ownership::production();
    vector<u16> streams(size_t(T) * kS * kH, 0u);
    vector<u16> slice, local;
    for (u32 r = 0; r < own.ranks; ++r) {
        const u32 r0 = own.row_own.begin[r], nr = own.row_own.count[r];
        slice.assign(size_t(T) * nr, 0u);
        for (u32 t = 0; t < T; ++t)
            std::memcpy(slice.data() + size_t(t) * nr,
                        routed.data() + size_t(t) * kH + r0, size_t(nr) * 2u);
        local.assign(size_t(T) * kS * nr, 0u);
        const d199::BranchView sv = d199::make_shared_view(own, shared_out.data(), T);
        const d199::BranchView rv = d199::make_routed_view(own, r, slice.data(), T);
        const u32 ce = d199::combine_rank_fused(
            own, r, T, kS, fx.streams.data(), sv, rv, true,
            fx.write_logit.data(), fx.retention_logit.data(), me14::kMaxForget,
            local.data(), nullptr);
        ck(ce == d199::kOk, "combine_rank_fused ok");
        for (u32 t = 0; t < T; ++t)
            for (u32 s = 0; s < kS; ++s)
                std::memcpy(streams.data() + (size_t(t) * kS + s) * kH + r0,
                            local.data() + (size_t(t) * kS + s) * nr,
                            size_t(nr) * 2u);
    }
    return streams;
}
struct TailOut {
    vector<float> latent;
    vector<u16> normed, routed, shared, streams, read;
    vector<float> variance;
};
static TailOut tail_chain(const vector<float>& latent, u32 T,
                          const d262::Fixtures& fx,
                          const vector<u16>& shared_out, const Specs& sp) {
    TailOut o;
    o.latent = latent;
    const AffineOut a = affine_5632(latent, fx, T);
    o.normed = a.normed; o.routed = a.routed; o.shared = shared_out;
    o.streams = write_fused(T, fx, a.routed, shared_out);
    d262::Out r;
    d262::read_norm_single(o.streams.data(), T, kS, kH, sp.spec1, sp.primary, r);
    o.read = r.normed; o.variance = r.variance;
    return o;
}
static void gen_shared(u32 T, vector<vector<float>>& p) {
    p = d262::gen_shared(T, 1u, 0x51edull + T);
}
struct Cmp { size_t n = 0, first = 0; };
static Cmp diff_f32(const vector<float>& a, const vector<float>& b) {
    Cmp c; const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
        if (fbits(a[i]) != fbits(b[i])) { if (!c.n) c.first = i; ++c.n; }
    c.n += a.size() > n ? a.size() - n : b.size() - n;
    return c;
}
static Cmp diff_u16(const vector<u16>& a, const vector<u16>& b) {
    Cmp c; const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) { if (!c.n) c.first = i; ++c.n; }
    c.n += a.size() > n ? a.size() - n : b.size() - n;
    return c;
}

static void replay_host(d273::Flight& f, const u8* hlay, const u8* d5lay) {
    replay_masked(hlay, f.bufs.masks.data(), f.bufs.act.data(),
                  f.bufs.asc.data(), f.bufs.y.data(), &f.err_mask, f.rows);
    f.bufs.err = f.err_mask;
    replay_dense4(hlay, f.bufs.act.data(), f.bufs.asc.data(),
                  f.y_dense.data(), &f.err_dense, f.rows);
    replay_d5(d5lay, f.bufs.masks.data(), f.bufs.act.data(),
              f.bufs.asc.data(), f.y_d5.data(), &f.err_d5, f.rows);
}

static vector<u32> live_ranks(const d187::WindowPlan& w) {
    vector<u32> v;
    for (u32 r = 0; r < kRanks; ++r)
        if (!w.ranks[r].launch_z.empty()) v.push_back(r);
    return v;
}

struct ArmMetrics {
    string variant;
    u64 rows = 0, slots = 0, unique_experts = 0;
    u64 meta_fields = 0, asc_words = 0, digest_rows = 0, digest_bytes = 0;
    u64 route_checks = 0, part_muls = 0, part_adds = 0;
    u64 wire_bytes = 0, latent_bytes = 0, copy_bytes = 0;
    u64 snap_bytes = 0, peak_snap = 0, peak_meta = 0;
    u64 stalls = 0, rank_busy = 0;
    u64 table_acq = 0, table_rel = 0, flight_acq = 0, flight_rel = 0;
    u64 d5_acq = 0, d5_rel = 0, second_rej = 0, pin_acq = 0, pin_rel = 0;
    u64 out_dig[6] = {}; // latent normed routed shared streams read
    u64 state_fnv = 0, dest_fnv = 0;
    size_t read_diffs = 0;
};

static d295::Key d295_key() { return d295::Key{10u, 8u, 7u}; }

static unique_ptr<d273::Runner> make_runner(Fixture& fx, const d187::Plan& plan,
                                            const Case& c, d273::Variant v,
                                            d273::Meter* m, d273::ReleaseProof* p,
                                            d273::Stall* s, bool bad_layer = false) {
    auto R = std::make_unique<d273::Runner>();
    d273::PipeCfg pc{};
    pc.gt = &fx.gt; pc.M = &fx.L; pc.plan = &plan;
    pc.act_gslot = c.prod.act.data(); pc.asc_gslot = c.prod.asc.data();
    pc.key = hm_w2p::LayerKey{bad_layer ? 11u : 10u, 8u};
    pc.block_id = 8u; pc.variant = v;
    std::string err;
    const d204::JStatus is = R->init(pc, replay_host, &err);
    if (!is.ok()) return nullptr;
    R->meter = m; R->proof = p; R->stalls = s;
    R->init_dest(size_t(plan.total_slots) * kN);
    for (int k = 0; k < 3; ++k)
        std::fill(R->dest(k).begin(), R->dest(k).end(), bitsf(kSent));
    return R;
}

static bool dest_exact(d273::Runner& R, const Case& c, u64* mism_out = nullptr) {
    u64 mm = 0;
    const size_t words = size_t(c.plan.total_slots) * kN;
    for (int k = 0; k < 3; ++k) {
        const float* d = R.published(k);
        for (size_t i = 0; i < words; ++i)
            if (fbits(d[i]) != fbits(c.oracle[i])) ++mm;
    }
    for (size_t i = 0; i < words; ++i) {
        const float v = R.published(0)[i];
        for (int k = 1; k < 3; ++k)
            if (fbits(v) != fbits(R.published(k)[i])) ++mm;
    }
    if (mism_out) *mism_out = mm;
    return mm == 0u;
}
static u64 state_fnv(d273::Runner& R, Fixture& fx, const d187::Plan& plan) {
    u64 h = 1469598103934665603ull;
    auto mix = [&](u64 v) {
        u8 b[8]; std::memcpy(b, &v, 8);
        for (u8 x : b) { h ^= x; h *= 1099511628211ull; }
    };
    for (u32 e : fx.active) {
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        const d185::Slot* sl = fx.gt.table().slot(own, 0, e);
        mix(sl ? sl->gen : 0u); mix(sl ? d185::get64(sl->rec.p, 64) : 0u);
    }
    for (size_t wi = 0; wi < plan.windows.size(); ++wi)
        for (u32 r = 0; r < kRanks; ++r) {
            if (plan.windows[wi].ranks[r].launch_z.empty()) continue;
            const d207::Loader& ld = R.d5(wi, r).loader();
            for (u32 s = 0; s < plan.windows[wi].ranks[r].launch_z.size(); ++s) {
                const d207::Slot* sl = ld.slot(s);
                mix(sl ? sl->gen : 0u); mix(sl ? sl->digest : 0u);
                mix(sl ? sl->expert : 0u);
            }
        }
    for (int k = 0; k < 3; ++k)
        mix(fnv_bytes(R.published(k), size_t(plan.total_slots) * kN * 4u));
    mix(fx.gt.active_leases());
    for (size_t wi = 0; wi < plan.windows.size(); ++wi)
        for (u32 r = 0; r < kRanks; ++r)
            if (!plan.windows[wi].ranks[r].launch_z.empty())
                mix(R.d5_active(wi, r));
    return h;
}

static const float* tag_y_or_fail(const d295::RowTag& t) {
    ck(t.y != nullptr, "tag y nonnull");
    return t.y ? t.y : nullptr;
}

static ArmMetrics run_arm(const Case& c, Fixture& fx, const Specs& sp,
                          bool persistent, int verbose) {
    g_ctx = persistent ? "persistent" : "copy";
    d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
    auto R = make_runner(fx, c.plan, c, persistent ? d273::Variant::Leases
                                                   : d273::Variant::Copy,
                         &m, &pf, &st);
    ck(R != nullptr, "runner init");
    ArmMetrics am;
    am.variant = persistent ? "persistent_lease" : "full_copy_checked";
    const d295::Key key = d295_key();
    vector<d295::RowTag> tags(c.plan.total_slots);
    vector<u8> seen(c.plan.total_slots, 0u);
    vector<float> copy_y(size_t(c.plan.total_slots) * kN, bitsf(kSent));
    d295::Wire wire;
    wire.pins = persistent;
    d295::Checks chk;
    for (size_t wi = 0; wi < c.plan.windows.size(); ++wi) {
        const d187::WindowPlan& w = c.plan.windows[wi];
        const vector<u32> live = live_ranks(w);
        for (u32 r : live) {
            const d204::JStatus l = R->launch(wi, r, &pf, &st);
            if (!l.ok()) std::printf("LAUNCH_FAIL wi=%zu r=%u e=%s d=0x%x\n", wi, r,
                                     d204::jerr_name(l.e), l.detail);
            ck(l.ok(), "launch");
        }
        for (u32 r : live) R->replay(wi, r);
        for (u32 r : live) {
            const d295::Status es = d295::extract_window(
                *R, wi, r, c.plan, key, persistent, tags, seen, copy_y,
                &wire, chk, &am.copy_bytes);
            ck(es.ok(), "extract_window");
            if (!es.ok())
                std::printf("EXTRACT_FAIL e=%s d=0x%x\n", d295::err_name(es.e), es.detail);
            if (!persistent) {
                d273::Flight& fl = R->flight(wi, r);
                fl.snap_hmnl.clear(); fl.snap_hmnl.shrink_to_fit();
                fl.snap_d5.clear(); fl.snap_d5.shrink_to_fit();
            }
        }
        am.peak_meta = std::max(am.peak_meta, R->live_lease_meta());
        {
            const auto lb = R->launch(wi, live[0], &pf, &st);
            if (!lb.ok() && lb.detail == 0x7100u) ++am.rank_busy;
        }
        bool committed = false;
        for (auto it = live.rbegin(); it != live.rend(); ++it) {
            const d273::Done d = R->complete(wi, *it, &pf, &st);
            if (d == d273::Done::Committed) committed = true;
            else ck(d == d273::Done::Pending, "complete pending");
        }
        ck(committed, "window commit");
    }
    for (u32 g = 0; g < c.plan.total_slots; ++g) ck(seen[g] == 1u, "gslot covered");
    am.unique_experts = fx.active.size();
    const d295::Status ds = d295::dispatch(c.plan, key, tags, wire, chk,
                                           &am.part_muls, &am.part_adds);
    ck(ds.ok(), "dispatch");
    d295::Checks wchk;
    ck(d295::wire_check(c.plan, key, wire, &wchk).ok(), "wire check");
    chk.add(wchk);
    d295::Checks pchk;
    ck(d295::pins_validate(*R, wire, pchk).ok(), "consumer pins validate pre-tail");
    // Check residual consumer gate + ME16 reduce.
    vector<me14::SlotIdentity> ids(c.plan.total_slots);
    for (u32 g = 0; g < c.plan.total_slots; ++g) {
        const auto& t = wire.tags[g];
        ids[g] = me14::SlotIdentity{t.gslot, (t.local_rec << 16) | t.z,
                                    t.epoch, t.rank, t.expert};
    }
    const u32 ve = me14::validate_slots(c.plan, ids, key.epoch);
    ck(ve == me14::kOk, "checked residual consumer validate_slots");
    me16::Operand op[kRanks];
    for (u32 r = 0; r < kRanks; ++r)
        op[r] = me16::Operand{wire.part.data() + size_t(r) * c.plan.S * kN, r};
    ck(me16::validate_operands(op, kRanks) == me16::ReduceErr::Ok,
       "ME16 operands validate");
    vector<float> latent(size_t(c.plan.S) * kN, 0.f);
    me16::reduce_span(op, 0, u64(c.plan.S) * kN, latent.data(), me16::Mode::F32_F32);
    TailOut out = tail_chain(latent, c.plan.S, *c.fx, c.shared_out, sp);
    ck(d295::pins_validate(*R, wire, pchk).ok(), "consumer pins validate post-tail");
    const d295::Status rs = d295::pins_release(*R, wire, chk);
    ck(rs.ok(), "consumer pins release");
    // frozen ME14 join reference + D262 independent read
    vector<float> yflat(size_t(c.plan.total_slots) * kN);
    for (u32 g = 0; g < c.plan.total_slots; ++g)
        std::memcpy(yflat.data() + size_t(g) * kN, tag_y_or_fail(wire.tags[g]), kN * 4u);
    {
        me14::Policy pol;
        pol.residual = me14::Residual::kFused; pol.latent = me14::LatentCast::kF32;
        pol.norm_sqrt = me14::NormSqrt::kHostDouble; pol.reduce_update = true;
        pol.home_mode = 0; pol.inverse = d187::kRankPartialOrder;
        me14::JoinIn in;
        in.plan = c.plan; in.ids = ids; in.y_slots = yflat.data();
        in.producer_epoch = key.epoch; in.producer_err = 0u;
        in.latent_norm_w = c.fx->norm_w.data(); in.up_proj = c.fx->up.data();
        in.shared_partials = &c.shared_p; in.shared_splits = 1u;
        in.streams = c.fx->streams.data();
        in.write_logit = c.fx->write_logit.data();
        in.retention_logit = c.fx->retention_logit.data();
        in.pol = pol;
        me14::JoinOut ref;
        ck(me14::join(in, ref) == me14::kOk, "ME14 join ref ok");
        ck(diff_f32(out.latent, ref.latent).n == 0u, "latent == ME14 join");
        ck(diff_u16(out.normed, ref.normed).n == 0u, "normed == ME14 join");
        ck(diff_u16(out.routed, ref.routed_full).n == 0u, "routed == ME14 join");
        ck(diff_u16(out.shared, ref.shared_out).n == 0u, "shared == ME14 join");
        ck(diff_u16(out.streams, ref.streams_out).n == 0u, "streams == ME14 join");
    }
    {
        vector<u16> ind(out.read.size());
        d262::indep::run(out.streams.data(), c.plan.S, kS, kH, sp.rl_main.data(),
                         sp.norm_w1.data(), d262::kEps, ind.data());
        am.read_diffs = diff_u16(ind, out.read).n;
        ck(am.read_diffs == 0u, "read == D262 independent");
    }
    u64 dm = 0;
    ck(dest_exact(*R, c, &dm), "dest exact oracle all readers");
    am.dest_fnv = fnv_bytes(R->published(0), size_t(c.plan.total_slots) * kN * 4u);
    ck(R->published(1) && fnv_bytes(R->published(1), size_t(c.plan.total_slots) * kN * 4u) == am.dest_fnv,
       "dest dense4 == masked");
    ck(fnv_bytes(R->published(2), size_t(c.plan.total_slots) * kN * 4u) == am.dest_fnv,
       "dest d5 == masked");
    // lease/state release proof
    ck(fx.gt.active_leases() == 0u, "table leases zero");
    for (size_t wi = 0; wi < c.plan.windows.size(); ++wi)
        for (u32 r = 0; r < kRanks; ++r)
            if (!c.plan.windows[wi].ranks[r].launch_z.empty())
                ck(R->d5_active(wi, r) == 0u, "d5 leases zero");
    ck(pf.table_acq == pf.table_rel && pf.flight_acq == pf.flight_rel &&
           pf.d5_acq == pf.d5_rel, "runner lease balance");
    ck(chk.pin_acq == chk.pin_rel, "consumer pin balance");
    am.rows = chk.rows; am.slots = chk.slots;
    am.meta_fields = chk.meta_fields; am.asc_words = chk.asc_words;
    am.digest_rows = chk.digest_rows; am.digest_bytes = chk.digest_bytes;
    am.route_checks = chk.route_checks;
    am.wire_bytes = wire.wire_bytes(); am.latent_bytes = wire.latent_bytes();
    am.snap_bytes = m.snap_hmnl + m.snap_d5;
    am.peak_snap = R->peak_snap_;
    am.table_acq = pf.table_acq + chk.pin_acq / 2u;
    am.table_rel = pf.table_rel + chk.pin_rel / 2u;
    am.flight_acq = pf.flight_acq; am.flight_rel = pf.flight_rel;
    am.d5_acq = pf.d5_acq + chk.pin_acq / 2u;
    am.d5_rel = pf.d5_rel + chk.pin_rel / 2u;
    am.second_rej = pf.second_table_rejects + pf.second_d5_rejects;
    am.pin_acq = chk.pin_acq; am.pin_rel = chk.pin_rel;
    am.out_dig[0] = fnv_f32(out.latent);
    am.out_dig[1] = fnv_u16(out.normed);
    am.out_dig[2] = fnv_u16(out.routed);
    am.out_dig[3] = fnv_u16(out.shared);
    am.out_dig[4] = fnv_u16(out.streams);
    am.out_dig[5] = fnv_u16(out.read);
    am.state_fnv = state_fnv(*R, fx, c.plan);
    if (verbose) {
        std::printf("ARM case=%s variant=%s rows=%llu slots=%llu experts=%llu "
                    "meta_fields=%llu asc_words=%llu digest_rows=%llu "
                    "digest_bytes=%llu route_checks=%llu part_mul=%llu part_add=%llu "
                    "wire_bytes=%llu latent_bytes=%llu copy_bytes=%llu "
                    "snap_bytes=%llu peak_snap=%llu peak_meta=%llu "
                    "stall_lease=%llu rank_busy=%llu "
                    "table_acq_rel=%llu/%llu flight=%llu/%llu d5=%llu/%llu "
                    "pins=%llu/%llu second_rej=%llu "
                    "out_fnv=%016llx/%016llx/%016llx/%016llx/%016llx/%016llx "
                    "dest=%016llx state=%016llx read_diff=%zu\n",
                    c.spec.name, am.variant.c_str(),
                    (unsigned long long)am.rows, (unsigned long long)am.slots,
                    (unsigned long long)am.unique_experts,
                    (unsigned long long)am.meta_fields,
                    (unsigned long long)am.asc_words,
                    (unsigned long long)am.digest_rows,
                    (unsigned long long)am.digest_bytes,
                    (unsigned long long)am.route_checks,
                    (unsigned long long)am.part_muls,
                    (unsigned long long)am.part_adds,
                    (unsigned long long)am.wire_bytes,
                    (unsigned long long)am.latent_bytes,
                    (unsigned long long)am.copy_bytes,
                    (unsigned long long)am.snap_bytes,
                    (unsigned long long)am.peak_snap,
                    (unsigned long long)am.peak_meta,
                    (unsigned long long)am.stalls,
                    (unsigned long long)am.rank_busy,
                    (unsigned long long)am.table_acq,
                    (unsigned long long)am.table_rel,
                    (unsigned long long)am.flight_acq,
                    (unsigned long long)am.flight_rel,
                    (unsigned long long)am.d5_acq,
                    (unsigned long long)am.d5_rel,
                    (unsigned long long)am.pin_acq,
                    (unsigned long long)am.pin_rel,
                    (unsigned long long)am.second_rej,
                    (unsigned long long)am.out_dig[0],
                    (unsigned long long)am.out_dig[1],
                    (unsigned long long)am.out_dig[2],
                    (unsigned long long)am.out_dig[3],
                    (unsigned long long)am.out_dig[4],
                    (unsigned long long)am.out_dig[5],
                    (unsigned long long)am.dest_fnv,
                    (unsigned long long)am.state_fnv, am.read_diffs);
    }
    return am;
}

static void stall_probe(const Case& c, Fixture& fx, bool persistent,
                        u64* stalls_out, u64* rank_busy_out) {
    g_ctx = "stall_probe";
    d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
    auto R = make_runner(fx, c.plan, c, persistent ? d273::Variant::Leases
                                                   : d273::Variant::Copy,
                         &m, &pf, &st);
    const vector<u32> live = live_ranks(c.plan.windows[0]);
    for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "sp launch");
    for (u32 r : live) R->replay(0, r);
    u64 rb = 0;
    const auto lb = R->launch(0, live[0], &pf, &st);
    if (!lb.ok() && lb.detail == 0x7100u) ++rb;
    u64 stl = 0;
    write_native_to_shard(fx, u32(active_idx(fx.active, 0u)), true);
    d185::Stats bst{}; string berr;
    d244::LeaseTx tx(fx.gt);
    ck(tx.stage(fx.L, fx.pairs[0], d185::ChunkCfg{64u, true}, fx.hooks, &bst, &berr) ==
           d185::Err::Ok, "sp stage B");
    const d244::GErr ce = tx.commit();
    bool committed = ce == d244::GErr::Ok;
    if (ce == d244::GErr::Busy) ++stl; else ck(committed, "sp commit ok");
    const auto dz = R->reload_d5_slot(0, live[0], 0);
    if (!dz.ok() && dz.detail == 0x7200u) ++stl; else ck(dz.ok(), "sp d5 reload");
    if (committed) ck(tx.rollback() == d244::GErr::Ok, "sp rollback");
    else ck(tx.rollback() == d244::GErr::Ok, "sp drop staged");
    write_native_to_shard(fx, u32(active_idx(fx.active, 0u)), false);
    if (committed) ck(R->reload_d5_slot(0, live[0], 0).ok(), "sp restore d5 A");
    for (auto it = live.rbegin(); it != live.rend(); ++it)
        (void)R->complete(0, *it, &pf, &st);
    for (u32 r : live) {
        if (R->d5_active(0, r) != 0u) std::printf("SP_D5_LEAK r=%u\n", r);
    }
    if (stalls_out) *stalls_out = stl;
    if (rank_busy_out) *rank_busy_out = rb;
}

// ---------------------------------------------------------------------------
// Negative / edge suite (T2_shared, persistent lease wire)
// ---------------------------------------------------------------------------
static bool dest_all_sentinel(d273::Runner& R, const Case& c) {
    const size_t words = size_t(c.plan.total_slots) * kN;
    for (int k = 0; k < 3; ++k) {
        const float* d = R.published(k);
        for (size_t i = 0; i < words; ++i)
            if (fbits(d[i]) != kSent) return false;
    }
    return true;
}

static TailOut consume_wire(d295::Wire& wire, const Case& c, const Specs& sp,
                            d295::Checks& chk) {
    (void)chk;
    const d295::Key key = d295_key();
    vector<me14::SlotIdentity> ids(c.plan.total_slots);
    for (u32 g = 0; g < c.plan.total_slots; ++g) {
        const auto& t = wire.tags[g];
        ids[g] = me14::SlotIdentity{t.gslot, (t.local_rec << 16) | t.z,
                                    t.epoch, t.rank, t.expert};
    }
    const u32 ve = me14::validate_slots(c.plan, ids, key.epoch);
    if (ve != me14::kOk) return TailOut{};
    me16::Operand op[kRanks];
    for (u32 r = 0; r < kRanks; ++r)
        op[r] = me16::Operand{wire.part.data() + size_t(r) * c.plan.S * kN, r};
    if (me16::validate_operands(op, kRanks) != me16::ReduceErr::Ok)
        return TailOut{};
    vector<float> latent(size_t(c.plan.S) * kN, 0.f);
    me16::reduce_span(op, 0, u64(c.plan.S) * kN, latent.data(), me16::Mode::F32_F32);
    return tail_chain(latent, c.plan.S, *c.fx, c.shared_out, sp);
}

static void neg_suite(Case& c, Fixture& fx, const Specs& sp) {
    g_ctx = "neg";
    const d295::Key key = d295_key();
    const d187::WindowPlan& w = c.plan.windows[0];
    const vector<u32> live = live_ranks(w);
    auto run_one = [&](bool persistent, bool do_complete,
                       vector<d295::RowTag>* out_tags,
                       d295::Wire* out_wire, TailOut* out_tail) -> bool {
        d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
        auto R = make_runner(fx, c.plan, c, persistent ? d273::Variant::Leases
                                                       : d273::Variant::Copy,
                             &m, &pf, &st);
        ck(R != nullptr, "neg runner init");
        if (!R) return false;
        vector<d295::RowTag> tags(c.plan.total_slots);
        vector<u8> seen(c.plan.total_slots, 0u);
        vector<float> cy(size_t(c.plan.total_slots) * kN, bitsf(kSent));
        d295::Wire wire;
        wire.pins = persistent;
        d295::Checks chk;
        for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "neg launch");
        for (u32 r : live) R->replay(0, r);
        for (u32 r : live)
            ck(d295::extract_window(*R, 0, r, c.plan, key, persistent, tags,
                                    seen, cy, &wire, chk, nullptr).ok(),
               "neg extract");
        if (do_complete) {
            for (auto it = live.rbegin(); it != live.rend(); ++it)
                (void)R->complete(0, *it, &pf, &st);
        }
        d295::dispatch(c.plan, key, tags, wire, chk);
        TailOut to = consume_wire(wire, c, sp, chk);
        ck(d295::pins_release(*R, wire, chk).ok(), "neg pins release");
        if (out_tags) *out_tags = tags;
        if (out_wire) *out_wire = std::move(wire);
        if (out_tail) *out_tail = to;
        return true;
    };

    // baseline elided: T2_shared plan has no padding
    vector<d295::RowTag> tags;
    d295::Wire wire;
    TailOut base;
    run_one(true, true, &tags, &wire, &base);

    // tag defects on the same wire
    auto check_tag = [&](const char* label, auto mut, d295::Err want) {
        d295::RowTag save = wire.tags[0];
        mut(wire.tags[0]);
        d295::Checks cc;
        const d295::Status s = d295::wire_check(c.plan, key, wire, &cc);
        wire.tags[0] = save;
        ck(s.e == want, label);
        std::printf("NEG case=%s kind=%s e=%s detail=0x%x\n", c.spec.name, label,
                    d295::err_name(s.e), s.detail);
    };
    check_tag("swapped_expert", [](d295::RowTag& t) { t.expert ^= 1u; },
              d295::Err::SwappedExpert);
    check_tag("wrong_layer", [](d295::RowTag& t) { t.layer = 11u; },
              d295::Err::WrongLayer);
    check_tag("wrong_owner", [](d295::RowTag& t) { t.rank = (t.rank + 1u) % 3u; },
              d295::Err::WrongOwner);
    check_tag("route_mismatch_wslot", [](d295::RowTag& t) { t.wslot ^= 1u; },
              d295::Err::RouteMismatch);
    check_tag("route_mismatch_token", [](d295::RowTag& t) { t.token ^= 1u; },
              d295::Err::RouteMismatch);
    check_tag("route_mismatch_rec", [](d295::RowTag& t) { t.local_rec ^= 1u; },
              d295::Err::RouteMismatch);
    check_tag("stale_epoch_tag", [](d295::RowTag& t) { t.epoch = 6u; },
              d295::Err::StaleCompletion);
    {
        auto bt = tags;
        bt[0].expert ^= 1u;
        d295::Wire wb;
        wb.T = wire.T; wb.topk = wire.topk; wb.N = wire.N; wb.R = wire.R;
        wb.layer = wire.layer; wb.group = wire.group; wb.epoch = wire.epoch;
        wb.part = wire.part; wb.tags = bt;
        d295::Checks cc;
        TailOut og = consume_wire(wb, c, sp, cc);
        ck(og.read.empty(), "checked residual consumer rejects bad slot tag");
        std::printf("NEG case=%s kind=consumer_gate tag_bad=1 tail_published=0\n",
                    c.spec.name);
    }
    {
        d295::Wire wb = std::move(wire); // preserve pins? move back below
        wire = std::move(wb);
        const u32 lsave = wire.layer;
        wire.layer = 11u;
        d295::Checks cc;
        const d295::Status s = d295::wire_check(c.plan, key, wire, &cc);
        wire.layer = lsave;
        ck(s.e == d295::Err::WrongLayer, "wire wrong layer");
        std::printf("NEG case=%s kind=wire_wrong_layer e=%s\n", c.spec.name,
                    d295::err_name(s.e));
    }
    // legacy stamp ambiguity: RowStamp/D5Stamp carry no layer field.
    {
        d295::RowTag t = wire.tags[0];
        t.layer = 11u;
        d295::Key k11{11u, 8u, 7u};
        const d295::Status s = d295::tag_check_gslot(c.plan, k11, t, 0u);
        ck(s.ok(), "legacy layer-keyed stamp preserves same generation/shape");
        std::printf("LEGACY_AMBIG RowStamp=%zu D5Stamp=%zu has_layer=0 "
                    "key11_ok=%d adapter_key10=%s\n", sizeof(d204::RowStamp),
                    sizeof(d243::D5Stamp), int(s.ok()),
                    d295::err_name(d295::tag_check_gslot(c.plan, key, t, 0u).e));
    }
    // actual bind wrong layer
    {
        d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
        auto bad = make_runner(fx, c.plan, c, d273::Variant::Leases, &m, &pf, &st, true);
        ck(bad == nullptr, "wrong layer bind rejected by D273 init");
        std::printf("NEG case=%s kind=wrong_layer_bind init=%s\n", c.spec.name,
                    bad ? "unexpected_ok" : "rejected");
    }
    // swapped y-row witness through unguarded tags (naive read differs)
    {
        auto t2 = tags;
        std::swap(t2[0].y, t2[1].y);
        d295::Wire w2; d295::Checks chk2;
        d295::dispatch(c.plan, key, t2, w2, chk2);
        TailOut o2 = consume_wire(w2, c, sp, chk2);
        const size_t dr = diff_u16(base.read, o2.read).n;
        ck(dr > 0u, "swapped y row changes residual read");
        std::printf("NEG case=%s kind=swapped_y_naive tags_ok=1 read_changed=%d "
                    "read_diff_nonzero=1 guard_gap=y_content_not_tagged\n",
                    c.spec.name, int(dr > 0u));
    }
    // swapped snapshot record row -> digest check catches
    {
        d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
        auto R = make_runner(fx, c.plan, c, d273::Variant::Copy, &m, &pf, &st);
        for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "swcopy launch");
        for (u32 r : live) R->replay(0, r);
        u32 sw_r = kRanks; u32 pa = 0, pb = 1;
        for (u32 r : live) {
            const d273::Flight& ff = R->flight(0, r);
            bool found = false;
            for (u32 a = 0; a < ff.rows && !found; ++a)
                for (u32 b = a + 1; b < ff.rows; ++b)
                    if (ff.hb.st[a].expert != ff.hb.st[b].expert) {
                        sw_r = r; pa = a; pb = b; found = true; break;
                    }
            if (found) break;
        }
        vector<u8> tmp(d204::kRec);
        bool cross = false;
        if (sw_r >= kRanks) {
            // shared case: every rank's rows are one expert; copy rank1 row into rank0
            sw_r = live[0]; pa = 0; pb = 0; cross = true;
            const d273::Flight& other = R->flight(0, live[1]);
            std::memcpy(tmp.data(), R->flight(0, sw_r).snap_hmnl.data(), d204::kRec);
            std::memcpy(R->flight(0, sw_r).snap_hmnl.data(),
                        other.snap_hmnl.data(), d204::kRec);
        } else {
            ck(sw_r < kRanks, "distinct snapshot pair exists");
            d273::Flight& f0 = R->flight(0, sw_r);
            std::memcpy(tmp.data(), f0.snap_hmnl.data() + size_t(pa) * d204::kRec,
                        d204::kRec);
            std::memcpy(f0.snap_hmnl.data() + size_t(pa) * d204::kRec,
                        f0.snap_hmnl.data() + size_t(pb) * d204::kRec, d204::kRec);
            std::memcpy(f0.snap_hmnl.data() + size_t(pb) * d204::kRec,
                        tmp.data(), d204::kRec);
        }
        vector<d295::RowTag> tg(c.plan.total_slots);
        vector<u8> sn(c.plan.total_slots, 0u);
        vector<float> cy(size_t(c.plan.total_slots) * kN);
        d295::Checks cc;
        d295::Status es{};
        if (sw_r < kRanks)
            es = d295::extract_window(*R, 0, sw_r, c.plan, key, false, tg, sn, cy,
                                      nullptr, cc, nullptr);
        ck(es.e == d295::Err::StaleGen, "swapped snapshot record digest reject");
        if (cross) std::memcpy(R->flight(0, sw_r).snap_hmnl.data(), tmp.data(),
                               d204::kRec);
        std::printf("NEG case=%s kind=swapped_record e=%s detail=0x%x\n",
                    c.spec.name, d295::err_name(es.e), es.detail);
        for (auto it = live.rbegin(); it != live.rend(); ++it)
            (void)R->complete(0, *it, &pf, &st);
    }
    // stale epoch completion (pre-drain, leases intact) + fault after partial
    {
        d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
        auto R = make_runner(fx, c.plan, c, d273::Variant::Leases, &m, &pf, &st);
        for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "stale launch");
        for (u32 r : live) R->replay(0, r);
        vector<d295::RowTag> tg(c.plan.total_slots);
        vector<u8> sn(c.plan.total_slots, 0u);
        vector<float> cy(size_t(c.plan.total_slots) * kN);
        d295::Wire wg; wg.pins = true;
        d295::Checks cc;
        for (u32 r : live)
            d295::extract_window(*R, 0, r, c.plan, key, true, tg, sn, cy, &wg, cc, nullptr);
        const u32 ep = R->flight(0, live[0]).epoch;
        const u32 before = fx.gt.active_leases();
        const d273::Done de = R->complete(0, live[0], &pf, &st, 0u, ep + 7u);
        ck(de == d273::Done::EpochRejected, "old epoch completion rejected");
        ck(fx.gt.active_leases() == before, "stale completion kept flight leases");
        std::printf("NEG case=%s kind=stale_completion e=%s leases_intact=%u "
                    "epoch=%u want=%u\n", c.spec.name,
                    de == d273::Done::EpochRejected ? "epoch_rejected" : "other",
                    before, ep, ep + 7u);
        // drain normally? fault last after first pending publishes nothing
        for (int k = 0; k < 3; ++k)
            std::fill(R->dest(k).begin(), R->dest(k).end(), bitsf(kSent));
        bool invalid = false;
        for (size_t i = 0; i < live.size(); ++i) {
            const u32 r = live[i];
            const bool last = i + 1u == live.size();
            const d273::Done d = R->complete(0, r, &pf, &st, last ? 7u : 0u);
            if (last) invalid = d == d273::Done::Invalid;
            else ck(d == d273::Done::Pending, "fault partial pending");
        }
        ck(invalid, "fault last rank invalid");
        ck(dest_all_sentinel(*R, c), "fault after pending rank zero pub");
        d295::Checks pr;
        ck(d295::pins_release(*R, wg, pr).ok(), "fault pins release");
        ck(fx.gt.active_leases() == 0u, "fault active leases zero");
        // refill clean exact
        for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "refill launch");
        for (u32 r : live) R->replay(0, r);
        bool com = false;
        for (auto it = live.rbegin(); it != live.rend(); ++it)
            if (R->complete(0, *it, &pf, &st) == d273::Done::Committed) com = true;
        ck(com && dest_exact(*R, c), "fault refill exact");
        std::printf("NEG case=%s kind=partial_pub pending_rank_published=0 "
                    "fault_last=invalid zero_pub=1 refill_exact=1 consumer_state_untouched=1\n",
                    c.spec.name);
    }
    // invalid scale (asc 0/+inf precheck, scale fault in consumer gate)
    {
        d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
        auto R = make_runner(fx, c.plan, c, d273::Variant::Leases, &m, &pf, &st);
        for (int k = 0; k < 3; ++k)
            std::fill(R->dest(k).begin(), R->dest(k).end(), bitsf(kSent));
        const float keep = c.prod.asc[0];
        c.prod.asc[0] = 0.0f;
        const d204::JStatus s0 = R->launch(0, live[0], &pf, &st);
        c.prod.asc[0] = bitsf(0x7f800000u);
        const d204::JStatus s1 = R->launch(0, live[0], &pf, &st);
        c.prod.asc[0] = 1.5f;
        const d204::JStatus s2 = R->launch(0, live[0], &pf, &st);
        c.prod.asc[0] = keep;
        ck(s0.e == d204::JErr::Scale && s1.e == d204::JErr::Scale &&
               s2.e == d204::JErr::Scale, "invalid asc zero/inf/1.5 rejected prelaunch");
        ck(dest_all_sentinel(*R, c) && fx.gt.active_leases() == 0u,
           "invalid scale no publication/leases");
        {
            vector<me14::SlotIdentity> nids(c.plan.total_slots);
            vector<float> yf(size_t(c.plan.total_slots) * kN, 0.f);
            for (u32 g = 0; g < c.plan.total_slots; ++g) {
                const d295::RowTag& t = wire.tags[g];
                nids[g] = me14::SlotIdentity{t.gslot, (t.local_rec << 16) | t.z,
                                             t.epoch, t.rank, t.expert};
                std::memcpy(yf.data() + size_t(g) * kN, t.y, kN * 4u);
            }
            me14::JoinIn jin;
            jin.plan = c.plan; jin.ids = nids; jin.y_slots = yf.data();
            jin.producer_epoch = key.epoch; jin.producer_err = me14::kScale;
            jin.latent_norm_w = c.fx->norm_w.data(); jin.up_proj = c.fx->up.data();
            jin.shared_partials = &c.shared_p; jin.shared_splits = 1u;
            jin.streams = c.fx->streams.data();
            jin.write_logit = c.fx->write_logit.data();
            jin.retention_logit = c.fx->retention_logit.data();
            me14::JoinOut jout;
            ck(me14::join(jin, jout) == me14::kScale && jout.streams_out.empty(),
               "consumer rejects producer scale fault without publish");
        }
        std::printf("NEG case=%s kind=invalid_scale asc0=%s asc+inf=%s asc1.5=%s "
                    "zero_pub=1 release_once=1 consumer_no_publish=1\n", c.spec.name,
                    d204::jerr_name(s0.e), d204::jerr_name(s1.e),
                    d204::jerr_name(s2.e));
    }
    // old generation retained across reuse: gen1 lease/copy -> gen2 commit ->
    // B exact -> old stale -> rollback restores gen1 bytes -> A exact
    {
        d273::Meter m{}; d273::ReleaseProof pf{}; d273::Stall st{};
        auto R = make_runner(fx, c.plan, c, d273::Variant::Leases, &m, &pf, &st);
        vector<d295::RowTag> tg(c.plan.total_slots);
        vector<u8> sn(c.plan.total_slots, 0u);
        vector<float> cy(size_t(c.plan.total_slots) * kN);
        d295::Checks cc;
        d295::Wire wg; wg.pins = true;
        for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "og launch");
        for (u32 r : live) R->replay(0, r);
        for (u32 r : live)
            ck(d295::extract_window(*R, 0, r, c.plan, key, true, tg, sn, cy,
                                    &wg, cc, nullptr).ok(), "og extract");
        const d273::Flight& f0 = R->flight(0, live[0]);
        const d244::Lease old_tcp = f0.mask_cp[0];
        const d254::Lease5 old_d5cp = f0.d5_cp[0];
        d244::Lease stale_t = old_tcp; stale_t.gen ^= 1u;
        d254::Lease5 stale_5 = old_d5cp; stale_5.gen ^= 1u;
        const d244::GErr svt = fx.gt.validate(stale_t);
        const d244::GErr sv5 = R->d5(0, live[0]).validate(stale_5);
        ck(svt == d244::GErr::StaleLease && sv5 == d244::GErr::StaleLease,
           "stale gen lease copies rejected StaleLease");
        std::printf("STALE_GEN_COPY table=%s d5=%s gen_flip=1\n",
                    d244::gerr_name(svt), d244::gerr_name(sv5));
        const u32 ai0 = u32(active_idx(fx.active, 0u));
        d185::Stats bst{}; string berr;
        write_native_to_shard(fx, ai0, true);
        d244::LeaseTx tx(fx.gt);
        ck(tx.stage(fx.L, fx.pairs[0], d185::ChunkCfg{64u, true}, fx.hooks,
                    &bst, &berr) == d185::Err::Ok, "og stage B");
        const d244::GErr c1 = tx.commit();
        const auto dz = R->reload_d5_slot(0, live[0], 0);
        ck(c1 == d244::GErr::Busy && !dz.ok() && dz.detail == 0x7200u,
           "og B blocked while leased");
        bool com = false;
        for (auto it = live.rbegin(); it != live.rend(); ++it)
            if (R->complete(0, *it, &pf, &st) == d273::Done::Committed) com = true;
        ck(com, "og commit A");
        d295::dispatch(c.plan, key, tg, wg, cc);
        TailOut oA = consume_wire(wg, c, sp, cc);
        const d295::Status rs = d295::pins_release(*R, wg, cc);
        ck(rs.ok(), "og pins release");
        ck(tx.commit() == d244::GErr::Ok, "og commit B gen2");
        const d185::Slot* sb = fx.gt.table().slot(0, 0, 0);
        ck(sb && sb->gen == 2u, "og gen2 table");
        const d244::GErr vt = fx.gt.validate(old_tcp);
        ck(vt != d244::GErr::Ok, "og old table lease invalid/stale");
        for (u32 r : live) {
            const d187::RankPlan& rp = c.plan.windows[0].ranks[r];
            const d207::Loader& ld = R->d5(0, r).loader();
            for (u32 s = 0; s < rp.launch_z.size(); ++s) {
                const d207::Slot* sl = ld.slot(s);
                if (sl && sl->expert == 0u)
                    ck(R->reload_d5_slot(0, r, s).ok(), "og reload d5 B slot");
            }
        }
        const d244::GErr vd = R->d5(0, live[0]).validate(old_d5cp);
        ck(vd != d244::GErr::Ok, "og old d5 lease invalid/stale");
        const vector<u8> old_rec_saved(
            fx.hmnl_lay.p + size_t(ai0) * d204::kRec,
            fx.hmnl_lay.p + size_t(ai0 + 1u) * d204::kRec);
        // refill B exact
        vector<float> oracleA = c.oracle;
        compute_oracle(fx, c, true);
        // window refill via helper lambdas
        auto refill = [&](TailOut* out, d295::Wire* outw) {
            for (u32 r : live) ck(R->launch(0, r, &pf, &st).ok(), "og refill launch");
            for (u32 r : live) R->replay(0, r);
            vector<d295::RowTag> t2(c.plan.total_slots);
            vector<u8> s2(c.plan.total_slots, 0u);
            vector<float> c2(size_t(c.plan.total_slots) * kN);
            d295::Wire w2; w2.pins = true;
            d295::Checks ch2;
            for (u32 r : live) {
                const d295::Status es = d295::extract_window(*R, 0, r, c.plan, key, true,
                                                             t2, s2, c2, &w2, ch2, nullptr);
                if (!es.ok()) std::printf("OG_EXTRACT_FAIL r=%u e=%s d=0x%x\n", r,
                                          d295::err_name(es.e), es.detail);
                ck(es.ok(), "og refill extract");
            }
            bool cm = false;
            for (auto it = live.rbegin(); it != live.rend(); ++it)
                if (R->complete(0, *it, &pf, &st) == d273::Done::Committed) cm = true;
            ck(cm, "og refill commit");
            d295::dispatch(c.plan, key, t2, w2, ch2);
            *out = consume_wire(w2, c, sp, ch2);
            ck(d295::pins_release(*R, w2, ch2).ok(), "og refill pins release");
            if (outw) *outw = std::move(w2);
        };
        TailOut oB; d295::Wire wB;
        refill(&oB, &wB);
        ck(fnv_u16(oB.read) == fnv_u16(oA.read) ? false : true, "og B output differs A");
        ck(dest_exact(*R, c), "og B dest exact oracleB");
        ck(tx.rollback() == d244::GErr::Ok, "og rollback A");
        const d185::Slot* sa = fx.gt.table().slot(0, 0, 0);
        ck(sa && sa->published && sa->gen == 1u &&
               std::memcmp(sa->rec.p, old_rec_saved.data(), d204::kRec) == 0,
           "og gen1 bytes retained/restored exactly");
        write_native_to_shard(fx, ai0, false);
        for (u32 r : live) {
            const d187::RankPlan& rp = c.plan.windows[0].ranks[r];
            const d207::Loader& ld = R->d5(0, r).loader();
            for (u32 s = 0; s < rp.launch_z.size(); ++s) {
                const d207::Slot* sl = ld.slot(s);
                if (sl && sl->expert == 0u)
                    ck(R->reload_d5_slot(0, r, s).ok(), "og reload d5 A slot");
            }
        }
        TailOut oA2; d295::Wire wA;
        refill(&oA2, &wA);
        c.oracle = oracleA;
        ck(fnv_u16(oA2.read) == fnv_u16(oA.read) && dest_exact(*R, c),
           "og refill A exact original");
        std::printf("OLD_GEN_RETAINED gen1_bytes=%llu commitB_busy=1 "
                    "d5_busy=1 genB=2 refillB_exact=1 old_table_lease=%s "
                    "old_d5_lease=%s rollback_gen1_exact=1 refillA_exact=1 "
                    "read_A=%016llx read_B=%016llx\n",
                    (unsigned long long)old_rec_saved.size(),
                    d244::gerr_name(vt), d244::gerr_name(vd),
                    (unsigned long long)fnv_u16(oA.read),
                    (unsigned long long)fnv_u16(oB.read));
    }
}

int d295_entry(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const string tmpdir = argc > 1 ? argv[1] : ".";
    std::printf("D295 lease -> D281 dispatch -> checked residual consumer "
                "(224-group T=1/2/8)\n");
    g_ctx = "fixture";
    vector<u32> active(kActiveA, kActiveA + 8);
    Fixture fx;
    build_fixture(fx, active, tmpdir);
    ck(fx.gt.table().count[0] == 171u && fx.gt.table().count[1] == 171u &&
           fx.gt.table().count[2] == 170u, "171/171/170");
    ck(d204::table_partition_ok(fx.gt.table()), "table partition ok");
    for (u32 e : active) {
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        const d185::Slot* sl = fx.gt.table().slot(own, 0, e);
        ck(sl && sl->published && sl->gen == 1u && sl->rec.n == d204::kRec,
           "active slot published gen1");
    }
    std::printf("FIXTURE active=%zu ranks=171/171/170 N=%u K=%u G=%u "
                "rec=%u/%llu native_payload=3x171/171/170 synthetic\n",
                active.size(), kN, kK, kG, d204::kRec,
                (unsigned long long)kD5Rec);

    const Specs sp = make_specs();
    const vector<CaseSpec> specs = make_cases();
    u64 total_copy_bytes = 0, total_persist_meta = 0;
    for (size_t ci = 0; ci < specs.size(); ++ci) {
        g_ctx = specs[ci].name;
        Case c;
        c.spec = specs[ci];
        build_case_case(c, u32(ci));
        c.fx = std::make_unique<d262::Fixtures>(c.spec.T);
        compute_oracle(fx, c, false);
        gen_shared(c.spec.T, c.shared_p);
        c.shared_out = shared_out_s(c.spec.T, 1u, c.shared_p);
        // unique experts vs shared entries
        vector<u32> uniq;
        u32 shared_slots = 0;
        for (const auto& row : c.spec.ids)
            for (u32 e : row) {
                if (std::find(uniq.begin(), uniq.end(), e) == uniq.end())
                    uniq.push_back(e);
                else ++shared_slots;
            }
        std::printf("CASE name=%s T=%u topk=%u slots=%u windows=%zu experts=%zu "
                    "disjoint_slots=%u shared_slots=%u ops=2*T*topk*N=%llu\n",
                    c.spec.name, c.spec.T, kTopK, c.plan.total_slots,
                    c.plan.windows.size(), uniq.size(), c.plan.total_slots - shared_slots,
                    shared_slots, (unsigned long long)(2ull * c.plan.total_slots * kN));
        for (size_t wi = 0; wi < c.plan.windows.size(); ++wi) {
            std::printf("WINDOW case=%s wi=%zu token0=%u M=%u slots=%u "
                        "rows_r0/r1/r2=%u/%u/%u U=%u\n", c.spec.name, wi,
                        c.plan.windows[wi].token0, c.plan.windows[wi].M,
                        c.plan.windows[wi].slots,
                        u32(c.plan.windows[wi].ranks[0].launch_z.size()),
                        u32(c.plan.windows[wi].ranks[1].launch_z.size()),
                        u32(c.plan.windows[wi].ranks[2].launch_z.size()),
                        c.plan.windows[wi].U());
        }
        const bool probe = c.spec.name == std::string("T2_shared");
        ArmMetrics p = run_arm(c, fx, sp, true, 1);
        ArmMetrics q = run_arm(c, fx, sp, false, 1);
        if (probe) {
            u64 sp_s = 0, sp_r = 0, sq_s = 0, sq_r = 0;
            stall_probe(c, fx, true, &sp_s, &sp_r);
            stall_probe(c, fx, false, &sq_s, &sq_r);
            p.stalls = sp_s; p.rank_busy = sp_r;
            q.stalls = sq_s; q.rank_busy = sq_r;
            ck(p.stalls == 2u && q.stalls == 0u, "stall probe 2/0");
            ck(p.rank_busy == 1u && q.rank_busy == 1u, "rank busy probe 1/1");
        }
        // exact comparison contract
        ck(p.rows == q.rows && p.slots == q.slots, "compare rows/slots equal");
        ck(p.meta_fields == q.meta_fields, "compare meta fields equal");
        ck(p.asc_words == q.asc_words, "compare asc words equal");
        ck(p.digest_rows == q.digest_rows && p.digest_bytes == q.digest_bytes,
           "compare digest rows/bytes equal");
        ck(p.route_checks == q.route_checks, "compare route checks equal");
        ck(p.part_muls == q.part_muls && p.part_adds == q.part_adds,
           "compare accumulation counts equal");
        ck(p.part_muls == u64(c.plan.total_slots) * kN &&
           p.part_adds == u64(c.plan.total_slots) * kN,
           "dispatch mul/add == slots*N");
        ck(p.wire_bytes == q.wire_bytes && p.latent_bytes == q.latent_bytes,
           "compare wire/latent bytes equal");
        ck(p.wire_bytes == 3ull * c.spec.T * kN * 4u, "wire bytes rank partials");
        ck(p.dest_fnv == q.dest_fnv && p.state_fnv == q.state_fnv,
           "compare dest/state fnv equal");
        for (int i = 0; i < 6; ++i)
            ck(p.out_dig[i] == q.out_dig[i], "compare stage output fnv equal");
        ck(p.read_diffs == 0u && q.read_diffs == 0u, "read indep equal");
        ck(p.copy_bytes == 0u && q.copy_bytes > 0u, "copy pays bytes leases zero");
        ck(p.snap_bytes == 0u && q.snap_bytes ==
               u64(c.plan.total_slots) * (d204::kRec + kD5Rec),
           "copy snapshot bytes exact per slot");
        ck(q.copy_bytes == q.snap_bytes + u64(c.plan.total_slots) * kN * 4u,
           "copy total = records + y");
        ck(p.peak_meta > 0u && q.peak_meta == 0u, "peak lease meta tradeoff");
        if (probe) {
            ck(p.stalls == 2u && q.stalls == 0u, "release stalls persistent 2 copy 0");
            ck(p.rank_busy == 1u && q.rank_busy == 1u, "rank busy same");
        }
        total_copy_bytes += q.copy_bytes;
        total_persist_meta += p.peak_meta;
        std::printf("COMPARE case=%s exact_contract=1 outputs_equal=1 states_equal=1 "
                    "counts_equal=%d wire_bytes=%llu latent_bytes=%llu "
                    "copy_extra_bytes=%llu peak_meta_lease=%llu/%llu "
                    "stalls_lease_copy=%llu/%llu pin_acq_rel=%llu/%llu "
                    "table_acq_rel=%llu/%llu copy=%llu/%llu d5_acq_rel=%llu/%llu "
                    "copy=%llu/%llu\n",
                    c.spec.name, int(p.meta_fields == q.meta_fields &&
                                     p.part_muls == q.part_muls &&
                                     p.rows == q.rows),
                    (unsigned long long)p.wire_bytes,
                    (unsigned long long)p.latent_bytes,
                    (unsigned long long)q.copy_bytes,
                    (unsigned long long)p.peak_meta, (unsigned long long)q.peak_meta,
                    (unsigned long long)p.stalls, (unsigned long long)q.stalls,
                    (unsigned long long)p.pin_acq, (unsigned long long)p.pin_rel,
                    (unsigned long long)p.table_acq, (unsigned long long)p.table_rel,
                    (unsigned long long)q.table_acq, (unsigned long long)q.table_rel,
                    (unsigned long long)p.d5_acq, (unsigned long long)p.d5_rel,
                    (unsigned long long)q.d5_acq, (unsigned long long)q.d5_rel);
        if (c.spec.name == std::string("T2_shared")) neg_suite(c, fx, sp);
    }
    std::printf("SUMMARY cases=%zu total_copy_extra_bytes=%llu "
                "peak_meta_lease_sum=%llu no_native_parity=1 me17_arithmetic_only=1\n",
                specs.size(), (unsigned long long)total_copy_bytes,
                (unsigned long long)total_persist_meta);
    std::printf("NATIVE: REFUSED generated fixture only; no device/wire-mode/GEMM "
                "order/model speed claim; ME16 reduce F32_F32 Asc + ME14 F32 latent "
                "frozen identical to D281; D273/D281 assertions preserved\n");
    std::printf("RESULT: %s checks=%llu failures=%llu\n",
                d295_fails ? "FAIL" : "PASS", (unsigned long long)d295_checks,
                (unsigned long long)d295_fails);
    return d295_fails ? 1 : 0;
}
