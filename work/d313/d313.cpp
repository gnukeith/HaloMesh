// D313: D295 leased W2 responses (1536 width) -> route inverse -> real 5632
// wide-read producer (eager linear_input == normed alias) -> D304 first-head
// projection (704 BF16 rows) + conv channel 0, carrying epoch/ownership/leases
// and payload digests through the last consumer. Dev CPU host only.
#include "d295_adapter.hpp"
#include "d262.cpp"
#include "me16_agg.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

// Linked unmodified Q/d304/d304.cpp (compiled with -Dmain=d304_reference_main).
namespace d304 {
using u16 = uint16_t;
using u32 = uint32_t;
using f32 = float;
constexpr unsigned HOUSEHOLDER = 3u;
constexpr unsigned CONV_K = 4u;
constexpr unsigned HEAD_ROWS = 704u;
struct Fixture {
    std::vector<u16> W;
    std::vector<u16> X;
    std::array<u16, CONV_K> taps{};
};
Fixture make_fixture();
struct ProjOut {
    std::vector<f32> fp;
    std::vector<u16> bf;
};
ProjOut project_head0(const u16 *w, size_t w_row_stride, const u16 *x,
                      unsigned tile, bool tile_cast = false,
                      bool trunc_cast = false);
struct Conv0 { f32 u, silu; u16 narrow; };
Conv0 conv0(const std::array<f32, HOUSEHOLDER> &past, f32 cur,
            const std::array<u16, CONV_K> &taps);
struct UDiff { size_t count = 0, first = 0; u16 a = 0, b = 0; };
struct FDiff { size_t count = 0, first = 0; u32 a = 0, b = 0; };
UDiff diff_u16(const std::vector<u16> &x, const std::vector<u16> &y);
FDiff diff_f32(const std::vector<f32> &x, const std::vector<f32> &y);
u32 fbits(f32 x);
}  // namespace d304

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::array;
using std::string;
using std::unique_ptr;
using std::vector;

static constexpr u32 kN = 1536u, kK = 7168u, kG = 224u, kH = 5632u, kS = 3u;
static constexpr u32 kRanks = 3u, kExperts = 512u, kTopK = 10u;
static constexpr u64 kD5Rec = d243::kD5Rec;
static const u32 kActiveA[10] = {0u, 1u, 2u, 170u, 171u, 200u, 341u, 342u, 400u, 511u};
static const u32 kTiles[6] = {16u, 32u, 64u, 128u, 256u, 512u};

static u64 s_checks = 0, s_fails = 0;
static const char* g_ctx = "init";
static void ck(bool ok, const char* why) {
    ++s_checks;
    if (!ok) {
        ++s_fails;
        std::printf("FAIL [%s] %s\n", g_ctx, why);
    }
}

static inline u32 fbits(float f) { u32 u; std::memcpy(&u, &f, 4); return u; }
static inline float bitsf(u32 u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float bfexp(u16 b) { return bitsf(u32(b) << 16); }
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

static u64 fnv_bytes(const void* p, size_t n) {
    const u8* q = static_cast<const u8*>(p);
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
    return h;
}
static u64 fnv_u16(const vector<u16>& v) { return fnv_bytes(v.data(), v.size() * 2u); }
static u64 fnv_f32_row(const float* p, size_t n) { return fnv_bytes(p, n * 4u); }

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

// ---------------------------------------------------------------------------
// Host replay wrappers for actual e224 dense4/masked/D5 bodies (D295).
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
// Synthetic M source fixture (3 rank shards, 10 whole active experts).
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
                ne.s[size_t(r) * kG + g] = 254u;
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

struct Fixture {
    vector<u32> active;
    string path[8];
    hml5::Loader L;
    vector<d185::ExpertPair> pairs;
    d185::PosixHooks hooks;
    d244::GuardedTable gt;
    vector<d243::NativeExpert> native;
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
    ck(cnt_rank[0] <= 4u && cnt_rank[1] <= 2u * 2u && cnt_rank[2] <= 4u,
       "active expert shard capacity");
    hml5::Loader& L = fx.L;
    const hm_w2p::LayerKey key{10u, 8u};
    L.spec.expert_latent = kN; L.spec.expert_hidden = kK;
    L.spec.n_experts = kExperts; L.census.ranks = kRanks;
    constexpr u32 kShards = 7u;
    L.shards.resize(kShards);
    fx.native.resize(Rlay);
    for (u32 i = 0; i < Rlay; ++i) fill_native(active[i], fx.native[i]);
    for (u32 s = 0; s < kShards; ++s) {
        fx.path[s] = dir + "/d313_pay_" + std::to_string(long(::getpid())) +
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
    }
}

// ---------------------------------------------------------------------------
// Case production (D281 recipe: slot_act_asc, D187 plan, D243 oracle rows).
// ---------------------------------------------------------------------------
struct CaseSpec {
    const char* name;
    u32 T;
    bool shared;
    vector<vector<u32>> ids;
};
static vector<CaseSpec> make_cases() {
    vector<CaseSpec> v;
    const vector<u32> ids10 = {0u, 1u, 2u, 170u, 171u, 200u, 341u, 342u, 400u, 511u};
    v.push_back({"T1_top10", 1u, false, {ids10}});
    v.push_back({"T2_top10", 2u, true, {ids10, ids10}});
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
           c.plan.total_slots == c.spec.T * kTopK, "plan geometry top10/224 groups");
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
    }
    for (float a : c.prod.asc) {
        const u32 ab = fbits(a);
        ck(ab != 0u && (ab & 0x7fffffu) == 0u && ab < 0x7f800000u,
           "asc exact nonzero power of two");
        if (ab != 0x3f800000u) ++c.prod.asc_non127;
        if (ab == 0x80000000u) ++c.prod.asc_negzero;
    }
}

static void compute_oracle(const Fixture& fx, Case& c) {
    vector<float> act, asc;
    c.oracle.assign(size_t(c.plan.total_slots) * kN, 0.f);
    for (u32 g = 0; g < c.plan.total_slots; ++g) {
        const u32 m = g / kTopK, k = g % kTopK;
        const u32 e = c.spec.ids[m][k];
        const int ai = active_idx(fx.active, e);
        ck(ai >= 0, "oracle active expert");
        const d243::NativeExpert& ne = fx.native[size_t(ai)];
        const u32 er = d243::oracle_w2_row(
            ne, c.prod.act.data() + size_t(g) * kK,
            c.prod.asc.data() + size_t(g) * kG,
            c.oracle.data() + size_t(g) * kN);
        ck(er == 0u, "oracle status zero");
    }
}

// ---- ME14 affine / shared / fused write / D262 read (D295 tail) -----------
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

// ---------------------------------------------------------------------------
// D313 last-consumer binding, guards, and conditional projection.
// ---------------------------------------------------------------------------
namespace d313 {

enum class Err : u32 {
    Ok = 0,
    Shape,
    RouteMismatch,
    SwappedExpert,
    WrongLayer,
    WrongOwner,
    StaleCompletion,
    LeaseInvalid,
    PayloadMismatch,
    WidthStride,
    LinearAlias,
};

static const char* err_name(Err e) {
    switch (e) {
        case Err::Ok: return "ok";
        case Err::Shape: return "shape";
        case Err::RouteMismatch: return "route_mismatch";
        case Err::SwappedExpert: return "swapped_expert";
        case Err::WrongLayer: return "wrong_layer";
        case Err::WrongOwner: return "wrong_owner";
        case Err::StaleCompletion: return "stale_completion";
        case Err::LeaseInvalid: return "lease_invalid";
        case Err::PayloadMismatch: return "payload_mismatch";
        case Err::WidthStride: return "width_stride";
        case Err::LinearAlias: return "linear_alias";
    }
    return "?";
}

struct Status {
    Err e = Err::Ok;
    u32 detail = 0;
    bool ok() const { return e == Err::Ok; }
};

static Status map_d295(const d295::Status& s) {
    Err e = Err::RouteMismatch;
    switch (s.e) {
        case d295::Err::Ok: e = Err::Ok; break;
        case d295::Err::Shape: e = Err::Shape; break;
        case d295::Err::RouteMismatch: e = Err::RouteMismatch; break;
        case d295::Err::SwappedExpert: e = Err::SwappedExpert; break;
        case d295::Err::WrongLayer: e = Err::WrongLayer; break;
        case d295::Err::WrongOwner: e = Err::WrongOwner; break;
        case d295::Err::StaleGen: e = Err::StaleCompletion; break;
        case d295::Err::StaleCompletion: e = Err::StaleCompletion; break;
        case d295::Err::LeaseInvalid: e = Err::LeaseInvalid; break;
        case d295::Err::Scale: e = Err::PayloadMismatch; break;
        case d295::Err::PartialPublish: e = Err::PayloadMismatch; break;
    }
    return {e, s.detail};
}

struct ProducerParams {
    u32 T = 0, width = 0, row_stride = 0, weight_stride = 0, dtype = 0;
    u32 layer = 0, group = 0, epoch = 0;
    u32 linear_alias = 0;
    const u16* normed = nullptr;
    const u16* linear_input = nullptr;
    u64 normed_digest = 0, linear_digest = 0;
};

struct TileSummary {
    u32 tile = 0;
    size_t fp_diff = 0, bf_diff = 0, fp_total = 0, bf_total = 0;
    bool have_fp = false, have_bf = false;
    size_t first_fp_t = 0, first_fp_row = 0, first_bf_t = 0, first_bf_row = 0;
    u32 first_fp_a = 0, first_fp_b = 0;
    u16 first_bf_a = 0, first_bf_b = 0;
    vector<u64> head_fnv;
    vector<d304::Conv0> conv;
    vector<u16> flat_bf;
    vector<float> flat_fp;
};

struct FinalOut {
    Err e = Err::Ok;
    u32 detail = 0;
    bool ok() const { return e == Err::Ok; }
    u32 T = 0;
    vector<u32> tiles;
    vector<d304::ProjOut> scalar;
    vector<d304::Conv0> scalar_conv;
    vector<u64> scalar_head_fnv;
    vector<TileSummary> summaries;
};

static FinalOut fail(Err e, u32 detail) {
    FinalOut o;
    o.e = e;
    o.detail = detail;
    return o;
}

static Status check_evidence(d273::Runner& R, const d187::Plan& p,
                             const d295::Key& key, d295::Wire& wire,
                             const TailOut& tail, const vector<u64>& y_digest,
                             u64 part_digest, u64 read_digest,
                             const ProducerParams& pp, bool require_pins,
                             d295::Checks* checks_out, u64* payload_checks,
                             u64* lease_checks) {
    if (p.G != kG || p.N != kN || p.S != pp.T || wire.T != p.S ||
        wire.topk != p.top_k || wire.N != p.N || wire.R != p.ranks)
        return {Err::Shape, 1u};
    if (pp.width != kH || pp.row_stride != kH || pp.weight_stride != kH ||
        pp.dtype != 1u)
        return {Err::WidthStride, (pp.width << 16) | pp.row_stride};
    if (pp.layer != key.layer || pp.group != key.group ||
        wire.layer != key.layer || wire.group != key.group)
        return {Err::WrongLayer, 2u};
    if (pp.epoch != key.epoch || wire.epoch != key.epoch)
        return {Err::StaleCompletion, 3u};
    if (tail.read.size() != size_t(p.S) * kH)
        return {Err::Shape, 4u};
    if (!pp.normed || pp.normed != tail.read.data())
        return {Err::PayloadMismatch, 0x40u};
    if (pp.linear_alias != 1u || pp.linear_input != pp.normed)
        return {Err::LinearAlias, 5u};
    if (pp.normed_digest != read_digest || pp.linear_digest != read_digest)
        return {Err::PayloadMismatch, 0x41u};
    if (wire.tags.size() != p.total_slots ||
        wire.part.size() != size_t(p.ranks) * p.S * p.N ||
        y_digest.size() != p.total_slots)
        return {Err::Shape, 6u};

    d295::Checks wc;
    Status ws = map_d295(d295::wire_check(p, key, wire, &wc));
    if (!ws.ok()) return ws;
    if (checks_out) checks_out->add(wc);
    if (require_pins && !wire.pins)
        return {Err::LeaseInvalid, 0x100u};
    if (require_pins || wire.pins) {
        d295::Checks pc;
        Status ps = map_d295(d295::pins_validate(R, wire, pc));
        if (!ps.ok()) return ps;
        if (lease_checks) *lease_checks += u64(wire.tab_h.size() + wire.d5_h.size());
    }

    for (u32 g = 0; g < p.total_slots; ++g) {
        const float* y = wire.tags[g].y;
        if (!y) return {Err::RouteMismatch, g};
        if (fnv_f32_row(y, kN) != y_digest[g])
            return {Err::PayloadMismatch, g};
        if (payload_checks) ++*payload_checks;
    }
    if (fnv_bytes(wire.part.data(), wire.part.size() * 4u) != part_digest)
        return {Err::PayloadMismatch, 0x10000u};
    if (fnv_u16(tail.read) != read_digest)
        return {Err::PayloadMismatch, 0x20000u};
    if (payload_checks) *payload_checks += 2u;
    return {};
}

static d304::Conv0 conv_for(const vector<d304::ProjOut>& p, u32 t,
                            const array<u16, 4>& taps) {
    array<float, 3> past{0.f, 0.f, 0.f};
    if (t > 0u) past = {0.f, 0.f, bfexp(p[t - 1u].bf[0])};
    return d304::conv0(past, bfexp(p[t].bf[0]), taps);
}

static u64 fnv_bf_vec(const vector<u16>& v) { return fnv_bytes(v.data(), v.size() * 2u); }
static u64 fnv_f32_vec(const vector<float>& v) { return fnv_bytes(v.data(), v.size() * 4u); }

static FinalOut consume_and_project(
        d273::Runner& R, const d187::Plan& p, const d295::Key& key,
        d295::Wire& wire, const TailOut& tail, const vector<u64>& y_digest,
        u64 part_digest, u64 read_digest, const ProducerParams& pp,
        const d304::Fixture& wf, const vector<u32>& tiles, bool require_pins,
        d295::Checks* checks_out, u64* payload_checks, u64* lease_checks) {
    FinalOut out;
    out.T = p.S;
    out.tiles = tiles;
    const Status pre = check_evidence(R, p, key, wire, tail, y_digest,
                                      part_digest, read_digest, pp, require_pins,
                                      checks_out, payload_checks, lease_checks);
    if (!pre.ok()) return fail(pre.e, pre.detail);

    vector<d304::ProjOut> scalar;
    scalar.reserve(p.S);
    for (u32 t = 0; t < p.S; ++t)
        scalar.push_back(d304::project_head0(
            wf.W.data(), pp.weight_stride,
            tail.read.data() + size_t(t) * pp.row_stride, 0u));

    vector<d304::Conv0> sconv;
    vector<u64> sfvn;
    sconv.reserve(p.S); sfvn.reserve(p.S);
    for (u32 t = 0; t < p.S; ++t) {
        sconv.push_back(conv_for(scalar, t, wf.taps));
        sfvn.push_back(fnv_bf_vec(scalar[t].bf));
    }

    vector<TileSummary> sums;
    sums.reserve(tiles.size());
    for (u32 tile : tiles) {
        TileSummary ts;
        ts.tile = tile;
        ts.fp_total = size_t(p.S) * d304::HEAD_ROWS;
        ts.bf_total = ts.fp_total;
        vector<d304::ProjOut> pt;
        pt.reserve(p.S);
        for (u32 t = 0; t < p.S; ++t)
            pt.push_back(d304::project_head0(
                wf.W.data(), pp.weight_stride,
                tail.read.data() + size_t(t) * pp.row_stride, tile));
        for (u32 t = 0; t < p.S; ++t) {
            const d304::FDiff df = d304::diff_f32(scalar[t].fp, pt[t].fp);
            const d304::UDiff du = d304::diff_u16(scalar[t].bf, pt[t].bf);
            ts.fp_diff += df.count;
            ts.bf_diff += du.count;
            if (!ts.have_fp && df.count) {
                ts.have_fp = true;
                ts.first_fp_t = t; ts.first_fp_row = df.first;
                ts.first_fp_a = df.a; ts.first_fp_b = df.b;
            }
            if (!ts.have_bf && du.count) {
                ts.have_bf = true;
                ts.first_bf_t = t; ts.first_bf_row = du.first;
                ts.first_bf_a = du.a; ts.first_bf_b = du.b;
            }
            ts.head_fnv.push_back(fnv_bf_vec(pt[t].bf));
            ts.conv.push_back(conv_for(pt, t, wf.taps));
            ts.flat_bf.insert(ts.flat_bf.end(), pt[t].bf.begin(), pt[t].bf.end());
            ts.flat_fp.insert(ts.flat_fp.end(), pt[t].fp.begin(), pt[t].fp.end());
        }
        sums.push_back(std::move(ts));
    }

    const Status post = check_evidence(R, p, key, wire, tail, y_digest,
                                       part_digest, read_digest, pp, require_pins,
                                       checks_out, payload_checks, lease_checks);
    if (!post.ok()) return fail(post.e, post.detail);

    out.scalar = std::move(scalar);
    out.scalar_conv = std::move(sconv);
    out.scalar_head_fnv = std::move(sfvn);
    out.summaries = std::move(sums);
    return out;
}

}  // namespace d313

using namespace d313;

struct ArmMetrics {
    string variant;
    u32 topk = 0, T = 0, groups = 0;
    u64 rows = 0, slots = 0, unique_experts = 0;
    u64 meta_fields = 0, asc_words = 0, digest_rows = 0, digest_bytes = 0;
    u64 route_checks = 0, part_muls = 0, part_adds = 0;
    u64 wire_bytes = 0, latent_bytes = 0, read_bytes = 0, copy_bytes = 0;
    u64 snap_bytes = 0, peak_snap = 0, peak_meta = 0;
    u64 rank_busy = 0;
    u64 table_acq = 0, table_rel = 0, flight_acq = 0, flight_rel = 0;
    u64 d5_acq = 0, d5_rel = 0, second_rej = 0, pin_acq = 0, pin_rel = 0;
    u64 out_dig[6] = {};
    u64 y_digest_fnv = 0, part_fnv = 0;
    u64 state_fnv = 0, dest_fnv = 0;
    size_t read_diffs = 0;
};

struct Chain {
    unique_ptr<d273::Runner> R;
    d273::Meter m{};
    d273::ReleaseProof pf{};
    d273::Stall st{};
    vector<d295::RowTag> tags;
    vector<float> copy_y;
    d295::Wire wire;
    d295::Checks chk{};
    vector<me14::SlotIdentity> ids;
    vector<float> latent;
    TailOut tail;
    vector<u64> y_digest;
    u64 part_digest = 0, read_digest = 0;
    bool persistent = false;
    ArmMetrics am;
};

static bool build_chain(const Case& c, Fixture& fx, const Specs& sp,
                        bool persistent, Chain& ch) {
    g_ctx = persistent ? "persistent" : "copy";
    ch.persistent = persistent;
    ch.R = make_runner(fx, c.plan, c, persistent ? d273::Variant::Leases
                                                  : d273::Variant::Copy,
                       &ch.m, &ch.pf, &ch.st);
    if (!ch.R) return false;
    const d295::Key key = d295_key();
    ch.tags.assign(c.plan.total_slots, d295::RowTag{});
    vector<u8> seen(c.plan.total_slots, 0u);
    ch.copy_y.assign(size_t(c.plan.total_slots) * kN, bitsf(kSent));
    ch.wire.pins = persistent;
    for (size_t wi = 0; wi < c.plan.windows.size(); ++wi) {
        const d187::WindowPlan& w = c.plan.windows[wi];
        const vector<u32> live = live_ranks(w);
        for (u32 r : live) {
            const d204::JStatus l = ch.R->launch(wi, r, &ch.pf, &ch.st);
            if (!l.ok())
                std::printf("LAUNCH_FAIL wi=%zu r=%u e=%s d=0x%x\n", wi, r,
                            d204::jerr_name(l.e), l.detail);
            ck(l.ok(), "launch");
            if (!l.ok()) return false;
        }
        for (u32 r : live) ch.R->replay(wi, r);
        for (u32 r : live) {
            const d295::Status es = d295::extract_window(
                *ch.R, wi, r, c.plan, key, persistent, ch.tags, seen, ch.copy_y,
                &ch.wire, ch.chk, &ch.am.copy_bytes);
            if (!es.ok())
                std::printf("EXTRACT_FAIL e=%s d=0x%x\n",
                            d295::err_name(es.e), es.detail);
            ck(es.ok(), "extract_window");
            if (!es.ok()) return false;
            if (!persistent) {
                d273::Flight& fl = ch.R->flight(wi, r);
                fl.snap_hmnl.clear(); fl.snap_hmnl.shrink_to_fit();
                fl.snap_d5.clear(); fl.snap_d5.shrink_to_fit();
            }
        }
        ch.am.peak_meta = std::max(ch.am.peak_meta, ch.R->live_lease_meta());
        if (!live.empty()) {
            const auto lb = ch.R->launch(wi, live[0], &ch.pf, &ch.st);
            if (!lb.ok() && lb.detail == 0x7100u) ++ch.am.rank_busy;
        }
        bool committed = false;
        for (auto it = live.rbegin(); it != live.rend(); ++it) {
            const d273::Done d = ch.R->complete(wi, *it, &ch.pf, &ch.st);
            if (d == d273::Done::Committed) committed = true;
            else ck(d == d273::Done::Pending, "complete pending");
        }
        ck(committed, "window commit");
        if (!committed) return false;
    }
    for (u32 g = 0; g < c.plan.total_slots; ++g) ck(seen[g] == 1u, "gslot covered");

    ch.y_digest.assign(c.plan.total_slots, 0u);
    for (u32 g = 0; g < c.plan.total_slots; ++g) {
        const float* y = ch.tags[g].y;
        ck(y != nullptr, "tag y nonnull");
        if (!y) return false;
        ch.y_digest[g] = fnv_f32_row(y, kN);
    }
    ch.am.y_digest_fnv = fnv_bytes(ch.y_digest.data(), ch.y_digest.size() * 8u);

    const d295::Status ds = d295::dispatch(c.plan, key, ch.tags, ch.wire, ch.chk,
                                           &ch.am.part_muls, &ch.am.part_adds);
    ck(ds.ok(), "dispatch");
    if (!ds.ok()) return false;
    ch.part_digest = fnv_bytes(ch.wire.part.data(), ch.wire.part.size() * 4u);
    ch.am.part_fnv = ch.part_digest;

    d295::Checks wchk;
    ck(d295::wire_check(c.plan, key, ch.wire, &wchk).ok(), "wire check");
    ch.chk.add(wchk);
    d295::Checks pchk;
    ck(d295::pins_validate(*ch.R, ch.wire, pchk).ok(), "consumer pins validate pre-tail");

    ch.ids.assign(c.plan.total_slots, me14::SlotIdentity{});
    for (u32 g = 0; g < c.plan.total_slots; ++g) {
        const auto& t = ch.wire.tags[g];
        ch.ids[g] = me14::SlotIdentity{t.gslot, (t.local_rec << 16) | t.z,
                                       t.epoch, t.rank, t.expert};
    }
    const u32 ve = me14::validate_slots(c.plan, ch.ids, key.epoch);
    ck(ve == me14::kOk, "checked residual consumer validate_slots");
    if (ve != me14::kOk) return false;
    me16::Operand op[kRanks];
    for (u32 r = 0; r < kRanks; ++r)
        op[r] = me16::Operand{ch.wire.part.data() + size_t(r) * c.plan.S * kN, r};
    ck(me16::validate_operands(op, kRanks) == me16::ReduceErr::Ok,
       "ME16 operands validate");
    ch.latent.assign(size_t(c.plan.S) * kN, 0.f);
    me16::reduce_span(op, 0, u64(c.plan.S) * kN, ch.latent.data(), me16::Mode::F32_F32);
    ch.tail = tail_chain(ch.latent, c.plan.S, *c.fx, c.shared_out, sp);
    ch.read_digest = fnv_u16(ch.tail.read);

    // Frozen ME14 join reference and D262 independent read (D295 control).
    vector<float> yflat(size_t(c.plan.total_slots) * kN);
    for (u32 g = 0; g < c.plan.total_slots; ++g)
        std::memcpy(yflat.data() + size_t(g) * kN, ch.tags[g].y, kN * 4u);
    {
        me14::Policy pol;
        pol.residual = me14::Residual::kFused; pol.latent = me14::LatentCast::kF32;
        pol.norm_sqrt = me14::NormSqrt::kHostDouble; pol.reduce_update = true;
        pol.home_mode = 0; pol.inverse = d187::kRankPartialOrder;
        me14::JoinIn in;
        in.plan = c.plan; in.ids = ch.ids; in.y_slots = yflat.data();
        in.producer_epoch = key.epoch; in.producer_err = 0u;
        in.latent_norm_w = c.fx->norm_w.data(); in.up_proj = c.fx->up.data();
        in.shared_partials = &c.shared_p; in.shared_splits = 1u;
        in.streams = c.fx->streams.data();
        in.write_logit = c.fx->write_logit.data();
        in.retention_logit = c.fx->retention_logit.data();
        in.pol = pol;
        me14::JoinOut ref;
        ck(me14::join(in, ref) == me14::kOk, "ME14 join ref ok");
        ck(diff_f32(ch.tail.latent, ref.latent).n == 0u, "latent == ME14 join");
        ck(diff_u16(ch.tail.normed, ref.normed).n == 0u, "normed == ME14 join");
        ck(diff_u16(ch.tail.routed, ref.routed_full).n == 0u, "routed == ME14 join");
        ck(diff_u16(ch.tail.shared, ref.shared_out).n == 0u, "shared == ME14 join");
        ck(diff_u16(ch.tail.streams, ref.streams_out).n == 0u, "streams == ME14 join");
    }
    vector<u16> ind(ch.tail.read.size());
    d262::indep::run(ch.tail.streams.data(), c.plan.S, kS, kH, sp.rl_main.data(),
                     sp.norm_w1.data(), d262::kEps, ind.data());
    ch.am.read_diffs = diff_u16(ind, ch.tail.read).n;
    ck(ch.am.read_diffs == 0u, "read == D262 independent");

    ch.am.topk = c.plan.top_k;
    ch.am.T = c.plan.S;
    ch.am.groups = c.plan.G;
    ch.am.variant = persistent ? "persistent_lease" : "full_copy_checked";
    ch.am.unique_experts = fx.active.size();
    ch.am.out_dig[0] = fnv_f32_vec(ch.tail.latent);
    ch.am.out_dig[1] = fnv_u16(ch.tail.normed);
    ch.am.out_dig[2] = fnv_u16(ch.tail.routed);
    ch.am.out_dig[3] = fnv_u16(ch.tail.shared);
    ch.am.out_dig[4] = fnv_u16(ch.tail.streams);
    ch.am.out_dig[5] = fnv_u16(ch.tail.read);
    return true;
}

static ProducerParams make_pp(const Chain& ch, u32 row_stride = kH,
                              u32 weight_stride = kH) {
    ProducerParams pp;
    pp.T = ch.wire.T;
    pp.width = kH;
    pp.row_stride = row_stride;
    pp.weight_stride = weight_stride;
    pp.dtype = 1u;
    pp.layer = ch.wire.layer;
    pp.group = ch.wire.group;
    pp.epoch = ch.wire.epoch;
    pp.linear_alias = 1u;
    pp.normed = ch.tail.read.data();
    pp.linear_input = ch.tail.read.data();
    pp.normed_digest = ch.read_digest;
    pp.linear_digest = ch.read_digest;
    return pp;
}

static void print_projection(const char* case_name, const ProducerParams& pp,
                             const FinalOut& out, const Chain& ch,
                             const d304::Fixture& wf) {
    std::printf("PRODUCER case=%s T=%u topk=%u groups=%u width=%u row_stride=%u "
                "weight_stride=%u dtype=bf16 layer=%u group=%u epoch=%u "
                "linear_input_alias_normed=%d normed_fnv=%016llx linear_fnv=%016llx "
                "read_fnv=%016llx\n",
                case_name, pp.T, kTopK, kG, pp.width, pp.row_stride,
                pp.weight_stride, pp.layer, pp.group, pp.epoch,
                int(pp.linear_input == pp.normed),
                (unsigned long long)pp.normed_digest,
                (unsigned long long)pp.linear_digest,
                (unsigned long long)ch.read_digest);
    for (u32 t = 0; t < out.T; ++t) {
        const auto& s = out.scalar[t];
        const auto& c = out.scalar_conv[t];
        std::printf("SCALAR case=%s T=%u token=%u head0_x_fnv=%016llx "
                    "head0_rows=%u row0_fp=%08x row0_bf=%04x "
                    "conv0_u=%08x conv0_silu=%08x conv0_narrow=%04x\n",
                    case_name, out.T, t,
                    (unsigned long long)out.scalar_head_fnv[t],
                    d304::HEAD_ROWS, fbits(s.fp[0]), s.bf[0],
                    fbits(c.u), fbits(c.silu), c.narrow);
    }
    for (const auto& ts : out.summaries) {
        std::printf("TILED case=%s T=%u tile=%u fp32_diff=%zu/%zu bf16_diff=%zu/%zu "
                    "first_fp=", case_name, out.T, ts.tile, ts.fp_diff,
                    ts.fp_total, ts.bf_diff, ts.bf_total);
        if (ts.have_fp)
            std::printf("t%zu/r%zu:%08x/%08x", ts.first_fp_t, ts.first_fp_row,
                        ts.first_fp_a, ts.first_fp_b);
        else std::printf("-");
        std::printf(" first_bf=");
        if (ts.have_bf)
            std::printf("t%zu/r%zu:%04x/%04x", ts.first_bf_t, ts.first_bf_row,
                        ts.first_bf_a, ts.first_bf_b);
        else std::printf("-");
        std::printf(" head_fnv=");
        for (u32 t = 0; t < out.T; ++t)
            std::printf("t%u:%016llx", t, (unsigned long long)ts.head_fnv[t]);
        std::printf(" conv0=");
        for (u32 t = 0; t < out.T; ++t)
            std::printf("t%u:u=%08x,silu=%08x,narrow=%04x(serial=%04x,u=%08x) ",
                        t, fbits(ts.conv[t].u), fbits(ts.conv[t].silu),
                        ts.conv[t].narrow, out.scalar_conv[t].narrow,
                        fbits(out.scalar_conv[t].u));
        std::printf("\n");
    }
    const u64 passes = 1u + u64(out.summaries.size());
    const u64 weight_load = passes * u64(out.T) * u64(d304::HEAD_ROWS) * kH * 2u;
    const u64 x_load = passes * u64(out.T) * kH * 2u;
    const u64 muls = passes * u64(out.T) * u64(d304::HEAD_ROWS) * kH;
    std::printf("PROJ_COST case=%s T=%u passes=%llu weight_load_bytes=%llu "
                "x_load_bytes=%llu muls=%llu adds=%llu conv_tokens=%llu "
                "used_weight_bytes=%llu weight_storage_bytes=%zu "
                "taps=%04x,%04x,%04x,%04x\n",
                case_name, out.T, (unsigned long long)passes,
                (unsigned long long)weight_load, (unsigned long long)x_load,
                (unsigned long long)muls, (unsigned long long)muls,
                (unsigned long long)(passes * out.T),
                (unsigned long long)d304::HEAD_ROWS * kH * 2u,
                wf.W.size() * 2u,
                wf.taps[0], wf.taps[1], wf.taps[2], wf.taps[3]);
}

static void finish_release(Chain& ch, const Case& c, Fixture& fx,
                           u64& state_out) {
    d295::Checks pc;
    ck(map_d295(d295::pins_validate(*ch.R, ch.wire, pc)).ok(),
       "consumer pins validate post-tail");
    d295::Checks rc;
    const d295::Status rs = d295::pins_release(*ch.R, ch.wire, rc);
    ck(rs.ok(), "consumer pins release");
    ch.chk.add(rc);
    ck(fx.gt.active_leases() == 0u, "table leases zero");
    for (size_t wi = 0; wi < c.plan.windows.size(); ++wi)
        for (u32 r = 0; r < kRanks; ++r)
            if (!c.plan.windows[wi].ranks[r].launch_z.empty())
                ck(ch.R->d5_active(wi, r) == 0u, "d5 leases zero");
    ck(ch.pf.table_acq == ch.pf.table_rel &&
           ch.pf.flight_acq == ch.pf.flight_rel &&
           ch.pf.d5_acq == ch.pf.d5_rel, "runner lease balance");
    ck(ch.chk.pin_acq == ch.chk.pin_rel, "consumer pin balance");
    u64 dm = 0;
    ck(dest_exact(*ch.R, c, &dm), "dest exact oracle all readers");
    ck(ch.R->published(1) && ch.R->published(2), "three published readers");
    const u64 dest_fnv = fnv_bytes(ch.R->published(0),
                                   size_t(c.plan.total_slots) * kN * 4u);
    ck(fnv_bytes(ch.R->published(1), size_t(c.plan.total_slots) * kN * 4u) == dest_fnv,
       "dest dense4 == masked");
    ck(fnv_bytes(ch.R->published(2), size_t(c.plan.total_slots) * kN * 4u) == dest_fnv,
       "dest d5 == masked");
    state_out = state_fnv(*ch.R, fx, c.plan);

    ArmMetrics& am = ch.am;
    am.rows = ch.chk.rows; am.slots = ch.chk.slots;
    am.meta_fields = ch.chk.meta_fields; am.asc_words = ch.chk.asc_words;
    am.digest_rows = ch.chk.digest_rows; am.digest_bytes = ch.chk.digest_bytes;
    am.route_checks = ch.chk.route_checks;
    am.wire_bytes = ch.wire.wire_bytes();
    am.latent_bytes = ch.wire.latent_bytes();
    am.read_bytes = u64(ch.tail.read.size()) * 2u;
    am.snap_bytes = ch.m.snap_hmnl + ch.m.snap_d5;
    am.peak_snap = ch.R->peak_snap_;
    am.table_acq = ch.pf.table_acq + ch.chk.pin_acq / 2u;
    am.table_rel = ch.pf.table_rel + ch.chk.pin_rel / 2u;
    am.flight_acq = ch.pf.flight_acq; am.flight_rel = ch.pf.flight_rel;
    am.d5_acq = ch.pf.d5_acq + ch.chk.pin_acq / 2u;
    am.d5_rel = ch.pf.d5_rel + ch.chk.pin_rel / 2u;
    am.second_rej = ch.pf.second_table_rejects + ch.pf.second_d5_rejects;
    am.pin_acq = ch.chk.pin_acq; am.pin_rel = ch.chk.pin_rel;
    am.dest_fnv = dest_fnv;
    am.state_fnv = state_out;
}

static void print_arm(const Case& c, const ArmMetrics& am) {
    std::printf("ARM case=%s variant=%s topk=%u T=%u groups=%u plan_slots=%u "
                "slot_checks=%llu rows=%llu experts=%llu meta_fields=%llu asc_words=%llu "
                "digest_rows=%llu digest_bytes=%llu route_checks=%llu "
                "part_mul=%llu part_add=%llu wire_bytes=%llu latent_bytes=%llu "
                "read_bytes=%llu copy_bytes=%llu snap_bytes=%llu peak_snap=%llu "
                "peak_meta=%llu rank_busy=%llu table_acq_rel=%llu/%llu "
                "flight=%llu/%llu d5_acq_rel=%llu/%llu pins=%llu/%llu second_rej=%llu "
                "out_fnv=%016llx/%016llx/%016llx/%016llx/%016llx/%016llx "
                "y_digests=%016llx part_fnv=%016llx dest=%016llx state=%016llx "
                "read_diff=%zu\n",
                c.spec.name, am.variant.c_str(), am.topk, am.T, am.groups,
                c.plan.total_slots,
                (unsigned long long)am.slots, (unsigned long long)am.rows,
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
                (unsigned long long)am.read_bytes,
                (unsigned long long)am.copy_bytes,
                (unsigned long long)am.snap_bytes,
                (unsigned long long)am.peak_snap,
                (unsigned long long)am.peak_meta,
                (unsigned long long)am.rank_busy,
                (unsigned long long)am.table_acq, (unsigned long long)am.table_rel,
                (unsigned long long)am.flight_acq, (unsigned long long)am.flight_rel,
                (unsigned long long)am.d5_acq, (unsigned long long)am.d5_rel,
                (unsigned long long)am.pin_acq, (unsigned long long)am.pin_rel,
                (unsigned long long)am.second_rej,
                (unsigned long long)am.out_dig[0],
                (unsigned long long)am.out_dig[1],
                (unsigned long long)am.out_dig[2],
                (unsigned long long)am.out_dig[3],
                (unsigned long long)am.out_dig[4],
                (unsigned long long)am.out_dig[5],
                (unsigned long long)am.y_digest_fnv,
                (unsigned long long)am.part_fnv,
                (unsigned long long)am.dest_fnv,
                (unsigned long long)am.state_fnv, am.read_diffs);
}

// Clone only metadata/payload/tags for shadow negative wires (no live handles).
static d295::Wire clone_wire_meta(const d295::Wire& src) {
    d295::Wire w;
    w.T = src.T; w.topk = src.topk; w.N = src.N; w.R = src.R;
    w.layer = src.layer; w.group = src.group; w.epoch = src.epoch;
    w.part = src.part; w.tags = src.tags; w.pins = false;
    return w;
}

static bool refused(const char* label, const FinalOut& out, Err want) {
    const bool ok = !out.ok() && out.e == want && out.scalar.empty() &&
                    out.summaries.empty() && out.scalar_conv.empty();
    ck(ok, label);
    std::printf("NEG case=T2_top10 kind=%s e=%s want=%s detail=0x%x "
                "tail_published=0\n",
                label, err_name(out.e), err_name(want), out.detail);
    if (!ok) std::printf("NEG_FAIL kind=%s got=%s want=%s\n", label,
                         err_name(out.e), err_name(want));
    return ok;
}

static void neg_suite(Case& c, Fixture& fx, const Specs& sp,
                      const d304::Fixture& wf) {
    g_ctx = "neg";
    Chain ch;
    ck(build_chain(c, fx, sp, true, ch), "neg chain build");
    g_ctx = "neg";
    if (!ch.R) return;
    const d295::Key key = d295_key();
    const ProducerParams basepp = make_pp(ch);
    vector<u32> tiles = {512u};
    FinalOut base = consume_and_project(
        *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
        ch.read_digest, basepp, wf, tiles, true, nullptr, nullptr, nullptr);
    ck(base.ok() && !base.scalar.empty(), "neg baseline positive");

    // 1. swapped route/tag: gslot permutation with unchanged stamp fields.
    {
        d295::Wire sw = clone_wire_meta(ch.wire);
        std::swap(sw.tags[0], sw.tags[1]);
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("swapped_route", o, Err::RouteMismatch);
    }
    // 2. swapped y rows with tags/stamps valid (D295 known gap) -> digest bind.
    {
        d295::Wire sw = clone_wire_meta(ch.wire);
        std::swap(sw.tags[0].y, sw.tags[1].y);
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("swapped_y_same_stamp", o, Err::PayloadMismatch);
    }
    // 3. wrong width stride: activation row stride and weight row stride.
    {
        ProducerParams pp = basepp;
        pp.row_stride = kH + 1u;
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_width_stride_x_plus1", o, Err::WidthStride);
        pp = basepp; pp.row_stride = kH - 1u;
        o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_width_stride_x_minus1", o, Err::WidthStride);
        pp = basepp; pp.weight_stride = kH + 1u;
        o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_width_stride_w_plus1", o, Err::WidthStride);
        pp = basepp; pp.weight_stride = kH - 1u;
        o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_width_stride_w_minus1", o, Err::WidthStride);
    }
    // 4. same stamp wrong payload in y, wire partials, and 5632 read.
    {
        vector<float> bad_y(ch.tags[0].y, ch.tags[0].y + kN);
        bad_y[0] = bitsf(fbits(bad_y[0]) ^ 1u);
        d295::Wire sw = clone_wire_meta(ch.wire);
        sw.tags[0].y = bad_y.data();
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("same_stamp_wrong_payload_y", o, Err::PayloadMismatch);
    }
    {
        d295::Wire sw = clone_wire_meta(ch.wire);
        sw.part[0] = bitsf(fbits(sw.part[0]) ^ 1u);
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("same_stamp_wrong_payload_wire", o, Err::PayloadMismatch);
    }
    {
        TailOut bad = ch.tail;
        bad.read[0] = u16(bad.read[0] ^ 1u);
        ProducerParams pp = basepp;
        pp.normed = bad.read.data();
        pp.linear_input = bad.read.data();
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, bad, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("same_stamp_wrong_payload_read5632", o, Err::PayloadMismatch);
    }
    // 5. epoch and ownership mismatches.
    {
        d295::Wire sw = clone_wire_meta(ch.wire);
        sw.epoch = ch.wire.epoch + 1u;
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_epoch", o, Err::StaleCompletion);
        sw = clone_wire_meta(ch.wire);
        sw.tags[0].rank = (sw.tags[0].rank + 1u) % kRanks;
        o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_owner", o, Err::WrongOwner);
        sw = clone_wire_meta(ch.wire);
        sw.tags[0].epoch = ch.wire.epoch + 1u;
        o = consume_and_project(
            *ch.R, c.plan, key, sw, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("wrong_epoch_tag", o, Err::StaleCompletion);
    }
    // 6. linear_input alias / digest binding.
    {
        ProducerParams pp = basepp;
        pp.linear_alias = 0u;
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("linear_input_not_alias", o, Err::LinearAlias);
        pp = basepp; pp.linear_input = nullptr;
        o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, pp, wf, tiles, false, nullptr, nullptr, nullptr);
        refused("linear_input_null", o, Err::LinearAlias);
    }
    // 7. Unguarded stride witnesses prove the refusal checks are non-vacuous.
    {
        // Interpret contiguous [2][5632] producer rows with stride 5633.
        vector<u16> shifted(size_t(c.plan.S) * kH + 1u, 0u);
        std::memcpy(shifted.data(), ch.tail.read.data(),
                    size_t(c.plan.S) * kH * 2u);
        const d304::ProjOut badx = d304::project_head0(
            wf.W.data(), kH, shifted.data() + size_t(1u) * (kH + 1u), 0u);
        const Cmp dx = diff_u16(base.scalar[1].bf, badx.bf);
        ck(dx.n > 0u, "unguarded x stride changes token1");
        std::printf("WITNESS x_stride=%u T=2_token1_bf16_diff=%zu/%u first=r%zu\n",
                    kH + 1u, dx.n, d304::HEAD_ROWS, dx.n ? dx.first : 0u);
        const d304::ProjOut badw = d304::project_head0(
            wf.W.data(), kH + 1u, ch.tail.read.data(), 0u);
        const Cmp dw = diff_u16(base.scalar[0].bf, badw.bf);
        ck(dw.n > 0u, "unguarded weight stride changes token0");
        std::printf("WITNESS w_stride=%u T=1_token0_bf16_diff=%zu/%u first=r%zu\n",
                    kH + 1u, dw.n, d304::HEAD_ROWS, dw.n ? dw.first : 0u);
    }
    // 8. lease invalidated between D295 tail and D304 consumer.
    {
        ck(!ch.wire.tab_h.empty() || !ch.wire.d5_h.empty(),
           "consumer pins acquired for invalidation test");
        d244::GErr re = d244::GErr::TxErr;
        if (!ch.wire.tab_h.empty()) re = ch.wire.tab_h[0].release();
        else if (!ch.wire.d5_h.empty()) re = ch.wire.d5_h[0].release();
        ck(re == d244::GErr::Ok, "invalidate one live consumer pin");
        FinalOut o = consume_and_project(
            *ch.R, c.plan, key, ch.wire, ch.tail, ch.y_digest, ch.part_digest,
            ch.read_digest, basepp, wf, tiles, true, nullptr, nullptr, nullptr);
        refused("lease_invalid_between_consumers", o, Err::LeaseInvalid);
        for (auto& h : ch.wire.tab_h) if (h.active()) (void)h.release();
        for (auto& h : ch.wire.d5_h) if (h.active()) (void)h.release();
        ck(fx.gt.active_leases() == 0u, "neg cleanup table leases zero");
        for (size_t wi = 0; wi < c.plan.windows.size(); ++wi)
            for (u32 r = 0; r < kRanks; ++r)
                if (!c.plan.windows[wi].ranks[r].launch_z.empty())
                    ck(ch.R->d5_active(wi, r) == 0u, "neg cleanup d5 leases zero");
        std::printf("NEG_CLEANUP active_table=%llu active_handles=0\n",
                    (unsigned long long)fx.gt.active_leases());
    }
}

// Unchanged D304 fixture control: exact witnesses reported by D304.
static bool d304_unchanged_control(const d304::Fixture& wf) {
    g_ctx = "d304_control";
    const d304::ProjOut s0 = d304::project_head0(wf.W.data(), kH, wf.X.data(), 0u);
    const d304::ProjOut t0 = d304::project_head0(wf.W.data(), kH, wf.X.data(), 512u);
    const d304::Conv0 c0 = d304::conv0(
        {0.f, 0.f, 0.f}, bfexp(s0.bf[0]), wf.taps);
    const bool ok = fbits(s0.fp[0]) == 0x3fbf2de4u &&
                    fbits(t0.fp[0]) == 0x3fbf2de0u &&
                    s0.bf[0] == 0x3fbfu && t0.bf[0] == 0x3fbfu &&
                    c0.narrow == 0x3d8du;
    ck(ok, "D304 unchanged fixture witnesses");
    std::printf("D304_CONTROL serial_row0_fp=%08x tiled512_row0_fp=%08x "
                "serial_row0_bf=%04x tiled512_row0_bf=%04x conv0_narrow=%04x "
                "witness_ok=%d\n",
                fbits(s0.fp[0]), fbits(t0.fp[0]), s0.bf[0], t0.bf[0],
                c0.narrow, int(ok));
    return ok;
}

static void print_refusal_native() {
    std::printf("UNSUPPORTED earliest=gdp_projection_body_absent "
                "source=official-model.txt:80,524-528\n");
    std::printf("UNSUPPORTED detail=d313_producer_to_d304_native_body_absent; "
                "d304_accumulation_order_tile_fma_and_cast_placement_unpinned; "
                "d262_producer_RMSNorm_tl.sum_reduction_order_and_eager_RMSNorm_body_unpinned\n");
    std::printf("UNSUPPORTED next=conv_4tap_orientation_and_silu_narrow_unpinned; "
                "native_checkpoint_not_supplied_and_not_loaded\n");
}
static void print_refusal_fused() {
    std::printf("UNSUPPORTED earliest=gdp_fused_mxfp8_linear_input_consumer_absent "
                "source=official-model.txt:80,524-528;"
                "official-wide_residual.txt:84-112,529-576\n");
    std::printf("UNSUPPORTED detail=fused_wqkv_gate_packing_and_quantized_activation_cast_unpinned; "
                "separate_wq_wk_wv_rows_declared_by_M_and_headers; "
                "eager_linear_input_equals_normed_only_at_official-wide_residual.txt:514-528\n");
}

int d313_entry(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    string mode = "run";
    string tmpdir = ".";
    for (int i = 1; i < argc; ++i) {
        const string a = argv[i];
        if (a == "--mode") {
            if (i + 1 >= argc) { std::printf("REFUSED missing_argument --mode\n"); return 2; }
            mode = argv[++i];
        } else if (a.rfind("--", 0) == 0) {
            std::printf("REFUSED unknown_argument %s\n", a.c_str());
            return 2;
        } else {
            tmpdir = a;
        }
    }
    if (mode == "native") { print_refusal_native(); return 2; }
    if (mode == "fused") { print_refusal_fused(); return 2; }
    if (mode != "run") {
        std::printf("REFUSED mode_unknown mode=%s\n", mode.c_str());
        return 2;
    }

    std::printf("ENV lane=work/d313 lock=5 core=5 strict_fp topk=10 groups=224 "
                "N=1536 K=7168 D=5632 dev_cpu_only no_network no_checkpoint\n");
    g_ctx = "fixture";
    const vector<u32> active(kActiveA, kActiveA + 10);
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
    std::printf("FIXTURE active=%zu ranks=171/171/170 N=%u K=%u G=%u topk=%u "
                "rec=%u/%llu synthetic_payload_only\n",
                active.size(), kN, kK, kG, kTopK, d204::kRec,
                (unsigned long long)kD5Rec);

    const Specs sp = make_specs();
    const d304::Fixture wf = d304::make_fixture();
    d304_unchanged_control(wf);

    const vector<CaseSpec> specs = make_cases();
    vector<Case> cases;
    cases.reserve(specs.size());
    for (size_t ci = 0; ci < specs.size(); ++ci) {
        g_ctx = specs[ci].name;
        Case c;
        c.spec = specs[ci];
        build_case_case(c, u32(ci));
        compute_oracle(fx, c);
        cases.push_back(std::move(c));
    }
    fx.native.clear();
    fx.native.shrink_to_fit();
    u64 total_copy_bytes = 0, total_peak_meta = 0, total_proj_passes = 0;
    u64 total_arm_rows = 0, total_arm_slots = 0, total_arm_meta = 0;
    u64 total_arm_asc = 0, total_digest_rows = 0, total_digest_bytes = 0;
    u64 total_route_checks = 0, total_part_mul = 0, total_part_add = 0;
    u64 total_wire_bytes = 0, total_latent_bytes = 0, total_read_bytes = 0;
    u64 total_peak_snap = 0, total_pin_acq = 0, total_pin_rel = 0;
    u64 total_proj_weight_load = 0, total_proj_x_load = 0;
    u64 total_proj_muls = 0, total_proj_adds = 0, total_proj_tiles = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        Case& c = cases[ci];
        g_ctx = c.spec.name;
        c.fx = std::make_unique<d262::Fixtures>(c.spec.T);
        gen_shared(c.spec.T, c.shared_p);
        c.shared_out = shared_out_s(c.spec.T, 1u, c.shared_p);
        vector<u32> uniq;
        u32 shared_slots = 0;
        for (const auto& row : c.spec.ids)
            for (u32 e : row) {
                if (std::find(uniq.begin(), uniq.end(), e) == uniq.end())
                    uniq.push_back(e);
                else ++shared_slots;
            }
        std::printf(                    "CASE name=%s T=%u topk=%u groups=%u slots=%u windows=%zu "
                    "experts=%zu disjoint_slots=%u shared_slots=%u "
                    "ops=2*T*topk*N=%llu asc_words=%llu asc_non127=%llu "
                    "asc_negzero=%llu\n",
                    c.spec.name, c.spec.T, kTopK, kG, c.plan.total_slots,
                    c.plan.windows.size(), uniq.size(),
                    c.plan.total_slots - shared_slots, shared_slots,
                    (unsigned long long)(2ull * c.plan.total_slots * kN),
                    (unsigned long long)c.prod.asc.size(),
                    (unsigned long long)c.prod.asc_non127,
                    (unsigned long long)c.prod.asc_negzero);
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

        ArmMetrics p_am, q_am;
        FinalOut p_out, q_out;
        bool have_p = false, have_q = false;
        for (bool persistent : {true, false}) {
            Chain ch;
            const bool built = build_chain(c, fx, sp, persistent, ch);
            ck(built, "build chain");
            if (!built) continue;
            const ProducerParams pp = make_pp(ch);
            const vector<u32> tiles(kTiles, kTiles + 6);
            d295::Checks guard_chk;
            u64 payload_checks = 0, lease_checks = 0;
            FinalOut out = consume_and_project(
                *ch.R, c.plan, d295_key(), ch.wire, ch.tail, ch.y_digest,
                ch.part_digest, ch.read_digest, pp, wf, tiles, persistent,
                &guard_chk, &payload_checks, &lease_checks);
            ck(out.ok(), "producer-bound D304 projection accepted");
            ch.chk.add(guard_chk);
            std::printf("GUARD case=%s variant=%s epoch=%u slot_validations=%llu "
                        "payload_checks=%llu lease_checks=%llu pass=%d\n",
                        c.spec.name, persistent ? "persistent_lease" : "full_copy_checked",
                        pp.epoch, (unsigned long long)ch.chk.slots,
                        (unsigned long long)payload_checks,
                        (unsigned long long)lease_checks, int(out.ok()));
            if (out.ok()) print_projection(c.spec.name, pp, out, ch, wf);
            u64 state_out = 0;
            finish_release(ch, c, fx, state_out);
            ck(ch.wire.pins == false || ch.wire.tab_h.empty(), "handles released");
            print_arm(c, ch.am);
            total_arm_rows += ch.am.rows;
            total_arm_slots += ch.am.slots;
            total_arm_meta += ch.am.meta_fields;
            total_arm_asc += ch.am.asc_words;
            total_digest_rows += ch.am.digest_rows;
            total_digest_bytes += ch.am.digest_bytes;
            total_route_checks += ch.am.route_checks;
            total_part_mul += ch.am.part_muls;
            total_part_add += ch.am.part_adds;
            total_wire_bytes += ch.am.wire_bytes;
            total_latent_bytes += ch.am.latent_bytes;
            total_read_bytes += ch.am.read_bytes;
            total_peak_snap += ch.am.peak_snap;
            total_pin_acq += ch.am.pin_acq;
            total_pin_rel += ch.am.pin_rel;
            const u64 passes = 1u + u64(out.summaries.size());
            total_proj_weight_load += passes * u64(out.T) * u64(d304::HEAD_ROWS) * kH * 2u;
            total_proj_x_load += passes * u64(out.T) * kH * 2u;
            total_proj_muls += passes * u64(out.T) * u64(d304::HEAD_ROWS) * kH;
            total_proj_adds += passes * u64(out.T) * u64(d304::HEAD_ROWS) * kH;
            total_proj_tiles += u64(out.summaries.size());
            if (persistent) { p_am = ch.am; p_out = out; have_p = true; }
            else { q_am = ch.am; q_out = out; have_q = true; }
            if (!persistent) total_copy_bytes += ch.am.copy_bytes;
            else total_peak_meta += ch.am.peak_meta;
            total_proj_passes += passes;
        }
        if (have_p && have_q) {
            ck(p_am.rows == q_am.rows && p_am.slots == q_am.slots, "compare rows/slots equal");
            ck(p_am.meta_fields == q_am.meta_fields, "compare meta fields equal");
            ck(p_am.asc_words == q_am.asc_words, "compare asc words equal");
            ck(p_am.digest_rows == q_am.digest_rows &&
                   p_am.digest_bytes == q_am.digest_bytes, "compare digest rows/bytes equal");
            ck(p_am.route_checks == q_am.route_checks, "compare route checks equal");
            ck(p_am.part_muls == q_am.part_muls &&
                   p_am.part_adds == q_am.part_adds, "compare accumulation counts equal");
            ck(p_am.part_muls == u64(c.plan.total_slots) * kN &&
                   p_am.part_adds == u64(c.plan.total_slots) * kN,
               "dispatch mul/add == slots*N");
            ck(p_am.wire_bytes == q_am.wire_bytes &&
                   p_am.latent_bytes == q_am.latent_bytes &&
                   p_am.read_bytes == q_am.read_bytes,
               "compare wire/latent/read bytes equal");
            ck(p_am.wire_bytes == 3ull * c.spec.T * kN * 4u,
               "wire bytes rank partials");
            ck(p_am.dest_fnv == q_am.dest_fnv && p_am.state_fnv == q_am.state_fnv,
               "compare dest/state fnv equal");
            for (int i = 0; i < 6; ++i)
                ck(p_am.out_dig[i] == q_am.out_dig[i], "compare stage output fnv equal");
            ck(p_out.ok() && q_out.ok(), "compare projection ok");
            if (p_out.ok() && q_out.ok()) {
                for (u32 t = 0; t < p_out.T; ++t) {
                    ck(diff_f32(p_out.scalar[t].fp, q_out.scalar[t].fp).n == 0u &&
                           diff_u16(p_out.scalar[t].bf, q_out.scalar[t].bf).n == 0u,
                       "compare scalar projection exact");
                }
                ck(p_out.summaries.size() == q_out.summaries.size(),
                   "compare tile summary count");
                for (size_t i = 0; i < p_out.summaries.size() &&
                                   i < q_out.summaries.size(); ++i) {
                    ck(diff_u16(p_out.summaries[i].flat_bf, q_out.summaries[i].flat_bf).n == 0u &&
                           diff_f32(p_out.summaries[i].flat_fp, q_out.summaries[i].flat_fp).n == 0u,
                       "compare tiled projection exact");
                }
            }
            ck(p_am.copy_bytes == 0u && q_am.copy_bytes > 0u,
               "copy pays bytes leases zero");
            ck(p_am.snap_bytes == 0u &&
                   q_am.snap_bytes == u64(c.plan.total_slots) * (d204::kRec + kD5Rec),
               "copy snapshot bytes exact per slot");
            ck(q_am.copy_bytes == q_am.snap_bytes + u64(c.plan.total_slots) * kN * 4u,
               "copy total = records + y");
            ck(p_am.peak_meta > 0u && q_am.peak_meta == 0u,
               "peak lease meta tradeoff");
            std::printf("COMPARE case=%s exact_contract=1 outputs_equal=1 "
                        "states_equal=1 counts_equal=1 projection_equal=1 "
                        "copy_extra_bytes=%llu peak_meta_lease=%llu/%llu "
                        "wire_bytes=%llu latent_bytes=%llu read_bytes=%llu\n",
                        c.spec.name,
                        (unsigned long long)q_am.copy_bytes,
                        (unsigned long long)p_am.peak_meta,
                        (unsigned long long)q_am.peak_meta,
                        (unsigned long long)p_am.wire_bytes,
                        (unsigned long long)p_am.latent_bytes,
                        (unsigned long long)p_am.read_bytes);
        }
        if (c.spec.name == std::string("T2_top10")) {
            neg_suite(c, fx, sp, wf);
        }
        c.fx.reset();
    }
    std::printf("COST_TOTAL arms=4 rows=%llu slots=%llu meta_fields=%llu "
                "asc_words=%llu digest_rows=%llu digest_bytes=%llu "
                "route_checks=%llu part_mul=%llu part_add=%llu "
                "wire_bytes=%llu latent_bytes=%llu read_bytes=%llu "
                "copy_extra_bytes=%llu peak_snap_sum=%llu peak_meta_sum=%llu "
                "pin_acq_rel=%llu/%llu\n",
                (unsigned long long)total_arm_rows,
                (unsigned long long)total_arm_slots,
                (unsigned long long)total_arm_meta,
                (unsigned long long)total_arm_asc,
                (unsigned long long)total_digest_rows,
                (unsigned long long)total_digest_bytes,
                (unsigned long long)total_route_checks,
                (unsigned long long)total_part_mul,
                (unsigned long long)total_part_add,
                (unsigned long long)total_wire_bytes,
                (unsigned long long)total_latent_bytes,
                (unsigned long long)total_read_bytes,
                (unsigned long long)total_copy_bytes,
                (unsigned long long)total_peak_snap,
                (unsigned long long)total_peak_meta,
                (unsigned long long)total_pin_acq,
                (unsigned long long)total_pin_rel);
    std::printf("PROJ_TOTAL arms=4 passes=%llu tiles=%llu "
                "weight_load_bytes=%llu x_load_bytes=%llu muls=%llu adds=%llu\n",
                (unsigned long long)total_proj_passes,
                (unsigned long long)total_proj_tiles,
                (unsigned long long)total_proj_weight_load,
                (unsigned long long)total_proj_x_load,
                (unsigned long long)total_proj_muls,
                (unsigned long long)total_proj_adds);
    std::printf("SUMMARY cases=%zu topk=%u groups=%u active_experts=%zu "
                "total_copy_extra_bytes=%llu peak_meta_lease_sum=%llu "
                "total_projection_passes=%llu no_native_parity=1 "
                "no_checkpoint=1 host_proxy_only=1\n",
                specs.size(), kTopK, kG, active.size(),
                (unsigned long long)total_copy_bytes,
                (unsigned long long)total_peak_meta,
                (unsigned long long)total_proj_passes);
    std::printf("RESULT: %s checks=%llu failures=%llu\n",
                s_fails ? "FAIL" : "PASS",
                (unsigned long long)s_checks, (unsigned long long)s_fails);
    return s_fails ? 1 : 0;
}
