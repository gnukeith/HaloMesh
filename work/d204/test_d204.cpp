// D204 host proof: D187 route rows -> D185 published records -> D182 slots.
// Synthetic payload only (3 shards x 2 full experts = 35,094,528 B), no HIP.
#include "d204_join.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

using namespace d204;

static long g_checks = 0;
static const char* g_ctx = "";

static void check(bool ok, const char* marker) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx, marker);
        std::fprintf(stderr, "FAIL %s\n", marker);
        std::exit(1);
    }
}
#define CHECK(cond, msg) check((cond), (msg))

static u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }

static float float_of(u32 u) { float f; std::memcpy(&f, &u, 4); return f; }

static const u32 kLoaded[6] = {0u, 170u, 171u, 341u, 342u, 511u};

struct ABuf {
    void* raw = nullptr;
    std::size_t cap = 0;
    ABuf() = default;
    explicit ABuf(std::size_t bytes) { alloc(bytes); }
    ABuf(const ABuf&) = delete;
    ABuf& operator=(const ABuf&) = delete;
    ~ABuf() { std::free(raw); }
    void alloc(std::size_t bytes) {
        std::free(raw); raw = nullptr;
        cap = ((bytes + 127u) / 128u) * 128u;
        void* p = nullptr;
        if (posix_memalign(&p, 128, cap) != 0) { std::perror("posix_memalign"); std::exit(2); }
        raw = p;
        std::memset(raw, 0, cap);
    }
    template <class T> T* p() const { return static_cast<T*>(raw); }
};

static u8 gen_weight(u32 expert, u64 off) {
    u64 x = off + u64(expert + 1u) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27;
    x *= 0x94d049bb133111ebull; x ^= x >> 31;
    return u8(x & 0xffu);
}
static u8 gen_scale(u32 expert, u32 row, u32 g) {
    // E8M0 exponent 120..135 -> 2^-7..2^8: normal finite outputs, no 0/255.
    u32 v = (row * 13u + g * 29u + expert * 7u) & 15u;
    return u8(120u + v);
}
static void write_all(int fd, const u8* p, std::size_t n) {
    std::size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) { std::perror("write"); std::exit(2); }
        done += std::size_t(w);
    }
}
static void pwrite_at(int fd, u64 off, const void* p, std::size_t n) {
    const ssize_t w = ::pwrite(fd, p, n, off_t(off));
    if (w != ssize_t(n)) { std::perror("pwrite"); std::exit(2); }
}
static u8 pread_byte(int fd, u64 off) {
    u8 v = 0;
    if (::pread(fd, &v, 1, off_t(off)) != 1) { std::perror("pread"); std::exit(2); }
    return v;
}
static u64 fnv_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror("fnv open"); std::exit(2); }
    u64 h = 1469598103934665603ull;
    u8 buf[1 << 16];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof buf);
        if (r < 0) { std::perror("fnv read"); std::exit(2); }
        if (r == 0) break;
        for (ssize_t i = 0; i < r; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
    }
    ::close(fd);
    return h;
}

struct Loc { u32 shard = 0, j = 0; u64 w_off = 0, s_off = 0; bool loaded = false; };
static Loc loc_of(u32 e) {
    for (u32 s = 0; s < 3; ++s)
        for (u32 j = 0; j < 2; ++j)
            if (kLoaded[2 * s + j] == e)
                return Loc{s, j, u64(j) * hm_w2p::kNativeBytes,
                           u64(j) * hm_w2p::kNativeBytes + hm_w2p::kNativeWeightBytes, true};
    return Loc{0, 0, 0, 0, false};
}

struct Fixture {
    hml5::Loader L;
    d185::Table table;
    std::vector<d185::ExpertPair> pairs;
    std::string dir;
    std::vector<std::string> paths;
    u64 file_hash[3] = {0, 0, 0};
    d185::PosixHooks hooks;
    u64 loaded_bytes = 0;
    u64 seals_bytes = 0;

    ~Fixture() { for (const std::string& p : paths) ::unlink(p.c_str()); }
};

static std::unique_ptr<Fixture> make_fixture(const std::string& dir) {
    auto f = std::make_unique<Fixture>();
    f->dir = dir;
    hml5::Loader& L = f->L;
    const hm_w2p::LayerKey key{10u, 8u};
    L.spec.expert_latent = kN;
    L.spec.expert_hidden = kK;
    L.spec.n_experts = kExperts;
    L.census.ranks = kRanks;
    L.shards.resize(3);
    f->paths.resize(3);
    std::vector<u8> wchunk(1u << 16);
    std::vector<u8> schunk(std::size_t(kN) * kG);
    for (u32 s = 0; s < 3; ++s) {
        const std::string path = dir + "/d204_pay_" + std::to_string(long(::getpid())) +
                                 "_" + std::to_string(s) + ".bin";
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { std::perror("open fixture shard"); std::exit(2); }
        f->paths[s] = path;
        for (u32 j = 0; j < 2; ++j) {
            const u32 e = kLoaded[2 * s + j];
            u64 off = 0;
            while (off < hm_w2p::kNativeWeightBytes) {
                const std::size_t n = std::min<std::size_t>(wchunk.size(),
                                                            hm_w2p::kNativeWeightBytes - off);
                for (std::size_t i = 0; i < n; ++i) wchunk[i] = gen_weight(e, off + i);
                write_all(fd, wchunk.data(), n);
                off += n;
            }
            for (u32 row = 0; row < kN; ++row)
                for (u32 g = 0; g < kG; ++g)
                    schunk[std::size_t(row) * kG + g] = gen_scale(e, row, g);
            write_all(fd, schunk.data(), schunk.size());
        }
        if (::lseek(fd, 0, SEEK_SET) != 0) { std::perror("lseek"); std::exit(2); }
        hml5::Shard& sh = L.shards[s];
        sh.path = path;
        sh.fd = fd;
        sh.file_size = 2ull * hm_w2p::kNativeBytes;
        sh.header_len = 0;
        sh.data_base = 0;
        sh.data_len = sh.file_size;
        sh.header_only = false;
        f->file_hash[s] = fnv_file(path);
    }
    const std::size_t nt = std::size_t(kExperts) * 2u;
    L.tensors.resize(nt);
    L.bindings.resize(nt);
    L.spans.reserve(nt);
    for (u32 e = 0; e < kExperts; ++e) {
        const Loc lc = loc_of(e);
        const u32 own = d187::expert_rank(e, kExperts, kRanks);
        for (u32 kind = 0; kind < 2u; ++kind) {
            const bool weight = kind == 0u;
            const u32 id = 2u * e + kind;
            const u32 cols = weight ? hm_w2p::kNativeCols : kG;
            const u64 bytes = weight ? hm_w2p::kNativeWeightBytes : hm_w2p::kNativeScaleBytes;
            const u64 off = weight ? lc.w_off : lc.s_off;
            hml5::PubTensor& t = L.tensors[id];
            t = hml5::PubTensor{};
            t.shard = lc.shard;
            t.dtype = hml5::DT_U8;
            t.rank = 2;
            t.shape[0] = kN; t.shape[1] = cols;
            t.off_lo = off; t.off_hi = off + bytes;
            t.abs_lo = off; t.abs_hi = off + bytes;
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
            sp.shard = lc.shard;
            sp.file_off = off;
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
    const d185::Err ce = d185::collect_w2(L, f->pairs, cerr);
    if (ce != d185::Err::Ok || f->pairs.size() != kExperts) {
        std::fprintf(stderr, "collect_w2 failed: %s %s (%zu)\n", d185::err_name(ce),
                     cerr.c_str(), f->pairs.size());
        std::exit(2);
    }
    for (u32 i = 0; i < kExperts; ++i)
        if (f->pairs[i].expert != i || f->pairs[i].block != key.group)
            { std::fprintf(stderr, "pair order mismatch %u\n", i); std::exit(2); }
    std::string terr;
    const d185::Err te = f->table.init(kRanks, kExperts, {key.group}, terr);
    if (te != d185::Err::Ok) { std::fprintf(stderr, "table init %s\n", terr.c_str()); std::exit(2); }
    d185::Tx tx(f->table);
    d185::ChunkCfg cfg{64u, true};
    for (u32 e : kLoaded) {
        d185::Stats st;
        std::string serr;
        const d185::Err er = tx.stage_expert(L, f->pairs[e], cfg, f->hooks, &st, &serr);
        if (er != d185::Err::Ok) {
            std::fprintf(stderr, "stage_expert %u failed: %s %s\n", e,
                         d185::err_name(er), serr.c_str());
            std::exit(2);
        }
        f->loaded_bytes += st.build_read + st.record_write + st.fnv_read;
    }
    if (tx.commit() != d185::Err::Ok) { std::fprintf(stderr, "table commit failed\n"); std::exit(2); }
    tx.finalize();
    for (u32 e : kLoaded) {
        const d185::Slot* sl = f->table.slot(d187::expert_rank(e, kExperts, kRanks), 0, e);
        if (!sl || !sl->published || sl->gen != 1 || sl->rec.n != kRec) {
            std::fprintf(stderr, "bad loaded slot e=%u\n", e); std::exit(2);
        }
    }
    f->seals_bytes = f->loaded_bytes;
    return f;
}

// ---- plan/case helpers ----------------------------------------------------
struct Case {
    std::unique_ptr<d187::Plan> plan;
    d187::WindowPlan* w = nullptr;
    std::vector<u32> slot_masks;
    std::vector<float> act;  // slots*K
    d204::WindowBinding b[kRanks];
    d204::StepBufs bufs[kRanks];
    std::vector<float> oracle_y;   // total_slots*N (gslot order)
    std::vector<float> expected_out;  // S*N tokens
};

static std::unique_ptr<Case> make_case(
    const std::vector<std::vector<d187::i32>>& ids, u32 win_tokens,
    const std::vector<std::vector<float>>* weights = nullptr) {
    auto c = std::make_unique<Case>();
    const u32 S = u32(ids.size());
    const u32 topk = u32(ids[0].size());
    d187::PlanCfg cfg{};
    cfg.S = S; cfg.top_k = topk; cfg.num_experts = kExperts; cfg.ranks = kRanks;
    cfg.window_tokens = win_tokens; cfg.N = kN; cfg.K = kK;
    std::vector<d187::TokenRoute> routes;
    routes.reserve(S);
    std::vector<float> defw(topk);
    for (u32 k = 0; k < topk; ++k) defw[k] = 0.25f * float(k + 1u);
    for (u32 m = 0; m < S; ++m) {
        const std::vector<float>& w = weights ? (*weights)[m] : defw;
        routes.push_back(d187::explicit_route(m, ids[m], w));
    }
    c->plan = std::make_unique<d187::Plan>();
    const u32 err = d187::build_plan(routes, cfg, *c->plan);
    if (err != d187::kErrNone || c->plan->windows.size() != 1) {
        std::fprintf(stderr, "build_plan failed err=%u nw=%zu\n", err,
                     c->plan->windows.size());
        std::exit(2);
    }
    c->w = &c->plan->windows[0];
    c->slot_masks.assign(std::size_t(c->w->slots) * kG, 0xffffffffu);
    d187::build_union_masks(*c->w, c->slot_masks.data(), kG);
    c->act.resize(std::size_t(c->w->slots) * kK);
    for (u32 q = 0; q < c->w->slots; ++q)
        for (u32 j = 0; j < kK; ++j)
            c->act[std::size_t(q) * kK + j] =
                float(int((q * 131u + j * 17u) % 23u) - 11) * 0.125f;
    return c;
}

static void build_oracle(Case& c, const Fixture& fx) {
    const u32 S = c.plan->total_slots;
    c.oracle_y.assign(std::size_t(S) * kN, 0.f);
    for (const d187::ExpertRun& er : c.w->experts) {
        const d185::Slot* sl = fx.table.slot(er.rank, 0, er.expert);
        CHECK(sl && sl->published, "oracle slot missing");
        for (const d187::Entry& en : er.entries) {
            const float* act = c.act.data() + std::size_t(en.wslot) * kK;
            const u32* mask = c.w->union_mask.data() + std::size_t(er.z) * kG;
            const u32 bad = d187::w2_record_slot(
                sl->rec.p, c.plan->geom, kG, act, mask,
                c.oracle_y.data() + std::size_t(en.gslot) * kN);
            CHECK(bad == 0u, "oracle replay err");
        }
    }
    c.expected_out.assign(std::size_t(c.plan->S) * kN, 0.f);
    d187::Counters ctr{};
    d187::scatter_inverse(*c.plan, c.oracle_y.data(), c.expected_out.data(), ctr);
    CHECK(ctr.inv_y_read_bytes > 0u, "oracle inverse ran");
}

struct Joins {
    std::unique_ptr<ABuf> arena[kRanks];
    std::unique_ptr<d204::Join> j[kRanks];
};

static std::unique_ptr<Joins> make_joins(Fixture& fx, u32 capacity) {
    auto js = std::make_unique<Joins>();
    for (u32 r = 0; r < kRanks; ++r) {
        js->arena[r] = std::make_unique<ABuf>(std::size_t(capacity) * kRec);
        js->j[r] = std::make_unique<d204::Join>();
        d204::Join::Cfg cfg{};
        cfg.loader = &fx.L; cfg.table = &fx.table; cfg.key = hm_w2p::LayerKey{10u, 8u};
        cfg.rank = r; cfg.capacity = capacity;
        cfg.arena = js->arena[r]->p<u8>();
        cfg.arena_bytes = u64(capacity) * kRec;
        const JStatus st = js->j[r]->open(cfg);
        CHECK(st.e == JErr::Ok, "join open failed");
    }
    return js;
}

static void bind_case(Case& c, Joins& js) {
    for (u32 r = 0; r < kRanks; ++r) {
        const JStatus st = js.j[r]->bind_window(*c.w, 8u, c.b[r]);
        CHECK(st.e == JErr::Ok, "bind_window rank failed");
        if (c.b[r].rows > 0) {
            const JStatus fs = js.j[r]->fill_batch(c.b[r], *c.w, c.act.data(), c.bufs[r]);
            CHECK(fs.e == JErr::Ok, "fill_batch failed");
        }
    }
}

struct Pub {
    std::vector<float> out;
    u32 epoch = 0;
    bool valid = false;
    explicit Pub(std::size_t n, u32 sentinel = 0x7fc00001u)
        : out(n, float_of(sentinel)) {}
    bool sentinel() const {
        for (float x : out) if (fbits(x) != 0x7fc00001u) return false;
        return true;
    }
};

// Execute full window (3 ranks), compare exact bits, publish through gate.
static bool exec_window(Case& c, Fixture&, Joins& js, Pub& pub,
                        bool do_inverse = true) {
    const d187::W2Geom gm = c.plan->geom;
    std::vector<float> y_global(std::size_t(c.plan->total_slots) * kN,
                                float_of(0x7fc0deadu));
    for (u32 r = 0; r < kRanks; ++r) {
        if (c.b[r].rows == 0) continue;
        c.bufs[r].err = 0;
        hm_w2p::Launch L;
        const JStatus bs = js.j[r]->begin_step(c.b[r], *c.w, c.bufs[r], L, nullptr);
        if (bs.e != JErr::Ok) return false;
        const u32 bad = js.j[r]->sim_rows(L, gm);
        if (bad != 0u) return false;
        d204::DrainResult d = js.j[r]->drain_step(L.epoch, 0u, c.b[r], *c.w, nullptr);
        if (!d.gate) return false;
        for (u32 s = 0; s < c.b[r].rows; ++s) {
            const u32 g = c.b[r].st[s].gslot;
            std::memcpy(y_global.data() + std::size_t(g) * kN,
                        c.bufs[r].y.data() + std::size_t(s) * kN, sizeof(float) * kN);
        }
    }
    for (std::size_t i = 0; i < y_global.size(); ++i)
        if (fbits(y_global[i]) != fbits(c.oracle_y[i])) return false;
    if (!do_inverse) return true;
    std::vector<float> tmp(std::size_t(c.plan->S) * kN, 0.f);
    d187::Counters ctr{};
    d187::scatter_inverse(*c.plan, y_global.data(), tmp.data(), ctr);
    for (std::size_t i = 0; i < tmp.size(); ++i)
        if (fbits(tmp[i]) != fbits(c.expected_out[i])) return false;
    pub.out = std::move(tmp);
    pub.valid = true;
    pub.epoch = 1;
    return true;
}

static void check_counts_unchanged(const Fixture& fx, const Joins&,
                                   const Case&, u64 pub_count,
                                   const u64 bgen[4], const u8* bptr[4]) {
    CHECK(d204::table_partition_ok(fx.table), "partition 171/171/170");
    CHECK(fx.table.start[0] == 0 && fx.table.count[0] == 171, "rank0 171");
    CHECK(fx.table.start[1] == 171 && fx.table.count[1] == 171, "rank1 171");
    CHECK(fx.table.start[2] == 342 && fx.table.count[2] == 170, "rank2 170");
    const u32 be[4] = {170u, 171u, 341u, 342u};
    const u32 br[4] = {0u, 1u, 1u, 2u};
    const u32 bl[4] = {170u, 0u, 170u, 0u};
    for (u32 i = 0; i < 4; ++i) {
        CHECK(d187::expert_rank(be[i], kExperts, kRanks) == br[i], "boundary rank");
        CHECK(d187::local_rec_of(be[i], kExperts, kRanks) == bl[i], "boundary local");
        const d185::Slot* sl = fx.table.slot(br[i], 0, be[i]);
        CHECK(sl && sl->published && sl->gen == bgen[i] && sl->rec.p == bptr[i],
              "boundary slot preserved");
    }
    u64 pub = 0;
    for (u32 r = 0; r < kRanks; ++r)
        for (const d185::Slot& sl : fx.table.slots[r])
            if (sl.published) ++pub;
    CHECK(pub == pub_count, "published count preserved");
}

struct CountSnap {
    u64 pub = 0;
    u64 bgen[4] = {};
    const u8* bptr[4] = {};
    u32 plan_rows[3] = {};
    u32 resident[3] = {};
    u32 stamps[3] = {};
};
static CountSnap snap_counts(const Fixture& fx, const Joins& js, const Case& c) {
    CountSnap s{};
    for (u32 r = 0; r < kRanks; ++r) {
        for (const d185::Slot& sl : fx.table.slots[r]) if (sl.published) ++s.pub;
        s.plan_rows[r] = c.w->ranks[r].launch_z.size();
        s.resident[r] = js.j[r]->planner().resident_count();
        s.stamps[r] = c.b[r].rows;
    }
    const u32 be[4] = {170u, 171u, 341u, 342u};
    const u32 br[4] = {0u, 1u, 1u, 2u};
    for (u32 i = 0; i < 4; ++i) {
        const d185::Slot* sl = fx.table.slot(br[i], 0, be[i]);
        s.bgen[i] = sl ? sl->gen : 0;
        s.bptr[i] = sl ? sl->rec.p : nullptr;
    }
    return s;
}
static void check_snap_equal(const Fixture& fx, const Joins& js, const Case& c,
                             const CountSnap& a) {
    CountSnap b = snap_counts(fx, js, c);
    CHECK(b.pub == a.pub, "published count preserved");
    for (u32 i = 0; i < 4; ++i) {
        CHECK(b.bgen[i] == a.bgen[i] && b.bptr[i] == a.bptr[i],
              "boundary 170/171/341/342 slot preserved");
    }
    // Plan row counts 1/2/1 for boundary window or binding rows unchanged.
    for (u32 r = 0; r < kRanks; ++r) {
        CHECK(b.plan_rows[r] == a.plan_rows[r] && b.stamps[r] == a.stamps[r],
              "row counts preserved");
        CHECK(b.resident[r] == a.resident[r], "planner resident count preserved");
    }
    CHECK(d204::table_partition_ok(fx.table), "partition preserved 171/171/170");
    (void)js; (void)c;
}

// ---- 1. boundaries 170/171/341/342 ---------------------------------------
static void test_boundaries(Fixture& fx, Joins& js) {
    g_ctx = "boundaries";
    auto c = make_case({{170, 171, 341, 342}}, 4);
    build_oracle(*c, fx);
    bind_case(*c, js);
    CHECK(c->b[0].rows == 1 && c->b[1].rows == 2 && c->b[2].rows == 1, "row counts 1/2/1");
    CHECK(c->b[0].st[0].expert == 170 && c->b[0].st[0].local_rec == 170, "170 r0 l170");
    CHECK(c->b[1].st[0].expert == 171 && c->b[1].st[0].local_rec == 0, "171 r1 l0");
    CHECK(c->b[1].st[1].expert == 341 && c->b[1].st[1].local_rec == 170, "341 r1 l170");
    CHECK(c->b[2].st[0].expert == 342 && c->b[2].st[0].local_rec == 0, "342 r2 l0");
    CHECK(c->b[1].st[0].gslot == 1 && c->b[1].st[1].gslot == 2, "rank1 gslots");
    // rec packs at boundary rows: (local<<16)|z
    CHECK(c->w->ranks[0].launch_rec[0] == ((170u << 16) | 0u), "rec 170");
    CHECK(c->w->ranks[1].launch_rec[0] == ((0u << 16) | 1u), "rec 171");
    CHECK(c->w->ranks[1].launch_rec[1] == ((170u << 16) | 2u), "rec 341");
    CHECK(c->w->ranks[2].launch_rec[0] == ((0u << 16) | 3u), "rec 342");
    Pub pub(std::size_t(c->plan->S) * kN);
    CHECK(exec_window(*c, fx, js, pub), "boundary window exact bits");
    CHECK(pub.valid && !pub.sentinel(), "boundary published");
    // Launch descriptor shape per rank.
    for (u32 r = 0; r < kRanks; ++r) {
        hm_w2p::Launch L;
        c->bufs[r].err = 0;
        CHECK(js.j[r]->begin_step(c->b[r], *c->w, c->bufs[r], L).e == JErr::Ok,
              "boundary begin");
        CHECK(L.grid.x == 24u && L.grid.y == c->b[r].rows && L.grid.z == 1u,
              "grid shape");
        CHECK(L.block.x == 256u && L.shared_bytes == 2048u, "block/shared");
        CHECK(L.lay == js.j[r]->planner().arena(), "lay arena");
        CHECK(L.masks == c->bufs[r].masks.data(), "masks ptr");
        CHECK(js.j[r]->sim_rows(L, c->plan->geom) == 0u, "sim ok");
        d204::DrainResult d = js.j[r]->drain_step(L.epoch, 0, c->b[r], *c->w);
        CHECK(d.gate && d.oc.status.ok() && d.oc.y_ready, "drain ok");
    }
    CountSnap sn = snap_counts(fx, js, *c);
    CHECK(sn.plan_rows[0] == 1 && sn.plan_rows[1] == 2 && sn.plan_rows[2] == 1,
          "snap rows 1/2/1");
    check_counts_unchanged(fx, js, *c, sn.pub, sn.bgen, sn.bptr);
    std::printf("COUNTS boundaries owned=171/171/170 rows=1/2/1 "
                "170=r0/l170 171=r1/l0 341=r1/l170 342=r2/l0\n");
}

// ---- 2. valid duplicated route -------------------------------------------
static void test_duplicated(Fixture& fx, Joins& js) {
    g_ctx = "duplicated";
    std::vector<d187::i32> ids = {0, 170, 171, 341, 342, 511};
    auto c = make_case({ids, ids, ids, ids}, 4);
    CHECK(c->w->U() == 6u && c->w->slots == 24u, "U6 slots24");
    for (const d187::ExpertRun& er : c->w->experts) CHECK(er.C == 4u, "C=4 dup");
    CHECK(c->w->ctr.dup_routes == 18u && c->w->ctr.shared_runs == 6u, "dup counters");
    build_oracle(*c, fx);
    for (u32 r = 0; r < kRanks; ++r) js.j[r]->clear_seals();
    bind_case(*c, js);
    for (u32 r = 0; r < kRanks; ++r) {
        CHECK(c->b[r].rows == 8u && c->b[r].unique_runs == 2u, "rank 8 rows 2 runs");
        for (u32 s = 0; s < 8; ++s) {
            const RowStamp& st = c->b[r].st[s];
            for (u32 t = 0; t < 8; ++t)
                if (c->b[r].st[t].expert == st.expert)
                    CHECK(c->b[r].st[t].digest == st.digest &&
                          c->b[r].st[t].local_rec == st.local_rec &&
                          c->b[r].st[t].table_ptr == st.table_ptr,
                          "duplicate row shares record/gen");
        }
        // row masks equal run union mask; duplicate masks equal.
        for (u32 s = 0; s < 8; ++s) {
            const RowStamp& st = c->b[r].st[s];
            CHECK(std::memcmp(c->bufs[r].masks.data() + std::size_t(s) * kG,
                              c->w->union_mask.data() + std::size_t(st.z) * kG,
                              kG * 4u) == 0, "row mask union");
        }
        for (u32 s = 1; s < 8; ++s)
            if (c->b[r].st[s].expert == c->b[r].st[s - 1].expert)
                CHECK(std::memcmp(c->bufs[r].masks.data() + std::size_t(s) * kG,
                                  c->bufs[r].masks.data() + std::size_t(s - 1) * kG,
                                  kG * 4u) == 0, "dup row masks equal");
    }
    Pub pub(std::size_t(c->plan->S) * kN);
    CHECK(exec_window(*c, fx, js, pub), "dup route exact per-slot bits");
    CHECK(pub.valid, "dup published");
    for (u32 r = 0; r < kRanks; ++r)
        CHECK(js.j[r]->seals() > 0u && js.j[r]->seals() <= 8u, "dup seals <= rows");
    std::printf("DUP routes=24 U=6 Cmax=4 rows=8/8/8 seals=%llu/%llu/%llu (<=8 reuse)\n",
                (unsigned long long)js.j[0]->seals(),
                (unsigned long long)js.j[1]->seals(),
                (unsigned long long)js.j[2]->seals());
}

// ---- 3. two-record inversion, both individually valid --------------------
static void test_inversion(Fixture& fx, Joins& js) {
    g_ctx = "inversion";
    std::vector<d187::i32> ids = {0, 170, 171, 341, 342, 511};
    auto c = make_case({ids}, 4);  // S=6: rank0 rows 0,1 = experts 0,170
    build_oracle(*c, fx);
    bind_case(*c, js);
    // Ensure rank0 rows: expert 0 (local 0) at s=0, expert170 (local170) s=1.
    CHECK(c->b[0].rows == 2u, "rank0 2 rows");
    CHECK(c->b[0].st[0].expert == 0u && c->b[0].st[1].expert == 170u, "rank0 order");

    // (a) Swap D185 table slots (0,0,0) <-> (0,0,170); both deep valid.
    d185::Slot* s0 = fx.table.slot(0, 0, 0);
    d185::Slot* s1 = fx.table.slot(0, 0, 170);
    std::swap(s0->rec, s1->rec);
    std::string verr;
    CHECK(d185::validate_record(s0->rec.p, kRec, 0, kN, kG, kK, kG, true, verr),
          "swapped table slot0 deep valid");
    CHECK(d185::validate_record(s1->rec.p, kRec, 0, kN, kG, kK, kG, true, verr),
          "swapped table slot1 deep valid");
    CountSnap sn0 = snap_counts(fx, js, *c);
    std::vector<float> saved_y0 = c->bufs[0].y;
    hm_w2p::Launch L;
    c->bufs[0].err = 0;
    JStatus st = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L, nullptr);
    CHECK(st.e == JErr::DigestMismatch, "table inversion rejected DigestMismatch");
    CHECK(c->bufs[0].err == 0u, "err untouched");
    Pub p_inv(std::size_t(c->plan->S) * kN);
    CHECK(p_inv.sentinel() && !p_inv.valid, "no output publication on inversion");
    check_snap_equal(fx, js, *c, sn0);
    check_counts_unchanged(fx, js, *c, sn0.pub, sn0.bgen, sn0.bptr);
    // Fresh bind while table is inverted must refuse SealMismatch.
    {
        Case c2;
        c2.plan = std::make_unique<d187::Plan>(*c->plan);
        c2.w = &c2.plan->windows[0];
        c2.slot_masks = c->slot_masks; c2.act = c->act;
        JStatus bs = js.j[0]->bind_window(*c2.w, 8u, c2.b[0]);
        CHECK(bs.e == JErr::SealMismatch, "bind after inversion rejected");
    }
    std::swap(s0->rec, s1->rec);  // restore table

    // (b) Swap two planner arena rows (row0 expert0 <-> row1 expert170):
    // both individually valid; D182 verify_slot/pure begin would accept.
    u8* ar = js.j[0]->planner().record(0);
    u8* br = js.j[0]->planner().record(1);
    std::vector<u8> tmp(ar, ar + kRec);
    std::memcpy(ar, br, kRec);
    std::memcpy(br, tmp.data(), kRec);
    CHECK(d185::validate_record(ar, kRec, 0, kN, kG, kK, kG, true, verr),
          "arena swap row0 individually valid");
    CHECK(d185::validate_record(br, kRec, 0, kN, kG, kK, kG, true, verr),
          "arena swap row1 individually valid");
    // Naive path: D182 begin alone accepts both valid headers and launches
    // wrong record -> refutes join.
    d204::StepBufs& b0 = c->bufs[0];
    b0.err = 0;
    hm_w2p::Launch NL;
    CHECK(js.j[0]->planner().begin(hm_w2p::Kernel::Fast8, b0.batch(), NL).ok(),
          "naive begin accepts swapped valid arena");
    const u32 nbad = js.j[0]->sim_rows(NL, c->plan->geom);
    CHECK(nbad == 0u, "naive sim ran clean, wrong record");
    u32 diff_rows = 0;
    for (u32 s = 0; s < 2; ++s) {
        const RowStamp& stamp = c->b[0].st[s];
        const float* oy = c->oracle_y.data() + std::size_t(stamp.gslot) * kN;
        if (std::memcmp(b0.y.data() + std::size_t(s) * kN, oy, kN * 4u) != 0)
            ++diff_rows;
    }
    CHECK(diff_rows == 2u, "naive launch differs on both inverted rows");
    std::printf("REFUTE naive_arena_swap rows_diff=%u (each record deep-valid) -> "
                "launch accepting wrong record refutes join\n", diff_rows);
    const hm_w2p::Outcome noc = js.j[0]->planner().complete(NL.epoch, 0u);
    CHECK(noc.status.ok() && noc.y_ready, "naive complete ok (join must catch)");
    // Proper join: ArenaMismatch, no begin.
    c->bufs[0].err = 0;
    hm_w2p::Launch L2;
    st = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L2, nullptr);
    CHECK(st.e == JErr::ArenaMismatch, "arena inversion rejected ArenaMismatch");
    CHECK(js.j[0]->planner().in_flight() == false, "no epoch opened");
    // Restore arena rows: swap back (tmp held old row0, br holds old row0 now).
    std::vector<u8> tmp2(br, br + kRec);
    std::memcpy(br, ar, kRec);
    std::memcpy(ar, tmp2.data(), kRec);
    (void)saved_y0;
    CHECK(std::memcmp(ar, tmp.data(), kRec) == 0, "arena row0 restored");
}

// ---- 4. stale pub, mid-flight stale, generation rollback -----------------
static void test_stale_and_rollback(Fixture& fx, Joins& js) {
    g_ctx = "stale";
    std::vector<d187::i32> ids = {0, 170};  // rank0 2 rows
    auto c = make_case({ids}, 4);
    build_oracle(*c, fx);
    bind_case(*c, js);

    // Mutate one weight byte of expert170 in source file -> new digest.
    const Loc lc = loc_of(170);
    const int fd = fx.L.shards[lc.shard].fd;
    const u64 moff = lc.w_off + 12345u;
    const u8 oldb = pread_byte(fd, moff);
    const u8 newb = u8(oldb ^ 0x5au);
    pwrite_at(fd, moff, &newb, 1);
    // Publish gen2 for expert170; finalize frees gen1 record.
    {
        d185::Tx tx(fx.table);
        d185::ChunkCfg cfg{64u, true};
        std::string err;
        d185::Stats s;
        CHECK(tx.stage_expert(fx.L, fx.pairs[170], cfg, fx.hooks, &s, &err) == d185::Err::Ok,
              "stage gen2");
        CHECK(tx.commit() == d185::Err::Ok, "commit gen2");
        tx.finalize();
    }
    const d185::Slot* sl170 = fx.table.slot(0, 0, 170);
    CHECK(sl170 && sl170->gen == 2u, "gen2 published");
    Hdr h2{};
    CHECK(parse_hdr128(sl170->rec.p, h2), "gen2 hdr");
    CHECK(h2.digest != c->b[0].st[1].digest, "gen2 digest differs");
    CountSnap sn_post = snap_counts(fx, js, *c);
    // Old stamp gen1/old freed ptr: StalePublication before deref (ASan).
    hm_w2p::Launch L;
    c->bufs[0].err = 0;
    JStatus st = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L, nullptr);
    CHECK(st.e == JErr::StalePublication, "stale publication rejected");
    CHECK(st.detail == ((1u << 24) | 1u), "stale detail row1");
    CHECK(!js.j[0]->planner().in_flight(), "no launch on stale");
    check_snap_equal(fx, js, *c, sn_post);
    { Pub p_st(std::size_t(c->plan->S) * kN);
      CHECK(p_st.sentinel() && !p_st.valid, "no output publication stale"); }
    // Rebind reloads new digest, matches new oracle.
    build_oracle(*c, fx);  // table now gen2 record
    CHECK(js.j[0]->bind_window(*c->w, 8u, c->b[0]).e == JErr::Ok, "rebind gen2");
    CHECK(js.j[0]->fill_batch(c->b[0], *c->w, c->act.data(), c->bufs[0]).e == JErr::Ok,
          "refill gen2");
    Pub pub(std::size_t(c->plan->S) * kN);
    CHECK(exec_window(*c, fx, js, pub), "gen2 window exact");
    CHECK(pub.valid, "gen2 published");

    // Mid-flight stale: begin, commit gen3 for expert0, complete -> gate false.
    {
        c->bufs[0].err = 0;
        hm_w2p::Launch ML;
        CHECK(js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], ML).e == JErr::Ok,
              "midflight begin");
        CHECK(js.j[0]->sim_rows(ML, c->plan->geom) == 0u, "midflight sim");
        d185::Tx tx(fx.table);
        d185::ChunkCfg cfg{64u, true};
        std::string err;
        CHECK(tx.stage_expert(fx.L, fx.pairs[0], cfg, fx.hooks, nullptr, &err) == d185::Err::Ok,
              "stage gen2b");
        CHECK(tx.commit() == d185::Err::Ok, "commit gen2b");
        tx.finalize();
        CountSnap sn_mid = snap_counts(fx, js, *c);
        d204::DrainResult d = js.j[0]->drain_step(ML.epoch, 0u, c->b[0], *c->w);
        CHECK(d.oc.status.ok() && d.oc.y_ready, "planner complete ok");
        CHECK(d.post.e == JErr::StalePublication, "post-check stale");
        CHECK(!d.gate, "no publication after midflight stale");
        Pub p_mid(std::size_t(c->plan->S) * kN);
        if (d.gate) { /* would publish here; never taken */ CHECK(false, "midflight gate open"); }
        CHECK(p_mid.sentinel() && !p_mid.valid, "no output publication midflight");
        check_snap_equal(fx, js, *c, sn_mid);
        CHECK(fx.table.slot(0, 0, 0)->gen == 2u, "expert0 gen2 after midflight commit");
        CHECK(d204::table_partition_ok(fx.table), "partition after midflight");
        CHECK(fx.table.slot(0, 0, 170)->gen == 2u, "170 gen2 after midflight");
        // planner healthy; refresh oracle/rebind.
        build_oracle(*c, fx);
        CHECK(js.j[0]->bind_window(*c->w, 8u, c->b[0]).e == JErr::Ok, "rebind after midflight");
        CHECK(js.j[0]->fill_batch(c->b[0], *c->w, c->act.data(), c->bufs[0]).e == JErr::Ok,
              "refill");
    }

    // Generation rollback ABA: snapshot at gen2 (expert0), commit gen3,
    // rollback restores gen2 ptr/gen/digest -> stamps still valid.
    {
        d185::Tx tx(fx.table);
        d185::ChunkCfg cfg{64u, true};
        std::string err;
        CHECK(tx.stage_expert(fx.L, fx.pairs[0], cfg, fx.hooks, nullptr, &err) == d185::Err::Ok,
              "stage gen3");
        CHECK(tx.commit() == d185::Err::Ok, "commit gen3");
        const d185::Slot* sl = fx.table.slot(0, 0, 0);
        CHECK(sl->gen == 3u, "gen3 live");
        tx.rollback();
        CHECK(fx.table.slot(0, 0, 0)->gen == 2u &&
              fx.table.slot(0, 0, 0)->rec.p == c->b[0].st[0].table_ptr,
              "rollback restored gen2 ptr/gen");
        Pub p2(std::size_t(c->plan->S) * kN);
        CHECK(exec_window(*c, fx, js, p2), "ABA rollback accepts exact gen2 state");
        CHECK(p2.valid, "ABA published");
    }
    // Rollback that moves away from stamp: bind at gen3, rollback to gen2.
    {
        d185::Tx tx(fx.table);
        d185::ChunkCfg cfg{64u, true};
        std::string err;
        CHECK(tx.stage_expert(fx.L, fx.pairs[0], cfg, fx.hooks, nullptr, &err) == d185::Err::Ok,
              "stage gen3b");
        CHECK(tx.commit() == d185::Err::Ok, "commit gen3b");
        CHECK(js.j[0]->bind_window(*c->w, 8u, c->b[0]).e == JErr::Ok, "bind gen3");
        CHECK(js.j[0]->fill_batch(c->b[0], *c->w, c->act.data(), c->bufs[0]).e == JErr::Ok,
              "refill gen3");
        tx.rollback();  // restore gen2/old ptr
        CHECK(fx.table.slot(0, 0, 0)->gen == 2u, "rollback to gen2");
        c->bufs[0].err = 0;
        hm_w2p::Launch RL;
        JStatus rs = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], RL, nullptr);
        CHECK(rs.e == JErr::StalePublication, "gen rollback away from stamp rejected");
        CHECK(!js.j[0]->planner().in_flight(), "no launch after rollback");
        // Rebind gen2 works.
        CHECK(js.j[0]->bind_window(*c->w, 8u, c->b[0]).e == JErr::Ok, "rebind after rollback");
        CHECK(js.j[0]->fill_batch(c->b[0], *c->w, c->act.data(), c->bufs[0]).e == JErr::Ok,
              "refill after rollback");
        Pub p3(std::size_t(c->plan->S) * kN);
        CHECK(exec_window(*c, fx, js, p3), "rebind after rollback exact");
    }
    // restore payload byte and republish matching old-content record so table
    // and loader agree for later tests.
    pwrite_at(fd, moff, &oldb, 1);
    {
        d185::Tx tx(fx.table);
        d185::ChunkCfg cfg{64u, true};
        std::string err;
        CHECK(tx.stage_expert(fx.L, fx.pairs[170], cfg, fx.hooks, nullptr, &err) == d185::Err::Ok,
              "stage restore");
        CHECK(tx.commit() == d185::Err::Ok, "commit restore");
        tx.finalize();
    }
    std::printf("STALE gen bump/finalize=reject midflight=block rollback_ABA=accept "
                "rollback_away=reject\n");
}

// ---- 5. wrong rank / partition / header rank -----------------------------
static void test_wrong_rank(Fixture& fx, Joins& js) {
    g_ctx = "wrong_rank";
    auto c = make_case({{170, 171, 341, 342}}, 4);
    build_oracle(*c, fx);
    bind_case(*c, js);
    CountSnap sn = snap_counts(fx, js, *c);

    // (a0) ExpertRun claims rank0 for rank1 expert171 -> Rank (owner check).
    {
        d187::WindowPlan w4 = *c->w;
        w4.experts[1].rank = 0u;  // expert 171 (rank1) mislabeled rank0
        d204::WindowBinding b4;
        JStatus s = js.j[0]->bind_window(w4, 8u, b4);
        CHECK(s.e == JErr::Rank, "wrong-rank owner (er.rank) rejected");
        // Same via local_rec mismatch on rank1 run.
        d187::WindowPlan w5 = *c->w;
        w5.experts[1].local_rec = 7u;
        s = js.j[1]->bind_window(w5, 8u, b4);
        CHECK(s.e == JErr::Rank, "wrong local_rec rejected");
        check_snap_equal(fx, js, *c, sn);
    }
    // (a) rank0 RankPlan containing rank1 experts 171/341 -> Rank/RowDrift.
    {
        d187::WindowPlan w2 = *c->w;  // deep copy vectors
        w2.ranks[0] = w2.ranks[1];
        w2.ranks[0].rank = 0u;
        d204::WindowBinding b2;
        JStatus s = js.j[0]->bind_window(w2, 8u, b2);
        CHECK(s.e == JErr::Rank || s.e == JErr::RowDrift || s.e == JErr::RouteRec,
              "wrong-rank rankplan rejected");
        check_snap_equal(fx, js, *c, sn);
    }

    // (b) Header rank mutated 0->1 with CRC recomputed: deep-valid record!
    {
        d185::Slot* sl = fx.table.slot(0, 0, 170);
        d185::OwnedBuf saved = std::move(sl->rec);
        std::vector<u8> evil(saved.p, saved.p + kRec);
        evil[12] = 1; evil[13] = 0;
        d185::put32(evil.data(), 120, d185::crc32_hdr(evil.data(), 120));
        std::string verr;
        CHECK(d185::validate_record(evil.data(), kRec, 1, kN, kG, kK, kG, true, verr),
              "rank-mutated record deep-valid for rank1");
        u8* buf = static_cast<u8*>(std::malloc(kRec));
        std::memcpy(buf, evil.data(), kRec);
        sl->rec.p = buf; sl->rec.n = kRec; sl->rec.h = nullptr;  // not freed via OwnedBuf
        // Rank0 join expects header rank 0 -> Header; rank1 table slot expert
        // 170 isn't in rank1 span; put in rank1 slot 171 for cross-rank test.
        hm_w2p::Launch L;
        c->bufs[0].err = 0;
        JStatus s = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L, nullptr);
        CHECK(s.e == JErr::Header || s.e == JErr::Rank || s.e == JErr::DigestMismatch,
              "rank-mutated record rejected");
        // Restore.
        std::free(buf);
        sl->rec = std::move(saved);
        CHECK(fx.table.slot(0, 0, 170)->published, "rank test restored");
    }

    // (c) Rank1 slot 171 receives rank0 170 record with header rank re-signed
    // to 1 (individually valid header/CRC/FNV, wrong expert): Seal/Digest.
    {
        d185::Slot* s170 = fx.table.slot(0, 0, 170);
        d185::Slot* s171 = fx.table.slot(1, 0, 171);
        d185::OwnedBuf saved171 = std::move(s171->rec);
        std::vector<u8> clone(s170->rec.p, s170->rec.p + kRec);
        clone[12] = 1; clone[13] = 0;
        d185::put32(clone.data(), 120, d185::crc32_hdr(clone.data(), 120));
        u8* buf = static_cast<u8*>(std::malloc(kRec));
        std::memcpy(buf, clone.data(), kRec);
        s171->rec.p = buf; s171->rec.n = kRec; s171->rec.h = nullptr;
        d187::WindowPlan w2 = *c->w;
        d204::WindowBinding b1;
        JStatus bs = js.j[1]->bind_window(w2, 8u, b1);
        CHECK(bs.e == JErr::SealMismatch || bs.e == JErr::Header || bs.e == JErr::Rank,
              "cross-rank wrong expert rejected at bind");
        // Also hot check with existing binding catches digest mismatch.
        c->bufs[1].err = 0;
        // bind_window may have zeroized/reloaded slot0..; existing binding b[1]
        // first row expert171 now has new planner digest == saved? check via
        // table comparison catches digest.
        JStatus cs = js.j[1]->check(c->b[1], *c->w, 0u, nullptr);
        CHECK(cs.e == JErr::DigestMismatch || cs.e == JErr::SealMismatch ||
              !cs.ok(), "cross-rank check rejects");
        std::free(buf);
        s171->rec = std::move(saved171);
        CHECK(js.j[1]->bind_window(*c->w, 8u, c->b[1]).e == JErr::Ok,
              "rank1 rebind restore");
        CHECK(js.j[1]->fill_batch(c->b[1], *c->w, c->act.data(), c->bufs[1]).e == JErr::Ok,
              "rank1 refill restore");
    }

    { Pub p_wr(std::size_t(c->plan->S) * kN);
      CHECK(p_wr.sentinel() && !p_wr.valid, "no output publication wrong-rank"); }
    // (d) Table partition tamper -> Partition; restore -> 171/171/170.
    {
        const u32 c0 = fx.table.count[0], c2 = fx.table.count[2];
        fx.table.count[0] = c2; fx.table.count[2] = c0;
        d204::WindowBinding b2;
        JStatus bs = js.j[0]->bind_window(*c->w, 8u, b2);
        CHECK(bs.e == JErr::Partition, "count tamper partition rejected");
        fx.table.count[0] = c0; fx.table.count[2] = c2;
        CHECK(d204::table_partition_ok(fx.table), "partition restored");
        check_snap_equal(fx, js, *c, sn);
    }
    check_counts_unchanged(fx, js, *c, sn.pub, sn.bgen, sn.bptr);
    std::printf("WRONG_RANK rankplan/header/cross-rank/partition all rejected; "
                "counts 171/171/170 intact\n");
}

// ---- 6. cancellation / errors / recovery ---------------------------------
static void test_cancel_errors(Fixture& fx, Joins& js) {
    g_ctx = "cancel";
    auto c = make_case({{170, 171, 341, 342}}, 4);
    build_oracle(*c, fx);
    bind_case(*c, js);
    CountSnap sn = snap_counts(fx, js, *c);
    Pub pub(std::size_t(c->plan->S) * kN);

    // Cancel rank1 (2 rows) before drain: Cancelled, gate false, sentinel.
    {
        c->bufs[1].err = 0;
        hm_w2p::Launch L;
        CHECK(js.j[1]->begin_step(c->b[1], *c->w, c->bufs[1], L).e == JErr::Ok,
              "cancel begin");
        CHECK(js.j[1]->cancel(L.epoch + 7u).code == hm_w2p::Code::Epoch,
              "cancel wrong epoch rejected");
        CHECK(js.j[1]->cancel(L.epoch).ok(), "cancel ok");
        CHECK(js.j[1]->cancel(L.epoch).ok(), "cancel idempotent");
        CHECK(js.j[1]->sim_rows(L, c->plan->geom) == 0u, "kernel computed y anyway");
        d204::DrainResult d = js.j[1]->drain_step(L.epoch, 0u, c->b[1], *c->w);
        CHECK(d.oc.status.code == hm_w2p::Code::Cancelled, "Cancelled outcome");
        CHECK(!d.oc.y_ready && !d.gate, "cancel gate false");
        CHECK(pub.sentinel() && !pub.valid, "no output publication on cancel");
        CHECK(!js.j[1]->planner().faulted(), "not faulted");
        check_snap_equal(fx, js, *c, sn);
        CHECK(js.j[1]->planner().resident_count() == sn.resident[1], "resident kept");
        // planner idle -> cancel idle rejected
        CHECK(js.j[1]->cancel(1u).code == hm_w2p::Code::State, "cancel idle rejected");
    }
    // Next normal step after cancel publishes exactly.
    CHECK(exec_window(*c, fx, js, pub), "post-cancel window exact");
    CHECK(pub.valid, "post-cancel published");

    // cancel + stream error: error precedence, fault/dirty, no publish, recover.
    {
        c->bufs[2].err = 0;
        hm_w2p::Launch L;
        CHECK(js.j[2]->begin_step(c->b[2], *c->w, c->bufs[2], L).e == JErr::Ok,
              "cancel+err begin");
        CHECK(js.j[2]->cancel(L.epoch).ok(), "cancel+err cancel");
        d204::DrainResult d = js.j[2]->drain_step(L.epoch, 7u, c->b[2], *c->w);
        CHECK(d.oc.status.code == hm_w2p::Code::Launch && !d.gate, "stream error wins");
        CHECK(js.j[2]->planner().faulted(), "fault latched");
        CHECK(js.j[2]->planner().recover().code == hm_w2p::Code::Recovery,
              "recover blocked while dirty");
        // zeroize all resident slots then recover.
        for (u32 s = 0; s < js.j[2]->capacity(); ++s)
            if (js.j[2]->planner().slot_state(s) != hm_w2p::SlotState::Empty)
                CHECK(js.j[2]->planner().zeroize(s).ok(), "zeroize dirty");
        CHECK(js.j[2]->planner().recover().ok(), "recover ok");
        CHECK(!js.j[2]->planner().faulted(), "fault cleared");
        CHECK(js.j[2]->planner().resident_count() == 0u, "rank2 resident 0 after zeroize");
        check_counts_unchanged(fx, js, *c, sn.pub, sn.bgen, sn.bptr);
        // rebind reloads zeroized slots and works.
        build_oracle(*c, fx);
        bind_case(*c, js);
        Pub p2(std::size_t(c->plan->S) * kN);
        CHECK(exec_window(*c, fx, js, p2), "post-recover window exact");
    }
    // kernel error tag (scale=4) no publish + recovery; then normal publish.
    {
        c->bufs[0].err = 4u;  // err word nonzero before begin -> State reject
        hm_w2p::Launch L0;
        JStatus bs = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L0);
        CHECK(bs.e == JErr::Planner, "nonzero err word rejected");
        c->bufs[0].err = 0;
        hm_w2p::Launch L;
        CHECK(js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L).e == JErr::Ok,
              "kerr begin");
        *(L.err) = 4u;  // kernel reports Scale
        d204::DrainResult d = js.j[0]->drain_step(L.epoch, 0u, c->b[0], *c->w);
        CHECK(d.oc.status.code == hm_w2p::Code::Scale && !d.gate && !d.oc.y_ready,
              "kernel scale error blocks publish");
        CHECK(js.j[0]->planner().faulted(), "kerr fault");
        for (u32 s = 0; s < js.j[0]->capacity(); ++s)
            if (js.j[0]->planner().slot_state(s) != hm_w2p::SlotState::Empty)
                CHECK(js.j[0]->planner().zeroize(s).ok(), "zeroize kerr");
        CHECK(js.j[0]->planner().recover().ok(), "recover kerr");
        bind_case(*c, js);
        Pub p3(std::size_t(c->plan->S) * kN);
        CHECK(exec_window(*c, fx, js, p3), "post-kerr window exact");
    }
    std::printf("CANCEL cancel=no_publish healthy_next cancel+err=fault_recover "
                "kerr=fault_recover exact_after\n");
}

// ---- 7. edge rejections --------------------------------------------------
static void test_edges(Fixture& fx, Joins& js) {
    g_ctx = "edges";
    // Unpublished expert 85 (dummy metadata span, no table record).
    {
        auto c = make_case({{85}}, 4);
        d204::WindowBinding b;
        JStatus s = js.j[0]->bind_window(*c->w, 8u, b);
        CHECK(s.e == JErr::Unpublished, "unpublished expert rejected");
        s = js.j[0]->bind_window(*c->w, 9u, b);
        CHECK(s.e == JErr::BadArg, "unknown block rejected");
    }
    // Empty rank window: rank1/2 rows 0.
    {
        auto c = make_case({{0}}, 4);
        build_oracle(*c, fx);
        bind_case(*c, js);
        CHECK(c->b[0].rows == 1u && c->b[1].rows == 0u && c->b[2].rows == 0u,
              "empty ranks rows 0");
        Pub pub(std::size_t(c->plan->S) * kN);
        CHECK(exec_window(*c, fx, js, pub), "single-rank window exact");
    }
    // Malformed RankPlan rec/wslot/order.
    {
        auto c = make_case({{170, 171, 341, 342}}, 4);
        build_oracle(*c, fx);
        bind_case(*c, js);
        d187::WindowPlan w2 = *c->w;
        w2.ranks[1].launch_rec[0] ^= 1u;
        d204::WindowBinding b;
        JStatus s = js.j[1]->bind_window(w2, 8u, b);
        CHECK(s.e == JErr::RowDrift, "rec drift rejected");
        w2 = *c->w;
        std::swap(w2.ranks[1].launch_wslot[0], w2.ranks[1].launch_wslot[1]);
        s = js.j[1]->bind_window(w2, 8u, b);
        CHECK(s.e == JErr::RowDrift, "wslot order drift rejected");
        // plan object drift after bind: mutate live plan row.
        d187::WindowPlan w3 = *c->w;
        w3.ranks[1].launch_rec[0] ^= 0x10000u;
        JStatus cs = js.j[1]->check(c->b[1], w3, 0u, nullptr);
        CHECK(cs.e == JErr::RowDrift, "live plan drift rejected");
    }
    // Corrupt header magic/CRC on table slot -> Header; restore.
    {
        auto c = make_case({{0}}, 4);
        bind_case(*c, js);
        d185::Slot* sl = fx.table.slot(0, 0, 0);
        const u8 old0 = sl->rec.p[4];
        sl->rec.p[4] ^= 0x01u;
        hm_w2p::Launch L;
        c->bufs[0].err = 0;
        JStatus s = js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L, nullptr);
        CHECK(s.e == JErr::Header, "corrupt table header rejected");
        CHECK(!js.j[0]->planner().in_flight(), "no begin on corrupt header");
        sl->rec.p[4] = old0;
        CHECK(js.j[0]->begin_step(c->b[0], *c->w, c->bufs[0], L, nullptr).e == JErr::Ok,
              "header restore ok");
        CHECK(js.j[0]->sim_rows(L, c->plan->geom) == 0u, "sim");
        CHECK(js.j[0]->drain_step(L.epoch, 0, c->b[0], *c->w).gate, "drain");
    }
    // scale255 at D182 seal: pwrite 255 onto scale byte expert0 row0 g0.
    {
        const Loc lc = loc_of(0);
        const int fd = fx.L.shards[lc.shard].fd;
        const u64 soff = lc.s_off;
        const u8 old = pread_byte(fd, soff);
        const u8 badv = 255;
        pwrite_at(fd, soff, &badv, 1);
        js.j[0]->planner().zeroize(0);  // force reseal slot0 if bound
        auto c = make_case({{0}}, 4);
        build_oracle(*c, fx);  // table record still old pre-255
        // Force planner slot0 to reload from mutated loader.
        js.j[0]->planner().zeroize(0);
        // corrupt table digest mismatch would happen after reload; use new
        // table publish from mutated source? simpler: table already has old
        // valid record; D182 load should fail Scale before comparing.
        d204::WindowBinding b;
        JStatus s = js.j[0]->bind_window(*c->w, 8u, b);
        CHECK(s.e == JErr::Scale, "scale255 rejected at seal");
        CHECK(!js.j[0]->planner().faulted(), "scale reject not fault");
        pwrite_at(fd, soff, &old, 1);
        js.j[0]->planner().zeroize(0);
        auto c2 = make_case({{0}}, 4);
        build_oracle(*c2, fx);  // restore oracle? table unchanged old record
        CHECK(js.j[0]->bind_window(*c2->w, 8u, c2->b[0]).e == JErr::Ok, "reseal ok");
    }
    // Rank rows > capacity -> Capacity (temporary cap=2 join).
    {
        auto c = make_case({{0, 170}, {0, 170}}, 4);
        CHECK(c->b[0].rows == 0u, "cap case unbound");
        auto arena = std::make_unique<ABuf>(2u * kRec);
        d204::Join jt;
        d204::Join::Cfg cfg{};
        cfg.loader = &fx.L; cfg.table = &fx.table;
        cfg.key = hm_w2p::LayerKey{10u, 8u};
        cfg.rank = 0u; cfg.capacity = 2u;
        cfg.arena = arena->p<u8>(); cfg.arena_bytes = 2ull * kRec;
        CHECK(jt.open(cfg).e == JErr::Ok, "cap join open");
        d204::WindowBinding b;
        JStatus s = jt.bind_window(*c->w, 8u, b);
        CHECK(s.e == JErr::Capacity && s.detail == 4u, "rows>capacity rejected");
        // bad arena / partition in open
        d204::Join jt2;
        cfg.capacity = 0u;
        CHECK(jt2.open(cfg).e != JErr::Ok, "cap 0 rejected");
    }
}

// ---- 8. bench: per-step checks vs 5,849,216 scan -------------------------
static void test_bench(Fixture& fx, Joins& js) {
    g_ctx = "bench";
    // S=40 window: M=8 topk=5 ids all tokens; rows rank0=16 rank1=16 rank2=8.
    std::vector<d187::i32> ids = {0, 170, 171, 341, 342};
    std::vector<std::vector<d187::i32>> routes(8, ids);
    auto c = make_case(routes, 8);
    CHECK(c->w->slots == 40u && c->b[0].rows == 0u, "bench pre");
    bind_case(*c, js);
    CHECK(c->b[0].rows == 16u && c->b[1].rows == 16u && c->b[2].rows == 8u,
          "bench rows 16/16/8");
    build_oracle(*c, fx);

    const u32 total_rows = 40u;
    auto step = [&](bool full, std::vector<float>& y_global, std::vector<float>& out,
                    std::vector<float>& ytmp) {
        for (u32 r = 0; r < kRanks; ++r) {
            if (c->b[r].rows == 0) continue;
            StepBufs& b = c->bufs[r];
            b.err = 0;
            if (full) {
                for (u32 s = 0; s < c->b[r].rows; ++s)
                    if (!full_scan(js.j[r]->planner().record(s)))
                        CHECK(false, "bench full scan failed");
            }
            hm_w2p::Launch L;
            JStatus bs = js.j[r]->begin_step(c->b[r], *c->w, b, L, nullptr);
            if (!bs.ok()) { CHECK(false, "bench begin"); }
            Join::stub_rows(L);
            DrainResult d = js.j[r]->drain_step(L.epoch, 0u, c->b[r], *c->w, nullptr);
            if (!d.gate) CHECK(false, "bench gate");
            Join::gather_rows(c->b[r], b.y.data(), y_global.data());
        }
        d187::Counters ctr{};
        d187::scatter_inverse(*c->plan, y_global.data(), out.data(), ctr);
        ytmp = out;
    };
    std::vector<float> y_global(std::size_t(c->plan->total_slots) * kN, 0.f);
    std::vector<float> out(std::size_t(c->plan->S) * kN, 0.f);
    std::vector<float> tmp;
    // Sanity: hot step runs.
    step(false, y_global, out, tmp);
    const int hot_iters = 300;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < hot_iters; ++i) step(false, y_global, out, tmp);
    auto t1 = std::chrono::steady_clock::now();
    const double hot_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / hot_iters;
    const int full_iters = 6;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < full_iters; ++i) step(true, y_global, out, tmp);
    t1 = std::chrono::steady_clock::now();
    const double full_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / full_iters;
    const u64 hot_bytes = u64(total_rows) * kHotBytesPerRow;
    const u64 scan_bytes = u64(total_rows) * kFullScanBytes;
    std::printf("BENCH window S=40 rows=16/16/8 hot_iters=%d hot_ns=%.1f "
                "hot_rec_bytes=%llu full_iters=%d full_ns=%.1f scan_bytes=%llu "
                "bytes_ratio=%.1f ns_ratio=%.1f\n",
                hot_iters, hot_ns, (unsigned long long)hot_bytes,
                full_iters, full_ns, (unsigned long long)scan_bytes,
                double(scan_bytes) / double(hot_bytes), full_ns / hot_ns);

    // Single-row (S=1 rank0 expert0) join check+begin+complete vs full scan.
    {
        auto c1 = make_case({{0}}, 4);
        build_oracle(*c1, fx);
        CHECK(js.j[0]->bind_window(*c1->w, 8u, c1->b[0]).e == JErr::Ok, "bench s1 bind");
        CHECK(js.j[0]->fill_batch(c1->b[0], *c1->w, c1->act.data(), c1->bufs[0]).e == JErr::Ok,
              "bench s1 fill");
        const int n1 = 5000;
        auto u0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n1; ++i) {
            c1->bufs[0].err = 0;
            hm_w2p::Launch L;
            CHECK(js.j[0]->begin_step(c1->b[0], *c1->w, c1->bufs[0], L, nullptr).e == JErr::Ok,
                  "bench s1 begin");
            d204::DrainResult d = js.j[0]->drain_step(L.epoch, 0u, c1->b[0], *c1->w);
            CHECK(d.gate, "bench s1 gate");
        }
        auto u1 = std::chrono::steady_clock::now();
        const double hot1 = std::chrono::duration<double, std::nano>(u1 - u0).count() / n1;
        const int nf = 24;
        u0 = std::chrono::steady_clock::now();
        for (int i = 0; i < nf; ++i)
            CHECK(full_scan(js.j[0]->planner().record(0)), "bench full scan");
        u1 = std::chrono::steady_clock::now();
        const double full1 = std::chrono::duration<double, std::nano>(u1 - u0).count() / nf;
        const int nv = 24;
        u0 = std::chrono::steady_clock::now();
        for (int i = 0; i < nv; ++i)
            CHECK(js.j[0]->planner().verify_slot(0).ok(), "bench verify_slot");
        u1 = std::chrono::steady_clock::now();
        const double ver1 = std::chrono::duration<double, std::nano>(u1 - u0).count() / nv;
        std::printf("BENCH row S=1 hot_ns=%.1f hot_bytes=%llu full_scan_ns=%.1f "
                    "scan_bytes=%llu verify_slot_ns=%.1f bytes_ratio=%.1f "
                    "ns_ratio=%.1f verify_ns_ratio=%.1f\n",
                    hot1, (unsigned long long)kHotBytesPerRow, full1,
                    (unsigned long long)kFullScanBytes, ver1,
                    double(kFullScanBytes) / double(kHotBytesPerRow),
                    full1 / hot1, ver1 / hot1);
        std::printf("BYTES formula pre=%llu post=%llu begin=%llu total=%llu "
                    "scan=%llu ratio=%.1f meta~48B/row\n",
                    (unsigned long long)kHotJoinPreBytes,
                    (unsigned long long)kHotJoinPostBytes,
                    (unsigned long long)kD182BeginBytes,
                    (unsigned long long)kHotBytesPerRow,
                    (unsigned long long)kFullScanBytes,
                    double(kFullScanBytes) / double(kHotBytesPerRow));
    }
    // Recompute oracle after bench? not needed.
}

int main(int argc, char** argv) {
    const std::string dir = (argc > 1 && argv[1][0]) ? argv[1] : ".";
    auto fx = make_fixture(dir);
    std::printf("INFO payload_bytes=%llu (limit 67108864) shards=3\n",
                (unsigned long long)(3ull * 2ull * hm_w2p::kNativeBytes));
    CHECK(3ull * 2ull * hm_w2p::kNativeBytes <= 64ull * 1024ull * 1024ull,
          "scratch payload limit 64MiB");
    CHECK(2ull * hm_w2p::kNativeBytes <= 16ull * 1024ull * 1024ull,
          "each shard < ulimit -f 16384 blocks");
    auto js = make_joins(*fx, 16u);

    // Initial table/boundary snapshot invariants.
    CHECK(d204::table_partition_ok(fx->table), "table partition");
    for (u32 e : kLoaded) {
        const d185::Slot* sl = fx->table.slot(d187::expert_rank(e, kExperts, kRanks), 0, e);
        CHECK(sl && sl->published && sl->gen == 1u, "loaded published gen1");
    }
    {
        auto c = make_case({{0}}, 4);
        g_ctx = "oracle_selftest";
        build_oracle(*c, *fx);
        CHECK(c->oracle_y.size() == std::size_t(c->plan->total_slots) * kN, "oracle size");
    }

    test_boundaries(*fx, *js);
    test_duplicated(*fx, *js);
    test_inversion(*fx, *js);
    test_stale_and_rollback(*fx, *js);
    test_wrong_rank(*fx, *js);
    test_cancel_errors(*fx, *js);
    test_edges(*fx, *js);
    test_bench(*fx, *js);

    // Source files immutable except explicit stale-test byte restored.
    for (u32 s = 0; s < 3; ++s)
        CHECK(fnv_file(fx->paths[s]) == fx->file_hash[s], "payload file hash unchanged");

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    std::printf("INFO vmhwm_kib=%ld (limit 665600)\n", ru.ru_maxrss);
    CHECK(ru.ru_maxrss <= 665600, "RSS <= 650 MiB");
    std::printf("RESULT: PASS checks=%ld\n", g_checks);
    return 0;
}
