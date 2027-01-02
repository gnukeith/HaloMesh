// D254 host harness: D244 leases wired into D185/D204 dispatch, D187 inverse,
// D207 D5 loader, with e-match exact 2-expert 3072-output replay.
// Synthetic production-geometry bytes only; no HIP, no real weights.
#include "ematch_host.hpp"
#include "d254_lease_wire.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <memory>
#include <set>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

using namespace d254;

static long g_ck = 0;
static void ck(bool ok, const char* marker) {
    ++g_ck;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", marker);
        std::exit(1);
    }
}

static constexpr u32 kRanks = 3;
static constexpr u32 kExperts = 512;
static constexpr u32 kBlock = 8;
static constexpr u32 kN = hm_w2p::kN;
static constexpr u32 kG = hm_w2p::kG;
static constexpr u32 kK = hm_w2p::kK;
static constexpr u64 kRec = hm_w2p::kHmnlRecBytes;
static constexpr u64 kBody = hm_w2p::kBodyBytes;
static const hm_w2p::LayerKey kKey{10u, 8u};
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
        std::free(raw);
        raw = nullptr;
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
    const u32 v = (row * 13u + g * 29u + expert * 7u) & 15u;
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

struct TrackingHooks final : d185::Hooks {
    std::set<const void*> freed;
    u64 live = 0, peak = 0, allocs = 0, frees = 0;
    bool fail_read = false;
    void* alloc(u64 bytes, u32) override {
        void* p = std::malloc(bytes ? std::size_t(bytes) : 1u);
        if (p) {
            freed.erase(p);
            ++allocs;
            live += bytes;
            if (live > peak) peak = live;
        }
        return p;
    }
    void dealloc(void* p, u64 bytes) noexcept override {
        if (!p) return;
        freed.insert(p);
        ++frees;
        live = live >= bytes ? live - bytes : 0;
        std::free(p);
    }
    bool read_span(const hml5::Span& sp, const hml5::Shard& sh, u64 off,
                   u8* dst, u64 len, u64* got, u32) override {
        if (fail_read) { if (got) *got = 0; return false; }
        u64 done = 0;
        if (sh.fd < 0) { if (got) *got = 0; return false; }
        const u64 base = sp.file_off + off;
        while (done < len) {
            const ssize_t r = ::pread(sh.fd, dst + done, std::size_t(len - done),
                                      off_t(base + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                if (got) *got = done;
                return false;
            }
            if (r == 0) break;
            done += u64(r);
        }
        if (got) *got = done;
        return done == len;
    }
    bool was_freed(const void* p) const {
        return freed.find(p) != freed.end();
    }
};

struct Loc { u32 shard = 0, j = 0; u64 w_off = 0, s_off = 0; bool loaded = false; };
static Loc loc_of(u32 e) {
    for (u32 s = 0; s < 3; ++s)
        for (u32 j = 0; j < 2; ++j)
            if (kLoaded[2 * s + j] == e)
                return Loc{s, j, u64(j) * hm_w2p::kNativeBytes,
                           u64(j) * hm_w2p::kNativeBytes + hm_w2p::kNativeWeightBytes,
                           true};
    return Loc{0, 0, 0, 0, false};
}

struct Fixture {
    hml5::Loader L;
    TrackingHooks hooks;
    d244::GuardedTable gt;
    std::vector<d185::ExpertPair> pairs;
    std::string dir;
    std::vector<std::string> paths;
    u64 initial_published = 0;
    ~Fixture() { for (const std::string& p : paths) ::unlink(p.c_str()); }
};

static void write_synth_expert(int fd, u32 expert) {
    const u64 seed = 0x5a17eedull + (expert == 0u ? 0ull : 1ull);
    Synth s = make_synth(kN, kG, seed, false);
    s.scale[0] = 0;
    ck(s.weight.size() == hm_w2p::kNativeWeightBytes, "synth weight size");
    ck(s.scale.size() == hm_w2p::kNativeScaleBytes, "synth scale size");
    write_all(fd, s.weight.data(), s.weight.size());
    write_all(fd, s.scale.data(), s.scale.size());
}

static std::unique_ptr<Fixture> make_fixture(const std::string& dir) {
    auto f = std::make_unique<Fixture>();
    f->dir = dir;
    hml5::Loader& L = f->L;
    L.spec.expert_latent = kN;
    L.spec.expert_hidden = kK;
    L.spec.n_experts = kExperts;
    L.census.ranks = kRanks;
    L.shards.resize(kRanks);
    f->paths.resize(kRanks);
    std::vector<u8> wchunk(1u << 16);
    std::vector<u8> schunk(std::size_t(kN) * kG);
    for (u32 s = 0; s < kRanks; ++s) {
        const std::string path = dir + "/d254_pay_" + std::to_string(long(::getpid())) +
                                 "_" + std::to_string(s) + ".bin";
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { std::perror("open fixture shard"); std::exit(2); }
        f->paths[s] = path;
        for (u32 j = 0; j < 2; ++j) {
            const u32 e = kLoaded[2 * s + j];
            if (e == 0u || e == 171u) {
                write_synth_expert(fd, e);
                continue;
            }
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
            b.layer = kKey.layer;
            b.group = kKey.group;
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
            sp.layer = kKey.layer;
            sp.group = kKey.group;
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
        if (f->pairs[i].expert != i || f->pairs[i].block != kBlock)
            { std::fprintf(stderr, "pair order mismatch %u\n", i); std::exit(2); }
    std::string terr;
    const d185::Err te = f->gt.init(kRanks, kExperts, {kBlock}, terr);
    if (te != d185::Err::Ok) { std::fprintf(stderr, "gt init %s\n", terr.c_str()); std::exit(2); }
    return f;
}

static const d185::Slot* slot_of(const Fixture& fx, u32 rank, u32 expert) {
    return fx.gt.table().slot(rank, 0u, expert);
}

static d185::Err stage_mutated(Fixture& fx, d244::LeaseTx& tx, u32 expert,
                               u64 byte_off, u8 xorbit, std::string* err = nullptr) {
    const Loc lc = loc_of(expert);
    ck(lc.loaded, "stage_mutated loaded expert");
    const int fd = fx.L.shards[lc.shard].fd;
    const u64 off = lc.w_off + byte_off;
    const u8 oldb = pread_byte(fd, off);
    const u8 newb = u8(oldb ^ xorbit);
    pwrite_at(fd, off, &newb, 1);
    const d185::Err e = tx.stage(fx.L, fx.pairs[expert],
                                 d185::ChunkCfg{64u, true}, fx.hooks, nullptr, err);
    pwrite_at(fd, off, &oldb, 1);
    return e;
}

static std::vector<u8> snap(const u8* p, u64 n) {
    return std::vector<u8>(p, p + n);
}
static bool same_bytes(const std::vector<u8>& a, const u8* p, u64 n) {
    return a.size() == n && std::memcmp(a.data(), p, std::size_t(n)) == 0;
}
static bool all_zero(const u8* p, u64 n) {
    for (u64 i = 0; i < n; ++i) if (p[i] != 0) return false;
    return true;
}

struct PlanCase {
    std::unique_ptr<d187::Plan> plan;
    d187::WindowPlan* w = nullptr;
    std::vector<float> act;
    std::vector<float> oracle_y;
    std::vector<float> expected_out;
    d204::WindowBinding b[kRanks];
    d204::StepBufs bufs[kRanks];
};

static std::unique_ptr<PlanCase> make_case(
    const std::vector<std::vector<d187::i32>>& ids, u32 win_tokens) {
    auto c = std::make_unique<PlanCase>();
    const u32 S = u32(ids.size());
    const u32 topk = u32(ids[0].size());
    d187::PlanCfg cfg{};
    cfg.S = S; cfg.top_k = topk; cfg.num_experts = kExperts; cfg.ranks = kRanks;
    cfg.window_tokens = win_tokens; cfg.N = kN; cfg.K = kK;
    std::vector<d187::TokenRoute> routes;
    routes.reserve(S);
    std::vector<float> w(topk, 0.75f);
    for (u32 m = 0; m < S; ++m) routes.push_back(d187::explicit_route(m, ids[m], w));
    c->plan = std::make_unique<d187::Plan>();
    const u32 err = d187::build_plan(routes, cfg, *c->plan);
    if (err != d187::kErrNone || c->plan->windows.size() != 1) {
        std::fprintf(stderr, "build_plan failed err=%u nw=%zu\n", err,
                     c->plan->windows.size());
        std::exit(2);
    }
    c->w = &c->plan->windows[0];
    std::vector<u32> slot_masks(std::size_t(c->w->slots) * kG, 0xffffffffu);
    d187::build_union_masks(*c->w, slot_masks.data(), kG);
    c->act.resize(std::size_t(c->w->slots) * kK);
    for (u32 q = 0; q < c->w->slots; ++q)
        for (u32 j = 0; j < kK; ++j)
            c->act[std::size_t(q) * kK + j] =
                float(int((q * 131u + j * 17u) % 23u) - 11) * 0.125f;
    return c;
}

static void build_oracle(PlanCase& c, const Fixture& fx) {
    const u32 total = c.plan->total_slots;
    c.oracle_y.assign(std::size_t(total) * kN, 0.f);
    for (const d187::ExpertRun& er : c.w->experts) {
        const d185::Slot* sl = slot_of(fx, er.rank, er.expert);
        ck(sl && sl->published && sl->rec.p && sl->rec.n == kRec, "oracle slot published");
        for (const d187::Entry& en : er.entries) {
            const float* act = c.act.data() + std::size_t(en.wslot) * kK;
            const u32* mask = c.w->union_mask.data() + std::size_t(er.z) * kG;
            const u32 bad = d187::w2_record_slot(
                sl->rec.p, c.plan->geom, kG, act, mask,
                c.oracle_y.data() + std::size_t(en.gslot) * kN);
            ck(bad == 0u, "oracle replay err");
        }
    }
    c.expected_out.assign(std::size_t(c.plan->S) * kN, 0.f);
    d187::Counters ctr{};
    d187::scatter_inverse(*c.plan, c.oracle_y.data(), c.expected_out.data(), ctr);
    ck(ctr.inv_y_read_bytes > 0u, "oracle inverse ran");
}

struct RankJoins {
    std::unique_ptr<ABuf> arena[kRanks];
    std::unique_ptr<LeasedJoin> lj[kRanks];
};

static std::unique_ptr<RankJoins> make_joins(Fixture& fx, u32 capacity) {
    auto js = std::make_unique<RankJoins>();
    for (u32 r = 0; r < kRanks; ++r) {
        js->arena[r] = std::make_unique<ABuf>(std::size_t(capacity) * kRec);
        js->lj[r] = std::make_unique<LeasedJoin>();
        d204::Join::Cfg cfg{};
        cfg.loader = &fx.L;
        cfg.key = kKey;
        cfg.rank = r;
        cfg.capacity = capacity;
        cfg.arena = js->arena[r]->p<u8>();
        cfg.arena_bytes = u64(capacity) * kRec;
        const d204::JStatus st = js->lj[r]->open(cfg, fx.gt);
        ck(st.ok(), "join open");
    }
    return js;
}

static d204::JStatus launch_rank(LeasedJoin& lj, PlanCase& c, u32 r,
                                 bool cancel, std::vector<float>& y_global,
                                 u32* active_before_drain = nullptr) {
    d204::JStatus st = lj.bind_window(*c.w, kBlock, c.b[r]);
    if (!st.ok()) return st;
    if (c.b[r].rows == 0) return {};
    st = lj.join().fill_batch(c.b[r], *c.w, c.act.data(), c.bufs[r]);
    if (!st.ok()) { lj.release_leases(); return st; }
    hm_w2p::Launch L{};
    st = lj.begin_step(c.b[r], *c.w, c.bufs[r], L, nullptr);
    if (!st.ok()) return st;
    if (active_before_drain) *active_before_drain = lj.table()->active_leases();
    if (cancel) {
        const hm_w2p::Status cs = lj.cancel(L.epoch);
        ck(cs.ok(), "cancel status ok");
        const d204::DrainResult dr = lj.drain_step(L.epoch, 0u, c.b[r], *c.w, nullptr);
        ck(dr.oc.status.code == hm_w2p::Code::Cancelled, "cancel returns cancelled");
        ck(!dr.oc.y_ready && !dr.gate, "cancel gate false");
        return {};
    }
    const u32 bad = lj.join().sim_rows(L, c.plan->geom);
    ck(bad == 0u, "sim_rows exact");
    const d204::DrainResult dr = lj.drain_step(L.epoch, 0u, c.b[r], *c.w, nullptr);
    ck(dr.gate, "drain gate true");
    for (u32 s = 0; s < c.b[r].rows; ++s) {
        const u32 g = c.b[r].st[s].gslot;
        std::memcpy(y_global.data() + std::size_t(g) * kN,
                    c.bufs[r].y.data() + std::size_t(s) * kN,
                    std::size_t(kN) * sizeof(float));
    }
    return {};
}

static u64 published_bytes(const Fixture& fx) {
    u64 n = 0;
    for (u32 r = 0; r < kRanks; ++r)
        for (const d185::Slot& sl : fx.gt.table().slots[r])
            if (sl.published) n += sl.rec.n;
    return n;
}

struct ShortReader final : d207::Reader {
    u64 limit = 0, seen = 0;
    explicit ShortReader(u64 lim) : limit(lim) {}
    d207::ReadStatus read_span(const hml5::Span& sp, const hml5::Shard& sh, u64 off,
                               u8* dst, u64 len, u64* got) override {
        if (got) *got = 0;
        if (sh.fd < 0 || sh.header_only) return d207::ReadStatus::Io;
        if (seen >= limit) return d207::ReadStatus::Short;
        const u64 allow = std::min(len, limit - seen);
        const ssize_t r = ::pread(sh.fd, dst, std::size_t(allow),
                                  off_t(sp.file_off + off));
        if (r <= 0) return d207::ReadStatus::Io;
        seen += u64(r);
        if (got) *got = u64(r);
        return u64(r) == len ? d207::ReadStatus::Ok : d207::ReadStatus::Short;
    }
};

int main() {
    const char* tmp = std::getenv("TMPDIR");
    const std::string base = tmp && *tmp ? tmp : ".";
    const std::string dir = base + "/d254_fixture";
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) { std::perror("mkdir"); return 2; }

    auto fx = make_fixture(dir);
    // Initial publish: 5 experts; 341 stays unpublished for unrelated advance.
    {
        d244::LeaseTx tx(fx->gt);
        const u32 init[5] = {0u, 170u, 171u, 342u, 511u};
        for (u32 e : init) {
            const d185::Err er = tx.stage(fx->L, fx->pairs[e],
                                     d185::ChunkCfg{64u, true}, fx->hooks);
            ck(er == d185::Err::Ok, "initial stage");
        }
        ck(tx.commit() == d244::GErr::Ok, "initial commit");
        ck(tx.finalize() == d244::GErr::Ok, "initial finalize");
    }
    ck(d204::table_partition_ok(fx->gt.table()), "table partition 171/171/170");
    ck(fx->gt.table().start[0] == 0 && fx->gt.table().count[0] == 171, "rank0 171");
    ck(fx->gt.table().start[1] == 171 && fx->gt.table().count[1] == 171, "rank1 171");
    ck(fx->gt.table().start[2] == 342 && fx->gt.table().count[2] == 170, "rank2 170");
    for (u32 e : {0u, 170u, 171u, 342u, 511u}) {
        const u32 r = d187::expert_rank(e, kExperts, kRanks);
        const d185::Slot* sl = slot_of(*fx, r, e);
        ck(sl && sl->published && sl->gen == 1 && sl->rec.n == kRec, "initial slot gen1");
    }
    ck(!slot_of(*fx, 1, 341)->published, "expert341 initially unpublished");

    // ---- lease API edges: two/eight lanes, invalid/unpublished release ----
    {
        const u32 r170 = d187::expert_rank(170, kExperts, kRanks);
        d244::Lease raw;
        ck(fx->gt.acquire(r170, 0u, 170u, raw) == d244::GErr::Ok, "raw acquire");
        ck(fx->gt.validate(raw) == d244::GErr::Ok, "raw validate");
        ck(fx->gt.refs(d244::slot_key(r170, 0u, 170u)) == 1u, "refs 1");
        d244::Lease bad;
        ck(fx->gt.acquire(0u, 0u, 85u, bad) == d244::GErr::Unpublished,
           "unpublished acquire rejected");
        ck(fx->gt.release(raw) == d244::GErr::Ok, "raw release");
        ck(fx->gt.release(raw) == d244::GErr::LeaseInvalid, "double release invalid");
        ck(fx->gt.validate(raw) == d244::GErr::LeaseInvalid, "released lease invalid");
        ck(fx->gt.active_leases() == 0u, "no active leases after release");
    }
    // Two lanes and eight upper layers on one slot.
    {
        const u32 r342 = d187::expert_rank(342, kExperts, kRanks);
        d244::Lease l1, l2;
        ck(fx->gt.acquire(r342, 0u, 342u, l1) == d244::GErr::Ok, "lane1 acquire");
        ck(fx->gt.acquire(r342, 0u, 342u, l2) == d244::GErr::Ok, "lane2 acquire");
        ck(fx->gt.refs(d244::slot_key(r342, 0u, 342u)) == 2u, "two lanes refs 2");
        ck(fx->gt.validate(l1) == d244::GErr::Ok && fx->gt.validate(l2) == d244::GErr::Ok,
           "two lanes validate");
        ck(fx->gt.release(l1) == d244::GErr::Ok, "lane1 release");
        ck(fx->gt.refs(d244::slot_key(r342, 0u, 342u)) == 1u, "one lane refs 1");
        ck(fx->gt.release(l2) == d244::GErr::Ok, "lane2 release");
        std::vector<d244::Lease> eight;
        for (u32 i = 0; i < 8; ++i) {
            d244::Lease l;
            ck(fx->gt.acquire(r342, 0u, 342u, l) == d244::GErr::Ok, "eight acquire");
            eight.push_back(l);
        }
        ck(fx->gt.refs(d244::slot_key(r342, 0u, 342u)) == 8u, "eight refs 8");
        ck(fx->gt.active_leases() == 8u, "eight active");
        for (u32 i = 0; i < 7; ++i)
            ck(fx->gt.release(eight[i]) == d244::GErr::Ok, "eight release partial");
        ck(fx->gt.refs(d244::slot_key(r342, 0u, 342u)) == 1u, "eight refs 1");
        ck(fx->gt.release(eight[7]) == d244::GErr::Ok, "eight release last");
        ck(fx->gt.active_leases() == 0u, "eight done");
    }
    // LeaseHandle move/destructor and unavailable release.
    {
        LeaseHandle a;
        ck(a.acquire(fx->gt, 0u, 0u, 0u) == d244::GErr::Ok, "handle acquire");
        ck(a.validate() == d244::GErr::Ok, "handle validate");
        LeaseHandle b(std::move(a));
        ck(!a.active(), "moved-from inactive");
        ck(a.release() == d244::GErr::LeaseInvalid, "moved-from release invalid");
        ck(b.validate() == d244::GErr::Ok, "move-ctor validate");
        LeaseHandle c;
        c = std::move(b);
        ck(!b.active(), "move-assign source inactive");
        ck(b.release() == d244::GErr::LeaseInvalid, "move-assign source release invalid");
        ck(c.validate() == d244::GErr::Ok, "move-assign validate");
        ck(c.release() == d244::GErr::Ok, "handle release");
        ck(c.release() == d244::GErr::LeaseInvalid, "handle double release invalid");
        {
            LeaseHandle d;
            ck(d.acquire(fx->gt, 0u, 0u, 0u) == d244::GErr::Ok, "dtor lease acquire");
            ck(fx->gt.active_leases() == 1u, "dtor lease active");
        }
        ck(fx->gt.active_leases() == 0u, "LeaseHandle destructor released");
    }

    // ---- three rank launches, one cancel, long-lived reader, unrelated advance ----
    auto js = make_joins(*fx, 2u);
    {
        auto c3 = make_case({{0}, {171}, {342}}, 4u);
        build_oracle(*c3, *fx);
        LeaseHandle long_reader;
        ck(long_reader.acquire(fx->gt, 0u, 0u, 0u) == d244::GErr::Ok,
           "long reader acquire");
        ck(long_reader.validate() == d244::GErr::Ok, "long reader valid");

        // same-slot commit blocked; unrelated free slot (341) advances.
        {
            d244::LeaseTx same(fx->gt);
            ck(stage_mutated(*fx, same, 0u, 12345u, 0x11u) == d185::Err::Ok,
               "same-slot stage under reader");
            ck(same.commit() == d244::GErr::Busy, "same-slot commit blocked under reader");
            ck(same.rollback() == d244::GErr::Ok, "same-slot staged rollback");
            const d185::Slot* sl0 = slot_of(*fx, 0u, 0u);
            ck(sl0 && sl0->gen == 1 && sl0->published, "same-slot gen unchanged");
        }
        {
            d244::LeaseTx free_tx(fx->gt);
            ck(free_tx.stage(fx->L, fx->pairs[341],
                              d185::ChunkCfg{64u, true}, fx->hooks) == d185::Err::Ok,
               "unrelated free stage");
            ck(free_tx.commit() == d244::GErr::Ok, "unrelated free commit advances");
            ck(free_tx.finalize() == d244::GErr::Ok, "unrelated free finalize");
            const d185::Slot* sl341 = slot_of(*fx, 1u, 341u);
            ck(sl341 && sl341->published && sl341->gen == 1 && sl341->rec.n == kRec,
               "unrelated free slot advanced gen1");
            ck(d204::full_scan(sl341->rec.p), "unrelated free record full scan");
            ck(long_reader.validate() == d244::GErr::Ok, "reader valid after unrelated");
        }

        std::vector<float> yg(std::size_t(c3->plan->total_slots) * kN,
                              float_of(0x7fc0deadu));
        u32 active_before = 0;
        ck(launch_rank(*js->lj[0], *c3, 0u, false, yg, &active_before).ok(),
           "rank0 launch");
        ck(active_before == 2u, "rank0 launch holds long+per-launch leases");
        ck(fx->gt.active_leases() == 1u, "rank0 drain releases launch lease");
        ck(long_reader.validate() == d244::GErr::Ok, "long reader survives rank0");

        ck(launch_rank(*js->lj[1], *c3, 1u, true, yg).ok(), "rank1 cancel launch");
        ck(fx->gt.active_leases() == 1u, "cancel releases launch lease only");
        ck(long_reader.validate() == d244::GErr::Ok, "long reader survives cancel");
        // cancelled rank1 gslot remains sentinel; rank0/rank2 exact later.
        ck(launch_rank(*js->lj[2], *c3, 2u, false, yg).ok(), "rank2 launch");
        ck(fx->gt.active_leases() == 1u, "rank2 drain releases launch lease");
        // check rank0/rank2 rows exact, rank1 gslot sentinel
        for (u32 g : {0u, 2u}) {
            for (u32 n = 0; n < kN; ++n)
                ck(bits_of(yg[std::size_t(g) * kN + n]) ==
                       bits_of(c3->oracle_y[std::size_t(g) * kN + n]),
                   "three-rank noncancelled output exact");
        }
        for (u32 n = 0; n < kN; ++n)
            ck(bits_of(yg[std::size_t(1) * kN + n]) == 0x7fc0deadu,
               "cancelled rank output remains sentinel");

        // retry rank1 after cancel (and full 3-rank retry exact)
        yg.assign(yg.size(), float_of(0x7fc0deadu));
        for (u32 r = 0; r < kRanks; ++r)
            ck(launch_rank(*js->lj[r], *c3, r, false, yg).ok(), "retry rank launch");
        std::vector<float> out(c3->plan->S * kN, 0.f);
        d187::Counters ctr{};
        d187::scatter_inverse(*c3->plan, yg.data(), out.data(), ctr);
        for (std::size_t i = 0; i < out.size(); ++i)
            ck(bits_of(out[i]) == bits_of(c3->expected_out[i]), "three-rank retry exact");
        ck(fx->gt.active_leases() == 1u, "retry leaves only long reader");
        ck(long_reader.release() == d244::GErr::Ok, "long reader release");
        ck(fx->gt.active_leases() == 0u, "all leases released");
    }

    // ---- ABA A->B->A, free while reading, error/retry, duplicate publish ----
    {
        const u32 r170 = d187::expert_rank(170, kExperts, kRanks);
        const d185::Slot* sl = slot_of(*fx, r170, 170u);
        ck(sl && sl->published && sl->gen == 1, "ABA initial gen1");
        const std::vector<u8> A = snap(sl->rec.p, kRec);
        const u64 dA = d185::get64(sl->rec.p, 64);
        const u8* pA = sl->rec.p;
        const u64 live_before = fx->hooks.live;

        // error and retry: failed stage must not leak or publish.
        {
            d244::LeaseTx err_tx(fx->gt);
            fx->hooks.fail_read = true;
            const d185::Err ee = stage_mutated(*fx, err_tx, 170u, 12345u, 0x5au);
            fx->hooks.fail_read = false;
            ck(ee != d185::Err::Ok, "stage read error rejected");
            ck(err_tx.rollback() == d244::GErr::Ok, "error tx rollback");
            ck(fx->hooks.live == live_before, "failed stage no leak");
            const d185::Slot* s2 = slot_of(*fx, r170, 170u);
            ck(s2 && s2->gen == 1 && s2->rec.p == pA && same_bytes(A, s2->rec.p, kRec),
               "failed stage leaves original");
        }

        d244::LeaseTx txB(fx->gt);
        ck(stage_mutated(*fx, txB, 170u, 12345u, 0x5au) == d185::Err::Ok,
           "ABA stage B");
        ck(txB.stage(fx->L, fx->pairs[170], d185::ChunkCfg{64u, true},
                       fx->hooks) == d185::Err::Duplicate,
           "duplicate publish stage rejected");
        LeaseHandle LA;
        ck(LA.acquire(fx->gt, r170, 0u, 170u) == d244::GErr::Ok, "ABA lease A");
        ck(txB.commit() == d244::GErr::Busy, "ABA commit blocked under lease A");
        ck(slot_of(*fx, r170, 170u)->gen == 1 &&
               slot_of(*fx, r170, 170u)->rec.p == pA &&
               !fx->hooks.was_freed(pA) && same_bytes(A, pA, kRec),
           "ABA A preserved while leased");
        ck(LA.release() == d244::GErr::Ok, "ABA release A");
        ck(txB.commit() == d244::GErr::Ok, "ABA commit B after release");
        const d185::Slot* slB = slot_of(*fx, r170, 170u);
        ck(slB && slB->gen == 2 && slB->published && slB->rec.p != pA, "ABA gen2 B");
        const u8* pB = slB->rec.p;
        const u64 dB = d185::get64(pB, 64);
        const std::vector<u8> B = snap(pB, kRec);
        ck(dB != dA && B != A, "ABA B differs from A");
        ck(!fx->hooks.was_freed(pA) && !fx->hooks.was_freed(pB), "ABA old kept on commit");
        LeaseHandle LB;
        ck(LB.acquire(fx->gt, r170, 0u, 170u) == d244::GErr::Ok, "ABA lease B");
        const d244::Lease staleB = LB.get();
        ck(txB.rollback() == d244::GErr::Busy, "ABA rollback blocked under lease B");
        ck(slot_of(*fx, r170, 170u)->gen == 2 &&
               slot_of(*fx, r170, 170u)->rec.p == pB &&
               !fx->hooks.was_freed(pB) && same_bytes(B, pB, kRec),
           "ABA B preserved while leased");
        ck(txB.commit() == d244::GErr::TxErr, "duplicate commit rejected");
        ck(LB.release() == d244::GErr::Ok, "ABA release B");
        ck(fx->gt.validate(staleB) == d244::GErr::LeaseInvalid, "stale B lease rejected");
        ck(txB.rollback() == d244::GErr::Ok, "ABA rollback restores A");
        const d185::Slot* slA = slot_of(*fx, r170, 170u);
        ck(slA && slA->gen == 1 && slA->published && slA->rec.p == pA &&
               d185::get64(slA->rec.p, 64) == dA && same_bytes(A, slA->rec.p, kRec),
           "ABA restored original A bytes");
        ck(fx->hooks.was_freed(pB), "ABA B freed on rollback after release");
        ck(!fx->hooks.was_freed(pA), "ABA A never freed");
        LeaseHandle fresh;
        ck(fresh.acquire(fx->gt, r170, 0u, 170u) == d244::GErr::Ok, "fresh A lease");
        ck(fresh.validate() == d244::GErr::Ok, "fresh A validates");
        ck(fresh.release() == d244::GErr::Ok, "fresh A release");
    }

    // LeaseTx destructor paths on expert 511: committed no-lease rolls back;
    // committed with active lease finalizes and frees old.
    {
        const u32 r511 = d187::expert_rank(511, kExperts, kRanks);
        const d185::Slot* sl = slot_of(*fx, r511, 511u);
        const std::vector<u8> A = snap(sl->rec.p, kRec);
        const u8* pA = sl->rec.p;
        const u8* pB = nullptr;
        {
            d244::LeaseTx tx(fx->gt);
            ck(stage_mutated(*fx, tx, 511u, 22222u, 0x33u) == d185::Err::Ok,
               "dtor rollback stage");
            ck(tx.commit() == d244::GErr::Ok, "dtor rollback commit");
            pB = slot_of(*fx, r511, 511u)->rec.p;
            ck(pB != pA, "dtor rollback new ptr");
        }
        const d185::Slot* s1 = slot_of(*fx, r511, 511u);
        ck(s1 && s1->gen == 1 && s1->rec.p == pA && same_bytes(A, s1->rec.p, kRec),
           "LeaseTx dtor no-lease rolled back");
        ck(fx->hooks.was_freed(pB), "LeaseTx dtor rollback freed staged B");

        const u8* pB2 = nullptr;
        LeaseHandle hold;
        {
            d244::LeaseTx tx(fx->gt);
            ck(stage_mutated(*fx, tx, 511u, 22222u, 0x33u) == d185::Err::Ok,
               "dtor finalize stage");
            ck(tx.commit() == d244::GErr::Ok, "dtor finalize commit");
            pB2 = slot_of(*fx, r511, 511u)->rec.p;
            ck(hold.acquire(fx->gt, r511, 0u, 511u) == d244::GErr::Ok,
               "dtor finalize lease");
        }
        const d185::Slot* s2 = slot_of(*fx, r511, 511u);
        ck(s2 && s2->gen == 2 && s2->rec.p == pB2 && s2->published,
           "LeaseTx dtor with lease finalized B2");
        ck(fx->hooks.was_freed(pA) && !fx->hooks.was_freed(pB2),
           "finalize freed old A only");
        ck(hold.validate() == d244::GErr::Ok, "lease survives finalize");
        ck(hold.release() == d244::GErr::Ok, "dtor finalize lease release");
    }

    // ---- winner/inverse 3072 outputs, e-match 5 paths, reuse & republish ----
    Synth s0 = make_synth(kN, kG, 0x5a17eedull, false);
    s0.scale[0] = 0;
    Synth s1 = make_synth(kN, kG, 0x5a17eedull + 1ull, false);
    s1.scale[0] = 0;
    std::vector<u8> tiled0, tiled1;
    {
        auto cW = make_case({{0}, {171}}, 4u);
        build_oracle(*cW, *fx);
        ck(cW->plan->routes.size() == 2u, "winner routes 2");
        ck(cW->plan->routes[0].id[0] == 0 && cW->plan->routes[1].id[0] == 171,
           "winner distinct expert ids 0/171");
        const u64 seals_before = js->lj[0]->join().seals() + js->lj[1]->join().seals();
        std::vector<float> yg(std::size_t(cW->plan->total_slots) * kN,
                              float_of(0x7fc0deadu));
        ck(launch_rank(*js->lj[0], *cW, 0u, false, yg).ok(), "winner rank0 launch");
        ck(launch_rank(*js->lj[1], *cW, 1u, false, yg).ok(), "winner rank1 launch");
        ck(fx->gt.active_leases() == 0u, "winner launch leases released");
        std::vector<float> out(cW->plan->S * kN, 0.f);
        d187::Counters ctr{};
        d187::scatter_inverse(*cW->plan, yg.data(), out.data(), ctr);
        std::size_t matched = 0;
        for (std::size_t i = 0; i < out.size(); ++i)
            if (bits_of(out[i]) == bits_of(cW->expected_out[i])) ++matched;
        ck(out.size() == 3072u && matched == 3072u, "winner inverse 3072 outputs exact");
        // wrong inverse/winner order must differ
        std::vector<float> swapped(3072u, 0.f);
        std::vector<float> yg_swap(yg.size(), 0.f);
        std::memcpy(yg_swap.data(), yg.data() + kN, sizeof(float) * kN);
        std::memcpy(yg_swap.data() + kN, yg.data(), sizeof(float) * kN);
        d187::scatter_inverse(*cW->plan, yg_swap.data(), swapped.data(), ctr);
        std::size_t diff_wrong = 0;
        for (std::size_t i = 0; i < swapped.size(); ++i)
            if (bits_of(swapped[i]) != bits_of(cW->expected_out[i])) ++diff_wrong;
        ck(diff_wrong > 0u, "wrong inverse/winner order differs");

        // reuse: second bind/launch same window keeps seal count and exact output.
        const u64 seals_mid = js->lj[0]->join().seals() + js->lj[1]->join().seals();
        ck(seals_mid == seals_before, "first winner bind reused planner slots");
        yg.assign(yg.size(), float_of(0x7fc0deadu));
        ck(launch_rank(*js->lj[0], *cW, 0u, false, yg).ok(), "winner reuse rank0");
        ck(launch_rank(*js->lj[1], *cW, 1u, false, yg).ok(), "winner reuse rank1");
        ck(js->lj[0]->join().seals() + js->lj[1]->join().seals() == seals_mid,
           "winner reuse no reseal");
        ck(fx->gt.active_leases() == 0u, "winner reuse leases released");

        // e-match exact 3072 outputs over 5 paths using actual table records.
        matched::Batch em(2u);
        matched::pack(em, 0u, s0);
        matched::pack(em, 1u, s1);
        const d185::Slot* sl0 = slot_of(*fx, 0u, 0u);
        const d185::Slot* sl171 = slot_of(*fx, 1u, 171u);
        ck(std::memcmp(em.panel.data() + 0u * kRec + 128u, sl0->rec.p + 128u,
                       std::size_t(kBody)) == 0 &&
               d185::get64(em.panel.data() + 0u * kRec, 64) == d185::get64(sl0->rec.p, 64),
           "D185 record0 matches e-match pack body/digest");
        ck(std::memcmp(em.panel.data() + 1u * kRec + 128u, sl171->rec.p + 128u,
                       std::size_t(kBody)) == 0 &&
               d185::get64(em.panel.data() + 1u * kRec, 64) == d185::get64(sl171->rec.p, 64),
           "D185 record1 matches e-match pack body/digest");
        std::memcpy(em.panel.data() + 0u * kRec, sl0->rec.p, std::size_t(kRec));
        std::memcpy(em.panel.data() + 1u * kRec, sl171->rec.p, std::size_t(kRec));
        for (u32 s = 0; s < 2u; ++s) {
            std::copy(cW->act.begin() + std::size_t(s) * kK,
                      cW->act.begin() + std::size_t(s + 1) * kK,
                      em.x.begin() + std::size_t(s) * kK);
            for (u32 g = 0; g < kG; ++g) {
                em.scale[std::size_t(s) * kG + g] = 1.0f;
                em.masks[std::size_t(s) * kG + g] = 0xffffffffu;
            }
            const Synth& src = s == 0u ? s0 : s1;
            for (u32 n = 0; n < kN; ++n) {
                const float y = matched::reference(
                    src, n, em.x.data() + std::size_t(s) * kK,
                    em.scale.data() + std::size_t(s) * kG);
                ck(std::isfinite(y), "e-match reference finite");
                em.expected[std::size_t(s) * kN + n] = bits_of(y);
            }
        }
        for (std::size_t i = 0; i < cW->oracle_y.size(); ++i)
            ck(bits_of(cW->oracle_y[i]) == em.expected[i],
               "D187 oracle == e-match reference 3072 outputs");
        tiled0.assign(em.tiled.begin(), em.tiled.begin() + std::ptrdiff_t(matched::raw));
        tiled1.assign(em.tiled.begin() + std::ptrdiff_t(matched::raw),
                      em.tiled.begin() + std::ptrdiff_t(2u * matched::raw));
        replay_mode = 3;
        for (auto p : matched::all) {
            const u32 err = matched::launch(em, p);
            ck(err == 0u, "e-match path error 0");
            const std::size_t bad = matched::mismatch(em);
            ck(bad == 0u, "e-match path 3072 outputs exact");
        }

        // stale replay rejection: save binding, republish expert0 B, old
        // binding must be rejected and no output published.
        d204::WindowBinding old_b0 = cW->b[0];
        const u8* old_p0 = slot_of(*fx, 0u, 0u)->rec.p;
        const Loc lc0 = loc_of(0u);
        const int fd0 = fx->L.shards[lc0.shard].fd;
        const u64 off0 = lc0.w_off + 54321u;
        const u8 oldb0 = pread_byte(fd0, off0);
        const u8 newb0 = u8(oldb0 ^ 0x66u);
        pwrite_at(fd0, off0, &newb0, 1);
        {
            d244::LeaseTx tx(fx->gt);
            ck(tx.stage(fx->L, fx->pairs[0], d185::ChunkCfg{64u, true}, fx->hooks) ==
                   d185::Err::Ok,
               "republish winner stage");
            ck(tx.commit() == d244::GErr::Ok, "republish winner commit");
            ck(tx.finalize() == d244::GErr::Ok, "republish winner finalize");
        }
        ck(fx->hooks.was_freed(old_p0), "republish freed old winner record");
        const u64 seals_after = js->lj[0]->join().seals();
        build_oracle(*cW, *fx);
        yg.assign(yg.size(), float_of(0x7fc0deadu));
        ck(launch_rank(*js->lj[0], *cW, 0u, false, yg).ok(), "republish winner rank0");
        ck(launch_rank(*js->lj[1], *cW, 1u, false, yg).ok(), "republish winner rank1");
        pwrite_at(fd0, off0, &oldb0, 1);
        ck(js->lj[0]->join().seals() == seals_after + 1u,
           "republish resealed changed rank0 row");
        std::vector<float> out2(cW->plan->S * kN, 0.f);
        d187::scatter_inverse(*cW->plan, yg.data(), out2.data(), ctr);
        for (std::size_t i = 0; i < out2.size(); ++i)
            ck(bits_of(out2[i]) == bits_of(cW->expected_out[i]),
               "republish 3072 outputs exact");
        const d204::JStatus stale_chk = js->lj[0]->join().check(old_b0, *cW->w, 1u);
        ck(!stale_chk.ok(), "stale replay binding rejected");
        ck(stale_chk.e == d204::JErr::StalePublication ||
               stale_chk.e == d204::JErr::DigestMismatch,
           "stale replay StalePublication/DigestMismatch");
        // LeasedJoin begin on stale binding rejects explicitly, leases released.
        d204::StepBufs bufs_old{};
        ck(js->lj[0]->join().fill_batch(old_b0, *cW->w, cW->act.data(), bufs_old).ok(),
           "stale binding fill allowed");
        hm_w2p::Launch Lstale{};
        d204::WindowBinding b_old_for_leased = old_b0;
        const d204::JStatus stale_bind = js->lj[0]->bind_window(*cW->w, kBlock, cW->b[0]);
        ck(stale_bind.ok(), "fresh bind for stale begin");
        ck(js->lj[0]->begin_step(b_old_for_leased, *cW->w, bufs_old, Lstale).e ==
               d204::JErr::StalePublication,
           "stale binding begin explicitly rejected");
        ck(fx->gt.active_leases() == 0u, "stale begin releases leases");
    }

    // LeasedJoin move/destructor with active lease.
    {
        ABuf arena(std::size_t(2u) * kRec);
        LeasedJoin a;
        d204::Join::Cfg cfg{};
        cfg.loader = &fx->L; cfg.key = kKey; cfg.rank = 0u; cfg.capacity = 2u;
        cfg.arena = arena.p<u8>(); cfg.arena_bytes = u64(2u) * kRec;
        ck(a.open(cfg, fx->gt).ok(), "move join open");
        auto cW2 = make_case({{170}, {171}}, 4u);
        d204::WindowBinding b0{};
        ck(a.bind_window(*cW2->w, kBlock, b0).ok(), "move join bind");
        ck(fx->gt.active_leases() == 1u, "move join holds lease");
        LeasedJoin b(std::move(a));
        ck(a.lease_count() == 0u && !a.has_join(), "move join source empty");
        ck(b.lease_count() == 1u && b.has_join(), "move join dest active");
        ck(fx->gt.active_leases() == 1u, "move join lease transferred once");
        b.release_leases();
        ck(fx->gt.active_leases() == 0u, "move join release");
    }

    // ---- D207 D5 loader with generation leases ----
    {
        ABuf arena0(std::size_t(2u) * d207::kRecordBytes);
        ABuf arena1(std::size_t(2u) * d207::kRecordBytes);
        LeasedD5 d5r0, d5r1;
        const d207::LayerKey key5{10u, 8u};
        ck(d5r0.bind(fx->L, key5, 0u, 2u, arena0.p<u8>(), arena0.cap) == d207::Err::Ok,
           "d5 rank0 bind");
        ck(d5r1.bind(fx->L, key5, 1u, 2u, arena1.p<u8>(), arena1.cap) == d207::Err::Ok,
           "d5 rank1 bind");
        d207::PosixReader rd;
        auto lr0 = d5r0.load(fx->L, 0u, 0u, rd);
        ck(lr0.ok(), "d5 load expert0 rank0");
        auto lr1 = d5r1.load(fx->L, 0u, 171u, rd);
        ck(lr1.ok(), "d5 load expert171 rank1");
        ck(d5r0.slot(0u)->state == d207::SlotState::Published &&
               d5r0.slot(0u)->gen == 1 && d5r0.publish_count() == 1,
           "d5 rank0 published gen1");
        ck(d5r1.slot(0u)->state == d207::SlotState::Published &&
               d5r1.slot(0u)->gen == 1 && d5r1.publish_count() == 1,
           "d5 rank1 published gen1");
        ck(tiled0.size() == d207::kRecordBytes && tiled1.size() == d207::kRecordBytes,
           "e-match tiled slices size");
        ck(std::memcmp(d5r0.record(0u), tiled0.data(),
                       std::size_t(d207::kRecordBytes)) == 0,
           "d5 record0 matches e-match tiled");
        ck(std::memcmp(d5r1.record(0u), tiled1.data(),
                       std::size_t(d207::kRecordBytes)) == 0,
           "d5 record1 matches e-match tiled");
        const std::vector<u8> A0 = snap(d5r0.record(0u), d207::kRecordBytes);

        // lease blocks zeroize, unrelated slot advances, double release invalid.
        Lease5Handle h;
        ck(h.acquire(d5r0, 0u) == d244::GErr::Ok, "d5 lease acquire");
        ck(h.validate() == d244::GErr::Ok, "d5 lease validate");
        ck(d5r0.refs(0u) == 1u, "d5 refs 1");
        ck(d5r0.zeroize(0u) == d244::GErr::Busy, "d5 zeroize blocked while leased");
        ck(same_bytes(A0, d5r0.record(0u), d207::kRecordBytes), "d5 record intact");
        auto lr_over = d5r0.load(fx->L, 0u, 0u, rd);
        ck(lr_over.g == d244::GErr::Busy, "d5 load over leased slot rejected");
        auto lr_free = d5r0.load(fx->L, 1u, 170u, rd);
        ck(lr_free.ok(), "d5 unrelated free slot advances under lease");
        ck(d5r0.slot(1u)->state == d207::SlotState::Published && d5r0.publish_count() == 2,
           "d5 unrelated slot published");
        Lease5Handle h2;
        ck(h2.acquire(d5r0, 0u) == d244::GErr::Ok, "d5 second lease acquire");
        ck(d5r0.refs(0u) == 2u, "d5 refs 2");
        ck(h2.release() == d244::GErr::Ok, "d5 second release");
        ck(d5r0.zeroize(0u) == d244::GErr::Busy, "d5 still blocked one ref");
        const d254::Lease5 stale = h.get();
        ck(h.release() == d244::GErr::Ok, "d5 lease release");
        ck(h.release() == d244::GErr::LeaseInvalid, "d5 double release invalid");
        ck(d5r0.validate(stale) == d244::GErr::LeaseInvalid, "stale d5 lease rejected");
        ck(d5r0.zeroize(0u) == d244::GErr::Ok, "d5 zeroize after release");
        ck(d5r0.slot(0u)->state == d207::SlotState::Empty && d5r0.slot(0u)->gen == 1,
           "d5 zeroize preserves gen");
        ck(all_zero(d5r0.record(0u), d207::kRecordBytes), "d5 zeroized record scrub");
        auto reload0 = d5r0.load(fx->L, 0u, 0u, rd);
        ck(reload0.ok(), "d5 reload expert0");
        ck(d5r0.slot(0u)->gen == 2 && same_bytes(A0, d5r0.record(0u), d207::kRecordBytes),
           "d5 reload restored original bytes");

        // failed load scrubs/no publish, retry exact.
        ck(d5r0.zeroize(1u) == d244::GErr::Ok, "d5 zeroize slot1");
        const u64 pub_before = d5r0.publish_count();
        ShortReader sr(100000u);
        auto fail = d5r0.load(fx->L, 1u, 170u, sr);
        ck(!fail.ok(), "d5 short load rejected");
        ck(d5r0.slot(1u)->state == d207::SlotState::Empty, "d5 failed load empty");
        ck(d5r0.publish_count() == pub_before, "d5 failed load no publish");
        ck(all_zero(d5r0.record(1u), d207::kRecordBytes), "d5 failed load scrub");
        auto retry = d5r0.load(fx->L, 1u, 0u, rd);
        ck(retry.ok(), "d5 retry load succeeds");
        ck(same_bytes(A0, d5r0.record(1u), d207::kRecordBytes), "d5 retry exact bytes");

        // D5 ABA: A -> B -> A with lease blocking zeroize and restoring bytes.
        {
            Lease5Handle lA;
            ck(lA.acquire(d5r0, 0u) == d244::GErr::Ok, "d5 ABA lease A");
            ck(d5r0.zeroize(0u) == d244::GErr::Busy, "d5 ABA zeroize blocked");
            ck(lA.release() == d244::GErr::Ok, "d5 ABA release A");
            ck(d5r0.zeroize(0u) == d244::GErr::Ok, "d5 ABA zeroize A");
            auto lb = d5r0.load(fx->L, 0u, 170u, rd);
            ck(lb.ok(), "d5 ABA load B");
            ck(d5r0.slot(0u)->gen == 3, "d5 ABA B gen3");
            const std::vector<u8> B0 = snap(d5r0.record(0u), d207::kRecordBytes);
            ck(!same_bytes(A0, d5r0.record(0u), d207::kRecordBytes), "d5 ABA B differs");
            Lease5Handle lB;
            ck(lB.acquire(d5r0, 0u) == d244::GErr::Ok, "d5 ABA lease B");
            ck(d5r0.zeroize(0u) == d244::GErr::Busy, "d5 ABA B zeroize blocked");
            ck(lB.release() == d244::GErr::Ok, "d5 ABA release B");
            ck(d5r0.zeroize(0u) == d244::GErr::Ok, "d5 ABA zeroize B");
            auto la = d5r0.load(fx->L, 0u, 0u, rd);
            ck(la.ok(), "d5 ABA reload A");
            ck(d5r0.slot(0u)->gen == 4 && same_bytes(A0, d5r0.record(0u), d207::kRecordBytes),
               "d5 ABA restored original bytes");
        }
        // Lease5Handle move/destructor and unavailable release.
        {
            Lease5Handle a;
            ck(a.acquire(d5r0, 0u) == d244::GErr::Ok, "d5 handle acquire");
            Lease5Handle b(std::move(a));
            ck(!a.active() && a.release() == d244::GErr::LeaseInvalid,
               "d5 moved-from release invalid");
            ck(b.validate() == d244::GErr::Ok, "d5 move-ctor validate");
            Lease5Handle c;
            c = std::move(b);
            ck(!b.active() && b.release() == d244::GErr::LeaseInvalid,
               "d5 move-assign source release invalid");
            ck(c.release() == d244::GErr::Ok, "d5 handle release");
            ck(c.release() == d244::GErr::LeaseInvalid, "d5 handle double release invalid");
            {
                Lease5Handle d;
                ck(d.acquire(d5r0, 0u) == d244::GErr::Ok, "d5 dtor acquire");
                ck(d5r0.active_leases() == 1u, "d5 dtor active");
            }
            ck(d5r0.active_leases() == 0u, "d5 Lease5Handle destructor released");
        }
    }

    // ---- compare leases vs copy vs original ----
    {
        const u32 r341 = d187::expert_rank(341, kExperts, kRanks);
        const d185::Slot* sl = slot_of(*fx, r341, 341u);
        ck(sl && sl->published && sl->gen == 1, "compare base gen1");
        const u64 base_storage = published_bytes(*fx) +
                                 u64(kRanks) * 2u * kRec +
                                 u64(2u) * 2u * d207::kRecordBytes;
        const u64 lease_meta = 2u * u64(sizeof(d244::Lease)) + 2u * 16u;

        // leases: two readers, commit blocked, release, commit succeeds.
        const u8* pL0 = sl->rec.p;
        const std::vector<u8> A = snap(pL0, kRec);
        u64 lease_blocked = 0;
        {
            LeaseHandle l1, l2;
            ck(l1.acquire(fx->gt, r341, 0u, 341u) == d244::GErr::Ok, "cmp lease l1");
            ck(l2.acquire(fx->gt, r341, 0u, 341u) == d244::GErr::Ok, "cmp lease l2");
            ck(fx->gt.refs(d244::slot_key(r341, 0u, 341u)) == 2u, "cmp lease refs 2");
            d244::LeaseTx tx(fx->gt);
            ck(stage_mutated(*fx, tx, 341u, 33333u, 0x44u) == d185::Err::Ok,
               "cmp lease stage");
            lease_blocked = tx.commit() == d244::GErr::Busy ? 1u : 0u;
            ck(lease_blocked == 1u, "cmp lease blocks commit");
            ck(l1.release() == d244::GErr::Ok, "cmp lease release l1");
            ck(tx.commit() == d244::GErr::Busy, "cmp lease still blocks one ref");
            ck(l2.release() == d244::GErr::Ok, "cmp lease release l2");
            ck(tx.commit() == d244::GErr::Ok, "cmp lease commit after release");
            ck(tx.finalize() == d244::GErr::Ok, "cmp lease finalize");
            ck(fx->hooks.was_freed(pL0), "cmp lease finalize freed old after release");
            ck(!same_bytes(A, slot_of(*fx, r341, 341u)->rec.p, kRec),
               "cmp lease new generation bytes");
        }
        const u64 leases_total = base_storage + lease_meta;

        // copy: two private record copies, publish proceeds, copies remain valid.
        const d185::Slot* sl2 = slot_of(*fx, r341, 341u);
        const u8* pC0 = sl2->rec.p;
        const std::vector<u8> A2 = snap(pC0, kRec);
        const u64 copy_extra = 2u * kRec;
        u64 copy_blocked = 0;
        {
            std::vector<u8> copy0(A2), copy1(A2);
            d244::LeaseTx tx(fx->gt);
            ck(stage_mutated(*fx, tx, 341u, 44444u, 0x55u) == d185::Err::Ok,
               "cmp copy stage");
            ck(tx.commit() == d244::GErr::Ok, "cmp copy commit not blocked");
            copy_blocked = 0;
            ck(tx.finalize() == d244::GErr::Ok, "cmp copy finalize");
            ck(fx->hooks.was_freed(pC0), "cmp copy frees table old pointer");
            ck(copy0 == A2 && copy1 == A2, "cmp copy private copies intact");
            ck(copy0 == copy1, "cmp copy count two identical readers");
            ck(!same_bytes(A2, slot_of(*fx, r341, 341u)->rec.p, kRec),
               "cmp copy table advanced");
        }
        const u64 copy_total = base_storage + copy_extra;

        // original (unsafe): raw pointer, publish frees while reader active.
        const d185::Slot* sl3 = slot_of(*fx, r341, 341u);
        const u8* pO0 = sl3->rec.p;
        u64 original_freed = 0, original_blocked = 0;
        {
            d244::LeaseTx tx(fx->gt);
            ck(stage_mutated(*fx, tx, 341u, 55555u, 0x66u) == d185::Err::Ok,
               "cmp original stage");
            ck(tx.commit() == d244::GErr::Ok, "cmp original commit not blocked");
            original_blocked = 0;
            ck(tx.finalize() == d244::GErr::Ok, "cmp original finalize");
            original_freed = fx->hooks.was_freed(pO0) ? 1u : 0u;
            ck(original_freed == 1u, "cmp original frees while reader active");
            ck(slot_of(*fx, r341, 341u)->rec.p != pO0, "cmp original table moved");
        }
        const u64 original_total = base_storage;
        std::printf("COMPARE leases count=2 copies=0 blocked=%llu extra_bytes=%llu "
                    "total_resident_bytes=%llu | copy count=0 copies=2 blocked=%llu "
                    "extra_bytes=%llu total_resident_bytes=%llu | original count=0 copies=0 "
                    "blocked=%llu extra_bytes=0 total_resident_bytes=%llu "
                    "read_past_free=%llu rejected=1\n",
                    (unsigned long long)lease_blocked, (unsigned long long)lease_meta,
                    (unsigned long long)leases_total, (unsigned long long)copy_blocked,
                    (unsigned long long)copy_extra, (unsigned long long)copy_total,
                    (unsigned long long)original_blocked,
                    (unsigned long long)original_total,
                    (unsigned long long)original_freed);
    }

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    std::printf("INFO checks=%ld vmhwm_kib=%ld published_bytes=%llu\n", g_ck,
                ru.ru_maxrss, (unsigned long long)published_bytes(*fx));
    std::printf("RESULT: PASS checks=%ld\n", g_ck);
    return 0;
}
