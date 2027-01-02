// D244 deterministic host proof: actual D185 Tx/Table + D182 Planner lifetimes.
// Synthetic production-geometry records only; no HIP, no real weights.
#include "d244_lease.hpp"
#include "w2_planner.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace d244;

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
    if (::pwrite(fd, p, n, off_t(off)) != ssize_t(n)) { std::perror("pwrite"); std::exit(2); }
}
static u8 pread_byte(int fd, u64 off) {
    u8 v = 0;
    if (::pread(fd, &v, 1, off_t(off)) != 1) { std::perror("pread"); std::exit(2); }
    return v;
}
static u64 fnv_slice(const u8* rec, u32) {
    return d185::fnv64(rec, std::size_t(hm_w2p::kHmnlRecBytes));
}

struct TrackingHooks final : d185::Hooks {
    std::vector<void*> freed;
    std::size_t live = 0;
    void* alloc(u64 bytes, u32) override {
        void* p = std::malloc(bytes ? std::size_t(bytes) : 1u);
        if (p) ++live;
        return p;
    }
    void dealloc(void* p, u64) noexcept override {
        if (!p) return;
        freed.push_back(p);
        if (live) --live;
        std::free(p);
    }
    bool read_span(const hml5::Span& sp, const hml5::Shard& sh, u64 off,
                   u8* dst, u64 len, u64* got, u32) override {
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
        for (void* q : freed) if (q == p) return true;
        return false;
    }
};

static const u32 kRanks = 3, kExperts = 4, kBlock = 8;
static const hm_w2p::LayerKey kKey{10u, 8u};
static const d185::ChunkCfg kCfg{64u, false};

struct Fixture {
    hml5::Loader L;
    TrackingHooks hk;
    std::vector<d185::ExpertPair> pairs;
    std::string dir;
    std::vector<std::string> paths;
    std::vector<int> fds;

    ~Fixture() {
        for (int fd : fds) if (fd >= 0) ::close(fd);
        for (const auto& p : paths) ::unlink(p.c_str());
        if (!dir.empty()) ::rmdir(dir.c_str());
    }
};

static u32 owner_of_e(u32 e) { return e < 2u ? 0u : e - 1u; }
static void loc_of(u32 e, u32& shard, u32& j) {
    shard = e < 2u ? 0u : e - 1u;
    j = e < 2u ? e : 0u;
}

static std::unique_ptr<Fixture> make_fixture() {
    auto f = std::make_unique<Fixture>();
    const char* tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : ".") + "/d244.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!::mkdtemp(buf.data())) { std::perror("mkdtemp"); std::exit(2); }
    f->dir = buf.data();
    hml5::Loader& L = f->L;
    L.spec.expert_latent = hm_w2p::kN;
    L.spec.expert_hidden = hm_w2p::kK;
    L.spec.n_experts = kExperts;
    L.census.ranks = kRanks;
    L.shards.resize(kRanks);
    std::vector<u8> wchunk(1u << 16);
    std::vector<u8> schunk(std::size_t(hm_w2p::kN) * hm_w2p::kG);
    for (u32 s = 0; s < kRanks; ++s) {
        const std::string path = f->dir + "/pay_" + std::to_string(long(::getpid())) +
                                 "_" + std::to_string(s) + ".bin";
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { std::perror("open"); std::exit(2); }
        f->paths.push_back(path);
        f->fds.push_back(fd);
        const u32 count = s == 0 ? 2u : 1u;
        for (u32 j = 0; j < count; ++j) {
            const u32 e = s == 0 ? j : s + 1u;
            u64 off = 0;
            while (off < hm_w2p::kNativeWeightBytes) {
                const std::size_t n = std::min<std::size_t>(wchunk.size(),
                                                            hm_w2p::kNativeWeightBytes - off);
                for (std::size_t i = 0; i < n; ++i) wchunk[i] = gen_weight(e, off + i);
                write_all(fd, wchunk.data(), n);
                off += n;
            }
            for (u32 row = 0; row < hm_w2p::kN; ++row)
                for (u32 g = 0; g < hm_w2p::kG; ++g)
                    schunk[std::size_t(row) * hm_w2p::kG + g] = gen_scale(e, row, g);
            write_all(fd, schunk.data(), schunk.size());
        }
        hml5::Shard& sh = L.shards[s];
        sh.path = path;
        sh.fd = fd;
        sh.file_size = u64(count) * hm_w2p::kNativeBytes;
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
        u32 shard = 0, j = 0;
        loc_of(e, shard, j);
        const u64 base_off = u64(j) * hm_w2p::kNativeBytes;
        for (u32 kind = 0; kind < 2u; ++kind) {
            const bool weight = kind == 0u;
            const u32 id = 2u * e + kind;
            const u32 cols = weight ? hm_w2p::kNativeCols : hm_w2p::kG;
            const u64 bytes = weight ? hm_w2p::kNativeWeightBytes : hm_w2p::kNativeScaleBytes;
            const u64 off = base_off + (weight ? 0u : hm_w2p::kNativeWeightBytes);
            hml5::PubTensor& t = L.tensors[id];
            t = hml5::PubTensor{};
            t.shard = shard;
            t.dtype = hml5::DT_U8;
            t.rank = 2;
            t.shape[0] = hm_w2p::kN; t.shape[1] = cols;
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
            sp.rank = owner_of_e(e);
            sp.shard = shard;
            sp.file_off = off;
            sp.run_bytes = bytes;
            sp.run_count = 1;
            sp.run_stride = 0;
            sp.total_bytes = bytes;
            sp.dtype = hml5::DT_U8;
            sp.ndim = 2;
            sp.shape[0] = hm_w2p::kN; sp.shape[1] = cols;
            sp.lshape[0] = hm_w2p::kN; sp.lshape[1] = cols;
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
        std::fprintf(stderr, "collect_w2 failed %s %s\n", d185::err_name(ce), cerr.c_str());
        std::exit(2);
    }
    return f;
}

static u64 expert_weight_off(Fixture& fx, u32 e) {
    (void)fx;
    u32 shard = 0, j = 0;
    loc_of(e, shard, j);
    return u64(j) * hm_w2p::kNativeBytes;
}

// Toggle one source weight byte for expert 0 and restore it after the stage.
static d185::Err stage_mutated(Fixture& fx, d185::Tx& tx, u64 byte_off, u8 xorbit,
                               std::string* err = nullptr) {
    const int fd = fx.fds[0];
    const u64 off = expert_weight_off(fx, 0) + byte_off;
    const u8 oldb = pread_byte(fd, off);
    const u8 newb = u8(oldb ^ xorbit);
    pwrite_at(fd, off, &newb, 1);
    const d185::Err e = tx.stage_expert(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, err);
    pwrite_at(fd, off, &oldb, 1);
    return e;
}

struct Snap {
    bool pub = false;
    u64 gen = 0, digest = 0;
    const u8* ptr = nullptr;
    bool operator==(const Snap& o) const {
        return pub == o.pub && gen == o.gen && digest == o.digest && ptr == o.ptr;
    }
};
static Snap snap_slot(const d185::Table& t, u32 rank, u32 bi, u32 e) {
    const d185::Slot* sl = t.slot(rank, bi, e);
    Snap s{};
    if (!sl) return s;
    s.pub = sl->published;
    s.gen = sl->gen;
    s.ptr = sl->rec.p;
    if (sl->rec.p) s.digest = d185::get64(sl->rec.p, 64);
    return s;
}

// 1. Actual D185 Tx: metadata equality at endpoints while middle read is gen2.
static void test_tx_aba(Fixture& fx) {
    g_ctx = "tx_aba";
    d185::Table t;
    std::string err;
    CHECK(t.init(kRanks, kExperts, {kBlock}, err) == d185::Err::Ok, "raw table init");
    {
        d185::Tx tx(t);
        CHECK(tx.stage_expert(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
              "stage gen1");
        CHECK(tx.commit() == d185::Err::Ok, "commit gen1");
        tx.finalize();
    }
    const Snap pre = snap_slot(t, 0, 0, 0);
    CHECK(pre.pub && pre.gen == 1u && pre.ptr && pre.digest, "gen1 snapshot");
    const u64 oracle_a = fnv_slice(pre.ptr, 0);
    u64 observed[3] = {0, 0, 0};
    observed[0] = fnv_slice(t.slot(0, 0, 0)->rec.p, 0);  // reader chunk 0 (gen1)

    d185::Tx tx(t);
    CHECK(stage_mutated(fx, tx, 12345u, 0x5au, &err) == d185::Err::Ok, "stage gen2 B");
    CHECK(tx.commit() == d185::Err::Ok, "commit gen2 B");
    const Snap mid = snap_slot(t, 0, 0, 0);
    CHECK(mid.gen == 2u && mid.digest != pre.digest, "gen2 published different digest");
    const u64 oracle_b = fnv_slice(mid.ptr, 0);
    CHECK(oracle_b != oracle_a, "oracle B differs from A");
    // Reader executes middle chunk from the current published slot (gen2 B).
    observed[1] = fnv_slice(t.slot(0, 0, 0)->rec.p, 0);
    CHECK(observed[1] == oracle_b, "middle chunk consumed gen2");

    tx.rollback();
    const Snap post = snap_slot(t, 0, 0, 0);
    CHECK(post == pre, "rollback restored exact metadata");
    // Reader finishes from the restored gen1 slot.
    observed[2] = fnv_slice(t.slot(0, 0, 0)->rec.p, 0);
    CHECK(observed[2] == oracle_a, "final chunk consumed gen1");
    CHECK(observed[1] != oracle_a && observed[0] == observed[2],
          "mixed generation read");
    CHECK(post == pre, "endpoint metadata equality holds");
    std::printf("REFUTE endpoint_meta_equal_mixed_read pre_gen=%llu mid_gen=%llu "
                "post_gen=%llu middle_needs_gen2=1\n",
                (unsigned long long)pre.gen, (unsigned long long)mid.gen,
                (unsigned long long)post.gen);
}

// 2. Actual D185 Tx: finalize frees a record while a reader still uses it.
static void test_tx_reuse_while_reader(Fixture& fx) {
    g_ctx = "tx_reuse";
    fx.hk.freed.clear();
    d185::Table t;
    std::string err;
    CHECK(t.init(kRanks, kExperts, {kBlock}, err) == d185::Err::Ok, "raw2 table init");
    {
        d185::Tx tx(t);
        CHECK(tx.stage_expert(fx.L, fx.pairs[1], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
              "stage e1 gen1");
        CHECK(tx.commit() == d185::Err::Ok, "commit e1 gen1");
        tx.finalize();
    }
    const d185::Slot* s1 = t.slot(0, 0, 1);
    CHECK(s1 && s1->published && s1->rec.p, "e1 gen1 present");
    const u8* reader_ptr = s1->rec.p;
    CHECK(!fx.hk.was_freed(reader_ptr), "reader record live at start");
    {
        d185::Tx tx(t);
        const int fd = fx.fds[0];
        const u64 off = expert_weight_off(fx, 1) + 222u;
        const u8 oldb = pread_byte(fd, off);
        const u8 newb = u8(oldb ^ 0x33u);
        pwrite_at(fd, off, &newb, 1);
        CHECK(tx.stage_expert(fx.L, fx.pairs[1], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
              "stage e1 gen2");
        pwrite_at(fd, off, &oldb, 1);
        CHECK(tx.commit() == d185::Err::Ok, "commit e1 gen2");
        tx.finalize();
    }
    CHECK(fx.hk.was_freed(reader_ptr), "reader record freed before release");
    CHECK(t.slot(0, 0, 1)->gen == 2u, "gen2 live");
    std::printf("REFUTE freed_while_reader_active gen=2\n");
}

static d185::Err guarded_publish_e0(Fixture& fx, GuardedTable& gt, u64 byte_off, u8 xorbit,
                                    bool finalize) {
    LeaseTx tx(gt);
    const int fd = fx.fds[0];
    const u64 off = expert_weight_off(fx, 0) + byte_off;
    const u8 oldb = pread_byte(fd, off);
    const u8 newb = u8(oldb ^ xorbit);
    if (byte_off != 0u) pwrite_at(fd, off, &newb, 1);
    std::string err;
    const d185::Err se = tx.stage(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, &err);
    if (byte_off != 0u) pwrite_at(fd, off, &oldb, 1);
    if (se != d185::Err::Ok) return se;
    if (tx.commit() != GErr::Ok) return d185::Err::StalePublication;
    if (finalize && tx.finalize() != GErr::Ok) return d185::Err::BadState;
    return d185::Err::Ok;
}

static d185::Err guarded_publish_e1(Fixture& fx, GuardedTable& gt) {
    LeaseTx tx(gt);
    std::string err;
    const d185::Err se = tx.stage(fx.L, fx.pairs[1], kCfg, fx.hk, nullptr, &err);
    if (se != d185::Err::Ok) return se;
    if (tx.commit() != GErr::Ok) return d185::Err::StalePublication;
    if (tx.finalize() != GErr::Ok) return d185::Err::BadState;
    return d185::Err::Ok;
}

// 3. Enforced minimal reader-lease patch over actual D185 Table/Tx.
static void test_lease_patch(Fixture& fx) {
    g_ctx = "lease";
    GuardedTable gt;
    std::string err;
    CHECK(gt.init(kRanks, kExperts, {kBlock}, err) == d185::Err::Ok, "guarded init");
    CHECK(guarded_publish_e0(fx, gt, 0u, 0u, true) == d185::Err::Ok, "guarded publish gen1");
    const d185::Slot* sl = gt.table().slot(0, 0, 0);
    CHECK(sl && sl->published && sl->gen == 1u, "gen1 present");
    const u64 oracle_a = fnv_slice(sl->rec.p, 0);

    // Two consuming lanes on the same generation.
    Lease l1, l2;
    CHECK(gt.acquire(0, 0, 0, l1) == GErr::Ok, "lane1 acquire");
    CHECK(gt.acquire(0, 0, 0, l2) == GErr::Ok, "lane2 acquire");
    CHECK(gt.validate(l1) == GErr::Ok && gt.validate(l2) == GErr::Ok, "both leases valid");
    CHECK(gt.refs(slot_key(0, 0, 0)) == 2u && gt.active_leases() == 2u, "refcount 2");

    // Stage is allowed (private buffers), commit/rollback on live generation blocked.
    LeaseTx txb(gt);
    {
        const int fd = fx.fds[0];
        const u64 off = expert_weight_off(fx, 0) + 12345u;
        const u8 oldb = pread_byte(fd, off);
        const u8 newb = u8(oldb ^ 0x5au);
        pwrite_at(fd, off, &newb, 1);
        CHECK(txb.stage(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
              "stage B under leases");
        pwrite_at(fd, off, &oldb, 1);
    }
    CHECK(txb.commit() == GErr::Busy, "commit blocked by lane leases");
    CHECK(gt.table().slot(0, 0, 0)->gen == 1u && gt.table().slot(0, 0, 0)->rec.p == l1.ptr,
          "slot unchanged on blocked commit");
    CHECK(gt.validate(l1) == GErr::Ok && gt.validate(l2) == GErr::Ok, "leases still valid");
    CHECK(txb.rollback() == GErr::Ok, "staged rollback allowed");

    // Eight upper-layer consumer leases: block until every lane releases.
    Lease lanes[8];
    CHECK(gt.acquire(0, 0, 0, lanes[0]) == GErr::Ok, "extra lease 0");
    // l1/l2 + lanes[0] = 3; add 5 more for 8 total.
    for (u32 i = 1; i < 6; ++i)
        CHECK(gt.acquire(0, 0, 0, lanes[i]) == GErr::Ok, "extra lease");
    CHECK(gt.refs(slot_key(0, 0, 0)) == 8u, "refcount 8");
    LeaseTx txb2(gt);
    {
        const int fd = fx.fds[0];
        const u64 off = expert_weight_off(fx, 0) + 12345u;
        const u8 oldb = pread_byte(fd, off);
        const u8 newb = u8(oldb ^ 0x5au);
        pwrite_at(fd, off, &newb, 1);
        CHECK(txb2.stage(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
              "stage B under 8 leases");
        pwrite_at(fd, off, &oldb, 1);
    }
    CHECK(txb2.commit() == GErr::Busy, "commit blocked by 8 leases");
    for (u32 i = 1; i < 6; ++i) CHECK(gt.release(lanes[i]) == GErr::Ok, "release extra");
    CHECK(gt.refs(slot_key(0, 0, 0)) == 3u, "refcount 3");
    CHECK(txb2.commit() == GErr::Busy, "commit still blocked");
    CHECK(gt.release(lanes[0]) == GErr::Ok, "release lane0 extra");
    CHECK(gt.release(l2) == GErr::Ok, "release lane2");
    CHECK(gt.refs(slot_key(0, 0, 0)) == 1u, "refcount 1");
    CHECK(txb2.commit() == GErr::Busy, "commit blocked by last lane");
    CHECK(gt.release(l1) == GErr::Ok, "release last lane");
    CHECK(gt.refs(slot_key(0, 0, 0)) == 0u, "refcount zero");
    CHECK(txb2.commit() == GErr::Ok, "commit succeeds after release");
    const Snap ab = snap_slot(gt.table(), 0, 0, 0);
    CHECK(ab.gen == 2u && ab.digest != 0u, "gen2 live");
    CHECK(txb2.finalize() == GErr::Ok, "finalize after commit");
    const u64 oracle_b = fnv_slice(gt.table().slot(0, 0, 0)->rec.p, 0);
    CHECK(oracle_b != oracle_a, "gen2 content differs");
    CHECK(gt.validate(l1) == GErr::LeaseInvalid, "stale released lane1 rejected");
    CHECK(gt.acquire(0, 0, 0, l1) == GErr::Ok, "fresh acquire gen2");
    CHECK(l1.gen == 2u && gt.validate(l1) == GErr::Ok, "fresh gen2 valid");
    CHECK(gt.release(l1) == GErr::Ok, "fresh release");
    CHECK(gt.validate(l1) == GErr::LeaseInvalid, "double release rejected");

    // Committed rollback blocked while a reader holds gen3, allowed after release.
    LeaseTx txc(gt);
    {
        const int fd = fx.fds[0];
        const u64 off = expert_weight_off(fx, 0) + 54321u;
        const u8 oldb = pread_byte(fd, off);
        const u8 newb = u8(oldb ^ 0x3cu);
        pwrite_at(fd, off, &newb, 1);
        CHECK(txc.stage(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
              "stage C");
        pwrite_at(fd, off, &oldb, 1);
    }
    CHECK(txc.commit() == GErr::Ok, "commit gen3");
    Lease lc;
    CHECK(gt.acquire(0, 0, 0, lc) == GErr::Ok, "acquire gen3");
    CHECK(lc.gen == 3u && gt.validate(lc) == GErr::Ok, "gen3 lease valid");
    CHECK(txc.rollback() == GErr::Busy, "rollback blocked by gen3 reader");
    CHECK(gt.table().slot(0, 0, 0)->gen == 3u, "gen3 preserved on blocked rollback");
    CHECK(gt.validate(lc) == GErr::Ok, "gen3 lease survives blocked rollback");
    Lease lc_copy = lc;
    CHECK(gt.release(lc) == GErr::Ok, "release gen3 reader");
    CHECK(txc.rollback() == GErr::Ok, "rollback after release");
    CHECK(gt.table().slot(0, 0, 0)->gen == 2u, "rollback restored gen2");
    CHECK(gt.validate(lc_copy) == GErr::LeaseInvalid, "released gen3 token invalid");
    Lease lb;
    CHECK(gt.acquire(0, 0, 0, lb) == GErr::Ok, "acquire restored gen2");
    CHECK(lb.gen == 2u && fnv_slice(lb.ptr, 0) == oracle_b, "restored gen2 bytes exact");

    // Untouched slot/generation: e0 lease must not block e1 publication, and
    // e1 lease must not block e0 publication; records stay exact.
    CHECK(guarded_publish_e1(fx, gt) == d185::Err::Ok, "publish e1 while e0 leased");
    CHECK(gt.validate(lb) == GErr::Ok && fnv_slice(lb.ptr, 0) == oracle_b,
          "e0 untouched by e1 publish");
    Lease le1;
    CHECK(gt.acquire(0, 0, 1, le1) == GErr::Ok, "acquire e1 gen1");
    const u64 oracle_e1 = fnv_slice(le1.ptr, 0);
    CHECK(gt.release(lb) == GErr::Ok, "release e0 lease");
    CHECK(guarded_publish_e0(fx, gt, 777u, 0x11u, true) == d185::Err::Ok,
          "publish e0 gen3 while e1 leased");
    CHECK(gt.validate(le1) == GErr::Ok && fnv_slice(le1.ptr, 0) == oracle_e1,
          "e1 untouched by e0 publish");
    CHECK(gt.release(le1) == GErr::Ok, "release e1");

    // Foreign ownership / invalid slots reject.
    Lease bad;
    CHECK(gt.acquire(1, 0, 0, bad) == GErr::Unpublished, "cross-rank ownership rejected");
    CHECK(gt.acquire(0, 0, 2, bad) == GErr::Unpublished, "non-owned expert rejected");
    CHECK(gt.acquire(0, 9, 0, bad) != GErr::Ok, "bad block rejected");
    std::printf("PASS lease two_lanes=1 eight_lanes=1 blocked_commit=1 blocked_rollback=1 "
                "untouched_gen=1 foreign_reject=1\n");
}

static void* aligned_alloc128(std::size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 128, bytes) != 0) { std::perror("posix_memalign"); std::exit(2); }
    std::memset(p, 0, bytes);
    return p;
}

// 4. Actual D182 Planner lifetime: in-flight guard, stale epoch, cancel,
//    quarantine, ownership change and correct retry.
static void test_planner(Fixture& fx) {
    g_ctx = "planner";
    void* arena = aligned_alloc128(hm_w2p::kHmnlRecBytes);
    {
        hm_w2p::Planner p;
        hm_w2p::Config cfg{};
        cfg.rank = 0; cfg.capacity = 1; cfg.layout = hm_w2p::Layout::Hmnl;
        cfg.arena = static_cast<u8*>(arena); cfg.arena_bytes = hm_w2p::kHmnlRecBytes;
        CHECK(p.open(cfg).ok(), "planner open");
        CHECK(p.bind(fx.L, kKey).ok(), "planner bind");
        CHECK(p.first_owned() == 0u && p.owned_count() == 2u, "rank0 owns e0/e1");
        CHECK(p.load(0, 0, fx.L).ok(), "planner load e0");
        const u64 digest0 = d185::get64(p.record(0), 64);
        CHECK(digest0 != 0u, "planner digest e0");

        std::vector<u32> masks(hm_w2p::kG, 0xffffffffu);
        std::vector<float> act(hm_w2p::kK, 1.0f);
        std::vector<float> asc(hm_w2p::kG, 1.0f);
        std::vector<float> y(hm_w2p::kN, 0.0f);
        u32 err = 0;
        hm_w2p::Batch b{};
        b.slots = 1; b.masks = masks.data(); b.act = act.data();
        b.asc = asc.data(); b.y = y.data(); b.err = &err; b.dense_threshold = 0;

        hm_w2p::Launch L;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "begin ep1");
        CHECK(p.slot_state(0) == hm_w2p::SlotState::InFlight, "slot in flight");
        CHECK(p.zeroize(0).code == hm_w2p::Code::Slot, "zeroize in flight refused");
        CHECK(p.load(0, 1, fx.L).code == hm_w2p::Code::Slot, "load in flight refused");
        CHECK(p.bind(fx.L, kKey).code == hm_w2p::Code::State, "bind in flight refused");
        hm_w2p::Launch L2;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L2).code == hm_w2p::Code::State,
              "second consuming lane begin refused");
        const hm_w2p::Outcome stale = p.complete(L.epoch + 100u, 0u);
        CHECK(stale.status.code == hm_w2p::Code::Epoch && !stale.y_ready,
              "stale epoch rejected");
        CHECK(p.in_flight() && p.slot_state(0) == hm_w2p::SlotState::InFlight,
              "stale epoch leaves newer flight intact");
        const hm_w2p::Outcome ok = p.complete(L.epoch, 0u);
        CHECK(ok.status.ok() && ok.y_ready && p.slot_state(0) == hm_w2p::SlotState::Ready,
              "correct epoch completes");

        // Cancellation then correct retry.
        err = 0;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "begin ep2");
        CHECK(p.cancel(L.epoch).ok() && p.cancel(L.epoch).ok(), "cancel idempotent");
        CHECK(p.cancel(L.epoch + 1u).code == hm_w2p::Code::Epoch, "wrong epoch cancel");
        const hm_w2p::Outcome canc = p.complete(L.epoch, 0u);
        CHECK(canc.status.code == hm_w2p::Code::Cancelled && !canc.y_ready &&
              p.slot_state(0) == hm_w2p::SlotState::Ready, "cancel outcome");
        err = 0;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "retry after cancel");
        CHECK(p.complete(L.epoch, 0u).y_ready, "retry completes");

        // Kernel fault quarantines slots; recover requires zeroize.
        err = 0;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "begin ep fault");
        err = 4u;
        const hm_w2p::Outcome bad = p.complete(L.epoch, 0u);
        CHECK(bad.status.code == hm_w2p::Code::Scale && bad.status.kernel_err == 4u &&
              !bad.y_ready, "kernel scale fault mapped");
        CHECK(p.faulted() && p.slot_state(0) == hm_w2p::SlotState::Dirty, "slot quarantined");
        CHECK(p.recover().code == hm_w2p::Code::Recovery, "recover blocked while dirty");
        hm_w2p::Launch blocked;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, blocked).code == hm_w2p::Code::State,
              "begin blocked while faulted");
        CHECK(p.zeroize(0).ok() && p.slot_state(0) == hm_w2p::SlotState::Empty,
              "zeroize dirty slot");
        CHECK(p.recover().ok() && !p.faulted(), "recover after zeroize");
        CHECK(p.load(0, 1, fx.L).ok(), "ownership change load e1");
        const u64 digest1 = d185::get64(p.record(0), 64);
        CHECK(p.slot_expert(0) == 1u && digest1 != digest0, "slot ownership changed");
        err = 0;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "begin after ownership change");
        CHECK(p.complete(L.epoch, 0u).y_ready, "complete after ownership change");

        // Cancel + stream error precedence -> fault/quarantine.
        err = 0;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "begin cancel+err");
        CHECK(p.cancel(L.epoch).ok(), "cancel before stream error");
        const hm_w2p::Outcome se = p.complete(L.epoch, 9u);
        CHECK(se.status.code == hm_w2p::Code::Launch && !se.y_ready &&
              p.slot_state(0) == hm_w2p::SlotState::Dirty, "stream error precedes cancel");
        CHECK(p.zeroize(0).ok() && p.recover().ok(), "recover after stream fault");
        CHECK(p.load(0, 1, fx.L).ok(), "reload after recovery");

        // Stale epoch while a newer flight is active.
        err = 0;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "begin epN");
        const u32 old_epoch = L.epoch - 1u;
        const hm_w2p::Outcome stale2 = p.complete(old_epoch, 0u);
        CHECK(stale2.status.code == hm_w2p::Code::Epoch && p.in_flight(),
              "stale epoch does not complete newer flight");
        CHECK(p.complete(L.epoch, 0u).y_ready, "newer flight completes with its epoch");
        p.close();
    }
    std::free(arena);
    std::printf("PASS planner inflight_guard=1 stale_epoch=1 cancel=1 quarantine=1 "
                "ownership_change=1 retry=1\n");
}

// 5. Actual D185 Tx + actual D182 Planner: republish/rollback around a planner
//    snapshot; endpoints match and planner copy remains exact gen1.
static void test_tx_planner_snapshot(Fixture& fx) {
    g_ctx = "tx_planner";
    GuardedTable gt;
    std::string err;
    CHECK(gt.init(kRanks, kExperts, {kBlock}, err) == d185::Err::Ok, "gt init");
    CHECK(guarded_publish_e0(fx, gt, 0u, 0u, true) == d185::Err::Ok, "publish gen1 A");
    const Snap pre = snap_slot(gt.table(), 0, 0, 0);
    const u64 oracle_a = fnv_slice(pre.ptr, 0);

    void* arena = aligned_alloc128(hm_w2p::kHmnlRecBytes);
    {
        hm_w2p::Planner p;
        hm_w2p::Config cfg{};
        cfg.rank = 0; cfg.capacity = 1; cfg.layout = hm_w2p::Layout::Hmnl;
        cfg.arena = static_cast<u8*>(arena); cfg.arena_bytes = hm_w2p::kHmnlRecBytes;
        CHECK(p.open(cfg).ok() && p.bind(fx.L, kKey).ok() && p.load(0, 0, fx.L).ok(),
              "planner snapshot gen1");
        CHECK(d185::get64(p.record(0), 64) == pre.digest, "planner digest A");
        std::vector<u32> masks(hm_w2p::kG, 0xffffffffu);
        std::vector<float> act(hm_w2p::kK, 1.0f);
        std::vector<float> asc(hm_w2p::kG, 1.0f);
        std::vector<float> y(hm_w2p::kN, 0.0f);
        u32 errv = 0;
        hm_w2p::Batch b{};
        b.slots = 1; b.masks = masks.data(); b.act = act.data();
        b.asc = asc.data(); b.y = y.data(); b.err = &errv; b.dense_threshold = 0;
        hm_w2p::Launch L;
        CHECK(p.begin(hm_w2p::Kernel::Fast8, b, L).ok(), "planner begin in flight");

        LeaseTx tx(gt);
        {
            const int fd = fx.fds[0];
            const u64 off = expert_weight_off(fx, 0) + 999u;
            const u8 oldb = pread_byte(fd, off);
            const u8 newb = u8(oldb ^ 0x77u);
            pwrite_at(fd, off, &newb, 1);
            CHECK(tx.stage(fx.L, fx.pairs[0], kCfg, fx.hk, nullptr, &err) == d185::Err::Ok,
                  "stage B around snapshot");
            pwrite_at(fd, off, &oldb, 1);
        }
        CHECK(tx.commit() == GErr::Ok, "commit gen2 while planner copy in flight");
        CHECK(gt.table().slot(0, 0, 0)->gen == 2u, "table gen2 live");
        CHECK(d185::get64(p.record(0), 64) == pre.digest &&
              fnv_slice(p.record(0), 0) == oracle_a, "planner copy untouched gen1");
        CHECK(p.complete(L.epoch, 0u).y_ready, "planner completes with snapshot");
        CHECK(tx.rollback() == GErr::Ok, "rollback restores gen1");
        const Snap post = snap_slot(gt.table(), 0, 0, 0);
        CHECK(post == pre, "endpoint metadata equal after restore");
        CHECK(d185::get64(p.record(0), 64) == pre.digest &&
              fnv_slice(p.record(0), 0) == oracle_a, "snapshot remains exact gen1");
        p.close();
    }
    std::free(arena);
    std::printf("PASS tx_planner_snapshot snapshot_isolated=1 endpoint_equal=1\n");
}

int main() {
    auto fx = make_fixture();
    test_tx_aba(*fx);
    test_tx_reuse_while_reader(*fx);
    test_lease_patch(*fx);
    test_planner(*fx);
    test_tx_planner_snapshot(*fx);
    std::printf("RESULT: PASS checks=%ld\n", g_checks);
    return 0;
}
