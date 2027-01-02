// D182 permanent host fault tests for w2_planner.hpp.
// Synthetic bytes only; no actual HIP launches, no weights, no network.
// Build with -std=c++20 -ffp-contract=off -fno-fast-math.
#include "w2_planner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

using namespace hm_w2p;

static long g_checks = 0;
static const char *g_ctx = "";

static void check(bool ok, const char *marker) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx, marker);
        std::fprintf(stderr, "FAIL %s\n", marker);
        std::exit(1);
    }
}

static float float_of(u32 u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct ABuf {
    void *raw = nullptr;
    std::size_t cap = 0;
    ABuf() = default;
    explicit ABuf(std::size_t bytes, u8 fill = 0) { alloc(bytes, fill); }
    ABuf(const ABuf &) = delete;
    ABuf &operator=(const ABuf &) = delete;
    ~ABuf() { std::free(raw); }
    void alloc(std::size_t bytes, u8 fill = 0) {
        std::free(raw);
        raw = nullptr;
        cap = ((bytes + 127u) / 128u) * 128u;
        if (cap == 0) cap = 128;
        void *p = nullptr;
        if (posix_memalign(&p, 128, cap) != 0) {
            std::fprintf(stderr, "alloc fail\n");
            std::exit(2);
        }
        raw = p;
        std::memset(raw, fill, cap);
    }
    template <class T> T *p() const { return static_cast<T *>(raw); }
};

static u8 gen_weight(u32 expert, u64 off) {
    u64 x = off + u64(expert + 1u) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return u8(x & 0xffu);
}
static u8 gen_scale(u32 expert, u32 row, u32 g) {
    u32 v = (row * 13u + g * 29u + expert * 7u) & 0xffu;
    if (v == 255u) v = 254u;
    return u8(v);
}

static void write_all(int fd, const u8 *p, std::size_t n) {
    std::size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) {
            std::perror("write");
            std::exit(2);
        }
        done += std::size_t(w);
    }
}
static void pwrite_byte(int fd, u64 off, u8 v) {
    const ssize_t w = ::pwrite(fd, &v, 1, off_t(off));
    if (w != 1) {
        std::perror("pwrite");
        std::exit(2);
    }
}

struct Fix {
    hml5::Loader loader;
    LayerKey key{};
    u32 ne = 0;
    std::string path;
    bool payload = false;
    ~Fix() {
        if (!path.empty()) ::unlink(path.c_str());
    }
};

static std::unique_ptr<Fix> make_fixture(u32 ne, LayerKey key, bool with_payload) {
    std::unique_ptr<Fix> f(new Fix());
    f->key = key;
    f->ne = ne;
    hml5::Loader &L = f->loader;
    L.spec.expert_latent = kN;
    L.spec.expert_hidden = kK;
    L.spec.n_experts = ne;
    L.census.ranks = kRanks;
    int fd = -1;
    const std::string td = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".";
    const std::string path =
        td + "/d182_payload_" + std::to_string((long)::getpid()) + "_" + std::to_string(ne) + ".bin";
    if (with_payload) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) {
            std::perror("open payload");
            std::exit(2);
        }
        f->path = path;
        f->payload = true;
        std::vector<u8> chunk(1u << 16);
        for (u32 e = 0; e < ne; ++e) {
            u64 off = 0;
            while (off < kNativeWeightBytes) {
                const std::size_t n =
                    std::min<std::size_t>(chunk.size(), kNativeWeightBytes - off);
                for (std::size_t i = 0; i < n; ++i) chunk[i] = gen_weight(e, off + i);
                write_all(fd, chunk.data(), n);
                off += n;
            }
            for (u32 row = 0; row < kN; ++row) {
                for (u32 g = 0; g < kG; ++g) chunk[g] = gen_scale(e, row, g);
                write_all(fd, chunk.data(), kG);
            }
        }
        if (::lseek(fd, 0, SEEK_SET) != 0) {
            std::perror("lseek");
            std::exit(2);
        }
    }
    L.shards.resize(1);
    hml5::Shard &sh = L.shards[0];
    sh.path = path;
    sh.fd = fd;
    sh.file_size = with_payload ? u64(ne) * kNativeBytes : 0u;
    sh.header_len = 0;
    sh.data_base = 0;
    sh.data_len = u64(ne) * kNativeBytes;
    sh.header_only = !with_payload;

    const std::size_t nt = std::size_t(ne) * 2u;
    L.tensors.resize(nt);
    L.bindings.resize(nt);
    L.spans.reserve(nt);
    for (u32 e = 0; e < ne; ++e) {
        const u64 w_off = u64(e) * kNativeBytes;
        const u64 s_off = w_off + kNativeWeightBytes;
        for (u32 kind = 0; kind < 2u; ++kind) {
            const bool weight = kind == 0u;
            const u32 id = 2u * e + kind;
            const u32 cols = weight ? kNativeCols : kG;
            const u64 bytes = weight ? kNativeWeightBytes : kNativeScaleBytes;
            const u64 off = weight ? w_off : s_off;
            hml5::PubTensor &t = L.tensors[id];
            t = hml5::PubTensor{};
            t.name_off = 0;
            t.name_len = 0;
            t.shard = 0;
            t.dtype = hml5::DT_U8;
            t.rank = 2;
            t.shape[0] = kN;
            t.shape[1] = cols;
            t.off_lo = off;
            t.off_hi = off + bytes;
            t.abs_lo = off;
            t.abs_hi = off + bytes;
            t.alias_of = kNoId;
            t.seen = 1;
            hml5::Binding &b = L.bindings[id];
            b = hml5::Binding{};
            b.op = weight ? hml5::OP_EXPERT_W2 : hml5::OP_EXPERT_W2_SCALE;
            b.own = hml5::OWN_EXPERT_SPLIT;
            b.state = hml5::BS_BOUND;
            b.split_axis = 0;
            b.unit_kind = 3;
            b.unit_count = ne;
            b.unit_size = 1;
            b.layer = key.layer;
            b.group = key.group;
            b.expert = e;
            b.pair = 2u * e + (weight ? 1u : 0u);
            b.forbid_col_split = 1;
            hml5::Span sp{};
            sp.tensor = id;
            sp.rank = owner_of(e, ne);
            sp.shard = 0;
            sp.file_off = off;
            sp.run_bytes = bytes;
            sp.run_count = 1;
            sp.run_stride = 0;
            sp.total_bytes = bytes;
            sp.dtype = hml5::DT_U8;
            sp.ndim = 2;
            sp.shape[0] = kN;
            sp.shape[1] = cols;
            sp.lshape[0] = kN;
            sp.lshape[1] = cols;
            sp.stride[0] = cols;
            sp.stride[1] = 1;
            sp.expert = e;
            sp.layer = key.layer;
            sp.group = key.group;
            sp.op = b.op;
            sp.align = 1;
            sp.flags = weight ? hml5::SP_NONE : hml5::SP_SCALE;
            L.spans.push_back(sp);
        }
    }
    return f;
}

static u32 span_index_for(const hml5::Loader &L, hml5::OpKind op, u32 expert, u32 rank) {
    for (u32 i = 0; i < L.spans.size(); ++i)
        if (L.spans[i].op == op && L.spans[i].expert == expert && L.spans[i].rank == rank)
            return i;
    return kNoId;
}

static bool all_zero(const u8 *p, u64 n) {
    for (u64 i = 0; i < n; ++i)
        if (p[i] != 0u) return false;
    return true;
}

struct HBatch {
    ABuf masks, act, asc, y, err;
    Batch batch{};
    explicit HBatch(u32 S)
        : masks(std::size_t(S) * kG * 4u),
          act(std::size_t(S) * kK * 4u),
          asc(std::size_t(S) * kG * 4u),
          y(std::size_t(S) * kN * 4u),
          err(4u) {
        for (std::size_t i = 0; i < std::size_t(S) * kG; ++i) masks.p<u32>()[i] = 0xFFFFFFFFu;
        for (std::size_t i = 0; i < std::size_t(S) * kK; ++i)
            act.p<float>()[i] = float_of(0x3f800000u);
        for (std::size_t i = 0; i < std::size_t(S) * kG; ++i)
            asc.p<float>()[i] = float_of(0x3f800000u);
        for (std::size_t i = 0; i < std::size_t(S) * kN; ++i)
            y.p<float>()[i] = float_of(0x7fc00001u);
        batch.slots = S;
        batch.masks = masks.p<u32>();
        batch.act = act.p<float>();
        batch.asc = asc.p<float>();
        batch.y = y.p<float>();
        batch.err = err.p<u32>();
        batch.dense_threshold = 0;
    }
};

static void load_slots(Planner &p, const hml5::Loader &L, u32 n) {
    for (u32 s = 0; s < n; ++s) {
        const Status st = p.load(s, 0u, L);
        check(st.ok(), "load fixture slot failed");
        check(p.slot_state(s) == SlotState::Ready, "slot not Ready after load");
    }
}

// ---------------------------------------------------------------------------

static void test_constants_and_costs() {
    g_ctx = "constants";
    check(kNativeWeightBytes == 5505024u && kNativeScaleBytes == 344064u &&
              kNativeBytes == 5849088u, "native byte constants");
    check(kBlockStride == 26112u && kBodyBytes == 5849088u &&
              kHmnlRecBytes == 5849216u, "HMNL geometry constants");
    check(kD5BlockBytes == 1088u && kD5RecBytes == 5849088u &&
              kD5PackScratchBytes == 2112u, "D5 geometry constants");
    hm_d168::Geometry geo;
    std::string gerr;
    check(hm_d168::compute_geometry(kN, kG, geo, gerr), "D168 geometry");
    check(geo.block_stride == kBlockStride && geo.body_bytes == kBodyBytes,
          "D168 geometry mismatch");
    u64 drec = 0;
    check(hm_d168::panel_record_bytes(kN, kG, drec, gerr) && drec == kHmnlRecBytes,
          "D168 record bytes mismatch");
    const CostModel mh = cost_model(Layout::Hmnl);
    check(mh.record_bytes == kHmnlRecBytes && mh.native_bytes == kNativeBytes, "HMNL cost record");
    check(mh.pack_scratch_bytes == kBlockStride && mh.map_tmp_bytes == kHmnlRecBytes,
          "HMNL cost scratch/tmp");
    check(mh.peak_pack_extra_bytes == u64(kNativeBytes) + kBlockStride + kHmnlRecBytes,
          "HMNL cost extra");
    check(mh.arena_bytes(2) == 2ull * kHmnlRecBytes, "HMNL arena bytes");
    check(mh.peak_total_bytes(2) == 2ull * kHmnlRecBytes + mh.peak_pack_extra_bytes,
          "HMNL peak total");
    check(mh.hot_bytes(1) == 1024u && mh.hot_bytes(2) == 2048u &&
              mh.hot_bytes(40) == 40960u, "HMNL hot bytes formula");
    const CostModel md = cost_model(Layout::D5);
    check(md.record_bytes == kD5RecBytes && md.map_tmp_bytes == 0u &&
              md.pack_scratch_bytes == kD5PackScratchBytes &&
              md.peak_pack_extra_bytes == u64(kNativeBytes) + kD5PackScratchBytes,
          "D5 cost model");
    check(md.hot_bytes(1) == 896u && md.hot_bytes(40) == 35840u, "D5 hot bytes formula");
    const KernelInfo f8 = kernel_info(Kernel::Fast8);
    check(f8.layout == Layout::Hmnl && f8.grid_x == 24u && f8.block_x == 256u &&
              f8.shared_bytes == 2048u && f8.uses_masks && !f8.uses_threshold,
          "Fast8 kernel info");
    const KernelInfo dn = kernel_info(Kernel::Dense);
    check(dn.layout == Layout::Hmnl && dn.grid_x == 12u && dn.block_x == 256u &&
              dn.shared_bytes == 4096u && !dn.uses_masks && !dn.uses_threshold,
          "Dense kernel info");
    const KernelInfo d5 = kernel_info(Kernel::D5);
    check(d5.layout == Layout::D5 && d5.grid_x == 24u && d5.block_x == 256u &&
              d5.shared_bytes == 2048u && d5.uses_masks && d5.uses_threshold,
          "D5 kernel info");
}

static void test_open_geometry() {
    g_ctx = "open_geometry";
    const u64 rb = kHmnlRecBytes;
    ABuf ar(2 * rb);
    Planner p;
    Config base{0u, 2u, Layout::Hmnl, ar.p<u8>(), 2 * rb};
    Config c = base;
    c.rank = 3u;
    check(p.open(c).code == Code::Geometry, "bad rank accepted");
    c = base;
    c.capacity = 0u;
    check(p.open(c).code == Code::Geometry, "capacity 0 accepted");
    c = base;
    c.capacity = kMaxSlots + 1u;
    check(p.open(c).code == Code::Geometry, "capacity >65535 accepted");
    c = base;
    c.capacity = kMaxSlots;
    check(p.open(c).code == Code::Geometry, "capacity overflow/short arena accepted");
    c = base;
    c.arena = nullptr;
    check(p.open(c).code == Code::Geometry, "null arena accepted");
    c = base;
    c.arena = ar.p<u8>() + 1;
    check(p.open(c).code == Code::Geometry, "misaligned arena accepted");
    c = base;
    c.arena_bytes = 2 * rb - 1u;
    check(p.open(c).code == Code::Geometry, "short arena accepted");
    c = base;
    c.layout = static_cast<Layout>(2u);
    check(p.open(c).code == Code::Geometry, "bad layout accepted");
    check(p.open(base).ok(), "valid open failed");
    check(p.open(base).code == Code::State, "double open accepted");
    p.close();
    check(!p.is_open(), "close left open");
    check(p.open(base).ok(), "reopen after close failed");
    p.close();

    ABuf dirty(2 * rb, 0xAA);
    Planner q;
    Config qc{0u, 2u, Layout::Hmnl, dirty.p<u8>(), 2 * rb};
    check(q.open(qc).ok(), "dirty arena open failed");
    check(all_zero(dirty.p<u8>(), 2 * rb), "open did not zero arena");
    q.close();
}

static void test_metadata_ownership_512() {
    g_ctx = "metadata512";
    auto fx = make_fixture(kMaxExperts, LayerKey{10u, 8u}, false);
    const u32 want_first[3] = {0u, 171u, 342u};
    const u32 want_count[3] = {171u, 171u, 170u};
    for (u32 r = 0; r < 3u; ++r) {
        ABuf ar(2 * kHmnlRecBytes);
        Planner p;
        Config c{r, 2u, Layout::Hmnl, ar.p<u8>(), 2 * kHmnlRecBytes};
        check(p.open(c).ok(), "metadata open failed");
        const Status s = p.bind(fx->loader, fx->key);
        check(s.ok(), "metadata bind failed");
        check(p.owned_count() == want_count[r], "512 ownership count mismatch");
        check(p.first_owned() == want_first[r], "512 ownership first mismatch");
        check(p.owns(want_first[r]), "owner first not owned");
        check(p.owns(want_first[r] + want_count[r] - 1u), "owner last not owned");
        check(!p.owns(want_first[r] + want_count[r]), "next rank expert owned");
        p.close();
    }
    // MTP layer key (binding.layer == 0xFFFFFFFF, group 37)
    auto mtp = make_fixture(3u, LayerKey{kNoId, 37u}, false);
    ABuf ar(1 * kHmnlRecBytes);
    Planner p;
    Config c{0u, 1u, Layout::Hmnl, ar.p<u8>(), kHmnlRecBytes};
    check(p.open(c).ok(), "mtp open");
    check(p.bind(mtp->loader, LayerKey{kNoId, 37u}).ok(), "mtp bind failed");
    check(p.owned_count() == 1u && p.first_owned() == 0u, "mtp ownership");
    p.close();
}

static void test_bind_negatives() {
    g_ctx = "bind_negatives";
    const LayerKey key{7u, 3u};
    auto expect_fail = [&](const char *marker, Code want,
                           const std::function<void(hml5::Loader &)> &mut) {
        auto fx = make_fixture(3u, key, false);
        mut(fx->loader);
        ABuf ar(1 * kHmnlRecBytes);
        Planner p;
        Config c{0u, 1u, Layout::Hmnl, ar.p<u8>(), kHmnlRecBytes};
        check(p.open(c).ok(), "neg open failed");
        const Status s = p.bind(fx->loader, key);
        check(s.code == want, marker);
        check(!p.is_bound(), "failed bind left planner bound");
        p.close();
    };
    expect_fail("wrong expert_latent accepted", Code::Geometry,
                [](hml5::Loader &L) { L.spec.expert_latent = 1024u; });
    expect_fail("wrong expert_hidden accepted", Code::Geometry,
                [](hml5::Loader &L) { L.spec.expert_hidden = 7136u; });
    expect_fail("n_experts 0 accepted", Code::Geometry,
                [](hml5::Loader &L) { L.spec.n_experts = 0u; });
    expect_fail("n_experts 513 accepted", Code::Geometry,
                [](hml5::Loader &L) { L.spec.n_experts = 513u; });
    expect_fail("ranks != 3 accepted", Code::Ownership,
                [](hml5::Loader &L) { L.census.ranks = 2u; });
    expect_fail("empty spans accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans.clear(); });
    expect_fail("bindings/tensors size mismatch accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings.pop_back(); });
    expect_fail("binding own col_split accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].own = hml5::OWN_COL_SPLIT; });
    expect_fail("binding unit_kind accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].unit_kind = 1u; });
    expect_fail("binding unit_count accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].unit_count = 4u; });
    expect_fail("binding BS_UNUSED accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].state = hml5::BS_UNUSED; });
    expect_fail("binding self pair accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].pair = 0u; });
    expect_fail("binding broken pair accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].pair = 3u; });
    expect_fail("tensor shape accepted", Code::Ownership,
                [](hml5::Loader &L) { L.tensors[0].shape[1] = 3583u; });
    expect_fail("tensor alias accepted", Code::Ownership,
                [](hml5::Loader &L) { L.tensors[0].alias_of = 1u; });
    expect_fail("tensor shard mismatch accepted", Code::Ownership,
                [](hml5::Loader &L) { L.tensors[0].shard = 5u; });
    expect_fail("tensor abs size mismatch accepted", Code::Ownership,
                [](hml5::Loader &L) { L.tensors[0].abs_hi -= 1u; });
    expect_fail("span run_count 2 accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[0].run_count = 2u; });
    expect_fail("span total mismatch accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[0].total_bytes -= 128u; });
    expect_fail("span strided flag accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[0].flags |= hml5::SP_STRIDED; });
    expect_fail("scale missing SP_SCALE accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[1].flags = hml5::SP_NONE; });
    expect_fail("span wrong rank accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[0].rank = 1u; });
    expect_fail("span wrong layer accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[0].layer = 8u; });
    expect_fail("span extent past shard accepted", Code::Ownership,
                [](hml5::Loader &L) { L.shards[0].data_len -= 1u; });
    expect_fail("scale span replaced with non-W2 op accepted", Code::Ownership,
                [](hml5::Loader &L) { L.spans[1].op = hml5::OP_NONE; });
    expect_fail("duplicate weight span accepted", Code::Ownership, [](hml5::Loader &L) {
        const hml5::Span first = L.spans[0];
        L.spans.push_back(first);
    });
    expect_fail("wrong group key accepted", Code::Ownership,
                [](hml5::Loader &L) { L.bindings[0].group = 9u; });

    // Wrong layer/group at bind (fixture itself consistent, key differs).
    auto fx = make_fixture(3u, key, false);
    ABuf ar(1 * kHmnlRecBytes);
    Planner p;
    Config c{0u, 1u, Layout::Hmnl, ar.p<u8>(), kHmnlRecBytes};
    check(p.open(c).ok(), "open for wrong key");
    check(p.bind(fx->loader, LayerKey{7u, 9u}).code == Code::Ownership,
          "wrong group bind accepted");
    check(p.bind(fx->loader, LayerKey{8u, 3u}).code == Code::Ownership,
          "wrong layer bind accepted");
    p.close();
}

static void test_header_only_payload() {
    g_ctx = "header_only";
    const LayerKey key{7u, 3u};
    auto fx = make_fixture(3u, key, false);
    ABuf ar(1 * kHmnlRecBytes, 0xAA);
    Planner p;
    Config c{0u, 1u, Layout::Hmnl, ar.p<u8>(), kHmnlRecBytes};
    check(p.open(c).ok(), "header-only open");
    check(p.bind(fx->loader, key).ok(), "header-only bind failed");
    const Status s = p.load(0u, 0u, fx->loader);
    check(s.code == Code::State, "header-only payload load accepted");
    check(p.slot_state(0u) == SlotState::Empty, "header-only load marked slot");
    check(all_zero(p.record(0u), kHmnlRecBytes), "header-only load left data");
    p.close();
}

static void test_load_hmnl_d5(Fix &fx) {
    g_ctx = "load";
    const hml5::Loader &L = fx.loader;
    const int fd = L.shards[0].fd;

    ABuf arena(2 * kHmnlRecBytes, 0xAA);
    Planner p;
    Config c{0u, 2u, Layout::Hmnl, arena.p<u8>(), 2 * kHmnlRecBytes};
    check(p.open(c).ok(), "hmnl open");
    check(all_zero(arena.p<u8>(), 2 * kHmnlRecBytes), "open did not zero hmnl arena");
    check(p.bind(L, fx.key).ok(), "hmnl bind");
    check(p.owned_count() == 1u && p.first_owned() == 0u && p.owns(0u) && !p.owns(1u),
          "rank0 small ownership");
    check(p.load(0u, 1u, L).code == Code::Ownership, "non-owned expert load accepted");
    check(p.load(0u, 99u, L).code == Code::Ownership, "out-of-range expert load accepted");
    check(p.load(0u, 0u, L).ok(), "hmnl load slot0");
    check(p.slot_state(0u) == SlotState::Ready && p.slot_expert(0u) == 0u, "slot0 state");
    check(p.verify_slot(0u).ok(), "verify loaded hmnl slot");

    const u8 *rec = p.record(0u);
    u32 why = 0u;
    check(hmnl_header_ok(rec, 0u, &why), "loaded hmnl header rejected");
    check(hm_d168::get32(rec + 16) == kN && hm_d168::get32(rec + 20) == kG &&
              hm_d168::get32(rec + 24) == kK, "loaded hmnl dims");
    check(hm_d168::get64(rec + 32) == kBodyBytes, "loaded hmnl body size");

    // Native scale 255 (first and last scale byte) must be rejected at seal.
    const u64 first_scale = kNativeWeightBytes;
    pwrite_byte(fd, first_scale, 255u);
    Status s = p.load(1u, 0u, L);
    check(s.code == Code::Scale && s.detail == 0u, "invalid scale 255 accepted (HMNL)");
    check(p.slot_state(1u) == SlotState::Empty, "scale255 load left slot ready");
    check(all_zero(p.record(1u), kHmnlRecBytes), "scale255 load left slot data");
    pwrite_byte(fd, first_scale, gen_scale(0u, 0u, 0u));

    const u64 last_scale = kNativeWeightBytes + u64(kN - 1u) * kG + (kG - 1u);
    pwrite_byte(fd, last_scale, 255u);
    s = p.load(1u, 0u, L);
    check(s.code == Code::Scale && s.detail == (((kG - 1u) << 16) | (kN - 1u)),
          "invalid scale 255 last accepted (HMNL)");
    pwrite_byte(fd, last_scale, gen_scale(0u, kN - 1u, kG - 1u));
    check(p.load(1u, 0u, L).ok(), "hmnl reload slot1");
    check(p.resident_count() == 2u, "resident count");

    // Stale span detection: mutate live loader metadata after bind.
    {
        ABuf sa(1 * kHmnlRecBytes);
        Planner ps;
        Config sc{0u, 1u, Layout::Hmnl, sa.p<u8>(), kHmnlRecBytes};
        check(ps.open(sc).ok(), "stale planner open");
        check(ps.bind(L, fx.key).ok(), "stale planner bind");
        const u32 wi = span_index_for(L, hml5::OP_EXPERT_W2, 0u, 0u);
        const u32 si = span_index_for(L, hml5::OP_EXPERT_W2_SCALE, 0u, 0u);
        check(wi != kNoId && si != kNoId, "span lookup failed");
        hml5::Span saved_w = fx.loader.spans[wi];
        hml5::Span saved_s = fx.loader.spans[si];
        fx.loader.spans[wi].file_off += 128u;
        s = ps.load(0u, 0u, fx.loader);
        check(s.code == Code::StaleSpan, "stale span accepted (file_off)");
        fx.loader.spans[wi] = saved_w;
        fx.loader.spans.push_back(saved_w);
        s = ps.load(0u, 0u, fx.loader);
        check(s.code == Code::StaleSpan, "stale span accepted (count)");
        fx.loader.spans.pop_back();
        fx.loader.census.ranks = 2u;
        s = ps.load(0u, 0u, fx.loader);
        check(s.code == Code::StaleSpan, "stale span accepted (ranks)");
        fx.loader.census.ranks = kRanks;
        fx.loader.spans[si].flags = hml5::SP_NONE;
        s = ps.load(0u, 0u, fx.loader);
        check(s.code == Code::StaleSpan, "stale span accepted (flags)");
        fx.loader.spans[si] = saved_s;
        check(ps.load(0u, 0u, fx.loader).ok(), "load after stale restore failed");
        ps.close();
    }

    // Body mutation boundary: verify_slot catches; hot begin does not rescan.
    {
        u8 *r0 = p.record(0u);
        const std::size_t off = kHmnlHeaderBytes + kBlockStride + kScaleStride + 1u;
        r0[off] ^= 1u;
        s = p.verify_slot(0u);
        check(s.code == Code::CorruptHeader && s.detail == 40u,
              "verify_slot missed body tamper");
        HBatch b(2u);
        Launch l;
        s = p.begin(Kernel::Fast8, b.batch, l);
        check(s.ok(), "hot begin unexpectedly scanned record body");
        Outcome o = p.complete(l.epoch, 0u);
        check(o.status.ok() && o.y_ready, "complete after body tamper failed");
        r0[off] ^= 1u;
        check(p.verify_slot(0u).ok(), "verify_slot after restore");
    }

    // D5 planner: full record oracle + scale 255 + layout/digest.
    {
        ABuf da(kD5RecBytes, 0x55);
        Planner pd;
        Config dc{0u, 1u, Layout::D5, da.p<u8>(), kD5RecBytes};
        check(pd.open(dc).ok(), "d5 open");
        check(pd.bind(L, fx.key).ok(), "d5 bind");
        check(pd.load(0u, 0u, L).ok(), "d5 load");
        check(pd.verify_slot(0u).ok(), "d5 verify");
        const u8 *dr = pd.record(0u);
        bool layout_ok = true;
        const std::size_t wrow = kNativeCols;
        for (u32 tile = 0; tile < kN / kD5TileRows && layout_ok; ++tile) {
            const u32 row0 = tile * kD5TileRows;
            for (u32 g = 0; g < kG && layout_ok; ++g) {
                const std::size_t base =
                    (std::size_t(tile) * kG + g) * std::size_t(kD5BlockBytes);
                for (u32 r = 0; r < kD5TileRows; ++r)
                    if (dr[base + r] != gen_scale(0u, row0 + r, g)) {
                        layout_ok = false;
                        break;
                    }
                if (!layout_ok) break;
                for (u32 j = 0; j < 32u && layout_ok; ++j) {
                    const u32 bi = j >> 1u;
                    const u32 sh = (j & 1u) * 4u;
                    for (u32 lane = 0; lane < 32u; ++lane) {
                        const u32 r0 = row0 + 2u * lane, r1 = r0 + 1u;
                        const u8 w0 = gen_weight(0u, u64(r0) * wrow + u64(g) * 16u + bi);
                        const u8 w1 = gen_weight(0u, u64(r1) * wrow + u64(g) * 16u + bi);
                        const u8 lo = u8((w0 >> sh) & 0xFu);
                        const u8 hi = u8((w1 >> sh) & 0xFu);
                        if (dr[base + 64u + std::size_t(j) * 32u + lane] !=
                            u8(lo | (hi << 4u))) {
                            layout_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        check(layout_ok, "D5 layout mismatch vs independent oracle");
        pwrite_byte(fd, last_scale, 255u);
        check(pd.zeroize(0u).ok(), "d5 zeroize");
        s = pd.load(0u, 0u, L);
        check(s.code == Code::Scale && s.detail == (((kG - 1u) << 16) | (kN - 1u)),
              "invalid scale 255 accepted (D5)");
        check(all_zero(pd.record(0u), kD5RecBytes), "d5 failed load left data");
        pwrite_byte(fd, last_scale, gen_scale(0u, kN - 1u, kG - 1u));
        check(pd.load(0u, 0u, L).ok(), "d5 reload");
        pd.close();
    }

    // Rank 1 record header carries rank 1 and loads its own expert only.
    {
        ABuf ra(1 * kHmnlRecBytes);
        Planner pr;
        Config rc{1u, 1u, Layout::Hmnl, ra.p<u8>(), kHmnlRecBytes};
        check(pr.open(rc).ok(), "rank1 open");
        check(pr.bind(L, fx.key).ok(), "rank1 bind");
        check(pr.owned_count() == 1u && pr.first_owned() == 1u && pr.owns(1u) && !pr.owns(0u),
              "rank1 ownership");
        check(pr.load(0u, 0u, L).code == Code::Ownership, "rank1 loaded rank0 expert");
        check(pr.load(0u, 1u, L).ok(), "rank1 load expert1");
        check(hmnl_header_ok(pr.record(0u), 1u), "rank1 header rank mismatch");
        check(pr.verify_slot(0u).ok(), "rank1 verify");
        pr.close();
    }
    p.close();
}

static void test_dispatch_geometry(Fix &fx) {
    g_ctx = "dispatch_geometry";
    const hml5::Loader &L = fx.loader;
    ABuf arena(2 * kHmnlRecBytes);
    Planner p;
    Config c{0u, 2u, Layout::Hmnl, arena.p<u8>(), 2 * kHmnlRecBytes};
    check(p.open(c).ok(), "open");
    check(p.bind(L, fx.key).ok(), "bind");
    load_slots(p, L, 2u);
    HBatch b2(2u), b1(1u);
    Launch l;

    Status s = p.begin(Kernel::Fast8, b2.batch, l);
    check(s.ok(), "begin Fast8 S2");
    check(l.kernel == Kernel::Fast8 && l.layout == Layout::Hmnl, "Fast8 kernel/layout");
    check(l.grid.x == 24u && l.grid.y == 2u && l.grid.z == 1u, "Fast8 grid mismatch");
    check(l.block.x == 256u && l.block.y == 1u && l.block.z == 1u, "Fast8 block mismatch");
    check(l.shared_bytes == 2048u, "Fast8 shared mismatch");
    check(l.N == kN && l.G == kG && l.K_live == kK, "Fast8 dims mismatch");
    check(l.dense_threshold == 0u && l.has_masks, "Fast8 flags mismatch");
    check(l.lay == p.arena() && l.masks == b2.batch.masks && l.act == b2.batch.act &&
              l.asc == b2.batch.asc && l.y == b2.batch.y && l.err == b2.batch.err,
          "Fast8 pointers mismatch");
    check(l.batch_slots == 2u && l.epoch == 1u, "Fast8 slots/epoch");
    check(p.slot_state(0u) == SlotState::InFlight &&
              p.slot_state(1u) == SlotState::InFlight, "slots not in flight");
    check(p.begin(Kernel::Dense, b1.batch, l).code == Code::State,
          "begin while in flight accepted");
    check(p.zeroize(0u).code == Code::Slot, "zeroize in-flight accepted");
    Outcome o = p.complete(99u, 0u);
    check(o.status.code == Code::Epoch && !o.y_ready && p.in_flight(),
          "wrong epoch complete accepted");
    o = p.complete(1u, 0u);
    check(o.status.ok() && o.y_ready && o.epoch == 1u, "complete Fast8 failed");
    check(p.slot_state(0u) == SlotState::Ready &&
              p.slot_state(1u) == SlotState::Ready, "slots not Ready after complete");
    o = p.complete(1u, 0u);
    check(o.status.code == Code::State && !o.y_ready, "double complete accepted");

    s = p.begin(Kernel::Fast8, b1.batch, l);
    check(s.ok() && l.grid.y == 1u && l.epoch == 2u, "Fast8 S1 grid/epoch");
    check(p.slot_state(1u) == SlotState::Ready, "unused slot changed state");
    o = p.complete(2u, 0u);
    check(o.status.ok() && o.y_ready, "Fast8 S1 complete failed");

    Batch d = b2.batch;
    d.masks = nullptr;
    d.dense_threshold = 0u;
    s = p.begin(Kernel::Dense, d, l);
    check(s.ok(), "Dense begin failed");
    check(l.grid.x == 12u && l.grid.y == 2u && l.grid.z == 1u, "Dense grid mismatch");
    check(l.shared_bytes == 4096u && l.block.x == 256u, "Dense block/shared mismatch");
    check(!l.has_masks && l.masks == nullptr, "Dense masks mismatch");
    check(l.N == kN && l.G == kG && l.K_live == kK, "Dense dims mismatch");
    o = p.complete(3u, 0u);
    check(o.status.ok() && o.y_ready, "Dense complete failed");

    d.dense_threshold = 1u;
    check(p.begin(Kernel::Dense, d, l).code == Code::Geometry,
          "Dense nonzero threshold accepted");
    Batch bad = b1.batch;
    bad.dense_threshold = 1u;
    check(p.begin(Kernel::Fast8, bad, l).code == Code::Geometry,
          "Fast8 nonzero threshold accepted");
    check(p.begin(Kernel::D5, b1.batch, l).code == Code::Geometry,
          "D5 on HMNL planner accepted");
    check(p.begin(static_cast<Kernel>(3u), b1.batch, l).code == Code::Geometry,
          "bad kernel enum accepted");

    Batch z{};
    check(p.begin(Kernel::Fast8, z, l).code == Code::Geometry, "S=0 accepted");
    z.slots = 3u;
    check(p.begin(Kernel::Fast8, z, l).code == Code::Geometry, "S>capacity accepted");

    Batch t = b2.batch;
    t.act = nullptr;
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "null act accepted");
    t = b2.batch;
    t.asc = nullptr;
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "null asc accepted");
    t = b2.batch;
    t.y = nullptr;
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "null y accepted");
    t = b2.batch;
    t.err = nullptr;
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "null err accepted");
    t = b2.batch;
    t.masks = nullptr;
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "null masks accepted for Fast8");
    t = b2.batch;
    t.act = reinterpret_cast<const float *>(reinterpret_cast<const u8 *>(t.act) + 2u);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "misaligned act accepted");
    t = b2.batch;
    t.asc = reinterpret_cast<const float *>(reinterpret_cast<const u8 *>(t.asc) + 1u);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "misaligned asc accepted");
    t = b2.batch;
    t.y = reinterpret_cast<float *>(reinterpret_cast<u8 *>(t.y) + 1u);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "misaligned y accepted");
    t = b2.batch;
    t.err = reinterpret_cast<u32 *>(reinterpret_cast<u8 *>(t.err) + 1u);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "misaligned err accepted");
    t = b2.batch;
    t.masks = reinterpret_cast<const u32 *>(reinterpret_cast<const u8 *>(t.masks) + 1u);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "misaligned masks accepted");
    t = b2.batch;
    t.y = const_cast<float *>(t.asc);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "y/asc overlap accepted");
    t = b2.batch;
    t.err = const_cast<u32 *>(t.masks);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "err/masks overlap accepted");
    t = b2.batch;
    t.act = reinterpret_cast<const float *>(t.masks);
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "act/masks overlap accepted");
    t = b2.batch;
    t.y = reinterpret_cast<float *>(p.arena());
    check(p.begin(Kernel::Fast8, t, l).code == Code::Geometry, "y/arena overlap accepted");
    t = b2.batch;
    *t.err = 7u;
    const Status nb = p.begin(Kernel::Fast8, t, l);
    check(nb.code == Code::State && nb.detail == 4u, "nonzero err_flag accepted");
    *t.err = 0u;
    check(!p.in_flight() && p.slot_state(0u) == SlotState::Ready &&
              p.slot_state(1u) == SlotState::Ready, "failed begin mutated state");

    // Invalid activation scales (same predicate as kernels) rejected before launch.
    const u32 bad_bits[] = {0x00000000u, 0x80000000u, 0xbf800000u, 0x3fc00000u,
                            0x7fc00000u, 0x7f800000u, 0x00400001u, 0x7f7fffffu};
    const std::size_t asc_pos = std::size_t(1u) * kG + (kG - 1u);
    for (u32 bb : bad_bits) {
        b2.asc.p<float>()[asc_pos] = float_of(bb);
        const Status st = p.begin(Kernel::Fast8, b2.batch, l);
        check(st.code == Code::Scale, "invalid asc accepted");
        check(st.detail == ((1u << 8) | (kG - 1u)), "invalid asc detail");
        check(!p.in_flight() && p.slot_state(0u) == SlotState::Ready &&
                  p.slot_state(1u) == SlotState::Ready, "invalid asc mutated state");
    }
    const u32 good_bits[] = {0x00400000u, 0x00800000u, 0x3f800000u, 0x4b000000u,
                             0x7f000000u};
    u32 expect_ep = 4u;
    for (u32 gb : good_bits) {
        b2.asc.p<float>()[asc_pos] = float_of(gb);
        const Status st = p.begin(Kernel::Fast8, b2.batch, l);
        check(st.ok(), "valid asc rejected");
        check(l.epoch == expect_ep, "invalid asc consumed epoch");
        o = p.complete(l.epoch, 0u);
        check(o.status.ok() && o.y_ready, "valid asc complete failed");
        ++expect_ep;
    }
    b2.asc.p<float>()[asc_pos] = float_of(0x3f800000u);

    // Corrupt HMNL header faults (hot 128B header + CRC check).
    struct Mut {
        std::size_t off;
        u32 why;
        const char *marker;
    };
    const Mut muts[] = {
        {0u, 1u, "corrupt header accepted (magic)"},
        {12u, 3u, "corrupt header accepted (rank)"},
        {16u, 4u, "corrupt header accepted (dims)"},
        {56u, 5u, "corrupt header accepted (stride)"},
        {80u, 6u, "corrupt header accepted (reserved)"},
        {120u, 8u, "corrupt header accepted (crc)"},
    };
    for (const Mut &m : muts) {
        u8 *r = p.record(0u);
        r[m.off] ^= 1u;
        const Status st = p.begin(Kernel::Fast8, b2.batch, l);
        check(st.code == Code::CorruptHeader && st.detail == ((0u << 8) | m.why),
              m.marker);
        check(p.faulted() && p.slot_state(0u) == SlotState::Dirty &&
                  p.slot_state(1u) == SlotState::Ready, "corrupt header state wrong");
        check(p.begin(Kernel::Fast8, b2.batch, l).code == Code::State,
              "fault not latched");
        check(p.recover().code == Code::Recovery, "recover with dirty slot accepted");
        check(p.zeroize(0u).ok(), "zeroize dirty slot failed");
        check(all_zero(p.record(0u), kHmnlRecBytes), "zeroization failed (corrupt slot)");
        check(p.recover().ok(), "recover after zeroize failed");
        check(p.load(0u, 0u, L).ok(), "reload after corrupt recovery failed");
        check(p.verify_slot(0u).ok(), "reloaded slot not valid");
    }
    p.close();
}

static void test_d5_dispatch(Fix &fx) {
    g_ctx = "d5_dispatch";
    const hml5::Loader &L = fx.loader;
    ABuf arena(kD5RecBytes);
    Planner p;
    Config c{0u, 1u, Layout::D5, arena.p<u8>(), kD5RecBytes};
    check(p.open(c).ok(), "d5 open");
    check(p.bind(L, fx.key).ok(), "d5 bind");
    load_slots(p, L, 1u);
    HBatch b1(1u);
    Launch l;
    b1.batch.dense_threshold = 0u;
    check(p.begin(Kernel::D5, b1.batch, l).code == Code::Geometry,
          "D5 threshold 0 accepted");
    b1.batch.dense_threshold = 34u;
    check(p.begin(Kernel::D5, b1.batch, l).code == Code::Geometry,
          "D5 threshold 34 accepted");
    b1.batch.dense_threshold = 1u;
    u32 ep = 0u;
    for (u32 th : {1u, 16u, 33u}) {
        b1.batch.dense_threshold = th;
        const Status s = p.begin(Kernel::D5, b1.batch, l);
        check(s.ok(), "D5 begin failed");
        check(l.kernel == Kernel::D5 && l.layout == Layout::D5, "D5 kernel/layout");
        check(l.grid.x == 24u && l.grid.y == 1u && l.grid.z == 1u, "D5 grid mismatch");
        check(l.block.x == 256u && l.shared_bytes == 2048u, "D5 block/shared mismatch");
        check(l.N == kN && l.G == kG && l.K_live == kK, "D5 dims");
        check(l.dense_threshold == th && l.has_masks && l.masks == b1.batch.masks,
              "D5 threshold/masks");
        check(l.epoch == ep + 1u, "D5 epoch");
        ep = l.epoch;
        const Outcome o = p.complete(l.epoch, 0u);
        check(o.status.ok() && o.y_ready, "D5 complete failed");
    }
    check(p.begin(Kernel::Fast8, b1.batch, l).code == Code::Geometry,
          "Fast8 on D5 planner accepted");
    check(p.begin(Kernel::Dense, b1.batch, l).code == Code::Geometry,
          "Dense on D5 planner accepted");
    b1.batch.masks = nullptr;
    check(p.begin(Kernel::D5, b1.batch, l).code == Code::Geometry,
          "D5 null masks accepted");
    b1.batch.masks = b1.masks.p<u32>();

    // D5 no header: hot path does not rescan body; verify_slot digest catches.
    u8 *r = p.record(0u);
    r[0] ^= 1u;
    Status vs = p.verify_slot(0u);
    check(vs.code == Code::CorruptHeader && vs.detail == 41u, "D5 verify missed tamper");
    Status s = p.begin(Kernel::D5, b1.batch, l);
    check(s.ok(), "D5 hot begin unexpectedly scanned body");
    Outcome o = p.complete(l.epoch, 0u);
    check(o.status.ok() && o.y_ready, "D5 complete after tamper failed");
    r[0] ^= 1u;
    check(p.verify_slot(0u).ok(), "D5 verify after restore");

    // Kernel status scale fault on D5.
    b1.batch.dense_threshold = 16u;
    s = p.begin(Kernel::D5, b1.batch, l);
    check(s.ok(), "D5 begin for fault");
    *b1.batch.err = 4u;
    o = p.complete(l.epoch, 0u);
    check(o.status.code == Code::Scale && o.status.kernel_err == 4u && !o.y_ready,
          "D5 scale fault not mapped");
    check(p.faulted() && p.slot_state(0u) == SlotState::Dirty, "D5 fault state");
    check(p.zeroize(1u).code == Code::Slot, "D5 zeroize OOB accepted");
    check(p.zeroize(0u).ok(), "D5 zeroize dirty");
    check(all_zero(p.record(0u), kD5RecBytes), "D5 dirty slot not zeroized");
    check(p.recover().ok(), "D5 recover failed");
    p.close();
}

static void test_cancel_recovery(Fix &fx) {
    g_ctx = "cancel_recovery";
    const hml5::Loader &L = fx.loader;
    ABuf arena(2 * kHmnlRecBytes);
    Planner p;
    Config c{0u, 2u, Layout::Hmnl, arena.p<u8>(), 2 * kHmnlRecBytes};
    check(p.open(c).ok(), "open");
    check(p.bind(L, fx.key).ok(), "bind");
    HBatch b(2u);
    Launch l;

    // Cancellation normal path.
    load_slots(p, L, 2u);
    Status s = p.begin(Kernel::Fast8, b.batch, l);
    check(s.ok(), "begin cancel");
    const u32 e1 = l.epoch;
    check(p.cancel(0u).code == Code::Epoch, "cancel wrong epoch accepted");
    check(p.cancel(e1).ok(), "cancel failed");
    check(p.cancel(e1).ok(), "second cancel failed");
    Outcome o = p.complete(e1, 0u);
    check(o.status.code == Code::Cancelled && !o.y_ready && o.epoch == e1,
          "cancel outcome wrong");
    check(p.slot_state(0u) == SlotState::Ready &&
              p.slot_state(1u) == SlotState::Ready && !p.faulted(), "cancel state wrong");
    check(p.cancel(e1).code == Code::State, "cancel idle accepted");
    check(p.complete(e1, 0u).status.code == Code::State, "complete idle accepted");
    s = p.begin(Kernel::Fast8, b.batch, l);
    check(s.ok() && l.epoch == e1 + 1u, "begin after cancel");
    check(p.complete(l.epoch, 0u).y_ready, "complete after cancel failed");

    // Cancel + kernel error: fault takes precedence.
    s = p.begin(Kernel::Fast8, b.batch, l);
    check(s.ok(), "begin cancel+err");
    check(p.cancel(l.epoch).ok(), "cancel+err cancel");
    *b.batch.err = 4u;
    o = p.complete(l.epoch, 0u);
    check(o.status.code == Code::Scale && !o.y_ready &&
              p.slot_state(0u) == SlotState::Dirty, "cancel+error precedence wrong");
    *b.batch.err = 0u;
    check(p.recover().code == Code::Recovery, "recover dirty accepted (A)");
    check(p.zeroize(0u).ok() && p.zeroize(1u).ok(), "zeroize A");
    check(p.recover().ok(), "recover A failed");
    load_slots(p, L, 2u);

    // Stream error -> Launch fault, dirty, recovery gate.
    s = p.begin(Kernel::Dense, b.batch, l);
    check(s.ok(), "begin stream err");
    *b.batch.err = 0u;
    o = p.complete(l.epoch, 7u);
    check(o.status.code == Code::Launch && o.status.detail == 7u && !o.y_ready,
          "stream error not mapped");
    check(p.faulted() && p.slot_state(0u) == SlotState::Dirty, "stream fault state");
    check(p.recover().code == Code::Recovery, "recover dirty accepted (stream)");
    check(p.zeroize(0u).ok(), "zeroize stream slot0");
    check(p.recover().code == Code::Recovery, "recover with remaining dirty accepted");
    check(p.zeroize(1u).ok(), "zeroize stream slot1");
    check(p.recover().ok(), "recover after stream failed");
    check(!p.faulted(), "fault still latched");
    load_slots(p, L, 2u);

    // Kernel status tags -> mapped codes, latch, dirty, recovery.
    struct Tag {
        u32 word;
        Code want;
    };
    const Tag tags[] = {{1u, Code::Geometry}, {2u, Code::Activity}, {4u, Code::Scale},
                        {8u, Code::Result}, {6u, Code::Kernel}, {16u, Code::Kernel},
                        {12u, Code::Kernel}};
    for (const Tag &t : tags) {
        *b.batch.err = 0u;
        s = p.begin(Kernel::Fast8, b.batch, l);
        check(s.ok(), "begin tag");
        *b.batch.err = t.word;
        o = p.complete(l.epoch, 0u);
        check(o.status.code == t.want && o.status.kernel_err == t.word && !o.y_ready,
              "kernel tag mapping wrong");
        check(p.faulted() && p.slot_state(0u) == SlotState::Dirty &&
                  p.slot_state(1u) == SlotState::Dirty, "tag fault state");
        check(p.begin(Kernel::Fast8, b.batch, l).code == Code::State, "fault not blocked");
        check(p.load(0u, 0u, L).code == Code::State, "load while faulted accepted");
        check(p.recover().code == Code::Recovery, "recover dirty accepted (tag)");
        check(p.zeroize(0u).ok() && p.zeroize(1u).ok(), "zeroize tag");
        check(all_zero(p.record(0u), kHmnlRecBytes) &&
                  all_zero(p.record(1u), kHmnlRecBytes), "zeroization failed (dirty)");
        check(p.recover().ok(), "recover tag failed");
        *b.batch.err = 0u;
        load_slots(p, L, 2u);
    }

    // Recovery failure while in flight, then successful drain.
    s = p.begin(Kernel::D5, b.batch, l); // wrong layout -> Geometry, no flight
    check(s.code == Code::Geometry, "wrong layout accepted");
    s = p.begin(Kernel::Fast8, b.batch, l);
    check(s.ok(), "begin recover-inflight");
    check(p.recover().code == Code::Recovery, "recover in-flight accepted");
    check(p.in_flight(), "recover in-flight cleared flight");
    check(p.cancel(l.epoch).ok(), "cancel recover-inflight");
    o = p.complete(l.epoch, 0u);
    check(o.status.code == Code::Cancelled && !o.y_ready, "drain cancel failed");
    check(p.recover().ok(), "recover after clean drain failed");

    // Load rejected while faulted; zeroize wrong index; slot counts.
    p.close();
}

static void test_zeroization(Fix &fx) {
    g_ctx = "zeroization";
    const hml5::Loader &L = fx.loader;
    ABuf arena(2 * kHmnlRecBytes, 0xAA);
    u8 *raw = arena.p<u8>();
    {
        Planner p;
        Config c{0u, 2u, Layout::Hmnl, raw, 2 * kHmnlRecBytes};
        check(p.open(c).ok(), "zero open");
        check(p.bind(L, fx.key).ok(), "zero bind");
        check(p.load(0u, 0u, L).ok(), "zero load0");
        check(p.record(0u)[0] == 'H', "record not loaded");
        check(p.zeroize(0u).ok(), "zeroize slot0");
        check(p.slot_state(0u) == SlotState::Empty, "slot0 not Empty");
        check(all_zero(raw, kHmnlRecBytes), "zeroization failed (slot)");
        check(p.load(1u, 0u, L).ok(), "zero load1");
        p.close();
        check(!p.is_open(), "close left open");
        check(all_zero(raw, 2 * kHmnlRecBytes), "zeroization failed (close)");
        check(p.open(c).ok(), "reopen zero");
        check(p.bind(L, fx.key).ok(), "rebind zero");
        check(p.load(0u, 0u, L).ok(), "reload zero");
    }
    check(all_zero(raw, 2 * kHmnlRecBytes), "zeroization failed (destructor)");
}

static void test_bench(Fix &fx) {
    g_ctx = "bench";
    const hml5::Loader &L = fx.loader;
    const u32 cap = 8u;
    ABuf arena(cap * kHmnlRecBytes);
    Planner p;
    Config c{0u, cap, Layout::Hmnl, arena.p<u8>(), u64(cap) * kHmnlRecBytes};
    check(p.open(c).ok(), "bench open");
    check(p.bind(L, fx.key).ok(), "bench bind");
    load_slots(p, L, cap);
    HBatch b8(cap), b1(1u);

    const int iters8 = 20000;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    for (int i = 0; i < iters8; ++i) {
        Launch l;
        const Status s = p.begin(Kernel::Fast8, b8.batch, l);
        if (!s.ok()) {
            ok = false;
            break;
        }
        const Outcome o = p.complete(l.epoch, 0u);
        if (!o.status.ok() || !o.y_ready) {
            ok = false;
            break;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    check(ok, "bench hot S8 begin/complete failed");
    const double ns8 = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters8;

    const int iters1 = 50000;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters1; ++i) {
        Launch l;
        const Status s = p.begin(Kernel::Fast8, b1.batch, l);
        if (!s.ok()) {
            ok = false;
            break;
        }
        const Outcome o = p.complete(l.epoch, 0u);
        if (!o.status.ok() || !o.y_ready) {
            ok = false;
            break;
        }
    }
    t1 = std::chrono::steady_clock::now();
    check(ok, "bench hot S1 begin/complete failed");
    const double ns1 = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters1;

    const int deep_iters = 16;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < deep_iters; ++i)
        check(p.verify_slot(0u).ok(), "bench verify_slot failed");
    t1 = std::chrono::steady_clock::now();
    const double nsd = std::chrono::duration<double, std::nano>(t1 - t0).count() / deep_iters;

    const u64 hot8 = cost_model(Layout::Hmnl).hot_bytes(cap);
    const u64 hot1 = cost_model(Layout::Hmnl).hot_bytes(1u);
    const u64 deepb = u64(kHmnlHeaderBytes) + kBodyBytes + kNativeScaleBytes;
    std::printf("BENCH hot_begin_complete S=8 iters=%d ns_per_iter=%.1f bytes_per_iter=%llu\n",
                iters8, ns8, (unsigned long long)hot8);
    std::printf("BENCH hot_begin_complete S=1 iters=%d ns_per_iter=%.1f bytes_per_iter=%llu\n",
                iters1, ns1, (unsigned long long)hot1);
    std::printf("BENCH deep_verify_slot S=1 iters=%d ns_per_call=%.1f bytes_per_call=%llu\n",
                deep_iters, nsd, (unsigned long long)deepb);
    std::printf("BENCH deep_over_hot_bytes=%.1f deep_over_hot_ns=%.1f\n",
                double(deepb) / double(hot1), nsd / (ns1 > 0.0 ? ns1 : 1.0));
    p.close();
}

int main() {
    auto fx = make_fixture(3u, LayerKey{7u, 3u}, true);
    const u64 scratch_bytes = u64(fx->ne) * kNativeBytes;
    std::printf("INFO payload_bytes=%llu (limit 67108864)\n",
                (unsigned long long)scratch_bytes);
    check(scratch_bytes <= 64ull * 1024ull * 1024ull, "scratch generation exceeded 64 MiB");

    test_constants_and_costs();
    test_open_geometry();
    test_metadata_ownership_512();
    test_bind_negatives();
    test_header_only_payload();
    test_load_hmnl_d5(*fx);
    test_dispatch_geometry(*fx);
    test_d5_dispatch(*fx);
    test_cancel_recovery(*fx);
    test_zeroization(*fx);
    test_bench(*fx);

    long vmhwm_kib = 0;
    if (std::FILE *sf = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, sf)) {
            long v = 0;
            if (std::sscanf(line, "VmHWM: %ld kB", &v) == 1) vmhwm_kib = v;
        }
        std::fclose(sf);
    }
    std::printf("INFO vmhwm_kib=%ld (limit 665600)\n", vmhwm_kib);
    if (vmhwm_kib > 0) check(vmhwm_kib <= 650l * 1024l, "RSS exceeded 650 MiB");
    std::printf("RESULT: PASS checks=%ld failures=0\n", g_checks);
    return 0;
}
