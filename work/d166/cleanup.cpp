// Allocation/residue/cleanup/exception-unwind controls for d166.
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "common.hpp"
#include "host.hpp"
#include "funcs.inc"
#include "scrub.inc"

extern "C" void *__real__Znwm(size_t);
extern "C" void *__real__Znam(size_t);
extern "C" void __real__ZdlPv(void *);
extern "C" void __real__ZdlPvm(void *, size_t);
extern "C" void __real__ZdaPv(void *);
extern "C" void __real__ZdaPvm(void *, size_t);
extern "C" void __real_explicit_bzero(void *, size_t);

struct Block {
    void *p;
    size_t n;
};
static constexpr size_t kMaxBlocks = 8192;
static Block g_blocks[kMaxBlocks];
static size_t g_nblocks;
static unsigned long long g_new_calls;
static unsigned long long g_new_bytes;
static unsigned long long g_del_calls;
static unsigned long long g_bz_calls;
static unsigned long long g_bz_bytes;
struct FaultCtl {
    bool armed;
    size_t size;
    unsigned remaining;
    unsigned hits;
} g_fault{};
static bool g_check_zero_free;
static size_t g_check_free_size;
static unsigned long long g_free_checked;
static unsigned long long g_free_nonzero;

static void track_add(void *p, size_t n) {
    CHECK(g_nblocks < kMaxBlocks);
    g_blocks[g_nblocks++] = {p, n};
}
static size_t track_del(void *p) {
    for (size_t i = 0; i < g_nblocks; ++i) {
        if (g_blocks[i].p == p) {
            size_t n = g_blocks[i].n;
            g_blocks[i] = g_blocks[--g_nblocks];
            return n;
        }
    }
    return 0;
}
static void reset_stats() {
    g_new_calls = g_new_bytes = g_del_calls = g_bz_calls = g_bz_bytes = 0;
    g_free_checked = g_free_nonzero = 0;
}

extern "C" void *__wrap__Znwm(size_t n) {
    ++g_new_calls;
    g_new_bytes += n;
    if (g_fault.armed && g_fault.remaining && n == g_fault.size) {
        --g_fault.remaining;
        ++g_fault.hits;
        throw std::bad_alloc();
    }
    void *p = __real__Znwm(n);
    track_add(p, n);
    return p;
}
extern "C" void *__wrap__Znam(size_t n) {
    ++g_new_calls;
    g_new_bytes += n;
    void *p = __real__Znam(n);
    track_add(p, n);
    return p;
}
static void check_freed(void *p, size_t n) {
    if (!g_check_zero_free || n != g_check_free_size || !p) return;
    ++g_free_checked;
    const unsigned char *b = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; ++i)
        if (b[i]) {
            ++g_free_nonzero;
            break;
        }
}
extern "C" void __wrap__ZdlPv(void *p) {
    ++g_del_calls;
    size_t n = track_del(p);
    check_freed(p, n);
    __real__ZdlPv(p);
}
extern "C" void __wrap__ZdlPvm(void *p, size_t n) {
    ++g_del_calls;
    size_t tracked = track_del(p);
    check_freed(p, tracked ? tracked : n);
    __real__ZdlPvm(p, n);
}
extern "C" void __wrap__ZdaPv(void *p) {
    ++g_del_calls;
    track_del(p);
    __real__ZdaPv(p);
}
extern "C" void __wrap__ZdaPvm(void *p, size_t n) {
    ++g_del_calls;
    track_del(p);
    __real__ZdaPvm(p, n);
}
extern "C" void __wrap_explicit_bzero(void *p, size_t n) {
    ++g_bz_calls;
    g_bz_bytes += n;
    __real_explicit_bzero(p, n);
}

static bool is_match_key(uint64_t k) {
    const uint32_t hi = uint32_t(k >> 32);
    const uint32_t lo = uint32_t(k);
    return hi == 0x407fffffu && (lo & 1u) == 0u && lo >= 2u && lo <= 6144u;
}
struct Scan {
    unsigned long long blocks = 0;
    unsigned long long matches = 0;
    unsigned long long blocks_with = 0;
    unsigned long long size57344_matches = 0;
    unsigned long long total_bytes = 0;
};
static Scan scan_live() {
    Scan s;
    for (size_t bi = 0; bi < g_nblocks; ++bi) {
        const auto &b = g_blocks[bi];
        ++s.blocks;
        s.total_bytes += b.n;
        const auto *buf = static_cast<const unsigned char *>(b.p);
        unsigned long long m = 0;
        for (size_t off = 0; off + sizeof(uint64_t) <= b.n; off += sizeof(uint64_t)) {
            uint64_t k = 0;
            std::memcpy(&k, buf + off, sizeof(k));
            m += is_match_key(k);
        }
        s.matches += m;
        if (m) {
            ++s.blocks_with;
            if (b.n == 57344u) s.size57344_matches += m;
        }
    }
    return s;
}
static void print_scan(const char *label, const Scan &s) {
    std::printf("%s live_blocks=%llu live_bytes=%llu matches=%llu blocks_with=%llu "
                "size57344_matches=%llu\n",
                label, s.blocks, s.total_bytes, s.matches, s.blocks_with,
                s.size57344_matches);
}

static void fill_flat(std::vector<U> &ids, std::vector<float> &vals, U rows, U k) {
    const size_t n = size_t(3u) * rows * k;
    ids.resize(n);
    vals.assign(n, 1.0f);
    for (size_t i = 0; i < n; ++i) ids[i] = U(i + 1u);
}
static void fill_flat_subnormal_row1(std::vector<U> &ids, std::vector<float> &vals, U rows,
                                     U k) {
    const size_t n = size_t(3u) * rows * k;
    ids.resize(n);
    vals.assign(n, 1.0f);
    for (size_t i = 0; i < n; ++i) ids[i] = U(i + 1u);
    const U r = 1u;
    for (U rank = 0; rank < 3u; ++rank) {
        const size_t base = size_t(rank) * rows * k + size_t(r) * k;
        for (U i = 0; i < k; ++i) vals[base + i] = val(0x00000001u);
    }
}
static void fill_flat_highid(std::vector<U> &ids, std::vector<float> &vals, U k) {
    fill_flat(ids, vals, 1u, k);
    ids[size_t(1u) * k + 5u] = 0x80000001u;
}

static void call_merge(const char *which, const U *ids, const float *vals, U rows, U k, U w,
                       bool ordered, U *oi, float *ov) {
    if (!std::strcmp(which, "base"))
        base_ref::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else if (!std::strcmp(which, "y16"))
        y16::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else if (!std::strcmp(which, "d166"))
        d166::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else if (!std::strcmp(which, "mut_throw_after_keys"))
        mut_throw_after_keys::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else if (!std::strcmp(which, "mut_no_tls_wipe"))
        mut_no_tls_wipe::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else if (!std::strcmp(which, "mut_no_fast_wipe"))
        mut_no_fast_wipe::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else if (!std::strcmp(which, "mut_no_fb_wipe"))
        mut_no_fb_wipe::dspine2_merge_topk(ids, vals, rows, k, w, oi, ov, ordered);
    else {
        std::fprintf(stderr, "unknown function %s\n", which);
        std::exit(2);
    }
}
static void run_merge(const char *which, const std::vector<U> &ids,
                      const std::vector<float> &vals, U rows, U k, U w, bool ordered) {
    std::vector<U> oi(size_t(rows) * w, 0xdeadbeefu);
    std::vector<float> ov(size_t(rows) * w, -1.0f);
    call_merge(which, ids.data(), vals.data(), rows, k, w, ordered, oi.data(), ov.data());
}

static int mode_d166_clean() {
    std::vector<U> ids;
    std::vector<float> vals;
    fill_flat(ids, vals, 1u, 1024u);
    std::vector<U> out_ids(2u * 1024u, 0xdeadbeefu);
    std::vector<float> out_vals(2u * 1024u, -1.0f);
    // 1. Fast unordered success: no heap allocation, explicit bounded stack wipe.
    reset_stats();
    call_merge("d166", ids.data(), vals.data(), 1u, 1024u, 1024u, false, out_ids.data(),
               out_vals.data());
    std::printf("d166_fast alloc_calls=%llu alloc_bytes=%llu bz_calls=%llu bz_bytes=%llu\n",
                g_new_calls, g_new_bytes, g_bz_calls, g_bz_bytes);
    CHECK(g_new_calls == 0 && g_new_bytes == 0);
    CHECK(g_bz_calls == 1 && g_bz_bytes == 57344u);
    Scan s = scan_live();
    print_scan("d166_fast", s);
    CHECK(s.matches == 0);
    // 2. Ordered generic path: allocates V-style TLS scratch once, wipes full capacity.
    reset_stats();
    call_merge("d166", ids.data(), vals.data(), 1u, 16u, 16u, true, out_ids.data(),
               out_vals.data());
    std::printf("d166_ordered1 alloc_calls=%llu alloc_bytes=%llu bz_calls=%llu bz_bytes=%llu\n",
                g_new_calls, g_new_bytes, g_bz_calls, g_bz_bytes);
    CHECK(g_new_bytes == 65536u);
    CHECK(g_bz_calls == 2 && g_bz_bytes == 512u);
    s = scan_live();
    print_scan("d166_ordered1", s);
    CHECK(s.matches == 0);
    reset_stats();
    call_merge("d166", ids.data(), vals.data(), 1u, 16u, 16u, true, out_ids.data(),
               out_vals.data());
    std::printf("d166_ordered2 alloc_calls=%llu alloc_bytes=%llu bz_calls=%llu bz_bytes=%llu\n",
                g_new_calls, g_new_bytes, g_bz_calls, g_bz_bytes);
    CHECK(g_new_bytes == 0 && g_bz_calls == 2 && g_bz_bytes == 512u);
    s = scan_live();
    CHECK(s.matches == 0);
    // 2b. Ordered wide radix path exercises keys/keep/tmp/bnd high-water wipes.
    reset_stats();
    call_merge("d166", ids.data(), vals.data(), 1u, 1024u, 1024u, true, out_ids.data(),
               out_vals.data());
    std::printf("d166_ordered_radix alloc_bytes=%llu bz_calls=%llu bz_bytes=%llu\n",
                g_new_bytes, g_bz_calls, g_bz_bytes);
    CHECK(g_new_bytes == 0 && g_bz_calls == 4 && g_bz_bytes == 65536u);
    s = scan_live();
    print_scan("d166_ordered_radix", s);
    CHECK(s.matches == 0);
    // 3. Unordered exceptional fallback (subnormal row1): fast early return then generic.
    std::vector<U> ids2;
    std::vector<float> vals2;
    fill_flat_subnormal_row1(ids2, vals2, 2u, 1024u);
    reset_stats();
    call_merge("d166", ids2.data(), vals2.data(), 2u, 1024u, 1024u, false, out_ids.data(),
               out_vals.data());
    std::printf("d166_fallback alloc_bytes=%llu bz_calls=%llu bz_bytes=%llu\n", g_new_bytes,
                g_bz_calls, g_bz_bytes);
    CHECK(g_bz_calls == 4 && g_bz_bytes == 57344u + 57344u);
    s = scan_live();
    print_scan("d166_fallback", s);
    CHECK(s.matches == 0);
    // 4. High-ID fallback including local fb vector wipe on free.
    std::vector<U> ids_hi = ids;
    std::vector<float> vals_hi = vals;
    ids_hi[size_t(1u) * 1024u + 5u] = 0x80000001u;
    reset_stats();
    g_check_zero_free = true;
    g_check_free_size = 24576u; // 3072 Entry * 8 B
    call_merge("d166", ids_hi.data(), vals_hi.data(), 1u, 1024u, 1024u, false,
               out_ids.data(), out_vals.data());
    g_check_zero_free = false;
    std::printf("d166_highid free_checked=%llu free_nonzero=%llu bz_bytes=%llu\n",
                g_free_checked, g_free_nonzero, g_bz_bytes);
    CHECK(g_free_checked >= 1 && g_free_nonzero == 0);
    s = scan_live();
    print_scan("d166_highid", s);
    CHECK(s.matches == 0);
    // 5. Actual V scrub_host_staging after fallback.
    Engine e;
    e.dspine2_rank_ids.resize(3u * 2u * 1024u);
    e.dspine2_rank_vals.assign(3u * 2u * 1024u, 1.0f);
    for (size_t i = 0; i < e.dspine2_rank_ids.size(); ++i)
        e.dspine2_rank_ids[i] = U(i + 1u);
    for (U rank = 0; rank < 3u; ++rank) {
        const size_t base = size_t(rank) * 2u * 1024u + 1u * 1024u;
        for (U i = 0; i < 1024u; ++i) e.dspine2_rank_vals[base + i] = val(0x00000001u);
    }
    d166::dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), 2u, 1024u,
                             1024u, out_ids.data(), out_vals.data(), false);
    s = scan_live();
    print_scan("d166_engine_pre_scrub", s);
    CHECK(s.matches == 0);
    reset_stats();
    scrub_host_staging(e, true);
    std::printf("d166_engine_scrub bz_bytes=%llu\n", g_bz_bytes);
    CHECK(g_bz_bytes == 49156u); // rank_ids+rank_vals full capacity plus spec_drafts[1]
    CHECK(std::all_of(e.dspine2_rank_ids.begin(), e.dspine2_rank_ids.end(),
                      [](U x) { return x == 0u; }));
    CHECK(std::all_of(e.dspine2_rank_vals.begin(), e.dspine2_rank_vals.end(),
                      [](float x) { return raw(x) == 0u; }));
    s = scan_live();
    print_scan("d166_engine_post_scrub", s);
    CHECK(s.matches == 0);
    // 5b. Worker-thread merge succeeded/returned; another thread revokes while the
    // worker is still alive so its TLS vectors remain allocated and inspectable.
    for (size_t i = 0; i < e.dspine2_rank_ids.size(); ++i) e.dspine2_rank_ids[i] = U(i + 1u);
    for (size_t i = 0; i < e.dspine2_rank_vals.size(); ++i) e.dspine2_rank_vals[i] = 1.0f;
    for (U rank = 0; rank < 3u; ++rank) {
        const size_t base = size_t(rank) * 2u * 1024u + 1u * 1024u;
        for (U i = 0; i < 1024u; ++i) e.dspine2_rank_vals[base + i] = val(0x00000001u);
    }
    std::mutex mu;
    std::condition_variable cv;
    int stage = 0;
    std::thread worker([&] {
        d166::dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), 2u,
                                 1024u, 1024u, out_ids.data(), out_vals.data(), false);
        std::unique_lock lock(mu);
        stage = 1;
        cv.notify_all();
        cv.wait(lock, [&] { return stage == 2; });
    });
    {
        std::unique_lock lock(mu);
        cv.wait(lock, [&] { return stage == 1; });
    }
    s = scan_live();
    print_scan("d166_worker_pre_scrub", s);
    CHECK(s.matches == 0);
    reset_stats();
    scrub_host_staging(e, true);
    CHECK(g_bz_bytes == 49156u);
    CHECK(std::all_of(e.dspine2_rank_ids.begin(), e.dspine2_rank_ids.end(),
                      [](U x) { return x == 0u; }));
    CHECK(std::all_of(e.dspine2_rank_vals.begin(), e.dspine2_rank_vals.end(),
                      [](float x) { return raw(x) == 0u; }));
    s = scan_live();
    print_scan("d166_worker_post_scrub", s);
    CHECK(s.matches == 0);
    {
        std::lock_guard lock(mu);
        stage = 2;
    }
    cv.notify_all();
    worker.join();
    // 6. Injected allocation failure during generic reserve unwinds with wipe.
    reset_stats();
    g_fault = {true, 16384u, 1u, 0u};
    bool caught = false;
    try {
        call_merge("d166", ids.data(), vals.data(), 1u, 2048u, 2048u, true, out_ids.data(),
                   out_vals.data());
    } catch (const std::bad_alloc &) {
        caught = true;
    }
    g_fault.armed = false;
    std::printf("d166_fault_reserve caught=%d hits=%u bz_calls=%llu bz_bytes=%llu\n", int(caught),
                g_fault.hits, g_bz_calls, g_bz_bytes);
    CHECK(caught && g_fault.hits == 1);
    s = scan_live();
    print_scan("d166_fault_reserve", s);
    CHECK(s.matches == 0);
    // 7. Populated keys unwind via injected throw mutant (same guards as d166).
    reset_stats();
    caught = false;
    try {
        call_merge("mut_throw_after_keys", ids.data(), vals.data(), 1u, 1024u, 1024u, true,
                   out_ids.data(), out_vals.data());
    } catch (const std::bad_alloc &) {
        caught = true;
    }
    std::printf("d166_throw_keys caught=%d bz_calls=%llu bz_bytes=%llu\n", int(caught),
                g_bz_calls, g_bz_bytes);
    CHECK(caught);
    CHECK(g_bz_calls == 1 && g_bz_bytes == 24576u);
    s = scan_live();
    print_scan("d166_throw_keys", s);
    CHECK(s.matches == 0);
    std::printf("d166 clean checks PASS\n");
    return 0;
}

static int mode_mut_no_tls() {
    std::vector<U> ids;
    std::vector<float> vals;
    fill_flat(ids, vals, 1u, 1024u);
    reset_stats();
    run_merge("mut_no_tls_wipe", ids, vals, 1u, 1024u, 1024u, true);
    Scan s = scan_live();
    std::printf("mut_no_tls bz_bytes=%llu matches=%llu blocks_with=%llu\n", g_bz_bytes,
                s.matches, s.blocks_with);
    CHECK(s.matches > 0 && s.blocks_with > 0);
    std::printf("mut_no_tls residue detected (control)\n");
    return 0;
}

static int mode_mut_no_fast() {
    std::vector<U> ids;
    std::vector<float> vals;
    fill_flat(ids, vals, 1u, 1024u);
    reset_stats();
    run_merge("mut_no_fast_wipe", ids, vals, 1u, 1024u, 1024u, false);
    std::printf("mut_no_fast bz_calls=%llu bz_bytes=%llu alloc_bytes=%llu\n", g_bz_calls,
                g_bz_bytes, g_new_bytes);
    CHECK(g_bz_calls == 0 && g_bz_bytes == 0);
    std::printf("mut_no_fast missing wipe detected (control)\n");
    return 0;
}

static int mode_mut_no_fb() {
    std::vector<U> ids;
    std::vector<float> vals;
    fill_flat_highid(ids, vals, 1024u);
    reset_stats();
    g_check_zero_free = true;
    g_check_free_size = 24576u;
    run_merge("mut_no_fb_wipe", ids, vals, 1u, 1024u, 1024u, false);
    g_check_zero_free = false;
    std::printf("mut_no_fb free_checked=%llu free_nonzero=%llu\n", g_free_checked,
                g_free_nonzero);
    CHECK(g_free_checked >= 1 && g_free_nonzero > 0);
    std::printf("mut_no_fb freed selection entries detected (control)\n");
    return 0;
}

static int mode_y16_residue() {
    Engine e;
    e.dspine2_rank_ids.resize(3072);
    e.dspine2_rank_vals.assign(3072, 1.0f);
    for (size_t i = 0; i < e.dspine2_rank_ids.size(); ++i)
        e.dspine2_rank_ids[i] = U(i + 1u);
    std::vector<U> oi(2u * 1024u + 16u, 0xdeadbeefu);
    std::vector<float> ov(2u * 1024u + 16u, -1.0f);
    reset_stats();
    y16::dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), 1u, 16u,
                            16u, oi.data(), ov.data(), true);
    y16::dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), 1u, 1024u,
                            1024u, oi.data(), ov.data(), false);
    std::printf("y16_residue alloc_bytes=%llu bz_bytes=%llu\n", g_new_bytes, g_bz_bytes);
    CHECK(g_new_bytes == 65536u + 57344u);
    scrub_host_staging(e, true);
    CHECK(std::all_of(e.dspine2_rank_ids.begin(), e.dspine2_rank_ids.end(),
                      [](U x) { return x == 0u; }));
    CHECK(std::all_of(e.dspine2_rank_vals.begin(), e.dspine2_rank_vals.end(),
                      [](float x) { return raw(x) == 0u; }));
    Scan s = scan_live();
    print_scan("y16_residue_after_scrub", s);
    CHECK(s.matches > 0 && s.size57344_matches == 7168u);
    std::printf("y16 new TLS residue detected after actual scrub (control)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <d166|mut_no_tls|mut_no_fast|mut_no_fb|y16>\n",
                     argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    if (!std::strcmp(mode, "d166")) return mode_d166_clean();
    if (!std::strcmp(mode, "mut_no_tls")) return mode_mut_no_tls();
    if (!std::strcmp(mode, "mut_no_fast")) return mode_mut_no_fast();
    if (!std::strcmp(mode, "mut_no_fb")) return mode_mut_no_fb();
    if (!std::strcmp(mode, "y16")) return mode_y16_residue();
    std::fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
}
