// mc13 harness: instruments the REAL V Engram gather (unmodified or patched)
// against a bounded in-memory fake storage device. No real I/O of any kind.
//
// The only thing replaced is the io_uring syscall boundary: <sys/syscall.h>'s
// syscall() is renamed to hm_fake_syscall() for the duration of the include of
// engram_io.cpp, so every other line of the file under test is the shipped code.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <poll.h>
#include <linux/io_uring.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_set>
#include <vector>

static long hm_fake_syscall(long nr, ...);
#define syscall hm_fake_syscall
#include HM_ARM_SOURCE
#undef syscall

// D302 allocation counters (counts every global new/delete inside the timed call)
static bool g_count_alloc = false;
static uint64_t g_alloc_count = 0, g_alloc_bytes = 0, g_free_count = 0;
void *operator new(std::size_t n) {
    if (g_count_alloc) { ++g_alloc_count; g_alloc_bytes += n; }
    void *p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void *operator new[](std::size_t n) { return operator new(n); }
void operator delete(void *p) noexcept { if (g_count_alloc) ++g_free_count; std::free(p); }
void operator delete[](void *p) noexcept { if (g_count_alloc) ++g_free_count; std::free(p); }
void operator delete(void *p, std::size_t) noexcept { if (g_count_alloc) ++g_free_count; std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { if (g_count_alloc) ++g_free_count; std::free(p); }

// ---------------------------------------------------------------- utilities
static uint64_t real_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

static uint64_t g_seed = 0x1234ABCDULL;
static uint64_t rnd64() {
    uint64_t z = (g_seed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// ------------------------------------------------------------- sha256
struct Sha256 {
    uint32_t s[8];
    uint64_t len = 0;
    uint8_t buf[64];
    size_t fill = 0;
    Sha256() {
        static const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                       0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        std::memcpy(s, iv, sizeof(iv));
    }
    static uint32_t rr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t *p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[i*4]) << 24) | (uint32_t(p[i*4+1]) << 16) |
                   (uint32_t(p[i*4+2]) << 8) | uint32_t(p[i*4+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t a = w[i-15], b = w[i-2];
            uint32_t s0 = rr(a,7) ^ rr(a,18) ^ (a >> 3);
            uint32_t s1 = rr(b,17) ^ rr(b,19) ^ (b >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=s[0],b=s[1],c=s[2],d=s[3],e=s[4],f=s[5],g=s[6],h=s[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rr(e,6) ^ rr(e,11) ^ rr(e,25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rr(a,2) ^ rr(a,13) ^ rr(a,22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
    }
    void update(const void *data, size_t n) {
        const uint8_t *p = static_cast<const uint8_t *>(data);
        len += n;
        while (n) {
            size_t take = 64 - fill;
            if (take > n) take = n;
            std::memcpy(buf + fill, p, take);
            fill += take; p += take; n -= take;
            if (fill == 64) { block(buf); fill = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t z = 0;
        while (fill != 56) update(&z, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = uint8_t(bits >> (56 - 8 * i));
        update(be, 8);
        static const char *d = "0123456789abcdef";
        std::string out;
        for (int i = 0; i < 8; ++i)
            for (int j = 3; j >= 0; --j) {
                uint8_t byte = uint8_t(s[i] >> (8 * j));
                out.push_back(d[byte >> 4]);
                out.push_back(d[byte & 15]);
            }
        return out;
    }
};

static std::string sha256_of(const void *p, size_t n) {
    Sha256 h;
    h.update(p, n);
    return h.hex();
}

// ------------------------------------------------------- fake storage device
// Bounded, deterministic, in-memory. Content of row R is a pure function of R,
// so the harness can independently predict every scattered byte.
static void row_content(uint64_t row, uint8_t *slot) {
    // 256 weight bytes: 16-byte head and 16-byte tail carry row identity.
    // 8 scale bytes carry row identity. 8 pad bytes stay zero.
    const uint64_t h0 = mix64(row * 0x9e3779b97f4a7c15ULL + 0x1111ULL);
    const uint64_t h1 = mix64(row * 0xbf58476d1ce4e5b9ULL + 0x2222ULL);
    const uint64_t h2 = mix64(row * 0x94d049bb133111ebULL + 0x3333ULL);
    const uint64_t h3 = mix64(row * 0x2545f4914f6cdd1dULL + 0x4444ULL);
    std::memset(slot, 0, HM_ENGRAM_ROW_SLOT_BYTES);
    std::memcpy(slot + 0, &h0, 8);
    std::memcpy(slot + 8, &h1, 8);
    std::memcpy(slot + 240, &h2, 8);
    std::memcpy(slot + 248, &h3, 8);
    std::memcpy(slot + HM_ENGRAM_WEIGHT_BYTES, &h1, 8);
}

enum FaultKind { FAULT_NONE = 0, FAULT_SHORT, FAULT_ERR, FAULT_BADPAD };
enum SubmitFault { SUBMIT_FAULT_NONE = 0, SUBMIT_FAULT_EIO, SUBMIT_FAULT_EINTR,
                   SUBMIT_FAULT_PARTIAL };

struct PendingRead {
    uint64_t off;
    uint64_t addr;
    uint32_t len;
    uint64_t user_data;
    uint64_t ctime;
    uint64_t seq;
};

struct Device {
    // ring memory
    std::vector<struct io_uring_sqe> sqes;
    std::vector<unsigned> sq_array;
    std::vector<struct io_uring_cqe> cqes;
    unsigned sq_head_v = 0, sq_tail_v = 0, sq_mask_v = 0, sq_flags_v = 0;
    unsigned cq_head_v = 0, cq_tail_v = 0, cq_mask_v = 0;
    unsigned sq_entries_v = 256, cq_entries_v = 512;

    // model
    uint64_t latency_ns = 0;
    std::vector<PendingRead> pending;
    uint64_t seq = 0;

    // faults
    FaultKind fault = FAULT_NONE;
    uint64_t fault_nth = 0;

    // submit failure injection
    SubmitFault submit_fault = SUBMIT_FAULT_NONE;
    int submit_fault_where = 0;   // 1 = first submit call, 2 = last (expected)
    uint32_t submit_partial_count = 0;
    uint64_t expected_submissions = 0;
    uint64_t submit_calls = 0;

    // counters
    uint64_t submissions = 0;
    uint64_t submitted_bytes = 0;
    uint64_t completions = 0;
    uint64_t dev_ns = 0;
    uint64_t fill_ns = 0;
    uint64_t wait_calls = 0;
    std::vector<uint64_t> offsets;   // submitted byte offsets, in submit order
    std::vector<uint32_t> lens;

    // clocks
    uint64_t vnow = 0;
    uint64_t last_real = 0;
    uint64_t t_enter = 0;
    uint64_t first_submit_rel = 0;
    bool saw_submit = false;

    void reset_counters() {
        submissions = submitted_bytes = completions = dev_ns = fill_ns = 0;
        wait_calls = 0;
        offsets.clear();
        lens.clear();
        pending.clear();
        if (offsets.capacity() < 80000) offsets.reserve(80000);
        if (lens.capacity() < 80000) lens.reserve(80000);
        if (pending.capacity() < 512) pending.reserve(512);
        seq = 0;
        submit_calls = 0;
        sq_head_v = sq_tail_v = cq_head_v = cq_tail_v = 0;
        vnow = 0;
        last_real = 0;
        saw_submit = false;
        first_submit_rel = 0;
    }
    void sync_vclock() {
        uint64_t now = real_ns();
        if (last_real != 0) vnow += (now - last_real);
        last_real = now;
    }
    void begin(uint64_t enter) { t_enter = enter; last_real = 0; vnow = 0; sync_vclock(); }
};

static Device g_dev;

static void fill_page(uint8_t *page, uint64_t block, bool bad_pad) {
    const uint64_t base = block * HM_ENGRAM_ROWS_PER_BLOCK;
    for (uint32_t r = 0; r < HM_ENGRAM_ROWS_PER_BLOCK; ++r) {
        row_content(base + r, page + r * HM_ENGRAM_ROW_SLOT_BYTES);
    }
    std::memset(page + HM_ENGRAM_ROWS_PER_BLOCK * HM_ENGRAM_ROW_SLOT_BYTES, 0,
                HM_ENGRAM_TRAILING_PAD_BYTES);
    if (bad_pad) {
        page[HM_ENGRAM_ROWS_PER_BLOCK * HM_ENGRAM_ROW_SLOT_BYTES] = 0xA5;
    }
}

static long hm_fake_syscall(long nr, ...) {
    if (nr != __NR_io_uring_enter) {
        errno = ENOSYS;
        return -1;
    }
    const uint64_t t0 = real_ns();
    va_list ap;
    va_start(ap, nr);
    int fd = va_arg(ap, int);
    unsigned to_submit = va_arg(ap, unsigned);
    unsigned min_complete = va_arg(ap, unsigned);
    unsigned flags = va_arg(ap, unsigned);
    const void *arg = va_arg(ap, const void *);
    size_t argsz = va_arg(ap, size_t);
    va_end(ap);
    (void)fd; (void)flags; (void)arg; (void)argsz;

    Device &d = g_dev;
    d.sync_vclock();
    long ret = 0;

    if (to_submit > 0) {
        ++d.submit_calls;
        const bool fault_here =
            d.submit_fault != SUBMIT_FAULT_NONE &&
            (d.submit_fault_where == 1 ||
             (d.submit_fault_where == 2 && d.expected_submissions != 0 &&
              d.submissions + to_submit >= d.expected_submissions));
        if (!d.saw_submit) {
            d.saw_submit = true;
            d.first_submit_rel = real_ns() - d.t_enter;
        }
        if (fault_here && d.submit_fault == SUBMIT_FAULT_EIO) {
            d.submit_fault = SUBMIT_FAULT_NONE;
            errno = EIO;
            d.last_real = real_ns();
            return -1;
        }
        if (fault_here && d.submit_fault == SUBMIT_FAULT_EINTR) {
            d.submit_fault = SUBMIT_FAULT_NONE;
            errno = EINTR;
            d.last_real = real_ns();
            return -1;
        }
        unsigned want = to_submit;
        if (fault_here && d.submit_fault == SUBMIT_FAULT_PARTIAL) {
            d.submit_fault = SUBMIT_FAULT_NONE;
            want = std::min<unsigned>(to_submit, d.submit_partial_count);
        }
        unsigned consumed = 0;
        while (consumed < want && d.sq_head_v != d.sq_tail_v) {
            const unsigned slot = d.sq_array[d.sq_head_v & d.sq_mask_v];
            const struct io_uring_sqe &sqe = d.sqes[slot];
            PendingRead pr;
            pr.off = sqe.off;
            pr.addr = sqe.addr;
            pr.len = sqe.len;
            pr.user_data = sqe.user_data;
            pr.seq = d.seq++;
            pr.ctime = d.vnow + d.latency_ns;
            d.pending.push_back(pr);
            d.offsets.push_back(sqe.off);
            d.lens.push_back(sqe.len);
            d.submitted_bytes += sqe.len;
            ++d.submissions;
            ++consumed;
            ++d.sq_head_v;
        }
        ret = static_cast<long>(consumed);
    }

    if (min_complete > 0) {
        ++d.wait_calls;
        auto post_ready = [&]() {
            size_t i = 0;
            while (i < d.pending.size()) {
                if (d.pending[i].ctime <= d.vnow) {
                    const PendingRead pr = d.pending[i];
                    d.pending.erase(d.pending.begin() + static_cast<long>(i));
                    const uint64_t f0 = real_ns();
                    const uint64_t block = pr.off / HM_ENGRAM_BLOCK_BYTES;
                    uint8_t *page = reinterpret_cast<uint8_t *>(pr.addr);
                    int32_t res = static_cast<int32_t>(pr.len);
                    if (d.fault != FAULT_NONE && pr.seq == d.fault_nth) {
                        if (d.fault == FAULT_SHORT) {
                            fill_page(page, block, false);
                            res = static_cast<int32_t>(pr.len / 2);
                        } else if (d.fault == FAULT_ERR) {
                            res = -EIO;
                        } else {
                            fill_page(page, block, true);
                        }
                    } else {
                        fill_page(page, block, false);
                    }
                    d.fill_ns += real_ns() - f0;
                    struct io_uring_cqe &cqe = d.cqes[d.cq_tail_v & d.cq_mask_v];
                    cqe.user_data = pr.user_data;
                    cqe.res = res;
                    cqe.flags = 0;
                    ++d.cq_tail_v;
                    ++d.completions;
                } else {
                    ++i;
                }
            }
        };
        post_ready();
        if (d.cq_tail_v == d.cq_head_v && !d.pending.empty()) {
            uint64_t soonest = UINT64_MAX;
            for (const PendingRead &pr : d.pending) soonest = std::min(soonest, pr.ctime);
            d.vnow = soonest;
            post_ready();
        }
    }

    d.dev_ns += real_ns() - t0;
    d.last_real = real_ns();  // device time must not advance the virtual clock
    return ret;
}

// ------------------------------------------------------------------ fixtures
struct Fixture {
    std::string name;
    uint32_t token_count = 512;
    uint32_t chunk_rows = 256;
    std::vector<uint64_t> rows;   // token_count * 8
};

static const uint64_t kBlocks = 8533480ULL;   // mc8 rank-1 layer-0 block space
static const uint64_t kRowLimit = kBlocks * HM_ENGRAM_ROWS_PER_BLOCK;

static Fixture make_uniform(const char *name, uint32_t tokens, uint64_t seed) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    g_seed = seed;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (auto &r : f.rows) r = rnd64() % kRowLimit;
    return f;
}

/* Rows drawn from a narrow window, so the same rows and the same 4 KiB
 * blocks recur across chunk boundaries. This is the adversarial duplicate case
 * that decides whether cross-chunk dedupe is worth its cost. */
static Fixture make_window(const char *name, uint32_t tokens, uint64_t start,
                           uint64_t count, uint64_t seed) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    g_seed = seed;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (auto &r : f.rows) r = start + (rnd64() % count);
    return f;
}

static Fixture make_boundary(const char *name, uint32_t tokens, uint64_t seed) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    g_seed = seed;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (size_t i = 0; i < f.rows.size(); ++i) {
        const uint64_t block = rnd64() % 4096ULL;
        // extreme rows of a block, plus a shared block straddling chunk edges
        f.rows[i] = block * HM_ENGRAM_ROWS_PER_BLOCK + ((i & 1) ? 14u : 0u);
    }
    return f;
}

static Fixture make_all_same(const char *name, uint32_t tokens, uint64_t row) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    f.rows.assign(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK, row);
    return f;
}

/* Small block set reused across chunks with duplicate rows and colliding
 * blocks; exercises cache hits and same-block/row duplicates in different
 * chunks. */
static Fixture make_collide(const char *name, uint32_t tokens) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    static const uint64_t blocks[16] = {17, 23, 31, 41, 43, 53, 59, 61,
                                        67, 71, 73, 79, 83, 89, 97, 101};
    for (size_t i = 0; i < f.rows.size(); ++i) {
        const uint64_t b = blocks[(i * 5u + (i / 64u)) % 16u];
        const uint32_t slot = static_cast<uint32_t>((i * 7u + (i / 128u)) % 15u);
        f.rows[i] = b * HM_ENGRAM_ROWS_PER_BLOCK + slot;
    }
    return f;
}

/* 1024 blocks first read in chunk 0, then new rows per block in every later
 * chunk: forces promoted-page retirement across its bounded slot capacity. */
static Fixture make_capcross(const char *name, uint32_t tokens) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (size_t i = 0; i < f.rows.size(); ++i) {
        const uint64_t c = i / 2048u;
        const uint32_t pos = static_cast<uint32_t>(i % 2048u);
        const uint64_t b = pos % 1024u;
        const uint32_t slot =
            static_cast<uint32_t>((c + (pos >= 1024u ? 1u : 0u)) %
                                  HM_ENGRAM_ROWS_PER_BLOCK);
        f.rows[i] = b * HM_ENGRAM_ROWS_PER_BLOCK + slot;
    }
    return f;
}

/* Dense chunks spanning 4096 distinct blocks (more than the fixed retention
 * cap), so eviction happens and later chunks collide on evicted blocks. */
static Fixture make_evict(const char *name, uint32_t tokens) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (size_t i = 0; i < f.rows.size(); ++i) {
        const uint64_t c = i / 2048u;
        const uint32_t pos = static_cast<uint32_t>(i % 2048u);
        const uint64_t b = (c * 512u + (pos % 1024u)) % 4096u;
        const uint32_t slot =
            static_cast<uint32_t>((pos % HM_ENGRAM_ROWS_PER_BLOCK) +
                                  (pos / 1024u) + c) %
            HM_ENGRAM_ROWS_PER_BLOCK;
        f.rows[i] = b * HM_ENGRAM_ROWS_PER_BLOCK + slot;
    }
    return f;
}

/* Far-reuse cross-chunk alias: 32 chunks, rows repeat every 8 chunks in a
 * 4096-block window with fresh rows inside each chunk. */
static Fixture make_faralias(const char *name, uint32_t tokens) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (size_t i = 0; i < f.rows.size(); ++i) {
        const uint64_t tok = i / 8u;
        const uint64_t chunk = tok / 256u;
        const uint64_t phase = (tok % 256u) * 8u + (i % 8u);
        const uint64_t blk = (phase * 7u + (chunk % 8u) * 521u) % 4096u;
        f.rows[i] = blk * HM_ENGRAM_ROWS_PER_BLOCK + (phase % 15u);
    }
    return f;
}

// ------------------------------------------------------------------- harness
struct CaseCfg {
    std::string name;
    const Fixture *fx = nullptr;
    bool use_row_sink = true;      // true: hm_engram_row_t sink, false: flat
    bool tier1 = false;
    uint32_t tier1_cap = 4096;
    std::vector<uint64_t> tier1_seed_rows;   // pre-populated hot rows
    bool tier0 = false;
    uint64_t tier0_start = 0, tier0_count = 0;
    bool reader_null = false;
    bool poison = false;
    bool cancel_before = false;
    int cancel_at_chunk = -1;      // on_chunk returns nonzero at this publish ordinal
    FaultKind fault = FAULT_NONE;
    uint64_t fault_nth = 0;
    uint64_t timeout_ns = 0;
    bool bad_layout = false;
    uint64_t bad_layout_at = UINT64_MAX;
    SubmitFault submit_fault = SUBMIT_FAULT_NONE;
    int submit_fault_where = 0;
    uint32_t submit_partial_count = 0;
    uint64_t expected_submissions = 0;
    bool next_call = false;
    const Fixture *next_fx = nullptr;
    bool verify_cb = true;
};

struct CaseResult {
    std::string name;
    int status = 0;
    uint32_t final_ready = 0;
    std::vector<uint32_t> published;
    std::string sink_sha;
    std::string tier1_sha;
    uint64_t submissions = 0;
    uint64_t submitted_bytes = 0;
    uint64_t offsets_sha = 0;
    uint64_t offsets_first_sha = 0;   // first-occurrence order, top-ups removed
    uint64_t distinct_offsets = 0;
    uint64_t wall_ns = 0, dev_ns = 0, host_ns = 0, vnow_ns = 0;
    uint64_t first_submit_ns = 0;
    uint64_t reader_vec_bytes = 0;
    uint64_t retained_used = 0;
    uint64_t retained_cap = 0;
    uint64_t row_reps_used = 0;
    uint64_t retire_entries = 0;
    uint64_t retire_cap = 0;
    uint64_t retire_rows_bytes = 0;
    uint64_t page_used = 0;
    uint64_t page_reserved = 0;
    uint64_t page_slots_used = 0;
    uint64_t first_consumed_ns = 0;
    uint64_t early_sub_bytes = 0, early_subs = 0;
    uint64_t early_copy_bytes = 0, early_retire_rows_bytes = 0;
    uint64_t early_retire_entries = 0, early_retain_pages = 0;
    uint64_t final_copy_bytes = 0;
    uint64_t alloc_count = 0, alloc_bytes = 0, free_count = 0;
    uint64_t cache_hits = 0, cache_misses = 0;
    uint64_t cb_oracle_bad = 0;
    uint64_t cb_order_bad = 0;
    uint64_t rss_delta_kb = 0;
    int cancelled_flag = 0;
    std::vector<std::string> chunk_sha;
    std::vector<uint64_t> chunk_nz;
    uint64_t oracle_bad = 0;   // absolute check against row_content(row)
    uint64_t scattered = 0;    // indices whose payload is non-zero
    std::vector<uint64_t> pub_vnow;  // virtual device clock at each publish
};

static uint64_t read_rss_kb() {
    FILE *fp = std::fopen("/proc/self/status", "r");
    if (!fp) return 0;
    char line[256];
    uint64_t v = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            v = std::strtoull(line + 6, nullptr, 10);
            break;
        }
    }
    std::fclose(fp);
    return v;
}

static uint64_t peak_rss_kb() {
    FILE *fp = std::fopen("/proc/self/status", "r");
    if (!fp) return 0;
    char line[256];
    uint64_t v = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "VmHWM:", 6) == 0) {
            v = std::strtoull(line + 6, nullptr, 10);
            break;
        }
    }
    std::fclose(fp);
    return v;
}

struct Reader {
    hm_engram_reader_t r;
    std::vector<uint8_t> staging;
    uint32_t qd = 64;
    void init(uint64_t file_size, uint32_t qd_) {
        r = hm_engram_reader_t{};
        qd = qd_;
        r.file_fd = -1;
        r.file_size = file_size;
        r.queue_depth = qd;
        r.staging_slots = qd;
        r.staging_capacity = qd;
        staging.assign(static_cast<size_t>(qd) * HM_ENGRAM_BLOCK_BYTES, 0);
        r.staging = staging.data();
        r.staging_bytes = staging.size();
        r.failed = false;
        Device &d = g_dev;
        d.sqes.assign(d.sq_entries_v, io_uring_sqe{});
        d.sq_array.assign(d.sq_entries_v, 0u);
        d.cqes.assign(d.cq_entries_v, io_uring_cqe{});
        d.sq_mask_v = d.sq_entries_v - 1u;
        d.cq_mask_v = d.cq_entries_v - 1u;
        r.ring.fd = 4242;
        r.ring.sqes = d.sqes.data();
        r.ring.sq_array = d.sq_array.data();
        r.ring.cqes = d.cqes.data();
        r.ring.sq_head = &d.sq_head_v;
        r.ring.sq_tail = &d.sq_tail_v;
        r.ring.sq_mask = &d.sq_mask_v;
        r.ring.sq_flags = &d.sq_flags_v;
        r.ring.cq_head = &d.cq_head_v;
        r.ring.cq_tail = &d.cq_tail_v;
        r.ring.cq_mask = &d.cq_mask_v;
        r.ring.sq_entries = d.sq_entries_v;
        r.ring.cq_entries = d.cq_entries_v;
        r.ring.sqpoll = false;
    }
    uint64_t vec_bytes() const {
        uint64_t b = 0;
        b += r.prog_reqs.capacity() * sizeof(hm_engram_reader_t::ProgRequest);
        b += r.prog_blocks.capacity() * sizeof(hm_engram_reader_t::ProgBlock);
        b += r.prog_block_chunks.capacity() * sizeof(uint32_t);
        b += r.prog_chunk_pending.capacity() * sizeof(uint32_t);
        b += r.prog_chunk_done.capacity() * sizeof(uint8_t);
        b += r.prog_tmp_chunks.capacity() * sizeof(uint32_t);
        b += r.prog_slot_block.capacity() * sizeof(uint32_t);
        b += r.row_order.capacity() * sizeof(hm_engram_reader_t::RowRequest);
        b += r.blocks_scratch.capacity() * sizeof(uint64_t);
        b += r.block_run_start.capacity() * sizeof(size_t);
        return b;
    }
    uint64_t new_vec_bytes() const {
#ifdef HM_HAS_NEW_VECS
        uint64_t b = 0;
        b += r.prog_chunk_begin.capacity() * sizeof(uint32_t);
        b += r.prog_block_done.capacity() * sizeof(uint8_t);
        b += r.prog_late_refs.capacity() * sizeof(hm_engram_reader_t::ProgLateRef);
        b += r.prog_block_keys.capacity() * sizeof(uint64_t);
        b += r.prog_block_vals.capacity() * sizeof(uint32_t);
#ifdef HM_HAS_RETAIN
        b += r.prog_chunk_dense.capacity() * sizeof(uint8_t);
        b += r.prog_chunk_reuse.capacity() * sizeof(uint8_t);
        b += r.prog_block_retain.capacity() * sizeof(uint32_t);
        b += r.prog_retain_pages.capacity() * sizeof(uint8_t);
        b += r.prog_retain_owner.capacity() * sizeof(uint32_t);
        b += r.prog_row_keys.capacity() * sizeof(uint64_t);
        b += r.prog_row_vals.capacity() * sizeof(uint32_t);
        b += r.prog_row_gen.capacity() * sizeof(uint32_t);
#endif
#ifdef HM_HAS_RETIRE
        b += r.prog_retire_keys.capacity() * sizeof(uint64_t);
        b += r.prog_retire_vals.capacity() * sizeof(uint32_t);
        b += r.prog_retire_rows.capacity() * sizeof(uint32_t);
        b += r.prog_retire_stage.capacity() * sizeof(uint32_t);
        b += r.prog_retire_page.capacity() * sizeof(uint32_t);
        b += r.prog_stage_owner.capacity() * sizeof(uint32_t);
        b += r.prog_page_owner.capacity() * sizeof(uint32_t);
        b += r.prog_page_bytes.capacity() * sizeof(uint8_t);
#endif
#ifdef HM_HAS_FUTURE
        b += r.prog_future_keys.capacity() * sizeof(uint64_t);
        b += r.prog_future_last.capacity() * sizeof(uint32_t);
        b += r.prog_future_bloom.capacity() * sizeof(uint64_t);
#endif
        return b;
#else
        return 0;
#endif
    }
};

static std::string tier1_digest(const hm_engram_cache_t *c) {
    if (c == nullptr) return "none";
    Sha256 h;
    h.update(&c->capacity, sizeof(c->capacity));
    h.update(&c->small_cap, sizeof(c->small_cap));
    h.update(&c->main_cap, sizeof(c->main_cap));
    h.update(&c->ghost_cap, sizeof(c->ghost_cap));
    h.update(&c->hits, sizeof(c->hits));
    h.update(&c->misses, sizeof(c->misses));
    h.update(&c->inserts, sizeof(c->inserts));
    h.update(&c->evictions, sizeof(c->evictions));
    h.update(&c->promotions, sizeof(c->promotions));
    h.update(&c->ghost_hits, sizeof(c->ghost_hits));
    h.update(&c->small_len, sizeof(c->small_len));
    h.update(&c->main_len, sizeof(c->main_len));
    for (const CacheSlot &s : c->slots) {
        h.update(&s.key, sizeof(s.key));
        h.update(&s.freq, sizeof(s.freq));
        h.update(&s.queue, sizeof(s.queue));
        h.update(s.payload, HM_ENGRAM_ROW_SLOT_BYTES);
    }
    return h.hex();
}

static CaseResult run_case(const CaseCfg &cfg, Reader *rd,
                           bool preserve_failed = false) {
    CaseResult out;
    out.name = cfg.name;
    const Fixture &fx = *cfg.fx;
    const size_t total = fx.rows.size();
    std::vector<uint64_t> rows = fx.rows;
    if (cfg.bad_layout) {
        const size_t at = cfg.bad_layout_at < total
                              ? static_cast<size_t>(cfg.bad_layout_at)
                              : total / 2;
        rows[at] = kRowLimit + 1;
    }

    hm_engram_reader_t *reader = cfg.reader_null ? nullptr : &rd->r;
    if (reader != nullptr && !preserve_failed) reader->failed = cfg.poison;

    hm_engram_cache_t *tier1 = nullptr;
    if (cfg.tier1) {
        hm_engram_cache_config_t cc{};
        cc.layer_id = 1;
        cc.capacity_rows = cfg.tier1_cap;
        if (hm_engram_cache_create(&cc, &tier1) != HM_TRANSPORT_OK) {
            out.status = -1000;
            return out;
        }
        for (uint64_t row : cfg.tier1_seed_rows) {
            uint8_t tmp[HM_ENGRAM_ROW_SLOT_BYTES];
            row_content(row, tmp);
            hm_engram_cache_put(tier1, row, tmp);
        }
    }

    hm_engram_tier0_t *tier0 = nullptr;
    if (cfg.tier0) {
        hm_engram_tier0_config_t tc{};
        tc.layer_idx = 0;
        tc.rank = 1;
        tc.ngram_idx = 0;
        tc.local_row_start = cfg.tier0_start;
        tc.row_count = cfg.tier0_count;
        if (hm_engram_tier0_create(&tc, &tier0) != HM_TRANSPORT_OK) {
            out.status = -1001;
            return out;
        }
        for (uint64_t i = 0; i < cfg.tier0_count; ++i) {
            row_content(cfg.tier0_start + i,
                        tier0->rows.data() + i * HM_ENGRAM_ROW_SLOT_BYTES);
        }
        tier0->state.store(2, std::memory_order_release);
    }

    std::vector<hm_engram_row_t> row_sink;
    std::vector<uint8_t> flat_sink;
    if (cfg.use_row_sink) {
        row_sink.assign(total, hm_engram_row_t{});
    } else {
        flat_sink.assign(total * HM_ENGRAM_ROW_SLOT_BYTES, 0);
    }

    uint32_t cancel = cfg.cancel_before ? 1u : 0u;
    int publish_ord = 0;
    uint64_t t_enter = 0;
    struct CbCtx {
        CaseResult *out;
        int cancel_at;
        int *ord;
        uint32_t *cancel;
        const Fixture *fx;
        const std::vector<uint64_t> *rows;
        const std::vector<hm_engram_row_t> *row_sink;
        const std::vector<uint8_t> *flat_sink;
        bool use_row_sink;
        bool verify;
        uint32_t chunk_rows;
        uint32_t checked_rows;
        uint64_t t_enter;
        const Reader *rd;
    } cb{};
    cb.out = &out;
    cb.cancel_at = cfg.cancel_at_chunk;
    cb.ord = &publish_ord;
    cb.cancel = &cancel;
    cb.fx = &fx;
    cb.rows = &rows;
    cb.row_sink = &row_sink;
    cb.flat_sink = &flat_sink;
    cb.use_row_sink = cfg.use_row_sink;
    cb.verify = cfg.verify_cb;
    cb.chunk_rows = fx.chunk_rows;
    cb.checked_rows = 0;
    cb.t_enter = 0;
    cb.rd = rd;

    auto on_chunk = [](uint32_t ready, void *ctx) -> int {
        CbCtx *c = static_cast<CbCtx *>(ctx);
        c->out->published.push_back(ready);
        g_dev.sync_vclock();
        c->out->pub_vnow.push_back(g_dev.vnow);
        if (c->out->first_consumed_ns == 0) {
            c->out->first_consumed_ns = real_ns() - c->t_enter;
            c->out->early_sub_bytes = g_dev.submitted_bytes;
            c->out->early_subs = g_dev.submissions;
            if (c->rd != nullptr) {
#ifdef HM_HAS_RETAIN
                c->out->early_copy_bytes = c->rd->r.prog_retain_pages.size();
                c->out->early_retain_pages = c->rd->r.prog_retain_owner.size();
#endif
#ifdef HM_HAS_RETIRE
                c->out->early_copy_bytes = c->rd->r.prog_page_bytes.size();
                c->out->early_retire_entries = c->rd->r.prog_retire_count;
                c->out->early_retire_rows_bytes =
                    c->rd->r.prog_retire_rows.size() * sizeof(uint32_t);
#endif
            }
        }
        const int ord = (*c->ord)++;
        uint32_t want_ready =
            static_cast<uint32_t>(ord + 1) * c->chunk_rows;
        if (want_ready > c->fx->token_count) want_ready = c->fx->token_count;
        if (ready != want_ready) ++c->out->cb_order_bad;
        if (ready > c->checked_rows) {
            if (c->verify) {
                const size_t lo = static_cast<size_t>(c->checked_rows) *
                                  HM_ENGRAM_COLS_PER_RANK;
                const size_t hi = static_cast<size_t>(ready) *
                                  HM_ENGRAM_COLS_PER_RANK;
                for (size_t i = lo; i < hi && i < c->rows->size(); ++i) {
                    uint8_t want[HM_ENGRAM_ROW_SLOT_BYTES];
                    row_content((*c->rows)[i], want);
                    const uint8_t *pay;
                    if (c->use_row_sink) {
                        const hm_engram_row_t &rs = (*c->row_sink)[i];
                        if (rs.local_row != (*c->rows)[i])
                            ++c->out->cb_oracle_bad;
                        pay = rs.payload;
                    } else {
                        pay = c->flat_sink->data() +
                              i * HM_ENGRAM_ROW_SLOT_BYTES;
                    }
                    if (std::memcmp(pay, want, HM_ENGRAM_ROW_SLOT_BYTES) != 0)
                        ++c->out->cb_oracle_bad;
                }
            }
            c->checked_rows = ready;
        }
        if (c->cancel_at >= 0 && ord == c->cancel_at) {
            __atomic_store_n(c->cancel, 1u, __ATOMIC_RELEASE);
            return 1;
        }
        return 0;
    };

    uint32_t ready_rows = 0xdeadbeefu;
    g_dev.fault = cfg.fault;
    g_dev.fault_nth = cfg.fault_nth;
    g_dev.reset_counters();
    g_dev.submit_fault = cfg.submit_fault;
    g_dev.submit_fault_where = cfg.submit_fault_where;
    g_dev.submit_partial_count = cfg.submit_partial_count;
    g_dev.expected_submissions = cfg.expected_submissions;
    out.published.reserve(64);
    out.pub_vnow.reserve(64);
    const uint64_t rss0 = read_rss_kb();
    t_enter = real_ns();
    cb.t_enter = t_enter;
    g_dev.begin(t_enter);
    g_alloc_count = g_alloc_bytes = g_free_count = 0;
    g_count_alloc = true;

    hm_transport_status_t st;
    if (cfg.use_row_sink) {
        st = hm_engram_gather_8col_progressive(
            reader, tier0, tier1, rows.data(), fx.token_count, fx.chunk_rows,
            row_sink.data(), cfg.timeout_ns, &ready_rows, on_chunk, &cb, &cancel);
    } else {
        st = hm_engram_gather_8col_progressive_flat(
            reader, tier0, tier1, rows.data(), fx.token_count, fx.chunk_rows,
            flat_sink.data(), cfg.timeout_ns, &ready_rows, on_chunk, &cb, &cancel);
    }
    g_count_alloc = false;
    const uint64_t t_exit = real_ns();
    g_dev.sync_vclock();

    out.status = static_cast<int>(st);
    out.final_ready = __atomic_load_n(&ready_rows, __ATOMIC_ACQUIRE);
    out.cancelled_flag = __atomic_load_n(&cancel, __ATOMIC_ACQUIRE);
    out.submissions = g_dev.submissions;
    out.submitted_bytes = g_dev.submitted_bytes;
    {
        Sha256 h;
        for (uint64_t o : g_dev.offsets) h.update(&o, sizeof(o));
        out.offsets_sha = 0;
        std::string hex = h.hex();
        out.offsets_sha = std::strtoull(hex.substr(0, 16).c_str(), nullptr, 16);
        std::vector<uint64_t> sorted = g_dev.offsets;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        out.distinct_offsets = sorted.size();
        // Order identity: drop every repeat of an offset already read and hash
        // what is left. For the baseline this equals the full sequence, because
        // the whole-step grouping never submits a block twice. If the candidate
        // matches it, per-chunk appending produced exactly the (earliest_chunk,
        // block) order the deleted global sort produced.
        std::unordered_set<uint64_t> seen;
        Sha256 fh;
        for (uint64_t o : g_dev.offsets) {
            if (!seen.insert(o).second) continue;
            fh.update(&o, sizeof(o));
        }
        out.offsets_first_sha =
            std::strtoull(fh.hex().substr(0, 16).c_str(), nullptr, 16);
    }
    out.wall_ns = t_exit - t_enter;
    out.dev_ns = g_dev.dev_ns;
    out.host_ns = out.wall_ns > out.dev_ns ? out.wall_ns - out.dev_ns : 0;
    out.vnow_ns = g_dev.vnow;
    out.first_submit_ns = g_dev.saw_submit ? g_dev.first_submit_rel : 0;
    out.rss_delta_kb = read_rss_kb() > rss0 ? read_rss_kb() - rss0 : 0;
    out.reader_vec_bytes = rd != nullptr ? rd->vec_bytes() : 0;
    if (rd != nullptr) out.reader_vec_bytes += rd->new_vec_bytes();
#ifdef HM_HAS_RETAIN
    if (rd != nullptr) {
        out.retained_used = rd->r.prog_retain_pages.size();
        out.retained_cap = rd->r.prog_retain_pages.capacity();
        out.row_reps_used = rd->r.prog_row_used;
    }
#endif
#ifdef HM_HAS_RETIRE
    if (rd != nullptr) {
        out.retire_entries = rd->r.prog_retire_count;
        out.retire_cap = rd->r.prog_retire_cap;
        out.retire_rows_bytes =
            rd->r.prog_retire_rows.capacity() * sizeof(uint32_t);
        out.page_used = rd->r.prog_page_bytes.size();
        out.page_reserved = rd->r.prog_page_bytes.capacity();
        out.page_slots_used = rd->r.prog_page_owner.size();
    }
#endif
#if !defined(HM_HAS_RETAIN) && !defined(HM_HAS_RETIRE)
    if (rd != nullptr) {
        (void)rd->r;
    }
#endif
    out.cb_oracle_bad = cb.out->cb_oracle_bad;
    out.cb_order_bad = cb.out->cb_order_bad;
    out.alloc_count = g_alloc_count;
    out.alloc_bytes = g_alloc_bytes;
    out.free_count = g_free_count;
    if (tier1 != nullptr) {
        out.cache_hits = tier1->hits;
        out.cache_misses = tier1->misses;
    }
#ifdef HM_HAS_RETAIN
    if (rd != nullptr) out.final_copy_bytes = rd->r.prog_retain_pages.size();
#endif
#ifdef HM_HAS_RETIRE
    if (rd != nullptr) out.final_copy_bytes = rd->r.prog_page_bytes.size();
#endif

    if (cfg.use_row_sink) {
        Sha256 h;
        for (size_t i = 0; i < total; ++i) {
            h.update(&row_sink[i].local_row, sizeof(uint64_t));
            h.update(row_sink[i].payload, HM_ENGRAM_ROW_SLOT_BYTES);
        }
        out.sink_sha = h.hex();
    } else {
        out.sink_sha = sha256_of(flat_sink.data(), flat_sink.size());
    }
    out.tier1_sha = tier1_digest(tier1);

    // Absolute oracle, independent of the other arm: every scattered slot must
    // hold exactly row_content(row) for the row id the gather was asked for, and
    // every local_row the gather wrote must be the row id it was given. This is
    // what catches a misattributed or stale page; the cross-arm digest only
    // catches a difference.
    for (size_t i = 0; i < total; ++i) {
        uint64_t lr = rows[i];
        const uint8_t *pay;
        if (cfg.use_row_sink) {
            lr = row_sink[i].local_row;
            pay = row_sink[i].payload;
            if (lr != 0 && lr != rows[i]) ++out.oracle_bad;
        } else {
            pay = flat_sink.data() + i * HM_ENGRAM_ROW_SLOT_BYTES;
        }
        bool pay_nz = false;
        for (size_t k = 0; k < HM_ENGRAM_ROW_SLOT_BYTES; ++k) pay_nz |= pay[k] != 0;
        if (!pay_nz) continue;
        ++out.scattered;
        uint8_t want[HM_ENGRAM_ROW_SLOT_BYTES];
        row_content(rows[i], want);
        if (std::memcmp(pay, want, HM_ENGRAM_ROW_SLOT_BYTES) != 0) ++out.oracle_bad;
    }

    // Per-chunk digest of the landing buffer, so a failure-path difference can
    // be localised to the chunks one arm never prepared instead of being waved
    // away as "the whole buffer differs".
    {
        const size_t per_chunk =
            static_cast<size_t>(HM_ENGRAM_COLS_PER_RANK) * fx.chunk_rows;
        const size_t nchunks = (total + per_chunk - 1) / per_chunk;
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t b = c * per_chunk;
            const size_t e = std::min(b + per_chunk, total);
            Sha256 h;
            uint64_t nz = 0;
            for (size_t i = b; i < e; ++i) {
                if (cfg.use_row_sink) {
                    const uint8_t *lr =
                        reinterpret_cast<const uint8_t *>(&row_sink[i].local_row);
                    for (size_t k = 0; k < sizeof(uint64_t); ++k) nz += lr[k] != 0;
                    h.update(lr, sizeof(uint64_t));
                    h.update(row_sink[i].payload, HM_ENGRAM_ROW_SLOT_BYTES);
                    for (size_t k = 0; k < HM_ENGRAM_ROW_SLOT_BYTES; ++k)
                        nz += row_sink[i].payload[k] != 0;
                } else {
                    const uint8_t *p =
                        flat_sink.data() + i * HM_ENGRAM_ROW_SLOT_BYTES;
                    h.update(p, HM_ENGRAM_ROW_SLOT_BYTES);
                    for (size_t k = 0; k < HM_ENGRAM_ROW_SLOT_BYTES; ++k) nz += p[k] != 0;
                }
            }
            out.chunk_sha.push_back(h.hex().substr(0, 16));
            out.chunk_nz.push_back(nz);
        }
    }

    if (tier0) hm_engram_tier0_destroy(tier0);
    if (tier1) hm_engram_cache_destroy(tier1);
    return out;
}

// ------------------------------------------------------------------- output
static void print_result(const CaseResult &r, const char *arm) {
    std::printf(
        "case=%s arm=%s status=%d ready=%u pub_n=%zu pub_seq=", r.name.c_str(), arm,
        r.status, r.final_ready, r.published.size());
    for (size_t i = 0; i < r.published.size() && i < 40; ++i)
        std::printf("%s%u", i ? "," : "", r.published[i]);
    std::printf(" sink=%s tier1=%s subs=%llu bytes=%llu distinct=%llu offhash=%016llx "
                "offfirst=%016llx cancel=%d cb_bad=%llu order_bad=%llu\n",
                r.sink_sha.c_str(), r.tier1_sha.c_str(),
                static_cast<unsigned long long>(r.submissions),
                static_cast<unsigned long long>(r.submitted_bytes),
                static_cast<unsigned long long>(r.distinct_offsets),
                static_cast<unsigned long long>(r.offsets_sha),
                static_cast<unsigned long long>(r.offsets_first_sha),
                r.cancelled_flag,
                static_cast<unsigned long long>(r.cb_oracle_bad),
                static_cast<unsigned long long>(r.cb_order_bad));
    std::printf("  oracle case=%s arm=%s bad=%llu scattered=%llu\n", r.name.c_str(),
                arm, static_cast<unsigned long long>(r.oracle_bad),
                static_cast<unsigned long long>(r.scattered));
    std::printf("  chunks case=%s arm=%s n=%zu sha=", r.name.c_str(), arm,
                r.chunk_sha.size());
    for (size_t i = 0; i < r.chunk_sha.size(); ++i)
        std::printf("%s%s", i ? "," : "", r.chunk_sha[i].c_str());
    std::printf(" nz=");
    for (size_t i = 0; i < r.chunk_nz.size(); ++i)
        std::printf("%s%llu", i ? "," : "",
                    static_cast<unsigned long long>(r.chunk_nz[i]));
    std::printf("\n");
}

static void print_timing(const CaseResult &r, const char *arm, int rep) {
    std::printf(
        "time case=%s arm=%s rep=%d first_submit_ns=%llu first_consumed_ns=%llu "
        "wall_ns=%llu dev_ns=%llu "
        "host_ns=%llu vnow_ns=%llu chunk0_vnow_ns=%llu lastpub_vnow_ns=%llu "
        "subs=%llu bytes=%llu distinct=%llu vec_bytes=%llu "
        "retire_entries=%llu retire_cap=%llu retire_rows_bytes=%llu "
        "page_used=%llu page_reserved=%llu page_slots=%llu "
        "retained_used=%llu retained_cap=%llu row_reps=%llu "
        "early_sub_bytes=%llu early_subs=%llu early_copy_bytes=%llu "
        "early_retire_rows_bytes=%llu early_retire_entries=%llu final_copy_bytes=%llu "
        "alloc_count=%llu alloc_bytes=%llu free_count=%llu cache_hits=%llu cache_misses=%llu "
        "rss_delta_kb=%llu peak_rss_kb=%llu\n",
        r.name.c_str(), arm, rep,
        static_cast<unsigned long long>(r.first_submit_ns),
        static_cast<unsigned long long>(r.first_consumed_ns),
        static_cast<unsigned long long>(r.wall_ns),
        static_cast<unsigned long long>(r.dev_ns),
        static_cast<unsigned long long>(r.host_ns),
        static_cast<unsigned long long>(r.vnow_ns),
        static_cast<unsigned long long>(r.pub_vnow.empty() ? 0 : r.pub_vnow[0]),
        static_cast<unsigned long long>(r.pub_vnow.empty() ? 0 : r.pub_vnow.back()),
        static_cast<unsigned long long>(r.submissions),
        static_cast<unsigned long long>(r.submitted_bytes),
        static_cast<unsigned long long>(r.distinct_offsets),
        static_cast<unsigned long long>(r.reader_vec_bytes),
        static_cast<unsigned long long>(r.retire_entries),
        static_cast<unsigned long long>(r.retire_cap),
        static_cast<unsigned long long>(r.retire_rows_bytes),
        static_cast<unsigned long long>(r.page_used),
        static_cast<unsigned long long>(r.page_reserved),
        static_cast<unsigned long long>(r.page_slots_used),
        static_cast<unsigned long long>(r.retained_used),
        static_cast<unsigned long long>(r.retained_cap),
        static_cast<unsigned long long>(r.row_reps_used),
        static_cast<unsigned long long>(r.early_sub_bytes),
        static_cast<unsigned long long>(r.early_subs),
        static_cast<unsigned long long>(r.early_copy_bytes),
        static_cast<unsigned long long>(r.early_retire_rows_bytes),
        static_cast<unsigned long long>(r.early_retire_entries),
        static_cast<unsigned long long>(r.final_copy_bytes),
        static_cast<unsigned long long>(r.alloc_count),
        static_cast<unsigned long long>(r.alloc_bytes),
        static_cast<unsigned long long>(r.free_count),
        static_cast<unsigned long long>(r.cache_hits),
        static_cast<unsigned long long>(r.cache_misses),
        static_cast<unsigned long long>(r.rss_delta_kb),
        static_cast<unsigned long long>(peak_rss_kb()));
}

#ifndef HM_ARM_NAME
#define HM_ARM_NAME "unknown"
#endif

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "suite";
    uint64_t latency = 0;
    uint32_t qd = 64;
    int reps = 1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--latency-ns" && i + 1 < argc) latency = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--qd" && i + 1 < argc) qd = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    g_dev.latency_ns = latency;

    std::printf("arm=%s latency_ns=%llu qd=%u\n", HM_ARM_NAME,
                static_cast<unsigned long long>(latency), qd);

    Reader rd;
    rd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, qd);

    if (mode == "suite") {
        std::vector<Fixture> fx;
        fx.push_back(make_uniform("cold512", 512, 0xC01D512ULL));
        fx.push_back(make_uniform("cold8192", 8192, 0xC01D8192ULL));
        fx.push_back(make_window("dup512", 512, 1000000ULL, 512ULL, 0xD0B512ULL));
        fx.push_back(make_window("dup8192", 8192, 2000000ULL, 8192ULL, 0xD0B8192ULL));
        fx.push_back(make_window("dupx8192", 8192, 3000000ULL, 16ULL, 0xD0B16ULL));
        fx.push_back(make_boundary("bound512", 512, 0xB0D512ULL));
        fx.push_back(make_boundary("bound8192", 8192, 0xB0D8192ULL));
        fx.push_back(make_all_same("allsame512", 512, 12345ULL));
        fx.push_back(make_uniform("onechunk256", 256, 0x0C256ULL));
        fx.push_back(make_uniform("odd300", 300, 0x0D300ULL));
        fx.push_back(make_uniform("tiny1", 1, 0x0001ULL));
        fx.push_back(make_collide("collide512", 512));
        fx.push_back(make_collide("collide8192", 8192));
        fx.push_back(make_evict("evict8192", 8192));
        fx.push_back(make_capcross("capcross8192", 8192));
        Fixture tiny8 = make_uniform("tiny8", 8, 0x708ULL);
        tiny8.chunk_rows = 1u;
        Fixture early512 = make_uniform("early512", 512, 0xC01D512ULL);
        early512.chunk_rows = 64u;
        Fixture nextgood = make_uniform("nextgood", 4, 0x4E58ULL);

        std::vector<CaseCfg> cases;
        for (const Fixture &f : fx) {
            CaseCfg base;
            base.name = f.name + "/rowsink";
            base.fx = &f;
            cases.push_back(base);
            CaseCfg flat = base;
            flat.name = f.name + "/flat";
            flat.use_row_sink = false;
            cases.push_back(flat);
            CaseCfg t1 = base;
            t1.name = f.name + "/tier1";
            t1.tier1 = true;
            t1.tier1_cap = 8192;
            cases.push_back(t1);
        }
        // Tier-0 pinned window overlapping the row space of a small fixture.
        {
            CaseCfg c;
            c.name = "dup512/tier0";
            c.fx = &fx[2];
            c.tier0 = true;
            c.tier0_start = 1000000ULL;
            c.tier0_count = 256ULL;
            cases.push_back(c);
        }
        // chunk 0 fully cached, later chunks need reads
        {
            CaseCfg c;
            c.name = "chunk0cached";
            c.fx = &fx[0];
            c.tier1 = true;
            c.tier1_cap = 8192;
            for (size_t i = 0; i < 2048; ++i) c.tier1_seed_rows.push_back(fx[0].rows[i]);
            cases.push_back(c);
        }
        // every row cached: no reads at all
        {
            CaseCfg c;
            c.name = "allcached";
            c.fx = &fx[0];
            c.tier1 = true;
            c.tier1_cap = 8192;
            c.tier1_seed_rows = fx[0].rows;
            cases.push_back(c);
        }
        // poisoned reader, with reads and without
        {
            CaseCfg c;
            c.name = "poison/reads";
            c.fx = &fx[0];
            c.poison = true;
            cases.push_back(c);
            CaseCfg d;
            d.name = "poison/allcached";
            d.fx = &fx[0];
            d.poison = true;
            d.tier1 = true;
            d.tier1_cap = 8192;
            d.tier1_seed_rows = fx[0].rows;
            cases.push_back(d);
        }
        // cancellation
        {
            CaseCfg c;
            c.name = "cancel/before";
            c.fx = &fx[1];
            c.cancel_before = true;
            cases.push_back(c);
            CaseCfg d;
            d.name = "cancel/atpub0";
            d.fx = &fx[1];
            d.cancel_at_chunk = 0;
            cases.push_back(d);
            CaseCfg e;
            e.name = "cancel/atpub3";
            e.fx = &fx[1];
            e.cancel_at_chunk = 3;
            cases.push_back(e);
            CaseCfg g;
            g.name = "cancel/atpub0-cached";
            g.fx = &fx[0];
            g.cancel_at_chunk = 0;
            g.tier1 = true;
            g.tier1_cap = 8192;
            g.tier1_seed_rows = fx[0].rows;
            cases.push_back(g);
        }
        // cache/eviction + duplicate-row failure/cancel paths
        {
            CaseCfg c;
            c.name = "dup8192/cancel_atpub3";
            c.fx = &fx[3];
            c.cancel_at_chunk = 3;
            cases.push_back(c);
            CaseCfg d;
            d.name = "dup8192/fault_short100";
            d.fx = &fx[3];
            d.fault = FAULT_SHORT;
            d.fault_nth = 100;
            cases.push_back(d);
            CaseCfg e;
            e.name = "dup8192/fault_err100";
            e.fx = &fx[3];
            e.fault = FAULT_ERR;
            e.fault_nth = 100;
            cases.push_back(e);
            CaseCfg f2;
            f2.name = "dup8192/fault_badpad100";
            f2.fx = &fx[3];
            f2.fault = FAULT_BADPAD;
            f2.fault_nth = 100;
            cases.push_back(f2);
            CaseCfg g;
            g.name = "dup8192/tier1_evict";
            g.fx = &fx[3];
            g.tier1 = true;
            g.tier1_cap = 1024;
            cases.push_back(g);
            CaseCfg h;
            h.name = "evict8192/fault_err500";
            h.fx = &fx[13];
            h.fault = FAULT_ERR;
            h.fault_nth = 500;
            cases.push_back(h);
            CaseCfg i;
            i.name = "collide512/fault_short100";
            i.fx = &fx[11];
            i.fault = FAULT_SHORT;
            i.fault_nth = 10;
            cases.push_back(i);
        }
        // checked layout: first row invalid (same status/publish as original)
        {
            CaseCfg c;
            c.name = "layout/bad_first_collide";
            c.fx = &fx[11];
            c.bad_layout = true;
            c.bad_layout_at = 0;
            cases.push_back(c);
        }
        // checked layout: chunk-1 first row invalid before any chunk publishes
        {
            CaseCfg c;
            c.name = "layout/bad_chunk1_dup";
            c.fx = &fx[3];
            c.bad_layout = true;
            c.bad_layout_at = 2048;
            cases.push_back(c);
        }
        // failures
        {
            CaseCfg c;
            c.name = "fault/short0";
            c.fx = &fx[0];
            c.fault = FAULT_SHORT;
            c.fault_nth = 0;
            cases.push_back(c);
            CaseCfg d;
            d.name = "fault/short1500";
            d.fx = &fx[1];
            d.fault = FAULT_SHORT;
            d.fault_nth = 1500;
            cases.push_back(d);
            CaseCfg e;
            e.name = "fault/err500";
            e.fx = &fx[1];
            e.fault = FAULT_ERR;
            e.fault_nth = 500;
            cases.push_back(e);
            CaseCfg f;
            f.name = "fault/badpad900";
            f.fx = &fx[1];
            f.fault = FAULT_BADPAD;
            f.fault_nth = 900;
            cases.push_back(f);
            CaseCfg g;
            g.name = "fault/timeout";
            g.fx = &fx[1];
            g.timeout_ns = 1;
            cases.push_back(g);
            CaseCfg h2;
            h2.name = "fault/badlayout";
            h2.fx = &fx[0];
            h2.bad_layout = true;
            cases.push_back(h2);
        }
        // reader == nullptr
        {
            CaseCfg c;
            c.name = "rnull/allcached";
            c.fx = &fx[0];
            c.reader_null = true;
            c.tier1 = true;
            c.tier1_cap = 8192;
            c.tier1_seed_rows = fx[0].rows;
            cases.push_back(c);
            CaseCfg d;
            d.name = "rnull/needsread";
            d.fx = &fx[0];
            d.reader_null = true;
            cases.push_back(d);
        }
        // tier1 state parity with a small cache that must evict
        {
            CaseCfg c;
            c.name = "tier1/evict";
            c.fx = &fx[1];
            c.tier1 = true;
            c.tier1_cap = 1024;
            cases.push_back(c);
        }
        // Ordered early publications: 8 chunks of 64 rows, checked at each callback.
        {
            CaseCfg c;
            c.name = "early/cold512_c64/rowsink";
            c.fx = &early512;
            cases.push_back(c);
            CaseCfg f = c;
            f.name = "early/cold512_c64/flat";
            f.use_row_sink = false;
            cases.push_back(f);
        }
        // Malformed suffix: invalid row after other chunks would have completed.
        {
            CaseCfg c;
            c.name = "layout/bad_suffix_mid";
            c.fx = &fx[1];
            c.bad_layout = true;
            c.bad_layout_at = 32768;
            c.next_call = true;
            c.next_fx = &nextgood;
            cases.push_back(c);
            CaseCfg d;
            d.name = "layout/bad_suffix_last";
            d.fx = &fx[1];
            d.use_row_sink = false;
            d.bad_layout = true;
            d.bad_layout_at = 65535;
            d.next_call = true;
            d.next_fx = &nextgood;
            cases.push_back(d);
            CaseCfg e;
            e.name = "layout/bad_suffix_fine";
            e.fx = &tiny8;
            e.bad_layout = true;
            e.bad_layout_at = 63;
            e.next_call = true;
            e.next_fx = &nextgood;
            cases.push_back(e);
        }
        // First and last submit failure, plus retry on the same reader.
        {
            struct FaultSpec {
                const char *name;
                SubmitFault kind;
                int where;
            };
            const FaultSpec specs[] = {
                {"submit/eio_first", SUBMIT_FAULT_EIO, 1},
                {"submit/eio_last", SUBMIT_FAULT_EIO, 2},
                {"submit/eintr_first", SUBMIT_FAULT_EINTR, 1},
                {"submit/eintr_last", SUBMIT_FAULT_EINTR, 2},
                {"submit/partial_first", SUBMIT_FAULT_PARTIAL, 1},
                {"submit/partial_last", SUBMIT_FAULT_PARTIAL, 2},
            };
            for (const FaultSpec &s : specs) {
                CaseCfg c;
                c.name = s.name;
                c.fx = &fx[0];
                c.use_row_sink = false;
                c.submit_fault = s.kind;
                c.submit_fault_where = s.where;
                c.submit_partial_count = 7u;
                c.expected_submissions = 4095u;
                c.timeout_ns = 2000000ULL;
                c.next_call = true;
                c.next_fx = &nextgood;
                cases.push_back(c);
            }
        }
        for (const CaseCfg &c : cases) {
            CaseResult r = run_case(c, &rd);
            print_result(r, HM_ARM_NAME);
            if (c.next_call) {
                CaseCfg nc = c;
                nc.name = c.name + "/next";
                nc.next_call = false;
                nc.fault = FAULT_NONE;
                nc.fault_nth = 0;
                nc.submit_fault = SUBMIT_FAULT_NONE;
                nc.submit_fault_where = 0;
                nc.submit_partial_count = 0;
                nc.expected_submissions = 0;
                nc.bad_layout = false;
                nc.cancel_before = false;
                nc.cancel_at_chunk = -1;
                nc.poison = false;
                nc.reader_null = false;
                nc.timeout_ns = 0;
                nc.tier0 = false;
                nc.tier1 = false;
                nc.tier1_cap = 0;
                nc.tier1_seed_rows.clear();
                nc.use_row_sink = true;
                if (c.next_fx != nullptr) nc.fx = c.next_fx;
                CaseResult nr = run_case(nc, &rd, true);
                print_result(nr, HM_ARM_NAME);
            }
        }
        return 0;
    }

    if (mode == "measure") {
        Fixture fc512 = make_uniform("cold512", 512, 0xC01D512ULL);
        Fixture fc8192 = make_uniform("cold8192", 8192, 0xC01D8192ULL);
        Fixture fb512 = make_boundary("bound512", 512, 0xB0D512ULL);
        Fixture fb8192 = make_boundary("bound8192", 8192, 0xB0D8192ULL);
        Fixture fd512 = make_window("dup512", 512, 1000000ULL, 512ULL, 0xD0B512ULL);
        Fixture fd8192 = make_window("dup8192", 8192, 2000000ULL, 8192ULL, 0xD0B8192ULL);
        Fixture fdx = make_window("dupx8192", 8192, 3000000ULL, 16ULL, 0xD0B16ULL);
        Fixture fcol = make_collide("collide8192", 8192);
        Fixture fe8192 = make_evict("evict8192", 8192);
        Fixture fcap = make_capcross("capcross8192", 8192);
        Fixture ffar = make_faralias("faralias8192", 8192);
        Fixture fnear = make_all_same("allsame512", 512, 12345ULL);
        Fixture fearly = make_uniform("early512_c64", 512, 0xC01D512ULL);
        fearly.chunk_rows = 64u;
        Fixture fhit = make_uniform("hitmix8192", 8192, 0x4178192ULL);
        std::vector<CaseCfg> cs;
        auto add = [&](const Fixture *f, bool tier1, uint32_t cap,
                       const std::vector<uint64_t> &seed) {
            CaseCfg c;
            c.name = f->name;
            c.fx = f;
            c.use_row_sink = false;   // engine path
            c.verify_cb = false;      // timing run: callbacks only record clocks
            c.tier1 = tier1;
            c.tier1_cap = cap;
            c.tier1_seed_rows = seed;
            cs.push_back(c);
        };
        add(&fc512, false, 0, {});
        add(&fc8192, false, 0, {});
        add(&fb512, false, 0, {});
        add(&fb8192, false, 0, {});
        add(&fd512, false, 0, {});
        add(&fd8192, false, 0, {});
        add(&fdx, false, 0, {});
        add(&fcol, false, 0, {});
        add(&fe8192, false, 0, {});
        add(&fcap, false, 0, {});
        add(&ffar, false, 0, {});
        add(&fnear, false, 0, {});
        add(&fearly, false, 0, {});
        // Identical hit pattern: every odd chunk (256 tokens = 2048 rows) is
        // pre-seeded in tier1; even chunks must read.
        std::vector<uint64_t> hitseed;
        for (uint32_t chunk = 1; chunk < 32; chunk += 2) {
            const size_t b = static_cast<size_t>(chunk) * 256u * 8u;
            for (size_t i = b; i < b + 256u * 8u; ++i)
                hitseed.push_back(fhit.rows[i]);
        }
        add(&fhit, true, 8192, hitseed);
        for (const CaseCfg &c : cs) {
            Reader fxrd;
            fxrd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, qd);
            for (int rep = 0; rep < reps; ++rep) {
                CaseResult r = run_case(c, &fxrd);
                print_timing(r, HM_ARM_NAME, rep);
            }
        }
        return 0;
    }
    if (mode == "scan") {
        // Pre-scan cost alone at same scales as measure: invalid last row returns
        // after full validation pass; invalid first row returns after 1 compare.
        Fixture f512 = make_uniform("scan512", 512, 0x5CA512ULL);
        Fixture f8192 = make_uniform("scan8192", 8192, 0x5CA8192ULL);
        const Fixture *fs[2] = {&f512, &f8192};
        for (int k = 0; k < 2; ++k) {
            for (int where = 0; where < 2; ++where) {
                Reader rd;
                rd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, qd);
                CaseCfg c;
                c.name = std::string(fs[k]->name) + (where ? "/bad_last" : "/bad_first");
                c.fx = fs[k];
                c.bad_layout = true;
                c.bad_layout_at = where ? fs[k]->rows.size() - 1u : 0u;
                for (int rep = 0; rep < reps; ++rep) {
                    CaseResult r = run_case(c, &rd);
                    print_timing(r, HM_ARM_NAME, rep);
                }
            }
        }
        return 0;
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
