// d217 failure-matrix harness: real V Engram gather (original, streaming patch,
// or up-front-validation variant) against a bounded in-memory fake io_uring
// boundary. No real I/O of any kind.
//
// The only thing replaced is the io_uring syscall boundary: <sys/syscall.h>'s
// syscall() is renamed to hm_fake_syscall() for the duration of the include of
// engram_io.cpp. Every other line of the file under test is the shipped code.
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

static uint64_t hex_prefix64(const std::string &hex) {
    return std::strtoull(hex.substr(0, 16).c_str(), nullptr, 16);
}

// ------------------------------------------------------- fake storage device
// Bounded, deterministic, in-memory. Content of row R is a pure function of R,
// so the harness can independently predict every scattered byte.
static void row_content(uint64_t row, uint8_t *slot) {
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

enum FaultKind { FAULT_NONE = 0, FAULT_SHORT, FAULT_ERR, FAULT_BADPAD, FAULT_BADSLOT };
enum SubmitMode { SUBMIT_NORMAL = 0, SUBMIT_PARTIAL, SUBMIT_EINTR, SUBMIT_EIO };

struct PendingRead {
    uint64_t off;
    uint64_t addr;
    uint32_t len;
    uint64_t user_data;
    uint64_t ctime;
    uint64_t seq;
};

struct Device {
    std::vector<struct io_uring_sqe> sqes;
    std::vector<unsigned> sq_array;
    std::vector<struct io_uring_cqe> cqes;
    unsigned sq_head_v = 0, sq_tail_v = 0, sq_mask_v = 0, sq_flags_v = 0;
    unsigned cq_head_v = 0, cq_tail_v = 0, cq_mask_v = 0;
    unsigned sq_entries_v = 256, cq_entries_v = 512;

    uint64_t latency_ns = 0;
    std::vector<PendingRead> pending;
    uint64_t seq = 0;

    FaultKind fault = FAULT_NONE;
    uint64_t fault_nth = 0;
    bool fault_triggered = false;

    // Boundary controls added for d217.
    uint32_t max_complete = 0;            // 0 = all ready completions per wait
    uint64_t wait_stall_ns = 0;           // real busy spin inside a wait
    uint64_t empty_wait_spin_ns = 0;      // real busy spin when wait has nothing
    bool hold_completions = false;        // never post pending completions
    SubmitMode submit_mode = SUBMIT_NORMAL;
    unsigned submit_partial_count = 0;
    int submit_fault_at_call = -1;        // 1-based submit call index, -1 = never
    unsigned submit_calls = 0;
    int malformed_cqe_mode = 0;           // 1 = slot out of range, 2 = duplicate inactive
    uint64_t malformed_at_completion = 0; // inject after this many completions
    bool malformed_injected = false;
    uint64_t last_user_data = 0;

    uint64_t submissions = 0;
    uint64_t submitted_bytes = 0;
    uint64_t completions = 0;
    uint64_t dev_ns = 0;
    uint64_t fill_ns = 0;
    uint64_t wait_calls = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> lens;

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
        seq = 0;
        sq_head_v = sq_tail_v = cq_head_v = cq_tail_v = 0;
        vnow = 0;
        last_real = 0;
        saw_submit = false;
        first_submit_rel = 0;
        fault = FAULT_NONE;
        fault_nth = 0;
        fault_triggered = false;
        max_complete = 0;
        wait_stall_ns = 0;
        empty_wait_spin_ns = 0;
        hold_completions = false;
        submit_mode = SUBMIT_NORMAL;
        submit_partial_count = 0;
        submit_fault_at_call = -1;
        submit_calls = 0;
        malformed_cqe_mode = 0;
        malformed_at_completion = 0;
        malformed_injected = false;
        last_user_data = 0;
    }
    // Keep ring/pending state across a failed call; clear only per-call counters.
    void reset_call_counters_keep_ring() {
        submissions = submitted_bytes = completions = dev_ns = fill_ns = 0;
        wait_calls = 0;
        offsets.clear();
        lens.clear();
        seq = 0;
        saw_submit = false;
        first_submit_rel = 0;
        fault = FAULT_NONE;
        fault_nth = 0;
        fault_triggered = false;
        max_complete = 0;
        wait_stall_ns = 0;
        empty_wait_spin_ns = 0;
        hold_completions = false;
        submit_mode = SUBMIT_NORMAL;
        submit_partial_count = 0;
        submit_fault_at_call = -1;
        submit_calls = 0;
        malformed_cqe_mode = 0;
        malformed_at_completion = 0;
        malformed_injected = false;
        last_user_data = 0;
    }
    void sync_vclock() {
        uint64_t now = real_ns();
        if (last_real != 0) vnow += (now - last_real);
        last_real = now;
    }
    void begin(uint64_t enter) { t_enter = enter; last_real = 0; vnow = 0; sync_vclock(); }
};

static Device g_dev;

static void fill_page(uint8_t *page, uint64_t block, bool bad_pad, bool bad_slot) {
    const uint64_t base = block * HM_ENGRAM_ROWS_PER_BLOCK;
    for (uint32_t r = 0; r < HM_ENGRAM_ROWS_PER_BLOCK; ++r) {
        row_content(base + r, page + r * HM_ENGRAM_ROW_SLOT_BYTES);
        if (bad_slot) {
            page[r * HM_ENGRAM_ROW_SLOT_BYTES + HM_ENGRAM_WEIGHT_BYTES +
                 HM_ENGRAM_SCALE_BYTES] = 0xA5;
        }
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
        const bool fault_submit =
            d.submit_fault_at_call >= 0 &&
            static_cast<int>(d.submit_calls) == d.submit_fault_at_call;
        if (fault_submit && d.submit_mode == SUBMIT_EINTR) {
            errno = EINTR;
            d.last_real = real_ns();
            return -1;
        }
        if (fault_submit && d.submit_mode == SUBMIT_EIO) {
            errno = EIO;
            d.last_real = real_ns();
            return -1;
        }
        unsigned want = to_submit;
        if (fault_submit && d.submit_mode == SUBMIT_PARTIAL) {
            want = std::min<unsigned>(to_submit, d.submit_partial_count);
        }
        if (!d.saw_submit) {
            d.saw_submit = true;
            d.first_submit_rel = real_ns() - d.t_enter;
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
        if (d.wait_stall_ns != 0) {
            const uint64_t s0 = real_ns();
            while (real_ns() - s0 < d.wait_stall_ns) {
            }
            if (d.hold_completions) {
                errno = ETIME;
                d.dev_ns += real_ns() - t0;
                d.last_real = real_ns();
                return -1;
            }
        }
        if (d.hold_completions) {
            d.dev_ns += real_ns() - t0;
            d.last_real = real_ns();
            return 0;
        }
        uint32_t posted_this_wait = 0;
        auto post_ready = [&]() {
            size_t i = 0;
            while (i < d.pending.size()) {
                if (d.max_complete != 0 && posted_this_wait >= d.max_complete) break;
                if (d.pending[i].ctime <= d.vnow) {
                    const PendingRead pr = d.pending[i];
                    d.pending.erase(d.pending.begin() + static_cast<long>(i));
                    const uint64_t f0 = real_ns();
                    const uint64_t block = pr.off / HM_ENGRAM_BLOCK_BYTES;
                    uint8_t *page = reinterpret_cast<uint8_t *>(pr.addr);
                    int32_t res = static_cast<int32_t>(pr.len);
                    if (d.fault != FAULT_NONE && !d.fault_triggered &&
                        pr.seq == d.fault_nth) {
                        d.fault_triggered = true;
                        if (d.fault == FAULT_SHORT) {
                            fill_page(page, block, false, false);
                            res = static_cast<int32_t>(pr.len / 2);
                        } else if (d.fault == FAULT_ERR) {
                            res = -EIO;
                        } else if (d.fault == FAULT_BADPAD) {
                            fill_page(page, block, true, false);
                        } else {
                            fill_page(page, block, false, true);
                        }
                    } else {
                        fill_page(page, block, false, false);
                    }
                    d.fill_ns += real_ns() - f0;
                    struct io_uring_cqe &cqe = d.cqes[d.cq_tail_v & d.cq_mask_v];
                    cqe.user_data = pr.user_data;
                    cqe.res = res;
                    cqe.flags = 0;
                    ++d.cq_tail_v;
                    ++d.completions;
                    ++posted_this_wait;
                    d.last_user_data = pr.user_data;
                    if (d.malformed_cqe_mode != 0 && !d.malformed_injected &&
                        d.completions >= d.malformed_at_completion) {
                        struct io_uring_cqe &bad =
                            d.cqes[d.cq_tail_v & d.cq_mask_v];
                        bad.user_data =
                            d.malformed_cqe_mode == 1
                                ? static_cast<uint64_t>(d.sq_entries_v) + 17ULL
                                : d.last_user_data;
                        bad.res = static_cast<int32_t>(HM_ENGRAM_BLOCK_BYTES);
                        bad.flags = 0;
                        ++d.cq_tail_v;
                        d.malformed_injected = true;
                    }
                } else {
                    ++i;
                }
            }
        };
        post_ready();
        if (d.cq_tail_v == d.cq_head_v && !d.pending.empty()) {
            uint64_t soonest = UINT64_MAX;
            for (const PendingRead &pr : d.pending)
                soonest = std::min(soonest, pr.ctime);
            d.vnow = soonest;
            post_ready();
        }
        if (posted_this_wait == 0 && d.pending.empty() &&
            d.empty_wait_spin_ns != 0) {
            const uint64_t s0 = real_ns();
            while (real_ns() - s0 < d.empty_wait_spin_ns) {
            }
        }
    }

    d.dev_ns += real_ns() - t0;
    d.last_real = real_ns();
    return ret;
}

// ------------------------------------------------------------------ fixtures
struct Fixture {
    std::string name;
    uint32_t token_count = 512;
    uint32_t chunk_rows = 256;
    std::vector<uint64_t> rows;
};

static const uint64_t kBlocks = 8533480ULL;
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

// A distinct fixture whose blocks are far away from the cold/window fixtures.
static Fixture make_nextgood(const char *name, uint32_t tokens) {
    Fixture f;
    f.name = name;
    f.token_count = tokens;
    f.rows.resize(static_cast<size_t>(tokens) * HM_ENGRAM_COLS_PER_RANK);
    for (size_t i = 0; i < f.rows.size(); ++i) {
        const uint64_t block = 7000000ULL + static_cast<uint64_t>(i / 15u) * 37ULL;
        f.rows[i] = block * HM_ENGRAM_ROWS_PER_BLOCK + (i % 15u);
    }
    return f;
}

// ------------------------------------------------------------------- harness
struct CaseCfg {
    std::string name;
    const Fixture *fx = nullptr;
    const Fixture *next_fx = nullptr;
    uint32_t chunk_rows = 256;
    uint32_t qd = 64;
    bool use_row_sink = true;
    bool tier1 = false;
    uint32_t tier1_cap = 4096;
    std::vector<uint64_t> tier1_seed_rows;
    bool tier0 = false;
    uint64_t tier0_start = 0, tier0_count = 0;
    bool reader_null = false;
    bool poison = false;
    bool cancel_before = false;
    int cancel_at_chunk = -1;          // legacy: set flag + return 1
    int cb_abort_at_chunk = -1;        // return 1, optionally set flag
    bool cb_abort_set_flag = true;
    int cb_cancel_flag_at_chunk = -1;  // set flag, return 0
    int bad_layout_pos = -1;
    FaultKind fault = FAULT_NONE;
    uint64_t fault_nth = 0;
    uint64_t timeout_ns = 0;
    // Boundary controls.
    uint32_t max_complete = 0;
    uint64_t wait_stall_ns = 0;
    uint64_t empty_wait_spin_ns = 0;
    bool hold_completions = false;
    SubmitMode submit_mode = SUBMIT_NORMAL;
    unsigned submit_partial_count = 0;
    int submit_fault_at_call = -1;
    int malformed_cqe_mode = 0;
    uint64_t malformed_at_completion = 0;
    // Follow-up call on the same reader.
    bool next_call = false;
    bool next_uses_same_fixture = false;
};

struct CallOut {
    std::string label;
    int status = 0;
    uint32_t final_ready = 0;
    std::vector<uint32_t> published;
    std::vector<uint64_t> pub_vnow;
    int cancelled_flag = 0;
    uint64_t cb_bad = 0;
    uint64_t cb_rows = 0;
    int cb_max_depth = 0;
    int cb_reentry_violation = 0;
    uint32_t cb_first_bad_ready = 0;
    uint64_t oracle_bad = 0;
    uint64_t scattered = 0;
    std::string sink_sha;
    std::string tier1_sha;
    uint64_t submissions = 0;
    uint64_t submitted_bytes = 0;
    uint64_t completions_posted = 0;
    uint64_t submit_calls = 0;
    uint64_t pending_after = 0;
    uint64_t queued_after = 0;
    uint64_t cq_backlog_after = 0;
    uint64_t distinct_offsets = 0;
    uint64_t offsets_sha = 0;
    uint64_t offsets_first_sha = 0;
    bool fault_triggered = false;
    bool malformed_injected = false;
    bool reader_failed = false;
    uint64_t slot_active = 0;
    uint64_t slot_hash = 0;
    uint64_t prog_reqs_size = 0;
    uint64_t prog_blocks_size = 0;
    uint64_t ring_sq_head = 0, ring_sq_tail = 0;
    uint64_t ring_cq_head = 0, ring_cq_tail = 0;
    uint64_t wall_ns = 0;
    uint64_t dev_ns = 0;
    uint64_t host_ns = 0;
    uint64_t first_submit_ns = 0;
    uint64_t rss_delta_kb = 0;
    uint64_t reader_vec_bytes = 0;
    uint64_t retained_used = 0;
    uint64_t retained_cap = 0;
    uint64_t row_reps_used = 0;
    std::vector<uint64_t> chunk_nz;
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

struct CbCtx {
    CallOut *out = nullptr;
    const std::vector<uint64_t> *rows = nullptr;
    const std::vector<hm_engram_row_t> *row_sink = nullptr;
    const std::vector<uint8_t> *flat_sink = nullptr;
    bool use_row_sink = true;
    int *ord = nullptr;
    uint32_t *cancel = nullptr;
    int abort_at = -1;
    bool abort_set_flag = true;
    int cancel_flag_at = -1;
    uint32_t prev_ready = 0;
    int depth = 0;
};

static int on_chunk_cb(uint32_t ready, void *ctx) {
    CbCtx *c = static_cast<CbCtx *>(ctx);
    CallOut *o = c->out;
    if (c->depth > 0) o->cb_reentry_violation = 1;
    ++c->depth;
    if (c->depth > o->cb_max_depth) o->cb_max_depth = c->depth;
    o->published.push_back(ready);
    g_dev.sync_vclock();
    o->pub_vnow.push_back(g_dev.vnow);
    // Caller consumption check: every newly published row must already hold
    // exactly the expected row id and payload at the moment of the callback.
    const size_t begin = static_cast<size_t>(c->prev_ready) * HM_ENGRAM_COLS_PER_RANK;
    const size_t end = std::min<size_t>(
        static_cast<size_t>(ready) * HM_ENGRAM_COLS_PER_RANK, c->rows->size());
    for (size_t i = begin; i < end; ++i) {
        const uint64_t row = (*c->rows)[i];
        uint8_t want[HM_ENGRAM_ROW_SLOT_BYTES];
        row_content(row, want);
        const uint8_t *pay = nullptr;
        if (c->use_row_sink) {
            const auto &rs = (*c->row_sink)[i];
            if (rs.local_row != row) {
                if (o->cb_bad == 0) o->cb_first_bad_ready = ready;
                ++o->cb_bad;
            }
            pay = rs.payload;
        } else {
            pay = c->flat_sink->data() + i * HM_ENGRAM_ROW_SLOT_BYTES;
        }
        if (std::memcmp(pay, want, HM_ENGRAM_ROW_SLOT_BYTES) != 0) {
            if (o->cb_bad == 0) o->cb_first_bad_ready = ready;
            ++o->cb_bad;
        }
        ++o->cb_rows;
    }
    c->prev_ready = ready;
    const int ord = (*c->ord)++;
    int rc = 0;
    if (c->abort_at >= 0 && ord == c->abort_at) {
        if (c->abort_set_flag) __atomic_store_n(c->cancel, 1u, __ATOMIC_RELEASE);
        rc = 1;
    } else if (c->cancel_flag_at >= 0 && ord == c->cancel_flag_at) {
        __atomic_store_n(c->cancel, 1u, __ATOMIC_RELEASE);
    }
    --c->depth;
    return rc;
}

static CallOut run_one(const CaseCfg &cfg, Reader *rd, const Fixture &fx,
                       const std::vector<uint64_t> &rows,
                       hm_engram_tier0_t *tier0, hm_engram_cache_t *tier1,
                       bool first_call, const std::string &label) {
    CallOut out;
    out.label = label;
    const size_t total = rows.size();
    std::vector<hm_engram_row_t> row_sink;
    std::vector<uint8_t> flat_sink;
    if (cfg.use_row_sink) {
        row_sink.assign(total, hm_engram_row_t{});
    } else {
        flat_sink.assign(total * HM_ENGRAM_ROW_SLOT_BYTES, 0);
    }
    uint32_t cancel = (first_call && cfg.cancel_before) ? 1u : 0u;
    int publish_ord = 0;
    CbCtx cb;
    cb.out = &out;
    cb.rows = &rows;
    cb.row_sink = &row_sink;
    cb.flat_sink = &flat_sink;
    cb.use_row_sink = cfg.use_row_sink;
    cb.ord = &publish_ord;
    cb.cancel = &cancel;
    cb.abort_at = first_call ? cfg.cb_abort_at_chunk : -1;
    cb.abort_set_flag = cfg.cb_abort_set_flag;
    cb.cancel_flag_at = first_call ? cfg.cb_cancel_flag_at_chunk : -1;
    // Legacy cancel_at_chunk sets the flag and returns 1.
    if (first_call && cfg.cancel_at_chunk >= 0) {
        cb.abort_at = cfg.cancel_at_chunk;
        cb.abort_set_flag = true;
    }
    hm_engram_reader_t *reader = cfg.reader_null ? nullptr : &rd->r;
    uint32_t ready_rows = 0xdeadbeefu;
    const uint64_t rss0 = read_rss_kb();
    const uint64_t t_enter = real_ns();
    if (first_call) {
        g_dev.begin(t_enter);
    } else {
        g_dev.t_enter = t_enter;
        g_dev.sync_vclock();
    }
    hm_transport_status_t st;
    if (cfg.use_row_sink) {
        st = hm_engram_gather_8col_progressive(
            reader, tier0, tier1, rows.data(), fx.token_count, cfg.chunk_rows,
            row_sink.data(), cfg.timeout_ns, &ready_rows, on_chunk_cb, &cb,
            &cancel);
    } else {
        st = hm_engram_gather_8col_progressive_flat(
            reader, tier0, tier1, rows.data(), fx.token_count, cfg.chunk_rows,
            flat_sink.data(), cfg.timeout_ns, &ready_rows, on_chunk_cb, &cb,
            &cancel);
    }
    const uint64_t t_exit = real_ns();
    g_dev.sync_vclock();

    out.status = static_cast<int>(st);
    out.final_ready = __atomic_load_n(&ready_rows, __ATOMIC_ACQUIRE);
    out.cancelled_flag = __atomic_load_n(&cancel, __ATOMIC_ACQUIRE);
    out.submissions = g_dev.submissions;
    out.submitted_bytes = g_dev.submitted_bytes;
    out.completions_posted = g_dev.completions;
    out.submit_calls = g_dev.submit_calls;
    out.pending_after = g_dev.pending.size();
    out.queued_after = static_cast<uint64_t>(g_dev.sq_tail_v - g_dev.sq_head_v);
    out.cq_backlog_after = static_cast<uint64_t>(g_dev.cq_tail_v - g_dev.cq_head_v);
    out.fault_triggered = g_dev.fault_triggered;
    out.malformed_injected = g_dev.malformed_injected;
    out.ring_sq_head = g_dev.sq_head_v;
    out.ring_sq_tail = g_dev.sq_tail_v;
    out.ring_cq_head = g_dev.cq_head_v;
    out.ring_cq_tail = g_dev.cq_tail_v;
    out.wall_ns = t_exit - t_enter;
    out.dev_ns = g_dev.dev_ns;
    out.host_ns = out.wall_ns > out.dev_ns ? out.wall_ns - out.dev_ns : 0;
    out.first_submit_ns = g_dev.saw_submit ? g_dev.first_submit_rel : 0;
    out.rss_delta_kb = read_rss_kb() > rss0 ? read_rss_kb() - rss0 : 0;
    if (rd != nullptr) {
        out.reader_vec_bytes = rd->vec_bytes() + rd->new_vec_bytes();
        out.reader_failed = rd->r.failed;
#ifdef HM_HAS_RETAIN
        out.retained_used = rd->r.prog_retain_pages.size();
        out.retained_cap = rd->r.prog_retain_pages.capacity();
        out.row_reps_used = rd->r.prog_row_used;
#endif
        uint64_t sh = 1469598103934665603ULL;
        for (uint32_t v : rd->r.prog_slot_block) {
            if (v != UINT32_MAX) ++out.slot_active;
            sh ^= static_cast<uint64_t>(v);
            sh *= 1099511628211ULL;
        }
        out.slot_hash = sh;
        out.prog_reqs_size = rd->r.prog_reqs.size();
        out.prog_blocks_size = rd->r.prog_blocks.size();
    }
    {
        Sha256 h;
        for (uint64_t o : g_dev.offsets) h.update(&o, sizeof(o));
        out.offsets_sha = hex_prefix64(h.hex());
        std::vector<uint64_t> sorted = g_dev.offsets;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        out.distinct_offsets = sorted.size();
        std::unordered_set<uint64_t> seen;
        Sha256 fh;
        for (uint64_t o : g_dev.offsets) {
            if (!seen.insert(o).second) continue;
            fh.update(&o, sizeof(o));
        }
        out.offsets_first_sha = hex_prefix64(fh.hex());
    }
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

    // Absolute oracle: every non-zero scattered slot must hold row_content(row)
    // for the row id the gather was asked for, independent of the other arm.
    for (size_t i = 0; i < total; ++i) {
        const uint64_t want_row = rows[i];
        const uint8_t *pay;
        if (cfg.use_row_sink) {
            const uint64_t lr = row_sink[i].local_row;
            pay = row_sink[i].payload;
            if (lr != 0 && lr != want_row) ++out.oracle_bad;
        } else {
            pay = flat_sink.data() + i * HM_ENGRAM_ROW_SLOT_BYTES;
        }
        bool nz = false;
        for (size_t k = 0; k < HM_ENGRAM_ROW_SLOT_BYTES; ++k) nz |= pay[k] != 0;
        if (!nz) continue;
        ++out.scattered;
        uint8_t want[HM_ENGRAM_ROW_SLOT_BYTES];
        row_content(want_row, want);
        if (std::memcmp(pay, want, HM_ENGRAM_ROW_SLOT_BYTES) != 0) ++out.oracle_bad;
    }
    // Per-chunk nonzero counts for partial-publication localization.
    {
        const size_t per_chunk =
            static_cast<size_t>(HM_ENGRAM_COLS_PER_RANK) * fx.chunk_rows;
        const size_t nchunks = (total + per_chunk - 1) / per_chunk;
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t b = c * per_chunk;
            const size_t e = std::min(b + per_chunk, total);
            uint64_t nz = 0;
            for (size_t i = b; i < e; ++i) {
                if (cfg.use_row_sink) {
                    const uint8_t *lr =
                        reinterpret_cast<const uint8_t *>(&row_sink[i].local_row);
                    for (size_t k = 0; k < sizeof(uint64_t); ++k) nz += lr[k] != 0;
                    for (size_t k = 0; k < HM_ENGRAM_ROW_SLOT_BYTES; ++k)
                        nz += row_sink[i].payload[k] != 0;
                } else {
                    const uint8_t *p =
                        flat_sink.data() + i * HM_ENGRAM_ROW_SLOT_BYTES;
                    for (size_t k = 0; k < HM_ENGRAM_ROW_SLOT_BYTES; ++k)
                        nz += p[k] != 0;
                }
            }
            out.chunk_nz.push_back(nz);
        }
    }
    return out;
}

static void print_call(const CallOut &r, const char *arm) {
    std::printf(
        "call=%s arm=%s status=%d ready=%u pub_n=%zu pub_seq=", r.label.c_str(), arm,
        r.status, r.final_ready, r.published.size());
    for (size_t i = 0; i < r.published.size() && i < 64; ++i)
        std::printf("%s%u", i ? "," : "", r.published[i]);
    if (r.published.size() > 64) std::printf(",..");
    std::printf(
        " cancel=%d cb_bad=%llu cb_rows=%llu cb_first_bad=%u cb_depth=%d "
        "cb_reentry=%d oracle=%llu scattered=%llu subs=%llu bytes=%llu "
        "comps=%llu submit_calls=%llu pending=%llu queued=%llu cqback=%llu "
        "reader_failed=%d slot_active=%llu slot_hash=%016llx reqs=%llu "
        "blocks=%llu ring_sq=%llu/%llu ring_cq=%llu/%llu distinct=%llu "
        "retained_used=%llu retained_cap=%llu row_reps=%llu "
        "offhash=%016llx offfirst=%016llx fault=%d malformed=%d "
        "first_submit_ns=%llu wall_ns=%llu dev_ns=%llu host_ns=%llu "
        "tier1=%s sink=%s\n",
        r.cancelled_flag,
        static_cast<unsigned long long>(r.cb_bad),
        static_cast<unsigned long long>(r.cb_rows), r.cb_first_bad_ready,
        r.cb_max_depth, r.cb_reentry_violation,
        static_cast<unsigned long long>(r.oracle_bad),
        static_cast<unsigned long long>(r.scattered),
        static_cast<unsigned long long>(r.submissions),
        static_cast<unsigned long long>(r.submitted_bytes),
        static_cast<unsigned long long>(r.completions_posted),
        static_cast<unsigned long long>(r.submit_calls),
        static_cast<unsigned long long>(r.pending_after),
        static_cast<unsigned long long>(r.queued_after),
        static_cast<unsigned long long>(r.cq_backlog_after),
        r.reader_failed ? 1 : 0,
        static_cast<unsigned long long>(r.slot_active),
        static_cast<unsigned long long>(r.slot_hash),
        static_cast<unsigned long long>(r.prog_reqs_size),
        static_cast<unsigned long long>(r.prog_blocks_size),
        static_cast<unsigned long long>(r.ring_sq_head),
        static_cast<unsigned long long>(r.ring_sq_tail),
        static_cast<unsigned long long>(r.ring_cq_head),
        static_cast<unsigned long long>(r.ring_cq_tail),
        static_cast<unsigned long long>(r.distinct_offsets),
        static_cast<unsigned long long>(r.retained_used),
        static_cast<unsigned long long>(r.retained_cap),
        static_cast<unsigned long long>(r.row_reps_used),
        static_cast<unsigned long long>(r.offsets_sha),
        static_cast<unsigned long long>(r.offsets_first_sha),
        r.fault_triggered ? 1 : 0, r.malformed_injected ? 1 : 0,
        static_cast<unsigned long long>(r.first_submit_ns),
        static_cast<unsigned long long>(r.wall_ns),
        static_cast<unsigned long long>(r.dev_ns),
        static_cast<unsigned long long>(r.host_ns),
        r.tier1_sha.c_str(), r.sink_sha.c_str());
    std::printf("chunks call=%s arm=%s nz=", r.label.c_str(), arm);
    for (size_t i = 0; i < r.chunk_nz.size(); ++i)
        std::printf("%s%llu", i ? "," : "",
                    static_cast<unsigned long long>(r.chunk_nz[i]));
    std::printf("\n");
}

static void configure_device(const CaseCfg &cfg, bool first_call) {
    if (first_call) {
        g_dev.reset_counters();
    } else {
        g_dev.reset_call_counters_keep_ring();
    }
    g_dev.fault = cfg.fault;
    g_dev.fault_nth = cfg.fault_nth;
    g_dev.max_complete = cfg.max_complete;
    g_dev.wait_stall_ns = cfg.wait_stall_ns;
    g_dev.empty_wait_spin_ns = cfg.empty_wait_spin_ns;
    g_dev.hold_completions = cfg.hold_completions;
    g_dev.submit_mode = cfg.submit_mode;
    g_dev.submit_partial_count = cfg.submit_partial_count;
    g_dev.submit_fault_at_call = cfg.submit_fault_at_call;
    g_dev.malformed_cqe_mode = cfg.malformed_cqe_mode;
    g_dev.malformed_at_completion = cfg.malformed_at_completion;
    g_dev.latency_ns = 0;
}

static void run_case(const CaseCfg &cfg, const char *arm) {
    const Fixture &fx = *cfg.fx;
    std::vector<uint64_t> rows = fx.rows;
    if (cfg.bad_layout_pos >= 0) {
        const size_t pos = static_cast<size_t>(cfg.bad_layout_pos);
        if (pos < rows.size()) rows[pos] = kRowLimit + 1;
    }
    Reader rd;
    rd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, cfg.qd);
    if (cfg.poison) rd.r.failed = true;

    hm_engram_cache_t *tier1 = nullptr;
    if (cfg.tier1) {
        hm_engram_cache_config_t cc{};
        cc.layer_id = 1;
        cc.capacity_rows = cfg.tier1_cap;
        if (hm_engram_cache_create(&cc, &tier1) != HM_TRANSPORT_OK) {
            std::printf("call=%s/%s arm=%s setup_error=tier1\n", cfg.name.c_str(),
                        "first", arm);
            return;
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
            std::printf("call=%s/%s arm=%s setup_error=tier0\n", cfg.name.c_str(),
                        "first", arm);
            hm_engram_cache_destroy(tier1);
            return;
        }
        for (uint64_t i = 0; i < cfg.tier0_count; ++i) {
            row_content(cfg.tier0_start + i,
                        tier0->rows.data() + i * HM_ENGRAM_ROW_SLOT_BYTES);
        }
        tier0->state.store(2, std::memory_order_release);
    }

    configure_device(cfg, true);
    CallOut first = run_one(cfg, &rd, fx, rows, tier0, tier1, true,
                            cfg.name + "/first");
    print_call(first, arm);

    if (cfg.next_call) {
        const Fixture &nfx = cfg.next_fx ? *cfg.next_fx : *cfg.fx;
        std::vector<uint64_t> nrows = nfx.rows;
        if (!cfg.next_uses_same_fixture && cfg.next_fx == nullptr) {
            // Caller asked for the default follow-up fixture.
            static Fixture nextgood = make_nextgood("nextgood", 4);
            nrows = nextgood.rows;
        }
        const Fixture *use_fx = cfg.next_fx ? &nfx : &fx;
        if (!cfg.next_uses_same_fixture && cfg.next_fx == nullptr) {
            static Fixture nextgood = make_nextgood("nextgood", 4);
            use_fx = &nextgood;
        }
        CaseCfg ncfg = cfg;
        ncfg.chunk_rows = 256;  // fresh follow-up call uses the default chunk
        ncfg.fault = FAULT_NONE;
        ncfg.timeout_ns = 0;
        ncfg.max_complete = 0;
        ncfg.wait_stall_ns = 0;
        ncfg.empty_wait_spin_ns = 0;
        ncfg.hold_completions = false;
        ncfg.submit_mode = SUBMIT_NORMAL;
        ncfg.submit_fault_at_call = -1;
        ncfg.malformed_cqe_mode = 0;
        ncfg.cb_abort_at_chunk = -1;
        ncfg.cancel_at_chunk = -1;
        ncfg.cb_cancel_flag_at_chunk = -1;
        ncfg.cancel_before = false;
        ncfg.tier1 = false;
        ncfg.tier0 = false;
        configure_device(ncfg, false);
        g_dev.latency_ns = 0;
        CallOut next = run_one(ncfg, &rd, *use_fx, nrows, nullptr, nullptr, false,
                               cfg.name + "/next");
        print_call(next, arm);
    }

    if (tier0) hm_engram_tier0_destroy(tier0);
    if (tier1) hm_engram_cache_destroy(tier1);
}

static void print_measure(const CallOut &r, const char *arm, int rep) {
    std::printf(
        "time call=%s arm=%s rep=%d first_submit_ns=%llu wall_ns=%llu "
        "dev_ns=%llu host_ns=%llu subs=%llu bytes=%llu distinct=%llu "
        "vec_bytes=%llu retained_used=%llu retained_cap=%llu row_reps=%llu "
        "rss_delta_kb=%llu\n",
        r.label.c_str(), arm, rep,
        static_cast<unsigned long long>(r.first_submit_ns),
        static_cast<unsigned long long>(r.wall_ns),
        static_cast<unsigned long long>(r.dev_ns),
        static_cast<unsigned long long>(r.host_ns),
        static_cast<unsigned long long>(r.submissions),
        static_cast<unsigned long long>(r.submitted_bytes),
        static_cast<unsigned long long>(r.distinct_offsets),
        static_cast<unsigned long long>(r.reader_vec_bytes),
        static_cast<unsigned long long>(r.retained_used),
        static_cast<unsigned long long>(r.retained_cap),
        static_cast<unsigned long long>(r.row_reps_used),
        static_cast<unsigned long long>(r.rss_delta_kb));
}

#ifndef HM_ARM_NAME
#define HM_ARM_NAME "unknown"
#endif

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "matrix";
    int reps = 1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    std::printf("arm=%s mode=%s\n", HM_ARM_NAME, mode.c_str());

    if (mode == "measure") {
        Fixture f512 = make_uniform("cold512", 512, 0xC01D512ULL);
        Fixture f8192 = make_uniform("cold8192", 8192, 0xC01D8192ULL);
        const Fixture *fs[2] = {&f512, &f8192};
        Reader rd;
        rd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, 64);
        for (int k = 0; k < 2; ++k) {
            CaseCfg c;
            c.name = fs[k]->name;
            c.fx = fs[k];
            c.use_row_sink = false;
            for (int rep = 0; rep < reps; ++rep) {
                configure_device(c, true);
                CallOut r = run_one(c, &rd, *fs[k], fs[k]->rows, nullptr, nullptr,
                                    true, fs[k]->name);
                print_measure(r, HM_ARM_NAME, rep);
            }
        }
        return 0;
    }

    if (mode == "reentry") {
        Fixture tiny8 = make_uniform("tiny8", 8, 0x708ULL);
        Fixture nextgood = make_nextgood("nextgood", 4);
        Reader rd;
        rd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, 4);
        configure_device(CaseCfg{}, true);
        struct ReentryCtx {
            Reader *rd;
            const Fixture *fx;
            std::vector<uint8_t> inner_flat;
            uint32_t inner_ready = 0xdeadbeefu;
            int inner_status = -999;
            int calls = 0;
        } rctx;
        rctx.rd = &rd;
        rctx.fx = &nextgood;
        rctx.inner_flat.assign(size_t(nextgood.token_count) *
                                   HM_ENGRAM_COLS_PER_RANK *
                                   HM_ENGRAM_ROW_SLOT_BYTES,
                               0);
        auto reentry_cb = [](uint32_t ready, void *vctx) -> int {
            ReentryCtx *c = static_cast<ReentryCtx *>(vctx);
            ++c->calls;
            if (c->calls == 1) {
                c->inner_status = static_cast<int>(
                    hm_engram_gather_8col_progressive_flat(
                        &c->rd->r, nullptr, nullptr, c->fx->rows.data(),
                        c->fx->token_count, 256, c->inner_flat.data(), 0,
                        &c->inner_ready, nullptr, nullptr, nullptr));
            }
            (void)ready;
            return 0;
        };
        std::vector<hm_engram_row_t> out(
            tiny8.rows.size());
        uint32_t ready = 0;
        uint32_t cancel = 0;
        uint64_t t0 = real_ns();
        g_dev.begin(t0);
        int st = static_cast<int>(hm_engram_gather_8col_progressive(
            &rd.r, nullptr, nullptr, tiny8.rows.data(), tiny8.token_count, 1,
            out.data(), 0, &ready, reentry_cb, &rctx, &cancel));
        std::printf(
            "reentry arm=%s outer_status=%d outer_ready=%u inner_status=%d "
            "inner_ready=%u calls=%d reader_failed=%d pending=%llu "
            "slot_active=%llu\n",
            HM_ARM_NAME, st, ready, rctx.inner_status, rctx.inner_ready,
            rctx.calls, rd.r.failed ? 1 : 0,
            static_cast<unsigned long long>(g_dev.pending.size()), 0ULL);
        return 0;
    }

    if (mode == "minimal") {
        Fixture cold512 = make_uniform("cold512", 512, 0xC01D512ULL);
        Fixture tiny8 = make_uniform("tiny8", 8, 0x708ULL);
        Fixture tiny2 = make_uniform("tiny2", 2, 0x702ULL);
        Fixture allsame2;
        allsame2.name = "allsame2";
        allsame2.token_count = 2;
        allsame2.chunk_rows = 1;
        allsame2.rows.assign(2u * HM_ENGRAM_COLS_PER_RANK, 12345ULL);
        Fixture nextgood = make_nextgood("nextgood", 4);
        std::vector<CaseCfg> cases;
        {
            CaseCfg c; c.name = "min/badlayout_late64";
            c.fx = &cold512; c.use_row_sink = false; c.bad_layout_pos = 2048;
            cases.push_back(c);
            CaseCfg d; d.name = "min/badlayout_fine_publish";
            d.fx = &tiny8; d.use_row_sink = false; d.chunk_rows = 1;
            d.bad_layout_pos = 63;
            cases.push_back(d);
            CaseCfg e; e.name = "min/badlayout_tiny_timeout_reuse";
            e.fx = &tiny2; e.use_row_sink = false; e.chunk_rows = 1;
            e.qd = 1; e.bad_layout_pos = 8;
            e.timeout_ns = 1000000ULL; e.wait_stall_ns = 3000000ULL;
            e.hold_completions = true; e.next_call = true; e.next_fx = &nextgood;
            cases.push_back(e);
            CaseCfg f; f.name = "min/topupfault_tiny";
            f.fx = &allsame2; f.use_row_sink = false; f.chunk_rows = 1;
            f.fault = FAULT_ERR; f.fault_nth = 1;
            f.next_call = true; f.next_fx = &nextgood;
            cases.push_back(f);
            CaseCfg g; g.name = "min/malformed_slotpad";
            g.fx = &tiny8; g.use_row_sink = false; g.chunk_rows = 8;
            g.fault = FAULT_BADSLOT; g.fault_nth = 0;
            cases.push_back(g);
            CaseCfg h; h.name = "min/malformed_cqe_slot";
            h.fx = &cold512; h.use_row_sink = false;
            h.malformed_cqe_mode = 1; h.malformed_at_completion = 1;
            cases.push_back(h);
        }
        for (const CaseCfg &c : cases) run_case(c, HM_ARM_NAME);
        return 0;
    }

    if (mode == "submitlast") {
        Fixture cold512 = make_uniform("cold512", 512, 0xC01D512ULL);
        Fixture dup8192 = make_window("dup8192", 8192, 2000000ULL, 8192ULL, 0xD0B8192ULL);
        Fixture nextgood = make_nextgood("nextgood", 4);
        const Fixture *fxs[2] = {&cold512, &dup8192};
        for (const Fixture *fp : fxs) {
            const Fixture &fx = *fp;
            Reader rd;
            rd.init(kBlocks * HM_ENGRAM_BLOCK_BYTES, 64);
            CaseCfg probe;
            probe.name = std::string("probe/") + fx.name;
            probe.fx = &fx;
            probe.use_row_sink = false;
            configure_device(probe, true);
            CallOut pr = run_one(probe, &rd, fx, fx.rows, nullptr, nullptr, true,
                                 probe.name);
            const uint64_t last = pr.submit_calls;
            std::printf("probe fixture=%s arm=%s submit_calls=%llu subs=%llu\n",
                        fx.name.c_str(), HM_ARM_NAME,
                        static_cast<unsigned long long>(last),
                        static_cast<unsigned long long>(pr.submissions));
            for (SubmitMode sm : {SUBMIT_PARTIAL, SUBMIT_EINTR, SUBMIT_EIO}) {
                const char *nm = sm == SUBMIT_PARTIAL ? "partial" :
                                 sm == SUBMIT_EINTR ? "eintr" : "eio";
                const uint64_t calls[2] = {uint64_t{1}, last};
                for (uint64_t at : calls) {
                    if (at == last && last == 1ULL && at == 1ULL) {
                        CaseCfg c;
                        c.name = std::string("submitlast/") + fx.name + "/" + nm +
                                 "/call1";
                        c.fx = &fx;
                        c.use_row_sink = false;
                        c.submit_mode = sm;
                        c.submit_partial_count = 7;
                        c.submit_fault_at_call = 1;
                        c.timeout_ns = 2000000ULL;
                        c.empty_wait_spin_ns = 3000000ULL;
                        c.next_call = true;
                        c.next_fx = &nextgood;
                        run_case(c, HM_ARM_NAME);
                        break;
                    }
                    CaseCfg c;
                    c.name = std::string("submitlast/") + fx.name + "/" + nm +
                             "/call" + std::to_string(at);
                    c.fx = &fx;
                    c.use_row_sink = false;
                    c.submit_mode = sm;
                    c.submit_partial_count = 7;
                    c.submit_fault_at_call = static_cast<int>(at);
                    c.timeout_ns = 2000000ULL;
                    c.empty_wait_spin_ns = 3000000ULL;
                    c.next_call = true;
                    c.next_fx = &nextgood;
                    run_case(c, HM_ARM_NAME);
                }
            }
        }
        return 0;
    }

    if (mode == "matrix") {
        Fixture cold512 = make_uniform("cold512", 512, 0xC01D512ULL);
        Fixture cold8192 = make_uniform("cold8192", 8192, 0xC01D8192ULL);
        Fixture dup512 = make_window("dup512", 512, 1000000ULL, 512ULL, 0xD0B512ULL);
        Fixture dup8192 = make_window("dup8192", 8192, 2000000ULL, 8192ULL, 0xD0B8192ULL);
        Fixture tiny8 = make_uniform("tiny8", 8, 0x708ULL);
        Fixture tiny2 = make_uniform("tiny2", 2, 0x702ULL);
        Fixture allsame2;
        allsame2.name = "allsame2";
        allsame2.token_count = 2;
        allsame2.chunk_rows = 1;
        allsame2.rows.assign(2u * HM_ENGRAM_COLS_PER_RANK, 12345ULL);
        Fixture nextgood = make_nextgood("nextgood", 4);

        std::vector<CaseCfg> cases;

        // 1. Baseline controls (success paths).
        {
            CaseCfg c; c.name = "ok/cold512"; c.fx = &cold512; c.use_row_sink = false;
            cases.push_back(c);
            CaseCfg d; d.name = "ok/dup512"; d.fx = &dup512; d.use_row_sink = false;
            cases.push_back(d);
            CaseCfg e; e.name = "ok/cold512/rowsink"; e.fx = &cold512;
            cases.push_back(e);
            CaseCfg f; f.name = "ok/dup512/tier1"; f.fx = &dup512; f.tier1 = true;
            f.tier1_cap = 4096; f.use_row_sink = false;
            cases.push_back(f);
            CaseCfg g; g.name = "ok/cold512/partial_complete";
            g.fx = &cold512; g.use_row_sink = false; g.chunk_rows = 64;
            g.qd = 64; g.max_complete = 1;
            cases.push_back(g);
        }

        // 2. Bad layout at every chunk position: chunk 0, chunk 1 (64 reads in
        //    mc13's 512-row/256-chunk fixture), middle, last chunk, plus a
        //    fine-chunked fixture that exposes late partial publication.
        for (uint32_t pos : {0u, 2048u, 4096u, 4095u}) {
            CaseCfg c; c.name = "badlayout/cold512/pos" + std::to_string(pos);
            c.fx = &cold512; c.use_row_sink = false; c.bad_layout_pos = static_cast<int>(pos);
            cases.push_back(c);
        }
        {
            CaseCfg c; c.name = "badlayout/cold8192/pos_mid";
            c.fx = &cold8192; c.use_row_sink = false; c.bad_layout_pos = 32768;
            cases.push_back(c);
            CaseCfg d; d.name = "badlayout/cold8192/pos_last";
            d.fx = &cold8192; d.use_row_sink = false; d.bad_layout_pos = 65535;
            cases.push_back(d);
            CaseCfg e; e.name = "badlayout/fine_chunks/last";
            e.fx = &tiny8; e.use_row_sink = false; e.chunk_rows = 1;
            e.bad_layout_pos = 63;
            cases.push_back(e);
        }
        // Bad layout with a small timeout and pending reads held by the device:
        // exposes drain-vs-deadline and reader-reuse/slot-reuse behavior.
        {
            CaseCfg c; c.name = "badlayout/timeout_drain/next_reuse";
            c.fx = &cold512; c.use_row_sink = false; c.bad_layout_pos = 2048;
            c.timeout_ns = 1000000ULL; c.wait_stall_ns = 3000000ULL;
            c.hold_completions = true; c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
            CaseCfg d; d.name = "badlayout/timeout_drain/next_reuse_dup";
            d.fx = &dup512; d.use_row_sink = false; d.bad_layout_pos = 2048;
            d.timeout_ns = 1000000ULL; d.wait_stall_ns = 3000000ULL;
            d.hold_completions = true; d.next_call = true; d.next_fx = &nextgood;
            cases.push_back(d);
        }
        // Smallest counterexample candidate: 2 tokens, 1-row chunks, qd=1,
        // bad row in chunk 1, pending read held past deadline, then next call.
        {
            CaseCfg c; c.name = "badlayout/tiny_timeout/next_reuse";
            c.fx = &tiny2; c.use_row_sink = false; c.chunk_rows = 1;
            c.qd = 1; c.bad_layout_pos = 8;
            c.timeout_ns = 1000000ULL; c.wait_stall_ns = 3000000ULL;
            c.hold_completions = true; c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
        }
        // Bad layout followed by a normal call on the same reader, no timeout.
        {
            CaseCfg c; c.name = "badlayout/reuse_after_ok_drain";
            c.fx = &cold512; c.use_row_sink = false; c.bad_layout_pos = 2048;
            c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
        }

        // 3. Read faults: short, error, trailing pad, malformed slot pad.
        for (FaultKind fk : {FAULT_SHORT, FAULT_ERR, FAULT_BADPAD, FAULT_BADSLOT}) {
            const char *nm = fk == FAULT_SHORT ? "short" :
                             fk == FAULT_ERR ? "err" :
                             fk == FAULT_BADPAD ? "badpad" : "badslot";
            for (uint64_t nth : {0ULL, 35ULL, 500ULL, 1500ULL}) {
                CaseCfg c; c.name = std::string("fault/") + nm + "/" +
                                     std::to_string(nth);
                c.fx = &cold8192; c.use_row_sink = false;
                c.fault = fk; c.fault_nth = nth;
                c.next_call = true; c.next_fx = &nextgood;
                cases.push_back(c);
            }
        }
        // Smallest top-up fault: two chunks share one block. Original reads it
        // once (seq 0); streaming reads it in chunk 0 and top-ups in chunk 1
        // (seq 1). A fault on seq 1 fails only the streaming arm.
        {
            CaseCfg c; c.name = "topupfault/tiny_same/err/1";
            c.fx = &allsame2; c.use_row_sink = false; c.chunk_rows = 1;
            c.fault = FAULT_ERR; c.fault_nth = 1;
            c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
            CaseCfg d; d.name = "topupfault/tiny_same/badslot/1";
            d.fx = &allsame2; d.use_row_sink = false; d.chunk_rows = 1;
            d.fault = FAULT_BADSLOT; d.fault_nth = 1;
            d.next_call = true; d.next_fx = &nextgood;
            cases.push_back(d);
            CaseCfg e; e.name = "topupfault/tiny_same/ok";
            e.fx = &allsame2; e.use_row_sink = false; e.chunk_rows = 1;
            cases.push_back(e);
        }
        // Top-up fault on the duplicate fixture: candidate reads extra blocks.
        for (uint64_t nth : {34ULL, 35ULL, 36ULL, 69ULL}) {
            CaseCfg c; c.name = "topupfault/dup512/err/" + std::to_string(nth);
            c.fx = &dup512; c.use_row_sink = false;
            c.fault = FAULT_ERR; c.fault_nth = nth;
            c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
            CaseCfg d; d.name = "topupfault/dup512/badslot/" + std::to_string(nth);
            d.fx = &dup512; d.use_row_sink = false;
            d.fault = FAULT_BADSLOT; d.fault_nth = nth;
            d.next_call = true; d.next_fx = &nextgood;
            cases.push_back(d);
        }
        // Late duplicate block with the first read completing before the late
        // chunk is prepared: top-up read path with no injected fault and with
        // a malformed slot in the top-up page.
        {
            CaseCfg c; c.name = "late/dup512/ok";
            c.fx = &dup512; c.use_row_sink = false;
            cases.push_back(c);
            CaseCfg d; d.name = "late/dup8192/ok";
            d.fx = &dup8192; d.use_row_sink = false;
            cases.push_back(d);
        }
        // Restore original read set for duplicate 8192 including fault and
        // retry cases: first read, early duplicate positions, last read.
        for (FaultKind fk : {FAULT_SHORT, FAULT_ERR, FAULT_BADPAD, FAULT_BADSLOT}) {
            const char *nm = fk == FAULT_SHORT ? "short" :
                             fk == FAULT_ERR ? "err" :
                             fk == FAULT_BADPAD ? "badpad" : "badslot";
            for (uint64_t nth : {0ULL, 35ULL, 36ULL, 69ULL, 546ULL}) {
                CaseCfg c; c.name = std::string("dup8192fault/") + nm + "/" +
                                     std::to_string(nth);
                c.fx = &dup8192; c.use_row_sink = false;
                c.fault = fk; c.fault_nth = nth;
                c.next_call = true; c.next_fx = &nextgood;
                cases.push_back(c);
            }
        }
        // Invalid late layout on dup8192 last row and with Tier-1 seeded.
        {
            CaseCfg c; c.name = "badlayout/dup8192/pos_last";
            c.fx = &dup8192; c.use_row_sink = false; c.bad_layout_pos = 65535;
            c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
            CaseCfg d; d.name = "badlayout/cold512/tier1_pos2048";
            d.fx = &cold512; d.use_row_sink = false; d.bad_layout_pos = 2048;
            d.tier1 = true; d.tier1_cap = 4096;
            d.next_call = true; d.next_fx = &nextgood;
            cases.push_back(d);
        }

        // 4. Interrupted submission at first and second submit call.
        for (SubmitMode sm : {SUBMIT_PARTIAL, SUBMIT_EINTR, SUBMIT_EIO}) {
            const char *nm = sm == SUBMIT_PARTIAL ? "partial" :
                             sm == SUBMIT_EINTR ? "eintr" : "eio";
            for (int at : {1, 2}) {
                CaseCfg c; c.name = std::string("submit/") + nm + "/call" +
                                     std::to_string(at);
                c.fx = &cold512; c.use_row_sink = false;
                c.submit_mode = sm;
                c.submit_partial_count = 7;
                c.submit_fault_at_call = at;
                c.timeout_ns = 2000000ULL;
                c.empty_wait_spin_ns = 3000000ULL;
                c.next_call = true; c.next_fx = &nextgood;
                cases.push_back(c);
            }
        }

        // 5. Partial completion / out-of-order completion with callback abort at
        //    every publish position, plus callback cancel-flag-only and legacy
        //    cancel_at_chunk. Use cold fixture chunk_rows=64 (8 chunks) and
        //    max_complete=1 so later-chunk reads are in flight at abort.
        for (int at = 0; at < 8; ++at) {
            CaseCfg c; c.name = "cb_abort/cold512/c" + std::to_string(at);
            c.fx = &cold512; c.use_row_sink = false; c.chunk_rows = 64;
            c.qd = 64; c.max_complete = 1;
            c.cb_abort_at_chunk = at; c.cb_abort_set_flag = false;
            c.next_call = true; c.next_fx = &nextgood;
            cases.push_back(c);
            CaseCfg d; d.name = "cb_abort_flag/cold512/c" + std::to_string(at);
            d.fx = &cold512; d.use_row_sink = false; d.chunk_rows = 64;
            d.qd = 64; d.max_complete = 1;
            d.cb_abort_at_chunk = at; d.cb_abort_set_flag = true;
            d.next_call = true; d.next_fx = &nextgood;
            cases.push_back(d);
            CaseCfg e; e.name = "cb_cancel_flag/cold512/c" + std::to_string(at);
            e.fx = &cold512; e.use_row_sink = false; e.chunk_rows = 64;
            e.qd = 64; e.max_complete = 1;
            e.cb_cancel_flag_at_chunk = at;
            e.next_call = true; e.next_fx = &nextgood;
            cases.push_back(e);
        }
        // Cancel before any I/O and cancel with callback abort on the cached
        // path (no reads).
        {
            CaseCfg c; c.name = "cancel/before";
            c.fx = &cold512; c.use_row_sink = false; c.cancel_before = true;
            cases.push_back(c);
            CaseCfg d; d.name = "cb_abort/allcached/c0";
            d.fx = &tiny8; d.use_row_sink = false; d.tier1 = true;
            d.tier1_cap = 4096; d.tier1_seed_rows = tiny8.rows;
            d.cb_abort_at_chunk = 0; d.cb_abort_set_flag = false;
            cases.push_back(d);
            CaseCfg e; e.name = "cb_abort/allcached/last";
            e.fx = &tiny8; e.use_row_sink = false; e.tier1 = true;
            e.tier1_cap = 4096; e.tier1_seed_rows = tiny8.rows;
            e.cb_abort_at_chunk = 7; e.cb_abort_set_flag = false;
            cases.push_back(e);
        }

        // 6. Timeout/cancel with pending reads.
        {
            CaseCfg c; c.name = "timeout/cold512/tiny";
            c.fx = &cold512; c.use_row_sink = false; c.timeout_ns = 1;
            cases.push_back(c);
            CaseCfg d; d.name = "timeout/held/next_reuse";
            d.fx = &cold512; d.use_row_sink = false; d.timeout_ns = 1000000ULL;
            d.wait_stall_ns = 3000000ULL; d.hold_completions = true;
            d.next_call = true; d.next_fx = &nextgood;
            cases.push_back(d);
        }

        // 7. Malformed CQE slots: out-of-range user_data and duplicate
        //    completion for an already-released slot.
        for (int mode = 1; mode <= 2; ++mode) {
            for (uint64_t at : {1ULL, 32ULL, 64ULL}) {
                CaseCfg c; c.name = std::string("malformed/slotmode") +
                                     std::to_string(mode) + "/at" + std::to_string(at);
                c.fx = &cold512; c.use_row_sink = false;
                c.malformed_cqe_mode = mode;
                c.malformed_at_completion = at;
                c.next_call = true; c.next_fx = &nextgood;
                cases.push_back(c);
            }
        }

        // 8. Poisoned reader: all-cached, chunk0 cached then cold, chunk0 cold.
        {
            CaseCfg c; c.name = "poison/chunk0cold";
            c.fx = &cold512; c.use_row_sink = false; c.poison = true;
            cases.push_back(c);
            CaseCfg d; d.name = "poison/allcached";
            d.fx = &tiny8; d.use_row_sink = false; d.tier1 = true;
            d.tier1_cap = 4096; d.tier1_seed_rows = tiny8.rows;
            d.poison = true;
            cases.push_back(d);
            CaseCfg e; e.name = "poison/chunk0cached_latercold";
            e.fx = &cold512; e.use_row_sink = false; e.chunk_rows = 64;
            e.tier1 = true; e.tier1_cap = 8192;
            for (size_t i = 0; i < 64u * HM_ENGRAM_COLS_PER_RANK; ++i)
                e.tier1_seed_rows.push_back(cold512.rows[i]);
            e.poison = true;
            cases.push_back(e);
        }

        // 9. Malformed slot pad in an otherwise good page (single block).
        {
            CaseCfg c; c.name = "malformed/slotpad/row";
            c.fx = &tiny8; c.use_row_sink = false; c.chunk_rows = 8;
            c.fault = FAULT_BADSLOT; c.fault_nth = 0;
            cases.push_back(c);
        }

        for (const CaseCfg &c : cases) run_case(c, HM_ARM_NAME);
        return 0;
    }

    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
