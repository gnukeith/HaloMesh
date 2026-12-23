#include "engram_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <poll.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace {

uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

int uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return static_cast<int>(syscall(
        __NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}

int uring_register(int fd, unsigned opcode, const void *arg, unsigned nr_args) {
    return static_cast<int>(syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

int uring_enter_ext(
    int fd, unsigned to_submit, unsigned min_complete, unsigned flags,
    const void *arg, size_t argsz) {
    return static_cast<int>(syscall(
        __NR_io_uring_enter, fd, to_submit, min_complete, flags, arg, argsz));
}

/* ========================================================================== */
/* io_uring ring wrapper (direct syscalls, no liburing headers required)      */
/* ========================================================================== */

using hm_transport::IoRing;

void close_io_ring(IoRing &ring) {
    if (ring.sqes) {
        munmap(ring.sqes, ring.sqes_sz);
        ring.sqes = nullptr;
    }
    if (ring.single_mmap) {
        if (ring.sq_map) {
            munmap(ring.sq_map, ring.sq_map_sz);
        }
    } else {
        if (ring.cq_map) {
            munmap(ring.cq_map, ring.cq_map_sz);
        }
        if (ring.sq_map) {
            munmap(ring.sq_map, ring.sq_map_sz);
        }
    }
    ring.sq_map = nullptr;
    ring.cq_map = nullptr;
    if (ring.fd >= 0) {
        close(ring.fd);
        ring.fd = -1;
    }
}

hm_transport_status_t setup_io_ring(IoRing &ring, int fixed_file_fd) {
    std::memset(&ring.params, 0, sizeof(ring.params));
    /*
     * COOP_TASKRUN avoids IPI wakeups while permitting serialized calls across
     * distinct worker threads (e.g. opened at init on main, submitted from a
     * Tokio blocking worker under step_mu), unlike SINGLE_ISSUER which fails
     * with -EEXIST from any non-creator thread.
     */
    ring.params.flags = IORING_SETUP_CQSIZE | IORING_SETUP_COOP_TASKRUN;
    ring.params.cq_entries = 8192;
    int fd = static_cast<int>(syscall(__NR_io_uring_setup, 4096u, &ring.params));
    if (fd < 0 && errno == EINVAL) {
        std::memset(&ring.params, 0, sizeof(ring.params));
        ring.params.flags = IORING_SETUP_CQSIZE;
        ring.params.cq_entries = 8192;
        fd = static_cast<int>(syscall(__NR_io_uring_setup, 4096u, &ring.params));
    }
    if (fd < 0) {
        return HM_TRANSPORT_E_IO;
    }
    ring.fd = fd;
    const struct io_uring_params &p = ring.params;
    ring.sq_entries = p.sq_entries;
    ring.cq_entries = p.cq_entries;
    size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        size_t both = std::max(sq_sz, cq_sz);
        void *ptr = mmap(
            nullptr,
            both,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            ring.fd,
            IORING_OFF_SQ_RING);
        if (ptr == MAP_FAILED) {
            close_io_ring(ring);
            return HM_TRANSPORT_E_IO;
        }
        ring.sq_map = ptr;
        ring.cq_map = ptr;
        ring.sq_map_sz = both;
        ring.cq_map_sz = both;
        ring.single_mmap = true;
    } else {
        void *sq_ptr = mmap(
            nullptr,
            sq_sz,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            ring.fd,
            IORING_OFF_SQ_RING);
        void *cq_ptr = mmap(
            nullptr,
            cq_sz,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            ring.fd,
            IORING_OFF_CQ_RING);
        if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED) {
            if (sq_ptr != MAP_FAILED) {
                munmap(sq_ptr, sq_sz);
            }
            if (cq_ptr != MAP_FAILED) {
                munmap(cq_ptr, cq_sz);
            }
            close_io_ring(ring);
            return HM_TRANSPORT_E_IO;
        }
        ring.sq_map = sq_ptr;
        ring.cq_map = cq_ptr;
        ring.sq_map_sz = sq_sz;
        ring.cq_map_sz = cq_sz;
    }
    ring.sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    ring.sqes = static_cast<struct io_uring_sqe *>(mmap(
        nullptr,
        ring.sqes_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        ring.fd,
        IORING_OFF_SQES));
    if (ring.sqes == MAP_FAILED) {
        ring.sqes = nullptr;
        close_io_ring(ring);
        return HM_TRANSPORT_E_IO;
    }
    char *sq_base = static_cast<char *>(ring.sq_map);
    char *cq_base = static_cast<char *>(ring.cq_map);
    ring.sq_head = reinterpret_cast<unsigned *>(sq_base + p.sq_off.head);
    ring.sq_tail = reinterpret_cast<unsigned *>(sq_base + p.sq_off.tail);
    ring.sq_mask = reinterpret_cast<unsigned *>(sq_base + p.sq_off.ring_mask);
    ring.sq_array = reinterpret_cast<unsigned *>(sq_base + p.sq_off.array);
    ring.cq_head = reinterpret_cast<unsigned *>(cq_base + p.cq_off.head);
    ring.cq_tail = reinterpret_cast<unsigned *>(cq_base + p.cq_off.tail);
    ring.cq_mask = reinterpret_cast<unsigned *>(cq_base + p.cq_off.ring_mask);
    ring.cqes = reinterpret_cast<struct io_uring_cqe *>(cq_base + p.cq_off.cqes);

    int fds[1] = {fixed_file_fd};
    if (uring_register(ring.fd, IORING_REGISTER_FILES, fds, 1) != 0) {
        close_io_ring(ring);
        return HM_TRANSPORT_E_IO;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t submit_and_reap(
    IoRing &ring,
    uint8_t *staging,
    const uint64_t *blocks,
    size_t count,
    uint64_t deadline) {
    if (count == 0) {
        return HM_TRANSPORT_OK;
    }
    if (count > ring.sq_entries) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    if (now_ns() >= deadline) {
        return HM_TRANSPORT_E_TIMEOUT;
    }
    unsigned tail = __atomic_load_n(ring.sq_tail, __ATOMIC_ACQUIRE);
    for (size_t u = 0; u < count; ++u) {
        unsigned idx = tail & *ring.sq_mask;
        struct io_uring_sqe *sqe = &ring.sqes[idx];
        std::memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ_FIXED;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 0;
        sqe->off = blocks[u] * static_cast<uint64_t>(HM_ENGRAM_BLOCK_BYTES);
        sqe->addr = reinterpret_cast<uint64_t>(staging + u * HM_ENGRAM_BLOCK_BYTES);
        sqe->len = HM_ENGRAM_BLOCK_BYTES;
        sqe->buf_index = 0;
        sqe->user_data = static_cast<uint64_t>(u);
        ring.sq_array[idx] = idx;
        ++tail;
    }
    __atomic_store_n(ring.sq_tail, tail, __ATOMIC_RELEASE);
    int submitted = uring_enter(ring.fd, static_cast<unsigned>(count), 0, 0);
    if (submitted < 0 || static_cast<size_t>(submitted) != count) {
        return HM_TRANSPORT_E_IO;
    }
    size_t reaped = 0;
    int first_error = 0;
    while (reaped < count) {
        unsigned cq_head = __atomic_load_n(ring.cq_head, __ATOMIC_RELAXED);
        unsigned cq_tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
        while (cq_head != cq_tail) {
            struct io_uring_cqe *cqe = &ring.cqes[cq_head & *ring.cq_mask];
            uint64_t slot = cqe->user_data;
            if (slot >= count) {
                return HM_TRANSPORT_E_IO;
            }
            if (cqe->res != static_cast<int32_t>(HM_ENGRAM_BLOCK_BYTES) && first_error == 0) {
                first_error = cqe->res >= 0 ? HM_TRANSPORT_E_SHORT_READ : HM_TRANSPORT_E_IO;
            }
            ++reaped;
            ++cq_head;
        }
        __atomic_store_n(ring.cq_head, cq_head, __ATOMIC_RELEASE);
        if (reaped >= count) {
            break;
        }
        uint64_t now = now_ns();
        if (now >= deadline) {
            return HM_TRANSPORT_E_TIMEOUT;
        }
        uint64_t rem_ns = deadline - now;
        struct __kernel_timespec ts;
        ts.tv_sec = static_cast<__s64>(rem_ns / 1000000000ULL);
        ts.tv_nsec = static_cast<__s64>(rem_ns % 1000000000ULL);
        struct io_uring_getevents_arg arg;
        std::memset(&arg, 0, sizeof(arg));
        arg.ts = reinterpret_cast<uint64_t>(&ts);
        int rc = uring_enter_ext(
            ring.fd, 0, 1, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG,
            &arg, sizeof(arg));
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == ETIME || errno == ETIMEDOUT) {
                return HM_TRANSPORT_E_TIMEOUT;
            }
            return HM_TRANSPORT_E_IO;
        }
    }
    return first_error != 0 ? static_cast<hm_transport_status_t>(first_error) : HM_TRANSPORT_OK;
}

/* ========================================================================== */
/* Engram hash constants                                                      */
/* ========================================================================== */

constexpr uint64_t kPrimes[HM_ENGRAM_LAYERS][HM_ENGRAM_COLS] = {
    {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463},
    {16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889},
};

constexpr uint64_t kOffsets[HM_ENGRAM_LAYERS][HM_ENGRAM_COLS] = {
    {0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697,
     128000880, 144001069, 160001276, 176001487, 192001740, 208002017, 224002306,
     240002613, 256002934, 272003273, 288003654, 304004047, 320004446, 336004849,
     352005258, 368005705},
    {0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663,
     128004290, 144004957, 160005626, 176006319, 192007016, 208007727, 224008456,
     240009215, 256009984, 272010765, 288011564, 304012377, 320013196, 336014037,
     352014914, 368015793},
};

constexpr uint64_t kMultipliers[HM_ENGRAM_LAYERS][HM_ENGRAM_MAX_NGRAM_SIZE] = {
    {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
    {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL},
};

constexpr uint64_t kLayerRows[HM_ENGRAM_LAYERS] = {384006168ULL, 384016682ULL};

/* ========================================================================== */
/* S3-FIFO cache internals                                                    */
/* ========================================================================== */

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct TableEntry {
    uint64_t key = 0;
    uint32_t value = 0;
    uint8_t state = 0; /* 0 empty, 1 used */
};

/* Fixed-size open-addressing table. Sized to at least 2x the maximum live
 * entries, so backward-shift deletion needs no rehash or tombstones. */
struct OpenMap {
    std::vector<TableEntry> entries;
    uint32_t mask = 0;
    uint32_t used = 0;

    bool init(uint64_t min_capacity) {
        if (min_capacity > (1ULL << 30)) {
            return false;
        }
        uint32_t cap = 8;
        while (cap < min_capacity) {
            cap <<= 1;
        }
        entries.assign(cap, TableEntry{});
        mask = cap - 1;
        used = 0;
        return true;
    }

    bool find(uint64_t key, uint32_t *value_out) const {
        uint32_t idx = static_cast<uint32_t>(mix64(key)) & mask;
        for (;;) {
            const TableEntry &e = entries[idx];
            if (e.state == 0) {
                return false;
            }
            if (e.state == 1 && e.key == key) {
                if (value_out) {
                    *value_out = e.value;
                }
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    void insert(uint64_t key, uint32_t value) {
        uint32_t idx = static_cast<uint32_t>(mix64(key)) & mask;
        for (;;) {
            TableEntry &e = entries[idx];
            if (e.state == 0) {
                e.key = key;
                e.value = value;
                e.state = 1;
                ++used;
                return;
            }
            if (e.state == 1 && e.key == key) {
                e.value = value;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    bool erase(uint64_t key) {
        uint32_t idx = static_cast<uint32_t>(mix64(key)) & mask;
        for (;;) {
            TableEntry &e = entries[idx];
            if (e.state == 0) {
                return false;
            }
            if (e.state == 1 && e.key == key) {
                uint32_t hole = idx;
                uint32_t cur = (hole + 1) & mask;
                while (entries[cur].state == 1) {
                    uint32_t home =
                        static_cast<uint32_t>(mix64(entries[cur].key)) & mask;
                    if (((cur - home) & mask) >= ((cur - hole) & mask)) {
                        entries[hole] = entries[cur];
                        entries[cur].state = 0;
                        hole = cur;
                    }
                    cur = (cur + 1) & mask;
                }
                entries[hole].state = 0;
                --used;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct CacheSlot {
    uint64_t key = 0;
    uint8_t payload[HM_ENGRAM_ROW_SLOT_BYTES]{};
    uint8_t freq = 0;
    uint8_t queue = 0; /* 0 free, 1 small, 2 main */
    int32_t prev = -1;
    int32_t next = -1;
};

struct GhostEntry {
    uint64_t key = 0;
    bool active = false;
    int32_t prev = -1;
    int32_t next = -1;
};

}  // namespace

struct hm_engram_hash_state {
    std::vector<uint32_t> token_map_owned;
    const uint32_t *token_map = nullptr;
    uint32_t token_map_len = 0;
    uint32_t pad_compressed = 0;
    uint32_t compressed_vocab_size = 0;
    uint64_t pos = 0;
    int64_t hist[3] = {0, 0, 0};
};

namespace {

void destroy_engram_reader(hm_engram_reader_t *reader) {
    if (reader == nullptr) {
        return;
    }
    close_io_ring(reader->ring);
    if (reader->staging != nullptr) {
        munmap(reader->staging, reader->staging_bytes);
        reader->staging = nullptr;
    }
    if (reader->file_fd >= 0) {
        close(reader->file_fd);
        reader->file_fd = -1;
    }
    delete reader;
}

}  // namespace

struct hm_engram_tier0 {
    uint32_t layer_idx = 0;
    uint32_t rank = 0;
    uint32_t ngram_idx = 0;
    uint64_t local_row_start = 0;
    uint64_t row_count = 0;
    std::vector<uint8_t> rows;
    /* 0 = unready/failed, 1 = loading, 2 = immutable ready handle. */
    std::atomic<uint8_t> state{0};
};

struct hm_engram_cache {
    uint32_t layer_id = 0;
    uint32_t capacity = 0;
    uint32_t small_cap = 0;
    uint32_t main_cap = 0;
    uint32_t ghost_cap = 0;
    std::vector<CacheSlot> slots;
    std::vector<int32_t> free_stack;
    int32_t small_head = -1;
    int32_t small_tail = -1;
    int32_t main_head = -1;
    int32_t main_tail = -1;
    uint32_t small_len = 0;
    uint32_t main_len = 0;
    OpenMap map;
    std::vector<GhostEntry> ghost_ring;
    int32_t ghost_head = -1;
    int32_t ghost_tail = -1;
    std::vector<int32_t> ghost_free;
    uint32_t ghost_count = 0;
    OpenMap ghost_map;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
    uint64_t promotions = 0;
    uint64_t ghost_hits = 0;
};

namespace {

void list_push_tail(CacheSlot *slots, int32_t &head, int32_t &tail, uint32_t &len, int32_t idx, uint8_t queue) {
    CacheSlot &slot = slots[idx];
    slot.queue = queue;
    slot.prev = tail;
    slot.next = -1;
    if (tail >= 0) {
        slots[tail].next = idx;
    } else {
        head = idx;
    }
    tail = idx;
    ++len;
}

void list_remove(CacheSlot *slots, int32_t &head, int32_t &tail, uint32_t &len, int32_t idx) {
    CacheSlot &slot = slots[idx];
    if (slot.prev >= 0) {
        slots[slot.prev].next = slot.next;
    } else {
        head = slot.next;
    }
    if (slot.next >= 0) {
        slots[slot.next].prev = slot.prev;
    } else {
        tail = slot.prev;
    }
    slot.prev = -1;
    slot.next = -1;
    slot.queue = 0;
    if (len > 0) {
        --len;
    }
}

void free_slot(hm_engram_cache_t *cache, int32_t idx) {
    cache->slots[idx].key = 0;
    cache->slots[idx].freq = 0;
    cache->slots[idx].queue = 0;
    cache->slots[idx].prev = -1;
    cache->slots[idx].next = -1;
    cache->free_stack.push_back(idx);
}

void ghost_add(hm_engram_cache_t *cache, uint64_t key) {
    if (cache->ghost_cap == 0 || cache->ghost_map.find(key, nullptr) ||
        cache->ghost_ring.empty()) {
        return;
    }
    if (cache->ghost_count >= cache->ghost_cap) {
        int32_t old = cache->ghost_head;
        if (old < 0) {
            return;
        }
        GhostEntry &oe = cache->ghost_ring[old];
        cache->ghost_map.erase(oe.key);
        cache->ghost_head = oe.next;
        if (cache->ghost_head >= 0) {
            cache->ghost_ring[cache->ghost_head].prev = -1;
        } else {
            cache->ghost_tail = -1;
        }
        oe.active = false;
        oe.prev = -1;
        oe.next = -1;
        cache->ghost_free.push_back(old);
        if (cache->ghost_count > 0) {
            --cache->ghost_count;
        }
    }
    if (cache->ghost_free.empty()) {
        return;
    }
    int32_t idx = cache->ghost_free.back();
    cache->ghost_free.pop_back();
    GhostEntry &e = cache->ghost_ring[static_cast<size_t>(idx)];
    e.key = key;
    e.active = true;
    e.prev = cache->ghost_tail;
    e.next = -1;
    if (cache->ghost_tail >= 0) {
        cache->ghost_ring[static_cast<size_t>(cache->ghost_tail)].next = idx;
    } else {
        cache->ghost_head = idx;
    }
    cache->ghost_tail = idx;
    cache->ghost_map.insert(key, static_cast<uint32_t>(idx));
    ++cache->ghost_count;
}

bool ghost_take(hm_engram_cache_t *cache, uint64_t key) {
    uint32_t idx = 0;
    if (!cache->ghost_map.find(key, &idx)) {
        return false;
    }
    if (idx >= cache->ghost_ring.size()) {
        cache->ghost_map.erase(key);
        return false;
    }
    GhostEntry &e = cache->ghost_ring[idx];
    if (!e.active || e.key != key) {
        cache->ghost_map.erase(key);
        return false;
    }
    if (e.prev >= 0) {
        cache->ghost_ring[static_cast<size_t>(e.prev)].next = e.next;
    } else {
        cache->ghost_head = e.next;
    }
    if (e.next >= 0) {
        cache->ghost_ring[static_cast<size_t>(e.next)].prev = e.prev;
    } else {
        cache->ghost_tail = e.prev;
    }
    e.active = false;
    e.prev = -1;
    e.next = -1;
    cache->ghost_free.push_back(static_cast<int32_t>(idx));
    cache->ghost_map.erase(key);
    if (cache->ghost_count > 0) {
        --cache->ghost_count;
    }
    return true;
}

void evict_main_one(hm_engram_cache_t *cache) {
    if (cache->main_len == 0) {
        return;
    }
    int32_t idx = cache->main_head;
    CacheSlot &slot = cache->slots[idx];
    if (slot.freq > 0) {
        --slot.freq;
        list_remove(cache->slots.data(), cache->main_head, cache->main_tail, cache->main_len, idx);
        list_push_tail(cache->slots.data(), cache->main_head, cache->main_tail, cache->main_len, idx, 2);
    } else {
        uint64_t key = slot.key;
        list_remove(cache->slots.data(), cache->main_head, cache->main_tail, cache->main_len, idx);
        cache->map.erase(key);
        free_slot(cache, idx);
        ++cache->evictions;
    }
}

void ensure_main_space(hm_engram_cache_t *cache) {
    while (cache->main_len >= cache->main_cap && cache->main_len > 0) {
        evict_main_one(cache);
    }
}

void evict_small_one(hm_engram_cache_t *cache) {
    if (cache->small_len == 0) {
        return;
    }
    int32_t idx = cache->small_head;
    CacheSlot &slot = cache->slots[idx];
    if (slot.freq > 1) {
        list_remove(cache->slots.data(), cache->small_head, cache->small_tail, cache->small_len, idx);
        ensure_main_space(cache);
        list_push_tail(cache->slots.data(), cache->main_head, cache->main_tail, cache->main_len, idx, 2);
        ++cache->promotions;
    } else {
        uint64_t key = slot.key;
        list_remove(cache->slots.data(), cache->small_head, cache->small_tail, cache->small_len, idx);
        cache->map.erase(key);
        ghost_add(cache, key);
        free_slot(cache, idx);
        ++cache->evictions;
    }
}

int32_t alloc_cache_slot(hm_engram_cache_t *cache) {
    if (cache->free_stack.empty()) {
        return -1;
    }
    int32_t idx = cache->free_stack.back();
    cache->free_stack.pop_back();
    return idx;
}

}  // namespace

// Sorting by row groups both equal rows and their containing disk pages.
// Only page indices for the current staging batch need additional storage.
hm_transport_status_t hm_engram_reader::read_pending(hm_engram_row_t *out, uint64_t timeout_ns) {
    std::sort(row_order.begin(), row_order.end(),
              [](const RowRequest &a, const RowRequest &b) { return a.row < b.row; });
    const size_t batch_max = std::min(staging_slots, ring.sq_entries);
    if (!batch_max) return HM_TRANSPORT_E_IO;
    const uint64_t start = now_ns();
    const uint64_t timeout = timeout_ns == 0 ? 5000000000ULL : timeout_ns;
    const uint64_t deadline = start + std::min(timeout, UINT64_MAX - start);
    size_t next = 0;
    while (next < row_order.size()) {
        blocks_scratch.clear();
        block_run_start.clear();
        while (next < row_order.size() && blocks_scratch.size() < batch_max) {
            const uint64_t block = row_order[next].row / HM_ENGRAM_ROWS_PER_BLOCK;
            blocks_scratch.push_back(block);
            block_run_start.push_back(next);
            do {
                ++next;
            } while (next < row_order.size() &&
                     row_order[next].row / HM_ENGRAM_ROWS_PER_BLOCK == block);
        }
        block_run_start.push_back(next);
        hm_transport_status_t st = submit_and_reap(
            ring, staging, blocks_scratch.data(), blocks_scratch.size(), deadline);
        if (st != HM_TRANSPORT_OK) {
            failed = true;
            return st;
        }
        for (size_t k = 0; k < blocks_scratch.size(); ++k) {
            const uint8_t *page = staging + k * HM_ENGRAM_BLOCK_BYTES;
            const uint8_t *trail = page + HM_ENGRAM_ROWS_PER_BLOCK * HM_ENGRAM_ROW_SLOT_BYTES;
            for (uint32_t p = 0; p < HM_ENGRAM_TRAILING_PAD_BYTES; ++p) {
                if (trail[p] != 0) {
                    failed = true;
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
            size_t pos = block_run_start[k];
            const size_t end = block_run_start[k + 1];
            while (pos < end) {
                const uint64_t row = row_order[pos].row;
                const uint8_t *payload = page + (row % HM_ENGRAM_ROWS_PER_BLOCK) * HM_ENGRAM_ROW_SLOT_BYTES;
                for (uint32_t p = 0; p < HM_ENGRAM_SLOT_PAD_BYTES; ++p) {
                    if (payload[HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES + p] != 0) {
                        failed = true;
                        return HM_TRANSPORT_E_BAD_LAYOUT;
                    }
                }
                do {
                    auto &dst = out[row_order[pos++].index];
                    dst.local_row = row;
                    std::memcpy(dst.payload, payload, HM_ENGRAM_ROW_SLOT_BYTES);
                } while (pos < end && row_order[pos].row == row);
            }
        }
    }
    return HM_TRANSPORT_OK;
}

extern "C" {

/* ========================================================================== */
/* Engram reader                                                              */
/* ========================================================================== */

hm_transport_status_t hm_engram_reader_open(
    const char *path,
    uint32_t staging_slots,
    hm_engram_reader_t **out_reader) {
    if (path == nullptr || out_reader == nullptr || staging_slots == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_reader = nullptr;
    struct ReaderGuard {
        hm_engram_reader_t *reader;
        ~ReaderGuard() {
            if (reader != nullptr) {
                destroy_engram_reader(reader);
            }
        }
    };
    ReaderGuard guard{nullptr};
    try {
        hm_engram_reader_t *reader = new (std::nothrow) hm_engram_reader();
        if (!reader) {
            return HM_TRANSPORT_E_IO;
        }
        guard.reader = reader;
        int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            return HM_TRANSPORT_E_IO;
        }
        reader->file_fd = fd;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0 ||
            (static_cast<uint64_t>(st.st_size) % HM_ENGRAM_BLOCK_BYTES) != 0) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        reader->file_size = static_cast<uint64_t>(st.st_size);
        reader->staging_slots = staging_slots;
        if (static_cast<uint64_t>(staging_slots) * HM_ENGRAM_BLOCK_BYTES > (1ULL << 30)) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        reader->staging_bytes = static_cast<size_t>(staging_slots) * HM_ENGRAM_BLOCK_BYTES;
        reader->staging = static_cast<uint8_t *>(mmap(
            nullptr,
            reader->staging_bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0));
        if (reader->staging == MAP_FAILED) {
            reader->staging = nullptr;
            return HM_TRANSPORT_E_IO;
        }
        hm_transport_status_t st_ring = setup_io_ring(reader->ring, fd);
        if (st_ring != HM_TRANSPORT_OK) {
            return st_ring;
        }
        struct iovec iov;
        iov.iov_base = reader->staging;
        iov.iov_len = reader->staging_bytes;
        if (uring_register(reader->ring.fd, IORING_REGISTER_BUFFERS, &iov, 1) != 0) {
            return HM_TRANSPORT_E_IO;
        }
        // Reserve the full runtime prefill batch, including repeated cold rows.
        reader->row_order.reserve(4096u * HM_ENGRAM_COLS_PER_RANK);
        size_t batch_max = std::min(staging_slots, reader->ring.sq_entries);
        reader->blocks_scratch.reserve(batch_max);
        reader->block_run_start.reserve(batch_max + 1);
        hm_engram_reader_t *result = guard.reader;
        guard.reader = nullptr;
        *out_reader = result;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_IO;
    }
}

void hm_engram_reader_close(hm_engram_reader_t *reader) {
    destroy_engram_reader(reader);
}

hm_transport_status_t hm_engram_reader_read_rows(
    hm_engram_reader_t *reader,
    const uint64_t *local_rows,
    uint32_t row_count,
    hm_engram_row_t *out_rows,
    uint64_t timeout_ns) {
    if (reader == nullptr || local_rows == nullptr || out_rows == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (row_count == 0) {
        return HM_TRANSPORT_OK;
    }
    try {
        if (reader->failed) {
            return HM_TRANSPORT_E_FATAL;
        }
        if (row_count > reader->row_limit()) return HM_TRANSPORT_E_BAD_LAYOUT;
        reader->row_order.clear();
        reader->row_order.reserve(row_count);
        for (uint32_t i = 0; i < row_count; ++i) {
            if (local_rows[i] >= reader->row_limit()) return HM_TRANSPORT_E_BAD_LAYOUT;
            reader->row_order.push_back({local_rows[i], i});
        }
        return reader->read_pending(out_rows, timeout_ns);
    } catch (...) {
        return HM_TRANSPORT_E_IO;
    }
}

/* ========================================================================== */
/* NgramHashState                                                             */
/* ========================================================================== */

hm_transport_status_t hm_engram_hash_state_create(
    const hm_engram_hash_config_t *config,
    hm_engram_hash_state_t **out_state) {
    if (config == nullptr || out_state == nullptr || config->token_map == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_state = nullptr;
    try {
        if (config->token_map_len != HM_ENGRAM_RAW_VOCAB ||
            config->compressed_vocab_size != HM_ENGRAM_COMPRESSED_VOCAB ||
            config->pad_token_id >= config->token_map_len) {
            return HM_TRANSPORT_E_HASH;
        }
        std::vector<uint8_t> seen(config->compressed_vocab_size, 0);
        uint32_t distinct = 0;
        for (uint32_t i = 0; i < config->token_map_len; ++i) {
            uint32_t v = config->token_map[i];
            if (v >= config->compressed_vocab_size) {
                return HM_TRANSPORT_E_HASH;
            }
            if (!seen[v]) {
                seen[v] = 1;
                ++distinct;
            }
        }
        if (distinct != config->compressed_vocab_size) {
            return HM_TRANSPORT_E_HASH;
        }
        std::unique_ptr<hm_engram_hash_state_t> state(
            new (std::nothrow) hm_engram_hash_state());
        if (!state) {
            return HM_TRANSPORT_E_HASH;
        }
        state->token_map_owned.assign(
            config->token_map, config->token_map + config->token_map_len);
        state->token_map = state->token_map_owned.data();
        state->token_map_len = config->token_map_len;
        state->compressed_vocab_size = config->compressed_vocab_size;
        state->pad_compressed = state->token_map_owned[config->pad_token_id];
        state->pos = 0;
        state->hist[0] = state->hist[1] = state->hist[2] = 0;
        *out_state = state.release();
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_HASH;
    }
}

void hm_engram_hash_state_destroy(hm_engram_hash_state_t *state) {
    delete state;
}

hm_transport_status_t hm_engram_hash_state_reset(hm_engram_hash_state_t *state) {
    if (state == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    state->pos = 0;
    state->hist[0] = state->hist[1] = state->hist[2] = 0;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hash_state_push(
    hm_engram_hash_state_t *state,
    uint32_t raw_token_id,
    int token_valid,
    hm_engram_hash_row_t *out_row) {
    if (state == nullptr || out_row == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        if (raw_token_id >= state->token_map_len) {
            return HM_TRANSPORT_E_HASH;
        }
        int64_t compressed = token_valid ? static_cast<int64_t>(state->token_map[raw_token_id])
                                         : static_cast<int64_t>(HM_ENGRAM_DEAD);
        int64_t tok[HM_ENGRAM_MAX_NGRAM_SIZE];
        bool blocked = false;
        for (uint32_t shift = 0; shift < HM_ENGRAM_MAX_NGRAM_SIZE; ++shift) {
            int64_t src = 0;
            if (shift == 0) {
                src = compressed;
            } else if (state->pos >= shift) {
                src = state->hist[shift - 1];
            }
            blocked = blocked || (state->pos < shift) || (src == HM_ENGRAM_DEAD);
            tok[shift] = blocked ? static_cast<int64_t>(state->pad_compressed) : src;
        }
        for (uint32_t layer = 0; layer < HM_ENGRAM_LAYERS; ++layer) {
            uint64_t rolling = static_cast<uint64_t>(tok[0]) *
                               kMultipliers[layer][0];
            for (uint32_t i = 1; i < HM_ENGRAM_MAX_NGRAM_SIZE; ++i) {
                rolling ^= static_cast<uint64_t>(tok[i]) * kMultipliers[layer][i];
                uint32_t ngram_idx = i - 1;
                for (uint32_t head = 0; head < HM_ENGRAM_N_HEADS; ++head) {
                    uint32_t col = ngram_idx * HM_ENGRAM_N_HEADS + head;
                    uint64_t rem = rolling % kPrimes[layer][col];
                    uint64_t row_id = kOffsets[layer][col] + rem;
                    if (row_id >= (1ULL << 32)) {
                        return HM_TRANSPORT_E_HASH;
                    }
                    out_row->row_id[layer][col] = static_cast<uint32_t>(row_id);
                }
            }
        }
        state->hist[2] = state->hist[1];
        state->hist[1] = state->hist[0];
        state->hist[0] = compressed;
        ++state->pos;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_HASH;
    }
}

uint32_t hm_engram_column_owner(uint32_t col) {
    if (col >= HM_ENGRAM_COLS) {
        return UINT32_MAX;
    }
    uint32_t ngram_idx = col / HM_ENGRAM_N_HEADS;
    uint32_t head = col % HM_ENGRAM_N_HEADS;
    return (head + ngram_idx + 2u) % HM_RDMA_WORLD_SIZE;
}

uint32_t hm_engram_column_local_index(uint32_t col) {
    if (col >= HM_ENGRAM_COLS) {
        return UINT32_MAX;
    }
    uint32_t owner = hm_engram_column_owner(col);
    uint32_t local = 0;
    for (uint32_t c = 0; c < col; ++c) {
        if (hm_engram_column_owner(c) == owner) {
            ++local;
        }
    }
    return local;
}

uint32_t hm_engram_global_column(uint32_t rank, uint32_t local_index) {
    if (rank >= HM_RDMA_WORLD_SIZE) {
        return UINT32_MAX;
    }
    uint32_t seen = 0;
    for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
        if (hm_engram_column_owner(col) != rank) {
            continue;
        }
        if (seen == local_index) {
            return col;
        }
        ++seen;
    }
    return UINT32_MAX;
}

uint32_t hm_engram_layer_id(uint32_t layer_idx) {
    if (layer_idx == 0) {
        return 1;
    }
    if (layer_idx == 1) {
        return 14;
    }
    return 0;
}

uint64_t hm_engram_bucket_prime(uint32_t layer_idx, uint32_t col) {
    if (layer_idx >= HM_ENGRAM_LAYERS || col >= HM_ENGRAM_COLS) {
        return 0;
    }
    return kPrimes[layer_idx][col];
}

uint64_t hm_engram_bucket_offset(uint32_t layer_idx, uint32_t col) {
    if (layer_idx >= HM_ENGRAM_LAYERS || col >= HM_ENGRAM_COLS) {
        return 0;
    }
    return kOffsets[layer_idx][col];
}

uint64_t hm_engram_layer_row_count(uint32_t layer_idx) {
    if (layer_idx >= HM_ENGRAM_LAYERS) {
        return 0;
    }
    return kLayerRows[layer_idx];
}

uint64_t hm_engram_family_local_row_start(
    uint32_t layer_idx, uint32_t rank, uint32_t ngram_idx) {
    if (layer_idx >= HM_ENGRAM_LAYERS || rank >= HM_RDMA_WORLD_SIZE ||
        ngram_idx >= HM_ENGRAM_MAX_NGRAM_SIZE - 1) {
        return 0;
    }
    uint64_t cursor = 0;
    for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
        if (hm_engram_column_owner(col) != rank) {
            continue;
        }
        if (col / HM_ENGRAM_N_HEADS == ngram_idx) {
            return cursor;
        }
        cursor += kPrimes[layer_idx][col];
    }
    return 0;
}

uint64_t hm_engram_family_local_row_count(
    uint32_t layer_idx, uint32_t rank, uint32_t ngram_idx) {
    if (layer_idx >= HM_ENGRAM_LAYERS || rank >= HM_RDMA_WORLD_SIZE ||
        ngram_idx >= HM_ENGRAM_MAX_NGRAM_SIZE - 1) {
        return 0;
    }
    uint64_t rows = 0;
    for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
        if (hm_engram_column_owner(col) == rank &&
            col / HM_ENGRAM_N_HEADS == ngram_idx) {
            rows += kPrimes[layer_idx][col];
        }
    }
    return rows;
}

/* ========================================================================== */
/* S3-FIFO hot-row cache                                                      */
/* ========================================================================== */

hm_transport_status_t hm_engram_cache_create(
    const hm_engram_cache_config_t *config,
    hm_engram_cache_t **out_cache) {
    if (config == nullptr || out_cache == nullptr || config->capacity_rows < 2) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_cache = nullptr;
    try {
        uint32_t capacity = config->capacity_rows;
        if (capacity > 10000000u) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        uint32_t small_rows = config->small_rows == 0 ? std::max<uint32_t>(1, capacity / 10)
                                                      : config->small_rows;
        uint32_t ghost_rows = config->ghost_rows == 0 ? std::max<uint32_t>(1, capacity / 4)
                                                      : config->ghost_rows;
        if (small_rows == 0 || small_rows >= capacity || ghost_rows == 0) {
            return HM_TRANSPORT_E_INVALID;
        }
        if (static_cast<uint64_t>(ghost_rows) > static_cast<uint64_t>(capacity) * 4u ||
            static_cast<uint64_t>(ghost_rows) * 2u + 8u > (1ULL << 30)) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        std::unique_ptr<hm_engram_cache_t> cache(
            new (std::nothrow) hm_engram_cache());
        if (!cache) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        cache->layer_id = config->layer_id;
        cache->capacity = capacity;
        cache->small_cap = small_rows;
        cache->main_cap = capacity - small_rows;
        cache->ghost_cap = ghost_rows;
        cache->slots.resize(capacity);
        cache->free_stack.reserve(capacity);
        for (uint32_t i = 0; i < capacity; ++i) {
            cache->slots[i].key = 0;
            cache->slots[i].prev = -1;
            cache->slots[i].next = -1;
            cache->free_stack.push_back(static_cast<int32_t>(capacity - 1 - i));
        }
        if (!cache->map.init(static_cast<uint64_t>(capacity) * 2u + 8u)) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        cache->ghost_ring.resize(ghost_rows);
        cache->ghost_free.reserve(ghost_rows);
        for (uint32_t i = 0; i < ghost_rows; ++i) {
            cache->ghost_free.push_back(static_cast<int32_t>(ghost_rows - 1 - i));
        }
        if (!cache->ghost_map.init(static_cast<uint64_t>(ghost_rows) * 2u + 8u)) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        *out_cache = cache.release();
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

void hm_engram_cache_destroy(hm_engram_cache_t *cache) {
    delete cache;
}

hm_transport_status_t hm_engram_cache_lookup(
    hm_engram_cache_t *cache,
    uint64_t row_id,
    uint8_t *payload_out,
    int *hit_out) {
    if (cache == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        uint32_t slot_idx = 0;
        if (!cache->map.find(row_id, &slot_idx)) {
            ++cache->misses;
            if (hit_out) {
                *hit_out = 0;
            }
            return HM_TRANSPORT_OK;
        }
        if (slot_idx >= cache->slots.size()) {
            return HM_TRANSPORT_E_FATAL;
        }
        CacheSlot &slot = cache->slots[slot_idx];
        ++cache->hits;
        if (slot.freq < 3) {
            ++slot.freq;
        }
        if (slot.queue == 1 && slot.freq >= 2) {
            list_remove(cache->slots.data(), cache->small_head, cache->small_tail, cache->small_len, static_cast<int32_t>(slot_idx));
            ensure_main_space(cache);
            list_push_tail(cache->slots.data(), cache->main_head, cache->main_tail, cache->main_len, static_cast<int32_t>(slot_idx), 2);
            ++cache->promotions;
        }
        if (payload_out) {
            std::memcpy(payload_out, slot.payload, HM_ENGRAM_ROW_SLOT_BYTES);
        }
        if (hit_out) {
            *hit_out = 1;
        }
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_FATAL;
    }
}

hm_transport_status_t hm_engram_cache_put(
    hm_engram_cache_t *cache,
    uint64_t row_id,
    const uint8_t *payload) {
    if (cache == nullptr || payload == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        uint32_t existing = 0;
        if (cache->map.find(row_id, &existing) && existing < cache->slots.size()) {
            CacheSlot &slot = cache->slots[existing];
            std::memcpy(slot.payload, payload, HM_ENGRAM_ROW_SLOT_BYTES);
            if (slot.freq < 3) {
                ++slot.freq;
            }
            return HM_TRANSPORT_OK;
        }
        bool from_ghost = ghost_take(cache, row_id);
        if (from_ghost) {
            ++cache->ghost_hits;
            ensure_main_space(cache);
            int32_t idx = alloc_cache_slot(cache);
            if (idx < 0) {
                return HM_TRANSPORT_E_FATAL;
            }
            CacheSlot &slot = cache->slots[idx];
            slot.key = row_id;
            std::memcpy(slot.payload, payload, HM_ENGRAM_ROW_SLOT_BYTES);
            slot.freq = 1;
            slot.prev = -1;
            slot.next = -1;
            list_push_tail(cache->slots.data(), cache->main_head, cache->main_tail, cache->main_len, idx, 2);
            cache->map.insert(row_id, static_cast<uint32_t>(idx));
            ++cache->inserts;
            return HM_TRANSPORT_OK;
        }
        while (cache->small_len >= cache->small_cap) {
            evict_small_one(cache);
        }
        int32_t idx = alloc_cache_slot(cache);
        if (idx < 0) {
            return HM_TRANSPORT_E_FATAL;
        }
        CacheSlot &slot = cache->slots[idx];
        slot.key = row_id;
        std::memcpy(slot.payload, payload, HM_ENGRAM_ROW_SLOT_BYTES);
        slot.freq = 1;
        slot.prev = -1;
        slot.next = -1;
        list_push_tail(cache->slots.data(), cache->small_head, cache->small_tail, cache->small_len, idx, 1);
        cache->map.insert(row_id, static_cast<uint32_t>(idx));
        ++cache->inserts;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_FATAL;
    }
}

hm_transport_status_t hm_engram_cache_stats(
    const hm_engram_cache_t *cache,
    hm_engram_cache_stats_t *out_stats) {
    if (cache == nullptr || out_stats == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->hits = cache->hits;
    out_stats->misses = cache->misses;
    out_stats->inserts = cache->inserts;
    out_stats->evictions = cache->evictions;
    out_stats->promotions = cache->promotions;
    out_stats->ghost_hits = cache->ghost_hits;
    out_stats->rows = cache->small_len + cache->main_len;
    out_stats->small_rows = cache->small_len;
    out_stats->main_rows = cache->main_len;
    out_stats->ghost_rows = cache->ghost_map.used;
    return HM_TRANSPORT_OK;
}

/* ========================================================================== */
/* Engram Tier-0 pinned 4-gram rows and 8-column gather                       */
/* ========================================================================== */

hm_transport_status_t hm_engram_tier0_create(
    const hm_engram_tier0_config_t *config,
    hm_engram_tier0_t **out_tier0) {
    if (config == nullptr || out_tier0 == nullptr || config->layer_idx >= HM_ENGRAM_LAYERS ||
        config->rank >= HM_RDMA_WORLD_SIZE ||
        config->ngram_idx >= HM_ENGRAM_MAX_NGRAM_SIZE - 1) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_tier0 = nullptr;
    try {
        uint64_t start = config->local_row_start;
        uint64_t count = config->row_count;
        if (count == 0) {
            start = hm_engram_family_local_row_start(
                config->layer_idx, config->rank, config->ngram_idx);
            count = hm_engram_family_local_row_count(
                config->layer_idx, config->rank, config->ngram_idx);
        }
        if (count == 0 || count > (UINT64_MAX / HM_ENGRAM_ROW_SLOT_BYTES) ||
            start > UINT64_MAX - count) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        hm_engram_tier0_t *tier0 = new (std::nothrow) hm_engram_tier0();
        if (!tier0) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        tier0->layer_idx = config->layer_idx;
        tier0->rank = config->rank;
        tier0->ngram_idx = config->ngram_idx;
        tier0->local_row_start = start;
        tier0->row_count = count;
        tier0->rows.assign(static_cast<size_t>(count) * HM_ENGRAM_ROW_SLOT_BYTES, 0);
        tier0->state.store(0, std::memory_order_release);
        *out_tier0 = tier0;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

hm_transport_status_t hm_engram_tier0_load(
    hm_engram_tier0_t *tier0,
    const char *shard_path,
    uint64_t timeout_ns) {
    if (tier0 == nullptr || shard_path == nullptr || tier0->row_count == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    /* Invalidate any previous handle before touching rows; concurrent load fails. */
    uint8_t previous = tier0->state.exchange(1, std::memory_order_acq_rel);
    if (previous == 1) {
        return HM_TRANSPORT_E_IO;
    }
    auto fail = [&](hm_transport_status_t status) -> hm_transport_status_t {
        tier0->state.store(0, std::memory_order_release);
        return status;
    };
    struct FdGuard {
        int fd;
        ~FdGuard() {
            if (fd >= 0) {
                close(fd);
            }
        }
    };
    FdGuard guard{open(shard_path, O_RDONLY | O_CLOEXEC)};
    if (guard.fd < 0) {
        return fail(HM_TRANSPORT_E_IO);
    }
    struct stat st;
    if (fstat(guard.fd, &st) != 0 || st.st_size <= 0 ||
        (static_cast<uint64_t>(st.st_size) % HM_ENGRAM_BLOCK_BYTES) != 0) {
        return fail(HM_TRANSPORT_E_BAD_LAYOUT);
    }
    uint64_t block_count = static_cast<uint64_t>(st.st_size) / HM_ENGRAM_BLOCK_BYTES;
    uint64_t first_row = tier0->local_row_start;
    uint64_t last_row = first_row + tier0->row_count - 1;
    uint64_t first_block = first_row / HM_ENGRAM_ROWS_PER_BLOCK;
    uint64_t last_block = last_row / HM_ENGRAM_ROWS_PER_BLOCK;
    if (last_block >= block_count) {
        return fail(HM_TRANSPORT_E_BAD_LAYOUT);
    }
    uint64_t deadline = now_ns();
    deadline = timeout_ns > UINT64_MAX - deadline ? UINT64_MAX
                                                  : deadline + (timeout_ns == 0 ? 5000000000ULL : timeout_ns);
    const uint32_t chunk_blocks = 1024;
    try {
        std::vector<uint8_t> buf(
            static_cast<size_t>(chunk_blocks) * HM_ENGRAM_BLOCK_BYTES);
        for (uint64_t b0 = first_block; b0 <= last_block; b0 += chunk_blocks) {
            if (now_ns() >= deadline) {
                return fail(HM_TRANSPORT_E_TIMEOUT);
            }
            uint64_t nblocks = std::min<uint64_t>(chunk_blocks, last_block - b0 + 1);
            size_t bytes = static_cast<size_t>(nblocks) * HM_ENGRAM_BLOCK_BYTES;
            size_t got = 0;
            while (got < bytes) {
                ssize_t n = pread(
                    guard.fd, buf.data() + got, bytes - got,
                    static_cast<off_t>(b0 * HM_ENGRAM_BLOCK_BYTES + got));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    return fail(HM_TRANSPORT_E_IO);
                }
                if (n == 0) {
                    return fail(HM_TRANSPORT_E_SHORT_READ);
                }
                got += static_cast<size_t>(n);
            }
            uint64_t row_begin = std::max(first_row, b0 * HM_ENGRAM_ROWS_PER_BLOCK);
            uint64_t row_end = std::min(
                last_row + 1, (b0 + nblocks) * HM_ENGRAM_ROWS_PER_BLOCK);
            for (uint64_t row = row_begin; row < row_end; ++row) {
                uint64_t block = row / HM_ENGRAM_ROWS_PER_BLOCK;
                uint64_t slot = row % HM_ENGRAM_ROWS_PER_BLOCK;
                const uint8_t *block_ptr =
                    buf.data() + (block - b0) * HM_ENGRAM_BLOCK_BYTES;
                const uint8_t *row_ptr = block_ptr + slot * HM_ENGRAM_ROW_SLOT_BYTES;
                for (uint32_t p = 0; p < HM_ENGRAM_SLOT_PAD_BYTES; ++p) {
                    if (row_ptr[HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES + p] != 0) {
                        return fail(HM_TRANSPORT_E_BAD_LAYOUT);
                    }
                }
                std::memcpy(
                    tier0->rows.data() + (row - first_row) * HM_ENGRAM_ROW_SLOT_BYTES,
                    row_ptr, HM_ENGRAM_ROW_SLOT_BYTES);
            }
            if (now_ns() >= deadline) {
                return fail(HM_TRANSPORT_E_TIMEOUT);
            }
        }
    } catch (...) {
        return fail(HM_TRANSPORT_E_CAPACITY);
    }
    tier0->state.store(2, std::memory_order_release);
    return HM_TRANSPORT_OK;
}

const uint8_t *hm_engram_tier0_peek(
    const hm_engram_tier0_t *tier0,
    uint64_t local_row) {
    if (tier0 == nullptr || tier0->state.load(std::memory_order_acquire) != 2 ||
        local_row < tier0->local_row_start) {
        return nullptr;
    }
    uint64_t idx = local_row - tier0->local_row_start;
    if (idx >= tier0->row_count) {
        return nullptr;
    }
    return tier0->rows.data() + idx * HM_ENGRAM_ROW_SLOT_BYTES;
}

hm_transport_status_t hm_engram_tier0_lookup(
    const hm_engram_tier0_t *tier0,
    uint64_t local_row,
    uint8_t payload_out[HM_ENGRAM_ROW_SLOT_BYTES],
    int *hit_out) {
    if (tier0 == nullptr || payload_out == nullptr || hit_out == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint8_t *p = hm_engram_tier0_peek(tier0, local_row);
    if (!p) {
        *hit_out = 0;
        return HM_TRANSPORT_OK;
    }
    std::memcpy(payload_out, p, HM_ENGRAM_ROW_SLOT_BYTES);
    *hit_out = 1;
    return HM_TRANSPORT_OK;
}

void hm_engram_tier0_destroy(hm_engram_tier0_t *tier0) {
    delete tier0;
}

hm_transport_status_t hm_engram_gather_8col(
    hm_engram_reader_t *reader,
    const hm_engram_tier0_t *tier0,
    hm_engram_cache_t *tier1,
    const uint64_t *local_rows,
    uint32_t token_count,
    hm_engram_row_t *out_rows,
    uint64_t timeout_ns) {
    if (local_rows == nullptr || out_rows == nullptr || token_count == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        uint64_t total64 =
            static_cast<uint64_t>(token_count) * HM_ENGRAM_COLS_PER_RANK;
        if (total64 > UINT32_MAX) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        uint32_t total = static_cast<uint32_t>(total64);
        if (reader) reader->row_order.clear();
        for (uint32_t i = 0; i < total; ++i) {
            uint64_t row = local_rows[i];
            if (reader && row >= reader->row_limit()) return HM_TRANSPORT_E_BAD_LAYOUT;
            out_rows[i].local_row = row;
            const uint8_t *p = tier0 ? hm_engram_tier0_peek(tier0, row) : nullptr;
            if (p) {
                std::memcpy(out_rows[i].payload, p, HM_ENGRAM_ROW_SLOT_BYTES);
                continue;
            }
            if (tier1) {
                int hit = 0;
                hm_transport_status_t st =
                    hm_engram_cache_lookup(tier1, row, out_rows[i].payload, &hit);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                if (hit) {
                    continue;
                }
            }
            if (!reader) return HM_TRANSPORT_E_INVALID;
            reader->row_order.push_back({row, i});
        }
        if (!reader || reader->row_order.empty()) return HM_TRANSPORT_OK;
        if (reader->failed) return HM_TRANSPORT_E_FATAL;
        hm_transport_status_t st = reader->read_pending(out_rows, timeout_ns);
        if (st != HM_TRANSPORT_OK || !tier1) return st;

        // Publish only after all pages and row padding have been validated.
        uint64_t previous = UINT64_MAX;
        for (const auto &item : reader->row_order) {
            if (item.row == previous) continue;
            st = hm_engram_cache_put(tier1, item.row, out_rows[item.index].payload);
            if (st != HM_TRANSPORT_OK) return st;
            previous = item.row;
        }
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

}  // extern "C"
