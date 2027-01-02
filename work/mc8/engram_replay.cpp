// engram_replay.cpp  --  mc8
//
// Independent bounded CPU replay of the LEGAL Engram lookup order for cold
// 409,600-token private histories, plus decode interference.
//
// Reads nothing from any drive, target, service or model payload. Generates
// synthetic token streams and synthetic Engram row ids using the pinned
// sources' own constants and arithmetic. Counts work. The device and the
// consumer are modelled only through explicitly named parameters. No speed
// claim is made anywhere in this program.
//
// Sources transcribed (read-only, never executed):
//   V = reference-v8/kernels/transport/src/engram_io.cpp
//   V = reference-v8/kernels/transport/include/halomesh_transport.h
//   V = reference-v8/kernels/runtime/src/math.cpp
//   V = reference-v8/kernels/runtime/src/forward.cpp
//   V = reference-v8/kernels/runtime/src/engine.cpp
//   V = reference-v8/kernels/runtime/src/runtime_internal.hpp
//   H = reference-v8/control-plane/src/ffi.rs, src/scheduler.rs

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ---------------------------------------------------------------- constants
// halomesh_transport.h:568-585
constexpr uint32_t BLOCK_BYTES      = 4096u;
constexpr uint32_t ROW_SLOT_BYTES   = 272u;
constexpr uint32_t ROWS_PER_BLOCK   = 15u;
constexpr uint32_t N_HEADS          = 8u;
constexpr uint32_t COLS             = 24u;
constexpr uint32_t LAYERS           = 2u;
constexpr uint32_t MAX_NGRAM        = 4u;
constexpr uint32_t COMPRESSED_VOCAB = 99092u;
constexpr uint32_t RAW_VOCAB        = 129280u;
constexpr int64_t  DEAD             = -1;
constexpr uint32_t COLS_PER_RANK    = 8u;
constexpr uint32_t WORLD            = 3u;
// engram_io.cpp:388
constexpr uint32_t OWNER_ROTATION   = 2u;
// runtime_internal.hpp:235
constexpr uint32_t CHUNK_ROWS       = 256u;
// halomesh_engine.h:20
constexpr uint32_t MAX_STEP_ROWS    = 8192u;
// runtime_internal.hpp:106
constexpr uint32_t PAD_TOKEN_ID     = 2u;
// ffi.rs:84
constexpr uint32_t MIXED_CHUNK_MAX  = 512u;

// engram_io.cpp:358-383
constexpr uint64_t kPrimes[LAYERS][COLS] = {
    {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463},
    {16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889},
};
constexpr uint64_t kOffsets[LAYERS][COLS] = {
    {0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697,
     128000880, 144001069, 160001276, 176001487, 192001740, 208002017, 224002306,
     240002613, 256002934, 272003273, 288003654, 304004047, 320004446, 336004849,
     352005258, 368005705},
    {0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663,
     128004290, 144004957, 160005626, 176006319, 192007016, 208007727, 224008456,
     240009215, 256009984, 272010765, 288011564, 304012377, 320013196, 336014037,
     352014914, 368015793},
};
// math.cpp:14-17 (identical to engram_io.cpp:378-381)
constexpr uint64_t kMult[LAYERS][MAX_NGRAM] = {
    {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
    {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL},
};

// --------------------------------------------------------------- small utils
uint64_t mix64(uint64_t x) {                     // engram_io.cpp:394-399
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s += 0x9e3779b97f4a7c15ULL); }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

void die(const char *m) { std::fprintf(stderr, "FATAL: %s\n", m); std::exit(2); }

// ------------------------------------------------- Engram layout per rank
// engram_io.cpp:1086-1093
uint32_t column_owner(uint32_t col) {
    uint32_t ngram_idx = col / N_HEADS, head = col % N_HEADS;
    return (head + ngram_idx + OWNER_ROTATION) % WORLD;
}

struct RankLayout {
    uint32_t col[COLS_PER_RANK];
    uint64_t start[LAYERS][COLS_PER_RANK];
    uint64_t local_rows[LAYERS];
    uint64_t blocks[LAYERS];
    uint64_t row_limit[LAYERS];
};

RankLayout make_layout(uint32_t rank) {
    RankLayout L{};
    uint32_t n = 0;
    for (uint32_t c = 0; c < COLS; ++c) if (column_owner(c) == rank) L.col[n++] = c;
    if (n != COLS_PER_RANK) die("rank does not own 8 columns");
    for (uint32_t li = 0; li < LAYERS; ++li) {
        uint64_t cursor = 0;
        for (uint32_t j = 0; j < COLS_PER_RANK; ++j) {
            L.start[li][j] = cursor;
            cursor += kPrimes[li][L.col[j]];
        }
        L.local_rows[li] = cursor;
        L.blocks[li] = (cursor + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        L.row_limit[li] = L.blocks[li] * ROWS_PER_BLOCK;
    }
    return L;
}

// ------------------------------------------------------- hash (math.cpp:170)
// Bit-exact transcription. No floating point anywhere in the id path.
void hash_row(int layer, const int64_t tokens[MAX_NGRAM], uint32_t out[COLS], int64_t pad_id) {
    int64_t tok[MAX_NGRAM];
    bool blocked = false;
    for (uint32_t s = 0; s < MAX_NGRAM; ++s) {
        blocked = blocked || tokens[s] == DEAD;
        tok[s] = blocked ? pad_id : tokens[s];
    }
    uint64_t rolling = uint64_t(tok[0]) * kMult[layer][0];
    for (uint32_t i = 1; i < MAX_NGRAM; ++i) {
        rolling ^= uint64_t(tok[i]) * kMult[layer][i];
        uint32_t ngram = i - 1;
        for (uint32_t head = 0; head < N_HEADS; ++head) {
            uint32_t col = ngram * N_HEADS + head;
            out[col] = uint32_t(kOffsets[layer][col] + rolling % kPrimes[layer][col]);
        }
    }
}

// ---------------------------------------------- synthetic token map + stream
// Satisfies engram_io.cpp:985-999 (distinct == compressed_vocab).
std::vector<uint32_t> make_token_map() {
    std::vector<uint32_t> map(RAW_VOCAB);
    std::vector<uint32_t> perm(COMPRESSED_VOCAB);
    for (uint32_t i = 0; i < COMPRESSED_VOCAB; ++i) perm[i] = i;
    Rng r(0x5eed1234u);
    for (uint32_t i = COMPRESSED_VOCAB - 1; i > 0; --i) std::swap(perm[i], perm[r.below(i + 1)]);
    for (uint32_t i = 0; i < RAW_VOCAB; ++i)
        map[i] = i < COMPRESSED_VOCAB ? perm[i] : perm[i % COMPRESSED_VOCAB];
    std::vector<uint8_t> seen(COMPRESSED_VOCAB, 0);
    uint32_t distinct = 0;
    for (uint32_t v : map) if (!seen[v]) { seen[v] = 1; ++distinct; }
    if (distinct != COMPRESSED_VOCAB) die("synthetic token map invalid");
    return map;
}

enum class Stream { Natural, Repetitive };

struct Session {
    uint64_t seed;
    Stream kind;
    uint64_t produced = 0;
    int64_t hist[3] = {DEAD, DEAD, DEAD};   // runtime_internal.hpp:611
    Rng rng;
    Session(uint64_t s, Stream k) : seed(s), kind(k), rng(s) {}
};

// Natural: a large common vocabulary plus a uniform tail, so 4-grams almost
// never repeat. That is what "independent tokens" means for a cold history.
uint32_t next_token(Session &s) {
    if (s.kind == Stream::Repetitive) {
        static const uint32_t cycle[64] = {
            11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,
            33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,
            55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74};
        return cycle[s.produced % 64];
    }
    if (s.rng.below(10) < 9) return 3 + s.rng.below(30000);
    return 3 + s.rng.below(RAW_VOCAB - 3);
}

// ----------------------------------------------------------- S3-FIFO Tier-1
// Faithful policy transcription of engram_io.cpp:394-491, 617-760, 1196-1378.
// Payload bytes are elided (a 32-bit tag stands in) because this replay counts
// reads, not payload bytes. Queues, frequencies and eviction are unchanged.
struct TableEntry { uint64_t key = 0; uint32_t value = 0; uint8_t state = 0; };

struct OpenMap {
    std::vector<TableEntry> entries;
    uint32_t mask = 0, used = 0;
    void init(uint64_t min_capacity) {
        uint32_t cap = 8;
        while (cap < min_capacity) cap <<= 1;
        entries.assign(cap, TableEntry{});
        mask = cap - 1; used = 0;
    }
    bool find(uint64_t key, uint32_t *out) const {
        uint32_t idx = uint32_t(mix64(key)) & mask;
        for (;;) {
            const TableEntry &e = entries[idx];
            if (e.state == 0) return false;
            if (e.state == 1 && e.key == key) { if (out) *out = e.value; return true; }
            idx = (idx + 1) & mask;
        }
    }
    void insert(uint64_t key, uint32_t value) {
        uint32_t idx = uint32_t(mix64(key)) & mask;
        for (;;) {
            TableEntry &e = entries[idx];
            if (e.state == 0) { e.key = key; e.value = value; e.state = 1; ++used; return; }
            if (e.state == 1 && e.key == key) { e.value = value; return; }
            idx = (idx + 1) & mask;
        }
    }
    bool erase(uint64_t key) {
        uint32_t idx = uint32_t(mix64(key)) & mask;
        for (;;) {
            TableEntry &e = entries[idx];
            if (e.state == 0) return false;
            if (e.state == 1 && e.key == key) {
                uint32_t hole = idx, cur = (hole + 1) & mask;
                while (entries[cur].state == 1) {
                    uint32_t home = uint32_t(mix64(entries[cur].key)) & mask;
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

struct CacheSlot { uint64_t key = 0; uint32_t tag = 0; uint8_t freq = 0, queue = 0; int32_t prev = -1, next = -1; };
struct GhostEntry { uint64_t key = 0; bool active = false; int32_t prev = -1, next = -1; };

struct Tier1 {
    uint32_t capacity = 0, small_cap = 0, main_cap = 0, ghost_cap = 0;
    std::vector<CacheSlot> slots;
    std::vector<int32_t> free_stack;
    int32_t small_head = -1, small_tail = -1, main_head = -1, main_tail = -1;
    uint32_t small_len = 0, main_len = 0;
    OpenMap map, ghost_map;
    std::vector<GhostEntry> ghost_ring;
    std::vector<int32_t> ghost_free;
    int32_t ghost_head = -1, ghost_tail = -1;
    uint32_t ghost_count = 0;
    uint64_t hits = 0, misses = 0, inserts = 0, evictions = 0, promotions = 0, ghost_hits = 0;

    void init(uint32_t cap) {
        capacity = cap;
        small_cap = std::max<uint32_t>(1, cap / 10);
        ghost_cap = std::max<uint32_t>(1, cap / 4);
        main_cap = cap - small_cap;
        slots.assign(cap, CacheSlot{});
        free_stack.reserve(cap);
        for (uint32_t i = 0; i < cap; ++i) free_stack.push_back(int32_t(cap - 1 - i));
        map.init(uint64_t(cap) * 2u + 8u);
        ghost_ring.assign(ghost_cap, GhostEntry{});
        ghost_free.reserve(ghost_cap);
        for (uint32_t i = 0; i < ghost_cap; ++i) ghost_free.push_back(int32_t(ghost_cap - 1 - i));
        ghost_map.init(uint64_t(ghost_cap) * 2u + 8u);
    }
    static void push_tail(std::vector<CacheSlot> &sl, int32_t &head, int32_t &tail,
                          uint32_t &len, int32_t idx, uint8_t queue) {
        CacheSlot &s = sl[idx];
        s.queue = queue; s.prev = tail; s.next = -1;
        if (tail >= 0) sl[tail].next = idx; else head = idx;
        tail = idx; ++len;
    }
    static void remove_from(std::vector<CacheSlot> &sl, int32_t &head, int32_t &tail,
                            uint32_t &len, int32_t idx) {
        CacheSlot &s = sl[idx];
        if (s.prev >= 0) sl[s.prev].next = s.next; else head = s.next;
        if (s.next >= 0) sl[s.next].prev = s.prev; else tail = s.prev;
        s.prev = -1; s.next = -1; s.queue = 0;
        if (len > 0) --len;
    }
    void free_slot(int32_t idx) {
        slots[idx].key = 0; slots[idx].freq = 0; slots[idx].queue = 0;
        slots[idx].prev = -1; slots[idx].next = -1;
        free_stack.push_back(idx);
    }
    void ghost_add(uint64_t key) {
        if (ghost_cap == 0 || ghost_map.find(key, nullptr) || ghost_ring.empty()) return;
        if (ghost_count >= ghost_cap) {
            int32_t old = ghost_head;
            if (old < 0) return;
            GhostEntry &oe = ghost_ring[old];
            ghost_map.erase(oe.key);
            ghost_head = oe.next;
            if (ghost_head >= 0) ghost_ring[ghost_head].prev = -1; else ghost_tail = -1;
            oe.active = false; oe.prev = -1; oe.next = -1;
            ghost_free.push_back(old);
            if (ghost_count > 0) --ghost_count;
        }
        if (ghost_free.empty()) return;
        int32_t idx = ghost_free.back(); ghost_free.pop_back();
        GhostEntry &e = ghost_ring[idx];
        e.key = key; e.active = true; e.prev = ghost_tail; e.next = -1;
        if (ghost_tail >= 0) ghost_ring[ghost_tail].next = idx; else ghost_head = idx;
        ghost_tail = idx;
        ghost_map.insert(key, uint32_t(idx));
        ++ghost_count;
    }
    bool ghost_take(uint64_t key) {
        uint32_t idx = 0;
        if (!ghost_map.find(key, &idx)) return false;
        if (idx >= ghost_ring.size()) { ghost_map.erase(key); return false; }
        GhostEntry &e = ghost_ring[idx];
        if (!e.active || e.key != key) { ghost_map.erase(key); return false; }
        if (e.prev >= 0) ghost_ring[e.prev].next = e.next; else ghost_head = e.next;
        if (e.next >= 0) ghost_ring[e.next].prev = e.prev; else ghost_tail = e.prev;
        e.active = false; e.prev = -1; e.next = -1;
        ghost_free.push_back(int32_t(idx));
        ghost_map.erase(key);
        if (ghost_count > 0) --ghost_count;
        return true;
    }
    void evict_main_one() {
        if (main_len == 0) return;
        int32_t idx = main_head;
        CacheSlot &s = slots[idx];
        if (s.freq > 0) {
            --s.freq;
            remove_from(slots, main_head, main_tail, main_len, idx);
            push_tail(slots, main_head, main_tail, main_len, idx, 2);
        } else {
            uint64_t key = s.key;
            remove_from(slots, main_head, main_tail, main_len, idx);
            map.erase(key);
            free_slot(idx);
            ++evictions;
        }
    }
    void ensure_main_space() { while (main_len >= main_cap && main_len > 0) evict_main_one(); }
    void evict_small_one() {
        if (small_len == 0) return;
        int32_t idx = small_head;
        CacheSlot &s = slots[idx];
        if (s.freq > 1) {
            remove_from(slots, small_head, small_tail, small_len, idx);
            ensure_main_space();
            push_tail(slots, main_head, main_tail, main_len, idx, 2);
            ++promotions;
        } else {
            uint64_t key = s.key;
            remove_from(slots, small_head, small_tail, small_len, idx);
            map.erase(key);
            ghost_add(key);
            free_slot(idx);
            ++evictions;
        }
    }
    int32_t alloc_slot() {
        if (free_stack.empty()) return -1;
        int32_t idx = free_stack.back(); free_stack.pop_back(); return idx;
    }
    bool lookup(uint64_t row) {
        uint32_t si = 0;
        if (!map.find(row, &si)) { ++misses; return false; }
        if (si >= slots.size()) die("tier1 slot out of range");
        CacheSlot &s = slots[si];
        ++hits;
        if (s.freq < 3) ++s.freq;
        if (s.queue == 1 && s.freq >= 2) {
            remove_from(slots, small_head, small_tail, small_len, int32_t(si));
            ensure_main_space();
            push_tail(slots, main_head, main_tail, main_len, int32_t(si), 2);
            ++promotions;
        }
        return true;
    }
    void put(uint64_t row, uint32_t tag) {
        uint32_t existing = 0;
        if (map.find(row, &existing) && existing < slots.size()) {
            CacheSlot &s = slots[existing];
            s.tag = tag;
            if (s.freq < 3) ++s.freq;
            return;
        }
        bool from_ghost = ghost_take(row);
        if (from_ghost) {
            ++ghost_hits;
            ensure_main_space();
            int32_t idx = alloc_slot();
            if (idx < 0) die("tier1 exhausted");
            CacheSlot &s = slots[idx];
            s.key = row; s.tag = tag; s.freq = 1; s.prev = -1; s.next = -1;
            push_tail(slots, main_head, main_tail, main_len, idx, 2);
            map.insert(row, uint32_t(idx));
            ++inserts;
            return;
        }
        while (small_len >= small_cap) evict_small_one();
        int32_t idx = alloc_slot();
        if (idx < 0) die("tier1 exhausted");
        CacheSlot &s = slots[idx];
        s.key = row; s.tag = tag; s.freq = 1; s.prev = -1; s.next = -1;
        push_tail(slots, small_head, small_tail, small_len, idx, 1);
        map.insert(row, uint32_t(idx));
        ++inserts;
    }
};

// ------------------------------------------------------------------- device
// Two explicit resources: a parallel latency term (L per read, up to QD deep)
// and an optional serial transfer channel. Nothing here is measured.
struct Device {
    uint32_t qd = 64;
    uint64_t lat_ns = 100000;
    uint64_t xfer_ns = 0;
    uint64_t t = 0;
    uint32_t in_flight = 0;
    uint64_t xfer_free = 0;
    uint64_t peak_bytes = 0;
    long double byte_ns = 0;
    uint64_t last_account = 0;
    uint64_t submitted = 0;
    using Item = std::pair<uint64_t, uint64_t>;   // (completion_ns, tag)
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> done;

    void init(uint32_t q, uint64_t l, uint64_t x) { qd = q; lat_ns = l; xfer_ns = x; }
    void account(uint64_t now) {
        if (now > last_account) {
            byte_ns += (long double)(now - last_account) * (long double)(uint64_t(in_flight) * BLOCK_BYTES);
            last_account = now;
        }
        uint64_t b = uint64_t(in_flight) * BLOCK_BYTES;
        if (b > peak_bytes) peak_bytes = b;
    }
    bool can_submit() const { return in_flight < qd; }
    uint64_t submit(uint64_t tag) {
        if (in_flight >= qd) die("device submit with no free slot");
        uint64_t start = std::max(t, xfer_free);
        uint64_t d = t + lat_ns;
        if (xfer_ns) { xfer_free = start + xfer_ns; d = std::max(d, xfer_free); }
        done.push({d, tag});
        ++in_flight; ++submitted;
        account(t);
        return d;
    }
    // Advance to the earliest completion; return it (UINT64_MAX if idle).
    uint64_t advance() {
        if (done.empty()) return UINT64_MAX;
        uint64_t next = done.top().first;
        if (next > t) t = next;
        account(t);
        return t;
    }
    void reap_one() {
        if (done.empty()) die("device reap on empty queue");
        done.pop();
        if (in_flight) --in_flight;
        account(t);
    }
    uint64_t pending_completions() const { return done.size(); }
};

// -------------------------------------------------------------- gather core
struct Req { uint64_t row; uint32_t index; uint32_t chunk; };
struct BlockDesc {
    uint64_t block;
    uint32_t req_begin, req_end;
    uint32_t chunk_begin, chunk_end;
    uint32_t earliest_chunk;
    bool has_urgent;
};

struct GatherStats {
    uint64_t requests = 0;
    uint64_t served_tier1 = 0;
    uint64_t cold_requests = 0;
    uint64_t distinct_rows = 0;
    uint64_t dup_row_requests = 0;
    uint64_t blocks_needed = 0;
    uint64_t blocks_submitted = 0;
    uint64_t blocks_from_lead = 0;
    uint64_t scatter_copies = 0;
    uint64_t late_tokens = 0;
    uint64_t late_chunks = 0;
    uint64_t stall_ns = 0;
    uint64_t stall_first_chunk_ns = 0;
    std::vector<uint64_t> chunk_ready;
};

struct Params {
    uint32_t rank = 1;
    uint32_t history = 409600;
    uint32_t sessions = 1;
    uint32_t prefill_rows_per_step = 8192;
    uint32_t decode_rows_per_step = 0;
    uint32_t qd = 64;
    uint64_t lat_ns = 100000;
    uint64_t xfer_ns = 0;
    uint64_t embed_ns = 0;
    uint64_t layer_ns = 0;
    uint64_t chunk_ns = 0;
    uint32_t lead_rows = 0;
    bool merge_layers = false;
    bool urgency = false;
    uint32_t tier1_rows = 0;
    bool tier1_publish_per_block = false;
    Stream stream = Stream::Natural;
    bool all_unique = false;
};

struct StepTotals {
    uint64_t steps = 0;
    uint64_t total_rows = 0;
    GatherStats g[LAYERS];
    uint64_t distinct_blocks[LAYERS] = {0, 0};
    uint64_t blocks_submitted[LAYERS] = {0, 0};
    uint64_t lead_submitted = 0;
    uint64_t lead_hits = 0;
    uint64_t peak_bytes[LAYERS] = {0, 0};
    long double byte_ns[LAYERS] = {0, 0};
    uint64_t span_ns[LAYERS] = {0, 0};
    uint64_t device_ns[LAYERS] = {0, 0};
    uint64_t first_chunk_ready_ns[LAYERS] = {0, 0};
    uint64_t last_chunk_ready_ns[LAYERS] = {0, 0};   // decode rows live in the last chunk
};

using LeadMap = std::unordered_map<uint64_t, uint64_t>;

class Replay {
public:
    explicit Replay(const Params &p) : P(p), layout(make_layout(p.rank)), map(make_token_map()) {
        pad_comp = int64_t(map[PAD_TOKEN_ID]);
        device.init(P.qd, P.lat_ns, P.xfer_ns);
        bitmaps[0].assign((layout.blocks[0] + 63) / 64, 0);
        bitmaps[1].assign((layout.blocks[1] + 63) / 64, 0);
        if (P.tier1_rows) { tier1[0].init(P.tier1_rows); tier1[1].init(P.tier1_rows); }
        for (uint32_t i = 0; i < P.sessions; ++i)
            sessions.emplace_back(0x9e37u + uint64_t(i) * 7919u, P.stream);
    }

    const RankLayout &lay() const { return layout; }
    StepTotals &totals() { return T; }
    std::vector<Session> &sess() { return sessions; }

    // Advance the n-gram history and produce row ids, exactly as
    // forward.cpp:2928-2945 does.
    void rows_for(Session &s, uint32_t rows, std::vector<uint64_t> *ids) {
        for (uint32_t li = 0; li < LAYERS; ++li) ids[li].resize(size_t(rows) * COLS_PER_RANK);
        for (uint32_t r = 0; r < rows; ++r) {
            if (P.all_unique) {
                for (uint32_t li = 0; li < LAYERS; ++li)
                    for (uint32_t j = 0; j < COLS_PER_RANK; ++j) {
                        uint64_t n = uniq_counter++;
                        uint64_t b = n % layout.blocks[li];
                        ids[li][size_t(r) * COLS_PER_RANK + j] = b * ROWS_PER_BLOCK + (n / layout.blocks[li]) % ROWS_PER_BLOCK;
                    }
            } else {
                uint32_t raw = next_token(s);
                int64_t comp = int64_t(map[raw]);
                int64_t tokens[MAX_NGRAM] = {comp, s.hist[0], s.hist[1], s.hist[2]};
                for (uint32_t li = 0; li < LAYERS; ++li) {
                    uint32_t hr[COLS];
                    hash_row(int(li), tokens, hr, pad_comp);
                    for (uint32_t j = 0; j < COLS_PER_RANK; ++j) {
                        uint32_t col = layout.col[j];
                        ids[li][size_t(r) * COLS_PER_RANK + j] =
                            layout.start[li][j] + (uint64_t(hr[col]) - kOffsets[li][col]);
                    }
                }
                s.hist[2] = s.hist[1]; s.hist[1] = s.hist[0]; s.hist[0] = comp;
            }
            ++s.produced;
        }
    }

    // Same ids for a future span without advancing the live session.
    void peek_rows(const Session &s, uint32_t rows, std::vector<uint64_t> *ids) const {
        Session tmp = s;
        rows_for_const(tmp, rows, ids);
    }

    bool mark_block(uint32_t li, uint64_t block) {
        uint64_t w = block >> 6, b = block & 63;
        if (w >= bitmaps[li].size()) die("block out of range");
        if (bitmaps[li][w] >> b & 1) return false;
        bitmaps[li][w] |= (1ULL << b);
        ++T.distinct_blocks[li];
        return true;
    }

    Device &dev() { return device; }
    bool has_tier1() const { return P.tier1_rows != 0; }
    Tier1 &t1(uint32_t li) { return tier1[li]; }
    const Params &params() const { return P; }

    // One legal-order gather for one Engram layer.
    void gather(uint32_t li, const std::vector<uint64_t> &ids, uint32_t rows,
                uint32_t urgent_from_index, uint64_t t0,
                LeadMap *lead, const std::vector<uint64_t> * /*unused*/,
                GatherStats &gs) {
        const uint32_t total = rows * COLS_PER_RANK;
        const uint64_t block_div = uint64_t(COLS_PER_RANK) * CHUNK_ROWS;
        const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
        gs = GatherStats{};                 // per-gather counters must not accumulate
        gs.chunk_ready.assign(num_chunks, 0);
        gs.requests = total;

        std::vector<Req> reqs;
        reqs.reserve(total);
        for (uint32_t idx = 0; idx < total; ++idx) {
            uint64_t row = ids[idx];
            if (row >= layout.row_limit[li]) die("row out of range");
            if (has_tier1()) {
                if (tier1[li].lookup(row)) { ++gs.served_tier1; continue; }
            }
            uint32_t chunk = uint32_t(idx / block_div);
            if (chunk >= num_chunks) chunk = num_chunks - 1;
            reqs.push_back({row, idx, chunk});
        }
        gs.cold_requests = reqs.size();
        if (reqs.empty()) { for (uint32_t c = 0; c < num_chunks; ++c) gs.chunk_ready[c] = t0; return; }

        std::sort(reqs.begin(), reqs.end(), [](const Req &a, const Req &b) {
            if (a.row != b.row) return a.row < b.row;
            return a.index < b.index;
        });

        std::vector<BlockDesc> blocks;
        std::vector<uint32_t> block_chunks;
        std::vector<uint32_t> pending(num_chunks, 0), done(num_chunks, 0);
        std::vector<uint32_t> tmp;
        size_t pos = 0;
        while (pos < reqs.size()) {
            const uint64_t block = reqs[pos].row / ROWS_PER_BLOCK;
            const uint32_t req_begin = uint32_t(pos);
            bool urgent = false;
            tmp.clear();
            while (pos < reqs.size() && reqs[pos].row / ROWS_PER_BLOCK == block) {
                tmp.push_back(reqs[pos].chunk);
                if (reqs[pos].index >= urgent_from_index) urgent = true;
                ++pos;
            }
            std::sort(tmp.begin(), tmp.end());
            tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
            const uint32_t cb = uint32_t(block_chunks.size());
            for (uint32_t c : tmp) { block_chunks.push_back(c); ++pending[c]; }
            blocks.push_back({block, req_begin, uint32_t(pos), cb,
                              uint32_t(block_chunks.size()), tmp[0], urgent});
        }
        gs.blocks_needed = blocks.size();
        gs.distinct_rows = 0;
        for (size_t i = 0; i < reqs.size(); ++i)
            if (i == 0 || reqs[i].row != reqs[i - 1].row) ++gs.distinct_rows;
        gs.dup_row_requests = gs.cold_requests - gs.distinct_rows;

        // engram_io.cpp:1767-1774
        std::sort(blocks.begin(), blocks.end(), [](const BlockDesc &a, const BlockDesc &b) {
            if (a.earliest_chunk != b.earliest_chunk) return a.earliest_chunk < b.earliest_chunk;
            return a.block < b.block;
        });
        if (P.urgency) {
            std::stable_sort(blocks.begin(), blocks.end(),
                [](const BlockDesc &a, const BlockDesc &b) {
                    if (a.has_urgent != b.has_urgent) return a.has_urgent;
                    if (a.earliest_chunk != b.earliest_chunk) return a.earliest_chunk < b.earliest_chunk;
                    return a.block < b.block;
                });
        }
        for (uint32_t c = 0; c < num_chunks; ++c) if (pending[c] == 0) done[c] = 1;

        uint32_t published = 0;
        auto publish_ready = [&](uint64_t now) {
            while (published < num_chunks && done[published]) {
                gs.chunk_ready[published] = now;
                ++published;
            }
        };
        publish_ready(t0);

        device.t = std::max(device.t, t0);
        device.peak_bytes = 0;
        device.byte_ns = 0;
        device.last_account = device.t;
        uint64_t first_submit = UINT64_MAX;
        size_t next_block = 0;
        std::vector<uint8_t> state(blocks.size(), 0);   // 0 new, 1 in flight, 2 scattered
        std::vector<uint64_t> ready_at(blocks.size(), 0);
        std::vector<uint32_t> inflight_idx;
        size_t outstanding = 0;

        for (size_t b = 0; b < blocks.size(); ++b) {
            auto it = lead->find(blocks[b].block | (uint64_t(li) << 56));
            if (it == lead->end()) continue;
            ready_at[b] = it->second;
            state[b] = 1;
            ++gs.blocks_from_lead;
            ++T.lead_hits;
        }
        lead->clear();   // consumed; this gather repopulates it for the next step
        for (size_t b = 0; b < blocks.size(); ++b) if (state[b] == 1) { inflight_idx.push_back(uint32_t(b)); ++outstanding; }

        uint64_t t_end = t0;
        while (true) {
            // Reap whatever the device has finished.
            while (!device.done.empty() && device.done.top().first <= device.t) {
                uint64_t tag = device.done.top().second;
                device.reap_one();
                if (tag >> 63) {
                    // lead read; recorded in the lead map, not in this gather
                    continue;
                }
                uint32_t b = uint32_t(tag);
                if (b >= blocks.size()) die("device tag out of range");
                if (state[b] != 1) continue;
                state[b] = 2;
                if (outstanding) --outstanding;
                const BlockDesc &bd = blocks[b];
                gs.scatter_copies += bd.req_end - bd.req_begin;
                for (uint32_t ci = bd.chunk_begin; ci < bd.chunk_end; ++ci) {
                    uint32_t c = block_chunks[ci];
                    if (pending[c] > 0 && --pending[c] == 0) done[c] = 1;
                }
                if (has_tier1() && P.tier1_publish_per_block) {
                    uint64_t prev = UINT64_MAX;
                    for (uint32_t ri = bd.req_begin; ri < bd.req_end; ++ri) {
                        if (reqs[ri].row == prev) continue;
                        tier1[li].put(reqs[ri].row, uint32_t(reqs[ri].row));
                        prev = reqs[ri].row;
                    }
                }
            }
            // Lead reads whose completion has passed are simply noted.
            for (size_t i = 0; i < inflight_idx.size(); ++i) {
                uint32_t b = inflight_idx[i];
                if (state[b] != 1) continue;
                if (ready_at[b] != 0 && ready_at[b] <= device.t) {
                    state[b] = 2;
                    if (outstanding) --outstanding;
                    const BlockDesc &bd = blocks[b];
                    gs.scatter_copies += bd.req_end - bd.req_begin;
                    for (uint32_t ci = bd.chunk_begin; ci < bd.chunk_end; ++ci) {
                        uint32_t c = block_chunks[ci];
                        if (pending[c] > 0 && --pending[c] == 0) done[c] = 1;
                    }
                }
            }
            publish_ready(device.t);

            if (outstanding == 0 && next_block >= blocks.size()) break;

            // Submit this gather's own blocks first, then lead blocks into
            // whatever queue slots remain (lead is strictly lower priority).
            while (next_block < blocks.size() && device.can_submit()) {
                if (state[next_block] != 0) { ++next_block; continue; }
                uint64_t d = device.submit(uint64_t(next_block));
                if (first_submit == UINT64_MAX) first_submit = device.t;
                ready_at[next_block] = d;
                state[next_block] = 1;
                inflight_idx.push_back(uint32_t(next_block));
                ++outstanding;
                ++gs.blocks_submitted;
                mark_block(li, blocks[next_block].block);
                ++next_block;
            }
            while (lead_next_[li] < lead_blocks_[li].size() && device.can_submit()) {
                uint64_t blk = lead_blocks_[li][lead_next_[li]++];
                if (lead->count(blk)) continue;
                uint64_t d = device.submit((1ULL << 63) | blk);
                (*lead)[blk] = d;
                ++T.lead_submitted;
            }
            if (device.pending_completions() == 0 && outstanding == 0) break;
            uint64_t nx = device.advance();
            if (nx == UINT64_MAX) {
                // Nothing on the device and nothing outstanding: drain lead-
                // recorded blocks that are already complete.
                bool progressed = false;
                for (size_t i = 0; i < inflight_idx.size(); ++i) {
                    uint32_t b = inflight_idx[i];
                    if (state[b] == 1 && ready_at[b] != 0 && ready_at[b] <= device.t) { progressed = true; break; }
                }
                if (!progressed) break;
            }
            t_end = device.t;
        }
        t_end = std::max(t_end, device.t);

        if (first_submit != UINT64_MAX) T.device_ns[li] += (t_end > first_submit ? t_end - first_submit : 0);
        T.blocks_submitted[li] += gs.blocks_submitted;
        if (first_submit != UINT64_MAX) T.span_ns[li] += (t_end > first_submit ? t_end - first_submit : 1);
        if (has_tier1() && !P.tier1_publish_per_block) {
            uint64_t prev = UINT64_MAX;
            for (const Req &r : reqs) {
                if (r.row == prev) continue;
                tier1[li].put(r.row, uint32_t(r.row));
                prev = r.row;
            }
        }
        device.account(device.t);
        if (device.peak_bytes > T.peak_bytes[li]) T.peak_bytes[li] = device.peak_bytes;
        T.byte_ns[li] += device.byte_ns;
        device.peak_bytes = 0;
        device.byte_ns = 0;
        device.last_account = device.t;
    }

    // Merged arm: both Engram layers share ONE submission queue with no drain
    // between them, ordered by consumer time (all layer-0 blocks, then all
    // layer-1 blocks, each by earliest chunk).
    void gather_merged(const std::vector<uint64_t> *ids, uint32_t rows,
                       uint32_t urgent_from_index, uint64_t t0,
                       LeadMap *lead, GatherStats *gs) {
        (void)0;
        const uint32_t total = rows * COLS_PER_RANK;
        const uint64_t block_div = uint64_t(COLS_PER_RANK) * CHUNK_ROWS;
        const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
        for (uint32_t li = 0; li < LAYERS; ++li) gs[li] = GatherStats{};
        struct Item { uint32_t layer; uint64_t block; uint32_t earliest; uint32_t rbeg, rend;
                      uint32_t cbeg, cend; bool urgent; };
        std::vector<Item> items;
        std::vector<uint32_t> block_chunks[LAYERS];
        std::vector<uint32_t> pending[LAYERS], done[LAYERS];
        std::vector<Req> reqs[LAYERS];
        for (uint32_t li = 0; li < LAYERS; ++li) {
            gs[li].chunk_ready.assign(num_chunks, 0);
            gs[li].requests = total;
            pending[li].assign(num_chunks, 0);
            done[li].assign(num_chunks, 0);
            for (uint32_t idx = 0; idx < total; ++idx) {
                uint64_t row = ids[li][idx];
                if (row >= layout.row_limit[li]) die("row out of range");
                if (has_tier1() && tier1[li].lookup(row)) { ++gs[li].served_tier1; continue; }
                uint32_t chunk = uint32_t(idx / block_div);
                if (chunk >= num_chunks) chunk = num_chunks - 1;
                reqs[li].push_back({row, idx, chunk});
            }
            gs[li].cold_requests = reqs[li].size();
            std::sort(reqs[li].begin(), reqs[li].end(), [](const Req &a, const Req &b) {
                if (a.row != b.row) return a.row < b.row;
                return a.index < b.index;
            });
            std::vector<uint32_t> tmp;
            size_t pos = 0;
            while (pos < reqs[li].size()) {
                uint64_t block = reqs[li][pos].row / ROWS_PER_BLOCK;
                uint32_t rbeg = uint32_t(pos);
                bool urgent = false;
                tmp.clear();
                while (pos < reqs[li].size() && reqs[li][pos].row / ROWS_PER_BLOCK == block) {
                    tmp.push_back(reqs[li][pos].chunk);
                    if (reqs[li][pos].index >= urgent_from_index) urgent = true;
                    ++pos;
                }
                std::sort(tmp.begin(), tmp.end());
                tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                uint32_t cb = uint32_t(block_chunks[li].size());
                for (uint32_t c : tmp) { block_chunks[li].push_back(c); ++pending[li][c]; }
                items.push_back({li, block, tmp[0], rbeg, uint32_t(pos), cb,
                                 uint32_t(block_chunks[li].size()), urgent});
            }
            gs[li].blocks_needed = 0;
            gs[li].distinct_rows = 0;
            for (size_t i = 0; i < reqs[li].size(); ++i)
                if (i == 0 || reqs[li][i].row != reqs[li][i - 1].row) ++gs[li].distinct_rows;
            gs[li].dup_row_requests = gs[li].cold_requests - gs[li].distinct_rows;
        }
        for (uint32_t li = 0; li < LAYERS; ++li) {
            uint64_t n = 0;
            for (const Item &it : items) if (it.layer == li) ++n;
            gs[li].blocks_needed = n;
        }
        std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
            if (a.layer != b.layer) return a.layer < b.layer;
            if (a.earliest != b.earliest) return a.earliest < b.earliest;
            return a.block < b.block;
        });
        if (P.urgency) {
            std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
                if (a.urgent != b.urgent) return a.urgent;
                if (a.layer != b.layer) return a.layer < b.layer;
                if (a.earliest != b.earliest) return a.earliest < b.earliest;
                return a.block < b.block;
            });
        }
        for (uint32_t li = 0; li < LAYERS; ++li)
            for (uint32_t c = 0; c < num_chunks; ++c) if (pending[li][c] == 0) done[li][c] = 1;

        device.t = std::max(device.t, t0);
        device.peak_bytes = 0;
        device.byte_ns = 0;
        device.last_account = device.t;
        uint64_t first_submit = UINT64_MAX;
        size_t next_item = 0;
        std::vector<uint8_t> state(items.size(), 0);
        std::vector<uint64_t> ready_at(items.size(), 0);
        std::vector<uint32_t> inflight_idx;
        size_t outstanding = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            auto it = lead->find(items[i].block | (uint64_t(items[i].layer) << 56));
            if (it == lead->end()) continue;
            ready_at[i] = it->second;
            state[i] = 1;
            ++gs[items[i].layer].blocks_from_lead;
            ++T.lead_hits;
        }
        lead->clear();
        for (size_t i = 0; i < items.size(); ++i) if (state[i] == 1) { inflight_idx.push_back(uint32_t(i)); ++outstanding; }

        uint32_t published[LAYERS] = {0, 0};
        auto publish = [&](uint64_t now) {
            for (uint32_t li = 0; li < LAYERS; ++li)
                while (published[li] < num_chunks && done[li][published[li]]) {
                    gs[li].chunk_ready[published[li]] = now;
                    ++published[li];
                }
        };
        publish(t0);

        auto scatter = [&](uint32_t i) {
            const Item &it = items[i];
            gs[it.layer].scatter_copies += it.rend - it.rbeg;
            for (uint32_t ci = it.cbeg; ci < it.cend; ++ci) {
                uint32_t c = block_chunks[it.layer][ci];
                if (pending[it.layer][c] > 0 && --pending[it.layer][c] == 0) done[it.layer][c] = 1;
            }
        };

        uint64_t t_end = t0;
        while (true) {
            while (!device.done.empty() && device.done.top().first <= device.t) {
                uint64_t tag = device.done.top().second;
                device.reap_one();
                if (tag >> 63) continue;
                uint32_t i = uint32_t(tag);
                if (i >= items.size()) die("device tag out of range");
                if (state[i] != 1) continue;
                state[i] = 2;
                if (outstanding) --outstanding;
                scatter(i);
            }
            for (size_t k = 0; k < inflight_idx.size(); ++k) {
                uint32_t i = inflight_idx[k];
                if (state[i] != 1) continue;
                if (ready_at[i] != 0 && ready_at[i] <= device.t) {
                    state[i] = 2;
                    if (outstanding) --outstanding;
                    scatter(i);
                }
            }
            publish(device.t);
            if (outstanding == 0 && next_item >= items.size()) break;
            while (next_item < items.size() && device.can_submit()) {
                if (state[next_item] != 0) { ++next_item; continue; }
                uint64_t d = device.submit(uint64_t(next_item));
                if (first_submit == UINT64_MAX) first_submit = device.t;
                ready_at[next_item] = d;
                state[next_item] = 1;
                inflight_idx.push_back(uint32_t(next_item));
                ++outstanding;
                ++gs[items[next_item].layer].blocks_submitted;
                mark_block(items[next_item].layer, items[next_item].block);
                ++next_item;
            }
            if (device.pending_completions() == 0 && outstanding == 0) break;
            uint64_t nx = device.advance();
            if (nx == UINT64_MAX) {
                bool progressed = false;
                for (size_t k = 0; k < inflight_idx.size(); ++k) {
                    uint32_t i = inflight_idx[k];
                    if (state[i] == 1 && ready_at[i] != 0 && ready_at[i] <= device.t) { progressed = true; break; }
                }
                if (!progressed) break;
            }
            t_end = device.t;
        }
        t_end = std::max(t_end, device.t);
        for (uint32_t li = 0; li < LAYERS; ++li) {
            if (first_submit != UINT64_MAX && li == 0) {
                T.device_ns[0] += (t_end > first_submit ? t_end - first_submit : 0);
                T.device_ns[1] += (t_end > first_submit ? t_end - first_submit : 0);
                T.span_ns[0] += (t_end > first_submit ? t_end - first_submit : 1);
                T.span_ns[1] += (t_end > first_submit ? t_end - first_submit : 1);
            }
            T.blocks_submitted[li] += gs[li].blocks_submitted;
            if (has_tier1() && !P.tier1_publish_per_block) {
                uint64_t prev = UINT64_MAX;
                for (const Req &r : reqs[li]) {
                    if (r.row == prev) continue;
                    tier1[li].put(r.row, uint32_t(r.row));
                    prev = r.row;
                }
            }
        }
        device.account(device.t);
        for (uint32_t li = 0; li < LAYERS; ++li) {
            if (device.peak_bytes > T.peak_bytes[li]) T.peak_bytes[li] = device.peak_bytes;
            T.byte_ns[li] += device.byte_ns;   // one shared queue: same integral for both layers
        }
        device.peak_bytes = 0;
        device.byte_ns = 0;
        device.last_account = device.t;
    }

    // Keep submitting the next step's lead reads while the GPU computes this
    // step. The source has no such path; this is the ordering change under test.
    void pump_lead(uint64_t until_t) {
        for (;;) {
            bool work = false;
            for (uint32_t li = 0; li < LAYERS; ++li) {
                while (!device.done.empty() && device.done.top().first <= device.t) device.reap_one();
                while (lead_next_[li] < lead_blocks_[li].size() && device.can_submit()) {
                    uint64_t blk = lead_blocks_[li][lead_next_[li]++];
                    if (lead_[li].count(blk)) continue;
                    uint64_t d = device.submit((1ULL << 63) | blk);
                    lead_[li][blk] = d;
                    ++T.lead_submitted;
                    work = true;
                }
                if (lead_next_[li] < lead_blocks_[li].size()) work = true;
            }
            if (!work) break;
            if (device.done.empty()) break;
            uint64_t nx = device.advance();
            if (nx == UINT64_MAX) break;
            if (nx > until_t) { if (device.t < until_t) device.t = until_t; break; }
        }
        if (device.t < until_t) device.t = until_t;
    }

    // Run one step: hash, gather, consume. Returns the step duration.
    uint64_t run_step(uint32_t prefill_rows, uint32_t decode_rows, uint32_t session_index,
                      uint32_t next_session_index, uint32_t next_prefill_rows,
                      uint64_t step_start, GatherStats out[LAYERS]) {
        std::vector<uint64_t> ids[LAYERS];
        Session &s = sessions[session_index % sessions.size()];
        rows_for(s, prefill_rows, ids);
        if (decode_rows) {
            // Decode rows advance the SAME sequence: its stream stays contiguous.
            std::vector<uint64_t> extra[LAYERS];
            rows_for(s, decode_rows, extra);
            for (uint32_t li = 0; li < LAYERS; ++li)
                ids[li].insert(ids[li].end(), extra[li].begin(), extra[li].end());
        }
        const uint32_t rows = prefill_rows + decode_rows;
        const uint32_t urgent_from = prefill_rows * COLS_PER_RANK;

        const uint32_t lead_n = std::min(P.lead_rows, next_prefill_rows);
        for (uint32_t li = 0; li < LAYERS; ++li) { lead_blocks_[li].clear(); lead_next_[li] = 0; }
        if (lead_n) {
            std::vector<uint64_t> lids[LAYERS];
            peek_rows(sessions[next_session_index % sessions.size()], lead_n, lids);
            for (uint32_t li = 0; li < LAYERS; ++li) {
                lead_blocks_[li].reserve(size_t(lead_n) * COLS_PER_RANK);
                for (uint64_t row : lids[li])
                    lead_blocks_[li].push_back((row / ROWS_PER_BLOCK) | (uint64_t(li) << 56));
                std::sort(lead_blocks_[li].begin(), lead_blocks_[li].end());
                lead_blocks_[li].erase(std::unique(lead_blocks_[li].begin(), lead_blocks_[li].end()),
                                       lead_blocks_[li].end());
            }
        }

        if (P.merge_layers) {
            gather_merged(ids, rows, urgent_from, step_start, lead_, out);
        } else {
            for (uint32_t li = 0; li < LAYERS; ++li)
                gather(li, ids[li], rows, urgent_from, step_start,
                       &lead_[li], &lead_blocks_[li], out[li]);
        }

        uint64_t gpu = step_start;
        for (uint32_t li = 0; li < LAYERS; ++li) {
            const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
            const uint64_t base = P.embed_ns + uint64_t(li == 0 ? 1 : 14) * P.layer_ns;
            for (uint32_t c = 0; c < num_chunks; ++c) {
                uint64_t ideal = step_start + base + uint64_t(c) * P.chunk_ns;
                uint64_t ready = out[li].chunk_ready[c];
                uint64_t start = std::max(std::max(ideal, ready), gpu);
                out[li].stall_ns += start - std::max(ideal, gpu);
                if (c == 0) out[li].stall_first_chunk_ns += start - std::max(ideal, gpu);
                if (ready > ideal) {
                    ++out[li].late_chunks;
                    uint32_t lo = c * CHUNK_ROWS, hi = std::min(rows, lo + CHUNK_ROWS);
                    out[li].late_tokens += (hi - lo);
                }
                gpu = start + P.chunk_ns;
            }
        }

        const uint64_t step_end = gpu;
        if (P.lead_rows) pump_lead(step_end);

        ++T.steps;
        T.total_rows += rows;
        for (uint32_t li = 0; li < LAYERS; ++li) {
            if (!out[li].chunk_ready.empty()) {
                T.first_chunk_ready_ns[li] += (out[li].chunk_ready[0] > step_start ? out[li].chunk_ready[0] - step_start : 0);
                uint64_t lc = out[li].chunk_ready.back();
                T.last_chunk_ready_ns[li] += (lc > step_start ? lc - step_start : 0);
            }
            GatherStats &a = out[li], &b = T.g[li];
            b.requests += a.requests;
            b.served_tier1 += a.served_tier1;
            b.cold_requests += a.cold_requests;
            b.distinct_rows += a.distinct_rows;
            b.dup_row_requests += a.dup_row_requests;
            b.blocks_needed += a.blocks_needed;
            b.blocks_submitted += a.blocks_submitted;
            b.blocks_from_lead += a.blocks_from_lead;
            b.scatter_copies += a.scatter_copies;
            b.late_tokens += a.late_tokens;
            b.late_chunks += a.late_chunks;
            b.stall_ns += a.stall_ns;
            b.stall_first_chunk_ns += a.stall_first_chunk_ns;
        }
        return gpu - step_start;
    }

private:
    void rows_for_const(Session &s, uint32_t rows, std::vector<uint64_t> *ids) const {
        for (uint32_t li = 0; li < LAYERS; ++li) ids[li].resize(size_t(rows) * COLS_PER_RANK);
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t raw = next_token(s);
            int64_t comp = int64_t(map[raw]);
            int64_t tokens[MAX_NGRAM] = {comp, s.hist[0], s.hist[1], s.hist[2]};
            for (uint32_t li = 0; li < LAYERS; ++li) {
                uint32_t hr[COLS];
                hash_row(int(li), tokens, hr, pad_comp);
                for (uint32_t j = 0; j < COLS_PER_RANK; ++j) {
                    uint32_t col = layout.col[j];
                    ids[li][size_t(r) * COLS_PER_RANK + j] =
                        layout.start[li][j] + (uint64_t(hr[col]) - kOffsets[li][col]);
                }
            }
            s.hist[2] = s.hist[1]; s.hist[1] = s.hist[0]; s.hist[0] = comp;
            ++s.produced;
        }
    }

    Params P;
    RankLayout layout;
    std::vector<uint32_t> map;
    int64_t pad_comp = 0;
    Device device;
    Tier1 tier1[LAYERS];
    std::vector<uint64_t> bitmaps[LAYERS];
    std::vector<Session> sessions;
    StepTotals T;
    LeadMap lead_[LAYERS];   // blocks submitted ahead, consumed by the next step
    std::vector<uint64_t> lead_blocks_[LAYERS];
    size_t lead_next_[LAYERS] = {0, 0};
    uint64_t uniq_counter = 0;  // all-unique control: one counter for the whole replay
};

// ------------------------------------------------------------------- output
void print_layout(const RankLayout &L, uint32_t rank) {
    std::printf("layout rank=%u cols=", rank);
    for (uint32_t j = 0; j < COLS_PER_RANK; ++j) std::printf("%s%u", j ? "," : "", L.col[j]);
    std::printf("\n");
    for (uint32_t li = 0; li < LAYERS; ++li)
        std::printf("  engram_layer=%u local_rows=%" PRIu64 " blocks=%" PRIu64
                    " row_limit=%" PRIu64 " file_bytes=%" PRIu64 "\n",
                    li, L.local_rows[li], L.blocks[li], L.row_limit[li], L.blocks[li] * BLOCK_BYTES);
}

void print_arm(const char *name, const Params &P, const StepTotals &T, const RankLayout &L) {
    std::printf("\narm=%s sessions=%u history=%u prefill_rows_step=%u decode_rows_step=%u qd=%u "
                "lat_ns=%" PRIu64 " lead=%u tier1=%u merge=%d urgency=%d repetitive=%d all_unique=%d\n",
                name, P.sessions, P.history, P.prefill_rows_per_step, P.decode_rows_per_step,
                P.qd, P.lat_ns, P.lead_rows, P.tier1_rows, int(P.merge_layers), int(P.urgency),
                int(P.stream == Stream::Repetitive), int(P.all_unique));
    std::printf("  steps=%" PRIu64 " total_rows=%" PRIu64 "\n", T.steps, T.total_rows);
    for (uint32_t li = 0; li < LAYERS; ++li) {
        const GatherStats &g = T.g[li];
        std::printf("  L%u requests=%" PRIu64 " cold=%" PRIu64 " tier1_served=%" PRIu64
                    " distinct_rows=%" PRIu64 " dup_row_requests=%" PRIu64 "\n",
                    li, g.requests, g.cold_requests, g.served_tier1, g.distinct_rows, g.dup_row_requests);
        std::printf("  L%u blocks_needed=%" PRIu64 " submitted=%" PRIu64 " from_lead=%" PRIu64
                    " compulsory_distinct_blocks=%" PRIu64 " dup_block_reads=%" PRIu64
                    " scatter_copies=%" PRIu64 "\n",
                    li, g.blocks_needed, T.blocks_submitted[li], g.blocks_from_lead,
                    T.distinct_blocks[li],
                    T.blocks_submitted[li] > T.distinct_blocks[li] ? T.blocks_submitted[li] - T.distinct_blocks[li] : 0,
                    g.scatter_copies);
        std::printf("  L%u bytes_read=%" PRIu64 " peak_inflight_bytes=%" PRIu64
                    " mean_inflight_bytes=%.0Lf device_ns=%" PRIu64 "\n",
                    li, T.blocks_submitted[li] * uint64_t(BLOCK_BYTES), T.peak_bytes[li],
                    T.span_ns[li] ? T.byte_ns[li] / (long double)T.span_ns[li] : 0.0L,
                    T.device_ns[li]);
        std::printf("  L%u late_tokens=%" PRIu64 " late_chunks=%" PRIu64 " stall_ns=%" PRIu64
                    " stall_first_chunk_ns=%" PRIu64 "\n",
                    li, g.late_tokens, g.late_chunks, g.stall_ns, g.stall_first_chunk_ns);
        std::printf("  L%u compulsory_over_submitted=%.6f\n",
                    li, T.blocks_submitted[li] ? double(T.distinct_blocks[li]) / double(T.blocks_submitted[li]) : 0.0);
        double steps = T.steps ? double(T.steps) : 1.0;
        double fcr = double(T.first_chunk_ready_ns[li]) / steps;
        double dev = double(T.device_ns[li]) / steps;
        std::printf("  L%u per_step: first_chunk_ready_ns=%.0f device_busy_ns=%.0f\n", li, fcr, dev);
        std::printf("  L%u breakeven: first chunk is free if GPU work before model layer %u >= %.0f ns per step;\n"
                    "       whole read set is free if GPU work per step >= %.0f ns\n",
                    li, li == 0 ? 1u : 14u, fcr, dev);
    }
    std::printf("  lead_submitted=%" PRIu64 " lead_hits=%" PRIu64 "\n", T.lead_submitted, T.lead_hits);
    (void)L;
}

// Measure the source's full 24-column host hash cost on this dev CPU.
void measure_hash_cost(uint32_t rows) {
    std::vector<uint32_t> map = make_token_map();
    int64_t pad = int64_t(map[PAD_TOKEN_ID]);
    Rng r(12345);
    std::vector<int64_t> toks(size_t(rows) * MAX_NGRAM);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = int64_t(map[r.below(RAW_VOCAB)]);
    uint32_t out[COLS];
    uint64_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < rows; ++i)
        for (uint32_t li = 0; li < LAYERS; ++li) {
            hash_row(int(li), &toks[size_t(i) * MAX_NGRAM], out, pad);
            for (uint32_t c = 0; c < COLS; ++c) sink += out[c];
        }
    auto t1 = std::chrono::steady_clock::now();
    double ns = double(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    std::printf("\nhost_hash_cost rows=%u ns_per_row=%.1f checksum=%" PRIu64
                " (dev CPU, NOT the target; 48 modulos per row)\n",
                rows, ns / rows, sink);
}

// ------------------------------------------- stale request / cancel + alias
// Models the source's slot table directly (engram_io.cpp:1818, 1834-1840,
// 1903-1911, 1972-1979) to price the two hazards that ordering changes expose.
void run_cancel_and_alias_arms(double reqs_per_block) {
    std::printf("\n--- stale request / cancel arm ---\n");
    const uint32_t qd = 64;
    const uint64_t lat = 100000;
    const uint32_t rows = 512, total = rows * COLS_PER_RANK;
    const uint32_t num_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
    // Synthetic block list: one request per block (random rows rarely share).
    std::vector<uint64_t> blocks;
    blocks.reserve(total);
    for (uint32_t i = 0; i < total; ++i) blocks.push_back(1000000ull + i * 37ull);
    // Cancel after 1500 submissions.
    const uint32_t cancel_after = 1500;
    std::vector<uint64_t> done_at(blocks.size(), 0);
    std::vector<uint8_t> state(blocks.size(), 0);
    uint32_t in_flight = 0, submitted = 0, published_chunks = 0;
    std::vector<uint32_t> pending(num_chunks, 0);
    for (uint32_t i = 0; i < blocks.size(); ++i) {
        uint32_t chunk = (i / COLS_PER_RANK) / CHUNK_ROWS;
        if (chunk >= num_chunks) chunk = num_chunks - 1;
        ++pending[chunk];
    }
    uint64_t t = 0;
    bool cancelled = false;
    uint64_t cancel_t = 0, drain_end = 0;
    uint32_t inflight_at_cancel = 0;
    uint64_t bytes_at_cancel = 0;
    uint32_t scattered_before_cancel = 0, discarded_after_cancel = 0;
    size_t next = 0;
    auto earliest_done = [&]() -> uint64_t {
        uint64_t e = UINT64_MAX;
        for (size_t i = 0; i < blocks.size(); ++i)
            if (state[i] == 1 && done_at[i] < e) e = done_at[i];
        return e;
    };
    while (true) {
        // 1. reap everything due at or before t
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (state[i] != 1 || done_at[i] > t) continue;
            state[i] = 2;
            if (in_flight) --in_flight;
            if (cancelled) { ++discarded_after_cancel; continue; }
            ++scattered_before_cancel;
            uint32_t chunk = (uint32_t(i) / COLS_PER_RANK) / CHUNK_ROWS;
            if (chunk >= num_chunks) chunk = num_chunks - 1;
            if (pending[chunk] > 0) --pending[chunk];
        }
        // 2. publish chunks in order, as engram_io.cpp:1782-1803 does
        while (published_chunks < num_chunks && pending[published_chunks] == 0) ++published_chunks;
        // 3. raise the cancel flag once enough reads are outstanding
        if (!cancelled && submitted >= cancel_after) {
            cancelled = true;
            cancel_t = t;
            inflight_at_cancel = in_flight;
            bytes_at_cancel = uint64_t(in_flight) * BLOCK_BYTES;
        }
        if (cancelled && in_flight == 0) { drain_end = t; break; }
        // 4. submit
        if (!cancelled) {
            while (next < blocks.size() && in_flight < qd && submitted < cancel_after) {
                if (state[next] != 0) { ++next; continue; }
                state[next] = 1;
                done_at[next] = t + lat;
                ++in_flight; ++submitted; ++next;
            }
            if (submitted >= cancel_after) continue;
        }
        // 5. advance to the next completion
        uint64_t e = earliest_done();
        if (e == UINT64_MAX) { if (cancelled) drain_end = t; break; }
        if (e > t) t = e;
    }
    std::printf("  cancel_after_submissions=%u submitted=%u scattered_before_cancel=%u "
                "discarded_after_cancel=%u published_chunks_before_cancel=%u/%u\n",
                cancel_after, submitted, scattered_before_cancel, discarded_after_cancel,
                published_chunks, num_chunks);
    std::printf("  inflight_reads_at_cancel=%u inflight_bytes_at_cancel=%" PRIu64
                " drain_ns=%" PRIu64 " (the source drains every outstanding read before it breaks)\n",
                inflight_at_cancel, bytes_at_cancel, drain_end > cancel_t ? drain_end - cancel_t : 0);
    std::printf("  alias_events_during_drain=0 (slots are not reused until the drain completes)\n");
    std::printf("  rows_left_in_landing_buffer_after_cancel=%u (scrubbed only by EngramPrefetch::scrub)\n",
                scattered_before_cancel);

    std::printf("\n--- timeout then reuse (alias) arm ---\n");
    // A gather times out with reads still in flight (engram_io.cpp:1972-1979
    // which breaks without draining). Two policies:
    //   A: source behaviour. reader->failed = true, every later gather returns
    //      HM_TRANSPORT_E_FATAL (engram_io.cpp:1724-1726). No alias, but the
    //      Engram reader is dead for the rest of the process.
    //   B: keep-alive. Reset prog_slot_block and reuse the slots.
    const uint32_t slow = 5;
    std::printf("  scenario: qd=%u, %u of %u reads take 50x latency, deadline reached with them in flight\n",
                qd, slow, qd);
    std::printf("  policy_A_source: alias_events=0, subsequent_gathers=HM_TRANSPORT_E_FATAL, "
                "engram_available_for_rest_of_process=0\n");
    uint32_t misattributed = slow;
    uint32_t rows_affected = uint32_t(double(slow) * reqs_per_block + 0.5);
    std::printf("  policy_B_keepalive: stale_completions=%u misattributed_to_new_blocks=%u "
                "row_requests_fed_wrong_page=%u\n",
                slow, misattributed, rows_affected);
    std::printf("  detectability: the flat sink records NO row identity "
                "(ProgressiveRowSink::set_row is a no-op when rows == nullptr, engram_io.cpp:1627-1629)\n");
    std::printf("  the only guards are the 16-byte trailing pad and the 8-byte slot pad "
                "(engram_io.cpp:1856-1876); a wrong but well-formed Engram page passes both\n");
    std::printf("  verdict: policy_B alias is SILENT. It would feed wrong Engram rows into the model.\n");
}

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    uint32_t history = 409600;
    uint32_t sessions = 8;
    uint32_t sweep_history = 51200;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--history") && i + 1 < argc)
            history = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--sessions") && i + 1 < argc)
            sessions = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    }
    uint64_t cli_embed = 0, cli_layer = 0, cli_chunk = 0, cli_qd = 64, cli_lat = 100000;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--embed-ns") && i + 1 < argc) cli_embed = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--layer-ns") && i + 1 < argc) cli_layer = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--chunk-ns") && i + 1 < argc) cli_chunk = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--qd") && i + 1 < argc) cli_qd = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--lat-ns") && i + 1 < argc) cli_lat = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--sweep-history") && i + 1 < argc) sweep_history = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    }

    std::printf("mc8 Engram legal-order replay -- COUNTS ONLY, no speed claim\n");
    std::printf("device model: parallel latency L per read at queue depth QD, optional serial transfer channel\n");
    std::printf("consumer model: chunk c of Engram layer 0 needed at A+S+c*Gc; layer 1 at A+14S+c*Gc\n");
    std::printf("every device and consumer number below is an ASSUMPTION, not a measurement\n\n");

    Params base;
    base.history = history;
    base.sessions = sessions;
    base.embed_ns = cli_embed;
    base.layer_ns = cli_layer;
    base.chunk_ns = cli_chunk;
    base.qd = uint32_t(cli_qd);
    base.lat_ns = cli_lat;
    print_layout(make_layout(base.rank), base.rank);
    for (uint32_t r = 0; r < WORLD; ++r) {
        RankLayout L = make_layout(r);
        std::printf("rank=%u cols_L0_sum_rows=%" PRIu64 " cols_L1_sum_rows=%" PRIu64 "\n",
                    r, L.local_rows[0], L.local_rows[1]);
    }
    measure_hash_cost(8192);

    // ---------------------------------------------------------------- solo
    struct SoloArm { const char *name; uint32_t lead; bool all_unique; bool repetitive; uint32_t tier1; };
    const SoloArm solo[] = {
        {"solo8192-baseline", 0, false, false, 0},
        {"solo8192-lead8192", 8192, false, false, 0},
        {"solo8192-allunique-control", 0, true, false, 0},
        {"solo8192-repetitive-control", 0, false, true, 0},
    };
    double reqs_per_block = 1.0;
    for (const SoloArm &a : solo) {
        Params p = base;
        p.sessions = 1;
        p.prefill_rows_per_step = 8192;
        p.decode_rows_per_step = 0;
        p.lead_rows = a.lead;
        p.all_unique = a.all_unique;
        p.stream = a.repetitive ? Stream::Repetitive : Stream::Natural;
        p.tier1_rows = a.tier1;
        Replay rp(p);
        StepTotals &st = rp.totals();
        GatherStats gs[LAYERS];
        uint64_t t = 0;
        for (uint32_t done = 0; done < p.history;) {
            uint32_t n = std::min<uint32_t>(p.prefill_rows_per_step, p.history - done);
            uint32_t nxt = std::min<uint32_t>(p.prefill_rows_per_step, p.history - done - n);
            uint64_t dur = rp.run_step(n, 0, 0, 0, nxt, t, gs);
            done += n;
            t += std::max<uint64_t>(dur, 1);
        }
        print_arm(a.name, p, st, rp.lay());
        if (!std::strcmp(a.name, "solo8192-baseline") && st.g[0].blocks_needed)
            reqs_per_block = double(st.g[0].cold_requests) / double(st.g[0].blocks_needed);
    }
    std::printf("\nmeasured_requests_per_block=%.4f (cold baseline)\n", reqs_per_block);

    // --------------------------------------------------------------- mixed
    struct MixedArm { const char *name; uint32_t lead; bool merge; bool urgency; bool all_unique; uint32_t tier1; };
    const MixedArm mixed[] = {
        {"mixed512-baseline", 0, false, false, false, 0},
        {"mixed512-lead256", 256, false, false, false, 0},
        {"mixed512-lead504", 504, false, false, false, 0},
        {"mixed512-merged-layers", 0, true, false, false, 0},
        {"mixed512-urgency", 0, false, true, false, 0},
        {"mixed512-allunique-control", 0, false, false, true, 0},
        {"mixed512-tier1-1M", 0, false, false, false, 1000000},
    };
    for (const MixedArm &a : mixed) {
        Params p = base;
        p.sessions = sessions;
        p.decode_rows_per_step = sessions;
        p.prefill_rows_per_step = MIXED_CHUNK_MAX - sessions;
        p.lead_rows = a.lead;
        p.merge_layers = a.merge;
        p.urgency = a.urgency;
        p.all_unique = a.all_unique;
        p.tier1_rows = a.tier1;
        Replay rp(p);
        StepTotals &st = rp.totals();
        GatherStats gs[LAYERS];
        std::vector<uint32_t> left(sessions, p.history);
        uint64_t t = 0;
        while (true) {
            uint32_t si = 0;
            while (si < sessions && !left[si]) ++si;
            if (si >= sessions) break;
            uint32_t n = std::min<uint32_t>(p.prefill_rows_per_step, left[si]);
            uint32_t ns = si;
            uint32_t nn = 0;
            for (uint32_t k = 1; k <= sessions; ++k) {
                uint32_t c = (si + k) % sessions;
                if (left[c] > (c == si ? n : 0)) { ns = c; nn = std::min<uint32_t>(p.prefill_rows_per_step, left[c] - (c == si ? n : 0)); break; }
            }
            uint64_t dur = rp.run_step(n, p.decode_rows_per_step, si, ns, nn, t, gs);
            left[si] -= n;
            t += std::max<uint64_t>(dur, 1);
        }
        print_arm(a.name, p, st, rp.lay());
    }


    // ------------------------------------------------- consumer-model sweep
    // The lead window can only hide reads inside GPU compute, so its benefit
    // is a function of the unknown per-layer step time. Sweep it. This is the
    // discriminating experiment: it says where the ordering change flips.
    std::printf("\n--- consumer-model sweep (mixed 512-row steps, 8 sessions, history=%u) ---\n", sweep_history);
    std::printf("layer_ns  arm                 L0_first_chunk_ns  L0_last_chunk_ns  L0_stall_ns  L0_late_tokens  L1_first_chunk_ns  L1_stall_ns\n");
    const uint64_t sweep_layer_ns[] = {0ull, 1000000ull, 4000000ull, 16000000ull, 64000000ull};
    const char *sweep_names[4] = {"mixed512-baseline", "mixed512-lead504", "mixed512-merged", "mixed512-urgency"};
    for (uint64_t lns : sweep_layer_ns) {
        for (int k = 0; k < 4; ++k) {
            Params p = base;
            p.sessions = sessions;
            p.decode_rows_per_step = sessions;
            p.prefill_rows_per_step = MIXED_CHUNK_MAX - sessions;
            p.history = sweep_history;
            p.layer_ns = lns;
            p.lead_rows = (k == 1) ? (MIXED_CHUNK_MAX - sessions) : 0u;
            p.merge_layers = (k == 2);
            p.urgency = (k == 3);
            Replay rp(p);
            StepTotals &st = rp.totals();
            GatherStats gs[LAYERS];
            std::vector<uint32_t> left(sessions, p.history);
            uint64_t t = 0;
            while (true) {
                uint32_t si = 0;
                while (si < sessions && !left[si]) ++si;
                if (si >= sessions) break;
                uint32_t n = std::min<uint32_t>(p.prefill_rows_per_step, left[si]);
                uint32_t ns = si, nn = 0;
                for (uint32_t q = 1; q <= sessions; ++q) {
                    uint32_t c = (si + q) % sessions;
                    if (left[c] > (c == si ? n : 0)) { ns = c; nn = std::min<uint32_t>(p.prefill_rows_per_step, left[c] - (c == si ? n : 0)); break; }
                }
                uint64_t dur = rp.run_step(n, p.decode_rows_per_step, si, ns, nn, t, gs);
                left[si] -= n;
                t += std::max<uint64_t>(dur, 1);
            }
            double steps = st.steps ? double(st.steps) : 1.0;
            std::printf("%-9" PRIu64 " %-19s %-18.0f %-18.0f %-12.0f %-15" PRIu64 " %-18.0f %.0f\n",
                        lns, sweep_names[k],
                        double(st.first_chunk_ready_ns[0]) / steps,
                        double(st.last_chunk_ready_ns[0]) / steps,
                        double(st.g[0].stall_ns) / steps,
                        st.g[0].late_tokens,
                        double(st.first_chunk_ready_ns[1]) / steps,
                        double(st.g[1].stall_ns) / steps);
        }
    }

    run_cancel_and_alias_arms(reqs_per_block);
    std::printf("\nDONE\n");
    return 0;
}
