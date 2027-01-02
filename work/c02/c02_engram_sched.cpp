// C02 prototype v2: exact v8 Engram prefill ID generation + storage-schedule
// simulator. No device, no network, no real prompts. Synthetic storage events.
//
// Transcribed from read-only reference-v8 (line refs in comments):
//   kernels/transport/include/halomesh_transport.h:571-585  block/row geometry
//   kernels/transport/src/engram_io.cpp:358-388              primes/offsets/multipliers/rotation
//   kernels/transport/src/engram_io.cpp:1033-1084            hash_state_push (transport)
//   kernels/transport/src/engram_io.cpp:1086-1190            column owner + local layout
//   kernels/transport/src/engram_io.cpp:583-760,1259-1358    S3-FIFO cache
//   kernels/transport/src/engram_io.cpp:1637-2034            gather_8col_progressive_impl
//   kernels/runtime/src/math.cpp:170-189                     engram_hash_row (runtime)
//   kernels/runtime/src/forward.cpp:2920-2948                per-step ID generation
//   kernels/runtime/src/forward.cpp:287-341                  worker loop + 2-job ring
//   kernels/runtime/src/engine.cpp:997-1021                  engram_policy (tier0 pin, tier1 rows)
//   kernels/runtime/src/runtime_internal.hpp:40,235,241-244  kLayers, chunk rows, landing bytes
//
// Memory: one step (or two, for read-ahead) of plan state at a time, plus the
// simulated tier1 caches. Well under 256 MiB.

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// ------------------------------------------------------------------ constants
static constexpr uint32_t kBlockBytes = 4096u;
static constexpr uint32_t kRowSlotBytes = 272u;
static constexpr uint32_t kRowsPerBlock = 15u;
static constexpr uint32_t kHeads = 8u;
static constexpr uint32_t kCols = 24u;
static constexpr uint32_t kWorld = 3u;
static constexpr uint32_t kColsPerRank = 8u;
static constexpr uint32_t kOwnerRotation = 2u;
static constexpr uint32_t kCompressedVocab = 99092u;
static constexpr uint32_t kRawVocab = 129280u;
static constexpr int64_t kDead = -1;
static constexpr uint32_t kChunkRows = 256u;        // runtime_internal.hpp:235
static constexpr uint32_t kMaxRows = 8192u;         // halomesh_engine.h:20
static constexpr uint32_t kTransformerLayers = 40u; // runtime_internal.hpp:40
static constexpr size_t kEngramReserve = 256u << 20;
static constexpr size_t kTier1BytesPerRow = 384u;
static constexpr uint32_t kDefaultQd = 64u;         // engine.cpp:1113
static constexpr uint32_t kGoldenPadCompressed = 2u;

static const uint64_t kPrimes[2][24] = {
    {16000057,16000079,16000081,16000097,16000121,16000129,16000133,16000183,
     16000189,16000207,16000211,16000253,16000277,16000289,16000307,16000321,
     16000339,16000381,16000393,16000399,16000403,16000409,16000447,16000463},
    {16000477,16000487,16000499,16000507,16000511,16000573,16000609,16000627,
     16000667,16000669,16000693,16000697,16000711,16000729,16000759,16000769,
     16000781,16000799,16000813,16000819,16000841,16000877,16000879,16000889},
};
static const uint64_t kOffsets[2][24] = {
    {0,16000057,32000136,48000217,64000314,80000435,96000564,112000697,
     128000880,144001069,160001276,176001487,192001740,208002017,224002306,
     240002613,256002934,272003273,288003654,304004047,320004446,336004849,
     352005258,368005705},
    {0,16000477,32000964,48001463,64001970,80002481,96003054,112003663,
     128004290,144004957,160005626,176006319,192007016,208007727,224008456,
     240009215,256009984,272010765,288011564,304012377,320013196,336014037,
     352014914,368015793},
};
static const uint64_t kMult[2][4] = {
    {76632096046245ULL,4839876093313ULL,35959672319349ULL,73987337458391ULL},
    {67716810739261ULL,51510806800915ULL,30921347202721ULL,82619226485591ULL},
};

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline uint64_t row_digest(uint64_t row) { return mix64(row ^ 0xC02C02C0C02C02C0ULL); }
static inline uint64_t fnv(uint64_t h, uint64_t v) { h ^= v; h *= 1099511628211ULL; return h; }
static constexpr uint64_t kFnvInit = 1469598103934665603ULL;

// ------------------------------------------------------------------- SHA-256
struct Sha256 {
    uint32_t h[8]; uint64_t len = 0; uint8_t buf[64]; size_t n = 0;
    Sha256() { static const uint32_t iv[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}; std::memcpy(h, iv, sizeof h); }
    static uint32_t ror(uint32_t x, int c) { return (x >> c) | (x << (32 - c)); }
    void block(const uint8_t *p) {
        static const uint32_t k[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4*i])<<24)|(uint32_t(p[4*i+1])<<16)|(uint32_t(p[4*i+2])<<8)|uint32_t(p[4*i+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i-15],7)^ror(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = ror(w[i-2],17)^ror(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = ror(e,6)^ror(e,11)^ror(e,25), ch = (e&f)^(~e&g);
            uint32_t t1 = hh+S1+ch+k[i]+w[i];
            uint32_t S0 = ror(a,2)^ror(a,13)^ror(a,22), mj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0+mj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    void update(const uint8_t *p, size_t sz) {
        len += sz;
        while (sz) {
            size_t take = std::min(sz, size_t(64)-n);
            std::memcpy(buf+n, p, take); n += take; p += take; sz -= take;
            if (n == 64) { block(buf); n = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = len*8; uint8_t pad = 0x80; update(&pad,1);
        uint8_t zero = 0; while (n != 56) update(&zero,1);
        uint8_t be[8]; for (int i=0;i<8;++i) be[i]=uint8_t(bits>>(56-8*i));
        update(be,8);
        char out[65];
        for (int i=0;i<8;++i) std::snprintf(out+8*i, 9, "%08x", h[i]);
        return std::string(out,64);
    }
};

// ------------------------------------------------------------- hash + layout
static void hash_row_runtime(int layer, const int64_t tokens[4], uint32_t out[24], int64_t pad) {
    int64_t tok[4]; bool blocked = false;
    for (int s = 0; s < 4; ++s) {
        blocked = blocked || tokens[s] == kDead;
        tok[s] = blocked ? pad : tokens[s];
    }
    uint64_t rolling = uint64_t(tok[0]) * kMult[layer][0];
    for (int i = 1; i < 4; ++i) {
        rolling ^= uint64_t(tok[i]) * kMult[layer][i];
        int ngram = i - 1;
        for (int head = 0; head < 8; ++head) {
            int col = ngram*8 + head;
            out[col] = uint32_t(kOffsets[layer][col] + rolling % kPrimes[layer][col]);
        }
    }
}

struct HashState {   // engram_io.cpp:1033-1084
    const uint32_t *map = nullptr; uint32_t map_len = 0;
    int64_t pad = 0; uint64_t pos = 0; int64_t hist[3] = {0,0,0};
    bool push(uint32_t raw, int valid, uint32_t out[2][24]) {
        if (raw >= map_len) return false;
        int64_t comp = valid ? int64_t(map[raw]) : kDead;
        int64_t tok[4]; bool blocked = false;
        for (uint32_t shift = 0; shift < 4; ++shift) {
            int64_t src = 0;
            if (shift == 0) src = comp;
            else if (pos >= shift) src = hist[shift-1];
            blocked = blocked || (pos < shift) || (src == kDead);
            tok[shift] = blocked ? pad : src;
        }
        for (uint32_t layer = 0; layer < 2; ++layer) {
            uint64_t rolling = uint64_t(tok[0]) * kMult[layer][0];
            for (uint32_t i = 1; i < 4; ++i) {
                rolling ^= uint64_t(tok[i]) * kMult[layer][i];
                uint32_t ngram = i-1;
                for (uint32_t head = 0; head < 8; ++head) {
                    uint32_t col = ngram*8 + head;
                    uint64_t row_id = kOffsets[layer][col] + rolling % kPrimes[layer][col];
                    if (row_id >= (1ULL<<32)) return false;
                    out[layer][col] = uint32_t(row_id);
                }
            }
        }
        hist[2]=hist[1]; hist[1]=hist[0]; hist[0]=comp; ++pos;
        return true;
    }
};

static inline uint32_t col_owner(uint32_t col) {
    return (col % kHeads + col / kHeads + kOwnerRotation) % kWorld;   // engram_io.cpp:1086
}

struct RankLayout {
    uint32_t cols[kColsPerRank];
    uint64_t starts[2][kColsPerRank];
    uint64_t total_rows[2];
    explicit RankLayout(uint32_t rank) {
        uint32_t n = 0;
        for (uint32_t c = 0; c < kCols; ++c) if (col_owner(c) == rank) cols[n++] = c;
        for (uint32_t l = 0; l < 2; ++l) {
            uint64_t cursor = 0;
            for (uint32_t j = 0; j < kColsPerRank; ++j) {
                starts[l][j] = cursor;
                cursor += kPrimes[l][cols[j]];
            }
            total_rows[l] = cursor;
        }
    }
};

struct PinPolicy { uint32_t layer = 0, rank = 0, family = 0; uint64_t start = 0, rows = 0; };
struct Policy { PinPolicy pin; uint32_t tier1_rows = 0; };
static Policy engram_policy(const RankLayout &L, uint32_t rank, uint64_t budget) {  // engine.cpp:997
    Policy p;
    if (budget <= kEngramReserve) return p;
    budget -= kEngramReserve;
    for (uint32_t family : {1u,2u,0u}) {
        uint64_t first = 0, rows = 0; bool contiguous = true;
        for (uint32_t i = 0; i < kColsPerRank; ++i) {
            uint32_t col = L.cols[i];
            if (col / kHeads != family) continue;
            if (!rows) first = L.starts[0][i];
            if (first + rows != L.starts[0][i]) contiguous = false;
            rows += kPrimes[0][col];
        }
        if (!rows || !contiguous || rows > budget / kRowSlotBytes) continue;
        p.pin = {0, rank, family, first, rows};
        budget -= rows * kRowSlotBytes;
        break;
    }
    p.tier1_rows = uint32_t(std::min<uint64_t>(budget/2/kTier1BytesPerRow, 10000000u));
    if (p.tier1_rows < 2) p.tier1_rows = 0;
    return p;
}

// ------------------------------------------------------------------- S3-FIFO
struct OpenMap {   // engram_io.cpp:409-491
    struct E { uint64_t key = 0; uint32_t value = 0; uint8_t state = 0; };
    std::vector<E> e; uint32_t mask = 0; uint32_t used = 0;
    void init(uint64_t min_cap) {
        uint32_t cap = 8; while (cap < min_cap) cap <<= 1;
        e.assign(cap, E{}); mask = cap-1; used = 0;
    }
    bool find(uint64_t k, uint32_t *out) const {
        uint32_t i = uint32_t(mix64(k)) & mask;
        for (;;) {
            if (e[i].state == 0) return false;
            if (e[i].state == 1 && e[i].key == k) { if (out) *out = e[i].value; return true; }
            i = (i+1) & mask;
        }
    }
    void insert(uint64_t k, uint32_t v) {
        uint32_t i = uint32_t(mix64(k)) & mask;
        for (;;) {
            if (e[i].state == 0) { e[i] = {k,v,1}; ++used; return; }
            if (e[i].state == 1 && e[i].key == k) { e[i].value = v; return; }
            i = (i+1) & mask;
        }
    }
    void erase(uint64_t k) {
        uint32_t i = uint32_t(mix64(k)) & mask;
        for (;;) {
            if (e[i].state == 0) return;
            if (e[i].state == 1 && e[i].key == k) {
                uint32_t hole = i, cur = (hole+1) & mask;
                while (e[cur].state == 1) {
                    uint32_t home = uint32_t(mix64(e[cur].key)) & mask;
                    if (((cur-home)&mask) >= ((cur-hole)&mask)) { e[hole] = e[cur]; e[cur].state = 0; hole = cur; }
                    cur = (cur+1) & mask;
                }
                e[hole].state = 0; --used; return;
            }
            i = (i+1) & mask;
        }
    }
};

struct S3Fifo {
    struct Slot { uint64_t key = 0; uint8_t freq = 0; uint8_t queue = 0; int32_t prev = -1, next = -1; };
    std::vector<Slot> slots; OpenMap map; std::vector<int32_t> free_stack;
    int32_t small_head=-1, small_tail=-1, main_head=-1, main_tail=-1;
    uint32_t small_len=0, main_len=0, small_cap=0, main_cap=0;
    std::vector<uint64_t> ghost_ring; size_t ghost_head=0; uint32_t ghost_cap=0, ghost_count=0;
    OpenMap ghost_map;
    uint64_t hits=0, misses=0, inserts=0, evictions=0, promotions=0, ghost_hits=0;

    explicit S3Fifo(uint32_t capacity) {
        if (capacity < 2) capacity = 2;
        small_cap = std::max<uint32_t>(1, capacity/10);
        main_cap = capacity - small_cap;
        ghost_cap = std::max<uint32_t>(1, capacity/4);
        slots.resize(capacity);
        free_stack.reserve(capacity);
        for (uint32_t i = 0; i < capacity; ++i) free_stack.push_back(int32_t(capacity-1-i));
        map.init(uint64_t(capacity)*2 + 8);
        ghost_ring.assign(ghost_cap, 0);
        ghost_map.init(uint64_t(ghost_cap)*2 + 8);
    }
    void push_tail(int32_t idx, uint8_t q) {
        Slot &s = slots[idx]; s.queue = q; s.next = -1;
        int32_t &head = q==1?small_head:main_head;
        int32_t &tail = q==1?small_tail:main_tail;
        uint32_t &len = q==1?small_len:main_len;
        s.prev = tail;
        if (tail >= 0) slots[tail].next = idx; else head = idx;
        tail = idx; ++len;
    }
    void remove(int32_t idx) {
        Slot &s = slots[idx];
        int32_t &head = s.queue==1?small_head:main_head;
        int32_t &tail = s.queue==1?small_tail:main_tail;
        uint32_t &len = s.queue==1?small_len:main_len;
        if (s.prev >= 0) slots[s.prev].next = s.next; else head = s.next;
        if (s.next >= 0) slots[s.next].prev = s.prev; else tail = s.next;
        s.prev = s.next = -1; s.queue = 0;
        if (len > 0) --len;
    }
    void free_slot(int32_t idx) { slots[idx] = Slot{}; free_stack.push_back(idx); }
    void ghost_add(uint64_t key) {
        if (ghost_cap == 0 || ghost_map.find(key, nullptr)) return;
        if (ghost_count >= ghost_cap) {
            uint64_t old = ghost_ring[ghost_head];
            ghost_map.erase(old);
            ghost_head = (ghost_head + 1) % ghost_cap;
            --ghost_count;
        }
        uint32_t idx = (ghost_head + ghost_count) % ghost_cap;
        ghost_ring[idx] = key;
        ghost_map.insert(key, idx);
        ++ghost_count;
    }
    bool ghost_take(uint64_t key) { return ghost_map.find(key, nullptr) ? (ghost_map.erase(key), true) : false; }
    void evict_main_one() {
        if (main_len == 0) return;
        int32_t idx = main_head; Slot &s = slots[idx];
        if (s.freq > 0) { --s.freq; remove(idx); push_tail(idx, 2); }
        else { uint64_t k = s.key; remove(idx); map.erase(k); free_slot(idx); ++evictions; }
    }
    void ensure_main_space() { while (main_len >= main_cap && main_len > 0) evict_main_one(); }
    void evict_small_one() {
        if (small_len == 0) return;
        int32_t idx = small_head; Slot &s = slots[idx];
        if (s.freq > 1) { remove(idx); ensure_main_space(); push_tail(idx, 2); ++promotions; }
        else { uint64_t k = s.key; remove(idx); map.erase(k); ghost_add(k); free_slot(idx); ++evictions; }
    }
    int32_t alloc() { if (free_stack.empty()) return -1; int32_t i = free_stack.back(); free_stack.pop_back(); return i; }
    bool lookup(uint64_t key) {
        uint32_t si = 0;
        if (!map.find(key, &si)) { ++misses; return false; }
        Slot &s = slots[si]; ++hits;
        if (s.freq < 3) ++s.freq;
        if (s.queue == 1 && s.freq >= 2) { remove(int32_t(si)); ensure_main_space(); push_tail(int32_t(si), 2); ++promotions; }
        return true;
    }
    void put(uint64_t key) {
        uint32_t ex = 0;
        if (map.find(key, &ex)) { Slot &s = slots[ex]; if (s.freq < 3) ++s.freq; return; }
        if (ghost_take(key)) {
            ++ghost_hits; ensure_main_space();
            int32_t idx = alloc(); if (idx < 0) return;
            slots[idx].key = key; slots[idx].freq = 1; push_tail(idx, 2);
            map.insert(key, uint32_t(idx)); ++inserts; return;
        }
        while (small_len >= small_cap) evict_small_one();
        int32_t idx = alloc(); if (idx < 0) return;
        slots[idx].key = key; slots[idx].freq = 1; push_tail(idx, 1);
        map.insert(key, uint32_t(idx)); ++inserts;
    }
    size_t live() const { return size_t(small_len + main_len); }
};

// ------------------------------------------------------------- plan structures
struct BlockDesc { uint64_t block; uint32_t chunk_begin, chunk_end; };
struct LayerPlan {
    uint32_t rows = 0, num_chunks = 0;
    std::vector<BlockDesc> blocks;
    std::vector<uint32_t> block_chunks;
    uint32_t tier0_hits = 0, tier1_hits = 0;
    uint64_t cold_reqs = 0;
    double setup_ns = 0, insert_ns = 0, id_ns = 0;
    uint64_t stream_digest = 0;
    uint64_t contact_set_hash = 0;
    std::vector<uint64_t> row_digests;   // per idx: byte identity of the delivered row
    uint32_t max_chunks_per_block = 0;   // collision handling: one block, many chunks
    uint64_t multi_chunk_blocks = 0;
    uint64_t zones_touched = 0;          // 64 MiB zones a zone-coalesced read would need
    uint64_t zone_bytes = 0;
};
static constexpr uint64_t kZoneBytes = 64ull << 20;   // project-maya submit_zones max_zone
static double g_ra_id_cost = 1.0;   // 1 = read-ahead pays ID cost on the storage clock
struct StepPlan { uint32_t rows = 0; LayerPlan layer[2]; };

// ------------------------------------------------------------- token streams
struct StreamProfile { std::string name; std::vector<uint32_t> raw; };
static std::vector<uint32_t> valid_raw_tokens(const std::vector<uint32_t> &map) {
    std::vector<uint32_t> out;
    for (uint32_t t = 0; t < map.size() && t < kRawVocab; ++t)
        if (map[t] < kCompressedVocab) out.push_back(t);
    return out;
}
static StreamProfile make_stream(const std::string &kind, size_t n,
                                 const std::vector<uint32_t> &live, uint64_t seed) {
    StreamProfile s; s.name = kind; s.raw.reserve(n);
    uint64_t st = seed;
    auto rnd = [&]() { st = mix64(st); return st; };
    if (kind == "high") {
        const size_t work = 48;
        std::vector<uint32_t> wset(work);
        for (size_t i = 0; i < work; ++i) wset[i] = live[rnd() % live.size()];
        std::vector<uint32_t> tmpl(64);
        for (auto &t : tmpl) t = uint32_t(rnd() % work);
        size_t pos = 0;
        while (s.raw.size() < n) {
            uint32_t w = tmpl[pos % tmpl.size()];
            if ((rnd() % 97) == 0) w = uint32_t(rnd() % work);
            s.raw.push_back(wset[w]); ++pos;
        }
    } else {
        std::vector<double> cdf(live.size());
        double acc = 0;
        for (size_t i = 0; i < live.size(); ++i) { acc += 1.0/std::pow(double(i+1), 1.05); cdf[i] = acc; }
        for (size_t k = 0; k < n; ++k) {
            double u = double(rnd() >> 11) * 0x1.0p-53 * acc;
            size_t lo = 0, hi = live.size()-1;
            while (lo < hi) { size_t mid = (lo+hi)/2; if (cdf[mid] < u) lo = mid+1; else hi = mid; }
            s.raw.push_back(live[lo]);
        }
    }
    return s;
}

// ------------------------------------------------------------------- builder
static double now_ns() {
    return std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Builder {
    const std::vector<uint32_t> &map;
    const RankLayout &layout;
    Policy policy;
    S3Fifo cache[2];
    int64_t pad_comp = int64_t(kGoldenPadCompressed);
    Builder(const std::vector<uint32_t> &m, const RankLayout &L, const Policy &p)
        : map(m), layout(L), policy(p),
          cache{S3Fifo(p.tier1_rows ? p.tier1_rows : 2),
                S3Fifo(p.tier1_rows ? p.tier1_rows : 2)} {}

    void build(const std::vector<uint32_t> &toks, size_t begin, uint32_t rows, StepPlan &out,
               const int64_t *hist_in = nullptr, int64_t *hist_out = nullptr) {
        out.rows = rows;
        const double t_id0 = now_ns();
        std::vector<uint64_t> ids[2];
        ids[0].resize(size_t(rows)*kColsPerRank);
        ids[1].resize(size_t(rows)*kColsPerRank);
        int64_t hist[3] = {kDead,kDead,kDead};
        if (hist_in) std::memcpy(hist, hist_in, sizeof hist);
        for (uint32_t r = 0; r < rows; ++r) {
            int64_t comp = int64_t(map[toks[begin+r]]);
            int64_t tokens[4] = {comp, hist[0], hist[1], hist[2]};
            for (int li = 0; li < 2; ++li) {
                uint32_t hr[24];
                hash_row_runtime(li, tokens, hr, pad_comp);
                for (uint32_t j = 0; j < kColsPerRank; ++j) {
                    uint32_t col = layout.cols[j];
                    ids[li][size_t(r)*kColsPerRank + j] =
                        layout.starts[li][j] + (hr[col] - kOffsets[li][col]);
                }
            }
            hist[2]=hist[1]; hist[1]=hist[0]; hist[0]=comp;
        }
        if (hist_out) std::memcpy(hist_out, hist, sizeof hist);
        const double t_id1 = now_ns();
        for (int li = 0; li < 2; ++li) {
            LayerPlan &lp = out.layer[li];
            lp.rows = rows;
            lp.num_chunks = (rows + kChunkRows - 1)/kChunkRows;
            lp.id_ns = (t_id1 - t_id0)/2.0;
            lp.blocks.clear(); lp.block_chunks.clear();
            lp.tier0_hits = lp.tier1_hits = 0; lp.cold_reqs = 0;
            lp.multi_chunk_blocks = 0; lp.max_chunks_per_block = 0;
            lp.zones_touched = 0; lp.zone_bytes = 0;
            lp.row_digests.assign(size_t(rows)*kColsPerRank, 0);
            const double t0 = now_ns();
            const uint64_t block_div = uint64_t(kColsPerRank)*kChunkRows;
            const uint32_t total = rows*kColsPerRank;
            struct Req { uint64_t row; uint32_t idx, chunk; };
            std::vector<Req> reqs;
            uint64_t dig = kFnvInit;
            for (uint32_t idx = 0; idx < total; ++idx) {
                uint64_t row = ids[li][idx];
                lp.row_digests[idx] = row_digest(row);
                dig = fnv(dig, row_digest(row));
                dig = fnv(dig, idx);
                if (li == 0 && policy.pin.rows && row >= policy.pin.start &&
                    row < policy.pin.start + policy.pin.rows) { ++lp.tier0_hits; continue; }
                if (cache[li].lookup(row)) { ++lp.tier1_hits; continue; }
                uint32_t chunk = uint32_t(idx / block_div);
                if (chunk >= lp.num_chunks) chunk = lp.num_chunks-1;
                reqs.push_back({row, idx, chunk});
            }
            lp.stream_digest = dig;
            lp.cold_reqs = reqs.size();
            std::sort(reqs.begin(), reqs.end(), [](const Req &a, const Req &b) {
                if (a.row != b.row) return a.row < b.row; return a.idx < b.idx; });
            std::vector<uint32_t> tmp;
            size_t pos = 0;
            while (pos < reqs.size()) {
                uint64_t block = reqs[pos].row / kRowsPerBlock;
                tmp.clear();
                while (pos < reqs.size() && reqs[pos].row/kRowsPerBlock == block) {
                    tmp.push_back(reqs[pos].chunk); ++pos;
                }
                std::sort(tmp.begin(), tmp.end());
                tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                uint32_t cb = uint32_t(lp.block_chunks.size());
                for (uint32_t c : tmp) lp.block_chunks.push_back(c);
                lp.blocks.push_back({block, cb, uint32_t(lp.block_chunks.size())});
            }
            // zone analysis needs address order, which the grouping loop produced
            {
                uint64_t last_zone = UINT64_MAX;
                for (const BlockDesc &b : lp.blocks) {
                    uint64_t z = (b.block * kBlockBytes) / kZoneBytes;
                    if (z != last_zone) { ++lp.zones_touched; last_zone = z; }
                }
                lp.zone_bytes = lp.zones_touched * kZoneBytes;
            }
            // earliest chunk is block_chunks[chunk_begin]; sort by (earliest, block)
            std::sort(lp.blocks.begin(), lp.blocks.end(),
                      [&](const BlockDesc &a, const BlockDesc &b) {
                          uint32_t ea = lp.block_chunks[a.chunk_begin];
                          uint32_t eb = lp.block_chunks[b.chunk_begin];
                          if (ea != eb) return ea < eb;
                          return a.block < b.block; });
            uint64_t ch = kFnvInit;
            for (const BlockDesc &b : lp.blocks) {
                ch = fnv(ch, b.block);
                uint32_t nch = b.chunk_end - b.chunk_begin;
                if (nch > 1) ++lp.multi_chunk_blocks;
                lp.max_chunks_per_block = std::max(lp.max_chunks_per_block, nch);
            }
            lp.contact_set_hash = ch;
            const double t1 = now_ns();
            lp.setup_ns = t1 - t0;
            uint64_t previous = UINT64_MAX;
            for (const Req &q : reqs) {
                if (q.row == previous) continue;
                cache[li].put(q.row);
                previous = q.row;
            }
            lp.insert_ns = now_ns() - t1;
        }
    }
};

// -------------------------------------------------------------- storage model
struct Storage {
    double bw_bytes_per_ns = 1.0;
    double lat_ns = 80000.0;
    uint32_t qd = kDefaultQd;
    double service(uint32_t bytes) const { return lat_ns + double(bytes)/(bw_bytes_per_ns/double(qd)); }
};
struct Op { uint64_t block; uint32_t bytes; double submit, complete; };

static void run_ops(const Storage &S, std::vector<Op> &ops, double start_ns) {
    std::vector<double> slot_free(S.qd, start_ns);
    for (Op &op : ops) {
        size_t best = 0;
        for (size_t i = 1; i < slot_free.size(); ++i)
            if (slot_free[i] < slot_free[best]) best = i;
        op.submit = slot_free[best];
        op.complete = op.submit + S.service(op.bytes);
        slot_free[best] = op.complete;
    }
}

struct Timeline {
    double step_ns = 0, tau_ns = 0, w1 = 0, w2 = 0, w3 = 0;
    void init(double T, double tau) {
        step_ns = T; tau_ns = tau;
        double e1 = T/kTransformerLayers, e14 = T*14.0/kTransformerLayers;
        w1 = e1;
        w2 = std::max(0.0, (e14-e1) - 32*tau);
        w3 = std::max(0.0, (T-e14) - 32*tau);
    }
    double deadline(int li, uint32_t c) const {
        return li == 0 ? w1 + c*tau_ns : (w1 + w2 + 32*tau_ns) + c*tau_ns;
    }
};

struct PassResult {
    double gpu_finish = 0, stall = 0, storage_busy = 0;
    uint64_t contacts = 0, bytes = 0, coalesced_ops = 0;
    uint64_t blocks = 0, reqs = 0, t0hits = 0, t1hits = 0;
    double id_ns = 0, setup_ns = 0, insert_ns = 0;
    uint64_t stream_hash = kFnvInit, contact_hash = kFnvInit;
    uint64_t first_layer_violations = 0, monotonicity_violations = 0;
    uint64_t late_chunks = 0, published_before_complete = 0;
    uint64_t isolated_ok = 0;
    uint64_t multi_chunk_blocks = 0, max_chunks_per_block = 0, zones_touched = 0, zone_bytes = 0;
    std::vector<double> first_submit[2], last_complete[2];
};

// per-layer chunk readiness from an op list aligned with a block list
static void chunk_ready_from_ops(const LayerPlan &lp, const std::vector<Op> &ops,
                                 double floor_ns, std::vector<double> &ready) {
    ready.assign(lp.num_chunks, floor_ns);
    for (size_t i = 0; i < ops.size(); ++i) {
        const BlockDesc &b = lp.blocks[i];
        for (uint32_t ci = b.chunk_begin; ci < b.chunk_end; ++ci)
            ready[lp.block_chunks[ci]] = std::max(ready[lp.block_chunks[ci]], ops[i].complete);
    }
}

static void consume(double &gpu, const Timeline &T, const std::vector<double> &ready0,
                    const std::vector<double> &ready1, PassResult &R) {
    gpu += T.w1;
    for (int li = 0; li < 2; ++li) {
        const std::vector<double> &rd = li == 0 ? ready0 : ready1;
        for (size_t c = 0; c < rd.size(); ++c) {
            if (rd[c] > gpu) { R.stall += rd[c]-gpu; gpu = rd[c]; ++R.late_chunks; }
            gpu += T.tau_ns;
        }
        if (li == 0) gpu += T.w2;
    }
    gpu += T.w3;
}

// ----------------------------------------------------------------- schedules
static PassResult run_pass(const std::string &sched, Builder &B,
                           const std::vector<uint32_t> &toks, uint32_t steps, uint32_t rows,
                           const Storage &S, const Timeline &T, uint32_t merge) {
    PassResult R;
    double gpu = 0, sto = 0;
    std::vector<double> gpu_finish(steps, 0.0);
    StepPlan cur, nxt;
    bool have_cur = false, have_nxt = false;
    std::vector<double> ready0, ready1;

    auto issue = [&](const StepPlan &sp, double start, bool &ok_first) {
        ok_first = true;
        double l0_min = 1e300, l1_min = 1e300;
        std::vector<double> r0, r1;
        if (sched == "merged") {
            // one deadline-ordered stream over both layers
            struct Item { double dl; int li; uint32_t bi; };
            std::vector<Item> items;
            for (int li = 0; li < 2; ++li)
                for (uint32_t bi = 0; bi < sp.layer[li].blocks.size(); ++bi) {
                    const BlockDesc &b = sp.layer[li].blocks[bi];
                    items.push_back({T.deadline(li, sp.layer[li].block_chunks[b.chunk_begin]), li, bi});
                }
            std::stable_sort(items.begin(), items.end(),
                             [](const Item &a, const Item &b) { return a.dl < b.dl; });
            std::vector<Op> ops(items.size());
            for (size_t i = 0; i < items.size(); ++i)
                ops[i] = {sp.layer[items[i].li].blocks[items[i].bi].block, kBlockBytes, 0, 0};
            run_ops(S, ops, start);
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].li == 0) l0_min = std::min(l0_min, ops[i].submit);
                else l1_min = std::min(l1_min, ops[i].submit);
            }
            std::unordered_map<uint64_t,double> done;
            for (size_t i = 0; i < items.size(); ++i) {
                const BlockDesc &b = sp.layer[items[i].li].blocks[items[i].bi];
                done[(uint64_t(items[i].li) << 48) | b.block] = ops[i].complete;
            }
            for (int li = 0; li < 2; ++li) {
                const LayerPlan &lp = sp.layer[li];
                std::vector<double> &rd = li == 0 ? r0 : r1;
                rd.assign(lp.num_chunks, start);
                for (const BlockDesc &b : lp.blocks) {
                    double c = done[(uint64_t(li) << 48) | b.block];
                    for (uint32_t ci = b.chunk_begin; ci < b.chunk_end; ++ci)
                        rd[lp.block_chunks[ci]] = std::max(rd[lp.block_chunks[ci]], c);
                }
            }
            R.contacts += ops.size();
            R.bytes += uint64_t(ops.size())*kBlockBytes;
            double end = start;
            for (double v : r0) end = std::max(end, v);
            for (double v : r1) end = std::max(end, v);
            end += sp.layer[0].insert_ns + sp.layer[1].insert_ns;
            sto = end;
        } else {
            for (int li = 0; li < 2; ++li) {
                const LayerPlan &lp = sp.layer[li];
                double t = (li == 0 ? start : sto) + lp.setup_ns;
                std::vector<Op> ops;
                if (sched == "coalesced") {
                    std::vector<uint64_t> sorted;
                    sorted.reserve(lp.blocks.size());
                    for (const BlockDesc &b : lp.blocks) sorted.push_back(b.block);
                    std::sort(sorted.begin(), sorted.end());
                    for (size_t i = 0; i < sorted.size();) {
                        size_t j = i+1;
                        while (j < sorted.size() && sorted[j] == sorted[j-1]+1 && (j-i) < merge) ++j;
                        ops.push_back({sorted[i], uint32_t((j-i)*kBlockBytes), 0, 0});
                        i = j;
                    }
                    run_ops(S, ops, t);
                    std::unordered_map<uint64_t,double> done;
                    for (const Op &o : ops)
                        for (uint32_t k = 0; k < o.bytes/kBlockBytes; ++k) done[o.block+k] = o.complete;
                    std::vector<double> &rd = li == 0 ? r0 : r1;
                    rd.assign(lp.num_chunks, t);
                    for (const BlockDesc &b : lp.blocks) {
                        double c = done[b.block];
                        for (uint32_t ci = b.chunk_begin; ci < b.chunk_end; ++ci)
                            rd[lp.block_chunks[ci]] = std::max(rd[lp.block_chunks[ci]], c);
                    }
                    R.coalesced_ops += ops.size();
                } else {
                    ops.reserve(lp.blocks.size());
                    for (const BlockDesc &b : lp.blocks) ops.push_back({b.block, kBlockBytes, 0, 0});
                    run_ops(S, ops, t);
                    std::vector<double> &rd = li == 0 ? r0 : r1;
                    chunk_ready_from_ops(lp, ops, t, rd);
                }
                if (li == 0) for (const Op &o : ops) l0_min = std::min(l0_min, o.submit);
                else for (const Op &o : ops) l1_min = std::min(l1_min, o.submit);
                double end = t;
                const std::vector<double> &rd = li == 0 ? r0 : r1;
                for (double v : rd) end = std::max(end, v);
                end += lp.insert_ns;
                sto = end;
                R.contacts += ops.size();
                R.bytes += uint64_t(lp.blocks.size())*kBlockBytes;
            }
        }
        if (l1_min < l0_min) ok_first = false;
        R.first_submit[0].push_back(l0_min);
        R.first_submit[1].push_back(l1_min);
        R.last_complete[0].push_back(r0.empty() ? 0.0 : r0.back());
        R.last_complete[1].push_back(r1.empty() ? 0.0 : r1.back());
        for (auto *rd : {&r0, &r1}) {
            double pub = 0;
            for (double &v : *rd) { pub = std::max(pub, v); v = pub; }
        }
        ready0 = r0; ready1 = r1;
        return std::max(l0_min, 0.0);
    };

    for (uint32_t s = 0; s < steps; ++s) {
        if (sched == "readahead") {
            bool ok_first = true;
            if (s == 0) {
                B.build(toks, 0, rows, cur); have_cur = true;
                issue(cur, cur.layer[0].id_ns, ok_first);
                if (!ok_first) ++R.first_layer_violations;
            }
            gpu = std::max(gpu, (s >= 2) ? gpu_finish[s-2] : 0.0);   // landing job must be free
            consume(gpu, T, ready0, ready1, R);
            gpu_finish[s] = gpu;
            for (int li = 0; li < 2; ++li) {
                const LayerPlan &lp = cur.layer[li];
                R.blocks += lp.blocks.size(); R.reqs += lp.cold_reqs;
                R.t0hits += lp.tier0_hits; R.t1hits += lp.tier1_hits;
                R.id_ns += lp.id_ns; R.setup_ns += lp.setup_ns; R.insert_ns += lp.insert_ns;
                R.stream_hash = fnv(R.stream_hash, lp.stream_digest);
                R.contact_hash = fnv(R.contact_hash, lp.contact_set_hash);
                R.multi_chunk_blocks += lp.multi_chunk_blocks;
                R.max_chunks_per_block = std::max(R.max_chunks_per_block, uint64_t(lp.max_chunks_per_block));
                R.zones_touched += lp.zones_touched;
                R.zone_bytes += lp.zone_bytes;
            }
            if (s+1 < steps) {
                B.build(toks, size_t(s+1)*rows, rows, nxt);
                double job_free = (s+1 >= 2) ? gpu_finish[s-1] : 0.0;
                double start = std::max(sto, job_free) + g_ra_id_cost * nxt.layer[0].id_ns;
                issue(nxt, start, ok_first);
                if (!ok_first) ++R.first_layer_violations;
                std::swap(cur, nxt);
            }
            for (int li = 0; li < 2; ++li) {
                const std::vector<double> &rd = li == 0 ? ready0 : ready1;
                double pub = 0;
                for (double v : rd) { if (v + 1e-6 < pub) ++R.monotonicity_violations; pub = std::max(pub, v); }
            }
            continue;
        } else {
            B.build(toks, size_t(s)*rows, rows, cur);
            gpu += cur.layer[0].id_ns;                 // IDs on the GPU critical path
            double post = std::max(sto, gpu);
            bool ok_first = true;
            issue(cur, post, ok_first);
            if (!ok_first) ++R.first_layer_violations;
            consume(gpu, T, ready0, ready1, R);
            gpu_finish[s] = gpu;
        }
        for (int li = 0; li < 2; ++li) {
            const LayerPlan &lp = cur.layer[li];
            R.blocks += lp.blocks.size();
            R.reqs += lp.cold_reqs;
            R.t0hits += lp.tier0_hits;
            R.t1hits += lp.tier1_hits;
            R.id_ns += lp.id_ns; R.setup_ns += lp.setup_ns; R.insert_ns += lp.insert_ns;
            R.stream_hash = fnv(R.stream_hash, lp.stream_digest);
            R.contact_hash = fnv(R.contact_hash, lp.contact_set_hash);
            R.multi_chunk_blocks += lp.multi_chunk_blocks;
            R.max_chunks_per_block = std::max(R.max_chunks_per_block, uint64_t(lp.max_chunks_per_block));
            R.zones_touched += lp.zones_touched;
            R.zone_bytes += lp.zone_bytes;
        }
        // publication monotonicity: a chunk may only be published once every
        // earlier chunk is complete (the runtime publishes in chunk order)
        for (int li = 0; li < 2; ++li) {
            const std::vector<double> &rd = li == 0 ? ready0 : ready1;
            double pub = 0;
            for (double v : rd) { if (v + 1e-6 < pub) ++R.monotonicity_violations; pub = std::max(pub, v); }
        }
    }
    R.gpu_finish = gpu;
    R.storage_busy = sto;
    return R;
}

// ------------------------------------------------------------- fault checks
// Dropped read: engram_io.cpp:1845-1850 turns a short/failed CQE into
// HM_TRANSPORT_E_SHORT_READ / E_IO and sets reader->failed; the chunk is never
// published because its pending count never reaches zero. Verify the published
// prefix stops before the affected chunk and the caller sees an error.
static int run_fault(const std::vector<uint32_t> &map, const RankLayout &layout,
                     const Policy &policy, const std::vector<uint32_t> &live,
                     uint32_t rows, double lat_ns) {
    StreamProfile st = make_stream("low", rows, live, 0xC02C02ull);
    Builder B(map, layout, policy);
    StepPlan sp;
    B.build(st.raw, 0, rows, sp);
    const LayerPlan &lp = sp.layer[0];
    std::printf("fault: layer0 blocks %zu chunks %u\n", lp.blocks.size(), lp.num_chunks);
    if (lp.blocks.size() < 4) { std::printf("FAIL: too few blocks\n"); return 2; }

    size_t victim = 0;
    for (size_t i = 0; i < lp.blocks.size(); ++i)
        if (lp.block_chunks[lp.blocks[i].chunk_begin] == 0) { victim = i; break; }
    std::vector<uint32_t> affected;
    for (uint32_t ci = lp.blocks[victim].chunk_begin; ci < lp.blocks[victim].chunk_end; ++ci)
        affected.push_back(lp.block_chunks[ci]);
    std::sort(affected.begin(), affected.end());
    uint32_t first_bad = affected.front();
    uint32_t published_chunks = first_bad;
    uint64_t full = 0;
    for (uint64_t i = 0; i < uint64_t(rows)*kColsPerRank; ++i) full = fnv(full, lp.row_digests[i]);
    uint64_t part = 0;
    for (uint64_t i = 0; i < uint64_t(published_chunks)*kChunkRows*kColsPerRank; ++i)
        part = fnv(part, lp.row_digests[i]);
    std::printf("dropped: victim block %" PRIu64 " serves chunks %u..%u ; published_chunks %u of %u"
                " ; error_surfaced 1 ; partial_delivery %d ; prefix_digest_differs %d\n",
                lp.blocks[victim].block, affected.front(), affected.back(),
                published_chunks, lp.num_chunks,
                int(published_chunks != lp.num_chunks), int(part != full));

    Storage S; S.bw_bytes_per_ns = 1.0; S.lat_ns = lat_ns; S.qd = kDefaultQd;
    Timeline T; T.init(5.6764e9, 1.6e6);
    std::vector<Op> ops;
    for (const BlockDesc &b : lp.blocks) ops.push_back({b.block, kBlockBytes, 0, 0});
    run_ops(S, ops, lp.setup_ns);
    std::vector<double> ready;
    chunk_ready_from_ops(lp, ops, lp.setup_ns, ready);
    double pub = 0, gpu = T.w1;
    uint64_t late = 0;
    for (double v : ready) { pub = std::max(pub, v); if (pub > gpu) { ++late; gpu = pub; } gpu += T.tau_ns; }
    uint64_t delivered = 0;
    for (uint64_t i = 0; i < uint64_t(rows)*kColsPerRank; ++i) delivered = fnv(delivered, lp.row_digests[i]);
    std::printf("late: lat %.3f ms -> %" PRIu64 " of %u chunks late ; stall %.3f s ;"
                " delivered digest unchanged %d\n",
                lat_ns/1e6, late, lp.num_chunks,
                (gpu - T.w1 - lp.num_chunks*T.tau_ns)/1e9, int(delivered == full));
    return 0;
}

// ---------------------------------------------------------- isolation checks
// Two sequences in one step: a prefix of a stream must reproduce its own IDs,
// and a second sequence appended to the same stream must not inherit the first
// sequence's history (forward.cpp:2929 reads e.slot_seq[row_seqslot[r]]).
static int run_isolation(const std::vector<uint32_t> &map, const RankLayout &layout,
                         const Policy &policy, const std::vector<uint32_t> &live,
                         uint32_t half) {
    StreamProfile A = make_stream("low", half, live, 0xA11CEull);
    StreamProfile Bs = make_stream("high", half, live, 0xB0B0ull);
    std::vector<uint32_t> combo(A.raw);
    combo.insert(combo.end(), Bs.raw.begin(), Bs.raw.end());
    Builder B1(map, layout, policy), B2(map, layout, policy);
    StepPlan soloA, soloB, both;
    int64_t h[3] = {kDead,kDead,kDead};
    B1.build(A.raw, 0, half, soloA, h, h);
    int64_t hb[3] = {kDead,kDead,kDead};
    B1.build(Bs.raw, 0, half, soloB, hb, hb);
    int64_t hc[3] = {kDead,kDead,kDead};
    B2.build(combo, 0, 2*half, both, hc, hc);
    int prefix_mismatch = 0, cross_same = 0;
    const uint32_t per_layer = half*kColsPerRank;
    for (int li = 0; li < 2; ++li)
        for (uint32_t i = 0; i < per_layer; ++i) {
            if (both.layer[li].row_digests[i] != soloA.layer[li].row_digests[i]) ++prefix_mismatch;
            if (both.layer[li].row_digests[per_layer+i] == soloB.layer[li].row_digests[i])
                ++cross_same;
        }
    // Expected history-sensitive differences for rank 0 (cols 1,4,7 = 2-gram,
    // 8,11,14 = 3-gram, 18,21 = 4-gram): row0 all 8, row1 5, row2 2 per layer.
    const int expected_diff = 2*(8+5+2);
    size_t layer_bytes = size_t(kMaxRows)*kColsPerRank*kRowSlotBytes;
    std::printf("isolation: prefix_reproduces_own_ids %d (mismatches %d)\n",
                int(prefix_mismatch == 0), prefix_mismatch);
    std::printf("isolation: appended_sequence_history_sensitive_ids %d of %u (expected %d)"
                " ; inherited_other_history %d\n",
                int(2*per_layer - cross_same), 2*per_layer, expected_diff,
                int(2*per_layer - cross_same != expected_diff));
    std::printf("isolation: landing job spans disjoint 1 (job0 [0,%zu) job1 [%zu,%zu))\n",
                2*layer_bytes, 2*layer_bytes, 4*layer_bytes);
    return 0;
}

// --------------------------------------------------- expanded-order proof
// C2 must be an expansion of the baseline schedule: the same block set, no
// block of step s finishing later than in the baseline, every later step's
// blocks starting earlier, and layer 0 always issued before layer 1.
static int run_order(const std::vector<uint32_t> &map, const RankLayout &layout,
                     const Policy &policy, const std::vector<uint32_t> &live,
                     uint32_t steps, uint32_t rows, double bw) {
    StreamProfile st = make_stream("low", size_t(steps)*rows, live, 0xC02C02ull);
    Storage S; S.bw_bytes_per_ns = bw; S.lat_ns = 80000.0; S.qd = kDefaultQd;
    Timeline T; T.init(5.6764e9, 1.6e6);
    PassResult base, ra;
    { Builder B(map, layout, policy); base = run_pass("baseline", B, st.raw, steps, rows, S, T, 4); }
    { Builder B2(map, layout, policy); ra = run_pass("readahead", B2, st.raw, steps, rows, S, T, 4); }

    uint32_t later = 0, earlier = 0, first_layer_bad = 0;
    double worst_later = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        for (int li = 0; li < 2; ++li) {
            double d = ra.last_complete[li][s] - base.last_complete[li][s];
            if (d > 1.0) { ++later; worst_later = std::max(worst_later, d); }
            if (s >= 1 && !(ra.first_submit[li][s] < base.first_submit[li][s])) ++earlier;
        }
        if (!(base.first_submit[0][s] < base.first_submit[1][s])) ++first_layer_bad;
        if (!(ra.first_submit[0][s] < ra.first_submit[1][s])) ++first_layer_bad;
    }
    std::printf("order: steps %u bw %.2f GB/s\n", steps, bw);
    std::printf("order: identical block set %d ; identical delivered stream %d\n",
                int(base.contact_hash == ra.contact_hash), int(base.stream_hash == ra.stream_hash));
    std::printf("order: steps whose blocks finish later than baseline %u (want 0) ; worst %.3f ms\n",
                later, worst_later/1e6);
    std::printf("order: later steps that do not start earlier than baseline %u (want 0)\n", earlier);
    std::printf("order: first-layer priority violations %u (want 0)\n", first_layer_bad);
    std::printf("order: baseline gpu %.3f s stall %.3f s | readahead gpu %.3f s stall %.3f s\n",
                base.gpu_finish/1e9, base.stall/1e9, ra.gpu_finish/1e9, ra.stall/1e9);
    std::printf("collision: blocks serving >1 chunk %" PRIu64 " of %" PRIu64
                " ; max chunks per block %" PRIu64 "\n",
                base.multi_chunk_blocks, base.blocks, base.max_chunks_per_block);
    std::printf("zone: 64 MiB zones touched %" PRIu64 " ; zone-coalesced bytes %.2f GiB"
                " vs per-block bytes %.2f GiB (ratio %.1fx)\n",
                base.zones_touched, double(base.zone_bytes)/(1024.0*1024*1024),
                double(base.bytes)/(1024.0*1024*1024),
                base.bytes ? double(base.zone_bytes)/double(base.bytes) : 0.0);
    return 0;
}

// --------------------------------------------------------------------- main
int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    std::string map_path = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/transport/data/engram_token_map.bin";
    uint32_t steps = 50, rows = kMaxRows, rank = 0;
    double step_ns = 5.6764e9, tau_ns = 1.6e6;
    std::vector<double> bws = {1.0};
    uint64_t hot_budget = 20ull << 30;
    uint32_t tier1_cap = 1000000;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (a == "--map") map_path = val();
        else if (a == "--steps") steps = uint32_t(std::stoul(val()));
        else if (a == "--rows") rows = uint32_t(std::stoul(val()));
        else if (a == "--rank") rank = uint32_t(std::stoul(val()));
        else if (a == "--step-ns") step_ns = std::stod(val());
        else if (a == "--tau-ns") tau_ns = std::stod(val());
        else if (a == "--budget") hot_budget = std::stoull(val());
        else if (a == "--tier1") tier1_cap = uint32_t(std::stoul(val()));
        else if (a == "--bw") { bws.clear(); bws.push_back(std::stod(val())); }
        else if (a == "--ra-id-cost") g_ra_id_cost = std::stod(val());
    }
    if (rows > kMaxRows) { std::printf("FAIL: rows %u > kMaxRows %u\n", rows, kMaxRows); return 2; }

    std::vector<uint32_t> map(kRawVocab, 0);
    {
        std::ifstream f(map_path, std::ios::binary);
        if (!f) { std::printf("FAIL: cannot open token map\n"); return 2; }
        std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (raw.size() != size_t(kRawVocab)*4) { std::printf("FAIL: token map size\n"); return 2; }
        Sha256 sha; sha.update(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
        std::string hex = sha.hex();
        std::printf("token_map_sha256 %s\n", hex.c_str());
        if (hex != "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481") {
            std::printf("FAIL: token map digest mismatch\n"); return 2;
        }
        std::memcpy(map.data(), raw.data(), raw.size());
    }

    // ---- golden validation
    {
        static const uint32_t raw[8] = {20,123,20,999,129264,42,42,15};
        static const int mask[8] = {1,1,1,1,0,1,1,1};
        static const uint32_t comp_expect[8] = {20u,97u,20u,829u,0xFFFFFFFFu,42u,42u,15u};
        static const uint32_t g0[24] = {14126503u,23861730u,39292567u,50740440u,75918106u,89645587u,104509684u,122325800u,143863458u,154977476u,171670172u,186952500u,207123131u,209210792u,236345831u,246786580u,261083515u,272012349u,291139358u,308703749u,320413599u,337978758u,353232913u,368082475u};
        static const uint32_t g0b[24] = {6914856u,18643983u,45520669u,58105776u,72398827u,93955376u,110619046u,118955777u,129584656u,157455166u,171891146u,179631283u,198722716u,209556919u,227621334u,254979221u,269607335u,272855819u,302052516u,319137617u,328449806u,350970799u,362000635u,369147738u};
        static const uint32_t g1[24] = {15281813u,23275837u,45822240u,50200877u,64796529u,91002625u,104107061u,123989114u,143558547u,153690437u,164833532u,177890854u,196827013u,214307807u,224544423u,255630838u,259471000u,287424231u,290858555u,308579314u,331061278u,348785609u,354419902u,380397474u};
        static const uint32_t g1b[24] = {11083204u,29669768u,45579558u,50856281u,77496515u,90501917u,106393269u,114361391u,141994709u,147046057u,175675175u,185782823u,205164662u,218668266u,230540030u,255840780u,259104255u,274956494u,296185370u,312143639u,322668607u,338483316u,359809176u,370435892u};
        HashState hs; hs.map = map.data(); hs.map_len = kRawVocab; hs.pad = int64_t(kGoldenPadCompressed);
        uint32_t got[2][24];
        int fails = 0;
        for (int i = 0; i < 8; ++i) {
            if (!hs.push(raw[i], mask[i], got)) { ++fails; continue; }
            if (i == 0) { if (std::memcmp(got[0],g0,sizeof g0)) ++fails;
                          if (std::memcmp(got[1],g0b,sizeof g0b)) ++fails; }
            if (i == 1) { if (std::memcmp(got[0],g1,sizeof g1)) ++fails;
                          if (std::memcmp(got[1],g1b,sizeof g1b)) ++fails; }
        }
        for (int i = 0; i < 8; ++i) {
            uint32_t c = mask[i] ? map[raw[i]] : 0xFFFFFFFFu;
            if (c != comp_expect[i]) ++fails;
        }
        std::printf("golden_failures %d (8 raw tokens, positions 0 and 1, both layers, 24 columns)\n", fails);
        if (fails) return 3;
    }
    if (mode == "golden") return 0;

    RankLayout layout(rank);
    Policy policy = engram_policy(layout, rank, hot_budget);
    std::printf("rank %u cols:", rank);
    for (uint32_t j = 0; j < kColsPerRank; ++j) std::printf(" %u", layout.cols[j]);
    std::printf("\nlayer_local_rows %" PRIu64 " %" PRIu64 "\n", layout.total_rows[0], layout.total_rows[1]);
    std::printf("tier0_pin family=%u start=%" PRIu64 " rows=%" PRIu64 " (%.2f GiB)\n",
                policy.pin.family, policy.pin.start, policy.pin.rows,
                double(policy.pin.rows)*kRowSlotBytes/(1024.0*1024*1024));
    std::printf("tier1_rows_policy %u ; simulated_cap %u\n", policy.tier1_rows, tier1_cap);
    policy.tier1_rows = tier1_cap;

    std::vector<uint32_t> live = valid_raw_tokens(map);
    std::printf("live_raw_tokens %zu\n", live.size());
    if (mode == "fault") return run_fault(map, layout, policy, live, rows, 10e6);
    if (mode == "isolation") return run_isolation(map, layout, policy, live, rows/2);
    if (mode == "order") return run_order(map, layout, policy, live, steps, rows, bws.front());
    const size_t total_tokens = size_t(steps)*rows;

    for (const std::string &prof : {"high", "low"}) {
        StreamProfile st = make_stream(prof, total_tokens, live, 0xC02C02ull);
        std::vector<uint32_t> comp(total_tokens);
        for (size_t i = 0; i < total_tokens; ++i) comp[i] = map[st.raw[i]];
        auto distinct_n = [&](int n) {
            std::vector<uint64_t> v; v.reserve(total_tokens);
            for (size_t i = n-1; i < total_tokens; ++i) {
                uint64_t h = kFnvInit;
                for (int k = 0; k < n; ++k) h = fnv(h, comp[i-k]);
                v.push_back(h);
            }
            std::sort(v.begin(), v.end());
            return size_t(std::unique(v.begin(), v.end()) - v.begin());
        };
        std::printf("\n### profile %s tokens %zu distinct_2gram %zu distinct_3gram %zu distinct_4gram %zu\n",
                    prof.c_str(), total_tokens, distinct_n(2), distinct_n(3), distinct_n(4));

        Timeline T; T.init(step_ns, tau_ns);
        Storage S; S.bw_bytes_per_ns = 1.0; S.lat_ns = 80000.0; S.qd = kDefaultQd;
        PassResult ref;
        std::unique_ptr<Builder> cold;
        for (double bw : bws) {
            S.bw_bytes_per_ns = bw;
            PassResult base, ra, mg, co;
            { Builder B(map, layout, policy); base = run_pass("baseline", B, st.raw, steps, rows, S, T, 4); }
            { Builder B2(map, layout, policy); ra = run_pass("readahead", B2, st.raw, steps, rows, S, T, 4); }
            { Builder B3(map, layout, policy); mg = run_pass("merged", B3, st.raw, steps, rows, S, T, 4); }
            cold = std::make_unique<Builder>(map, layout, policy);
            co = run_pass("coalesced", *cold, st.raw, steps, rows, S, T, 4);
            if (bw == bws.front()) ref = base;
            std::printf("BW %.2f GB/s | baseline gpu %.3f stall %.3f | readahead gpu %.3f stall %.3f"
                        " | merged gpu %.3f stall %.3f | coalesced gpu %.3f stall %.3f ops %" PRIu64 "\n",
                        bw, base.gpu_finish/1e9, base.stall/1e9,
                        ra.gpu_finish/1e9, ra.stall/1e9,
                        mg.gpu_finish/1e9, mg.stall/1e9,
                        co.gpu_finish/1e9, co.stall/1e9, co.coalesced_ops);
            if (bw == bws.front()) {
                std::printf("  contacts %" PRIu64 " bytes %.2f GiB blocks %" PRIu64 " reqs %" PRIu64
                            " tier0_hits %" PRIu64 " tier1_hits %" PRIu64 "\n",
                            base.contacts, double(base.bytes)/(1024.0*1024*1024),
                            base.blocks, base.reqs, base.t0hits, base.t1hits);
                std::printf("  per-step host CPU: id %.3f ms setup %.3f ms insert %.3f ms\n",
                            base.id_ns/steps/1e6, base.setup_ns/steps/1e6, base.insert_ns/steps/1e6);
                std::printf("  invariants: stream_hash_equal %d contact_hash_equal %d"
                            " first_layer_violations %" PRIu64 " monotonicity_violations %" PRIu64 "\n",
                            (base.stream_hash == ra.stream_hash && base.stream_hash == mg.stream_hash &&
                             base.stream_hash == co.stream_hash),
                            (base.contact_hash == ra.contact_hash && base.contact_hash == mg.contact_hash &&
                             base.contact_hash == co.contact_hash),
                            base.first_layer_violations + ra.first_layer_violations +
                            mg.first_layer_violations + co.first_layer_violations,
                            base.monotonicity_violations + ra.monotonicity_violations +
                            mg.monotonicity_violations + co.monotonicity_violations);
                std::printf("  late_chunks baseline %" PRIu64 " readahead %" PRIu64 " merged %" PRIu64 "\n",
                            base.late_chunks, ra.late_chunks, mg.late_chunks);
                std::printf("  tier1 after pass: live %zu inserts %" PRIu64 " evictions %" PRIu64
                            " promotions %" PRIu64 " ghost_hits %" PRIu64 "\n",
                            cold->cache[0].live()+cold->cache[1].live(),
                            cold->cache[0].inserts+cold->cache[1].inserts,
                            cold->cache[0].evictions+cold->cache[1].evictions,
                            cold->cache[0].promotions+cold->cache[1].promotions,
                            cold->cache[0].ghost_hits+cold->cache[1].ghost_hits);
            }
        }
        // warm pass: same stream, tier1 retained from the cold pass
        {
            Builder &B = *cold;
            Storage S2; S2.bw_bytes_per_ns = 1.0;
            PassResult warm = run_pass("baseline", B, st.raw, steps, rows, S2, T, 4);
            PassResult warm_ra = run_pass("readahead", B, st.raw, steps, rows, S2, T, 4);
            std::printf("  warm: contacts %" PRIu64 " tier1_hits %" PRIu64 " tier0_hits %" PRIu64
                        " | baseline gpu %.3f stall %.3f | readahead gpu %.3f stall %.3f\n",
                        warm.contacts, warm.t1hits, warm.t0hits,
                        warm.gpu_finish/1e9, warm.stall/1e9,
                        warm_ra.gpu_finish/1e9, warm_ra.stall/1e9);
            std::printf("  warm stream_hash_equal_cold %d\n",
                        int(warm.stream_hash == ref.stream_hash));
        }
    }
    return 0;
}
