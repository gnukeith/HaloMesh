// D255: join D228 one-fork journal and D229 exact tree attention at V offsets.
// Host CPU witness only. Synthetic words/tokens; no device/model/weight claim.
#include "fork_journal.hpp"
#include "v_interface_delta.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// Use the supplied D229 CPU source witness directly (predicate, replay, plan).
#define main d229_source_witness_main_unused
#include "d229.cpp"
#undef main

namespace d255 {

using hm::fork::Counters;
using hm::fork::ForkOutcome;
using hm::fork::ForkPlan;
using hm::fork::ForkStatus;
using hm::fork::ForkWorkspace;
using hm::fork::PagePool;
using hm::fork::State;
using hm::fork::Winner;

using Clock = std::chrono::steady_clock;
constexpr uint32_t kEosId = 1;          // V kEosId: nonzero EOS terminates
constexpr unsigned kTokenLayer = 2;     // ratio-2 / source 0, exercises pages+comp

static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

struct Checker {
    int total = 0;
    int failures = 0;
    void check(bool ok, const std::string& msg) {
        ++total;
        if (!ok) ++failures;
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg.c_str());
    }
    void info(const std::string& msg) { std::printf("  [INFO] %s\n", msg.c_str()); }
};

// ---------------------------------------------------------------- SHA-256
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t used = 0;

    static inline uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) |
                   (uint32_t(p[4*i+2]) << 8) | uint32_t(p[4*i+3]);
        for (unsigned i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        bitlen += uint64_t(len) * 8u;
        while (len) {
            size_t take = std::min(len, size_t(64) - used);
            std::memcpy(buf + used, p, take);
            used += take; p += take; len -= take;
            if (used == 64) { block(buf); used = 0; }
        }
    }
    void update_u32(uint32_t v) {
        uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
        update(b, 4);
    }
    void update_u64(uint64_t v) {
        uint8_t b[8];
        for (unsigned i = 0; i < 8; ++i) b[i] = uint8_t(v >> (8 * i));
        update(b, 8);
    }
    std::array<uint8_t, 32> finish() {
        uint64_t bits = bitlen;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (used != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (unsigned i = 0; i < 8; ++i) lenb[i] = uint8_t(bits >> (8 * (7 - i)));
        update(lenb, 8);
        std::array<uint8_t, 32> out{};
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned j = 0; j < 4; ++j)
                out[i * 4 + j] = uint8_t(h[i] >> (8 * (3 - j)));
        return out;
    }
};

static std::string hex_bytes(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : d) { s.push_back(kHex[b >> 4]); s.push_back(kHex[b & 15]); }
    return s;
}

// ---------------------------------------------------------- state comparison
struct StateDiff {
    uint64_t ring_slices = 0, comp_bytes = 0;
    uint64_t pages = 0, page_table = 0;
    uint64_t page_records = 0, page_bytes = 0;
    bool fields = false;
    std::string first;
    bool empty() const {
        return ring_slices == 0 && comp_bytes == 0 && pages == 0 && page_table == 0 &&
               page_records == 0 && page_bytes == 0 && !fields;
    }
    std::string summary() const {
        if (empty()) return "exact";
        std::ostringstream os;
        bool first_item = true;
        auto add = [&](const char* k, uint64_t v) {
            if (!v) return;
            if (!first_item) os << ",";
            os << k << "=" << v;
            first_item = false;
        };
        add("ring_slices", ring_slices);
        add("comp_bytes", comp_bytes);
        add("pages", pages);
        add("page_table", page_table);
        add("page_records", page_records);
        add("page_bytes", page_bytes);
        if (fields) { if (!first_item) os << ","; os << "fields"; }
        if (!first.empty()) os << " first=" << first;
        return os.str();
    }
};

static StateDiff diff_states(const State& a, const State& b) {
    StateDiff d;
    if (a.ring != b.ring) {
        for (unsigned layer = 0; layer < hm::fork::kLayers; ++layer)
            for (unsigned slot = 0; slot < hm::fork::kWindow; ++slot) {
                size_t off = hm::fork::ring_local_off(layer, slot);
                if (std::memcmp(a.ring.data() + off, b.ring.data() + off,
                                hm::fork::kWindowBytes) != 0) {
                    ++d.ring_slices;
                    if (d.first.empty()) {
                        std::ostringstream os;
                        os << "ring(layer=" << layer << ",slot=" << slot << ")";
                        d.first = os.str();
                    }
                }
            }
    }
    if (a.comp_state != b.comp_state) {
        for (size_t off = 0; off + 2048 <= a.comp_state.size(); off += 2048)
            if (std::memcmp(a.comp_state.data() + off, b.comp_state.data() + off, 2048) != 0)
                d.comp_bytes += 2048;
    }
    for (uint32_t i = 0; i < uint32_t(hm::fork::kPageTableStride); ++i) {
        if (a.pages[i] != b.pages[i]) ++d.pages;
        if (a.page_table_dev[i] != b.page_table_dev[i]) ++d.page_table;
    }
    for (uint32_t l = 0; l < uint32_t(hm::fork::kPageTableStride); ++l) {
        uint32_t ap = a.pages[l], bp = b.pages[l];
        if (ap == hm::fork::kInvalidPage && bp == hm::fork::kInvalidPage) continue;
        if (ap == hm::fork::kInvalidPage || bp == hm::fork::kInvalidPage) {
            d.page_records += hm::fork::kPageRows;
            d.page_bytes += hm::fork::kKvPageBytes;
            if (d.first.empty()) d.first = "page_presence";
            continue;
        }
        if (ap >= PagePool::kCapacity || bp >= PagePool::kCapacity ||
            a.pool.payload[ap].size() != hm::fork::kKvPageBytes ||
            b.pool.payload[bp].size() != hm::fork::kKvPageBytes) {
            d.page_records += hm::fork::kPageRows;
            d.page_bytes += hm::fork::kKvPageBytes;
            if (d.first.empty()) d.first = "page_payload_missing";
            continue;
        }
        const auto& pa = a.pool.payload[ap];
        const auto& pb = b.pool.payload[bp];
        for (uint32_t i = 0; i < hm::fork::kPageRows; ++i) {
            bool lat = std::memcmp(pa.data() + hm::fork::page_latent_off(i),
                                   pb.data() + hm::fork::page_latent_off(i),
                                   hm::fork::kLatentBytes) != 0;
            bool key = std::memcmp(pa.data() + hm::fork::page_key_off(i),
                                   pb.data() + hm::fork::page_key_off(i),
                                   hm::fork::kKeyBytes) != 0;
            if (lat || key) {
                ++d.page_records;
                if (lat) d.page_bytes += hm::fork::kLatentBytes;
                if (key) d.page_bytes += hm::fork::kKeyBytes;
                if (d.first.empty()) {
                    std::ostringstream os;
                    os << "page(logical=" << l << ",rec=" << i << ")";
                    d.first = os.str();
                }
            }
        }
    }
    if (a.eng_hist != b.eng_hist) {
        d.fields = true;
        if (d.first.empty()) d.first = "eng_hist";
    }
    if (a.pos_tokens != b.pos_tokens) {
        d.fields = true;
        if (d.first.empty()) d.first = "pos_tokens";
    }
    if (a.emitted_tokens != b.emitted_tokens) {
        d.fields = true;
        if (d.first.empty()) d.first = "emitted_tokens";
    }
    if (a.processed != b.processed || a.emitted != b.emitted || a.anchor != b.anchor ||
        a.finished != b.finished) {
        d.fields = true;
        if (d.first.empty()) d.first = "counters";
    }
    return d;
}

static std::string state_digest(const State& st) {
    Sha256 s;
    s.update_u32(st.processed);
    s.update_u32(st.emitted);
    s.update_u32(st.anchor);
    s.update_u32(st.finished ? 1u : 0u);
    s.update_u64(st.pos_tokens.size());
    for (uint32_t t : st.pos_tokens) s.update_u32(t);
    s.update_u64(st.emitted_tokens.size());
    for (uint32_t t : st.emitted_tokens) s.update_u32(t);
    for (int64_t h : st.eng_hist) s.update_u64(uint64_t(h));
    s.update(st.ring.data(), st.ring.size());
    s.update(st.comp_state.data(), st.comp_state.size());
    s.update(st.pages.data(), st.pages.size() * sizeof(uint32_t));
    s.update(st.page_table_dev.data(), st.page_table_dev.size() * sizeof(uint32_t));
    for (uint32_t l = 0; l < uint32_t(hm::fork::kPageTableStride); ++l) {
        uint32_t phys = st.pages[l];
        if (phys == hm::fork::kInvalidPage) continue;
        s.update_u32(l);
        s.update_u32(phys);
        if (phys < PagePool::kCapacity) {
            const auto& p = st.pool.payload[phys];
            s.update_u64(p.size());
            if (!p.empty()) s.update(p.data(), p.size());
        }
    }
    return hex_bytes(s.finish());
}

// ---------------------------------------------------------- deterministic KV
static uint64_t history_seed_for(uint32_t hist, uint32_t p0) {
    return hm::fork::mix64(0xD2555EED12345678ULL ^
                           (uint64_t(hist + 1) * 0x9E3779B97F4A7C15ULL) ^
                           (uint64_t(p0) << 32) ^ 0xC0FFEEULL);
}

static Vec vec_from_bytes(const uint8_t* data, size_t n, uint64_t hist_seed, uint64_t tag) {
    uint64_t h = hm::fork::mix64(hist_seed ^ (tag * 0xBF58476D1CE4E5B9ULL) ^
                                 (uint64_t(n) << 24));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, data + i, 8);
        h = hm::fork::mix64(h ^ w);
    }
    if (i < n) {
        uint64_t tail = 0;
        unsigned rem = 0;
        for (; i < n; ++i, ++rem) tail |= uint64_t(data[i]) << (8 * rem);
        h = hm::fork::mix64(h ^ tail ^ (uint64_t(rem) << 48));
    }
    SplitMix rng(h);
    Vec v{};
    for (unsigned d = 0; d < 512; ++d) {
        uint64_t r = rng.next();
        int iv = int(r % 33) - 16;
        float f = float(iv) / 8.f;
        if ((d % 97u) == 0u) f *= 4.f;
        v[d] = bf16(f);
    }
    return v;
}

static uint64_t fold_tokens(uint64_t seed, const std::vector<uint32_t>& seq) {
    uint64_t h = hm::fork::mix64(seed ^ (uint64_t(seq.size()) * 0x94D049BB133111EBULL));
    for (uint32_t t : seq)
        h = hm::fork::mix64(h ^ (uint64_t(t) + 1u) * 0x9E3779B97F4A7C15ULL);
    return h;
}

static void make_q(Vec& q, uint64_t hist_seed, unsigned layer, unsigned head,
                   const std::vector<uint32_t>& seq) {
    uint64_t h = fold_tokens(hist_seed, seq);
    fill_vec(q, h, 0x400000ULL + uint64_t(layer) * 1024ULL + head, unsigned(h & 3u));
}

static float sink_for(uint64_t hist_seed, unsigned layer, unsigned head) {
    uint64_t x = hm::fork::mix64(hist_seed ^ (uint64_t(layer) << 24) ^ uint64_t(head));
    return float(int(head % 7) - 3) * 0.25f + 0.5f + float(int(x % 9) - 4) * 0.0625f;
}

static uint32_t token_from_result(const ReplayResult& r) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    auto add = [&](uint64_t v) { h = hm::fork::mix64(h ^ v); };
    add(r.denom_bits);
    add(r.peak_bits);
    for (u16 x : r.out_bf) add(x);
    for (u8 b : r.packed) add(uint64_t(b) + 0x100ULL);
    if ((h & 0xfu) == 0u) return kEosId;
    return 2u + uint32_t((h >> 16) % 62u);
}

// ---------------------------------------------------- chain attention row
struct ChainEval {
    bool ok = false;
    std::string why;
    ReplayResult res;
    uint32_t token = 0;
    unsigned n = 0, tree_start = 0, width = 0, bank_rows = 0;
};

static ChainEval eval_chain_query(const State& base, uint32_t start_pos,
                                  const std::vector<uint32_t>& tokens,
                                  const std::vector<uint8_t>& branches,
                                  unsigned layer, uint64_t hist_seed, unsigned head,
                                  uint32_t stride_base_p0) {
    ChainEval out;
    const unsigned L = unsigned(tokens.size());
    if (!L || tokens.size() != branches.size() || base.processed != start_pos ||
        base.pos_tokens.size() != start_pos) {
        out.why = "invalid chain base/shape";
        return out;
    }
    const unsigned cr = compress_ratio(layer);
    const unsigned source = source_enum(layer);
    const unsigned P = std::min<uint32_t>(start_pos, 127u);
    const uint32_t prefix_start = start_pos - P;
    const uint32_t max_pos = start_pos + L - 1u;
    unsigned max_avail = cr ? (max_pos + 1u) / cr : 0u;
    if (max_avail > unsigned(kIndexTopK)) max_avail = unsigned(kIndexTopK);
    const unsigned rpp = page_rows_per_page(source);
    struct CRow { unsigned group; unsigned bidx; };
    std::vector<CRow> crows;
    std::vector<int> group_bank(max_avail, -1);
    for (unsigned g = 0; g < max_avail; ++g) {
        const unsigned completed = cr == 1 ? g : 2u * g + 1u;
        const unsigned logical = g / rpp;
        bool available = false;
        if (completed < start_pos) {
            if (logical < base.pages.size() && base.pages[logical] != hm::fork::kInvalidPage) {
                uint32_t phys = base.pages[logical];
                available = phys < PagePool::kCapacity &&
                            base.pool.payload[phys].size() == hm::fork::kKvPageBytes;
            }
        } else if (completed <= max_pos &&
                   logical >= start_pos / hm::fork::kPageTokens &&
                   logical <= max_pos / hm::fork::kPageTokens) {
            available = true;
        }
        if (!available) continue;
        unsigned bidx = P + unsigned(crows.size());
        crows.push_back({g, bidx});
        group_bank[g] = int(bidx);
    }
    const unsigned C = unsigned(crows.size());
    const unsigned tree_start = P + C;
    const unsigned n = tree_start + L;
    std::vector<Vec> bank(n);
    for (unsigned p = 0; p < P; ++p) {
        uint32_t pos = prefix_start + p;
        const uint8_t* ptr = base.ring.data() + hm::fork::ring_local_off(layer, pos);
        bank[p] = vec_from_bytes(ptr, hm::fork::kWindowBytes, hist_seed, 0x100000ULL + pos);
    }
    for (unsigned ci = 0; ci < C; ++ci) {
        const unsigned g = crows[ci].group;
        const unsigned bidx = crows[ci].bidx;
        const unsigned completed = cr == 1 ? g : 2u * g + 1u;
        std::array<uint8_t, hm::fork::kKvRecordBytes> raw{};
        if (completed < start_pos) {
            const unsigned logical = g / rpp;
            const uint32_t phys = base.pages[logical];
            const uint32_t index = source == 3
                ? 192u + (completed % hm::fork::kWindow)
                : 64u * source + (g % rpp);
            const auto& pay = base.pool.payload[phys];
            std::memcpy(raw.data(), pay.data() + hm::fork::page_latent_off(index),
                        hm::fork::kLatentBytes);
            std::memcpy(raw.data() + hm::fork::kLatentBytes,
                        pay.data() + hm::fork::page_key_off(index), hm::fork::kKeyBytes);
        } else {
            const unsigned ridx = completed - start_pos;
            if (ridx >= L) { out.why = "comp row outside chain"; return out; }
            uint32_t tok = tokens[ridx], prev = 0;
            uint8_t brc = branches[ridx];
            if (cr == 2) {
                if (completed == start_pos)
                    prev = start_pos > 0 ? base.pos_tokens[start_pos - 1] : 0u;
                else
                    prev = tokens[ridx - 1];
            }
            auto rec = hm::fork::page_record_bytes(source, completed, prev, tok, brc);
            std::memcpy(raw.data(), rec.latent.data(), hm::fork::kLatentBytes);
            std::memcpy(raw.data() + hm::fork::kLatentBytes, rec.key.data(), hm::fork::kKeyBytes);
        }
        bank[bidx] = vec_from_bytes(raw.data(), raw.size(), hist_seed,
                                    0x300000ULL + uint64_t(g) * 4ULL);
    }
    for (unsigned j = 0; j < L; ++j) {
        uint32_t pos = start_pos + j;
        uint32_t tok = tokens[j];
        uint8_t br = branches[j];
        auto rb = hm::fork::row_bytes(pos, tok, br, layer);
        bank[tree_start + j] = vec_from_bytes(rb.data(), rb.size(), hist_seed,
                                              0x100000ULL + pos);
    }
    const unsigned qidx = L - 1;
    const uint32_t qpos = start_pos + qidx;
    const uint32_t lo = qpos > 127u ? qpos - 127u : 0u;
    const uint32_t p_begin = std::max(lo, prefix_start);
    std::vector<int> idx;
    idx.reserve(256);
    for (uint32_t p = p_begin; p < start_pos; ++p) idx.push_back(int(p - prefix_start));
    for (unsigned j = 0; j < L; ++j) idx.push_back(int(tree_start + j));
    unsigned avail = cr ? (qpos + 1u) / cr : 0u;
    if (avail > max_avail) avail = max_avail;
    for (unsigned g = 0; g < avail; ++g) idx.push_back(group_bank[g]);
    uint32_t basep = stride_base_p0 ? stride_base_p0 : start_pos;
    unsigned ma_full = cr ? (basep + 4u) / cr : 0u;
    if (ma_full > unsigned(kIndexTopK)) ma_full = unsigned(kIndexTopK);
    unsigned stride = std::min<uint32_t>(basep + 4u, unsigned(kWindow)) + ma_full;
    if (stride < idx.size()) stride = unsigned(idx.size());
    while (idx.size() < stride) idx.push_back(-1);
    std::vector<uint32_t> seq = base.pos_tokens;
    seq.insert(seq.end(), tokens.begin(), tokens.begin() + qidx + 1);
    Vec q;
    make_q(q, hist_seed, layer, head, seq);
    float sink = sink_for(hist_seed, layer, head);
    out.res = replay_impl(q, layer, qpos, sink, idx, unsigned(idx.size()), n, tree_start,
                          bank.data(), nullptr, DotMode::HeadsLayout);
    if (out.res.invalid) { out.why = "invalid replay"; return out; }
    out.token = token_from_result(out.res);
    out.n = n; out.tree_start = tree_start; out.width = unsigned(idx.size());
    out.bank_rows = n;
    out.ok = true;
    return out;
}

// ---------------------------------------------------- integrated tree bank
static bool tree_token_at(const State& parent, const ForkPlan& fp, uint32_t p0,
                          uint32_t pos, int owner, uint32_t& out) {
    if (pos < p0) {
        if (pos >= parent.pos_tokens.size()) return false;
        out = parent.pos_tokens[pos];
        return true;
    }
    if (pos == p0) {
        out = fp.trunk_tokens[0];
        return true;
    }
    uint32_t depth = pos - p0;
    if (depth < 1 || depth > 3) return false;
    unsigned r = 2u * depth - 1u + (owner < 0 ? 0u : unsigned(owner));
    if (r >= fp.rows.size()) return false;
    out = fp.rows[r].token;
    return true;
}

struct TreeBankBuilt {
    bool ok = false;
    std::string why;
    Plan pl;
    std::vector<Vec> bank;
};

static TreeBankBuilt build_tree_bank(const State& parent, const ForkPlan& fp,
                                     unsigned layer, uint64_t hist_seed,
                                     bool page1_present) {
    TreeBankBuilt out;
    if (fp.row_count != 7 || fp.C != 0 || fp.S != 3 || fp.T != 1) {
        out.why = "not 1+2x3 fork plan";
        return out;
    }
    PageModel pages;
    pages.present = {true, page1_present, false, false};
    out.pl = build_plan(fp.p0, layer, pages, false, false, false);
    const Plan& pl = out.pl;
    if (pl.m != 7 || pl.tree_rows != 7 ||
        pl.tree_start + 7 != pl.n || pl.P + pl.C + 7 != pl.n) {
        out.why = "unexpected D229 plan geometry";
        return out;
    }
    for (unsigned r = 0; r < 7; ++r) {
        const uint8_t want_branch = r == 0 ? 0u : (r % 2 ? 1u : 2u);
        if (fp.rows[r].abs_pos != pl.pos[r] || fp.rows[r].branch != want_branch ||
            fp.rows[r].depth != pl.depth[r]) {
            out.why = "fork row does not match D229 BFS layout";
            return out;
        }
    }
    out.bank.assign(pl.n, Vec{});
    for (unsigned p = 0; p < pl.P; ++p) {
        uint32_t pos = pl.prefix_start + p;
        if (pos >= parent.pos_tokens.size()) {
            out.why = "prefix token/ring position absent";
            return out;
        }
        const uint8_t* ptr = parent.ring.data() + hm::fork::ring_local_off(layer, pos);
        out.bank[p] = vec_from_bytes(ptr, hm::fork::kWindowBytes, hist_seed,
                                     0x100000ULL + pos);
    }
    const unsigned source = pl.source;
    const unsigned rpp = page_rows_per_page(source);
    for (unsigned ci = 0; ci < pl.comp_rows.size(); ++ci) {
        const auto& cr = pl.comp_rows[ci];
        const unsigned g = cr.group;
        const unsigned bidx = pl.P + ci;
        const unsigned completed = pl.cr == 1 ? g : 2u * g + 1u;
        std::array<uint8_t, hm::fork::kKvRecordBytes> raw{};
        if (completed < pl.p0) {
            const unsigned logical = g / rpp;
            if (logical >= parent.pages.size() ||
                parent.pages[logical] == hm::fork::kInvalidPage) {
                out.why = "shared compressed page missing";
                return out;
            }
            const uint32_t phys = parent.pages[logical];
            if (phys >= PagePool::kCapacity ||
                parent.pool.payload[phys].size() != hm::fork::kKvPageBytes) {
                out.why = "shared compressed payload missing";
                return out;
            }
            const uint32_t index = source == 3
                ? 192u + (completed % hm::fork::kWindow)
                : 64u * source + (g % rpp);
            const auto& pay = parent.pool.payload[phys];
            std::memcpy(raw.data(), pay.data() + hm::fork::page_latent_off(index),
                        hm::fork::kLatentBytes);
            std::memcpy(raw.data() + hm::fork::kLatentBytes,
                        pay.data() + hm::fork::page_key_off(index), hm::fork::kKeyBytes);
        } else {
            const int owner = cr.owner;
            const uint8_t branch_code = owner < 0 ? 0u : uint8_t(1 + owner);
            uint32_t tok = 0, prev = 0;
            if (!tree_token_at(parent, fp, pl.p0, completed, owner, tok)) {
                out.why = "compressed token unavailable";
                return out;
            }
            if (pl.cr == 2) {
                if (!tree_token_at(parent, fp, pl.p0, completed - 1u, owner, prev)) {
                    out.why = "compressed prev token unavailable";
                    return out;
                }
            }
            auto rec = hm::fork::page_record_bytes(source, completed, prev, tok, branch_code);
            std::memcpy(raw.data(), rec.latent.data(), hm::fork::kLatentBytes);
            std::memcpy(raw.data() + hm::fork::kLatentBytes, rec.key.data(), hm::fork::kKeyBytes);
        }
        out.bank[bidx] = vec_from_bytes(raw.data(), raw.size(), hist_seed,
                                        0x300000ULL + uint64_t(g) * 4ULL);
    }
    for (unsigned r = 0; r < 7; ++r) {
        const auto& rr = fp.rows[r];
        auto rb = hm::fork::row_bytes(rr.abs_pos, rr.token, rr.branch, layer);
        out.bank[pl.tree_start + r] = vec_from_bytes(rb.data(), rb.size(), hist_seed,
                                                      0x100000ULL + rr.abs_pos);
    }
    out.ok = true;
    return out;
}

static std::vector<uint32_t> tree_causal_seq(const State& parent, const ForkPlan& fp,
                                             unsigned r) {
    std::vector<uint32_t> seq = parent.pos_tokens;
    auto anc = ancestor_list(r);
    for (int tr : anc) seq.push_back(fp.rows[size_t(tr)].token);
    return seq;
}

static bool replay_equal(const ReplayResult& a, const ReplayResult& b) {
    return !a.invalid && !b.invalid && a.denom_bits == b.denom_bits &&
           a.peak_bits == b.peak_bits && a.out_bf == b.out_bf && a.packed == b.packed;
}

struct TreeHead0 {
    bool ok = false;
    std::string why;
    Plan pl;
    std::vector<Vec> bank;
    std::array<ReplayResult, 7> tree{};
    std::array<ReplayResult, 7> serial{};
    std::array<uint32_t, 7> token{};
    std::array<bool, 7> matched{};
};

static TreeHead0 eval_tree_head0(const State& parent, const ForkPlan& fp, unsigned layer,
                                 uint64_t hist_seed, bool page1_present,
                                 bool moved_positions, bool chain_mask) {
    TreeHead0 out;
    auto bb = build_tree_bank(parent, fp, layer, hist_seed, page1_present);
    if (!bb.ok) { out.why = bb.why; return out; }
    out.pl = bb.pl;
    out.bank = std::move(bb.bank);
    const Plan& pl = out.pl;
    for (unsigned r = 0; r < 7; ++r) {
        auto seq = tree_causal_seq(parent, fp, r);
        Vec q;
        make_q(q, hist_seed, layer, 0, seq);
        float sink = sink_for(hist_seed, layer, 0);
        std::vector<int> t_idx(pl.indices.begin() + size_t(r) * pl.width,
                               pl.indices.begin() + size_t(r + 1) * pl.width);
        unsigned branch = pl.branch[r] < 0 ? 0u : unsigned(pl.branch[r]);
        auto s_idx = build_serial_indices(pl, branch, pl.depth[r]);
        u16 mask = chain_mask ? u16(0xffffu) : pl.masks[r];
        unsigned qpos = moved_positions ? (pl.p0 + r) : pl.pos[r];
        out.tree[r] = replay_impl(q, layer, qpos, sink, t_idx, pl.width, pl.n,
                                  pl.tree_start, out.bank.data(), &mask, DotMode::HeadsLayout);
        out.serial[r] = replay_impl(q, layer, pl.pos[r], sink, s_idx,
                                    unsigned(s_idx.size()), pl.n, pl.tree_start,
                                    out.bank.data(), nullptr, DotMode::HeadsLayout);
        out.matched[r] = replay_equal(out.tree[r], out.serial[r]);
        out.token[r] = token_from_result(out.tree[r]);
    }
    out.ok = true;
    return out;
}

struct ParityStat {
    bool exact = false;
    uint64_t rows_checked = 0, heads_checked = 0, mismatches = 0;
    unsigned n = 0, tree_start = 0, width = 0, P = 0, C = 0;
    unsigned shared_comp = 0, private_comp = 0;
    uint64_t bank_bytes = 0;
};

static ParityStat run_parity(const State& parent, const ForkPlan& fp, unsigned layer,
                             uint64_t hist_seed, unsigned heads) {
    ParityStat out;
    auto bb = build_tree_bank(parent, fp, layer, hist_seed, true);
    if (!bb.ok) { ++out.mismatches; return out; }
    const Plan& pl = bb.pl;
    out.n = pl.n; out.tree_start = pl.tree_start; out.width = pl.width;
    out.P = pl.P; out.C = pl.C;
    for (const auto& cr : pl.comp_rows)
        if (cr.owner < 0) ++out.shared_comp; else ++out.private_comp;
    out.bank_bytes = uint64_t(pl.n) * 512ULL * 2ULL;
    for (unsigned r = 0; r < 7; ++r) {
        auto seq = tree_causal_seq(parent, fp, r);
        std::vector<int> t_idx(pl.indices.begin() + size_t(r) * pl.width,
                               pl.indices.begin() + size_t(r + 1) * pl.width);
        unsigned branch = pl.branch[r] < 0 ? 0u : unsigned(pl.branch[r]);
        auto s_idx = build_serial_indices(pl, branch, pl.depth[r]);
        auto tv = visible_ids(t_idx, pl.width, pl.n, pl.tree_start, &pl.masks[r]);
        auto sv = visible_ids(s_idx, unsigned(s_idx.size()), pl.n, pl.tree_start, nullptr);
        if (tv != sv) ++out.mismatches;
        ++out.rows_checked;
        for (unsigned h = 0; h < heads; ++h) {
            Vec q;
            make_q(q, hist_seed, layer, h, seq);
            float sink = sink_for(hist_seed, layer, h);
            auto tr = replay_impl(q, layer, pl.pos[r], sink, t_idx, pl.width, pl.n,
                                  pl.tree_start, bb.bank.data(), &pl.masks[r],
                                  DotMode::HeadsLayout);
            auto sr = replay_impl(q, layer, pl.pos[r], sink, s_idx, unsigned(s_idx.size()),
                                  pl.n, pl.tree_start, bb.bank.data(), nullptr,
                                  DotMode::HeadsLayout);
            ++out.heads_checked;
            if (!replay_equal(tr, sr)) ++out.mismatches;
        }
    }
    out.exact = out.mismatches == 0;
    return out;
}

// ------------------------------------------------------- fixtures / walks
struct FrozenProposals {
    std::array<std::array<uint32_t, 3>, 2> tok{};
    uint64_t digest = 0;
    uint32_t root_draw = 0;
};

static uint32_t pick_wrong(uint32_t target, int b, int d, uint64_t seed, uint32_t avoid) {
    uint64_t h = hm::fork::mix64(seed ^ (0xBAD000ULL + uint64_t(b) * 17ULL +
                                        uint64_t(d) * 31ULL + target));
    for (unsigned tries = 0; tries < 128; ++tries) {
        uint32_t cand = 2u + uint32_t((h + uint64_t(tries) * 7ULL) % 62ULL);
        if (cand != kEosId && cand != target && cand != avoid) return cand;
        h = hm::fork::mix64(h ^ (tries + 1));
    }
    return 2u;
}

static FrozenProposals build_proposals(const State& parent, uint32_t p0, uint64_t seed,
                                       Winner winner, unsigned reject_mode) {
    FrozenProposals out;
    const uint32_t y0_res = eval_chain_query(parent, p0, {parent.anchor}, {0},
                                             kTokenLayer, seed, 0, p0).token;
    out.root_draw = y0_res;
    const int winner_b = winner == Winner::A ? 0 : 1;
    const unsigned align_depth = reject_mode >= 4 ? 3u : reject_mode - 1u;
    for (int b = 0; b < 2; ++b) {
        std::vector<uint32_t> path{parent.anchor};
        std::vector<uint8_t> branches{0};
        bool blocked = false;
        for (int d = 1; d <= 3; ++d) {
            uint32_t target;
            if (d == 1) target = y0_res;
            else if (blocked) target = kEosId;
            else {
                auto rr = eval_chain_query(parent, p0, path, branches, kTokenLayer,
                                           seed, 0, p0);
                target = rr.ok ? rr.token : kEosId;
            }
            const bool want_align = (b == winner_b) && (unsigned(d) <= align_depth) &&
                                    target != kEosId && !blocked;
            uint32_t prop;
            if (want_align) {
                prop = target;
            } else {
                uint32_t avoid = (d == 1 && b == 1) ? out.tok[0][0] : UINT32_MAX;
                prop = pick_wrong(target, b, d, seed, avoid);
            }
            out.tok[size_t(b)][size_t(d - 1)] = prop;
            path.push_back(prop);
            branches.push_back(uint8_t(1 + b));
            if (target == kEosId) blocked = true;
        }
    }
    uint64_t h = 0xD255F205EEDULL ^ seed;
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 3; ++j)
            h = hm::fork::mix64(h ^ (uint64_t(b) << 48) ^ (uint64_t(j) << 40) ^
                                (uint64_t(out.tok[size_t(b)][size_t(j)]) + 1ULL));
    out.digest = h;
    return out;
}

static ForkPlan make_fork_plan_custom(const State& parent, uint32_t p0,
                                      const FrozenProposals& props, uint32_t tag) {
    ForkPlan plan;
    plan.p0 = p0;
    plan.C = 0;
    plan.S = 3;
    plan.T = 1;
    plan.tag = tag;
    plan.trunk_tokens.push_back(parent.anchor);
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 3; ++j)
            plan.suffix[size_t(b)].push_back(props.tok[size_t(b)][size_t(j)]);
    const uint32_t prev0 = p0 > 0 ? parent.pos_tokens[p0 - 1] : 0u;
    plan.rows.push_back({0, 0, p0, parent.anchor, 0u, prev0});
    for (uint32_t j = 0; j < 3; ++j) {
        uint32_t depth = 1u + j;
        uint32_t pos = p0 + depth;
        for (uint32_t name = 0; name < 2; ++name) {
            uint32_t prev = j == 0 ? parent.anchor : plan.suffix[name][j - 1];
            plan.rows.push_back({uint32_t(plan.rows.size()), depth, pos,
                                 plan.suffix[name][j], 1u + name, prev});
        }
    }
    plan.row_count = uint32_t(plan.rows.size());
    return plan;
}

struct WalkResult {
    uint32_t kept = 0, terminal = 0;
    Winner winner = Winner::A;
    bool correction = false, eos = false, finished = false, full_accept = false;
    std::vector<uint32_t> toks, branches, emits;
};

static WalkResult walk_tree(const ForkPlan& fp, const std::array<uint32_t, 7>& y) {
    WalkResult w;
    w.toks.push_back(fp.trunk_tokens[0]);
    w.branches.push_back(0u);
    uint32_t y0 = y[0];
    w.emits.push_back(y0);
    if (y0 == kEosId) {
        w.kept = 1; w.terminal = y0; w.eos = true; w.finished = true;
        return w;
    }
    int br = -1;
    if (fp.suffix[0][0] == y0) br = 0;
    else if (fp.suffix[1][0] == y0) br = 1;
    if (br < 0) {
        w.kept = 1; w.terminal = y0; w.correction = true;
        return w;
    }
    w.winner = br == 0 ? Winner::A : Winner::B;
    w.toks.push_back(fp.suffix[size_t(br)][0]);
    w.branches.push_back(uint8_t(1 + br));
    for (unsigned d = 1; d <= 3; ++d) {
        unsigned r = 2u * d - 1u + unsigned(br);
        uint32_t yd = y[r];
        if (d == 3) {
            w.emits.push_back(yd);
            w.kept = 4; w.terminal = yd; w.full_accept = true;
            w.eos = yd == kEosId; w.finished = w.eos;
            return w;
        }
        uint32_t next = fp.suffix[size_t(br)][d];
        if (yd == next && yd != kEosId) {
            w.emits.push_back(yd);
            w.toks.push_back(next);
            w.branches.push_back(uint8_t(1 + br));
            continue;
        }
        w.emits.push_back(yd);
        w.kept = d + 1; w.terminal = yd;
        w.eos = yd == kEosId; w.finished = w.eos;
        w.correction = yd != kEosId && yd != next;
        return w;
    }
    return w;
}

static WalkResult walk_branch(const ForkPlan& fp, int br,
                              const std::array<uint32_t, 4>& y) {
    WalkResult w;
    w.winner = br == 0 ? Winner::A : Winner::B;
    w.toks.push_back(fp.trunk_tokens[0]);
    w.branches.push_back(0u);
    uint32_t y0 = y[0];
    w.emits.push_back(y0);
    if (y0 == kEosId) {
        w.kept = 1; w.terminal = y0; w.eos = true; w.finished = true;
        return w;
    }
    if (y0 != fp.suffix[size_t(br)][0]) {
        w.kept = 1; w.terminal = y0; w.correction = true;
        return w;
    }
    w.toks.push_back(fp.suffix[size_t(br)][0]);
    w.branches.push_back(uint8_t(1 + br));
    for (unsigned d = 1; d <= 3; ++d) {
        uint32_t yd = y[d];
        if (d == 3) {
            w.emits.push_back(yd);
            w.kept = 4; w.terminal = yd; w.full_accept = true;
            w.eos = yd == kEosId; w.finished = w.eos;
            return w;
        }
        uint32_t next = fp.suffix[size_t(br)][d];
        if (yd == next && yd != kEosId) {
            w.emits.push_back(yd);
            w.toks.push_back(next);
            w.branches.push_back(uint8_t(1 + br));
            continue;
        }
        w.emits.push_back(yd);
        w.kept = d + 1; w.terminal = yd;
        w.eos = yd == kEosId; w.finished = w.eos;
        w.correction = yd != kEosId && yd != next;
        return w;
    }
    return w;
}

// ------------------------------------------------------- chain transaction
struct ChainOutcome {
    ForkStatus status = ForkStatus::Ok;
    State state;
    Counters counters;
    unsigned span_pages = 0;
};

static ChainOutcome run_chain_transaction(const State& parent, uint32_t p0,
                                          const std::array<uint32_t, 4>& row_tokens,
                                          uint8_t branch_code, uint32_t kept,
                                          uint32_t terminal_emit, uint32_t eos_id,
                                          ForkWorkspace& ws,
                                          const hm::fork::RunOptions& opts = {}) {
    ChainOutcome out;
    if (parent.processed != p0 || parent.pos_tokens.size() != p0 ||
        parent.anchor != row_tokens[0] || kept > 4 || (branch_code != 1 && branch_code != 2)) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    hm::fork::CommittedPath path;
    path.kept = kept;
    if (kept > 0) {
        for (uint32_t r = 0; r < kept; ++r) {
            path.toks.push_back(row_tokens[r]);
            path.branches.push_back(r == 0 ? 0u : uint32_t(branch_code));
        }
        for (uint32_t r = 1; r < kept; ++r) path.emits.push_back(row_tokens[r]);
        path.emits.push_back(terminal_emit);
        if (eos_id != 0 && kept > 1) {
            for (size_t r = 0; r + 1 < path.emits.size(); ++r)
                if (path.emits[r] == eos_id) {
                    out.status = ForkStatus::InvalidPlan;
                    return out;
                }
        }
    }
    out.state = parent.clone();
    State& st = out.state;
    Counters& ctr = out.counters;
    if (opts.reset_workspace) ws.begin_step();
    const uint32_t first_logical = p0 / hm::fork::kPageTokens;
    const uint32_t last_logical = (p0 + 3u) / hm::fork::kPageTokens;
    const uint32_t span_pages = last_logical - first_logical + 1u;
    out.span_pages = span_pages;
    std::vector<uint32_t> page_original(span_pages, hm::fork::kInvalidPage);
    for (uint32_t i = 0; i < span_pages; ++i) {
        uint32_t logical = first_logical + i;
        page_original[i] = st.pages[logical];
        ctr.page_snap_r += 4;
        if (!hm::fork::ensure_page(st, logical, ctr)) {
            out.status = ForkStatus::PagePoolExhausted;
            return out;
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        uint32_t pos = p0 + r;
        uint32_t slot = pos % hm::fork::kWindow;
        if (!hm::fork::save_ring_slot(ws, st, slot, r, ctr)) {
            out.status = ForkStatus::JournalOverflow;
            return out;
        }
        hm::fork::write_ring_eval_row(st, pos, row_tokens[r], r == 0 ? 0u : branch_code,
                                      slot, ctr);
    }
    for (uint32_t r = 0; r < 4; ++r) {
        uint32_t pos = p0 + r;
        uint32_t logical = pos / hm::fork::kPageTokens;
        uint32_t phys = st.pages[logical];
        uint8_t br = r == 0 ? 0u : branch_code;
        uint32_t full_i = 192u + pos % hm::fork::kPageTokens;
        if (!hm::fork::save_record_journal(ws, st, phys, full_i, ctr)) {
            out.status = ForkStatus::ScratchOverflow;
            return out;
        }
        if (!hm::fork::write_record(st, logical, full_i,
                                    hm::fork::page_record_bytes(3, pos, 0, row_tokens[r], br))) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        ctr.page_rec_eval_w += hm::fork::kKvRecordBytes;
        if (pos & 1u) {
            uint32_t prev = r > 0 ? row_tokens[r - 1]
                                  : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
            for (uint32_t s = 0; s < 3; ++s) {
                uint32_t idx = 64u * s + ((pos / 2u) % 64u);
                if (!hm::fork::save_record_journal(ws, st, phys, idx, ctr)) {
                    out.status = ForkStatus::ScratchOverflow;
                    return out;
                }
                if (!hm::fork::write_record(st, logical, idx,
                                            hm::fork::page_record_bytes(s, pos, prev,
                                                                        row_tokens[r], br))) {
                    out.status = ForkStatus::InvalidPlan;
                    return out;
                }
                ctr.page_rec_eval_w += hm::fork::kKvRecordBytes;
            }
        }
    }
    std::vector<uint32_t> all_toks(row_tokens.begin(), row_tokens.end());
    std::vector<uint32_t> all_br(4, 0u);
    for (uint32_t r = 1; r < 4; ++r) all_br[r] = branch_code;
    auto all_slices = hm::fork::state_slices_from_rows(p0, all_toks, all_br);
    for (const auto& s : all_slices) {
        size_t off = hm::fork::kForkChildStateOff + size_t(s.c) * 8192 +
                     size_t(s.parity) * 2048;
        if (off + 4096 + 2048 > hm::fork::kSpecSnapBytes) {
            out.status = ForkStatus::ScratchOverflow;
            return out;
        }
        std::memcpy(ws.spec_snap.data() + off, s.kv.data(), 2048);
        std::memcpy(ws.spec_snap.data() + off + 4096, s.gate.data(), 2048);
        ctr.comp_eval_w += 4096;
    }
    std::array<int32_t, hm::fork::kWindow> owner;
    owner.fill(-1);
    for (uint32_t r = 0; r < kept; ++r) owner[(p0 + r) % hm::fork::kWindow] = int32_t(r);
    bool any_ring = false;
    for (uint32_t slot = 0; slot < hm::fork::kWindow; ++slot) {
        if (ws.ring_journal[slot] < 0) continue;
        any_ring = true;
        if (owner[slot] >= 0) {
            uint32_t r = uint32_t(owner[slot]);
            hm::fork::write_ring_promote_row(st, p0 + r, path.toks[r], uint8_t(path.branches[r]),
                                             slot, ctr);
        } else {
            uint32_t jrow = uint32_t(ws.ring_journal[slot]);
            for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
                size_t jo = hm::fork::journal_off(layer, jrow);
                size_t lo = hm::fork::ring_local_off(layer, slot);
                if (jo + hm::fork::kWindowBytes > hm::fork::kJournalBytes ||
                    lo + hm::fork::kWindowBytes > st.ring.size()) {
                    out.status = ForkStatus::JournalOverflow;
                    return out;
                }
                std::memcpy(st.ring.data() + lo, ws.spec_snap.data() + jo,
                            hm::fork::kWindowBytes);
                ctr.journal_restore_r += hm::fork::kWindowBytes;
                ctr.ring_restore_w += hm::fork::kWindowBytes;
            }
        }
    }
    if (any_ring) ctr.ring_scatter_launches = 1;
    const bool has_commit = kept > 0;
    const uint32_t last_committed_logical =
        has_commit ? (p0 + kept - 1) / hm::fork::kPageTokens : 0u;
    std::vector<uint32_t> released;
    for (uint32_t i = 0; i < span_pages; ++i) {
        uint32_t logical = first_logical + i;
        if (page_original[i] == hm::fork::kInvalidPage &&
            (!has_commit || logical > last_committed_logical))
            released.push_back(logical);
    }
    auto is_released = [&](uint32_t logical) {
        return std::find(released.begin(), released.end(), logical) != released.end();
    };
    std::map<uint64_t, hm::fork::Record> desired;
    for (uint32_t r = 0; r < kept; ++r) {
        uint32_t pos = p0 + r;
        uint32_t logical = pos / hm::fork::kPageTokens;
        uint32_t tok = path.toks[r];
        uint32_t br = path.branches[r];
        desired[(uint64_t(logical) << 16) | (192u + pos % hm::fork::kPageTokens)] =
            hm::fork::page_record_bytes(3, pos, 0, tok, br);
        if (pos & 1u) {
            uint32_t prev = r > 0 ? path.toks[r - 1]
                                  : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
            for (uint32_t s = 0; s < 3; ++s) {
                uint32_t idx = 64u * s + ((pos / 2u) % 64u);
                desired[(uint64_t(logical) << 16) | idx] =
                    hm::fork::page_record_bytes(s, pos, prev, tok, br);
            }
        }
    }
    std::array<int32_t, PagePool::kCapacity> phys_to_logical;
    phys_to_logical.fill(-1);
    for (uint32_t i = 0; i < span_pages; ++i) {
        uint32_t logical = first_logical + i;
        uint32_t phys = st.pages[logical];
        if (phys != hm::fork::kInvalidPage) {
            if (phys >= PagePool::kCapacity) { out.status = ForkStatus::InvalidPlan; return out; }
            phys_to_logical[phys] = int32_t(logical);
        }
    }
    for (const auto& e : ws.rec_journal) {
        if (e.phys >= PagePool::kCapacity) continue;
        int32_t logical = phys_to_logical[e.phys];
        if (logical < 0 || is_released(uint32_t(logical))) continue;
        uint64_t key = (uint64_t(uint32_t(logical)) << 16) | e.index;
        if (desired.find(key) != desired.end()) continue;
        size_t base = hm::fork::kForkRecordJournalOff + size_t(e.slot) * hm::fork::kKvRecordBytes;
        if (base + hm::fork::kKvRecordBytes > hm::fork::kForkRecordJournalOff +
                                                   hm::fork::kForkRecordJournalMax) {
            out.status = ForkStatus::ScratchOverflow;
            return out;
        }
        uint32_t phys = st.pages[uint32_t(logical)];
        if (phys >= PagePool::kCapacity || e.index >= hm::fork::kPageRows ||
            st.pool.payload[phys].size() != hm::fork::kKvPageBytes) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        auto& pay = st.pool.payload[phys];
        std::memcpy(pay.data() + hm::fork::page_latent_off(e.index),
                    ws.spec_snap.data() + base, hm::fork::kLatentBytes);
        std::memcpy(pay.data() + hm::fork::page_key_off(e.index),
                    ws.spec_snap.data() + base + hm::fork::kLatentBytes, hm::fork::kKeyBytes);
        ctr.page_rec_restore_r += hm::fork::kKvRecordBytes;
        ctr.page_rec_restore_w += hm::fork::kKvRecordBytes;
    }
    for (const auto& [key, rec] : desired) {
        uint32_t logical = uint32_t(key >> 16);
        uint32_t index = uint32_t(key & 0xFFFFu);
        if (is_released(logical)) continue;
        if (!hm::fork::write_record(st, logical, index, rec)) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        ctr.page_rec_promote_w += hm::fork::kKvRecordBytes;
    }
    for (uint32_t logical : released) {
        uint32_t phys = st.pages[logical];
        if (!st.pool.release(phys)) { out.status = ForkStatus::InvalidPlan; return out; }
        st.pages[logical] = hm::fork::kInvalidPage;
        st.page_table_dev[logical] = hm::fork::kInvalidPage;
        ++ctr.page_release;
        ++ctr.page_table_store_launches;
    }
    if (kept > 0) {
        hm::fork::promote_comp(path, p0, st, ctr);
        for (uint32_t tok : path.toks)
            hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(tok));
        st.pos_tokens.insert(st.pos_tokens.end(), path.toks.begin(), path.toks.end());
        st.emitted_tokens.insert(st.emitted_tokens.end(), path.emits.begin(), path.emits.end());
        st.processed = p0 + kept;
        st.emitted = parent.emitted + kept;
        st.anchor = path.emits.back();
        if (eos_id != 0 && st.anchor == eos_id) st.finished = true;
    }
    return out;
}

// ------------------------------------------------------- whole-page baseline
static ForkOutcome run_cow_page_rival(const State& parent, const ForkPlan& plan,
                                      uint32_t kept, Winner winner,
                                      uint32_t terminal_emit, uint32_t eos_id,
                                      ForkWorkspace& ws,
                                      const hm::fork::RunOptions& opts = {}) {
    using namespace hm::fork;
    ForkOutcome out;
    out.diag.rows = plan.row_count;
    out.diag.kept = kept;
    out.diag.shape_status = check_shape(plan.p0, plan.C, plan.S);
    if (out.diag.shape_status != ShapeStatus::Ok) {
        out.status = ForkStatus::ShapeRejected;
        return out;
    }
    if (plan.row_count != 1u + plan.C + 2u * plan.S || plan.row_count > kHybridMaxRows ||
        plan.T != plan.C + 1u || parent.processed != plan.p0 ||
        plan.trunk_tokens.empty() || plan.trunk_tokens[0] != parent.anchor) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    CommittedPath path;
    if (!build_committed_path(plan, kept, winner, terminal_emit, eos_id, path)) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    out.state = parent.clone();
    State& st = out.state;
    Counters& ctr = out.counters;
    ForkDiagnostics& diag = out.diag;
    if (opts.reset_workspace) ws.begin_step();
    const uint32_t p0 = plan.p0;
    const uint32_t first_logical = p0 / kPageTokens;
    const uint64_t max_pos = uint64_t(p0) + plan.C + plan.S;
    if (max_pos >= kContextMax) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    const uint32_t last_logical = uint32_t(max_pos / kPageTokens);
    if (last_logical >= uint32_t(kPageTableStride)) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    const uint32_t span_pages = last_logical - first_logical + 1;
    diag.span_pages = span_pages;
    if (2ull * span_pages * kKvPageBytes > kForkRecordJournalMax) {
        out.status = ForkStatus::ScratchOverflow;
        return out;
    }
    for (uint32_t i = 0; i < span_pages; ++i) {
        const uint32_t logical = first_logical + i;
        (void)st.pages[logical];
        ctr.page_snap_r += 4;
    }
    for (uint32_t name = 0; name < 2; ++name) {
        for (uint32_t idx = 0; idx < span_pages; ++idx) {
            const uint32_t logical = first_logical + idx;
            const size_t off = kForkRecordJournalOff +
                               (size_t(name) * span_pages + idx) * kKvPageBytes;
            if (off + kKvPageBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            uint8_t* dst = ws.spec_snap.data() + off;
            const uint32_t phys = st.pages[logical];
            if (phys != kInvalidPage && phys < PagePool::kCapacity &&
                st.pool.payload[phys].size() == kKvPageBytes) {
                std::memcpy(dst, st.pool.payload[phys].data(), kKvPageBytes);
            } else {
                std::memset(dst, 0, kKvPageBytes);
            }
            ++ctr.page_cow_copies;
            ctr.page_cow_copy_r += kKvPageBytes;
            ctr.page_cow_copy_w += kKvPageBytes;
        }
    }
    for (uint32_t j = 0; j < plan.S; ++j) {
        const uint32_t pos = p0 + plan.T + j;
        const uint32_t logical = pos / kPageTokens;
        const uint32_t idx = logical - first_logical;
        for (uint32_t name = 0; name < 2; ++name) {
            const size_t off = kForkRecordJournalOff +
                               (size_t(name) * span_pages + idx) * kKvPageBytes;
            if (off + kKvPageBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            uint8_t* page = ws.spec_snap.data() + off;
            const uint32_t branch = 1u + name;
            const uint32_t tok = plan.suffix[name][j];
            const uint32_t full_i = 192u + pos % kPageTokens;
            const Record full = page_record_bytes(3, pos, 0, tok, branch);
            std::memcpy(page + page_latent_off(full_i), full.latent.data(), kLatentBytes);
            std::memcpy(page + page_key_off(full_i), full.key.data(), kKeyBytes);
            ctr.page_rec_eval_w += kKvRecordBytes;
            if (pos & 1u) {
                const uint32_t prev = j == 0 ? plan.trunk_tokens.back()
                                              : plan.suffix[name][j - 1];
                for (uint32_t s = 0; s < 3; ++s) {
                    const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                    const Record rec = page_record_bytes(s, pos, prev, tok, branch);
                    std::memcpy(page + page_latent_off(i), rec.latent.data(), kLatentBytes);
                    std::memcpy(page + page_key_off(i), rec.key.data(), kKeyBytes);
                    ctr.page_rec_eval_w += kKvRecordBytes;
                }
            }
        }
    }
    if (!evaluate_suffix_ring(st, plan, ws, ctr)) {
        out.status = ForkStatus::JournalOverflow;
        return out;
    }
    if (!evaluate_private_comp(plan, ws, ctr)) {
        out.status = ForkStatus::ScratchOverflow;
        return out;
    }
    const auto prefix_keys = prefix_record_keys(parent);
    for (uint32_t l = 0; l < first_logical; ++l) {
        diag.eval_prefix_pages_ok &= st.pages[l] == parent.pages[l];
        diag.eval_prefix_table_ok &= st.page_table_dev[l] == parent.page_table_dev[l];
    }
    diag.eval_prefix_comp_ok = st.comp_state == parent.comp_state;
    diag.eval_prefix_tokens_ok =
        st.pos_tokens == parent.pos_tokens && st.emitted_tokens == parent.emitted_tokens &&
        st.processed == parent.processed && st.emitted == parent.emitted;
    diag.eval_prefix_records_ok = prefix_records_unchanged(parent, st, prefix_keys);
    if (!promote_ring(st, plan, ws, path, ctr, opts.control_offset_no_common)) {
        out.status = ForkStatus::JournalOverflow;
        return out;
    }
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t logical = (p0 + r) / kPageTokens;
        if (!ensure_page(st, logical, ctr)) {
            out.status = ForkStatus::PagePoolExhausted;
            return out;
        }
    }
    const uint32_t winner_idx = winner == Winner::A ? 0u : 1u;
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t logical = pos / kPageTokens;
        const uint32_t tok = path.toks[r];
        const uint32_t br = path.branches[r];
        if (r < plan.T) {
            const uint32_t full_i = 192u + pos % kPageTokens;
            if (!write_record(st, logical, full_i,
                              page_record_bytes(3, pos, 0, tok, br))) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            ctr.page_rec_promote_w += kKvRecordBytes;
            if (pos & 1u) {
                const uint32_t prev =
                    r > 0 ? path.toks[r - 1] : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
                for (uint32_t s = 0; s < 3; ++s) {
                    const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                    if (!write_record(st, logical, i,
                                      page_record_bytes(s, pos, prev, tok, br))) {
                        out.status = ForkStatus::InvalidPlan;
                        return out;
                    }
                    ctr.page_rec_promote_w += kKvRecordBytes;
                }
            }
        } else {
            const uint32_t idx = logical - first_logical;
            const size_t sbase = kForkRecordJournalOff +
                                 (size_t(winner_idx) * span_pages + idx) * kKvPageBytes;
            if (sbase + kKvPageBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            const uint8_t* page = ws.spec_snap.data() + sbase;
            auto copy_from_scratch = [&](uint32_t index) -> bool {
                if (index >= kPageRows) return false;
                Record rec;
                std::memcpy(rec.latent.data(), page + page_latent_off(index), kLatentBytes);
                std::memcpy(rec.key.data(), page + page_key_off(index), kKeyBytes);
                if (!write_record(st, logical, index, rec)) return false;
                ctr.page_rec_cow_read_r += kKvRecordBytes;
                ctr.page_rec_promote_w += kKvRecordBytes;
                return true;
            };
            if (!copy_from_scratch(192u + pos % kPageTokens)) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            if (pos & 1u) {
                for (uint32_t s = 0; s < 3; ++s)
                    if (!copy_from_scratch(64u * s + ((pos / 2u) % 64u))) {
                        out.status = ForkStatus::InvalidPlan;
                        return out;
                    }
            }
        }
    }
    if (kept > 0) {
        promote_comp(path, p0, st, ctr);
        for (uint32_t tok : path.toks) eng_hist_step(st.eng_hist, eng_comp_id(tok));
        st.pos_tokens.insert(st.pos_tokens.end(), path.toks.begin(), path.toks.end());
        st.emitted_tokens.insert(st.emitted_tokens.end(), path.emits.begin(), path.emits.end());
        st.processed = p0 + kept;
        st.emitted = parent.emitted + kept;
        st.anchor = path.emits.back();
        if (eos_id != 0 && st.anchor == eos_id) st.finished = true;
    }
    const auto pc = check_prefix_invariants(parent, st, plan, kept, prefix_keys);
    diag.prefix_ok = pc.ok;
    diag.prefix_why = pc.why;
    diag.journal_entries = ws.ring_used;
    diag.record_journal_entries = ws.rec_used;
    return out;
}

// ------------------------------------------------------- serial transitions
static void serial_commit_step(State& st, uint32_t token, uint8_t branch_code) {
    uint32_t pos = st.processed;
    uint32_t prev = pos > 0 ? st.pos_tokens[pos - 1] : 0u;
    hm::fork::write_position_state(st, pos, st.anchor, branch_code, prev, pos > 0);
    st.pos_tokens.push_back(st.anchor);
    hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(st.anchor));
    st.emitted_tokens.push_back(token);
    ++st.processed;
    ++st.emitted;
    st.anchor = token;
    if (token == kEosId) st.finished = true;
}

static ChainEval eval_serial_draw(const State& st, uint64_t hist_seed,
                                  uint32_t stride_base_p0, uint8_t branch_code) {
    return eval_chain_query(st, st.processed, {st.anchor}, {branch_code}, kTokenLayer,
                            hist_seed, 0, stride_base_p0);
}

// ------------------------------------------------------------- parents
static State build_parent(uint32_t hist, uint32_t p0) {
    State st;
    std::vector<uint32_t> prompt(p0);
    for (uint32_t q = 0; q < p0; ++q) {
        uint64_t x = uint64_t(q) * 37ULL + 11ULL + uint64_t(hist) * 101ULL +
                     (uint64_t(q) * uint64_t(q + 3) + uint64_t(hist) * 17ULL) % 7ULL;
        prompt[q] = 2u + uint32_t(x % 62u);
    }
    for (uint32_t q = 0; q < p0; ++q) {
        uint32_t prev = q > 0 ? st.pos_tokens[q - 1] : 0u;
        hm::fork::write_position_state(st, q, prompt[q], 0u, prev, q > 0);
        st.pos_tokens.push_back(prompt[q]);
        hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(prompt[q]));
        ++st.processed;
    }
    st.anchor = p0 > 0 ? prompt.back() : 0u;
    return st;
}

static unsigned serial_branch_bank_rows(const Plan& pl) {
    unsigned shared = 0;
    for (const auto& cr : pl.comp_rows)
        if (cr.owner < 0) ++shared;
    unsigned serial_c = pl.cr == 0 ? 0u
        : shared + (pl.cr == 2 ? ((pl.p0 & 1u) ? 1u : 2u) : 3u);
    return pl.P + serial_c + 4u;
}

// ------------------------------------------------------- two-choice bank
struct TwoChoiceEval {
    bool ok = false;
    std::string why;
    unsigned mismatches = 0;
    std::array<std::array<uint32_t, 4>, 2> token{};
    unsigned bank_rows = 0;
    uint64_t bank_bytes = 0;
    unsigned verified_rows = 0;
};

static TwoChoiceEval eval_two_choice(const State& parent, const ForkPlan& fp,
                                     const TreeHead0& tree, uint64_t hist_seed) {
    TwoChoiceEval out;
    if (!tree.ok) { out.why = "tree bank unavailable"; return out; }
    const Plan& pl = tree.pl;
    std::vector<Vec> bank = tree.bank;
    const unsigned dup_root = unsigned(bank.size());
    bank.push_back(tree.bank[pl.tree_start]);
    const unsigned n2 = unsigned(bank.size());
    out.bank_rows = n2;
    out.bank_bytes = uint64_t(n2) * 512ULL * 2ULL;
    for (int b = 0; b < 2; ++b) {
        for (unsigned d = 0; d <= 3; ++d) {
            unsigned r_tree = d == 0 ? 0u : 2u * d - 1u + unsigned(b);
            auto seq = tree_causal_seq(parent, fp, r_tree);
            Vec q;
            make_q(q, hist_seed, kTokenLayer, 0, seq);
            float sink = sink_for(hist_seed, kTokenLayer, 0);
            auto idx = build_serial_indices(pl, unsigned(b), d);
            if (b == 1) {
                for (int& v : idx)
                    if (v == int(pl.tree_start)) v = int(dup_root);
            }
            auto tr = replay_impl(q, kTokenLayer, pl.pos[r_tree], sink, idx,
                                  unsigned(idx.size()), n2, pl.tree_start, bank.data(),
                                  nullptr, DotMode::HeadsLayout);
            out.token[size_t(b)][d] = token_from_result(tr);
            ++out.verified_rows;
            if (!replay_equal(tr, tree.serial[r_tree])) ++out.mismatches;
        }
    }
    out.ok = out.mismatches == 0;
    if (!out.ok) out.why = "two-choice row mismatch";
    return out;
}

// --------------------------------------------------------- continuations
static std::vector<uint32_t> run_continuations(State& st, uint64_t hist_seed,
                                               unsigned max_steps) {
    std::vector<uint32_t> out;
    for (unsigned i = 0; i < max_steps && !st.finished; ++i) {
        auto ce = eval_chain_query(st, st.processed, {st.anchor}, {0}, kTokenLayer,
                                   hist_seed, 0, st.processed);
        if (!ce.ok) throw std::runtime_error("continuation attention failed: " + ce.why);
        serial_commit_step(st, ce.token, 0u);
        out.push_back(ce.token);
    }
    return out;
}

// --------------------------------------------------------- scenario record
struct ScenarioRecord {
    bool ok = false;
    std::string error;
    std::string id, requested, outcome;
    uint32_t p0 = 0, hist = 0, kept = 0, terminal = 0;
    Winner winner = Winner::A;
    bool correction = false, eos = false, finished = false, cancel_case = false;
    bool full_accept = false;
    std::vector<uint32_t> serial_ids, two_ids, fork_ids, cow_ids;
    std::vector<uint32_t> serial_initial, two_initial, fork_initial, cow_initial;
    std::vector<uint32_t> cont_serial, cont_two, cont_fork, cont_cow;
    std::string digest_final;
    uint64_t fork_moved = 0, cow_moved = 0, cow_copy_bytes = 0;
    uint64_t two_moved = 0;
    uint64_t fork_launches = 0, cow_launches = 0, two_launches = 0;
    uint64_t fork_journal = 0, fork_records = 0;
    unsigned bank_rows_serial = 0, bank_rows_two = 0, bank_rows_tree = 0;
    uint64_t bank_bytes_serial = 0, bank_bytes_two = 0, bank_bytes_tree = 0,
             bank_bytes_cow = 0;
    unsigned proj_serial = 0, proj_two = 0, proj_fork = 0, proj_cow = 0;
    unsigned ver_serial = 0, ver_two = 0, ver_fork = 0, ver_cow = 0;
    unsigned trav_serial = 0, trav_two = 0, trav_fork = 0, trav_cow = 0;
    double fork_tx_s = 0, cow_tx_s = 0, two_tx_s = 0, serial_tx_s = 0;
    double attn_tree_s = 0, attn_two_s = 0, attn_serial_s = 0, cont_s = 0;
    double scenario_s = 0;
};

static std::string outcome_name(const WalkResult& w, bool cancel_case) {
    if (cancel_case) return "cancel_abort";
    if (w.eos) return w.kept < 4 ? "early_eos" : "eos_bonus";
    if (w.full_accept) return "full_accept";
    if (w.kept == 1) return "reject_first";
    if (w.kept == 2) return "reject_middle";
    if (w.kept == 3) return "reject_last";
    return "other";
}

static std::string ids_to_string(const std::vector<uint32_t>& v) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
    return os.str();
}

static bool run_scenario(const State& parent, uint32_t p0, uint32_t hist,
                         Winner requested, unsigned reject_mode, bool cancel_case,
                         ForkWorkspace& ws, ScenarioRecord& rec) {
    rec = ScenarioRecord{};
    rec.p0 = p0;
    rec.hist = hist;
    rec.cancel_case = cancel_case;
    rec.requested = "w" + std::string(requested == Winner::A ? "A" : "B") + "_m" +
                    std::to_string(reject_mode);
    {
        std::ostringstream os;
        os << "p" << p0 << "_h" << hist << "_" << rec.requested;
        if (cancel_case) os << "_cancel";
        rec.id = os.str();
    }
    auto fail = [&](const std::string& msg) {
        rec.error = msg;
        rec.ok = false;
        return false;
    };
    const uint64_t seed = history_seed_for(hist, p0);
    const FrozenProposals props = build_proposals(
        parent, p0, seed, cancel_case ? Winner::A : requested,
        cancel_case ? 4u : reject_mode);
    const ForkPlan fp = make_fork_plan_custom(parent, p0, props, hist * 100u + reject_mode);
    if (hm::fork::check_shape(p0, 0, 3) != hm::fork::ShapeStatus::Ok)
        return fail("shape rejected");
    if (fp.row_count != 7 || fp.rows[0].token != parent.anchor)
        return fail("custom fork plan invalid");

    auto t0 = Clock::now();
    TreeHead0 te = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, false);
    rec.attn_tree_s = seconds(t0, Clock::now());
    if (!te.ok) return fail("tree attention: " + te.why);
    for (unsigned r = 0; r < 7; ++r)
        if (!te.matched[r]) return fail("tree row " + std::to_string(r) + " != serial ref");
    if (te.token[0] != props.root_draw)
        return fail("frozen root draw changed");
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < 3; ++j)
            if (fp.suffix[size_t(b)][size_t(j)] != props.tok[size_t(b)][size_t(j)])
                return fail("frozen proposal mutated");

    WalkResult walk;
    if (cancel_case) {
        walk.kept = 0;
        walk.terminal = 0;
        walk.winner = Winner::A;
    } else {
        walk = walk_tree(fp, te.token);
    }
    const Winner tx_winner = walk.kept == 0 ? Winner::A : walk.winner;
    hm::fork::CommittedPath path;
    if (!hm::fork::build_committed_path(fp, walk.kept, tx_winner, walk.terminal, kEosId,
                                        path))
        return fail("build_committed_path rejected");
    if (walk.kept > 0) {
        if (path.toks != walk.toks || path.branches != walk.branches ||
            path.emits != walk.emits)
            return fail("walk/path mismatch");
    }
    rec.outcome = outcome_name(walk, cancel_case);
    rec.kept = walk.kept;
    rec.terminal = walk.terminal;
    rec.winner = tx_winner;
    rec.correction = walk.correction;
    rec.eos = walk.eos;
    rec.finished = walk.finished;
    rec.full_accept = walk.full_accept;
    if (walk.correction) {
        if (walk.kept == 1) {
            if (walk.terminal == fp.suffix[0][0] || walk.terminal == fp.suffix[1][0])
                return fail("correction equals rejected first draft");
        } else {
            unsigned br = path.branches[walk.kept - 1] == 1 ? 0u : 1u;
            uint32_t rejected_next = fp.suffix[br][walk.kept - 1];
            if (walk.terminal == rejected_next)
                return fail("correction equals rejected draft");
        }
    }

    const Plan& pl = te.pl;
    rec.bank_rows_serial = serial_branch_bank_rows(pl);
    rec.bank_bytes_serial = uint64_t(rec.bank_rows_serial) * 512ULL * 2ULL;
    rec.bank_rows_two = te.pl.n + 1;
    rec.bank_bytes_two = uint64_t(rec.bank_rows_two) * 512ULL * 2ULL;
    rec.bank_rows_tree = te.pl.n;
    rec.bank_bytes_tree = uint64_t(rec.bank_rows_tree) * 512ULL * 2ULL;
    rec.bank_bytes_cow = rec.bank_bytes_tree;

    // Serial arm: actual state append, one row per committed output.
    auto ts_clone = Clock::now();
    State serial = parent.clone();
    rec.serial_tx_s += seconds(ts_clone, Clock::now());
    std::vector<uint32_t> serial_initial;
    for (uint32_t d = 0; d < path.kept; ++d) {
        auto ta = Clock::now();
        auto ce = eval_serial_draw(serial, seed, p0, uint8_t(path.branches[d]));
        rec.attn_serial_s += seconds(ta, Clock::now());
        if (!ce.ok) return fail("serial attention: " + ce.why);
        if (ce.token != path.emits[d]) return fail("serial token != committed path");
        unsigned r_tree = d == 0 ? 0u : 2u * d - 1u +
                                         (path.branches[d] == 2 ? 1u : 0u);
        if (!replay_equal(ce.res, te.serial[r_tree]))
            return fail("serial state attention != tree serial row");
        auto tt = Clock::now();
        serial_commit_step(serial, ce.token, uint8_t(path.branches[d]));
        rec.serial_tx_s += seconds(tt, Clock::now());
        serial_initial.push_back(ce.token);
    }

    // Strongest two-choice: two independent chains sharing prefix/comp cache.
    auto tt = Clock::now();
    TwoChoiceEval tce = eval_two_choice(parent, fp, te, seed);
    rec.attn_two_s = seconds(tt, Clock::now());
    if (!tce.ok) return fail("two-choice attention: " + tce.why);
    WalkResult wA = walk_branch(fp, 0, tce.token[0]);
    WalkResult wB = walk_branch(fp, 1, tce.token[1]);
    int sel = wA.kept >= wB.kept ? 0 : 1;
    const WalkResult& wsel = sel == 0 ? wA : wB;
    if (!cancel_case) {
        if (wsel.kept != walk.kept || wsel.emits != walk.emits ||
            wsel.winner != walk.winner)
            return fail("two-choice selected walk != tree walk");
    }
    const uint32_t keptA = cancel_case ? 0u : wA.kept;
    const uint32_t keptB = cancel_case ? 0u : wB.kept;
    const uint32_t termA = cancel_case ? 0u : wA.terminal;
    const uint32_t termB = cancel_case ? 0u : wB.terminal;
    std::array<uint32_t, 4> toksA{parent.anchor, fp.suffix[0][0], fp.suffix[0][1],
                                  fp.suffix[0][2]};
    std::array<uint32_t, 4> toksB{parent.anchor, fp.suffix[1][0], fp.suffix[1][1],
                                  fp.suffix[1][2]};
    tt = Clock::now();
    ChainOutcome cA = run_chain_transaction(parent, p0, toksA, 1, keptA, termA, kEosId, ws);
    ChainOutcome cB = run_chain_transaction(parent, p0, toksB, 2, keptB, termB, kEosId, ws);
    rec.two_tx_s = seconds(tt, Clock::now());
    if (cA.status != hm::fork::ForkStatus::Ok || cB.status != hm::fork::ForkStatus::Ok)
        return fail("chain transaction status");
    State& two_state = sel == 0 ? cA.state : cB.state;
    rec.two_moved = cA.counters.moved_bytes() + cB.counters.moved_bytes();
    rec.two_launches = cA.counters.launches() + cB.counters.launches();
    const std::vector<uint32_t> two_initial = cancel_case ? std::vector<uint32_t>{}
                                                          : wsel.emits;

    // One fork and whole-copy baseline.
    tt = Clock::now();
    ForkOutcome fork = hm::fork::run_fork_transaction(
        parent, fp, walk.kept, tx_winner, walk.terminal, kEosId, ws);
    rec.fork_tx_s = seconds(tt, Clock::now());
    tt = Clock::now();
    ForkOutcome cow = run_cow_page_rival(
        parent, fp, walk.kept, tx_winner, walk.terminal, kEosId, ws);
    rec.cow_tx_s = seconds(tt, Clock::now());
    if (fork.status != hm::fork::ForkStatus::Ok) return fail("fork transaction status");
    if (cow.status != hm::fork::ForkStatus::Ok) return fail("cow transaction status");
    if (!fork.diag.prefix_ok || !fork.diag.eval_prefix_pages_ok ||
        !fork.diag.eval_prefix_table_ok || !fork.diag.eval_prefix_comp_ok ||
        !fork.diag.eval_prefix_tokens_ok || !fork.diag.eval_prefix_records_ok)
        return fail("fork prefix invariants");
    if (!cow.diag.prefix_ok || !cow.diag.eval_prefix_pages_ok ||
        !cow.diag.eval_prefix_table_ok || !cow.diag.eval_prefix_comp_ok ||
        !cow.diag.eval_prefix_tokens_ok || !cow.diag.eval_prefix_records_ok)
        return fail("cow prefix invariants");
    rec.fork_moved = fork.counters.moved_bytes();
    rec.cow_moved = cow.counters.moved_bytes();
    rec.fork_launches = fork.counters.launches();
    rec.cow_launches = cow.counters.launches();
    rec.fork_journal = fork.diag.journal_entries;
    rec.fork_records = fork.diag.record_journal_entries;
    const uint32_t span_pages = (p0 + 3u) / 128u - p0 / 128u + 1u;
    rec.cow_copy_bytes = cow.counters.cow_copy_bytes();
    if (cow.counters.page_cow_copies != 2u * span_pages)
        return fail("cow copy count != 2*span_pages");
    if (rec.cow_copy_bytes != uint64_t(2u * span_pages) * hm::fork::kKvPageBytes)
        return fail("cow copy bytes");

    // Initial state equality across all arms (and parent on cancel).
    if (!diff_states(serial, two_state).empty()) return fail("two-choice initial != serial");
    if (!diff_states(serial, fork.state).empty())
        return fail("fork initial != serial: " + diff_states(serial, fork.state).summary());
    if (!diff_states(fork.state, cow.state).empty())
        return fail("cow initial != fork: " + diff_states(fork.state, cow.state).summary());
    if (cancel_case) {
        auto dp = diff_states(fork.state, parent);
        if (!dp.empty()) return fail("cancel rollback != parent: " + dp.summary());
        auto dpA = diff_states(cA.state, parent);
        auto dpB = diff_states(cB.state, parent);
        if (!dpA.empty() || !dpB.empty())
            return fail("chain cancel rollback != parent");
    }
    if (!(rec.fork_moved < rec.cow_moved))
        return fail("fork moved bytes not below whole-copy baseline");

    // Next 2 continuations, independent per arm.
    std::vector<uint32_t> cont_serial, cont_two, cont_fork, cont_cow;
    auto run_cont = [&](State& st, std::vector<uint32_t>& out) {
        auto tc = Clock::now();
        out = run_continuations(st, seed, 2);
        rec.cont_s += seconds(tc, Clock::now());
    };
    run_cont(serial, cont_serial);
    run_cont(two_state, cont_two);
    run_cont(fork.state, cont_fork);
    run_cont(cow.state, cont_cow);
    if (!(cont_serial == cont_two && cont_serial == cont_fork && cont_serial == cont_cow))
        return fail("continuation IDs differ");
    if (!diff_states(serial, two_state).empty() ||
        !diff_states(serial, fork.state).empty() ||
        !diff_states(fork.state, cow.state).empty())
        return fail("final states differ after continuations");
    const std::string ds = state_digest(serial);
    const std::string dt = state_digest(two_state);
    const std::string df = state_digest(fork.state);
    const std::string dc = state_digest(cow.state);
    if (!(ds == dt && ds == df && ds == dc))
        return fail("final state digests differ");
    rec.digest_final = ds;

    rec.serial_initial = serial_initial;
    rec.two_initial = two_initial;
    rec.fork_initial = path.emits;
    rec.cow_initial = path.emits;
    rec.cont_serial = cont_serial;
    rec.cont_two = cont_two;
    rec.cont_fork = cont_fork;
    rec.cont_cow = cont_cow;
    auto concat = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        std::vector<uint32_t> v = a;
        v.insert(v.end(), b.begin(), b.end());
        return v;
    };
    rec.serial_ids = concat(serial_initial, cont_serial);
    rec.two_ids = concat(two_initial, cont_two);
    rec.fork_ids = concat(path.emits, cont_fork);
    rec.cow_ids = concat(path.emits, cont_cow);
    if (!(rec.serial_ids == rec.two_ids && rec.serial_ids == rec.fork_ids &&
          rec.serial_ids == rec.cow_ids))
        return fail("combined committed IDs differ");

    const unsigned cont_n = unsigned(cont_serial.size());
    rec.proj_serial = path.kept + cont_n;
    rec.ver_serial = path.kept + cont_n;
    rec.trav_serial = path.kept + cont_n;
    rec.proj_two = 8u + cont_n;
    rec.ver_two = 8u + cont_n;
    rec.trav_two = (cancel_case ? 0u : (wA.kept + wB.kept)) + cont_n;
    rec.proj_fork = 7u + cont_n;
    rec.ver_fork = 7u + cont_n;
    rec.trav_fork = (cancel_case ? 0u : walk.kept) + cont_n;
    rec.proj_cow = 7u + cont_n;
    rec.ver_cow = 7u + cont_n;
    rec.trav_cow = rec.trav_fork;
    rec.ok = true;
    return true;
}

using ParentMap = std::map<std::pair<uint32_t, uint32_t>, State>;

static ReplayResult replay_tree_row_with_bank(const State& parent, const ForkPlan& fp,
                                              const Plan& pl, const std::vector<Vec>& bank,
                                              unsigned layer, uint64_t hist_seed,
                                              unsigned r) {
    auto seq = tree_causal_seq(parent, fp, r);
    Vec q;
    make_q(q, hist_seed, layer, 0, seq);
    float sink = sink_for(hist_seed, layer, 0);
    std::vector<int> idx(pl.indices.begin() + size_t(r) * pl.width,
                         pl.indices.begin() + size_t(r + 1) * pl.width);
    return replay_impl(q, layer, pl.pos[r], sink, idx, pl.width, pl.n, pl.tree_start,
                       bank.data(), &pl.masks[r], DotMode::HeadsLayout);
}

static std::vector<Vec> poison_tree_bank(const TreeHead0& te, uint64_t seed,
                                         int poison_branch) {
    std::vector<Vec> bank = te.bank;
    const Plan& pl = te.pl;
    for (size_t ci = 0; ci < pl.comp_rows.size(); ++ci) {
        if (pl.comp_rows[ci].owner == poison_branch) {
            unsigned g = pl.comp_rows[ci].group;
            fill_poison(bank[pl.P + ci], seed, 0x300000ULL + uint64_t(g) * 4ULL +
                                                   uint64_t(poison_branch + 1));
        }
    }
    for (unsigned r = 1; r < 7; ++r) {
        if (pl.branch[r] == poison_branch) {
            uint8_t bcode = uint8_t(1 + poison_branch);
            fill_poison(bank[pl.tree_start + r], seed,
                        0x200000ULL + uint64_t(r) * 4ULL + uint64_t(bcode));
        }
    }
    return bank;
}

static void run_parity_suite(Checker& ck, const ParentMap& parents) {
    std::printf("== integrated D229 parity on state-derived bank ==\n");
    for (uint32_t p0 : {127u, 128u}) {
        for (uint32_t hist : {0u, 1u, 2u}) {
            const State& parent = parents.at({hist, p0});
            const uint64_t seed = history_seed_for(hist, p0);
            auto props = build_proposals(parent, p0, seed, Winner::A, 4);
            auto fp = make_fork_plan_custom(parent, p0, props, 7000u + hist * 7u + p0);
            for (unsigned layer : {2u, 20u, 0u}) {
                ParityStat st = run_parity(parent, fp, layer, seed, 24);
                bool ok = st.exact && st.rows_checked == 7 && st.heads_checked == 168;
                std::printf("PARITY p0=%u hist=%u layer=%u heads=24 n=%u tree_start=%u width=%u "
                            "P=%u C=%u shared=%u private=%u bank_bytes=%llu rows=%llu "
                            "heads_checked=%llu mismatches=%llu exact=%u\n",
                            p0, hist, layer, st.n, st.tree_start, st.width, st.P, st.C,
                            st.shared_comp, st.private_comp,
                            (unsigned long long)st.bank_bytes,
                            (unsigned long long)st.rows_checked,
                            (unsigned long long)st.heads_checked,
                            (unsigned long long)st.mismatches, st.exact ? 1u : 0u);
                std::ostringstream msg;
                msg << "parity p0=" << p0 << " hist=" << hist << " layer=" << layer
                    << " heads=24 exact=" << st.exact;
                ck.check(ok, msg.str());
            }
        }
    }
    for (uint32_t p0 : {127u, 128u}) {
        const State& parent = parents.at({0u, p0});
        const uint64_t seed = history_seed_for(0u, p0);
        auto props = build_proposals(parent, p0, seed, Winner::A, 4);
        auto fp = make_fork_plan_custom(parent, p0, props, 7100u + p0);
        ParityStat st = run_parity(parent, fp, 2, seed, 16);
        bool ok = st.exact && st.rows_checked == 7 && st.heads_checked == 112;
        std::ostringstream msg;
        msg << "parity p0=" << p0 << " hist=0 layer=2 heads=16 exact=" << st.exact;
        ck.check(ok, msg.str());
    }
}

static void run_mutation_checks(Checker& ck, const ParentMap& parents, ForkWorkspace& ws) {
    std::printf("== mutation controls ==\n");
    const uint32_t p0 = 127;
    const uint32_t hist = 0;
    const State& parent = parents.at({hist, p0});
    const uint64_t seed = history_seed_for(hist, p0);
    auto props = build_proposals(parent, p0, seed, Winner::A, 4);
    auto fp = make_fork_plan_custom(parent, p0, props, 8100u);
    TreeHead0 te = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, false);
    ck.check(te.ok, "mutation base tree evaluation ok");

    TreeHead0 cm = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, true);
    unsigned cm_rows = 0, cm_tok = 0;
    for (unsigned r = 0; r < 7; ++r) {
        if (!cm.matched[r]) ++cm_rows;
        if (cm.token[r] != te.token[r]) ++cm_tok;
    }
    std::ostringstream cm_msg;
    cm_msg << "mut sibling visibility: chain mask mismatches=" << cm_rows
           << " token_changes=" << cm_tok;
    ck.check(cm.ok && cm_rows > 0 && cm_tok > 0, cm_msg.str());

    TreeHead0 mv = eval_tree_head0(parent, fp, kTokenLayer, seed, true, true, false);
    unsigned mv_rows = 0, mv_tok = 0;
    for (unsigned r = 0; r < 7; ++r) {
        if (!mv.matched[r]) ++mv_rows;
        if (mv.token[r] != te.token[r]) ++mv_tok;
    }
    std::ostringstream mv_msg;
    mv_msg << "mut moved position (p0+row): mismatches=" << mv_rows
           << " token_changes=" << mv_tok;
    ck.check(mv.ok && mv_rows > 0 && mv_tok > 0, mv_msg.str());

    for (int pb = 0; pb < 2; ++pb) {
        auto pbank = poison_tree_bank(te, seed, pb);
        unsigned own_changed = 0, other_clean = 0, root_clean = 0;
        for (unsigned r = 0; r < 7; ++r) {
            auto clean = replay_tree_row_with_bank(parent, fp, te.pl, te.bank, kTokenLayer,
                                                   seed, r);
            auto pois = replay_tree_row_with_bank(parent, fp, te.pl, pbank, kTokenLayer,
                                                  seed, r);
            bool same = replay_equal(clean, pois);
            if (r == 0) { if (same) ++root_clean; }
            else if (te.pl.branch[r] == pb) { if (!same) ++own_changed; }
            else { if (same) ++other_clean; }
        }
        std::ostringstream msg;
        msg << "sibling poison branch=" << (pb == 0 ? 'A' : 'B')
            << " own_changed=" << own_changed << "/3 other_clean=" << other_clean
            << "/3 root_clean=" << root_clean << "/1";
        ck.check(own_changed == 3 && other_clean == 3 && root_clean == 1, msg.str());
    }

    // Wrong restore offset and explicit loser restore.
    auto props_rm = build_proposals(parent, p0, seed, Winner::A, 2);
    auto fp_rm = make_fork_plan_custom(parent, p0, props_rm, 8200u);
    TreeHead0 te_rm = eval_tree_head0(parent, fp_rm, kTokenLayer, seed, true, false, false);
    if (!te_rm.ok) {
        ck.check(false, "reject-middle fixture evaluation failed");
        return;
    }
    WalkResult w_rm = walk_tree(fp_rm, te_rm.token);
    auto normal_rm = hm::fork::run_fork_transaction(parent, fp_rm, w_rm.kept, w_rm.winner,
                                                     w_rm.terminal, kEosId, ws);
    hm::fork::RunOptions bug_opts;
    bug_opts.control_offset_no_common = true;
    auto bug_rm = hm::fork::run_fork_transaction(parent, fp_rm, w_rm.kept, w_rm.winner,
                                                  w_rm.terminal, kEosId, ws, bug_opts);
    auto d_bug = diff_states(normal_rm.state, bug_rm.state);
    ck.check(normal_rm.status == hm::fork::ForkStatus::Ok &&
                 bug_rm.status == hm::fork::ForkStatus::Ok &&
                 !d_bug.empty() && d_bug.ring_slices > 0,
             "mut loser/wrong restore offset detected: " + d_bug.summary());

    TreeHead0 te_fa = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, false);
    WalkResult w_fa = walk_tree(fp, te_fa.token);
    auto fork_fa = hm::fork::run_fork_transaction(parent, fp, w_fa.kept, w_fa.winner,
                                                   w_fa.terminal, kEosId, ws);
    State clean_state = fork_fa.state.clone();
    State lost_state = fork_fa.state.clone();
    for (uint32_t j = 0; j < fp.S; ++j) {
        uint32_t pos = p0 + fp.T + j;
        uint32_t slot = pos % hm::fork::kWindow;
        for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
            auto rb = hm::fork::row_bytes(pos, fp.suffix[1][j], 2u, layer);
            std::memcpy(lost_state.ring.data() + hm::fork::ring_local_off(layer, slot),
                        rb.data(), hm::fork::kWindowBytes);
        }
    }
    auto d_lost = diff_states(clean_state, lost_state);
    auto ce_clean = eval_chain_query(clean_state, clean_state.processed, {clean_state.anchor},
                                     {0}, kTokenLayer, seed, 0, clean_state.processed);
    auto ce_lost = eval_chain_query(lost_state, lost_state.processed, {lost_state.anchor},
                                    {0}, kTokenLayer, seed, 0, lost_state.processed);
    ck.check(!d_lost.empty() && state_digest(clean_state) != state_digest(lost_state) &&
                 ce_clean.ok && ce_lost.ok && !replay_equal(ce_clean.res, ce_lost.res),
             "mut explicit loser restore detected: state+continuation attention differ");

    // Zero-commit rollback and page alloc/release witnesses.
    auto cancel = hm::fork::run_fork_transaction(parent, fp, 0, Winner::A, 0, kEosId, ws);
    auto d_cancel = diff_states(cancel.state, parent);
    ck.check(cancel.status == hm::fork::ForkStatus::Ok && cancel.diag.prefix_ok &&
                 d_cancel.empty() && cancel.state.pages[1] == hm::fork::kInvalidPage &&
                 cancel.counters.page_alloc == 1 && cancel.counters.page_release == 1,
             "rollback cancel kept=0 restores parent and releases uncommitted page1");

    const State& parent128 = parents.at({hist, 128u});
    const uint64_t seed128 = history_seed_for(hist, 128u);
    auto props128 = build_proposals(parent128, 128u, seed128, Winner::A, 4);
    auto fp128 = make_fork_plan_custom(parent128, 128u, props128, 8300u);
    auto one128 = hm::fork::run_fork_transaction(parent128, fp128, 1, Winner::A, 4100u,
                                                  kEosId, ws);
    ck.check(one128.status == hm::fork::ForkStatus::Ok &&
                 one128.state.pages[1] != hm::fork::kInvalidPage &&
                 parent128.pages[1] == hm::fork::kInvalidPage &&
                 one128.counters.page_alloc == 1 && one128.counters.page_release == 0,
             "p0=128 kept=1 keeps newly allocated page1 (no spurious release)");
}

static void run_stale_checks(Checker& ck, const ParentMap& parents, ForkWorkspace& ws) {
    std::printf("== stale page / journal injection ==\n");
    const State& parent = parents.at({0u, 127u});
    const uint64_t seed = history_seed_for(0u, 127u);
    auto props = build_proposals(parent, 127u, seed, Winner::A, 4);
    auto fp = make_fork_plan_custom(parent, 127u, props, 9100u);
    TreeHead0 te = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, false);
    WalkResult w = walk_tree(fp, te.token);
    auto clean = hm::fork::run_fork_transaction(parent, fp, w.kept, w.winner, w.terminal,
                                                kEosId, ws);

    State dirty = parent.clone();
    for (uint32_t pid : dirty.pool.free_pages)
        dirty.pool.payload[pid].assign(hm::fork::kKvPageBytes, 0xAB);
    ForkWorkspace wsd;
    std::memset(wsd.spec_snap.data(), 0xEE, wsd.spec_snap.size());
    auto dirty_run = hm::fork::run_fork_transaction(dirty, fp, w.kept, w.winner, w.terminal,
                                                    kEosId, wsd);
    ck.check(dirty_run.status == hm::fork::ForkStatus::Ok &&
                 diff_states(clean.state, dirty_run.state).empty() &&
                 state_digest(clean.state) == state_digest(dirty_run.state),
             "dirty free-page/workspace stale injection ignored by clean path");

    // Reuse poisoned journal maps across a step (D228 NC1 shape).
    auto clean0 = hm::fork::run_fork_transaction(parent, fp, 0, Winner::A, 0, kEosId, ws);
    auto saved_ring = ws.ring_journal;
    auto saved_rec = ws.rec_journal;
    for (uint32_t slot = 0; slot < hm::fork::kWindow; ++slot) {
        if (saved_ring[slot] < 0) continue;
        uint32_t row = uint32_t(saved_ring[slot]);
        for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
            size_t off = hm::fork::journal_off(layer, row);
            if (off + hm::fork::kWindowBytes <= hm::fork::kJournalBytes)
                std::memset(ws.spec_snap.data() + off, 0xEE, hm::fork::kWindowBytes);
        }
    }
    for (const auto& e : saved_rec) {
        size_t base = hm::fork::kForkRecordJournalOff +
                      size_t(e.slot) * hm::fork::kKvRecordBytes;
        if (base + hm::fork::kKvRecordBytes <= hm::fork::kForkRecordJournalOff +
                                                   hm::fork::kForkRecordJournalMax)
            std::memset(ws.spec_snap.data() + base, 0xEE, hm::fork::kKvRecordBytes);
    }
    ws.ring_journal = saved_ring;
    ws.rec_journal = saved_rec;
    hm::fork::RunOptions stale_opts;
    stale_opts.reset_workspace = false;
    auto stale = hm::fork::run_fork_transaction(parent, fp, 0, Winner::A, 0, kEosId, ws,
                                                stale_opts);
    auto d_stale = diff_states(parent, stale.state);
    auto clean1 = hm::fork::run_fork_transaction(parent, fp, 0, Winner::A, 0, kEosId, ws);
    ck.check(clean0.status == hm::fork::ForkStatus::Ok && d_stale.ring_slices > 0 &&
                 diff_states(parent, clean1.state).empty(),
             "stale per-step journal map reuse detected (" + d_stale.summary() + ")");

    // Missing page1 must be masked (-1), never a stale/zero key.
    TreeHead0 miss = eval_tree_head0(parent, fp, kTokenLayer, seed, false, false, false);
    bool miss_exact = miss.ok;
    for (unsigned r = 0; r < 7; ++r) miss_exact &= miss.matched[r];
    bool group64_masked = miss.pl.group_bank.size() > 64 &&
                          miss.pl.group_bank[64][0] == -1 &&
                          miss.pl.group_bank[64][1] == -1;
    ck.check(miss_exact && group64_masked && miss.pl.C == 64,
             "missing page1 attention masks group64 (-1), exact vs serial");

    auto zero_bank = te.bank;
    unsigned zeroed = 0;
    for (size_t ci = 0; ci < te.pl.comp_rows.size(); ++ci) {
        const auto& cr = te.pl.comp_rows[ci];
        if (cr.group == 64 && cr.owner >= 0) {
            zero_bank[te.pl.P + ci].fill(0);
            ++zeroed;
        }
    }
    unsigned zero_mismatch = 0;
    for (unsigned r = 0; r < 7; ++r) {
        auto zr = replay_tree_row_with_bank(parent, fp, te.pl, zero_bank, kTokenLayer, seed, r);
        if (!replay_equal(zr, te.serial[r])) ++zero_mismatch;
    }
    ck.check(zeroed >= 2 && zero_mismatch > 0,
             "stale/zero injected page1 row changes parity (" +
                 std::to_string(zero_mismatch) + " rows)");
}

static std::string sha256_string(const std::string& s) {
    Sha256 sh;
    sh.update(s.data(), s.size());
    return hex_bytes(sh.finish());
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

static double min_of(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}
static double max_of(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
}
static double sum_of(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0);
}

static bool run_cost_probe(const ParentMap& parents, ForkWorkspace& ws) {
    bool all_ok = true;
    struct CaseSpec {
        const char* name;
        uint32_t p0;
        uint32_t hist;
        bool cancel;
        unsigned mode;
    };
    const CaseSpec cases[] = {
        {"full_accept_p127", 127, 1, false, 4},
        {"full_accept_p128", 128, 1, false, 4},
        {"reject_first_p127", 127, 1, false, 1},
        {"reject_middle_p127", 127, 1, false, 2},
        {"reject_last_p128", 128, 1, false, 3},
        {"early_eos_p127", 127, 0, false, 4},
        {"cancel_p127", 127, 0, true, 4},
    };
    const unsigned N = 64;
    for (const auto& cs : cases) {
        const State& parent = parents.at({cs.hist, cs.p0});
        const uint64_t seed = history_seed_for(cs.hist, cs.p0);
        auto props = build_proposals(parent, cs.p0, seed, Winner::A,
                                     cs.cancel ? 4u : cs.mode);
        auto fp = make_fork_plan_custom(parent, cs.p0, props,
                                        15000u + cs.p0 + cs.mode);
        TreeHead0 te = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, false);
        WalkResult w = cs.cancel ? WalkResult{} : walk_tree(fp, te.token);
        const Winner txw = w.kept == 0 ? Winner::A : w.winner;
        std::vector<double> fv, cv, cl;
        uint64_t fm = 0, cm = 0;
        bool bad = false;
        for (unsigned i = 0; i < N; ++i) {
            auto tclone = Clock::now();
            {
                State copy = parent.clone();
                (void)copy;
            }
            cl.push_back(seconds(tclone, Clock::now()));
            auto time_fork = [&]() {
                auto t0 = Clock::now();
                double dt;
                {
                    ForkOutcome out = hm::fork::run_fork_transaction(
                        parent, fp, w.kept, txw, w.terminal, kEosId, ws);
                    if (out.status != hm::fork::ForkStatus::Ok) bad = true;
                    fm = out.counters.moved_bytes();
                }
                dt = seconds(t0, Clock::now());
                return dt;
            };
            auto time_cow = [&]() {
                auto t0 = Clock::now();
                double dt;
                {
                    ForkOutcome out = run_cow_page_rival(
                        parent, fp, w.kept, txw, w.terminal, kEosId, ws);
                    if (out.status != hm::fork::ForkStatus::Ok) bad = true;
                    cm = out.counters.moved_bytes();
                }
                dt = seconds(t0, Clock::now());
                return dt;
            };
            if (i % 2u == 0u) {
                fv.push_back(time_fork());
                cv.push_back(time_cow());
            } else {
                cv.push_back(time_cow());
                fv.push_back(time_fork());
            }
        }
        std::cerr << "TIME_PROBE case=" << cs.name << " n=" << N
                  << " fork_sum_s=" << sum_of(fv) << " fork_median_s=" << median_of(fv)
                  << " fork_min_s=" << min_of(fv) << " fork_max_s=" << max_of(fv)
                  << " cow_sum_s=" << sum_of(cv) << " cow_median_s=" << median_of(cv)
                  << " cow_min_s=" << min_of(cv) << " cow_max_s=" << max_of(cv)
                  << " clone_median_s=" << median_of(cl)
                  << " fork_moved=" << fm << " cow_moved=" << cm
                  << " status=" << (bad ? "BAD" : "OK") << "\n";
        if (bad) all_ok = false;
    }
    return all_ok;
}

static void build_interface_checks(Checker& ck) {
    const std::string sha_abc = sha256_string("abc");
    ck.check(sha_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
             "SHA-256 self-test abc actual=" + sha_abc);
    uint16_t masks[7] = {0x01, 0x03, 0x05, 0x0b, 0x15, 0x2b, 0x55};
    uint64_t packed = hm::fork_state_interface::pack_tree_masks(masks);
    uint16_t unpacked[7]{};
    bool unpack_ok = hm::fork_state_interface::unpack_tree_masks(packed, unpacked);
    bool same = unpack_ok;
    for (unsigned i = 0; i < 7; ++i) same &= unpacked[i] == masks[i];
    ck.check(same && (packed >> hm::fork_state_interface::kTreeMaskPackedBits) == 0,
             "minimal delta packs 7 ancestor masks into 56 of existing 64 ABI bits");
    std::printf("DELTA_PACK rows=7 bits_per_row=8 used_bits=56 roundtrip=%s packed=0x%014llx\n",
                same ? "EXACT" : "BAD", (unsigned long long)packed);
    auto issue = hm::fork_state_interface::current_v_issue_one_fork(127);
    ck.check(!issue.accepted && issue.blockers.size() >= 6,
             "current V issue path refuses 1+2x3 shape with " +
                 std::to_string(issue.blockers.size()) + " source-grounded blockers");
    std::printf("V_INTERFACE_REFUSAL accepted=%u code=%s blockers=%zu\n",
                issue.accepted ? 1u : 0u, issue.code.c_str(), issue.blockers.size());
    for (size_t i = 0; i < issue.blockers.size(); ++i)
        std::printf("V_REFUSAL blocker[%zu]=%s\n", i, issue.blockers[i].c_str());
}

static std::optional<std::pair<uint32_t, uint32_t>> find_early_eos_fixture() {
    for (uint32_t hist = 0; hist < 64; ++hist) {
        for (uint32_t p0 : {127u, 128u}) {
            State parent = build_parent(hist, p0);
            uint64_t seed = history_seed_for(hist, p0);
            auto props = build_proposals(parent, p0, seed, Winner::A, 4);
            auto fp = make_fork_plan_custom(parent, p0, props, 12000u + hist * 3u + p0);
            TreeHead0 te = eval_tree_head0(parent, fp, kTokenLayer, seed, true, false, false);
            if (!te.ok) continue;
            WalkResult w = walk_tree(fp, te.token);
            if (w.eos && w.kept < 4) return std::make_pair(hist, p0);
        }
    }
    return std::nullopt;
}

struct Stats {
    uint64_t total = 0, exact = 0;
    std::map<std::string, uint64_t> outcomes;
    uint64_t correction = 0, eos = 0, full_accept = 0, cancel = 0;
    uint64_t fork_moved = 0, cow_moved = 0, cow_copy = 0, two_moved = 0;
    uint64_t fork_launch = 0, cow_launch = 0, two_launch = 0;
    uint64_t proj_s = 0, proj_t = 0, proj_f = 0, proj_c = 0;
    uint64_t ver_s = 0, ver_t = 0, ver_f = 0, ver_c = 0;
    uint64_t trav_s = 0, trav_t = 0, trav_f = 0, trav_c = 0;
    uint64_t bank_s = 0, bank_t = 0, bank_f = 0, bank_c = 0;
    std::vector<double> fork_tx, cow_tx, two_tx, serial_tx;
    std::vector<double> attn_tree, attn_two, attn_serial;
    std::map<uint32_t, uint32_t> first_by_hist;
};

static void accumulate(Stats& st, const ScenarioRecord& r) {
    ++st.total;
    if (r.ok) ++st.exact;
    if (!r.outcome.empty()) ++st.outcomes[r.outcome];
    if (r.correction) ++st.correction;
    if (r.eos) ++st.eos;
    if (r.full_accept) ++st.full_accept;
    if (r.cancel_case) ++st.cancel;
    st.fork_moved += r.fork_moved;
    st.cow_moved += r.cow_moved;
    st.cow_copy += r.cow_copy_bytes;
    st.two_moved += r.two_moved;
    st.fork_launch += r.fork_launches;
    st.cow_launch += r.cow_launches;
    st.two_launch += r.two_launches;
    st.proj_s += r.proj_serial; st.proj_t += r.proj_two;
    st.proj_f += r.proj_fork; st.proj_c += r.proj_cow;
    st.ver_s += r.ver_serial; st.ver_t += r.ver_two;
    st.ver_f += r.ver_fork; st.ver_c += r.ver_cow;
    st.trav_s += r.trav_serial; st.trav_t += r.trav_two;
    st.trav_f += r.trav_fork; st.trav_c += r.trav_cow;
    st.bank_s += r.bank_bytes_serial; st.bank_t += r.bank_bytes_two;
    st.bank_f += r.bank_bytes_tree; st.bank_c += r.bank_bytes_cow;
    st.fork_tx.push_back(r.fork_tx_s);
    st.cow_tx.push_back(r.cow_tx_s);
    st.two_tx.push_back(r.two_tx_s);
    st.serial_tx.push_back(r.serial_tx_s);
    st.attn_tree.push_back(r.attn_tree_s);
    st.attn_two.push_back(r.attn_two_s);
    st.attn_serial.push_back(r.attn_serial_s);
}

}  // namespace d255

int main(int argc, char** argv) {
    using namespace d255;
    if (argc > 1 && std::string(argv[1]) == "--v-refuse") {
        auto issue = hm::fork_state_interface::current_v_issue_one_fork(127);
        std::printf("V_ISSUE_REFUSAL accepted=%u code=%s p0=127 shape=1+2x3 blockers=%zu\n",
                    issue.accepted ? 1u : 0u, issue.code.c_str(), issue.blockers.size());
        for (size_t i = 0; i < issue.blockers.size(); ++i)
            std::printf("V_ISSUE_BLOCKER[%zu]=%s\n", i, issue.blockers[i].c_str());
        return issue.accepted ? 0 : 3;
    }

    const auto t_process = Clock::now();
    Checker ck;
    std::printf("d255 integrated one-fork journal + exact causal visibility (CPU host witness)\n");
    std::printf("constants: layers=%u window=%u window_bytes=%u page_bytes=%u page_tokens=%u\n",
                hm::fork::kLayers, hm::fork::kWindow, hm::fork::kWindowBytes,
                hm::fork::kKvPageBytes, hm::fork::kPageTokens);
    std::printf("evidence: L1 math + L2 simulation + L3 CPU host; synthetic words; no device/sampled claim\n");
    build_interface_checks(ck);

    auto t_eos = Clock::now();
    auto eos_fixture = find_early_eos_fixture();
    const double find_eos_s = seconds(t_eos, Clock::now());
    std::vector<uint32_t> histories = {0u, 1u, 2u};
    if (eos_fixture) {
        uint32_t eh = eos_fixture->first;
        std::printf("EARLY_EOS_FIXTURE hist=%u p0=%u\n", eh, eos_fixture->second);
        if (std::find(histories.begin(), histories.end(), eh) == histories.end())
            histories.push_back(eh);
    } else {
        std::printf("EARLY_EOS_FIXTURE none_found_in_0..63\n");
    }

    auto t_prep = Clock::now();
    ParentMap parents;
    for (uint32_t hist : histories)
        for (uint32_t p0 : {127u, 128u})
            parents.emplace(std::make_pair(hist, p0), build_parent(hist, p0));
    const double prep_s = seconds(t_prep, Clock::now());
    std::printf("PREPARED parents=%zu histories=", parents.size());
    for (size_t i = 0; i < histories.size(); ++i)
        std::printf("%s%u", i ? "," : "", histories[i]);
    std::printf(" p0=127,128\n");
    std::cerr << std::fixed << std::setprecision(6)
              << "TIME prep eos_scan_s=" << find_eos_s << " parent_build_s=" << prep_s
              << " find_eos_s=" << find_eos_s << "\n";

    // BF16 attention-bank bytes summary per shape/layer (D229 rows x 512 BF16).
    std::printf("== BF16 attention bank bytes (rows x 512 BF16 = rows x 1024 B) ==\n");
    for (uint32_t p0 : {127u, 128u}) {
        PageModel pages;
        pages.present = {true, true, false, false};
        for (unsigned layer : {2u, 20u, 0u}) {
            Plan pl = build_plan(p0, layer, pages, false, false, false);
            unsigned sr = serial_branch_bank_rows(pl);
            unsigned tr = pl.n;
            unsigned tw = pl.n + 1;
            unsigned span = (p0 + 3u) / 128u - p0 / 128u + 1u;
            std::printf("BF16_TABLE p0=%u layer=%u serial_branch_rows=%u serial_branch_bytes=%llu "
                        "two_choice_rows=%u two_choice_bytes=%llu one_fork_rows=%u "
                        "one_fork_bytes=%llu cow_state_copy_bytes=%llu\n",
                        p0, layer, sr, (unsigned long long)sr * 1024ULL,
                        tw, (unsigned long long)tw * 1024ULL,
                        tr, (unsigned long long)tr * 1024ULL,
                        (unsigned long long)(2u * span * hm::fork::kKvPageBytes));
        }
    }

    run_parity_suite(ck, parents);

    std::printf("== serial / strongest two-choice / one fork / whole-copy matrix ==\n");
    ForkWorkspace ws;
    std::memset(ws.spec_snap.data(), 0xEE, ws.spec_snap.size());
    Stats stats;
    for (uint32_t hist : histories) {
        for (uint32_t p0 : {127u, 128u}) {
            const State& parent = parents.at({hist, p0});
            for (Winner req : {Winner::A, Winner::B}) {
                for (unsigned mode = 1; mode <= 4; ++mode) {
                    ScenarioRecord rec;
                    auto t0 = Clock::now();
                    bool ok = false;
                    try {
                        ok = run_scenario(parent, p0, hist, req, mode, false, ws, rec);
                    } catch (const std::exception& e) {
                        rec.ok = false;
                        rec.error = std::string("exception: ") + e.what();
                    }
                    rec.scenario_s = seconds(t0, Clock::now());
                    rec.ok = rec.ok && ok;
                    ++ck.total;
                    if (!rec.ok) {
                        ++ck.failures;
                        std::printf("  [FAIL] scenario %s: %s\n", rec.id.c_str(),
                                    rec.error.c_str());
                    }
                    if (rec.id.empty()) {
                        std::ostringstream os;
                        os << "p" << p0 << "_h" << hist << "_w"
                           << (req == Winner::A ? "A" : "B") << "_m" << mode;
                        rec.id = os.str();
                    }
                    std::printf(
                        "SCENARIO id=%s outcome=%s kept=%u terminal=%u winner=%s corr=%u eos=%u "
                        "fin=%u rows=serial:%u/%u/%u,two:%u/%u/%u,fork:%u/%u/%u,cow:%u/%u/%u "
                        "bf16=serial:%llu,two:%llu,fork:%llu,cow:%llu "
                        "moved=fork:%llu,cow:%llu,two:%llu copyB=%llu ids=%s cont=%s digest=%s "
                        "result=%s\n",
                        rec.id.c_str(), rec.outcome.c_str(), rec.kept, rec.terminal,
                        rec.winner == Winner::A ? "A" : "B", rec.correction ? 1u : 0u,
                        rec.eos ? 1u : 0u, rec.finished ? 1u : 0u,
                        rec.proj_serial, rec.ver_serial, rec.trav_serial,
                        rec.proj_two, rec.ver_two, rec.trav_two,
                        rec.proj_fork, rec.ver_fork, rec.trav_fork,
                        rec.proj_cow, rec.ver_cow, rec.trav_cow,
                        (unsigned long long)rec.bank_bytes_serial,
                        (unsigned long long)rec.bank_bytes_two,
                        (unsigned long long)rec.bank_bytes_tree,
                        (unsigned long long)rec.bank_bytes_cow,
                        (unsigned long long)rec.fork_moved,
                        (unsigned long long)rec.cow_moved,
                        (unsigned long long)rec.two_moved,
                        (unsigned long long)rec.cow_copy_bytes,
                        ids_to_string(rec.serial_ids).c_str(),
                        ids_to_string(rec.cont_serial).c_str(),
                        rec.digest_final.empty() ? "-" : rec.digest_final.c_str(),
                        rec.ok ? "EXACT" : "FAIL");
                    std::cerr << "TIME scenario=" << rec.id << " wall_s=" << rec.scenario_s
                              << " fork_tx_s=" << rec.fork_tx_s
                              << " cow_tx_s=" << rec.cow_tx_s
                              << " two_tx_s=" << rec.two_tx_s
                              << " serial_tx_s=" << rec.serial_tx_s
                              << " attn_tree_s=" << rec.attn_tree_s
                              << " attn_two_s=" << rec.attn_two_s
                              << " attn_serial_s=" << rec.attn_serial_s
                              << " cont_s=" << rec.cont_s
                              << " fork_moved=" << rec.fork_moved
                              << " cow_moved=" << rec.cow_moved
                              << " cow_copyB=" << rec.cow_copy_bytes << "\n";
                    if (p0 == 127u && req == Winner::A && mode == 1 && !rec.fork_initial.empty())
                        stats.first_by_hist[hist] = rec.fork_initial[0];
                    accumulate(stats, rec);
                }
            }
            {
                ScenarioRecord rec;
                auto t0 = Clock::now();
                bool ok = false;
                try {
                    ok = run_scenario(parent, p0, hist, Winner::A, 4, true, ws, rec);
                } catch (const std::exception& e) {
                    rec.ok = false;
                    rec.error = std::string("exception: ") + e.what();
                }
                rec.scenario_s = seconds(t0, Clock::now());
                rec.ok = rec.ok && ok;
                ++ck.total;
                if (!rec.ok) {
                    ++ck.failures;
                    std::printf("  [FAIL] scenario %s: %s\n", rec.id.c_str(),
                                rec.error.c_str());
                }
                std::printf(
                    "SCENARIO id=%s outcome=%s kept=%u terminal=%u winner=%s corr=%u eos=%u "
                    "fin=%u rows=serial:%u/%u/%u,two:%u/%u/%u,fork:%u/%u/%u,cow:%u/%u/%u "
                    "bf16=serial:%llu,two:%llu,fork:%llu,cow:%llu "
                    "moved=fork:%llu,cow:%llu,two:%llu copyB=%llu ids=%s cont=%s digest=%s "
                    "result=%s\n",
                    rec.id.c_str(), rec.outcome.c_str(), rec.kept, rec.terminal,
                    rec.winner == Winner::A ? "A" : "B", rec.correction ? 1u : 0u,
                    rec.eos ? 1u : 0u, rec.finished ? 1u : 0u,
                    rec.proj_serial, rec.ver_serial, rec.trav_serial,
                    rec.proj_two, rec.ver_two, rec.trav_two,
                    rec.proj_fork, rec.ver_fork, rec.trav_fork,
                    rec.proj_cow, rec.ver_cow, rec.trav_cow,
                    (unsigned long long)rec.bank_bytes_serial,
                    (unsigned long long)rec.bank_bytes_two,
                    (unsigned long long)rec.bank_bytes_tree,
                    (unsigned long long)rec.bank_bytes_cow,
                    (unsigned long long)rec.fork_moved,
                    (unsigned long long)rec.cow_moved,
                    (unsigned long long)rec.two_moved,
                    (unsigned long long)rec.cow_copy_bytes,
                    ids_to_string(rec.serial_ids).c_str(),
                    ids_to_string(rec.cont_serial).c_str(),
                    rec.digest_final.empty() ? "-" : rec.digest_final.c_str(),
                    rec.ok ? "EXACT" : "FAIL");
                std::cerr << "TIME scenario=" << rec.id << " wall_s=" << rec.scenario_s
                          << " fork_tx_s=" << rec.fork_tx_s
                          << " cow_tx_s=" << rec.cow_tx_s
                          << " two_tx_s=" << rec.two_tx_s
                          << " serial_tx_s=" << rec.serial_tx_s
                          << " attn_tree_s=" << rec.attn_tree_s
                          << " attn_two_s=" << rec.attn_two_s
                          << " attn_serial_s=" << rec.attn_serial_s
                          << " cont_s=" << rec.cont_s
                          << " fork_moved=" << rec.fork_moved
                          << " cow_moved=" << rec.cow_moved
                          << " cow_copyB=" << rec.cow_copy_bytes << "\n";
                accumulate(stats, rec);
            }
        }
    }

    std::printf("== aggregate and coverage ==\n");
    std::printf("ROWS_SUMMARY scenarios=%llu projected=serial:%llu,two:%llu,fork:%llu,cow:%llu "
                "verified=serial:%llu,two:%llu,fork:%llu,cow:%llu "
                "traversed=serial:%llu,two:%llu,fork:%llu,cow:%llu\n",
                (unsigned long long)stats.total,
                (unsigned long long)stats.proj_s, (unsigned long long)stats.proj_t,
                (unsigned long long)stats.proj_f, (unsigned long long)stats.proj_c,
                (unsigned long long)stats.ver_s, (unsigned long long)stats.ver_t,
                (unsigned long long)stats.ver_f, (unsigned long long)stats.ver_c,
                (unsigned long long)stats.trav_s, (unsigned long long)stats.trav_t,
                (unsigned long long)stats.trav_f, (unsigned long long)stats.trav_c);
    std::printf("BF16_SUMMARY serial_branch_bytes=%llu two_choice_bytes=%llu "
                "one_fork_bytes=%llu cow_attention_bytes=%llu\n",
                (unsigned long long)stats.bank_s, (unsigned long long)stats.bank_t,
                (unsigned long long)stats.bank_f, (unsigned long long)stats.bank_c);
    const uint64_t ratio_bp = stats.cow_moved ? (stats.fork_moved * 10000ULL) / stats.cow_moved : 0;
    std::printf("COST_SUMMARY fork_moved=%llu cow_moved=%llu fork_per_10k_cow=%llu "
                "cow_copyB=%llu two_moved=%llu fork_launches=%llu cow_launches=%llu "
                "two_launches=%llu\n",
                (unsigned long long)stats.fork_moved, (unsigned long long)stats.cow_moved,
                (unsigned long long)ratio_bp, (unsigned long long)stats.cow_copy,
                (unsigned long long)stats.two_moved, (unsigned long long)stats.fork_launch,
                (unsigned long long)stats.cow_launch, (unsigned long long)stats.two_launch);
    for (const auto& [name, count] : stats.outcomes)
        std::printf("OUTCOME name=%s count=%llu\n", name.c_str(), (unsigned long long)count);
    ck.check(stats.total > 0 && stats.exact == stats.total,
             "all scenarios exact: " + std::to_string(stats.exact) + "/" +
                 std::to_string(stats.total));
    ck.check(stats.outcomes["reject_first"] > 0 && stats.outcomes["reject_middle"] > 0 &&
                 stats.outcomes["reject_last"] > 0,
             "reject first/middle/last coverage");
    ck.check(stats.correction > 0 && stats.full_accept > 0 && stats.eos > 0 &&
                 stats.outcomes["early_eos"] > 0,
             "correction/full-accept/EOS/early-EOS coverage");
    ck.check(stats.cancel > 0, "rollback/cancel coverage");
    ck.check(stats.fork_moved < stats.cow_moved,
             "aggregate fork moved bytes below whole-copy baseline");
    std::set<uint32_t> firsts;
    for (const auto& [h, t] : stats.first_by_hist) firsts.insert(t);
    ck.check(firsts.size() > 1, "multiple histories produce distinct first committed IDs");

    run_mutation_checks(ck, parents, ws);
    run_stale_checks(ck, parents, ws);
    bool probe_ok = run_cost_probe(parents, ws);
    ck.check(probe_ok, "repeated cost probe transactions status OK (64/case)");

    std::cerr << "TIME_SUMMARY n=" << stats.fork_tx.size()
              << " fork_tx_sum_s=" << sum_of(stats.fork_tx)
              << " fork_tx_median_s=" << median_of(stats.fork_tx)
              << " fork_tx_min_s=" << min_of(stats.fork_tx)
              << " fork_tx_max_s=" << max_of(stats.fork_tx)
              << " cow_tx_sum_s=" << sum_of(stats.cow_tx)
              << " cow_tx_median_s=" << median_of(stats.cow_tx)
              << " cow_tx_min_s=" << min_of(stats.cow_tx)
              << " cow_tx_max_s=" << max_of(stats.cow_tx)
              << " two_tx_sum_s=" << sum_of(stats.two_tx)
              << " two_tx_median_s=" << median_of(stats.two_tx)
              << " serial_tx_sum_s=" << sum_of(stats.serial_tx)
              << " serial_tx_median_s=" << median_of(stats.serial_tx)
              << " attn_tree_sum_s=" << sum_of(stats.attn_tree)
              << " attn_two_sum_s=" << sum_of(stats.attn_two)
              << " attn_serial_sum_s=" << sum_of(stats.attn_serial) << "\n";
    const double total_s = seconds(t_process, Clock::now());
    std::cerr << "TIME process_internal_s=" << total_s << "\n";
    std::printf("CHECKS total=%d failures=%d\n", ck.total, ck.failures);
    return ck.failures ? 1 : 0;
}
