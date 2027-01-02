// dep_cut.cpp — x07. Host-only CPU reference for one question:
// after a K-token proposal is rejected, which tensors of the discarded suffix rows
// are exactly reusable by a later row at another position or under a changed history?
//
// No HIP, no engine types, no weights, no network. The Engram hash, the Engram gate
// formula, the layer predicates and every real constant below are transcribed from
// reference-v8 with the source line in the comment. Dimensions are reduced; the
// dataflow is not. Every claim is a bitwise fingerprint comparison, never a tolerance.
#include <algorithm>
#include <array>
#include <cctype>
#include <iterator>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) { std::printf("  FAIL %s\n", what); ++g_fail; }
}
static void section(const char *s) { std::printf("\n[%s]\n", s); }

/* ---------------------------------------------------------------- real constants */
namespace real {
constexpr uint32_t kHidden = 5120;      // runtime_internal.hpp:36
constexpr uint32_t kVocab = 129280;     // :37
constexpr uint32_t kLayers = 40;        // :38
constexpr uint32_t kHeads = 64;         // :39
constexpr uint32_t kHeadDim = 512;      // :40
constexpr uint32_t kQLora = 1280;       // :41
constexpr uint32_t kKVDim = 512;        // :42
constexpr uint32_t kOLora = 1024;       // :44
constexpr uint32_t kOGroups = 8;        // :43
constexpr uint32_t kGroupRows = 4096;   // :45
constexpr uint32_t kMoeInter = 2304;    // :46
constexpr uint32_t kExperts = 384;      // :47
constexpr uint32_t kTopK = 6;           // :48
constexpr uint32_t kSharedExperts = 1;  // :49
constexpr uint32_t kHcMult = 4;         // :50
constexpr uint32_t kWindow = 128;       // :58
constexpr uint32_t kIndexTopK = 512;    // :60
constexpr uint32_t kMaxDraftBlock = 8;  // :100
constexpr int kEngramLayers[2] = {1, 14};                 // :62
constexpr int kKvSources[4] = {2, 8, 14, 20};             // :63
constexpr int kIndexSources[8] = {2, 8, 14, 20, 24, 28, 32, 36}; // :64
constexpr uint32_t kEngramCols = 24;         // halomesh_transport.h:580
constexpr uint32_t kEngramColsPerRank = 8;   // :585
constexpr uint32_t kEngramMaxNgram = 4;      // :578
constexpr uint32_t kEngramHeads = 8;         // :579
constexpr uint32_t kEngramRowSlotBytes = 272;// :572
constexpr uint32_t kEngramWeightBytes = 256; // :574
constexpr uint32_t kEngramBlockBytes = 4096; // :571
constexpr uint32_t kEngramRowsPerBlock = 15; // :573
constexpr uint32_t kEngramEmbedPerRank = 2048; // engram_allgather.hpp:17
constexpr uint32_t kEngramKvDim = 25600;       // :18
constexpr uint32_t kEngramLayerRows[2] = {384006168u, 384016682u}; // engram_io.cpp:383
constexpr int64_t kEngramDead = -1;            // halomesh_transport.h:584
constexpr uint32_t kWorld = 3;                 // HM_RDMA_WORLD_SIZE
}

/* ---------------------------------------------------------------- mini geometry */
namespace mini {
constexpr int H = 64;          // hidden
constexpr int HC = 4;          // kHcMult
constexpr int HDIM = HC * H;   // kHcDim
constexpr int Heads = 4, HeadDim = 16, Rope = 8, KvDim = 16;
constexpr int Layers = 6, Window = 8, Sparse = 16;
constexpr int Vocab = 4096, Experts = 8, TopK = 2, Inter = 32;
constexpr int EngCols = 24, EngColVals = 256, EngEmbed = 6144, EngShard = 2048;
constexpr int EngKv = 5 * H;   // 4 key blocks + 1 value block, as 25600 = 5 * 5120
constexpr int TableRows = 65536;
constexpr int EngLayer[2] = {1, 3};
}

/* ---------------------------------------------------------------- helpers */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uni() { return float((next() >> 40) & 0xffffff) / 16777216.f; }
    float sym() { return uni() * 2.f - 1.f; }
};

static inline uint16_t to_bf16(float f) {           // RNE, NaN quieted, as pack_rne
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
        return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
static inline float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
}
static inline float rbf(float f) { return from_bf16(to_bf16(f)); }
static inline float rank_add(float a, float b) { return a != a ? a + a : a + b; } // reduce3.hpp:27

static uint64_t fnv(const void *p, size_t n) {
    const unsigned char *b = static_cast<const unsigned char *>(p);
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
static uint64_t fp(const std::vector<float> &v) { return fnv(v.data(), v.size() * sizeof(float)); }
static uint64_t fp_ids(const uint32_t *p, int n) { return fnv(p, size_t(n) * sizeof(uint32_t)); }

/* ---------------------------------------------------------------- Engram hash (real) */
namespace eng {
constexpr uint64_t kMult[2][4] = {   // engram_io.cpp:378-381
    {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
    {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL},
};
constexpr uint64_t kPrime[2][24] = { // engram_io.cpp:358-366
    {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
     16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
     16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463},
    {16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
     16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
     16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889},
};
constexpr uint64_t kOffset[2][24] = { // engram_io.cpp:367-377
    {0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697,
     128000880, 144001069, 160001276, 176001487, 192001740, 208002017, 224002306,
     240002613, 256002934, 272003273, 288003654, 304004047, 320004446, 336004849,
     352005258, 368005705},
    {0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663,
     128004290, 144004957, 160005626, 176006319, 192007016, 208007727, 224008456,
     240009215, 256009984, 272010765, 288011564, 304012377, 320013196, 336014037,
     352014914, 368015793},
};

// math.cpp:170-190, verbatim arithmetic.
inline void hash_row(int li, const int64_t tokens[4], uint32_t out[24], int64_t pad_id) {
    int64_t tok[4];
    bool blocked = false;
    for (int s = 0; s < 4; ++s) {
        blocked = blocked || tokens[s] == real::kEngramDead;
        tok[s] = blocked ? pad_id : tokens[s];
    }
    uint64_t rolling = uint64_t(tok[0]) * kMult[li][0];
    for (int i = 1; i < 4; ++i) {
        rolling ^= uint64_t(tok[i]) * kMult[li][i];
        const int ngram = i - 1;
        for (int head = 0; head < 8; ++head) {
            const int col = ngram * 8 + head;
            out[col] = uint32_t(kOffset[li][col] + rolling % kPrime[li][col]);
        }
    }
}
} // namespace eng

/* ---------------------------------------------------------------- Engram payload + value */
struct Payload { int8_t w[mini::EngColVals]; float scale; };

struct Engram {
    std::vector<Payload> table;   // 2 * TableRows synthetic rows, real ids folded mod TableRows
    std::vector<float> wkv;       // 2 * EngKv * EngEmbed
    void init() {
        table.resize(size_t(2) * mini::TableRows);
        Rng r(0xE6A9ULL);
        for (auto &p : table) {
            for (int j = 0; j < mini::EngColVals; ++j) p.w[j] = int8_t(r.next() & 0xff);
            p.scale = 0.01f + 0.02f * r.uni();
        }
        wkv.resize(size_t(2) * mini::EngKv * mini::EngEmbed);
        Rng w(0x5EEDULL);
        const float s = 1.f / std::sqrt(float(mini::EngEmbed));
        for (auto &v : wkv) v = w.sym() * s;
    }
    const Payload &row(int li, uint32_t id) const {
        return table[size_t(li) * mini::TableRows + (id % mini::TableRows)];
    }
    // Pure: (layer, 24 row ids) -> 6144-d BF16 embed -> 3 rank partials -> canonical sum -> BF16 kv.
    void value(int li, const uint32_t ids[24], std::vector<float> &embed, std::vector<float> &kv) const {
        embed.assign(mini::EngEmbed, 0.f);
        for (int c = 0; c < mini::EngCols; ++c) {
            const Payload &p = row(li, ids[c]);
            for (int j = 0; j < mini::EngColVals; ++j)
                embed[size_t(c) * mini::EngColVals + j] = rbf(float(p.w[j]) * p.scale);
        }
        kv.assign(mini::EngKv, 0.f);
        const float *w0 = &wkv[size_t(li) * mini::EngKv * mini::EngEmbed];
        for (int i = 0; i < mini::EngKv; ++i) {
            float part[3];
            for (int r = 0; r < 3; ++r) {
                const float *w = w0 + size_t(i) * mini::EngEmbed + size_t(r) * mini::EngShard;
                const float *e = embed.data() + size_t(r) * mini::EngShard;
                float acc = 0.f;
                for (int k = 0; k < mini::EngShard; ++k) acc += w[k] * e[k];
                part[r] = acc;
            }
            kv[i] = rbf(rank_add(rank_add(part[0], part[1]), part[2]));
        }
    }
};

/* ---------------------------------------------------------------- value cache */
struct EngCache {
    struct Entry { std::array<uint32_t, 24> key; int li; std::vector<float> kv; uint64_t stamp; };
    std::unordered_map<uint64_t, std::vector<Entry>> table;
    size_t bytes = 0, budget = 0;
    uint64_t clock = 0, hits = 0, misses = 0, evictions = 0, inserts = 0;
    bool token_only_key = false;   // mutant: key on the row's own token, ignore the window

    static uint64_t key_hash(int li, const uint32_t ids[24]) {
        uint64_t h = fnv(ids, 24 * sizeof(uint32_t));
        return h * 1099511628211ULL + uint64_t(li);
    }
    bool lookup(int li, const uint32_t ids[24], std::vector<float> &kv) {
        ++clock;
        auto it = table.find(key_hash(li, ids));
        if (it != table.end())
            for (auto &e : it->second)
                if (e.li == li && std::memcmp(e.key.data(), ids, 24 * sizeof(uint32_t)) == 0) {
                    kv = e.kv; e.stamp = clock; ++hits; return true;
                }
        ++misses;
        return false;
    }
    void insert(int li, const uint32_t ids[24], const std::vector<float> &kv) {
        const size_t need = kv.size() * sizeof(float) + 96 + 32;
        if (need > budget) return;
        while (bytes + need > budget) evict_one();
        Entry e; std::memcpy(e.key.data(), ids, 24 * sizeof(uint32_t));
        e.li = li; e.kv = kv; e.stamp = ++clock;
        table[key_hash(li, ids)].push_back(std::move(e));
        bytes += need; ++inserts;
    }
    void evict_one() {
        Entry *old = nullptr; uint64_t best = UINT64_MAX;
        for (auto &kv : table) for (auto &e : kv.second) if (e.stamp < best) { best = e.stamp; old = &e; }
        if (!old) return;
        bytes -= old->kv.size() * sizeof(float) + 96 + 32;
        ++evictions;
        for (auto it = table.begin(); it != table.end(); ++it)
            for (size_t i = 0; i < it->second.size(); ++i)
                if (&it->second[i] == old) { it->second.erase(it->second.begin() + i); break; }
    }
};

/* ---------------------------------------------------------------- mini model */
struct LayerW {
    std::vector<float> mixfn, attn_norm, ffn_norm, wq_a, q_norm, wq_b, wkv, kv_norm, wo;
    std::vector<float> gate, w1, w2, s1, s2, qw, kw;
};
struct Model {
    std::vector<float> embed, head, final_norm;
    std::vector<LayerW> L;
    Engram eng;
    void fill(std::vector<float> &v, size_t n, Rng &r, float s) { v.resize(n); for (auto &x : v) x = r.sym() * s; }
    void init() {
        Rng r(0xC0FFEEULL);
        fill(embed, size_t(mini::Vocab) * mini::H, r, 0.5f);
        for (auto &v : embed) v = rbf(v);
        fill(head, size_t(mini::Vocab) * mini::H, r, 1.f / std::sqrt(float(mini::H)));
        fill(final_norm, mini::H, r, 1.f);
        for (auto &v : final_norm) v = 0.8f + 0.4f * r.uni();
        L.resize(mini::Layers);
        for (auto &l : L) {
            fill(l.mixfn, size_t(mini::HC) * mini::H, r, 1.f / std::sqrt(float(mini::H)));
            fill(l.attn_norm, mini::H, r, 1.f); for (auto &v : l.attn_norm) v = 0.8f + 0.4f * r.uni();
            fill(l.ffn_norm, mini::H, r, 1.f);  for (auto &v : l.ffn_norm) v = 0.8f + 0.4f * r.uni();
            fill(l.wq_a, size_t(mini::KvDim) * mini::H, r, 1.f / std::sqrt(float(mini::H)));
            fill(l.q_norm, mini::KvDim, r, 1.f);
            fill(l.wq_b, size_t(mini::Heads * mini::HeadDim) * mini::KvDim, r, 1.f / std::sqrt(float(mini::KvDim)));
            fill(l.wkv, size_t(mini::KvDim) * mini::H, r, 1.f / std::sqrt(float(mini::H)));
            fill(l.kv_norm, mini::KvDim, r, 1.f);
            fill(l.wo, size_t(mini::H) * mini::Heads * mini::HeadDim, r, 1.f / std::sqrt(float(mini::Heads * mini::HeadDim)));
            fill(l.gate, size_t(mini::Experts) * mini::H, r, 1.f / std::sqrt(float(mini::H)));
            fill(l.w1, size_t(mini::Experts) * mini::Inter * mini::H, r, 1.f / std::sqrt(float(mini::H)));
            fill(l.w2, size_t(mini::Experts) * mini::H * mini::Inter, r, 1.f / std::sqrt(float(mini::Inter)));
            fill(l.s1, size_t(mini::Inter) * mini::H, r, 1.f / std::sqrt(float(mini::H)));
            fill(l.s2, size_t(mini::H) * mini::Inter, r, 1.f / std::sqrt(float(mini::Inter)));
            fill(l.qw, size_t(mini::HDIM), r, 1.f / std::sqrt(float(mini::H)));
            fill(l.kw, size_t(mini::HDIM), r, 1.f / std::sqrt(float(mini::H)));
        }
        eng.init();
    }
};

struct Seq {
    std::vector<int> tokens;
    std::vector<std::vector<std::vector<float>>> kv;  // [layer][pos][KvDim]
    int64_t hist[3] = {real::kEngramDead, real::kEngramDead, real::kEngramDead};
    Seq() : kv(mini::Layers) {}
    size_t pos() const { return tokens.size(); }
};

struct RowOut {
    std::map<std::string, uint64_t> f;
    std::vector<float> logits;
    uint32_t argmax = 0;
    uint32_t eng_ids[2][24]{};
    std::vector<float> eng_kv[2];
    void note(const std::string &k, const std::vector<float> &v) { f[k] = fp(v); }
};

static void rmsnorm(const std::vector<float> &x, const std::vector<float> &w, std::vector<float> &y) {
    double s = 0; for (float v : x) s += double(v) * double(v);
    const float r = 1.f / std::sqrt(float(s / double(x.size())) + 1e-20f);
    y.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = rbf(x[i] * r * w[i]);
}
static void matvec(const std::vector<float> &w, int rows, int cols, const std::vector<float> &x,
                   std::vector<float> &y) {
    y.assign(rows, 0.f);
    for (int i = 0; i < rows; ++i) {
        float acc = 0.f;
        const float *p = &w[size_t(i) * cols];
        for (int k = 0; k < cols; ++k) acc += p[k] * x[k];
        y[i] = acc;
    }
}
static void rope(std::vector<float> &x, int pos, int head_dim, int rope_dim) {
    for (int i = 0; i < rope_dim / 2; ++i) {
        const double freq = std::pow(10000.0, -2.0 * i / rope_dim);
        const double a = freq * double(pos);
        const float c = float(std::cos(a)), s = float(std::sin(a));
        for (int h = 0; h * head_dim < int(x.size()); ++h) {
            const int lo = h * head_dim + head_dim - rope_dim + i;
            const int hi = lo + rope_dim / 2;
            const float u = x[lo], v = x[hi];
            x[lo] = u * c - v * s;
            x[hi] = u * s + v * c;
        }
    }
}

// One row of the target stack. Mirrors target_stage: Engram -> HC mix -> norm ->
// q/kv projections -> RoPE -> pack -> attention -> wo -> HC post -> MoE -> HC post.
static void forward_row(const Model &m, Seq &s, int token, RowOut &out, EngCache *cache) {
    const int pos = int(s.pos());
    s.tokens.push_back(token);

    std::vector<float> e(mini::H);
    for (int d = 0; d < mini::H; ++d) e[d] = m.embed[size_t(token) * mini::H + d];
    out.note("embed", e);

    std::vector<float> cur(size_t(mini::HDIM));
    for (int h = 0; h < mini::HC; ++h)
        for (int d = 0; d < mini::H; ++d) cur[size_t(h) * mini::H + d] = e[d];  // expand_hc
    out.note("hc_expand", cur);

    for (int l = 0; l < mini::Layers; ++l) {
        const LayerW &L = m.L[l];
        const std::string pfx = "L" + std::to_string(l) + ".";

        for (int ei = 0; ei < 2; ++ei) {
            if (mini::EngLayer[ei] != l) continue;
            int64_t t4[4] = {int64_t(token), s.hist[0], s.hist[1], s.hist[2]};
            uint32_t ids[24];
            eng::hash_row(ei, t4, ids, 2 /* pad id */);
            std::memcpy(out.eng_ids[ei], ids, sizeof(ids));
            out.f[pfx + "eng_ids"] = fp_ids(ids, 24);

            std::vector<float> emb, kv;
            uint32_t key[24];
            std::memcpy(key, ids, sizeof(ids));
            if (cache && cache->token_only_key)
                for (int i = 0; i < 24; ++i) key[i] = uint32_t(token);
            const bool hit = cache && cache->lookup(ei, key, kv);
            if (!hit) {
                m.eng.value(ei, ids, emb, kv);
                if (cache) cache->insert(ei, key, kv);
            } else {
                emb.assign(mini::EngEmbed, 0.f);   // kv comes from the cache; embed is not needed
            }
            out.note(pfx + "eng_embed", emb);
            out.note(pfx + "eng_kv", kv);
            out.eng_kv[ei] = kv;

            // k_engram_gate, runtime_ops.hip:750-777
            std::vector<float> y(mini::HDIM);
            for (int h = 0; h < mini::HC; ++h) {
                const float *xr = &cur[size_t(h) * mini::H];
                const float *keyv = &kv[size_t(h) * mini::H];
                const float *val = &kv[size_t(4) * mini::H];
                const float *qp = &L.qw[size_t(h) * mini::H];
                const float *kp = &L.kw[size_t(h) * mini::H];
                double sh2 = 0, sk2 = 0, dot = 0;
                for (int d = 0; d < mini::H; ++d) {
                    const double xv = xr[d], kvv = keyv[d], w = double(qp[d]) * double(kp[d]);
                    sh2 += xv * xv; sk2 += kvv * kvv; dot += xv * w * kvv;
                }
                const double rstd = (1.0 / std::sqrt(sh2 / mini::H + 1e-20)) *
                                    (1.0 / std::sqrt(sk2 / mini::H + 1e-20));
                dot *= rstd * (1.0 / std::sqrt(double(mini::H)));
                const double mag = std::sqrt(std::fmax(std::fabs(dot), 1e-6));
                const double g = 1.0 / (1.0 + std::exp(-std::copysign(mag, dot)));
                for (int d = 0; d < mini::H; ++d)
                    y[size_t(h) * mini::H + d] = rbf(float(xr[d] + g * double(val[d])));
            }
            out.note(pfx + "eng_gate", y);
            cur = y;
        }

        // HC mix coefficients: a function of cur only.
        std::vector<float> coef(mini::HC);
        {
            std::vector<float> sc(mini::HC, 0.f);
            for (int h = 0; h < mini::HC; ++h) {
                float acc = 0.f;
                for (int d = 0; d < mini::H; ++d)
                    acc += L.mixfn[size_t(h) * mini::H + d] * cur[size_t(h) * mini::H + d];
                sc[h] = acc;
            }
            float mx = *std::max_element(sc.begin(), sc.end()), sum = 0.f;
            for (int h = 0; h < mini::HC; ++h) { coef[h] = std::exp(sc[h] - mx); sum += coef[h]; }
            for (int h = 0; h < mini::HC; ++h) coef[h] /= sum;
        }
        std::vector<float> mix(mini::H, 0.f);
        for (int h = 0; h < mini::HC; ++h)
            for (int d = 0; d < mini::H; ++d) mix[d] += coef[h] * cur[size_t(h) * mini::H + d];
        std::vector<float> x;
        rmsnorm(mix, L.attn_norm, x);
        out.note(pfx + "x_norm", x);

        std::vector<float> qr, qrn, q_pre, kv_pre, kvn;
        matvec(L.wq_a, mini::KvDim, mini::H, x, qr);
        rmsnorm(qr, L.q_norm, qrn);
        matvec(L.wq_b, mini::Heads * mini::HeadDim, mini::KvDim, qrn, q_pre);
        for (auto &v : q_pre) v = rbf(v);
        out.note(pfx + "q_pre", q_pre);
        matvec(L.wkv, mini::KvDim, mini::H, x, kv_pre);
        rmsnorm(kv_pre, L.kv_norm, kvn);
        out.note(pfx + "kv_pre", kvn);

        std::vector<float> q_rope = q_pre, kv_rope = kvn;
        rope(q_rope, pos, mini::HeadDim, mini::Rope);
        rope(kv_rope, pos, mini::KvDim, mini::Rope);
        for (auto &v : q_rope) v = rbf(v);
        for (auto &v : kv_rope) v = rbf(v);
        out.note(pfx + "q_rope", q_rope);
        out.note(pfx + "kv_rope", kv_rope);
        std::vector<float> packed = kv_rope;   // stand-in for the FP8 window pack
        for (auto &v : packed) v = rbf(std::round(v * 64.f) / 64.f);
        out.note(pfx + "kv_packed", packed);

        s.kv[l].push_back(kv_rope);

        // attention over the causal prefix: last Window keys plus every 4th older key
        std::vector<int> keys;
        const int have = int(s.kv[l].size());
        for (int j = std::max(0, have - mini::Window); j < have; ++j) keys.push_back(j);
        for (int j = have - mini::Window - 1, taken = 0; j >= 0 && taken < mini::Sparse; j -= 4, ++taken)
            keys.push_back(j);
        std::vector<float> attn(mini::Heads * mini::HeadDim, 0.f);
        for (int h = 0; h < mini::Heads; ++h) {
            std::vector<float> sc(keys.size() + 1);
            for (size_t j = 0; j < keys.size(); ++j) {
                float acc = 0.f;
                for (int d = 0; d < mini::HeadDim; ++d)
                    acc += q_rope[size_t(h) * mini::HeadDim + d] *
                           s.kv[l][keys[j]][d];
                sc[j] = acc / std::sqrt(float(mini::HeadDim));
            }
            sc[keys.size()] = 0.5f;  // attention sink
            float mx = *std::max_element(sc.begin(), sc.end()), sum = 0.f;
            for (auto &v : sc) { v = std::exp(v - mx); sum += v; }
            for (size_t j = 0; j < keys.size(); ++j)
                for (int d = 0; d < mini::HeadDim; ++d)
                    attn[size_t(h) * mini::HeadDim + d] += (sc[j] / sum) * s.kv[l][keys[j]][d];
        }
        std::vector<float> attn_out;
        matvec(L.wo, mini::H, mini::Heads * mini::HeadDim, attn, attn_out);
        for (auto &v : attn_out) v = rbf(v);
        out.note(pfx + "attn_out", attn_out);

        std::vector<float> post(mini::HDIM);
        for (int h = 0; h < mini::HC; ++h)
            for (int d = 0; d < mini::H; ++d)
                post[size_t(h) * mini::H + d] = rbf(cur[size_t(h) * mini::H + d] + coef[h] * attn_out[d]);
        out.note(pfx + "post", post);
        cur = post;

        // FFN: gate -> top-k experts + shared expert
        std::vector<float> mix2(mini::H, 0.f);
        for (int h = 0; h < mini::HC; ++h)
            for (int d = 0; d < mini::H; ++d) mix2[d] += coef[h] * cur[size_t(h) * mini::H + d];
        std::vector<float> x2;
        rmsnorm(mix2, L.ffn_norm, x2);
        out.note(pfx + "ffn_x", x2);
        std::vector<float> gl;
        matvec(L.gate, mini::Experts, mini::H, x2, gl);
        std::vector<int> idx(mini::Experts);
        for (int i = 0; i < mini::Experts; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + mini::TopK, idx.end(),
                          [&](int a, int b) { return gl[a] > gl[b]; });
        float mx = gl[idx[0]], sum = 0.f;
        std::vector<float> rw(mini::TopK);
        for (int i = 0; i < mini::TopK; ++i) { rw[i] = std::exp(gl[idx[i]] - mx); sum += rw[i]; }
        std::vector<float> fout(mini::H, 0.f);
        auto expert = [&](const std::vector<float> &w1, const std::vector<float> &w2,
                          int off, float weight) {
            std::vector<float> h, o;
            matvec(w1, mini::Inter, mini::H, x2, h);
            for (int i = 0; i < mini::Inter; ++i) h[i] = h[i] / (1.f + std::exp(-h[i]));
            matvec(w2, mini::H, mini::Inter, h, o);
            for (int d = 0; d < mini::H; ++d) fout[d] += weight * o[d];
            (void)off;
        };
        for (int i = 0; i < mini::TopK; ++i) {
            const int e = idx[i];
            std::vector<float> w1(mini::Inter * mini::H), w2(mini::H * mini::Inter);
            std::copy(L.w1.begin() + size_t(e) * mini::Inter * mini::H,
                      L.w1.begin() + size_t(e + 1) * mini::Inter * mini::H, w1.begin());
            std::copy(L.w2.begin() + size_t(e) * mini::H * mini::Inter,
                      L.w2.begin() + size_t(e + 1) * mini::H * mini::Inter, w2.begin());
            expert(w1, w2, e, rw[i] / sum);
        }
        expert(L.s1, L.s2, -1, 1.f);
        for (auto &v : fout) v = rbf(v);
        out.note(pfx + "ffn_out", fout);
        std::vector<float> post2(mini::HDIM);
        for (int h = 0; h < mini::HC; ++h)
            for (int d = 0; d < mini::H; ++d)
                post2[size_t(h) * mini::H + d] = rbf(cur[size_t(h) * mini::H + d] + coef[h] * fout[d]);
        out.note(pfx + "ffn_post", post2);
        cur = post2;
    }

    std::vector<float> fin(mini::H, 0.f);
    for (int h = 0; h < mini::HC; ++h)
        for (int d = 0; d < mini::H; ++d) fin[d] += cur[size_t(h) * mini::H + d] / mini::HC;
    std::vector<float> xf;
    rmsnorm(fin, m.final_norm, xf);
    matvec(m.head, mini::Vocab, mini::H, xf, out.logits);
    out.f["logits"] = fp(out.logits);
    out.argmax = uint32_t(std::max_element(out.logits.begin(), out.logits.end()) - out.logits.begin());

    s.hist[2] = s.hist[1]; s.hist[1] = s.hist[0]; s.hist[0] = int64_t(token);
}

/* ---------------------------------------------------------------- corpus */
static std::vector<uint32_t> tokenize(const std::vector<std::string> &paths, size_t max_bytes) {
    std::unordered_map<std::string, uint32_t> dict;
    std::vector<uint32_t> out;
    size_t total = 0;
    for (const auto &p : paths) {
        std::ifstream in(p, std::ios::binary);
        if (!in) continue;
        std::string buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (total + buf.size() > max_bytes) buf.resize(max_bytes - total);
        total += buf.size();
        std::string w;
        for (char ch : buf) {
            if (std::isalnum(static_cast<unsigned char>(ch))) { w.push_back(ch); continue; }
            if (!w.empty()) {
                auto it = dict.find(w);
                if (it == dict.end()) { it = dict.emplace(w, uint32_t(dict.size() % 65536u)).first; }
                out.push_back(it->second);
                w.clear();
            }
        }
        if (!w.empty()) out.push_back(dict.emplace(w, uint32_t(dict.size() % 65536u)).first->second);
        if (total >= max_bytes) break;
    }
    return out;
}

static void recurrence(const std::vector<uint32_t> &s, int n, const char *label) {
    std::unordered_map<uint64_t, uint64_t> seen;
    uint64_t hits = 0, total = 0;
    for (size_t i = size_t(n) - 1; i < s.size(); ++i) {
        uint64_t h = 1469598103934665603ULL;
        for (int k = 0; k < n; ++k) { h ^= s[i - k]; h *= 1099511628211ULL; }
        ++total;
        if (seen.count(h)) ++hits;
        ++seen[h];
    }
    std::printf("  %-10s order=%d positions=%llu recurrence=%.4f distinct=%zu\n", label, n,
                (unsigned long long)total, total ? double(hits) / double(total) : 0.0, seen.size());
}

static void lru_hit_rate(const std::vector<uint32_t> &s, int n, size_t cap, const char *label) {
    std::unordered_map<uint64_t, uint64_t> stamp;
    uint64_t clock = 0, hits = 0, total = 0, evict = 0;
    for (size_t i = size_t(n) - 1; i < s.size(); ++i) {
        uint64_t h = 1469598103934665603ULL;
        for (int k = 0; k < n; ++k) { h ^= s[i - k]; h *= 1099511628211ULL; }
        ++clock; ++total;
        auto it = stamp.find(h);
        if (it != stamp.end()) { ++hits; it->second = clock; continue; }
        if (stamp.size() >= cap) {
            uint64_t best = UINT64_MAX; uint64_t old = 0;
            for (auto &kv : stamp) if (kv.second < best) { best = kv.second; old = kv.first; }
            stamp.erase(old); ++evict;
        }
        stamp[h] = clock;
    }
    std::printf("  %-10s order=%d cap=%-6zu hit=%.4f evictions=%llu value_bytes=%zu\n", label, n, cap,
                total ? double(hits) / double(total) : 0.0, (unsigned long long)evict,
                cap * size_t(real::kEngramKvDim) * 2);
}

/* ---------------------------------------------------------------- experiments */
// same_in : identical when a token inside the 4-token window changes
// same_out: identical when a token outside the window changes
// same_pos: identical when the row moves to another absolute position
static const char *classify(bool same_pos, bool same_in, bool same_out) {
    if (same_in && same_out && same_pos) return "PURE_TOKEN";
    if (same_in && same_out && !same_pos) return "PURE_TOKEN_POS";
    if (!same_in && same_out) return "PURE_4GRAM";
    return "HISTORY";
}

int main(int argc, char **argv) {
    Model m;
    m.init();
    std::printf("x07 dep_cut: mini H=%d layers=%d vocab=%d engram_embed=%d engram_kv=%d\n",
                mini::H, mini::Layers, mini::Vocab, mini::EngEmbed, mini::EngKv);

    section("0 transcription checks");
    {
        // Offsets must be the running sums of the primes (transport test asserts 4 of them).
        bool ok = true;
        for (int li = 0; li < 2; ++li) {
            uint64_t acc = 0;
            for (int c = 0; c < 24; ++c) {
                if (eng::kOffset[li][c] != acc) ok = false;
                acc += eng::kPrime[li][c];
            }
        }
        check(ok, "engram offsets are prefix sums of primes");
        check(eng::kPrime[0][0] == 16000057 && eng::kPrime[0][23] == 16000463 &&
              eng::kPrime[1][0] == 16000477 && eng::kPrime[1][23] == 16000889 &&
              eng::kOffset[0][8] == 128000880 && eng::kOffset[1][8] == 128004290,
              "engram primes/offsets match the transport test vectors");
        check(real::kEngramKvDim == 5 * real::kHidden && real::kEngramEmbedPerRank * 3 == 6144 &&
              real::kEngramCols * real::kEngramWeightBytes == 6144,
              "engram geometry: 24 cols x 256 values = 3 x 2048 = 6144, kv = 5 x hidden");
    }

    section("A dependency cut of one row");
    std::vector<int> base(40);
    {
        Rng r(0xA11CEULL);
        for (auto &t : base) t = int(r.next() % 64);
    }
    auto run_seq = [&](const std::vector<int> &toks, RowOut &last) {
        Seq s;
        for (int t : toks) forward_row(m, s, t, last, nullptr);
        return s;
    };
    RowOut a, b, c, d;
    run_seq(base, a);
    std::vector<int> v_in = base, v_out = base, v_pos = base;
    v_in[base.size() - 3] = (base[base.size() - 3] + 17) % 64;   // inside the 4-token window
    v_out[base.size() - 5] = (base[base.size() - 5] + 29) % 64;  // outside it
    for (int i = 0; i < 7; ++i) v_pos.insert(v_pos.begin(), int(1000 + i)); // same tail, other position
    run_seq(v_in, b);
    run_seq(v_out, d);
    run_seq(v_pos, c);

    std::printf("  %-18s %-12s %-12s %-12s %-12s %s\n", "tensor", "vs history-in",
                "vs history-out", "vs position", "expected", "class");
    struct Row { const char *name; const char *expect; };
    const std::vector<Row> rows = {
        {"embed", "PURE_TOKEN"}, {"hc_expand", "PURE_TOKEN"},
        {"L0.x_norm", "PURE_TOKEN"}, {"L0.q_pre", "PURE_TOKEN"}, {"L0.kv_pre", "PURE_TOKEN"},
        {"L0.q_rope", "PURE_TOKEN_POS"}, {"L0.kv_rope", "PURE_TOKEN_POS"},
        {"L0.kv_packed", "PURE_TOKEN_POS"},
        {"L0.attn_out", "HISTORY"}, {"L0.post", "HISTORY"},
        {"L1.eng_ids", "PURE_4GRAM"}, {"L1.eng_embed", "PURE_4GRAM"}, {"L1.eng_kv", "PURE_4GRAM"},
        {"L1.eng_gate", "HISTORY"},
        {"L1.x_norm", "HISTORY"}, {"L1.q_pre", "HISTORY"}, {"L1.kv_pre", "HISTORY"},
        {"L1.attn_out", "HISTORY"},
        {"L2.x_norm", "HISTORY"}, {"L3.eng_kv", "PURE_4GRAM"}, {"L3.eng_gate", "HISTORY"},
        {"L5.x_norm", "HISTORY"}, {"logits", "HISTORY"},
    };
    for (const auto &r : rows) {
        const uint64_t fa = a.f.at(r.name), fb = b.f.at(r.name), fc = c.f.at(r.name), fd = d.f.at(r.name);
        const bool same_in = fa == fb, same_out = fa == fd, same_pos = fa == fc;
        const char *cls = classify(same_pos, same_in, same_out);
        std::printf("  %-18s %-12s %-12s %-12s %-12s %s\n", r.name,
                    same_in ? "identical" : "differs", same_out ? "identical" : "differs",
                    same_pos ? "identical" : "differs", r.expect, cls);
        check(std::strcmp(cls, r.expect) == 0, r.name);
    }
    // Layer 0 must be token-local for the projections; layer 1 must not.
    check(a.f.at("L0.q_pre") == b.f.at("L0.q_pre") && a.f.at("L0.q_pre") == c.f.at("L0.q_pre"),
          "layer 0 pre-RoPE q is a pure function of the token");
    check(a.f.at("L1.q_pre") != b.f.at("L1.q_pre") && a.f.at("L1.q_pre") != c.f.at("L1.q_pre"),
          "layer 1 pre-RoPE q is not token-local");
    check(a.f.at("L0.q_rope") == b.f.at("L0.q_rope") && a.f.at("L0.q_rope") != c.f.at("L0.q_rope"),
          "layer 0 RoPE'd q is (token, position)-local");
    check(a.f.at("L1.eng_kv") == d.f.at("L1.eng_kv") && a.f.at("L1.eng_kv") != b.f.at("L1.eng_kv"),
          "engram value depends on the 4-token window and nothing else");

    section("B rejected suffix: tensor reuse vs guess reuse");
    {
        Seq s;
        RowOut r;
        for (int t : base) forward_row(m, s, t, r, nullptr);
        const size_t p0 = s.pos();
        const int drafts[3] = {base.back(), (base.back() + 5) % 64, (base.back() + 11) % 64};
        RowOut row[4];
        forward_row(m, s, base.back(), row[0], nullptr);              // anchor row, always kept
        const int64_t hist_anchor[3] = {s.hist[0], s.hist[1], s.hist[2]};
        for (int i = 0; i < 3; ++i) forward_row(m, s, drafts[i], row[i + 1], nullptr);
        // reject at the first draft row: the correction token is row 0's argmax
        const int correction = int(row[0].argmax);
        const uint32_t *disc_ids[3] = {row[1].eng_ids[0], row[2].eng_ids[0], row[3].eng_ids[0]};
        const uint32_t *disc_ids1[3] = {row[1].eng_ids[1], row[2].eng_ids[1], row[3].eng_ids[1]};
        // roll back to the committed prefix: the anchor row stays, rows 1..3 are discarded
        s.tokens.resize(p0 + 1);
        for (auto &kv : s.kv) kv.resize(p0 + 1);
        s.hist[0] = hist_anchor[0]; s.hist[1] = hist_anchor[1]; s.hist[2] = hist_anchor[2];
        RowOut next[4];
        forward_row(m, s, correction, next[0], nullptr);
        for (int i = 0; i < 3; ++i) forward_row(m, s, drafts[i], next[i + 1], nullptr);

        int key_collisions = 0, value_collisions = 0, logit_identical = 0, argmax_same = 0;
        for (int li = 0; li < 2; ++li) {
            for (int i = 1; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    const uint32_t *da = (li == 0 ? disc_ids : disc_ids1)[i - 1];  // rows 1..3
                    if (std::memcmp(da, next[j].eng_ids[li], 24 * sizeof(uint32_t)) == 0) ++key_collisions;
                    if (fp(row[i].eng_kv[li]) == fp(next[j].eng_kv[li])) ++value_collisions;
                }
        }
        for (int i = 1; i < 4; ++i) {
            if (fp(row[i].logits) == fp(next[i].logits)) ++logit_identical;
            if (row[i].argmax == next[i].argmax) ++argmax_same;
        }
        std::printf("  discarded rows 1..3 vs next-step rows 0..3 (repeat drafter)\n");
        std::printf("  engram key collisions=%d value collisions=%d\n", key_collisions, value_collisions);
        std::printf("  logit rows bit-identical=%d of 3, argmax coincident=%d of 3\n",
                    logit_identical, argmax_same);
        check(key_collisions == 0, "no discarded engram key reappears in the next step");
        check(value_collisions == 0, "no discarded engram value is reusable in the next step");
        check(logit_identical == 0, "no discarded logit row is bit-identical to the next step's row");
    }

    section("B3 when a discarded engram value IS reusable");
    {
        // K=5, rejection at row 1, and the next proposal repeats the discarded suffix
        // shifted by one position. Only windows lying entirely inside both draft runs can
        // coincide: discarded row r >= a+3 and next row j >= 4.
        Seq s;
        RowOut r;
        for (int t : base) forward_row(m, s, t, r, nullptr);
        const size_t p0 = s.pos();
        const int K = 5;
        int drafts[5];
        Rng g(0xB3B3ULL);
        for (int i = 0; i < K; ++i) drafts[i] = int(g.next() % 64);
        RowOut row[6];
        forward_row(m, s, base.back(), row[0], nullptr);
        const int64_t hist_anchor[3] = {s.hist[0], s.hist[1], s.hist[2]};
        for (int i = 0; i < K; ++i) forward_row(m, s, drafts[i], row[i + 1], nullptr);
        const int correction = int(row[0].argmax);
        s.tokens.resize(p0 + 1);
        for (auto &kv : s.kv) kv.resize(p0 + 1);
        s.hist[0] = hist_anchor[0]; s.hist[1] = hist_anchor[1]; s.hist[2] = hist_anchor[2];
        RowOut next[6];
        forward_row(m, s, correction, next[0], nullptr);
        for (int i = 1; i <= K; ++i) {
            const int tok = (i < K) ? drafts[i] : int((drafts[K - 1] + 7) % 64);
            forward_row(m, s, tok, next[i], nullptr);
        }
        int hits = 0, value_same = 0, wrong_window_hits = 0;
        for (int li = 0; li < 2; ++li)
            for (int i = 1; i <= K; ++i)
                for (int j = 0; j <= K; ++j)
                    if (std::memcmp(row[i].eng_ids[li], next[j].eng_ids[li], 24 * sizeof(uint32_t)) == 0) {
                        ++hits;
                        const bool same = fp(row[i].eng_kv[li]) == fp(next[j].eng_kv[li]);
                        if (same) ++value_same;
                        if (i < 4 || j < 4) ++wrong_window_hits;
                        std::printf("  exact key reuse: discarded row %d -> next row %d, engram layer %d, value identical=%d\n",
                                    i, j, li, int(same));
                    }
        std::printf("  reusable pairs=%d (expected 2: one per engram layer, discarded row 5 -> next row 4)\n", hits);
        check(hits == 2 && value_same == 2, "a shifted repeat makes exactly one discarded value reusable per layer");
        check(wrong_window_hits == 0, "no window containing the correction or the anchor is ever reusable");
    }

    section("B2 guess reuse over a long stream (stale choices, not tensors)");
    {
        Seq s;
        RowOut r;
        std::vector<int> stream(120);
        Rng g(0xB0BULL);
        for (auto &t : stream) t = int(g.next() % 64);
        struct Snap { std::map<std::string, uint64_t> f; uint32_t argmax; int token; };
        std::vector<Snap> snaps;
        for (int t : stream) {
            forward_row(m, s, t, r, nullptr);
            snaps.push_back({r.f, r.argmax, t});
        }
        // One distant edit: position 6 differs, every later token and position is unchanged.
        std::vector<int> alt = stream;
        alt[6] = (alt[6] + 31) % 64;
        Seq s2;
        RowOut r2;
        std::vector<Snap> snaps2;
        for (int t : alt) { forward_row(m, s2, t, r2, nullptr); snaps2.push_back({r2.f, r2.argmax, t}); }
        // Attention support of a row in this reference: the last Window keys plus every
        // fourth older key, up to Sparse of them. The real engine selects its top-k by
        // content, so its support can differ per layer; the closure argument is the same.
        auto support = [](int i) {
            std::vector<int> k;
            for (int j = std::max(0, i - mini::Window + 1); j <= i; ++j) k.push_back(j);
            for (int j = i - mini::Window, taken = 0; j >= 0 && taken < mini::Sparse; j -= 4, ++taken)
                k.push_back(j);
            return k;
        };
        auto cone = [&](int i) {
            std::vector<char> in(size_t(stream.size()), 0);
            std::vector<int> all{i};
            in[i] = 1;
            for (int l = 0; l < mini::Layers; ++l) {
                std::vector<int> add;
                for (int j : all) for (int k : support(j)) if (!in[k]) { in[k] = 1; add.push_back(k); }
                all.insert(all.end(), add.begin(), add.end());
            }
            return in;
        };
        int identical = 0, argmax_same = 0, compared = 0, eng_same = 0, l0q_same = 0, l1x_same = 0;
        int in_cone = 0, agree = 0, l1_in_support = 0, l1_agree = 0;
        double cone_frac = 0;
        for (size_t i = 12; i < stream.size(); ++i) {
            if (snaps[i].token != snaps2[i].token) continue;
            ++compared;
            const bool logit_same = snaps[i].f.at("logits") == snaps2[i].f.at("logits");
            const bool l1_same = snaps[i].f.at("L1.x_norm") == snaps2[i].f.at("L1.x_norm");
            if (logit_same) ++identical;
            if (snaps[i].argmax == snaps2[i].argmax) ++argmax_same;
            if (snaps[i].f.at("L1.eng_kv") == snaps2[i].f.at("L1.eng_kv")) ++eng_same;
            if (snaps[i].f.at("L0.q_pre") == snaps2[i].f.at("L0.q_pre")) ++l0q_same;
            if (l1_same) ++l1x_same;
            const auto c = cone(int(i));
            const bool dep = c[6] != 0;
            if (dep) ++in_cone;
            if (logit_same == !dep) ++agree;
            const auto s0 = support(int(i));
            const bool dep1 = std::find(s0.begin(), s0.end(), 6) != s0.end();
            if (dep1) ++l1_in_support;
            if (l1_same == !dep1) ++l1_agree;
            size_t n = 0; for (char ch : c) n += ch;
            cone_frac += double(n) / double(i + 1);
        }
        std::printf("  same token and position, one token changed 6 back: compared=%d\n", compared);
        std::printf("    engram value identical=%d  layer0 q_pre identical=%d  layer1 x_norm identical=%d\n",
                    eng_same, l0q_same, l1x_same);
        std::printf("    logit row identical=%d  argmax coincident=%d\n", identical, argmax_same);
        std::printf("    change inside the layer-0 support=%d  inside the %d-layer cone=%d\n",
                    l1_in_support, mini::Layers, in_cone);
        std::printf("    mean cone size = %.3f of the prefix\n", cone_frac / compared);
        check(identical == 0, "no row survives a change inside its transitive attention cone");
        check(agree == compared, "logit identity is exactly 'change outside the transitive cone'");
        check(l1_agree == compared, "layer-1 x_norm identity is exactly 'change outside the layer-0 support'");
        check(eng_same == compared, "the engram value survives a distant history change");
        check(l0q_same == compared, "layer 0 pre-RoPE q survives a distant history change");
        check(argmax_same > 0, "a stale argmax can still coincide, which is a guess, not a tensor");
    }

    section("C exact value cache: end to end");
    {
        auto decode = [&](EngCache *cache, std::vector<int> &out_tokens, uint64_t &logit_fp) {
            Seq s;
            RowOut r;
            Rng g(0xD0D0ULL);
            for (int i = 0; i < 16; ++i) { const int t = int(g.next() % 8); forward_row(m, s, t, r, cache); }
            logit_fp = 0;
            for (int i = 0; i < 120; ++i) {
                const int t = int(r.argmax) % 8;   // tiny support so 4-grams recur
                forward_row(m, s, t, r, cache);
                out_tokens.push_back(t);
                logit_fp = logit_fp * 1099511628211ULL ^ r.f.at("logits");
            }
        };
        std::vector<int> t_off, t_on, t_mut;
        uint64_t f_off = 0, f_on = 0, f_mut = 0;
        decode(nullptr, t_off, f_off);
        EngCache good;
        good.budget = size_t(1) << 20;
        decode(&good, t_on, f_on);
        EngCache bad;
        bad.budget = size_t(1) << 20;
        bad.token_only_key = true;
        decode(&bad, t_mut, f_mut);
        std::printf("  cache off: hits=0 misses=0 tokens[0..5]=%d %d %d %d %d %d\n", t_off[0],
                    t_off[1], t_off[2], t_off[3], t_off[4], t_off[5]);
        std::printf("  cache on : hits=%llu misses=%llu evictions=%llu bytes=%zu\n",
                    (unsigned long long)good.hits, (unsigned long long)good.misses,
                    (unsigned long long)good.evictions, good.bytes);
        std::printf("  mutant   : hits=%llu misses=%llu tokens differ from exact=%d\n",
                    (unsigned long long)bad.hits, (unsigned long long)bad.misses,
                    int(t_mut != t_on));
        check(t_off == t_on && f_off == f_on, "the exact key changes nothing in the decode");
        check(t_mut != t_on || f_mut != f_on, "a token-only key is caught by the control");
        check(good.hits > 0, "the cache is exercised on this stream");
    }

    section("D n-gram recurrence on the supplied corpus");
    if (argc > 1) {
        std::vector<std::string> paths(argv + 1, argv + argc);
        const std::vector<uint32_t> s = tokenize(paths, size_t(8) << 20);
        std::printf("  corpus tokens=%zu\n", s.size());
        if (s.size() > 100) {
            for (int n = 2; n <= 4; ++n) recurrence(s, n, "corpus");
            for (size_t cap : {size_t(256), size_t(4096), size_t(65536)})
                lru_hit_rate(s, 4, cap, "corpus");
            // A repetitive-edit stream: the same 400-token document three times with 5% edits.
            std::vector<uint32_t> edit;
            Rng g(0xED17ULL);
            for (int rep = 0; rep < 3; ++rep)
                for (uint32_t t : s) edit.push_back(g.uni() < 0.05f ? (t * 7 + 13) % 65536 : t);
            for (int n = 2; n <= 4; ++n) recurrence(edit, n, "edit");
            lru_hit_rate(edit, 4, 4096, "edit");
        }
    } else {
        std::printf("  no corpus paths given; skipped\n");
    }

    section("E real-scale cost model (constants transcribed, no measurement)");
    {
        const double h = real::kHidden, q = real::kQLora, hd = real::kHeadDim, heads = real::kHeads;
        const double attn = h * q + q * heads * hd + h * real::kKVDim +
                            double(real::kOGroups) * real::kGroupRows * real::kOLora +
                            real::kOLora * h;
        const double idx = q * (real::kIndexTopK > 0 ? 32.0 * 128.0 : 0.0) + h * 32.0;
        const double comp = h * real::kKVDim * 2.0 + real::kKVDim * 128.0;
        const double expert = 3.0 * h * real::kMoeInter;
        const double moe = real::kTopK * expert + real::kSharedExperts * expert;
        const double hc = 24.0 * double(real::kHcMult) * h * 2.0;
        const double per_token = real::kLayers * (attn + moe + hc) + 8.0 * idx + 4.0 * comp;
        const double engram = 2.0 * 3.0 * real::kEngramEmbedPerRank * real::kEngramKvDim;
        const double layer0 = h * q + q * heads * hd + h * real::kKVDim;
        const double head = h * real::kVocab;
        std::printf("  MACs per token: total=%.3fG engram=%.1fM (%.2f%%) layer0-preRoPE=%.1fM (%.2f%%) head=%.1fM\n",
                    per_token / 1e9, engram / 1e6, 100.0 * engram / per_token, layer0 / 1e6,
                    100.0 * layer0 / per_token, head / 1e6);
        std::printf("  engram weight bytes per step per rank: %.1f MB (2 layers x 25600 x 2048 FP8)\n",
                    2.0 * real::kEngramKvDim * real::kEngramEmbedPerRank / 1e6);
        std::printf("  engram NVMe per row: %u block reads of %u B (%u rows x 2 layers)\n",
                    real::kEngramColsPerRank * 2, real::kEngramBlockBytes, real::kEngramColsPerRank);
        std::printf("  engram cache value bytes per row-layer: %u B; probe key: %u B\n",
                    real::kEngramKvDim * 2, real::kEngramCols * 4);
        std::printf("  distinct experts per layer (uniform routing, upper bound):\n");
        for (int M : {1, 2, 4, 8, 16, 32}) {
            const double distinct = real::kExperts * (1.0 - std::pow(1.0 - double(real::kTopK) / real::kExperts, M));
            std::printf("    rows=%-3d distinct=%6.2f per-row=%5.2f\n", M, distinct, distinct / M);
        }
        const double e_bytes = expert * 0.5;   // MXFP4 assumption, stated not measured
        const double m4 = real::kExperts * (1.0 - std::pow(1.0 - double(real::kTopK) / real::kExperts, 4));
        const double m1 = real::kTopK;
        std::printf("  MoE weight bytes per step (MXFP4, uniform bound): M=1 %.2f GB, M=4 %.2f GB\n",
                    m1 * e_bytes * real::kLayers / 1e9, m4 * e_bytes * real::kLayers / 1e9);
        std::printf("  a K=3 proposal rejected at row 1 adds %.2f GB of expert traffic for 1 committed token\n",
                    (m4 - m1) * e_bytes * real::kLayers / 1e9);
        // Per-step bytes: fixed weights read once per step, plus expert traffic that grows
        // with the number of rows. Byte assumptions are stated, not measured.
        const double attn_bytes = real::kLayers * attn * 2.0;              // BF16
        const double head_bytes = head * 2.0;                             // BF16
        const double eng_bytes = 2.0 * 3.0 * real::kEngramKvDim * real::kEngramEmbedPerRank; // FP8
        const double l0_bytes = layer0 * 2.0;
        const double fixed = attn_bytes + head_bytes + eng_bytes;
        const double step1 = fixed + m1 * e_bytes * real::kLayers;
        const double step4 = fixed + m4 * e_bytes * real::kLayers;
        std::printf("  per-step bytes, cluster wide (BF16 attention+head, FP8 engram, MXFP4 experts):\n");
        std::printf("    fixed: attention %.2f GB + head %.2f GB + engram %.2f GB = %.2f GB\n",
                    attn_bytes / 1e9, head_bytes / 1e9, eng_bytes / 1e9, fixed / 1e9);
        std::printf("    M=1 step %.2f GB -> %.2f GB per committed token\n", step1 / 1e9, step1 / 1e9);
        std::printf("    M=4 step %.2f GB -> %.2f GB/token at 1 commit, %.2f GB/token at 4 commits\n",
                    step4 / 1e9, step4 / 1e9, step4 / 4e9);
        std::printf("    break-even commits per 4-row step: %.2f\n", step4 / step1);
        std::printf("    exact-reuse ceiling (engram %.2f GB + layer0 %.2f GB) = %.2f%% of an M=4 step\n",
                    eng_bytes / 1e9, l0_bytes / 1e9, 100.0 * (eng_bytes + l0_bytes) / step4);
        std::printf("    a 4-gram hit rate of 0.31 makes all 4 rows hit in %.2f%% of steps\n",
                    100.0 * std::pow(0.31, 4));
        std::printf("    window-only transitive cone over %u layers: %u tokens\n",
                    real::kLayers, real::kLayers * real::kWindow);
        std::printf("  rows per step vs bytes per token (3x needs <= %.2f GB/token):\n", step1 / 3e9);
        for (int M : {1, 2, 4, 8, 16, 32}) {
            const double distinct = real::kExperts * (1.0 - std::pow(1.0 - double(real::kTopK) / real::kExperts, M));
            const double total = fixed + distinct * e_bytes * real::kLayers;
            std::printf("    rows=%-3d total=%6.2f GB  all-accepted=%5.2f GB/token (%.2fx)  commits for 3x=%.1f\n",
                        M, total / 1e9, total / M / 1e9, step1 / (total / M), total / (step1 / 3.0));
        }
    }

    std::printf("\nchecks=%d failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
