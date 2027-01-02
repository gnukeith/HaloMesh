// D210: MTP one-block depth-3 cache transaction journal (host fixture).
// D196 join order + unshared 1156-B MTP row group + 660-B target row group.
#include "hm_ml5_loader.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hml5;
using Words = std::vector<uint16_t>;

// ---- miniature geometry; attention/index widths stay native ----
constexpr uint32_t D = 64, R = 3, VOCAB = 128;
constexpr uint32_t NH = 32, HD = 256, KV = 1 * HD;      // published n_heads/n_kv_heads/head_dim
constexpr uint32_t NI = 8, ID = 128;                    // published dsa.n_heads/head_dim
constexpr uint32_t NEXP = 8, TOPK = 3, HID = 128, LAT = 96; // Mini MoE from D196 params
constexpr uint32_t LPROMPT = 4, DEPTH = 3;
constexpr float kEps = 1.e-5f, kIdxEps = 1.e-6f, kMaxForget = 0.1f, kScale = 3.16f;
constexpr uint64_t MODEL = 0xD210ull, EPOCH = 7ull;
constexpr uint32_t TGT_LAYER = 5, TGT_GROUP = 5, MTP_LAYER = 0, MTP_GROUP = 6;
constexpr uint8_t DOM_TRUNK = 0, DOM_MTP = 1;
constexpr uint8_t VAR_TRUNK = 1, VAR_MTP = 2;
constexpr uint8_t SRC_ANCHOR = 0, SRC_CHAIN = 1, SRC_TARGET = 2;
constexpr uint32_t BLOCK_TRUNK = 660, BLOCK_MTP = 1156; // shape-bound; validated below

struct Reject : std::runtime_error {
    std::string code;
    Reject(std::string c, const std::string &m) : std::runtime_error(c + ": " + m), code(std::move(c)) {}
};
static void req(bool ok, const std::string &m) { if (!ok) throw std::runtime_error("assert " + m); }
static void need(bool ok, const std::string &code, const std::string &m) {
    if (!ok) throw Reject(code, m);
}

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float freal(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static float expand(uint16_t b) { return freal(uint32_t(b) << 16); }
static uint16_t bf16(float f) {
    need(std::isfinite(f), "E_NONFINITE", "bf16 input");
    uint32_t u = fbits(f);
    uint16_t w = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    need(std::isfinite(expand(w)), "E_BF16_OVF", "bf16 overflow");
    return w;
}
static float f32(float x) { return freal(fbits(x)); }
static float sig64(float x) { return f32(float(1.0 / (1.0 + std::exp(-double(x))))); }

// ---- 128-bit content digest (2 FNV-1a variants) ----
struct H128 {
    uint64_t lo = 0, hi = 0;
    bool operator==(const H128 &o) const { return lo == o.lo && hi == o.hi; }
};
static H128 hash_bytes(const uint8_t *p, size_t n) {
    uint64_t a = 1469598103934665603ull, b = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) {
        a ^= p[i]; a *= 1099511628211ull;
        b ^= uint64_t(p[i]) + 0x9e3779b97f4a7c15ull + (b << 6) + (b >> 2);
    }
    return {a, b};
}
static std::string hx(H128 h) {
    std::ostringstream o; o << std::hex << std::setfill('0') << std::setw(16) << h.hi << std::setw(16) << h.lo;
    return o.str();
}
static H128 hash_words(const Words &w) { return hash_bytes(reinterpret_cast<const uint8_t *>(w.data()), w.size() * 2); }

// ---- exact packed row layouts ----
struct Block { uint8_t code[128]; float scale; };
static_assert(sizeof(Block) == 132, "FP8 block");
struct PackedTrunk { Block k[2], v[2], idx; };
static_assert(sizeof(PackedTrunk) == 660, "target 660-B row");
struct PackedMtp { uint16_t k[256], v[256]; Block idx; };
static_assert(sizeof(PackedMtp) == 1156, "MTP 1156-B row");
static_assert(offsetof(PackedTrunk, v) == 264 && offsetof(PackedTrunk, idx) == 528, "trunk layout");
static_assert(offsetof(PackedMtp, v) == 512 && offsetof(PackedMtp, idx) == 1024, "mtp layout");

static Block encode_block(const uint16_t *x) {
    float peak = 0.f;
    for (uint32_t i = 0; i < ID; ++i) peak = std::max(peak, std::abs(expand(x[i])));
    Block b{};
    b.scale = peak == 0.f ? 1.f : peak / 448.f;
    req(std::isfinite(b.scale) && b.scale > 0.f, "cache scale");
    for (uint32_t i = 0; i < ID; ++i) {
        float a = std::abs(expand(x[i])) / b.scale;
        int e = a < 0.015625f ? 1 : std::ilogb(a) + 7;
        int u = int(std::nearbyint(std::ldexp(a, 10 - e))) + (e - 1) * 8;
        b.code[i] = uint8_t(std::min(u, 126) | ((x[i] >> 8) & 128));
    }
    return b;
}
static float block_at(const Block &b, uint32_t j) {
    int c = b.code[j] & 127;
    float r = std::ldexp(float(c < 8 ? c : 8 + (c & 7)), std::max(1, c >> 3) - 10);
    return (b.code[j] & 128 ? -r : r) * b.scale;
}

// ---- row key / state coord / row ----
struct RowKey {
    uint64_t model = 0, epoch = 0;
    uint32_t session = 0, slot = 0, layer = 0, group = 0, pos = 0, bytes = 0;
    uint8_t domain = 0, variant = 0;
};
static bool operator==(const RowKey &a, const RowKey &b) {
    return a.model == b.model && a.epoch == b.epoch && a.session == b.session && a.slot == b.slot &&
           a.layer == b.layer && a.group == b.group && a.pos == b.pos && a.bytes == b.bytes &&
           a.domain == b.domain && a.variant == b.variant;
}
static std::string key_mismatch(const RowKey &a, const RowKey &b) {
    if (a.model != b.model) return "model";
    if (a.epoch != b.epoch) return "epoch";
    if (a.session != b.session) return "session";
    if (a.slot != b.slot) return "slot";
    if (a.domain != b.domain) return "domain";
    if (a.layer != b.layer) return "layer";
    if (a.group != b.group) return "group";
    if (a.pos != b.pos) return "pos";
    if (a.variant != b.variant) return "variant";
    if (a.bytes != b.bytes) return "bytes";
    return "same";
}
struct StateCoord {
    uint32_t token = 0;
    uint8_t source = 0;
    Words hidden;      // exact D bf16 input state
    H128 prev{};       // digest of previous committed row in same group
};
struct Row {
    RowKey key;
    StateCoord coord;
    std::vector<uint8_t> bytes;
    H128 digest{};
    uint32_t rec = 0;
};
static bool coord_equal(const StateCoord &a, const StateCoord &b, std::string *why = nullptr) {
    auto fail = [&](const std::string &w) { if (why) *why = w; return false; };
    if (a.token != b.token) return fail("token");
    if (a.source != b.source) return fail("hidden_source");
    if (a.hidden != b.hidden) return fail("hidden_words");
    if (!(a.prev == b.prev)) return fail("prev_digest");
    return true;
}
static bool row_equal(const Row &a, const Row &b) {
    return a.key == b.key && coord_equal(a.coord, b.coord) && a.bytes == b.bytes && a.digest == b.digest;
}

// Validate lookup/reuse: any key/coord/bytes difference rejects.
static void validate_reuse(const Row &actual, const RowKey &qk, const StateCoord &qc,
                           const std::vector<uint8_t> *qbytes) {
    need(actual.key == qk, "E_KEY_" + key_mismatch(actual.key, qk), "key coordinate mismatch");
    std::string w;
    const bool ce = coord_equal(actual.coord, qc, &w);
    need(ce, "E_STATE_" + w, "state coordinate mismatch");
    need(qbytes == nullptr || *qbytes == actual.bytes, "E_BYTES_DIFF", "row bytes differ");
    need(actual.digest == hash_bytes(actual.bytes.data(), actual.bytes.size()), "E_DIGEST", "row digest stale");
}

// ---- loader fetch helpers ----
struct Matrix { uint32_t rows = 0, cols = 0; Words w; };
static Words raw_words(const std::vector<uint8_t> &raw) {
    req(raw.size() % 2 == 0, "word parity");
    Words w(raw.size() / 2);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint16_t(raw[2 * i] | (raw[2 * i + 1] << 8));
    return w;
}
static Words fetch_rep_bf16(const Loader &l, const std::string &name, uint32_t n) {
    int id = l.find_tensor(name); req(id >= 0, "missing " + name);
    Words first; bool have = false; unsigned cnt = 0;
    for (size_t si = 0; si < l.spans.size(); ++si) {
        const Span &s = l.spans[si];
        if (s.tensor != uint32_t(id)) continue;
        req((s.flags & SP_REPLICATED) && s.dtype == DT_BF16 && s.ndim == 1 && s.lshape[0] == n &&
            s.start[0] == 0 && s.total_bytes == uint64_t(n) * 2, "rep vec " + name);
        std::vector<uint8_t> raw(s.total_bytes); uint64_t got = 0;
        req(l.fetch(uint32_t(si), raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), "fetch " + name);
        Words w = raw_words(raw);
        if (!have) { first = w; have = true; } else req(w == first, "replica " + name);
        ++cnt;
    }
    req(have && cnt == 3, "3 replicas " + name);
    return first;
}
static std::vector<float> fetch_rep_f32(const Loader &l, const std::string &name, uint32_t n) {
    int id = l.find_tensor(name); req(id >= 0, "missing " + name);
    std::vector<float> first; bool have = false; unsigned cnt = 0;
    for (size_t si = 0; si < l.spans.size(); ++si) {
        const Span &s = l.spans[si];
        if (s.tensor != uint32_t(id)) continue;
        req((s.flags & SP_REPLICATED) && s.dtype == DT_F32 && s.ndim == 1 && s.lshape[0] == n &&
            s.start[0] == 0 && s.total_bytes == uint64_t(n) * 4, "rep f32 " + name);
        std::vector<uint8_t> raw(s.total_bytes); uint64_t got = 0;
        req(l.fetch(uint32_t(si), raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), "fetch " + name);
        std::vector<float> w(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t u = uint32_t(raw[4 * i]) | (uint32_t(raw[4 * i + 1]) << 8) |
                         (uint32_t(raw[4 * i + 2]) << 16) | (uint32_t(raw[4 * i + 3]) << 24);
            w[i] = freal(u);
        }
        if (!have) { first = w; have = true; } else req(w == first, "f32 replica " + name);
        ++cnt;
    }
    req(have && cnt == 3, "3 f32 replicas " + name);
    return first;
}
static Matrix fetch_matrix(const Loader &l, const std::string &name, uint32_t rows, uint32_t cols) {
    int id = l.find_tensor(name); req(id >= 0, "missing matrix " + name);
    Matrix m; m.rows = rows; m.cols = cols; m.w.assign(size_t(rows) * cols, 0);
    std::vector<size_t> v;
    for (size_t si = 0; si < l.spans.size(); ++si) if (l.spans[si].tensor == uint32_t(id)) v.push_back(si);
    req(v.size() == 3, "3 spans " + name);
    if (l.spans[v[0]].flags & SP_REPLICATED) {
        Words first; bool have = false;
        for (size_t si : v) {
            const Span &s = l.spans[si];
            req(s.dtype == DT_BF16 && s.ndim == 2 && s.lshape[0] == rows && s.lshape[1] == cols &&
                s.start[0] == 0 && s.start[1] == 0 && s.run_count == 1 &&
                s.total_bytes == uint64_t(rows) * cols * 2, "rep mat " + name);
            std::vector<uint8_t> raw(s.total_bytes); uint64_t got = 0;
            req(l.fetch(uint32_t(si), raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), "fetch " + name);
            Words w = raw_words(raw);
            if (!have) { first = w; have = true; } else req(w == first, "replica mat " + name);
        }
        m.w = first; return m;
    }
    uint32_t cursor = 0, er = 0;
    for (size_t si : v) {
        const Span &s = l.spans[si];
        req(s.rank == er && s.dtype == DT_BF16 && s.ndim == 2 && s.lshape[1] == cols &&
            s.start[1] == 0 && s.start[0] == cursor && s.run_count == 1 &&
            s.total_bytes == uint64_t(s.lshape[0]) * cols * 2, "row split " + name);
        std::vector<uint8_t> raw(s.total_bytes); uint64_t got = 0;
        req(l.fetch(uint32_t(si), raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), "fetch " + name);
        Words w = raw_words(raw);
        std::copy(w.begin(), w.end(), m.w.begin() + size_t(cursor) * cols);
        cursor += s.lshape[0]; ++er;
    }
    req(cursor == rows && er == 3, "row tiling " + name);
    return m;
}
struct ColMat { uint32_t col0 = 0, cols = 0, rows = 0; Words w; };
static std::vector<ColMat> fetch_col_blocks(const Loader &l, const std::string &name, uint32_t rows, uint32_t total_cols) {
    int id = l.find_tensor(name); req(id >= 0, "missing colmat " + name);
    std::vector<ColMat> out;
    uint32_t cursor = 0, er = 0;
    for (size_t si = 0; si < l.spans.size(); ++si) {
        const Span &s = l.spans[si];
        if (s.tensor != uint32_t(id)) continue;
        req(s.rank == er && s.dtype == DT_BF16 && s.ndim == 2 && s.lshape[0] == rows &&
            s.start[0] == 0 && s.run_count == rows && s.start[1] == cursor &&
            s.run_bytes == uint64_t(s.lshape[1]) * 2 && s.total_bytes == uint64_t(rows) * s.lshape[1] * 2,
            "col split " + name);
        std::vector<uint8_t> raw(s.total_bytes); uint64_t got = 0;
        req(l.fetch(uint32_t(si), raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), "fetch " + name);
        ColMat b; b.col0 = cursor; b.cols = s.lshape[1]; b.rows = rows; b.w = raw_words(raw);
        cursor += b.cols; out.push_back(std::move(b)); ++er;
    }
    req(er == 3 && cursor == total_cols && out.size() == 3, "col tiling " + name);
    return out;
}
static std::vector<uint8_t> fetch_expert_raw(const Loader &l, const std::string &name, uint32_t r, uint32_t c,
                                             uint32_t &owner) {
    int id = l.find_tensor(name); req(id >= 0, "missing expert " + name);
    std::vector<size_t> v;
    for (size_t si = 0; si < l.spans.size(); ++si) if (l.spans[si].tensor == uint32_t(id)) v.push_back(si);
    req(v.size() == 1, "one expert span " + name);
    const Span &s = l.spans[v[0]];
    req(s.dtype == DT_U8 && s.ndim == 2 && s.lshape[0] == r && s.lshape[1] == c && s.start[0] == 0 &&
        s.start[1] == 0 && s.total_bytes == uint64_t(r) * c, "expert geom " + name);
    owner = s.rank;
    std::vector<uint8_t> raw(s.total_bytes); uint64_t got = 0;
    req(l.fetch(uint32_t(v[0]), raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), "fetch " + name);
    return raw;
}

// ---- weights ----
struct ExpertRec { std::vector<uint8_t> w1, s1, w2, s2; };
struct BlockWeights {
    Words attn_norm, ffn_norm;
    Words wq, wk, wv;
    std::vector<ColMat> wo;
    Words iq, ik, iw, kw, kb, qw, qb;
    Words gate; std::vector<float> rbias;
    Words lup, lnorm; std::vector<ColMat> ldown;
    Words sh_w1; std::vector<ColMat> sh_w2;
    std::vector<ExpertRec> experts;
};
static BlockWeights load_block(const Loader &l, const std::string &pre) {
    BlockWeights b;
    b.attn_norm = fetch_rep_bf16(l, pre + "attention_norm.weight", D);
    b.ffn_norm = fetch_rep_bf16(l, pre + "ffn_norm.weight", D);
    b.wq = fetch_matrix(l, pre + "attention.wq.weight", NH * HD, D).w;
    b.wk = fetch_matrix(l, pre + "attention.wk.weight", KV, D).w;
    b.wv = fetch_matrix(l, pre + "attention.wv.weight", KV, D).w;
    b.wo = fetch_col_blocks(l, pre + "attention.wo.weight", D, NH * HD);
    b.iq = fetch_matrix(l, pre + "attention.indexer.wq_b.weight", NI * ID, D).w;
    b.ik = fetch_matrix(l, pre + "attention.indexer.wk.weight", ID, D).w;
    b.iw = fetch_matrix(l, pre + "attention.indexer.weights_proj.weight", NI, D).w;
    b.kw = fetch_rep_bf16(l, pre + "attention.indexer.k_norm.weight", ID);
    b.kb = fetch_rep_bf16(l, pre + "attention.indexer.k_norm.bias", ID);
    b.qw = fetch_rep_bf16(l, pre + "attention.indexer.q_input_norm.weight", D);
    b.qb = fetch_rep_bf16(l, pre + "attention.indexer.q_input_norm.bias", D);
    b.gate = fetch_matrix(l, pre + "gate.weight", NEXP, D).w;
    b.rbias = fetch_rep_f32(l, pre + "router_biases", NEXP);
    b.lup = fetch_matrix(l, pre + "routed_expert_up_proj.weight", D, LAT).w;
    b.ldown = fetch_col_blocks(l, pre + "routed_expert_down_proj.weight", LAT, D);
    b.lnorm = fetch_rep_bf16(l, pre + "routed_expert_norm.weight", LAT);
    b.sh_w1 = fetch_matrix(l, pre + "shared_experts.w1.weight", HID, D).w;
    b.sh_w2 = fetch_col_blocks(l, pre + "shared_experts.w2.weight", D, HID);
    for (uint32_t e = 0; e < NEXP; ++e) {
        std::string E = pre + "experts." + std::to_string(e) + ".";
        uint32_t o1 = 0, o2 = 0, o3 = 0, o4 = 0;
        ExpertRec r;
        r.w1 = fetch_expert_raw(l, E + "w1.weight", HID, LAT / 2, o1);
        r.s1 = fetch_expert_raw(l, E + "w1.weight_scale", HID, LAT / 32, o2);
        r.w2 = fetch_expert_raw(l, E + "w2.weight", LAT, HID / 2, o3);
        r.s2 = fetch_expert_raw(l, E + "w2.weight_scale", LAT, HID / 32, o4);
        req(o1 == o2 && o3 == o4, "expert pair owner " + E);
        b.experts.push_back(std::move(r));
    }
    return b;
}
struct Model {
    BlockWeights mtp, t5;
    Words embed, head, mtp_lin, norm_w, mtp_ne, mtp_nh, mtp_head_norm;
    Words t5_aread, t5_awrite, t5_aret, t5_fread, t5_fwrite, t5_fret, t5_readout;
    Words t5_shortcut_read, t5_shortcut_norm;
    explicit Model(const Loader &l) {
        mtp = load_block(l, "mtp_layers.0.");
        t5 = load_block(l, "layers.5.");
        embed = fetch_matrix(l, "tok_embeddings.weight", VOCAB, D).w;
        head = fetch_matrix(l, "output.weight", VOCAB, D).w;
        mtp_lin = fetch_matrix(l, "mtp_linear.weight", D, 2 * D).w;
        norm_w = fetch_rep_bf16(l, "norm.weight", D);
        mtp_ne = fetch_rep_bf16(l, "mtp_norm_e.weight", D);
        mtp_nh = fetch_rep_bf16(l, "mtp_norm_h.weight", D);
        mtp_head_norm = fetch_rep_bf16(l, "mtp_norm.weight", D);
        t5_aread = fetch_rep_bf16(l, "layers.5.attention_connection.reader.read_logit", R);
        t5_awrite = fetch_rep_bf16(l, "layers.5.attention_connection.writer.write_logit", R);
        t5_aret = fetch_rep_bf16(l, "layers.5.attention_connection.writer.discount.retention_logit", R);
        t5_fread = fetch_rep_bf16(l, "layers.5.ffn_connection.reader.read_logit", R);
        t5_fwrite = fetch_rep_bf16(l, "layers.5.ffn_connection.writer.write_logit", R);
        t5_fret = fetch_rep_bf16(l, "layers.5.ffn_connection.writer.discount.retention_logit", R);
        t5_readout = fetch_rep_bf16(l, "wide_residual_readout.read_logit", R);
        t5_shortcut_read = fetch_rep_bf16(l, "layers.5.shortcut_moe_reader.read_logit", R);
        t5_shortcut_norm = fetch_rep_bf16(l, "layers.5.shortcut_moe_pre_norm.weight", D);
    }
};

// ---- numeric primitives (explicit rounding, no FMA due flags) ----
static Words rmsnorm(const Words &x, const Words &w, float eps) {
    req(x.size() == w.size(), "rmsnorm size");
    float v = 0.f;
    for (size_t j = 0; j < x.size(); ++j) { float z = expand(x[j]); v += z * z; }
    v /= float(x.size());
    float r = float(1.0 / std::sqrt(double(v) + double(eps)));
    Words y(x.size());
    for (size_t j = 0; j < x.size(); ++j) y[j] = bf16(float(expand(x[j]) * r) * expand(w[j]));
    return y;
}
static Words affine_norm(const Words &x, const Words &w, const Words &b) {
    req(x.size() == w.size() && x.size() == b.size(), "affine size");
    float avg = 0.f;
    for (uint16_t a : x) avg += expand(a);
    avg /= float(x.size());
    float var = 0.f;
    for (uint16_t a : x) { float d = expand(a) - avg; var += d * d; }
    float inv = float(1.0 / std::sqrt(double(var / float(x.size())) + double(kIdxEps)));
    Words y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = bf16((expand(x[i]) - avg) * inv * expand(w[i]) + expand(b[i]));
    return y;
}
static Words read_norm(const Words &streams, const Words &logits, const Words &normw) {
    req(streams.size() == R * D && logits.size() == R && normw.size() == D, "read_norm geom");
    float factor[R];
    for (uint32_t s = 0; s < R; ++s) factor[s] = expand(bf16(sig64(expand(logits[s]))));
    Words mix(D);
    for (uint32_t j = 0; j < D; ++j) {
        float acc = 0.f;
        for (uint32_t s = 0; s < R; ++s) acc += factor[s] * expand(streams[s * D + j]);
        mix[j] = bf16(acc);
    }
    float v = 0.f;
    for (uint32_t j = 0; j < D; ++j) { float z = expand(mix[j]); v += z * z; }
    v /= float(D);
    float r = float(1.0 / std::sqrt(double(v) + double(kEps)));
    Words out(D);
    for (uint32_t j = 0; j < D; ++j) out[j] = bf16(float(expand(mix[j]) * r) * expand(normw[j]));
    return out;
}
static void write_streams(Words &streams, const Words &update, const Words &wlogit, const Words &rlogit) {
    req(streams.size() == R * D && update.size() == D && wlogit.size() == R && rlogit.size() == R, "write geom");
    float wf[R], rf[R];
    for (uint32_t s = 0; s < R; ++s) {
        wf[s] = expand(bf16(float(2.0) * sig64(expand(wlogit[s]))));
        float keep = float(1.0 - double(kMaxForget) * double(sig64(-expand(rlogit[s]))));
        rf[s] = expand(bf16(keep));
    }
    for (uint32_t s = 0; s < R; ++s)
        for (uint32_t j = 0; j < D; ++j)
            streams[s * D + j] = bf16(float(rf[s] * expand(streams[s * D + j])) +
                                       float(wf[s] * expand(update[j])));
}
static Words add_bf16(const Words &a, const Words &b) {
    req(a.size() == b.size(), "add size");
    Words y(a.size());
    for (size_t i = 0; i < a.size(); ++i) y[i] = bf16(expand(a[i]) + expand(b[i]));
    return y;
}
static Words matvec(const Words &w, uint32_t rows, uint32_t cols, const Words &x) {
    req(w.size() == size_t(rows) * cols && x.size() == cols, "matvec geom");
    Words y(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        float acc = 0.f;
        for (uint32_t k = 0; k < cols; ++k) acc += expand(w[size_t(i) * cols + k]) * expand(x[k]);
        y[i] = bf16(acc);
    }
    return y;
}
static Words project_cols(const std::vector<ColMat> &blocks, const Words &x) {
    req(!blocks.empty(), "col blocks empty");
    uint32_t rows = blocks[0].rows, total = 0;
    for (const auto &b : blocks) {
        req(b.rows == rows, "col rows");
        total += b.cols;
    }
    req(total == x.size(), "col input width");
    Words y(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        float total_acc = 0.f;
        for (const auto &b : blocks) {
            float part = 0.f;
            for (uint32_t c = 0; c < b.cols; ++c)
                part += expand(b.w[size_t(i) * b.cols + c]) * expand(x[b.col0 + c]);
            total_acc += part;
        }
        y[i] = bf16(total_acc);
    }
    return y;
}
static uint32_t argmax_head(const Words &head, const Words &x) {
    uint32_t best = 0; float bestv = -INFINITY;
    for (uint32_t v = 0; v < VOCAB; ++v) {
        float acc = 0.f;
        for (uint32_t j = 0; j < D; ++j)
            acc += expand(head[size_t(v) * D + j]) * expand(x[j]);
        req(std::isfinite(acc), "nonfinite logit");
        if (acc > bestv) { bestv = acc; best = v; }
    }
    return best;
}

// ---- MXFP4 routed expert + shared path (explicit assumed decode) ----
static constexpr float E2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
static float mxfp4_val(const std::vector<uint8_t> &w, const std::vector<uint8_t> &sc,
                       uint32_t row, uint32_t k, uint32_t cols) {
    uint8_t byte = w[size_t(row) * (cols / 2) + (k >> 1)];
    uint8_t nib = (k & 1u) ? uint8_t(byte >> 4) : uint8_t(byte & 15u);
    float v = E2M1[nib & 7u] * ((nib & 8u) ? -1.f : 1.f);
    uint8_t se = sc[size_t(row) * (cols / 32) + (k >> 5)];
    need(se < 255, "E_SCALE_255", "expert E8M0 255");
    return v * std::ldexp(1.0f, int(se) - 127);
}
static Words moe_ffn(const BlockWeights &bw, const Words &x_ffn, const Words &down_in,
                     uint64_t &calls) {
    req(x_ffn.size() == D && down_in.size() == D && bw.gate.size() == size_t(NEXP) * D, "moe in");
    // gate
    std::array<float, NEXP> g{};
    for (uint32_t e = 0; e < NEXP; ++e) {
        float acc = 0.f;
        for (uint32_t k = 0; k < D; ++k) acc += expand(bw.gate[size_t(e) * D + k]) * expand(x_ffn[k]);
        float logit = acc + bw.rbias[e];
        g[e] = sig64(logit);
    }
    std::vector<uint32_t> ids(NEXP);
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t c) {
        if (g[a] != g[c]) return g[a] > g[c];
        return a < c;
    });
    ids.resize(TOPK);
    std::sort(ids.begin(), ids.end());
    float dens = 0.f;
    for (uint32_t id : ids) dens += g[id];
    need(dens > 0.f, "E_ROUTER", "zero routed mass");
    // latent down_proj input -> routed norm
    Words lat = project_cols(bw.ldown, down_in);
    lat = rmsnorm(lat, bw.lnorm, kEps);
    // selected experts
    std::vector<float> racc(D, 0.f);
    for (uint32_t eid : ids) {
        const auto &ex = bw.experts[eid];
        std::vector<float> h(HID);
        for (uint32_t i = 0; i < HID; ++i) {
            float acc = 0.f;
            for (uint32_t k = 0; k < LAT; ++k)
                acc += mxfp4_val(ex.w1, ex.s1, i, k, LAT) * expand(lat[k]);
            float act = std::min(std::max(acc, 0.f), 16.f);
            h[i] = act * act;
        }
        float rw = (g[eid] / dens) * kScale;
        for (uint32_t j = 0; j < D; ++j) {
            float acc = 0.f;
            for (uint32_t k = 0; k < HID; ++k)
                acc += mxfp4_val(ex.w2, ex.s2, j, k, HID) * h[k];
            racc[j] += rw * expand(bf16(acc));
        }
    }
    Words routed(D);
    for (uint32_t j = 0; j < D; ++j) routed[j] = bf16(racc[j]);
    // shared clamped squared-relu
    Words hsh = matvec(bw.sh_w1, HID, D, x_ffn);
    Words act(HID);
    for (uint32_t i = 0; i < HID; ++i) {
        float z = std::min(std::max(expand(hsh[i]), 0.f), 16.f);
        act[i] = bf16(z * z);
    }
    Words shared = project_cols(bw.sh_w2, act);
    ++calls;
    return add_bf16(routed, shared);
}

// ---- DSA sparse attention over own row group ----
struct DsaOut { std::vector<uint8_t> row; Words attn; };
static void decode_kv(const std::vector<uint8_t> &bytes, uint8_t variant, std::vector<float> &k,
                      std::vector<float> &v, Block &idx) {
    if (variant == VAR_TRUNK) {
        req(bytes.size() == BLOCK_TRUNK, "trunk row len");
        PackedTrunk pr; std::memcpy(&pr, bytes.data(), sizeof pr);
        k.resize(KV); v.resize(KV);
        for (uint32_t j = 0; j < KV; ++j) {
            k[j] = block_at(pr.k[j / ID], j % ID);
            v[j] = block_at(pr.v[j / ID], j % ID);
        }
        idx = pr.idx;
    } else {
        req(bytes.size() == BLOCK_MTP, "mtp row len");
        PackedMtp pm; std::memcpy(&pm, bytes.data(), sizeof pm);
        k.resize(KV); v.resize(KV);
        for (uint32_t j = 0; j < KV; ++j) { k[j] = expand(pm.k[j]); v[j] = expand(pm.v[j]); }
        idx = pm.idx;
    }
}
static DsaOut dsa_forward(const BlockWeights &bw, const Words &x, uint8_t variant,
                          const std::vector<Row> &hist, uint32_t pos) {
    req(x.size() == D, "dsa x");
    Words q = matvec(bw.wq, NH * HD, D, x);
    Words k = matvec(bw.wk, KV, D, x);
    Words v = matvec(bw.wv, KV, D, x);
    Words xq = affine_norm(x, bw.qw, bw.qb);
    Words iq = matvec(bw.iq, NI * ID, D, xq);
    Words ik = affine_norm(matvec(bw.ik, ID, D, x), bw.kw, bw.kb);
    Words wi = matvec(bw.iw, NI, D, x);
    std::vector<uint8_t> rowbytes;
    if (variant == VAR_TRUNK) {
        req(k.size() == KV && v.size() == KV, "trunk kv");
        PackedTrunk pr{};
        pr.k[0] = encode_block(k.data()); pr.k[1] = encode_block(k.data() + ID);
        pr.v[0] = encode_block(v.data()); pr.v[1] = encode_block(v.data() + ID);
        pr.idx = encode_block(ik.data());
        rowbytes.resize(sizeof pr); std::memcpy(rowbytes.data(), &pr, sizeof pr);
    } else {
        PackedMtp pm{};
        for (uint32_t j = 0; j < KV; ++j) { pm.k[j] = k[j]; pm.v[j] = v[j]; }
        pm.idx = encode_block(ik.data());
        rowbytes.resize(sizeof pm); std::memcpy(rowbytes.data(), &pm, sizeof pm);
    }
    // all rows = history + self (chronological)
    uint32_t n = uint32_t(hist.size()) + 1;
    std::vector<std::vector<float>> kd(n), vd(n);
    std::vector<Block> idx(n);
    std::vector<uint32_t> rpos(n);
    for (uint32_t i = 0; i < hist.size(); ++i) {
        decode_kv(hist[i].bytes, variant, kd[i], vd[i], idx[i]);
        rpos[i] = hist[i].key.pos;
    }
    decode_kv(rowbytes, variant, kd[n - 1], vd[n - 1], idx[n - 1]);
    rpos[n - 1] = pos;
    std::vector<Block> qblocks(NI);
    for (uint32_t h = 0; h < NI; ++h) qblocks[h] = encode_block(iq.data() + h * ID);
    std::vector<float> scores(n, 0.f);
    for (uint32_t h = 0; h < NI; ++h) {
        float w = expand(wi[h]) * (1.f / 32.f);
        for (uint32_t i = 0; i < n; ++i) {
            float dot = 0.f;
            for (uint32_t d = 0; d < ID; ++d) dot += block_at(qblocks[h], d) * block_at(idx[i], d);
            scores[i] += std::max(0.f, dot) * w;
        }
    }
    for (float s : scores) need(std::isfinite(s), "E_SCORE", "index score nonfinite");
    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t c) {
        if (scores[a] != scores[c]) return scores[a] > scores[c];
        return rpos[a] < rpos[c];
    });
    if (ids.size() > 2048) ids.resize(2048);
    std::sort(ids.begin(), ids.end());
    Words heads(NH * HD);
    for (uint32_t h = 0; h < NH; ++h) {
        std::vector<float> logits(ids.size());
        float peak = -INFINITY;
        for (size_t b = 0; b < ids.size(); ++b) {
            uint32_t r = ids[b];
            float dot = 0.f;
            for (uint32_t d = 0; d < KV; ++d)
                dot += expand(q[h * HD + d]) * kd[r][d];
            logits[b] = dot * (1.f / 16.f);
            peak = std::max(peak, logits[b]);
        }
        float sum = 0.f;
        for (float &z : logits) { z = float(std::exp(double(z - peak))); sum += z; }
        for (uint32_t d = 0; d < KV; ++d) {
            float val = 0.f;
            for (size_t b = 0; b < ids.size(); ++b)
                val += (logits[b] / sum) * vd[ids[b]][d];
            heads[h * HD + d] = bf16(val);
        }
    }
    Words attn = project_cols(bw.wo, heads);
    return {std::move(rowbytes), std::move(attn)};
}

// ---- target / MTP steps ----
struct TargetOut { Row row; Words h; uint32_t pred; };
static TargetOut target_step(const Model &M, const std::vector<Row> &hist, uint32_t session,
                             uint32_t slot, uint32_t token, uint32_t pos) {
    req(token < VOCAB, "target token");
    Words tokemb(M.embed.begin() + size_t(token) * D, M.embed.begin() + size_t(token + 1) * D);
    Words streams(R * D);
    for (uint32_t s = 0; s < R; ++s) std::copy(tokemb.begin(), tokemb.end(), streams.begin() + s * D);
    Words pre_streams = streams;
    Words x = read_norm(streams, M.t5_aread, M.t5.attn_norm);
    DsaOut d = dsa_forward(M.t5, x, VAR_TRUNK, hist, pos);
    write_streams(streams, d.attn, M.t5_awrite, M.t5_aret);
    Words ffn = read_norm(streams, M.t5_fread, M.t5.ffn_norm);
    Words shortcut = read_norm(pre_streams, M.t5_shortcut_read, M.t5_shortcut_norm);
    uint64_t calls = 0;
    Words u = moe_ffn(M.t5, ffn, shortcut, calls);
    write_streams(streams, u, M.t5_fwrite, M.t5_fret);
    Words h = read_norm(streams, M.t5_readout, M.norm_w);
    uint32_t pred = argmax_head(M.head, h);
    Row r;
    r.key = {MODEL, EPOCH, session, slot, TGT_LAYER, TGT_GROUP, pos, BLOCK_TRUNK, DOM_TRUNK, VAR_TRUNK};
    r.coord.token = token;
    r.coord.source = SRC_TARGET;
    r.coord.hidden = x;
    r.coord.prev = hist.empty() ? H128{} : hist.back().digest;
    r.bytes = std::move(d.row);
    r.digest = hash_bytes(r.bytes.data(), r.bytes.size());
    return {std::move(r), std::move(h), pred};
}

struct Cfg {
    bool prev_hidden_post_norm = false; // default pre-mtp_norm block output
    int moe_down_src = 0;               // 0 ffn_norm input, 1 pre-attn y
    bool mtp_enabled = true;            // explicit availability input, never inferred
};
struct MtpOut { Row row; Words next_hidden; uint32_t draft; };
static MtpOut mtp_block(const Model &M, const Cfg &cfg, const std::vector<Row> &hist,
                        uint32_t session, uint32_t slot, uint32_t pos, uint32_t token,
                        const Words &h_in, uint8_t hsrc) {
    req(token < VOCAB && h_in.size() == D, "mtp in");
    Words e(M.embed.begin() + size_t(token) * D, M.embed.begin() + size_t(token + 1) * D);
    Words ne = rmsnorm(e, M.mtp_ne, kEps);
    Words nh = rmsnorm(h_in, M.mtp_nh, kEps);
    Words z(2 * D);
    std::copy(ne.begin(), ne.end(), z.begin());
    std::copy(nh.begin(), nh.end(), z.begin() + D);
    Words y = matvec(M.mtp_lin, D, 2 * D, z);
    Words xatt = rmsnorm(y, M.mtp.attn_norm, kEps);
    DsaOut d = dsa_forward(M.mtp, xatt, VAR_MTP, hist, pos);
    Words r1 = add_bf16(y, d.attn);
    Words xffn = rmsnorm(r1, M.mtp.ffn_norm, kEps);
    const Words &down = cfg.moe_down_src == 0 ? xffn : y;
    uint64_t calls = 0;
    Words u = moe_ffn(M.mtp, xffn, down, calls);
    Words hblock = add_bf16(r1, u);
    Words headx = rmsnorm(hblock, M.mtp_head_norm, kEps);
    uint32_t draft = argmax_head(M.head, headx);
    Row r;
    r.key = {MODEL, EPOCH, session, slot, MTP_LAYER, MTP_GROUP, pos, BLOCK_MTP, DOM_MTP, VAR_MTP};
    r.coord.token = token;
    r.coord.source = hsrc;
    r.coord.hidden = h_in;
    r.coord.prev = hist.empty() ? H128{} : hist.back().digest;
    r.bytes = std::move(d.row);
    r.digest = hash_bytes(r.bytes.data(), r.bytes.size());
    return {std::move(r), cfg.prev_hidden_post_norm ? headx : hblock, draft};
}

// ---- journal ----
struct Journal {
    std::ofstream txt, bin;
    uint32_t pool = 0;
    Journal() : txt("journal.txt"), bin("rows.bin", std::ios::binary) {
        req(bool(txt) && bool(bin), "journal open");
    }
    void line(const std::string &s) { txt << s << "\n"; }
    uint32_t add_row(Row &r, const std::string &tag) {
        req(!r.bytes.empty(), "empty row");
        uint32_t len = uint32_t(r.bytes.size());
        char b[4] = {char(len), char(len >> 8), char(len >> 16), char(len >> 24)};
        bin.write(b, 4); bin.write(reinterpret_cast<const char *>(r.bytes.data()), len);
        r.rec = pool++;
        if (!(r.digest == hash_bytes(r.bytes.data(), r.bytes.size())))
            r.digest = hash_bytes(r.bytes.data(), r.bytes.size());
        std::ostringstream o;
        o << "ROW rec=" << r.rec << " len=" << len << " domain=" << int(r.key.domain)
          << " layer=" << r.key.layer << " group=" << r.key.group << " session=" << r.key.session
          << " slot=" << r.key.slot << " pos=" << r.key.pos << " variant=" << int(r.key.variant)
          << " token=" << r.coord.token << " src=" << int(r.coord.source)
          << " hdigest=" << hx(hash_words(r.coord.hidden))
          << " prev=" << hx(r.coord.prev) << " digest=" << hx(r.digest) << " tag=" << tag;
        line(o.str());
        return r.rec;
    }
};

// ---- session / transaction state ----
static uint64_t g_call_seq = 0;
struct Session {
    uint32_t id = 0, slot = 0, eos = 0;
    uint64_t gen = 1;
    bool stopped = false, in_flight = false;
    uint64_t inflight_call = 0;
    std::vector<uint32_t> prompt, target_tokens, emitted;
    std::vector<Row> tgt_rows, mtp_rows;
    Words tgt_h;
    uint32_t pending = 0;
    uint64_t call_seq = 0;
};
struct Txn {
    uint64_t call = 0, base_gen = 0;
    uint32_t session = 0, want = 0;
    std::string policy;
    uint32_t s = 0, base_tgt_len = 0, base_mtp_len = 0, base_pending = 0;
    std::vector<Row> staged_mtp;
    std::vector<Words> staged_next;
    std::array<uint32_t, 3> proposals{}, heads{};
    bool open = false;
};
static void require_session_live(const Session &st) {
    need(!st.stopped, "E_EOS_STOPPED", "session terminal EOS");
}

static uint32_t emit_row(Journal &J, Row &r, const std::string &tag) { return J.add_row(r, tag); }

// target probe / verify helpers (fresh rows, not pooled unless caller does)
struct TargetChain {
    std::vector<Row> rows; // 4 staged rows
    std::array<Words, 4> hs;
    std::array<uint32_t, 4> preds{};
};
// target chain at explicit base pos
// Use session id field temporarily as base pos? Better explicit param.
static TargetChain target_chain_at(const Model &M, const Session &st, uint32_t s,
                                   const std::array<uint32_t, 3> &prop) {
    TargetChain c;
    std::vector<Row> hist = st.tgt_rows;
    for (uint32_t i = 0; i < 4; ++i) {
        uint32_t tok = i == 0 ? st.pending : prop[i - 1];
        TargetOut o = target_step(M, hist, st.id, st.slot, tok, s + i);
        hist.push_back(o.row);
        c.rows.push_back(std::move(o.row));
        c.hs[i] = std::move(o.h);
        c.preds[i] = o.pred;
    }
    return c;
}

static void prefill(Session &st, const Model &M, const Cfg &cfg, Journal &J, const std::vector<uint32_t> &prompt) {
    st.prompt = prompt; st.target_tokens = prompt;
    std::vector<Words> hhist;
    for (uint32_t p = 0; p < prompt.size(); ++p) {
        TargetOut o = target_step(M, st.tgt_rows, st.id, st.slot, prompt[p], p);
        emit_row(J, o.row, "prefill_tgt");
        hhist.push_back(o.h);
        st.tgt_rows.push_back(std::move(o.row));
        if (p + 1 == prompt.size()) st.pending = o.pred;
    }
    st.tgt_h = hhist.back();
    st.emitted.push_back(st.pending);
    st.stopped = (st.pending == st.eos);
    for (uint32_t p = 1; p < prompt.size(); ++p) {
        MtpOut m = mtp_block(M, cfg, st.mtp_rows, st.id, st.slot, p, prompt[p], hhist[p - 1], SRC_ANCHOR);
        emit_row(J, m.row, "prefill_mtp");
        st.mtp_rows.push_back(std::move(m.row));
    }
    std::ostringstream o;
    o << "PREFILL session=" << st.id << " slot=" << st.slot << " prompt=";
    for (size_t i = 0; i < prompt.size(); ++i) o << (i ? "," : "") << prompt[i];
    o << " pending=" << st.pending << " emitted=" << st.pending
      << " tgt_len=" << st.tgt_rows.size() << " mtp_len=" << st.mtp_rows.size()
      << " stopped=" << int(st.stopped) << " eos=" << st.eos
      << " tgt_bytes=" << st.tgt_rows.size() * BLOCK_TRUNK
      << " mtp_bytes=" << st.mtp_rows.size() * BLOCK_MTP;
    J.line(o.str());
    need(st.mtp_rows.size() + 1 == st.tgt_rows.size(), "E_INVARIANT", "prefill mtp_len=tgt_len-1");
}

static Txn begin_draft(Session &st, const Model &M, const Cfg &cfg, Journal &J,
                       uint32_t want, uint64_t seq_hint) {
    require_session_live(st);
    need(cfg.mtp_enabled, "E_MTP_DISABLED", "MTP availability not inferred from params");
    need(!st.in_flight, "E_CALL_BUSY", "interleaved call on same session");
    Txn t;
    (void)seq_hint;
    t.call = ++g_call_seq;
    t.base_gen = st.gen; t.session = st.id; t.s = uint32_t(st.tgt_rows.size());
    t.base_tgt_len = t.s; t.base_mtp_len = uint32_t(st.mtp_rows.size());
    t.base_pending = st.pending; t.want = want; t.open = true;
    st.in_flight = true; st.inflight_call = t.call;
    std::vector<Row> hist = st.mtp_rows;
    Words prev_next = st.tgt_h;
    std::array<uint32_t, 3> feed{st.pending, 0, 0};
    // proposals
    if (want != UINT32_MAX) {
        // causally plan: target preds after root, after d1, after d2
        std::vector<Row> probe = st.tgt_rows;
        uint32_t cand = st.pending;
        uint32_t plan_pred[4]{};
        std::array<uint32_t, 3> prop{};
        for (uint32_t i = 0; i < 4; ++i) {
            TargetOut o = target_step(M, probe, st.id, st.slot, cand, t.s + i);
            probe.push_back(o.row);
            plan_pred[i] = o.pred;
            if (i < 3) {
                if (i < want) prop[i] = o.pred;
                else if (i == want) prop[i] = (o.pred + 1) % VOCAB;
                else prop[i] = (o.pred + 2) % VOCAB;
                cand = prop[i];
            }
        }
        t.proposals = prop;
        feed = {st.pending, prop[0], prop[1]};
        t.policy = "pattern:" + std::to_string(want);
        std::ostringstream pl;
        pl << "PLAN session=" << st.id << " call=" << t.call << " policy=" << t.policy
           << " target_pred=";
        for (int i = 0; i < 4; ++i) pl << (i ? "," : "") << plan_pred[i];
        pl << " d=";
        for (int i = 0; i < 3; ++i) pl << (i ? "," : "") << prop[i];
        J.line(pl.str());
    } else {
        t.policy = "native_head";
    }
    for (uint32_t depth = 0; depth < DEPTH; ++depth) {
        uint32_t pos = t.s + depth;
        uint32_t token = feed[depth];
        if (want == UINT32_MAX && depth > 0) token = t.proposals[depth - 1];
        uint8_t hsrc = depth == 0 ? SRC_ANCHOR : SRC_CHAIN;
        const Words &hin = depth == 0 ? st.tgt_h : prev_next;
        const H128 hin_dig = hash_words(hin);
        MtpOut m = mtp_block(M, cfg, hist, st.id, st.slot, pos, token, hin, hsrc);
        emit_row(J, m.row, "draft");
        t.heads[depth] = m.draft;
        if (want == UINT32_MAX) t.proposals[depth] = m.draft;
        t.staged_mtp.push_back(m.row);
        t.staged_next.push_back(m.next_hidden);
        hist.push_back(std::move(m.row));
        prev_next = std::move(m.next_hidden);
        std::ostringstream o;
        o << "DRAFT session=" << st.id << " call=" << t.call << " depth=" << depth
          << " pos=" << pos << " token=" << token << " hsrc=" << int(hsrc)
          << " rec=" << hist.back().rec << " head=" << t.heads[depth]
          << " h_in=" << hx(hin_dig);
        J.line(o.str());
    }
    std::ostringstream pr;
    pr << "PROPOSE session=" << st.id << " call=" << t.call << " policy=" << t.policy
       << " d=" << t.proposals[0] << "," << t.proposals[1] << "," << t.proposals[2]
       << " head=" << t.heads[0] << "," << t.heads[1] << "," << t.heads[2];
    J.line(pr.str());
    return t;
}

struct CommitInfo {
    uint32_t k = 0, r = 0;
    bool eos = false;
    std::array<uint32_t, 4> out{};
    std::array<Row, 4> tgt_staged;
    uint32_t backfill_rec = 0;
};

static CommitInfo verify_commit(Session &st, Txn &t, const Model &M, const Cfg &cfg, Journal &J) {
    need(t.open && st.in_flight && st.inflight_call == t.call, "E_STALE_CALL", "call handle stale");
    need(st.gen == t.base_gen, "E_STALE_GEN", "session gen changed");
    need(st.tgt_rows.size() == t.base_tgt_len && st.mtp_rows.size() == t.base_mtp_len &&
         st.tgt_rows.size() == t.s + 0 && st.mtp_rows.size() + 1 == st.tgt_rows.size(), "E_STALE_LEN", "base changed");
    need(st.pending == t.base_pending, "E_STALE_PENDING", "pending changed");
    require_session_live(st);
    TargetChain tc = target_chain_at(M, st, t.s, t.proposals);
    for (uint32_t i = 0; i < 4; ++i) {
        emit_row(J, tc.rows[i], "verify_tgt");
        std::ostringstream o;
        o << "VERIFY session=" << st.id << " call=" << t.call << " i=" << i
          << " pos=" << (t.s + i) << " token=" << (i == 0 ? st.pending : t.proposals[i - 1])
          << " rec=" << tc.rows[i].rec << " pred=" << tc.preds[i];
        J.line(o.str());
    }
    uint32_t k = 0;
    while (k < DEPTH && tc.preds[k] == t.proposals[k]) ++k;
    std::array<uint32_t, 4> out{};
    uint32_t olen = 0;
    for (uint32_t i = 0; i < k; ++i) out[olen++] = t.proposals[i];
    out[olen++] = tc.preds[k]; // correction at first mismatch, or bonus when k==3
    need(olen == k + 1, "E_EMIT", "out len");
    uint32_t r = olen;
    bool eos_hit = false;
    for (uint32_t i = 0; i < olen; ++i) {
        if (out[i] == st.eos) { r = i + 1; eos_hit = true; break; }
    }
    // commit target rows s..s+r-1; target state hidden = tc.hs[r-1]
    CommitInfo ci; ci.k = k; ci.r = r; ci.eos = eos_hit;
    for (uint32_t i = 0; i < 4; ++i) ci.out[i] = i < r ? out[i] : 0;
    std::vector<uint32_t> kept_tgt, kept_mtp;
    for (uint32_t i = 0; i < r; ++i) {
        ci.tgt_staged[i] = tc.rows[i];
        st.tgt_rows.push_back(tc.rows[i]);
        kept_tgt.push_back(tc.rows[i].rec);
    }
    // processed tokens: root + out[0..r-2]; pending = out[r-1]
    st.target_tokens.push_back(t.base_pending);
    for (uint32_t i = 0; i + 1 < r; ++i) st.target_tokens.push_back(out[i]);
    st.tgt_h = tc.hs[r - 1];
    st.pending = out[r - 1];
    st.stopped = eos_hit;
    for (uint32_t i = 0; i < r; ++i) st.emitted.push_back(out[i]);
    // MTP commit: keep first min(r,3) draft rows; bind edge cases
    uint32_t keep_mtp = std::min<uint32_t>(r, 3);
    for (uint32_t i = 0; i < keep_mtp; ++i) {
        st.mtp_rows.push_back(t.staged_mtp[i]);
        kept_mtp.push_back(t.staged_mtp[i].rec);
    }
    uint32_t backfill_rec = 0;
    bool cross_done = false;
    if (r == 4) {
        // all 3 drafts processed (+ bonus pending): backfill row s+3 token d3 using H2
        std::vector<Row> hist = st.mtp_rows;
        uint32_t token = out[2]; // d3 at pos s+3
        MtpOut bf = mtp_block(M, cfg, hist, st.id, st.slot, t.s + 3, token, t.staged_next[2], SRC_CHAIN);
        emit_row(J, bf.row, "backfill");
        st.mtp_rows.push_back(bf.row);
        backfill_rec = bf.row.rec;
        kept_mtp.push_back(bf.row.rec);
        ci.backfill_rec = backfill_rec;
        cross_done = true;
        std::ostringstream cb;
        cb << "CROSSBOUNDARY session=" << st.id << " call=" << t.call << " round_s=" << t.s
           << " draft_last=" << (t.s + 2) << " backfill_pos=" << (t.s + 3)
           << " backfill_rec=" << backfill_rec << " token=" << token
           << " target_same_pos_rec=" << tc.rows[3].rec
           << " target_bytes=" << tc.rows[3].bytes.size() << " mtp_bytes=" << bf.row.bytes.size();
        J.line(cb.str());
    }
    need(st.mtp_rows.size() + 1 == st.tgt_rows.size(), "E_INVARIANT", "mtp_len=tgt_len-1 after commit");
    st.gen++;
    st.in_flight = false; t.open = false;
    uint32_t discarded_tgt = 4 - r, discarded_mtp = r < 4 ? 3 - r : 0;
    std::ostringstream o;
    o << "RESULT session=" << st.id << " call=" << t.call << " k=" << k << " r=" << r
      << " eos=" << int(eos_hit) << " emitted=";
    for (uint32_t i = 0; i < r; ++i) o << (i ? "," : "") << out[i];
    o << " tgt_len_old=" << t.base_tgt_len << " tgt_len_new=" << st.tgt_rows.size()
      << " mtp_len_old=" << t.base_mtp_len << " mtp_len_new=" << st.mtp_rows.size()
      << " pending=" << st.pending << " stopped=" << int(st.stopped);
    J.line(o.str());
    std::ostringstream c;
    c << "COMMIT session=" << st.id << " call=" << t.call
      << " kept_tgt=";
    for (size_t i = 0; i < kept_tgt.size(); ++i) c << (i ? "," : "") << kept_tgt[i];
    c << " kept_mtp=";
    for (size_t i = 0; i < kept_mtp.size(); ++i) c << (i ? "," : "") << kept_mtp[i];
    c << " discarded_tgt=" << discarded_tgt << " discarded_mtp=" << discarded_mtp
      << " discarded_bytes=" << uint64_t(discarded_tgt) * BLOCK_TRUNK + uint64_t(discarded_mtp) * BLOCK_MTP
      << " backfill=" << (cross_done ? std::to_string(backfill_rec) : std::string("-1"))
      << " staged_tgt_bytes=" << 4 * BLOCK_TRUNK << " staged_mtp_bytes=" << 3 * BLOCK_MTP
      << " tgt_bytes_total=" << st.tgt_rows.size() * BLOCK_TRUNK
      << " mtp_bytes_total=" << st.mtp_rows.size() * BLOCK_MTP;
    J.line(c.str());
    if (eos_hit) {
        std::ostringstream e;
        e << "STOP session=" << st.id << " eos_token=" << st.eos << " pending=" << st.pending
          << " emitted=";
        for (size_t i = 0; i < st.emitted.size(); ++i) e << (i ? "," : "") << st.emitted[i];
        J.line(e.str());
    }
    return ci;
}

// ---- replay / recompute ----
struct ReplayResult { bool tgt_ok = false, mtp_ok = false; uint32_t rival_diff = 0; };
static ReplayResult replay_session(const Session &st, const Model &M, const Cfg &cfg, Journal &J,
                                   bool pool_rows, const std::string &tag) {
    std::vector<Words> hhist;
    std::vector<Row> trows;
    bool tgt_ok = true;
    for (uint32_t p = 0; p < st.target_tokens.size(); ++p) {
        TargetOut o = target_step(M, trows, st.id, st.slot, st.target_tokens[p], p);
        if (p >= st.tgt_rows.size() || !row_equal(o.row, st.tgt_rows[p])) tgt_ok = false;
        hhist.push_back(o.h);
        if (pool_rows) { emit_row(J, o.row, tag + "_tgt_replay"); }
        trows.push_back(std::move(o.row));
    }
    if (trows.size() != st.tgt_rows.size()) tgt_ok = false;
    // MTP replay with recorded source modes
    std::vector<Row> mrows;
    bool mtp_ok = true;
    Words prev_next;
    for (uint32_t p = 1; p <= st.target_tokens.size() - 1 && p <= st.mtp_rows.size(); ++p) {
        const Row &ref = st.mtp_rows[p - 1];
        uint8_t src = ref.coord.source;
        const Words &hin = src == SRC_ANCHOR ? hhist[p - 1] : prev_next;
        MtpOut o = mtp_block(M, cfg, mrows, st.id, st.slot, p, st.target_tokens[p], hin, src);
        if (!row_equal(o.row, ref)) mtp_ok = false;
        prev_next = o.next_hidden;
        if (pool_rows) { emit_row(J, o.row, tag + "_mtp_replay"); }
        mrows.push_back(std::move(o.row));
    }
    if (mrows.size() != st.mtp_rows.size()) mtp_ok = false;
    // rival: all rows target-hidden anchored
    std::vector<Row> rrows;
    uint32_t diff = 0;
    for (uint32_t p = 1; p <= st.target_tokens.size() - 1 && p <= st.mtp_rows.size(); ++p) {
        const Row &ref = st.mtp_rows[p - 1];
        MtpOut o = mtp_block(M, cfg, rrows, st.id, st.slot, p, st.target_tokens[p], hhist[p - 1], SRC_ANCHOR);
        if (o.row.bytes != ref.bytes) ++diff;
        rrows.push_back(std::move(o.row));
    }
    // knob mutants over same mode ledger
    auto mutant_diff = [&](Cfg cc) {
        std::vector<Row> mrows2; Words pn; uint32_t d = 0;
        for (uint32_t p = 1; p <= st.target_tokens.size() - 1 && p <= st.mtp_rows.size(); ++p) {
            const Row &ref = st.mtp_rows[p - 1];
            uint8_t src = ref.coord.source;
            const Words &hin = src == SRC_ANCHOR ? hhist[p - 1] : pn;
            MtpOut o = mtp_block(M, cc, mrows2, st.id, st.slot, p, st.target_tokens[p], hin, src);
            if (o.row.bytes != ref.bytes) ++d;
            pn = o.next_hidden;
            mrows2.push_back(std::move(o.row));
        }
        return d;
    };
    Cfg cprev = cfg; cprev.prev_hidden_post_norm = !cfg.prev_hidden_post_norm;
    Cfg cdown = cfg; cdown.moe_down_src = cfg.moe_down_src == 0 ? 1 : 0;
    uint32_t dprev = mutant_diff(cprev), ddown = mutant_diff(cdown);
    std::ostringstream o;
    o << "RECOMPUTE session=" << st.id << " tag=" << tag << " tgt_ok=" << int(tgt_ok)
      << " mtp_ok=" << int(mtp_ok) << " tgt_rows=" << trows.size() << " mtp_rows=" << mrows.size()
      << " rival_targethid_diff=" << diff << " knob_prev_diff=" << dprev << " knob_down_diff=" << ddown
      << " tgt_digest=" << hx(hash_bytes(reinterpret_cast<const uint8_t *>(st.target_tokens.data()),
                                         st.target_tokens.size() * 4));
    J.line(o.str());
    return {tgt_ok, mtp_ok, diff};
}

// reseed: rebuild both groups + row source modes from accepted prefix, new gen
static Session reseed_copy(const Session &old, const Model &M, const Cfg &cfg, Journal &J) {
    Session ns;
    ns.id = old.id; ns.slot = old.slot; ns.eos = old.eos; ns.gen = old.gen + 1;
    ns.prompt = old.prompt; ns.target_tokens = old.target_tokens; ns.emitted = old.emitted;
    ns.pending = old.pending; ns.stopped = old.stopped; ns.call_seq = old.call_seq;
    std::vector<Words> hhist;
    for (uint32_t p = 0; p < ns.target_tokens.size(); ++p) {
        TargetOut o = target_step(M, ns.tgt_rows, ns.id, ns.slot, ns.target_tokens[p], p);
        req(p < old.tgt_rows.size() && row_equal(o.row, old.tgt_rows[p]), "reseed target drift");
        emit_row(J, o.row, "reseed_tgt");
        hhist.push_back(o.h);
        ns.tgt_rows.push_back(std::move(o.row));
    }
    ns.tgt_h = hhist.back();
    Words prev_next;
    for (uint32_t p = 1; p <= ns.target_tokens.size() - 1; ++p) {
        const Row &ref = old.mtp_rows[p - 1];
        const Words &hin = ref.coord.source == SRC_ANCHOR ? hhist[p - 1] : prev_next;
        MtpOut o = mtp_block(M, cfg, ns.mtp_rows, ns.id, ns.slot, p, ns.target_tokens[p], hin, ref.coord.source);
        req(row_equal(o.row, ref), "reseed mtp drift");
        emit_row(J, o.row, "reseed_mtp");
        prev_next = o.next_hidden;
        ns.mtp_rows.push_back(std::move(o.row));
    }
    std::ostringstream o;
    o << "RESEED session=" << ns.id << " gen_old=" << old.gen << " gen_new=" << ns.gen
      << " tgt_rows=" << ns.tgt_rows.size() << " mtp_rows=" << ns.mtp_rows.size()
      << " exact_tgt=1 exact_mtp=1 pending=" << ns.pending << " stopped=" << int(ns.stopped);
    J.line(o.str());
    return ns;
}

// ---- negative control helpers ----
static uint32_t reject_count = 0;
template <class F>
static void expect_reject(const std::string &name, const std::string &want_code, F &&f, Journal &J) {
    try {
        f();
    } catch (const Reject &e) {
        bool ok = e.code == want_code;
        std::ostringstream o;
        o << "NEG name=" << name << " ok=" << int(ok) << " want=" << want_code << " got=" << e.code;
        J.line(o.str());
        if (!ok) throw std::runtime_error("wrong reject code for " + name + ": " + e.code);
        ++reject_count;
        return;
    }
    J.line("NEG name=" + name + " ok=0 want=" + want_code + " got=ACCEPTED");
    throw std::runtime_error("negative control accepted: " + name);
}

int main(int argc, char **argv) try {
    req(fegetround() == FE_TONEAREST, "FE_TONEAREST");
    if (argc != 2) throw std::runtime_error("usage: txn <mini.json> | --declare");
    if (std::string(argv[1]) == "--declare") {
        Loader d;
        req(d.load_spec_file("mini.json") == ST_OK && d.build_expected() == ST_OK, d.err);
        for (size_t i = 0; i < d.tensors.size(); ++i) {
            const PubTensor &t = d.tensors[i];
            std::cout << d.tensor_name(i) << " " << dtype_name(t.dtype);
            for (unsigned j = 0; j < t.rank; ++j) std::cout << " " << t.shape[j];
            std::cout << "\n";
        }
        return 0;
    }
    Loader l;
    req(l.load_spec_file(argv[1]) == ST_OK && l.build_expected() == ST_OK, l.err);
    req(l.spec.pattern == "M-M-M*E" && l.spec.dim == D && l.spec.mtp_layers == 1 &&
        l.spec.n_heads == NH && l.spec.head_dim == HD && l.spec.n_kv_heads == 1 &&
        l.spec.dsa_heads == NI && l.spec.dsa_head_dim == ID && l.spec.n_residuals == R &&
        l.spec.n_experts == NEXP && l.spec.expert_hidden == HID && l.spec.expert_latent == LAT,
        "mini spec");
    req(l.add_shard("mini.safetensors") == ST_OK && l.parse_all() == ST_OK &&
        l.bind_all() == ST_OK && l.verify_completeness() == ST_OK &&
        l.shard_ranks(3) == ST_OK && l.verify_spans() == ST_OK, l.err);

    Journal J;
    J.line("D210-JOURNAL v1 depth=3 model=" + std::to_string(MODEL) + " epoch=" + std::to_string(EPOCH) +
           " D=" + std::to_string(D) + " R=" + std::to_string(R) + " H=" + std::to_string(NH) +
           " HD=" + std::to_string(HD) + " KV=" + std::to_string(KV) + " ID=" + std::to_string(ID) +
           " prompt=" + std::to_string(LPROMPT));
    J.line("MTP_AVAIL declared=true inferred=false fixture_enabled=true note=official_trunk_drops_mtp_forward");
    uint32_t idx_bytes = ID + (ID / 128) * 4;
    uint32_t trunk_kv_block = KV + (KV / 128) * 4;
    uint32_t spec_trunk = 2 * trunk_kv_block + idx_bytes;
    uint32_t spec_mtp = 2 * KV * 2 + idx_bytes;
    req(spec_trunk == BLOCK_TRUNK && spec_mtp == BLOCK_MTP, "shape bound bytes");
    J.line("SPEC kv=" + std::to_string(KV) + " idx=" + std::to_string(ID) +
           " idx_keys=1 scale_bytes=4 trunk=" + std::to_string(spec_trunk) +
           " mtp=" + std::to_string(spec_mtp) +
           " sizeof_trunk=" + std::to_string(sizeof(PackedTrunk)) +
           " sizeof_mtp=" + std::to_string(sizeof(PackedMtp)));
    Cfg cfg;
    J.line("KNOBS prev_hidden=pre_norm moe_down_src=ffn_norm residual=bf16_add "
           "routing=normalized_sigmoid_top3_x3.16 mxfp4=nibble_low_first_e8m0 target_wide_gate=addcmul_bf16 "
           "target_shortcut=pre_attn_read mtp_index_keys=1");
    Model M(l);

    std::vector<uint32_t> prompt{17, 53, 91, 12}; // synthetic prompt
    std::ofstream("tokens.bin", std::ios::binary).write(reinterpret_cast<const char *>(prompt.data()), 16);

    // ---- Session 1: three draft rounds (all, all+cross-boundary, decline@2) ----
    Session s1; s1.id = 1; s1.slot = 10; s1.eos = 127;
    prefill(s1, M, cfg, J, prompt);
    auto r1a = begin_draft(s1, M, cfg, J, 3, 0);
    auto c1a = verify_commit(s1, r1a, M, cfg, J);
    req(c1a.k == 3 && c1a.r == 4 && c1a.backfill_rec != 0, "all accepted");
    replay_session(s1, M, cfg, J, false, "s1_r0");
    auto r1b = begin_draft(s1, M, cfg, J, 3, 1);
    auto c1b = verify_commit(s1, r1b, M, cfg, J);
    req(c1b.k == 3 && c1b.r == 4, "round1 all");
    auto r1c = begin_draft(s1, M, cfg, J, 2, 2);
    auto c1c = verify_commit(s1, r1c, M, cfg, J);
    req(c1c.k == 2 && c1c.r == 3, "round2 decline@2");
    auto rep1 = replay_session(s1, M, cfg, J, true, "s1");
    req(rep1.tgt_ok && rep1.mtp_ok && rep1.rival_diff > 0, "s1 replay/rival");
    // stale group/row matrix on s1
    const Row &trow = s1.tgt_rows[4]; // pos4 (or last)
    const Row &mrow = s1.mtp_rows[3]; // pos4
    req(trow.key.pos == 4 && mrow.key.pos == 4 && trow.bytes != mrow.bytes, "same pos unshared");
    {
        RowKey q = mrow.key;
        StateCoord qc = mrow.coord;
        expect_reject("stale_shared_group_alias", "E_KEY_domain", [&] {
            RowKey bad = q; bad.domain = DOM_TRUNK; bad.layer = TGT_LAYER; bad.group = TGT_GROUP;
            bad.variant = VAR_TRUNK; bad.bytes = BLOCK_TRUNK;
            validate_reuse(mrow, bad, qc, nullptr);
        }, J);
        expect_reject("stale_shared_group_pos", "E_KEY_pos", [&] {
            RowKey bad = q; bad.pos = 5;
            validate_reuse(mrow, bad, qc, nullptr);
        }, J);
    }
    auto coord_reject = [&](const std::string &name, auto mut_key, auto mut_coord, const std::string &code) {
        RowKey qk = mrow.key; StateCoord qc = mrow.coord; mut_key(qk); mut_coord(qc);
        expect_reject("reuse_" + name, code, [&] { validate_reuse(mrow, qk, qc, nullptr); }, J);
    };
    coord_reject("model", [](RowKey &k) { k.model++; }, [](StateCoord &) {}, "E_KEY_model");
    coord_reject("epoch", [](RowKey &k) { k.epoch++; }, [](StateCoord &) {}, "E_KEY_epoch");
    coord_reject("session", [](RowKey &k) { k.session++; }, [](StateCoord &) {}, "E_KEY_session");
    coord_reject("slot", [](RowKey &k) { k.slot++; }, [](StateCoord &) {}, "E_KEY_slot");
    coord_reject("domain", [](RowKey &k) { k.domain = DOM_TRUNK; }, [](StateCoord &) {}, "E_KEY_domain");
    coord_reject("layer", [](RowKey &k) { k.layer = 1; }, [](StateCoord &) {}, "E_KEY_layer");
    coord_reject("group", [](RowKey &k) { k.group = TGT_GROUP; }, [](StateCoord &) {}, "E_KEY_group");
    coord_reject("variant", [](RowKey &k) { k.variant = VAR_TRUNK; }, [](StateCoord &) {}, "E_KEY_variant");
    coord_reject("bytes", [](RowKey &k) { k.bytes = BLOCK_TRUNK; }, [](StateCoord &) {}, "E_KEY_bytes");
    coord_reject("pos", [](RowKey &k) { k.pos = 5; }, [](StateCoord &) {}, "E_KEY_pos");
    coord_reject("token", [](RowKey &) {}, [](StateCoord &c) { c.token ^= 1; }, "E_STATE_token");
    coord_reject("hidden_source", [](RowKey &) {}, [](StateCoord &c) { c.source ^= 1; }, "E_STATE_hidden_source");
    coord_reject("hidden_words", [](RowKey &) {}, [](StateCoord &c) { c.hidden[3] ^= 1; }, "E_STATE_hidden_words");
    coord_reject("prev_digest", [](RowKey &) {}, [](StateCoord &c) { c.prev.lo ^= 1; }, "E_STATE_prev_digest");
    expect_reject("reuse_bytes_diff", "E_BYTES_DIFF", [&] {
        auto b = mrow.bytes; b[17] ^= 1; validate_reuse(mrow, mrow.key, mrow.coord, &b);
    }, J);
    expect_reject("reuse_row_corrupt_digest", "E_DIGEST", [&] {
        Row bad = mrow; bad.bytes[9] ^= 1; validate_reuse(bad, bad.key, bad.coord, nullptr);
    }, J);
    expect_reject("reuse_prompt_seed", "E_STATE_prev_digest", [&] {
        StateCoord qc = mrow.coord; qc.prev.hi ^= 0x55; validate_reuse(mrow, mrow.key, qc, nullptr);
    }, J);

    // ---- decline positions 0,1,2 each own session ----
    Session sd[3];
    for (uint32_t kd = 0; kd < 3; ++kd) {
        sd[kd].id = 2 + kd; sd[kd].slot = 20 + 10 * kd; sd[kd].eos = 127;
        prefill(sd[kd], M, cfg, J, prompt);
        auto t = begin_draft(sd[kd], M, cfg, J, kd, 10 + kd);
        auto c = verify_commit(sd[kd], t, M, cfg, J);
        req(c.k == kd && c.r == kd + 1, "decline pattern");
        auto rr = replay_session(sd[kd], M, cfg, J, true, "decline" + std::to_string(kd));
        req(rr.tgt_ok && rr.mtp_ok, "decline replay");
        std::ostringstream d;
        d << "DECLINE_POS session=" << sd[kd].id << " at=" << kd << " kept_tgt=" << sd[kd].tgt_rows.size()
          << " kept_mtp=" << sd[kd].mtp_rows.size() << " emitted=";
        for (size_t i = 0; i < sd[kd].emitted.size(); ++i) d << (i ? "," : "") << sd[kd].emitted[i];
        J.line(d.str());
    }
    // discarded draft row cannot be reused (decline@0 session 2: pos s+1 discarded)
    {
        const Session &s2 = sd[0];
        uint32_t s = LPROMPT;
        expect_reject("reuse_discarded_draft_pos", "E_KEY_pos", [&] {
            RowKey bad = s2.mtp_rows[0].key; bad.pos = s + 1; // old draft row was s+1
            validate_reuse(s2.mtp_rows[0], bad, s2.mtp_rows[0].coord, nullptr);
        }, J);
    }
    // reseed session2 from accepted prefix + modes; exact then run another round
    Session reseeded;
    {
        reseeded = reseed_copy(sd[0], M, cfg, J);
        // old handle/gen stale check
        expect_reject("stale_group_gen_after_reseed", "E_STALE_GEN", [&] {
            Txn t; t.call = 1; t.base_gen = sd[0].gen - 1; t.open = true; t.session = reseeded.id;
            reseeded.in_flight = true; reseeded.inflight_call = t.call;
            verify_commit(reseeded, t, M, cfg, J);
        }, J);
        reseeded.in_flight = false; reseeded.inflight_call = 0;
        auto t = begin_draft(reseeded, M, cfg, J, 3, 20);
        auto c = verify_commit(reseeded, t, M, cfg, J);
        req(c.k == 3 && c.r == 4, "reseed round");
        auto rr = replay_session(reseeded, M, cfg, J, true, "reseed");
        req(rr.tgt_ok && rr.mtp_ok, "reseed replay");
        J.line("RESEED_CONTINUE session=" + std::to_string(reseeded.id) + " tgt_len=" +
               std::to_string(reseeded.tgt_rows.size()) + " mtp_len=" + std::to_string(reseeded.mtp_rows.size()) +
               " exact_after_round=1");
    }

    // ---- original native MTP-head policy control (no target pre-look) ----
    Session native5; native5.id = 5; native5.slot = 50; native5.eos = 127;
    {
        prefill(native5, M, cfg, J, prompt);
        auto t = begin_draft(native5, M, cfg, J, UINT32_MAX, 25);
        auto c = verify_commit(native5, t, M, cfg, J);
        auto rr = replay_session(native5, M, cfg, J, true, "native5");
        req(rr.tgt_ok && rr.mtp_ok, "native5 replay");
        J.line("NATIVE session=5 head=" + std::to_string(t.heads[0]) + "," +
               std::to_string(t.heads[1]) + "," + std::to_string(t.heads[2]) +
               " k=" + std::to_string(c.k) + " r=" + std::to_string(c.r) +
               " emitted=" + std::to_string(c.out[0]) + (c.r > 1 ? "," + std::to_string(c.out[1]) : "") +
               (c.r > 2 ? "," + std::to_string(c.out[2]) : "") +
               (c.r > 3 ? "," + std::to_string(c.out[3]) : ""));
    }

    // ---- EOS scenarios: root, mid-draft, bonus ----
    {
        // control prefill+all accepted to know root/d1/d2/bonus
        Session ctl; ctl.id = 6; ctl.slot = 60; ctl.eos = 127;
        prefill(ctl, M, cfg, J, prompt);
        uint32_t root = ctl.pending;
        // plan all accepted via target probe
        std::array<uint32_t, 3> prop{};
        std::vector<Row> probe = ctl.tgt_rows; uint32_t cand = ctl.pending; uint32_t preds[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            TargetOut o = target_step(M, probe, ctl.id, ctl.slot, cand, uint32_t(ctl.tgt_rows.size()) + i);
            probe.push_back(o.row); preds[i] = o.pred;
            if (i < 3) { prop[i] = o.pred; cand = o.pred; }
        }
        // eos root
        Session er; er.id = 7; er.slot = 70; er.eos = root;
        prefill(er, M, cfg, J, prompt);
        req(er.stopped && er.emitted.size() == 1 && er.emitted[0] == root, "eos root");
        expect_reject("eos_root_post_draft", "E_EOS_STOPPED", [&] { begin_draft(er, M, cfg, J, 3, 30); }, J);
        auto rre = replay_session(er, M, cfg, J, true, "eos_root"); req(rre.tgt_ok && rre.mtp_ok, "eos root replay");
        // eos mid-draft d2 (bonus all accepted round)
        Session ed; ed.id = 8; ed.slot = 80; ed.eos = prop[1];
        prefill(ed, M, cfg, J, prompt);
        auto td = begin_draft(ed, M, cfg, J, 3, 40);
        auto cd = verify_commit(ed, td, M, cfg, J);
        req(cd.eos && cd.k == 3 && cd.r == 2 && ed.stopped, "eos draft truncation");
        expect_reject("eos_draft_post_draft", "E_EOS_STOPPED", [&] { begin_draft(ed, M, cfg, J, 3, 41); }, J);
        auto rrd = replay_session(ed, M, cfg, J, true, "eos_draft"); req(rrd.tgt_ok && rrd.mtp_ok, "eos draft replay");
        // eos bonus (all accepted + backfill, pending EOS)
        Session eb; eb.id = 9; eb.slot = 90; eb.eos = preds[3];
        prefill(eb, M, cfg, J, prompt);
        auto tb = begin_draft(eb, M, cfg, J, 3, 50);
        auto cb = verify_commit(eb, tb, M, cfg, J);
        req(cb.eos && cb.k == 3 && cb.r == 4 && cb.backfill_rec != 0 && eb.stopped, "eos bonus round");
        expect_reject("eos_bonus_post_draft", "E_EOS_STOPPED", [&] { begin_draft(eb, M, cfg, J, 3, 51); }, J);
        auto rrb = replay_session(eb, M, cfg, J, true, "eos_bonus"); req(rrb.tgt_ok && rrb.mtp_ok, "eos bonus replay");
        std::ostringstream eo;
        eo << "EOS_SUMMARY root=" << root << " mid_draft=" << prop[1] << " bonus=" << preds[3]
           << " root_stopped=" << int(er.stopped) << " mid_r=" << cd.r << " bonus_r=" << cb.r;
        J.line(eo.str());
    }

    // ---- two independent sessions + interleaved calls + busy/stale txn ----
    {
        Session A, B, Asolo, Bsolo;
        A.id = 20; A.slot = 200; A.eos = 127;
        B.id = 21; B.slot = 201; B.eos = 127;
        Asolo.id = 22; Asolo.slot = 202; Asolo.eos = 127;
        Bsolo.id = 23; Bsolo.slot = 203; Bsolo.eos = 127;
        prefill(A, M, cfg, J, prompt);
        prefill(B, M, cfg, J, prompt);
        prefill(Asolo, M, cfg, J, prompt);
        prefill(Bsolo, M, cfg, J, prompt);
        auto ta = begin_draft(A, M, cfg, J, 3, 60);
        auto tb = begin_draft(B, M, cfg, J, 1, 61);
        // interleave: B commit before A
        auto cb = verify_commit(B, tb, M, cfg, J);
        auto ca = verify_commit(A, ta, M, cfg, J);
        req(ca.k == 3 && cb.k == 1, "interleave patterns");
        auto tsa = begin_draft(Asolo, M, cfg, J, 3, 62);
        auto csa = verify_commit(Asolo, tsa, M, cfg, J);
        auto tsb = begin_draft(Bsolo, M, cfg, J, 1, 63);
        auto csb = verify_commit(Bsolo, tsb, M, cfg, J);
        bool same = csa.k == ca.k && csb.k == cb.k && Asolo.emitted == A.emitted &&
                    Bsolo.emitted == B.emitted &&
                    Asolo.tgt_rows.size() == A.tgt_rows.size() &&
                    Bsolo.mtp_rows.size() == B.mtp_rows.size();
        for (size_t i = 0; i < A.tgt_rows.size(); ++i) if (A.tgt_rows[i].bytes != Asolo.tgt_rows[i].bytes) same = false;
        for (size_t i = 0; i < B.mtp_rows.size(); ++i) if (B.mtp_rows[i].bytes != Bsolo.mtp_rows[i].bytes) same = false;
        req(same, "interleave independence");
        J.line("INTERLEAVE a_ok=1 b_ok=1 a_k=" + std::to_string(ca.k) + " b_k=" + std::to_string(cb.k) +
               " a_slot=" + std::to_string(A.slot) + " b_slot=" + std::to_string(B.slot) +
               " same_bytes_as_solo=1");
        // two overlapping calls same session: second rejected, first still commits
        auto t1 = begin_draft(A, M, cfg, J, 2, 70);
        expect_reject("interleaved_same_session_busy", "E_CALL_BUSY", [&] {
            begin_draft(A, M, cfg, J, 0, 71);
        }, J);
        auto c1 = verify_commit(A, t1, M, cfg, J);
        req(c1.k == 2, "first call commits after busy reject");
        // stale same handle replay rejected
        expect_reject("stale_call_handle_after_commit", "E_STALE_CALL", [&] {
            verify_commit(A, t1, M, cfg, J);
        }, J);
        // two sessions cross-slot reuse rejected
        expect_reject("cross_session_row_reuse", "E_KEY_session", [&] {
            RowKey qk = B.mtp_rows[0].key;
            validate_reuse(A.mtp_rows[0], qk, A.mtp_rows[0].coord, nullptr);
        }, J);
        auto rrA = replay_session(A, M, cfg, J, true, "A"); req(rrA.tgt_ok && rrA.mtp_ok, "A replay");
        auto rrB = replay_session(B, M, cfg, J, true, "B"); req(rrB.tgt_ok && rrB.mtp_ok, "B replay");
    }

    // ---- availability not inferred + stale shared group handle + final adamant rejects ----
    {
        Session sx; sx.id = 30; sx.slot = 300; sx.eos = 127;
        prefill(sx, M, cfg, J, prompt);
        Cfg off = cfg; off.mtp_enabled = false;
        expect_reject("mtp_availability_not_inferred", "E_MTP_DISABLED", [&] {
            begin_draft(sx, M, off, J, 3, 80);
        }, J);
        auto t = begin_draft(sx, M, cfg, J, 3, 81);
        // stale shared group alias key with same pos
        expect_reject("stale_shared_group_target_pos", "E_KEY_group", [&] {
            RowKey bad = t.staged_mtp[0].key; bad.group = TGT_GROUP;
            validate_reuse(t.staged_mtp[0], bad, t.staged_mtp[0].coord, nullptr);
        }, J);
        // pos gap / overlap on group coordinate
        expect_reject("cache_write_pos_gap", "E_KEY_pos", [&] {
            RowKey bad = t.staged_mtp[0].key; bad.pos = t.s + 0 + 2;
            validate_reuse(t.staged_mtp[0], bad, t.staged_mtp[0].coord, nullptr);
        }, J);
    }

    // final summary
    uint64_t total_tgt_rows = 0, total_mtp_rows = 0;
    for (const Session *p : {&s1, &reseeded, &sd[1], &sd[2], &native5}) {
        total_tgt_rows += p->tgt_rows.size(); total_mtp_rows += p->mtp_rows.size();
        std::ostringstream o;
        o << "FINAL session=" << p->id << " slot=" << p->slot << " tgt_len=" << p->tgt_rows.size()
          << " mtp_len=" << p->mtp_rows.size()
          << " tgt_bytes=" << p->tgt_rows.size() * BLOCK_TRUNK
          << " mtp_bytes=" << p->mtp_rows.size() * BLOCK_MTP
          << " emitted=";
        for (size_t i = 0; i < p->emitted.size(); ++i) o << (i ? "," : "") << p->emitted[i];
        o << " pending=" << p->pending << " stopped=" << int(p->stopped) << " gen=" << p->gen;
        J.line(o.str());
    }
    std::ostringstream bs;
    bs << "BYTES rows_pool=" << J.pool << " trunk_row=660 mtp_row=1156 verify_stage=" << 4 * BLOCK_TRUNK
       << " draft_stage=" << 3 * BLOCK_MTP << " backfill=1156 idx_keys=1 target_group=5 mtp_group=6 "
       << "final_trunk_rows=" << total_tgt_rows << " final_mtp_rows=" << total_mtp_rows
       << " reject_controls=" << reject_count << " journal_done=1";
    J.line(bs.str());
    std::cout << "D210 journal pool=" << J.pool << " rejects=" << reject_count
              << " bytes trunk=660 mtp=1156\n";
    return 0;
} catch (const Reject &e) {
    std::cerr << "D210 REJECT " << e.code << " " << e.what() << "\n";
    return 2;
} catch (const std::exception &e) {
    std::cerr << "D210 " << e.what() << "\n";
    return 1;
}
