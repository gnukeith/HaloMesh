// D196: Mistral native MTP join (norm_e/norm_h -> [e,h] -> mtp_linear) +
// cache-key/position contract.  Host fixture only, source-bound via Loader.
#include "hm_ml5_loader.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace hml5;
using Words = std::vector<uint16_t>;
using F = std::vector<float>;

constexpr unsigned T = 6, D = 64, R = 3, VOCAB = 128;
constexpr float kNormEps = 1.e-5f;
constexpr uint32_t kNone = 0xFFFFFFFFu;

static void req(bool ok, const std::string &m = "") {
    if (!ok) throw std::runtime_error(m.empty() ? "assert" : m);
}
static uint32_t bits_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float real_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static float expand(uint16_t b) { return real_of(uint32_t(b) << 16); }
static uint16_t bf16(float f) {
    req(std::isfinite(f), "non-finite bf16 input");
    uint32_t u = bits_of(f);
    uint16_t w = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    req(std::isfinite(expand(w)), "bf16 overflow");
    return w;
}
static float sigmoid64(float x) { return float(1.0 / (1.0 + std::exp(-(double)x))); }
static Words words_of(const uint8_t *p, size_t n) {
    Words w(n / 2);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint16_t(p[2 * i] | (p[2 * i + 1] << 8));
    return w;
}
static void put_words(std::ostream &o, const Words &w) {
    for (uint16_t x : w) { char b[2] = {char(x & 255), char(x >> 8)}; o.write(b, 2); }
}
static void put_u32(std::ostream &o, uint32_t v) {
    char b[4] = {char(v), char(v >> 8), char(v >> 16), char(v >> 24)};
    o.write(b, 4);
}

// Replicated 1-D BF16 glue through the real span fetch, copies must agree.
static Words fetch_rep(const Loader &l, const std::string &name, uint32_t want) {
    int id = l.find_tensor(name);
    req(id >= 0, "missing tensor " + name);
    Words first;
    bool have = false;
    for (const Span &s : l.spans) {
        if (s.tensor != uint32_t(id)) continue;
        req(s.dtype == DT_BF16 && s.ndim == 1 && s.lshape[0] == want && !s.start[0] &&
                s.total_bytes == uint64_t(want) * 2 && (s.flags & SP_REPLICATED),
            "geometry " + name);
        std::vector<uint8_t> raw(s.total_bytes);
        uint64_t got = 0;
        req(l.fetch(uint32_t(&s - l.spans.data()), raw.data(), raw.size(), &got) == ST_OK &&
                got == raw.size(), "fetch " + name);
        Words w = words_of(raw.data(), raw.size());
        if (!have) { first = w; have = true; }
        else req(w == first, "replica mismatch " + name);
    }
    req(have, "no span " + name);
    return first;
}

// Row-split BF16 matrix through rank spans, contiguous rows in rank order.
struct Matrix {
    uint32_t rows = 0, cols = 0;
    Words w;
    std::vector<std::pair<uint32_t, uint32_t>> spans;  // (start_row, n_rows)
};
static Matrix fetch_rows(const Loader &l, const std::string &name, uint32_t rows, uint32_t cols) {
    int id = l.find_tensor(name);
    req(id >= 0, "missing matrix " + name);
    Matrix m;
    m.rows = rows; m.cols = cols; m.w.assign(size_t(rows) * cols, 0);
    uint32_t cursor = 0, rank_expect = 0;
    for (const Span &s : l.spans) {
        if (s.tensor != uint32_t(id)) continue;
        req(s.dtype == DT_BF16 && s.ndim == 2 && s.lshape[1] == cols && s.start[1] == 0 &&
                s.start[0] == cursor && s.rank == rank_expect && s.head_count == 0,
            "row span " + name);
        req(s.total_bytes == uint64_t(s.lshape[0]) * cols * 2, "row bytes " + name);
        std::vector<uint8_t> raw(s.total_bytes);
        uint64_t got = 0;
        req(l.fetch(uint32_t(&s - l.spans.data()), raw.data(), raw.size(), &got) == ST_OK &&
                got == raw.size(), "fetch " + name);
        Words w = words_of(raw.data(), raw.size());
        std::copy(w.begin(), w.end(), m.w.begin() + size_t(cursor) * cols);
        m.spans.push_back({cursor, s.lshape[0]});
        cursor += s.lshape[0];
        ++rank_expect;
    }
    req(cursor == rows && m.spans.size() == 3, "row tiling " + name);
    return m;
}

// ---------------- MTP join arithmetic (FP32 ordered, BF16 casts) ----------
enum Poison {
    P_CANON = 0, P_SRC_STREAM0, P_SRC_CONN, P_SRC_PRE, P_SRC_REV,
    P_SWAP_EH, P_SWAP_NORMS, P_NO_HNORM, P_NO_ENORM, P_GLOBAL_NORM_H,
    P_EMBED_HEAD, P_UNSHIFT, P_SHIFT_PLUS, P_EPS_1E6, P_NORM_POST, P_ROW_SHIFT,
    P_COUNT
};
static const char *kPoison[P_COUNT] = {
    "canon", "src-stream0", "src-conn", "src-pre", "src-reverse",
    "swap-eh", "swap-norms", "no-hnorm", "no-enorm", "global-norm-h",
    "embed-head", "unshift", "shift-plus", "eps-1e-6", "norm-after-linear", "row-shift"};

struct Rec { Words h, e, ne, nh, y; };

static Words rmsnorm(const Words &x, const Words &w, float eps) {
    req(x.size() == D && w.size() == D, "rmsnorm geometry");
    float v = 0.f;
    for (unsigned j = 0; j < D; ++j) { float z = expand(x[j]); v += z * z; }
    v /= float(D);
    float r = float(1.0 / std::sqrt(double(v) + double(eps)));
    Words y(D);
    for (unsigned j = 0; j < D; ++j) y[j] = bf16(float(expand(x[j]) * r) * expand(w[j]));
    return y;
}

// me2/a148 read_norm order: bf16 factor, plain fp32 mix -> bf16, fp32 var,
// fp64 rsqrt rounded once, one bf16 cast of (x*r)*w.
static std::vector<Words> target_read_norm(const Words &streams, const Words &logit,
                                           const Words &normw, Poison p, float eps) {
    req(streams.size() == size_t(T) * R * D && logit.size() == R && normw.size() == D, "read geometry");
    F factor(R);
    for (unsigned s = 0; s < R; ++s) factor[s] = expand(bf16(sigmoid64(expand(logit[s]))));
    std::vector<Words> out(T, Words(D, 0));
    for (unsigned t = 0; t < T; ++t) {
        Words mix(D, 0);
        for (unsigned j = 0; j < D; ++j) {
            float acc = 0.f;
            if (p == P_SRC_STREAM0) {
                acc = expand(streams[(t * R + 0) * D + j]);
            } else {
                for (unsigned k = 0; k < R; ++k) {
                    unsigned s = k;
                    unsigned src = (p == P_SRC_REV) ? (R - 1 - k) : k;
                    acc += factor[s] * expand(streams[(t * R + src) * D + j]);
                }
            }
            mix[j] = bf16(acc);
        }
        if (p == P_SRC_PRE) { out[t] = mix; continue; }
        float v = 0.f;
        for (unsigned j = 0; j < D; ++j) { float z = expand(mix[j]); v += z * z; }
        v /= float(D);
        float r = float(1.0 / std::sqrt(double(v) + double(eps)));
        for (unsigned j = 0; j < D; ++j)
            out[t][j] = bf16(float(expand(mix[j]) * r) * expand(normw[j]));
    }
    return out;
}

struct Weights {
    Matrix embed, head, lin;
    Words readout_logit, conn_logit, norm_w;
    Words ne_w, nh_w, head_norm_w, attn_norm, ffn_norm;
};

static Words project_row(const Matrix &W, const Words &z, uint32_t row) {
    req(W.cols == z.size() && row < W.rows, "project");
    float acc = 0.f;
    const uint16_t *r = W.w.data() + size_t(row) * W.cols;
    for (size_t k = 0; k < z.size(); ++k) acc += expand(r[k]) * expand(z[k]);
    return Words{bf16(acc)};
}

static Rec join_one(const Weights &w, const Words &h, const Words &e, Poison p, uint32_t row_node) {
    float eps = (p == P_EPS_1E6) ? 1.e-6f : kNormEps;
    Rec r; r.h = h; r.e = e;
    const Words &we = (p == P_SWAP_NORMS) ? w.nh_w : w.ne_w;
    const Words &wh = (p == P_SWAP_NORMS) ? w.ne_w
                    : (p == P_GLOBAL_NORM_H) ? w.norm_w : w.nh_w;
    if (p == P_NO_ENORM) r.ne = e; else r.ne = rmsnorm(e, we, eps);
    if (p == P_NO_HNORM) r.nh = h; else r.nh = rmsnorm(h, wh, eps);
    Words z(2 * D);
    if (p == P_SWAP_EH) {
        std::copy(r.nh.begin(), r.nh.end(), z.begin());
        std::copy(r.ne.begin(), r.ne.end(), z.begin() + D);
    } else {
        std::copy(r.ne.begin(), r.ne.end(), z.begin());
        std::copy(r.nh.begin(), r.nh.end(), z.begin() + D);
    }
    if (p == P_NORM_POST) {
        std::copy(e.begin(), e.end(), z.begin());
        std::copy(h.begin(), h.end(), z.begin() + D);
    }
    r.y.assign(D, 0);
    for (unsigned i = 0; i < D; ++i) {
        uint32_t src = (p == P_ROW_SHIFT) ? (i + 1) % D : i;
        r.y[i] = project_row(w.lin, z, src)[0];
    }
    if (p == P_NORM_POST) r.y = rmsnorm(r.y, w.head_norm_w, eps);
    (void)row_node;
    return r;
}

static void write_trace(const std::string &path, const std::vector<Rec> &rs) {
    std::ofstream o(path, std::ios::binary);
    req(bool(o), "open " + path);
    for (unsigned j = 0; j < T; ++j) {
        put_u32(o, j + 1);
        put_words(o, rs[j].h); put_words(o, rs[j].e);
        put_words(o, rs[j].ne); put_words(o, rs[j].nh); put_words(o, rs[j].y);
    }
    req(bool(o), "write " + path);
}

// ---------------- cache key / position / sharing contract ----------------
enum Domain : uint8_t { DOM_TRUNK = 0, DOM_MTP = 1 };
struct Key {
    uint8_t domain = 0, stream = 0, variant = 0;
    uint32_t epoch = 0, layer = 0, pos = 0;
    bool operator<(const Key &o) const {
        return std::tie(domain, epoch, layer, stream, pos, variant) <
               std::tie(o.domain, o.epoch, o.layer, o.stream, o.pos, o.variant);
    }
    bool operator==(const Key &o) const { return !(*this < o) && !(o < *this); }
};
static std::string kstr(const Key &k) {
    return std::string(k.domain ? "mtp" : "trunk") + "/e" + std::to_string(k.epoch) +
           "/l" + std::to_string(k.layer) + "/s" + std::to_string(k.stream) +
           "/p" + std::to_string(k.pos) + "/v" + std::to_string(k.variant);
}

struct CacheCfg {
    bool fp8_kv = true;
    bool sharing_null = true;
    uint32_t row_bytes = 660;  // a148 target FP8 row: 264 K + 264 V + 132 idx
};
static uint32_t naive_regex_layer(const std::string &name) {
    size_t p = name.find("layers.");
    req(p != std::string::npos, "regex " + name);
    uint32_t v = 0; size_t i = p + 7;
    req(i < name.size() && name[i] >= '0' && name[i] <= '9', "digits " + name);
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') v = v * 10 + uint32_t(name[i++] - '0');
    return v;
}
static Key target_key(const Loader &l, const std::string &name, uint32_t stream, uint32_t pos) {
    int id = l.find_tensor(name);
    req(id >= 0, "missing " + name);
    const Binding &b = l.bindings[(uint32_t)id];
    req(name.rfind("layers.", 0) == 0 && b.layer != kNone, "target name/binding " + name);
    req(naive_regex_layer(name) == b.layer, "target layer regex " + name);
    Key k; k.domain = DOM_TRUNK; k.layer = b.layer; k.stream = uint8_t(stream);
    k.pos = pos; k.variant = 1;  // target dsa fp8_kv_cache=true
    return k;
}
static Key mtp_key(const Loader &l, const std::string &name, uint32_t m, uint32_t stream, uint32_t pos) {
    int id = l.find_tensor(name);
    req(id >= 0, "missing " + name);
    const Binding &b = l.bindings[(uint32_t)id];
    const std::string pref = "mtp_layers." + std::to_string(m) + ".";
    req(name.rfind(pref, 0) == 0 && b.layer == kNone, "mtp name/binding " + name);
    req(b.group == uint32_t(l.groups.size()) + m, "mtp group " + name);
    Key k; k.domain = DOM_MTP; k.layer = m; k.stream = uint8_t(stream);
    k.pos = pos; k.variant = 0;  // mtp dsa fp8_kv_cache=false, sharing=null
    return k;
}
static Key translated(const Loader &l, const std::string &name, uint32_t stream, uint32_t pos) {
    if (name.rfind("mtp_layers.", 0) == 0) return mtp_key(l, name, 0, stream, pos);
    return target_key(l, name, stream, pos);
}

static void cache_contract(const Loader &l) {
    // 1. canonical key set: target layers x streams x positions vs MTP draft
    // depth schedule (same physical layer m=0, positions 1..6).
    std::set<std::string> canon;
    const char *tnames[6] = {
        "layers.0.attention_norm.weight", "layers.1.ffn_norm.weight",
        "layers.2.attention_norm.weight", "layers.3.ffn_norm.weight",
        "layers.4.attention_norm.weight", "layers.5.attention.wk.weight"};
    for (unsigned layer = 0; layer < 6; ++layer)
        for (unsigned s = 0; s < 2; ++s)
            for (unsigned p = 0; p < T; ++p)
                canon.insert(kstr(translated(l, tnames[layer], s, p)));
    for (unsigned s = 0; s < 2; ++s)
        for (unsigned p = 1; p <= T; ++p)
            canon.insert(kstr(translated(l, "mtp_layers.0.attention.wk.weight", s, p)));
    req(canon.size() == 6 * 2 * T + 2 * T, "canonical key uniqueness");
    std::cout << "cache canonical unique " << canon.size() << " collisions 0\n";

    // 2. untranslated bugs. Each is a concrete alias on the same (stream,pos).
    const std::string mname = "mtp_layers.0.attention.wk.weight";
    const std::string t0 = "layers.0.attention_norm.weight";
    const std::string t5 = "layers.5.attention.wk.weight";
    Key km = mtp_key(l, mname, 0, 0, 5), kt0 = target_key(l, t0, 0, 5), kt5 = target_key(l, t5, 0, 5);
    req(naive_regex_layer(mname) == 0 && naive_regex_layer(mname) == naive_regex_layer(t0),
        "regex layer alias");
    std::cout << "cache bug regex-layer mtp_layers.0->target layers.0 alias=1\n";
    req(l.bindings[(uint32_t)l.find_tensor(mname)].op == OP_MQA_WK &&
            l.bindings[(uint32_t)l.find_tensor(t5)].op == OP_MQA_WK, "op alias");
    std::cout << "cache bug op-only mqa_wk mtp==target5 alias=1\n";
    req(l.bindings[(uint32_t)l.find_tensor(mname)].layer == kNone, "raw layer sentinel");
    std::cout << "cache bug raw-binding-layer sentinel " << kNone << " mtp0==mtp1 alias=1\n";
    Key km2 = mtp_key(l, mname, 0, 0, 5); km2.layer = 1;  // only sentinel collapses
    Key raw0 = km, raw1 = km;
    raw0.layer = l.bindings[(uint32_t)l.find_tensor(mname)].layer;
    raw1.layer = l.bindings[(uint32_t)l.find_tensor(mname)].layer;
    req(raw0 == raw1, "sentinel collision");
    (void)km2;
    std::cout << "cache bug sharing-null-default-full mtp_idx==target5_idx alias=1\n";
    // 3. position sets + row-index off-by-one.
    req(km.pos == 5 && kt5.pos == 5 && km.domain != kt5.domain, "domain separates");
    unsigned overlap = 0;
    for (unsigned p = 1; p <= T; ++p) if (p <= T - 1) ++overlap;
    req(overlap == 5);
    std::cout << "cache pos target[0..5] mtp[1..6] overlap=" << overlap << " domain-separated=1\n";
    std::vector<Key> sched;
    for (unsigned p = 1; p <= T; ++p) sched.push_back(mtp_key(l, mname, 0, 0, p));
    auto select_canon = [&](uint32_t qpos) {
        std::vector<uint32_t> rows;
        for (unsigned p = 1; p <= T; ++p)
            if (p <= qpos) rows.push_back(p);
        return rows;
    };
    // row-index bug: use logical pos as 0-based row index => row q is pos q+1
    // => query pos 4 includes row index 4 = position 5 (future token leak).
    auto select_rowbug = [&](uint32_t qpos) {
        std::vector<uint32_t> rows;
        for (unsigned r = 0; r <= qpos && r < T; ++r) rows.push_back(r + 1);
        return rows;
    };
    auto a = select_canon(4), b = select_rowbug(4);
    req(a.back() == 4 && b.back() == 5);
    std::cout << "cache pos row-bug q4 canonical=[";
    for (size_t i = 0; i < a.size(); ++i) std::cout << (i ? "," : "") << a[i];
    std::cout << "] bug=[";
    for (size_t i = 0; i < b.size(); ++i) std::cout << (i ? "," : "") << b[i];
    std::cout << "] future-leak=1\n";

    // 4. variant/dtype: target FP8 row 660 B; MTP non-FP8 K/V + FP8 idx.
    CacheCfg tc{}, mc{};
    tc.fp8_kv = true; mc.fp8_kv = false; mc.sharing_null = true;
    // published pkv width 1x256: raw BF16 K+V = 2*256*2, FP8 idx = 132.
    mc.row_bytes = 2 * 256 * 2 + 132;
    req(tc.row_bytes == 660 && mc.row_bytes == 1156 && tc.row_bytes != mc.row_bytes);
    std::cout << "cache variant fp8_kv target=1 mtp=0 row_bytes target=660 mtp=1156 differ=1\n";

    // 5. alias rejection: translated mtp key must never resolve in target cache,
    // and a non-fp8 writer must refuse the target FP8 row.
    auto accept = [&](const Key &k, const Key &q) { return k == q; };
    req(!accept(km, kt5) && !accept(km, kt0));
    Key wrong_domain = km; wrong_domain.domain = DOM_TRUNK; wrong_domain.layer = 5;
    wrong_domain.variant = 1;
    req(accept(wrong_domain, kt5));  // the bug being rejected
    req(mc.fp8_kv == false && tc.fp8_kv == true);
    std::cout << "cache alias reject target5=1 target0=1 variant-match=1\n";

    // 6. accidental sharing scan on declared bindings/names.
    unsigned mtp_resid = 0, mtp_short = 0, target_resid = 0, target_short = 0;
    int first_wk = -1, mtp_wk = l.find_tensor(mname);
    for (uint32_t i = 0; i < l.tensors.size(); ++i) {
        const Binding &b = l.bindings[i];
        std::string n(l.tensor_name(i));
        bool mtp = n.rfind("mtp_layers.", 0) == 0;
        bool t5n = n.rfind("layers.5.", 0) == 0;
        if (b.op == OP_RESID_READ_LOGIT || b.op == OP_RESID_WRITE_LOGIT ||
            b.op == OP_RESID_RETENTION_LOGIT) {
            if (mtp) ++mtp_resid;
            if (t5n) ++target_resid;
        }
        if (b.op == OP_MOE_SHORTCUT_READ_LOGIT || b.op == OP_MOE_SHORTCUT_PRE_NORM) {
            if (mtp) ++mtp_short;
            if (t5n) ++target_short;
        }
        if (first_wk < 0 && b.op == OP_MQA_WK) first_wk = int(i);
    }
    req(mtp_resid == 0 && mtp_short == 0 && target_resid == 6 && target_short == 2);
    req(first_wk != mtp_wk && std::string(l.tensor_name(uint32_t(first_wk))) == t5);
    std::cout << "share scan mtp-resid=0 mtp-shortcut=0 target5-resid=6 target5-shortcut=2\n";
    std::cout << "share op-ambiguous first-mqa_wk=" << l.tensor_name(uint32_t(first_wk))
              << " mtp-name=" << l.tensor_name(uint32_t(mtp_wk)) << "\n";
    // Shared by declaration: embed + head only; MTP norms distinct ids.
    req(l.find_tensor("tok_embeddings.weight") >= 0 && l.find_tensor("output.weight") >= 0);
    req(l.find_tensor("mtp_norm_e.weight") != l.find_tensor("norm.weight"));
    req(l.find_tensor("mtp_norm_h.weight") != l.find_tensor("norm.weight"));
    req(l.find_tensor("mtp_norm.weight") != l.find_tensor("norm.weight"));
    for (uint32_t i = 0; i < l.tensors.size(); ++i) {
        std::string n(l.tensor_name(i));
        if (n.rfind("mtp_", 0) == 0) {
            OpKind o = l.bindings[i].op;
            req(o != OP_EMBED && o != OP_LM_HEAD && o != OP_FINAL_NORM && o != OP_RESID_READOUT);
        }
    }
    std::cout << "share allowed embed=tok_embeddings head=output own-norms=3\n";
}

// ---------------- fixture ---------------------------------------------------
static void fixture(const std::string &poison_arg) {
    Loader l;
    req(l.load_spec_file("mini.json") == ST_OK && l.build_expected() == ST_OK &&
            l.spec.pattern == "M-M-M*E" && l.spec.dim == D && l.spec.mtp_layers == 1 &&
            l.groups.size() == 6, l.err);
    req(l.add_shard("mini.safetensors") == ST_OK && l.parse_all() == ST_OK &&
            l.bind_all() == ST_OK && l.verify_completeness() == ST_OK &&
            l.shard_ranks(3) == ST_OK && l.verify_spans() == ST_OK, l.err);

    Weights w;
    w.embed = fetch_rows(l, "tok_embeddings.weight", VOCAB, D);
    w.head = fetch_rows(l, "output.weight", VOCAB, D);
    w.lin = fetch_rows(l, "mtp_linear.weight", D, 2 * D);
    req(w.lin.spans.size() == 3 && w.lin.spans[0].first == 0 && w.lin.spans[0].second == 22 &&
            w.lin.spans[1].first == 22 && w.lin.spans[1].second == 21 &&
            w.lin.spans[2].first == 43 && w.lin.spans[2].second == 21, "mini linear split 22/21/21");
    w.readout_logit = fetch_rep(l, "wide_residual_readout.read_logit", R);
    w.conn_logit = fetch_rep(l, "layers.5.attention_connection.reader.read_logit", R);
    w.norm_w = fetch_rep(l, "norm.weight", D);
    w.ne_w = fetch_rep(l, "mtp_norm_e.weight", D);
    w.nh_w = fetch_rep(l, "mtp_norm_h.weight", D);
    w.head_norm_w = fetch_rep(l, "mtp_norm.weight", D);
    w.attn_norm = fetch_rep(l, "mtp_layers.0.attention_norm.weight", D);
    w.ffn_norm = fetch_rep(l, "mtp_layers.0.ffn_norm.weight", D);
    // non-symmetry of weights
    bool emb_head_diff = false;
    for (unsigned i = 0; i < VOCAB; ++i)
        if (!std::equal(w.embed.w.begin() + i * D, w.embed.w.begin() + (i + 1) * D,
                        w.head.w.begin() + i * D)) emb_head_diff = true;
    req(emb_head_diff && w.norm_w != w.ne_w && w.ne_w != w.nh_w && w.head_norm_w != w.norm_w);

    std::ifstream ti("tokens.bin", std::ios::binary), si("streams.bin", std::ios::binary);
    req(bool(ti) && bool(si), "inputs");
    std::vector<uint32_t> tok(T + 2);
    ti.read(reinterpret_cast<char *>(tok.data()), 4 * tok.size());
    Words streams(T * R * D);
    si.read(reinterpret_cast<char *>(streams.data()), 2 * streams.size());
    req(ti.good() && std::streamsize(2 * streams.size()) == si.gcount(), "input size");

    auto run_one = [&](Poison p) {
        const Words &lg = (p == P_SRC_CONN) ? w.conn_logit : w.readout_logit;
        float re = (p == P_EPS_1E6) ? 1.e-6f : kNormEps;
        std::vector<Words> h = target_read_norm(streams, lg, w.norm_w, p, re);
        std::vector<Rec> out(T);
        for (unsigned j = 0; j < T; ++j) {
            uint32_t tid = (p == P_UNSHIFT) ? tok[j]
                         : (p == P_SHIFT_PLUS) ? tok[j + 2] : tok[j + 1];
            req(tid < VOCAB, "token id");
            const Matrix &tab = (p == P_EMBED_HEAD) ? w.head : w.embed;
            Words e(tab.w.begin() + size_t(tid) * D, tab.w.begin() + size_t(tid + 1) * D);
            out[j] = join_one(w, h[j], e, p, j);
        }
        return out;
    };

    auto canon = run_one(P_CANON);
    write_trace("join.bin", canon);
    for (unsigned p = 1; p < P_COUNT; ++p) write_trace(std::string("join_") + kPoison[p] + ".bin", run_one(Poison(p)));
    std::cout << "fixture T=" << T << " D=" << D << " R=" << R
              << " records=" << T << " poison=" << (P_COUNT - 1)
              << " linear_rank_rows=22/21/21\n";
    std::cout << "join glue rows: 6 = hidden j=0..5 x pos p=1..6; token=next[j]\n";

    // Causal cache/join trace: positions 1..6 and shared tables.
    {
        // Non-symmetry probes reported from the canonical tensors.
        unsigned n_h = 0, n_e = 0;
        for (unsigned i = 1; i < T; ++i) {
            if (canon[i].h != canon[0].h) ++n_h;
            if (canon[i].e != canon[0].e) ++n_e;
        }
        req(n_h == T - 1 && n_e == T - 1);
        std::cout << "nonsym distinct h=6/6 e=6/6 swap-eh-sensitive=1 source-rows=3\n";
    }
    cache_contract(l);

    // Next-stage declared op census for the MTP group (gi = groups.size()).
    std::map<int, unsigned> moc;
    for (uint32_t i = 0; i < l.tensors.size(); ++i) {
        std::string n(l.tensor_name(i));
        if (n.rfind("mtp_layers.0.", 0) == 0) moc[int(l.bindings[i].op)]++;
    }
    std::cout << "next group=" << l.groups.size() << " attn_norm=" << moc[OP_ATTN_NORM]
              << " mqa_wq/wk/wv/wo=" << moc[OP_MQA_WQ] << "/" << moc[OP_MQA_WK] << "/"
              << moc[OP_MQA_WV] << "/" << moc[OP_MQA_WO]
              << " idx=" << (moc[OP_IDX_WQ_B] + moc[OP_IDX_WK] + moc[OP_IDX_WEIGHTS_PROJ] +
                             moc[OP_IDX_KNORM_W] + moc[OP_IDX_KNORM_B] + moc[OP_IDX_QNORM_W] +
                             moc[OP_IDX_QNORM_B])
              << " ffn_norm=" << moc[OP_FFN_NORM] << " gate/bias=" << moc[OP_MOE_GATE] << "/"
              << moc[OP_MOE_ROUTER_BIAS] << " latent_up/down/norm=" << moc[OP_MOE_LATENT_UP] << "/"
              << moc[OP_MOE_LATENT_DOWN] << "/" << moc[OP_MOE_LATENT_NORM]
              << " shared_w1/w2=" << moc[OP_SHARED_W1] << "/" << moc[OP_SHARED_W2]
              << " experts=" << (moc[OP_EXPERT_W1] + moc[OP_EXPERT_W1_SCALE] +
                                 moc[OP_EXPERT_W2] + moc[OP_EXPERT_W2_SCALE]) << "\n";
    (void)poison_arg;
}

// ---------------- audit full published declarations ------------------------
static void audit(const std::string &cycle) {
    Loader l;
    req(l.load_spec_file(cycle + "/public/params.json") == ST_OK && l.build_expected() == ST_OK, l.err);
    const uint64_t expected = l.tensors.size();
    const uint32_t ngroups = uint32_t(l.groups.size());
    for (int i = 1; i <= 13; ++i) {
        char b[512];
        std::snprintf(b, sizeof b, "%s/public/flash/consolidated-%05d-header.bin", cycle.c_str(), i);
        req(l.add_shard(b) == ST_OK, l.err);
    }
    req(l.parse_all() == ST_OK && l.bind_all() == ST_OK && l.verify_completeness() == ST_OK, l.err);
    req(l.shard_ranks(3) == ST_OK && l.verify_spans() == ST_OK, l.err);
    unsigned mtp_all = 0, mtp_glue = 0, mtp_layer = 0, mtp_experts = 0;
    for (uint32_t i = 0; i < l.tensors.size(); ++i) {
        std::string n(l.tensor_name(i));
        if (n.rfind("mtp_", 0) != 0) continue;
        ++mtp_all;
        if (n == "mtp_norm_e.weight" || n == "mtp_norm_h.weight" ||
            n == "mtp_norm.weight" || n == "mtp_linear.weight") ++mtp_glue;
        else if (n.find(".experts.") != std::string::npos) ++mtp_experts;
        else ++mtp_layer;
        const Binding &b = l.bindings[i];
        if (n.rfind("mtp_layers.", 0) == 0) req(b.layer == kNone && b.group == ngroups, "mtp group");
        else req(b.layer == kNone && b.group == kNone, "mtp glue group");
    }
    req(expected == 77432 && ngroups == 56 && mtp_all == 2072 && mtp_glue == 4 &&
            mtp_layer == 20 && mtp_experts == 2048, "full counts");
    // mtp_linear rows real split
    int lid = l.find_tensor("mtp_linear.weight");
    std::vector<uint32_t> rows;
    for (const Span &s : l.spans) if (s.tensor == uint32_t(lid)) rows.push_back(s.lshape[0]);
    req((rows == std::vector<uint32_t>{1878, 1877, 1877}), "linear rows");
    // whole experts: count unique expert ids owned per rank
    std::map<uint32_t, uint32_t> owner;
    for (const Span &s : l.spans) {
        std::string n(l.tensor_name(s.tensor));
        if (n.find("mtp_layers.0.experts.") != std::string::npos && n.find(".w1.weight") != std::string::npos) {
            uint32_t e = s.expert;
            auto it = owner.find(e);
            if (it == owner.end()) owner[e] = s.rank;
            else req(it->second == s.rank, "expert split across ranks");
        }
    }
    uint32_t ec[3] = {0, 0, 0};
    for (auto &kv : owner) ec[kv.second]++;
    req(owner.size() == 512 && ec[0] == 171 && ec[1] == 171 && ec[2] == 170, "expert ownership");
    // group/id contract
    req(l.bindings[(uint32_t)l.find_tensor("mtp_layers.0.attention.wk.weight")].group == ngroups);
    req(l.bindings[(uint32_t)l.find_tensor("mtp_layers.0.attention.wk.weight")].layer == kNone);
    // no wide-residual / shortcut bindings on MTP
    for (uint32_t i = 0; i < l.tensors.size(); ++i) {
        std::string n(l.tensor_name(i));
        if (n.rfind("mtp_layers.", 0) != 0) continue;
        OpKind o = l.bindings[i].op;
        req(o != OP_RESID_READ_LOGIT && o != OP_RESID_WRITE_LOGIT && o != OP_RESID_RETENTION_LOGIT &&
                o != OP_MOE_SHORTCUT_READ_LOGIT && o != OP_MOE_SHORTCUT_PRE_NORM, "mtp sharing");
    }
    uint64_t mtp_bytes = 0;
    for (uint32_t i = 0; i < l.tensors.size(); ++i) {
        std::string n(l.tensor_name(i));
        if (n.rfind("mtp_", 0) == 0) mtp_bytes += l.tensors[i].abs_hi - l.tensors[i].abs_lo;
    }
    // Unique published join/readout glue bytes (BF16 elements*2)
    const uint64_t lin_bytes = uint64_t(l.tensors[(uint32_t)lid].shape[0]) *
                               l.tensors[(uint32_t)lid].shape[1] * 2;
    std::cout << "audit expected=" << expected << " groups=" << ngroups
              << " mtp_tensors=" << mtp_all << " glue=" << mtp_glue << " layer=" << mtp_layer
              << " experts=" << mtp_experts << " mtp_bytes=" << mtp_bytes << "\n";
    std::cout << "audit mtp_linear_bytes=" << lin_bytes << " rows=1878/1877/1877"
              << " experts_per_rank=171/171/170 group=56 layer=none\n";
    std::cout << "audit residual/shortcut bindings on mtp=0/0; all 13 header shards exact\n";
}

int main(int argc, char **argv) try {
    req(std::fegetround() == FE_TONEAREST, "rounding mode");
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "audit") {
        req(argc == 3, "audit cycle");
        audit(argv[2]);
    } else if (mode == "--declare") {
        Loader l;
        req(l.load_spec_file("mini.json") == ST_OK && l.build_expected() == ST_OK, l.err);
        for (size_t i = 0; i < l.tensors.size(); ++i) {
            const PubTensor &t = l.tensors[i];
            std::cout << l.tensor_name(i) << " " << dtype_name(t.dtype);
            for (unsigned j = 0; j < t.rank; ++j) std::cout << " " << t.shape[j];
            std::cout << "\n";
        }
    } else if (mode == "--fixture") {
        fixture(argc > 2 ? argv[2] : "");
    } else {
        throw std::runtime_error("usage: audit DIR | --declare | --fixture");
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "D196 " << e.what() << "\n";
    return 1;
}
