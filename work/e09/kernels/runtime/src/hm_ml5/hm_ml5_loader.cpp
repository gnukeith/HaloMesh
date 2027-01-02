// ML5 loader increment implementation.  See hm_ml5_loader.h for the contract.
#include "hm_ml5_loader.h"
#include "hm_ml5_json.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace hml5 {

namespace {
constexpr uint64_t kMaxHeaderBytes = 64ull << 20;
constexpr uint64_t kMaxTensors = 8ull << 20;
constexpr uint32_t kNone = 0xFFFFFFFFu;

bool mul_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return true;
    *out = a * b;
    return false;
}
bool add_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return true;
    *out = a + b;
    return false;
}
uint64_t fnv1a(std::string_view s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
std::string u64s(uint64_t v) { char b[32]; std::snprintf(b, sizeof b, "%llu", (unsigned long long)v); return b; }
} // namespace

const char *status_name(Status s) {
    switch (s) {
    case ST_OK: return "OK";
    case ST_ERR_IO: return "ERR_IO";
    case ST_ERR_SHORT_READ: return "ERR_SHORT_READ";
    case ST_ERR_NOT_SAFETENSORS: return "ERR_NOT_SAFETENSORS";
    case ST_ERR_HEADER_LEN: return "ERR_HEADER_LEN";
    case ST_ERR_JSON: return "ERR_JSON";
    case ST_ERR_DTYPE: return "ERR_DTYPE";
    case ST_ERR_SHAPE: return "ERR_SHAPE";
    case ST_ERR_RANGE: return "ERR_RANGE";
    case ST_ERR_OVERLAP: return "ERR_OVERLAP";
    case ST_ERR_ALIGN: return "ERR_ALIGN";
    case ST_ERR_DUP_NAME: return "ERR_DUP_NAME";
    case ST_ERR_UNSUPPORTED: return "ERR_UNSUPPORTED";
    case ST_ERR_MISSING: return "ERR_MISSING";
    case ST_ERR_EXTRA: return "ERR_EXTRA";
    case ST_ERR_ALIAS: return "ERR_ALIAS";
    case ST_ERR_SPEC: return "ERR_SPEC";
    case ST_ERR_SHARD_EMPTY: return "ERR_SHARD_EMPTY";
    case ST_ERR_LIMIT: return "ERR_LIMIT";
    case ST_ERR_ARITH: return "ERR_ARITH";
    case ST_ERR_VISION_UNSUPPORTED: return "ERR_VISION_UNSUPPORTED";
    case ST_ERR_COMPLETENESS: return "ERR_COMPLETENESS";
    case ST_ERR_STATE: return "ERR_STATE";
    }
    return "UNKNOWN";
}

const char *dtype_name(DType d) {
    switch (d) {
    case DT_BF16: return "BF16";
    case DT_F32: return "F32";
    case DT_U8: return "U8";
    default: return "UNSUPPORTED";
    }
}

uint32_t dtype_itemsize(DType d) {
    switch (d) {
    case DT_BF16: return 2;
    case DT_F32: return 4;
    case DT_U8: return 1;
    default: return 0;
    }
}

static const char *const kOpNames[OP_COUNT] = {
    "none", "embed", "final_norm", "lm_head", "resid_readout",
    "attn_norm", "ffn_norm",
    "resid_read_logit", "resid_write_logit", "resid_retention_logit",
    "mqa_wq", "mqa_wk", "mqa_wv", "mqa_wo",
    "idx_wq_b", "idx_wk", "idx_weights_proj",
    "idx_knorm_w", "idx_knorm_b", "idx_qnorm_w", "idx_qnorm_b",
    "gdp_wq", "gdp_wk", "gdp_wv", "gdp_wo", "gdp_wo_gate",
    "gdp_w_beta", "gdp_w_decay",
    "gdp_q_conv", "gdp_k_conv", "gdp_v_conv",
    "gdp_o_norm", "gdp_a_log", "gdp_dt_bias",
    "moe_gate", "moe_router_bias",
    "moe_latent_up", "moe_latent_down", "moe_latent_norm",
    "moe_shortcut_pre_norm", "moe_shortcut_read_logit",
    "shared_w1", "shared_w2",
    "expert_w1", "expert_w1_scale", "expert_w2", "expert_w2_scale",
    "dense_w1", "dense_w2",
    "mtp_eh_proj", "mtp_norm", "mtp_norm_e", "mtp_norm_h",
    "vision_ln_pre", "vision_patch_conv",
    "vision_attn_wq", "vision_attn_wk", "vision_attn_wv", "vision_attn_wo",
    "vision_attn_norm", "vision_ffn_w1", "vision_ffn_w2", "vision_ffn_w3",
    "vision_ffn_norm", "vision_patch_merger", "vision_pre_norm",
    "vision_adapter_in", "vision_adapter_out",
};

const char *op_name(OpKind k) { return k < OP_COUNT ? kOpNames[k] : "invalid"; }

Loader::~Loader() {
    for (Shard &s : shards) if (s.fd >= 0) { ::close(s.fd); s.fd = -1; }
}

Status Loader::fail(Status s, const std::string &msg) {
    st = s;
    err = msg;
    return s;
}

// ---------------------------------------------------------------- stage 0 --

static bool jget_u32(const JDoc &d, const JVal &obj, const char *key, uint32_t *out) {
    const int n = d.find(obj, key);
    if (n < 0) return false;
    const JVal &v = d.v[n];
    if (v.t != J_NUM || !v.isint || v.i < 0 || v.i > 0xFFFFFFFFll) return false;
    *out = (uint32_t)v.i;
    return true;
}

Status Loader::load_spec_file(const std::string &path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail(ST_ERR_IO, "cannot open params json: " + path);
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) { ::close(fd); return fail(ST_ERR_IO, "bad params json"); }
    std::string blob;
    blob.resize((size_t)sb.st_size);
    size_t got = 0;
    while (got < blob.size()) {
        const ssize_t r = ::pread(fd, blob.data() + got, blob.size() - got, (off_t)got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    ::close(fd);
    if (got != blob.size()) return fail(ST_ERR_SHORT_READ, "short read on params json");
    return load_spec_json(blob.data(), blob.size());
}

Status Loader::load_spec_json(const char *p, size_t n) {
    JDoc doc;
    std::string jerr;
    if (!doc.parse(p, n, &jerr)) return fail(ST_ERR_JSON, "params json: " + jerr);
    const JVal &root = doc.root();
    if (root.t != J_OBJ) return fail(ST_ERR_SPEC, "params json root is not an object");

    auto u32 = [&](const JVal &o, const char *k, uint32_t *out) {
        if (!jget_u32(doc, o, k, out)) { fail(ST_ERR_SPEC, std::string("params field ") + k + " missing or not a u32"); return false; }
        return true;
    };
    auto sub = [&](const JVal &o, const char *k, const JVal **out) {
        const int i = doc.find(o, k);
        if (i < 0 || doc.v[i].t != J_OBJ) { fail(ST_ERR_SPEC, std::string("params block ") + k + " missing"); return false; }
        *out = &doc.v[i];
        return true;
    };

    if (!u32(root, "dim", &spec.dim)) return st;
    if (!u32(root, "n_layers", &spec.n_layers)) return st;
    if (!u32(root, "vocab_size", &spec.vocab)) return st;
    if (!u32(root, "n_heads", &spec.n_heads)) return st;
    if (!u32(root, "head_dim", &spec.head_dim)) return st;
    if (!u32(root, "n_kv_heads", &spec.n_kv_heads)) return st;
    if (!u32(root, "hidden_dim", &spec.dense_hidden)) return st;
    {
        const int i = doc.find(root, "hybrid_layer_pattern");
        if (i < 0 || doc.v[i].t != J_STR) return fail(ST_ERR_SPEC, "hybrid_layer_pattern missing");
        spec.pattern.assign(doc.str(doc.v[i]));
    }
    {
        const int i = doc.find(root, "tied_embeddings");
        if (i < 0 || doc.v[i].t != J_BOOL) return fail(ST_ERR_SPEC, "tied_embeddings missing");
        spec.tied_embeddings = doc.v[i].b;
    }
    const JVal *moe = nullptr, *dsa = nullptr, *gdp = nullptr, *res = nullptr,
               *wr = nullptr, *mtp = nullptr, *vis = nullptr;
    if (!sub(root, "moe", &moe)) return st;
    if (!sub(root, "dsa", &dsa)) return st;
    if (!sub(root, "gdp", &gdp)) return st;
    if (!sub(root, "residual", &res)) return st;
    if (!sub(*res, "wide_residual", &wr)) return st;
    if (!sub(root, "mtp", &mtp)) return st;
    if (!sub(root, "vision_encoder", &vis)) return st;

    if (!u32(*moe, "num_experts", &spec.n_experts)) return st;
    if (!u32(*moe, "expert_hidden_dim", &spec.expert_hidden)) return st;
    if (!u32(*moe, "expert_latent_dim", &spec.expert_latent)) return st;
    if (!u32(*moe, "num_shared_experts", &spec.n_shared_experts)) return st;
    if (!u32(*dsa, "n_heads", &spec.dsa_heads)) return st;
    if (!u32(*dsa, "head_dim", &spec.dsa_head_dim)) return st;
    {
        const int i = doc.find(*dsa, "sharing");
        if (i >= 0 && doc.v[i].t == J_STR) spec.dsa_sharing.assign(doc.str(doc.v[i]));
    }
    if (!u32(*gdp, "n_qk_heads", &spec.gdp_qk_heads)) return st;
    if (!u32(*gdp, "n_v_heads", &spec.gdp_v_heads)) return st;
    if (!u32(*gdp, "qk_head_dim", &spec.gdp_qk_dim)) return st;
    if (!u32(*gdp, "v_head_dim", &spec.gdp_v_dim)) return st;
    if (!u32(*gdp, "num_householder", &spec.gdp_householder)) return st;
    if (!u32(*gdp, "conv_kernel_size", &spec.gdp_conv_k)) return st;
    if (!u32(*wr, "num_residuals", &spec.n_residuals)) return st;
    if (!u32(*mtp, "n_layers", &spec.mtp_layers)) return st;
    if (!u32(*vis, "num_hidden_layers", &spec.vis_layers)) return st;
    if (!u32(*vis, "hidden_size", &spec.vis_hidden)) return st;
    if (!u32(*vis, "intermediate_size", &spec.vis_inter)) return st;
    if (!u32(*vis, "num_channels", &spec.vis_channels)) return st;
    if (!u32(*vis, "patch_size", &spec.vis_patch)) return st;
    if (!u32(*vis, "spatial_merge_size", &spec.vis_merge)) return st;

    if (spec.dim == 0 || spec.vocab == 0 || spec.n_layers == 0)
        return fail(ST_ERR_SPEC, "degenerate geometry");
    if (spec.pattern.size() != spec.n_layers)
        return fail(ST_ERR_SPEC, "hybrid_layer_pattern length " + u64s(spec.pattern.size()) +
                                 " != n_layers " + u64s(spec.n_layers));
    if (spec.expert_latent % 32 != 0 || spec.expert_hidden % 32 != 0)
        return fail(ST_ERR_SPEC, "MXFP4 transport needs expert dims aligned to 32-element scale blocks");
    if (spec.expert_latent % 2 != 0 || spec.expert_hidden % 2 != 0)
        return fail(ST_ERR_SPEC, "MXFP4 packing needs even expert dims");
    return ST_OK;
}

uint32_t Loader::expect(const std::string &name, OpKind op, DType dt, const uint32_t *shape,
                        uint32_t ndim, Own own, uint8_t axis, uint8_t unit_kind,
                        uint32_t units, uint32_t unit_size, uint32_t heads, uint32_t hdim,
                        uint32_t layer, uint32_t group, uint32_t expert, bool forbid_col) {
    PubTensor t{};
    t.name_off = (uint32_t)names_.size();
    t.name_len = (uint32_t)name.size();
    names_ += name;
    t.dtype = dt;
    t.rank = (uint8_t)ndim;
    for (uint32_t k = 0; k < ndim && k < 4; ++k) t.shape[k] = shape[k];
    tensors.push_back(t);

    Binding b{};
    b.op = op;
    b.own = own;
    b.state = (own == OWN_UNUSED) ? BS_UNUSED : BS_BOUND;
    b.split_axis = axis;
    b.unit_kind = unit_kind;
    b.unit_count = units;
    b.unit_size = unit_size;
    b.n_heads = heads;
    b.head_dim = hdim;
    b.layer = layer;
    b.group = group;
    b.expert = expert;
    b.forbid_col_split = forbid_col ? 1 : 0;
    bindings.push_back(b);
    return (uint32_t)tensors.size() - 1;
}

void Loader::reindex() {
    size_t cap = 16;
    while (cap < tensors.size() * 2) cap <<= 1;
    name_index_.assign(cap, 0);
    const size_t mask = cap - 1;
    for (uint32_t id = 0; id < tensors.size(); ++id) {
        size_t h = (size_t)fnv1a(tensor_name(id)) & mask;
        while (name_index_[h] != 0) h = (h + 1) & mask;
        name_index_[h] = id + 1;
    }
}

int Loader::find_tensor(std::string_view name) const {
    if (name_index_.empty()) return -1;
    const size_t mask = name_index_.size() - 1;
    size_t h = (size_t)fnv1a(name) & mask;
    while (true) {
        const uint32_t v = name_index_[h];
        if (v == 0) return -1;
        if (tensor_name(v - 1) == name) return (int)(v - 1);
        h = (h + 1) & mask;
    }
}

Status Loader::build_expected() {
    tensors.clear();
    bindings.clear();
    names_.clear();
    groups.clear();
    spans.clear();

    const uint32_t D = spec.dim, R = spec.n_residuals;
    const uint32_t H = spec.gdp_householder;
    if (spec.n_residuals == 0) return fail(ST_ERR_SPEC, "num_residuals must be >= 1");

    auto shape1 = [](uint32_t a, uint32_t out[4]) { out[0] = a; };
    auto shape2 = [](uint32_t a, uint32_t b, uint32_t out[4]) { out[0] = a; out[1] = b; };

    // Replicated 1-D glue, used everywhere a full-width vector is required.
    auto glue = [&](const std::string &name, OpKind op, uint32_t n, uint32_t layer, uint32_t group) {
        uint32_t s[4] = {n, 0, 0, 0};
        expect(name, op, DT_BF16, s, 1, OWN_REPLICATE, 0, 0, 0, 0, 0, 0, layer, group, kNone, false);
    };
    // Same, but for components this increment declares unused.
    auto vglue = [&](const std::string &name, OpKind op, uint32_t n) {
        uint32_t s[4] = {n, 0, 0, 0};
        expect(name, op, DT_BF16, s, 1, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
    };
    auto resid3 = [&](const std::string &pre, uint32_t layer, uint32_t group) {
        glue(pre + "reader.read_logit", OP_RESID_READ_LOGIT, R, layer, group);
        glue(pre + "writer.write_logit", OP_RESID_WRITE_LOGIT, R, layer, group);
        glue(pre + "writer.discount.retention_logit", OP_RESID_RETENTION_LOGIT, R, layer, group);
    };

    // ---- pattern groups ---------------------------------------------------
    struct Group { uint32_t leader; uint32_t members; };
    std::vector<Group> gs;
    for (uint32_t i = 0; i < spec.n_layers;) {
        const char c = spec.pattern[i];
        if (c == 'M' || c == '*') {
            uint32_t m = 1;
            if (i + 1 < spec.n_layers && spec.pattern[i + 1] == 'E') m = 2;
            gs.push_back({i, m});
            i += m;
        } else if (c == '-') {
            gs.push_back({i, 1});
            i += 1;
        } else if (c == 'E') {
            return fail(ST_ERR_SPEC, "pattern position " + u64s(i) +
                                     " is 'E' with no preceding mixer sublayer");
        } else {
            return fail(ST_ERR_SPEC, std::string("unexpected pattern char '") + c + "'");
        }
    }

    for (uint32_t gi = 0; gi < gs.size(); ++gi) {
        const uint32_t p = gs[gi].leader;
        const char c = spec.pattern[p];
        const bool moe = gs[gi].members == 2;
        groups.push_back(p);
        const std::string L = "layers." + u64s(p) + ".";

        if (c == 'M' || c == '*') {
            glue(L + "attention_norm.weight", OP_ATTN_NORM, D, p, gi);
            resid3(L + "attention_connection.", p, gi);
        }
        if (c == 'M') {
            const uint32_t qk = spec.gdp_qk_heads * spec.gdp_qk_dim;
            const uint32_t vv = spec.gdp_v_heads * spec.gdp_v_dim;
            uint32_t s[4];
            shape2(qk, D, s);
            expect(L + "attention.wq.weight", OP_GDP_WQ, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_qk_heads, spec.gdp_qk_dim, spec.gdp_qk_heads, spec.gdp_qk_dim, p, gi, kNone, false);
            shape2(H * qk, D, s);
            expect(L + "attention.wk.weight", OP_GDP_WK, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_qk_heads, H * spec.gdp_qk_dim, spec.gdp_qk_heads, spec.gdp_qk_dim, p, gi, kNone, false);
            shape2(H * vv, D, s);
            expect(L + "attention.wv.weight", OP_GDP_WV, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, H * spec.gdp_v_dim, spec.gdp_v_heads, spec.gdp_v_dim, p, gi, kNone, false);
            shape2(D, vv, s);
            expect(L + "attention.wo.weight", OP_GDP_WO, DT_BF16, s, 2, OWN_COL_SPLIT, 2, 2,
                   spec.gdp_v_heads, spec.gdp_v_dim, spec.gdp_v_heads, spec.gdp_v_dim, p, gi, kNone, false);
            shape2(vv, D, s);
            expect(L + "attention.wo_gate.weight", OP_GDP_WO_GATE, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, spec.gdp_v_dim, spec.gdp_v_heads, spec.gdp_v_dim, p, gi, kNone, false);
            shape2(H * spec.gdp_v_heads, D, s);
            expect(L + "attention.w_beta.weight", OP_GDP_W_BETA, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, H, spec.gdp_v_heads, 1, p, gi, kNone, false);
            shape2(spec.gdp_v_heads, D, s);
            expect(L + "attention.w_decay.weight", OP_GDP_W_DECAY, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, 1, spec.gdp_v_heads, 1, p, gi, kNone, false);
            shape2(qk, spec.gdp_conv_k, s);
            expect(L + "attention.q_conv1d.weight", OP_GDP_Q_CONV, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_qk_heads, spec.gdp_qk_dim, spec.gdp_qk_heads, spec.gdp_qk_dim, p, gi, kNone, false);
            shape2(H * qk, spec.gdp_conv_k, s);
            expect(L + "attention.k_conv1d.weight", OP_GDP_K_CONV, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_qk_heads, H * spec.gdp_qk_dim, spec.gdp_qk_heads, spec.gdp_qk_dim, p, gi, kNone, false);
            shape2(H * vv, spec.gdp_conv_k, s);
            expect(L + "attention.v_conv1d.weight", OP_GDP_V_CONV, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, H * spec.gdp_v_dim, spec.gdp_v_heads, spec.gdp_v_dim, p, gi, kNone, false);
            shape1(vv, s);
            expect(L + "attention.o_norm.weight", OP_GDP_O_NORM, DT_BF16, s, 1, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, spec.gdp_v_dim, spec.gdp_v_heads, spec.gdp_v_dim, p, gi, kNone, false);
            shape1(spec.gdp_v_heads, s);
            expect(L + "attention.decay.A_log", OP_GDP_A_LOG, DT_BF16, s, 1, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, 1, spec.gdp_v_heads, 1, p, gi, kNone, false);
            expect(L + "attention.decay.dt_bias", OP_GDP_DT_BIAS, DT_BF16, s, 1, OWN_ROW_SPLIT, 1, 2,
                   spec.gdp_v_heads, 1, spec.gdp_v_heads, 1, p, gi, kNone, false);
        } else if (c == '*') {
            const uint32_t q = spec.n_heads * spec.head_dim;
            const uint32_t kv = spec.n_kv_heads * spec.head_dim;
            uint32_t s[4];
            shape2(q, D, s);
            expect(L + "attention.wq.weight", OP_MQA_WQ, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.n_heads, spec.head_dim, spec.n_heads, spec.head_dim, p, gi, kNone, false);
            shape2(kv, D, s);
            expect(L + "attention.wk.weight", OP_MQA_WK, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, p, gi, kNone, false);
            expect(L + "attention.wv.weight", OP_MQA_WV, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, p, gi, kNone, false);
            shape2(D, q, s);
            expect(L + "attention.wo.weight", OP_MQA_WO, DT_BF16, s, 2, OWN_COL_SPLIT, 2, 2,
                   spec.n_heads, spec.head_dim, spec.n_heads, spec.head_dim, p, gi, kNone, false);
            shape2(spec.dsa_heads * spec.dsa_head_dim, D, s);
            expect(L + "attention.indexer.wq_b.weight", OP_IDX_WQ_B, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.dsa_heads, spec.dsa_head_dim, spec.dsa_heads, spec.dsa_head_dim, p, gi, kNone, false);
            shape2(spec.dsa_head_dim, D, s);
            expect(L + "attention.indexer.wk.weight", OP_IDX_WK, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, p, gi, kNone, false);
            shape2(spec.dsa_heads, D, s);
            expect(L + "attention.indexer.weights_proj.weight", OP_IDX_WEIGHTS_PROJ, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 2, spec.dsa_heads, 1, spec.dsa_heads, 1, p, gi, kNone, false);
            glue(L + "attention.indexer.k_norm.weight", OP_IDX_KNORM_W, spec.dsa_head_dim, p, gi);
            glue(L + "attention.indexer.k_norm.bias", OP_IDX_KNORM_B, spec.dsa_head_dim, p, gi);
            glue(L + "attention.indexer.q_input_norm.weight", OP_IDX_QNORM_W, D, p, gi);
            glue(L + "attention.indexer.q_input_norm.bias", OP_IDX_QNORM_B, D, p, gi);
        }

        if (moe) {
            glue(L + "ffn_norm.weight", OP_FFN_NORM, D, p, gi);
            resid3(L + "ffn_connection.", p, gi);
            uint32_t s[4];
            shape2(spec.n_experts, D, s);
            expect(L + "gate.weight", OP_MOE_GATE, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, p, gi, kNone, false);
            shape1(spec.n_experts, s);
            expect(L + "router_biases", OP_MOE_ROUTER_BIAS, DT_F32, s, 1, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, p, gi, kNone, false);
            shape2(D, spec.expert_latent, s);
            expect(L + "routed_expert_up_proj.weight", OP_MOE_LATENT_UP, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 1, D, 1, 0, 0, p, gi, kNone, false);
            shape2(spec.expert_latent, D, s);
            expect(L + "routed_expert_down_proj.weight", OP_MOE_LATENT_DOWN, DT_BF16, s, 2,
                   OWN_COL_SPLIT, 2, 1, D, 1, 0, 0, p, gi, kNone, false);
            glue(L + "routed_expert_norm.weight", OP_MOE_LATENT_NORM, spec.expert_latent, p, gi);
            glue(L + "shortcut_moe_pre_norm.weight", OP_MOE_SHORTCUT_PRE_NORM, D, p, gi);
            glue(L + "shortcut_moe_reader.read_logit", OP_MOE_SHORTCUT_READ_LOGIT, R, p, gi);
            shape2(spec.expert_hidden, D, s);
            expect(L + "shared_experts.w1.weight", OP_SHARED_W1, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 1, spec.expert_hidden, 1, 0, 0, p, gi, kNone, false);
            shape2(D, spec.expert_hidden, s);
            expect(L + "shared_experts.w2.weight", OP_SHARED_W2, DT_BF16, s, 2,
                   OWN_COL_SPLIT, 2, 1, spec.expert_hidden, 1, 0, 0, p, gi, kNone, false);

            const uint32_t w1c = spec.expert_latent / 2, w1s = spec.expert_latent / 32;
            const uint32_t w2c = spec.expert_hidden / 2, w2s = spec.expert_hidden / 32;
            for (uint32_t e = 0; e < spec.n_experts; ++e) {
                const std::string E = L + "experts." + u64s(e) + ".";
                uint32_t a[4];
                shape2(spec.expert_hidden, w1c, a);
                const uint32_t id1 = expect(E + "w1.weight", OP_EXPERT_W1, DT_U8, a, 2,
                                            OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, p, gi, e, true);
                shape2(spec.expert_hidden, w1s, a);
                const uint32_t id1s = expect(E + "w1.weight_scale", OP_EXPERT_W1_SCALE, DT_U8, a, 2,
                                             OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, p, gi, e, true);
                shape2(spec.expert_latent, w2c, a);
                const uint32_t id2 = expect(E + "w2.weight", OP_EXPERT_W2, DT_U8, a, 2,
                                            OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, p, gi, e, true);
                shape2(spec.expert_latent, w2s, a);
                const uint32_t id2s = expect(E + "w2.weight_scale", OP_EXPERT_W2_SCALE, DT_U8, a, 2,
                                             OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, p, gi, e, true);
                bindings[id1].pair = id1s;
                bindings[id1s].pair = id1;
                bindings[id2].pair = id2s;
                bindings[id2s].pair = id2;
            }
        }

        if (c == '-') {
            uint32_t s[4];
            glue(L + "ffn_norm.weight", OP_FFN_NORM, D, p, gi);
            resid3(L + "ffn_connection.", p, gi);
            shape2(spec.dense_hidden, D, s);
            expect(L + "ffn.ffn.w1.weight", OP_DENSE_W1, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 1, spec.dense_hidden, 1, 0, 0, p, gi, kNone, false);
            shape2(D, spec.dense_hidden, s);
            expect(L + "ffn.ffn.w2.weight", OP_DENSE_W2, DT_BF16, s, 2,
                   OWN_COL_SPLIT, 2, 1, spec.dense_hidden, 1, 0, 0, p, gi, kNone, false);
        }
    }

    // ---- globals ----------------------------------------------------------
    {
        uint32_t s[4];
        shape2(spec.vocab, D, s);
        expect("tok_embeddings.weight", OP_EMBED, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 1,
               spec.vocab, 1, 0, 0, kNone, kNone, kNone, false);
        expect("output.weight", OP_LM_HEAD, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 1,
               spec.vocab, 1, 0, 0, kNone, kNone, kNone, false);
        glue("norm.weight", OP_FINAL_NORM, D, kNone, kNone);
        glue("wide_residual_readout.read_logit", OP_RESID_READOUT, R, kNone, kNone);
    }

    // ---- MTP --------------------------------------------------------------
    // Declared structural contract of this checkpoint family: the MTP block
    // carries no wide-residual glue and no shortcut-MoE reader.  A checkpoint
    // that publishes them fails completeness loudly instead of being guessed.
    if (spec.mtp_layers > 0) {
        glue("mtp_norm_e.weight", OP_MTP_NORM_E, D, kNone, kNone);
        glue("mtp_norm_h.weight", OP_MTP_NORM_H, D, kNone, kNone);
        glue("mtp_norm.weight", OP_MTP_NORM, D, kNone, kNone);
        uint32_t s[4];
        shape2(D, 2 * D, s);
        expect("mtp_linear.weight", OP_MTP_EH_PROJ, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 1,
               D, 1, 0, 0, kNone, kNone, kNone, false);
        for (uint32_t m = 0; m < spec.mtp_layers; ++m) {
            const std::string L = "mtp_layers." + u64s(m) + ".";
            const uint32_t gi = (uint32_t)groups.size() + m;
            glue(L + "attention_norm.weight", OP_ATTN_NORM, D, kNone, gi);
            const uint32_t q = spec.n_heads * spec.head_dim;
            const uint32_t kv = spec.n_kv_heads * spec.head_dim;
            shape2(q, D, s);
            expect(L + "attention.wq.weight", OP_MQA_WQ, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.n_heads, spec.head_dim, spec.n_heads, spec.head_dim, kNone, gi, kNone, false);
            shape2(kv, D, s);
            expect(L + "attention.wk.weight", OP_MQA_WK, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, kNone, gi, kNone, false);
            expect(L + "attention.wv.weight", OP_MQA_WV, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, kNone, gi, kNone, false);
            shape2(D, q, s);
            expect(L + "attention.wo.weight", OP_MQA_WO, DT_BF16, s, 2, OWN_COL_SPLIT, 2, 2,
                   spec.n_heads, spec.head_dim, spec.n_heads, spec.head_dim, kNone, gi, kNone, false);
            shape2(spec.dsa_heads * spec.dsa_head_dim, D, s);
            expect(L + "attention.indexer.wq_b.weight", OP_IDX_WQ_B, DT_BF16, s, 2, OWN_ROW_SPLIT, 1, 2,
                   spec.dsa_heads, spec.dsa_head_dim, spec.dsa_heads, spec.dsa_head_dim, kNone, gi, kNone, false);
            shape2(spec.dsa_head_dim, D, s);
            expect(L + "attention.indexer.wk.weight", OP_IDX_WK, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, kNone, gi, kNone, false);
            shape2(spec.dsa_heads, D, s);
            expect(L + "attention.indexer.weights_proj.weight", OP_IDX_WEIGHTS_PROJ, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 2, spec.dsa_heads, 1, spec.dsa_heads, 1, kNone, gi, kNone, false);
            glue(L + "attention.indexer.k_norm.weight", OP_IDX_KNORM_W, spec.dsa_head_dim, kNone, gi);
            glue(L + "attention.indexer.k_norm.bias", OP_IDX_KNORM_B, spec.dsa_head_dim, kNone, gi);
            glue(L + "attention.indexer.q_input_norm.weight", OP_IDX_QNORM_W, D, kNone, gi);
            glue(L + "attention.indexer.q_input_norm.bias", OP_IDX_QNORM_B, D, kNone, gi);
            glue(L + "ffn_norm.weight", OP_FFN_NORM, D, kNone, gi);
            shape2(spec.n_experts, D, s);
            expect(L + "gate.weight", OP_MOE_GATE, DT_BF16, s, 2, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, kNone, gi, kNone, false);
            shape1(spec.n_experts, s);
            expect(L + "router_biases", OP_MOE_ROUTER_BIAS, DT_F32, s, 1, OWN_REPLICATE, 0, 0,
                   0, 0, 0, 0, kNone, gi, kNone, false);
            shape2(D, spec.expert_latent, s);
            expect(L + "routed_expert_up_proj.weight", OP_MOE_LATENT_UP, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 1, D, 1, 0, 0, kNone, gi, kNone, false);
            shape2(spec.expert_latent, D, s);
            expect(L + "routed_expert_down_proj.weight", OP_MOE_LATENT_DOWN, DT_BF16, s, 2,
                   OWN_COL_SPLIT, 2, 1, D, 1, 0, 0, kNone, gi, kNone, false);
            glue(L + "routed_expert_norm.weight", OP_MOE_LATENT_NORM, spec.expert_latent, kNone, gi);
            shape2(spec.expert_hidden, D, s);
            expect(L + "shared_experts.w1.weight", OP_SHARED_W1, DT_BF16, s, 2,
                   OWN_ROW_SPLIT, 1, 1, spec.expert_hidden, 1, 0, 0, kNone, gi, kNone, false);
            shape2(D, spec.expert_hidden, s);
            expect(L + "shared_experts.w2.weight", OP_SHARED_W2, DT_BF16, s, 2,
                   OWN_COL_SPLIT, 2, 1, spec.expert_hidden, 1, 0, 0, kNone, gi, kNone, false);
            const uint32_t w1c = spec.expert_latent / 2, w1s = spec.expert_latent / 32;
            const uint32_t w2c = spec.expert_hidden / 2, w2s = spec.expert_hidden / 32;
            for (uint32_t e = 0; e < spec.n_experts; ++e) {
                const std::string E = L + "experts." + u64s(e) + ".";
                uint32_t a[4];
                shape2(spec.expert_hidden, w1c, a);
                const uint32_t id1 = expect(E + "w1.weight", OP_EXPERT_W1, DT_U8, a, 2,
                                            OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, kNone, gi, e, true);
                shape2(spec.expert_hidden, w1s, a);
                const uint32_t id1s = expect(E + "w1.weight_scale", OP_EXPERT_W1_SCALE, DT_U8, a, 2,
                                             OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, kNone, gi, e, true);
                shape2(spec.expert_latent, w2c, a);
                const uint32_t id2 = expect(E + "w2.weight", OP_EXPERT_W2, DT_U8, a, 2,
                                            OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, kNone, gi, e, true);
                shape2(spec.expert_latent, w2s, a);
                const uint32_t id2s = expect(E + "w2.weight_scale", OP_EXPERT_W2_SCALE, DT_U8, a, 2,
                                             OWN_EXPERT_SPLIT, 0, 3, spec.n_experts, 1, 0, 0, kNone, gi, e, true);
                bindings[id1].pair = id1s;
                bindings[id1s].pair = id1;
                bindings[id2].pair = id2s;
                bindings[id2s].pair = id2;
            }
        }
    }

    // ---- vision (published, declared UNUSED by this increment) -------------
    {
        uint32_t s[4];
        vglue("vision_encoder.ln_pre.weight", OP_VISION_LN_PRE, spec.vis_hidden);
        s[0] = spec.vis_hidden; s[1] = spec.vis_channels; s[2] = spec.vis_patch; s[3] = spec.vis_patch;
        expect("vision_encoder.patch_conv.weight", OP_VISION_PATCH_CONV, DT_BF16, s, 4,
               OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
        for (uint32_t v = 0; v < spec.vis_layers; ++v) {
            const std::string L = "vision_encoder.transformer.layers." + u64s(v) + ".";
            const uint32_t V = spec.vis_hidden, I = spec.vis_inter;
            shape2(V, V, s);
            expect(L + "attention.wq.weight", OP_VISION_ATTN_WQ, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            expect(L + "attention.wk.weight", OP_VISION_ATTN_WK, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            expect(L + "attention.wv.weight", OP_VISION_ATTN_WV, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            expect(L + "attention.wo.weight", OP_VISION_ATTN_WO, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            vglue(L + "attention_norm.weight", OP_VISION_ATTN_NORM, V);
            shape2(I, V, s);
            expect(L + "feed_forward.w1.weight", OP_VISION_FFN_W1, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            expect(L + "feed_forward.w3.weight", OP_VISION_FFN_W3, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            shape2(V, I, s);
            expect(L + "feed_forward.w2.weight", OP_VISION_FFN_W2, DT_BF16, s, 2, OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
            vglue(L + "ffn_norm.weight", OP_VISION_FFN_NORM, V);
        }
        shape2(spec.vis_hidden, spec.vis_hidden * spec.vis_merge * spec.vis_merge, s);
        expect("patch_merger.merging_layer.weight", OP_VISION_PATCH_MERGER, DT_BF16, s, 2,
               OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
        vglue("pre_mm_projector_norm.weight", OP_VISION_PRE_NORM, spec.vis_hidden);
        shape2(D, spec.vis_hidden, s);
        expect("vision_language_adapter.w_in.weight", OP_VISION_ADAPTER_IN, DT_BF16, s, 2,
               OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
        shape2(D, D, s);
        expect("vision_language_adapter.w_out.weight", OP_VISION_ADAPTER_OUT, DT_BF16, s, 2,
               OWN_UNUSED, 0, 0, 0, 0, 0, 0, kNone, kNone, kNone, false);
    }

    if (tensors.size() > kMaxTensors) return fail(ST_ERR_LIMIT, "expected tensor table too large");
    reindex();
    census.expected_tensors = tensors.size();
    return ST_OK;
}

static bool pread_exact(int fd, uint8_t *dst, uint64_t want, uint64_t off, uint64_t *got) {
    uint64_t done = 0;
    while (done < want) {
        const ssize_t r = ::pread(fd, dst + done, (size_t)(want - done), (off_t)(off + done));
        if (r < 0) { if (errno == EINTR) continue; *got = done; return false; }
        if (r == 0) break;
        done += (uint64_t)r;
    }
    *got = done;
    return done == want;
}

static uint64_t le64(const uint8_t *p) {
    uint64_t v = 0;
    for (int k = 7; k >= 0; --k) v = (v << 8) | p[k];
    return v;
}

// ------------------------------------------------------- stage 1: headers --

Status Loader::add_shard(const std::string &path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail(ST_ERR_IO, "cannot open shard: " + path);
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        ::close(fd);
        return fail(ST_ERR_IO, "shard is not a regular file: " + path);
    }
    Shard s;
    s.path = path;
    s.fd = fd;
    s.file_size = (uint64_t)sb.st_size;
    shards.push_back(s);
    return ST_OK;
}

void Loader::unpublish() {
    for (PubTensor &t : tensors) {
        t.shard = kNone;
        t.seen = 0;
        t.alias_of = kNone;
        t.off_lo = t.off_hi = t.abs_lo = t.abs_hi = 0;
    }
    spans.clear();
    published_bytes_ = 0;
    census.published_tensors = 0;
    census.published_bytes = 0;
    census.header_bytes_read = 0;
    census.payload_bytes_present = 0;
}

Status Loader::parse_shard(uint32_t si) {
    Shard &sh = shards[si];
    if (sh.fd < 0) return fail(ST_ERR_IO, "shard not open: " + sh.path);
    if (sh.file_size < 8)
        return fail(ST_ERR_SHORT_READ, "shard shorter than the 8-byte header length: " + sh.path);

    uint8_t pre[8];
    uint64_t got = 0;
    if (!pread_exact(sh.fd, pre, 8, 0, &got))
        return fail(ST_ERR_SHORT_READ, "short read on the 8-byte header length: " + sh.path);
    if (std::memcmp(pre, "GGUF", 4) == 0)
        return fail(ST_ERR_NOT_SAFETENSORS,
                    "GGUF container rejected; this loader reads Mistral safetensors only: " + sh.path);
    const uint64_t hlen = le64(pre);
    if (hlen == 0 || hlen > kMaxHeaderBytes)
        return fail(ST_ERR_HEADER_LEN, "implausible header length " + u64s(hlen) + ": " + sh.path);
    uint64_t base = 0;
    if (add_ovf(8, hlen, &base) || base > sh.file_size)
        return fail(ST_ERR_HEADER_LEN, "declared header does not fit the file: " + sh.path);

    std::vector<char> blob((size_t)hlen);
    if (!pread_exact(sh.fd, (uint8_t *)blob.data(), hlen, 8, &got))
        return fail(ST_ERR_SHORT_READ, "short read on the header body: " + sh.path);

    JDoc doc;
    std::string jerr;
    if (!doc.parse(blob.data(), blob.size(), &jerr))
        return fail(ST_ERR_JSON, "header json: " + jerr + " (" + sh.path + ")");
    const JVal &root = doc.root();
    if (root.t != J_OBJ) return fail(ST_ERR_JSON, "header root is not an object: " + sh.path);

    sh.header_len = hlen;
    sh.data_base = base;

    struct Range { uint64_t lo, hi; uint32_t id; };
    std::vector<Range> ranges;
    ranges.reserve(root.count);

    for (uint32_t k = 0; k < root.count; ++k) {
        const JMember &mm = doc.m[root.first + k];
        const std::string_view key(doc.arena.data() + mm.koff, mm.klen);
        if (key == "__metadata__") continue;
        const JVal &info = doc.v[mm.node];
        if (info.t != J_OBJ) return fail(ST_ERR_JSON, "tensor entry is not an object: " + std::string(key));
        if (info.count != 3)
            return fail(ST_ERR_JSON, "tensor entry must have exactly dtype/shape/data_offsets: " + std::string(key));

        const int dn = doc.find(info, "dtype");
        const int sn = doc.find(info, "shape");
        const int on = doc.find(info, "data_offsets");
        if (dn < 0 || sn < 0 || on < 0)
            return fail(ST_ERR_JSON, "tensor entry missing a required field: " + std::string(key));
        if (doc.v[dn].t != J_STR) return fail(ST_ERR_JSON, "dtype is not a string: " + std::string(key));

        const std::string_view dname = doc.str(doc.v[dn]);
        DType dt;
        if (dname == "BF16") dt = DT_BF16;
        else if (dname == "F32") dt = DT_F32;
        else if (dname == "U8") dt = DT_U8;
        else return fail(ST_ERR_DTYPE, "unsupported dtype '" + std::string(dname) + "' on " + std::string(key));

        const JVal &shp = doc.v[sn];
        if (shp.t != J_ARR || shp.count == 0)
            return fail(ST_ERR_SHAPE, "shape must be a non-empty array: " + std::string(key));
        if (shp.count > 4)
            return fail(ST_ERR_UNSUPPORTED, "rank " + u64s(shp.count) + " exceeds the supported rank 4: " + std::string(key));
        uint32_t shape[4] = {0, 0, 0, 0};
        uint64_t elements = 1;
        for (uint32_t a = 0; a < shp.count; ++a) {
            const JVal &d = doc.v[doc.e[shp.first + a]];
            if (d.t != J_NUM || !d.isint || d.i < 0 || d.i > 0xFFFFFFFFll)
                return fail(ST_ERR_SHAPE, "bad shape element: " + std::string(key));
            shape[a] = (uint32_t)d.i;
            if (mul_ovf(elements, shape[a], &elements))
                return fail(ST_ERR_ARITH, "element count overflow: " + std::string(key));
        }

        const JVal &off = doc.v[on];
        if (off.t != J_ARR || off.count != 2)
            return fail(ST_ERR_RANGE, "data_offsets must be a 2-element array: " + std::string(key));
        const JVal &o0 = doc.v[doc.e[off.first + 0]];
        const JVal &o1 = doc.v[doc.e[off.first + 1]];
        if (o0.t != J_NUM || !o0.isint || o0.i < 0 || o1.t != J_NUM || !o1.isint || o1.i < 0)
            return fail(ST_ERR_RANGE, "data_offsets must be non-negative integers: " + std::string(key));
        const uint64_t lo = (uint64_t)o0.i, hi = (uint64_t)o1.i;
        if (hi < lo) return fail(ST_ERR_RANGE, "data_offsets end before start: " + std::string(key));

        const uint32_t isz = dtype_itemsize(dt);
        uint64_t bytes = 0;
        if (mul_ovf(elements, isz, &bytes))
            return fail(ST_ERR_ARITH, "byte length overflow: " + std::string(key));
        if (hi - lo != bytes)
            return fail(ST_ERR_RANGE, "declared range " + u64s(hi - lo) + " != shape bytes " +
                                      u64s(bytes) + ": " + std::string(key));

        uint64_t abs_lo = 0, abs_hi = 0;
        if (add_ovf(base, lo, &abs_lo) || add_ovf(base, hi, &abs_hi))
            return fail(ST_ERR_ARITH, "absolute offset overflow: " + std::string(key));
        if (abs_lo % isz != 0)
            return fail(ST_ERR_ALIGN, "absolute offset " + u64s(abs_lo) + " is not " + u64s(isz) +
                                      "-byte aligned: " + std::string(key));

        const int id = find_tensor(key);
        if (id < 0)
            return fail(ST_ERR_EXTRA, "published tensor is not in the expected table: " + std::string(key));
        PubTensor &t = tensors[(uint32_t)id];
        if (t.seen)
            return fail(ST_ERR_DUP_NAME, "tensor published more than once: " + std::string(key));
        if (t.dtype != dt)
            return fail(ST_ERR_DTYPE, "dtype " + std::string(dname) + " differs from expected " +
                                      dtype_name(t.dtype) + ": " + std::string(key));
        if (t.rank != shp.count)
            return fail(ST_ERR_SHAPE, "rank differs from expected: " + std::string(key));
        for (uint32_t a = 0; a < shp.count; ++a)
            if (t.shape[a] != shape[a])
                return fail(ST_ERR_SHAPE, "shape differs from expected at dim " + u64s(a) + ": " + std::string(key));

        t.shard = si;
        t.off_lo = lo;
        t.off_hi = hi;
        t.abs_lo = abs_lo;
        t.abs_hi = abs_hi;
        t.seen = 1;
        ranges.push_back({lo, hi, (uint32_t)id});
        published_bytes_ += bytes;
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range &a, const Range &b) {
        if (a.lo != b.lo) return a.lo < b.lo;
        if (a.hi != b.hi) return a.hi < b.hi;
        return a.id < b.id;
    });
    uint64_t data_len = 0, max_hi = 0;
    for (size_t k = 0; k < ranges.size();) {
        size_t j = k + 1;
        while (j < ranges.size() && ranges[j].lo == ranges[k].lo && ranges[j].hi == ranges[k].hi) ++j;
        if (k > 0 && ranges[k].lo < max_hi)
            return fail(ST_ERR_OVERLAP, "overlapping published ranges in " + sh.path);
        // Identical ranges are an alias, not a conflict: both names bind to the
        // same published bytes and those bytes are counted once.
        if (j - k > 1)
            for (size_t q = k; q < j; ++q) tensors[ranges[q].id].alias_of = ranges[k].id;
        if (ranges[j - 1].hi > max_hi) max_hi = ranges[j - 1].hi;
        if (ranges[j - 1].hi > data_len) data_len = ranges[j - 1].hi;
        k = j;
    }
    sh.data_len = data_len;

    if (sh.file_size > sh.data_base) {
        if (sh.data_base + sh.data_len > sh.file_size)
            return fail(ST_ERR_RANGE, "payload is shorter than the declared ranges: " + sh.path);
        sh.header_only = false;
        census.payload_bytes_present += sh.file_size - sh.data_base;
    } else {
        sh.header_only = true;
    }
    census.header_bytes_read += 8 + hlen;
    return ST_OK;
}

Status Loader::parse_all() {
    if (tensors.empty()) return fail(ST_ERR_STATE, "build_expected() must run before parse_all()");
    if (shards.empty()) return fail(ST_ERR_STATE, "no shards registered");
    unpublish();
    census.header_bytes_read = 0;
    census.payload_bytes_present = 0;
    for (uint32_t si = 0; si < shards.size(); ++si) {
        const Status s = parse_shard(si);
        if (s != ST_OK) { unpublish(); return s; }   // publish nothing on failure
    }
    census.published_tensors = 0;
    for (const PubTensor &t : tensors) if (t.seen) ++census.published_tensors;
    census.published_bytes = published_bytes_;
    return ST_OK;
}

// ------------------------------------------------- stage 2: binding checks --

Status Loader::override_own(uint32_t id, Own own, uint8_t axis) {
    if (id >= tensors.size()) return fail(ST_ERR_LIMIT, "tensor id out of range");
    if (axis > 2) return fail(ST_ERR_LIMIT, "split axis must be 0, 1 or 2");
    Binding &b = bindings[id];
    const PubTensor &t = tensors[id];
    if (own == OWN_COL_SPLIT && (b.op == OP_EXPERT_W1_SCALE || b.op == OP_EXPERT_W2_SCALE))
        return fail(ST_ERR_UNSUPPORTED,
                    "refusing to split the scale axis: E8M0 blocks cover 32 unpacked elements");
    if ((own == OWN_ROW_SPLIT || own == OWN_COL_SPLIT) && axis == 0)
        return fail(ST_ERR_LIMIT, "a split ownership needs a split axis");
    if (own == OWN_COL_SPLIT && t.rank < 2)
        return fail(ST_ERR_SHAPE, "column split needs a rank >= 2 tensor");
    b.own = own;
    b.split_axis = axis;
    if (axis == 1 || axis == 2) {
        b.unit_kind = 1;
        b.unit_count = t.shape[axis - 1];
        b.unit_size = 1;
        b.n_heads = 0;
        b.head_dim = 0;
    } else if (own == OWN_EXPERT_SPLIT) {
        b.unit_kind = 3;
        b.unit_count = spec.n_experts;
        b.unit_size = 1;
    } else {
        b.unit_kind = 0;
        b.unit_count = 0;
        b.unit_size = 0;
    }
    b.state = (own == OWN_UNUSED) ? BS_UNUSED : BS_BOUND;
    return ST_OK;
}

Status Loader::bind_all() {
    if (spec.want_vision)
        return fail(ST_ERR_VISION_UNSUPPORTED,
                    "vision binding is not implemented in this increment; refusing to enable it");
    uint64_t bound = 0, unused = 0, unsup = 0;
    std::string first_unsup;
    for (uint32_t id = 0; id < tensors.size(); ++id) {
        Binding &b = bindings[id];
        if (b.op == OP_NONE) b.state = BS_UNSUPPORTED;
        if (b.state == BS_BOUND) ++bound;
        else if (b.state == BS_UNUSED) ++unused;
        else { if (!unsup) first_unsup = std::string(tensor_name(id)); ++unsup; }
    }
    census.bound = bound;
    census.unused = unused;
    census.unsupported = unsup;
    if (unsup)
        return fail(ST_ERR_UNSUPPORTED, u64s(unsup) + " tensors have no operation binding, first: " + first_unsup);

    // Weight <-> scale pairing: one E8M0 byte per 32 unpacked elements.
    for (uint32_t id = 0; id < tensors.size(); ++id) {
        const Binding &b = bindings[id];
        if (b.pair == kNone) continue;
        const bool self_is_scale = (b.op == OP_EXPERT_W1_SCALE || b.op == OP_EXPERT_W2_SCALE);
        const PubTensor &w = tensors[self_is_scale ? b.pair : id];
        const PubTensor &s = tensors[self_is_scale ? id : b.pair];
        if (w.rank != 2 || s.rank != 2)
            return fail(ST_ERR_SHAPE, "MXFP4 pair must be rank 2: " + std::string(tensor_name(id)));
        if (w.shape[0] != s.shape[0])
            return fail(ST_ERR_SHAPE, "scale rows differ from weight rows: " + std::string(tensor_name(id)));
        if ((uint64_t)s.shape[1] * 16ull != (uint64_t)w.shape[1])
            return fail(ST_ERR_SHAPE, "scale columns are not weight columns / 16: " + std::string(tensor_name(id)));
    }
    return ST_OK;
}

Status Loader::verify_completeness() {
    uint64_t missing = 0;
    std::string first;
    for (uint32_t id = 0; id < tensors.size(); ++id) {
        if (!tensors[id].seen) {
            if (!missing) first = std::string(tensor_name(id));
            ++missing;
        }
    }
    if (missing)
        return fail(ST_ERR_MISSING, u64s(missing) + " expected tensors are not published, first: " + first);

    uint64_t aliases = 0;
    for (const PubTensor &t : tensors) if (t.alias_of != kNone) ++aliases;
    census.aliases = aliases;

    const int te = find_tensor("tok_embeddings.weight");
    const int oh = find_tensor("output.weight");
    if (te >= 0 && oh >= 0) {
        const PubTensor &a = tensors[(uint32_t)te], &b = tensors[(uint32_t)oh];
        const bool aliased = a.shard == b.shard && a.off_lo == b.off_lo && a.off_hi == b.off_hi;
        if (aliased != spec.tied_embeddings)
            return fail(ST_ERR_ALIAS, std::string("tied_embeddings=") +
                                          (spec.tied_embeddings ? "true" : "false") +
                                          " but the embedding and head ranges are " +
                                          (aliased ? "identical" : "distinct"));
    }

    if (!spec.dsa_sharing.empty()) {
        std::vector<std::string_view> parts;
        std::string_view rest(spec.dsa_sharing);
        while (true) {
            const size_t c = rest.find(',');
            if (c == std::string_view::npos) { parts.push_back(rest); break; }
            parts.push_back(rest.substr(0, c));
            rest.remove_prefix(c + 1);
        }
        if (parts.size() != spec.n_layers)
            return fail(ST_ERR_SPEC, "dsa.sharing length does not match n_layers");
        for (uint32_t p = 0; p < spec.n_layers; ++p) {
            const bool full = parts[p] == "full";
            const bool star = spec.pattern[p] == '*';
            if (full != star)
                return fail(ST_ERR_SPEC, "dsa.sharing disagrees with the pattern at position " + u64s(p));
        }
    }

    census.published_tensors = 0;
    for (const PubTensor &t : tensors) if (t.seen) ++census.published_tensors;
    census.published_bytes = published_bytes_;
    if (census.published_tensors != census.expected_tensors)
        return fail(ST_ERR_COMPLETENESS, "published/expected tensor counts differ");
    return ST_OK;
}

// ------------------------------------------------- stage 3: rank-local spans --

Status Loader::shard_ranks(uint32_t ranks) {
    if (ranks == 0 || ranks > 8) return fail(ST_ERR_LIMIT, "ranks must be 1..8");
    if (census.published_tensors == 0) return fail(ST_ERR_STATE, "parse_all() must run first");
    spans.clear();
    census.ranks = ranks;
    for (uint32_t r = 0; r < 8; ++r) { census.rank_bytes[r] = 0; census.rank_runs[r] = 0; census.rank_spans[r] = 0; }

    for (uint32_t id = 0; id < tensors.size(); ++id) {
        const Binding &b = bindings[id];
        const PubTensor &t = tensors[id];
        if (b.state != BS_BOUND || b.own == OWN_UNUSED) continue;
        if (!t.seen) return fail(ST_ERR_STATE, "bound tensor is not published");
        const uint32_t isz = dtype_itemsize(t.dtype);
        if (isz == 0) return fail(ST_ERR_DTYPE, "bound tensor has no itemsize");
        const uint64_t bytes = t.abs_hi - t.abs_lo;

        uint64_t stride[4] = {0, 0, 0, 0};
        stride[t.rank - 1] = 1;
        for (int k = (int)t.rank - 2; k >= 0; --k) {
            if (mul_ovf(stride[k + 1], t.shape[k + 1], &stride[k]))
                return fail(ST_ERR_ARITH, "stride overflow");
        }

        auto emit = [&](uint32_t rank, uint64_t f_off, uint64_t run_bytes, uint32_t run_count,
                        uint64_t run_stride, const uint32_t *lshape, const uint32_t *start,
                        uint8_t axis, uint32_t head_first, uint32_t head_count) -> Status {
            Span s{};
            s.tensor = id;
            s.rank = rank;
            s.shard = t.shard;
            s.file_off = f_off;
            s.run_bytes = run_bytes;
            s.run_count = run_count;
            s.run_stride = run_stride;
            if (mul_ovf(run_bytes, run_count, &s.total_bytes))
                return fail(ST_ERR_ARITH, "span byte overflow");
            s.dtype = t.dtype;
            s.ndim = t.rank;
            for (uint32_t k = 0; k < 4; ++k) {
                s.shape[k] = t.shape[k];
                s.lshape[k] = lshape[k];
                s.start[k] = start[k];
                s.stride[k] = stride[k];
            }
            s.split_axis = axis;
            s.n_heads = b.n_heads;
            s.head_dim = b.head_dim;
            s.head_first = head_first;
            s.head_count = head_count;
            s.expert = b.expert;
            s.layer = b.layer;
            s.group = b.group;
            s.op = b.op;
            s.align = (uint16_t)isz;
            s.flags = SP_NONE;
            if (b.op == OP_EXPERT_W1_SCALE || b.op == OP_EXPERT_W2_SCALE) s.flags |= SP_SCALE;
            if (run_count > 1) s.flags |= SP_STRIDED;
            if (b.own == OWN_REPLICATE) s.flags |= SP_REPLICATED;
            if (t.alias_of != kNone) s.flags |= SP_ALIAS;
            if (s.file_off % isz != 0)
                return fail(ST_ERR_ALIGN, "span offset is not element aligned: " + std::string(tensor_name(id)));
            spans.push_back(s);
            census.rank_bytes[rank] += s.total_bytes;
            census.rank_runs[rank] += s.run_count;
            census.rank_spans[rank] += 1;
            return ST_OK;
        };

        uint32_t lshape[4] = {0, 0, 0, 0};
        uint32_t start[4] = {0, 0, 0, 0};
        for (uint32_t k = 0; k < 4; ++k) lshape[k] = t.shape[k];

        if (b.own == OWN_REPLICATE) {
            for (uint32_t r = 0; r < ranks; ++r) {
                const Status s = emit(r, t.abs_lo, bytes, 1, 0, lshape, start, 0, 0, 0);
                if (s != ST_OK) return s;
            }
            census.replicated_bytes += bytes;
            continue;
        }

        if (b.own == OWN_EXPERT_SPLIT) {
            const uint32_t units = b.unit_count;
            if (units == 0 || b.expert >= units)
                return fail(ST_ERR_SPEC, "expert id outside the declared expert count");
            const uint32_t base_u = units / ranks, rem_u = units % ranks;
            uint32_t cursor = 0, owner = kNone;
            for (uint32_t r = 0; r < ranks; ++r) {
                const uint32_t n = base_u + (r < rem_u ? 1u : 0u);
                if (b.expert >= cursor && b.expert < cursor + n) owner = r;
                cursor += n;
            }
            if (owner == kNone) return fail(ST_ERR_SPEC, "expert has no owning rank");
            const Status s = emit(owner, t.abs_lo, bytes, 1, 0, lshape, start, 0, 0, 0);
            if (s != ST_OK) return s;
            census.split_bytes += bytes;
            continue;
        }

        const uint32_t units = b.unit_count;
        if (units == 0) return fail(ST_ERR_SPEC, "split binding has no units");
        if (units < ranks)
            return fail(ST_ERR_SHARD_EMPTY, u64s(units) + " split units cannot cover " + u64s(ranks) +
                                           " ranks: " + std::string(tensor_name(id)));
        const uint32_t base_u = units / ranks, rem_u = units % ranks;
        uint32_t cursor = 0;
        for (uint32_t r = 0; r < ranks; ++r) {
            const uint32_t n = base_u + (r < rem_u ? 1u : 0u);
            if (n == 0)
                return fail(ST_ERR_SHARD_EMPTY, "rank " + u64s(r) + " would own no units of " +
                                                 std::string(tensor_name(id)));
            const uint64_t s_idx = (uint64_t)cursor * b.unit_size;
            const uint64_t l_idx = (uint64_t)n * b.unit_size;
            cursor += n;
            if (b.split_axis == 1) {
                if (s_idx + l_idx > t.shape[0]) return fail(ST_ERR_SHAPE, "row split exceeds dim 0");
                uint32_t ls[4] = {0, 0, 0, 0}, st[4] = {0, 0, 0, 0};
                for (uint32_t k = 0; k < 4; ++k) ls[k] = t.shape[k];
                ls[0] = (uint32_t)l_idx;
                st[0] = (uint32_t)s_idx;
                const uint64_t row_bytes = stride[0] * isz;
                uint64_t off = 0;
                if (mul_ovf(s_idx, row_bytes, &off) || add_ovf(t.abs_lo, off, &off))
                    return fail(ST_ERR_ARITH, "row span offset overflow");
                uint64_t rb = 0;
                if (mul_ovf(l_idx, row_bytes, &rb)) return fail(ST_ERR_ARITH, "row span length overflow");
                const Status s = emit(r, off, rb, 1, 0, ls, st, 1,
                                      b.unit_kind == 2 ? (uint32_t)(s_idx / b.unit_size) : 0,
                                      b.unit_kind == 2 ? n : 0);
                if (s != ST_OK) return s;
            } else if (b.split_axis == 2) {
                if (t.rank < 2) return fail(ST_ERR_SHAPE, "column split needs rank >= 2");
                if (s_idx + l_idx > t.shape[1]) return fail(ST_ERR_SHAPE, "column split exceeds dim 1");
                uint32_t ls[4] = {0, 0, 0, 0}, st[4] = {0, 0, 0, 0};
                for (uint32_t k = 0; k < 4; ++k) ls[k] = t.shape[k];
                ls[1] = (uint32_t)l_idx;
                st[1] = (uint32_t)s_idx;
                uint64_t off = 0;
                if (mul_ovf(s_idx, isz, &off) || add_ovf(t.abs_lo, off, &off))
                    return fail(ST_ERR_ARITH, "column span offset overflow");
                const uint64_t rb = l_idx * isz;
                const uint64_t run_stride = stride[0] * isz;
                const Status s = emit(r, off, rb, t.shape[0], run_stride, ls, st, 2,
                                      b.unit_kind == 2 ? (uint32_t)(s_idx / b.unit_size) : 0,
                                      b.unit_kind == 2 ? n : 0);
                if (s != ST_OK) return s;
            } else {
                return fail(ST_ERR_SPEC, "split binding has no axis");
            }
            census.split_bytes += (uint64_t)l_idx * (b.split_axis == 1 ? stride[0] * isz : isz) *
                                  (b.split_axis == 1 ? 1 : t.shape[0]);
        }
    }
    census.spans = spans.size();
    census.descriptor_bytes = (uint64_t)tensors.size() * sizeof(PubTensor) +
                              (uint64_t)bindings.size() * sizeof(Binding) +
                              (uint64_t)spans.size() * sizeof(Span) +
                              (uint64_t)names_.size() +
                              (uint64_t)name_index_.size() * sizeof(uint32_t);
    return ST_OK;
}

Status Loader::verify_spans() {
    if (spans.empty()) return fail(ST_ERR_STATE, "shard_ranks() must run first");
    std::vector<std::vector<const Span *>> by_tensor(tensors.size());
    for (const Span &s : spans) by_tensor[s.tensor].push_back(&s);

    // Every published tensor of one expert must land on the same rank: a
    // routed expert is useless if its weight and its scale are on two nodes.
    std::vector<uint32_t> owner(spec.n_experts, kNone);
    for (const Span &s : spans) {
        if (s.expert == kNone) continue;
        if (s.expert >= spec.n_experts) return fail(ST_ERR_SPEC, "span expert id out of range");
        if (owner[s.expert] == kNone) owner[s.expert] = s.rank;
        else if (owner[s.expert] != s.rank)
            return fail(ST_ERR_STATE, "expert " + u64s(s.expert) + " is split across ranks");
    }

    for (uint32_t id = 0; id < tensors.size(); ++id) {
        const Binding &b = bindings[id];
        const PubTensor &t = tensors[id];
        if (b.state != BS_BOUND || b.own == OWN_UNUSED) {
            if (!by_tensor[id].empty())
                return fail(ST_ERR_STATE, "unused tensor emitted spans: " + std::string(tensor_name(id)));
            continue;
        }
        const std::vector<const Span *> &v = by_tensor[id];
        if (v.empty()) return fail(ST_ERR_STATE, "bound tensor emitted no spans: " + std::string(tensor_name(id)));
        const uint64_t bytes = t.abs_hi - t.abs_lo;
        const uint32_t isz = dtype_itemsize(t.dtype);

        for (const Span *s : v) {
            if (s->shard != t.shard) return fail(ST_ERR_RANGE, "span points at the wrong shard");
            if (s->file_off < shards[s->shard].data_base)
                return fail(ST_ERR_RANGE, "span starts inside the header: " + std::string(tensor_name(id)));
            if (s->file_off % isz != 0) return fail(ST_ERR_ALIGN, "unaligned span");
            uint64_t last = 0;
            if (mul_ovf(s->run_stride, (uint64_t)s->run_count - 1, &last) ||
                add_ovf(s->file_off, last, &last) || add_ovf(last, s->run_bytes, &last))
                return fail(ST_ERR_ARITH, "span extent overflow");
            if (last > shards[s->shard].data_base + shards[s->shard].data_len)
                return fail(ST_ERR_RANGE, "span runs past the declared payload: " + std::string(tensor_name(id)));
        }

        if (b.own == OWN_REPLICATE) {
            if (v.size() != census.ranks) return fail(ST_ERR_STATE, "replicated tensor span count");
            for (const Span *s : v) {
                if (s->file_off != t.abs_lo || s->run_count != 1 || s->total_bytes != bytes)
                    return fail(ST_ERR_RANGE, "replicated span does not cover the tensor: " +
                                              std::string(tensor_name(id)));
            }
            continue;
        }
        if (b.own == OWN_EXPERT_SPLIT) {
            if (v.size() != 1) return fail(ST_ERR_STATE, "expert tensor emitted more than one span");
            if (v[0]->file_off != t.abs_lo || v[0]->total_bytes != bytes)
                return fail(ST_ERR_RANGE, "expert span does not cover the tensor");
            continue;
        }

        // Row / column split: the rank spans must tile the tensor exactly once.
        std::vector<const Span *> o = v;
        std::sort(o.begin(), o.end(), [](const Span *a, const Span *c) { return a->rank < c->rank; });
        if (o.size() != census.ranks) return fail(ST_ERR_STATE, "split tensor span count");
        uint64_t total = 0;
        for (const Span *s : o) total += s->total_bytes;
        if (total != bytes)
            return fail(ST_ERR_RANGE, "split spans cover " + u64s(total) + " of " + u64s(bytes) +
                                      " bytes: " + std::string(tensor_name(id)));

        if (b.split_axis == 1) {
            uint64_t cursor = t.abs_lo;
            for (const Span *s : o) {
                if (s->run_count != 1) return fail(ST_ERR_RANGE, "row split produced a strided span");
                if (s->file_off != cursor)
                    return fail(ST_ERR_RANGE, "row spans are not contiguous and ordered: " +
                                              std::string(tensor_name(id)));
                cursor += s->run_bytes;
            }
            if (cursor != t.abs_hi) return fail(ST_ERR_RANGE, "row spans do not end at the tensor end");
        } else {
            uint64_t col_cursor = 0;
            const uint64_t row_bytes = (uint64_t)t.shape[1] * isz;
            for (const Span *s : o) {
                if (s->run_count != t.shape[0])
                    return fail(ST_ERR_RANGE, "column span run count != rows: " + std::string(tensor_name(id)));
                if (s->run_stride != row_bytes)
                    return fail(ST_ERR_RANGE, "column span stride != row bytes: " + std::string(tensor_name(id)));
                if (s->start[1] != col_cursor)
                    return fail(ST_ERR_RANGE, "column spans are not ordered and adjacent: " +
                                              std::string(tensor_name(id)));
                if (s->file_off != t.abs_lo + col_cursor * isz)
                    return fail(ST_ERR_RANGE, "column span offset mismatch");
                if ((uint64_t)s->run_bytes != (uint64_t)s->lshape[1] * isz)
                    return fail(ST_ERR_RANGE, "column span run bytes mismatch");
                if (s->flags & SP_SCALE)
                    return fail(ST_ERR_UNSUPPORTED, "a scale tensor was split along its block axis");
                col_cursor += s->lshape[1];
            }
            if (col_cursor != t.shape[1])
                return fail(ST_ERR_RANGE, "column spans do not cover every column: " +
                                          std::string(tensor_name(id)));
        }
    }

    // Global byte accounting: nothing published may be silently dropped and no
    // byte may be counted twice beyond the declared replication.
    uint64_t unused_bytes = 0, bound_bytes = 0, span_total = 0;
    for (uint32_t id = 0; id < tensors.size(); ++id) {
        if (!tensors[id].seen) continue;
        const uint64_t b = tensors[id].abs_hi - tensors[id].abs_lo;
        if (bindings[id].state == BS_UNUSED) unused_bytes += b;
        else bound_bytes += b;
    }
    for (const Span &s : spans) span_total += s.total_bytes;
    if (bound_bytes != census.split_bytes + census.replicated_bytes)
        return fail(ST_ERR_COMPLETENESS, "split+replicated bytes do not equal the bound published bytes");
    if (unused_bytes + bound_bytes != published_bytes_)
        return fail(ST_ERR_COMPLETENESS, "published bytes are not fully accounted for");
    if (span_total != census.split_bytes + (uint64_t)census.ranks * census.replicated_bytes)
        return fail(ST_ERR_COMPLETENESS, "span bytes do not match the declared ownership");
    return ST_OK;
}

// --------------------------------------------------- stage 4: payload access --

void Loader::span_runs(uint32_t span_index, std::vector<std::pair<uint64_t, uint64_t>> *out) const {
    out->clear();
    if (span_index >= spans.size()) return;
    const Span &s = spans[span_index];
    for (uint32_t k = 0; k < s.run_count; ++k)
        out->emplace_back(s.file_off + (uint64_t)k * s.run_stride, s.run_bytes);
}

Status Loader::fetch(uint32_t span_index, uint8_t *dst, uint64_t cap, uint64_t *got) const {
    if (got) *got = 0;
    if (span_index >= spans.size()) return ST_ERR_LIMIT;
    const Span &s = spans[span_index];
    if (cap < s.total_bytes) return ST_ERR_LIMIT;
    const Shard &sh = shards[s.shard];
    if (sh.fd < 0) return ST_ERR_IO;
    if (sh.header_only) return ST_ERR_STATE;   // no payload was published for this shard
    uint64_t done = 0;
    for (uint32_t k = 0; k < s.run_count; ++k) {
        uint64_t off = 0;
        if (mul_ovf(s.run_stride, k, &off) || add_ovf(s.file_off, off, &off)) return ST_ERR_ARITH;
        uint64_t g = 0;
        if (!pread_exact(sh.fd, dst + done, s.run_bytes, off, &g)) {
            done += g;
            if (got) *got = done;
            return g == 0 ? ST_ERR_IO : ST_ERR_SHORT_READ;
        }
        done += s.run_bytes;
    }
    if (got) *got = done;
    return ST_OK;
}

} // namespace hml5
