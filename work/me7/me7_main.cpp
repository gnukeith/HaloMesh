// me7 harness: build the miniature published container, produce a120's
// per-head recurrent outputs, run the transition, hand the post-write streams
// to E11's interface, and run the E11 regression gate, the declared alternates
// and the adversarial controls.
//
//   me7_main <scratch-dir> [--set key=value]...
//
// Every unpinned decision must be named with --set or the run refuses.
#include "me7_stage.hpp"

#include "gdp.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace e11;

namespace {

struct Knob {
    const char *key;
    const char *def;
    const char *allowed;
    const char *why;
};

const Knob kKnobs[] = {
    {"wo_reduce", "fp32-fold", "fp32-fold bf16-elementwise descending tree",
     "the wo all-reduce (RowParallelLinear reduce_results / tensor_model_parallel_all_reduce) "
     "is not in the supplied excerpts: dtype, accumulation and rank order are unnamed"},
    {"wo_dot", "plain", "plain fma",
     "the o_proj apply() kernel is not supplied: its accumulation order and split-k are unnamed"},
    {"head_layout", "head-major", "head-major dim-major",
     "MistralGDPAttention.forward's reshape into the o_proj input is not supplied; the "
     "strongest qualified reference is sglang-nemotron_shortcut.txt:332-334"},
    {"update_cast", "bf16", "bf16 fp32-carry",
     "the update's dtype entering the write depends on the unnamed all-reduce dtype"},
    {"write_mode", "addcmul-one-round", "addcmul-one-round op-by-op-bf16 fused-fp32",
     "the write formula is pinned but ATen's addcmul opmath for bfloat16 is not in the "
     "supplied excerpts, so the number of roundings is unnamed"},
    {"gate_round", "bf16", "bf16 fp32",
     "the gates are pinned to .to(residuals.dtype); what that rounding does to the product "
     "is not supplied"},
    {"gate_sigmoid", "fp64", "fp64 fp32",
     "torch.sigmoid and tl.sigmoid implementations are not supplied"},
    {"read_mode", "plain", "plain fma fp32-factor",
     "the HIP-active torch matmul accumulation over the R streams is not supplied"},
    {"mix_cast", "bf16", "bf16 fp32",
     "both published paths round the mix to the weight dtype; the torch matmul's output "
     "dtype is inferred, not quoted"},
    {"norm_mode", "single-round", "single-round round-before-weight",
     "vllm layernorm.py is not in the supplied excerpts"},
    {"rsqrt_mode", "fp64", "fp64 fp32",
     "the active RMSNorm's rsqrt implementation is not supplied"},
};
const size_t kNumKnobs = sizeof(kKnobs) / sizeof(kKnobs[0]);

bool allowed_value(const Knob &k, const std::string &v) {
    std::string a = k.allowed, tok;
    for (size_t i = 0; i <= a.size(); i++) {
        if (i == a.size() || a[i] == ' ') {
            if (tok == v) return true;
            tok.clear();
        } else tok += a[i];
    }
    return false;
}

struct Choice {
    std::map<std::string, std::string> set;
    bool complete() const {
        for (size_t i = 0; i < kNumKnobs; i++)
            if (!set.count(kKnobs[i].key)) return false;
        return true;
    }
    std::string get(const char *k) const {
        auto it = set.find(k);
        return it == set.end() ? std::string() : it->second;
    }
};

// Miniature published spec.  Published head geometry (40 v-heads x 64) with
// E11's miniature width, and the smallest group that has a GDP mixer and a
// routed sublayer: pattern "ME", which is published layer 7's role.
const char *me7_spec() {
    return "{\"dim\":64,\"n_layers\":2,\"head_dim\":256,\"hidden_dim\":64,"
           "\"n_heads\":32,\"n_kv_heads\":1,\"vocab_size\":128,\"tied_embeddings\":false,"
           "\"norm_eps\":1e-05,"
           "\"hybrid_layer_pattern\":\"ME\","
           "\"dsa\":{\"n_heads\":8,\"head_dim\":128,\"sharing\":\"off,off\"},"
           "\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":3,\"expert_hidden_dim\":64,"
           "\"expert_latent_dim\":64,\"num_shared_experts\":1,\"routed_scale\":3.16},"
           "\"ffn_type\":\"squared_relu\",\"squared_relu_tanh_clamp_scale\":16.0,"
           "\"gdp\":{\"n_qk_heads\":40,\"n_v_heads\":40,\"qk_head_dim\":128,"
           "\"v_head_dim\":64,\"num_householder\":3,\"conv_kernel_size\":4},"
           "\"residual\":{\"wide_residual\":{\"num_residuals\":3,\"write_init_scale\":0.01,"
           "\"retention\":{\"init\":0.999,\"max_forget\":0.1}}},"
           "\"mtp\":{\"n_layers\":0},"
           "\"vision_encoder\":{\"num_hidden_layers\":0,\"hidden_size\":64,"
           "\"intermediate_size\":64,\"num_attention_heads\":2,\"num_channels\":3,"
           "\"patch_size\":14,\"spatial_merge_size\":2}}";
}

void push16(std::vector<uint8_t> *b, uint16_t v) {
    b->push_back(uint8_t(v & 0xFF));
    b->push_back(uint8_t((v >> 8) & 0xFF));
}
void push32(std::vector<uint8_t> *b, uint32_t v) {
    for (int k = 0; k < 4; k++) b->push_back(uint8_t((v >> (8 * k)) & 0xFF));
}

void set_bf16(Ent *e, const std::vector<float> &vals) {
    if (!e) throw std::logic_error("set_bf16: tensor missing from the expected table");
    if (e->bytes.size() != vals.size() * 2) throw std::length_error("set_bf16 size " + e->name);
    for (size_t i = 0; i < vals.size(); i++) {
        const uint16_t b = bf16(vals[i]);
        std::memcpy(&e->bytes[i * 2], &b, 2);
    }
}

// E11's generic fill, rescaled: the published o_proj weights are O(1) and a
// 896-term dot of +-8 integers would saturate this operator's range.
void rescale_bf16(Ent *e, float scale) {
    const uint64_t h = fnv1a(e->name);
    const size_t n = e->bytes.size() / 2;
    for (size_t i = 0; i < n; i++) {
        const int v = int((h + i * 7) % 17) - 8;
        const uint16_t b = bf16(float(v) * scale);
        std::memcpy(&e->bytes[i * 2], &b, 2);
    }
}

Ent *find_ent(std::vector<Ent> *ents, const std::string &name) {
    for (Ent &e : *ents)
        if (e.name == name) return &e;
    return nullptr;
}

void override_me7(std::vector<Ent> *ents) {
    Ent *wo = find_ent(ents, "layers.0.attention.wo.weight");
    if (!wo) throw std::logic_error("wo missing from the expected table");
    rescale_bf16(wo, 1.f / 2560.f);

    set_bf16(find_ent(ents, "layers.0.attention_connection.reader.read_logit"),
             {0.125f, -0.375f, 0.625f});
    set_bf16(find_ent(ents, "layers.0.attention_connection.writer.write_logit"),
             {0.5f, -0.25f, 1.0f});
    set_bf16(find_ent(ents, "layers.0.attention_connection.writer.discount.retention_logit"),
             {-0.5f, 0.75f, 0.0f});
    set_bf16(find_ent(ents, "layers.0.ffn_connection.reader.read_logit"),
             {0.25f, -0.75f, 1.5f});
    set_bf16(find_ent(ents, "layers.0.ffn_connection.writer.write_logit"),
             {-1.0f, 0.375f, 0.875f});
    set_bf16(find_ent(ents, "layers.0.ffn_connection.writer.discount.retention_logit"),
             {0.25f, -0.125f, 0.5f});

    Ent *fn = find_ent(ents, "layers.0.ffn_norm.weight");
    if (!fn) throw std::logic_error("ffn_norm missing from the expected table");
    std::vector<float> w(me7::kD);
    for (unsigned j = 0; j < me7::kD; j++) {
        const uint64_t h = fnv1a("fnw" + std::to_string(j));
        w[j] = 1.0f + (float(int(h % 1025)) - 512.f) / 2048.f;
    }
    set_bf16(fn, w);
}

// ---- a120 producer: the recurrent per-head outputs -----------------------
gdp_fixture::Params make_params(unsigned h) {
    gdp_fixture::Params p{};
    for (int c = 0; c < gdp_fixture::C; c++)
        for (int t = 0; t < 4; t++) {
            const uint64_t hh = fnv1a("tap" + std::to_string(h * 4096 + c * 4 + t));
            p.taps[c][t] = bf16((float(int(hh % 2049)) - 1024.f) / 4096.f);
        }
    p.log_a = bf16(0.5f + 0.01f * float(h % 7));
    p.bias = bf16(0.125f);
    for (int j = 0; j < gdp_fixture::V; j++) {
        const uint64_t hh = fnv1a("onw" + std::to_string(h * 128 + j));
        p.weight[j] = bf16(1.0f + (float(int(hh % 1025)) - 512.f) / 2048.f);
    }
    return p;
}

gdp_fixture::Projected make_projected(unsigned h, unsigned t) {
    gdp_fixture::Projected in{};
    for (int c = 0; c < gdp_fixture::C; c++) {
        const uint64_t hh = fnv1a("px" + std::to_string((h * 131 + t) * 1024 + c));
        in.x[c] = bf16((float(int(hh % 2049)) - 1024.f) / 2048.f);
    }
    for (int j = 0; j < gdp_fixture::V; j++) {
        const uint64_t hh = fnv1a("pz" + std::to_string((h * 131 + t) * 128 + j));
        in.z[j] = bf16((float(int(hh % 2049)) - 1024.f) / 1024.f);
    }
    for (int s = 0; s < gdp_fixture::slots; s++)
        in.b[s] = bf16((float(int(h % 5)) - 2.f) * 0.25f + 0.125f * float(s));
    in.a = bf16(0.25f + 0.125f * float((h + t) % 4));
    return in;
}

std::vector<uint16_t> produce_heads(unsigned *nonfinite) {
    std::vector<uint16_t> heads(size_t(me7::kT) * me7::kHeads * me7::kVDim, 0);
    *nonfinite = 0;
    for (unsigned h = 0; h < me7::kHeads; h++) {
        const gdp_fixture::Params p = make_params(h);
        gdp_fixture::State st{};
        for (unsigned t = 0; t < me7::kT; t++) {
            const gdp_fixture::Step s =
                gdp_fixture::candidate(p, make_projected(h, t), st, t);
            for (unsigned j = 0; j < me7::kVDim; j++) {
                const uint16_t b = s.output[j];
                heads[(size_t(t) * me7::kHeads + h) * me7::kVDim + j] = b;
                if ((uint32_t(b) << 16 & 0x7fffffffu) >= 0x7f800000u) (*nonfinite)++;
            }
            st = s.state;
        }
    }
    return heads;
}

std::vector<uint16_t> make_streams() {
    std::vector<uint16_t> s(size_t(me7::kT) * me7::kR * me7::kD, 0);
    for (unsigned t = 0; t < me7::kT; t++)
        for (unsigned r = 0; r < me7::kR; r++)
            for (unsigned j = 0; j < me7::kD; j++) {
                const uint64_t h = fnv1a("ms" + std::to_string((t * 7 + r) * 131 + j));
                s[(size_t(t) * me7::kR + r) * me7::kD + j] =
                    bf16((float(int(h % 2049)) - 1024.f) / 2048.f);
            }
    return s;
}

std::vector<uint8_t> pack_run(const me7::StageOut &o) {
    std::vector<uint8_t> b;
    for (uint16_t v : o.attn_out) push16(&b, v);
    for (uint16_t v : o.streams) push16(&b, v);
    for (uint16_t v : o.ffn_in) push16(&b, v);
    return b;
}

std::vector<uint8_t> pack_e11_epi(const EpiOut &o) {
    std::vector<uint8_t> b;
    auto pushv = [&](const std::vector<uint16_t> &v) {
        for (uint16_t x : v) push16(&b, x);
    };
    for (unsigned t = 0; t < kTokens; t++) {
        pushv(o.ffn_in[t]);
        pushv(o.mid[t]);
        pushv(o.shared_b[t]);
        pushv(o.routed_b[t]);
        pushv(o.comb_b[t]);
        pushv(o.streams[t]);
    }
    return b;
}

bool same16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t *at) {
    if (a.size() != b.size()) { *at = 0; return false; }
    for (size_t i = 0; i < a.size(); i++)
        if (a[i] != b[i]) { *at = i; return false; }
    *at = a.size();
    return true;
}

void report(const char *name, bool differs, const char *expect) {
    std::printf("%-42s %-8s expected %s\n", name, differs ? "DIFFERS" : "same", expect);
}

void print_ledger(const Choice &ch, bool rejected) {
    std::printf("\n-- decision ledger --\n");
    std::printf("%-14s %-22s %-10s %s\n", "key", "value", "status", "source / gap");
    std::printf("%-14s %-22s %-10s %s\n", "stream_dtype", "bf16", "PROVEN",
                "params.json has no residual_in_fp32; getattr(config,'residual_in_fp32',False)");
    std::printf("%-14s %-22s %-10s %s\n", "wo_shape", "[D,vv] col split", "PROVEN",
                "hm_ml5_loader.cpp:366-367 head units; header layers.7.attention.wo.weight 5632x2560");
    std::printf("%-14s %-22s %-10s %s\n", "write_formula", "addcmul", "PROVEN",
                "official-wide_residual.txt WideResidualConnection.write");
    std::printf("%-14s %-22s %-10s %s\n", "read_factor", ".to(dtype)", "PROVEN",
                "official-wide_residual.txt WideResidualReadout.read + fused kernel");
    std::printf("%-14s %-22s %-10s %s\n", "active_path", "torch fallback", "PROVEN",
                "wide_reads gates the fused kernel on current_platform.is_cuda()");
    std::printf("%-14s %-22s %-10s %s\n", "layer_wiring", "write_and_read", "PROVEN",
                "official-model.txt:569-575 attention write then ffn read");
    std::printf("%-14s %-22s %-10s %s\n", "first_gdp_moe", "layer 7", "PROVEN",
                "13 published header captures; 0 of 56 layer positions disagree with params.json");
    for (size_t i = 0; i < kNumKnobs; i++) {
        const Knob &k = kKnobs[i];
        const std::string v = ch.get(k.key);
        const bool have = !v.empty();
        std::printf("%-14s %-22s %-10s %s\n", k.key, have ? v.c_str() : "(unset)",
                    have ? "DECLARED" : "REJECT", k.why);
    }
    std::printf("%-14s %-22s %-10s %s\n", "spec_scalars", "missing", "GAP",
                "E09 Spec lacks norm_eps and wide_residual.retention.max_forget");
    std::printf("%-14s %-22s %-10s %s\n", "o_proj_gemm", "absent", "GAP",
                "no apply() kernel for attention.wo in the supplied excerpts");
    std::printf("%-14s %-22s %-10s %s\n", "gdp_out_reshape", "absent", "GAP",
                "MistralGDPAttention.forward is not in the supplied excerpts");
    if (rejected) std::printf("\nRESULT: REJECT - unpinned decisions were not named\n");
}

}  // namespace

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <scratch-dir> [--set key=value]...\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    Choice ch;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--set" && i + 1 < argc) {
            const std::string kv = argv[++i];
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "bad --set %s\n", kv.c_str()); return 2; }
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            bool known = false;
            for (size_t j = 0; j < kNumKnobs; j++)
                if (k == kKnobs[j].key) {
                    known = true;
                    if (!allowed_value(kKnobs[j], v)) {
                        std::fprintf(stderr, "value %s not allowed for %s (%s)\n", v.c_str(),
                                     k.c_str(), kKnobs[j].allowed);
                        return 2;
                    }
                }
            if (!known) { std::fprintf(stderr, "unknown key %s\n", k.c_str()); return 2; }
            ch.set[k] = v;
            continue;
        }
        std::fprintf(stderr, "unknown argument %s\n", a.c_str());
        return 2;
    }

    if (!ch.complete()) {
        print_ledger(ch, true);
        const std::string msg = "REJECT: unpinned decisions not named\n";
        write_all(dir + "/native_ledger.txt", std::vector<uint8_t>(msg.begin(), msg.end()));
        return 3;
    }

    // ---- fixture B: the miniature published container ----------------------
    {
        Loader L0;
        if (L0.load_spec_json(me7_spec(), std::strlen(me7_spec())) != ST_OK ||
            L0.build_expected() != ST_OK) {
            std::fprintf(stderr, "fixture spec: %s\n", L0.err.c_str());
            return 1;
        }
        std::vector<Ent> ents = ents_from_expected(L0);
        override_me7(&ents);
        if (!write_shard(dir + "/me7.safetensors", ents)) {
            std::fprintf(stderr, "shard write\n");
            return 1;
        }
        std::vector<uint8_t> spec(me7_spec(), me7_spec() + std::strlen(me7_spec()));
        if (!write_all(dir + "/me7_params.json", spec)) {
            std::fprintf(stderr, "params write\n");
            return 1;
        }
    }

    Loader L;
    auto stage = [&](Status s, const char *what) {
        if (s != ST_OK) {
            std::fprintf(stderr, "%s: %s (%s)\n", what, L.err.c_str(), status_name(s));
            return false;
        }
        return true;
    };
    if (!stage(L.load_spec_file(dir + "/me7_params.json"), "spec")) return 1;
    if (!stage(L.build_expected(), "expected")) return 1;
    if (!stage(L.add_shard(dir + "/me7.safetensors"), "add_shard")) return 1;
    if (!stage(L.parse_all(), "parse")) return 1;
    if (!stage(L.bind_all(), "bind")) return 1;
    if (!stage(L.verify_completeness(), "completeness")) return 1;
    if (!stage(L.shard_ranks(me7::kRanks), "shard")) return 1;
    if (!stage(L.verify_spans(), "verify_spans")) return 1;
    std::printf("published tensors %llu  bytes %llu  spans %llu\n",
                (unsigned long long)L.census.published_tensors,
                (unsigned long long)L.census.published_bytes,
                (unsigned long long)L.census.spans);

    // ---- rank-local wo blocks, from the loader's own spans ----------------
    std::vector<me7::WoBlock> wo(me7::kRanks);
    std::string desc = "me7 descriptors (rank-local wo blocks and glue)\n";
    {
        unsigned seen = 0;
        for (uint32_t si = 0; si < L.spans.size(); si++) {
            const Span &s = L.spans[si];
            if (s.op != OP_GDP_WO) continue;
            if (s.rank >= me7::kRanks) { std::fprintf(stderr, "wo rank out of range\n"); return 1; }
            me7::WoBlock &b = wo[s.rank];
            b.rank = s.rank;
            b.rows = s.lshape[0];
            b.cols = s.lshape[1];
            b.col0 = s.start[1];
            b.head_first = s.head_first;
            b.head_count = s.head_count;
            b.w.assign(size_t(b.rows) * b.cols, 0);
            uint64_t got = 0;
            if (L.fetch(si, reinterpret_cast<uint8_t *>(b.w.data()), b.w.size() * 2, &got) != ST_OK ||
                got != s.total_bytes) {
                std::fprintf(stderr, "wo fetch failed\n");
                return 1;
            }
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "wo r%u %s shape[%u,%u] local[%u,%u] start[%u,%u] heads[%u,%u) %llu B\n",
                          s.rank, std::string(L.tensor_name(s.tensor)).c_str(), s.shape[0], s.shape[1],
                          s.lshape[0], s.lshape[1], s.start[0], s.start[1], s.head_first,
                          s.head_first + s.head_count, (unsigned long long)s.total_bytes);
            desc += buf;
            seen++;
        }
        if (seen != me7::kRanks) { std::fprintf(stderr, "expected %u wo spans\n", me7::kRanks); return 1; }
    }

    // ---- glue, through E11's own fetcher ----------------------------------
    std::vector<Local> locals;
    std::string err;
    if (!fetch_locals(L, &locals, &err)) { std::fprintf(stderr, "epilogue fetch: %s\n", err.c_str()); return 1; }
    Glue glue_ffn, glue_attn;
    if (!load_glue(locals, &glue_ffn, &err, "ffn_connection")) {
        std::fprintf(stderr, "glue(ffn): %s\n", err.c_str());
        return 1;
    }
    if (!load_glue(locals, &glue_attn, &err, "attention_connection")) {
        std::fprintf(stderr, "glue(attn): %s\n", err.c_str());
        return 1;
    }
    me7::Glue g;
    g.attn_read = glue_attn.read_logit;
    g.attn_write = glue_attn.write_logit;
    g.attn_retention = glue_attn.retention_logit;
    g.ffn_read = glue_ffn.read_logit;
    g.ffn_write = glue_ffn.write_logit;
    g.ffn_retention = glue_ffn.retention_logit;
    g.ffn_norm = glue_ffn.ffn_norm;
    for (const Local &l : locals) {
        if (l.op != OP_RESID_READ_LOGIT && l.op != OP_RESID_WRITE_LOGIT &&
            l.op != OP_RESID_RETENTION_LOGIT && l.op != OP_FFN_NORM)
            continue;
        if (l.rank != 0) continue;
        char buf[256];
        std::snprintf(buf, sizeof buf, "glue %s dtype=%s shape[%u]\n", l.name.c_str(),
                      dtype_name(l.dt), l.lshape[0]);
        desc += buf;
    }
    write_all(dir + "/native_desc.txt", std::vector<uint8_t>(desc.begin(), desc.end()));
    std::printf("%s", desc.c_str());

    // ---- stage inputs ------------------------------------------------------
    unsigned nonfinite_heads = 0;
    me7::StageIn in;
    in.heads = produce_heads(&nonfinite_heads);
    in.streams = make_streams();
    std::printf("a120 per-head outputs: %zu words, non-finite %u\n", in.heads.size(),
                nonfinite_heads);
    {
        std::vector<uint8_t> b;
        b.insert(b.end(), {'M', '7', 'I', 'H'});
        push32(&b, me7::kT);
        push32(&b, me7::kHeads);
        push32(&b, me7::kVDim);
        for (uint16_t v : in.heads) push16(&b, v);
        write_all(dir + "/stage_in_heads.bin", b);
        std::vector<uint8_t> s;
        s.insert(s.end(), {'M', '7', 'I', 'S'});
        push32(&s, me7::kT);
        push32(&s, me7::kR);
        push32(&s, me7::kD);
        for (uint16_t v : in.streams) push16(&s, v);
        write_all(dir + "/stage_in_streams.bin", s);
    }

    // ---- declared run ------------------------------------------------------
    me7::StageCfg c;
    c.reduce_mode = ch.get("wo_reduce") == "bf16-elementwise" ? 1
                  : ch.get("wo_reduce") == "descending" ? 2
                  : ch.get("wo_reduce") == "tree" ? 3 : 0;
    c.dot_mode = ch.get("wo_dot") == "fma" ? 1 : 0;
    c.layout_mode = ch.get("head_layout") == "dim-major" ? 1 : 0;
    c.update_mode = ch.get("update_cast") == "fp32-carry" ? 1 : 0;
    c.write_mode = ch.get("write_mode") == "op-by-op-bf16" ? 1
                 : ch.get("write_mode") == "fused-fp32" ? 2 : 0;
    c.gate_round = ch.get("gate_round") == "fp32" ? 1 : 0;
    c.gate_sig = ch.get("gate_sigmoid") == "fp32" ? 1 : 0;
    c.read_mode = ch.get("read_mode") == "fma" ? 1 : ch.get("read_mode") == "fp32-factor" ? 2 : 0;
    c.mix_mode = ch.get("mix_cast") == "fp32" ? 1 : 0;
    c.norm_mode = ch.get("norm_mode") == "round-before-weight" ? 1 : 0;
    c.rsqrt_mode = ch.get("rsqrt_mode") == "fp32" ? 1 : 0;

    const me7::StageOut base = me7::run_stage(in, wo, g, c, me7::P_NONE);
    write_all(dir + "/native_attn_out.bin", [&] {
        std::vector<uint8_t> b;
        for (uint16_t v : base.attn_out) push16(&b, v);
        return b;
    }());
    write_all(dir + "/native_streams_out.bin", [&] {
        std::vector<uint8_t> b;
        for (uint16_t v : base.streams) push16(&b, v);
        return b;
    }());
    write_all(dir + "/native_ffn_in.bin", [&] {
        std::vector<uint8_t> b;
        for (uint16_t v : base.ffn_in) push16(&b, v);
        return b;
    }());
    write_all(dir + "/native_run.bin", pack_run(base));

    // ---- traffic -----------------------------------------------------------
    {
        const me7::Traffic &t = base.traffic;
        char buf[1024];
        std::snprintf(buf, sizeof buf,
                      "per call: weight_bytes=%llu\n"
                      "per %u tokens: head_bytes=%llu stream_read=%llu stream_write=%llu "
                      "stream_reread=%llu tmp=%llu reduce=%llu out=%llu\n",
                      (unsigned long long)t.weight_bytes, me7::kT,
                      (unsigned long long)t.head_bytes, (unsigned long long)t.stream_read_bytes,
                      (unsigned long long)t.stream_write_bytes,
                      (unsigned long long)t.stream_reread_bytes, (unsigned long long)t.tmp_bytes,
                      (unsigned long long)t.reduce_bytes, (unsigned long long)t.out_bytes);
        write_all(dir + "/native_traffic.txt", std::vector<uint8_t>(buf, buf + std::strlen(buf)));
        std::printf("%s", buf);
    }

    // ---- handoff into E11's interface -------------------------------------
    std::vector<Slot> slots;
    std::vector<float> bias;
    if (!build_ranks(L, &slots, &bias, &err)) { std::fprintf(stderr, "ranks: %s\n", err.c_str()); return 1; }
    const std::vector<RankCtx> ranks = ranks_of(slots, me7::kRanks);
    {
        Inputs e11_in = make_inputs();
        e11_in.streams = base.streams;
        Cfg rc;
        rc.s255 = S255_OFFICIAL_INF;
        rc.enforce_s255 = true;
        const PathOut routed = run_path(ranks, bias, e11_in, rc);
        if (routed.rejected) { std::fprintf(stderr, "routed path rejected: %s\n", routed.err.c_str()); return 1; }
        EpiCfg ec;   // E11's declared contract v1
        const EpiOut epi = run_epilogue(locals, glue_ffn, e11_in, routed, ec);
        if (epi.rejected) { std::fprintf(stderr, "epilogue rejected: %s\n", epi.err.c_str()); return 1; }
        std::vector<uint16_t> e11_ffn;
        for (unsigned t = 0; t < kTokens; t++)
            e11_ffn.insert(e11_ffn.end(), epi.ffn_in[t].begin(), epi.ffn_in[t].end());
        write_all(dir + "/native_e11_ffn_in.bin", [&] {
            std::vector<uint8_t> b;
            for (uint16_t v : e11_ffn) push16(&b, v);
            return b;
        }());
        size_t at = 0;
        const bool same = same16(e11_ffn, base.ffn_in, &at);
        std::printf("E11 interface handoff: ffn_in %s (%zu words%s)\n",
                    same ? "IDENTICAL" : "DIFFERS", e11_ffn.size(),
                    same ? "" : (", first differing word " + std::to_string(at)).c_str());
    }

    // ---- E11 regression gate on E11's own fixture -------------------------
    {
        Loader LA0;
        if (LA0.load_spec_json(mini_spec(), std::strlen(mini_spec())) != ST_OK ||
            LA0.build_expected() != ST_OK) {
            std::fprintf(stderr, "E11 fixture spec: %s\n", LA0.err.c_str());
            return 1;
        }
        const std::vector<Ent> ents = ents_from_expected(LA0);
        if (!write_shard(dir + "/e11.safetensors", ents)) {
            std::fprintf(stderr, "E11 shard write\n");
            return 1;
        }
        std::vector<uint8_t> spec(mini_spec(), mini_spec() + std::strlen(mini_spec()));
        if (!write_all(dir + "/e11_params.json", spec)) {
            std::fprintf(stderr, "E11 params write\n");
            return 1;
        }
        Loader LA;
        auto stageA = [&](Status s, const char *what) {
            if (s != ST_OK) {
                std::fprintf(stderr, "E11 %s: %s (%s)\n", what, LA.err.c_str(), status_name(s));
                return false;
            }
            return true;
        };
        if (!stageA(LA.load_spec_file(dir + "/e11_params.json"), "spec")) return 1;
        if (!stageA(LA.build_expected(), "expected")) return 1;
        if (!stageA(LA.add_shard(dir + "/e11.safetensors"), "add_shard")) return 1;
        if (!stageA(LA.parse_all(), "parse")) return 1;
        if (!stageA(LA.bind_all(), "bind")) return 1;
        if (!stageA(LA.verify_completeness(), "completeness")) return 1;
        if (!stageA(LA.shard_ranks(kRanks), "shard")) return 1;
        if (!stageA(LA.verify_spans(), "verify_spans")) return 1;

        std::vector<Slot> slotsA;
        std::vector<float> biasA;
        if (!build_ranks(LA, &slotsA, &biasA, &err)) { std::fprintf(stderr, "E11 ranks: %s\n", err.c_str()); return 1; }
        const std::vector<RankCtx> ranksA = ranks_of(slotsA, kRanks);
        std::vector<Local> localsA;
        if (!fetch_locals(LA, &localsA, &err)) { std::fprintf(stderr, "E11 fetch: %s\n", err.c_str()); return 1; }
        Glue glueA;
        if (!load_glue(localsA, &glueA, &err, "ffn_connection")) {
            std::fprintf(stderr, "E11 glue: %s\n", err.c_str());
            return 1;
        }
        const Inputs inA = make_inputs();
        Cfg rc;
        rc.s255 = S255_OFFICIAL_INF;
        rc.enforce_s255 = true;
        const PathOut routedA = run_path(ranksA, biasA, inA, rc);
        if (routedA.rejected) { std::fprintf(stderr, "E11 routed rejected: %s\n", routedA.err.c_str()); return 1; }
        EpiCfg ec;   // E11's declared contract v1
        const EpiOut epiA = run_epilogue(localsA, glueA, inA, routedA, ec);
        if (epiA.rejected) { std::fprintf(stderr, "E11 epilogue rejected: %s\n", epiA.err.c_str()); return 1; }
        const std::vector<uint8_t> packed = pack_e11_epi(epiA);
        write_all(dir + "/native_e11_gate_epi.bin", packed);
        std::vector<uint8_t> ob;
        for (unsigned t = 0; t < kTokensE10; t++) {
            for (float f : routedA.y[t]) {
                const uint32_t u = bits_of(f);
                for (int k = 0; k < 4; k++) ob.push_back(uint8_t((u >> (8 * k)) & 0xFF));
            }
            for (uint16_t b : routedA.yb[t]) push16(&ob, b);
        }
        write_all(dir + "/native_e11_gate_e10_out.bin", ob);
        std::printf("E11 gate artifacts written: epi %zu bytes, e10_out %zu bytes\n",
                    packed.size(), ob.size());
    }

    // ---- declared alternates ----------------------------------------------
    std::printf("\n-- declared alternates (one knob changed) --\n");
    {
        struct Alt { const char *name; int knob; int value; };
        const Alt alts[] = {
            {"wo_reduce_bf16", 0, 1}, {"wo_reduce_descending", 0, 2}, {"wo_reduce_tree", 0, 3},
            {"wo_dot_fma", 1, 1}, {"head_layout_dim_major", 2, 1}, {"update_fp32_carry", 3, 1},
            {"write_op_by_op", 4, 1}, {"write_fused_fp32", 4, 2}, {"gate_round_fp32", 5, 1},
            {"gate_sigmoid_fp32", 6, 1}, {"read_fma", 7, 1}, {"read_fp32_factor", 7, 2},
            {"mix_fp32", 8, 1}, {"norm_round_before_weight", 9, 1}, {"rsqrt_fp32", 10, 1},
        };
        for (const Alt &a : alts) {
            me7::StageCfg d = c;
            switch (a.knob) {
                case 0: d.reduce_mode = a.value; break;
                case 1: d.dot_mode = a.value; break;
                case 2: d.layout_mode = a.value; break;
                case 3: d.update_mode = a.value; break;
                case 4: d.write_mode = a.value; break;
                case 5: d.gate_round = a.value; break;
                case 6: d.gate_sig = a.value; break;
                case 7: d.read_mode = a.value; break;
                case 8: d.mix_mode = a.value; break;
                case 9: d.norm_mode = a.value; break;
                default: d.rsqrt_mode = a.value; break;
            }
            const me7::StageOut o = me7::run_stage(in, wo, g, d, me7::P_NONE);
            write_all(dir + "/native_alt_" + a.name + ".bin", pack_run(o));
            size_t at = 0;
            const bool same = same16(o.attn_out, base.attn_out, &at) &&
                              same16(o.streams, base.streams, &at) &&
                              same16(o.ffn_in, base.ffn_in, &at);
            report(a.name, !same, "report");
        }
    }

    // ---- adversarial controls ---------------------------------------------
    std::printf("\n-- adversarial controls (each must change the result or be refused) --\n");
    for (int pi = 1; pi < me7::P_COUNT; pi++) {
        const me7::Poison p = me7::Poison(pi);
        const me7::StageOut o = me7::run_stage(in, wo, g, c, p);
        write_all(dir + "/native_poison_" + me7::poison_name(p) + ".bin", pack_run(o));
        size_t at = 0;
        const bool same = same16(o.attn_out, base.attn_out, &at) &&
                          same16(o.streams, base.streams, &at) &&
                          same16(o.ffn_in, base.ffn_in, &at);
        report(me7::poison_name(p), !same, "DIFFERS");
    }
    {
        // Fixture-level stale stream: token t takes token t-1's stream 1 row.
        me7::StageIn stale = in;
        for (unsigned t = 1; t < me7::kT; t++)
            for (unsigned j = 0; j < me7::kD; j++)
                stale.streams[(size_t(t) * me7::kR + 1) * me7::kD + j] =
                    in.streams[(size_t(t - 1) * me7::kR + 1) * me7::kD + j];
        const me7::StageOut o = me7::run_stage(stale, wo, g, c, me7::P_NONE);
        write_all(dir + "/native_poison_stale-fixture-stream.bin", pack_run(o));
        size_t at = 0;
        report("stale-fixture-stream",
               !(same16(o.attn_out, base.attn_out, &at) && same16(o.streams, base.streams, &at) &&
                 same16(o.ffn_in, base.ffn_in, &at)),
               "DIFFERS");
    }
    {
        // One NaN and one +inf inside stream 1 of token 4, as E11's fixture does.
        me7::StageIn bad = in;
        bad.streams[(size_t(4) * me7::kR + 1) * me7::kD + 5] = 0x7fc0;
        bad.streams[(size_t(4) * me7::kR + 1) * me7::kD + 6] = 0x7f80;
        const me7::StageOut o = me7::run_stage(bad, wo, g, c, me7::P_NONE);
        write_all(dir + "/native_poison_nonfinite-stream.bin", pack_run(o));
        unsigned nf = 0;
        for (uint16_t v : o.ffn_in)
            if ((uint32_t(v) << 16 & 0x7fffffffu) >= 0x7f800000u) nf++;
        std::printf("%-42s %-8s %u of %zu ffn_in words non-finite\n", "nonfinite-stream",
                    nf ? "DIFFERS" : "same", nf, o.ffn_in.size());
    }

    // ---- transposed wo publication: the loader must refuse it -------------
    {
        Loader LT;
        if (LT.load_spec_json(me7_spec(), std::strlen(me7_spec())) != ST_OK ||
            LT.build_expected() != ST_OK) {
            std::fprintf(stderr, "transpose fixture spec: %s\n", LT.err.c_str());
            return 1;
        }
        std::vector<Ent> ents = ents_from_expected(LT);
        override_me7(&ents);
        Ent *wop = find_ent(&ents, "layers.0.attention.wo.weight");
        if (!wop || wop->shape.size() != 2) { std::fprintf(stderr, "transpose fixture\n"); return 1; }
        std::swap(wop->shape[0], wop->shape[1]);
        if (!write_shard(dir + "/me7_transposed.safetensors", ents)) {
            std::fprintf(stderr, "transpose shard write\n");
            return 1;
        }
        std::vector<uint8_t> spec(me7_spec(), me7_spec() + std::strlen(me7_spec()));
        if (!write_all(dir + "/me7_params.json", spec)) {
            std::fprintf(stderr, "transpose params write\n");
            return 1;
        }
        Loader L2;
        const char *steps[] = {"spec", "expected", "add_shard", "parse", "bind", "completeness",
                               "shard", "verify_spans"};
        Status s = L2.load_spec_file(dir + "/me7_params.json");
        int idx = 0;
        while (s == ST_OK && idx < 8) {
            const std::string what = steps[idx];
            if (what == "expected") s = L2.build_expected();
            else if (what == "add_shard") s = L2.add_shard(dir + "/me7_transposed.safetensors");
            else if (what == "parse") s = L2.parse_all();
            else if (what == "bind") s = L2.bind_all();
            else if (what == "completeness") s = L2.verify_completeness();
            else if (what == "shard") s = L2.shard_ranks(me7::kRanks);
            else if (what == "verify_spans") s = L2.verify_spans();
            if (s == ST_OK) idx++;
        }
        const char *where = idx < 8 ? steps[idx] : "none";
        std::printf("%-42s %-8s refused at %s: %s (%s)\n", "wo-transposed-publication",
                    s != ST_OK ? "REFUSED" : "ACCEPTED", where, L2.err.c_str(), status_name(s));
        const std::string line = std::string("wo-transposed-publication ") +
                                 (s != ST_OK ? "REFUSED" : "ACCEPTED") + " at " + where + ": " +
                                 L2.err + " (" + status_name(s) + ")\n";
        write_all(dir + "/native_transpose_check.txt",
                  std::vector<uint8_t>(line.begin(), line.end()));
        if (s == ST_OK) {
            std::fprintf(stderr, "a transposed wo publication was accepted\n");
            return 5;
        }
    }

    // ---- reduction order, minimal counterexample outside the fixture -------
    std::printf("\n-- reduction order, minimal counterexample --\n");
    {
        const float p0 = 1.0f, p1 = 0x1p-24f, p2 = -1.0f;
        const float left = (p0 + p1) + p2, right = p0 + (p1 + p2), desc = (p2 + p1) + p0;
        std::printf("%-42s %-8s left %08x tree %08x desc %08x\n", "fp32 fold vs tree vs descending",
                    (bits_of(left) != bits_of(right) || bits_of(left) != bits_of(desc)) ? "DIFFERS" : "same",
                    bits_of(left), bits_of(right), bits_of(desc));
    }

    print_ledger(ch, false);
    {
        const std::string msg = "OK\n";
        write_all(dir + "/native_ledger.txt", std::vector<uint8_t>(msg.begin(), msg.end()));
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "me7: %s\n", e.what());
    return 4;
}
