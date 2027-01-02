// E11: the next real operator after E10's routed expert sum - the shared
// contribution and the wide-residual combination, on real E09 descriptors.
//
//   e11_layer <scratch-dir> [--set key=value]... [--controls] [--strict]
//
// Every unpinned decision must be named with --set or the run refuses.
#include "e11_epi.hpp"

#include <map>

using namespace e11;

namespace {

struct Knob {
    const char *key;
    const char *def;
    const char *allowed;   // space separated
    const char *why;       // why it is not pinned
};

const Knob kKnobs[] = {
    {"routed_act", "torch-bf16", "torch-bf16 triton-fp32",
     "the mxfp4 fused routed kernel is not in the supplied excerpts"},
    {"route_place", "after-w2", "after-w2 before-w2",
     "no finalize source supplied; only the router output is pinned"},
    {"ar_mode", "fp32-fold", "fp32-fold bf16-elementwise descending tree",
     "the shared w2 all-reduce dtype and order are not supplied"},
    {"norm_mode", "single-round", "single-round round-before-weight",
     "vllm layernorm.py is not in the supplied excerpts"},
    {"rsqrt_mode", "fp64", "fp64 fp32",
     "rsqrt implementation of the active RMSNorm is not supplied"},
    {"read_mode", "plain", "plain fma fp32-factor",
     "the HIP-active torch matmul accumulation is not supplied"},
    {"combine_mode", "bf16-add", "bf16-add fp32-carry",
     "the HIP-active torch add rounds; the CUDA fused kernel does not"},
    {"write_mode", "torch-bf16", "torch-bf16 fused-fp32",
     "only the CUDA fused kernel arithmetic is pinned by source"},
    {"routed_in", "bf16", "bf16 fp32",
     "the fused MoE output dtype is not stated in the supplied excerpts"},
    {"gate_sigmoid", "fp64", "fp64 fp32",
     "tl.sigmoid and torch.sigmoid are not supplied"},
    {"s255", "reject", "reject official-inf v8-nan",
     "official dequant says +inf, v8 formats.hpp:75 says NaN"},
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

void print_ledger(const Choice &ch, bool rejected) {
    std::printf("\n-- decision ledger --\n");
    std::printf("%-14s %-18s %-10s %s\n", "key", "value", "status", "source / gap");
    std::printf("%-14s %-18s %-10s %s\n", "act_shared", "triton-fp32", "PROVEN",
                "official-mlp.txt _clamped_relu2_kernel: fp32, one bf16 rounding");
    std::printf("%-14s %-18s %-10s %s\n", "stream_dtype", "bf16", "PROVEN",
                "params.json has no residual_in_fp32; getattr default False");
    std::printf("%-14s %-18s %-10s %s\n", "gate_dtype", "bf16", "PROVEN",
                "E09 expected table publishes the gates as BF16");
    std::printf("%-14s %-18s %-10s %s\n", "shared_split", "row/col", "PROVEN",
                "E09 axes == ColumnParallelLinear / RowParallelLinear");
    std::printf("%-14s %-18s %-10s %s\n", "up_mode", "gather", "PROVEN-EQ",
                "row split + gather is bit-identical to replicated compute");
    for (size_t i = 0; i < kNumKnobs; i++) {
        const Knob &k = kKnobs[i];
        const std::string v = ch.get(k.key);
        const bool have = !v.empty();
        std::printf("%-14s %-18s %-10s %s\n", k.key, have ? v.c_str() : "(unset)",
                    have ? (std::strcmp(k.key, "s255") == 0 ? "CONFLICT" : "DECLARED")
                         : "REJECT", k.why);
    }
    std::printf("%-14s %-18s %-10s %s\n", "up/down_proj", "E09 split", "DIVERGES",
                "upstream MistralLatentMoE uses ReplicatedLinear for both");
    std::printf("%-14s %-18s %-10s %s\n", "spec_scalars", "missing", "GAP",
                "E09 Spec lacks norm_eps, max_forget, routed_scale, clamp scale");
    if (rejected) std::printf("\nRESULT: REJECT - unpinned decisions were not named\n");
}

void sha_note(const char *label, const std::vector<uint8_t> &blob, const std::string &path) {
    std::printf("%-16s %8zu bytes -> %s\n", label, blob.size(), path.c_str());
}

template <class T>
bool first_diff(const std::vector<T> &a, const std::vector<T> &b, size_t *at) {
    if (a.size() != b.size()) { *at = 0; return true; }
    for (size_t i = 0; i < a.size(); i++)
        if (a[i] != b[i]) { *at = i; return true; }
    return false;
}

void report(const char *name, bool differs, const char *expect) {
    std::printf("%-40s %-8s expected %s\n", name, differs ? "DIFFERS" : "same", expect);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <scratch-dir> [--set key=value]... [--controls]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    Choice ch;
    bool controls = false, dump = false, emit_alt = false;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--controls") { controls = true; continue; }
        if (a == "--dump") { dump = true; continue; }
        if (a == "--emit-alt") { emit_alt = true; continue; }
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

    std::string err;
    // ---- fixture -----------------------------------------------------------
    {
        Loader L;
        if (L.load_spec_json(mini_spec(), std::strlen(mini_spec())) != ST_OK ||
            L.build_expected() != ST_OK) {
            std::fprintf(stderr, "fixture spec: %s\n", L.err.c_str());
            return 1;
        }
        const std::vector<Ent> ents = ents_from_expected(L);
        if (!write_shard(dir + "/mini.safetensors", ents)) { std::fprintf(stderr, "shard write\n"); return 1; }
        std::vector<uint8_t> spec(mini_spec(), mini_spec() + std::strlen(mini_spec()));
        if (!write_all(dir + "/mini_params.json", spec)) { std::fprintf(stderr, "params write\n"); return 1; }
    }
    const Inputs in = make_inputs();
    if (!write_inputs(dir + "/inputs.bin", in)) { std::fprintf(stderr, "inputs write\n"); return 1; }

    // ---- loader ------------------------------------------------------------
    Loader L;
    auto stage = [&](Status s, const char *what) {
        if (s != ST_OK) {
            std::fprintf(stderr, "%s: %s (%s)\n", what, L.err.c_str(), status_name(s));
            return false;
        }
        return true;
    };
    if (!stage(L.load_spec_file(dir + "/mini_params.json"), "spec")) return 1;
    if (!stage(L.build_expected(), "expected")) return 1;
    if (!stage(L.add_shard(dir + "/mini.safetensors"), "add_shard")) return 1;
    if (!stage(L.parse_all(), "parse")) return 1;
    if (!stage(L.bind_all(), "bind")) return 1;
    if (!stage(L.verify_completeness(), "completeness")) return 1;
    if (!stage(L.shard_ranks(kRanks), "shard")) return 1;
    if (!stage(L.verify_spans(), "verify_spans")) return 1;

    std::printf("published tensors %llu  bytes %llu  spans %llu\n",
                (unsigned long long)L.census.published_tensors,
                (unsigned long long)L.census.published_bytes,
                (unsigned long long)L.census.spans);

    std::vector<Slot> slots;
    std::vector<float> bias;
    if (!build_ranks(L, &slots, &bias, &err)) { std::fprintf(stderr, "ranks: %s\n", err.c_str()); return 1; }
    const std::vector<RankCtx> ranks = ranks_of(slots, kRanks);
    std::printf("expert ownership:");
    for (unsigned r = 0; r < kRanks; r++) {
        std::printf(" r%u:", r);
        for (unsigned e : ranks[r].experts) std::printf(" %u", e);
    }
    std::printf("\n");

    std::vector<Local> locals;
    if (!fetch_locals(L, &locals, &err)) { std::fprintf(stderr, "epilogue fetch: %s\n", err.c_str()); return 1; }
    Glue glue;
    if (!load_glue(locals, &glue, &err, "ffn_connection")) {
        std::fprintf(stderr, "glue: %s\n", err.c_str());
        return 1;
    }
    Glue glue_attn;
    if (!load_glue(locals, &glue_attn, &err, "attention_connection")) {
        std::fprintf(stderr, "glue(attn): %s\n", err.c_str());
        return 1;
    }
    {
        std::string meta = "epilogue descriptors (native shape -> rank-local shape, start)\n";
        char buf[256];
        for (const Local &l : locals) {
            std::snprintf(buf, sizeof buf, "%-52s r%u [%u,%u]->[%u,%u] start[%u,%u] %llu B\n",
                          l.name.c_str(), l.rank, l.shape[0], l.shape[1], l.lshape[0], l.lshape[1],
                          l.start[0], l.start[1], (unsigned long long)l.buf.size());
            meta += buf;
        }
        for (unsigned r = 0; r < kRanks; r++) {
            const Local *a = pick(locals, OP_SHARED_W1, r), *b = pick(locals, OP_SHARED_W2, r),
                        *u = pick(locals, OP_MOE_LATENT_UP, r);
            std::snprintf(buf, sizeof buf, "rank %u: w1 rows [%u,%u) w2 cols [%u,%u) up rows [%u,%u)\n",
                          r, a->start[0], a->start[0] + a->lshape[0], b->start[1],
                          b->start[1] + b->lshape[1], u->start[0], u->start[0] + u->lshape[0]);
            meta += buf;
        }
        std::vector<uint8_t> mb(meta.begin(), meta.end());
        write_all(dir + "/native_desc.txt", mb);
        std::printf("%s", meta.c_str());
    }

    // ---- run A: E10 regression gate ---------------------------------------
    {
        Cfg base;
        base.s255 = S255_OFFICIAL_INF;
        const PathOut out = run_path(ranks, bias, in, base);
        if (out.rejected) { std::fprintf(stderr, "E10 gate rejected: %s\n", out.err.c_str()); return 1; }
        std::vector<uint8_t> dq;
        for (unsigned e = 0; e < kExperts; e++)
            for (const Mat *m : {&slots[e].w1, &slots[e].w2}) {
                const std::vector<uint16_t> v = dequant(*m, base);
                for (uint16_t b : v) for (int k = 0; k < 2; k++) dq.push_back(uint8_t((b >> (8 * k)) & 0xFF));
            }
        write_all(dir + "/native_e10_dequant.bin", dq);
        std::string rs;
        for (unsigned t = 0; t < kTokensE10; t++) {
            rs += "ids " + std::to_string(t);
            for (unsigned i = 0; i < kTopK; i++) rs += " " + std::to_string(out.routes[t].ids[i]);
            rs += "\nw " + std::to_string(t);
            char b[16];
            for (unsigned i = 0; i < kTopK; i++) {
                std::snprintf(b, sizeof b, " %08x", bits_of(out.routes[t].w[i]));
                rs += b;
            }
            rs += "\n";
        }
        std::vector<uint8_t> rb(rs.begin(), rs.end());
        write_all(dir + "/native_e10_route.txt", rb);
        std::vector<uint8_t> ob;
        for (unsigned t = 0; t < kTokensE10; t++) {
            for (float f : out.y[t]) {
                const uint32_t u = bits_of(f);
                for (int k = 0; k < 4; k++) ob.push_back(uint8_t((u >> (8 * k)) & 0xFF));
            }
            for (uint16_t b : out.yb[t]) for (int k = 0; k < 2; k++) ob.push_back(uint8_t((b >> (8 * k)) & 0xFF));
        }
        write_all(dir + "/native_e10_out.bin", ob);
        sha_note("e10 dequant", dq, dir + "/native_e10_dequant.bin");
        sha_note("e10 route", rb, dir + "/native_e10_route.txt");
        sha_note("e10 out", ob, dir + "/native_e10_out.bin");
    }

    // ---- strict gate -------------------------------------------------------
    if (!ch.complete()) {
        print_ledger(ch, true);
        const std::string msg = "REJECT: unpinned decisions not named\n";
        write_all(dir + "/native_ledger.txt",
                  std::vector<uint8_t>(msg.begin(), msg.end()));
        return 3;
    }

    // ---- run B: the operator ----------------------------------------------
    Cfg rc;
    rc.s255 = ch.get("s255") == "v8-nan" ? S255_V8_NAN
            : ch.get("s255") == "official-inf" ? S255_OFFICIAL_INF : S255_REJECT;
    rc.enforce_s255 = true;
    rc.act_triton = ch.get("routed_act") == "triton-fp32";
    rc.route_in_mid = ch.get("route_place") == "before-w2";
    const PathOut routed = run_path(ranks, bias, in, rc);
    if (routed.rejected) {
        std::printf("\nRESULT: REJECT - %s\n", routed.err.c_str());
        const std::string msg = "REJECT: " + routed.err + "\n";
        write_all(dir + "/native_ledger.txt",
                  std::vector<uint8_t>(msg.begin(), msg.end()));
        print_ledger(ch, false);
        return 4;
    }

    EpiCfg ec;
    ec.act_routed = rc.act_triton ? 1 : 0;
    ec.route_place = rc.route_in_mid ? 1 : 0;
    ec.ar_mode = ch.get("ar_mode") == "bf16-elementwise" ? 1
               : ch.get("ar_mode") == "descending" ? 2
               : ch.get("ar_mode") == "tree" ? 3 : 0;
    ec.norm_mode = ch.get("norm_mode") == "round-before-weight" ? 1 : 0;
    ec.rsqrt_mode = ch.get("rsqrt_mode") == "fp32" ? 1 : 0;
    ec.read_mode = ch.get("read_mode") == "fma" ? 1 : ch.get("read_mode") == "fp32-factor" ? 2 : 0;
    ec.combine_mode = ch.get("combine_mode") == "fp32-carry" ? 1 : 0;
    ec.write_mode = ch.get("write_mode") == "fused-fp32" ? 1 : 0;
    ec.routed_in_fp32 = ch.get("routed_in") == "fp32";
    ec.gate_fp32_sigmoid = ch.get("gate_sigmoid") == "fp32";

    const EpiOut epi = run_epilogue(locals, glue, in, routed, ec);
    if (epi.rejected) { std::fprintf(stderr, "epilogue: %s\n", epi.err.c_str()); return 1; }

    auto pack_epi = [](const EpiOut &o) {
        std::vector<uint8_t> b;
        auto push16 = [&](const std::vector<uint16_t> &v) {
            for (uint16_t x : v) for (int k = 0; k < 2; k++) b.push_back(uint8_t((x >> (8 * k)) & 0xFF));
        };
        for (unsigned t = 0; t < kTokens; t++) {
            push16(o.ffn_in[t]);
            push16(o.mid[t]);
            push16(o.shared_b[t]);
            push16(o.routed_b[t]);
            push16(o.comb_b[t]);
            push16(o.streams[t]);
        }
        return b;
    };
    {
        const std::vector<uint8_t> b = pack_epi(epi);
        write_all(dir + "/native_epi.bin", b);
        sha_note("epilogue", b, dir + "/native_epi.bin");
        std::string rs;
        for (unsigned t = 0; t < kTokens; t++) {
            rs += "ids " + std::to_string(t);
            for (unsigned i = 0; i < kTopK; i++) rs += " " + std::to_string(routed.routes[t].ids[i]);
            rs += "\n";
        }
        std::vector<uint8_t> rb(rs.begin(), rs.end());
        write_all(dir + "/native_route_all.txt", rb);
    }
    if (emit_alt) {
        struct Alt { const char *name; int write_mode, combine_mode, ar_mode, norm_mode; bool route_before; };
        const Alt alts[] = {
            {"fused", 1, 1, -1, -1, false},
            {"arbf16", -1, -1, 1, -1, false},
            {"normbf16", -1, -1, -1, 1, false},
            {"routebefore", -1, -1, -1, -1, true},
        };
        for (const Alt &a : alts) {
            EpiCfg c = ec;
            if (a.write_mode >= 0) c.write_mode = a.write_mode;
            if (a.combine_mode >= 0) c.combine_mode = a.combine_mode;
            if (a.ar_mode >= 0) c.ar_mode = a.ar_mode;
            if (a.norm_mode >= 0) c.norm_mode = a.norm_mode;
            PathOut pr = routed;
            if (a.route_before) {
                Cfg dd = rc;
                dd.route_in_mid = true;
                pr = run_path(ranks, bias, in, dd);
                if (pr.rejected) { std::printf("alt %-12s REJECT %s\n", a.name, pr.err.c_str()); continue; }
            }
            const EpiOut o = run_epilogue(locals, glue, in, pr, c);
            if (o.rejected) { std::printf("alt %-12s REJECT %s\n", a.name, o.err.c_str()); continue; }
            const std::vector<uint8_t> b = pack_epi(o);
            write_all(dir + "/native_alt_" + a.name + ".bin", b);
            int at = -1;
            std::printf("alt %-12s %zu bytes %s\n", a.name, b.size(),
                        epi_differs(epi, o, &at) ? "DIFFERS from declared" : "same as declared");
        }
    }
    if (dump) {
        auto show = [&](const char *what, const std::vector<uint16_t> &v) {
            std::printf("%-10s", what);
            for (unsigned i = 0; i < 4 && i < v.size(); i++)
                std::printf(" %08x(%.6g)", unsigned(v[i]), double(expand(v[i])));
            std::printf("\n");
        };
        for (unsigned t = 0; t < kTokens; t++) {
            std::printf("token %u  routed y[0]=%.6g ids %u %u %u\n", t, double(routed.y[t][0]),
                        routed.routes[t].ids[0], routed.routes[t].ids[1], routed.routes[t].ids[2]);
            show("  ffn_in", epi.ffn_in[t]);
            show("  mid", epi.mid[t]);
            show("  shared", epi.shared_b[t]);
            show("  routed", epi.routed_b[t]);
            show("  comb", epi.comb_b[t]);
            show("  stream0", epi.streams[t]);
        }
        std::printf("gates read %g %g %g write %g %g %g retention %g %g %g\n",
                    double(glue.read_logit[0]), double(glue.read_logit[1]), double(glue.read_logit[2]),
                    double(glue.write_logit[0]), double(glue.write_logit[1]), double(glue.write_logit[2]),
                    double(glue.retention_logit[0]), double(glue.retention_logit[1]),
                    double(glue.retention_logit[2]));
    }
    {
        unsigned nonfinite = 0;
        for (unsigned t = 0; t < kTokens; t++)
            for (uint16_t v : epi.streams[t])
                if ((uint32_t(v) << 16 & 0x7fffffffu) >= 0x7f800000u) nonfinite++;
        std::printf("new-stream non-finite elements: %u\n", nonfinite);
    }
    print_ledger(ch, false);

    if (!controls) return 0;

    // ---- controls ----------------------------------------------------------
    std::printf("\n-- controls on the epilogue (each alternate branch) --\n");
    int tok = -1;
    auto alt = [&](const char *name, const EpiCfg &c, const char *expect) {
        const EpiOut o = run_epilogue(locals, glue, in, routed, c);
        if (o.rejected) { std::printf("%-40s %-8s %s\n", name, "REJECT", o.err.c_str()); return; }
        report(name, epi_differs(epi, o, &tok), expect);
    };
    { EpiCfg c = ec; c.ar_mode = 1; alt("N5 ar bf16 element-wise", c, "DIFFERS"); }
    { EpiCfg c = ec; c.ar_mode = 2; alt("N6 ar descending rank order", c, "DIFFERS"); }
    { EpiCfg c = ec; c.ar_mode = 3; alt("N7 ar tree p0+(p1+p2)", c, "DIFFERS"); }
    { EpiCfg c = ec; c.norm_mode = 1; alt("N8 norm rounds x*r before w", c, "DIFFERS"); }
    { EpiCfg c = ec; c.rsqrt_mode = 1; alt("N9 rsqrt in fp32", c, "report"); }
    { EpiCfg c = ec; c.read_mode = 1; alt("N10 read with fma", c, "report"); }
    { EpiCfg c = ec; c.read_mode = 2; alt("N11 read factor kept fp32", c, "DIFFERS"); }
    { EpiCfg c = ec; c.combine_mode = 1; c.write_mode = 1;
      alt("N12 fused kernel combine+write", c, "DIFFERS"); }
    { EpiCfg c = ec; c.write_mode = 1; alt("N13 fused kernel write only", c, "DIFFERS"); }
    { EpiCfg c = ec; c.up_mode = 1; alt("N14 up_proj replicated compute", c, "same (proved)"); }
    { EpiCfg c = ec; c.omit_shared = true; alt("N15 shared contribution omitted", c, "DIFFERS"); }
    { EpiCfg c = ec; c.no_gates = true; alt("N16 gates disabled", c, "DIFFERS"); }
    { EpiCfg c = ec; c.reverse_w1_rows = true; alt("N17 shared w1 rows reversed", c, "DIFFERS"); }
    {
        const EpiOut o = run_epilogue(locals, glue_attn, in, routed, ec);
        report("N23 gates from attention_connection", epi_differs(epi, o, &tok), "DIFFERS");
    }
    { EpiCfg c = ec; c.max_forget = 0.f; alt("N18 max_forget 0", c, "DIFFERS"); }
    { EpiCfg c = ec; c.combine_swap = true; alt("N19 combine operand order", c, "same (commutes)"); }
    { EpiCfg c = ec; c.act_shared_div = true; alt("N20 shared act divides by clamp", c, "same (1/16 exact)"); }
    { EpiCfg c = ec; c.gate_fp32_sigmoid = true; alt("N21 gate sigmoid in fp32", c, "report"); }
    { EpiCfg c = ec; c.routed_in_fp32 = true; alt("N22 routed input kept fp32", c, "report"); }

    std::printf("\n-- reduction order, minimal counterexample outside the fixture --\n");
    {
        const float p0 = 1.0f, p1 = 0x1p-24f, p2 = -1.0f;
        const float left = (p0 + p1) + p2, right = p0 + (p1 + p2), desc = (p2 + p1) + p0;
        std::printf("%-40s %-8s left %08x right %08x desc %08x\n", "N6b fp32 fold vs tree vs descending",
                    (bits_of(left) != bits_of(right) || bits_of(left) != bits_of(desc)) ? "DIFFERS" : "same",
                    bits_of(left), bits_of(right), bits_of(desc));
        const float b0 = expand(bf16(p0)), b1 = expand(bf16(p1)), b2 = expand(bf16(p2));
        const float bleft = expand(bf16(expand(bf16(b0 + b1)) + b2));
        std::printf("%-40s %-8s bf16-elementwise %08x\n", "N5b bf16 element-wise vs fp32 fold",
                    bits_of(bleft) != bits_of(left) ? "DIFFERS" : "same", bits_of(bleft));
        std::printf("%-40s the fixture's own partials agree in all three orders because the\n"
                    "  bf16 x bf16 products over %u terms are exact in fp32 here; at the\n"
                    "  published geometry each rank sums %d terms and the order is live.\n",
                    "note", kInter / kRanks, 7168 / 3);
    }

    std::printf("\n-- controls on the routed input --\n");
    size_t at = 0;
    {
        Cfg c = rc;
        const PathOut o = run_path(ranks, bias, in, c);
        (void)o;
        Cfg d = rc;
        d.route_in_mid = !rc.route_in_mid;
        const PathOut p = run_path(ranks, bias, in, d);
        bool diff = false;
        for (unsigned t = 0; t < kTokens; t++)
            for (unsigned k = 0; k < kLatent; k++)
                if (bits_of(p.y[t][k]) != bits_of(routed.y[t][k])) diff = true;
        report("N1 route weight placement flipped", diff, "DIFFERS");
    }
    {
        Cfg d = rc;
        d.act_triton = !rc.act_triton;
        const PathOut p = run_path(ranks, bias, in, d);
        bool diff = false;
        for (unsigned t = 0; t < kTokens; t++)
            for (unsigned k = 0; k < kLatent; k++)
                if (bits_of(p.y[t][k]) != bits_of(routed.y[t][k])) diff = true;
        report("N2 routed activation rounding flipped", diff, "DIFFERS");
    }
    {
        Cfg d = rc;
        d.act_quant_official = true;
        const PathOut p = run_path(ranks, bias, in, d);
        bool diff = false;
        int where = -1;
        for (unsigned t = 0; t < kTokens; t++)
            for (unsigned k = 0; k < kLatent; k++)
                if (bits_of(p.y[t][k]) != bits_of(routed.y[t][k])) { diff = true; if (where < 0) where = int(t); }
        report("N4 official MXFP8 activation quantiser", diff, "DIFFERS");
        std::printf("%-40s first differing token %d\n", "", where);
    }
    {
        // The 255 policy is discriminated at the dequant boundary and in the
        // fp32 accumulator, not in the stored bf16 output.
        Cfg a = rc, b = rc;
        a.s255 = S255_OFFICIAL_INF;
        b.s255 = S255_V8_NAN;
        const std::vector<uint16_t> da = dequant(slots[7].w1, a), db = dequant(slots[7].w1, b);
        report("N3a E8M0 255 official vs v8 (dequant)", first_diff(da, db, &at), "DIFFERS");
        a.enforce_s255 = false;
        b.enforce_s255 = false;
        const PathOut pa = run_path(ranks, bias, in, a), pb = run_path(ranks, bias, in, b);
        bool diff = false;
        for (unsigned t = 0; t < kTokens; t++)
            for (unsigned k = 0; k < kLatent; k++)
                if (bits_of(pa.y[t][k]) != bits_of(pb.y[t][k])) diff = true;
        report("N3b E8M0 255 official vs v8 (fp32 sum)", diff, "DIFFERS");
        EpiCfg ea = ec, eb = ec;
        const EpiOut oa = run_epilogue(locals, glue, in, pa, ea);
        const EpiOut ob = run_epilogue(locals, glue, in, pb, eb);
        report("N3c E8M0 255 official vs v8 (bf16 out)", epi_differs(oa, ob, &tok), "report");
        Cfg r = rc;
        r.s255 = S255_REJECT;
        const PathOut pr = run_path(ranks, bias, in, r);
        std::printf("%-40s %-8s %s\n", "N3d E8M0 255 default policy", pr.rejected ? "REJECT" : "accepted",
                    pr.rejected ? pr.err.c_str() : "no 255 byte was consumed");
    }
    return 0;
}
